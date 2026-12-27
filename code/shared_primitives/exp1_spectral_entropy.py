"""Measure the clean, random-noise and PGD spectra of LLaVA visual tokens."""

import argparse
import csv
from fractions import Fraction
import inspect
import json
import math
from pathlib import Path
import random
import time

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image
from safetensors.torch import load_file
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score, roc_curve
import torch
from torch.nn import functional as F
import transformers
from transformers import CLIPImageProcessor, LlavaConfig, LlavaForConditionalGeneration

from prepare_exp1_data import MODEL_DIR, MODEL_ID, MODEL_REVISION, download_model


STEPS = 10
TAIL_K = 32
IMAGE_SIZE = 336
TOKEN_COUNT = 576
FEATURE_LAYER = -2
SPACES = ("projected", "pre_projector")
METRICS = ("H", "eff_rank", "tail_ratio", "top1_ratio")
ALL_METRICS = METRICS + tuple(f"{name}_centered" for name in METRICS)
ENTROPIES = ("H", "H_centered")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
COLORS = {"clean": "#4b5563", "rnd": "#16788b", "adv": "#b84835"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--img_dir", type=Path, required=True)
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eps_list", nargs="+", default=["2/255", "4/255", "8/255"])
    parser.add_argument("--out_dir", type=Path, default=Path("results"))
    parser.add_argument("--device", default="cuda", help="CUDA device, e.g. cuda or cuda:0")
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()
    try:
        epsilons = [Fraction(term) for value in args.eps_list for term in value.split(",")]
    except (ValueError, ZeroDivisionError) as error:
        parser.error(f"Invalid --eps_list: {error}")
    if any(not 0 < eps <= 1 for eps in epsilons) or len(set(epsilons)) != len(epsilons):
        parser.error("Epsilons must be distinct and in (0, 1].")
    if args.n < 2 or args.batch_size < 1 or not 0 <= args.seed < 2 ** 32:
        parser.error("Use n >= 2, batch_size >= 1 and 0 <= seed < 2**32.")
    args.eps_list = epsilons
    return args


def select_images(directory, n, seed):
    if not directory.is_dir():
        raise ValueError(f"Image directory does not exist: {directory}")
    paths = sorted(path for path in directory.rglob("*")
                   if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    if len(paths) < n:
        raise ValueError(f"Requested {n} images but found only {len(paths)} in {directory}")
    random.Random(seed).shuffle(paths)
    return paths[:n]


def load_vision(device):
    download_model()
    config = LlavaConfig.from_pretrained(MODEL_DIR, local_files_only=True)
    config._attn_implementation = "sdpa"
    if (config.vision_feature_layer, config.vision_feature_select_strategy) != (FEATURE_LAYER, "default"):
        raise ValueError("Unexpected LLaVA vision layer or CLS selection strategy")

    # Discover the actual installed Transformers module paths without allocating LLM weights.
    with torch.device("meta"):
        model = LlavaForConditionalGeneration(config)
    core = model.model if hasattr(model, "model") and hasattr(model.model, "vision_tower") else model
    print(f"Transformers {transformers.__version__} | PyTorch {torch.__version__}", flush=True)
    print("LLaVA root modules:", [(name, type(module).__name__) for name, module in model.named_children()], flush=True)
    if core is not model:
        print("LLaVA nested modules:", [(name, type(module).__name__) for name, module in core.named_children()], flush=True)
    print(core.multi_modal_projector, flush=True)
    del core.language_model
    if "lm_head" in model._modules:
        del model.lm_head

    weights = load_file(MODEL_DIR / "model.safetensors")
    vision = core.vision_tower
    clip = getattr(vision, "vision_model", vision)
    vision_weights = {name.removeprefix("vision_tower."): tensor for name, tensor in weights.items()
                      if name.startswith("vision_tower.")}
    if clip is vision:
        vision_weights = {name.removeprefix("vision_model."): tensor for name, tensor in vision_weights.items()}
    projector_weights = {name.removeprefix("multi_modal_projector."): tensor for name, tensor in weights.items()
                         if name.startswith("multi_modal_projector.")}
    vision.load_state_dict(vision_weights, strict=True, assign=True)
    core.multi_modal_projector.load_state_dict(projector_weights, strict=True, assign=True)
    embeddings = clip.embeddings
    if embeddings.position_ids.is_meta:
        embeddings.position_ids = torch.arange(embeddings.num_positions).expand((1, -1))
    model.requires_grad_(False).eval().to(device=device, dtype=torch.float32)

    processor = CLIPImageProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
    mean = torch.tensor(processor.image_mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(processor.image_std, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    return model, core, processor, mean, std


def load_pixels(paths, processor, device):
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    pixels = processor.preprocess(images, do_normalize=False, return_tensors="pt").pixel_values
    if pixels.shape != (len(paths), 3, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Unexpected processed image shape: {tuple(pixels.shape)}")
    return pixels.to(device=device, dtype=torch.float32)


def patch_features(clip, normalized):
    # hidden_states[-2] is the output of the penultimate CLIP encoder block.
    hidden = clip.pre_layrnorm(clip.embeddings(normalized))
    layers = list(clip.encoder.layers)[:FEATURE_LAYER + 1]
    masks = {"attention_mask": None}
    if "causal_attention_mask" in inspect.signature(layers[0].forward).parameters:
        masks["causal_attention_mask"] = None
    for layer in layers:
        result = layer(hidden, **masks)
        hidden = result[0] if isinstance(result, tuple) else result
    return hidden[:, 1:]


@torch.no_grad()
def check_official_features(model, core, clip, pixels, mean, std):
    normalized = (pixels[:1] - mean) / std
    output = model.get_image_features(normalized, vision_feature_layer=FEATURE_LAYER,
                                      vision_feature_select_strategy="default")
    pre = patch_features(clip, normalized)
    post = core.multi_modal_projector(pre)
    if hasattr(output, "pooler_output"):
        torch.testing.assert_close(pre, output.hidden_states[FEATURE_LAYER][:, 1:])
        output = output.pooler_output
    else:
        official_pre = core.vision_tower(normalized, output_hidden_states=True).hidden_states[FEATURE_LAYER][:, 1:]
        torch.testing.assert_close(pre, official_pre)
    official_post = output if isinstance(output, torch.Tensor) else torch.stack(list(output))
    torch.testing.assert_close(post, official_post)
    if pre.shape != (1, TOKEN_COUNT, 1024) or post.shape != (1, TOKEN_COUNT, 4096):
        raise ValueError(f"Unexpected feature shapes: {tuple(pre.shape)} and {tuple(post.shape)}")
    print(f"Official get_image_features matches on a real image | pre {tuple(pre.shape[1:])} | "
          f"projected {tuple(post.shape[1:])} | {post.dtype}", flush=True)


def cosine_distance(reference, features):
    return (1.0 - F.cosine_similarity(reference, features, dim=-1)).mean(dim=-1)


def pgd(clip, pixels, reference, mean, std, epsilon, unit_noise):
    lower = (pixels - epsilon).clamp_min(0.0)
    upper = (pixels + epsilon).clamp_max(1.0)
    adv = (pixels + epsilon * unit_noise).clamp(0.0, 1.0)
    for _ in range(STEPS):
        adv.requires_grad_(True)
        features = patch_features(clip, (adv - mean) / std)
        objective = cosine_distance(reference, features).sum()
        gradient, = torch.autograd.grad(objective, adv)
        with torch.no_grad():
            adv = (adv + (epsilon / 4) * gradient.sign()).clamp(min=lower, max=upper)
    return adv


@torch.no_grad()
def spectra_and_metrics(matrix):
    raw = torch.linalg.svdvals(matrix.float())
    centered = torch.linalg.svdvals((matrix - matrix.mean(dim=-2, keepdim=True)).float())

    def metrics(values):
        energy = values.square()
        total = energy.sum(dim=-1)
        probability = energy / total.unsqueeze(-1)
        entropy = -(probability * (probability + 1e-12).log()).sum(dim=-1)
        return torch.stack((entropy, entropy.exp(), 1.0 - energy[:, :TAIL_K].sum(dim=-1) / total,
                            probability[:, 0]), dim=-1)

    return raw.cpu().numpy(), torch.cat((metrics(raw), metrics(centered)), dim=-1).cpu().numpy()


def collect(args, paths, device, conditions, features_path):
    model, core, processor, mean, std = load_vision(device)
    clip = getattr(core.vision_tower, "vision_model", core.vision_tower)
    check_official_features(model, core, clip, load_pixels(paths[:1], processor, device), mean, std)

    shape = (len(paths), len(conditions))
    statistics = np.empty((*shape, len(SPACES), len(ALL_METRICS)), dtype=np.float32)
    spectra = np.empty((*shape, len(SPACES), TOKEN_COUNT), dtype=np.float32)
    distances = np.zeros(shape, dtype=np.float32)
    norms = np.zeros(shape, dtype=np.float32)
    saved = np.lib.format.open_memmap(features_path, mode="w+", dtype=np.float32,
                                      shape=(math.prod(shape), TOKEN_COUNT, 1024))
    # Independent CPU streams preserve the perturbations when the batch size changes.
    rngs = [torch.Generator().manual_seed(args.seed + 1 + i) for i in range(len(conditions) - 1)]
    offset, batch_size = 0, args.batch_size
    start = time.perf_counter()
    while offset < len(paths):
        count = min(batch_size, len(paths) - offset, 10 - offset % 10)
        stop = offset + count
        batch = slice(offset, stop)
        pixels = load_pixels(paths[batch], processor, device)
        states = [rng.get_state() for rng in rngs]
        try:
            with torch.no_grad():
                clean = patch_features(clip, (pixels - mean) / std)
            feature_rows = np.arange(offset, stop) * len(conditions)
            for column, (kind, eps) in enumerate(conditions):
                if kind == "clean":
                    encoded = clean
                else:
                    epsilon = float(eps)
                    rng = rngs[column - 1]
                    if kind == "rnd":
                        signs = torch.randint(0, 2, pixels.shape, generator=rng, dtype=torch.int8).to(device)
                        perturbed = (pixels + epsilon * (signs * 2 - 1)).clamp(0.0, 1.0)
                    else:
                        unit_noise = torch.empty(pixels.shape, dtype=torch.float32).uniform_(-1, 1, generator=rng)
                        perturbed = pgd(clip, pixels, clean, mean, std, epsilon, unit_noise.to(device))
                    with torch.no_grad():
                        encoded = patch_features(clip, (perturbed - mean) / std)
                        distances[batch, column] = cosine_distance(clean, encoded).cpu().numpy()
                        norms[batch, column] = (perturbed - pixels).abs().flatten(1).amax(1).cpu().numpy()
                    if np.any(norms[batch, column] > epsilon + 2e-7):
                        raise ValueError(f"L-infinity budget exceeded for {kind}, epsilon {eps}")

                with torch.no_grad():
                    saved[feature_rows + column] = encoded.cpu().numpy()
                    projected = core.multi_modal_projector(encoded)
                for space, matrix in enumerate((projected, encoded)):
                    spectra[batch, column, space], statistics[batch, column, space] = spectra_and_metrics(matrix)
        except torch.OutOfMemoryError as error:
            if count == 1:
                raise
            # Release the failed forward/backward tensors before retrying the same images and RNG states.
            error.__traceback__ = None
            clean = encoded = projected = matrix = perturbed = unit_noise = signs = None
            torch.cuda.empty_cache()
            for rng, state in zip(rngs, states):
                rng.set_state(state)
            batch_size = max(1, count // 2)
            print(f"CUDA memory limit | retrying at batch size {batch_size}", flush=True)
            continue
        offset = stop
        if offset % 10 == 0 or offset == len(paths):
            saved.flush()
            print(f"Processed {offset}/{len(paths)} images | {time.perf_counter() - start:.1f} s", flush=True)

    del saved
    return statistics, spectra, distances, norms, batch_size


def distributions(values):
    fields = {"mean": float(values.mean()), "median": float(np.median(values))}
    for percentile, value in zip((5, 25, 75, 95), np.quantile(values, (0.05, 0.25, 0.75, 0.95))):
        fields[f"p{percentile:02d}"] = float(value)
    return fields


def analyze(statistics, distances, norms, conditions, epsilons, seed):
    n = len(statistics)
    indices = np.random.default_rng(seed).permutation(n)
    calibration, test = indices[:n // 2], indices[n // 2:]
    labels = np.repeat([0, 1], n)
    summary = {"paired_differences": [], "auroc": [], "spearman": [], "z_calibration": [],
               "z_test": [], "attack_check": [], "entropy_range": []}

    for space_index, space in enumerate(SPACES):
        for metric_index, metric in enumerate(ALL_METRICS):
            values = statistics[:, :, space_index, metric_index].astype(np.float64)
            clean = values[:, 0]
            key = {"space": space, "metric": metric}
            if metric in ENTROPIES:
                summary["entropy_range"].append(dict(key, minimum=float(values.min()), maximum=float(values.max())))
                mu = float(np.median(clean[calibration]))
                mad = float(np.median(np.abs(clean[calibration] - mu)))
                scale = 1.4826 * mad
                summary["z_calibration"].append(dict(key, n=len(calibration), median=mu, MAD=mad, scale=scale))
                z_values = (values[test] - mu) / scale if scale else None
                for column, (condition, eps) in enumerate(conditions):
                    fields = distributions(z_values[:, column]) if z_values is not None else dict.fromkeys(
                        ("mean", "median", "p05", "p25", "p75", "p95")
                    )
                    summary["z_test"].append(dict(key, condition=condition, eps=str(eps) if eps else None,
                                                  n=len(test), **fields))

            for i, eps in enumerate(epsilons):
                for column, condition in ((2 * i + 1, "rnd"), (2 * i + 2, "adv")):
                    perturbed = values[:, column]
                    delta = perturbed - clean
                    row = dict(key, eps=str(eps), condition=condition)
                    p_value = wilcoxon(delta, alternative="two-sided").pvalue if np.any(delta) else 1.0
                    summary["paired_differences"].append(dict(row, mean=float(delta.mean()),
                        median=float(np.median(delta)), positive_fraction=float((delta > 0).mean()),
                        wilcoxon_p=float(p_value)))
                    scores = np.concatenate((clean, perturbed))
                    summary["auroc"].append(dict(row, score=float(roc_auc_score(labels, scores)),
                                                negated_score=float(roc_auc_score(labels, -scores))))
                    if metric in ENTROPIES and condition == "adv":
                        rho = p = None
                        if np.ptp(clean) and np.ptp(delta):
                            result = spearmanr(clean, delta)
                            rho = float(result.statistic)
                            p = float(result.pvalue) if np.isfinite(result.pvalue) else None
                        summary["spearman"].append(dict(key, eps=str(eps), rho=rho, p=p))

    for i, eps in enumerate(epsilons):
        rnd, adv = distances[:, 2 * i + 1].astype(np.float64), distances[:, 2 * i + 2].astype(np.float64)
        delta = adv - rnd
        summary["attack_check"].append(dict(eps=str(eps), adv_mean_cos_dist=float(adv.mean()),
            rnd_mean_cos_dist=float(rnd.mean()), median_adv_minus_rnd=float(np.median(delta)),
            adv_greater_fraction=float((delta > 0).mean()),
            max_abs_linf_gap=float(np.abs(norms[:, 2 * i + 2] - norms[:, 2 * i + 1]).max()),
            passed=bool(delta.mean() > 0 and np.median(delta) > 0)))
    return summary, calibration, test


def write_csv(path, directory, paths, conditions, statistics, distances, norms, test):
    names = [f"{space}_{metric}" for space in SPACES for metric in ALL_METRICS]
    test_indices = set(test)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["feature_row", "image", "split", "condition", "eps", "eps_pixels",
                         "mean_cos_dist", "linf", *names])
        for i, image in enumerate(paths):
            for j, (kind, eps) in enumerate(conditions):
                writer.writerow([i * len(conditions) + j, image.relative_to(directory).as_posix(),
                                 "test" if i in test_indices else "calibration", kind, str(eps), float(eps),
                                 distances[i, j], norms[i, j], *statistics[i, j].flatten()])


def write_markdown(path, summary):
    sections = (
        ("熵范围", "entropy_range", ("space", "metric", "minimum", "maximum")),
        ("PGD 验证", "attack_check", ("eps", "adv_mean_cos_dist", "rnd_mean_cos_dist",
                                     "median_adv_minus_rnd", "adv_greater_fraction", "max_abs_linf_gap", "passed")),
        ("配对差值（扰动减 clean）", "paired_differences", ("space", "metric", "eps", "condition", "mean",
                                                           "median", "positive_fraction", "wilcoxon_p")),
        ("AUROC", "auroc", ("space", "metric", "eps", "condition", "score", "negated_score")),
        ("Spearman 相关（clean 熵与 PGD 熵差）", "spearman", ("space", "metric", "eps", "rho", "p")),
        ("稳健标准分的校准参数", "z_calibration", ("space", "metric", "n", "median", "MAD", "scale")),
        ("测试集稳健标准分", "z_test", ("space", "metric", "eps", "condition", "n", "mean", "median",
                                        "p05", "p25", "p75", "p95")),
    )

    def render(value):
        if value is None:
            return "—"
        return f"{value:.6g}" if isinstance(value, float) else str(value)

    info = summary["run"]
    lines = ["# 实验 1 · LLaVA 视觉 token 谱熵", "",
             f"样本数 {info['n']}，种子 {info['seed']}，PGD 步数 {info['steps']}。",
             f"模型权重版本 `{info['model_revision']}`。", "",
             "AUROC 的正类为相应的扰动图像。Wilcoxon 使用双侧检验。", ""]
    for title, name, columns in sections:
        lines.extend([f"## {title}", "", "| " + " | ".join(columns) + " |",
                      "| " + " | ".join("---" for _ in columns) + " |"])
        for row in summary[name]:
            lines.append("| " + " | ".join(render(row[column]) for column in columns) + " |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_results(out_dir, paths, statistics, spectra, epsilons):
    plt.style.use("seaborn-v0_8-whitegrid")
    entropy = statistics[..., ALL_METRICS.index("H")]
    n = len(paths)

    def save(figure, name):
        figure.savefig(out_dir / name, dpi=160)
        plt.close(figure)

    for i, eps in enumerate(epsilons):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        fig.suptitle(f"Paired spectral entropy changes  |  epsilon = {eps}")
        for space_index, (space, ax) in enumerate(zip(SPACES, axes)):
            delta = entropy[:, 2 * i + 1:2 * i + 3, space_index] - entropy[:, 0:1, space_index]
            bins = np.histogram_bin_edges(delta, bins=24)
            for j, kind in enumerate(("rnd", "adv")):
                ax.hist(delta[:, j], bins=bins, alpha=0.65, label=kind, color=COLORS[kind])
            ax.axvline(0, color=COLORS["clean"], ls="--", lw=1)
            ax.set(title=space.replace("_", " "), xlabel="H(perturbed) − H(clean)", ylabel="Images")
            ax.legend()
        save(fig, f"delta_H_eps_{eps.numerator}_{eps.denominator}.png")

    fig, axes = plt.subplots(2, len(epsilons), figsize=(3.7 * len(epsilons), 6.5),
                             squeeze=False, sharey="row", layout="constrained")
    fig.suptitle("Spectral entropy by condition")
    for s, space in enumerate(SPACES):
        for i, eps in enumerate(epsilons):
            ax = axes[s, i]
            box = ax.boxplot(entropy[:, [0, 2 * i + 1, 2 * i + 2], s], patch_artist=True)
            ax.set_xticks((1, 2, 3), ("clean", "rnd", "adv"))
            for patch, color in zip(box["boxes"], COLORS.values()):
                patch.set_facecolor(color)
                patch.set_alpha(0.4)
            if s == 0:
                ax.set_title(f"epsilon = {eps}")
            if i == 0:
                ax.set_ylabel(f"H · {space.replace('_', ' ')}")
    save(fig, "H_boxplots.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    fig.suptitle("Clean vs PGD  |  spectral entropy score")
    labels = np.repeat([0, 1], n)
    for s, (space, ax) in enumerate(zip(SPACES, axes)):
        for i, eps in enumerate(epsilons):
            score = np.concatenate((entropy[:, 0, s], entropy[:, 2 * i + 2, s]))
            fpr, tpr, _ = roc_curve(labels, score)
            auc = roc_auc_score(labels, score)
            ax.plot(fpr, tpr, label=f"{eps}  ·  AUC {auc:.3f}")
        ax.plot((0, 1), (0, 1), color=COLORS["clean"], ls="--", lw=1)
        ax.set(title=space.replace("_", " "), xlabel="False positive rate", ylabel="True positive rate",
               xlim=(0, 1), ylim=(0, 1))
        ax.set_aspect("equal")
        ax.legend(loc="lower right")
    save(fig, "roc_clean_adv.png")

    ranks = np.unique(np.minimum(n - 1, (n * np.array([1 / 6, 1 / 2, 5 / 6])).astype(int)))
    representative = np.argsort(entropy[:, 0, 0], kind="stable")[ranks]
    fig, axes = plt.subplots(2, len(representative), figsize=(4 * len(representative), 7),
                             squeeze=False, sharey="row", layout="constrained")
    fig.suptitle("Singular value spectra  |  images ranked by clean projected H")
    token_indices = np.arange(1, TOKEN_COUNT + 1)
    for s, space in enumerate(SPACES):
        for k, image in enumerate(representative):
            ax = axes[s, k]
            clean = np.log(np.maximum(spectra[image, 0, s], 1e-12))
            ax.plot(token_indices, clean, color=COLORS["clean"], label="clean", lw=1.8)
            for i, eps in enumerate(epsilons):
                adv = np.log(np.maximum(spectra[image, 2 * i + 2, s], 1e-12))
                ax.plot(token_indices, adv, label=f"adv {eps}", lw=1.2, alpha=0.85)
            if s == 0:
                ax.set_title(paths[image].stem.removeprefix("COCO_val2014_"))
            if s == 1:
                ax.set_xlabel("Singular value index")
            if k == 0:
                ax.set_ylabel(f"log σ · {space.replace('_', ' ')}")
    axes[0, -1].legend(loc="upper right")
    save(fig, "singular_value_spectra.png")
    return representative


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("This experiment requires CUDA for float32 torch.linalg.svdvals.")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    paths = select_images(args.img_dir, args.n, args.seed)
    conditions = [("clean", Fraction(0))]
    for eps in args.eps_list:
        conditions.extend((("rnd", eps), ("adv", eps)))

    start = time.perf_counter()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    pending = out_dir / "pre_projector.part.npy"
    statistics, spectra, distances, norms, batch = collect(args, paths, device, conditions, pending)
    if not all(np.isfinite(data).all() for data in (statistics, spectra, distances, norms)):
        raise ValueError("Non-finite spectral or perturbation measurements")
    entropy = statistics[..., [ALL_METRICS.index(name) for name in ENTROPIES]]
    if (entropy < -1e-6).any() or (entropy > math.log(TOKEN_COUNT) + 1e-6).any():
        raise ValueError(f"Spectral entropy outside [0, ln({TOKEN_COUNT})]")

    summary, calibration, test = analyze(statistics, distances, norms, conditions, args.eps_list, args.seed)
    for check in summary["attack_check"]:
        print(f"Attack check eps={check['eps']} | adv mean cosine distance={check['adv_mean_cos_dist']:.6g} | "
              f"rnd={check['rnd_mean_cos_dist']:.6g} | adv > rnd on {check['adv_greater_fraction']:.0%}", flush=True)
    representatives = plot_results(out_dir, paths, statistics, spectra, args.eps_list)
    summary["run"] = {"model": MODEL_ID, "model_revision": MODEL_REVISION, "transformers": transformers.__version__,
                      "torch": torch.__version__, "device": str(device), "gpu": torch.cuda.get_device_name(device),
                      "seed": args.seed, "n": len(paths), "eps_list": [str(eps) for eps in args.eps_list],
                      "steps": STEPS, "alpha_over_eps": 0.25, "batch_size_requested": args.batch_size,
                      "batch_size_after_oom": batch, "image_dir": str(args.img_dir.resolve()),
                      "feature_layer": FEATURE_LAYER, "feature_select_strategy": "default", "tail_k": TAIL_K,
                      "calibration_indices": calibration.tolist(), "test_indices": test.tolist(),
                      "representative_images": [paths[i].relative_to(args.img_dir).as_posix() for i in representatives],
                      "elapsed_seconds": time.perf_counter() - start}
    pending.replace(out_dir / "pre_projector.npy")
    write_csv(out_dir / "per_image.csv", args.img_dir, paths, conditions, statistics, distances, norms, test)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_markdown(out_dir / "summary.md", summary)
    print(f"Outputs saved in {out_dir.resolve()}", flush=True)
    if not all(check["passed"] for check in summary["attack_check"]):
        raise RuntimeError("PGD failed the cosine-distance check. Inspect the saved diagnostics before continuing.")


if __name__ == "__main__":
    main()
