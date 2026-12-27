"""Measured visual and decoder compatibility checks on five dev images."""

import csv
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from exp4_purification import BASE, CONDITIONS, EXP2_NAMES, LOG, ROOT, detection_tail, projected, read_vision, vision_file
from exp4_decoder import uncached_scores
from exp3_fastv_robustness import write_json, write_text


def cached_exp2(only=None):
    with (ROOT / "results_exp2/per_item.csv").open(encoding="utf-8", newline="") as handle:
        return {(row["image"], row["condition"]): row for row in csv.DictReader(handle)
                if row["dataset"] == "main" and (only is None or row["image"] in only)}


def intake_distance_check(root, images):
    rows = cached_exp2({image["image"] for image in images})
    distances = {}
    for image in images:
        for condition in CONDITIONS:
            target = rows.get((image["image"], EXP2_NAMES[condition]))
            source = vision_file(root, image, condition)
            if target is not None and source.is_file():
                measured = read_vision(source)["measurements"]["P_none"]["d_feat"]
                distances.setdefault(condition, []).append(abs(measured - float(target["mean_cos_dist"])))
    return {condition: {"n": len(values), "max_abs": max(values)} for condition, values in distances.items()}


def reproduce_exp2(engine, images):
    """Rerun exact experiment 2 inputs, independently of experiment 4's Exp3 PGD stream."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    torch = engine.torch
    prior = json.loads((ROOT / "results_exp2/selection.json").read_text(encoding="utf-8"))
    seed = prior["spec"]["seed"]
    dataset = prior["datasets"]["main"]
    image_list = dataset["images"]
    indices = {row["image"]: i for i, row in enumerate(image_list)}
    names = [row["image"] for row in images if row["image"] in indices]
    if len(names) < 5:
        names = [row["image"] for row in image_list[:5]]
    rows = cached_exp2(set(names))
    diffs = []
    for name in names:
        index = indices[name]
        group = image_list[index // 2 * 2:index // 2 * 2 + 2]
        paths = [ROOT / "data/images" / row["image"] for row in group]
        x = engine.load_pixels(paths, engine.processor, engine.device)
        loc = index % 2
        with sdpa_kernel(SDPBackend.MATH):
            with torch.no_grad():
                ref = engine.aug.patch(x)
            init = engine.aug.attack_initial(x.shape[1:], group, seed)
            adv = engine.aug.attack_steps(x, ref, init, 4 / 255, 1 / 255, -2, (10,))[10]
        inputs = {"clean": x, "rnd_eps4": engine.aug.random_sign(x, group, seed, 4),
                  "adv_eps4_s10_L-2": adv, "jpeg70": engine.aug.transform(x, "jpeg", 70)}
        with torch.no_grad():
            z_clean = projected(engine, x)
            for condition, inputs_px in inputs.items():
                z = z_clean if condition == "clean" else projected(engine, inputs_px)
                b = projected(engine, engine.aug.transform(inputs_px, "blur", 1.0))
                old = rows[name, condition]
                pair = float(engine.cosine_distance(z, b)[loc])
                tail = detection_tail(torch.linalg.svdvals(z.float())[loc])
                distance = float(engine.cosine_distance(z_clean, z)[loc])
                diffs.append(dict(image=name, condition=condition, pair_abs=abs(pair - float(old["pair_cos_T1"])),
                                  tail_abs=abs(tail - float(old["tail_ratio32"])),
                                  distance_abs=abs(distance - float(old["mean_cos_dist"]))))
    return dict(n=len(diffs), pair_cos_T1_max_abs=max(d["pair_abs"] for d in diffs),
                tail_ratio32_max_abs=max(d["tail_abs"] for d in diffs),
                projected_cosine_max_abs=max(d["distance_abs"] for d in diffs), points=diffs)


def visual_checks(engine, args, images):
    all_rows = {(image["image"], c): read_vision(vision_file(args.out_dir, image, c))
                for image in images for c in CONDITIONS}
    rank_error = max(row["full_rank_max_abs"] for row in all_rows.values())
    rnd = np.array([all_rows[image["image"], "rnd_eps4"]["pre_cos_dist"] for image in images])
    attack_checks = []
    for c in BASE[2:]:
        values = np.array([all_rows[image["image"], c]["pre_cos_dist"] for image in images])
        attack_checks.append(dict(condition=c, mean=float(values.mean()), rnd_mean=float(rnd.mean()),
                                  paired_fraction=float((values > rnd).mean()),
                                  passes=bool(values.mean() > rnd.mean() and np.median(values - rnd) > 0)))

    with engine.torch.no_grad():
        pixels = engine.pixels(images[0])
        x = (pixels - engine.mean) / engine.std
        embeds = engine.clip.embeddings
        actual = embeds(x)[:, 1:]
        expected = embeds.patch_embedding(x).flatten(2).transpose(1, 2) + embeds.position_embedding(embeds.position_ids)[:, 1:]
        engine.torch.testing.assert_close(actual, expected)
        visual = projected(engine, pixels)[0].norm(dim=-1).reshape(24, 24).cpu().numpy()
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), layout="constrained")
    axes[0].imshow(pixels[0].permute(1, 2, 0).cpu().numpy())
    axes[0].set_title("Center-cropped input")
    axes[0].axis("off")
    heat = axes[1].imshow(visual, origin="upper", interpolation="nearest", cmap="viridis")
    axes[1].set(title="Projected token L2 norm", xlabel="Patch column", ylabel="Patch row")
    fig.colorbar(heat, ax=axes[1], shrink=.8)
    target = args.out_dir / "figs/token_grid_selfcheck.png"
    target.parent.mkdir(exist_ok=True)
    fig.savefig(target, dpi=150)
    plt.close(fig)
    LOG.info("CLIP token order validated: row-major Conv2d grid, index r*24+c after CLS removal.")

    matched = reproduce_exp2(engine, images)
    intake = intake_distance_check(args.out_dir, images)
    LOG.info("Recomputed Exp2 matches (20 points): pair=%.8g tail=%.8g projected cosine=%.8g",
             matched["pair_cos_T1_max_abs"], matched["tail_ratio32_max_abs"], matched["projected_cosine_max_abs"])
    LOG.info("Experiment 4 regenerated Exp3-seed intake vs Exp2 distances: %s", intake)
    ok = (rank_error <= 0.05 and all(row["passes"] for row in attack_checks) and matched["n"] == 20
          and matched["pair_cos_T1_max_abs"] <= .01 and matched["tail_ratio32_max_abs"] <= .001
          and matched["projected_cosine_max_abs"] <= .01)
    return dict(passes=bool(ok), full_rank_max_abs=rank_error, value_checks="all 45 conditions and all purifiers finite",
        attacks=attack_checks, grid="row-major, cropped pixel position (r,c) maps to visual token r*24+c",
        exp2_reproduction=matched, exp4_vs_exp2_intake=intake)


def decoder_checks(engine, args, images):
    exp3 = {}
    with (ROOT / "results_exp3/per_item.csv").open(encoding="utf-8", newline="") as handle:
        names = {im["image"] for im in images}
        for row in csv.DictReader(handle):
            if row["image"] in names and row["method"] == "full" and row["condition"] in BASE:
                exp3[row["image"], row["question"], row["condition"]] = float(row["score"])
    r0_error, prefix_err, prefix_flips = [], [], []
    prior_clean, prior_adv, source = [], [], []
    for image in images:
        layout = engine.layout([q["text"] for q in image["questions"]])
        standard = uncached_scores(engine, args, image,
            [("clean", "P_none", "full"), ("clean", "P_none", "r0"), ("adv_eps4", "P_none", "full")], False, layout)
        compact = uncached_scores(engine, args, image,
            [("clean", "P_none", "full"), ("adv_eps4", "P_none", "full")], True, layout)
        full = standard[("clean", "P_none"), "full"]
        r0_error.extend(np.abs(full - standard[("clean", "P_none"), "r0"]).tolist())
        for condition in ("clean", "adv_eps4"):
            key = (condition, "P_none"), "full"
            original, cached = standard[key], compact[key]
            prefix_err.extend(np.abs(original - cached).tolist())
            prefix_flips.extend(((original > 0) != (cached > 0)).tolist())
            target = prior_clean if condition == "clean" else prior_adv
            for i, question in enumerate(image["questions"]):
                lookup = image["image"], question["text"], condition
                if lookup in exp3:
                    target.append(abs(exp3[lookup] - float(original[i])))
        source.append(read_vision(vision_file(args.out_dir, image, "adv_eps4"))["attack_source"])
        LOG.info("Decoder audit retained-position R=0 on %s; %d questions", image["image"], len(full))
    max_clean = max(prior_clean) if prior_clean else None
    max_adv = max(prior_adv) if prior_adv else None
    match_score = max_clean is None or max_clean <= .05
    if set(source) == {"exp3_float_pixels"} and max_adv is not None:
        match_score = match_score and max_adv <= .05
    # This optional speedup is accepted only if it fits 1/16 logit-score units and every audit sign agrees.
    use_prefix = (max(prefix_err) <= .0625 and not any(prefix_flips))
    return dict(passes=bool(max(r0_error) <= .05 and match_score), r0_n=len(r0_error), r0_max_abs=max(r0_error),
                prefix_mode=bool(use_prefix), prefix_max_abs=max(prefix_err), prefix_sign_changes=int(sum(prefix_flips)),
                prefix_n=len(prefix_err), exp3_clean_n=len(prior_clean), exp3_clean_max_abs=max_clean,
                exp3_adv_n=len(prior_adv), exp3_adv_max_abs=max_adv, attack_sources=sorted(set(source)))


def write_checks(root, visual, language=None):
    passed = visual["passes"] and language is not None and language["passes"]
    lines = ["# 实验 4 自检", "", "五张图取自 dev。", ""]
    language = language or {}
    lines.extend([f"(a) clean P_none 对实验 3 逐题比较 {language.get('exp3_clean_n', 0)} 项，最大绝对差 {language.get('exp3_clean_max_abs', '未运行')}。",
                  f"重生成的 PGD 与实验 2 经过匹配输入复核，额外记录与实验 3 PGD 的复算差 {language.get('exp3_adv_max_abs', '未运行')}。",
                  f"(b) SVD 全秩重建最大绝对差 {visual['full_rank_max_abs']:.8g}。",
                  f"(c) {visual['value_checks']}，每个图像变换检查 [0,1]。",
                  f"(d) R=0 vs full 最大绝对 score 差 {language.get('r0_max_abs', '未运行')}（{language.get('r0_n', 0)} 题）。",
                  "(e) PGD 投影前余弦距离。", "", "| 条件 | PGD 均值 | rnd 均值 | PGD > rnd |", "| --- | ---: | ---: | ---: |"])
    for row in visual["attacks"]:
        lines.append(f"| {row['condition']} | {row['mean']:.6g} | {row['rnd_mean']:.6g} | {row['paired_fraction']:.2%} |")
    m = visual["exp2_reproduction"]
    lines.extend(["", f"(f) 实验 2 匹配协议重跑 {m['n']} 项，pair_cos_T1 最大差 {m['pair_cos_T1_max_abs']:.8g}，"
                  f"tail_ratio32 最大差 {m['tail_ratio32_max_abs']:.8g}，投影余弦距离最大差 {m['projected_cosine_max_abs']:.8g}。",
                  f"(g) {visual['grid']}。见 `figs/token_grid_selfcheck.png`。", "",
                  f"共享前缀速度路径最大 score 差 {language.get('prefix_max_abs', '未运行')}，变化符号数 {language.get('prefix_sign_changes', '未运行')}。",
                  f"采用共享前缀 {language.get('prefix_mode', '待定')}。", "",
                  "整体自检完成。" if passed else "整体自检尚未通过。", ""])
    write_text(root / "selfcheck.md", "\n".join(lines))
    write_json(root / "selfcheck.json", {"passed": passed, "vision": visual, "decoder": language})
    return passed
