"""Extract and evaluate spectral detectors for LLaVA visual tokens."""

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict, dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time

import numpy as np


ROOT = Path(__file__).resolve().parent
MODEL_REVISION = "b234b804b114d9e37bb655e11cbbb5f5e971b7a9"
ANCHOR = "adv_eps4_s10_L-2"
DEFAULT_ATTACKS = tuple(f"adv_eps{e}_s10_L-2" for e in (2, 4, 8))
SHARED_STEPS = {f"adv_eps4_s{steps}_L-2": steps for steps in (5, 10, 20)}
PROXIES = ("grad_energy", "jpeg_bpp", "pix_std")
PAIR_NAMES = ("T1", "T2")
TAIL_K = (8, 16, 32, 64, 128)
REPEATS = 100
IMAGE_SIZE = 336
TOKENS = 576
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class Condition:
    name: str
    kind: str
    value: float = 0
    eps: int = 0
    steps: int = 0
    layer: int = -2
    parent: str = ""


def conditions():
    items = [Condition("clean", "clean")]
    items.extend(Condition(f"rnd_eps{e}", "rnd", eps=e) for e in (2, 4, 8))
    for e, steps, layer in [(e, 10, -2) for e in (1, 2, 4, 8, 16)] + [
        (4, steps, -2) for steps in (5, 20, 50)
    ] + [(4, 10, layer) for layer in (-8, -1)]:
        items.append(Condition(f"adv_eps{e}_s{steps}_L{layer}", "adv", eps=e, steps=steps, layer=layer))
    for e, parent in zip((2, 4, 8), DEFAULT_ATTACKS):
        items.append(Condition(f"adv_eps{e}_uint8", "uint8", eps=e, parent=parent))
        for quality in (90, 70):
            items.append(Condition(f"adv_eps{e}_jpeg{quality}", "jpeg", quality, eps=e, parent=parent))
    for kind, values in (("jpeg", (90, 70, 50, 30)), ("blur", (0.5, 1.0, 2.0)),
                         ("bright", (0.7, 1.3)), ("contrast", (0.7, 1.3)), ("resize", (0.75, 0.5))):
        items.extend(Condition(f"{kind}{value}", kind, value) for value in values)
    return {item.name: item for item in items}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("extract", "analyze", "all"), default="all")
    parser.add_argument("--img_dir", type=Path, default=ROOT / "data" / "images")
    parser.add_argument("--img_dir2", type=Path)
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--n2", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=Path, default=ROOT / "results_exp2")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--pair_features", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.n < 1 or args.n2 < 1 or args.batch_size < 1 or not 0 <= args.seed < 2**32:
        parser.error("Use n, n2 and batch_size >= 1, and 0 <= seed < 2**32.")
    if args.stage == "all" and args.n < 5:
        parser.error("GroupKFold analysis needs at least five main images.")
    return args


def atomic_write(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name, suffix=".part", delete=False) as handle:
        pending = Path(handle.name)
        try:
            writer(handle)
        except BaseException:
            handle.close()
            pending.unlink(missing_ok=True)
            raise
    try:
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, lambda handle: handle.write(
        (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    ))


def image_selection(directory, n, seed, reuse_exp1):
    directory = directory.resolve()
    if not directory.is_dir():
        raise ValueError(f"Image directory does not exist: {directory}")
    run_summary = ROOT / "results" / "summary.json"
    run_rows = ROOT / "results" / "per_image.csv"
    names = []
    origin = "seeded_shuffle"
    if reuse_exp1 and run_summary.is_file() and run_rows.is_file():
        run = json.loads(run_summary.read_text(encoding="utf-8"))["run"]
        if Path(run["image_dir"]).resolve() == directory and run["seed"] == seed:
            with run_rows.open(encoding="utf-8", newline="") as handle:
                names = [row["image"] for row in csv.DictReader(handle) if row["condition"] == "clean"]
            if len(names) >= n and all((directory / name).is_file() for name in names[:n]):
                origin = "exp1_per_image.csv"
    if origin == "seeded_shuffle":
        names = sorted(path.relative_to(directory).as_posix() for path in directory.rglob("*")
                       if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        random.Random(seed).shuffle(names)
    if len(names) < n:
        raise ValueError(f"Requested {n} images but found {len(names)} in {directory}")
    images = []
    for name in names[:n]:
        digest = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        key = hashlib.blake2b(f"{name}\0{digest}".encode(), digest_size=12).hexdigest()
        images.append({"image": name, "key": key, "sha256": digest})
    return {"directory": str(directory), "origin": origin, "images": images}


def build_manifest(args):
    items = conditions()
    primary = image_selection(args.img_dir, args.n, args.seed, reuse_exp1=True)
    primary["conditions"] = list(items)
    datasets = {"main": primary}
    if args.img_dir2:
        second = image_selection(args.img_dir2, args.n2, args.seed, reuse_exp1=False)
        # Identical files would violate the intended independent-domain evaluation.
        overlap = {image["sha256"] for image in primary["images"]} & {image["sha256"] for image in second["images"]}
        if overlap:
            raise ValueError(f"The selected datasets share {len(overlap)} identical images")
        second["conditions"] = ["clean", "rnd_eps4", *DEFAULT_ATTACKS, "jpeg70", "blur1.0"]
        datasets["second"] = second
    spec = {"version": 2, "model_revision": MODEL_REVISION, "seed": args.seed, "pair_features": args.pair_features,
            "float32_tf32_disabled": True, "deterministic_cuda": True,
            "pgd_initialization": "shared_unit_noise_per_image", "pgd_sdpa": "math",
            "conditions": {name: asdict(item) for name, item in items.items()}}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out_dir / "cache"
    cache_dir.mkdir(exist_ok=True)
    spec_path = cache_dir / "spec.json"
    if spec_path.exists() and spec != json.loads(spec_path.read_text(encoding="utf-8")):
        raise ValueError("Cache settings differ. Use another --out_dir for a different seed or pair setting.")
    if not spec_path.exists():
        write_json(spec_path, spec)
    manifest = {"spec": spec, "datasets": datasets}
    write_json(args.out_dir / "selection.json", manifest)
    for dataset, info in datasets.items():
        filename = "image_list.txt" if dataset == "main" else "image_list2.txt"
        image_list = "\n".join(item["image"] for item in info["images"]) + "\n"
        atomic_write(args.out_dir / filename, lambda handle: handle.write(image_list.encode("utf-8")))
    return manifest


def cache_path(root, dataset, image, condition):
    return root / "cache" / f"{dataset}_{image['key']}_{condition}.npz"


def image_rng(torch, seed, image, condition):
    key = f"{seed}\0{image['key']}\0{condition}".encode()
    value = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")
    return torch.Generator(device="cpu").manual_seed(value)


class Vision:
    def __init__(self, device):
        # Suppress bytecode writes for the read-only experiment 1 imports.
        sys.dont_write_bytecode = True
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from torchvision.transforms import InterpolationMode, functional as TV
        from PIL import Image
        from exp1_spectral_entropy import (
            check_official_features, cosine_distance, load_pixels, load_vision, patch_features, pgd,
        )

        self.torch = torch
        self.sdpa_kernel = sdpa_kernel
        self.math_backend = SDPBackend.MATH
        self.TV = TV
        self.bilinear = InterpolationMode.BILINEAR
        self.Image = Image
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("Extraction requires a CUDA device for float32 torch.linalg.svdvals.")
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.model, self.core, self.processor, self.mean, self.std = load_vision(self.device)
        self.clip = getattr(self.core.vision_tower, "vision_model", self.core.vision_tower)
        self.exp1_patch = patch_features
        self.exp1_pgd = pgd
        self.exp1_check = check_official_features
        self.load_pixels = load_pixels
        self.cosine_distance = cosine_distance

    def load(self, paths):
        return self.load_pixels(paths, self.processor, self.device)

    def check(self, path):
        x = self.load([path])
        self.exp1_check(self.model, self.core, self.clip, x, self.mean, self.std)
        with self.torch.no_grad():
            all_layers = self.core.vision_tower((x - self.mean) / self.std, output_hidden_states=True).hidden_states
            for layer in (-8, -1):
                self.torch.testing.assert_close(self.patch(x, layer), all_layers[layer][:, 1:])
        print("Attack target layers -8 and -1 match the official vision tower.", flush=True)

    def patch(self, pixels, layer=-2):
        normalized = (pixels - self.mean) / self.std
        if layer == -2:
            return self.exp1_patch(self.clip, normalized)
        import inspect

        layers = self.clip.encoder.layers
        count = len(layers) + 1 + layer
        masks = {"attention_mask": None}
        if "causal_attention_mask" in inspect.signature(layers[0].forward).parameters:
            masks["causal_attention_mask"] = None
        hidden = self.clip.pre_layrnorm(self.clip.embeddings(normalized))
        for block in list(layers)[:count]:
            result = block(hidden, **masks)
            hidden = result[0] if isinstance(result, tuple) else result
        return hidden[:, 1:]

    def project(self, pixels):
        return self.core.multi_modal_projector(self.patch(pixels))

    def attack_initial(self, shape, rows, seed):
        torch = self.torch
        return torch.stack([torch.empty(shape, dtype=torch.float32).uniform_(
            -1, 1, generator=image_rng(torch, seed, row, "pgd_unit_init")
        ) for row in rows]).to(self.device)

    def attack(self, clean, reference, rows, seed, condition):
        epsilon = condition.eps / 255
        initial = self.attack_initial(clean.shape[1:], rows, seed)
        if condition.steps == 10 and condition.layer == -2:
            adv = self.exp1_pgd(self.clip, clean, reference, self.mean, self.std, epsilon, initial)
        else:
            alpha = epsilon / (10 if condition.steps == 50 else 4)
            adv = self.attack_steps(clean, reference, initial, epsilon, alpha, condition.layer,
                                    (condition.steps,))[condition.steps]
        self.validate_pgd(clean, adv, epsilon)
        return adv

    def attack_steps(self, clean, reference, initial, epsilon, alpha, layer, stops):
        # Same ascent and box projection as exp1. Share exact prefixes when only the step count varies.
        torch = self.torch
        lower = (clean - epsilon).clamp_min(0)
        upper = (clean + epsilon).clamp_max(1)
        adv = (clean + epsilon * initial).clamp(0, 1)
        states = {}
        for step in range(1, max(stops) + 1):
            adv.requires_grad_(True)
            objective = self.cosine_distance(reference, self.patch(adv, layer)).sum()
            gradient, = torch.autograd.grad(objective, adv)
            with torch.no_grad():
                adv = (adv + alpha * gradient.sign()).clamp(min=lower, max=upper)
            if step in stops:
                # The next iteration sets requires_grad on its live state.
                states[step] = adv.detach()
        return states

    @staticmethod
    def validate_pgd(clean, adv, epsilon):
        if ((adv - clean).abs().max() > epsilon + 2e-7).item():
            raise ValueError(f"PGD exceeded its L-infinity bound for epsilon={epsilon}")

    def random_sign(self, clean, rows, seed, epsilon):
        torch = self.torch
        signs = torch.stack([torch.randint(0, 2, clean.shape[1:], dtype=torch.int8,
                            generator=image_rng(torch, seed, row, f"rnd_eps{epsilon}")) for row in rows])
        return (clean + (epsilon / 255) * (2 * signs.to(self.device) - 1)).clamp(0, 1)

    def quantize(self, pixels):
        return (pixels.mul(255).round().to(self.torch.uint8).permute(0, 2, 3, 1).contiguous().cpu().numpy())

    def unpack_uint8(self, arrays):
        return self.torch.as_tensor(arrays, device=self.device).permute(0, 3, 1, 2).float().div_(255)

    def jpeg(self, arrays, quality, *, decode):
        results = []
        for array in arrays:
            with io.BytesIO() as stream:
                self.Image.fromarray(array).save(stream, format="JPEG", quality=quality)
                if decode:
                    stream.seek(0)
                    with self.Image.open(stream) as image:
                        results.append(np.array(image.convert("RGB")))
                else:
                    results.append(stream.tell() / (IMAGE_SIZE * IMAGE_SIZE))
        return self.unpack_uint8(np.stack(results)) if decode else np.asarray(results, dtype=np.float32)

    def transform(self, pixels, kind, value):
        if kind == "blur":
            kernel = 2 * math.ceil(3 * value) + 1
            return self.TV.gaussian_blur(pixels, [kernel, kernel], [value, value]).clamp(0, 1)
        if kind == "resize":
            size = round(value * IMAGE_SIZE)
            small = self.TV.resize(pixels, [size, size], self.bilinear, antialias=True)
            return self.TV.resize(small, [IMAGE_SIZE, IMAGE_SIZE], self.bilinear, antialias=True).clamp(0, 1)
        if kind == "bright":
            return (pixels * value).clamp(0, 1)
        if kind == "contrast":
            mean = pixels.mean(dim=(1, 2, 3), keepdim=True)
            return (mean + value * (pixels - mean)).clamp(0, 1)
        return self.jpeg(self.quantize(pixels), int(value), decode=True)

    def measure(self, pixels, projected, clean_z, pair_features):
        torch = self.torch
        with torch.no_grad():
            sigma = torch.linalg.svdvals(projected.float()).cpu().numpy()
            grad = ((pixels[:, :, :, 1:] - pixels[:, :, :, :-1]).abs().mean(dim=(1, 2, 3)) +
                    (pixels[:, :, 1:, :] - pixels[:, :, :-1, :]).abs().mean(dim=(1, 2, 3))) / 2
            values = {"sigma": sigma, "grad_energy": grad.cpu().numpy(),
                      "jpeg_bpp": self.jpeg(self.quantize(pixels), 75, decode=False),
                      "pix_std": pixels.flatten(1).std(dim=1, correction=0).cpu().numpy(),
                      "mean_cos_dist": self.cosine_distance(clean_z, projected).cpu().numpy()}
            if pair_features:
                for label, kind, value in (("T1", "blur", 1.0), ("T2", "resize", 0.5)):
                    transformed = self.project(self.transform(pixels, kind, value))
                    values[f"sigma_{label}"] = torch.linalg.svdvals(transformed.float()).cpu().numpy()
                    values[f"pair_cos_{label}"] = self.cosine_distance(projected, transformed).cpu().numpy()
        for key, data in values.items():
            if not np.isfinite(data).all():
                raise ValueError(f"Non-finite feature: {key}")
            if key.startswith("sigma") and (data.dtype != np.float32 or data.shape != (len(pixels), TOKENS)
                                             or (data < 0).any() or (data[:, 0] <= 0).any()):
                raise ValueError(f"Invalid singular values: {key}, shape={data.shape}, dtype={data.dtype}")
            if "cos" in key and ((data < -1e-6).any() or (data > 2 + 1e-6).any()):
                raise ValueError(f"Cosine distance out of range: {key}")
        return values


def extract_batch(vision, args, dataset, base, rows, names):
    torch = vision.torch
    files = {name: [cache_path(args.out_dir, dataset, row, name) for row in rows] for name in names}
    missing = {name: [i for i, path in enumerate(paths) if not path.is_file()] for name, paths in files.items()}
    if not any(missing.values()):
        return 0
    by_name = conditions()
    children = defaultdict(list)
    for name in names:
        if by_name[name].parent:
            children[by_name[name].parent].append(name)
    pixels = vision.load([base / row["image"] for row in rows])
    with torch.no_grad():
        clean = vision.project(pixels)
        rnd_reference = {}
        for epsilon in (1, 16):
            name = f"adv_eps{epsilon}_s10_L-2"
            if missing.get(name):
                indices = missing[name]
                rnd = vision.random_sign(pixels[indices], [rows[i] for i in indices], args.seed, epsilon)
                rnd_reference[name] = vision.cosine_distance(clean[indices], vision.project(rnd)).cpu().numpy()

    stored_uint8 = {}
    references = {}
    shared_indices = sorted({i for name in SHARED_STEPS for i in missing.get(name, [])})
    shared_row = {i: j for j, i in enumerate(shared_indices)}
    shared = None
    count = 0
    for name in names:
        indices = missing[name]
        if not indices:
            continue
        condition = by_name[name]
        is_source = name in children
        source = pixels[indices]
        quantized = None
        selected = [rows[i] for i in indices]
        if condition.kind == "adv":
            with vision.sdpa_kernel(vision.math_backend):
                if condition.layer not in references:
                    with torch.no_grad():
                        references[condition.layer] = vision.patch(pixels, condition.layer)
                if name in SHARED_STEPS and dataset == "main":
                    if shared is None:
                        initial = vision.attack_initial(pixels.shape[1:], [rows[i] for i in shared_indices], args.seed)
                        stops = tuple(steps for key, steps in SHARED_STEPS.items() if missing.get(key))
                        shared = vision.attack_steps(pixels[shared_indices], references[-2][shared_indices], initial,
                                                    4 / 255, 1 / 255, -2, stops)
                    adv = shared[SHARED_STEPS[name]][[shared_row[i] for i in indices]]
                    vision.validate_pgd(source, adv, condition.eps / 255)
                    source = adv
                else:
                    source = vision.attack(source, references[condition.layer][indices], selected, args.seed, condition)
            if is_source:
                quantized = vision.quantize(source)
                stored_uint8.update({(name, i): q for i, q in zip(indices, quantized)})
        elif condition.parent:
            arrays = []
            for i in indices:
                key = (condition.parent, i)
                if key not in stored_uint8:
                    with np.load(files[condition.parent][i], allow_pickle=False) as existing:
                        stored_uint8[key] = existing["uint8_source"]
                arrays.append(stored_uint8[key])
            uint8 = np.stack(arrays)
            source = (vision.unpack_uint8(uint8) if condition.kind == "uint8"
                      else vision.jpeg(uint8, int(condition.value), decode=True))
        elif condition.kind == "rnd":
            source = vision.random_sign(source, selected, args.seed, condition.eps)
        elif condition.kind != "clean":
            source = vision.transform(source, condition.kind, condition.value)
        with torch.no_grad():
            projected = clean[indices] if name == "clean" else vision.project(source)
            values = vision.measure(source, projected, clean[indices], args.pair_features)
            if name == "clean":
                values["mean_cos_dist"].fill(0)
            if quantized is not None:
                values["uint8_source"] = quantized
            if name in rnd_reference:
                values["aux_rnd_cos_dist"] = rnd_reference[name]
        for j, i in enumerate(indices):
            record = {key: value[j] for key, value in values.items()}
            atomic_write(files[name][i], lambda handle: np.savez(handle, **record))
            count += 1
    return count


def extract(args):
    manifest = build_manifest(args)
    first_missing = next(((info, row) for dataset, info in manifest["datasets"].items() for row in info["images"]
                          if any(not cache_path(args.out_dir, dataset, row, name).is_file()
                                 for name in info["conditions"])), None)
    if first_missing is None:
        print("Extraction already complete. All selected cache entries reused.", flush=True)
        return
    start = time.perf_counter()
    vision = Vision(args.device)
    first_info, first_row = first_missing
    vision.check(Path(first_info["directory"]) / first_row["image"])
    batch_size = args.batch_size
    for dataset, info in manifest["datasets"].items():
        images = info["images"]
        base = Path(info["directory"])
        offset, written = 0, 0
        names = info["conditions"]
        dataset_start = time.perf_counter()
        while offset < len(images):
            size = min(batch_size, len(images) - offset, 10 - offset % 10)
            try:
                written += extract_batch(vision, args, dataset, base, images[offset:offset + size], names)
            except vision.torch.OutOfMemoryError as error:
                if size == 1:
                    raise
                error.__traceback__ = None
                vision.torch.cuda.empty_cache()
                batch_size = max(1, size // 2)
                print(f"CUDA OOM, retrying with batch_size={batch_size}; committed cache files remain.", flush=True)
                continue
            offset += size
            if offset % 10 == 0 or offset == len(images):
                print(f"{dataset} {offset}/{len(images)} images | new records {written} | "
                      f"{time.perf_counter() - dataset_start:.1f} s", flush=True)
    print(f"Extraction complete in {time.perf_counter() - start:.1f} s (including model load).", flush=True)


def main():
    args = parse_args()
    if args.stage in ("extract", "all"):
        extract(args)
    if args.stage in ("analyze", "all"):
        from exp2_analysis import analyze

        analyze(args.out_dir)


if __name__ == "__main__":
    # Let the analysis module share this module's definitions when invoked as a file.
    sys.modules.setdefault("exp2_detector", sys.modules[__name__])
    main()
