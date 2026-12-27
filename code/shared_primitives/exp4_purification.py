"""Run the prespecified visual purification experiment, with per-case caches."""

import argparse
import csv
import json
import logging
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np

from exp3_fastv_robustness import (ROOT, REVISION, StreamedLlava, atomic, selection,
                                   write_json, write_text)


LOG = logging.getLogger("exp4")
BASE = ("clean", "rnd_eps4", "adv_eps2", "adv_eps4", "adv_eps8")
JPEG = {"adv_eps2_jpeg90": ("adv_eps2", 90), "adv_eps4_jpeg90": ("adv_eps4", 90),
        "adv_eps4_jpeg70": ("adv_eps4", 70), "adv_eps8_jpeg70": ("adv_eps8", 70)}
CONDITIONS = (*BASE, *JPEG)
DEV_CONDITIONS = ("clean", "adv_eps2", "adv_eps4", "adv_eps8", "adv_eps4_jpeg70")
IMAGE_P = {"P_blur0.5": ("blur", 0.5), "P_blur1.0": ("blur", 1.0), "P_blur2.0": ("blur", 2.0),
           "P_resize0.75": ("resize", 0.75), "P_resize0.5": ("resize", 0.5),
           "P_jpeg75": ("jpeg", 75), "P_jpeg50": ("jpeg", 50)}
RANKS = {**{f"P_lr_k{k}": k for k in (16, 32, 64, 128, 256)}, "P_lr_e0.99": .99, "P_lr_e0.999": .999}
PURIFIERS = ("P_none", *IMAGE_P, *RANKS, "P_fsmooth")
FORCED = ("P_jpeg75", "P_blur1.0")
PRIORITY1_CONDITIONS = ("clean", "adv_eps2", "adv_eps4", "adv_eps8")
METHODS = ("full", "fastv0.5", "fastv0.75")
EXP2_NAMES = {"clean": "clean", "rnd_eps4": "rnd_eps4", **{f"adv_eps{e}": f"adv_eps{e}_s10_L-2" for e in (2, 4, 8)},
              **{name: name for name in JPEG}}
FEATURE_SHAPE = (576, 4096)
LIMIT_HOURS = 10


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("A", "B", "C", "D", "all"), default="all")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--img_dir", type=Path, default=ROOT / "data/images")
    p.add_argument("--pope_file", type=Path)
    p.add_argument("--out_dir", type=Path, default=ROOT / "results_exp4")
    p.add_argument("--model_dir", type=Path, default=ROOT / "data/llava-full")
    p.add_argument("--batch_size", type=int, default=6)
    p.add_argument("--smoke_only", action="store_true")
    args = p.parse_args()
    if not 0 <= args.seed < 2**32 or args.batch_size < 1:
        p.error("Use 0 <= seed < 2**32 and a positive decoder batch size")
    args.n = 300
    return args


def initialize(args):
    args.out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(args.out_dir / "log.txt", encoding="utf-8")])
    sys.dont_write_bytecode = True
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    manifest = selection(args)
    images = manifest["images"]
    random.Random(args.seed).shuffle(images)
    by_split = {"dev": images[:100], "test": images[100:]}
    for split, entries in by_split.items():
        for image in entries:
            image["split"] = split
    config = {"schema": 1, "model_revision": REVISION, "device": args.device, "seed": args.seed,
              "batch_size": args.batch_size, "images": [item["key"] for item in images]}
    flag = args.out_dir / "cache_spec.json"
    if flag.is_file() and json.loads(flag.read_text(encoding="utf-8")) != config:
        raise ValueError("Cache settings differ; use a fresh --out_dir for a different run")
    write_json(flag, config)
    write_json(args.out_dir / "split.json", {"seed": args.seed, "source": manifest["source"],
        "has_labels": manifest["has_labels"], **{k: [image["image"] for image in v] for k, v in by_split.items()}})
    write_json(args.out_dir / "manifest.json", manifest)
    return manifest, by_split


def gpu_preflight(args, wait=False):
    probe = ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"]
    index = int(args.device.partition(":")[2] or 0)
    deadline = time.monotonic() + 8 * 3600
    while True:
        entries = csv.reader(subprocess.run(probe, check=True, capture_output=True, text=True).stdout.splitlines())
        _, name, total, free = next(row for row in entries if int(row[0]) == index)
        total, free = int(total), int(free)
        LOG.info("GPU %s | total %d MiB | free %d MiB", name.strip(), total, free)
        # The exact layer-streamed LLaVA path fits this GPU at the validated working-memory floor.
        if free >= 5000 or not wait or time.monotonic() >= deadline:
            return free >= 5000
        LOG.info("Streaming working memory is occupied. Checking again in five minutes.")
        time.sleep(min(300, deadline - time.monotonic()))


class VisionStudy:
    pixels = StreamedLlava.pixels
    make_pixels = StreamedLlava.make_pixels

    def __init__(self, device):
        import torch
        from exp1_spectral_entropy import (load_vision, load_pixels, check_official_features, patch_features, pgd,
                                           cosine_distance)

        self.torch = torch
        self.device = torch.device(device)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.model, self.core, self.processor, self.mean, self.std = load_vision(self.device)
        self.clip = getattr(self.core.vision_tower, "vision_model", self.core.vision_tower)
        self.load_pixels, self.patch_features, self.pgd, self.cosine_distance = load_pixels, patch_features, pgd, cosine_distance
        self.check_official_features = check_official_features
        self.aug = transform_adapter(self)

    def check_shape(self, image):
        self.check_official_features(self.model, self.core, self.clip, self.pixels(image), self.mean, self.std)
        LOG.info("Actual visual feature shape %s", FEATURE_SHAPE)


def transform_adapter(engine):
    from PIL import Image
    from torchvision.transforms import InterpolationMode, functional
    from exp2_detector import Vision

    aug = Vision.__new__(Vision)
    aug.torch, aug.device, aug.Image, aug.TV, aug.bilinear = (engine.torch, engine.device, Image, functional,
                                                            InterpolationMode.BILINEAR)
    aug.exp1_patch, aug.exp1_pgd, aug.cosine_distance = engine.patch_features, engine.pgd, engine.cosine_distance
    aug.clip, aug.mean, aug.std, aug.core = engine.clip, engine.mean, engine.std, engine.core
    return aug


def check_pixels(pixels):
    if not pixels.isfinite().all().item() or pixels.min().item() < 0 or pixels.max().item() > 1:
        raise ValueError("Purification produced non-finite or out-of-range pixels")


def projected(engine, pixels):
    check_pixels(pixels)
    features = engine.patch_features(engine.clip, (pixels - engine.mean) / engine.std)
    matrix = engine.core.multi_modal_projector(features)
    if matrix.shape[1:] != FEATURE_SHAPE or not matrix.isfinite().all().item():
        raise ValueError(f"Unexpected or non-finite projected Z {tuple(matrix.shape)}")
    return matrix


def clocked(engine, call):
    engine.torch.cuda.synchronize(engine.device)
    begin = time.perf_counter()
    value = call()
    engine.torch.cuda.synchronize(engine.device)
    return value, (time.perf_counter() - begin) * 1000


def float_attacks(engine, args, image):
    dest = args.out_dir / "cache/attacks" / f"{image['image_key']}.npz"
    found, source = None, "regenerated_exp3_seed"
    if dest.is_file():
        with np.load(dest, allow_pickle=False) as data:
            found = {name: data[name] for name in BASE if name.startswith("adv")}
            source = str(data["source"].item())
    else:
        old = ROOT / "results_exp3/features" / (image["image_key"] + ".npz")
        if old.is_file():
            with np.load(old, allow_pickle=False) as data:
                if data["mode"].item() == "pixels":
                    found = {name: data[name] for name in BASE if name.startswith("adv")}
                    source = "exp3_float_pixels"
    with engine.torch.enable_grad():
        inputs, pre_clean = engine.make_pixels(image, args.seed, found)
    if not dest.is_file():
        payload = {name: value.cpu().numpy() for name, value in inputs.items() if name.startswith("adv")}
        atomic(dest, lambda handle: np.savez(handle, **payload, source=np.array(source)))
    return inputs, pre_clean, source


def received_pixels(engine, inputs):
    received = dict(inputs)
    for name, (base, quality) in JPEG.items():
        received[name] = engine.aug.transform(inputs[base], "jpeg", quality)
    return received


def truncated(basis, purifier):
    import torch

    u, s, vh = basis
    value = RANKS[purifier]
    if isinstance(value, int):
        rank = min(value, len(s))
    else:
        e = s.to(dtype=u.dtype).square().cumsum(0)
        rank = min(int(torch.searchsorted(e, e[-1] * value)) + 1, len(s))
    return (u[:, :rank] * s[:rank]) @ vh[:rank], rank


def feature_smooth(matrix):
    from torch.nn import functional as F

    grid = matrix.reshape(24, 24, -1).permute(2, 0, 1).unsqueeze(0)
    pad = F.pad(grid, (1, 1, 1, 1), mode="replicate")
    neighbours = pad[:, :, :-2, 1:-1] + pad[:, :, 2:, 1:-1] + pad[:, :, 1:-1, :-2] + pad[:, :, 1:-1, 2:]
    return (0.5 * grid + 0.125 * neighbours)[0].permute(1, 2, 0).reshape_as(matrix)


def detection_tail(s):
    energy = s.double().square()
    return float(1 - energy[:32].sum() / energy.sum())


def vision_file(root, image, condition):
    return root / "cache/vision" / image["image_key"] / f"{condition}.npz"


def read_vision(path, matrices=False):
    with np.load(path, allow_pickle=False) as item:
        metadata = json.loads(str(item["meta"].item()))
        return (metadata, item["z"], item["blur"]) if matrices else metadata


def compute_vision(engine, args, image, condition, pixels, reference, pre_clean, source, purifiers=PURIFIERS):
    torch = engine.torch
    with torch.no_grad():
        z = reference if condition == "clean" else projected(engine, pixels)[0]
        d = lambda current: float(engine.cosine_distance(reference, current))
        blur, blur_ms = clocked(engine, lambda: projected(engine, engine.aug.transform(pixels, "blur", 1.0))[0])
        s, tail_ms = clocked(engine, lambda: torch.linalg.svdvals(z.float()))
        basis, svd_ms = (clocked(engine, lambda: torch.linalg.svd(z.float(), full_matrices=False))
                         if any(p in RANKS for p in purifiers) else (None, 0.0))
        rows, reconstruct_error = {}, None
        if basis is not None:
            u, s_full, vh = basis
            reconstructed = (u * s_full) @ vh
            reconstruct_error = float((reconstructed - z).abs().max())
        for p in purifiers:
            rank = None
            cost = 0.0
            if p == "P_none":
                value = z
            elif p == "P_blur1.0":
                value, cost = blur, blur_ms
            elif p in IMAGE_P:
                value, cost = clocked(engine, lambda: projected(engine, engine.aug.transform(pixels, *IMAGE_P[p]))[0])
            elif p in RANKS:
                (value, rank), cost = clocked(engine, lambda: truncated(basis, p))
                cost += svd_ms
            else:
                value, cost = clocked(engine, lambda: feature_smooth(z))
            if not value.isfinite().all().item():
                raise ValueError(f"Non-finite purified Z at {condition}/{p}")
            rows[p] = dict(d_feat=0.0 if p == "P_none" and condition == "clean" else d(value),
                           purification_ms=cost, k=rank)
        pre_cos = float(engine.cosine_distance(pre_clean, engine.patch_features(engine.clip, (pixels - engine.mean) / engine.std)))
        meta = dict(image=image["image"], split=image["split"], condition=condition, attack_source=source, measurements=rows,
                    pair_cos_T1=float(engine.cosine_distance(z, blur)), tail_ratio32=detection_tail(s),
                    pair_detector_extra_ms=blur_ms, tail_detector_extra_ms=tail_ms, pre_cos_dist=pre_cos,
                    full_rank_max_abs=reconstruct_error)
        dest = vision_file(args.out_dir, image, condition)
        atomic(dest, lambda handle: np.savez(handle, z=z.cpu().numpy(), blur=blur.half().cpu().numpy(),
                                             meta=np.array(json.dumps(meta, allow_nan=False))))
        return meta


def run_a_image(engine, args, image):
    missing = [condition for condition in CONDITIONS if not vision_file(args.out_dir, image, condition).is_file()]
    if not missing:
        return False
    base, pre, source = float_attacks(engine, args, image)
    received = received_pixels(engine, base)
    with engine.torch.no_grad():
        clean = projected(engine, base["clean"])[0]
    for condition in missing:
        start = time.perf_counter()
        compute_vision(engine, args, image, condition, received[condition], clean, pre, source)
        LOG.info("A %s %s %0.2fs", image["image"], condition, time.perf_counter() - start)
    return True


def run_a(engine, args, images):
    completed = 0
    for i, image in enumerate(images, 1):
        start = time.perf_counter()
        try:
            new = run_a_image(engine, args, image)
            completed += 1
            if i % 10 == 0 or len(images) <= 5 or i == len(images):
                LOG.info("A images %d/%d | %s | %.2fs", i, len(images), "committed" if new else "cached", time.perf_counter() - start)
        except Exception:
            LOG.exception("A sample skipped: %s", image["image"])
            engine.torch.cuda.empty_cache()
    return completed


def prepared_cases(engine, args, image, cases, received=None):
    """Yield half-precision Z only for requested uncached language cases."""
    torch = engine.torch
    grouped = {}
    for condition, purifier in cases:
        grouped.setdefault(condition, []).append(purifier)
    with torch.no_grad():
        for condition, purifiers in grouped.items():
            _, base, blur = read_vision(vision_file(args.out_dir, image, condition), matrices=True)
            z = torch.from_numpy(base).to(engine.device)
            basis = torch.linalg.svd(z.float(), full_matrices=False) if any(p in RANKS for p in purifiers) else None
            for p in purifiers:
                if p == "P_none":
                    value = z
                elif p == "P_blur1.0":
                    value = torch.from_numpy(blur).to(engine.device)
                elif p in IMAGE_P:
                    if condition == "adv_eot_eps4":
                        path = args.out_dir / "cache/eot" / (image["image_key"] + ".npy")
                        pixels = torch.from_numpy(np.load(path, allow_pickle=False)).to(engine.device)
                    else:
                        if received is None:
                            inputs, _, _ = float_attacks(engine, args, image)
                            received = received_pixels(engine, inputs)
                        pixels = received[condition]
                    value = projected(engine, engine.aug.transform(pixels, *IMAGE_P[p]))[0]
                elif p in RANKS:
                    value, _ = truncated(basis, p)
                else:
                    value = feature_smooth(z)
                yield (condition, p), value.half()


def case_path(root, image, condition, purifier, method):
    return root / "cache/scores" / image["key"] / f"{condition}__{purifier}__{method}.json"


def update_status(root, **values):
    existing = root / "status.json"
    data = json.loads(existing.read_text(encoding="utf-8")) if existing.is_file() else {}
    data.update(values)
    write_json(existing, data)
    write_text(root / "status.txt", "\n".join(f"Part {p} · {data.get(p, '待处理')}" for p in "ABCD") + "\n")


def main():
    args = options()
    manifest, splits = initialize(args)
    gpu_preflight(args)
    if args.stage == "A" and args.smoke_only:
        engine = VisionStudy(args.device)
        engine.check_shape(splits["dev"][0])
        timing_file = args.out_dir / "A_smoke_timing.json"
        old = json.loads(timing_file.read_text(encoding="utf-8")) if timing_file.is_file() else {}
        start = time.perf_counter()
        count = run_a(engine, args, splits["dev"][:5])
        seconds = time.perf_counter() - start
        if old.get("n") == 0:
            seconds += old["seconds"]
        write_json(timing_file, {"n": count, "seconds": seconds})
        if count == 5:
            from exp4_checks import visual_checks, write_checks

            visual = visual_checks(engine, args, splits["dev"][:5])
            write_checks(args.out_dir, visual)
            if not visual["passes"]:
                update_status(args.out_dir, A="停止，视觉自检未通过。")
                return 2
        update_status(args.out_dir, A=f"部分完成，视觉冒烟 {count}/5 张。")
        return 0 if count == 5 else 2
    from exp4_workflow import run
    return run(args, manifest, splits)


if __name__ == "__main__":
    sys.modules.setdefault("exp4_purification", sys.modules[__name__])
    raise SystemExit(main())
