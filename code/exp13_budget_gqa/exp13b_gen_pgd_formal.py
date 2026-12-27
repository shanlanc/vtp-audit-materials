#!/usr/bin/env python3
"""Exp13-B Gate 5 Stage 2: Generate & freeze pgd_vis_eps4 on 300 formal GQA images (envs/vlm).

Loads ONLY the exact FP32 historical CLIP ViT-L/14-336 vision_tower + multi_modal_projector
outside inference_mode (autograd-safe, matches exp7_gen_attacks.py & Resident bit-for-bit).
  - Uniform random init in [-eps, eps], eps=4/255, alpha=eps/4=1/255, steps=10
  - Loss = mean(1 - cosine_similarity(z_x, z_clean, dim=-1)), L_inf clipped to [0, 1]
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch
import torch.nn.functional as F
from transformers import CLIPImageProcessor, LlavaConfig, LlavaForConditionalGeneration

ROOT = Path("./")
LLAVA = ROOT / "data" / "llava-full"
PATCH = ROOT / "results_exp6" / "inputs" / "data" / "llava-vision"
COHORT_PATH = ROOT / "data" / "gqa_exp13" / "cohort_gqa_exp13.json"
OUT_ROOT = ROOT / "data" / "gqa_exp13" / "frozen_attacks" / "pgd_vis_eps4"
MANIFEST_PATH = OUT_ROOT / "pgd_manifest.json"
PROGRESS_PATH = ROOT / "runs" / "exp13b_gqa" / "progress_pgd_gen.json"
EPS4 = 4.0 / 255.0
EPS_LIMIT = EPS4 + 1e-6


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def det_seed(img_id: str) -> int:
    digest = hashlib.sha256(f"exp13b|gqa_pgd_vis_eps4|{img_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def load_fp32_vision(device: torch.device):
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    cfg = LlavaConfig.from_pretrained(LLAVA, local_files_only=True)
    with torch.device("meta"):
        full = LlavaForConditionalGeneration(cfg)
    vision_cls = type(full.model.vision_tower)
    proj_cls = type(full.model.multi_modal_projector)
    has_vm = hasattr(full.model.vision_tower, "vision_model")
    del full

    vision_prefix = "vision_tower." if has_vm else "vision_tower.vision_model."
    weights = load_file(PATCH / "model.safetensors")
    with torch.device("meta"):
        vision = vision_cls(cfg.vision_config)
        projector = proj_cls(cfg)
    vision.load_state_dict(
        {k.removeprefix(vision_prefix): v.clone() for k, v in weights.items() if k.startswith(vision_prefix)},
        strict=True,
        assign=True,
    )
    projector.load_state_dict(
        {k.removeprefix("multi_modal_projector."): v.clone() for k, v in weights.items() if k.startswith("multi_modal_projector.")},
        strict=True,
        assign=True,
    )
    clip_inner = getattr(vision, "vision_model", vision)
    if clip_inner.embeddings.position_ids.is_meta:
        clip_inner.embeddings.position_ids = torch.arange(clip_inner.embeddings.num_positions, device="cpu").reshape(1, -1)
    vision = vision.eval().requires_grad_(False).to(device=device, dtype=torch.float32)
    projector = projector.eval().requires_grad_(False).to(device=device, dtype=torch.float32)
    processor = CLIPImageProcessor.from_pretrained(PATCH, local_files_only=True)
    mean = torch.tensor(processor.image_mean, device=device, dtype=torch.float32).reshape(1, 3, 1, 1)
    std = torch.tensor(processor.image_std, device=device, dtype=torch.float32).reshape(1, 3, 1, 1)
    return vision, projector, processor, mean, std


def project_vision_diff(vision, projector, mean, std, x: torch.Tensor) -> torch.Tensor:
    out = vision((x - mean) / std, output_hidden_states=True, return_dict=True)
    patches = out.hidden_states[-2][:, 1:]
    return projector(patches).float()


def pgd_vis_attack(vision, projector, mean, std, x_clean: torch.Tensor, seed: int, eps: float = EPS4, steps: int = 10):
    gen = torch.Generator(device=x_clean.device).manual_seed(seed)
    delta = (torch.rand(x_clean.shape, generator=gen, device=x_clean.device, dtype=x_clean.dtype) * 2.0 - 1.0) * eps
    x_adv = (x_clean + delta).clamp(0.0, 1.0)
    alpha = eps / 4.0
    with torch.no_grad():
        z_clean = project_vision_diff(vision, projector, mean, std, x_clean)[0]
    for _ in range(steps):
        x = x_adv.detach().requires_grad_(True)
        z_x = project_vision_diff(vision, projector, mean, std, x)[0]
        loss = (1.0 - F.cosine_similarity(z_x, z_clean, dim=-1)).mean()
        grad = torch.autograd.grad(loss, x)[0]
        with torch.no_grad():
            x_adv = x_adv + alpha * grad.sign()
            x_adv = torch.max(torch.min(x_adv, x_clean + eps), x_clean - eps).clamp(0.0, 1.0)
    return x_adv.detach(), float(loss.item())


def main() -> int:
    formal = json.loads(COHORT_PATH.read_text(encoding="utf-8"))["formal"]
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)

    mf = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.is_file() else {
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "config": {"mode": "pgd_vis_eps4", "eps": EPS4, "alpha": EPS4 / 4.0, "steps": 10, "loss": "1 - cos_sim(z_x, z_clean)"},
        "entries": {},
    }

    device = torch.device("cuda:0")
    vision, projector, processor, mean, std = load_fp32_vision(device)
    print("[PGD-GQA] FP32 historical vision + projector loaded cleanly (autograd-safe)", flush=True)

    t0 = time.time()
    for idx, item in enumerate(formal, 1):
        img_id = item["image"]
        out_p = OUT_ROOT / f"{img_id}.npy"
        if img_id in mf["entries"] and out_p.is_file():
            continue
        with Image.open(item["path"]) as im:
            x_clean = processor.preprocess([im.convert("RGB")], do_normalize=False, return_tensors="pt").pixel_values
        x_clean = x_clean.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
        x_adv, final_loss = pgd_vis_attack(vision, projector, mean, std, x_clean, seed=det_seed(img_id))
        linf = float((x_adv - x_clean).abs().max().item())
        assert linf <= EPS_LIMIT, f"PGD L_inf exceeded on {img_id}: {linf}"
        arr = x_adv[0].cpu().numpy().astype(np.float32)
        assert arr.shape == (3, 336, 336) and np.isfinite(arr).all()
        np.save(out_p, arr)
        mf["entries"][img_id] = {
            "file": f"{img_id}.npy",
            "sha256": sha256_file(out_p),
            "linf": linf,
            "final_loss": round(final_loss, 5),
        }
        if idx % 20 == 0 or idx == len(formal):
            MANIFEST_PATH.write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")
            el = time.time() - t0
            PROGRESS_PATH.write_text(json.dumps({
                "stage": "gqa_pgd_gen", "done": idx, "total": len(formal),
                "elapsed_sec": round(el, 1),
                "updated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            }, indent=2) + "\n", encoding="utf-8")
            print(f"[PGD-GQA] {idx}/{len(formal)} done ({el:.1f}s)", flush=True)

    mf["max_linf"] = max(v["linf"] for v in mf["entries"].values())
    mf["n_images"] = len(mf["entries"])
    MANIFEST_PATH.write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")
    print(f"[PGD-GQA] ALL {mf['n_images']} DONE! max_linf={mf['max_linf']:.8f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
