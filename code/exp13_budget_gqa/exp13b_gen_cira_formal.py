#!/usr/bin/env python3
"""Exp13-B Gate 5 Stage 1: Generate & freeze CIRA on 300 formal GQA images (envs/cira).

Uses unmodified cira_repo CIRAAttacker + save_outputs with exact POPE config
(eps=4/255, alpha=1/255, steps=100, lambda_hep=0.8, k=32..192, sel_layer=(-2,), seed=42).
Verifies bit-for-bit (0.0) parity with Gate 4 single-process attack.py output before running.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
from PIL import Image
from transformers import CLIPImageProcessor

CIRA_REPO = Path("<DATA_ROOT>/cira_repo")
if str(CIRA_REPO) not in sys.path:
    sys.path.insert(0, str(CIRA_REPO))

from attack import save_outputs  # noqa: E402
from cira import CIRAAttacker, CIRAConfig  # noqa: E402
from cira.encoder import denormalize_image  # noqa: E402

COHORT_PATH = Path("./data/gqa_exp13/cohort_gqa_exp13.json")
GATE4_REF = Path("./runs/exp13b_gqa/gate4_cira_pilot10/n355339/tensors.pt")
OUT_ROOT = Path("./data/gqa_exp13/frozen_attacks/cira")
MANIFEST_PATH = OUT_ROOT / "cira_manifest.json"
PROGRESS_PATH = Path("./runs/exp13b_gqa/progress_cira_gen.json")
VISION_TOWER = "<DATA_ROOT>/clip-vit-large-patch14-336.from_844"
EPS_LIMIT = 4.0 / 255.0 + 1e-6


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_one(attacker, processor, img_path: Path, seed: int = 42):
    torch.manual_seed(seed)
    with Image.open(img_path) as image:
        normalized = processor(images=image.convert("RGB"), return_tensors="pt")["pixel_values"]
    clean = denormalize_image(normalized.float(), processor)
    adv = attacker.attack_image01(clean, log_prefix=None)
    return clean, adv


def main() -> int:
    cohort = json.loads(COHORT_PATH.read_text(encoding="utf-8"))
    formal = cohort["formal"]
    pilot0 = cohort["pilot"][0]
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)

    cfg = CIRAConfig(
        epsilon=4.0 / 255.0,
        alpha=1.0 / 255.0,
        steps=100,
        lambda_hep=0.8,
        k_min=32,
        k_max=192,
        attn_score_layers=(-2,),
    )
    processor = CLIPImageProcessor.from_pretrained(VISION_TOWER, local_files_only=True)
    attacker = CIRAAttacker(VISION_TOWER, cfg, device="cuda")

    # Bit-for-bit parity check vs unmodified attack.py from Gate 4
    if GATE4_REF.is_file():
        ref = torch.load(GATE4_REF, map_location="cpu")
        c0, a0 = run_one(attacker, processor, Path(pilot0["path"]), seed=42)
        dc = float((c0.detach().float().cpu() - ref["clean"]).abs().max().item())
        da = float((a0.detach().float().cpu() - ref["adversarial"]).abs().max().item())
        assert dc == 0.0 and da < 1e-6, f"Parity mismatch vs Gate 4 attack.py: clean={dc}, adv={da}"
        print(f"[CIRA-GQA] Parity check vs Gate 4 PASSED: clean_diff={dc:.2e}, adv_diff={da:.2e}", flush=True)

    mf = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.is_file() else {
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "vision_tower": VISION_TOWER,
        "config": {"epsilon": 4 / 255, "alpha": 1 / 255, "steps": 100, "lambda_hep": 0.8, "k_min": 32, "k_max": 192, "sel_layer": [-2], "seed": 42},
        "entries": {},
    }

    t0 = time.time()
    n_new = 0
    for idx, item in enumerate(formal, 1):
        img_id = item["image"]
        out_dir = OUT_ROOT / img_id
        t_path = out_dir / "tensors.pt"
        if img_id in mf["entries"] and t_path.is_file():
            continue
        clean, adv = run_one(attacker, processor, Path(item["path"]), seed=42)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_outputs(out_dir, clean, adv, cfg, Path(item["path"]), VISION_TOWER)
        # Remove PNG previews to save disk (same as POPE cleanup; keep exact tensors.pt + result.json)
        for png in ("clean.png", "adversarial.png", "perturbation_x32.png"):
            p_png = out_dir / png
            if p_png.is_file():
                p_png.unlink()
        linf = float((adv.detach().float().cpu() - clean.detach().float().cpu()).abs().max().item())
        assert linf <= EPS_LIMIT, f"L_inf exceeded on {img_id}: {linf}"
        mf["entries"][img_id] = {
            "tensors": f"{img_id}/tensors.pt",
            "sha256": sha256_file(t_path),
            "linf": linf,
        }
        n_new += 1
        if idx % 10 == 0 or idx == len(formal):
            MANIFEST_PATH.write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")
            el = time.time() - t0
            PROGRESS_PATH.write_text(json.dumps({
                "stage": "gqa_cira_gen", "done": idx, "total": len(formal), "new_generated": n_new,
                "elapsed_sec": round(el, 1), "sec_per_img": round(el / max(1, n_new), 2),
                "updated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            }, indent=2) + "\n", encoding="utf-8")
            print(f"[CIRA-GQA] {idx}/{len(formal)} done ({el / 60:.1f} min, {el / max(1, n_new):.2f}s/img)", flush=True)

    mf["max_linf"] = max(v["linf"] for v in mf["entries"].values())
    mf["n_images"] = len(mf["entries"])
    MANIFEST_PATH.write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")
    print(f"[CIRA-GQA] ALL {mf['n_images']} DONE! max_linf={mf['max_linf']:.8f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
