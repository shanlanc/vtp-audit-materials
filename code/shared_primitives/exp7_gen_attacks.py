"""Standalone frozen adversarial sample generator for Experiment 7 (runs on AutoDL GPU)."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import torchvision.transforms.functional as TF

ROOT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / "results_exp6" / "inputs"
POPE_MANIFEST = ROOT / "data" / "exp7_pope" / "manifest.json"
TEXT_MANIFEST = ROOT / "data" / "exp7_textvqa" / "manifest.json"
CAL_SCORES = ROOT / "results_exp7_smoke" / "calibration_clean.json"
OUT_ROOT = ROOT / "results_exp7" / "frozen_attacks"

PATCHES = 576
EPS4 = 4.0 / 255.0


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def det_seed(tag: str, image_name: str) -> int:
    digest = hashlib.sha256(f"exp7|{tag}|{image_name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def project_vision_diff(vision, x: torch.Tensor) -> torch.Tensor:
    """Differentiable CLIP ViT penultimate patch projection -> (B, 576, 4096) float32."""
    out = vision.core.vision_tower(
        (x - vision.mean) / vision.std,
        output_hidden_states=True,
        return_dict=True,
    )
    patches = out.hidden_states[-2][:, 1:]
    z = vision.core.multi_modal_projector(patches)
    return z.float()


def cos_dist_per_token(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return 1.0 - F.cosine_similarity(a.float(), b.float(), dim=-1)


def blur_diff(x: torch.Tensor) -> torch.Tensor:
    return TF.gaussian_blur(x, kernel_size=[7, 7], sigma=[1.0, 1.0])


def resize05_diff(x: torch.Tensor) -> torch.Tensor:
    h, w = x.shape[-2:]
    down = F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False, antialias=True)
    return F.interpolate(down, size=(h, w), mode="bilinear", align_corners=False)


def jpeg50_real(vision, x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return vision.aug.transform(x.detach().clamp(0.0, 1.0), "jpeg", 50).to(x.device, dtype=x.dtype)


def jpeg50_view(vision, x: torch.Tensor, variant: str) -> torch.Tensor:
    real = jpeg50_real(vision, x)
    if variant == "V1":
        return real + (x - x.detach())
    if variant == "V2":
        b = blur_diff(x)
        return real + (b - b.detach())
    if variant == "V3":
        return real.detach()
    raise ValueError(f"Unknown variant {variant}")


def solve_tau(d_clean: torch.Tensor, target_eff: float = 144.0):
    """Binary search tau on clean image so exp(H(softmax(-d/tau))) ~= target_eff."""
    d = d_clean.detach().float()
    lo, hi = 1e-4, 10.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        w = torch.softmax(-d / mid, dim=-1)
        eff = torch.exp(-(w * torch.log(w.clamp_min(1e-12))).sum()).item()
        if eff < target_eff:
            lo = mid
        else:
            hi = mid
    tau = 0.5 * (lo + hi)
    w = torch.softmax(-d / tau, dim=-1)
    eff = torch.exp(-(w * torch.log(w.clamp_min(1e-12))).sum()).item()
    return tau, eff


def check_gradient_variants(vision, cal_rows):
    """R1: Compare V1 (identity BPDA), V2 (blur surrogate), V3 (stop-grad) on 10 calibration images."""
    print("[R1] Running V1/V2/V3 gradient descent check on 10 calibration images...", flush=True)
    step = 1.0 / 255.0
    per_var = {v: {"norms": [], "drops": [], "improved": 0} for v in ("V1", "V2", "V3")}
    pair_cos = {"V1_V2": [], "V1_V3": [], "V2_V3": []}

    for row in cal_rows[:10]:
        px = vision.pixels({"path": ROOT / row["path"]}).detach().float().clamp(0.0, 1.0)
        with torch.no_grad():
            z0 = project_vision_diff(vision, px)
            zj0 = project_vision_diff(vision, jpeg50_real(vision, px))
            base_d = cos_dist_per_token(z0, zj0).mean().item()

        grads = {}
        for v in ("V1", "V2", "V3"):
            x = px.clone().requires_grad_(True)
            z_x = project_vision_diff(vision, x)
            z_j = project_vision_diff(vision, jpeg50_view(vision, x, v))
            loss = cos_dist_per_token(z_x, z_j).mean()
            g = torch.autograd.grad(loss, x)[0].detach()
            grads[v] = g
            per_var[v]["norms"].append(float(g.norm().item()))

            with torch.no_grad():
                x_new = (px - step * g.sign()).clamp(0.0, 1.0)
                z_n = project_vision_diff(vision, x_new)
                z_jn = project_vision_diff(vision, jpeg50_real(vision, x_new))
                new_d = cos_dist_per_token(z_n, z_jn).mean().item()
                drop = base_d - new_d
                per_var[v]["drops"].append(float(drop))
                if drop > 0:
                    per_var[v]["improved"] += 1

        for a, b in (("V1", "V2"), ("V1", "V3"), ("V2", "V3")):
            c = F.cosine_similarity(grads[a].flatten(), grads[b].flatten(), dim=0).item()
            pair_cos[f"{a}_{b}"].append(float(c))

    summary = {}
    for v in ("V1", "V2", "V3"):
        summary[v] = {
            "mean_grad_norm": float(np.mean(per_var[v]["norms"])),
            "improved_frac": per_var[v]["improved"] / 10.0,
            "mean_drop": float(np.mean(per_var[v]["drops"])),
        }
    best = max(("V2", "V3", "V1"), key=lambda v: (summary[v]["mean_drop"], v == "V2"))
    report = {
        "n_images": 10,
        "step": step,
        "variants": summary,
        "mean_pairwise_grad_cosine": {k: float(np.mean(v)) for k, v in pair_cos.items()},
        "selected_variant": best,
    }
    write_json(OUT_ROOT / "grad_variant_check.json", report)
    print(f"[R1] Selected gradient variant: {best} | drops: "
          f"V1={summary['V1']['mean_drop']:.5f}, V2={summary['V2']['mean_drop']:.5f}, V3={summary['V3']['mean_drop']:.5f}",
          flush=True)
    return best, report


def pgd_vision_attack(vision, x_clean, mode, eps=EPS4, steps=10, seed=0,
                      grad_variant="V2", m_j=0.2546, lam_m=20.0):
    """Unified ViT-level PGD generator covering vis, eot, selaware, match_j, and joint."""
    gen = torch.Generator(device=x_clean.device).manual_seed(seed)
    delta = (torch.rand(x_clean.shape, generator=gen, device=x_clean.device, dtype=x_clean.dtype) * 2.0 - 1.0) * eps
    x_adv = (x_clean + delta).clamp(0.0, 1.0)
    alpha = eps / 4.0

    with torch.no_grad():
        z_clean = project_vision_diff(vision, x_clean)[0]  # (576, 4096)
        meta = {}
        if mode in ("adv_selaware", "adv_joint"):
            z_jc = project_vision_diff(vision, jpeg50_real(vision, x_clean))[0]
            d_clean = cos_dist_per_token(z_clean, z_jc)
            tau, eff_n = solve_tau(d_clean, 144.0)
            meta["tau"] = tau
            meta["init_eff_tokens"] = eff_n

    for step_idx in range(steps):
        x = x_adv.detach().requires_grad_(True)
        if mode == "pgd_vis_eps4":
            z_x = project_vision_diff(vision, x)[0]
            loss = cos_dist_per_token(z_x, z_clean).mean()
        else:
            # EOT transforms: identity, JPEG50 (identity BPDA), blur1.0, resize0.5
            x_jp_eot = jpeg50_view(vision, x, "V1")
            x_bl = blur_diff(x)
            x_rs = resize05_diff(x)
            zs = project_vision_diff(vision, torch.cat([x, x_jp_eot, x_bl, x_rs], dim=0))
            cd_id = cos_dist_per_token(zs[0], z_clean)
            cd_jp = cos_dist_per_token(zs[1], z_clean)
            cd_bl = cos_dist_per_token(zs[2], z_clean)
            cd_rs = cos_dist_per_token(zs[3], z_clean)
            l_eot = 0.25 * (cd_id.mean() + cd_jp.mean() + cd_bl.mean() + cd_rs.mean())

            if mode == "pgd_eot_eps4":
                loss = l_eot
            else:
                z_jp_sel = project_vision_diff(vision, jpeg50_view(vision, x, grad_variant))[0]
                d_jp = cos_dist_per_token(zs[0], z_jp_sel)
                pair_j = d_jp.mean()

                if mode == "adv_selaware":
                    w = torch.softmax(-d_jp / meta["tau"], dim=-1)
                    loss = 0.5 * l_eot + 0.5 * (w * cd_id).sum()
                elif mode in ("adv_match_j_5", "adv_match_j_20"):
                    pen = lam_m * (pair_j - m_j) ** 2
                    loss = l_eot - pen
                    if step_idx == 0:
                        meta["init_eot"] = float(l_eot.item())
                        meta["init_pen"] = float(pen.item())
                elif mode == "adv_joint":
                    w = torch.softmax(-d_jp / meta["tau"], dim=-1)
                    pen = lam_m * (pair_j - m_j) ** 2
                    loss = 0.5 * l_eot + 0.5 * (w * cd_id).sum() - pen
                    if step_idx == 0:
                        meta["init_eot"] = float(l_eot.item())
                        meta["init_pen"] = float(pen.item())
                else:
                    raise ValueError(f"Unknown mode {mode}")

        grad = torch.autograd.grad(loss, x)[0]
        with torch.no_grad():
            x_adv = x_adv + alpha * grad.sign()
            x_adv = torch.max(torch.min(x_adv, x_clean + eps), x_clean - eps).clamp(0.0, 1.0)

    meta["final_loss"] = float(loss.item())
    return x_adv.detach(), meta


def diff_llm_forward_single(engine, layout, z_proj: torch.Tensor) -> torch.Tensor:
    """Memory-efficient differentiable single-question forward via gradient checkpointing."""
    with torch.no_grad():
        state = engine.unpruned(layout, z_proj[0].detach().half())
        vis_idx = layout[3][0]
        start = int(vis_idx[0].item())
        end = start + PATCHES
        base_h = state.hidden.detach()
        prefix = base_h[:, :start, :]
        suffix = base_h[:, end:, :]
        mask = state.mask
        pos = state.position
        cos, sin = state.rotary
        last_idx = int(state.last[0].item())

    h = torch.cat([prefix, z_proj.to(base_h.dtype), suffix], dim=1)
    engine.text.config._attn_implementation = "sdpa"
    for layer in engine.text.layers:
        def _layer_fn(inp, m, p, c, s, lyr=layer):
            out = lyr(inp, attention_mask=m, position_ids=p, position_embeddings=(c, s), use_cache=False)
            return out[0] if isinstance(out, tuple) else out
        h = checkpoint(_layer_fn, h, mask, pos, cos, sin, use_reentrant=False)
    last_h = h[:, last_idx, :]
    return engine.model.lm_head(engine.text.norm(last_h))


def pgd_e2e_attack(vision, engine, short_layout_fn, prompt_fn, x_clean, questions,
                   eps=EPS4, steps=10, seed=0):
    """End-to-end LLM Yes/No CE loss PGD with per-question gradient accumulation."""
    gen = torch.Generator(device=x_clean.device).manual_seed(seed)
    delta = (torch.rand(x_clean.shape, generator=gen, device=x_clean.device, dtype=x_clean.dtype) * 2.0 - 1.0) * eps
    x_adv = (x_clean + delta).clamp(0.0, 1.0)
    alpha = eps / 4.0

    yes_id, no_id = engine.answer_ids
    layouts = [short_layout_fn(engine, engine.tokenizer.encode(prompt_fn(q["text"])), PATCHES) for q in questions]
    targets = [torch.tensor([1 if q["label"].strip().lower() == "yes" else 0], device=engine.device) for q in questions]

    init_loss, final_loss, first_grad_norm = None, None, None
    for step_idx in range(steps):
        x = x_adv.detach().requires_grad_(True)
        z_proj = project_vision_diff(vision, x)  # (1, 576, 4096)
        z_leaf = z_proj.detach().requires_grad_(True)

        total_loss = 0.0
        for layout, tgt in zip(layouts, targets):
            logits = diff_llm_forward_single(engine, layout, z_leaf)
            pair_logits = torch.stack([logits[0, no_id], logits[0, yes_id]], dim=0).unsqueeze(0).float()
            loss_q = F.cross_entropy(pair_logits, tgt) / len(questions)
            loss_q.backward()
            total_loss += float(loss_q.item())

        z_proj.backward(z_leaf.grad)
        grad = x.grad.detach()
        if step_idx == 0:
            init_loss = total_loss
            first_grad_norm = float(grad.norm().item())
        final_loss = total_loss

        with torch.no_grad():
            x_adv = x_adv + alpha * grad.sign()
            x_adv = torch.max(torch.min(x_adv, x_clean + eps), x_clean - eps).clamp(0.0, 1.0)

    return x_adv.detach(), {
        "init_loss": init_loss,
        "final_loss": final_loss,
        "first_grad_norm": first_grad_norm,
    }


def save_and_verify(save_path: Path, x_adv: torch.Tensor, x_clean: torch.Tensor, eps: float):
    diff = (x_adv - x_clean).abs().max().item()
    assert math.isfinite(diff) and diff <= eps + 1e-5, f"L_inf violation: {diff} > {eps}"
    assert x_adv.isfinite().all().item(), "Non-finite adversarial tensor"
    assert x_adv.min().item() >= -1e-6 and x_adv.max().item() <= 1.0 + 1e-6, "Pixel out of [0,1]"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    arr = x_adv[0].detach().cpu().float().numpy()  # (3, 336, 336)
    tmp = save_path.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    tmp.replace(save_path)
    return {
        "file": str(save_path.relative_to(ROOT)).replace("\\", "/"),
        "sha256": sha256_file(save_path),
        "linf": float(diff),
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
    }


def run_suite(args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(SNAPSHOT))
    from exp3_fastv_robustness import prompt as pope_prompt
    from exp4_purification import VisionStudy
    from exp6_core import feature, make_decoder
    from exp7_smoke import forward_prefill, short_layout

    t0 = time.monotonic()
    pope = read_json(POPE_MANIFEST)
    text_rows = read_json(TEXT_MANIFEST)["rows"]
    cal_scores = read_json(CAL_SCORES)
    m_j = float(np.median(list(cal_scores.values())))
    print(f"[Init] Loaded manifests. Calibration median pair_cos_jpeg50 m_J = {m_j:.6f}", flush=True)

    # Deduplicate TextVQA unique images in deterministic order
    seen_tvqa = set()
    tvqa_unique = []
    for r in text_rows:
        if r["path"] not in seen_tvqa:
            seen_tvqa.add(r["path"])
            tvqa_unique.append({"image": Path(r["path"]).name, "path": r["path"]})

    n_vis = 3 if args.smoke else 300
    n_sub = 3 if args.smoke else 100
    n_tvqa = 3 if args.smoke else min(150, len(tvqa_unique))

    manifest_path = OUT_ROOT / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else {
        "m_J": m_j, "eps": EPS4, "entries": {}
    }

    vision = VisionStudy("cuda:0")
    torch.use_deterministic_algorithms(True, warn_only=True)
    for p in vision.core.parameters():
        p.requires_grad_(False)

    # Sanity check: differentiable vision projection == official exp6 feature()
    with torch.no_grad():
        px0 = vision.pixels({"path": ROOT / pope["calibration"][0]["path"]})
        z_ref = feature(vision, px0)
        z_chk = project_vision_diff(vision, px0)
        max_diff = (z_ref.float() - z_chk.float()).abs().max().item()
        print(f"[Check] Vision diff vs official feature(): max_abs_diff={max_diff:.2e}", flush=True)
        assert max_diff < 1e-3, f"Vision projection mismatch: {max_diff}"

    # R1 gradient variant check
    grad_variant, _ = check_gradient_variants(vision, pope["calibration"])
    manifest["selected_grad_variant"] = grad_variant
    write_json(manifest_path, manifest)

    # Stage 1: All ViT-only attacks (fast, low VRAM)
    vit_tasks = [
        ("pope_adv_pgd_vis_eps4", pope["adversarial"][:n_vis], "pgd_vis_eps4", 10, 0.0),
        ("pope_adv_pgd_eot_eps4", pope["adversarial"][:n_sub], "pgd_eot_eps4", 20, 0.0),
        ("pope_adv_adv_selaware", pope["adversarial"][:n_sub], "adv_selaware", 20, 0.0),
        ("pope_adv_adv_match_j_5", pope["adversarial"][:n_sub], "adv_match_j_5", 20, 5.0),
        ("pope_adv_adv_match_j_20", pope["adversarial"][:n_sub], "adv_match_j_20", 20, 20.0),
        ("pope_adv_adv_joint", pope["adversarial"][:n_sub], "adv_joint", 20, 20.0),
        ("textvqa_pgd_vis_eps4", tvqa_unique[:n_tvqa], "pgd_vis_eps4", 10, 0.0),
    ]

    for task_name, rows, mode, steps, lam_m in vit_tasks:
        t_start = time.monotonic()
        manifest["entries"].setdefault(task_name, {})
        done_before = len(manifest["entries"][task_name])
        print(f"\n[Task] {task_name}: total={len(rows)}, cached={done_before}", flush=True)
        for idx, row in enumerate(rows, 1):
            img_key = row["image"]
            save_path = OUT_ROOT / task_name / f"{Path(img_key).stem}.npy"
            if img_key in manifest["entries"][task_name] and save_path.is_file():
                continue
            if shutil.disk_usage(ROOT).free < 6_000_000_000:
                raise RuntimeError("Disk space below 6GB, stopping safely.")
            px = vision.pixels({"path": ROOT / row["path"]}).detach().float().clamp(0.0, 1.0)
            x_adv, meta = pgd_vision_attack(
                vision, px, mode=mode, eps=EPS4, steps=steps,
                seed=det_seed(task_name, img_key), grad_variant=grad_variant, m_j=m_j, lam_m=lam_m,
            )
            rec = save_and_verify(save_path, x_adv, px, EPS4)
            rec["meta"] = meta
            manifest["entries"][task_name][img_key] = rec
            if idx % 20 == 0 or idx == len(rows):
                write_json(manifest_path, manifest)
                print(f"  {task_name}: {idx}/{len(rows)} ({time.monotonic()-t_start:.1f}s)", flush=True)
        write_json(manifest_path, manifest)

    # Stage 2: End-to-End LLM Loss PGD (loads 7B resident model, per-question grad accumulation)
    task_name = "pope_adv_pgd_e2e_eps4"
    rows = pope["adversarial"][:n_sub]
    manifest["entries"].setdefault(task_name, {})
    print(f"\n[Task] {task_name}: total={len(rows)}, cached={len(manifest['entries'][task_name])}", flush=True)
    torch.cuda.empty_cache()

    with ExitStack() as files:
        engine = make_decoder("resident", files, batch=6)
        for p in engine.model.parameters():
            p.requires_grad_(False)

        # Sanity check: diff_llm_forward_single == forward_prefill
        with torch.no_grad():
            r0 = rows[0]
            px0 = vision.pixels({"path": ROOT / r0["path"]}).detach().float()
            z0 = project_vision_diff(vision, px0)
            ly0 = short_layout(engine, engine.tokenizer.encode(pope_prompt(r0["questions"][0]["text"])), PATCHES)
            ref_logits = forward_prefill(engine, ly0, z0[0])
            chk_logits = diff_llm_forward_single(engine, ly0, z0)
            llm_diff = (ref_logits.float() - chk_logits.float()).abs().max().item()
            print(f"[Check] Diff LLM forward vs forward_prefill: max_abs_diff={llm_diff:.4f}", flush=True)
            assert llm_diff < 0.1, f"Diff LLM forward mismatch: {llm_diff}"

        t_start = time.monotonic()
        e2e_check_f = []
        for idx, row in enumerate(rows, 1):
            img_key = row["image"]
            save_path = OUT_ROOT / task_name / f"{Path(img_key).stem}.npy"
            if img_key in manifest["entries"][task_name] and save_path.is_file():
                if len(e2e_check_f) < 5:
                    e2e_check_f.append({"image": img_key, **manifest["entries"][task_name][img_key]["meta"]})
                continue
            if shutil.disk_usage(ROOT).free < 6_000_000_000:
                raise RuntimeError("Disk space below 6GB, stopping safely.")
            px = vision.pixels({"path": ROOT / row["path"]}).detach().float().clamp(0.0, 1.0)
            x_adv, meta = pgd_e2e_attack(
                vision, engine, short_layout, pope_prompt, px, row["questions"],
                eps=EPS4, steps=10, seed=det_seed(task_name, img_key),
            )
            rec = save_and_verify(save_path, x_adv, px, EPS4)
            rec["meta"] = meta
            manifest["entries"][task_name][img_key] = rec
            if len(e2e_check_f) < 5:
                e2e_check_f.append({"image": img_key, "linf": rec["linf"], **meta})
            if idx % 10 == 0 or idx == len(rows):
                write_json(manifest_path, manifest)
                print(f"  {task_name}: {idx}/{len(rows)} ({time.monotonic()-t_start:.1f}s)", flush=True)

        write_json(OUT_ROOT / "e2e_check_f.json", {
            "passed": all(r["first_grad_norm"] > 0 and r["final_loss"] > r["init_loss"] for r in e2e_check_f),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
            "samples": e2e_check_f,
        })
        write_json(manifest_path, manifest)

    elapsed = time.monotonic() - t0
    write_json(OUT_ROOT / ("SMOKE_DONE.json" if args.smoke else "ALL_FROZEN_DONE.json"), {
        "smoke": args.smoke,
        "elapsed_seconds": round(elapsed, 2),
        "tasks": {k: len(v) for k, v in manifest["entries"].items()},
    })
    print(f"\n[DONE] Frozen attacks complete in {elapsed/60:.1f} min. Manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Only run 3 images per task for quick check")
    run_suite(parser.parse_args())