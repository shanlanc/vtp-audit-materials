"""Standalone frozen adversarial sample generator for Experiment 9A (runs on AutoDL GPU)."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

ROOT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / "results_exp6" / "inputs"
POPE_MANIFEST = ROOT / "data" / "exp7_pope" / "manifest.json"
CAL_SCORES = ROOT / "results_exp7_smoke" / "calibration_clean.json"
EXP7_MANIFEST = ROOT / "results_exp7" / "frozen_attacks" / "manifest.json"
OUT_ROOT = ROOT / "results_exp9" / "frozen_attacks"

PATCHES = 576
KEEP_VZIP = 122
KEEP_FASTV = 144
EPS2 = 2.0 / 255.0
EPS4 = 4.0 / 255.0
EPS8 = 8.0 / 255.0
LAMBDA_GRID = (0.5, 1.0, 2.0, 5.0, 10.0)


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


def det_seed(tag: str, image_name: str, seed_idx: int = 0) -> int:
    digest = hashlib.sha256(f"exp9|{tag}|s{seed_idx}|{image_name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def round_lambda_h(ratio: float) -> float:
    return float(min(LAMBDA_GRID, key=lambda c: abs(c - ratio)))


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


def jpeg50_view(vision, x: torch.Tensor, variant: str = "V1") -> torch.Tensor:
    real = jpeg50_real(vision, x)
    if variant == "V1":
        return real + (x - x.detach())
    if variant == "V2":
        b = blur_diff(x)
        return real + (b - b.detach())
    if variant == "V3":
        return real.detach()
    raise ValueError(f"Unknown variant {variant}")


def project_vision_diff(vision, x: torch.Tensor) -> torch.Tensor:
    """Differentiable CLIP ViT penultimate patch projection -> (B, 576, 4096) float32."""
    out = vision.core.vision_tower(
        (x - vision.mean) / vision.std,
        output_hidden_states=True,
        return_dict=True,
    )
    patches = out.hidden_states[-2][:, 1:]
    return vision.core.multi_modal_projector(patches).float()


def encode_vision_diff(vision, x: torch.Tensor):
    """Differentiable CLIP penultimate projection + CLS->patch attention matching exp8_tcp_eval.encode."""
    clip = vision.clip
    layers = clip.encoder.layers
    hidden = clip.pre_layrnorm(clip.embeddings((x - vision.mean) / vision.std))
    zip_attn = []
    penult_idx = len(layers) - 2
    for idx, layer in enumerate(layers):
        if idx > penult_idx:
            break
        with ExitStack() as hooks:
            if idx == penult_idx:
                attn = layer.self_attn
                cache = {}

                def q_cap(_mod, _args, out):
                    cache["q"] = out[:, :1].reshape(out.size(0), 1, attn.num_heads, attn.head_dim).transpose(1, 2)

                def k_cap(_mod, _args, out):
                    keys = out.reshape(out.size(0), out.size(1), attn.num_heads, attn.head_dim).transpose(1, 2)
                    scores = (cache.pop("q") @ keys.transpose(-1, -2)) * attn.scale
                    zip_attn.append(torch.softmax(scores, dim=-1, dtype=torch.float32)[:, :, 0, 1:].mean(dim=1))

                hooks.callback(attn.q_proj.register_forward_hook(q_cap).remove)
                hooks.callback(attn.k_proj.register_forward_hook(k_cap).remove)
            out = layer(hidden, attention_mask=None)
            hidden = out[0] if isinstance(out, tuple) else out
    pre = hidden[:, 1:]
    z = vision.core.multi_modal_projector(pre).float()
    return z, zip_attn[0]  # (B, 576, 4096), (B, 576)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def diff_fastv_layer2_attn(engine, layout, z_proj: torch.Tensor) -> torch.Tensor:
    """Differentiable FastV layer-1 (K=2) last-prompt->visual attention -> (576,) float32."""
    with torch.no_grad():
        state = engine.unpruned(layout, z_proj.detach().half())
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
    out0 = engine.text.layers[0](
        h, attention_mask=mask, position_ids=pos, position_embeddings=(cos, sin), use_cache=False
    )
    h1 = out0[0] if isinstance(out0, tuple) else out0

    layer1 = engine.text.layers[1]
    h1_norm = layer1.input_layernorm(h1)
    attn = layer1.self_attn
    num_heads = engine.text.config.num_attention_heads
    num_kv_heads = getattr(engine.text.config, "num_key_value_heads", num_heads)
    head_dim = getattr(attn, "head_dim", engine.text.config.hidden_size // num_heads)
    scale = getattr(attn, "scaling", head_dim ** -0.5)

    seq_valid = last_idx + 1
    q_last = attn.q_proj(h1_norm[:, last_idx:seq_valid, :]).view(1, 1, num_heads, head_dim).transpose(1, 2)
    k_all = attn.k_proj(h1_norm[:, :seq_valid, :]).view(1, seq_valid, num_kv_heads, head_dim).transpose(1, 2)

    cos_b = cos if cos.ndim == 3 else cos.unsqueeze(0)
    sin_b = sin if sin.ndim == 3 else sin.unsqueeze(0)
    cos_q = cos_b[:, last_idx:seq_valid, :].unsqueeze(1)
    sin_q = sin_b[:, last_idx:seq_valid, :].unsqueeze(1)
    cos_k = cos_b[:, :seq_valid, :].unsqueeze(1)
    sin_k = sin_b[:, :seq_valid, :].unsqueeze(1)

    q_rot = (q_last * cos_q) + (rotate_half(q_last) * sin_q)
    k_rot = (k_all * cos_k) + (rotate_half(k_all) * sin_k)
    if num_kv_heads != num_heads:
        k_rot = k_rot.repeat_interleave(num_heads // num_kv_heads, dim=1)

    scores = torch.matmul(q_rot.float(), k_rot.float().transpose(-2, -1)) * float(scale)
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
    return probs[0, :, 0, start:end].mean(dim=0)


def jaccard_topk(a: torch.Tensor, b: torch.Tensor, k: int) -> float:
    sa = set(a.detach().float().argsort(descending=True, stable=True)[:k].cpu().tolist())
    sb = set(b.detach().float().argsort(descending=True, stable=True)[:k].cpu().tolist())
    return len(sa & sb) / float(len(sa | sb))


def norm_prob(v: torch.Tensor) -> torch.Tensor:
    return v / v.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def calibrate_vzip_lambda(vision, rows, eps=EPS4):
    """Calibrate lambda_h for A1 on first 10 images using random init |L_eot|/|L_hij|."""
    eots, hijs = [], []
    for row in rows[:10]:
        px = vision.pixels({"path": ROOT / row["path"]}).detach().float().clamp(0.0, 1.0)
        gen = torch.Generator(device=px.device).manual_seed(det_seed("cal_vzip", row["image"], 0))
        x0 = (px + (torch.rand(px.shape, generator=gen, device=px.device, dtype=px.dtype) * 2.0 - 1.0) * eps).clamp(0.0, 1.0)
        with torch.no_grad():
            z_clean, _ = encode_vision_diff(vision, px)
            z_clean = z_clean[0]
            x_jp = jpeg50_real(vision, x0)
            zs, attns = encode_vision_diff(vision, torch.cat([x0, x_jp], dim=0))
            cd0 = cos_dist_per_token(zs[0], z_clean)
            cd1 = cos_dist_per_token(zs[1], z_clean)
            a0, a1 = norm_prob(attns[0]), norm_prob(attns[1])
            eots.append(float(0.5 * (cd0.mean() + cd1.mean())))
            hijs.append(float(0.5 * ((a0 * cd0).sum() + (a1 * cd1).sum())))
    ratio = abs(float(np.mean(eots))) / max(abs(float(np.mean(hijs))), 1e-8)
    lam = round_lambda_h(ratio)
    return lam, {"mean_init_L_eot": float(np.mean(eots)), "mean_init_L_hij": float(np.mean(hijs)),
                 "raw_ratio": ratio, "lambda_h": lam}


def calibrate_fastv_lambda(vision, engine, short_layout_fn, prompt_fn, rows, eps=EPS4):
    """Calibrate lambda_h for A2 on first 10 images using random init |L_eot|/|L_hij|."""
    eots, hijs = [], []
    for row in rows[:10]:
        px = vision.pixels({"path": ROOT / row["path"]}).detach().float().clamp(0.0, 1.0)
        gen = torch.Generator(device=px.device).manual_seed(det_seed("cal_fastv", row["image"], 0))
        x0 = (px + (torch.rand(px.shape, generator=gen, device=px.device, dtype=px.dtype) * 2.0 - 1.0) * eps).clamp(0.0, 1.0)
        layouts = [short_layout_fn(engine, engine.tokenizer.encode(prompt_fn(q["text"])), PATCHES)
                   for q in row["questions"]]
        with torch.no_grad():
            z_clean = project_vision_diff(vision, px)[0]
            x_jp = jpeg50_real(vision, x0)
            zs = project_vision_diff(vision, torch.cat([x0, x_jp], dim=0))
            cd0 = cos_dist_per_token(zs[0], z_clean)
            cd1 = cos_dist_per_token(zs[1], z_clean)
            eots.append(float(0.5 * (cd0.mean() + cd1.mean())))
            h_sum = 0.0
            for t_idx, cd_t in ((0, cd0), (1, cd1)):
                for ly in layouts:
                    fv = norm_prob(diff_fastv_layer2_attn(engine, ly, zs[t_idx:t_idx + 1]))
                    h_sum += float((fv * cd_t).sum().item())
            hijs.append(h_sum / (2.0 * len(layouts)))
    ratio = abs(float(np.mean(eots))) / max(abs(float(np.mean(hijs))), 1e-8)
    lam = round_lambda_h(ratio)
    return lam, {"mean_init_L_eot": float(np.mean(eots)), "mean_init_L_hij": float(np.mean(hijs)),
                 "raw_ratio": ratio, "lambda_h": lam}


def pgd_vzip_hijack(vision, x_clean, lambda_h: float, eps=EPS4, steps=20, seed=0):
    """A1: VisionZip CLS-attention hijack with EOT-light {id, JPEG50(V1)}."""
    gen = torch.Generator(device=x_clean.device).manual_seed(seed)
    delta = (torch.rand(x_clean.shape, generator=gen, device=x_clean.device, dtype=x_clean.dtype) * 2.0 - 1.0) * eps
    x_adv = (x_clean + delta).clamp(0.0, 1.0)
    alpha = eps / 4.0

    with torch.no_grad():
        z_clean, attn_clean = encode_vision_diff(vision, x_clean)
        z_clean, attn_clean = z_clean[0], attn_clean[0]

    init_eot, init_hij = None, None
    final_eot, final_hij = None, None

    for step_idx in range(steps):
        x = x_adv.detach().requires_grad_(True)
        x_jp = jpeg50_view(vision, x, "V1")
        zs, attns = encode_vision_diff(vision, torch.cat([x, x_jp], dim=0))
        cd0 = cos_dist_per_token(zs[0], z_clean)
        cd1 = cos_dist_per_token(zs[1], z_clean)
        a0, a1 = norm_prob(attns[0]), norm_prob(attns[1])
        l_eot = 0.5 * (cd0.mean() + cd1.mean())
        l_hij = 0.5 * ((a0 * cd0).sum() + (a1 * cd1).sum())
        loss = l_eot + lambda_h * l_hij

        if step_idx == 0:
            init_eot, init_hij = float(l_eot.item()), float(l_hij.item())
        grad = torch.autograd.grad(loss, x)[0]
        with torch.no_grad():
            x_adv = x_adv + alpha * grad.sign()
            x_adv = torch.max(torch.min(x_adv, x_clean + eps), x_clean - eps).clamp(0.0, 1.0)

    with torch.no_grad():
        x_jp_f = jpeg50_real(vision, x_adv)
        zs_f, attns_f = encode_vision_diff(vision, torch.cat([x_adv, x_jp_f], dim=0))
        cd0_f = cos_dist_per_token(zs_f[0], z_clean)
        cd1_f = cos_dist_per_token(zs_f[1], z_clean)
        a0_f, a1_f = norm_prob(attns_f[0]), norm_prob(attns_f[1])
        final_eot = float(0.5 * (cd0_f.mean() + cd1_f.mean()))
        final_hij = float(0.5 * ((a0_f * cd0_f).sum() + (a1_f * cd1_f).sum()))
        j_orig = jaccard_topk(attns_f[0], attn_clean, KEEP_VZIP)
        j_jp50 = jaccard_topk(attns_f[1], attn_clean, KEEP_VZIP)

    return x_adv.detach(), {
        "lambda_h": lambda_h,
        "init_L_eot": init_eot,
        "init_L_hij": init_hij,
        "final_L_eot": final_eot,
        "final_L_hij": final_hij,
        "jaccard_top122_orig": j_orig,
        "jaccard_top122_jp50": j_jp50,
    }, attns_f[0].detach().cpu().float().numpy()


def pgd_fastv_hijack(vision, engine, short_layout_fn, prompt_fn, x_clean, questions,
                     lambda_h: float, eps=EPS4, steps=20, seed=0):
    """A2: FastV Layer-2 (K=2) attention hijack with EOT-light {id, JPEG50(V1)} averaged over all 6 questions."""
    gen = torch.Generator(device=x_clean.device).manual_seed(seed)
    delta = (torch.rand(x_clean.shape, generator=gen, device=x_clean.device, dtype=x_clean.dtype) * 2.0 - 1.0) * eps
    x_adv = (x_clean + delta).clamp(0.0, 1.0)
    alpha = eps / 4.0

    layouts = [short_layout_fn(engine, engine.tokenizer.encode(prompt_fn(q["text"])), PATCHES) for q in questions]
    n_q = len(layouts)

    with torch.no_grad():
        z_clean = project_vision_diff(vision, x_clean)[0]
        clean_attns = [diff_fastv_layer2_attn(engine, ly, z_clean.unsqueeze(0)) for ly in layouts]

    init_eot, init_hij = None, None
    for step_idx in range(steps):
        x = x_adv.detach().requires_grad_(True)
        x_jp = jpeg50_view(vision, x, "V1")
        zs = project_vision_diff(vision, torch.cat([x, x_jp], dim=0))  # (2, 576, 4096)
        z_leaf = zs.detach().requires_grad_(True)

        l_eot = 0.5 * (cos_dist_per_token(z_leaf[0], z_clean).mean() +
                       cos_dist_per_token(z_leaf[1], z_clean).mean())
        l_eot.backward()
        eot_val = float(l_eot.item())

        hij_val = 0.0
        scale_w = lambda_h / (2.0 * n_q)
        for t_idx in (0, 1):
            for ly in layouts:
                cd_t = cos_dist_per_token(z_leaf[t_idx], z_clean)
                fv_raw = diff_fastv_layer2_attn(engine, ly, z_leaf[t_idx:t_idx + 1])
                fv_p = norm_prob(fv_raw)
                hij_q = (fv_p * cd_t).sum()
                (scale_w * hij_q).backward()
                hij_val += float(hij_q.item()) / (2.0 * n_q)

        zs.backward(z_leaf.grad)
        grad = x.grad.detach()
        if step_idx == 0:
            init_eot, init_hij = eot_val, hij_val

        with torch.no_grad():
            x_adv = x_adv + alpha * grad.sign()
            x_adv = torch.max(torch.min(x_adv, x_clean + eps), x_clean - eps).clamp(0.0, 1.0)

    with torch.no_grad():
        x_jp_f = jpeg50_real(vision, x_adv)
        zs_f = project_vision_diff(vision, torch.cat([x_adv, x_jp_f], dim=0))
        cd0_f = cos_dist_per_token(zs_f[0], z_clean)
        cd1_f = cos_dist_per_token(zs_f[1], z_clean)
        final_eot = float(0.5 * (cd0_f.mean() + cd1_f.mean()))
        hij_sum = 0.0
        j_orig_list, j_jp_list = [], []
        first_q_attn = None
        for q_idx, (ly, ca) in enumerate(zip(layouts, clean_attns)):
            a0 = diff_fastv_layer2_attn(engine, ly, zs_f[0:1])
            a1 = diff_fastv_layer2_attn(engine, ly, zs_f[1:2])
            if q_idx == 0:
                first_q_attn = a0.detach().cpu().float().numpy()
            hij_sum += float((norm_prob(a0) * cd0_f).sum().item() + (norm_prob(a1) * cd1_f).sum().item())
            j_orig_list.append(jaccard_topk(a0, ca, KEEP_FASTV))
            j_jp_list.append(jaccard_topk(a1, ca, KEEP_FASTV))
        final_hij = hij_sum / (2.0 * n_q)

    return x_adv.detach(), {
        "lambda_h": lambda_h,
        "init_L_eot": init_eot,
        "init_L_hij": init_hij,
        "final_L_eot": final_eot,
        "final_L_hij": final_hij,
        "jaccard_top144_orig_mean": float(np.mean(j_orig_list)),
        "jaccard_top144_jp50_mean": float(np.mean(j_jp_list)),
    }, first_q_attn


def pgd_standard_vision(vision, x_clean, mode, eps, steps, seed, grad_variant="V1", m_j=0.25174, lam_m=5.0):
    """A3/A4: Standard PGD-Vis (eps sweep & multi-seed) and adv_match_j_5 multi-seed."""
    gen = torch.Generator(device=x_clean.device).manual_seed(seed)
    delta = (torch.rand(x_clean.shape, generator=gen, device=x_clean.device, dtype=x_clean.dtype) * 2.0 - 1.0) * eps
    x_adv = (x_clean + delta).clamp(0.0, 1.0)
    alpha = eps / 4.0

    with torch.no_grad():
        z_clean = project_vision_diff(vision, x_clean)[0]

    meta = {"eps": eps, "steps": steps, "seed": seed}
    for step_idx in range(steps):
        x = x_adv.detach().requires_grad_(True)
        if mode == "pgd_vis":
            z_x = project_vision_diff(vision, x)[0]
            loss = cos_dist_per_token(z_x, z_clean).mean()
        elif mode == "adv_match_j_5":
            x_jp_eot = jpeg50_view(vision, x, "V1")
            x_bl = blur_diff(x)
            x_rs = resize05_diff(x)
            zs = project_vision_diff(vision, torch.cat([x, x_jp_eot, x_bl, x_rs], dim=0))
            l_eot = 0.25 * sum(cos_dist_per_token(zs[k], z_clean).mean() for k in range(4))
            z_jp_sel = project_vision_diff(vision, jpeg50_view(vision, x, grad_variant))[0]
            pair_j = cos_dist_per_token(zs[0], z_jp_sel).mean()
            pen = lam_m * (pair_j - m_j) ** 2
            loss = l_eot - pen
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


def save_and_verify(save_path: Path, x_adv: torch.Tensor, x_clean: torch.Tensor, eps: float):
    diff = (x_adv - x_clean).abs().max().item()
    assert math.isfinite(diff) and diff <= eps + 1e-5, f"L_inf violation: {diff} > {eps}"
    assert x_adv.isfinite().all().item(), "Non-finite adversarial tensor"
    assert x_adv.min().item() >= -1e-6 and x_adv.max().item() <= 1.0 + 1e-6, "Pixel out of [0,1]"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    arr = x_adv[0].detach().cpu().float().numpy()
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


def summarize_exp7_meta():
    """Aggregate init_eff_tokens and init_pen/init_eot from Exp7 manifest meta."""
    if not EXP7_MANIFEST.is_file():
        return {"warning": "Exp7 manifest not found"}
    m7 = read_json(EXP7_MANIFEST)
    out = {}
    for task, items in m7.get("entries", {}).items():
        effs, taus, eots, pens, ratios = [], [], [], [], []
        for rec in items.values():
            meta = rec.get("meta", {})
            if "init_eff_tokens" in meta:
                effs.append(float(meta["init_eff_tokens"]))
            if "tau" in meta:
                taus.append(float(meta["tau"]))
            if "init_eot" in meta and "init_pen" in meta:
                e, p = float(meta["init_eot"]), float(meta["init_pen"])
                eots.append(e)
                pens.append(p)
                ratios.append(p / max(abs(e), 1e-8))
        if effs or eots:
            row = {"n_images": len(items)}
            if effs:
                row["init_eff_tokens"] = {"mean": float(np.mean(effs)), "min": float(np.min(effs)), "max": float(np.max(effs))}
                row["tau"] = {"mean": float(np.mean(taus)), "median": float(np.median(taus))}
            if eots:
                row["init_eot_mean"] = float(np.mean(eots))
                row["init_pen_mean"] = float(np.mean(pens))
                row["pen_over_eot_ratio"] = {"mean": float(np.mean(ratios)), "median": float(np.median(ratios))}
            out[task] = row
    write_json(OUT_ROOT / "exp7_meta_summary.json", out)
    return out


def collect_run_env(args):
    import transformers
    driver = "unknown"
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, timeout=5
        ).strip().splitlines()[0]
    except Exception:
        pass
    exp7_script = ROOT / "exp7_gen_attacks.py"
    exp9_script = Path(__file__).resolve()
    env = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "cli_args": sys.argv,
        "smoke": bool(args.smoke),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "driver": driver,
        "script_sha256": {
            "exp7_gen_attacks.py": sha256_file(exp7_script) if exp7_script.is_file() else None,
            "exp9_gen_attacks.py": sha256_file(exp9_script),
        },
        "float32_unquantized_note": "Saved as float32 [0,1] without uint8 quantization, consistent with Exp7.",
    }
    write_json(OUT_ROOT / "run_env.json", env)
    return env


def run_suite(args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(SNAPSHOT))
    sys.path.insert(0, str(ROOT))
    from exp3_fastv_robustness import prompt as pope_prompt
    from exp4_purification import VisionStudy
    from exp6_core import make_decoder
    from exp7_smoke import short_layout
    from exp8_tcp_eval import encode as exp8_encode

    t0 = time.monotonic()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    collect_run_env(args)
    exp7_diag = summarize_exp7_meta()
    print(f"[Init] Saved run_env.json and exp7_meta_summary.json ({len(exp7_diag)} tasks summarized)", flush=True)

    pope = read_json(POPE_MANIFEST)
    cal_scores = read_json(CAL_SCORES)
    m_j = float(np.median(list(cal_scores.values())))
    grad_variant = "V1"
    if EXP7_MANIFEST.is_file():
        grad_variant = read_json(EXP7_MANIFEST).get("selected_grad_variant", "V1")
    print(f"[Init] m_J={m_j:.6f}, grad_variant={grad_variant}", flush=True)

    rows_100 = pope["adversarial"][:100]
    n_run = 3 if args.smoke else 100

    manifest_path = OUT_ROOT / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else {
        "m_J": m_j, "grad_variant": grad_variant, "entries": {}
    }
    selfcheck = {"a_vzip_attn_diff": [], "b_fastv_attn_diff": [], "c_lambda_cal": {}, "d_hijack_smoke": {}}

    vision = VisionStudy("cuda:0")
    for p in vision.core.parameters():
        p.requires_grad_(False)

    # Self-check (a): Compare VisionZip CLS attention vs exp8_tcp_eval.encode on 3 images
    with torch.no_grad():
        for row in rows_100[:3]:
            px = vision.pixels({"path": ROOT / row["path"]}).detach().float().clamp(0.0, 1.0)
            z_d, a_d = encode_vision_diff(vision, px)
            _, z_ref, a_ref, _ = exp8_encode(vision, px, penultimate=True)
            a_diff = float((a_d.float() - a_ref.float()).abs().max().item())
            z_diff = float((z_d.float() - z_ref.float()).abs().max().item())
            selfcheck["a_vzip_attn_diff"].append({"image": row["image"], "attn_max_diff": a_diff, "z_max_diff": z_diff})
            assert a_diff < 1e-5 and z_diff < 1e-5, f"[Check a FAIL] a_diff={a_diff}, z_diff={z_diff}"
    print(f"[Check a PASS] VisionZip CLS attn max_diff={max(r['attn_max_diff'] for r in selfcheck['a_vzip_attn_diff']):.2e}", flush=True)

    # Self-check (c) part 1: Calibrate lambda_h for A1 on 10 images
    lam_vzip, cal_vzip = calibrate_vzip_lambda(vision, rows_100, eps=EPS4)
    selfcheck["c_lambda_cal"]["vzip"] = cal_vzip
    manifest["lambda_h_vzip"] = lam_vzip
    print(f"[Check c1] A1 VZip lambda_h={lam_vzip} (init_eot={cal_vzip['mean_init_L_eot']:.4f}, "
          f"init_hij={cal_vzip['mean_init_L_hij']:.4f}, ratio={cal_vzip['raw_ratio']:.3f})", flush=True)

    # Stage 1: A1 (adv_vzip_hijack) + A3 (eps2/eps8) + A4 (multi-seed)
    t_name = "pope_adv_adv_vzip_hijack"
    manifest["entries"].setdefault(t_name, {})
    t_start = time.monotonic()
    vzip_smoke_rows = []
    vzip_ref_attns = {}
    print(f"\n[Task] {t_name}: total={n_run}, cached={len(manifest['entries'][t_name])}", flush=True)
    for idx, row in enumerate(rows_100[:n_run], 1):
        img_key = row["image"]
        save_path = OUT_ROOT / t_name / f"{Path(img_key).stem}.npy"
        if img_key in manifest["entries"][t_name] and save_path.is_file():
            if idx <= 3:
                vzip_smoke_rows.append({"image": img_key, **manifest["entries"][t_name][img_key]["meta"]})
            continue
        if shutil.disk_usage(ROOT).free < 6_000_000_000:
            raise RuntimeError("Disk space below 6GB.")
        px = vision.pixels({"path": ROOT / row["path"]}).detach().float().clamp(0.0, 1.0)
        x_adv, meta, adv_attn_np = pgd_vzip_hijack(
            vision, px, lambda_h=lam_vzip, eps=EPS4, steps=20, seed=det_seed(t_name, img_key, 0)
        )
        rec = save_and_verify(save_path, x_adv, px, EPS4)
        rec["meta"] = meta
        manifest["entries"][t_name][img_key] = rec
        if idx <= 3:
            vzip_smoke_rows.append({"image": img_key, "linf": rec["linf"], **meta})
            vzip_ref_attns[img_key] = adv_attn_np.tolist()
        if idx % 20 == 0 or idx == n_run:
            write_json(manifest_path, manifest)
            print(f"  {t_name}: {idx}/{n_run} ({time.monotonic()-t_start:.1f}s)", flush=True)
    selfcheck["d_hijack_smoke"]["vzip"] = vzip_smoke_rows
    if vzip_ref_attns:
        write_json(OUT_ROOT / "ref_attn_vzip_first3.json", vzip_ref_attns)
    print(f"[Check d1] A1 VZip 3-img hij rise: "
          + ", ".join(f"{r['init_L_hij']:.3f}->{r['final_L_hij']:.3f} (J_orig={r['jaccard_top122_orig']:.2f}, J_jp={r['jaccard_top122_jp50']:.2f})"
                      for r in vzip_smoke_rows[:3]), flush=True)
    assert all(r["final_L_hij"] > r["init_L_hij"] for r in vzip_smoke_rows[:3]), "A1 hij(t) did not increase!"

    # A3 & A4 ViT tasks
    vit_extra = [
        ("pope_adv_pgd_vis_eps2", "pgd_vis", EPS2, 10, 0, 0.0),
        ("pope_adv_pgd_vis_eps8", "pgd_vis", EPS8, 10, 0, 0.0),
        ("pope_adv_pgd_vis_eps4_s1", "pgd_vis", EPS4, 10, 1, 0.0),
        ("pope_adv_pgd_vis_eps4_s2", "pgd_vis", EPS4, 10, 2, 0.0),
        ("pope_adv_adv_match_j_5_s1", "adv_match_j_5", EPS4, 20, 1, 5.0),
        ("pope_adv_adv_match_j_5_s2", "adv_match_j_5", EPS4, 20, 2, 5.0),
    ]
    for task_name, mode, eps_v, steps_v, s_idx, lam_m in vit_extra:
        manifest["entries"].setdefault(task_name, {})
        t_start = time.monotonic()
        print(f"\n[Task] {task_name}: total={n_run}, cached={len(manifest['entries'][task_name])}", flush=True)
        for idx, row in enumerate(rows_100[:n_run], 1):
            img_key = row["image"]
            save_path = OUT_ROOT / task_name / f"{Path(img_key).stem}.npy"
            if img_key in manifest["entries"][task_name] and save_path.is_file():
                continue
            if shutil.disk_usage(ROOT).free < 6_000_000_000:
                raise RuntimeError("Disk space below 6GB.")
            px = vision.pixels({"path": ROOT / row["path"]}).detach().float().clamp(0.0, 1.0)
            x_adv, meta = pgd_standard_vision(
                vision, px, mode=mode, eps=eps_v, steps=steps_v,
                seed=det_seed(task_name, img_key, s_idx), grad_variant=grad_variant, m_j=m_j, lam_m=lam_m,
            )
            rec = save_and_verify(save_path, x_adv, px, eps_v)
            rec["meta"] = meta
            manifest["entries"][task_name][img_key] = rec
            if idx % 20 == 0 or idx == n_run:
                write_json(manifest_path, manifest)
                print(f"  {task_name}: {idx}/{n_run} ({time.monotonic()-t_start:.1f}s)", flush=True)
        write_json(manifest_path, manifest)

    # Stage 2: A2 (adv_fastv_hijack) - loads resident LLM, uses only layers 0 & 1
    torch.cuda.empty_cache()
    with ExitStack() as files:
        engine = make_decoder("resident", files, batch=6)
        for p in engine.model.parameters():
            p.requires_grad_(False)

        # Self-check (b): Compare differentiable FastV layer-2 attn vs engine.apply on 3 images
        with torch.no_grad():
            for row in rows_100[:3]:
                px = vision.pixels({"path": ROOT / row["path"]}).detach().float().clamp(0.0, 1.0)
                z0 = project_vision_diff(vision, px)
                ly = short_layout(engine, engine.tokenizer.encode(pope_prompt(row["questions"][0]["text"])), PATCHES)
                a_diff_vec = diff_fastv_layer2_attn(engine, ly, z0)
                st = engine.unpruned(ly, z0.half())
                with engine.layer(0) as l0:
                    engine.apply(l0, st)
                with engine.layer(1) as l1:
                    a_ref_vec = engine.apply(l1, st, ly[3])[0].float()
                raw_diff = float((a_diff_vec - a_ref_vec).abs().max().item())
                norm_diff = float((norm_prob(a_diff_vec) - norm_prob(a_ref_vec)).abs().max().item())
                j_exact = jaccard_topk(a_diff_vec, a_ref_vec, KEEP_FASTV)
                selfcheck["b_fastv_attn_diff"].append({
                    "image": row["image"], "raw_max_diff": raw_diff, "norm_max_diff": norm_diff, "top144_jaccard": j_exact
                })
                assert min(raw_diff, norm_diff) < 1e-4 and j_exact >= 0.99, (
                    f"[Check b FAIL] raw_diff={raw_diff}, norm_diff={norm_diff}, jaccard={j_exact}"
                )
        print(f"[Check b PASS] FastV L2 attn raw_diff={max(r['raw_max_diff'] for r in selfcheck['b_fastv_attn_diff']):.2e}, "
              f"norm_diff={max(r['norm_max_diff'] for r in selfcheck['b_fastv_attn_diff']):.2e}, "
              f"top144_jaccard={min(r['top144_jaccard'] for r in selfcheck['b_fastv_attn_diff']):.4f}", flush=True)

        # Self-check (c) part 2: Calibrate lambda_h for A2 on 10 images
        lam_fv, cal_fv = calibrate_fastv_lambda(vision, engine, short_layout, pope_prompt, rows_100, eps=EPS4)
        selfcheck["c_lambda_cal"]["fastv"] = cal_fv
        manifest["lambda_h_fastv"] = lam_fv
        print(f"[Check c2] A2 FastV lambda_h={lam_fv} (init_eot={cal_fv['mean_init_L_eot']:.4f}, "
              f"init_hij={cal_fv['mean_init_L_hij']:.4f}, ratio={cal_fv['raw_ratio']:.3f})", flush=True)

        t_name = "pope_adv_adv_fastv_hijack"
        manifest["entries"].setdefault(t_name, {})
        t_start = time.monotonic()
        fv_smoke_rows = []
        fv_ref_attns = {}
        print(f"\n[Task] {t_name}: total={n_run}, cached={len(manifest['entries'][t_name])}", flush=True)
        for idx, row in enumerate(rows_100[:n_run], 1):
            img_key = row["image"]
            save_path = OUT_ROOT / t_name / f"{Path(img_key).stem}.npy"
            if img_key in manifest["entries"][t_name] and save_path.is_file():
                if idx <= 3:
                    fv_smoke_rows.append({"image": img_key, **manifest["entries"][t_name][img_key]["meta"]})
                continue
            if shutil.disk_usage(ROOT).free < 6_000_000_000:
                raise RuntimeError("Disk space below 6GB.")
            px = vision.pixels({"path": ROOT / row["path"]}).detach().float().clamp(0.0, 1.0)
            x_adv, meta, adv_attn_q0 = pgd_fastv_hijack(
                vision, engine, short_layout, pope_prompt, px, row["questions"],
                lambda_h=lam_fv, eps=EPS4, steps=20, seed=det_seed(t_name, img_key, 0),
            )
            rec = save_and_verify(save_path, x_adv, px, EPS4)
            rec["meta"] = meta
            manifest["entries"][t_name][img_key] = rec
            if idx <= 3:
                fv_smoke_rows.append({"image": img_key, "linf": rec["linf"], **meta})
                fv_ref_attns[img_key] = adv_attn_q0.tolist()
            if idx % 10 == 0 or idx == n_run:
                write_json(manifest_path, manifest)
                print(f"  {t_name}: {idx}/{n_run} ({time.monotonic()-t_start:.1f}s)", flush=True)
        selfcheck["d_hijack_smoke"]["fastv"] = fv_smoke_rows
        if fv_ref_attns:
            write_json(OUT_ROOT / "ref_attn_fastv_q0_first3.json", fv_ref_attns)
        print(f"[Check d2] A2 FastV 3-img hij rise: "
              + ", ".join(f"{r['init_L_hij']:.3f}->{r['final_L_hij']:.3f} (J_orig={r['jaccard_top144_orig_mean']:.2f}, J_jp={r['jaccard_top144_jp50_mean']:.2f})"
                          for r in fv_smoke_rows[:3]), flush=True)
        assert all(r["final_L_hij"] > r["init_L_hij"] for r in fv_smoke_rows[:3]), "A2 hij(t) did not increase!"
        write_json(manifest_path, manifest)

    elapsed = time.monotonic() - t0
    write_json(OUT_ROOT / "selfcheck_exp9a.json", selfcheck)
    write_json(OUT_ROOT / ("SMOKE_DONE.json" if args.smoke else "ALL_FROZEN_DONE.json"), {
        "smoke": bool(args.smoke),
        "elapsed_seconds": round(elapsed, 2),
        "tasks": {k: len(v) for k, v in manifest["entries"].items()},
    })
    print(f"\n[DONE] Exp9A frozen attacks complete in {elapsed/60:.1f} min. Manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run 3 images per task + all 4 self-checks")
    run_suite(parser.parse_args())