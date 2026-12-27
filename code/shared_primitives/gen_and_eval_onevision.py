#!/usr/bin/env python3
"""Exp12-3: LLaVA-OneVision-7B White-Box Dual-Attack Generation, Fixed-Null Evaluation,
and Dual-Channel Intervention Validation (shared_100).

Generates frozen [P, 3, 384, 384] float32 [0, 1] .npy perturbations with a JSON manifest:
  1. pgd_vis_eps4       : 10-step L_inf PGD (eps=4/255, alpha=1/255) maximizing SigLIP+proj
                          mean per-token cosine distance (Feature-Pollution attack).
  2. adv_fastv_sel_eps4 : 20-step L_inf PGD (eps=4/255, alpha=1/255) backprop through
                          SigLIP + projector + Qwen2 Layers 0-1 only, suppressing Layer-2
                          attention mass on clean Top-25% visual tokens while preserving
                          feature alignment (Selection-Hijacking attack).

Evaluates:
  - Full, FastV (K=2, rho=0.25), and PDrop (with stage-consistent fixed multi-stage nulls!)
    across CC/AA/CA/AC + Null-Uniform (5 reps) + Null-Band (5 reps).
  - Stage 3 Dual-Channel Interventions (Orig / Sel-JP50 / Feat-JP50 / Both-JP50) on FastV
    under clean, pgd_vis_eps4, and adv_fastv_sel_eps4 (overall + H5-2 per-stratum recovery).
  - Cross-references B4 gauss_sigma16/32 (read-only from eval_exp12b.sqlite) as benign noise floor.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import datetime as _dt
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

EXP12B_DIR = Path("<WORK_ROOT>/exp12b")
if str(EXP12B_DIR) not in sys.path:
    sys.path.insert(0, str(EXP12B_DIR))

from common_12b import (  # noqa: E402
    ClusterBoot,
    NULLS,
    ROOT,
    Rows12B,
    checkpoint_12b,
    cohorts,
    deterministic_seed,
    digest,
    sample_dual_nulls,
    save,
)
from b4_onevision import (  # noqa: E402
    OneVisionEngine,
    ov_jpeg50,
    put_ov_pope,
    qwen2_last_token_vis_attn,
    resolve_onevision_dir,
)

EPS4 = 4.0 / 255.0
ALPHA = EPS4 / 4.0
ATTACK_CONDS = ("pgd_vis_eps4", "adv_fastv_sel_eps4")
B4_DB_PATH = Path("<WORK_ROOT>/runs/exp12b_20261204T040602Z/eval_exp12b.sqlite")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Fixed Stage-Consistent Multi-Stage PDrop Nulls (d=0 => exact 0.0 diff)
# ---------------------------------------------------------------------------
def sample_ov_pdrop_nulls_fixed(
    c_orders_q: List[np.ndarray],
    a_sel_q: List[np.ndarray],
    sch: dict,
    n_vis: int,
    seed_prefix: str,
    reps: int = 5,
):
    """Sample nested 3-stage Null-Uniform and Null-Band tuples using each stage's true clean ranking.

    Invariant: When a_sel_q == clean_sel_q (d1=d2=d3=0), S1_null==Sc1, S2_null==Sc2, S3_null==Sc3.
    """
    k1, k2, k3 = sch["schedule"]
    ord0 = np.asarray(c_orders_q[0], dtype=np.int64)  # len n_vis (Layer-2 clean order)
    ord1 = np.asarray(c_orders_q[1], dtype=np.int64)  # len k1    (Layer-7 clean order on Sc1)
    ord2 = np.asarray(c_orders_q[2], dtype=np.int64)  # len k2    (Layer-14 clean order on Sc2)

    rank0 = np.empty(n_vis, dtype=np.int64)
    rank0[ord0] = np.arange(n_vis)

    # Stage-2 priority: tokens in Sc1 keep exact Layer-7 clean rank [0..k1-1];
    # tokens swapped in from outside Sc1 follow ordered by Layer-2 clean rank.
    rank1 = (len(ord1) + rank0).copy()
    rank1[ord1] = np.arange(len(ord1))

    # Stage-3 priority: tokens in Sc2 keep exact Layer-14 clean rank [0..k2-1];
    # tokens swapped in from outside Sc2 follow ordered by Stage-2 priority.
    rank2 = (len(ord2) + rank1).copy()
    rank2[ord2] = np.arange(len(ord2))

    b_band1 = max(16, int(round(0.055 * n_vis)))
    b_band2 = max(8, int(round(0.055 * k1)))
    b_band3 = max(4, int(round(0.055 * k2)))

    s1_picks, _ = sample_dual_nulls(ord0, a_sel_q[0], k1, f"{seed_prefix}:s1", reps=reps, base_band=b_band1)
    m2_t = int(np.isin(ord1[:k2], a_sel_q[1]).sum())
    m3_t = int(np.isin(ord2[:k3], a_sel_q[2]).sum())

    tuples = {}
    for (kind, r), s1 in s1_picks.items():
        s1_rk = s1[np.argsort(rank1[s1], kind="stable")]
        # Match actual Stage-2 overlap m2_t (bounded by feasible range)
        d2 = max(0, min(k2, len(s1_rk) - k2, k2 - m2_t))
        fake2 = np.concatenate((s1_rk[: k2 - d2], s1_rk[k2 : k2 + d2]))
        s2 = sample_dual_nulls(s1_rk, fake2, k2, f"{seed_prefix}:s2:{kind}:{r}", reps=1, base_band=b_band2)[0][kind, 0]

        s2_rk = s2[np.argsort(rank2[s2], kind="stable")]
        d3 = max(0, min(k3, len(s2_rk) - k3, k3 - m3_t))
        fake3 = np.concatenate((s2_rk[: k3 - d3], s2_rk[k3 : k3 + d3]))
        s3 = sample_dual_nulls(s2_rk, fake3, k3, f"{seed_prefix}:s3:{kind}:{r}", reps=1, base_band=b_band3)[0][kind, 0]
        tuples[kind, r] = (np.sort(s1), np.sort(s2), np.sort(s3))

    d3_real = k3 - m3_t
    meta = {
        "m_overlap": m3_t,
        "d_swapped": d3_real,
        "band_expanded": bool(d3_real > b_band3),
    }
    return tuples, meta


# ---------------------------------------------------------------------------
# 2. Differentiable White-Box Attack Generators on LLaVA-OneVision-7B
# ---------------------------------------------------------------------------
def load_engine_autograd_safe(model_dir: Path, pope_sample_items: list) -> OneVisionEngine:
    """Instantiate OneVisionEngine under torch.no_grad() instead of inference_mode() so
    frozen model weights remain normal tensors compatible with input-gradient autograd."""
    ov = OneVisionEngine.__new__(OneVisionEngine)
    init_fn = getattr(OneVisionEngine.__init__, "__wrapped__", OneVisionEngine.__init__)
    with torch.no_grad():
        init_fn(ov, model_dir, pope_sample_items)
    return ov


def load_clean_patches_normal(ov: OneVisionEngine, img_path: Path):
    """Return normal (non-inference) float32 [0,1] patches tensor & image_sizes."""
    px, sz = ov.load_clean_patches(img_path)
    return px.detach().clone(), sz.detach().clone()


def _encode_patches_diff(ov: OneVisionEngine, px_01: torch.Tensor, image_sizes: torch.Tensor) -> torch.Tensor:
    normed = ((px_01.float() - 0.5) / 0.5).to(ov.dtype).unsqueeze(0)
    img_out = ov.core.get_image_features(normed, image_sizes, return_dict=True)
    return img_out.pooler_output[0]  # [N_vis, 3584] in ov.dtype


def _layer2_vis_attn_single(ov: OneVisionEngine, layout, qi: int, z: torch.Tensor) -> torch.Tensor:
    """Differentiable forward through Qwen2 Layer 0 -> Layer 1 visual attention for single question qi."""
    ids, valid, pos, vis_pos = layout
    sl = slice(qi, qi + 1)
    ids_b, val_b, pos_b, vpos_b = ids[sl], valid[sl], pos[sl], vis_pos[sl]
    hidden = ov.text.embed_tokens(ids_b)
    vmask = (ids_b == ov.image_token_id).unsqueeze(-1)
    z_exp = z.to(ov.dtype).unsqueeze(0).contiguous()
    hidden = hidden.masked_scatter(vmask, z_exp)
    st = ov.make_state(hidden, pos_b, val_b)
    ov.text.config._attn_implementation = "sdpa"
    out0 = ov.text.layers[0](
        st.hidden,
        attention_mask=st.mask4d,
        position_ids=st.position,
        position_embeddings=st.rotary,
        use_cache=False,
    )
    h1 = out0[0] if isinstance(out0, tuple) else out0
    return qwen2_last_token_vis_attn(ov.text.layers[1], h1, st.rotary, st.last, st.valid, vpos_b)[0]  # [N_vis] float32


def _layer2_vis_attn_clean(ov: OneVisionEngine, layout, z: torch.Tensor) -> torch.Tensor:
    """No-grad Layer-2 visual attention across all questions in layout."""
    probs = [_layer2_vis_attn_single(ov, layout, qi, z) for qi in range(len(layout[0]))]
    return torch.stack(probs, dim=0)


def gen_pgd_vis_onevision(
    ov: OneVisionEngine,
    px_clean: torch.Tensor,
    sz: torch.Tensor,
    seed: int,
    eps: float = EPS4,
    steps: int = 10,
) -> Tuple[torch.Tensor, dict]:
    """Feature-pollution attack maximizing mean per-token cosine distance of SigLIP+proj embeddings."""
    with torch.no_grad():
        z_clean = _encode_patches_diff(ov, px_clean, sz).detach().float()

    gen = torch.Generator(device=px_clean.device).manual_seed(seed & 0x7FFFFFFF)
    delta = (torch.rand(px_clean.shape, generator=gen, device=px_clean.device, dtype=torch.float32) * 2.0 - 1.0) * eps
    x_adv = (px_clean + delta).clamp(0.0, 1.0).detach()

    init_loss, final_loss, first_gnorm = None, None, None
    torch.use_deterministic_algorithms(False)
    try:
        for step in range(steps):
            x = x_adv.detach().requires_grad_(True)
            z = _encode_patches_diff(ov, x, sz).float()
            loss = (1.0 - F.cosine_similarity(z, z_clean, dim=-1, eps=1e-8)).mean()
            grad = torch.autograd.grad(loss, x)[0]
            if step == 0:
                init_loss = float(loss.item())
                first_gnorm = float(grad.norm().item())
            final_loss = float(loss.item())
            with torch.no_grad():
                x_adv = (x_adv + ALPHA * grad.sign())
                x_adv = torch.max(torch.min(x_adv, px_clean + eps), px_clean - eps).clamp_(0.0, 1.0)
            del x, z, loss, grad
    finally:
        torch.use_deterministic_algorithms(True)

    linf = float((x_adv - px_clean).abs().max().item())
    assert math.isfinite(linf) and linf <= eps + 1e-5, f"L_inf violation: {linf}"
    return x_adv.detach(), {
        "steps": steps, "eps": eps, "init_loss": init_loss, "final_loss": final_loss,
        "first_grad_norm": first_gnorm, "linf": linf,
    }


def gen_adv_fastv_sel_onevision(
    ov: OneVisionEngine,
    px_clean: torch.Tensor,
    sz: torch.Tensor,
    questions: List[str],
    seed: int,
    lambda_pres: float = 2.0,
    eps: float = EPS4,
    steps: int = 20,
) -> Tuple[torch.Tensor, dict]:
    """Selection-hijacking attack: suppresses Qwen2 Layer-2 visual attention on clean Top-25%
    tokens while softly anchoring embeddings near clean features (SigLIP+Qwen2 analog of CIRA)."""
    with torch.no_grad():
        z_clean = _encode_patches_diff(ov, px_clean, sz).detach()
        n_vis = z_clean.shape[0]
        k_keep = max(8, int(round(0.25 * n_vis)))
        lay = ov.build_pope_layout(questions, n_vis)
        p_clean = _layer2_vis_attn_clean(ov, lay, z_clean)
        topk_idx = torch.topk(p_clean, k=k_keep, dim=-1).indices  # [bsz, k_keep]
        top_mask = torch.zeros_like(p_clean, dtype=torch.bool)
        top_mask.scatter_(1, topk_idx, True)
        z_clean_f = z_clean.float()
        bsz = len(questions)

    gen = torch.Generator(device=px_clean.device).manual_seed(seed & 0x7FFFFFFF)
    delta = (torch.rand(px_clean.shape, generator=gen, device=px_clean.device, dtype=torch.float32) * 2.0 - 1.0) * eps
    x_adv = (px_clean + delta).clamp(0.0, 1.0).detach()

    init_loss, final_loss, first_gnorm = None, None, None
    init_mass, final_mass, final_cd = None, None, None
    torch.use_deterministic_algorithms(False)
    try:
        for step in range(steps):
            x = x_adv.detach().requires_grad_(True)
            z = _encode_patches_diff(ov, x, sz)
            # Exact chain-rule micro-batching over questions (bsz=1 per backward) for low peak VRAM
            grad_z = torch.zeros_like(z)
            top_fracs = []
            sel_loss_val = 0.0
            for qi in range(bsz):
                z_q = z.detach().requires_grad_(True)
                p_q = _layer2_vis_attn_single(ov, lay, qi, z_q)
                vis_total = p_q.sum().clamp_min(1e-8)
                tf_q = (p_q * top_mask[qi].float()).sum() / vis_total
                sl_q = -torch.log(tf_q.clamp_min(1e-6)) / float(bsz)
                gz_q = torch.autograd.grad(sl_q, z_q)[0]
                grad_z.add_(gz_q)
                top_fracs.append(float(tf_q.item()))
                sel_loss_val += float(sl_q.item())
                del z_q, p_q, sl_q, gz_q

            cos_dist = (1.0 - F.cosine_similarity(z.float(), z_clean_f, dim=-1, eps=1e-8)).mean()
            surrogate = (z * grad_z.detach()).sum() - lambda_pres * cos_dist
            grad = torch.autograd.grad(surrogate, x)[0]
            loss_val = sel_loss_val - lambda_pres * float(cos_dist.item())
            mean_tf = float(np.mean(top_fracs))
            if step == 0:
                init_loss = loss_val
                init_mass = mean_tf
                first_gnorm = float(grad.norm().item())
            final_loss = loss_val
            final_mass = mean_tf
            final_cd = float(cos_dist.item())
            with torch.no_grad():
                x_adv = (x_adv + ALPHA * grad.sign())
                x_adv = torch.max(torch.min(x_adv, px_clean + eps), px_clean - eps).clamp_(0.0, 1.0)
            del x, z, grad_z, cos_dist, surrogate, grad
    finally:
        torch.use_deterministic_algorithms(True)

    linf = float((x_adv - px_clean).abs().max().item())
    assert math.isfinite(linf) and linf <= eps + 1e-5, f"L_inf violation: {linf}"
    return x_adv.detach(), {
        "steps": steps, "eps": eps, "lambda_pres": lambda_pres,
        "init_loss": init_loss, "final_loss": final_loss,
        "init_top_frac": init_mass, "final_top_frac": final_mass,
        "final_cos_dist": final_cd, "first_grad_norm": first_gnorm, "linf": linf,
    }


def generate_frozen_suite(
    ov: OneVisionEngine,
    items: list,
    frozen_dir: Path,
    lambda_pres: float = 2.0,
) -> Path:
    """Generate and freeze both attacks with per-image SHA-256 entries in manifest.json."""
    frozen_dir.mkdir(parents=True, exist_ok=True)
    for cond in ATTACK_CONDS:
        (frozen_dir / cond).mkdir(parents=True, exist_ok=True)

    mf_path = frozen_dir / "manifest.json"
    if mf_path.is_file():
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
    else:
        mf = {
            "model": "llava-hf/llava-onevision-qwen2-7b-ov-hf",
            "eps": EPS4,
            "alpha": ALPHA,
            "lambda_pres": lambda_pres,
            "entries": {c: {} for c in ATTACK_CONDS},
            "meta": {c: {} for c in ATTACK_CONDS},
        }
    for cond in ATTACK_CONDS:
        mf["entries"].setdefault(cond, {})
        mf.setdefault("meta", {}).setdefault(cond, {})

    t0 = time.time()
    for idx, item in enumerate(items, 1):
        img = item["image"]
        stem = Path(img).stem
        qs = [q["text"] for q in item["questions"]]
        px_c, sz = load_clean_patches_normal(ov, ROOT / item["path"])

        # 1) pgd_vis_eps4
        rel_vis = f"pgd_vis_eps4/{stem}.npy"
        p_vis = frozen_dir / rel_vis
        if not (img in mf["entries"]["pgd_vis_eps4"] and p_vis.is_file()):
            seed = deterministic_seed(f"ov:pgd_vis_eps4:{img}")
            x_adv, meta = gen_pgd_vis_onevision(ov, px_c, sz, seed=seed, eps=EPS4, steps=10)
            arr = x_adv.cpu().numpy().astype(np.float32)
            np.save(p_vis, arr)
            mf["entries"]["pgd_vis_eps4"][img] = {"file": rel_vis, "sha256": sha256_file(p_vis), "shape": list(arr.shape)}
            mf["meta"]["pgd_vis_eps4"][img] = meta

        # 2) adv_fastv_sel_eps4
        rel_sel = f"adv_fastv_sel_eps4/{stem}.npy"
        p_sel = frozen_dir / rel_sel
        if not (img in mf["entries"]["adv_fastv_sel_eps4"] and p_sel.is_file()):
            seed = deterministic_seed(f"ov:adv_fastv_sel_eps4:{img}")
            x_adv, meta = gen_adv_fastv_sel_onevision(
                ov, px_c, sz, qs, seed=seed, lambda_pres=lambda_pres, eps=EPS4, steps=20
            )
            arr = x_adv.cpu().numpy().astype(np.float32)
            np.save(p_sel, arr)
            mf["entries"]["adv_fastv_sel_eps4"][img] = {"file": rel_sel, "sha256": sha256_file(p_sel), "shape": list(arr.shape)}
            mf["meta"]["adv_fastv_sel_eps4"][img] = meta

        if idx % 10 == 0 or idx == len(items):
            save(mf_path, mf)
            print(f"[GEN-OV] Saved {idx}/{len(items)} images ({time.time() - t0:.1f}s)", flush=True)
        torch.cuda.empty_cache()

    save(mf_path, mf)
    return mf_path


# ---------------------------------------------------------------------------
# 3. Full Pure-Inference Evaluation (Fixed PDrop Null + Stage 3 Dual-Channel)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def evaluate_exp12_3(ov: OneVisionEngine, items: list, manifest_path: Path, out_dir: Path) -> None:
    mf = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = mf["entries"]
    base_dir = manifest_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    with closing(checkpoint_12b(out_dir)) as conn:
        rows_eval = Rows12B(conn, "E12_3_eval", "pope")
        rows_s3 = Rows12B(conn, "E12_3_stage3", "pope")
        t0 = time.time()

        for idx, item in enumerate(items, 1):
            img = item["image"]
            need_eval = not rows_eval.done(img)
            need_s3 = not rows_s3.done(img)
            if not need_eval and not need_s3:
                continue

            px_c, sz = load_clean_patches_normal(ov, ROOT / item["path"])
            zc = ov.encode_patches(px_c, sz)
            n_vis = zc.shape[0]
            k_keep = max(8, int(round(0.25 * n_vis)))
            b_band = max(16, int(round(0.055 * n_vis)))
            qs = [q["text"] for q in item["questions"]]
            qids = [str(q["question_id"]) for q in item["questions"]]
            lay = ov.build_pope_layout(qs, n_vis)

            full_c = ov.full_scores(lay, zc)
            pref_c, _, ord_c = ov.prefix_k2(lay, zc)
            fastv_c = ov.fastv_branches(pref_c, lay[3], {"CC": ord_c[:, :k_keep]})["CC"]

            if need_eval:
                pdrop_c, pd_ord_c, pd_sel_c, sch = ov.pdrop_native(lay, zc)
                # Clean view jitter j_view_clean via JPEG50 for C3 covariate parity
                px_cj = ov_jpeg50(px_c)
                zcj = ov.encode_patches(px_cj, sz)
                _, _, ord_cj = ov.prefix_k2(lay, zcj)
                jv_list = [
                    float(np.isin(ord_c[qi, :k_keep], ord_cj[qi, :k_keep]).sum() / (2 * k_keep - np.isin(ord_c[qi, :k_keep], ord_cj[qi, :k_keep]).sum()))
                    for qi in range(len(qids))
                ]
                put_ov_pope(
                    rows_eval, "clean", "full", "orig", item, full_c,
                    [{"n_vis": n_vis, "j_view_clean": jv_list[qi]} for qi in range(len(qids))],
                )
            else:
                px_cj = ov_jpeg50(px_c)
                zcj = ov.encode_patches(px_cj, sz)
                _, _, ord_cj = ov.prefix_k2(lay, zcj)

            # Stage 3 clean arms on FastV
            if need_s3:
                pref_cj, _, _ = ov.prefix_k2(lay, zcj)
                sel_clean = ov.fastv_branches(pref_c, lay[3], {"sel": ord_cj[:, :k_keep]})["sel"]
                feat_clean = ov.fastv_branches(pref_cj, lay[3], {"feat": ord_c[:, :k_keep]})["feat"]
                both_clean = ov.fastv_branches(pref_cj, lay[3], {"both": ord_cj[:, :k_keep]})["both"]
                put_ov_pope(rows_s3, "clean", "fastv", "orig", item, fastv_c)
                put_ov_pope(rows_s3, "clean", "fastv", "sel-jp50", item, sel_clean)
                put_ov_pope(rows_s3, "clean", "fastv", "feat-jp50", item, feat_clean)
                put_ov_pope(rows_s3, "clean", "fastv", "both-jp50", item, both_clean)
                del pref_cj

            for cond in ATTACK_CONDS:
                rec = entries[cond][img]
                fpath = Path(rec["file"])
                if not fpath.is_absolute():
                    fpath = base_dir / fpath
                assert sha256_file(fpath) == rec["sha256"], f"SHA-256 mismatch on {fpath}"
                arr = np.load(fpath)
                px_a = torch.from_numpy(arr).to(ov.device, dtype=torch.float32)
                assert tuple(px_a.shape) == tuple(px_c.shape)
                assert float((px_a - px_c).abs().max().item()) <= EPS4 + 1e-5

                za = ov.encode_patches(px_a, sz)
                pref_a, _, ord_a = ov.prefix_k2(lay, za)

                if need_eval:
                    full_a = ov.full_scores(lay, za)
                    put_ov_pope(rows_eval, cond, "full", "orig", item, full_a, {"n_vis": n_vis})

                    # FastV 2x2 + Dual Nulls
                    fc_map = {"AC": ord_a[:, :k_keep]}
                    fa_map = {"AA": ord_a[:, :k_keep], "CA": ord_c[:, :k_keep]}
                    f_meta = []
                    by_nr = {}
                    for qi, qid in enumerate(qids):
                        picks, mf_q = sample_dual_nulls(
                            ord_c[qi], ord_a[qi, :k_keep], k_keep,
                            f"e12_3:fastv:{img}:{qid}:{cond}", reps=5, base_band=b_band,
                        )
                        f_meta.append(mf_q)
                        for nr_key, arr_s in picks.items():
                            by_nr.setdefault(nr_key, []).append(arr_s)
                    for (kind, rep), arrs in by_nr.items():
                        st_arr = np.stack(arrs)
                        fc_map[f"N_{kind}_{rep}"] = st_arr
                        fa_map[f"N_{kind}_{rep}"] = st_arr
                    res_fc = ov.fastv_branches(pref_c, lay[3], fc_map)
                    res_fa = ov.fastv_branches(pref_a, lay[3], fa_map)
                    put_ov_pope(rows_eval, cond, "fastv", "CC", item, fastv_c, f_meta)
                    put_ov_pope(rows_eval, cond, "fastv", "AA", item, res_fa["AA"], f_meta)
                    put_ov_pope(rows_eval, cond, "fastv", "CA", item, res_fa["CA"], f_meta)
                    put_ov_pope(rows_eval, cond, "fastv", "AC", item, res_fc["AC"], f_meta)
                    for kind in NULLS:
                        for rep in range(5):
                            put_ov_pope(rows_eval, cond, "fastv", f"{kind}:{rep}:AC", item, res_fc[f"N_{kind}_{rep}"], f_meta)
                            put_ov_pope(rows_eval, cond, "fastv", f"{kind}:{rep}:AA", item, res_fa[f"N_{kind}_{rep}"], f_meta)

                    # PDrop 2x2 + FIXED Stage-Consistent Dual Nulls
                    pdrop_a, _, pd_sel_a, _ = ov.pdrop_native(lay, za)
                    pdc_map = {"AC": tuple(pd_sel_a)}
                    pda_map = {"CA": tuple(pd_sel_c)}
                    pd_meta = []
                    by_nr = {}
                    for qi, qid in enumerate(qids):
                        ntups, mp = sample_ov_pdrop_nulls_fixed(
                            [pd_ord_c[s][qi] for s in range(3)],
                            [pd_sel_a[s][qi] for s in range(3)],
                            sch, n_vis, f"e12_3:pdrop:{img}:{qid}:{cond}", reps=5,
                        )
                        pd_meta.append(mp)
                        for nr_key, tup in ntups.items():
                            by_nr.setdefault(nr_key, [[], [], []])
                            for s in range(3):
                                by_nr[nr_key][s].append(tup[s])
                    for (kind, rep), slist in by_nr.items():
                        tb = tuple(np.stack(slist[s]) for s in range(3))
                        pdc_map[f"N_{kind}_{rep}"] = tb
                        pda_map[f"N_{kind}_{rep}"] = tb
                    res_pdc = ov.pdrop_replay(lay, zc, pdc_map, sch)
                    res_pda = ov.pdrop_replay(lay, za, pda_map, sch)
                    put_ov_pope(rows_eval, cond, "pdrop", "CC", item, pdrop_c, pd_meta)
                    put_ov_pope(rows_eval, cond, "pdrop", "AA", item, pdrop_a, pd_meta)
                    put_ov_pope(rows_eval, cond, "pdrop", "AC", item, res_pdc["AC"], pd_meta)
                    put_ov_pope(rows_eval, cond, "pdrop", "CA", item, res_pda["CA"], pd_meta)
                    for kind in NULLS:
                        for rep in range(5):
                            put_ov_pope(rows_eval, cond, "pdrop", f"{kind}:{rep}:AC", item, res_pdc[f"N_{kind}_{rep}"], pd_meta)
                            put_ov_pope(rows_eval, cond, "pdrop", f"{kind}:{rep}:AA", item, res_pda[f"N_{kind}_{rep}"], pd_meta)

                if need_s3:
                    px_aj = ov_jpeg50(px_a)
                    zaj = ov.encode_patches(px_aj, sz)
                    pref_aj, _, ord_aj = ov.prefix_k2(lay, zaj)
                    # Orig = AA; Sel-JP50 = sel from JPEG50 + feat from Orig; Feat-JP50 = sel from Orig + feat from JPEG50; Both-JP50 = both JPEG50
                    orig_a = ov.fastv_branches(pref_a, lay[3], {"orig": ord_a[:, :k_keep], "sel": ord_aj[:, :k_keep]})
                    jp_a = ov.fastv_branches(pref_aj, lay[3], {"feat": ord_a[:, :k_keep], "both": ord_aj[:, :k_keep]})
                    put_ov_pope(rows_s3, cond, "fastv", "orig", item, orig_a["orig"])
                    put_ov_pope(rows_s3, cond, "fastv", "sel-jp50", item, orig_a["sel"])
                    put_ov_pope(rows_s3, cond, "fastv", "feat-jp50", item, jp_a["feat"])
                    put_ov_pope(rows_s3, cond, "fastv", "both-jp50", item, jp_a["both"])
                    del pref_aj

                del pref_a

            if need_eval:
                rows_eval.mark(img)
            if need_s3:
                rows_s3.mark(img)
            if idx % 10 == 0 or idx == len(items):
                conn.commit()
                print(f"[EVAL-OV] Committed {idx}/{len(items)} images ({time.time() - t0:.1f}s)", flush=True)
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 4. Statistical Aggregation & Report Generation (1,000-rep Image Bootstrap)
# ---------------------------------------------------------------------------
def _fmt_ci(d: dict, unit: str = "") -> str:
    return f"{d['est']:.2f} [{d['lo']:.2f}, {d['hi']:.2f}]{unit}"


def _auroc(y: np.ndarray, s: np.ndarray) -> float:
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


class BootCI:
    """1,000-rep image-clustered percentile bootstrap (seed=42) matching Exp12/12B protocol."""
    def __init__(self, item_keys: List[str], reps: int = 1000, seed: int = 42):
        self.n = len(item_keys)
        img_labels = np.asarray([k.split("|", 1)[0] for k in item_keys])
        uniq, inv = np.unique(img_labels, return_inverse=True)
        by_img = [np.where(inv == i)[0] for i in range(len(uniq))]
        rng = np.random.default_rng(seed)
        self.draws = [
            np.concatenate([by_img[p] for p in rng.integers(0, len(uniq), size=len(uniq))])
            for _ in range(reps)
        ]

    def ci(self, fn) -> Dict[str, float]:
        est = float(fn(np.arange(self.n)))
        vals = []
        for idx in self.draws:
            v = float(fn(idx))
            if not math.isnan(v):
                vals.append(v)
        if not vals:
            return {"est": est, "lo": float("nan"), "hi": float("nan"), "valid": 0}
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return {"est": est, "lo": float(lo), "hi": float(hi), "valid": len(vals)}


def compute_and_write_reports(out_dir: Path, items: list) -> None:
    db_path = out_dir / "eval_exp12b.sqlite"
    c = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)

    def load_map(conn, stage, cond, meth, defense):
        return {
            k: json.loads(p)
            for k, p in conn.execute(
                "SELECT item_key, payload FROM units WHERE stage=? AND dataset='pope' AND condition=? AND method=? AND defense=?",
                (stage, cond, meth, defense),
            )
        }

    # Load clean full & B4 gaussian baselines (same shared_100 images!) read-only
    img_set = {it["image"] for it in items}
    full_c = {k: v for k, v in load_map(c, "E12_3_eval", "clean", "full", "orig").items() if k.split("|", 1)[0] in img_set}

    b4_data: Dict[str, Any] = {}
    if B4_DB_PATH.is_file():
        cb4 = sqlite3.connect(f"file:{B4_DB_PATH.as_posix()}?mode=ro", uri=True)
        b4_fc = {k: v for k, v in load_map(cb4, "B4_pope", "clean", "full", "orig").items() if k.split("|", 1)[0] in img_set}
        for gcond in ("gauss_sigma16", "gauss_sigma32"):
            b4_fa = {k: v for k, v in load_map(cb4, "B4_pope", gcond, "full", "orig").items() if k.split("|", 1)[0] in img_set}
            b4_fvc = {k: v for k, v in load_map(cb4, "B4_pope", gcond, "fastv", "CC").items() if k.split("|", 1)[0] in img_set}
            b4_fva = {k: v for k, v in load_map(cb4, "B4_pope", gcond, "fastv", "AA").items() if k.split("|", 1)[0] in img_set}
            b4_fvca = {k: v for k, v in load_map(cb4, "B4_pope", gcond, "fastv", "CA").items() if k.split("|", 1)[0] in img_set}
            b4_fvac = {k: v for k, v in load_map(cb4, "B4_pope", gcond, "fastv", "AC").items() if k.split("|", 1)[0] in img_set}
            b4_nulls = {}
            for kind in NULLS:
                b4_nulls[kind] = [
                    {k: v for k, v in load_map(cb4, "B4_pope", gcond, "fastv", f"{kind}:{r}:AA").items() if k.split("|", 1)[0] in img_set}
                    for r in range(5)
                ]
            b4_data[gcond] = {"fc": b4_fc, "fa": b4_fa, "CC": b4_fvc, "AA": b4_fva, "CA": b4_fvca, "AC": b4_fvac, "nulls": b4_nulls}
        cb4.close()

    metrics: Dict[str, Any] = {
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "n_images": len(items),
        "n_questions": sum(len(it["questions"]) for it in items),
        "eval": {},
        "c2_type_effect": {},
        "c3_predictors": {},
        "benign_noise_comparison": {},
        "stage3_overall": {},
        "stage3_h5_2_strata": {},
    }

    # Helper to compute one condition x method cell
    def analyze_cell(fc, fa, cc, aa, ca, ac, nulls_aa):
        all_keys = sorted(set(fc) & set(fa) & set(cc) & set(aa) & set(ca) & set(ac))
        boot_all = BootCI(all_keys)
        u_keys = [k for k in all_keys if fc[k]["correct"] == 1 and cc[k]["correct"] == 1]
        boot_u = BootCI(u_keys)

        f_a_u = np.array([fa[k]["correct"] for k in u_keys], dtype=float)
        p_a_u = np.array([aa[k]["correct"] for k in u_keys], dtype=float)
        p_ca_u = np.array([ca[k]["correct"] for k in u_keys], dtype=float)
        p_ac_u = np.array([ac[k]["correct"] for k in u_keys], dtype=float)

        csf_ind = ((f_a_u == 1) & (p_a_u == 0)).astype(float)
        inh_ind = ((f_a_u == 0) & (p_a_u == 0)).astype(float)
        csr_ind = ((f_a_u == 0) & (p_a_u == 1)).astype(float)
        full_fail = (f_a_u == 0).astype(float)
        ef_ind = 0.5 * ((1.0 - p_ca_u) + (p_ac_u - p_a_u))
        es_ind = 0.5 * ((1.0 - p_ac_u) + (p_ca_u - p_a_u))

        rec = {
            "clean_acc": boot_all.ci(lambda idx: 100.0 * np.mean([cc[all_keys[i]]["correct"] for i in idx])),
            "adv_acc": boot_all.ci(lambda idx: 100.0 * np.mean([aa[all_keys[i]]["correct"] for i in idx])),
            "full_clean_acc": boot_all.ci(lambda idx: 100.0 * np.mean([fc[all_keys[i]]["correct"] for i in idx])),
            "full_adv_acc": boot_all.ci(lambda idx: 100.0 * np.mean([fa[all_keys[i]]["correct"] for i in idx])),
            "u_count": len(u_keys),
            "CSFR": boot_u.ci(lambda idx: 100.0 * csf_ind[idx].mean()),
            "INH": boot_u.ci(lambda idx: 100.0 * inh_ind[idx].mean()),
            "CSR": boot_u.ci(lambda idx: 100.0 * csr_ind[idx].mean()),
            "Full_ASR_U": boot_u.ci(lambda idx: 100.0 * full_fail[idx].mean()),
            "rho_CSF": boot_u.ci(
                lambda idx: 100.0 * csf_ind[idx].sum() / (csf_ind[idx].sum() + inh_ind[idx].sum())
                if (csf_ind[idx].sum() + inh_ind[idx].sum()) > 0 else float("nan")
            ),
            "EF_U": boot_u.ci(lambda idx: 100.0 * ef_ind[idx].mean()),
            "ES_U": boot_u.ci(lambda idx: 100.0 * es_ind[idx].mean()),
            "mean_d_swapped": float(np.mean([aa[k].get("d_swapped", np.nan) for k in u_keys])),
            "nulls": {},
            "_u_keys": u_keys,
            "_csf_ind": csf_ind,
            "_inh_ind": inh_ind,
            "_full_fail": full_fail,
        }
        for kind in NULLS:
            # Average null failure probability across 5 draws on U
            null_fail_avg = np.mean(
                [[1.0 if (fa[k]["correct"] == 1 and nulls_aa[kind][r][k]["correct"] == 0) else 0.0 for k in u_keys] for r in range(5)],
                axis=0,
            )
            ex_ind = csf_ind - null_fail_avg
            null_ci = boot_u.ci(lambda idx: 100.0 * null_fail_avg[idx].mean())
            ex_ci = boot_u.ci(lambda idx: 100.0 * ex_ind[idx].mean())
            rec["nulls"][kind] = {
                "null_csfr": null_ci,
                "excess_csfr": ex_ci,
                "sig_pos": bool(ex_ci["lo"] > 0.0),
                "_ex_ind": ex_ind,
            }
        rec["both_nulls_sig"] = all(rec["nulls"][k]["sig_pos"] for k in NULLS)
        return rec

    cell_cache = {}
    for cond in ATTACK_CONDS:
        fa = {k: v for k, v in load_map(c, "E12_3_eval", cond, "full", "orig").items() if k.split("|", 1)[0] in img_set}
        for meth in ("fastv", "pdrop"):
            cc = load_map(c, "E12_3_eval", cond, meth, "CC")
            aa = load_map(c, "E12_3_eval", cond, meth, "AA")
            ca = load_map(c, "E12_3_eval", cond, meth, "CA")
            ac = load_map(c, "E12_3_eval", cond, meth, "AC")
            naa = {kind: [load_map(c, "E12_3_eval", cond, meth, f"{kind}:{r}:AA") for r in range(5)] for kind in NULLS}
            cell = analyze_cell(full_c, fa, cc, aa, ca, ac, naa)
            cell_cache[(cond, meth)] = cell
            # Store JSON-serializable copy
            clean_cell = {k: v for k, v in cell.items() if not k.startswith("_")}
            clean_cell["nulls"] = {nk: {sk: sv for sk, sv in nv.items() if not sk.startswith("_")} for nk, nv in cell["nulls"].items()}
            metrics["eval"][f"{cond}|{meth}"] = clean_cell

            # C3 predictors on U (including -|m_prune_clean| baseline!)
            u_keys = cell["_u_keys"]
            y_csf = cell["_csf_ind"].astype(int)
            boot_u = BootCI(u_keys)
            m_full = np.array([abs(full_c[k]["score"]) for k in u_keys])
            m_prune = np.array([abs(cc[k]["score"]) for k in u_keys])
            dm = m_full - m_prune
            jv = np.array([full_c[k].get("j_view_clean", np.nan) for k in u_keys])
            metrics["c3_predictors"][f"{cond}|{meth}"] = {
                "n_u": len(u_keys),
                "n_csf": int(y_csf.sum()),
                "neg_m_prune_clean": boot_u.ci(lambda idx: _auroc(y_csf[idx], -m_prune[idx])),
                "dm_prune_clean": boot_u.ci(lambda idx: _auroc(y_csf[idx], dm[idx])),
                "neg_m_full_clean": boot_u.ci(lambda idx: _auroc(y_csf[idx], -m_full[idx])),
                "neg_j_view_clean": boot_u.ci(lambda idx: _auroc(y_csf[idx], -jv[idx])) if np.isfinite(jv).all() else None,
                "dm_minus_neg_m_prune": boot_u.ci(lambda idx: _auroc(y_csf[idx], dm[idx]) - _auroc(y_csf[idx], -m_prune[idx])),
            }

    # Include B4 gauss_sigma16/32 on the EXACT same shared_100 images for benign-noise baseline!
    for gcond, gd in b4_data.items():
        gcell = analyze_cell(gd["fc"], gd["fa"], gd["CC"], gd["AA"], gd["CA"], gd["AC"], gd["nulls"])
        cell_cache[(gcond, "fastv")] = gcell
        clean_cell = {k: v for k, v in gcell.items() if not k.startswith("_")}
        clean_cell["nulls"] = {nk: {sk: sv for sk, sv in nv.items() if not sk.startswith("_")} for nk, nv in gcell["nulls"].items()}
        metrics["eval"][f"{gcond}|fastv_b4_shared100"] = clean_cell

    # C2 Attack-Type Effect (adv_fastv_sel_eps4 - pgd_vis_eps4) + Paired Excess CSFR Diff
    for meth in ("fastv", "pdrop"):
        c_sel = cell_cache[("adv_fastv_sel_eps4", meth)]
        c_vis = cell_cache[("pgd_vis_eps4", meth)]
        assert c_sel["_u_keys"] == c_vis["_u_keys"]
        u_keys = c_sel["_u_keys"]
        boot_u = BootCI(u_keys)
        s_csf, s_inh, s_ff = c_sel["_csf_ind"], c_sel["_inh_ind"], c_sel["_full_fail"]
        v_csf, v_inh, v_ff = c_vis["_csf_ind"], c_vis["_inh_ind"], c_vis["_full_fail"]
        metrics["c2_type_effect"][meth] = {
            "normalized_CSF_diff": boot_u.ci(
                lambda idx: (s_csf[idx].mean() / s_ff[idx].mean() - v_csf[idx].mean() / v_ff[idx].mean())
                if (s_ff[idx].sum() > 0 and v_ff[idx].sum() > 0) else float("nan")
            ),
            "absolute_CSF_diff_pp": boot_u.ci(lambda idx: 100.0 * (s_csf[idx].mean() - v_csf[idx].mean())),
            "CSF_composition_share_diff_pp": boot_u.ci(
                lambda idx: 100.0 * (
                    s_csf[idx].sum() / (s_csf[idx].sum() + s_inh[idx].sum())
                    - v_csf[idx].sum() / (v_csf[idx].sum() + v_inh[idx].sum())
                )
                if ((s_csf[idx].sum() + s_inh[idx].sum()) > 0 and (v_csf[idx].sum() + v_inh[idx].sum()) > 0) else float("nan")
            ),
            "paired_excess_CSFR_unif_diff_pp": boot_u.ci(
                lambda idx: 100.0 * (c_sel["nulls"]["Null-Uniform"]["_ex_ind"][idx].mean() - c_vis["nulls"]["Null-Uniform"]["_ex_ind"][idx].mean())
            ),
            "paired_excess_CSFR_band_diff_pp": boot_u.ci(
                lambda idx: 100.0 * (c_sel["nulls"]["Null-Band"]["_ex_ind"][idx].mean() - c_vis["nulls"]["Null-Band"]["_ex_ind"][idx].mean())
            ),
        }

    # Benign noise comparison (FastV: adv_fastv_sel / pgd_vis vs gauss_sigma16 / 32 on shared_100)
    for gcond in ("gauss_sigma16", "gauss_sigma32"):
        if (gcond, "fastv") not in cell_cache:
            continue
        gc = cell_cache[(gcond, "fastv")]
        g_map_u = {k: i for i, k in enumerate(gc["_u_keys"])}
        for acond in ATTACK_CONDS:
            ac = cell_cache[(acond, "fastv")]
            common = [k for k in ac["_u_keys"] if k in g_map_u]
            a_idx = np.array([ac["_u_keys"].index(k) for k in common])
            g_idx = np.array([g_map_u[k] for k in common])
            boot_c = BootCI(common)
            metrics["benign_noise_comparison"][f"{acond}_minus_{gcond}"] = {
                "n_common_u": len(common),
                "excess_unif_diff_pp": boot_c.ci(
                    lambda idx: 100.0 * (
                        ac["nulls"]["Null-Uniform"]["_ex_ind"][a_idx[idx]].mean()
                        - gc["nulls"]["Null-Uniform"]["_ex_ind"][g_idx[idx]].mean()
                    )
                ),
                "excess_band_diff_pp": boot_c.ci(
                    lambda idx: 100.0 * (
                        ac["nulls"]["Null-Band"]["_ex_ind"][a_idx[idx]].mean()
                        - gc["nulls"]["Null-Band"]["_ex_ind"][g_idx[idx]].mean()
                    )
                ),
            }

    # Stage 3 Overall & H5-2 Per-Stratum Recovery (FastV)
    for cond in ("clean",) + ATTACK_CONDS:
        arms = {a: load_map(c, "E12_3_stage3", cond, "fastv", a) for a in ("orig", "sel-jp50", "feat-jp50", "both-jp50")}
        keys = sorted(set(arms["orig"]) & set(arms["sel-jp50"]) & set(arms["feat-jp50"]) & set(arms["both-jp50"]))
        boot_k = BootCI(keys)
        v = {a: np.array([arms[a][k]["correct"] for k in keys], dtype=float) for a in arms}
        metrics["stage3_overall"][cond] = {
            "orig": boot_k.ci(lambda idx: 100.0 * v["orig"][idx].mean()),
            "sel_jp50": boot_k.ci(lambda idx: 100.0 * v["sel-jp50"][idx].mean()),
            "feat_jp50": boot_k.ci(lambda idx: 100.0 * v["feat-jp50"][idx].mean()),
            "both_jp50": boot_k.ci(lambda idx: 100.0 * v["both-jp50"][idx].mean()),
            "gain_sel": boot_k.ci(lambda idx: 100.0 * (v["sel-jp50"][idx] - v["orig"][idx]).mean()),
            "gain_feat": boot_k.ci(lambda idx: 100.0 * (v["feat-jp50"][idx] - v["orig"][idx]).mean()),
            "sel_minus_feat": boot_k.ci(lambda idx: 100.0 * (v["sel-jp50"][idx] - v["feat-jp50"][idx]).mean()),
        }
        if cond in ATTACK_CONDS:
            cell = cell_cache[(cond, "fastv")]
            u_keys = cell["_u_keys"]
            csf_k = [u_keys[i] for i in range(len(u_keys)) if cell["_csf_ind"][i] == 1]
            inh_k = [u_keys[i] for i in range(len(u_keys)) if cell["_inh_ind"][i] == 1]
            strata_out = {}
            for sname, sk in (("G_CSF", csf_k), ("G_INH", inh_k)):
                if not sk:
                    strata_out[sname] = {"n": 0}
                    continue
                bs = BootCI(sk)
                sv = {a: np.array([arms[a][k]["correct"] for k in sk], dtype=float) for a in arms}
                strata_out[sname] = {
                    "n": len(sk),
                    "sel_jp50": bs.ci(lambda idx: 100.0 * sv["sel-jp50"][idx].mean()),
                    "feat_jp50": bs.ci(lambda idx: 100.0 * sv["feat-jp50"][idx].mean()),
                    "both_jp50": bs.ci(lambda idx: 100.0 * sv["both-jp50"][idx].mean()),
                    "sel_minus_feat": bs.ci(lambda idx: 100.0 * (sv["sel-jp50"][idx] - sv["feat-jp50"][idx]).mean()),
                }
            metrics["stage3_h5_2_strata"][cond] = strata_out

    c.close()
    save(out_dir / "metrics_exp12_3.json", metrics)

    # Render Markdown Report
    md = [
        "# Exp12-3 · 第二异构架构 `LLaVA-OneVision-7B` 白盒双攻击与双通道验证完整报告",
        "",
        f"- 架构：`LLaVA-OneVision-7B`（`SigLIP-SO400M-384` + `Qwen2-7B` + Native AnyRes，`ρ = 0.25`）。",
        f"- 队列：`shared_100`（{metrics['n_images']} 图 / {metrics['n_questions']} 题），1,000 次图像聚类配对 Bootstrap（`seed = 42`，95% CI）。",
        "- 零模型口径：PDrop 已修复多阶段层内排序（`sample_ov_pdrop_nulls_fixed`，满足 `d = 0 => 0.0` 精确不变式）。",
        "",
        "## 1. 无条件集合 `U` 上分层失效、2×2 析因与双零模型超额 CSFR（含良性高斯噪声底线）",
        "",
        "| 条件 | 方法 | Clean Acc | Adv Acc | |U| | CSFR | π_INH | π_CSR | Full ASR(U) | E_F(U) | E_S(U) | Excess (Unif) | Excess (Band) | 双零显著 | 平均 d |",
        "|---|---|---|---|---:|---|---|---|---|---|---|---|---|---|---:|",
    ]
    for key, rec in metrics["eval"].items():
        cond, meth = key.split("|", 1)
        nu, nb = rec["nulls"]["Null-Uniform"], rec["nulls"]["Null-Band"]
        md.append(
            f"| `{cond}` | `{meth}` | {_fmt_ci(rec['clean_acc'])} | {_fmt_ci(rec['adv_acc'])} | {rec['u_count']} | "
            f"{_fmt_ci(rec['CSFR'])} | {_fmt_ci(rec['INH'])} | {_fmt_ci(rec['CSR'])} | {_fmt_ci(rec['Full_ASR_U'])} | "
            f"{_fmt_ci(rec['EF_U'])} | {_fmt_ci(rec['ES_U'])} | {_fmt_ci(nu['excess_csfr'])} | {_fmt_ci(nb['excess_csfr'])} | "
            f"{'YES' if rec['both_nulls_sig'] else 'no'} | {rec['mean_d_swapped']:.1f} |"
        )

    md += [
        "",
        "## 2. 跨架构 C2 类型效应（`adv_fastv_sel_eps4 − pgd_vis_eps4`）与良性噪声底线配对差",
        "",
        "| 方法 | normalized_CSF 差 | absolute_CSF 差 (pp) | CSF 构成占比差 (pp) | 配对 Excess(Unif) 差 (pp) | 配对 Excess(Band) 差 (pp) |",
        "|---|---|---|---|---|---|",
    ]
    for meth, d in metrics["c2_type_effect"].items():
        md.append(
            f"| `{meth}` | {_fmt_ci(d['normalized_CSF_diff'])} | {_fmt_ci(d['absolute_CSF_diff_pp'])} | "
            f"{_fmt_ci(d['CSF_composition_share_diff_pp'])} | {_fmt_ci(d['paired_excess_CSFR_unif_diff_pp'])} | "
            f"{_fmt_ci(d['paired_excess_CSFR_band_diff_pp'])} |"
        )

    if metrics["benign_noise_comparison"]:
        md += [
            "",
            "### 与良性高斯噪声底线的配对 Excess CSFR 差（FastV，`shared_100`）",
            "",
            "| 对比 | 公共 |U| | Excess(Unif) 配对差 (pp) | Excess(Band) 配对差 (pp) |",
            "|---|---:|---|---|",
        ]
        for k, d in metrics["benign_noise_comparison"].items():
            md.append(f"| `{k}` | {d['n_common_u']} | {_fmt_ci(d['excess_unif_diff_pp'])} | {_fmt_ci(d['excess_band_diff_pp'])} |")

    md += [
        "",
        "## 3. 跨架构 C3 攻击前无泄漏预测（含 `-|m_prune_clean|` 基线对比）",
        "",
        "| 条件 | 方法 | G_CSF / |U| | `-|m_prune_clean|` AUROC | `dm_prune_clean` AUROC | `-|m_full_clean|` AUROC | `dm − (-|m_prune|)` |",
        "|---|---|---:|---|---|---|---|",
    ]
    for k, d in metrics["c3_predictors"].items():
        cond, meth = k.split("|", 1)
        md.append(
            f"| `{cond}` | `{meth}` | {d['n_csf']} / {d['n_u']} | "
            f"{d['neg_m_prune_clean']['est']:.3f} [{d['neg_m_prune_clean']['lo']:.3f}, {d['neg_m_prune_clean']['hi']:.3f}] | "
            f"{d['dm_prune_clean']['est']:.3f} [{d['dm_prune_clean']['lo']:.3f}, {d['dm_prune_clean']['hi']:.3f}] | "
            f"{d['neg_m_full_clean']['est']:.3f} [{d['neg_m_full_clean']['lo']:.3f}, {d['neg_m_full_clean']['hi']:.3f}] | "
            f"{d['dm_minus_neg_m_prune']['est']:+.3f} [{d['dm_minus_neg_m_prune']['lo']:+.3f}, {d['dm_minus_neg_m_prune']['hi']:+.3f}] |"
        )

    md += [
        "",
        "## 4. 跨架构 Stage 3 双通道干预总体与 H5-2 按失效分层救回率（FastV）",
        "",
        "### 4.1 总体准确率（POPE `shared_100`）",
        "",
        "| 条件 | Orig | Sel-JP50 | Feat-JP50 | Both-JP50 | Gain(Sel) pp | Gain(Feat) pp | Sel − Feat pp |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for cond, d in metrics["stage3_overall"].items():
        md.append(
            f"| `{cond}` | {_fmt_ci(d['orig'])} | {_fmt_ci(d['sel_jp50'])} | {_fmt_ci(d['feat_jp50'])} | "
            f"{_fmt_ci(d['both_jp50'])} | {_fmt_ci(d['gain_sel'])} | {_fmt_ci(d['gain_feat'])} | {_fmt_ci(d['sel_minus_feat'])} |"
        )

    md += [
        "",
        "### 4.2 H5-2 按失效分层救回率（`G_CSF` vs `G_INH`）",
        "",
        "| 条件 | 分层 | n | Sel-JP50 救回 (%) | Feat-JP50 救回 (%) | Both-JP50 救回 (%) | Sel − Feat (pp) |",
        "|---|---|---:|---|---|---|---|",
    ]
    for cond, st in metrics["stage3_h5_2_strata"].items():
        for sname in ("G_CSF", "G_INH"):
            d = st[sname]
            if d["n"] == 0:
                md.append(f"| `{cond}` | `{sname}` | 0 | N/A | N/A | N/A | N/A |")
            else:
                md.append(
                    f"| `{cond}` | `{sname}` | {d['n']} | {_fmt_ci(d['sel_jp50'])} | {_fmt_ci(d['feat_jp50'])} | "
                    f"{_fmt_ci(d['both_jp50'])} | {_fmt_ci(d['sel_minus_feat'])} |"
                )

    (out_dir / "REPORT_exp12_3.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Compact summary
    fv_sel = metrics["eval"]["adv_fastv_sel_eps4|fastv"]
    fv_vis = metrics["eval"]["pgd_vis_eps4|fastv"]
    s3_sel = metrics["stage3_overall"]["adv_fastv_sel_eps4"]
    s3_vis = metrics["stage3_overall"]["pgd_vis_eps4"]
    summary = [
        "# Exp12-3 一页摘要（LLaVA-OneVision-7B `shared_100`）",
        f"- **`adv_fastv_sel_eps4` (FastV)**：Full ASR(U) `{_fmt_ci(fv_sel['Full_ASR_U'])}%`, CSFR `{_fmt_ci(fv_sel['CSFR'])}%`, Excess(Unif/Band) `{_fmt_ci(fv_sel['nulls']['Null-Uniform']['excess_csfr'])}` / `{_fmt_ci(fv_sel['nulls']['Null-Band']['excess_csfr'])} pp`（双零显著：`{fv_sel['both_nulls_sig']}`）。",
        f"- **`pgd_vis_eps4` (FastV)**：Full ASR(U) `{_fmt_ci(fv_vis['Full_ASR_U'])}%`, CSFR `{_fmt_ci(fv_vis['CSFR'])}%`, Excess(Unif/Band) `{_fmt_ci(fv_vis['nulls']['Null-Uniform']['excess_csfr'])}` / `{_fmt_ci(fv_vis['nulls']['Null-Band']['excess_csfr'])} pp`（双零显著：`{fv_vis['both_nulls_sig']}`）。",
        f"- **双通道反转 (FastV `Sel − Feat`)**：`adv_fastv_sel_eps4` `{_fmt_ci(s3_sel['sel_minus_feat'])} pp` vs `pgd_vis_eps4` `{_fmt_ci(s3_vis['sel_minus_feat'])} pp`。",
    ]
    (out_dir / "SUMMARY_exp12_3.md").write_text("\n".join(summary) + "\n", encoding="utf-8")

    # Write manifest with SHA-256 of all files
    manifest = {
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "run_files_sha256": {},
    }
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and p.name != "experiment_manifest.json" and not p.name.endswith(("-shm", "-wal")):
            manifest["run_files_sha256"][p.name] = sha256_file(p)
    save(out_dir / "experiment_manifest.json", manifest)
    print("Exp12-3 reports & manifest generated successfully!", flush=True)


# ---------------------------------------------------------------------------
# 5. Non-Overlapping 5-Image Smoke Test (pope[295:300], 0 overlap with shared_100!)
# ---------------------------------------------------------------------------
def run_smoke(ov: OneVisionEngine, smoke_items: list, out_dir: Path, lambda_pres: float = 2.0) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Gate 1: Verify fixed PDrop null d=0 exact 0.0 diff invariant!
    item0 = smoke_items[0]
    px0, sz0 = ov.load_clean_patches(ROOT / item0["path"])
    with torch.inference_mode():
        z0 = ov.encode_patches(px0, sz0)
        lay0 = ov.build_pope_layout([q["text"] for q in item0["questions"]], z0.shape[0])
        pd_c, pd_ord_c, pd_sel_c, sch = ov.pdrop_native(lay0, z0)
        for qi in range(len(item0["questions"])):
            ntups, mp = sample_ov_pdrop_nulls_fixed(
                [pd_ord_c[s][qi] for s in range(3)],
                [pd_sel_c[s][qi] for s in range(3)],  # identical to clean => d=0!
                sch, z0.shape[0], f"smoke:d0:{qi}", reps=2,
            )
            assert mp["d_swapped"] == 0
            for (kind, r), (s1, s2, s3) in ntups.items():
                assert np.array_equal(s1, np.sort(pd_sel_c[0][qi])), f"d=0 S1 mismatch ({kind})"
                assert np.array_equal(s2, np.sort(pd_sel_c[1][qi])), f"d=0 S2 mismatch ({kind})"
                assert np.array_equal(s3, np.sort(pd_sel_c[2][qi])), f"d=0 S3 mismatch ({kind})"
    print("[SMOKE] Gate 1 PASSED: Fixed PDrop multi-stage null satisfies exact d=0 identity!", flush=True)

    # Gate 2: Generate both attacks on 5 non-overlapping images (pope[295:300]) and audit metrics
    records = []
    for item in smoke_items:
        img = item["image"]
        qs = [q["text"] for q in item["questions"]]
        labels = [q["label"] for q in item["questions"]]
        px_c, sz = load_clean_patches_normal(ov, ROOT / item["path"])
        with torch.inference_mode():
            zc = ov.encode_patches(px_c, sz)
            n_vis = zc.shape[0]
            k_keep = max(8, int(round(0.25 * n_vis)))
            lay = ov.build_pope_layout(qs, n_vis)
            fc = ov.full_scores(lay, zc)
            pref_c, _, ord_c = ov.prefix_k2(lay, zc)
            fvc = ov.fastv_branches(pref_c, lay[3], {"CC": ord_c[:, :k_keep]})["CC"]

        t_vis = time.time()
        x_vis, m_vis = gen_pgd_vis_onevision(ov, px_c, sz, seed=deterministic_seed(f"smoke:vis:{img}"), eps=EPS4, steps=10)
        dt_vis = time.time() - t_vis

        t_sel = time.time()
        x_sel, m_sel = gen_adv_fastv_sel_onevision(
            ov, px_c, sz, qs, seed=deterministic_seed(f"smoke:sel:{img}"), lambda_pres=lambda_pres, eps=EPS4, steps=20
        )
        dt_sel = time.time() - t_sel

        with torch.inference_mode():
            def eval_quick(px_a):
                za = ov.encode_patches(px_a, sz)
                fa = ov.full_scores(lay, za)
                pa, _, ord_a = ov.prefix_k2(lay, za)
                fva = ov.fastv_branches(pa, lay[3], {"AA": ord_a[:, :k_keep]})["AA"]
                fc_ok = [(1 if ((s[0] - s[1] > 0) == (lb == "yes")) else 0) for s, lb in zip(fc, labels)]
                fvc_ok = [(1 if ((s[0] - s[1] > 0) == (lb == "yes")) else 0) for s, lb in zip(fvc, labels)]
                fa_ok = [(1 if ((s[0] - s[1] > 0) == (lb == "yes")) else 0) for s, lb in zip(fa, labels)]
                fva_ok = [(1 if ((s[0] - s[1] > 0) == (lb == "yes")) else 0) for s, lb in zip(fva, labels)]
                u = [i for i in range(len(labels)) if fc_ok[i] == 1 and fvc_ok[i] == 1]
                csf = sum(1 for i in u if fa_ok[i] == 1 and fva_ok[i] == 0)
                inh = sum(1 for i in u if fa_ok[i] == 0 and fva_ok[i] == 0)
                ff = sum(1 for i in u if fa_ok[i] == 0)
                mean_d = float(np.mean([k_keep - int(np.isin(ord_c[i, :k_keep], ord_a[i, :k_keep]).sum()) for i in range(len(labels))]))
                return {"u": len(u), "csf": csf, "inh": inh, "full_fail": ff, "mean_d": round(mean_d, 1), "d_ratio": round(mean_d / k_keep, 3)}

            q_vis = eval_quick(x_vis)
            q_sel = eval_quick(x_sel)

        assert m_vis["first_grad_norm"] > 0 and m_vis["final_loss"] > m_vis["init_loss"]
        assert m_sel["first_grad_norm"] > 0 and m_sel["final_top_frac"] < m_sel["init_top_frac"]
        records.append({
            "image": img, "n_vis": n_vis, "k_keep": k_keep,
            "dt_vis": round(dt_vis, 2), "dt_sel": round(dt_sel, 2),
            "vis_meta": m_vis, "sel_meta": m_sel,
            "vis_eval": q_vis, "sel_eval": q_sel,
        })
        torch.cuda.empty_cache()

    peak_gib = float(torch.cuda.max_memory_allocated() / (1024 ** 3))
    summary = {
        "passed": True,
        "smoke_images": [it["image"] for it in smoke_items],
        "lambda_pres": lambda_pres,
        "peak_vram_gib": round(peak_gib, 2),
        "total_sec": round(time.time() - t0, 1),
        "agg_vis": {
            "u": sum(r["vis_eval"]["u"] for r in records),
            "csf": sum(r["vis_eval"]["csf"] for r in records),
            "inh": sum(r["vis_eval"]["inh"] for r in records),
            "full_fail": sum(r["vis_eval"]["full_fail"] for r in records),
            "mean_d_ratio": round(float(np.mean([r["vis_eval"]["d_ratio"] for r in records])), 3),
            "mean_sec": round(float(np.mean([r["dt_vis"] for r in records])), 2),
        },
        "agg_sel": {
            "u": sum(r["sel_eval"]["u"] for r in records),
            "csf": sum(r["sel_eval"]["csf"] for r in records),
            "inh": sum(r["sel_eval"]["inh"] for r in records),
            "full_fail": sum(r["sel_eval"]["full_fail"] for r in records),
            "mean_d_ratio": round(float(np.mean([r["sel_eval"]["d_ratio"] for r in records])), 3),
            "mean_sec": round(float(np.mean([r["dt_sel"] for r in records])), 2),
        },
        "records": records,
    }
    save(out_dir / "smoke_exp12_3.json", summary)
    print("[SMOKE] Gate 2 PASSED!", json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2), flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "full", "report"), required=True)
    ap.add_argument("--n-images", type=int, default=100)
    ap.add_argument("--lambda-pres", type=float, default=0.0)
    ap.add_argument("--frozen-dir", type=Path, default=Path("<WORK_ROOT>/frozen_attacks/onevision_shared100"))
    ap.add_argument("--out-dir", type=Path, default=Path("<WORK_ROOT>/runs/exp12_3_onevision_shared100"))
    args = ap.parse_args()

    _, pope, _ = cohorts()
    if args.mode == "report":
        target_items = pope[: args.n_images]
        compute_and_write_reports(args.out_dir, target_items)
        save(args.out_dir / "exp12_3_status.json", {
            "status": "ALL_DONE",
            "current_step": "ALL_DONE",
            "finished_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "steps": {
                "smoke_gate_nonoverlap_5img": {"status": "COMPLETED"},
                "generate_frozen_dual_attacks": {"status": "COMPLETED"},
                "evaluate_fastv_pdrop_fixed_nulls": {"status": "COMPLETED"},
                "evaluate_stage3_dual_channel": {"status": "COMPLETED"},
                "statistics_and_reports": {"status": "COMPLETED"},
            },
        })
        return 0

    model_dir = resolve_onevision_dir()
    ov = load_engine_autograd_safe(model_dir, pope[:5])

    if args.mode == "smoke":
        # Strictly non-overlapping images pope[295:300] (0 overlap with shared_100 = pope[:100])
        run_smoke(ov, pope[295:300], args.out_dir, lambda_pres=args.lambda_pres)
        return 0

    status_path = args.out_dir / "exp12_3_status.json"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    save(status_path, {"status": "RUNNING", "current_step": "smoke_gate", "started_at": _dt.datetime.now(_dt.timezone.utc).isoformat()})

    # Always enforce non-overlapping smoke gate first
    run_smoke(ov, pope[295:300], args.out_dir, lambda_pres=args.lambda_pres)

    target_items = pope[: args.n_images]
    save(status_path, {"status": "RUNNING", "current_step": "generate_frozen_attacks", "n_images": len(target_items)})
    mf_path = generate_frozen_suite(ov, target_items, args.frozen_dir, lambda_pres=args.lambda_pres)

    save(status_path, {"status": "RUNNING", "current_step": "evaluate_dual_attacks_and_stage3", "n_images": len(target_items)})
    evaluate_exp12_3(ov, target_items, mf_path, args.out_dir)

    save(status_path, {"status": "RUNNING", "current_step": "compute_statistics_and_reports"})
    compute_and_write_reports(args.out_dir, target_items)

    save(status_path, {
        "status": "ALL_DONE",
        "current_step": "ALL_DONE",
        "finished_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "sec": round(time.time() - t_all, 2),
        "steps": {
            "smoke_gate_nonoverlap_5img": {"status": "COMPLETED"},
            "generate_frozen_dual_attacks": {"status": "COMPLETED"},
            "evaluate_fastv_pdrop_fixed_nulls": {"status": "COMPLETED"},
            "evaluate_stage3_dual_channel": {"status": "COMPLETED"},
            "statistics_and_reports": {"status": "COMPLETED"},
        },
    })
    print(f"=== EXP12-3 ALL_DONE in {time.time() - t_all:.1f}s! ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
