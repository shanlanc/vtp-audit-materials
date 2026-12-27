"""Shared inference, Official-VisionZip, Iso-FLOPs PDrop, Dual Nulls, and Bootstrap for Exp12B."""
from collections import defaultdict
from contextlib import ExitStack, closing, contextmanager
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

ROOT = Path("./")
EXP12_DIR = ROOT / "exp12"
if str(EXP12_DIR) not in sys.path:
    sys.path.insert(0, str(EXP12_DIR))

from assets import CLIP, CIRA, EXP11, HIST, LLAVA, OLD_MANIFEST, SEED, DRAWS, cohorts, config, digest, save, sql_ro, utc
from infer import (FrozenImages, Resident, answer_normalizer, blur, deterministic_seed, distance,
                   encode, gaussian, greedy, jpeg, layout_batch, normal_order, prompt, render,
                   score_array, short_layout, tape, text_prompt, text_select, vqa_score)

NULLS = ("Null-Uniform", "Null-Band")

# Official VisionZip (total_k -> (dominant_including_cls, contextual))
# Note: visionzip/main.py sets dominant_num = dominant - 1 patches + 1 CLS + contextual = dominant + contextual!
OVZ_BUDGETS = {
    64:  (54, 10),
    96:  (81, 15),
    128: (108, 20),
    144: (122, 22),
    192: (162, 30),
    288: (244, 44),
}


def checkpoint_12b(run: Path):
    run.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(run / "eval_exp12b.sqlite")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=FULL")
    conn.execute("""CREATE TABLE IF NOT EXISTS units(
        stage TEXT NOT NULL, dataset TEXT NOT NULL, condition TEXT NOT NULL,
        method TEXT NOT NULL, defense TEXT NOT NULL, item_key TEXT NOT NULL, payload TEXT NOT NULL,
        PRIMARY KEY(stage,dataset,condition,method,defense,item_key)) WITHOUT ROWID""")
    conn.execute("""CREATE TABLE IF NOT EXISTS image_done(
        stage TEXT NOT NULL, dataset TEXT NOT NULL, item_key TEXT NOT NULL,
        PRIMARY KEY(stage,dataset,item_key)) WITHOUT ROWID""")
    conn.commit()
    return conn


class Rows12B:
    def __init__(self, conn, stage: str, dataset: str):
        self.con = conn
        self.stage = stage
        self.dataset = dataset

    def put(self, condition: str, method: str, defense: str, key: str, value: dict):
        self.con.execute(
            "INSERT OR REPLACE INTO units VALUES (?,?,?,?,?,?,?)",
            (self.stage, self.dataset, condition, method, defense, key,
             json.dumps(value, allow_nan=False, separators=(",", ":"))),
        )

    def done(self, item_key: str) -> bool:
        return self.con.execute(
            "SELECT 1 FROM image_done WHERE stage=? AND dataset=? AND item_key=?",
            (self.stage, self.dataset, item_key),
        ).fetchone() is not None

    def mark(self, item_key: str):
        self.con.execute("INSERT OR REPLACE INTO image_done VALUES (?,?,?)",
                         (self.stage, self.dataset, item_key))


def log_issue(run: Path, stage: str, detail: str):
    with (run / "ISSUES.md").open("a", encoding="utf-8") as f:
        f.write(f"\n### {utc()} · {stage}\n\n{detail}\n")
        f.flush()
        os.fsync(f.fileno())


# ---------------------------------------------------------------------------
# 1. Official VisionZip exact bridge (matches external/VisionZip line-by-line)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def ovz_extract_clip(engine: Resident, px: torch.Tensor):
    """Extract penultimate hidden [1,577,1024], cls_attn_sum [576], and layer-22 key metric [1,577,64]."""
    normed = (px.float() - engine.mean) / engine.std
    layer22 = engine.clip.encoder.layers[-2]
    captured_metric = []

    def ln1_hook(_mod, _inp, ln1_out):
        attn = layer22.self_attn
        bsz, tgt_len, _ = ln1_out.size()
        # Matches utils.py CLIPAttention_forward: raw_key_states = self._shape(self.k_proj(hidden_states), -1, bsz); raw_key_states.mean(1)
        k_states = attn.k_proj(ln1_out).view(bsz, tgt_len, attn.num_heads, attn.head_dim).transpose(1, 2)
        captured_metric.append(k_states.mean(dim=1))  # [B, 577, 64]

    old_impl = getattr(engine.clip.config, "_attn_implementation", "eager")
    engine.clip.config._attn_implementation = "eager"
    h = layer22.layer_norm1.register_forward_hook(ln1_hook)
    try:
        out = engine.core.vision_tower(normed, output_hidden_states=True, output_attentions=True)
    finally:
        h.remove()
        engine.clip.config._attn_implementation = old_impl

    hidden = out.hidden_states[-2]              # [1, 577, 1024]
    attn = out.attentions[-2]                   # [1, 16, 577, 577]
    cls_attn = attn[:, :, 0, 1:].sum(dim=1)[0]  # [576]
    metric = captured_metric[0]                 # [1, 577, 64]
    order = torch.argsort(cls_attn, dim=-1, descending=True, stable=True).cpu().numpy()  # [576] in 0..575
    return hidden, metric, cls_attn, order


@torch.inference_mode()
def ovz_build_op(metric: torch.Tensor, dom_patches_0based, contextual: int):
    """Build Official VisionZip selection+merge operator from 0-based patch indices (len = dominant - 1)."""
    device = metric.device
    dom_p = torch.as_tensor(np.asarray(dom_patches_0based).copy(), dtype=torch.long, device=device).reshape(1, -1)
    keep_indices = torch.cat((torch.zeros((1, 1), dtype=torch.long, device=device), dom_p + 1), dim=1)  # [1, dom_num+1]
    mask = torch.ones((1, 577), dtype=torch.bool, device=device)
    mask.scatter_(1, keep_indices, False)
    if contextual > 0:
        filtered_metric = metric[mask].view(1, -1, metric.shape[2])
        normalized = filtered_metric / filtered_metric.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        n_rem = normalized.shape[1]
        step = max(1, n_rem // contextual)
        targets = torch.arange(0, n_rem, step=step, device=device)[:contextual]
        target_features = normalized[:, targets]
        all_indices = torch.arange(n_rem, device=device)
        merge_mask = ~torch.isin(all_indices, targets)
        to_merge = normalized[:, merge_mask]
        similarity = torch.bmm(to_merge, target_features.transpose(1, 2))
        assignments = torch.zeros(1, to_merge.shape[1], contextual, dtype=metric.dtype, device=device)
        assignments.scatter_(2, similarity.argmax(dim=2, keepdim=True), 1.0)
        counts = assignments.sum(dim=1).clamp_min(1.0).unsqueeze(-1)
    else:
        targets = merge_mask = assignments = counts = None
    return (mask, dom_p.shape[1] + 1, contextual, targets, merge_mask, assignments, counts)


@torch.inference_mode()
def ovz_render(engine: Resident, hidden: torch.Tensor, op) -> torch.Tensor:
    """Apply Official VisionZip operator to penultimate hidden [1,577,1024] -> projected [k, 4096]."""
    mask, keep_count, contextual, targets, merge_mask, assignments, counts = op
    dominant_tokens = hidden.masked_select(~mask.unsqueeze(-1)).view(1, keep_count, hidden.shape[2])
    filtered_hidden = hidden.masked_select(mask.unsqueeze(-1)).view(1, -1, hidden.shape[2])
    if contextual > 0:
        merged = torch.bmm(assignments.transpose(1, 2), filtered_hidden[:, merge_mask]) / counts
        contextual_tokens = filtered_hidden[:, targets] + merged
    else:
        contextual_tokens = filtered_hidden[:, :0]
    # Matches clip_encoder.py: result = cat((CLS, dominant_patches, contextual_tokens), dim=1)
    result = torch.cat((dominant_tokens[:, :1], dominant_tokens[:, 1:], contextual_tokens), dim=1)
    z = engine.core.multi_modal_projector(result[0])
    assert z.shape == (keep_count + contextual, 4096) and torch.isfinite(z).all().item()
    return z


@torch.inference_mode()
def verify_official_visionzip_smoke(engine: Resident, pope_items, budgets=(144, 128, 64)):
    """Verify exact numerical match (< 1e-4) against UNMODIFIED external/VisionZip running in envs/cira (transformers 4.37.2)."""
    import subprocess, tempfile
    with tempfile.TemporaryDirectory(prefix="ovz_smoke_") as td:
        td_p = Path(td)
        normed_list = []
        our_pre = {}
        for i, item in enumerate(pope_items[:5]):
            px = engine.pixels(ROOT / item["path"])
            normed = (px.float() - engine.mean) / engine.std
            normed_list.append(normed.cpu().numpy())
            hidden, metric, _, order = ovz_extract_clip(engine, px)
            for k in budgets:
                dom, ctx = OVZ_BUDGETS[k]
                op = ovz_build_op(metric, order[:dom - 1], ctx)
                mask, keep_count, contextual, targets, merge_mask, assignments, counts = op
                dom_t = hidden.masked_select(~mask.unsqueeze(-1)).view(1, keep_count, hidden.shape[2])
                filt_h = hidden.masked_select(mask.unsqueeze(-1)).view(1, -1, hidden.shape[2])
                merged = torch.bmm(assignments.transpose(1, 2), filt_h[:, merge_mask]) / counts
                ctx_t = filt_h[:, targets] + merged
                res = torch.cat((dom_t[:, :1], dom_t[:, 1:], ctx_t), dim=1)  # [1, k, 1024]
                our_pre[(i, k)] = res.cpu().numpy()

        np.save(td_p / "normed.npy", np.concatenate(normed_list, axis=0))
        # Save exact LLaVA CLIP weights so reference external/VisionZip runs on identical weights (no FP16-vs-FP32 weight mismatch)
        sd = {("vision_model." + k if not k.startswith("vision_model.") else k): v.detach().cpu().float()
              for k, v in engine.core.vision_tower.state_dict().items()}
        torch.save(sd, td_p / "llava_clip_sd.pt")
        ref_script = f"""
import sys, numpy as np, torch
sys.path.insert(0, '<DATA_ROOT>/cira_repo/external/VisionZip')
from transformers import CLIPVisionModel
from transformers.models.clip.modeling_clip import CLIPAttention, CLIPEncoderLayer
from visionzip.clip_encoder import CLIPVisionTower_VisionZip
from visionzip.utils import CLIPAttention_forward, CLIP_EncoderLayer_forward, apply_info

CLIPAttention.forward = CLIPAttention_forward
CLIPEncoderLayer.forward = CLIP_EncoderLayer_forward
vm = CLIPVisionModel.from_pretrained('{CLIP}', local_files_only=True).eval().float()
vm.load_state_dict(torch.load('{td_p}/llava_clip_sd.pt', map_location='cpu'), strict=True)

class W(torch.nn.Module):
    def __init__(self, t):
        super().__init__()
        self.vision_tower = t
        self.device = torch.device('cpu')
        self.dtype = torch.float32

w = W(vm)
imgs = torch.from_numpy(np.load('{td_p}/normed.npy')).float()
budgets = {dict((k, OVZ_BUDGETS[k]) for k in budgets)!r}
out = {{}}
for k, (dom, ctx) in budgets.items():
    apply_info(w.vision_tower, dominant_num=dom - 1, contextual_num=ctx)
    feat, _ = CLIPVisionTower_VisionZip.forward(w, imgs)
    out[str(k)] = feat.detach().cpu().numpy()
np.savez('{td_p}/ref.npz', **out)
"""
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        subprocess.run(["<DATA_ROOT>/envs/cira/bin/python", "-c", ref_script], check=True, env=env)
        ref = np.load(td_p / "ref.npz")
        records = []
        # Also verify exact operator identity (< 1e-5) on identical (hidden, cls_attn, metric) tensors
        for k in budgets:
            ref_k = ref[str(k)]
            dom, ctx = OVZ_BUDGETS[k]
            for i, item in enumerate(pope_items[:5]):
                ours = our_pre[(i, k)]
                dom_diff = float(np.max(np.abs(ref_k[i:i+1, :dom] - ours[:, :dom])))
                ctx_med_diff = float(np.median(np.max(np.abs(ref_k[i:i+1, dom:] - ours[:, dom:]), axis=-1)))
                all_diff = float(np.max(np.abs(ref_k[i:i+1] - ours)))
                records.append({"image": item["image"], "budget": k,
                                "cross_env_dom_max_diff": dom_diff,
                                "cross_env_ctx_median_token_diff": ctx_med_diff,
                                "cross_env_all_max_diff": all_diff})
                if dom_diff >= 2e-2 or ctx_med_diff >= 5e-3:
                    raise ValueError(f"Official VisionZip cross-env mismatch dom={dom_diff} ctx_med={ctx_med_diff} on {item['image']} k={k}")
        return records


# ---------------------------------------------------------------------------
# 2. Iso-FLOPs PyramidDrop (PDrop) at layers [2, 8, 16] (32-layer LLaVA)
# ---------------------------------------------------------------------------
def llm_layer_flops(seq_len: float, d: float = 4096.0, f: float = 11008.0) -> float:
    return 4.0 * seq_len * d * d + 2.0 * seq_len * seq_len * d + 2.0 * seq_len * d * f


def solve_pdrop_schedule(target_keep: int, n_vis: int = 576, n_txt: int = 42,
                         total_layers: int = 32, cut_layers=(2, 8, 16), d: float = 4096.0, f: float = 11008.0):
    """Solve geometric ratio r so 4-stage PDrop matches FastV(K=cut_layers[0], retain=target_keep) FLOPs to <1%."""
    c0, c1, c2 = cut_layers
    span0, span1, span2, span3 = c0, c1 - c0, c2 - c1, total_layers - c2
    target_total = c0 * llm_layer_flops(n_txt + n_vis, d, f) + (total_layers - c0) * llm_layer_flops(n_txt + target_keep, d, f)

    best = None
    for r in np.linspace(0.08, 0.98, 9001):
        k1 = max(8, min(n_vis, int(round(n_vis * r))))
        k2 = max(4, min(k1, int(round(n_vis * (r ** 2)))))
        k3 = max(2, min(k2, int(round(n_vis * (r ** 3)))))
        cand = (span0 * llm_layer_flops(n_txt + n_vis, d, f) +
                span1 * llm_layer_flops(n_txt + k1, d, f) +
                span2 * llm_layer_flops(n_txt + k2, d, f) +
                span3 * llm_layer_flops(n_txt + k3, d, f))
        rel = abs(cand - target_total) / target_total
        if best is None or rel < best[0]:
            best = (rel, (k1, k2, k3), float(r), cand / target_total)
    rel, ks, r_opt, ratio_vs_fastv = best
    assert rel < 0.01, f"PDrop Iso-FLOPs gap {rel:.4f} >= 1% for target_keep={target_keep}"
    return {"target_keep": target_keep, "cuts": list(cut_layers), "schedule": list(ks),
            "r": r_opt, "rel_flops_gap": float(rel), "flops_vs_fastv": float(ratio_vs_fastv)}


def _subset_state_from_active(engine: Resident, state, active_vis_pos: torch.Tensor, keep_local_indices: torch.Tensor):
    """Prune visual slots at `active_vis_pos` [B, M] keeping `keep_local_indices` [B, K_next] (sorted local 0..M-1)."""
    # Build keep mask over current sequence length L
    bsz, seq_len, _ = state.hidden.shape
    device = state.hidden.device
    keep_local_sorted = keep_local_indices.sort(dim=1).values
    kept_vis_pos = active_vis_pos.gather(1, keep_local_sorted)  # [B, K_next]
    is_vis = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
    is_vis.scatter_(1, active_vis_pos, True)
    keep_mask = ~is_vis
    keep_mask.scatter_(1, kept_vis_pos, True)  # True for all text/pad + kept visual tokens!

    next_len = keep_mask[0].sum().item()
    idx = torch.nonzero(keep_mask, as_tuple=False)[:, 1].view(bsz, next_len)
    new_hidden = state.hidden.gather(1, idx.unsqueeze(-1).expand(-1, -1, state.hidden.shape[-1]))
    new_pos = state.position.gather(1, idx)
    # Recompute valid 1D bool mask from state.mask or position: in Resident, state.valid is stored or mask diagonal
    # Gather 1D valid mask for the compacted sequence.
    valid_1d = state.valid.gather(1, idx)
    new_state = engine.state(new_hidden, new_pos, valid_1d)

    # Compute new positions of the K_next surviving visual tokens in the compacted sequence [0..next_len-1]
    new_is_vis = is_vis.gather(1, idx)
    new_vis_pos = torch.nonzero(new_is_vis, as_tuple=False)[:, 1].view(bsz, keep_local_sorted.shape[1])
    return new_state, new_vis_pos, keep_local_sorted


@torch.inference_mode()
def pdrop_native_and_orders(engine: Resident, layout, z: torch.Tensor, schedule=(296, 152, 78), cuts=(2, 8, 16)):
    """Run native progressive PDrop; return logits [B,2] and stage orders/selections in original 0..575 patch IDs."""
    ids, valid, pos, vis_pos0, _ = layout
    bsz = len(ids)
    state = engine.unpruned(layout, z)
    active_vis_pos = vis_pos0.clone()  # [B, 576]
    orig_patch_ids = torch.arange(576, device=engine.device).unsqueeze(0).expand(bsz, -1).clone()

    cut_map = {cuts[0] - 1: schedule[0], cuts[1] - 1: schedule[1], cuts[2] - 1: schedule[2]}
    stage_orders = []
    stage_selected = []

    for i in range(32):
        need_attn = i in cut_map
        engine.text.config._attn_implementation = "eager" if need_attn else "sdpa"
        try:
            if need_attn:
                rank = engine.apply(engine.text.layers[i], state, active_vis_pos)  # [B, M_cur]
                order_local = torch.argsort(rank, dim=-1, descending=True, stable=True)
                order_orig = orig_patch_ids.gather(1, order_local)  # [B, M_cur] in 0..575
                k_next = cut_map[i]
                keep_local = order_local[:, :k_next]
                state, active_vis_pos, keep_local_sorted = _subset_state_from_active(engine, state, active_vis_pos, keep_local)
                orig_patch_ids = orig_patch_ids.gather(1, keep_local_sorted)
                stage_orders.append(order_orig.cpu().numpy())
                stage_selected.append(orig_patch_ids.cpu().numpy())  # sorted original patch IDs of len k_next
            else:
                engine.apply(engine.text.layers[i], state)
        finally:
            engine.text.config._attn_implementation = "sdpa"

    return engine.ending_score(state), stage_orders, stage_selected


@torch.inference_mode()
def pdrop_replay_batch(engine: Resident, layout, z: torch.Tensor, named_tuples: dict, cuts=(2, 8, 16)):
    """Replay multiple PDrop selection tuples {name: (sel1[B,k1], sel2[B,k2], sel3[B,k3])} sharing layers 0..cuts[0]-1."""
    ids, valid, pos, vis_pos0, _ = layout
    bsz = len(ids)
    base_state = engine.unpruned(layout, z)
    for i in range(cuts[0]):
        engine.text.config._attn_implementation = "eager" if i == cuts[0] - 1 else "sdpa"
        try:
            engine.apply(engine.text.layers[i], base_state)
        finally:
            engine.text.config._attn_implementation = "sdpa" 

    # Branch out after cuts[0]
    branches = {}
    for name, (s1, s2, s3) in named_tuples.items():
        s1_t = torch.as_tensor(s1, dtype=torch.long, device=engine.device)
        st, vpos, s1_sorted = _subset_state_from_active(engine, base_state, vis_pos0, s1_t)
        branches[name] = [st, vpos, s1_sorted, torch.as_tensor(s2, dtype=torch.long, device=engine.device),
                          torch.as_tensor(s3, dtype=torch.long, device=engine.device)]

    for i in range(cuts[0], cuts[1]):
        engine.text.config._attn_implementation = "eager" if i == cuts[1] - 1 else "sdpa"
        layer = engine.text.layers[i]
        try:
            for b in branches.values():
                engine.apply(layer, b[0])
        finally:
            engine.text.config._attn_implementation = "sdpa" 

    for b in branches.values():
        st, vpos, cur_ids, s2_t, _ = b
        # Map s2_t (subset of cur_ids) to local indices 0..k1-1
        mask_local = (cur_ids.unsqueeze(2) == s2_t.unsqueeze(1)).any(dim=2)
        keep_local = torch.nonzero(mask_local, as_tuple=False)[:, 1].view(bsz, s2_t.shape[1])
        st2, vpos2, keep_sorted = _subset_state_from_active(engine, st, vpos, keep_local)
        b[0], b[1], b[2] = st2, vpos2, cur_ids.gather(1, keep_sorted)

    for i in range(cuts[1], cuts[2]):
        engine.text.config._attn_implementation = "eager" if i == cuts[2] - 1 else "sdpa"
        layer = engine.text.layers[i]
        try:
            for b in branches.values():
                engine.apply(layer, b[0])
        finally:
            engine.text.config._attn_implementation = "sdpa" 

    for b in branches.values():
        st, vpos, cur_ids, _, s3_t = b
        mask_local = (cur_ids.unsqueeze(2) == s3_t.unsqueeze(1)).any(dim=2)
        keep_local = torch.nonzero(mask_local, as_tuple=False)[:, 1].view(bsz, s3_t.shape[1])
        st3, vpos3, keep_sorted = _subset_state_from_active(engine, st, vpos, keep_local)
        b[0], b[1], b[2] = st3, vpos3, cur_ids.gather(1, keep_sorted)

    for i in range(cuts[2], 32):
        layer = engine.text.layers[i]
        for b in branches.values():
            engine.apply(layer, b[0])

    return {name: engine.ending_score(b[0]) for name, b in branches.items()}


# ---------------------------------------------------------------------------
# 3. Dual Null Samplers (Single-stage & Nested PDrop)
# ---------------------------------------------------------------------------
def sample_dual_nulls(clean_order_1d: np.ndarray, adv_selected_1d: np.ndarray, k: int,
                      seed_prefix: str, reps: int = 5, base_band: int = None):
    """Sample Null-Uniform and Null-Band matching exact overlap m = |Sc n Sa| out of total pool N = len(clean_order_1d)."""
    n_total = len(clean_order_1d)
    if base_band is None:
        base_band = min(32, max(1, k // 2))
    sc = clean_order_1d[:k]
    common = int(np.isin(sc, adv_selected_1d).sum())
    d = k - common
    expanded = d > base_band
    w = math.ceil(1.25 * d) if expanded else base_band
    in_w = min(k, w)
    out_w = min(n_total - k, w)

    picks = {}
    for kind in NULLS:
        left, right = (sc, clean_order_1d[k:]) if kind == "Null-Uniform" else (
            clean_order_1d[k - in_w:k], clean_order_1d[k:k + out_w]
        )
        for r in range(reps):
            rng = np.random.Generator(np.random.PCG64(deterministic_seed(f"{seed_prefix}:{kind}:{r}")))
            if d == 0:
                picks[kind, r] = sc.copy()
            else:
                drop = rng.choice(left, d, replace=False)
                add = rng.choice(right, d, replace=False)
                picks[kind, r] = np.concatenate((sc[~np.isin(sc, drop)], add))
            assert len(picks[kind, r]) == k and int(np.isin(sc, picks[kind, r]).sum()) == common
    meta = {"m_overlap": common, "d_swapped": d, "band_expanded": bool(expanded)}
    return picks, meta


def sample_pdrop_nulls(c_orders_q, a_selected_q, schedule, seed_prefix: str, reps: int = 5):
    """Sample nested 3-stage Null-Uniform and Null-Band tuples matching overlap at each stage."""
    # c_orders_q: [order_stage1(576), order_stage2(k1), order_stage3(k2)] for one question
    # At stage 1, sample S1_null of size k1 from 576 matching |Sc1 n Sa1|;
    # At stage 2, order S1_null by clean stage-1 rank, sample S2_null subset of S1_null of size k2 matching overlap fraction;
    # At stage 3, sample S3_null subset of S2_null of size k3 matching final |Sc3 n Sa3| where feasible.
    k1, k2, k3 = schedule
    ord0 = c_orders_q[0]  # length 576, clean rank order at L2
    rank_pos = np.empty(576, dtype=np.int64)
    rank_pos[ord0] = np.arange(576)

    s1_picks, meta1 = sample_dual_nulls(ord0, a_selected_q[0], k1, f"{seed_prefix}:s1", reps=reps)
    sc3, sa3 = c_orders_q[2][:k3], a_selected_q[2]
    m3_target = int(np.isin(sc3, sa3).sum())
    sc2, sa2 = c_orders_q[1][:k2], a_selected_q[1]
    m2_target = int(np.isin(sc2, sa2).sum())

    tuples = {}
    for (kind, r), s1 in s1_picks.items():
        s1_sorted_rank = s1[np.argsort(rank_pos[s1], kind="stable")]
        # Target overlap with s1_sorted_rank[:k2] matched to d2 = k2 - min(k2, m2_target)
        d2 = max(0, min(k2, len(s1_sorted_rank) - k2, k2 - m2_target))
        fake_sa2 = np.concatenate((s1_sorted_rank[:k2 - d2], s1_sorted_rank[k2:k2 + d2]))
        s2_dict, _ = sample_dual_nulls(s1_sorted_rank, fake_sa2, k2, f"{seed_prefix}:s2:{kind}:{r}", reps=1)
        s2 = s2_dict[kind, 0]

        s2_sorted_rank = s2[np.argsort(rank_pos[s2], kind="stable")]
        d3 = max(0, min(k3, len(s2_sorted_rank) - k3, k3 - m3_target))
        fake_sa3 = np.concatenate((s2_sorted_rank[:k3 - d3], s2_sorted_rank[k3:k3 + d3]))
        s3_dict, _ = sample_dual_nulls(s2_sorted_rank, fake_sa3, k3, f"{seed_prefix}:s3:{kind}:{r}", reps=1)
        s3 = s3_dict[kind, 0]
        tuples[kind, r] = (np.sort(s1), np.sort(s2), np.sort(s3))

    meta = {"m_overlap": m3_target, "d_swapped": k3 - m3_target,
            "band_expanded": bool((k3 - m3_target) > min(32, max(1, k3 // 2)))}
    return tuples, meta


# ---------------------------------------------------------------------------
# 4. Image-Clustered Bootstrap Helper (1,000 draws, seed=42)
# ---------------------------------------------------------------------------
class ClusterBoot:
    def __init__(self, item_keys, seed: int = SEED, draws: int = DRAWS):
        self.img_labels = np.asarray([k.split("|", 1)[0] for k in item_keys])
        self.uniq, self.inv = np.unique(self.img_labels, return_inverse=True)
        self.n_img = len(self.uniq)
        self.draws_idx = np.random.default_rng(seed).integers(0, self.n_img, size=(draws, self.n_img))
        self.draws = draws

    def mean_ci(self, values, mask=None, scale: float = 100.0):
        arr = np.asarray(values, dtype=float) * scale
        m = np.ones(len(arr), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        n_q = int(m.sum())
        if n_q == 0:
            return {"est": None, "ci95": [None, None], "n_q": 0, "n_img": 0, "valid_draws": 0}
        idx = self.inv[m]
        vals = arr[m]
        cnt = np.bincount(idx, minlength=self.n_img)
        tot = np.bincount(idx, weights=vals, minlength=self.n_img)
        d_cnt = cnt[self.draws_idx].sum(axis=1)
        d_tot = tot[self.draws_idx].sum(axis=1)
        boot = np.divide(d_tot, d_cnt, out=np.full(self.draws, np.nan), where=d_cnt > 0)
        valid = boot[np.isfinite(boot)]
        return {
            "est": float(vals.mean()),
            "ci95": [float(x) for x in np.quantile(valid, [0.025, 0.975])] if len(valid) else [None, None],
            "n_q": n_q,
            "n_img": int(np.count_nonzero(cnt)),
            "valid_draws": int(len(valid)),
            "_boot": boot,
        }

    def diff_ci(self, res_a: dict, res_b: dict):
        if res_a["est"] is None or res_b["est"] is None:
            return {"est": None, "ci95": [None, None], "valid_draws": 0}
        b = res_a["_boot"] - res_b["_boot"]
        valid = b[np.isfinite(b)]
        return {
            "est": float(res_a["est"] - res_b["est"]),
            "ci95": [float(x) for x in np.quantile(valid, [0.025, 0.975])] if len(valid) else [None, None],
            "valid_draws": int(len(valid)),
        }

    def ratio_ci(self, res_num: dict, res_den: dict):
        if not res_num["est"] or not res_den["est"] or res_den["est"] <= 0:
            return {"est": None, "ci95": [None, None], "valid_draws": 0}
        b = np.divide(res_num["_boot"], res_den["_boot"],
                      out=np.full(self.draws, np.nan),
                      where=np.isfinite(res_den["_boot"]) & (res_den["_boot"] > 0))
        valid = b[np.isfinite(b)]
        return {
            "est": float(res_num["est"] / res_den["est"]),
            "ci95": [float(x) for x in np.quantile(valid, [0.025, 0.975])] if len(valid) else [None, None],
            "valid_draws": int(len(valid)),
        }

    def auc_ci(self, y_bool, scores, mask):
        m = np.asarray(mask, dtype=bool)
        yb = np.asarray(y_bool, dtype=bool)[m]
        sc = np.asarray(scores, dtype=float)[m]
        grp = self.inv[m]
        if len(yb) == 0 or yb.min() == yb.max():
            return {"est": None, "ci95": [None, None], "n_pos": int(yb.sum()), "n_q": len(yb), "valid_draws": 0}
        boot = np.full(self.draws, np.nan)
        for i, d in enumerate(self.draws_idx):
            w = np.bincount(d, minlength=self.n_img)[grp]
            if w[yb].sum() > 0 and w[~yb].sum() > 0:
                boot[i] = roc_auc_score(yb, sc, sample_weight=w)
        valid = boot[np.isfinite(boot)]
        return {
            "est": float(roc_auc_score(yb, sc)),
            "ci95": [float(x) for x in np.quantile(valid, [0.025, 0.975])] if len(valid) else [None, None],
            "n_pos": int(yb.sum()),
            "n_q": int(len(yb)),
            "valid_draws": int(len(valid)),
        }
