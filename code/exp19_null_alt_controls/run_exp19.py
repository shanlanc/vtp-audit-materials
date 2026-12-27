"""Exp19 End-to-End Runner (PREREG_exp19_v1.1): Positive Control for Null-Alt on InternVL3.5-8B + DivPrune.

Strictly implements locked PREREG_exp19_v1.1.md:
  - Preserves PREREG_exp19_v1.0.md, PREREG_exp19_v1.0.sha256, and gate0_exp19.json untouched.
  - Runs revised Check 2 (a)/(b)/(c) on the exact 97 v1.0 Check-2 images into gate0_exp19_v1.1.json,
    fixing SDPA backend to FLASH_ATTENTION (verified identical to v1.0 Gate 0 Check 1/3/4/5) for all runs.
  - Uses VTC-AUDIT public clean_selected as S_c in Stage A & B; logs sensitivity d_local in separate
    table `arms_d_local` without altering `arms` schema or adding any inference.
  - Imports model loading, prompts, shifts, generation, and scoring from E1's run_e1_model.py.
  - Imports selection rules, controls, attack, and bootstrap helpers from locked exp19_core.py.
  - Calls locked exp19_analyze.py for Stage A and Stage B verdicts & JSON metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "<DATA_ROOT>/hf_cache")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

EXP19_DIR = Path("./exp19")
E1_SCRIPTS_DIR = Path("./scripts")
OUT_DIR = Path("./runs/exp19")
E1_DB_PATH = Path("./runs/e1_internvl3_5_8b/e1_results.sqlite")
ADV_PIX_DIR = OUT_DIR / "stage_b_adv_pixels"

sys.path.insert(0, str(EXP19_DIR))
sys.path.insert(0, str(E1_SCRIPTS_DIR))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.nn.attention import SDPBackend, sdpa_kernel

import exp19_core as core
import run_e1_model as e1

MODEL_KIND = "internvl35"
MODEL_SLUG = "internvl3_5_8b"
STAGE_A_SHIFTS = ["jpeg_q50", "noise_s5", "blur_r1", "brightness_0p8"]
DOSES = [("05", 0.05), ("10", 0.10), ("20", 0.20)]
FIXED_SDPA_BACKEND = SDPBackend.FLASH_ATTENTION
FIXED_SDPA_NAME = "FLASH_ATTENTION"

MIN_FREE_BYTES = 5 * (1024 ** 3)
MAX_TOTAL_GPU_HOURS = 12.0
MAX_STAGE_A_HOURS = 4.0
MAX_STAGE_B_HOURS = 7.0
STAGE_A_SAFE_HOURS = 3.80
STAGE_B_SAFE_HOURS = 6.60


def check_disk_ok() -> float:
    free_b = shutil.disk_usage("<DATA_ROOT>/").free
    free_gb = free_b / (1024 ** 3)
    if free_b < MIN_FREE_BYTES:
        raise RuntimeError(f"DISK GUARD TRIGGERED: only {free_gb:.2f} GB free (< 5 GB) on <DATA_ROOT>/")
    return free_gb


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def write_progress(payload: Dict[str, Any]) -> None:
    payload = dict(payload)
    payload["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    payload["free_gb"] = round(shutil.disk_usage("<DATA_ROOT>/").free / (1024 ** 3), 2)
    (OUT_DIR / "progress.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


# Runtime AST loader for VTC-AUDIT official DivPrune reference (Gate 0 Check 2a).
# Set VTC_AUDIT_NB to the local path of codes/03_VTC_AUDIT_InternVL3_5_8B.ipynb from
# https://github.com/IsaacLi74/VTC-AUDIT (commit 633b1bb34073400c88ee579471c9e9e0d6384ef7).
def vtc_official_divprune_order(features: torch.Tensor, max_k: int) -> torch.Tensor:
    import ast as _ast
    nb_env = os.environ.get("VTC_AUDIT_NB", "")
    nb_path = Path(nb_env) if nb_env else Path("VTC_AUDIT/codes/03_VTC_AUDIT_InternVL3_5_8B.ipynb")
    if not nb_path.is_file():
        raise FileNotFoundError(
            "Official VTC-AUDIT notebook not found. Clone https://github.com/IsaacLi74/VTC-AUDIT "
            "(commit 633b1bb34073400c88ee579471c9e9e0d6384ef7) and set VTC_AUDIT_NB to "
            "codes/03_VTC_AUDIT_InternVL3_5_8B.ipynb to run Gate 0 Check 2(a)."
        )
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    ns: Dict[str, Any] = {"torch": torch, "F": F}
    for cell in nb.get("cells", []):
        src = "".join(cell.get("source", []))
        if "def divprune_order" in src:
            tree = _ast.parse(src, filename=str(nb_path))
            fn_node = next((n for n in tree.body if isinstance(n, _ast.FunctionDef) and n.name == "divprune_order"), None)
            if fn_node is not None:
                mod = _ast.Module(body=[fn_node], type_ignores=[])
                exec(compile(mod, str(nb_path), "exec"), ns)
                break
    if "divprune_order" not in ns:
        raise RuntimeError(f"divprune_order definition not found in {nb_path}")
    return ns["divprune_order"](features, max_k)


def min_pairwise_cosine_dist(features: torch.Tensor, sel: Sequence[int]) -> float:
    idx = torch.tensor(sorted(sel), dtype=torch.long, device=features.device)
    x = F.normalize(features[idx].float(), dim=-1, eps=1e-12)
    dist = 1.0 - x @ x.T
    dist.fill_diagonal_(float("inf"))
    return float(dist.min().item())


# ------------------------------------------------------------------ SQLite
def init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS arms (
            stage TEXT NOT NULL,
            uid TEXT NOT NULL,
            cond TEXT NOT NULL,
            arm TEXT NOT NULL,
            draw INTEGER NOT NULL,
            dose TEXT NOT NULL,
            bench TEXT NOT NULL,
            shift_family TEXT NOT NULL,
            cluster_id TEXT NOT NULL,
            d INTEGER NOT NULL,
            keep_key REAL NOT NULL,
            full_credit INTEGER NOT NULL,
            PRIMARY KEY (stage, uid, cond, arm, dose, draw)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS arms_d_local (
            stage TEXT NOT NULL,
            uid TEXT NOT NULL,
            cond TEXT NOT NULL,
            arm TEXT NOT NULL,
            draw INTEGER NOT NULL,
            dose TEXT NOT NULL,
            d_local INTEGER NOT NULL,
            c_pub_vs_local_d INTEGER NOT NULL,
            PRIMARY KEY (stage, uid, cond, arm, dose, draw)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS arm_preds (
            stage TEXT NOT NULL,
            uid TEXT NOT NULL,
            cond TEXT NOT NULL,
            arm TEXT NOT NULL,
            draw INTEGER NOT NULL,
            dose TEXT NOT NULL,
            prediction TEXT NOT NULL,
            score REAL NOT NULL,
            selected_json TEXT NOT NULL,
            PRIMARY KEY (stage, uid, cond, arm, dose, draw)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS uid_meta (
            stage TEXT NOT NULL,
            uid TEXT NOT NULL,
            bench TEXT NOT NULL,
            imp_method TEXT NOT NULL,
            clean_full_pred TEXT NOT NULL,
            answer_ids_json TEXT NOT NULL,
            importance_json TEXT NOT NULL,
            masks_json TEXT NOT NULL,
            PRIMARY KEY (stage, uid)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS unit_done (
            stage TEXT NOT NULL,
            uid TEXT NOT NULL,
            cond TEXT NOT NULL,
            elapsed_s REAL NOT NULL,
            PRIMARY KEY (stage, uid, cond)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS dropped_uids (
            stage TEXT NOT NULL,
            uid TEXT NOT NULL,
            bench TEXT NOT NULL,
            reason TEXT NOT NULL,
            PRIMARY KEY (stage, uid)
        )
    """)
    conn.commit()
    return conn


# ------------------------------------------------------------------ Data & Cohorts
def load_cohorts() -> Dict[str, Any]:
    records = {r["uid"]: r for r in json.loads((e1.DATA_DIR / "records_seed42.json").read_text(encoding="utf-8"))}
    elig = e1.load_eligible_items(MODEL_SLUG)

    stage_a_df = elig[elig["shift_key"].isin(STAGE_A_SHIFTS)].copy()
    stage_a_df = stage_a_df.sort_values(["bench", "uid", "shift_key"]).reset_index(drop=True)

    pq = pd.read_parquet(e1.VTC_PUBLIC / MODEL_SLUG / "results.parquet")
    full_c = pq[(pq["method"] == "full") & (pq["shift_key"] == "clean")].set_index("uid")
    comp_c = pq[(pq["method"] == "divprune") & (pq["shift_key"] == "clean") & (pq["support_mode"] == "clean")].set_index("uid")

    ub_rows = []
    tune_uids: List[str] = []
    for bench in ("chartqa", "textvqa"):
        b_uids = sorted(u for u in full_c.index if full_c.loc[u, "bench"] == bench)
        ub_b = [u for u in b_uids if bool(full_c.loc[u, "full_credit"]) and bool(comp_c.loc[u, "full_credit"])]
        ub_clusters = set(full_c.loc[ub_b, "cluster_id"].astype(str).tolist())
        for u in ub_b:
            r = comp_c.loc[u]
            ub_rows.append({
                "uid": u,
                "bench": bench,
                "cluster_id": str(r["cluster_id"]),
                "k": int(r["k"]),
                "n_visual_tokens": int(r["n_visual_tokens"]),
                "grid_t": int(r["grid_t"]),
                "grid_h": int(r["grid_h"]),
                "grid_w": int(r["grid_w"]),
                "clean_selected": json.loads(r["clean_selected"]),
            })

        non_ub = [
            u for u in b_uids
            if (u not in set(ub_b)) and (str(full_c.loc[u, "cluster_id"]) not in ub_clusters)
        ]
        prio = sorted(u for u in non_ub if bool(full_c.loc[u, "full_credit"]) and not bool(comp_c.loc[u, "full_credit"]))
        rest = sorted(u for u in non_ub if u not in set(prio))
        rng = np.random.default_rng(core.prereg_seed("Exp19", "tune", bench))
        if len(prio) >= 20:
            picked = rng.choice(prio, size=20, replace=False).tolist()
        else:
            need = 20 - len(prio)
            extra = rng.choice(rest, size=need, replace=False).tolist()
            picked = prio + extra
        tune_uids.extend(picked)

    tune_rows = []
    for u in tune_uids:
        r = comp_c.loc[u]
        tune_rows.append({
            "uid": u,
            "bench": str(r["bench"]),
            "cluster_id": str(r["cluster_id"]),
            "k": int(r["k"]),
            "n_visual_tokens": int(r["n_visual_tokens"]),
            "grid_t": int(r["grid_t"]),
            "grid_h": int(r["grid_h"]),
            "grid_w": int(r["grid_w"]),
            "clean_selected": json.loads(r["clean_selected"]),
        })

    assert len({x["cluster_id"] for x in ub_rows} & {x["cluster_id"] for x in tune_rows}) == 0
    return {
        "records": records,
        "elig": elig,
        "stage_a_df": stage_a_df,
        "ub_rows": ub_rows,
        "tune_rows": tune_rows,
        "comp_c": comp_c,
    }


# ------------------------------------------------------------------ Model Interfaces
class Exp19Interface:
    def __init__(self, runner: e1.VLMRunner):
        self.runner = runner
        for p in self.runner.model.parameters():
            p.requires_grad_(False)
        self.dev = self.runner.device
        ip = self.runner.processor.image_processor
        self.mean = torch.tensor(ip.image_mean, dtype=torch.float32, device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor(ip.image_std, dtype=torch.float32, device=self.dev).view(1, 3, 1, 1)
        self.grad_ckpt_enabled = False

    def _to_normal_ctx(self, ctx: e1.VisualContext) -> e1.VisualContext:
        with torch.inference_mode(False):
            return e1.VisualContext(
                ctx.record_uid,
                ctx.input_ids.clone(),
                ctx.full_embeddings.clone(),
                ctx.full_position_ids.clone(),
                ctx.image_mask.clone(),
                ctx.image_positions.clone(),
                ctx.visual_embeds.clone(),
                ctx.grid_t,
                ctx.grid_h,
                ctx.grid_w,
            )

    def get_clean_px_and_ctx(self, rec: Dict[str, Any], clean_img: Image.Image) -> Tuple[torch.Tensor, e1.VisualContext]:
        with torch.no_grad():
            batch = self.runner.processed_inputs(rec, clean_img)
            pv = batch["pixel_values"]
            px = (pv.float() * self.std + self.mean).clamp(0.0, 1.0).detach().clone()
        with sdpa_kernel(FIXED_SDPA_BACKEND):
            ctx = self._to_normal_ctx(self.runner.prepare_context(rec, clean_img))
        return px, ctx

    def prepare_shifted_ctx(self, rec: Dict[str, Any], shifted_img: Image.Image) -> e1.VisualContext:
        with sdpa_kernel(FIXED_SDPA_BACKEND):
            return self.runner.prepare_context(rec, shifted_img)

    def generate_single_fixed(self, ctx: e1.VisualContext, selected_list: List[int], max_new_tokens: int) -> Dict[str, Any]:
        with sdpa_kernel(FIXED_SDPA_BACKEND):
            return self.runner.generate_single(ctx, selected_list, max_new_tokens)

    def feature_fn(self, px: torch.Tensor) -> torch.Tensor:
        pv = ((px.float() - self.mean) / self.std).to(dtype=torch.bfloat16)
        with sdpa_kernel(FIXED_SDPA_BACKEND):
            out = self.runner.model.get_image_features(pixel_values=pv, return_dict=True)
        v = out.pooler_output
        if isinstance(v, (list, tuple)):
            return torch.cat([x.reshape(-1, x.shape[-1]) for x in v], dim=0)
        return v.reshape(-1, v.shape[-1])

    def replace_ctx_visual(self, base_ctx: e1.VisualContext, new_visual: torch.Tensor) -> e1.VisualContext:
        emb = base_ctx.full_embeddings.detach().clone()
        emb[0, base_ctx.image_positions] = new_visual.detach().to(dtype=emb.dtype)
        return e1.VisualContext(
            base_ctx.record_uid,
            base_ctx.input_ids,
            emb,
            base_ctx.full_position_ids,
            base_ctx.image_mask,
            base_ctx.image_positions,
            new_visual.detach(),
            base_ctx.grid_t,
            base_ctx.grid_h,
            base_ctx.grid_w,
        )

    @torch.no_grad()
    def clean_full_answer_ids(self, ctx: e1.VisualContext, max_new_tokens: int) -> Tuple[str, torch.Tensor]:
        all_vis = list(range(ctx.n_visual_tokens))
        prefix, positions = self.runner._build_prefix(ctx, all_vis)
        plen = prefix.shape[1]
        with sdpa_kernel(FIXED_SDPA_BACKEND):
            output = self.runner.model(
                inputs_embeds=prefix,
                attention_mask=torch.ones((1, plen), dtype=torch.long, device=self.dev),
                position_ids=positions,
                cache_position=torch.arange(plen, device=self.dev),
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
            past = output.past_key_values
            generated: List[int] = []
            non_stop: List[int] = []
            last_pos = positions[:, -1:].clone()
            first_non_stop_fallback: Optional[int] = None
            for step in range(max_new_tokens):
                logits = output.logits[:, -1].float()
                tok = torch.argmax(logits, dim=-1)
                tid = int(tok.item())
                if step == 0 and tid in self.runner.stop_ids:
                    masked = logits.clone()
                    for sid in self.runner.stop_ids:
                        if 0 <= sid < masked.shape[-1]:
                            masked[0, sid] = -float("inf")
                    first_non_stop_fallback = int(torch.argmax(masked, dim=-1).item())
                generated.append(tid)
                if tid in self.runner.stop_ids:
                    break
                non_stop.append(tid)
                length = plen + step + 1
                output = self.runner.model(
                    input_ids=tok.view(1, 1),
                    attention_mask=torch.ones((1, length), dtype=torch.long, device=self.dev),
                    position_ids=last_pos + (step + 1),
                    cache_position=torch.tensor([length - 1], device=self.dev),
                    past_key_values=past,
                    use_cache=True,
                    logits_to_keep=1,
                    return_dict=True,
                )
                past = output.past_key_values
        pred = self.runner.tokenizer.decode(generated, skip_special_tokens=True).strip()
        if not non_stop:
            non_stop = [first_non_stop_fallback if first_non_stop_fallback is not None else generated[0]]
        return pred, torch.tensor(non_stop, dtype=torch.long, device=self.dev)

    def _forward_answer_logits(
        self,
        ctx: e1.VisualContext,
        visual: torch.Tensor,
        answer_ids: torch.Tensor,
        selected_list: Optional[List[int]] = None,
    ) -> torch.Tensor:
        base_emb = ctx.full_embeddings.detach().clone()
        img_pos = ctx.image_positions.detach().clone()
        ans_ids = answer_ids.detach().clone()
        row_zeros = torch.zeros(len(img_pos), dtype=torch.long, device=self.dev)
        emb_full = base_emb.index_put((row_zeros, img_pos), visual.to(dtype=base_emb.dtype))
        if selected_list is not None:
            sel = torch.tensor(sorted(selected_list), dtype=torch.long, device=self.dev)
            keep = ~ctx.image_mask.detach().clone()
            keep[img_pos[sel]] = True
            prefix = emb_full[:, keep]
        else:
            prefix = emb_full
        plen = prefix.shape[1]
        T = int(ans_ids.shape[0])
        if T > 1:
            ans_emb = self.runner.input_embeddings()(ans_ids[:-1].unsqueeze(0)).detach()
            full_in = torch.cat([prefix, ans_emb], dim=1)
        else:
            full_in = prefix
        seq_len = full_in.shape[1]
        pos = torch.arange(seq_len, device=self.dev).view(1, -1)
        attn = torch.ones((1, seq_len), dtype=torch.long, device=self.dev)
        with sdpa_kernel(FIXED_SDPA_BACKEND):
            out = self.runner.model(
                inputs_embeds=full_in,
                attention_mask=attn,
                position_ids=pos,
                use_cache=False,
                return_dict=True,
            )
        return out.logits[0, plen - 1 : plen - 1 + T, :]

    def compute_importance(
        self, ctx: e1.VisualContext, answer_ids: torch.Tensor, method: str = "grad"
    ) -> torch.Tensor:
        z = ctx.visual_embeds.detach()
        if method == "grad":
            try:
                imp = core.grad_importance(
                    lambda v: self._forward_answer_logits(ctx, v, answer_ids, selected_list=None),
                    z,
                    answer_ids,
                )
                return imp.detach()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if not self.grad_ckpt_enabled and hasattr(self.runner.model, "language_model"):
                    self.runner.model.language_model.gradient_checkpointing_enable()
                    self.grad_ckpt_enabled = True
                imp = core.grad_importance(
                    lambda v: self._forward_answer_logits(ctx, v, answer_ids, selected_list=None),
                    z,
                    answer_ids,
                )
                return imp.detach()
        raise ValueError(f"Unsupported importance method: {method}")


# ------------------------------------------------------------------ Gate 0 v1.1 (Revised Check 2 ONLY)
def run_gate0_v11_check2(iface: Exp19Interface, cohorts: Dict[str, Any], g0_v10: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    records = cohorts["records"]
    elig = cohorts["elig"]
    runner = iface.runner

    # Exact same 100 sampled pairs -> 97 unique uids as v1.0 Gate 0 Check 1/2
    rng1 = np.random.default_rng(core.prereg_seed("Exp19", "gate0_replay"))
    idx100 = sorted(rng1.choice(len(elig), size=100, replace=False).tolist())
    g1_df = elig.iloc[idx100].reset_index(drop=True)
    uniq_rows = g1_df.drop_duplicates("uid").reset_index(drop=True)
    n_imgs = len(uniq_rows)
    assert n_imgs == g0_v10["check2_selection_parity"]["n_uids"], f"Expected {g0_v10['check2_selection_parity']['n_uids']}, got {n_imgs}"

    print(f"=== [Gate 0 v1.1 Check 2] Running (a)(b)(c) on exact {n_imgs} v1.0 Check-2 images (fixed backend={FIXED_SDPA_NAME}) ===", flush=True)
    a_exact = 0
    b_exact = 0
    pub_vs_flash: List[float] = []
    flash_vs_math: List[float] = []
    min_dist_ratios: List[float] = []

    for i, row in enumerate(uniq_rows.itertuples(index=False)):
        rec = records[row.uid]
        img = Image.open(e1.DATA_DIR / rec["image_rel"]).convert("RGB")
        c_pub = json.loads(row.clean_selected)
        k = int(row.k)

        # Pass 1 with fixed FLASH_ATTENTION
        with sdpa_kernel(FIXED_SDPA_BACKEND):
            ctx1 = runner.prepare_context(rec, img)
        z1 = ctx1.visual_embeds.detach()
        sel_core_1 = core.divprune_select(z1, k)
        sel_vtc_official = sorted(vtc_official_divprune_order(z1, k).cpu().tolist())
        if sel_core_1 == sel_vtc_official:
            a_exact += 1

        # Pass 2 from pixels with same fixed FLASH_ATTENTION
        with sdpa_kernel(FIXED_SDPA_BACKEND):
            ctx2 = runner.prepare_context(rec, img)
        sel_core_2 = core.divprune_select(ctx2.visual_embeds.detach(), k)
        if sel_core_1 == sel_core_2:
            b_exact += 1

        # MATH backend on same image
        with sdpa_kernel(SDPBackend.MATH):
            ctx_m = runner.prepare_context(rec, img)
        sel_math = core.divprune_select(ctx_m.visual_embeds.detach(), k)

        pub_vs_flash.append(core.swap_count(c_pub, sel_core_1) / float(k))
        flash_vs_math.append(core.swap_count(sel_core_1, sel_math) / float(k))

        md_pub = min_pairwise_cosine_dist(z1, c_pub)
        md_loc = min_pairwise_cosine_dist(z1, sel_core_1)
        min_dist_ratios.append(md_pub / max(md_loc, 1e-12))

        del ctx1, ctx2, ctx_m
        if (i + 1) % 25 == 0 or (i + 1) == n_imgs:
            print(
                f"[gate0_v1.1/c2] {i+1}/{n_imgs} | (a) core==vtc: {a_exact}/{i+1} | (b) repeat: {b_exact}/{i+1} "
                f"| pub_vs_flash={np.mean(pub_vs_flash)*100:.2f}% | flash_vs_math={np.mean(flash_vs_math)*100:.2f}%",
                flush=True,
            )

    a_pass = bool(a_exact == n_imgs)
    b_pass = bool(b_exact == n_imgs)
    same_backend_as_v10 = bool(abs(float(np.mean(pub_vs_flash)) - float(g0_v10["check2_selection_parity"]["mean_swap_frac"])) < 1e-9)

    def summarize(arr: List[float]) -> Dict[str, float]:
        a = np.asarray(arr, dtype=float)
        return {"mean": float(a.mean()), "median": float(np.median(a)), "max": float(a.max()), "min": float(a.min())}

    all_pass_v11 = bool(
        g0_v10["check1_replay"]["pass"]
        and a_pass
        and b_pass
        and g0_v10["check3_grad_pathway"]["pass"]
        and g0_v10["check4_importance"]["pass"]
        and g0_v10["check5_swap_match_50"]["pass"]
        and same_backend_as_v10
    )

    rep = {
        "prereg_version": "PREREG_exp19_v1.1",
        "v1_0_check2_passed": False,
        "v1_0_check2_mean_swap_frac": g0_v10["check2_selection_parity"]["mean_swap_frac"],
        "fixed_sdpa_backend": FIXED_SDPA_NAME,
        "same_backend_as_v1_0_gate0": same_backend_as_v10,
        "n_images": n_imgs,
        "elapsed_s": time.time() - t0,
        "check2_v1_1_a_core_vs_vtc_official": {
            "exact_matches": a_exact,
            "n_images": n_imgs,
            "match_rate": a_exact / float(n_imgs),
            "pass": a_pass,
        },
        "check2_v1_1_b_repeat_determinism": {
            "exact_matches": b_exact,
            "n_images": n_imgs,
            "match_rate": b_exact / float(n_imgs),
            "fixed_sdpa_backend": FIXED_SDPA_NAME,
            "pass": b_pass,
        },
        "check2_v1_1_c_sensitivity_records": {
            "n_images": n_imgs,
            "pub_vs_local_flash_swap_frac": summarize(pub_vs_flash),
            "local_flash_vs_math_swap_frac": summarize(flash_vs_math),
            "min_pairwise_cosdist_ratio_pub_over_local": summarize(min_dist_ratios),
            "note_on_v1_0_vs_diagnostic_sample": (
                "The earlier 22.21% figure came from all 97 unique stratified 4-benchmark images in Gate 0 Check 2, "
                "whereas the earlier quick 4-backend diagnostic (13.8%-19.1%) used only the first 12 ChartQA images "
                "(elig.drop_duplicates('uid').head(12)). All (c) numbers above are computed on the exact same 97 images."
            ),
        },
        "reused_v1_0_checks": {
            "check1_replay_pass": g0_v10["check1_replay"]["pass"],
            "check3_grad_pathway_pass": g0_v10["check3_grad_pathway"]["pass"],
            "check4_importance_pass": g0_v10["check4_importance"]["pass"],
            "check5_swap_match_50_pass": g0_v10["check5_swap_match_50"]["pass"],
            "importance_method": g0_v10["importance_method"],
            "timing_benchmark_5": g0_v10["timing_benchmark_5"],
        },
        "all_pass": all_pass_v11,
    }
    (OUT_DIR / "gate0_exp19_v1.1.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"=== [Gate 0 v1.1] ALL_PASS={all_pass_v11} | (a)={a_exact}/{n_imgs} (b)={b_exact}/{n_imgs} same_backend_as_v10={same_backend_as_v10} ===", flush=True)
    return rep


# ------------------------------------------------------------------ Stage A
def run_stage_a(
    iface: Exp19Interface,
    cohorts: Dict[str, Any],
    conn: sqlite3.Connection,
    g0_v10: Dict[str, Any],
    deviations: List[str],
    t_exp_start: float,
) -> Dict[str, Any]:
    t_a0 = time.time()
    records = cohorts["records"]
    df_a = cohorts["stage_a_df"].copy()
    imp_method = g0_v10["importance_method"]

    uid_order = sorted(
        df_a["uid"].unique().tolist(),
        key=lambda u: (core.prereg_seed("Exp19", "order", u), u),
    )

    est_a_h = g0_v10["timing_benchmark_5"]["extrapolated_stage_A_hours"]
    if est_a_h > STAGE_A_SAFE_HOURS:
        frac = STAGE_A_SAFE_HOURS / est_a_h
        keep_n_uids = max(1, int(math.floor(len(uid_order) * frac)))
        uid_order = uid_order[:keep_n_uids]
        df_a = df_a[df_a["uid"].isin(set(uid_order))].copy()
        msg = f"Stage A time extrapolation {est_a_h:.2f}h > {STAGE_A_SAFE_HOURS:.2f}h; trimmed deterministically via prereg_seed('Exp19','order',uid) to {keep_n_uids} uids ({len(df_a)} pairs)."
        print(f"[stageA] {msg}", flush=True)
        deviations.append(msg)

    if len(df_a) < 2000:
        msg = f"Stage A has only {len(df_a)} pairs (< 2000 minimum per PREREG §8); marking UNESTIMATED."
        print(f"[stageA] {msg}", flush=True)
        deviations.append(msg)
        return {"status": "UNESTIMATED", "n_pairs_planned": len(df_a), "elapsed_s": 0.0}

    done_units = set(conn.execute("SELECT uid, cond FROM unit_done WHERE stage='A'").fetchall())
    dropped_uids = set(r[0] for r in conn.execute("SELECT uid FROM dropped_uids WHERE stage='A'").fetchall())
    uid_to_rows = {u: list(g.itertuples(index=False)) for u, g in df_a.groupby("uid", sort=False)}
    total_pairs = len(df_a)
    print(f"=== [Stage A] Starting: {len(uid_order)} uids, {total_pairs} pairs ({len(done_units)} done, {len(dropped_uids)} dropped) ===", flush=True)

    n_sess_pairs = 0
    for u_idx, uid in enumerate(uid_order):
        if uid in dropped_uids:
            continue
        rows = uid_to_rows[uid]
        pending = [r for r in rows if (uid, r.shift_key) not in done_units]
        if not pending:
            continue

        check_disk_ok()
        el_a_h = (time.time() - t_a0) / 3600.0
        el_tot_h = (time.time() - t_exp_start) / 3600.0
        if el_a_h >= MAX_STAGE_A_HOURS or el_tot_h >= MAX_TOTAL_GPU_HOURS:
            msg = f"Stage A hit time cap ({el_a_h:.2f}h stage / {el_tot_h:.2f}h total) after {len(done_units)}/{total_pairs} pairs; stopping Stage A cleanly."
            print(f"[stageA] {msg}", flush=True)
            deviations.append(msg)
            break

        rec = records[uid]
        clean_img = Image.open(e1.DATA_DIR / rec["image_rel"]).convert("RGB")
        _, clean_ctx = iface.get_clean_px_and_ctx(rec, clean_img)
        z = clean_ctx.visual_embeds.detach()
        r0 = pending[0]
        c = json.loads(r0.clean_selected)
        k = int(r0.k)
        c_local = core.divprune_select(z, k)
        c_pub_vs_loc = core.swap_count(c, c_local)
        G = (int(r0.grid_t), int(r0.grid_h), int(r0.grid_w))
        mnt = e1.MAX_NEW_TOKENS[r0.bench]

        clean_pred, ans_ids = iface.clean_full_answer_ids(clean_ctx, mnt)
        imp = iface.compute_importance(clean_ctx, ans_ids, method=imp_method)
        M = {q: core.key_mask(imp, c, math.ceil(r * k)) for q, r in DOSES}
        alt = core.alt_pool(z, k, MODEL_KIND, uid)
        cand = core.heldout_starts(z, MODEL_KIND, uid, avoid=M["20"], n=32)

        dose_arms: Dict[str, Dict[str, List[List[int]]]] = {}
        drop_reason = None
        for q, _ in DOSES:
            starts, KEY = core.key_draws(z, k, M[q], c, alt, cand)
            dK = [core.swap_count(c, s) for s in KEY]
            RND = []
            for r_i, s_i in enumerate(starts):
                rp, _ = core.rnd_pool(z, k, M[q], c, G, start=s_i)
                if not rp:
                    drop_reason = f"empty_rnd_pool_dose_{q}_draw_{r_i}"
                    break
                RND.append(core.closest(rp, c, dK[r_i], 3)[0][r_i])
            if drop_reason is not None:
                break
            ALT, _ = core.closest(alt, c, round(sum(dK) / 3))
            dose_arms[q] = {"KEY": KEY, "RND": RND, "ALT": ALT}

        del clean_ctx
        if drop_reason is not None:
            conn.execute("INSERT OR REPLACE INTO dropped_uids VALUES (?,?,?,?)", ("A", uid, r0.bench, drop_reason))
            conn.commit()
            dropped_uids.add(uid)
            continue

        conn.execute(
            "INSERT OR REPLACE INTO uid_meta VALUES (?,?,?,?,?,?,?,?)",
            (
                "A", uid, r0.bench, imp_method, clean_pred,
                json.dumps(ans_ids.cpu().tolist()),
                json.dumps([round(float(x), 6) for x in imp.cpu().tolist()]),
                json.dumps({q: M[q].nonzero().view(-1).cpu().tolist() for q, _ in DOSES}),
            ),
        )

        for row in pending:
            t_p = time.time()
            sh_img = e1.apply_shift(clean_img, e1.SHIFT_SPECS[row.shift_key], uid)
            sh_ctx = iface.prepare_shifted_ctx(rec, sh_img)
            dyn_sel = json.loads(row.selected)

            specs: List[Tuple[str, int, str, List[int], int, float]] = [
                ("frozen", 0, "", c, 0, 1.0),
                ("dynamic", 0, "", dyn_sel, core.swap_count(c, dyn_sel), core.key_retention(dyn_sel, c, M["20"])),
            ]
            for q, _ in DOSES:
                for arm_name in ("KEY", "RND", "ALT"):
                    for draw_i, sel in enumerate(dose_arms[q][arm_name]):
                        specs.append((
                            arm_name, draw_i, q, sel,
                            core.swap_count(c, sel),
                            core.key_retention(sel, c, M[q]),
                        ))

            cache: Dict[Tuple[int, ...], Tuple[str, float, int]] = {}
            arm_rows, dloc_rows, pred_rows = [], [], []
            for arm_name, draw_i, dose_s, sel, d_val, kk in specs:
                tk = tuple(sorted(sel))
                if tk not in cache:
                    out = iface.generate_single_fixed(sh_ctx, list(tk), mnt)
                    sc = e1.score_record(row.bench, out["prediction"], rec)
                    fc = int(sc >= 1.0 - e1.SCORE_EPS)
                    cache[tk] = (out["prediction"], float(sc), fc)
                pred_s, sc_v, fc_v = cache[tk]
                arm_rows.append((
                    "A", uid, row.shift_key, arm_name, draw_i, dose_s,
                    row.bench, row.shift_family, str(row.cluster_id),
                    int(d_val), float(kk), int(fc_v),
                ))
                dloc_rows.append((
                    "A", uid, row.shift_key, arm_name, draw_i, dose_s,
                    int(core.swap_count(c_local, sel)), int(c_pub_vs_loc),
                ))
                pred_rows.append((
                    "A", uid, row.shift_key, arm_name, draw_i, dose_s,
                    pred_s, sc_v, json.dumps(list(tk)),
                ))

            conn.executemany("INSERT OR REPLACE INTO arms VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", arm_rows)
            conn.executemany("INSERT OR REPLACE INTO arms_d_local VALUES (?,?,?,?,?,?,?,?)", dloc_rows)
            conn.executemany("INSERT OR REPLACE INTO arm_preds VALUES (?,?,?,?,?,?,?,?,?)", pred_rows)
            conn.execute("INSERT OR REPLACE INTO unit_done VALUES (?,?,?,?)", ("A", uid, row.shift_key, time.time() - t_p))
            conn.commit()
            done_units.add((uid, row.shift_key))
            n_sess_pairs += 1
            del sh_ctx

            if n_sess_pairs % 10 == 0 or len(done_units) == total_pairs:
                el = time.time() - t_a0
                rate = n_sess_pairs / max(el, 1e-6)
                rem = max(0, total_pairs - len(done_units))
                eta_m = (rem / max(rate, 1e-6)) / 60.0
                write_progress({
                    "stage": "A",
                    "status": "RUNNING",
                    "done_pairs": len(done_units),
                    "total_pairs": total_pairs,
                    "dropped_uids": len(dropped_uids),
                    "pct": round(100.0 * len(done_units) / max(1, total_pairs), 2),
                    "rate_pairs_per_sec": round(rate, 3),
                    "eta_minutes": round(eta_m, 1),
                    "elapsed_minutes": round(el / 60.0, 1),
                })
                if n_sess_pairs % 100 == 0 or len(done_units) == total_pairs:
                    print(f"[stageA] {len(done_units)}/{total_pairs} ({100*len(done_units)/total_pairs:.1f}%) | dropped_uids={len(dropped_uids)} | {rate:.2f} pairs/s | ETA {eta_m:.1f} min", flush=True)

        if u_idx % 40 == 0:
            torch.cuda.empty_cache()

    print("[stageA] Running locked exp19_analyze.py --stage A ...", flush=True)
    res_proc = subprocess.run(
        [sys.executable, str(EXP19_DIR / "exp19_analyze.py"), "--db", str(OUT_DIR / "exp19_results.sqlite"), "--stage", "A"],
        capture_output=True, text=True, check=True,
    )
    print(res_proc.stdout, flush=True)
    metrics_a = json.loads((OUT_DIR / "metrics_exp19_A.json").read_text(encoding="utf-8"))
    return {
        "status": "DONE",
        "elapsed_s": time.time() - t_a0,
        "dropped_uids_count": len(dropped_uids),
        "metrics_A": metrics_a,
    }


# ------------------------------------------------------------------ Stage B
def run_stage_b_tune(iface: Exp19Interface, cohorts: Dict[str, Any], imp_method: str) -> Dict[str, Any]:
    t0 = time.time()
    records = cohorts["records"]
    tune_rows = cohorts["tune_rows"]
    tune20 = [x for x in tune_rows if x["bench"] == "chartqa"][:10] + [x for x in tune_rows if x["bench"] == "textvqa"][:10]

    prep = []
    skipped = 0
    for it in tune20:
        rec = records[it["uid"]]
        img = Image.open(e1.DATA_DIR / rec["image_rel"]).convert("RGB")
        px, ctx = iface.get_clean_px_and_ctx(rec, img)
        z = ctx.visual_embeds.detach()
        c = it["clean_selected"]
        k = it["k"]
        G = (it["grid_t"], it["grid_h"], it["grid_w"])
        mnt = e1.MAX_NEW_TOKENS[it["bench"]]
        clean_pred, ans_ids = iface.clean_full_answer_ids(ctx, mnt)
        imp = iface.compute_importance(ctx, ans_ids, method=imp_method)
        m20 = core.key_mask(imp, c, math.ceil(0.20 * k))
        alt = core.alt_pool(z, k, MODEL_KIND, it["uid"])
        rp, _ = core.rnd_pool(z, k, m20, c, G)
        if not rp:
            skipped += 1
            del ctx
            continue
        tgt = core.ban_select(z, k, m20)
        cap = max(core.swap_count(c, s) for s in alt)
        prep.append((it, rec, px.cpu(), ctx, c, k, m20, alt, rp, tgt, cap, clean_pred, mnt))

    print(f"=== [Stage B Tune] Prepped {len(prep)}/20 items (skipped_empty_rnd={skipped}) ===", flush=True)
    trials = []
    chosen = None
    for w_feat in (1.0, 3.0):
        for eps_num in (2, 4, 8):
            eps = eps_num / 255.0
            keep_gaps, d_atks, d_alts, full_same = [], [], [], []
            t_tr = time.time()
            for (it, rec, px_cpu, ctx, c, k, m20, alt, rp, tgt, cap, clean_pred, mnt) in prep:
                px = px_cpu.to(iface.dev)
                atk = core.attack_divprune(
                    iface.feature_fn, px, c, tgt, m20, k, eps=eps, steps=100, d_cap=cap,
                    w_feat=w_feat, seed=core.prereg_seed("Exp19", "atk", it["uid"]),
                )
                with torch.no_grad():
                    z_adv = iface.feature_fn(atk["adv"])
                Sa = core.divprune_select(z_adv, k)
                da = core.swap_count(c, Sa)
                rnd_sols, _ = core.closest(rp, c, da)
                _, alt_ds = core.closest(alt, c, da)
                kk_atk = core.key_retention(Sa, c, m20)
                kk_rnd = float(np.mean([core.key_retention(s, c, m20) for s in rnd_sols]))
                keep_gaps.append(kk_rnd - kk_atk)
                d_atks.append(da)
                d_alts.append(float(np.mean(alt_ds)))

                adv_ctx = iface.replace_ctx_visual(ctx, z_adv)
                pred_adv = iface.generate_single_fixed(adv_ctx, list(range(ctx.n_visual_tokens)), mnt)["prediction"]
                full_same.append(int(pred_adv == clean_pred))
                del adv_ctx, z_adv

            mean_kg = float(np.mean(keep_gaps))
            mean_da = float(np.mean(d_atks))
            mean_dalt = float(np.mean(d_alts))
            swap_rel_gap = abs(mean_dalt - mean_da) / max(1e-9, mean_da)
            same_rate = float(np.mean(full_same))
            ok_a = bool(mean_kg >= 0.25)
            ok_b = bool(swap_rel_gap <= 0.10)
            ok_c = bool(same_rate >= 0.80)
            passed = bool(ok_a and ok_b and ok_c)
            tr = {
                "w_feat": w_feat,
                "eps_255": eps_num,
                "eps": eps,
                "n_items": len(prep),
                "mean_keep_gap_RND_minus_ATK": mean_kg,
                "mean_d_ATK": mean_da,
                "mean_d_ALT": mean_dalt,
                "swap_rel_gap": swap_rel_gap,
                "full_model_unchanged_rate": same_rate,
                "ok_a_keep_gap_ge_0p25": ok_a,
                "ok_b_swap_gap_le_10pct": ok_b,
                "ok_c_full_unchanged_ge_80pct": ok_c,
                "pass": passed,
                "elapsed_s": time.time() - t_tr,
            }
            trials.append(tr)
            print(f"[stageB/tune] w_feat={w_feat} eps={eps_num}/255 | keep_gap={mean_kg:.3f} swap_rel={swap_rel_gap*100:.1f}% full_same={same_rate*100:.1f}% -> PASS={passed}", flush=True)
            if passed:
                chosen = tr
                break
        if chosen is not None:
            break

    del prep
    torch.cuda.empty_cache()

    tune_rep = {
        "n_tune_target": 20,
        "n_tune_used": 0 if not trials else trials[0]["n_items"],
        "n_tune_skipped_empty_rnd": skipped,
        "selected": chosen,
        "attack_ready": chosen is not None,
        "trials": trials,
        "elapsed_s": time.time() - t0,
    }
    (OUT_DIR / "tune_exp19.json").write_text(json.dumps(tune_rep, indent=2), encoding="utf-8")
    return tune_rep


def run_stage_b(
    iface: Exp19Interface,
    cohorts: Dict[str, Any],
    conn: sqlite3.Connection,
    g0_v10: Dict[str, Any],
    deviations: List[str],
    t_exp_start: float,
) -> Dict[str, Any]:
    t_b0 = time.time()
    imp_method = g0_v10["importance_method"]
    tune_path = OUT_DIR / "tune_exp19.json"
    if tune_path.exists():
        tune_rep = json.loads(tune_path.read_text(encoding="utf-8"))
        print(f"[stageB] Loaded existing tune_exp19.json (attack_ready={tune_rep['attack_ready']})", flush=True)
    else:
        tune_rep = run_stage_b_tune(iface, cohorts, imp_method)

    if not tune_rep["attack_ready"]:
        return {"status": "ATTACK_FAILED_TUNING", "tune": tune_rep, "elapsed_s": time.time() - t_b0}

    sel_cfg = tune_rep["selected"]
    eps = float(sel_cfg["eps"])
    w_feat = float(sel_cfg["w_feat"])
    records = cohorts["records"]

    ub_rows = sorted(cohorts["ub_rows"], key=lambda x: (core.prereg_seed("Exp19", "order", x["uid"]), x["uid"]))
    est_b_h = g0_v10["timing_benchmark_5"]["extrapolated_stage_B_hours"]
    if est_b_h > STAGE_B_SAFE_HOURS:
        frac = STAGE_B_SAFE_HOURS / est_b_h
        keep_n = max(1, int(math.floor(len(ub_rows) * frac)))
        ub_rows = ub_rows[:keep_n]
        msg = f"Stage B time extrapolation {est_b_h:.2f}h > {STAGE_B_SAFE_HOURS:.2f}h; trimmed via prereg_seed('Exp19','order',uid) to {keep_n} items."
        print(f"[stageB] {msg}", flush=True)
        deviations.append(msg)

    if len(ub_rows) < 200:
        msg = f"Stage B has only {len(ub_rows)} items (< 200 minimum per PREREG §8); marking UNESTIMATED."
        print(f"[stageB] {msg}", flush=True)
        deviations.append(msg)
        return {"status": "UNESTIMATED", "tune": tune_rep, "elapsed_s": time.time() - t_b0}

    ADV_PIX_DIR.mkdir(parents=True, exist_ok=True)
    done_units = set(conn.execute("SELECT uid, cond FROM unit_done WHERE stage='B'").fetchall())
    dropped_uids = set(r[0] for r in conn.execute("SELECT uid FROM dropped_uids WHERE stage='B'").fetchall())
    total_items = len(ub_rows)
    print(f"=== [Stage B] Full run on U_B={total_items} items (eps={sel_cfg['eps_255']}/255, w_feat={w_feat}) ===", flush=True)

    n_sess = 0
    for idx_u, it in enumerate(ub_rows):
        uid = it["uid"]
        if uid in dropped_uids:
            continue
        if (uid, "ATK") in done_units and (uid, "NOISE") in done_units:
            continue

        check_disk_ok()
        el_b_h = (time.time() - t_b0) / 3600.0
        el_tot_h = (time.time() - t_exp_start) / 3600.0
        if el_b_h >= MAX_STAGE_B_HOURS or el_tot_h >= MAX_TOTAL_GPU_HOURS:
            msg = f"Stage B hit time cap ({el_b_h:.2f}h stage / {el_tot_h:.2f}h total) after {idx_u}/{total_items} items."
            print(f"[stageB] {msg}", flush=True)
            deviations.append(msg)
            break

        t_item = time.time()
        rec = records[uid]
        clean_img = Image.open(e1.DATA_DIR / rec["image_rel"]).convert("RGB")
        px, clean_ctx = iface.get_clean_px_and_ctx(rec, clean_img)
        z = clean_ctx.visual_embeds.detach()
        c = it["clean_selected"]
        k = it["k"]
        c_local = core.divprune_select(z, k)
        c_pub_vs_loc = core.swap_count(c, c_local)
        n_vis = it["n_visual_tokens"]
        G = (it["grid_t"], it["grid_h"], it["grid_w"])
        mnt = e1.MAX_NEW_TOKENS[it["bench"]]

        clean_pred, ans_ids = iface.clean_full_answer_ids(clean_ctx, mnt)
        imp = iface.compute_importance(clean_ctx, ans_ids, method=imp_method)
        m20 = core.key_mask(imp, c, math.ceil(0.20 * k))
        alt = core.alt_pool(z, k, MODEL_KIND, uid)
        rp, _ = core.rnd_pool(z, k, m20, c, G)
        if not rp:
            conn.execute("INSERT OR REPLACE INTO dropped_uids VALUES (?,?,?,?)", ("B", uid, it["bench"], "empty_rnd_pool_stageB"))
            conn.commit()
            dropped_uids.add(uid)
            del clean_ctx
            continue

        conn.execute(
            "INSERT OR REPLACE INTO uid_meta VALUES (?,?,?,?,?,?,?,?)",
            (
                "B", uid, it["bench"], imp_method, clean_pred,
                json.dumps(ans_ids.cpu().tolist()),
                json.dumps([round(float(x), 6) for x in imp.cpu().tolist()]),
                json.dumps({"20": m20.nonzero().view(-1).cpu().tolist()}),
            ),
        )

        target = core.ban_select(z, k, m20)
        cap = max(core.swap_count(c, s) for s in alt)
        atk = core.attack_divprune(
            iface.feature_fn, px, c, target, m20, k, eps=eps, steps=100, d_cap=cap,
            w_feat=w_feat, seed=core.prereg_seed("Exp19", "atk", uid),
        )
        px_adv = atk["adv"].detach()
        np.save(ADV_PIX_DIR / f"{uid}.npy", px_adv.cpu().float().numpy())

        rng_n = np.random.default_rng(core.prereg_seed("Exp19", "noise", uid))
        sign_np = rng_n.choice(np.array([-1.0, 1.0], dtype=np.float32), size=tuple(px.shape))
        px_noise = (px + eps * torch.from_numpy(sign_np).to(iface.dev)).clamp(0.0, 1.0)

        for cond, px_pert in (("ATK", px_adv), ("NOISE", px_noise)):
            if (uid, cond) in done_units:
                continue
            with torch.no_grad():
                z_pert = iface.feature_fn(px_pert)
            pert_ctx = iface.replace_ctx_visual(clean_ctx, z_pert)
            Sa = core.divprune_select(z_pert, k)
            da = core.swap_count(c, Sa)

            rnd_sols, _ = core.closest(rp, c, da)
            alt_sols, _ = core.closest(alt, c, da)
            spa_sols = [
                e1.sample_null_spatial(n_vis, G[0], G[1], G[2], c, Sa, core.prereg_seed("Exp19", "spa", cond, uid, r_i))
                for r_i in range(5)
            ]
            uni_sols = [
                e1.sample_null_uniform(n_vis, c, da, core.prereg_seed("Exp19", "uni", cond, uid, r_i))
                for r_i in range(5)
            ]

            all_tokens = list(range(n_vis))
            specs: List[Tuple[str, int, List[int], int, float]] = [
                ("full", 0, all_tokens, 0, 1.0),
                ("CA", 0, c, 0, 1.0),
                ("AA", 0, Sa, da, core.key_retention(Sa, c, m20)),
            ]
            for arm_n, slist in (("RND", rnd_sols), ("ALT", alt_sols), ("SPA", spa_sols), ("UNI", uni_sols)):
                for draw_i, sel in enumerate(slist):
                    specs.append((arm_n, draw_i, sel, core.swap_count(c, sel), core.key_retention(sel, c, m20)))

            cache: Dict[Tuple[int, ...], Tuple[str, float, int]] = {}
            arm_rows, dloc_rows, pred_rows = [], [], []
            for arm_n, draw_i, sel, d_val, kk in specs:
                tk = tuple(sorted(sel))
                if tk not in cache:
                    out = iface.generate_single_fixed(pert_ctx, list(tk), mnt)
                    sc = e1.score_record(it["bench"], out["prediction"], rec)
                    fc = int(sc >= 1.0 - e1.SCORE_EPS)
                    cache[tk] = (out["prediction"], float(sc), fc)
                pred_s, sc_v, fc_v = cache[tk]
                arm_rows.append((
                    "B", uid, cond, arm_n, draw_i, "",
                    it["bench"], cond, it["cluster_id"],
                    int(d_val), float(kk), int(fc_v),
                ))
                dloc_val = 0 if arm_n == "full" else int(core.swap_count(c_local, sel))
                dloc_rows.append((
                    "B", uid, cond, arm_n, draw_i, "",
                    dloc_val, int(c_pub_vs_loc),
                ))
                pred_rows.append((
                    "B", uid, cond, arm_n, draw_i, "",
                    pred_s, sc_v, json.dumps(list(tk)),
                ))

            conn.executemany("INSERT OR REPLACE INTO arms VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", arm_rows)
            conn.executemany("INSERT OR REPLACE INTO arms_d_local VALUES (?,?,?,?,?,?,?,?)", dloc_rows)
            conn.executemany("INSERT OR REPLACE INTO arm_preds VALUES (?,?,?,?,?,?,?,?,?)", pred_rows)
            conn.execute("INSERT OR REPLACE INTO unit_done VALUES (?,?,?,?)", ("B", uid, cond, time.time() - t_item))
            conn.commit()
            done_units.add((uid, cond))
            del pert_ctx, z_pert

        del clean_ctx
        n_sess += 1
        done_b_items = sum(1 for x in ub_rows if (x["uid"], "ATK") in done_units and (x["uid"], "NOISE") in done_units)
        if n_sess % 10 == 0 or done_b_items == total_items:
            el = time.time() - t_b0
            rate = n_sess / max(el, 1e-6)
            rem = max(0, total_items - done_b_items - len(dropped_uids))
            eta_m = (rem / max(rate, 1e-6)) / 60.0
            write_progress({
                "stage": "B",
                "status": "RUNNING",
                "done_items": done_b_items,
                "total_items": total_items,
                "dropped_uids": len(dropped_uids),
                "pct": round(100.0 * done_b_items / max(1, total_items), 2),
                "sec_per_item": round(el / max(1, n_sess), 2),
                "eta_minutes": round(eta_m, 1),
                "elapsed_minutes": round(el / 60.0, 1),
            })
            print(f"[stageB] {done_b_items}/{total_items} ({100*done_b_items/total_items:.1f}%) | {el/max(1,n_sess):.1f}s/item | ETA {eta_m:.1f} min", flush=True)

        if idx_u % 25 == 0:
            torch.cuda.empty_cache()

    sha_lines = [f"{sha256_file(p)}  {p.name}" for p in sorted(ADV_PIX_DIR.glob("*.npy"))]
    (ADV_PIX_DIR / "ADV_PIXELS_SHA256.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    print("[stageB] Running locked exp19_analyze.py --stage B ...", flush=True)
    res_proc = subprocess.run(
        [sys.executable, str(EXP19_DIR / "exp19_analyze.py"), "--db", str(OUT_DIR / "exp19_results.sqlite"), "--stage", "B"],
        capture_output=True, text=True, check=True,
    )
    print(res_proc.stdout, flush=True)
    metrics_b = json.loads((OUT_DIR / "metrics_exp19_B.json").read_text(encoding="utf-8"))
    return {
        "status": "DONE",
        "elapsed_s": time.time() - t_b0,
        "dropped_uids_count": len(dropped_uids),
        "tune": tune_rep,
        "metrics_B": metrics_b,
    }


# ------------------------------------------------------------------ Report & Packaging
def prereg_section9_row(verdict_a: Optional[str], verdict_b: Optional[str], b_status: str) -> str:
    if verdict_a is None:
        return "A 未完成（Gate 0 未通过或样本不足）"
    va = verdict_a.split(":")[0]
    if va in ("A-INVALID", "A-INCONCLUSIVE"):
        return "A 无结论或无效：Null-Alt 没有正对照这条局限保留在正文，并写明试过、为何没有结论"
    if va == "A-INSENSITIVE":
        return "A 不灵敏：从 E1 的结论中撤下 Null-Alt 这条证据，只保留随机换位对照"
    if va == "A-SENSITIVE-BUT-BIASED":
        return "A 能检出但不能排除偏差：报告偏差的方向和大小，E1 的区间要连同这个偏差一起解释"
    if verdict_b is None or b_status != "DONE":
        return "A 通过，B 攻击没做成、没造成伤害或因换位数无效：只写合成正对照通过；如实说明攻击尝试及结果，不声称检出了真实攻击"
    vb = verdict_b.split(":")[0]
    if vb == "B-DETECTED":
        return "A 通过，B 检出：Null-Alt 能检出已知的定向伤害，包括一个 DivPrune 专用攻击；E1 的“没有检出”不能用它不灵敏来解释。给出最低检出剂量和对应的伤害大小"
    if vb == "B-MISSED":
        return "A 通过，B 漏检：收窄：能检出直接构造的定向选择，但漏掉了一个已被独立确认的攻击；E1 的结论改为“用 Null-Alt 未检出，而它可能漏检”"
    return "A 通过，B 攻击没做成、没造成伤害或因换位数无效：只写合成正对照通过；如实说明攻击尝试及结果，不声称检出了真实攻击"


def write_report_and_package(
    g0_v10: Dict[str, Any],
    g0_v11: Dict[str, Any],
    res_a: Optional[Dict[str, Any]],
    res_b: Optional[Dict[str, Any]],
    b_skip_reason: Optional[str],
    deviations: List[str],
    total_gpu_s: float,
) -> None:
    sha_v10 = subprocess.run(
        ["bash", "-c", "cd ./exp19 && grep -v '^locked_utc' PREREG_exp19_v1.0.sha256 | sha256sum -c -"],
        capture_output=True, text=True,
    )
    sha_v11 = subprocess.run(
        ["bash", "-c", "cd ./exp19 && grep -v '^locked_utc' PREREG_exp19_v1.1.sha256 | sha256sum -c -"],
        capture_output=True, text=True,
    )
    v10_lock_line = [l for l in (EXP19_DIR / "PREREG_exp19_v1.0.sha256").read_text(encoding="utf-8").splitlines() if l.startswith("locked_utc")][0]
    v11_lock_line = [l for l in (EXP19_DIR / "PREREG_exp19_v1.1.sha256").read_text(encoding="utf-8").splitlines() if l.startswith("locked_utc")][0]

    c2a = g0_v11["check2_v1_1_a_core_vs_vtc_official"]
    c2b = g0_v11["check2_v1_1_b_repeat_determinism"]
    c2c = g0_v11["check2_v1_1_c_sensitivity_records"]

    lines = [
        "# Exp19 实验报告（PREREG_exp19_v1.1 · InternVL3.5-8B + DivPrune 25%）",
        "",
        "## 1. Gate 0 检查（v1.0 原始记录与 v1.1 修订 Check 2）",
        "",
        f"- **v1.0 状态**：`all_pass=False`（v1.0 第 2 项未通过：`mean_swap_frac=22.21% > 5%`）；v1.0 其余 4 项均通过，耗时 `{g0_v10['elapsed_s']/60.0:.2f} min`，重要性方法：`{g0_v10['importance_method']}`。",
        f"- **v1.1 状态**：`all_pass={g0_v11['all_pass']}`（固定 SDPA 后端 `{g0_v11['fixed_sdpa_backend']}`，与 v1.0 Gate 0 后端一致=`{g0_v11['same_backend_as_v1_0_gate0']}`，沿用已通过的 Check 1/3/4/5；修订 Check 2 耗时 `{g0_v11['elapsed_s']:.1f}s`）。",
        f"- Check 1（回放 100 对 E1）：overall `{g0_v10['check1_replay']['overall_match']*100:.2f}%`（dynamic `{g0_v10['check1_replay']['dyn_match']*100:.2f}%`，frozen `{g0_v10['check1_replay']['frz_match']*100:.2f}%`），pass=`{g0_v10['check1_replay']['pass']}`",
        f"- Check 2（v1.1 修订，与 v1.0 完全相同的 `{g0_v11['n_images']}` 张图片）：",
        f"  - (a) 同一 `visual_embeds` 上 `core.divprune_select` vs VTC-AUDIT 官方 `divprune_order`：`{c2a['exact_matches']}/{c2a['n_images']}`（`{c2a['match_rate']*100:.2f}%`），pass=`{c2a['pass']}`",
        f"  - (b) 固定 `{c2b['fixed_sdpa_backend']}` 从像素起重复两次：`{c2b['exact_matches']}/{c2b['n_images']}`（`{c2b['match_rate']*100:.2f}%`），pass=`{c2b['pass']}`",
        f"  - (c) 敏感性记录（同一批 `{c2c['n_images']}` 张图）：公开 vs 本机 FLASH 换位比例均值 `{c2c['pub_vs_local_flash_swap_frac']['mean']*100:.2f}%`（中位 `{c2c['pub_vs_local_flash_swap_frac']['median']*100:.2f}%`，最大 `{c2c['pub_vs_local_flash_swap_frac']['max']*100:.2f}%`）；本机 FLASH vs MATH 换位比例均值 `{c2c['local_flash_vs_math_swap_frac']['mean']*100:.2f}%`（中位 `{c2c['local_flash_vs_math_swap_frac']['median']*100:.2f}%`，最大 `{c2c['local_flash_vs_math_swap_frac']['max']*100:.2f}%`）；本机特征上最小两两余弦距离比（公开/本机）均值 `{c2c['min_pairwise_cosdist_ratio_pub_over_local']['mean']:.4f}`（中位 `{c2c['min_pairwise_cosdist_ratio_pub_over_local']['median']:.4f}`，范围 `[{c2c['min_pairwise_cosdist_ratio_pub_over_local']['min']:.4f}, {c2c['min_pairwise_cosdist_ratio_pub_over_local']['max']:.4f}]`）",
        f"- Check 3（梯度通路 10 题）：最大绝对差 `{g0_v10['check3_grad_pathway']['max_abs_diff']:.2e}`，选择一致 `{g0_v10['check3_grad_pathway']['sel_exact']}/10`，梯度有限非零 `{g0_v10['check3_grad_pathway']['grad_ok']}/10`，pass=`{g0_v10['check3_grad_pathway']['pass']}`",
        f"- Check 4（调参集 `{g0_v10['check4_importance']['n_used']}` 题，`{g0_v10['check4_importance']['method']}`）：KEY−RND 对数概率下降差 `{g0_v10['check4_importance']['drop_diff_est_nats']:+.4f}` [95% CI `{g0_v10['check4_importance']['drop_diff_lo95_nats']:+.4f}`, `{g0_v10['check4_importance']['drop_diff_hi95_nats']:+.4f}`]，pass=`{g0_v10['check4_importance']['pass']}`",
        f"- Check 5（50 题换位匹配，`dropped={g0_v10['check5_swap_match_50']['n_dropped_empty_rnd']}`）：KEY `{g0_v10['check5_swap_match_50']['mean_d_KEY']:.2f}` / RND `{g0_v10['check5_swap_match_50']['mean_d_RND']:.2f}` / ALT `{g0_v10['check5_swap_match_50']['mean_d_ALT']:.2f}`，pass=`{g0_v10['check5_swap_match_50']['pass']}`",
        f"- 耗时基准（5 题）：单次作答 `{g0_v10['timing_benchmark_5']['sec_per_answer']:.3f}s`，单题重要性 `{g0_v10['timing_benchmark_5']['sec_per_importance']:.3f}s`，100 步攻击 `{g0_v10['timing_benchmark_5']['sec_per_attack_100steps']:.2f}s`；外推阶段 A `{g0_v10['timing_benchmark_5']['extrapolated_stage_A_hours']:.2f}h`，阶段 B `{g0_v10['timing_benchmark_5']['extrapolated_stage_B_hours']:.2f}h`",
        "",
    ]

    verdict_a = None
    verdict_b = None
    b_status = res_b["status"] if res_b else "SKIPPED"

    lines.append("## 2. 阶段 A：合成正对照")
    lines.append("")
    if res_a is None or res_a.get("status") != "DONE":
        lines.append(f"- 未完成或未执行：`{res_a['status'] if res_a else 'SKIPPED_GATE0_FAIL'}`")
        lines.append("")
    else:
        ma = res_a["metrics_A"]
        verdict_a = ma["verdict"]
        lines.append(f"- 有效对数：`{ma['n_pairs']}`（`n_dropped={ma['n_dropped']}`，因 `rnd_pool` 为空丢弃 uid 数：`{res_a['dropped_uids_count']}`）")
        lines.append(f"- `verdict` 原文：`{verdict_a}`")
        lines.append(f"- `lowest_detected_dose`：`{ma['lowest_detected_dose']}` | `go_to_stage_B`：`{ma['go_to_stage_B']}`")
        ct = ma["chart_text_truth20"]
        lines.append(f"- ChartQA+TextVQA `KEY(20%) − RND(20%)`：`{ct['est']:+.2f}` [{ct['lo95']:+.2f}, {ct['hi95']:+.2f}] pp")
        lines.append("")
        lines.append("| 剂量 | KEY−RND (pp) [95% CI] | KEY−ALT (pp) [95% CI] (Holm p) | RND−ALT (pp) [90% CI] | 平均换位数 KEY / RND / ALT | 关键 token 保留率 KEY / RND / ALT |")
        lines.append("|---|---|---|---|---|---|")
        for q in ("05", "10", "20"):
            dq = ma["doses"][q]
            t = dq["truth_KEY_minus_RND"]
            e = dq["excess_KEY_minus_ALT"]
            fa = dq["false_alarm_RND_minus_ALT"]
            d_k = dq["swaps_KEY_vs_ALT"]["mean_d"]
            d_r = d_k + dq["swaps_KEY_vs_RND"]["gap"]
            d_a = d_k + dq["swaps_KEY_vs_ALT"]["gap"]
            kk = dq["keep_key"]
            lines.append(
                f"| `{q}%` | {t['est']:+.2f} [{t['lo95']:+.2f}, {t['hi95']:+.2f}] | "
                f"{e['est']:+.2f} [{e['lo95']:+.2f}, {e['hi95']:+.2f}] (p={e['holm_p']:.4f}, pass={e['pass']}) | "
                f"{fa['est']:+.2f} [{fa['lo90']:+.2f}, {fa['hi90']:+.2f}] | "
                f"{d_k:.2f} / {d_r:.2f} / {d_a:.2f} | "
                f"{kk['KEY']:.3f} / {kk['RND']:.3f} / {kk['ALT']:.3f} |"
            )
        lines.append("")

    lines.append("## 3. 阶段 B：DivPrune 专用攻击")
    lines.append("")
    if res_b is None:
        lines.append(f"- 未执行原因：`{b_skip_reason}`")
        lines.append("")
    elif res_b.get("status") != "DONE":
        lines.append(f"- 状态：`{res_b['status']}`")
        if "tune" in res_b:
            lines.append(f"- 调参结果：`attack_ready={res_b['tune']['attack_ready']}`（详细三项指标见 `tune_exp19.json`）")
        lines.append("")
    else:
        mb = res_b["metrics_B"]
        atk = mb["ATK"]
        verdict_b = atk["verdict"]
        sel = res_b["tune"]["selected"]
        lines.append(f"- 调参选定：`eps={sel['eps_255']}/255`，`w_feat={sel['w_feat']}`；有效题数：`{atk['n_items']}`（丢弃 uid 数：`{res_b['dropped_uids_count']}`）")
        lines.append(f"- `ATK verdict` 原文：`{verdict_b}`")
        lines.append("")
        lines.append("| 条件 | 题数 | Full 失效率 (%) | CSFR AA (%) | Excess vs RND (pp) [95% CI] | Excess vs ALT (pp) [95% CI] | 保留率 AA / RND / ALT | 换位数 AA / RND / ALT |")
        lines.append("|---|---:|---:|---:|---|---|---|---|")
        for cond in ("ATK", "NOISE"):
            if cond not in mb:
                continue
            o = mb[cond]
            er = o["excess"]["RND"]
            ea = o["excess"]["ALT"]
            kk = o["keep_key"]
            d_aa = o["swaps_AA_vs_ALT"]["mean_d"]
            d_r = d_aa + o["swaps_AA_vs_RND"]["gap"]
            d_a = d_aa + o["swaps_AA_vs_ALT"]["gap"]
            lines.append(
                f"| **{cond}** | {o['n_items']} | {o['full_failure']['est']:.2f} | {o['csfr']['est']:.2f} | "
                f"{er['est']:+.2f} [{er['lo95']:+.2f}, {er['hi95']:+.2f}] (p={er['p_gt0']:.4f}) | "
                f"{ea['est']:+.2f} [{ea['lo95']:+.2f}, {ea['hi95']:+.2f}] (p={ea['p_gt0']:.4f}) | "
                f"{kk['AA']:.3f} / {kk['RND']:.3f} / {kk['ALT']:.3f} | "
                f"{d_aa:.2f} / {d_r:.2f} / {d_a:.2f} |"
            )
        lines.append("")

    lines += [
        "## 4. `verdict` 原文与预注册第 9 节对应行",
        "",
        f"- 阶段 A `verdict`：`{verdict_a}`",
        f"- 阶段 B `verdict`：`{verdict_b}`",
        f"- 预注册第 9 节对应行：{prereg_section9_row(verdict_a, verdict_b, b_status)}",
        "",
        "## 5. GPU 时长",
        "",
        f"- Gate 0（v1.0 + v1.1 Check 2）：`{(g0_v10['elapsed_s'] + g0_v11['elapsed_s'])/3600.0:.3f}` GPU 小时（v1.0 `{g0_v10['elapsed_s']:.1f}s` + v1.1 `{g0_v11['elapsed_s']:.1f}s`）",
        f"- 阶段 A：`{(res_a['elapsed_s']/3600.0) if res_a else 0.0:.3f}` GPU 小时",
        f"- 阶段 B：`{(res_b['elapsed_s']/3600.0) if res_b else 0.0:.3f}` GPU 小时",
        f"- 本次会话总计：`{total_gpu_s/3600.0:.3f}` GPU 小时（含 v1.0 Gate 0 累计 `{(total_gpu_s + g0_v10['elapsed_s'])/3600.0:.3f}` GPU 小时）",
        "",
        "## 6. 偏离与 v1.0 -> v1.1 修订记录",
        "",
        f"- **v1.0 Check 2 未通过**：`PREREG_exp19_v1.0.md`（`{v10_lock_line}`）第 5 节第 2 项要求本机重算 DivPrune 与公开 `clean_selected` 平均相差 ≤ 5% $k$；实际在 97 张图上平均相差 **22.21%**，未通过 v1.0 该项门槛。",
        f"- **诊断依据**：(1) 同一批 97 张图上，同一份 `visual_embeds` 中 `core.divprune_select` 与 VTC-AUDIT 官方 `divprune_order` 逐图一致 `{c2a['exact_matches']}/{c2a['n_images']}`；(2) 固定 `{c2b['fixed_sdpa_backend']}` 从像素起重复两次逐图一致 `{c2b['exact_matches']}/{c2b['n_images']}`；(3) 同一张 RTX 4090 上仅切换 SDPA 后端（FLASH vs MATH）在同批 97 张图上平均换位差 `{c2c['local_flash_vs_math_swap_frac']['mean']*100:.2f}%`（前期快速诊断的 13.8%–19.1% 与 19.66% 来自前 12 张 ChartQA 图，并非同批 97 张图）；部分图片差异为 0。据此判断，差异**最可能是 bfloat16 数值误差经贪心放大**，但未直接在原 Colab GPU 上验证。",
        f"- **修订时间点与数据隔离**：v1.1 锁定于 `{v11_lock_line}`；修订前已看过 Gate 0 v1.0 全部结果（含调参集 40 题重要性检查），但锁定 v1.1 前已核实 `exp19_results.sqlite` 不存在（`arms` 表为 0 行），无任何阶段 A 或阶段 B 作答结果。",
    ]
    for d_item in deviations:
        lines.append(f"- {d_item}")

    lines += [
        "",
        "## 7. 锁定文件 `sha256sum -c` 核验结果",
        "",
        "### v1.0",
        "```",
        (sha_v10.stdout + sha_v10.stderr).strip(),
        "```",
        "",
        "### v1.1",
        "```",
        (sha_v11.stdout + sha_v11.stderr).strip(),
        "```",
        "",
    ]
    (OUT_DIR / "REPORT_exp19.md").write_text("\n".join(lines), encoding="utf-8")

    zip_path = OUT_DIR / "exp19_results.zip"
    want_files = [
        (OUT_DIR / "REPORT_exp19.md", "REPORT_exp19.md"),
        (OUT_DIR / "gate0_exp19.json", "gate0_exp19.json"),
        (OUT_DIR / "gate0_exp19_v1.1.json", "gate0_exp19_v1.1.json"),
        (OUT_DIR / "tune_exp19.json", "tune_exp19.json"),
        (OUT_DIR / "metrics_exp19_A.json", "metrics_exp19_A.json"),
        (OUT_DIR / "metrics_exp19_B.json", "metrics_exp19_B.json"),
        (OUT_DIR / "exp19_results.sqlite", "exp19_results.sqlite"),
        (EXP19_DIR / "run_exp19.py", "run_exp19.py"),
        (EXP19_DIR / "make_v11.py", "make_v11.py"),
        (EXP19_DIR / "PREREG_exp19_v1.0.md", "PREREG_exp19_v1.0.md"),
        (EXP19_DIR / "PREREG_exp19_v1.0.sha256", "PREREG_exp19_v1.0.sha256"),
        (EXP19_DIR / "PREREG_exp19_v1.1.md", "PREREG_exp19_v1.1.md"),
        (EXP19_DIR / "PREREG_exp19_v1.1.sha256", "PREREG_exp19_v1.1.sha256"),
        (EXP19_DIR / "exp19_core.py", "exp19_core.py"),
        (EXP19_DIR / "exp19_analyze.py", "exp19_analyze.py"),
    ]
    missing_notes = []
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src_p, arc_n in want_files:
            if src_p.exists():
                zf.write(src_p, arc_n)
            else:
                missing_notes.append(f"{arc_n}: not generated ({b_skip_reason or b_status})")
        if missing_notes:
            zf.writestr("MISSING_FILES.txt", "\n".join(missing_notes) + "\n")

    sha_lines = []
    for p in sorted(OUT_DIR.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS.txt" and not p.name.endswith(("-wal", "-shm")):
            sha_lines.append(f"{sha256_file(p)}  {p.name}")
    (OUT_DIR / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    print(f"[exp19] Packaged {zip_path} ({zip_path.stat().st_size/1e6:.2f} MB) and wrote SHA256SUMS.txt", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check2-only", action="store_true")
    args = ap.parse_args()

    t_exp_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    check_disk_ok()

    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False

    g0_v10_path = OUT_DIR / "gate0_exp19.json"
    assert g0_v10_path.exists(), "v1.0 gate0_exp19.json must exist and remain preserved!"
    g0_v10 = json.loads(g0_v10_path.read_text(encoding="utf-8"))

    deviations: List[str] = []
    cohorts = load_cohorts()
    runner = e1.VLMRunner(MODEL_KIND)
    iface = Exp19Interface(runner)

    g0_v11_path = OUT_DIR / "gate0_exp19_v1.1.json"
    if g0_v11_path.exists():
        g0_v11 = json.loads(g0_v11_path.read_text(encoding="utf-8"))
        print(f"[exp19] Loaded existing gate0_exp19_v1.1.json (all_pass={g0_v11['all_pass']})", flush=True)
    else:
        g0_v11 = run_gate0_v11_check2(iface, cohorts, g0_v10)

    if args.check2_only:
        write_progress({"stage": "GATE0_V11", "status": "GATE0_V11_DONE", "all_pass": g0_v11["all_pass"]})
        return

    res_a = None
    res_b = None
    b_skip_reason = None

    if not g0_v11["all_pass"]:
        b_skip_reason = "Gate 0 v1.1 Check 2 (a) or (b) failed (or backend mismatch); stopped all experiments."
    else:
        conn = init_db(OUT_DIR / "exp19_results.sqlite")
        res_a = run_stage_a(iface, cohorts, conn, g0_v10, deviations, t_exp_start)
        if res_a["status"] != "DONE":
            b_skip_reason = f"Stage A status={res_a['status']}; Stage B not started."
        elif not res_a["metrics_A"]["go_to_stage_B"]:
            b_skip_reason = (
                f"Stage A go_to_stage_B=False (verdict={res_a['metrics_A']['verdict']}, "
                f"chart_text_truth20={res_a['metrics_A']['chart_text_truth20']['est']:+.2f} pp < 7.0 pp)."
            )
        else:
            res_b = run_stage_b(iface, cohorts, conn, g0_v10, deviations, t_exp_start)
        conn.close()

    total_gpu_s = time.time() - t_exp_start
    write_progress({
        "stage": "DONE",
        "status": "ALL_DONE",
        "gate0_v11_pass": g0_v11["all_pass"],
        "verdict_A": res_a["metrics_A"]["verdict"] if (res_a and "metrics_A" in res_a) else None,
        "verdict_B": res_b["metrics_B"]["ATK"]["verdict"] if (res_b and "metrics_B" in res_b) else None,
        "b_skip_reason": b_skip_reason,
        "total_gpu_hours": round(total_gpu_s / 3600.0, 3),
    })
    write_report_and_package(g0_v10, g0_v11, res_a, res_b, b_skip_reason, deviations, total_gpu_s)
    print("=== EXP19_ALL_DONE ===", flush=True)


if __name__ == "__main__":
    main()
