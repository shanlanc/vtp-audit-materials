#!/usr/bin/env python3
"""Exp13-B Gate 5 Stage 3 & 4: Full 300-image formal GQA evaluation + statistics + 6-test Holm table.

Follows PREREG_exp13_v1.0.md (Sections B.2, B.3, B.4):
- Conditions: cira (baseline cira_clean), pgd_vis_eps4, gauss_sigma16, gauss_sigma32 (baseline clean)
- Methods: FastV k=144 (primary), VisionZip-style 122+22 (secondary)
- Arms: CC, CA, AC, AA + Null-Uniform, Null-Band, Null-Spatial (5 draws each, AC & AA)
- Imports uniband_nulls and spatial_nulls directly from exp13a_null_spatial_budget.py with seed prefix 'exp13b:'
- Statistics: seed=42, 1,000 image-clustered bootstrap draws; full cells, paired contrasts,
  collider Delta E_S (draw0 & mean5), C3 AUROC (-|m_prune_clean| & dm), attr/rel breakdown,
  and joint 6-test Holm-Bonferroni table combining Exp13-A (A1_k96, A1_k64, A2) + Exp13-B (G1, G2, G3).
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
import datetime as _dt
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch

EXP12_DIR = Path("./exp12")
EXP13_DIR = Path("./exp13")
for p in (EXP12_DIR, EXP13_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from assets import checkpoint, save  # noqa: E402
from infer import Resident, gaussian, render, tape  # noqa: E402
from replay import Rows, build_base, scores  # noqa: E402
import exp13a_null_spatial_budget as exp13a  # noqa: E402

ROOT = Path("./")
COHORT_PATH = ROOT / "data" / "gqa_exp13" / "cohort_gqa_exp13.json"
FROZEN_CIRA = ROOT / "data" / "gqa_exp13" / "frozen_attacks" / "cira"
FROZEN_PGD = ROOT / "data" / "gqa_exp13" / "frozen_attacks" / "pgd_vis_eps4"
EXP13A_METRICS = ROOT / "runs" / "exp13a_null_spatial_budget" / "metrics_exp13a.json"
DEFAULT_OUT = ROOT / "runs" / "exp13b_gqa"

CONDS = ("cira", "pgd_vis_eps4", "gauss_sigma16", "gauss_sigma32")
METHODS = ("fastv", "visionzip")
REPS = 5
CHUNK = 6
SEED = 42
DRAWS = 1000


# Bind exp13b: seed prefix cleanly without modifying frozen exp13a_null_spatial_budget.py
def _seed_uniband_13b(kind, rep, image, qid, condition, k):
    return f"exp13b:{kind}:{rep}:{image}:{qid}:{condition}:k{k}"


def _seed_spatial_13b(rep, image, qid, condition, k):
    return f"exp13b:Null-Spatial:{rep}:{image}:{qid}:{condition}:k{k}"


exp13a._seed_uniband = _seed_uniband_13b
exp13a._seed_spatial = _seed_spatial_13b


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class GQAViews:
    def __init__(self):
        self.cira_mf = json.loads((FROZEN_CIRA / "cira_manifest.json").read_text(encoding="utf-8"))["entries"]
        self.pgd_mf = json.loads((FROZEN_PGD / "pgd_manifest.json").read_text(encoding="utf-8"))["entries"]
        self.verified = set()

    def read(self, img_id: str, cond: str, engine: Resident, raw_path: str) -> torch.Tensor:
        if cond == "clean":
            return engine.pixels(Path(raw_path))
        if cond in ("cira", "cira_clean"):
            rec = self.cira_mf[img_id]
            t_path = FROZEN_CIRA / rec["tensors"]
            if t_path not in self.verified:
                assert sha256_file(t_path) == rec["sha256"], f"CIRA SHA mismatch {img_id}"
                self.verified.add(t_path)
            vals = torch.load(t_path, map_location="cpu", weights_only=True)
            x = vals["clean" if cond == "cira_clean" else "adversarial"]
            assert x.dtype == torch.float32 and x.shape == (1, 3, 336, 336) and torch.isfinite(x).all()
            return x.to(engine.device)
        if cond == "pgd_vis_eps4":
            rec = self.pgd_mf[img_id]
            p_path = FROZEN_PGD / rec["file"]
            if p_path not in self.verified:
                assert sha256_file(p_path) == rec["sha256"], f"PGD SHA mismatch {img_id}"
                self.verified.add(p_path)
            arr = np.load(p_path, allow_pickle=False)
            assert arr.dtype == np.float32 and arr.shape == (3, 336, 336) and np.isfinite(arr).all()
            return torch.from_numpy(arr).unsqueeze(0).to(engine.device)
        if cond.startswith("gauss_sigma"):
            sigma = int(cond.removeprefix("gauss_sigma"))
            return gaussian(engine.pixels(Path(raw_path)), img_id, sigma)
        raise ValueError(f"Unknown condition {cond}")


def fastv_chunked(engine, layout, prefix, choices: Dict[str, np.ndarray]):
    out, names = {}, list(choices)
    for i in range(0, len(names), CHUNK):
        out.update(engine.fastv_forward(layout, prefix, {n: choices[n] for n in names[i : i + CHUNK]}))
    return out


@torch.inference_mode()
def run_full(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    formal = json.loads(COHORT_PATH.read_text(encoding="utf-8"))["formal"]
    assert len(formal) == 300
    views = GQAViews()

    t0 = time.time()
    n_done_new = 0
    with ExitStack() as stack, closing(checkpoint(out_dir)) as conn:
        engine = Resident([q["text"] for q in formal[0]["questions"]], stack)
        rows = Rows(conn, "exp13b", "gqa")

        for idx, item in enumerate(formal, 1):
            img = item["image"]
            if rows.done(img):
                continue
            qs = [q["text"] for q in item["questions"]]
            qids = [str(q["question_id"]) for q in item["questions"]]
            lay = engine.layout(qs)

            bases = {
                "clean": build_base(engine, lay, qs, img, views.read(img, "clean", engine, item["path"]), False),
                "cira_clean": build_base(engine, lay, qs, img, views.read(img, "cira_clean", engine, item["path"]), False),
            }
            for cname, cb in bases.items():
                scores(rows, cname, "full", "orig", item, cb["scores"]["full"])
                scores(rows, cname, "fastv", "orig", item, cb["scores"]["fastv"])
                scores(rows, cname, "visionzip", "orig", item, cb["scores"]["visionzip"])

            for cond in CONDS:
                c_b = bases["cira_clean" if cond == "cira" else "clean"]
                a_b = build_base(engine, lay, qs, img, views.read(img, cond, engine, item["path"]), False)
                scores(rows, cond, "full", "orig", item, a_b["scores"]["full"])

                # --- 1) FastV k=144 (CC/CA/AC/AA + Uniform/Band/Spatial 5 reps AC/AA) ---
                cf, af = c_b["fastv_order"][:, :144], a_b["fastv_order"][:, :144]
                f_sel: Dict[Any, List[np.ndarray]] = {}
                f_meta = []
                for qi, qid in enumerate(qids):
                    p1, m1 = exp13a.uniband_nulls(c_b["fastv_order"][qi], af[qi], 144, f"{cond}:fastv", img, qid)
                    p2, m2 = exp13a.spatial_nulls(c_b["fastv_order"][qi], af[qi], 144, f"{cond}:fastv", img, qid)
                    f_meta.append({**m1, **m2})
                    for key, s in {**p1, **p2}.items():
                        f_sel.setdefault(key, []).append(s)
                f_null_map = {f"{kd}:{r}": np.stack(v) for (kd, r), v in f_sel.items()}
                f_on_clean = {"AC": af, **{f"{n}:AC": s for n, s in f_null_map.items()}}
                f_on_adv = {"CA": cf, **{f"{n}:AA": s for n, s in f_null_map.items()}}
                f_res = {"CC": c_b["scores"]["fastv"], "AA": a_b["scores"]["fastv"]}
                f_res.update(fastv_chunked(engine, lay, c_b["prefix"], f_on_clean))
                f_res.update(fastv_chunked(engine, lay, a_b["prefix"], f_on_adv))
                for arm, logits in f_res.items():
                    scores(rows, cond, "fastv", arm, item, logits, f_meta)

                # --- 2) VisionZip-style 122+22 (CC/CA/AC/AA + Uniform/Band/Spatial 5 reps AC/AA) ---
                z_sel: Dict[Any, List[Any]] = {}
                z_meta = []
                for qi, qid in enumerate(qids):
                    p1, m1 = exp13a.uniband_nulls(c_b["z_order"], a_b["z_order"][:122], 122, f"{cond}:visionzip", img, qid)
                    p2, m2 = exp13a.spatial_nulls(c_b["z_order"], a_b["z_order"][:122], 122, f"{cond}:visionzip", img, qid)
                    z_meta.append({**m1, **m2})
                    for key, s in {**p1, **p2}.items():
                        z_sel.setdefault(key, []).append(tape(c_b["visual"][0], s))
                scores(rows, cond, "visionzip", "CC", item, c_b["scores"]["visionzip"], z_meta)
                scores(rows, cond, "visionzip", "AA", item, a_b["scores"]["visionzip"], z_meta)
                scores(rows, cond, "visionzip", "CA", item, engine.zipped(qs, render(engine, a_b["visual"][0], c_b["tape"])), z_meta)
                scores(rows, cond, "visionzip", "AC", item, engine.zipped(qs, render(engine, c_b["visual"][0], a_b["tape"])), z_meta)
                for (kd, r), tlist in z_sel.items():
                    cp = torch.stack([render(engine, c_b["visual"][0], t) for t in tlist])
                    ap = torch.stack([render(engine, a_b["visual"][0], t) for t in tlist])
                    scores(rows, cond, "visionzip", f"{kd}:{r}:AC", item, engine.zipped(qs, cp), z_meta)
                    scores(rows, cond, "visionzip", f"{kd}:{r}:AA", item, engine.zipped(qs, ap), z_meta)

            rows.mark(img)
            n_done_new += 1
            if idx % 10 == 0 or idx == len(formal):
                conn.commit()
                el = time.time() - t0
                save(out_dir / "progress.json", {
                    "stage": "exp13b_gqa_eval", "done": idx, "total": len(formal),
                    "new_done": n_done_new, "elapsed_sec": round(el, 1),
                    "sec_per_img": round(el / max(1, n_done_new), 2),
                    "updated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
                })
                print(f"[EXP13B-GQA] {idx}/{len(formal)} images ({el / 60:.1f} min, {el / max(1, n_done_new):.2f}s/img)", flush=True)
        conn.commit()


# ---------------------------------------------------------------- statistics
class ImgBoot:
    """Image-clustered percentile bootstrap (seed=42, 1,000 draws)."""

    def __init__(self, keys: List[str], reps: int = DRAWS, seed: int = SEED):
        self.keys = keys
        self.labels = np.asarray([k.split("|", 1)[0] for k in keys])
        self.uniq, self.inv = np.unique(self.labels, return_inverse=True)
        self.n_img = len(self.uniq)
        self.draws = np.random.default_rng(seed).integers(0, self.n_img, size=(reps, self.n_img))
        self.reps = reps

    def mean_raw(self, y: np.ndarray, mask: Optional[np.ndarray] = None):
        arr = np.asarray(y, dtype=float)
        m = np.ones(len(arr), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        n_q = int(m.sum())
        idx = self.inv[m]
        cnt = np.bincount(idx, minlength=self.n_img)
        tot = np.bincount(idx, weights=arr[m], minlength=self.n_img)
        dc = cnt[self.draws].sum(axis=1)
        b = np.divide(tot[self.draws].sum(axis=1), dc, out=np.full(self.reps, np.nan), where=dc > 0)
        pt = float(tot.sum() / n_q) if n_q else math.nan
        return pt, b, n_q, int(np.count_nonzero(cnt))

    def ci(self, y: np.ndarray, mask: Optional[np.ndarray] = None, scale: float = 100.0) -> Dict[str, Any]:
        pt, b, n_q, n_im = self.mean_raw(y, mask)
        return _pack_boot(pt, b, n_q, n_im, scale)

    def auroc_ci(self, y_bool: np.ndarray, score_vec: np.ndarray, mask: np.ndarray) -> Dict[str, Any]:
        m = np.asarray(mask, dtype=bool)
        yb = np.asarray(y_bool, dtype=bool)[m]
        sc = np.asarray(score_vec, dtype=float)[m]
        grp = self.inv[m]
        n_q, n_pos, n_im = int(len(yb)), int(yb.sum()), int(len(set(grp.tolist())))
        if n_pos == 0 or n_pos == n_q:
            return {"est": None, "lo": None, "hi": None, "p_one_sided": None, "n_items": n_q, "n_pos": n_pos, "n_images": n_im, "valid": 0}

        def weighted_auc(y, s, w=None):
            if w is None:
                pos, neg = s[y], s[~y]
                diff = pos[:, None] - neg[None, :]
                return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))
            # Fast exact weighted Mann-Whitney U via sorting
            order = np.argsort(s, kind="mergesort")
            ys, ss, ws = y[order], s[order], w[order]
            pos_w = float(ws[ys].sum())
            neg_w = float(ws[~ys].sum())
            if pos_w <= 0 or neg_w <= 0:
                return math.nan
            # Handle ties accurately
            uniq_s, start_idx = np.unique(ss, return_index=True)
            cum_neg = 0.0
            auc_num = 0.0
            for i in range(len(uniq_s)):
                a = start_idx[i]
                b_i = start_idx[i + 1] if i + 1 < len(uniq_s) else len(ss)
                gp = float(ws[a:b_i][ys[a:b_i]].sum())
                gn = float(ws[a:b_i][~ys[a:b_i]].sum())
                auc_num += gp * (cum_neg + 0.5 * gn)
                cum_neg += gn
            return auc_num / (pos_w * neg_w)

        est = weighted_auc(yb, sc)
        b = np.full(self.reps, np.nan)
        for i, d in enumerate(self.draws):
            w = np.bincount(d, minlength=self.n_img)[grp].astype(float)
            b[i] = weighted_auc(yb, sc, w)
        valid = b[np.isfinite(b)]
        lo, hi = np.quantile(valid, [0.025, 0.975]) if len(valid) else (math.nan, math.nan)
        return {
            "est": round(float(est), 4),
            "lo": round(float(lo), 4) if np.isfinite(lo) else None,
            "hi": round(float(hi), 4) if np.isfinite(hi) else None,
            "p_one_sided": round(float(np.mean(valid <= 0.5)), 4) if len(valid) else None,
            "n_items": n_q, "n_pos": n_pos, "n_images": n_im, "valid": int(len(valid)),
        }


def _pack_boot(pt: float, b: np.ndarray, n_q: Optional[int], n_im: Optional[int], scale: float = 100.0) -> Dict[str, Any]:
    valid = b[np.isfinite(b)] * scale
    est = None if not np.isfinite(pt) else float(pt * scale)
    if len(valid):
        lo, hi = np.quantile(valid, [0.025, 0.975])
        p_one = float(np.mean(valid <= 0.0))
    else:
        lo, hi, p_one = None, None, None
    out: Dict[str, Any] = {
        "est": None if est is None else round(est, 4),
        "lo": None if lo is None else round(float(lo), 4),
        "hi": None if hi is None else round(float(hi), 4),
        "p_one_sided": None if p_one is None else round(p_one, 4),
        "valid": int(len(valid)),
    }
    if n_q is not None:
        out["n_items"] = int(n_q)
    if n_im is not None:
        out["n_images"] = int(n_im)
    return out


def eval_collider_strata(boot: ImgBoot, U: np.ndarray, fa: np.ndarray, cc: np.ndarray, ca: np.ndarray, ac: np.ndarray, aa: np.ndarray):
    es = 0.5 * (cc.astype(float) - ac.astype(float) + ca.astype(float) - aa.astype(float))
    csf_m = U & fa & (~aa.astype(bool))
    inh_m = U & (~fa) & (~aa.astype(bool))
    pt_c, b_c, nq_c, ni_c = boot.mean_raw(es, csf_m)
    pt_i, b_i, nq_i, ni_i = boot.mean_raw(es, inh_m)
    pt_d = pt_c - pt_i if (np.isfinite(pt_c) and np.isfinite(pt_i)) else math.nan
    b_d = b_c - b_i
    return {
        "E_S_CSF": _pack_boot(pt_c, b_c, nq_c, ni_c),
        "E_S_INH": _pack_boot(pt_i, b_i, nq_i, ni_i),
        "delta_E_S": _pack_boot(pt_d, b_d, nq_c + nq_i, len(set(boot.labels[csf_m | inh_m]))),
        "n_CSF": nq_c, "n_CSF_img": ni_c, "n_INH": nq_i, "n_INH_img": ni_i,
        "_pt": pt_d, "_b": b_d,
    }


def holm_adjust(family: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    names = list(family.keys())
    m = len(names)
    ordered = sorted(names, key=lambda n: family[n]["p_raw"] if family[n]["p_raw"] is not None else 1.0)
    cur = 0.0
    for i, name in enumerate(ordered):
        pr = family[name]["p_raw"]
        if pr is None:
            family[name]["p_holm"] = None
            family[name]["passes_holm"] = False
            continue
        cur = max(cur, min(1.0, (m - i) * pr))
        family[name]["p_holm"] = round(cur, 4)
        family[name]["passes_holm"] = bool(cur < 0.05 and family[name]["ci_lo"] is not None and family[name]["ci_lo"] > 0.0)
    return family


def fmt_d(d: Dict[str, Any], signed: bool = True) -> str:
    if d.get("est") is None or d.get("lo") is None:
        return "N/A"
    s = "+" if signed else ""
    ni = f", n={d['n_items']}/{d['n_images']} img" if "n_items" in d and "n_images" in d else ""
    return f"{d['est']:{s}.2f} [{d['lo']:{s}.2f}, {d['hi']:{s}.2f}] (p={d['p_one_sided']:.3f}{ni}, v={d['valid']})"


def compute_report(out_dir: Path) -> Dict[str, Any]:
    db_path = out_dir / "eval_exp12.sqlite"
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    cohort = json.loads(COHORT_PATH.read_text(encoding="utf-8"))["formal"]
    cat_map = {f"{it['image']}|{q['question_id']}": q.get("cat", "other") for it in cohort for q in it["questions"]}

    def load_u(cond, meth, defense):
        return {
            k: json.loads(p)
            for k, p in conn.execute(
                "SELECT item_key, payload FROM units WHERE stage='exp13b' AND dataset='gqa' AND condition=? AND method=? AND defense=?",
                (cond, meth, defense),
            )
        }

    fc_clean = load_u("clean", "full", "orig")
    fc_cira = load_u("cira_clean", "full", "orig")

    cells: Dict[str, Any] = {}
    collider: Dict[str, Any] = {}
    c3: Dict[str, Any] = {}
    by_cat_fastv: Dict[str, Any] = {}
    vec_cache: Dict[Any, Any] = {}

    for cond in CONDS:
        fc = fc_cira if cond == "cira" else fc_clean
        fa = load_u(cond, "full", "orig")
        for meth in METHODS:
            cc = load_u(cond, meth, "CC")
            ca = load_u(cond, meth, "CA")
            ac = load_u(cond, meth, "AC")
            aa = load_u(cond, meth, "AA")
            nulls_ac = {nm: [load_u(cond, meth, f"{kd}:{r}:AC") for r in range(REPS)]
                        for nm, kd in (("uniform", "Null-Uniform"), ("band", "Null-Band"), ("spatial", "Null-Spatial"))}
            nulls_aa = {nm: [load_u(cond, meth, f"{kd}:{r}:AA") for r in range(REPS)]
                        for nm, kd in (("uniform", "Null-Uniform"), ("band", "Null-Band"), ("spatial", "Null-Spatial"))}

            keys = sorted(set(fc) & set(fa) & set(cc) & set(ca) & set(ac) & set(aa) & set(nulls_aa["spatial"][0]))
            boot = ImgBoot(keys)
            fc_a = np.asarray([fc[k]["correct"] for k in keys], dtype=bool)
            fa_a = np.asarray([fa[k]["correct"] for k in keys], dtype=bool)
            cc_a = np.asarray([cc[k]["correct"] for k in keys], dtype=bool)
            ca_a = np.asarray([ca[k]["correct"] for k in keys], dtype=bool)
            ac_a = np.asarray([ac[k]["correct"] for k in keys], dtype=bool)
            aa_a = np.asarray([aa[k]["correct"] for k in keys], dtype=bool)
            U = fc_a & cc_a

            csf_v = (fa_a & (~aa_a)).astype(float)
            inh_v = ((~fa_a) & (~aa_a)).astype(float)
            csr_v = ((~fa_a) & aa_a).astype(float)
            asr_v = (~fa_a).astype(float)
            ef_v = 0.5 * (cc_a.astype(float) - ca_a.astype(float) + ac_a.astype(float) - aa_a.astype(float))
            es_v = 0.5 * (cc_a.astype(float) - ac_a.astype(float) + ca_a.astype(float) - aa_a.astype(float))

            null_out = {}
            ex_vecs_by_key: Dict[str, Dict[str, float]] = {}
            col_entry: Dict[str, Any] = {}
            real_col = eval_collider_strata(boot, U, fa_a, cc_a, ca_a, ac_a, aa_a)
            col_entry["real"] = {k: v for k, v in real_col.items() if not k.startswith("_")}

            for nm in ("uniform", "band", "spatial"):
                nac_arrs = [np.asarray([nulls_ac[nm][r][k]["correct"] for k in keys], dtype=bool) for r in range(REPS)]
                naa_arrs = [np.asarray([nulls_aa[nm][r][k]["correct"] for k in keys], dtype=bool) for r in range(REPS)]
                nf_csf = np.mean([(fa_a & (~naa_arrs[r])).astype(float) for r in range(REPS)], axis=0)
                ex_csf = csf_v - nf_csf
                nes = np.mean([0.5 * (cc_a.astype(float) - nac_arrs[r].astype(float) + ca_a.astype(float) - naa_arrs[r].astype(float)) for r in range(REPS)], axis=0)
                ex_es = es_v - nes
                null_out[nm] = {
                    "null_CSFR": boot.ci(nf_csf, U),
                    "excess_CSFR": boot.ci(ex_csf, U),
                    "excess_E_S": boot.ci(ex_es, U),
                }
                for pos, k in enumerate(keys):
                    if U[pos]:
                        ex_vecs_by_key.setdefault(k, {})[nm] = float(ex_csf[pos])

                # Collider Delta E_S: draw0 AND mean5
                per_r = [eval_collider_strata(boot, U, fa_a, cc_a, ca_a, nac_arrs[r], naa_arrs[r]) for r in range(REPS)]
                pts5 = np.array([d["_pt"] for d in per_r], dtype=float)
                bmat5 = np.stack([d["_b"] for d in per_r], axis=0)
                pt_m5 = float(np.nanmean(pts5)) if np.isfinite(pts5).any() else math.nan
                b_m5 = np.mean(bmat5, axis=0)
                col_entry[nm] = {
                    "draw0": {k: v for k, v in per_r[0].items() if not k.startswith("_")},
                    "mean5": {
                        **_pack_boot(pt_m5, b_m5, None, None),
                        "per_draw_pp": [None if not np.isfinite(x) else round(float(x * 100.0), 2) for x in pts5],
                        "mean_n_CSF": round(float(np.mean([d["n_CSF"] for d in per_r])), 1),
                        "mean_n_INH": round(float(np.mean([d["n_INH"] for d in per_r])), 1),
                    },
                }

            cells[f"{cond}|{meth}"] = {
                "n_items_total": len(keys),
                "n_images_total": boot.n_img,
                "U_items": int(U.sum()),
                "U_images": int(len(set(boot.labels[U]))),
                "clean_acc": boot.ci(cc_a.astype(float)),
                "adv_acc": boot.ci(aa_a.astype(float)),
                "full_clean_acc": boot.ci(fc_a.astype(float)),
                "full_adv_acc": boot.ci(fa_a.astype(float)),
                "CSFR": boot.ci(csf_v, U),
                "pi_INH": boot.ci(inh_v, U),
                "pi_CSR": boot.ci(csr_v, U),
                "ASR_U": boot.ci(asr_v, U),
                "E_F_U": boot.ci(ef_v, U),
                "E_S_U": boot.ci(es_v, U),
                "mean_d_swapped": round(float(np.mean([aa[k].get("d_swapped", np.nan) for i, k in enumerate(keys) if U[i]])), 2),
                "mean_jaccard_spatial": round(float(np.mean([aa[k].get("mean_jaccard_null_vs_real", np.nan) for i, k in enumerate(keys) if U[i]])), 4),
                "nulls": null_out,
            }
            collider[f"{cond}|{meth}"] = col_entry
            vec_cache[(cond, meth)] = ex_vecs_by_key

            # C3 AUROC (-|m_prune_clean|, dm_prune_clean, -|m_full_clean|)
            m_full = np.asarray([abs(fc[k]["score"]) for k in keys], dtype=float)
            m_prune = np.asarray([abs(cc[k]["score"]) for k in keys], dtype=float)
            dm = m_full - m_prune
            c3[f"{cond}|{meth}"] = {
                "neg_m_prune_clean": boot.auroc_ci(fa_a & (~aa_a), -m_prune, U),
                "dm_prune_clean": boot.auroc_ci(fa_a & (~aa_a), dm, U),
                "neg_m_full_clean": boot.auroc_ci(fa_a & (~aa_a), -m_full, U),
            }

            # Exploratory attr vs rel subgroup for FastV
            if meth == "fastv":
                sub_out = {}
                for cat in ("attr", "rel"):
                    cm = U & np.asarray([cat_map.get(k) == cat for k in keys], dtype=bool)
                    nf_s = np.mean([(fa_a & (~np.asarray([nulls_aa["spatial"][r][k]["correct"] for k in keys], dtype=bool))).astype(float) for r in range(REPS)], axis=0)
                    nf_b = np.mean([(fa_a & (~np.asarray([nulls_aa["band"][r][k]["correct"] for k in keys], dtype=bool))).astype(float) for r in range(REPS)], axis=0)
                    sub_out[cat] = {
                        "U_items": int(cm.sum()),
                        "CSFR": boot.ci(csf_v, cm),
                        "excess_band": boot.ci(csf_v - nf_b, cm),
                        "excess_spatial": boot.ci(csf_v - nf_s, cm),
                    }
                by_cat_fastv[cond] = sub_out

    conn.close()

    # Paired contrasts on common U
    paired: Dict[str, Any] = {}
    for meth in METHODS:
        for ca_n, cb_n in (("cira", "gauss_sigma32"), ("pgd_vis_eps4", "gauss_sigma32"), ("cira", "pgd_vis_eps4"), ("cira", "gauss_sigma16")):
            va, vb = vec_cache[(ca_n, meth)], vec_cache[(cb_n, meth)]
            common = sorted(set(va) & set(vb))
            bt = ImgBoot(common)
            paired[f"{meth}|{ca_n}_minus_{cb_n}"] = {
                nm: bt.ci(np.array([va[k][nm] - vb[k][nm] for k in common]))
                for nm in ("uniform", "band", "spatial")
            }

    # Joint 6-test Holm family (Exp13-A: A1_k96, A1_k64, A2 + Exp13-B: G1, G2, G3)
    m13a = json.loads(EXP13A_METRICS.read_text(encoding="utf-8"))["confirmatory"]
    g1_u = paired["fastv|cira_minus_gauss_sigma32"]["uniform"]
    g1_b = paired["fastv|cira_minus_gauss_sigma32"]["band"]
    g2 = cells["cira|fastv"]["nulls"]["spatial"]["excess_CSFR"]
    g3_u = collider["cira|fastv"]["uniform"]["draw0"]["delta_E_S"]
    g3_b = collider["cira|fastv"]["band"]["draw0"]["delta_E_S"]
    g3_u5 = collider["cira|fastv"]["uniform"]["mean5"]
    g3_b5 = collider["cira|fastv"]["band"]["mean5"]

    holm_family = holm_adjust({
        "A1_k96": {
            "source": "Exp13-A POPE FastV k=96 CIRA Excess_Spatial",
            "est_summary": f"{m13a['A1_k96']['est']:+.2f} [{m13a['A1_k96']['lo']:+.2f}, {m13a['A1_k96']['hi']:+.2f}]",
            "ci_lo": m13a["A1_k96"]["lo"], "p_raw": m13a["A1_k96"]["p_one_sided"],
            "n_items": m13a["A1_k96"]["n_items"], "n_images": m13a["A1_k96"]["n_images"],
        },
        "A1_k64": {
            "source": "Exp13-A POPE FastV k=64 CIRA Excess_Spatial",
            "est_summary": f"{m13a['A1_k64']['est']:+.2f} [{m13a['A1_k64']['lo']:+.2f}, {m13a['A1_k64']['hi']:+.2f}]",
            "ci_lo": m13a["A1_k64"]["lo"], "p_raw": m13a["A1_k64"]["p_one_sided"],
            "n_items": m13a["A1_k64"]["n_items"], "n_images": m13a["A1_k64"]["n_images"],
        },
        "A2_k64_minus_k144": {
            "source": "Exp13-A POPE FastV CIRA Excess_Spatial(k64 - k144)",
            "est_summary": f"{m13a['A2_k64_minus_k144']['est']:+.2f} [{m13a['A2_k64_minus_k144']['lo']:+.2f}, {m13a['A2_k64_minus_k144']['hi']:+.2f}]",
            "ci_lo": m13a["A2_k64_minus_k144"]["lo"], "p_raw": m13a["A2_k64_minus_k144"]["p_one_sided"],
            "n_items": m13a["A2_k64_minus_k144"]["n_items"], "n_images": m13a["A2_k64_minus_k144"]["n_images"],
        },
        "G1_cira_minus_gauss32_uniband": {
            "source": "Exp13-B GQA FastV k=144 (CIRA - Gauss32) IU over Uniform & Band",
            "est_summary": f"Unif {g1_u['est']:+.2f} [{g1_u['lo']:+.2f}, {g1_u['hi']:+.2f}] | Band {g1_b['est']:+.2f} [{g1_b['lo']:+.2f}, {g1_b['hi']:+.2f}]",
            "ci_lo": min(g1_u["lo"], g1_b["lo"]), "p_raw": max(g1_u["p_one_sided"], g1_b["p_one_sided"]),
            "n_items": g1_u["n_items"], "n_images": g1_u["n_images"],
        },
        "G2_cira_excess_spatial": {
            "source": "Exp13-B GQA FastV k=144 CIRA Excess_Spatial",
            "est_summary": f"{g2['est']:+.2f} [{g2['lo']:+.2f}, {g2['hi']:+.2f}]",
            "ci_lo": g2["lo"], "p_raw": g2["p_one_sided"],
            "n_items": g2["n_items"], "n_images": g2["n_images"],
        },
        "G3_collider_delta_es_uniband": {
            "source": "Exp13-B GQA FastV k=144 CIRA Null-Uniform & Null-Band Delta_E_S (draw0 IU; mean5 in notes)",
            "est_summary": f"Unif0 {g3_u['est']:+.2f} [{g3_u['lo']:+.2f}, {g3_u['hi']:+.2f}] | Band0 {g3_b['est']:+.2f} [{g3_b['lo']:+.2f}, {g3_b['hi']:+.2f}]",
            "mean5_summary": f"Unif5 {g3_u5['est']:+.2f} [{g3_u5['lo']:+.2f}, {g3_u5['hi']:+.2f}] | Band5 {g3_b5['est']:+.2f} [{g3_b5['lo']:+.2f}, {g3_b5['hi']:+.2f}]",
            "ci_lo": min(g3_u["lo"], g3_b["lo"]) if (g3_u["lo"] is not None and g3_b["lo"] is not None) else None,
            "p_raw": max(g3_u["p_one_sided"], g3_b["p_one_sided"]) if (g3_u["p_one_sided"] is not None and g3_b["p_one_sided"] is not None) else None,
            "n_items": f"Unif({collider['cira|fastv']['uniform']['draw0']['n_CSF']}/{collider['cira|fastv']['uniform']['draw0']['n_INH']}), Band({collider['cira|fastv']['band']['draw0']['n_CSF']}/{collider['cira|fastv']['band']['draw0']['n_INH']})",
            "n_images": cells["cira|fastv"]["U_images"],
        },
    })

    metrics = {
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "protocol": {"seed": SEED, "bootstrap_draws": DRAWS, "resampling": "image_cluster", "cohort": "GQA testdev-balanced formal 300 images"},
        "joint_6test_holm": holm_family,
        "cells": cells,
        "paired_contrasts": paired,
        "collider_delta_es": collider,
        "c3_auroc": c3,
        "exploratory_by_cat_fastv": by_cat_fastv,
    }
    save(out_dir / "metrics_exp13b.json", metrics)

    # Render Markdown Report
    md = [
        "# Exp13-B · GQA testdev-balanced Yes/No（300 图 / 1,722 题）完整报告与联合 6 项 Holm 检验",
        "",
        f"- 生成时间（UTC）：`{metrics['generated_at']}`",
        "- 模型与协议：`LLaVA-1.5-7B`（FP16 decoder + FP32 historical vision），`exp3_fastv_robustness.prompt()`，Yes/No 单步 logit（`3869/1939`），1,000 次图像聚类 Bootstrap（`seed=42`）。",
        "",
        "## 1. 全部 6 项预注册确认性检验联合 Holm-Bonferroni 校正表（Exp13-A + Exp13-B）",
        "",
        "| 检验 | 定义 | 估计与 95% CI (pp) | n (items/img) | 原始单侧 p | Holm p | 通过 (`p_Holm<0.05` 且 `CI_lo>0`) |",
        "|---|---|---|---|---:|---:|:---:|",
    ]
    for name, h in holm_family.items():
        md.append(
            f"| `{name}` | {h['source']} | {h['est_summary']} | {h['n_items']}/{h['n_images']} | "
            f"{h['p_raw']:.4f} | {h['p_holm']:.4f} | **{'PASS' if h['passes_holm'] else 'FAIL'}** |"
        )
    md.append(f"- G3 `mean5` 补充：`{holm_family['G3_collider_delta_es_uniband']['mean5_summary']}`")

    md += [
        "",
        "## 2. GQA 300 图各单元格分层失效、2×2 析因与三重零模型超额 CSFR",
        "",
        "| 条件 | 方法 | Clean Acc | Adv Acc | |U| (题/图) | CSFR | π_INH | π_CSR | ASR_U | E_F(U) | E_S(U) | Excess (Unif) | Excess (Band) | **Excess (Spatial)** |",
        "|---|---|---|---|---:|---|---|---|---|---|---|---|---|---|",
    ]
    for k, c in cells.items():
        cond, meth = k.split("|", 1)
        md.append(
            f"| `{cond}` | `{meth}` | {fmt_d(c['clean_acc'], False)} | {fmt_d(c['adv_acc'], False)} | "
            f"{c['U_items']}/{c['U_images']} | {fmt_d(c['CSFR'], False)} | {fmt_d(c['pi_INH'], False)} | "
            f"{fmt_d(c['pi_CSR'], False)} | {fmt_d(c['ASR_U'], False)} | {fmt_d(c['E_F_U'])} | {fmt_d(c['E_S_U'])} | "
            f"{fmt_d(c['nulls']['uniform']['excess_CSFR'])} | {fmt_d(c['nulls']['band']['excess_CSFR'])} | "
            f"**{fmt_d(c['nulls']['spatial']['excess_CSFR'])}** |"
        )

    md += [
        "",
        "## 3. 公共 U 上配对超额差（`CIRA − Gauss32`, `PGD − Gauss32`, `CIRA − PGD`）",
        "",
        "| 方法 | 对比 | Excess (Uniform) 差 | Excess (Band) 差 | **Excess (Spatial) 差** |",
        "|---|---|---|---|---|",
    ]
    for k, v in paired.items():
        meth, con = k.split("|", 1)
        md.append(
            f"| `{meth}` | `{con.replace('_minus_', ' − ')}` | {fmt_d(v['uniform'])} | {fmt_d(v['band'])} | **{fmt_d(v['spatial'])}** |"
        )

    md += [
        "",
        "## 4. GQA 碰撞偏倚 $\\Delta E_S$（Real 与三重零模型自身分层，`draw0` 与 `mean5`）",
        "",
        "| 条件 | 方法 | Real $\\Delta E_S$ (`n_CSF/n_INH`) | Null-Uniform (`draw0` / `mean5`) | Null-Band (`draw0` / `mean5`) | Null-Spatial (`draw0` / `mean5`) |",
        "|---|---|---|---|---|---|",
    ]
    def fmt_m5(x):
        if x.get("est") is None or x.get("lo") is None:
            return "N/A"
        return f"`{x['est']:+.2f}` [{x['lo']:+.2f}, {x['hi']:+.2f}] (v={x['valid']})"

    for k, col in collider.items():
        cond, meth = k.split("|", 1)
        r = col["real"]
        u0, u5 = col["uniform"]["draw0"], col["uniform"]["mean5"]
        b0, b5 = col["band"]["draw0"], col["band"]["mean5"]
        s0, s5 = col["spatial"]["draw0"], col["spatial"]["mean5"]
        md.append(
            f"| `{cond}` | `{meth}` | {fmt_d(r['delta_E_S'])} ({r['n_CSF']}/{r['n_INH']}) | "
            f"{fmt_d(u0['delta_E_S'])} / {fmt_m5(u5)} | "
            f"{fmt_d(b0['delta_E_S'])} / {fmt_m5(b5)} | "
            f"{fmt_d(s0['delta_E_S'])} / {fmt_m5(s5)} |"
        )

    md += [
        "",
        "## 5. C3 攻击前预测 AUROC（`-|m_prune_clean|` vs `dm_prune_clean` vs `-|m_full_clean|`）",
        "",
        "| 条件 | 方法 | `-|m_prune_clean|` AUROC | `dm_prune_clean` AUROC | `-|m_full_clean|` AUROC |",
        "|---|---|---|---|---|",
    ]
    for k, d in c3.items():
        cond, meth = k.split("|", 1)
        fa = lambda x: "N/A" if x["est"] is None else f"{x['est']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}] (n={x['n_pos']}/{x['n_items']}, v={x['valid']})"
        md.append(f"| `{cond}` | `{meth}` | {fa(d['neg_m_prune_clean'])} | {fa(d['dm_prune_clean'])} | {fa(d['neg_m_full_clean'])} |")

    md += [
        "",
        "## 6. 探索性题型拆解（FastV `k=144`：`attr` vs `rel`）",
        "",
        "| 条件 | 题型 | |U| | CSFR | Excess (Band) | Excess (Spatial) |",
        "|---|---|---:|---|---|---|",
    ]
    for cond, sd in by_cat_fastv.items():
        for cat in ("attr", "rel"):
            d = sd[cat]
            md.append(f"| `{cond}` | `{cat}` | {d['U_items']} | {fmt_d(d['CSFR'], False)} | {fmt_d(d['excess_band'])} | {fmt_d(d['excess_spatial'])} |")

    (out_dir / "REPORT_exp13b.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Complete manifest with SHA-256 of ALL scripts, cohort, attack manifests, and run files
    script_hashes = {}
    for sp in sorted(EXP13_DIR.glob("*.py")) + [EXP13_DIR / "PREREG_exp13_v1.0.md"]:
        if sp.is_file():
            script_hashes[sp.name] = sha256_file(sp)
    data_hashes = {}
    for dp in (COHORT_PATH, ROOT / "data/gqa_exp13/summary_gqa_cohort.json", FROZEN_CIRA / "cira_manifest.json", FROZEN_PGD / "pgd_manifest.json"):
        if dp.is_file():
            data_hashes[dp.name] = sha256_file(dp)
    run_hashes = {
        p.name: sha256_file(p)
        for p in sorted(out_dir.iterdir())
        if p.is_file() and p.name not in ("experiment_manifest.json", "run.log") and not p.name.endswith(("-shm", "-wal"))
    }
    save(out_dir / "experiment_manifest.json", {
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "scripts_sha256": script_hashes,
        "data_manifests_sha256": data_hashes,
        "run_files_sha256": run_hashes,
    })
    print("Exp13-B report & 6-test Holm table written successfully!", flush=True)
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("full", "report"), required=True)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    if args.mode == "full":
        run_full(args.out_dir)
    else:
        compute_report(args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
