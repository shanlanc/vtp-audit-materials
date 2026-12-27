#!/usr/bin/env python3
"""Exp12-4: Spatially-Matched Random Null (Null-Spatial, 4x4 grid = 16 blocks of 6x6 patches)
on LLaVA-1.5-7B shared_300 (FastV + VisionZip-style, k=144).

Pure inference only (`torch.inference_mode()`), zero gradient calls.
Opens historical `eval_exp12.sqlite` strictly read-only (`mode=ro`) to compute paired
Excess CSFR vs Null-Spatial alongside Null-Uniform and Null-Band, plus paired contrasts
against the benign Gaussian noise floor (gauss_sigma32) and stop-gate evaluation.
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
from typing import Any, Dict, List

import numpy as np
import torch

EXP12_DIR = Path("./exp12")
if str(EXP12_DIR) not in sys.path:
    sys.path.insert(0, str(EXP12_DIR))

from assets import ROOT, checkpoint, cohorts, save  # noqa: E402
from infer import (  # noqa: E402
    FrozenImages,
    Resident,
    deterministic_seed,
    normal_order,
    render,
    score_array,
    tape,
)
from replay import Rows, build_base, scores  # noqa: E402

EXP12_DB = Path("./runs/exp12_20261203T170814Z/eval_exp12.sqlite")
CONDS = ("cira", "pgd_vis_eps4", "gauss_sigma16", "gauss_sigma32")
GRID_SIDE = 24
BLOCKS_PER_SIDE = 4  # 4x4 = 16 spatial blocks of 6x6 = 36 patches each
N_BLOCKS = BLOCKS_PER_SIDE * BLOCKS_PER_SIDE
PATCH_BLOCK = np.array(
    [((t // GRID_SIDE) // (GRID_SIDE // BLOCKS_PER_SIDE)) * BLOCKS_PER_SIDE
     + ((t % GRID_SIDE) // (GRID_SIDE // BLOCKS_PER_SIDE))
     for t in range(GRID_SIDE * GRID_SIDE)],
    dtype=np.int64,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sample_spatial_null(
    order: np.ndarray,
    actual: np.ndarray,
    method: str,
    condition: str,
    image: str,
    qid: str,
    reps: int = 5,
):
    """Sample 4x4-block spatially-matched random nulls matching BOTH swap count d
    AND exact per-block drop & add histograms on the 24x24 CLIP ViT patch grid."""
    k = len(actual)
    sc = np.asarray(order[:k], dtype=np.int64)
    outside = np.asarray(order[k:], dtype=np.int64)
    sa = np.asarray(actual, dtype=np.int64)

    in_sa = np.isin(sc, sa)
    in_sc = np.isin(sa, sc)
    dropped_real = sc[~in_sa]
    added_real = sa[~in_sc]
    d = int(len(dropped_real))
    common = k - d
    assert len(added_real) == d

    drop_hist = np.bincount(PATCH_BLOCK[dropped_real], minlength=N_BLOCKS)
    add_hist = np.bincount(PATCH_BLOCK[added_real], minlength=N_BLOCKS)

    sc_by_b = [sc[PATCH_BLOCK[sc] == b] for b in range(N_BLOCKS)]
    out_by_b = [outside[PATCH_BLOCK[outside] == b] for b in range(N_BLOCKS)]

    picks = {}
    jacc_vs_real = []
    for rep in range(reps):
        rng = np.random.Generator(
            np.random.PCG64(deterministic_seed(f"exp12_4:Null-Spatial:{rep}:{image}:{qid}:{condition}:{method}"))
        )
        drop_parts = []
        add_parts = []
        for b in range(N_BLOCKS):
            nd = int(drop_hist[b])
            if nd > 0:
                drop_parts.append(rng.choice(sc_by_b[b], nd, replace=False))
            na = int(add_hist[b])
            if na > 0:
                add_parts.append(rng.choice(out_by_b[b], na, replace=False))
        drop_sel = np.concatenate(drop_parts) if drop_parts else np.empty(0, dtype=np.int64)
        add_sel = np.concatenate(add_parts) if add_parts else np.empty(0, dtype=np.int64)
        s_null = np.concatenate((sc[~np.isin(sc, drop_sel)], add_sel))

        # Exact mathematical invariants on every single draw
        assert len(s_null) == k and len(set(s_null.tolist())) == k
        assert int(np.isin(sc, s_null).sum()) == common
        assert np.array_equal(np.bincount(PATCH_BLOCK[drop_sel], minlength=N_BLOCKS), drop_hist)
        assert np.array_equal(np.bincount(PATCH_BLOCK[add_sel], minlength=N_BLOCKS), add_hist)

        inter_real = int(np.isin(s_null, sa).sum())
        jacc_vs_real.append(inter_real / float(2 * k - inter_real))
        picks[rep] = s_null

    meta = {
        "m_overlap": common,
        "d_swapped": d,
        "spatial_blocks": N_BLOCKS,
        "mean_jaccard_null_vs_real": float(np.mean(jacc_vs_real)),
    }
    return picks, meta


class BootCI:
    """1,000-rep image-clustered percentile bootstrap (seed=42) matching Exp12 protocol."""
    def __init__(self, item_keys: List[str], reps: int = 1000, seed: int = 42):
        self.n = len(item_keys)
        imgs = np.asarray([k.split("|", 1)[0] for k in item_keys])
        uniq, inv = np.unique(imgs, return_inverse=True)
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


def _fmt(d: dict, signed: bool = False) -> str:
    if signed:
        return f"{d['est']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]"
    return f"{d['est']:.2f} [{d['lo']:.2f}, {d['hi']:.2f}]"


@torch.inference_mode()
def run_smoke_and_eval(out_dir: Path, smoke_only: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    _, pope, _ = cohorts()

    with torch.inference_mode(), ExitStack() as stack:
        engine = Resident([q["text"] for q in pope[0]["questions"]], stack)
        source = FrozenImages()

        # Smoke Gate: verify exact 0.0 replay parity vs eval_exp12.sqlite + spatial null invariants on 5 images
        c12 = sqlite3.connect(f"file:{EXP12_DB.as_posix()}?mode=ro", uri=True)
        smoke_records = []
        for item in pope[:5]:
            img = item["image"]
            qs = [q["text"] for q in item["questions"]]
            lay = engine.layout(qs)
            for cname, cond in (("cira_clean", "cira"), ("clean", "pgd_vis_eps4")):
                c_b = build_base(engine, lay, qs, img, source.read(img, cname, engine, item["path"]), False)
                a_b = build_base(engine, lay, qs, img, source.read(img, cond, engine, item["path"]), False)
                # Compare native AA score vs archived eval_exp12.sqlite
                for meth in ("fastv", "visionzip"):
                    here = score_array(a_b["scores"][meth])
                    arch = []
                    for q in item["questions"]:
                        key = f"{img}|{q['question_id']}"
                        row = c12.execute(
                            "SELECT payload FROM units WHERE stage='stage1' AND dataset='pope' AND condition=? AND method=? AND defense='AA' AND item_key=?",
                            (cond, meth, key),
                        ).fetchone()
                        assert row is not None, f"Missing archived {cond}/{meth}/{key}"
                        arch.append(json.loads(row[0])["score"])
                    diff = float(np.max(np.abs(here - np.asarray(arch))))
                    assert diff < 1e-3, f"Archive replay mismatch {cond}/{meth}/{img}: diff={diff}"
                    # Exercise spatial null sampling
                    if meth == "fastv":
                        _, sm = sample_spatial_null(c_b["fastv_order"][0], a_b["fastv_order"][0, :144], meth, cond, img, str(item["questions"][0]["question_id"]))
                    else:
                        _, sm = sample_spatial_null(c_b["z_order"], a_b["z_order"][:122], meth, cond, img, str(item["questions"][0]["question_id"]))
                    smoke_records.append({"image": img, "cond": cond, "method": meth, "max_diff": diff, **sm})
        c12.close()
        save(out_dir / "smoke_null_spatial.json", {"passed": True, "records": smoke_records})
        print(
            f"[SMOKE] Null-Spatial PASSED! max_replay_diff={max(r['max_diff'] for r in smoke_records):.6f}, "
            f"mean_jaccard_null_vs_real={np.mean([r['mean_jaccard_null_vs_real'] for r in smoke_records]):.3f}",
            flush=True,
        )
        if smoke_only:
            return

        # Full 300-image evaluation (resumable SQLite checkpoint)
        t0 = time.time()
        with closing(checkpoint(out_dir)) as conn:
            rows = Rows(conn, "null_spatial", "pope")
            for idx, item in enumerate(pope, 1):
                img = item["image"]
                if rows.done(img):
                    continue
                qs = [q["text"] for q in item["questions"]]
                qids = [str(q["question_id"]) for q in item["questions"]]
                lay = engine.layout(qs)

                bases = {
                    "clean": build_base(engine, lay, qs, img, source.read(img, "clean", engine, item["path"]), False),
                    "cira_clean": build_base(engine, lay, qs, img, source.read(img, "cira_clean", engine, item["path"]), False),
                }

                for cond in CONDS:
                    c_b = bases["cira_clean" if cond == "cira" else "clean"]
                    a_b = build_base(engine, lay, qs, img, source.read(img, cond, engine, item["path"]), False)

                    # FastV Null-Spatial (5 reps, batched across AC and AA)
                    f_sel_by_rep = {r: [] for r in range(5)}
                    f_meta = []
                    for qi, qid in enumerate(qids):
                        picks, mf = sample_spatial_null(c_b["fastv_order"][qi], a_b["fastv_order"][qi, :144], "fastv", cond, img, qid, reps=5)
                        f_meta.append(mf)
                        for r in range(5):
                            f_sel_by_rep[r].append(picks[r])
                    f_map = {f"R{r}": np.stack(f_sel_by_rep[r]) for r in range(5)}
                    f_ac = engine.fastv_forward(lay, c_b["prefix"], f_map)
                    f_aa = engine.fastv_forward(lay, a_b["prefix"], f_map)
                    for r in range(5):
                        scores(rows, cond, "fastv", f"Null-Spatial:{r}:AC", item, f_ac[f"R{r}"], f_meta)
                        scores(rows, cond, "fastv", f"Null-Spatial:{r}:AA", item, f_aa[f"R{r}"], f_meta)

                    # VisionZip-style Null-Spatial (image-level operator shared across 6 questions? Match Exp12 per-qid seed!)
                    z_tapes_by_rep = {r: [] for r in range(5)}
                    z_meta = []
                    for qi, qid in enumerate(qids):
                        picks, mz = sample_spatial_null(c_b["z_order"], a_b["z_order"][:122], "visionzip", cond, img, qid, reps=5)
                        z_meta.append(mz)
                        for r in range(5):
                            z_tapes_by_rep[r].append(tape(c_b["visual"][0], picks[r]))
                    for r in range(5):
                        cp = torch.stack([render(engine, c_b["visual"][0], t) for t in z_tapes_by_rep[r]])
                        ap = torch.stack([render(engine, a_b["visual"][0], t) for t in z_tapes_by_rep[r]])
                        scores(rows, cond, "visionzip", f"Null-Spatial:{r}:AC", item, engine.zipped(qs, cp), z_meta)
                        scores(rows, cond, "visionzip", f"Null-Spatial:{r}:AA", item, engine.zipped(qs, ap), z_meta)

                rows.mark(img)
                if idx % 10 == 0 or idx == len(pope):
                    conn.commit()
                    elapsed = time.time() - t0
                    save(out_dir / "progress.json", {
                        "stage": "null_spatial_300",
                        "done": idx,
                        "total": len(pope),
                        "pct": round(100.0 * idx / len(pope), 2),
                        "elapsed_sec": round(elapsed, 1),
                        "updated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
                    })
                    print(f"[NULL-SPATIAL] Committed {idx}/{len(pope)} images ({elapsed:.1f}s)", flush=True)


def compute_report(out_dir: Path) -> Dict[str, Any]:
    """Combine read-only eval_exp12.sqlite with local Null-Spatial DB to generate full tables & stop-gate verdict."""
    c12 = sqlite3.connect(f"file:{EXP12_DB.as_posix()}?mode=ro", uri=True)
    csp = sqlite3.connect(f"file:{(out_dir / 'eval_exp12.sqlite').as_posix()}?mode=ro", uri=True)

    def load_u(conn, stage, cond, meth, defense):
        return {
            k: json.loads(p)
            for k, p in conn.execute(
                "SELECT item_key, payload FROM units WHERE stage=? AND dataset='pope' AND condition=? AND method=? AND defense=?",
                (stage, cond, meth, defense),
            )
        }

    full_clean_pad = load_u(c12, "stage1", "clean", "full", "orig")
    full_clean_cira = load_u(c12, "stage1", "cira_clean", "full", "orig")

    cells: Dict[str, Any] = {}
    vec_cache: Dict[Any, Any] = {}

    for cond in CONDS:
        fc = full_clean_cira if cond == "cira" else full_clean_pad
        fa = load_u(c12, "stage1", cond, "full", "orig")
        for meth in ("fastv", "visionzip"):
            cc = load_u(c12, "stage1", cond, meth, "CC")
            aa = load_u(c12, "stage1", cond, meth, "AA")
            ca = load_u(c12, "stage1", cond, meth, "CA")
            ac = load_u(c12, "stage1", cond, meth, "AC")

            nu_aa = [load_u(c12, "stage1", cond, meth, f"Null-Uniform:{r}:AA") for r in range(5)]
            nb_aa = [load_u(c12, "stage1", cond, meth, f"Null-Band:{r}:AA") for r in range(5)]
            ns_aa = [load_u(csp, "null_spatial", cond, meth, f"Null-Spatial:{r}:AA") for r in range(5)]
            ns_ac = [load_u(csp, "null_spatial", cond, meth, f"Null-Spatial:{r}:AC") for r in range(5)]

            keys = sorted(set(fc) & set(fa) & set(cc) & set(aa) & set(ns_aa[0]))
            u_keys = [k for k in keys if fc[k]["correct"] == 1 and cc[k]["correct"] == 1]
            boot = BootCI(u_keys)

            csf = np.array([1.0 if (fa[k]["correct"] == 1 and aa[k]["correct"] == 0) else 0.0 for k in u_keys])
            es_real = np.array([0.5 * ((1.0 - ac[k]["correct"]) + (ca[k]["correct"] - aa[k]["correct"])) for k in u_keys])

            def null_fail_vec(naa_list):
                return np.mean([[1.0 if (fa[k]["correct"] == 1 and naa_list[r][k]["correct"] == 0) else 0.0 for k in u_keys] for r in range(5)], axis=0)

            nf_u = null_fail_vec(nu_aa)
            nf_b = null_fail_vec(nb_aa)
            nf_s = null_fail_vec(ns_aa)
            ex_u = csf - nf_u
            ex_b = csf - nf_b
            ex_s = csf - nf_s

            # Excess E_S(U) vs Null-Spatial
            es_ns = np.mean([[0.5 * ((1.0 - ns_ac[r][k]["correct"]) + (ca[k]["correct"] - ns_aa[r][k]["correct"])) for k in u_keys] for r in range(5)], axis=0)
            ex_es_s = es_real - es_ns

            # Conditioned draw-0 Delta E_S under Null-Spatial (collider check!)
            s0_csf = [k for k in u_keys if fa[k]["correct"] == 1 and ns_aa[0][k]["correct"] == 0]
            s0_inh = [k for k in u_keys if fa[k]["correct"] == 0 and ns_aa[0][k]["correct"] == 0]
            def es_sub(ks):
                if not ks: return float("nan")
                return 100.0 * float(np.mean([0.5 + 0.5 * (ca[k]["correct"] - ns_ac[0][k]["correct"]) for k in ks]))
            delta_es_spatial_d0 = es_sub(s0_csf) - es_sub(s0_inh)

            mean_j_nr = float(np.mean([ns_aa[0][k].get("mean_jaccard_null_vs_real", np.nan) for k in u_keys]))
            mean_d = float(np.mean([ns_aa[0][k].get("d_swapped", np.nan) for k in u_keys]))

            cells[f"{cond}|{meth}"] = {
                "u_count": len(u_keys),
                "mean_d": round(mean_d, 2),
                "mean_jaccard_null_vs_real": round(mean_j_nr, 4),
                "CSFR": boot.ci(lambda idx: 100.0 * csf[idx].mean()),
                "null_spatial_CSFR": boot.ci(lambda idx: 100.0 * nf_s[idx].mean()),
                "excess_uniform": boot.ci(lambda idx: 100.0 * ex_u[idx].mean()),
                "excess_band": boot.ci(lambda idx: 100.0 * ex_b[idx].mean()),
                "excess_spatial": boot.ci(lambda idx: 100.0 * ex_s[idx].mean()),
                "excess_es_spatial": boot.ci(lambda idx: 100.0 * ex_es_s[idx].mean()),
                "collider_delta_es_spatial_draw0": round(delta_es_spatial_d0, 2),
            }
            vec_cache[(cond, meth)] = {k: {"u": ex_u[i], "b": ex_b[i], "s": ex_s[i]} for i, k in enumerate(u_keys)}

    c12.close()
    csp.close()

    # Paired contrasts on common U (CIRA vs Gauss32, CIRA vs PGD, PGD vs Gauss32)
    paired: Dict[str, Any] = {}
    for meth in ("fastv", "visionzip"):
        for c_a, c_b in (("cira", "gauss_sigma32"), ("cira", "gauss_sigma16"), ("cira", "pgd_vis_eps4"), ("pgd_vis_eps4", "gauss_sigma32")):
            va, vb = vec_cache[(c_a, meth)], vec_cache[(c_b, meth)]
            common = sorted(set(va) & set(vb))
            boot = BootCI(common)
            du = np.array([va[k]["u"] - vb[k]["u"] for k in common])
            db = np.array([va[k]["b"] - vb[k]["b"] for k in common])
            ds = np.array([va[k]["s"] - vb[k]["s"] for k in common])
            paired[f"{meth}|{c_a}_minus_{c_b}"] = {
                "n_common_u": len(common),
                "excess_uniform_diff": boot.ci(lambda idx: 100.0 * du[idx].mean()),
                "excess_band_diff": boot.ci(lambda idx: 100.0 * db[idx].mean()),
                "excess_spatial_diff": boot.ci(lambda idx: 100.0 * ds[idx].mean()),
            }

    # Stop-gate evaluation
    cira_fv = cells["cira|fastv"]["excess_spatial"]
    cira_vs_g32 = paired["fastv|cira_minus_gauss_sigma32"]["excess_spatial_diff"]
    stop_gate_passed = bool(cira_fv["lo"] > 0.0 and cira_vs_g32["lo"] > 0.0)

    metrics = {
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "spatial_grid": f"{GRID_SIDE}x{GRID_SIDE} partitioned into {BLOCKS_PER_SIDE}x{BLOCKS_PER_SIDE}={N_BLOCKS} blocks of 6x6 patches",
        "stop_gate_passed": stop_gate_passed,
        "stop_gate_summary": {
            "cira_fastv_excess_spatial": cira_fv,
            "cira_minus_gauss32_fastv_spatial": cira_vs_g32,
        },
        "cells": cells,
        "paired_contrasts": paired,
    }
    save(out_dir / "metrics_null_spatial.json", metrics)

    md = [
        "# Exp12-4 · 空间位置匹配零模型（`Null-Spatial`，`4×4` 空间分块）完整报告",
        "",
        "- 模型与队列：`LLaVA-1.5-7B`，`shared_300`（300 图 / 1,800 题，`k = 144`），1,000 次图像聚类配对 Bootstrap（`seed = 42`）。",
        "- `Null-Spatial` 定义：将 `24×24` CLIP patch 网格划分为 `4×4 = 16` 个 `6×6` 空间子块，在每个子块内按真实攻击的丢弃数 $d_b^{\\text{drop}}$ 与补入数 $d_b^{\\text{add}}$ 无放回均匀抽样，从而同时精确匹配总换集数 $d$ 与 16 个空间区域的 2D 换集分布。",
        f"- **止损门控判定**：**`{'PASS' if stop_gate_passed else 'STOP_TRIGGERED'}`**（CIRA/FastV `Excess vs Null-Spatial = {_fmt(cira_fv)} pp`；`CIRA − Gauss σ32 = {_fmt(cira_vs_g32, signed=True)} pp`）。",
        "",
        "## 1. 三重零模型（Uniform / Band / Spatial）超额 CSFR 与碰撞偏倚对照",
        "",
        "| 条件 | 方法 | |U| | CSFR | Null-Spatial CSFR | Excess (Uniform) | Excess (Band) | **Excess (Spatial)** | Excess $E_S$ (Spatial) | Null-Spatial 自身 $\\Delta E_S$ | Jaccard(Null, Real) |",
        "|---|---|---:|---|---|---|---|---|---|---:|---:|",
    ]
    for k, rec in cells.items():
        cond, meth = k.split("|", 1)
        md.append(
            f"| `{cond}` | `{meth}` | {rec['u_count']} | {_fmt(rec['CSFR'])} | {_fmt(rec['null_spatial_CSFR'])} | "
            f"{_fmt(rec['excess_uniform'])} | {_fmt(rec['excess_band'])} | **{_fmt(rec['excess_spatial'])}** | "
            f"{_fmt(rec['excess_es_spatial'])} | {rec['collider_delta_es_spatial_draw0']:.2f} | {rec['mean_jaccard_null_vs_real']:.3f} |"
        )

    md += [
        "",
        "## 2. 公共 `U` 上配对超额差（`Null-Spatial` vs `Null-Band` vs `Null-Uniform`）",
        "",
        "| 方法 | 对比（A − B） | 公共 |U| | Excess (Uniform) 差 | Excess (Band) 差 | **Excess (Spatial) 差** |",
        "|---|---|---:|---|---|---|",
    ]
    for k, rec in paired.items():
        meth, con = k.split("|", 1)
        md.append(
            f"| `{meth}` | `{con.replace('_minus_', ' − ')}` | {rec['n_common_u']} | "
            f"{_fmt(rec['excess_uniform_diff'], signed=True)} | {_fmt(rec['excess_band_diff'], signed=True)} | "
            f"**{_fmt(rec['excess_spatial_diff'], signed=True)}** |"
        )

    (out_dir / "REPORT_null_spatial.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    summary = [
        "# Exp12-4 Null-Spatial 一页摘要",
        f"- **止损门控**：`{'PASS' if stop_gate_passed else 'STOP_TRIGGERED'}`",
        f"- `cira / fastv` Excess vs Null-Spatial: `{_fmt(cira_fv)} pp`（`CIRA − Gauss σ32`: `{_fmt(cira_vs_g32, signed=True)} pp`）",
        f"- `pgd_vis_eps4 / fastv` Excess vs Null-Spatial: `{_fmt(cells['pgd_vis_eps4|fastv']['excess_spatial'])} pp`（`PGD − Gauss σ32`: `{_fmt(paired['fastv|pgd_vis_eps4_minus_gauss_sigma32']['excess_spatial_diff'], signed=True)} pp`）",
    ]
    (out_dir / "SUMMARY_null_spatial.md").write_text("\n".join(summary) + "\n", encoding="utf-8")

    # Manifest with SHA-256
    manifest = {
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "run_files_sha256": {
            p.name: sha256_file(p)
            for p in sorted(out_dir.iterdir())
            if p.is_file() and p.name != "experiment_manifest.json" and not p.name.endswith(("-shm", "-wal"))
        },
    }
    save(out_dir / "experiment_manifest.json", manifest)
    print(f"Null-Spatial report written! stop_gate_passed={stop_gate_passed}", flush=True)
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "full", "report"), required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("./runs/exp12_4_null_spatial_300"))
    args = ap.parse_args()

    if args.mode == "report":
        compute_report(args.out_dir)
        return 0

    t0 = time.time()
    status_path = args.out_dir / "null_spatial_status.json"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    save(status_path, {"status": "RUNNING", "started_at": _dt.datetime.now(_dt.timezone.utc).isoformat()})

    run_smoke_and_eval(args.out_dir, smoke_only=(args.mode == "smoke"))
    if args.mode == "smoke":
        return 0

    save(status_path, {"status": "ALL_DONE", "finished_at": _dt.datetime.now(_dt.timezone.utc).isoformat(), "sec": round(time.time() - t0, 2)})
    compute_report(args.out_dir)
    print(f"=== NULL-SPATIAL ALL_DONE in {time.time() - t0:.1f}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
