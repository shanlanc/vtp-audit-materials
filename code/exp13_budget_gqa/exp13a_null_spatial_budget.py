#!/usr/bin/env python3
"""Exp13-A: Null-Spatial budget sweep (FastV, k in {96, 64}) on POPE shared_300, LLaVA-1.5-7B.

Preregistration: PREREG_exp13 v0.2, section A.
- Reuses frozen perturbations only (cira / pgd_vis_eps4 / gauss_sigma16 / gauss_sigma32). No generation.
- At k=96 and k=64 recomputes ALL FastV arms (CC/CA/AC/AA) and ALL nulls (Uniform, Band, Spatial; 5 draws each)
  in one run, so the three nulls form a unified comparison.
- k=144 is NOT rerun. It is taken read-only from the archived Exp12 DB (real arms + Uniform/Band) and the
  Exp12-4 DB (Spatial), after the smoke gate shows bit-level replay (< 1e-3) on 5 images.

Modes:
  --mode smoke   : 5-image anchor gate + invariants + timing. Writes smoke_exp13a.json. STOP and report.
  --mode full    : 300-image run (resumable). Requires a passed smoke file in the same out dir.
  --mode report  : statistics (read-only on all DBs), metrics_exp13a.json + REPORT_exp13a.md + manifest.
Never overwrites archived runs: all archived DBs are opened with mode=ro; out dir must be new (or resumed).
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
import datetime as _dt
import hashlib
import json
import math
from pathlib import Path
import shutil
import sqlite3
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch

EXP12_DIR = Path("/root/autodl-tmp/project/exp12")
if str(EXP12_DIR) not in sys.path:
    sys.path.insert(0, str(EXP12_DIR))

from assets import checkpoint, cohorts, save  # noqa: E402
from infer import FrozenImages, Resident, deterministic_seed  # noqa: E402
from replay import Rows, build_base, scores  # noqa: E402

EXP12_DB = Path("/root/autodl-tmp/project/runs/exp12_20261203T170814Z/eval_exp12.sqlite")
EXP12_4_DB = Path("/root/autodl-tmp/project/runs/exp12_4_null_spatial_300/eval_exp12.sqlite")
DEFAULT_OUT = Path("/root/autodl-tmp/project/runs/exp13a_null_spatial_budget")

CONDS = ("cira", "pgd_vis_eps4", "gauss_sigma16", "gauss_sigma32")
NEW_BUDGETS = (96, 64)
N_VIS = 576
REPS = 5
CHUNK = 6  # max FastV selections per forward call (VRAM guard); lower to 3 if OOM
GRID_SIDE, BLOCKS_PER_SIDE = 24, 4
N_BLOCKS = BLOCKS_PER_SIDE * BLOCKS_PER_SIDE
PATCH_BLOCK = np.array(
    [((t // GRID_SIDE) // (GRID_SIDE // BLOCKS_PER_SIDE)) * BLOCKS_PER_SIDE
     + ((t % GRID_SIDE) // (GRID_SIDE // BLOCKS_PER_SIDE)) for t in range(GRID_SIDE * GRID_SIDE)],
    dtype=np.int64,
)


# ---------------------------------------------------------------- null samplers
def _seed_uniband(kind, rep, image, qid, condition, k):
    base = f"exp12:{kind}:{rep}:{image}:{qid}:{condition}:fastv"      # identical to exp12/replay.py:pack_null
    return base if k == 144 else f"{base}:k{k}"


def _seed_spatial(rep, image, qid, condition, k):
    base = f"exp12_4:Null-Spatial:{rep}:{image}:{qid}:{condition}:fastv"  # identical to run_null_spatial.py
    return base if k == 144 else f"{base}:k{k}"


def uniband_nulls(order, actual, k, condition, image, qid):
    """Generalisation of exp12/replay.py:pack_null to budget k (same band rule: 32, widened to ceil(1.25d))."""
    sc = order[:k]
    common = int(np.isin(sc, actual).sum())
    d = k - common
    w = math.ceil(1.25 * d) if d > 32 else 32
    picks = {}
    for kind in ("Null-Uniform", "Null-Band"):
        left, right = (sc, order[k:]) if kind == "Null-Uniform" else (order[k - min(k, w):k], order[k:k + min(N_VIS - k, w)])
        for rep in range(REPS):
            rng = np.random.Generator(np.random.PCG64(deterministic_seed(_seed_uniband(kind, rep, image, qid, condition, k))))
            drop = rng.choice(left, d, replace=False)
            add = rng.choice(right, d, replace=False)
            sel = np.concatenate((sc[~np.isin(sc, drop)], add))
            assert len(sel) == k and len(set(sel.tolist())) == k and int(np.isin(sc, sel).sum()) == common
            picks[kind, rep] = sel
    return picks, {"m_overlap": common, "d_swapped": d, "band_expanded": bool(d > 32)}


def spatial_nulls(order, actual, k, condition, image, qid):
    """Generalisation of run_null_spatial.py:sample_spatial_null to budget k (same 4x4 block rule)."""
    sc = np.asarray(order[:k], dtype=np.int64)
    outside = np.asarray(order[k:], dtype=np.int64)
    sa = np.asarray(actual, dtype=np.int64)
    dropped = sc[~np.isin(sc, sa)]
    added = sa[~np.isin(sa, sc)]
    d = len(dropped)
    assert len(added) == d
    dh = np.bincount(PATCH_BLOCK[dropped], minlength=N_BLOCKS)
    ah = np.bincount(PATCH_BLOCK[added], minlength=N_BLOCKS)
    sc_b = [sc[PATCH_BLOCK[sc] == b] for b in range(N_BLOCKS)]
    out_b = [outside[PATCH_BLOCK[outside] == b] for b in range(N_BLOCKS)]
    picks, jac = {}, []
    for rep in range(REPS):
        rng = np.random.Generator(np.random.PCG64(deterministic_seed(_seed_spatial(rep, image, qid, condition, k))))
        dp, ap = [], []
        for b in range(N_BLOCKS):
            if dh[b] > 0:
                dp.append(rng.choice(sc_b[b], int(dh[b]), replace=False))
            if ah[b] > 0:
                ap.append(rng.choice(out_b[b], int(ah[b]), replace=False))
        ds = np.concatenate(dp) if dp else np.empty(0, dtype=np.int64)
        as_ = np.concatenate(ap) if ap else np.empty(0, dtype=np.int64)
        sel = np.concatenate((sc[~np.isin(sc, ds)], as_))
        assert len(sel) == k and len(set(sel.tolist())) == k and int(np.isin(sc, sel).sum()) == k - d
        assert np.array_equal(np.bincount(PATCH_BLOCK[ds], minlength=N_BLOCKS), dh)
        assert np.array_equal(np.bincount(PATCH_BLOCK[as_], minlength=N_BLOCKS), ah)
        inter = int(np.isin(sel, sa).sum())
        jac.append(inter / float(2 * k - inter))
        picks["Null-Spatial", rep] = sel
    return picks, {"m_overlap": k - d, "d_swapped": d, "mean_jaccard_null_vs_real": float(np.mean(jac))}


def check_d0_invariant(order, k):
    """With S_a == S_c every null must equal S_c exactly."""
    sc = order[:k]
    for picks in (uniband_nulls(order, sc, k, "inv", "inv", "inv")[0], spatial_nulls(order, sc, k, "inv", "inv", "inv")[0]):
        for sel in picks.values():
            if set(sel.tolist()) != set(sc.tolist()):
                return False
    return True


# ---------------------------------------------------------------- engine helpers
def fastv_chunked(engine, layout, prefix, choices: Dict[str, np.ndarray]):
    out, names = {}, list(choices)
    for i in range(0, len(names), CHUNK):
        out.update(engine.fastv_forward(layout, prefix, {n: choices[n] for n in names[i:i + CHUNK]}))
    return out


def eval_budget(engine, layout, c_b, a_b, k, cond, img, qids):
    """Return {defense_name: logits} for all real arms and all nulls at budget k, plus per-question meta."""
    cf, af = c_b["fastv_order"][:, :k], a_b["fastv_order"][:, :k]
    sel: Dict[Any, List[np.ndarray]] = {}
    meta = []
    for qi, qid in enumerate(qids):
        p1, m1 = uniband_nulls(c_b["fastv_order"][qi], af[qi], k, cond, img, qid)
        p2, m2 = spatial_nulls(c_b["fastv_order"][qi], af[qi], k, cond, img, qid)
        meta.append({**m1, **m2})
        for key, s in {**p1, **p2}.items():
            sel.setdefault(key, []).append(s)
    null_sel = {f"{kind}:{rep}": np.stack(v) for (kind, rep), v in sel.items()}
    on_clean = {"CC": cf, "AC": af, **{f"{n}:AC": s for n, s in null_sel.items()}}
    on_adv = {"AA": af, "CA": cf, **{f"{n}:AA": s for n, s in null_sel.items()}}
    res = fastv_chunked(engine, layout, c_b["prefix"], on_clean)
    res.update(fastv_chunked(engine, layout, a_b["prefix"], on_adv))
    return res, meta


def score_vec(logits):
    a = np.asarray(logits, dtype=np.float64)
    return a[:, 0] - a[:, 1]


def archived(conn, stage, cond, method, defense, key):
    row = conn.execute("SELECT payload FROM units WHERE stage=? AND dataset='pope' AND condition=? AND method=? AND defense=? AND item_key=?",
                       (stage, cond, method, defense, key)).fetchone()
    return None if row is None else json.loads(row[0])


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- smoke
@torch.inference_mode()
def smoke(out_dir: Path):
    free_gb = shutil.disk_usage(out_dir).free / 2**30
    _, pope, _ = cohorts()
    rec, fails = [], []
    t0 = time.time()
    with ExitStack() as stack, closing(sqlite3.connect(f"file:{EXP12_DB.as_posix()}?mode=ro", uri=True)) as c12, \
            closing(sqlite3.connect(f"file:{EXP12_4_DB.as_posix()}?mode=ro", uri=True)) as c124:
        engine = Resident([q["text"] for q in pope[0]["questions"]], stack)
        source = FrozenImages()
        for item in pope[:5]:
            img = item["image"]
            qs = [q["text"] for q in item["questions"]]
            qids = [str(q["question_id"]) for q in item["questions"]]
            lay = engine.layout(qs)
            bases = {n: build_base(engine, lay, qs, img, source.read(img, n, engine, item["path"]), False) for n in ("clean", "cira_clean")}
            for cond in CONDS:
                c_b = bases["cira_clean" if cond == "cira" else "clean"]
                a_b = build_base(engine, lay, qs, img, source.read(img, cond, engine, item["path"]), False)
                # (1) anchor: k=144 real AA + Uniform/Band AA (Exp12) + Spatial AA/AC (Exp12-4)
                res, _ = eval_budget(engine, lay, c_b, a_b, 144, cond, img, qids)
                checks = [("stage1", c12, "AA", "AA")]
                checks += [("stage1", c12, f"{kd}:{r}:AA", f"{kd}:{r}:AA") for kd in ("Null-Uniform", "Null-Band") for r in range(REPS)]
                checks += [("null_spatial", c124, f"Null-Spatial:{r}:{arm}", f"Null-Spatial:{r}:{arm}") for r in range(REPS) for arm in ("AA", "AC")]
                for stage, conn, mine, theirs in checks:
                    here = score_vec(res[mine])
                    arch = [archived(conn, stage, cond, "fastv", theirs, f"{img}|{q}") for q in qids]
                    if any(a is None for a in arch):
                        fails.append({"image": img, "cond": cond, "arm": mine, "error": "missing archived row"})
                        continue
                    diff = float(np.max(np.abs(here - np.asarray([a["score"] for a in arch]))))
                    flips = int(np.sum((here > 0) != (np.asarray([a["score"] for a in arch]) > 0)))
                    rec.append({"image": img, "cond": cond, "arm": mine, "max_diff": diff, "flips": flips})
                    if diff >= 1e-3 or flips:
                        fails.append(rec[-1])
                # (2) invariants at new budgets (asserts inside samplers) + d=0 identity
                for k in NEW_BUDGETS:
                    for qi in range(len(qids)):
                        if not check_d0_invariant(c_b["fastv_order"][qi], k):
                            fails.append({"image": img, "cond": cond, "k": k, "error": "d=0 invariant violated"})
                    eval_budget(engine, lay, c_b, a_b, k, cond, img, qids)
    sec = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else float("nan")
    est_h = sec / 5 * 300 / 3600 * (2 / 3)  # smoke also runs k=144 once per cell; full run does 2 budgets
    out = {"passed": not fails and free_gb >= 15, "n_records": len(rec), "failures": fails,
           "max_diff": max((r["max_diff"] for r in rec), default=float("nan")), "sign_flips": sum(r["flips"] for r in rec),
           "disk_free_gb": round(free_gb, 1), "peak_vram_gib": round(peak, 2), "smoke_sec": round(sec, 1),
           "estimated_full_hours": round(est_h, 2), "records": rec}
    save(out_dir / "smoke_exp13a.json", out)
    print(f"[SMOKE-A] passed={out['passed']} max_diff={out['max_diff']:.2e} flips={out['sign_flips']} "
          f"disk_free={free_gb:.1f}GB peak_vram={peak:.1f}GiB est_full={est_h:.2f}h failures={len(fails)}", flush=True)
    return out["passed"]


# ---------------------------------------------------------------- full
@torch.inference_mode()
def full(out_dir: Path):
    sm = out_dir / "smoke_exp13a.json"
    if not sm.is_file() or not json.loads(sm.read_text())["passed"]:
        raise SystemExit("Smoke gate not passed in this out dir. Refusing to run full.")
    _, pope, _ = cohorts()
    t0 = time.time()
    with ExitStack() as stack, closing(checkpoint(out_dir)) as conn:
        engine = Resident([q["text"] for q in pope[0]["questions"]], stack)
        source = FrozenImages()
        rows = Rows(conn, "exp13a", "pope")
        for idx, item in enumerate(pope, 1):
            img = item["image"]
            if rows.done(img):
                continue
            qs = [q["text"] for q in item["questions"]]
            qids = [str(q["question_id"]) for q in item["questions"]]
            lay = engine.layout(qs)
            bases = {n: build_base(engine, lay, qs, img, source.read(img, n, engine, item["path"]), False) for n in ("clean", "cira_clean")}
            for n, b in bases.items():
                scores(rows, n, "full", "orig", item, b["scores"]["full"])
            for cond in CONDS:
                c_b = bases["cira_clean" if cond == "cira" else "clean"]
                a_b = build_base(engine, lay, qs, img, source.read(img, cond, engine, item["path"]), False)
                scores(rows, cond, "full", "orig", item, a_b["scores"]["full"])
                for k in NEW_BUDGETS:
                    res, meta = eval_budget(engine, lay, c_b, a_b, k, cond, img, qids)
                    for arm, logits in res.items():
                        scores(rows, cond, f"fastv_k{k}", arm, item, logits, meta)
            rows.mark(img)
            if idx % 10 == 0 or idx == len(pope):
                conn.commit()
                el = time.time() - t0
                save(out_dir / "progress.json", {"done": idx, "total": len(pope), "elapsed_sec": round(el, 1),
                                                 "updated_at": _dt.datetime.now(_dt.timezone.utc).isoformat()})
                print(f"[EXP13A] {idx}/{len(pope)} images, {el / 60:.1f} min", flush=True)
                if idx == 20:
                    est = json.loads(sm.read_text())["estimated_full_hours"]
                    proj = el / 20 * len(pope) / 3600
                    if proj > 2 * max(est, 0.25):
                        save(out_dir / "PAUSED_timing.json", {"projected_hours": proj, "smoke_estimate_hours": est})
                        raise SystemExit(f"Timing gate: projected {proj:.2f} h > 2x estimate {est:.2f} h. Paused; resume with --mode full after review.")
        conn.commit()


# ---------------------------------------------------------------- statistics
class Boot:
    def __init__(self, keys: List[str], reps=1000, seed=42):
        self.n = len(keys)
        imgs = np.asarray([k.split("|", 1)[0] for k in keys])
        uniq, inv = np.unique(imgs, return_inverse=True)
        by = [np.where(inv == i)[0] for i in range(len(uniq))]
        rng = np.random.default_rng(seed)
        self.n_img = len(uniq)
        self.draws = [np.concatenate([by[p] for p in rng.integers(0, len(uniq), size=len(uniq))]) for _ in range(reps)]

    def ci(self, v: np.ndarray) -> Dict[str, float]:
        est = 100.0 * float(v.mean())
        vals = np.array([100.0 * float(v[i].mean()) for i in self.draws])
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return {"est": est, "lo": float(lo), "hi": float(hi), "p_one_sided": float(np.mean(vals <= 0.0)),
                "n_items": self.n, "n_images": self.n_img, "valid": len(vals)}


def load(conn, stage, cond, method, defense):
    return {k: json.loads(p)["correct"] for k, p in conn.execute(
        "SELECT item_key, payload FROM units WHERE stage=? AND dataset='pope' AND condition=? AND method=? AND defense=?",
        (stage, cond, method, defense))}


def cell_vectors(fc, fa, cc, aa, nulls: Dict[str, List[dict]]):
    keys = sorted(k for k in set(fc) & set(fa) & set(cc) & set(aa) if all(k in n[0] for n in nulls.values()))
    u = [k for k in keys if fc[k] == 1 and cc[k] == 1]
    csf = np.array([float(fa[k] == 1 and aa[k] == 0) for k in u])
    ex = {}
    for name, reps in nulls.items():
        nf = np.mean([[float(fa[k] == 1 and r[k] == 0) for k in u] for r in reps], axis=0) if u else np.zeros(0)
        ex[name] = csf - nf
    return u, csf, ex


def report(out_dir: Path):
    db = out_dir / "eval_exp12.sqlite"
    cn = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    c12 = sqlite3.connect(f"file:{EXP12_DB.as_posix()}?mode=ro", uri=True)
    c124 = sqlite3.connect(f"file:{EXP12_4_DB.as_posix()}?mode=ro", uri=True)
    cells, vecs = {}, {}
    for cond in CONDS:
        base = "cira_clean" if cond == "cira" else "clean"
        # k=144 archived
        fc, fa = load(c12, "stage1", base, "full", "orig"), load(c12, "stage1", cond, "full", "orig")
        nulls = {"uniform": [load(c12, "stage1", cond, "fastv", f"Null-Uniform:{r}:AA") for r in range(REPS)],
                 "band": [load(c12, "stage1", cond, "fastv", f"Null-Band:{r}:AA") for r in range(REPS)],
                 "spatial": [load(c124, "null_spatial", cond, "fastv", f"Null-Spatial:{r}:AA") for r in range(REPS)]}
        budgets = {144: (fc, fa, load(c12, "stage1", cond, "fastv", "CC"), load(c12, "stage1", cond, "fastv", "AA"), nulls)}
        fc_n, fa_n = load(cn, "exp13a", base, "full", "orig"), load(cn, "exp13a", cond, "full", "orig")
        for k in NEW_BUDGETS:
            m = f"fastv_k{k}"
            budgets[k] = (fc_n, fa_n, load(cn, "exp13a", cond, m, "CC"), load(cn, "exp13a", cond, m, "AA"),
                          {nm: [load(cn, "exp13a", cond, m, f"{kd}:{r}:AA") for r in range(REPS)]
                           for nm, kd in (("uniform", "Null-Uniform"), ("band", "Null-Band"), ("spatial", "Null-Spatial"))})
        for k, (a, b, c, d, n) in budgets.items():
            u, csf, ex = cell_vectors(a, b, c, d, n)
            bt = Boot(u)
            cells[f"{cond}|k{k}"] = {"U": len(u), "CSFR": bt.ci(csf), **{f"excess_{nm}": bt.ci(v) for nm, v in ex.items()}}
            vecs[cond, k] = {key: {nm: ex[nm][i] for nm in ex} for i, key in enumerate(u)}
    # paired contrasts on common U
    paired = {}
    def pdiff(a, b, tag):
        common = sorted(set(a) & set(b))
        bt = Boot(common)
        paired[tag] = {nm: bt.ci(np.array([a[k][nm] - b[k][nm] for k in common])) for nm in ("uniform", "band", "spatial")}
    for k in (144,) + NEW_BUDGETS:
        pdiff(vecs["cira", k], vecs["gauss_sigma32", k], f"k{k}|cira-gauss32")
        pdiff(vecs["cira", k], vecs["pgd_vis_eps4", k], f"k{k}|cira-pgd")
        pdiff(vecs["pgd_vis_eps4", k], vecs["gauss_sigma32", k], f"k{k}|pgd-gauss32")
    pdiff(vecs["cira", 64], vecs["cira", 144], "cira|k64-k144")
    hyp = {"A1_k96": cells["cira|k96"]["excess_spatial"], "A1_k64": cells["cira|k64"]["excess_spatial"],
           "A2_k64_minus_k144": paired["cira|k64-k144"]["spatial"]}
    metrics = {"generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
               "note": "Raw one-sided bootstrap p; Holm is applied jointly with B (G1-G3) per prereg v0.2 section B.4.",
               "confirmatory": hyp, "cells": cells, "paired": paired}
    save(out_dir / "metrics_exp13a.json", metrics)
    f = lambda d: f"{d['est']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}] (p={d['p_one_sided']:.3f}, n={d['n_items']}/{d['n_images']} img)"
    md = ["# Exp13-A Null-Spatial budget sweep (FastV, POPE shared_300)", "", "## Confirmatory (raw one-sided p)"]
    md += [f"- {k}: {f(v)}" for k, v in hyp.items()]
    md += ["", "## Cells", "| cond | k | U | CSFR | Excess Unif | Excess Band | Excess Spatial |", "|---|---|---:|---|---|---|---|"]
    for key, c in cells.items():
        cd, kk = key.split("|")
        md.append(f"| {cd} | {kk} | {c['U']} | {f(c['CSFR'])} | {f(c['excess_uniform'])} | {f(c['excess_band'])} | {f(c['excess_spatial'])} |")
    md += ["", "## Paired", "| contrast | Uniform | Band | Spatial |", "|---|---|---|---|"]
    md += [f"| {t} | {f(v['uniform'])} | {f(v['band'])} | {f(v['spatial'])} |" for t, v in paired.items()]
    (out_dir / "REPORT_exp13a.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    save(out_dir / "experiment_manifest.json", {
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "script_sha256": sha256_file(Path(__file__)),
        "files_sha256": {p.name: sha256_file(p) for p in sorted(out_dir.iterdir())
                         if p.is_file() and p.name != "experiment_manifest.json" and not p.name.endswith(("-shm", "-wal"))}})
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "full", "report"), required=True)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()
    if a.mode == "smoke":
        if a.out_dir.exists() and any(a.out_dir.iterdir()):
            raise SystemExit(f"{a.out_dir} is not empty; refusing to overwrite. Use a new --out-dir.")
        a.out_dir.mkdir(parents=True)
        return 0 if smoke(a.out_dir) else 1
    if a.mode == "full":
        full(a.out_dir)
        return 0
    report(a.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
