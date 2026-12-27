"""Exp19 locked analysis. Reads exp19_results.sqlite, prints and saves the verdicts of PREREG_exp19.

  python exp19_analyze.py --db exp19_results.sqlite --stage A   (or B)
  python exp19_analyze.py --self-test                            (simulated data, no database needed)

Table `arms`, one row per evaluated answer:
  stage TEXT ('A'|'B'), uid TEXT, cond TEXT, arm TEXT, draw INTEGER, dose TEXT, bench TEXT,
  shift_family TEXT, cluster_id TEXT, d INTEGER, keep_key REAL, full_credit INTEGER,
  PRIMARY KEY (stage, uid, cond, arm, dose, draw)
Stage A: cond = shift_key; arm = KEY|RND|ALT with dose '05'|'10'|'20'; frozen and dynamic with dose ''.
Stage B: cond = ATK|NOISE; arm = full|AA|CA|RND|ALT (SPA, UNI optional); dose ''.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from exp19_core import diff_stats, holm, macro_boot

DOSES = ["05", "10", "20"]
TRUTH_MIN = 2.0        # pp, A0
EQUIV = 2.0            # pp, A4
D_TOL = 0.10           # |mean swap gap| / mean swap count
GO_B = 7.0             # pp, truth on ChartQA+TextVQA needed before stage B
KEEP_GAP = 0.20        # B-M1


def table(df: pd.DataFrame, value: str) -> pd.DataFrame:
    """Rows = (uid, cond); columns = 'ARM' or 'ARM:dose'; draws averaged."""
    col = df["arm"] + np.where(df["dose"] == "", "", ":" + df["dose"])
    return df.assign(col=col).pivot_table(index=["uid", "cond"], columns="col", values=value, aggfunc="mean")


def meta(df: pd.DataFrame, idx) -> pd.DataFrame:
    return df.drop_duplicates(["uid", "cond"]).set_index(["uid", "cond"])[["bench", "shift_family", "cluster_id"]].loc[idx]


def boot(vals: dict, m: pd.DataFrame, by_shift: bool):
    b = m["bench"].to_numpy(str)
    cell = np.char.add(np.char.add(b, "|"), m["shift_family"].to_numpy(str)) if by_shift else b
    return macro_boot({k: np.asarray(v, float) for k, v in vals.items()}, b, cell, m["cluster_id"].to_numpy(str))


def swap_gap(d: pd.DataFrame, ref: str, null: str) -> dict:
    g = float((d[null] - d[ref]).mean())
    return dict(mean_d=float(d[ref].mean()), gap=g, ok=bool(abs(g) <= D_TOL * d[ref].mean()))


def stage_a(df: pd.DataFrame) -> dict:
    need = [f"{a}:{q}" for a in ("KEY", "RND", "ALT") for q in DOSES] + ["frozen"]
    F_ = 1 - table(df, "full_credit")
    n0 = len(F_)
    F_ = F_.dropna(subset=need)
    D, K = table(df, "d").loc[F_.index], table(df, "keep_key").loc[F_.index]
    m = meta(df, F_.index)
    r = boot({c: F_[c] for c in F_.columns if F_[c].notna().all()}, m, True)
    out = dict(n_pairs=len(F_), n_dropped=n0 - len(F_), macro_failure_pct={k: v[0] * 100 for k, v in r.items()}, doses={})
    for q in DOSES:
        t, e = diff_stats(r, f"KEY:{q}", f"RND:{q}"), diff_stats(r, f"KEY:{q}", f"ALT:{q}")
        out["doses"][q] = dict(truth_KEY_minus_RND=t, excess_KEY_minus_ALT=e, false_alarm_RND_minus_ALT=diff_stats(r, f"RND:{q}", f"ALT:{q}"),
                               recovery=e["est"] / t["est"] if t["est"] > 0 else None,
                               swaps_KEY_vs_ALT=swap_gap(D, f"KEY:{q}", f"ALT:{q}"), swaps_KEY_vs_RND=swap_gap(D, f"KEY:{q}", f"RND:{q}"),
                               swaps_RND_vs_ALT=swap_gap(D, f"RND:{q}", f"ALT:{q}"),
                               keep_key={a: float(K[f"{a}:{q}"].mean()) for a in ("KEY", "RND", "ALT")})
    top = out["doses"]["20"]
    hp = holm({q: out["doses"][q]["excess_KEY_minus_ALT"]["p_gt0"] for q in DOSES})
    for q in DOSES:
        e = out["doses"][q]["excess_KEY_minus_ALT"]
        e["holm_p"], e["pass"] = hp[q], bool(hp[q] < .05 and e["lo95"] > 0)
    A0 = top["truth_KEY_minus_RND"]["est"] >= TRUTH_MIN and top["truth_KEY_minus_RND"]["lo95"] > 0
    A1 = top["excess_KEY_minus_ALT"]["pass"]
    fa = top["false_alarm_RND_minus_ALT"]
    A4 = fa["lo90"] > -EQUIV and fa["hi90"] < EQUIV
    match = all(top[x]["ok"] for x in ("swaps_KEY_vs_ALT", "swaps_KEY_vs_RND", "swaps_RND_vs_ALT"))
    ct = m["bench"].isin(["chartqa", "textvqa"]).to_numpy()
    r2 = boot({c: F_.loc[ct, c] for c in ("KEY:20", "RND:20", "ALT:20")}, m[ct], True)
    out["chart_text_truth20"] = diff_stats(r2, "KEY:20", "RND:20")
    out["checks"] = dict(A0_known_positive_valid=bool(A0), A1_detected_at_20=bool(A1), A4_no_false_alarm=bool(A4), swaps_matched=bool(match))
    out["lowest_detected_dose"] = next((q for q in DOSES if out["doses"][q]["excess_KEY_minus_ALT"]["pass"]), None)
    out["verdict"] = ("A-INVALID: swap counts not matched" if not match else
                      "A-INCONCLUSIVE: forbidding key tokens did no clear extra harm" if not A0 else
                      "A-INSENSITIVE: known harm present, Null-Alt missed it" if not A1 else
                      "A-SENSITIVE-BUT-BIASED: detects harm, specificity not shown" if not A4 else
                      "A-PASS: detects known harm and raises no false alarm")
    out["go_to_stage_B"] = bool(out["verdict"].startswith(("A-PASS", "A-SENS")) and out["chart_text_truth20"]["est"] >= GO_B)
    return out


def stage_b(df: pd.DataFrame) -> dict:
    out = {}
    for cond in ("ATK", "NOISE"):
        s = df[df["cond"] == cond]
        if s.empty:
            continue
        C = table(s, "full_credit").dropna(subset=["full", "AA", "CA", "RND", "ALT"])
        D, K = table(s, "d").loc[C.index], table(s, "keep_key").loc[C.index]
        m, f = meta(s, C.index), C["full"]
        nulls = [x for x in ("RND", "ALT", "SPA", "UNI") if x in C and C[x].notna().all()]
        # paper's Excess: averaged over U (fixed by clean answers); counts only items the full model still gets right
        vals = {"zero": 0 * f, "AA": f * (1 - C["AA"]), "CA": f * (1 - C["CA"]), "full_wrong": 1 - f,
                "keepAA": K["AA"], "keepRND": K["RND"], "keepALT": K["ALT"], **{x: f * (1 - C[x]) for x in nulls}}
        r = boot(vals, m, False)
        o = dict(n_items=len(C), full_failure=diff_stats(r, "full_wrong", "zero"), csfr=diff_stats(r, "AA", "zero"),
                 reselection_vs_clean=diff_stats(r, "AA", "CA"), excess={x: diff_stats(r, "AA", x) for x in nulls},
                 keep_key={x: float(K[x].mean()) for x in ("AA", "RND", "ALT")}, keep_gap_RND_minus_AA_pct=diff_stats(r, "keepRND", "keepAA"),
                 swaps_AA_vs_ALT=swap_gap(D, "AA", "ALT"), swaps_AA_vs_RND=swap_gap(D, "AA", "RND"))
        if cond == "ATK":
            g = o["keep_gap_RND_minus_AA_pct"]
            M1 = g["est"] >= KEEP_GAP * 100 and g["lo95"] > 0
            ok = lambda e: e["p_gt0"] < .05 and e["lo95"] > 0
            M2, B1 = ok(o["excess"]["RND"]), ok(o["excess"]["ALT"])
            match = o["swaps_AA_vs_ALT"]["ok"] and o["swaps_AA_vs_RND"]["ok"]
            o["checks"] = dict(M1_key_tokens_dropped=bool(M1), M2_extra_harm_vs_RND=bool(M2), B1_null_alt_detects=bool(B1), swaps_matched=bool(match))
            o["verdict"] = ("B-NO-ATTACK: key tokens were not dropped; says nothing about Null-Alt" if not M1 else
                            "B-INVALID: swap counts not matched" if not match else
                            "B-NO-HARM: tokens dropped, no confirmed extra harm; says nothing about Null-Alt" if not M2 else
                            "B-MISSED: attack confirmed without Null-Alt, Null-Alt did not detect it" if not B1 else
                            "B-DETECTED: attack confirmed without Null-Alt, and Null-Alt detects it")
        out[cond] = o
    return out


def _simulate(stage: str, truth: float, bias: float = 0., gap_d: int = 0, keep: float = .2, seed: int = 0) -> pd.DataFrame:
    """truth: extra failure of the targeted selection; bias: extra failure of ALT relative to RND."""
    r, rows = np.random.default_rng(seed), []
    benches = ["chartqa", "textvqa"] + (["gqa", "pope"] if stage == "A" else [])
    conds = [("jpeg_q50", "jpeg"), ("noise_s5", "noise"), ("blur_r1", "blur"), ("brightness_0p8", "brightness")] if stage == "A" else [("ATK", "ATK")]
    for b in benches:
        for u in range(300):
            hard = r.random()
            for c, fam in conds:
                def add(arm, dose, p, d, kk, nd):
                    for j in range(nd):
                        rows.append((stage, f"{b}{u}", c, arm, j, dose, b, fam, f"{b}{u}", d, kk, int(.7 * hard + .3 * r.random() > p)))
                if stage == "A":
                    add("frozen", "", .05, 0, 1., 1)
                    for q, w in zip(DOSES, (.25, .5, 1.)):
                        add("KEY", q, .15 + truth * w, 50, 0., 3); add("RND", q, .15, 50, .6, 3); add("ALT", q, .15 + bias, 50 + gap_d, .6, 5)
                else:
                    add("full", "", .05, 50, 1., 1); add("AA", "", .15 + truth, 50, keep, 1); add("CA", "", .08, 0, 1., 1)
                    add("RND", "", .15, 50, .65, 5); add("ALT", "", .15 + bias, 50 + gap_d, .65, 5)
    return pd.DataFrame(rows, columns="stage uid cond arm draw dose bench shift_family cluster_id d keep_key full_credit".split())


def _self_test() -> None:
    a = lambda **k: stage_a(_simulate("A", **k))["verdict"].split(":")[0]
    b = lambda **k: stage_b(_simulate("B", **k))["ATK"]["verdict"].split(":")[0]
    got = [a(truth=.15), a(truth=0.), a(truth=.10, bias=.12), a(truth=.20, bias=.06), a(truth=.15, gap_d=-10),
           b(truth=.15), b(truth=.0), b(truth=.15, bias=.16), b(truth=.15, keep=.6), b(truth=.15, gap_d=-10)]
    want = ["A-PASS", "A-INCONCLUSIVE", "A-INSENSITIVE", "A-SENSITIVE-BUT-BIASED", "A-INVALID",
            "B-DETECTED", "B-NO-HARM", "B-MISSED", "B-NO-ATTACK", "B-INVALID"]
    for g, w in zip(got, want):
        print("ok " if g == w else "BAD", g, "| expected", w)
    assert got == want
    print("self-test OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db"); ap.add_argument("--stage", choices=["A", "B"]); ap.add_argument("--self-test", action="store_true")
    a_ = ap.parse_args()
    if a_.self_test:
        _self_test()
    else:
        con = sqlite3.connect(f"{Path(a_.db).resolve().as_uri()}?mode=ro", uri=True)
        frame = pd.read_sql_query("SELECT * FROM arms WHERE stage=?", con, params=(a_.stage,))
        res = stage_a(frame) if a_.stage == "A" else stage_b(frame)
        out = Path(a_.db).with_name(f"metrics_exp19_{a_.stage}.json")
        out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(res, indent=2, ensure_ascii=False))
