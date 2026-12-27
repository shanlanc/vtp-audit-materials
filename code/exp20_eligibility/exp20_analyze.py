"""Exp20 statistics. Same estimand, cells and bootstrap as E1; only the set of pairs changes."""
import argparse, json, sqlite3
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=Path, default=Path("/root/autodl-tmp/p1_extra/runs"))
ap.add_argument("--public", type=Path, default=Path("/root/autodl-tmp/p1_extra/vtc_public"))
ap.add_argument("--e1-only", action="store_true", help="only check that E1 is reproduced")
a = ap.parse_args()
B, MARGIN = 2000, 2.0
NULLS = ["Null-Spatial", "Null-Uniform", "Null-Alt"]
ARMS = ["dynamic", "frozen"] + NULLS
# E1 point estimates (pp): dynamic - frozen, then each null - frozen
E1_REF = {"internvl3_5_8b": [9.6204, 13.1093, 14.6338, 10.0566],
          "llava_onevision_2_8b": [3.6519, 10.3695, 11.8392, 3.6317],
          "qwen3_5_9b": [2.9768, 9.4122, 10.3133, 3.4635]}


def read(db):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    x = pd.read_sql("SELECT uid, shift_key, arm, bench, shift_family, cluster_id, full_credit FROM arm_results", con)
    x["arm"] = x.arm.str.split(":").str[0]
    key = ["uid", "shift_key", "bench", "shift_family", "cluster_id"]
    return (1 - x.groupby(key + ["arm"]).full_credit.mean().unstack())[ARMS].reset_index()


def flags(slug):
    c = ["method", "support_mode", "uid", "shift_key", "full_credit"]
    p = pd.read_parquet(a.public / slug / "results.parquet", columns=c)
    f = p[p.method == "full"]
    fc = f[f.shift_key == "clean"].set_index("uid").full_credit.astype(bool)
    fs = f[f.shift_key != "clean"].set_index(["uid", "shift_key"]).full_credit.astype(bool)
    d = p[(p.method == "divprune") & (p.support_mode == "clean")].set_index("uid").full_credit.astype(bool)
    return fc, fs, d


def boot(x, masks):
    """Macro failure rate (pp) per population and arm: point, and B draws shared by all populations."""
    rng = np.random.default_rng(42)
    pt = {m: [] for m in masks}
    bs = {m: [] for m in masks}
    for b in sorted(x.bench.unique()):
        s = x[x.bench == b]
        cl = sorted(s.cluster_id.unique())
        code = s.cluster_id.map({c: i for i, c in enumerate(cl)}).to_numpy()
        idx = rng.integers(0, len(cl), size=(B, len(cl)))
        W = np.stack([np.bincount(i, minlength=len(cl)) for i in idx]).astype(float)
        for fam in sorted(s.shift_family.unique()):
            for m, mask in masks.items():
                k = (s.shift_family == fam).to_numpy() & mask.loc[s.index].to_numpy()
                n = np.bincount(code[k], minlength=len(cl)).astype(float)
                v = s.loc[k, ARMS].to_numpy(float)
                num = np.stack([np.bincount(code[k], weights=v[:, j], minlength=len(cl)) for j in range(len(ARMS))], 1)
                pt[m].append(v.mean(0))
                bs[m].append((W @ num) / (W @ n)[:, None])
    return ({m: pd.Series(np.mean(pt[m], 0) * 100, ARMS) for m in masks},
            {m: pd.DataFrame(np.mean(bs[m], 0) * 100, columns=ARMS) for m in masks})


def pack(p, d):
    q = np.percentile(d, [2.5, 97.5, 5, 95])
    return {"est": float(p), "ci95": q[:2].tolist(), "ci90": q[2:].tolist(),
            "p_gt0": float((np.sum(d <= 1e-12) + 1) / (len(d) + 1)),
            "equiv_2pp": bool(q[2] > -MARGIN and q[3] < MARGIN)}


PAIRS = [("dynamic", "frozen")] + [(n, "frozen") for n in NULLS] + [("dynamic", n) for n in NULLS]
out = {}
for slug in E1_REF:
    new_db = a.runs / "exp20" / "main" / f"e1_{slug}" / "e1_results.sqlite"
    x = read(a.runs / f"e1_{slug}" / "e1_results.sqlite")
    pt, _ = boot(x, {"E1": pd.Series(True, x.index)})
    got = [pt["E1"][i] - pt["E1"]["frozen"] for i in ["dynamic"] + NULLS]
    assert np.allclose(got, E1_REF[slug], atol=1e-3), (slug, got)
    print(f"[check] {slug}: E1 point estimates reproduced", flush=True)
    if a.e1_only:
        continue
    if not (a.runs / "exp20" / f"main_{slug}.json").exists():
        out[slug] = {"status": "NOT RUN"}
        continue
    x = pd.concat([x, read(new_db)], ignore_index=True)
    fc, fs, cc = flags(slug)
    assert not x.duplicated(["uid", "shift_key"]).any() and len(x) == 8 * int(fc.sum()) and x.uid.map(fc).all()
    fs = pd.Series(fs.reindex(pd.MultiIndex.from_frame(x[["uid", "shift_key"]])).to_numpy(bool), x.index)
    cc = x.uid.map(cc).astype(bool)
    masks = {"E1": fs & cc, "RELAXED": fs, "CLEAN_ONLY": pd.Series(True, x.index), "ADDED": fs & ~cc}
    r = {"status": "DONE", "n": {m: int(k.sum()) for m, k in masks.items()}, "failure_rate": {}, "contrast": {}}
    for m, k in masks.items():
        pt, bs = boot(x[k].reset_index(drop=True), {m: pd.Series(True, range(int(k.sum())))})
        r["failure_rate"][m] = pt[m].to_dict()
        r["contrast"][m] = {f"{i} - {j}": pack(pt[m][i] - pt[m][j], bs[m][i] - bs[m][j]) for i, j in PAIRS}
    pt, bs = boot(x, {m: masks[m] for m in ("E1", "RELAXED")})
    r["advantage_E1_minus_RELAXED"] = {f"{i} - {j}": pack(
        pt["E1"][i] - pt["E1"][j] - pt["RELAXED"][i] + pt["RELAXED"][j],
        bs["E1"][i] - bs["E1"][j] - bs["RELAXED"][i] + bs["RELAXED"][j]) for i, j in PAIRS}
    out[slug] = r
if a.e1_only:
    print("E1 check OK")
    raise SystemExit(0)

ran = [s for s in out if out[s]["status"] == "DONE"]
c = {s: out[s]["contrast"]["RELAXED"] for s in ran}
holm, run_p = {}, 0.0  # family size stays 3 even if a model did not run
for i, s in enumerate(sorted(ran, key=lambda s: c[s]["Null-Spatial - frozen"]["p_gt0"])):
    run_p = max(run_p, min(1.0, (3 - i) * c[s]["Null-Spatial - frozen"]["p_gt0"]))
    holm[s] = run_p
verdict = {s: {"P1_random_swaps_harm": bool(holm[s] < 0.05 and c[s]["Null-Spatial - frozen"]["ci95"][0] > 0),
               "P1_p_holm": holm[s],
               "S1_alt_equals_clean": c[s]["Null-Alt - frozen"]["equiv_2pp"],
               "S2_reselection_equals_alt": c[s]["dynamic - Null-Alt"]["equiv_2pp"]} for s in ran}
res = {"verdict": verdict, "models": out}
(a.runs / "exp20" / "metrics_exp20.json").write_text(json.dumps(res, indent=2))
f = lambda e: f"{e['est']:+.2f} [{e['ci95'][0]:+.2f}, {e['ci95'][1]:+.2f}]"
L = ["| model | population | n | " + " | ".join(f"{i} - {j}" for i, j in PAIRS) + " |", "|---" * (3 + len(PAIRS)) + "|"]
for s in ran:
    for m in out[s]["n"]:
        L.append(f"| {s} | {m} | {out[s]['n'][m]} | " + " | ".join(f(out[s]["contrast"][m][f"{i} - {j}"]) for i, j in PAIRS) + " |")
    L.append(f"| {s} | E1 minus RELAXED | | " + " | ".join(f(out[s]["advantage_E1_minus_RELAXED"][f"{i} - {j}"]) for i, j in PAIRS) + " |")
(a.runs / "exp20" / "tables_exp20.md").write_text("\n".join(L) + "\n")
print("\n".join(L)); print(json.dumps(verdict, indent=2))
