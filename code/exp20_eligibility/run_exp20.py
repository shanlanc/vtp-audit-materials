"""Exp20: run E1's 17 arms, unchanged, on the pairs that E1's third eligibility condition left out."""
import argparse, json, shutil, sqlite3, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--e1-dir", required=True, help="folder that holds run_e1_model.py")
ap.add_argument("--model", required=True, choices=["internvl35", "ov2", "qwen35"])
ap.add_argument("--stage", required=True, choices=["count", "replay", "main"])
a = ap.parse_args()
sys.path.insert(0, a.e1_dir)
import run_e1_model as e1

BASE = Path("/root/autodl-tmp/p1_extra/runs")
slug = e1.MODEL_CONFIGS[a.model]["model_slug"]
E1_DB = BASE / f"e1_{slug}" / "e1_results.sqlite"
OUT = BASE / "exp20"
N_E1 = {"internvl35": 8226, "ov2": 10465, "qwen35": 10942}[a.model]
N_ADD = {"internvl35": 3406, "ov2": 2031, "qwen35": 1994}[a.model]
ORIG_LOAD = e1.load_eligible_items


def full_clean_right(slug):
    """All DivPrune pairs whose full model is right on the clean image. Same columns as E1's loader."""
    df = pd.read_parquet(e1.VTC_PUBLIC / slug / "results.parquet")
    full = df[df.method == "full"]
    fc = full[full.shift_key == "clean"].set_index("uid").full_credit.astype(bool)
    fs = full[full.shift_key != "clean"].set_index(["uid", "shift_key"]).full_credit.astype(bool)
    dp = df[df.method == "divprune"]
    cc = dp[(dp.shift_key == "clean") & (dp.support_mode == "clean")].set_index("uid").full_credit.astype(bool)
    d = dp[(dp.shift_key != "clean") & (dp.support_mode == "dynamic")].copy()
    z = dp[(dp.shift_key != "clean") & (dp.support_mode == "frozen")].set_index(["uid", "shift_key"])
    ix = pd.MultiIndex.from_arrays([d.uid, d.shift_key])
    z = z.reindex(ix)
    d["full_clean_ok"], d["comp_clean_ok"] = d.uid.map(fc).values, d.uid.map(cc).values
    d["full_shift_ok"] = fs.reindex(ix).values
    d["ref_dyn_pred"], d["ref_dyn_score"], d["ref_dyn_fc"] = d.prediction, d.score.astype(float), d.full_credit.astype(int)
    d["ref_frz_pred"], d["ref_frz_score"] = z.prediction.values, z.score.astype(float).values
    d["ref_frz_fc"] = z.full_credit.astype(int).values
    d["in_e1"] = d.full_clean_ok & d.comp_clean_ok & d.full_shift_ok
    return d[d.full_clean_ok].sort_values(["bench", "uid", "shift_key"]).reset_index(drop=True)


pop = full_clean_right(slug)
old, add = pop[pop.in_e1], pop[~pop.in_e1].reset_index(drop=True)
ref = ORIG_LOAD(slug)
assert set(zip(old.uid, old.shift_key)) == set(zip(ref.uid, ref.shift_key)), "E1 set not reproduced"
assert len(old) == N_E1 and len(add) == N_ADD, (len(old), len(add))
con = sqlite3.connect(f"file:{E1_DB}?mode=ro", uri=True)
done = set(con.execute("SELECT uid, shift_key FROM pair_done"))
assert done == set(zip(old.uid, old.shift_key)), "E1 database does not match the public records"
print(f"[exp20] {a.model}: E1 {len(old)} + added {len(add)} = {len(pop)} pairs", flush=True)
if a.stage == "count":
    sys.exit(0)

if a.stage == "replay":  # 2 E1 pairs from each of the 32 task x shift cells
    rng = np.random.default_rng(e1.prereg_seed("Exp20", "replay", a.model))
    pick = [i for _, g in ref.groupby(["bench", "shift_key"]) for i in rng.choice(g.index, 2, replace=False)]
    todo = ref.loc[sorted(pick)].reset_index(drop=True)
else:
    rep = json.loads((OUT / f"replay_{slug}.json").read_text())
    assert rep["pass"], "replay gate not passed"
    todo = add


class Done(Exception):
    pass


def stop(*_):
    raise Done  # E1's own summary is meaningless on the added pairs; exp20_analyze.py does the statistics


e1.load_eligible_items = lambda s: todo
e1.compute_e1_stats = stop
e1.RUNS_DIR = OUT / a.stage
run_dir = e1.RUNS_DIR / f"e1_{slug}"
run_dir.mkdir(parents=True, exist_ok=True)
assert shutil.disk_usage(OUT).free > 3e9, "less than 3 GB free"
# Batch size as in E1: InternVL 1, the other two 8 (E1 Gate 0)
(run_dir / "gate0_report.json").write_text(json.dumps(
    {"gate0_pass": True, "recommended_use_batch": a.model != "internvl35", "source": "E1 Gate 0"}))
t0 = time.time()
try:
    e1.run_model(a.model, "full", 8)
except Done:
    pass
sec = time.time() - t0

new = sqlite3.connect(run_dir / "e1_results.sqlite")
got = pd.read_sql("SELECT uid, shift_key, arm, d_arm, full_credit FROM arm_results", new)
assert len(got) == 17 * len(todo), "incomplete run"
if a.stage == "replay":
    was = pd.read_sql("SELECT uid, shift_key, arm, d_arm, full_credit FROM arm_results", con)
    m = got.merge(was, on=["uid", "shift_key", "arm"], suffixes=("", "_e1"))
    assert len(m) == len(got)
    alt = m.arm.str.startswith("Null-Alt")
    r = {"n_pairs": len(todo), "sec_per_pair": sec / len(todo),
         "correctness_match": float((m.full_credit == m.full_credit_e1).mean()),
         "alt_swap_count_match": float((m.d_arm == m.d_arm_e1)[alt].mean())}
    r["pass"] = bool(r["correctness_match"] >= 0.98 and r["alt_swap_count_match"] >= 0.95)
    (OUT / f"replay_{slug}.json").write_text(json.dumps(r, indent=2))
else:
    p = got[got.arm.isin(["dynamic", "frozen"])].pivot(index=["uid", "shift_key"], columns="arm", values="full_credit")
    q = todo.set_index(["uid", "shift_key"]).loc[p.index]
    r = {"status": "MAIN_DONE", "n_pairs": len(todo), "hours": sec / 3600,
         "public_match_dynamic": float((p.dynamic == q.ref_dyn_fc).mean()),
         "public_match_frozen": float((p.frozen == q.ref_frz_fc).mean())}
    (OUT / f"main_{slug}.json").write_text(json.dumps(r, indent=2))
print(json.dumps(r, indent=2), flush=True)
sys.exit(0 if r.get("pass", True) else 3)
