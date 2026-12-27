"""Compute Exp21 spatial interaction (Excess - ExcessAC) CIs from Round 10 SQLite files.

Uses the exact Cells class, image-clustered bootstrap (B=2000, seed=42), and pack()
from exp21_analyze.py. Output: results/exp21_cira_paper_and_port/interactions_exp21.json.
"""
import argparse, json
from pathlib import Path
from exp21_analyze import B, SEED, Cells, pack


def compute(llava_db: Path, internvl_db: Path, out_json: Path) -> None:
    out = {"B": B, "seed": SEED, "definition": "Interaction = Excess_Spatial - ExcessAC_Spatial", "models": {}}
    for model, db_path in (("llava", llava_db), ("internvl", internvl_db)):
        x = Cells(db_path)
        attacks = [c for c in x.d if not c.startswith("sigma32")]
        m_res = {"U": int(x.u.sum()), "images": int(x.n), "conditions": {}}
        for c in attacks:
            ex = x.excess(c, "Null-Spatial")
            ex_ac = x.null(c, "Null-Spatial", "AC") - x.v[c, "AC"]
            m_res["conditions"][c] = {
                "excess_spatial": pack(*x.mean(ex)),
                "excessAC_spatial": pack(*x.mean(ex_ac)),
                "interaction_spatial": pack(*x.mean(ex - ex_ac)),
            }
        out["models"][model] = m_res
    out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--llava-db", type=Path, required=True)
    ap.add_argument("--internvl-db", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("interactions_exp21.json"))
    args = ap.parse_args()
    compute(args.llava_db, args.internvl_db, args.out)
