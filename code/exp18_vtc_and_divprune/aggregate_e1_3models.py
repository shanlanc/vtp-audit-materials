"""Combine E1 M1 (InternVL3.5-8B), M2 (LLaVA-OV-2-8B), M3 (Qwen3.5-9B) under fixed-M=3 Holm.

Implements PREREG_E1_v1.0.md §5 exactly:
  - Fixed denominator M = 3 regardless of whether a model ran or stopped early.
  - Primary family: 3 models x Null-Spatial T1 (one-sided p_one_gt0 > 0) AND Gate 1
    criteria: T1_Holm_p < 0.05 AND T1_est >= +1.5 pp AND T2_phi_est >= 30%.
  - Also computes Holm-adjusted p-values for Null-Uniform and Null-Alt families
    (M=3 each), plus T3 (dynamic - null) two-sided tests and per-dataset breakdown.
  - Writes metrics_e1_combined.json and REPORT_e1_combined_3models.md.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE = Path(r"./runs\p1_extra")
MODELS = [
    ("M1", "InternVL3.5-8B", BASE / "e1_internvl3_5_8b" / "metrics_e1_internvl3_5_8b.json"),
    ("M2", "LLaVA-OV-2-8B", BASE / "e1_llava_onevision_2_8b" / "metrics_e1_llava_onevision_2_8b.json"),
    ("M3", "Qwen3.5-9B", BASE / "e1_qwen3_5_9b" / "metrics_e1_qwen3_5_9b.json"),
]


def holm_fixed_m(pvals: List[Optional[float]], m_fixed: int = 3) -> List[Optional[float]]:
    """Step-down Holm with fixed family size m_fixed (unrun entries treated as p=1.0)."""
    filled = [1.0 if p is None else float(p) for p in pvals]
    assert len(filled) == m_fixed
    order = sorted(range(m_fixed), key=lambda i: filled[i])
    adj = [1.0] * m_fixed
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, filled[idx] * (m_fixed - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [None if pvals[i] is None else adj[i] for i in range(m_fixed)]


def fmt_ci(d: Dict[str, Any], signed: bool = True) -> str:
    if signed:
        return f"{d['est']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]"
    return f"{d['est']:.1f}% [{d['lo']:.1f}, {d['hi']:.1f}]"


def main() -> None:
    loaded: List[Optional[Dict[str, Any]]] = []
    for tag, name, path in MODELS:
        if path.exists():
            loaded.append(json.loads(path.read_text(encoding="utf-8")))
        else:
            loaded.append(None)

    null_names = ["Null-Spatial", "Null-Uniform", "Null-Alt"]
    families: Dict[str, Any] = {}

    for nn in null_names:
        raw_t1 = [
            None if m is None else m["primary_macro_full_credit"]["nulls"][nn]["T1_null_minus_frozen_pp"]["p_one_gt0"]
            for m in loaded
        ]
        holm_t1 = holm_fixed_m(raw_t1, m_fixed=3)
        raw_t3 = [
            None if m is None else m["primary_macro_full_credit"]["nulls"][nn]["T3_dynamic_minus_null_pp"]["p_two"]
            for m in loaded
        ]
        holm_t3 = holm_fixed_m(raw_t3, m_fixed=3)

        rows = []
        n_pass_g1 = 0
        for i, ((tag, name, _), m) in enumerate(zip(MODELS, loaded)):
            if m is None:
                rows.append({"tag": tag, "model": name, "status": "UNRUN"})
                continue
            pm = m["primary_macro_full_credit"]
            nd = pm["nulls"][nn]
            t1 = nd["T1_null_minus_frozen_pp"]
            t2 = nd["T2_phi_pct"]
            t3 = nd["T3_dynamic_minus_null_pp"]
            g1_pass = bool((holm_t1[i] is not None) and (holm_t1[i] < 0.05) and (t1["est"] >= 1.5) and (t2["est"] >= 30.0))
            if g1_pass:
                n_pass_g1 += 1
            rows.append({
                "tag": tag,
                "model": name,
                "status": "DONE",
                "n_eligible": m["n_eligible_evaluated"],
                "replay_match_dynamic": m["replay_match_dynamic"],
                "replay_match_frozen": m["replay_match_frozen"],
                "mean_abs_d_mismatch_null_alt": m.get("mean_abs_d_mismatch_null_alt"),
                "macro_dynamic_pct": pm["macro_scfr_pct"]["dynamic"],
                "macro_frozen_pct": pm["macro_scfr_pct"]["frozen"],
                "macro_null_pct": pm["macro_scfr_pct"][nn],
                "dynamic_minus_frozen_pp": pm["dynamic_minus_frozen_pp"],
                "T1_pp": t1,
                "T1_holm_p_M3": holm_t1[i],
                "T2_phi_pct": t2,
                "T3_pp": t3,
                "T3_holm_p_two_M3": holm_t3[i],
                "gate1_pass_M3": g1_pass,
            })
        families[nn] = {"M_fixed": 3, "n_pass_gate1": n_pass_g1, "models": rows}

    # Global verdict per PREREG_E1_v1.0.md §5
    sp_passes = families["Null-Spatial"]["n_pass_gate1"]
    alt_passes = families["Null-Alt"]["n_pass_gate1"]
    if sp_passes == 3:
        verdict = "STRONG_PASS_3_OF_3"
    elif sp_passes == 2:
        verdict = "PARTIAL_PASS_2_OF_3"
    elif sp_passes == 1:
        verdict = "WEAK_PASS_1_OF_3"
    else:
        verdict = "FAIL_0_OF_3"

    out_json = {
        "prereg_version": "PREREG_E1_v1.0",
        "M_fixed": 3,
        "verdict_primary_NullSpatial": verdict,
        "n_pass_NullSpatial": sp_passes,
        "n_pass_NullUniform": families["Null-Uniform"]["n_pass_gate1"],
        "n_pass_NullAlt": alt_passes,
        "families": families,
    }
    (BASE / "metrics_e1_combined.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    # Build clean Markdown report
    lines = [
        "# E1 Combined 3-Model Audit Report (VTC-AUDIT seed=42, Fixed M=3 Holm)",
        "",
        f"- **Preregistration**: `PREREG_E1_v1.0.md` (fixed family size `M = 3`, one-sided α = 0.05)",
        f"- **Primary Verdict (Null-Spatial)**: `{verdict}` ({sp_passes}/3 models pass Gate 1)",
        f"- **Secondary Null-Uniform**: `{families['Null-Uniform']['n_pass_gate1']}/3` pass Gate 1",
        f"- **Diversity-Preserving Null-Alt (Clean-Feature Alternate-Start DivPrune)**: `{alt_passes}/3` pass Gate 1",
        "",
        "## 1. Primary Confirmatory Table — Null-Spatial (16-cell macro SCFR, B=2000)",
        "",
        "| Model | Eligible N | Replay Dyn/Frz | Dyn−Frz (pp) | Null-Spatial SCFR | T1: Null−Frz (pp) | T1 Holm p (M=3) | T2: φ (%) | T3: Dyn−Null (pp) | Gate 1 |",
        "|---|---:|---:|---|---:|---|---:|---|---|---|",
    ]
    for r in families["Null-Spatial"]["models"]:
        if r["status"] != "DONE":
            lines.append(f"| **{r['tag']} {r['model']}** | — | — | — | — | — | — | — | — | **UNRUN** |")
            continue
        lines.append(
            f"| **{r['tag']} {r['model']}** | {r['n_eligible']:,} | "
            f"{r['replay_match_dynamic']*100:.2f}% / {r['replay_match_frozen']*100:.2f}% | "
            f"{fmt_ci(r['dynamic_minus_frozen_pp'])} | {r['macro_null_pct']:.2f}% | "
            f"{fmt_ci(r['T1_pp'])} | {r['T1_holm_p_M3']:.4f} | {fmt_ci(r['T2_phi_pct'], signed=False)} | "
            f"{fmt_ci(r['T3_pp'])} | **{'PASS' if r['gate1_pass_M3'] else 'FAIL'}** |"
        )

    lines += [
        "",
        "## 2. Diversity-Preserving Clean-Feature Null-Alt Table (Key Mechanism Control)",
        "",
        "| Model | Mean |d_alt−d| | Dyn SCFR | Frz SCFR | Null-Alt SCFR | T1: NullAlt−Frz (pp) | T1 Holm p (M=3) | T2: φ (%) | T3: Dyn−NullAlt (pp) | T3 p_two |",
        "|---|---:|---:|---:|---:|---|---:|---|---|---:|",
    ]
    for r in families["Null-Alt"]["models"]:
        if r["status"] != "DONE":
            lines.append(f"| **{r['tag']} {r['model']}** | — | — | — | — | — | — | — | — | — |")
            continue
        dm = r.get("mean_abs_d_mismatch_null_alt")
        dm_s = f"{dm:.2f}" if dm is not None else "—"
        lines.append(
            f"| **{r['tag']} {r['model']}** | {dm_s} | {r['macro_dynamic_pct']:.2f}% | {r['macro_frozen_pct']:.2f}% | "
            f"{r['macro_null_pct']:.2f}% | {fmt_ci(r['T1_pp'])} | {r['T1_holm_p_M3']:.4f} | "
            f"{fmt_ci(r['T2_phi_pct'], signed=False)} | {fmt_ci(r['T3_pp'])} | {r['T3_pp']['p_two']:.4f} |"
        )

    lines += [
        "",
        "## 3. Secondary Null-Uniform Table",
        "",
        "| Model | Null-Uniform SCFR | T1: NullUni−Frz (pp) | T1 Holm p (M=3) | T2: φ (%) | T3: Dyn−NullUni (pp) |",
        "|---|---:|---|---:|---|---|",
    ]
    for r in families["Null-Uniform"]["models"]:
        if r["status"] != "DONE":
            lines.append(f"| **{r['tag']} {r['model']}** | — | — | — | — | — |")
            continue
        lines.append(
            f"| **{r['tag']} {r['model']}** | {r['macro_null_pct']:.2f}% | {fmt_ci(r['T1_pp'])} | "
            f"{r['T1_holm_p_M3']:.4f} | {fmt_ci(r['T2_phi_pct'], signed=False)} | {fmt_ci(r['T3_pp'])} |"
        )

    (BASE / "REPORT_e1_combined_3models.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
