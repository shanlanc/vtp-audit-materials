"""Regenerate secondary figures for the accompanying technical report from fig_data.json."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "fig_data.json"), encoding="utf-8"))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
BLUE, ORANGE, AQUA, YEL, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#9c9c9c"

# ---------------- Figure 1 (overview)
fig = plt.figure(figsize=(7.0, 2.45))
gs = fig.add_gridspec(2, 3, width_ratios=[1.05, 1.2, 1.25], height_ratios=[1, 3.2], wspace=0.62, hspace=0.08)
c = D["collider_llava_fastv_k144"]; x = np.arange(len(c["conds"])); w = 0.2
ax = fig.add_subplot(gs[:, 0])
for off, key, colr, lab in [(-1.5, "real", BLUE, "real FastV"), (-0.5, "null_uniform_draw0", "#6f6f6f", "Null-Uniform"),
                            (0.5, "null_band_draw0", GRAY, "Null-Band"), (1.5, "null_spatial_draw0", "#cfcfcf", "Null-Spatial")]:
    ax.bar(x + off * w, c[key], w - 0.03, color=colr, label=lab)
ci = np.array(c["real_ci"]); rv = np.array(c["real"])
ax.errorbar(x - 1.5 * w, rv, yerr=[rv - ci[:, 0], ci[:, 1] - rv], fmt="none", ecolor="#191919", elinewidth=0.7, capsize=1.5)
ax.set_xticks(x); ax.set_xticklabels([t.replace(" ", "\n") for t in c["conds"]], fontsize=6.5)
ax.set_ylabel("$\\Delta E_S$ (pp)")
ax.set_title("(a) Random swaps reproduce\nthe conditioned contrast", fontsize=7.5, loc="left")
ax.legend(fontsize=5.3, frameon=False, loc="upper left", bbox_to_anchor=(0.04, 1.0), ncol=2, handlelength=0.9, handletextpad=0.4, columnspacing=0.5, borderaxespad=0.1)
ax.set_ylim(0, 75)
ax = fig.add_subplot(gs[:, 1])
rows = D["four_cell_llava_fastv_k144"]; y = np.arange(len(rows))[::-1]
for yi, (lab, csf, inh, csr) in zip(y, rows):
    ax.barh(yi, csf, color=BLUE, height=0.6, edgecolor="white", linewidth=1)
    ax.barh(yi, inh, left=csf, color=ORANGE, height=0.6, edgecolor="white", linewidth=1)
    ax.barh(yi, csr, left=csf + inh, color=YEL, height=0.6, edgecolor="white", linewidth=1)
    ax.text(csf + inh + csr + 0.8, yi, f"$\\rho_{{CSF}}$={100*csf/(csf+inh):.0f}%", va="center", fontsize=6.2, color="#191919")
ax.set_yticks(y); ax.set_yticklabels([r[0].replace(" (100 img)", "\n(100 img)") for r in rows], fontsize=6.5)
ax.set_xlabel("share of clean-eligible items $U$ (%)"); ax.set_xlim(0, 72); ax.set_ylim(-0.6, 4.9)
ax.set_title("(b) Failure mix on $U$ changes\nwith the perturbation", fontsize=7.5, loc="left")
ax.legend(handles=[Patch(color=BLUE, label="CSF"), Patch(color=ORANGE, label="INH"), Patch(color=YEL, label="CSR")],
          fontsize=6, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03), handlelength=1, columnspacing=0.8)
# (c) excess vs Null-Spatial against damage, broken y axis for CAA
axt = fig.add_subplot(gs[0, 2]); axb = fig.add_subplot(gs[1, 2], sharex=axt)
col = {"sel": BLUE, "feat": ORANGE, "noise": GRAY}
for a in (axt, axb):
    a.axhline(0, color="#cccccc", lw=0.8, zorder=0)
    for lab, m, x0, y0, lo, hi, g in D["damage_spatial"]["rows"]:
        filled = (m == "L")
        a.errorbar(x0, y0, yerr=[[y0 - lo], [hi - y0]], fmt="o" if m == "L" else "^", ms=3.6 if g == "noise" else 4.4,
                   color=col[g], mfc=col[g] if filled else "white", mec=col[g], ecolor=col[g], elinewidth=0.6, alpha=0.95,
                   capsize=0, zorder=3 if g != "noise" else 2)
axt.set_ylim(9.6, 14.6); axb.set_ylim(-3.6, 5.3); axb.set_xlim(-1.5, 42)
axt.spines["bottom"].set_visible(False); axt.tick_params(axis="x", bottom=False, labelbottom=False)
axt.set_yticks([10, 12, 14]); axb.set_yticks([-2, 0, 2, 4])
kw = dict(color="#666666", clip_on=False, lw=0.8)
axt.plot([-0.02, 0.02], [-0.04, 0.04], transform=axt.transAxes, **kw)
axb.plot([-0.02, 0.02], [0.985, 1.015], transform=axb.transAxes, **kw)
lab = {("CIRA", "L"): ("CIRA", (0, 17)), ("CAA", "L"): ("CAA (255 images)", (5, -3)), ("FastV-sel", "I"): ("FastV-sel", (5, -3)),
       ("PGD-vis", "I"): ("PGD-vis", (-14, 7)), ("PGD-vis seed0", "L"): ("PGD-vis", (6, -3)), ("Gauss s64", "L"): ("$\\sigma$64", (3, -9))}
for name, m, x0, y0, *_ in D["damage_spatial"]["rows"]:
    if (name, m) in lab:
        t, o = lab[(name, m)]
        (axt if y0 > 9 else axb).annotate(t, (x0, y0), xytext=o, textcoords="offset points", fontsize=6.2, color="#191919", ha="center" if name == "CIRA" else "left")
axb.set_xlabel("full-model ASR on $U$ (%), damage")
axb.set_ylabel("excess vs Null-Spatial (pp)", y=0.62)
axt.set_title("(c) Excess against damage", fontsize=7.5, loc="left")
h = [Line2D([], [], ls="", marker="o", color=BLUE, ms=4, label="attack on selection"), Line2D([], [], ls="", marker="o", color=ORANGE, ms=4, label="encoder PGD"),
     Line2D([], [], ls="", marker="o", color=GRAY, ms=4, label="benign"), Line2D([], [], ls="", marker="^", mfc="white", color="#666666", ms=4, label="InternVL3.5")]
axb.legend(handles=h, fontsize=5.3, frameon=False, loc="lower right", ncol=1, handletextpad=0.2, borderaxespad=0.2, labelspacing=0.25)
fig.savefig(os.path.join(HERE, "fig_overview_report.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(HERE, "fig_overview_report.png"), dpi=200, bbox_inches="tight")

# ---------------- Figure S1 (excess vs damage)
plt.rcParams.update({"font.size": 8})
col = {"sel": BLUE, "feat": ORANGE, "noise": GRAY}; mk = {"L300": "o", "L100": "s", "OV": "^"}
fig, ax = plt.subplots(figsize=(3.4, 2.9))
ax.axhline(0, color="#cccccc", lw=0.8, zorder=0)
for lab, x0, y0, lo, hi, g, m in D["damage"]:
    ax.errorbar(x0, y0, yerr=[[y0 - lo], [hi - y0]], fmt=mk[m], ms=5, color=col[g], mfc=col[g] if m != "OV" else "white",
                mec=col[g], ecolor=col[g], elinewidth=0.8, capsize=0, zorder=3)
off = {"CIRA": (5, 2), "E2E PGD": (-44, -2)}
for lab, x0, y0, lo, hi, *_ in D["damage"]:
    if lab in off: ax.annotate(lab, (x0, y0), xytext=off[lab], textcoords="offset points", fontsize=6.5, color="#191919")
    if lab == "OV FastV-sel": ax.annotate(lab, (x0, hi + 0.1), xytext=(0.0, 6.3), textcoords="data", fontsize=6.5, color="#191919",
                                          arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6))
ax.set_xlim(-1, 46)
ax.set_xlabel("full-model ASR on $U$ (%), overall damage"); ax.set_ylabel("excess CSFR vs Null-Band (pp)")
h = [Line2D([], [], ls="", marker="o", color=BLUE, label="selection-oriented"), Line2D([], [], ls="", marker="o", color=ORANGE, label="feature / end-to-end"),
     Line2D([], [], ls="", marker="o", color=GRAY, label="Gaussian noise"), Line2D([], [], ls="", marker="o", color="#666666", label="LLaVA, 300 img"),
     Line2D([], [], ls="", marker="s", color="#666666", label="LLaVA, 100 img"), Line2D([], [], ls="", marker="^", mfc="white", color="#666666", label="OneVision, 300 img")]
ax.legend(handles=h, fontsize=5.8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
ax.set_ylim(-2.6, 7.2)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_excess_vs_damage.pdf")); fig.savefig(os.path.join(HERE, "fig_excess_vs_damage.png"), dpi=160)

# ---------------- Figure S2 (budget, numeric k axis)
b = D["budget_band"]; k = b["k"]
fig, ax = plt.subplots(figsize=(3.4, 2.3))
ax.axhline(0, color="#cccccc", lw=0.8, zorder=0)
for (lab, yv), c_, m in zip(b["series"], [BLUE, ORANGE, GRAY, AQUA], ["o", "s", "D", "^"]):
    ax.plot(range(len(k)), yv, color=c_, lw=1.5, marker=m, ms=4.2, label=lab)
ax.set_xticks(range(len(k))); ax.set_xticklabels([str(v) for v in k])
ax.set_xlabel("retained visual tokens $k$ of 576 (categorical axis)"); ax.set_ylabel("excess CSFR vs Null-Band (pp)")
ax.legend(fontsize=6, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_budget.pdf")); fig.savefig(os.path.join(HERE, "fig_budget.png"), dpi=160)
print("figures written to", HERE)
