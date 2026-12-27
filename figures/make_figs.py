"""Draws Figures 1 to 4 of the paper from fig_data.json. Output: PDF files in this folder."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
HERE = Path(__file__).resolve().parent; D = json.loads((HERE / "fig_data.json").read_text(encoding="utf-8"))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left", "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
BLUE, ORANGE, GREY, INK = "#1f6fc9", "#d9591a", "#7a7a7a", "#222222"


def fig_eligibility():
    fig, ax = plt.subplots(figsize=(3.45, 2.75)); y, ticks, names = 0, [], []
    arms = [("dynamic", "reselected", BLUE), ("Null-Alt", "Null-Alt", GREY), ("Null-Spatial", "Null-Spatial", ORANGE)]
    for slug, title in (("internvl3_5_8b", "InternVL3.5-8B"), ("llava_onevision_2_8b", "LLaVA-OV-2-8B"), ("qwen3_5_9b", "Qwen3.5-9B")):
        ax.text(14.9, y - 0.62, title, fontsize=7, color=INK, va="center", ha="right", fontweight="bold")
        for key, name, col in arms:
            p, q = (D["eligibility"]["rows"][slug][k][key] for k in ("published", "relaxed"))
            ax.plot([q[0], p[0]], [y, y], color=col, lw=0.6, ls=(0, (1.5, 1.5)), zorder=1)
            for v, dy, face in ((p, 0, "white"), (q, 0, col)):
                ax.errorbar(v[0], y + dy, xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="o", ms=4, mfc=face, mec=col, ecolor=col, elinewidth=1.1, capsize=0, zorder=3)
            ticks.append(y); names.append(name); y += 0.85
        y += 0.85
    ax.axvline(0, color="#999999", lw=0.8, zorder=0); ax.set_yticks(ticks); ax.set_yticklabels(names); ax.set_ylim(y - 1.2, -1.1); ax.set_xlim(-3.2, 15); ax.set_xticks([-2, 0, 2, 4, 6, 8, 10, 12, 14])
    ax.set_xlabel("failure rate minus clean selection (pp)"); ax.tick_params(axis="y", length=0)
    h = [Line2D([], [], ls="", marker="o", mfc="white", mec=INK, ms=4, label="published rule"), Line2D([], [], ls="", marker="o", mfc=INK, mec=INK, ms=4, label="without the clean-selection condition")]
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, handletextpad=0.1, columnspacing=1.0, borderaxespad=0.1)
    fig.savefig(HERE / "fig_eligibility.pdf"); return fig


def fig_overview():
    fig = plt.figure(figsize=(7.1, 2.45)); gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], height_ratios=[1, 3], wspace=0.25, hspace=0.08)
    ax = fig.add_subplot(gs[:, 0]); rows = D["contrast_five_draw"]["rows"]
    for i, (name, real, uni, spa) in enumerate(rows):
        x = i + (0.5 if i > 2 else 0)
        ax.errorbar(x - 0.22, real[0], yerr=[[real[0] - real[1]], [real[2] - real[0]]], fmt="o", ms=4.5, color=BLUE, elinewidth=1, zorder=3)
        ax.plot(x, spa[0], "s", ms=4.5, color=ORANGE); ax.plot(x + 0.22, uni[0], "D", ms=4, mfc="white", mec=GREY)
    ax.set_xticks([0, 1, 2, 3.5, 4.5, 5.5]); ax.set_xticklabels([r[0].replace(" ", "\n").replace("-", "-\n", 1) if r[0] in ("FastV-sel", "PGD-vis", "CIRA port") else r[0] for r in rows])
    ax.set_xlim(-0.6, 6); ax.set_ylim(0, 62); ax.set_ylabel("conditioned contrast $\\Delta E_S$ (pp)"); ax.set_title("(a)")
    ax.text(1, 1.5, "LLaVA-1.5", ha="center", fontsize=7, color=GREY); ax.text(4.5, 1.5, "InternVL3.5", ha="center", fontsize=7, color=GREY)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", color=BLUE, ms=4.5, label="real FastV"), Line2D([], [], ls="", marker="s", color=ORANGE, ms=4.5, label="Null-Spatial"), Line2D([], [], ls="", marker="D", mfc="white", mec=GREY, ms=4, label="Null-Uniform")],
              loc="upper right", ncol=1, handletextpad=0.1, borderaxespad=0, labelspacing=0.3)
    top, bot = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1]); col = {"sel": BLUE, "feat": ORANGE, "noise": GREY}; mk = {"sel": "o", "feat": "s", "noise": "D"}
    for a in (top, bot):
        a.axhline(0, color="#bbbbbb", lw=0.8, zorder=0); a.set_xlim(-1.5, 42.5)
        for name, m, x, y, lo, hi, g in D["damage_spatial"]["rows"]:
            a.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt=mk[g], ms=3 if g == "noise" else 4.5, color=col[g], mfc=col[g] if m == "L" else "white", elinewidth=0.6, zorder=2 if g == "noise" else 3)
    top.set_ylim(9.6, 14.6); bot.set_ylim(-2.2, 6.2); top.spines["bottom"].set_visible(False); top.tick_params(axis="x", bottom=False, labelbottom=False); top.set_yticks([10, 12, 14]); bot.set_yticks([-2, 0, 2, 4, 6])
    kw = dict(color="#444444", clip_on=False, lw=0.8); top.plot([-0.015, 0.015], [-0.04, 0.04], transform=top.transAxes, **kw); bot.plot([-0.015, 0.015], [0.987, 1.013], transform=bot.transAxes, **kw)
    lab = {("CIRA-P", "L"): (-5, 4, "right"), ("CIRA-R", "L"): (-5, 6, "right"), ("CAA", "L"): (6, -3, "left"), ("FastV-sel", "I"): (6, -3, "left"), ("CIRA port", "I"): (10, -30, "left"), ("PGD-vis", "I"): (-6, 2, "right"), ("PGD-vis seed0", "L"): (6, -3, "left")}
    for name, m, x, y, *_ in D["damage_spatial"]["rows"]:
        if (name, m) in lab:
            dx, dy, ha = lab[name, m]; (top if y > 9 else bot).annotate(name.split(" seed")[0], (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7, ha=ha, color=INK, arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6, shrinkA=0, shrinkB=3) if name == "CIRA port" else None)
    bot.set_xlabel("full-model attack success rate on $U$ (%)"); bot.set_ylabel("excess CSFR over\nNull-Spatial (pp)"); top.set_title("(b)")
    bot.legend(handles=[Line2D([], [], ls="", marker="o", color=BLUE, ms=4, label="attack on selection"), Line2D([], [], ls="", marker="s", color=ORANGE, ms=4, label="encoder PGD"), Line2D([], [], ls="", marker="D", color=GREY, ms=3, label="benign"),
                        Line2D([], [], ls="", marker="o", mfc="white", mec=INK, ms=4, label="open: InternVL3.5")], loc="upper right", ncol=1, handletextpad=0.1, borderaxespad=0, labelspacing=0.3)
    fig.savefig(HERE / "fig_overview.pdf"); return fig


def fig_nulls():
    """Schematic on an 8 x 8 grid with 16 kept tokens and d = 6 swaps. Hand-made example, not data."""
    clean = {(0, 1), (0, 6), (1, 3), (1, 4), (2, 0), (2, 5), (3, 2), (3, 7), (4, 4), (4, 6), (5, 1), (5, 3), (6, 0), (6, 6), (7, 2), (7, 5)}
    out = {(1, 3), (1, 4), (2, 5), (4, 4), (4, 6), (5, 3)}; new = {(0, 3), (0, 4), (3, 5), (6, 4), (7, 7), (7, 0)}
    uo = {(0, 1), (2, 0), (3, 7), (5, 1), (6, 6), (1, 4)}; un = {(4, 0), (5, 5), (5, 6), (2, 2), (7, 3), (0, 7)}
    so = {(0, 1), (0, 6), (3, 7), (4, 4), (7, 5), (6, 0)}  # one swap-out per block as in the real change: TL 1, TR 2, BR 2, BL 1
    sn = {(2, 3), (1, 6), (2, 7), (5, 5), (6, 7), (4, 1)}
    ao = {(0, 6), (1, 4), (3, 2), (5, 3), (7, 5), (2, 0)}; an = {(0, 5), (1, 6), (3, 1), (5, 4), (7, 6), (3, 0)}
    panels = [("Clean selection", set(), set()), ("Real reselection", out, new), ("Null-Uniform", uo, un), ("Null-Spatial", so, sn), ("Null-Alt", ao, an)]
    fig, axs = plt.subplots(1, 5, figsize=(7.1, 1.62)); fig.subplots_adjust(wspace=0.12)
    notes = ["reference $S_c$", "$d$ tokens change", "$d$ random swaps", "same swaps per block", "pruner's own rule,\nother start"]
    for ax, (name, o, n), note in zip(axs, panels, notes):
        assert o <= clean and not n & clean and len(o) == len(n)
        for r in range(8):
            for c in range(8):
                t = (r, c); face, edge = ("#e9e9e9", "none")
                if t in clean and t not in o: face = "#4d4d4d"
                if t in n: face = BLUE if name == "Real reselection" else ORANGE
                ax.add_patch(plt.Rectangle((c + 0.06, r + 0.06), 0.88, 0.88, fc=face, ec=edge))
                if t in o: ax.plot(c + 0.5, r + 0.5, "x", color="#4d4d4d", ms=4, mew=0.9)
        if name in ("Real reselection", "Null-Spatial"): ax.plot([4, 4], [0, 8], color=INK, lw=0.7); ax.plot([0, 8], [4, 4], color=INK, lw=0.7)
        ax.set_xlim(0, 8); ax.set_ylim(8, 0); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); [sp.set_visible(False) for sp in ax.spines.values()]
        ax.set_title(name, loc="center", pad=3); ax.set_xlabel(note, fontsize=7, labelpad=3)
    fig.savefig(HERE / "fig_nulls.pdf"); return fig


def fig_budget_spatial():
    fig, ax = plt.subplots(figsize=(3.45, 2.05))
    bs = D["budget_spatial"]; x0 = [0, 1, 2]
    ax.axhline(0, color="#bbbbbb", lw=0.8, zorder=0)
    specs = [
        ("cira", "CIRA-R", BLUE, "o", "-", -0.07),
        ("pgd_vis_eps4", "PGD-vis", ORANGE, "s", "-", 0.0),
        ("gauss_sigma32", r"Gauss $\sigma{=}32/255$", GREY, "D", "--", 0.07),
    ]
    for key, label, col, mk, ls, dx in specs:
        pts = bs["series"][key]
        xs = [x + dx for x in x0]
        ys = [p[0] for p in pts]
        ylo = [p[0] - p[1] for p in pts]
        yhi = [p[2] - p[0] for p in pts]
        ax.errorbar(xs, ys, yerr=[ylo, yhi], fmt=mk + ls, ms=4.2, lw=1.2, color=col,
                    ecolor=col, elinewidth=0.95, capsize=0, label=label, zorder=3)
    ax.set_xticks(x0)
    ax.set_xticklabels(["144\n(25%)", "96\n(17%)", "64\n(11%)"])
    ax.set_xlim(-0.35, 2.35); ax.set_ylim(-1.4, 6.7); ax.set_yticks([0, 2, 4, 6])
    ax.set_xlabel("retained visual tokens $k$ (of 576)")
    ax.set_ylabel("excess CSFR over\nNull-Spatial (pp)")
    ax.legend(loc="upper left", ncol=1, handletextpad=0.35, borderaxespad=0.2, labelspacing=0.3)
    fig.savefig(HERE / "fig_budget_spatial.pdf"); return fig


if __name__ == "__main__":
    fig_eligibility(); fig_nulls(); fig_overview(); fig_budget_spatial(); print("figures written")
