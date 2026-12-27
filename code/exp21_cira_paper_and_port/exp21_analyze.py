"""Exp21 statistics. See PREREG_exp21_v1.0.md. Usage: python exp21_analyze.py"""
import json, os, sqlite3
from pathlib import Path
import numpy as np

OUT = Path(os.environ.get("EXP21_BASE", "/root/autodl-tmp/p1_extra")) / "runs/exp21"
B, SEED = 2000, 42
PLAN = {"llava": ("cira_paper", 5), "internvl": ("cira_port", 3)}


class Cells:
    """One model: arrays over questions, image-clustered bootstrap with shared draws."""

    def __init__(self, path):
        db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        self.v, self.d = {}, {}
        for c, a, img, q, ok, d in db.execute("SELECT condition, arm, image, question_id, correct, d FROM rows"):
            self.v.setdefault((c, a), {})[img, q] = ok
            if a == "AA":
                self.d.setdefault(c, {})[img, q] = d
        self.keys = sorted(self.v["clean", "full"])
        assert all(len(x) == len(self.keys) for x in self.v.values()), "incomplete arms"
        self.v = {k: np.asarray([x[q] for q in self.keys], float) for k, x in self.v.items()}
        self.d = {k: np.asarray([x[q] for q in self.keys], float) for k, x in self.d.items()}
        self.u = (self.v["clean", "full"] * self.v["clean", "CC"]) == 1
        imgs, self.inv = np.unique([k[0] for k in self.keys], return_inverse=True)
        self.n = len(imgs)
        self.draw = np.random.default_rng(SEED).integers(self.n, size=(B, self.n))
        self.den = np.bincount(self.inv[self.u], minlength=self.n)

    def mean(self, x, mask=None):
        m = self.u if mask is None else mask
        num = np.bincount(self.inv[m], weights=x[m], minlength=self.n)
        den = np.bincount(self.inv[m], minlength=self.n)
        return num.sum() / den.sum(), num[self.draw].sum(1) / np.maximum(den[self.draw].sum(1), 1)

    def null(self, c, kind, feat):
        return np.mean([self.v[c, f"{kind}:{r}:{feat}"] for r in range(5)], 0)

    def excess(self, c, kind="Null-Spatial"):
        """CSF rate of the real selection minus the mean CSF rate of five swap-matched nulls."""
        return self.v[c, "full"] * (self.null(c, kind, "AA") - self.v[c, "AA"])

    def noise(self, n, fn):
        """Mean over noise seeds; the bootstrap also resamples seeds."""
        pts, bs = zip(*(self.mean(fn(f"sigma32_s{i}")) for i in range(n)))
        pick = np.random.default_rng(SEED).integers(n, size=(n, B))
        return float(np.mean(pts)), np.stack(bs)[pick, np.arange(B)].mean(0)


def pack(est, bs):
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(est=100 * float(est), lo=100 * float(lo), hi=100 * float(hi), p=(int((bs <= 1e-12).sum()) + 1) / (B + 1))


def contrast(cells, c, sel, kind=None):
    """Conditioned contrast E_S(CSF) - E_S(INH), real selection or mean of null draws on their own strata."""
    def one(aa, ac):
        f, ca = cells.v[c, "full"], cells.v[c, "CA"]
        es = ((ca - aa) + (1 - ac)) / 2
        (p1, b1), (p2, b2) = (cells.mean(es, cells.u & (f == s) & (aa == 0)) for s in (1, 0))
        return p1 - p2, b1 - b2
    if sel == "real":
        return pack(*one(cells.v[c, "AA"], cells.v[c, "AC"]))
    r = [one(cells.v[c, f"{kind}:{i}:AA"], cells.v[c, f"{kind}:{i}:AC"]) for i in range(5)]
    return pack(np.mean([x[0] for x in r]), np.mean([x[1] for x in r], 0))


def analyse(model):
    path = OUT / model / "eval.sqlite"
    if not (OUT / model / "eval_done.json").exists():
        return dict(status="NOT RUN")
    main, ns = PLAN[model]
    x = Cells(path)
    res = dict(status="OK", U=int(x.u.sum()), images=x.n, clean_full=100 * x.v["clean", "full"].mean(), clean_pruned=100 * x.v["clean", "CC"].mean(), conditions={})
    attacks = [c for c in x.d if not c.startswith("sigma32")]
    for c in attacks + [f"sigma32_s{i}" for i in range(ns)]:
        f, aa = x.v[c, "full"], x.v[c, "AA"]
        res["conditions"][c] = r = dict(
            swaps=float(x.d[c][x.u].mean()), ASR_U=pack(*x.mean(1 - f)), CSFR=pack(*x.mean(f * (1 - aa))), INH=pack(*x.mean((1 - f) * (1 - aa))),
            CSR=pack(*x.mean((1 - f) * aa)), excess_spatial=pack(*x.mean(x.excess(c))), excess_uniform=pack(*x.mean(x.excess(c, "Null-Uniform"))))
        if c in attacks:
            r["excessAC_spatial"] = pack(*x.mean(x.null(c, "Null-Spatial", "AC") - x.v[c, "AC"]))
            r["contrast"] = dict(real=contrast(x, c, "real"), null_uniform=contrast(x, c, "null", "Null-Uniform"), null_spatial=contrast(x, c, "null", "Null-Spatial"))
    res["sigma32_mean"] = {k: pack(*x.noise(ns, fn)) for k, fn in dict(
        excess_spatial=x.excess, excess_uniform=lambda c: x.excess(c, "Null-Uniform"), ASR_U=lambda c: 1 - x.v[c, "full"],
        CSFR=lambda c: x.v[c, "full"] * (1 - x.v[c, "AA"])).items()}
    res["minus_noise"] = {}
    for c in attacks:
        for kind in ("Null-Spatial", "Null-Uniform"):
            (p, b), (q, d) = x.mean(x.excess(c, kind)), x.noise(ns, lambda s: x.excess(s, kind))
            res["minus_noise"][f"{c} | {kind}"] = pack(p - q, b - d)
    t = {"T1 excess over Null-Spatial": res["conditions"][main]["excess_spatial"], "T2 excess minus noise": res["minus_noise"][f"{main} | Null-Spatial"]}
    a, b = sorted(t.values(), key=lambda r: r["p"])
    a["holm"] = min(1.0, 2 * a["p"])
    b["holm"] = max(a["holm"], b["p"])
    res["tests"] = {k: dict(r, passed=bool(r["holm"] < 0.05 and r["lo"] > 0)) for k, r in t.items()}
    if model == "llava":
        res["paper_minus_release"] = {k: pack(*x.mean(fn("cira_paper") - fn("cira_release"))) for k, fn in dict(
            excess_spatial=x.excess, excess_uniform=lambda c: x.excess(c, "Null-Uniform"), ASR_U=lambda c: 1 - x.v[c, "full"],
            CSFR=lambda c: x.v[c, "full"] * (1 - x.v[c, "AA"])).items()}
        r = res["conditions"]["cira_release"]["excess_spatial"]["est"]
        res["pipeline_check"] = dict(release_excess=r, old_value=2.62, U=res["U"], old_U=1345, passed=bool(1.6 <= r <= 3.7 and abs(res["U"] - 1345) <= 40))
    else:
        c = res["conditions"][main]
        res["port_vs_published"] = dict(CSFR=c["CSFR"]["est"], published_CSFR_K64=8.60, ASR_U=c["ASR_U"]["est"], published_full_ASR=11.68,
                                        passed=bool(4.3 <= c["CSFR"]["est"] <= 17.2))
    return res


def fmt(r):
    return f"{r['est']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]"


if __name__ == "__main__":
    out = {m: analyse(m) for m in PLAN}
    (OUT / "metrics_exp21.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    L = []
    for m, r in out.items():
        L += [f"## {m}", ""]
        if r["status"] != "OK":
            L += ["NOT RUN", ""]
            continue
        L += [f"U = {r['U']}, clean accuracy full {r['clean_full']:.2f}%, pruned {r['clean_pruned']:.2f}%", "",
              "| condition | swaps | ASR_U | CSFR | excess Spatial | excess Uniform |", "|---|---|---|---|---|---|"]
        L += [f"| {c} | {v['swaps']:.1f} | {fmt(v['ASR_U'])} | {fmt(v['CSFR'])} | {fmt(v['excess_spatial'])} | {fmt(v['excess_uniform'])} |" for c, v in r["conditions"].items()]
        v = r["sigma32_mean"]
        L += [f"| sigma32 mean | | {fmt(v['ASR_U'])} | {fmt(v['CSFR'])} | {fmt(v['excess_spatial'])} | {fmt(v['excess_uniform'])} |", ""]
        L += [f"- {k}: {fmt(t)}, Holm p = {t['holm']:.4f}, passed = {t['passed']}" for k, t in r["tests"].items()]
        L += [f"- minus noise, {k}: {fmt(t)}" for k, t in r["minus_noise"].items()]
        for c, t in r["conditions"].items():
            if "contrast" in t:
                L += [f"- {c}: excessAC Spatial {fmt(t['excessAC_spatial'])}; contrast " + ", ".join(f"{k} {fmt(z)}" for k, z in t["contrast"].items())]
        for key in ("paper_minus_release",):
            L += [f"- {key}, {k}: {fmt(t)}" for k, t in r.get(key, {}).items()]
        for key in ("pipeline_check", "port_vs_published"):
            if key in r:
                L += [f"- {key}: {json.dumps(r[key])}"]
        L += [""]
    (OUT / "tables_exp21.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
