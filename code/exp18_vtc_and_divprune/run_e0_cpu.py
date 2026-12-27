"""E0 Pure-CPU Offline Reinforcement Analysis (Strictly Read-Only on 021 Backup).

Produces:
  1. E0-1 (Exploratory): Metric rank-reversal on CAA 255 POPE images (Delta E_S vs CSFR vs Excess)
  2. E0-2 (Precision vs. draws/seeds): 95% CI width & MDE vs null draws (1,2,3,5) and noise seeds (1,2,3,5)
  3. E0-3 (Oracle Headroom): A_CA - A_AA (clean-selection restoration upper bound) on POPE & GQA
  4. E0-4 (Exploratory VTC-AUDIT): Formal reproducible 12-setup Delta E_S + E1 design summary stats
  5. E0-5 (Exp12 Diagnostic): Why fixed_random outperforms FastV on POPE (accuracy, yes/no bias, margins)
"""
from __future__ import annotations
import itertools
import json
import os
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

BACKUP_RUNS = Path(os.environ.get("BACKUP_RUNS_ROOT", "<WORK_ROOT>/runs"))
VTC_RUNS = Path(r"./runs\p1_extra\vtc_audit_ref\VTC_AUDIT\results\run")
OUT_DIR = Path(r"./runs\p1_extra\e0")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BOOT = 1000
SEED = 42


class CachedDB:
    """Loads needed rows from a read-only SQLite DB in a SINGLE sequential scan."""

    def __init__(self, path: Path, want_conds: set[str] | None = None, want_datasets: set[str] | None = None):
        print(f"[load] scanning {path.name} ({path.stat().st_size/1e6:.1f} MB)...", flush=True)
        self.data: dict[tuple[str, str, str, str], dict[str, dict]] = {}
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        sql = 'SELECT stage, dataset, condition, method, defense, item_key, payload FROM units'
        for stage, ds, cond, method, defense, item_key, payload in conn.execute(sql):
            if stage.startswith("gate"):
                continue
            if want_datasets is not None and ds not in want_datasets:
                continue
            if want_conds is not None and cond not in want_conds:
                continue
            if method not in ("full", "fastv", "fixed_random", "visionzip"):
                continue
            if defense not in ("orig", "AA", "AC", "CA", "CC") and not defense.startswith("Null-Spatial:"):
                continue
            bucket = self.data.setdefault((ds, cond, method, defense), {})
            bucket[item_key] = json.loads(payload)
        conn.close()
        print(f"[load] done {path.name}: {len(self.data)} arms cached.", flush=True)

    def fetch_arm(self, task: str, cond: str, method: str, role: str) -> dict:
        return self.data.get((task, cond, method, role), {})


def fetch_arm(db: CachedDB, task: str, cond: str, method: str, role: str) -> dict:
    return db.fetch_arm(task, cond, method, role)


def arr_from_arm(arm_dict: dict, keys: list[str], field: str = "correct") -> np.ndarray:
    missing = set(keys) - set(arm_dict.keys())
    if missing:
        raise KeyError(f"Missing {len(missing)} keys, e.g. {next(iter(missing))}")
    return np.asarray([arm_dict[k][field] for k in keys], dtype=np.float64)


class ClusterFrame:
    """Exact match to stats15.Frame (image-clustered bootstrap, B=1000, seed=42)."""

    def __init__(self, keys: list[str], u: np.ndarray, cluster_ids: list[str] | None = None):
        self.keys = list(keys)
        self.u = np.asarray(u, dtype=bool)
        labs = cluster_ids if cluster_ids is not None else [k.split("|", 1)[0] for k in keys]
        self.imgs, self.inv = np.unique(labs, return_inverse=True)
        n = len(self.imgs)
        self.b = np.random.default_rng(SEED).integers(n, size=(BOOT, n))
        self.count = np.bincount(self.inv[self.u], minlength=n)
        self.den = self.count[self.b].sum(1)
        self.good = self.den > 0
        self.n_items = len(keys)
        self.n_images = n
        self.U = int(self.u.sum())
        assert self.U > 0

    def means(self, vs: np.ndarray):
        v = np.atleast_2d(vs)[:, self.u]
        mass = np.stack([np.bincount(self.inv[self.u], weights=row, minlength=self.n_images) for row in v])
        a = mass[:, self.b].sum(axis=2)
        vbs = np.divide(a, self.den[None, :], out=np.full_like(a, np.nan, dtype=float), where=self.good[None, :])
        return mass.sum(axis=1) / self.U, vbs

    def pack(self, est_frac: float, rep_frac: np.ndarray) -> dict:
        use = rep_frac[np.isfinite(rep_frac)]
        lo, hi = np.percentile(use, [2.5, 97.5])
        k_le0 = int(np.count_nonzero(use <= 1e-12))
        k_ge0 = int(np.count_nonzero(use >= -1e-12))
        p_one = (k_le0 + 1) / (len(use) + 1)
        p_two = 2 * min((k_le0 + 1) / (len(use) + 1), (k_ge0 + 1) / (len(use) + 1))
        return {
            "n_items": self.n_items,
            "n_images": self.n_images,
            "U": self.U,
            "valid_B": int(len(use)),
            "est_pp": float(est_frac * 100.0),
            "lo_pp": float(lo * 100.0),
            "hi_pp": float(hi * 100.0),
            "width_pp": float((hi - lo) * 100.0),
            "half_width_pp": float((hi - lo) * 50.0),
            "p_one_gt0": float(p_one),
            "p_two": float(min(1.0, p_two)),
        }

    def stats(self, x: np.ndarray) -> dict:
        m, bs = self.means(x)
        return self.pack(m[0], bs[0])

    def compare(self, left: np.ndarray, right: np.ndarray, *, resample_seeds: bool) -> dict:
        l, lb = self.means(left)
        r, rb = self.means(right)
        if resample_seeds:
            rng = np.random.default_rng(SEED)
            dl = rng.integers(len(l), size=(len(l), BOOT))
            dr = rng.integers(len(r), size=(len(r), BOOT))
            c = np.arange(BOOT)
            res = lb[dl, c].mean(0) - rb[dr, c].mean(0)
        else:
            res = lb.mean(0) - rb.mean(0)
        return self.pack(float(l.mean() - r.mean()), res)


def delta_es_vec(full_a, pa, ca, ac, fr: ClusterFrame):
    csf = fr.u & (full_a == 1) & (pa == 0)
    inh = fr.u & (full_a == 0) & (pa == 0)

    def _calc(mask, vals):
        c = np.bincount(fr.inv[mask], minlength=fr.n_images)
        m = np.bincount(fr.inv[mask], weights=vals[mask], minlength=fr.n_images)
        den = c[fr.b].sum(1)
        num = m[fr.b].sum(1)
        pt = float(m.sum() / c.sum()) if c.sum() > 0 else np.nan
        bs = np.divide(num, den, out=np.full(BOOT, np.nan, dtype=float), where=den > 0)
        return pt, bs, int(c.sum())

    ca_csf_p, ca_csf_b, n_csf = _calc(csf, ca)
    ca_inh_p, ca_inh_b, n_inh = _calc(inh, ca)
    ac_csf_p, ac_csf_b, _ = _calc(csf, ac)
    ac_inh_p, ac_inh_b, _ = _calc(inh, ac)
    pt = 0.5 * ((ca_csf_p - ca_inh_p) - (ac_csf_p - ac_inh_p))
    bs = 0.5 * ((ca_csf_b - ca_inh_b) - (ac_csf_b - ac_inh_b))
    return pt, bs, n_csf, n_inh


def load_cond_arms(db: sqlite3.Connection, task: str, cond: str, keys: list[str], base: str = "cira_clean"):
    full_a = arr_from_arm(fetch_arm(db, task, cond, "full", "orig"), keys)
    aa = arr_from_arm(fetch_arm(db, task, cond, "fastv", "AA"), keys)
    ac = arr_from_arm(fetch_arm(db, task, cond, "fastv", "AC"), keys)
    ca = arr_from_arm(fetch_arm(db, task, cond, "fastv", "CA"), keys)
    cc = arr_from_arm(fetch_arm(db, task, cond, "fastv", "CC"), keys)
    fc = arr_from_arm(fetch_arm(db, task, base, "full", "orig"), keys)
    u = (fc * cc) == 1
    null_sp_aa = [arr_from_arm(fetch_arm(db, task, cond, "fastv", f"Null-Spatial:{r}:AA"), keys) for r in range(5)]
    null_sp_ac = [arr_from_arm(fetch_arm(db, task, cond, "fastv", f"Null-Spatial:{r}:AC"), keys) for r in range(5)]
    return {
        "full_a": full_a, "aa": aa, "ac": ac, "ca": ca, "cc": cc, "u": u,
        "csf": full_a * (1 - aa),
        "excess_sp_draws": [full_a * (na - aa) for na in null_sp_aa],
        "excess_sp_mean": full_a * (np.mean(null_sp_aa, axis=0) - aa),
        "excess_ac_sp_mean": np.mean(null_sp_ac, axis=0) - ac,
        "null_sp_aa": null_sp_aa,
        "null_sp_ac": null_sp_ac,
        "oracle_gain": ca - aa,  # perturbed features + clean selection minus perturbed selection
    }


def run_e0():
    results = {}

    db_caa = CachedDB(BACKUP_RUNS / "exp16/s3_caa_pope/eval_exp12.sqlite", want_datasets={"pope"})
    db_cira43 = CachedDB(BACKUP_RUNS / "exp15/r1_cira43/eval_exp12.sqlite", want_datasets={"pope", "gqa"})
    db_e1 = CachedDB(
        BACKUP_RUNS / "exp14/e1/eval_exp12.sqlite",
        want_conds={"cira_clean", "pgd_vis_eps4_cc", "gauss_sigma32_cc"},
        want_datasets={"pope", "gqa"},
    )
    db_noise = CachedDB(
        BACKUP_RUNS / "exp15/r1_noise/eval_exp12.sqlite",
        want_conds={"cira_clean", "pgd_p1", "pgd_p2", "sigma32_s1", "sigma32_s2", "sigma32_s3", "sigma32_s4"},
        want_datasets={"pope", "gqa"},
    )
    db_exp12 = CachedDB(
        BACKUP_RUNS / "exp12_20261203T170814Z/eval_exp12.sqlite",
        want_conds={"clean", "cira_clean", "cira", "pgd_vis_eps4", "gauss_sigma16", "gauss_sigma32"},
        want_datasets={"pope"},
    )

    # =========================================================================
    # E0-1 (Exploratory): CAA 255-image POPE cohort rank reversal
    # =========================================================================
    keys_255 = sorted(fetch_arm(db_caa, "pope", "caa", "fastv", "AA").keys())
    caa_d = load_cond_arms(db_caa, "pope", "caa", keys_255)
    cira_255 = load_cond_arms(db_cira43, "pope", "cira_seed43", keys_255)
    assert np.array_equal(caa_d["u"], cira_255["u"]), "U mismatch CAA vs CIRA on 255"

    pgd_names = ["pgd_vis_eps4_cc", "pgd_p1", "pgd_p2"]
    pgd_255 = [load_cond_arms(db_e1 if i == 0 else db_noise, "pope", n, keys_255) for i, n in enumerate(pgd_names)]
    sig_names = ["gauss_sigma32_cc", "sigma32_s1", "sigma32_s2", "sigma32_s3", "sigma32_s4"]
    sig_255 = [load_cond_arms(db_e1 if i == 0 else db_noise, "pope", n, keys_255) for i, n in enumerate(sig_names)]
    for d in pgd_255 + sig_255:
        assert np.array_equal(caa_d["u"], d["u"]), "U mismatch on 255"

    fr255 = ClusterFrame(keys_255, caa_d["u"])

    def summarize_single(d, fr):
        des_p, des_b, n_csf, n_inh = delta_es_vec(d["full_a"], d["aa"], d["ca"], d["ac"], fr)
        # 5-draw null-spatial delta_es
        n_pts, n_bss = [], []
        for r in range(5):
            np_r, nb_r, _, _ = delta_es_vec(d["full_a"], d["null_sp_aa"][r], d["ca"], d["null_sp_ac"][r], fr)
            n_pts.append(np_r)
            n_bss.append(nb_r)
        return {
            "delta_es_real": fr.pack(des_p, des_b),
            "delta_es_real_bs": des_b,
            "delta_es_real_pt": des_p,
            "delta_es_null_sp_5draw": fr.pack(float(np.nanmean(n_pts)), np.nanmean(np.stack(n_bss, 0), 0)),
            "n_csf": n_csf,
            "n_inh": n_inh,
            "csfr": fr.stats(d["csf"]),
            "excess_sp": fr.stats(d["excess_sp_mean"]),
            "asr_u": fr.stats(1.0 - d["full_a"]),
            "oracle_gain_u": fr.stats(d["oracle_gain"]),
        }

    def summarize_multi(ds, fr):
        des_pts, des_bss = [], []
        for d in ds:
            p, b, _, _ = delta_es_vec(d["full_a"], d["aa"], d["ca"], d["ac"], fr)
            des_pts.append(p)
            des_bss.append(b)
        des_bss = np.stack(des_bss, 0)
        rng = np.random.default_rng(SEED)
        idx = rng.integers(len(ds), size=(len(ds), BOOT))
        c = np.arange(BOOT)
        des_hier = np.nanmean(des_bss[idx, c], axis=0)

        # CSFR & Excess hierarchical
        csfr_mat = np.stack([d["csf"] for d in ds], 0)
        exc_mat = np.stack([d["excess_sp_mean"] for d in ds], 0)
        orc_mat = np.stack([d["oracle_gain"] for d in ds], 0)
        asr_mat = np.stack([1.0 - d["full_a"] for d in ds], 0)

        def hier_stat(mat):
            m, bs = fr.means(mat)
            rng2 = np.random.default_rng(SEED)
            idx2 = rng2.integers(len(ds), size=(len(ds), BOOT))
            return fr.pack(float(m.mean()), bs[idx2, np.arange(BOOT)].mean(0)), float(m.mean()), bs

        csfr_st, csfr_pt, csfr_bs = hier_stat(csfr_mat)
        exc_st, exc_pt, exc_bs = hier_stat(exc_mat)
        orc_st, _, _ = hier_stat(orc_mat)
        asr_st, _, _ = hier_stat(asr_mat)
        return {
            "delta_es_real": fr.pack(float(np.nanmean(des_pts)), des_hier),
            "delta_es_real_bs_mat": des_bss,
            "delta_es_real_pt": float(np.nanmean(des_pts)),
            "csfr": csfr_st,
            "excess_sp": exc_st,
            "asr_u": asr_st,
            "oracle_gain_u": orc_st,
            "csfr_mat": csfr_mat,
            "exc_mat": exc_mat,
        }

    s_caa = summarize_single(caa_d, fr255)
    s_cira255 = summarize_single(cira_255, fr255)
    s_pgd255 = summarize_multi(pgd_255, fr255)
    s_sig255 = summarize_multi(sig_255, fr255)

    # Paired rank-reversal differences: CIRA - CAA
    diff_des_cira_minus_caa = fr255.pack(
        s_cira255["delta_es_real_pt"] - s_caa["delta_es_real_pt"],
        s_cira255["delta_es_real_bs"] - s_caa["delta_es_real_bs"],
    )
    diff_csfr_caa_minus_cira = fr255.compare(caa_d["csf"], cira_255["csf"], resample_seeds=False)
    diff_exc_caa_minus_cira = fr255.compare(caa_d["excess_sp_mean"], cira_255["excess_sp_mean"], resample_seeds=False)

    # Also CAA - Sigma32 on Delta E_S vs Excess
    rng = np.random.default_rng(SEED)
    idx_s = rng.integers(len(sig_255), size=(len(sig_255), BOOT))
    sig_des_hier = np.nanmean(s_sig255["delta_es_real_bs_mat"][idx_s, np.arange(BOOT)], axis=0)
    diff_des_sig_minus_caa = fr255.pack(
        s_sig255["delta_es_real_pt"] - s_caa["delta_es_real_pt"],
        sig_des_hier - s_caa["delta_es_real_bs"],
    )
    diff_exc_caa_minus_sig = fr255.compare(caa_d["excess_sp_mean"], s_sig255["exc_mat"], resample_seeds=True)

    # Also CIRA - PGD on Delta E_S vs Excess
    rng_p = np.random.default_rng(SEED)
    idx_p = rng_p.integers(len(pgd_255), size=(len(pgd_255), BOOT))
    pgd_des_hier = np.nanmean(s_pgd255["delta_es_real_bs_mat"][idx_p, np.arange(BOOT)], axis=0)
    diff_des_cira_minus_pgd = fr255.pack(
        s_cira255["delta_es_real_pt"] - s_pgd255["delta_es_real_pt"],
        s_cira255["delta_es_real_bs"] - pgd_des_hier,
    )
    diff_exc_cira_minus_pgd = fr255.compare(cira_255["excess_sp_mean"], s_pgd255["exc_mat"], resample_seeds=True)

    def clean_summary(d):
        return {k: v for k, v in d.items() if not isinstance(v, np.ndarray) and not k.endswith("_bs") and not k.endswith("_pt") and not k.endswith("_mat")}

    results["e0_1_rank_reversal_exploratory"] = {
        "status": "EXPLORATORY",
        "cohort": "POPE_255_images (1530 items, U=1143)",
        "conditions": {
            "CAA": clean_summary(s_caa),
            "CIRA": clean_summary(s_cira255),
            "PGD_vis_3seeds": clean_summary(s_pgd255),
            "Gauss_sigma32_5seeds": clean_summary(s_sig255),
        },
        "pairwise_tests": {
            "CIRA_minus_CAA_on_DeltaES": diff_des_cira_minus_caa,
            "CAA_minus_CIRA_on_CSFR": diff_csfr_caa_minus_cira,
            "CAA_minus_CIRA_on_ExcessSpatial": diff_exc_caa_minus_cira,
            "Sigma32_minus_CAA_on_DeltaES": diff_des_sig_minus_caa,
            "CAA_minus_Sigma32_on_ExcessSpatial": diff_exc_caa_minus_sig,
            "CIRA_minus_PGD_on_DeltaES": diff_des_cira_minus_pgd,
            "CIRA_minus_PGD_on_ExcessSpatial": diff_exc_cira_minus_pgd,
        },
    }

    # =========================================================================
    # E0-2 (Precision vs. draws/seeds) & E0-3 (Oracle Headroom): Full POPE 300 & GQA 300
    # =========================================================================
    checklist_rows = {}
    oracle_rows = {}

    for task in ["pope", "gqa"]:
        keys_300 = sorted(fetch_arm(db_cira43, task, "cira_seed43", "fastv", "AA").keys())
        cira_300 = load_cond_arms(db_cira43, task, "cira_seed43", keys_300)
        pgd_300 = [load_cond_arms(db_e1 if i == 0 else db_noise, task, n, keys_300) for i, n in enumerate(pgd_names)]
        sig_300 = [load_cond_arms(db_e1 if i == 0 else db_noise, task, n, keys_300) for i, n in enumerate(sig_names)]
        fr300 = ClusterFrame(keys_300, cira_300["u"])

        # Null draws sweep m in {1, 2, 3, 5} for CIRA Excess (Null-Spatial)
        draw_sweep = {}
        for m in [1, 2, 3, 5]:
            widths, halfs, ests = [], [], []
            for comb in itertools.combinations(range(5), m):
                vec = np.mean([cira_300["excess_sp_draws"][r] for r in comb], axis=0)
                st = fr300.stats(vec)
                widths.append(st["width_pp"])
                halfs.append(st["half_width_pp"])
                ests.append(st["est_pp"])
            draw_sweep[str(m)] = {
                "n_subsets": len(widths),
                "mean_est_pp": float(np.mean(ests)),
                "min_est_pp": float(np.min(ests)),
                "max_est_pp": float(np.max(ests)),
                "mean_ci_width_pp": float(np.mean(widths)),
                "mean_half_width_pp": float(np.mean(halfs)),
            }

        # Noise seeds sweep s in {1, 2, 3, 5} for CIRA - sigma32 (Null-Spatial)
        seed_sweep = {}
        for s in [1, 2, 3, 5]:
            w_img, w_hier, ests, pass_cnt = [], [], [], 0
            for comb in itertools.combinations(range(5), s):
                mat = np.stack([sig_300[i]["excess_sp_mean"] for i in comb], axis=0)
                st_img = fr300.compare(cira_300["excess_sp_mean"], mat, resample_seeds=False)
                st_hier = fr300.compare(cira_300["excess_sp_mean"], mat, resample_seeds=True) if s > 1 else st_img
                w_img.append(st_img["width_pp"])
                w_hier.append(st_hier["width_pp"])
                ests.append(st_hier["est_pp"])
                if st_hier["lo_pp"] > 0:
                    pass_cnt += 1
            seed_sweep[str(s)] = {
                "n_subsets": len(ests),
                "mean_est_pp": float(np.mean(ests)),
                "min_est_pp": float(np.min(ests)),
                "max_est_pp": float(np.max(ests)),
                "mean_ci_width_img_pp": float(np.mean(w_img)),
                "mean_ci_width_hier_pp": float(np.mean(w_hier)),
                "mean_half_width_hier_pp": float(np.mean(w_hier) / 2.0),
                "ci_gt0_frac": float(pass_cnt / len(ests)),
            }

        checklist_rows[task] = {
            "U": fr300.U,
            "n_images": fr300.n_images,
            "cira_null_spatial_draws_sweep": draw_sweep,
            "cira_minus_sigma32_seed_sweep": seed_sweep,
        }

        # Oracle headroom on U and on full cohort
        fr_all = ClusterFrame(keys_300, np.ones(len(keys_300), dtype=bool))
        oracle_rows[f"{task}_300"] = {
            "CIRA_on_U": {
                "A_AA_pct": float(cira_300["aa"][cira_300["u"]].mean() * 100),
                "A_CA_pct": float(cira_300["ca"][cira_300["u"]].mean() * 100),
                "A_AC_pct": float(cira_300["ac"][cira_300["u"]].mean() * 100),
                "oracle_recovery_A_CA_minus_A_AA": fr300.stats(cira_300["oracle_gain"]),
                "csfr_real": fr300.stats(cira_300["csf"]),
                "excess_spatial": fr300.stats(cira_300["excess_sp_mean"]),
            },
            "CIRA_on_ALL": {
                "A_CC_pct": float(cira_300["cc"].mean() * 100),
                "A_AA_pct": float(cira_300["aa"].mean() * 100),
                "A_CA_pct": float(cira_300["ca"].mean() * 100),
                "oracle_recovery_A_CA_minus_A_AA": fr_all.stats(cira_300["oracle_gain"]),
            },
            "PGD_3seeds_on_U": {
                "oracle_recovery_A_CA_minus_A_AA": fr300.compare(
                    np.stack([d["ca"] for d in pgd_300], 0),
                    np.stack([d["aa"] for d in pgd_300], 0),
                    resample_seeds=True,
                ),
            },
            "Sigma32_5seeds_on_U": {
                "oracle_recovery_A_CA_minus_A_AA": fr300.compare(
                    np.stack([d["ca"] for d in sig_300], 0),
                    np.stack([d["aa"] for d in sig_300], 0),
                    resample_seeds=True,
                ),
            },
        }

    # CAA oracle headroom on 255 POPE
    fr255_all = ClusterFrame(keys_255, np.ones(len(keys_255), dtype=bool))
    oracle_rows["pope_255_CAA"] = {
        "CAA_on_U": {
            "A_AA_pct": float(caa_d["aa"][caa_d["u"]].mean() * 100),
            "A_CA_pct": float(caa_d["ca"][caa_d["u"]].mean() * 100),
            "A_AC_pct": float(caa_d["ac"][caa_d["u"]].mean() * 100),
            "oracle_recovery_A_CA_minus_A_AA": fr255.stats(caa_d["oracle_gain"]),
            "csfr_real": fr255.stats(caa_d["csf"]),
            "excess_spatial": fr255.stats(caa_d["excess_sp_mean"]),
        },
        "CAA_on_ALL": {
            "A_CC_pct": float(caa_d["cc"].mean() * 100),
            "A_AA_pct": float(caa_d["aa"].mean() * 100),
            "A_CA_pct": float(caa_d["ca"].mean() * 100),
            "oracle_recovery_A_CA_minus_A_AA": fr255_all.stats(caa_d["oracle_gain"]),
        },
    }

    # Also CAA null draw sweep on 255
    caa_draw_sweep = {}
    for m in [1, 2, 3, 5]:
        widths, halfs = [], []
        for comb in itertools.combinations(range(5), m):
            vec = np.mean([caa_d["excess_sp_draws"][r] for r in comb], axis=0)
            st = fr255.stats(vec)
            widths.append(st["width_pp"])
            halfs.append(st["half_width_pp"])
        caa_draw_sweep[str(m)] = {
            "mean_ci_width_pp": float(np.mean(widths)),
            "mean_half_width_pp": float(np.mean(halfs)),
        }
    checklist_rows["pope_255_caa_draws"] = caa_draw_sweep

    results["e0_2_checklist_precision"] = checklist_rows
    results["e0_3_oracle_selection_headroom"] = oracle_rows

    # =========================================================================
    # E0-4 (Exploratory): VTC-AUDIT 12-setup Delta E_S + E1 design summary
    # =========================================================================
    vtc_rows = []
    vtc_e1_design = {}
    for seed in [42, 2026]:
        for model_dir in ["internvl3_5_8b", "llava_onevision_2_8b", "qwen3_5_9b"]:
            pq = VTC_RUNS / f"seed_{seed}" / model_dir / "results.parquet"
            df = pd.read_parquet(pq)
            # Clean full and shifted full
            full_clean = df[(df["method"] == "full") & (df["shift_key"] == "clean")].set_index("uid")["full_credit"].astype(float)
            full_shift = df[(df["method"] == "full") & (df["shift_key"] != "clean")].set_index(["uid", "shift_key"])["full_credit"].astype(float)

            for method in ["apet", "divprune"]:
                sub = df[df["method"] == method]
                # Clean compressed (support_mode == 'clean' on shift_key == 'clean')
                cc_s = sub[(sub["shift_key"] == "clean") & (sub["support_mode"] == "clean")].set_index("uid")["full_credit"].astype(float)
                # Shifted arms: check support_mode values
                sh = sub[sub["shift_key"] != "clean"]
                modes = sorted(sh["support_mode"].unique().tolist())
                # Expected modes: 'dynamic' (AA), 'frozen' (CA), and clean_features+shifted_support ('clean_with_shifted' or similar)
                # Let's pivot on (uid, shift_key, support_mode)
                piv = sh.pivot(index=["uid", "shift_key"], columns="support_mode", values="full_credit").astype(float)
                meta = sh[sh["support_mode"] == "dynamic"].set_index(["uid", "shift_key"])[["bench", "cluster_id", "n_visual_tokens", "k", "support_jaccard", "selected", "clean_selected"]]

                # Identify AC column name dynamically
                ac_candidates = [c for c in piv.columns if c not in ("dynamic", "frozen", "clean", "full")]
                ac_col = ac_candidates[0] if ac_candidates else None

                # Align indices
                idx = piv.index
                uids = idx.get_level_values(0)
                fc_v = full_clean.reindex(uids).values
                cc_v = cc_s.reindex(uids).values
                fa_v = full_shift.reindex(idx).values
                aa_v = piv["dynamic"].values
                ca_v = piv["frozen"].values
                ac_v = piv[ac_col].values if ac_col else np.full(len(idx), np.nan)
                clusters = meta.reindex(idx)["cluster_id"].astype(str).tolist()
                u_mask = (fc_v == 1.0) & (cc_v == 1.0)

                fr_v = ClusterFrame([f"{u}|{s}" for u, s in idx], u_mask, cluster_ids=clusters)
                des_p, des_b, n_csf, n_inh = delta_es_vec(fa_v, aa_v, ca_v, ac_v, fr_v)
                des_st = fr_v.pack(des_p, des_b)

                # Dynamic - Frozen failure rate on VTC-AUDIT eligible set (full_clean=1, comp_clean=1, full_shift=1)
                elig_vtc = u_mask & (fa_v == 1.0)
                fail_dyn = 1.0 - aa_v
                fail_froz = 1.0 - ca_v
                fr_elig = ClusterFrame([f"{u}|{s}" for u, s in idx], elig_vtc, cluster_ids=clusters)
                dyn_minus_froz_elig = fr_elig.stats(fail_dyn - fail_froz)

                # Also task-averaged dynamic - frozen on VTC-AUDIT eligible set
                benches = meta.reindex(idx)["bench"].values
                task_diffs = {}
                for bname in sorted(np.unique(benches)):
                    bm = elig_vtc & (benches == bname)
                    task_diffs[bname] = {
                        "n_elig": int(bm.sum()),
                        "fail_dyn_pct": float(fail_dyn[bm].mean() * 100),
                        "fail_froz_pct": float(fail_froz[bm].mean() * 100),
                        "diff_pp": float((fail_dyn[bm] - fail_froz[bm]).mean() * 100),
                    }

                vtc_rows.append({
                    "seed": seed,
                    "model": model_dir,
                    "method": method,
                    "support_modes": modes,
                    "ac_col": ac_col,
                    "n_pairs": int(len(idx)),
                    "U": int(u_mask.sum()),
                    "n_elig_vtc": int(elig_vtc.sum()),
                    "n_csf": n_csf,
                    "n_inh": n_inh,
                    "delta_es": des_st,
                    "dyn_minus_froz_on_elig": dyn_minus_froz_elig,
                })

                if seed == 42 and method == "divprune":
                    # Compute swap fraction d/k on elig_vtc
                    m_sub = meta.reindex(idx).loc[elig_vtc]
                    swap_fracs = []
                    for sel_s, cln_s, kv in zip(m_sub["selected"], m_sub["clean_selected"], m_sub["k"]):
                        if sel_s and cln_s and kv > 0:
                            s1 = set(json.loads(sel_s))
                            s0 = set(json.loads(cln_s))
                            swap_fracs.append((len(s0 - s1)) / float(kv))
                    vtc_e1_design[model_dir] = {
                        "n_total_shifted_rows": int(len(idx)),
                        "U_clean_eligible": int(u_mask.sum()),
                        "n_elig_full_shift_correct": int(elig_vtc.sum()),
                        "mean_swap_frac_pct": float(np.mean(swap_fracs) * 100) if swap_fracs else None,
                        "median_swap_frac_pct": float(np.median(swap_fracs) * 100) if swap_fracs else None,
                        "n_nonzero_swap": int(sum(1 for x in swap_fracs if x > 0)),
                        "dyn_minus_froz_overall": dyn_minus_froz_elig,
                        "per_task": task_diffs,
                        "task_mean_diff_pp": float(np.mean([v["diff_pp"] for v in task_diffs.values()])),
                    }

    results["e0_4_vtcaudit_exploratory"] = {
        "status": "EXPLORATORY",
        "twelve_setups": vtc_rows,
        "e1_seed42_divprune_summary": vtc_e1_design,
    }

    # =========================================================================
    # E0-5 (Exp12 POPE): Why fixed_random outperforms FastV
    # =========================================================================
    exp12_diag = {}
    for cond in ["clean", "cira_clean", "cira", "pgd_vis_eps4", "gauss_sigma16", "gauss_sigma32"]:
        row_info = {}
        for method in ["full", "fastv", "fixed_random", "visionzip"]:
            arm_d = fetch_arm(db_exp12, "pope", cond, method, "orig")
            if not arm_d:
                continue
            keys_m = sorted(arm_d.keys())
            corr = np.asarray([arm_d[k]["correct"] for k in keys_m], dtype=float)
            preds = [str(arm_d[k].get("pred", "")).lower() for k in keys_m]
            labels = [str(arm_d[k].get("label", "")).lower() for k in keys_m]
            scores = np.asarray([float(arm_d[k].get("score", np.nan)) for k in keys_m], dtype=float)
            yes_idx = np.asarray([l == "yes" for l in labels], dtype=bool)
            no_idx = np.asarray([l == "no" for l in labels], dtype=bool)
            pred_yes = np.asarray([p == "yes" for p in preds], dtype=bool)
            row_info[method] = {
                "n_items": len(keys_m),
                "acc_pct": float(corr.mean() * 100),
                "yes_recall_pct": float(corr[yes_idx].mean() * 100) if yes_idx.any() else None,
                "no_recall_pct": float(corr[no_idx].mean() * 100) if no_idx.any() else None,
                "pred_yes_rate_pct": float(pred_yes.mean() * 100),
                "gt_yes_rate_pct": float(yes_idx.mean() * 100),
                "mean_margin_score": float(np.nanmean(scores)),
                "mean_abs_margin": float(np.nanmean(np.abs(scores))),
            }
        if row_info:
            # Paired comparison fixed_random - fastv if both exist on same keys
            if "fastv" in row_info and "fixed_random" in row_info:
                a_fv = fetch_arm(db_exp12, "pope", cond, "fastv", "orig")
                a_fr = fetch_arm(db_exp12, "pope", cond, "fixed_random", "orig")
                common = sorted(set(a_fv.keys()) & set(a_fr.keys()))
                if common:
                    c_fv = np.asarray([a_fv[k]["correct"] for k in common], dtype=float)
                    c_fr = np.asarray([a_fr[k]["correct"] for k in common], dtype=float)
                    fr_c = ClusterFrame(common, np.ones(len(common), dtype=bool))
                    row_info["fixed_random_minus_fastv_paired"] = fr_c.stats(c_fr - c_fv)
                    # Disagreement breakdown by GT label
                    labels_c = [str(a_fv[k].get("label", "")).lower() for k in common]
                    yes_c = np.asarray([l == "yes" for l in labels_c], dtype=bool)
                    no_c = np.asarray([l == "no" for l in labels_c], dtype=bool)
                    row_info["paired_n_common"] = len(common)
                    row_info["fr_wins_fv_loses_on_yes"] = int(((c_fr == 1) & (c_fv == 0) & yes_c).sum())
                    row_info["fr_wins_fv_loses_on_no"] = int(((c_fr == 1) & (c_fv == 0) & no_c).sum())
                    row_info["fv_wins_fr_loses_on_yes"] = int(((c_fv == 1) & (c_fr == 0) & yes_c).sum())
                    row_info["fv_wins_fr_loses_on_no"] = int(((c_fv == 1) & (c_fr == 0) & no_c).sum())
            exp12_diag[cond] = row_info

    results["e0_5_exp12_fixed_random_vs_fastv"] = exp12_diag

    # CachedDB connections already closed after single-pass load

    # Save JSON
    out_json = OUT_DIR / "metrics_e0_cpu.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Print crisp summary
    print("=== E0-1 (EXPLORATORY) POPE 255-IMAGE RANK REVERSAL ===")
    for k, v in results["e0_1_rank_reversal_exploratory"]["conditions"].items():
        print(f"  {k:22s} | DeltaES={v['delta_es_real']['est_pp']:+6.2f} [{v['delta_es_real']['lo_pp']:+6.2f},{v['delta_es_real']['hi_pp']:+6.2f}]"
              f" | CSFR={v['csfr']['est_pp']:5.2f} | Excess={v['excess_sp']['est_pp']:+6.2f} [{v['excess_sp']['lo_pp']:+6.2f},{v['excess_sp']['hi_pp']:+6.2f}]")
    print("  Pairwise:")
    for k, v in results["e0_1_rank_reversal_exploratory"]["pairwise_tests"].items():
        print(f"    {k:36s}: {v['est_pp']:+6.2f} [{v['lo_pp']:+6.2f}, {v['hi_pp']:+6.2f}]")

    print("\n=== E0-2 PRECISION VS. DRAWS/SEEDS (CI WIDTH pp) ===")
    for task in ["pope", "gqa"]:
        print(f"  [{task.upper()}] Null-Spatial draws (CIRA):")
        for m, st in checklist_rows[task]["cira_null_spatial_draws_sweep"].items():
            print(f"    m={m}: est={st['mean_est_pp']:+.2f} (range {st['min_est_pp']:+.2f}..{st['max_est_pp']:+.2f}), CI_width={st['mean_ci_width_pp']:.2f}, half={st['mean_half_width_pp']:.2f}")
        print(f"  [{task.upper()}] Noise seeds (CIRA - sigma32):")
        for s, st in checklist_rows[task]["cira_minus_sigma32_seed_sweep"].items():
            print(f"    s={s}: est={st['mean_est_pp']:+.2f} (range {st['min_est_pp']:+.2f}..{st['max_est_pp']:+.2f}), hier_width={st['mean_ci_width_hier_pp']:.2f}, half={st['mean_half_width_hier_pp']:.2f}, ci>0={st['ci_gt0_frac']*100:.0f}%")

    print("\n=== E0-3 ORACLE SELECTION RESTORATION HEADROOM (A_CA - A_AA) ===")
    for k, v in oracle_rows.items():
        print(f"  [{k}]")
        for subk, subv in v.items():
            if "oracle_recovery_A_CA_minus_A_AA" in subv:
                st = subv["oracle_recovery_A_CA_minus_A_AA"]
                print(f"    {subk:22s}: {st['est_pp']:+6.2f} [{st['lo_pp']:+6.2f}, {st['hi_pp']:+6.2f}] pp")

    print("\n=== E0-4 (EXPLORATORY) VTC-AUDIT 12-SETUP DELTA E_S & E1 DESIGN ===")
    for r in vtc_rows:
        st = r["delta_es"]
        print(f"  seed={r['seed']} {r['model']:21s} {r['method']:8s} | U={r['U']:5d} csf={r['n_csf']:4d} inh={r['n_inh']:3d} | DeltaES={st['est_pp']:+6.2f} [{st['lo_pp']:+6.2f},{st['hi_pp']:+6.2f}] | dyn-froz={r['dyn_minus_froz_on_elig']['est_pp']:+5.2f}")
    print("  E1 Seed-42 DivPrune summary:")
    for m, d in vtc_e1_design.items():
        print(f"    {m:21s}: elig={d['n_elig_full_shift_correct']}, swap={d['mean_swap_frac_pct']:.1f}%, overall_diff={d['dyn_minus_froz_overall']['est_pp']:+.2f} [{d['dyn_minus_froz_overall']['lo_pp']:+.2f},{d['dyn_minus_froz_overall']['hi_pp']:+.2f}], task_mean={d['task_mean_diff_pp']:+.2f}")

    print("\n=== E0-5 EXP12 FIXED_RANDOM vs FASTV (POPE) ===")
    for cond, d in exp12_diag.items():
        print(f"  [{cond}]")
        for m in ["full", "fastv", "fixed_random", "visionzip"]:
            if m in d:
                r = d[m]
                print(f"    {m:13s}: n={r['n_items']} acc={r['acc_pct']:.2f}% (yes={r['yes_recall_pct']:.2f}%, no={r['no_recall_pct']:.2f}%, pred_yes={r['pred_yes_rate_pct']:.2f}%, mean_score={r['mean_margin_score']:+.2f})")
        if "fixed_random_minus_fastv_paired" in d:
            st = d["fixed_random_minus_fastv_paired"]
            print(f"    paired(FR-FV): {st['est_pp']:+.2f} [{st['lo_pp']:+.2f}, {st['hi_pp']:+.2f}] pp | FR>FV(yes/no)={d['fr_wins_fv_loses_on_yes']}/{d['fr_wins_fv_loses_on_no']} vs FV>FR(yes/no)={d['fv_wins_fr_loses_on_yes']}/{d['fv_wins_fr_loses_on_no']}")

    print(f"\nSaved: {out_json}")


if __name__ == "__main__":
    run_e0()
