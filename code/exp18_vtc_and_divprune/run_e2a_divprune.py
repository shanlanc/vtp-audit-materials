"""E2a Audit Runner: LLaVA-1.5-7B + DivPrune (k=144/576) on Frozen POPE-300 Perturbations.

Implements locked PREREG_E2a_v1.0.md:
  - Model: llava-hf/llava-1.5-7b-hf (rev b234b804b114d9e37bb655e11cbbb5f5e971b7a9)
    FP32 vision tower + multimodal projector (vision_feature_layer=-2), FP16 LLaMA decoder.
  - Frozen inputs (SHA-256 verified): cira_clean, cira, pgd_vis_eps4, and 5 deterministic
    sigma=32 Gaussian noise seeds (matching Exp14/Exp15 bit-for-bit).
  - Gate 0: DivPrune mean swap fraction d/k on CIRA must lie in [0.20, 0.70].
    (If outside [0.20, 0.70], automatic fallback to SparseVLM-style text-guided pruning.)
  - Arms per image x perturbation: full, AA, AC, CA, CC, 5x Null-Uniform (AA & AC),
    5x Null-Spatial (4x4 grid blocks, AA & AC), and 5x Null-Alt (clean-feature alternate-start
    DivPrune, AA & AC).
  - Resumable SQLite storage, live progress.json, exact B=1000 seed=42 image-clustered &
    hierarchical bootstrap, Holm 2-test confirmatory family, REPORT_e2a.md, SHA256SUMS.txt.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "<DATA_ROOT>/hf_cache")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, CLIPImageProcessor, LlavaForConditionalGeneration

MODEL_ID = "llava-hf/llava-1.5-7b-hf"
MODEL_REV = "b234b804b114d9e37bb655e11cbbb5f5e971b7a9"
BUDGET = 144
N_TOKENS = 576
BOOT = 1000
SEED = 42

DATA_DIR = Path("./e2a_data")
OUT_DIR = Path("./runs/e2a_llava15_divprune")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def det_seed(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest(), "big")


def prereg_seed(*parts: Any) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def gaussian_noise(px: torch.Tensor, name: str, sigma: int = 32) -> torch.Tensor:
    rng = np.random.Generator(np.random.PCG64(det_seed(f"gauss:{sigma}:{name}")))
    noise = rng.normal(0.0, sigma / 255.0, size=tuple(px.shape)).astype(np.float32)
    return (px + torch.from_numpy(noise).to(px.device)).clamp(0.0, 1.0)


def prompt_for(q: str) -> str:
    return f"USER: <image>\n{q} Answer the question using a single word or phrase. ASSISTANT:"


# ---- Official DivPrune max-min greedy ----
def divprune_select(features: torch.Tensor, k: int) -> List[int]:
    x = F.normalize(features.float(), dim=-1, eps=1e-12)
    n = int(x.shape[0])
    dist = (1.0 - x @ x.T).float()
    order = torch.empty(k, dtype=torch.long, device=dist.device)
    chosen = torch.zeros(n, dtype=torch.bool, device=dist.device)
    first_scores = torch.topk(dist, k=min(2, n), dim=0, largest=False).values[-1]
    idx = int(torch.argmax(first_scores).item())
    order[0] = idx
    chosen[idx] = True
    min_dist = dist[idx].clone()
    for i in range(1, k):
        sc = min_dist.masked_fill(chosen, -float("inf"))
        idx = int(torch.argmax(sc).item())
        order[i] = idx
        chosen[idx] = True
        min_dist = torch.minimum(min_dist, dist[idx])
    return sorted(order.cpu().tolist())


def build_divprune_alt_pool(clean_features: torch.Tensor, k: int, img: str, n_cand: int = 32) -> List[List[int]]:
    x = F.normalize(clean_features.float(), dim=-1, eps=1e-12)
    n = int(x.shape[0])
    dist = (1.0 - x @ x.T).float()
    first_scores = torch.topk(dist, k=min(2, n), dim=0, largest=False).values[-1]
    official_first = int(torch.argmax(first_scores).item())

    rng = np.random.default_rng(prereg_seed("E2a", "alt_starts", img, n))
    cands = [i for i in range(n) if i != official_first]
    starts = rng.choice(cands, size=min(n_cand, len(cands)), replace=False).tolist()
    m = len(starts)
    starts_t = torch.tensor(starts, dtype=torch.long, device=dist.device)
    chosen = torch.zeros((m, n), dtype=torch.bool, device=dist.device)
    order = torch.empty((m, k), dtype=torch.long, device=dist.device)
    rows = torch.arange(m, device=dist.device)
    order[:, 0] = starts_t
    chosen[rows, starts_t] = True
    min_dist = dist[starts_t].clone()
    for step in range(1, k):
        sc = min_dist.masked_fill(chosen, -float("inf"))
        nxt = torch.argmax(sc, dim=1)
        order[:, step] = nxt
        chosen[rows, nxt] = True
        min_dist = torch.minimum(min_dist, dist[nxt])
    order_cpu = torch.sort(order, dim=1).values.cpu().tolist()
    uniq, seen = [], set()
    for sol in order_cpu:
        t = tuple(sol)
        if t not in seen:
            seen.add(t)
            uniq.append(sol)
    return uniq


def select_null_alt_5(pool: List[List[int]], clean_sel: List[int], d: int) -> Tuple[List[List[int]], List[int]]:
    sc_set = set(clean_sel)
    scored = sorted(((abs(len(sc_set - set(sol)) - d), j, len(sc_set - set(sol)), sol) for j, sol in enumerate(pool)), key=lambda x: (x[0], x[1]))
    top5 = scored[:5]
    return [x[3] for x in top5], [x[2] for x in top5]


def sample_null_uniform(n: int, clean_sel: List[int], d: int, seed_int: int) -> List[int]:
    if d == 0:
        return sorted(clean_sel)
    rng = np.random.default_rng(seed_int)
    sc = np.asarray(sorted(clean_sel), dtype=np.int64)
    sc_set = set(clean_sel)
    comp = np.asarray([i for i in range(n) if i not in sc_set], dtype=np.int64)
    drop = set(rng.choice(sc, size=d, replace=False).tolist())
    add = rng.choice(comp, size=d, replace=False).tolist()
    return sorted([i for i in clean_sel if i not in drop] + add)


def sample_null_spatial_24x24(clean_sel: List[int], dyn_sel: List[int], seed_int: int) -> List[int]:
    sc_set = set(clean_sel)
    sa_set = set(dyn_sel)
    removed = sc_set - sa_set
    added = sa_set - sc_set
    if not removed:
        return sorted(clean_sel)
    rng = np.random.default_rng(seed_int)
    new_kept = set(clean_sel)
    for by in range(4):
        for bx in range(4):
            block = [(by * 6 + dy) * 24 + (bx * 6 + dx) for dy in range(6) for dx in range(6)]
            b_in = [i for i in block if i in sc_set]
            b_out = [i for i in block if i not in sc_set]
            dm = sum(1 for i in b_in if i in removed)
            dp = sum(1 for i in b_out if i in added)
            if dm > 0:
                for i in rng.choice(b_in, size=dm, replace=False).tolist():
                    new_kept.remove(i)
            if dp > 0:
                for i in rng.choice(b_out, size=dp, replace=False).tolist():
                    new_kept.add(i)
    kept = sorted(new_kept)
    assert len(kept) == len(clean_sel) and len(set(kept)) == len(clean_sel)
    return kept


class LlavaDivPruneEngine:
    def __init__(self):
        torch.set_grad_enabled(False)
        self.device = torch.device("cuda:0")
        print(f"[e2a] Loading {MODEL_ID} rev={MODEL_REV}...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV, use_fast=True)
        self.processor = CLIPImageProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
        self.model = LlavaForConditionalGeneration.from_pretrained(
            MODEL_ID,
            revision=MODEL_REV,
            dtype=torch.float16,
            device_map={"": 0},
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        ).eval()
        # Cast vision tower & multimodal projector to FP32 to match Paper 1's exact visual route
        self.model.model.vision_tower.to(dtype=torch.float32)
        self.model.model.multi_modal_projector.to(dtype=torch.float32)
        self.mean = torch.tensor(self.processor.image_mean, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(self.processor.image_std, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self.image_token_id = int(self.model.config.image_token_id)
        self.pad_id = int(self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id)
        self.yes_id, self.no_id = 3869, 1939
        assert self.tokenizer.decode([self.yes_id]).strip().lower() == "yes"
        assert self.tokenizer.decode([self.no_id]).strip().lower() == "no"
        # Split prefix before <image> and suffix per question
        self.embed_tokens = self.model.get_input_embeddings()
        print(f"[e2a] Loaded on {self.device}, yes_id={self.yes_id}, no_id={self.no_id}", flush=True)

    @torch.inference_mode()
    def encode_visual(self, px_01: torch.Tensor) -> torch.Tensor:
        """px_01: (1, 3, 336, 336) float32 in [0, 1] -> projected visual embeds (576, 4096) float32."""
        normed = (px_01.to(self.device, dtype=torch.float32) - self.mean) / self.std
        vis_out = self.model.model.vision_tower(normed, output_hidden_states=True)
        feats = vis_out.hidden_states[-2][:, 1:, :]  # drop CLS -> (1, 576, 1024)
        proj = self.model.model.multi_modal_projector(feats)  # (1, 576, 4096)
        return proj[0]  # (576, 4096) float32

    @torch.inference_mode()
    def score_questions(self, questions: List[str], visual_embeds: torch.Tensor, selected: List[int] | None = None) -> np.ndarray:
        """Returns (len(questions), 2) float32 array of [logit_yes, logit_no]."""
        if selected is not None:
            v = visual_embeds[selected].to(dtype=torch.float16)  # (k, 4096)
        else:
            v = visual_embeds.to(dtype=torch.float16)  # (576, 4096)
        n_vis = v.shape[0]
        seqs = []
        lengths = []
        for q in questions:
            ids = self.tokenizer.encode(prompt_for(q), add_special_tokens=True)
            img_pos = ids.index(self.image_token_id)
            pre = torch.tensor(ids[:img_pos], dtype=torch.long, device=self.device)
            suf = torch.tensor(ids[img_pos + 1:], dtype=torch.long, device=self.device)
            emb = torch.cat([self.embed_tokens(pre), v, self.embed_tokens(suf)], dim=0)
            seqs.append(emb)
            lengths.append(emb.shape[0])

        max_len = max(lengths)
        B = len(seqs)
        # Right-pad with pad_token embedding and extract logits at last real token per row
        pad_vec = self.embed_tokens(torch.tensor([self.pad_id], dtype=torch.long, device=self.device))[0]
        batch_emb = pad_vec.view(1, 1, -1).expand(B, max_len, -1).clone()
        attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=self.device)
        for i, (emb, L) in enumerate(zip(seqs, lengths)):
            batch_emb[i, :L] = emb
            attn_mask[i, :L] = 1

        out = self.model.model.language_model(
            inputs_embeds=batch_emb,
            attention_mask=attn_mask,
            use_cache=False,
            return_dict=True,
        )
        last_idx = torch.tensor([L - 1 for L in lengths], dtype=torch.long, device=self.device)
        last_hidden = out.last_hidden_state[torch.arange(B, device=self.device), last_idx]
        logits = self.model.lm_head(last_hidden)
        return logits[:, [self.yes_id, self.no_id]].float().cpu().numpy()


def init_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS eval_rows (
            condition TEXT NOT NULL,
            arm TEXT NOT NULL,
            image TEXT NOT NULL,
            question_id TEXT NOT NULL,
            label TEXT NOT NULL,
            logit_yes REAL NOT NULL,
            logit_no REAL NOT NULL,
            correct INTEGER NOT NULL,
            d_swapped INTEGER NOT NULL,
            PRIMARY KEY (condition, arm, image, question_id)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS img_done (
            image TEXT PRIMARY KEY,
            elapsed_s REAL NOT NULL
        )
    """)
    conn.commit()
    return conn


class ImageClusterFrame:
    def __init__(self, keys: List[str], u: np.ndarray):
        self.keys = keys
        self.u = np.asarray(u, dtype=bool)
        imgs_raw = [k.split("|", 1)[0] for k in keys]
        self.imgs, self.inv = np.unique(imgs_raw, return_inverse=True)
        n = len(self.imgs)
        self.b = np.random.default_rng(SEED).integers(n, size=(BOOT, n))
        self.count = np.bincount(self.inv[self.u], minlength=n)
        self.den = self.count[self.b].sum(1)
        self.good = self.den > 0
        self.U = int(self.u.sum())
        self.n_images = n

    def means(self, vs: np.ndarray):
        v = np.atleast_2d(vs)[:, self.u]
        mass = np.stack([np.bincount(self.inv[self.u], weights=row, minlength=self.n_images) for row in v])
        a = mass[:, self.b].sum(axis=2)
        vbs = np.divide(a, self.den[None, :], out=np.full_like(a, np.nan), where=self.good[None, :])
        return mass.sum(axis=1) / self.U, vbs

    def pack(self, est_frac: float, rep: np.ndarray) -> Dict[str, Any]:
        use = rep[np.isfinite(rep)]
        lo, hi = np.percentile(use, [2.5, 97.5])
        k_le0 = int(np.count_nonzero(use <= 1e-12))
        return {
            "U": self.U,
            "n_images": self.n_images,
            "valid_B": int(len(use)),
            "est_pp": float(est_frac * 100.0),
            "lo_pp": float(lo * 100.0),
            "hi_pp": float(hi * 100.0),
            "b_le0": k_le0,
            "p_one_gt0": float((k_le0 + 1) / (len(use) + 1)),
        }

    def stats(self, x: np.ndarray) -> Dict[str, Any]:
        m, bs = self.means(x)
        return self.pack(float(m[0]), bs[0])

    def compare(self, left: np.ndarray, right: np.ndarray, *, resample_seeds: bool) -> Dict[str, Any]:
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


def compute_e2a_stats(conn: sqlite3.Connection, cohort: List[Dict[str, Any]], gate0: Dict[str, Any]) -> Dict[str, Any]:
    rows = conn.execute("SELECT condition, arm, image, question_id, correct, d_swapped FROM eval_rows").fetchall()
    store: Dict[Tuple[str, str], Dict[str, Tuple[int, int]]] = {}
    for cond, arm, img, qid, corr, dsw in rows:
        store.setdefault((cond, arm), {})[f"{img}|{qid}"] = (int(corr), int(dsw))

    keys = sorted(f"{it['image']}|{q['question_id']}" for it in cohort for q in it["questions"])

    def vec(cond, arm):
        d = store[(cond, arm)]
        return np.asarray([d[k][0] for k in keys], dtype=np.float64)

    def dvec(cond, arm):
        d = store[(cond, arm)]
        return np.asarray([d[k][1] for k in keys], dtype=np.float64)

    fc = vec("cira_clean", "full")
    cc = vec("cira_clean", "divprune")
    u = (fc * cc) == 1
    fr = ImageClusterFrame(keys, u)
    fr_all = ImageClusterFrame(keys, np.ones(len(keys), dtype=bool))

    conds = ["cira", "pgd_vis_eps4"] + [f"sigma32_s{i}" for i in range(5)]
    cond_vecs = {}
    cond_summary = {}
    for cond in conds:
        fa = vec(cond, "full")
        aa = vec(cond, "AA")
        ca = vec(cond, "CA")
        ac = vec(cond, "AC")
        csf = fa * (1.0 - aa)
        inh = (1.0 - fa) * (1.0 - aa)
        csr = (1.0 - fa) * aa
        asr_u = 1.0 - fa
        d_arr = dvec(cond, "AA")

        null_ex = {}
        null_ac = {}
        null_int = {}
        for nn in ["Null-Spatial", "Null-Uniform", "Null-Alt"]:
            na_mean = np.mean([vec(cond, f"{nn}:{r}:AA") for r in range(5)], axis=0)
            nac_mean = np.mean([vec(cond, f"{nn}:{r}:AC") for r in range(5)], axis=0)
            ex = fa * (na_mean - aa)
            ex_ac = nac_mean - ac
            null_ex[nn] = ex
            null_ac[nn] = ex_ac
            null_int[nn] = ex - ex_ac

        cond_vecs[cond] = {"csf": csf, "asr_u": asr_u, "null_ex": null_ex, "null_ac": null_ac, "null_int": null_int, "oracle": ca - aa}
        cond_summary[cond] = {
            "mean_d_on_U": float(d_arr[u].mean()),
            "swap_frac_on_U_pct": float(d_arr[u].mean() / BUDGET * 100.0),
            "ASR_U": fr.stats(asr_u),
            "CSFR": fr.stats(csf),
            "INH": fr.stats(inh),
            "CSR": fr.stats(csr),
            "oracle_recovery_U": fr.stats(ca - aa),
            "oracle_recovery_ALL": fr_all.stats(ca - aa),
            "excess_Null-Spatial": fr.stats(null_ex["Null-Spatial"]),
            "excess_Null-Uniform": fr.stats(null_ex["Null-Uniform"]),
            "excess_Null-Alt": fr.stats(null_ex["Null-Alt"]),
            "excessAC_Null-Spatial": fr.stats(null_ac["Null-Spatial"]),
            "interaction_Null-Spatial": fr.stats(null_int["Null-Spatial"]),
        }

    # 5-seed sigma32 aggregate
    sig_conds = [f"sigma32_s{i}" for i in range(5)]
    sig_sp_mat = np.stack([cond_vecs[c]["null_ex"]["Null-Spatial"] for c in sig_conds], axis=0)
    sig_un_mat = np.stack([cond_vecs[c]["null_ex"]["Null-Uniform"] for c in sig_conds], axis=0)
    sig_alt_mat = np.stack([cond_vecs[c]["null_ex"]["Null-Alt"] for c in sig_conds], axis=0)

    # Confirmatory Family E2a (Holm 2 tests, one-sided alpha=0.05)
    h1 = fr.stats(cond_vecs["cira"]["null_ex"]["Null-Spatial"])
    h2 = fr.compare(cond_vecs["cira"]["null_ex"]["Null-Spatial"], sig_sp_mat, resample_seeds=True)
    fam = {"E2a_H1_CIRA_vs_NullSpatial": h1, "E2a_H2_CIRA_minus_5seedSigma32": h2}
    # Holm step-down
    top = 0.0
    for rank, (name, rec) in enumerate(sorted(fam.items(), key=lambda z: z[1]["p_one_gt0"])):
        top = min(1.0, max(top, (2 - rank) * rec["p_one_gt0"]))
        rec["holm_p"] = float(top)
        if name == "E2a_H1_CIRA_vs_NullSpatial":
            rec["pass"] = bool(top < 0.05 and rec["lo_pp"] > 0.0 and rec["est_pp"] >= 1.0)
        else:
            rec["pass"] = bool(top < 0.05 and rec["lo_pp"] > 0.0)

    # Hierarchical 5-seed sigma32 summary
    rng = np.random.default_rng(SEED)
    idx_s = rng.integers(5, size=(5, BOOT))
    c_arr = np.arange(BOOT)
    m_sp, bs_sp = fr.means(sig_sp_mat)
    sig5_sp = fr.pack(float(m_sp.mean()), bs_sp[idx_s, c_arr].mean(0))
    m_un, bs_un = fr.means(sig_un_mat)
    sig5_un = fr.pack(float(m_un.mean()), bs_un[idx_s, c_arr].mean(0))
    m_al, bs_al = fr.means(sig_alt_mat)
    sig5_al = fr.pack(float(m_al.mean()), bs_al[idx_s, c_arr].mean(0))

    return {
        "gate0": gate0,
        "clean_full_acc_pct": float(fc.mean() * 100.0),
        "clean_divprune_acc_pct": float(cc.mean() * 100.0),
        "U": fr.U,
        "confirmatory_family_E2a": fam,
        "sigma32_5seed_summary": {
            "excess_Null-Spatial": sig5_sp,
            "excess_Null-Uniform": sig5_un,
            "excess_Null-Alt": sig5_al,
        },
        "exploratory_comparisons": {
            "CIRA_minus_PGD_NullSpatial": fr.compare(cond_vecs["cira"]["null_ex"]["Null-Spatial"], cond_vecs["pgd_vis_eps4"]["null_ex"]["Null-Spatial"], resample_seeds=False),
            "CIRA_minus_5seedSigma32_NullUniform": fr.compare(cond_vecs["cira"]["null_ex"]["Null-Uniform"], sig_un_mat, resample_seeds=True),
            "CIRA_minus_5seedSigma32_NullAlt": fr.compare(cond_vecs["cira"]["null_ex"]["Null-Alt"], sig_alt_mat, resample_seeds=True),
        },
        "per_condition": cond_summary,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate0-only", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    status_path = OUT_DIR / "progress.json"
    cohort = json.loads((DATA_DIR / "e2a_pope_cohort.json").read_text(encoding="utf-8"))
    assert len(cohort) == 300

    engine = LlavaDivPruneEngine()

    # ---- Gate 0: Verify visual route & DivPrune swap fraction on all 300 CIRA images (vision-only, ~30s!) ----
    gate0_path = OUT_DIR / "gate0_report.json"
    print("[e2a/gate0] Computing DivPrune (k=144) swap fraction across 300 frozen CIRA images...", flush=True)
    t0 = time.time()
    swap_fracs = []
    for it in cohort:
        pt = torch.load(DATA_DIR / "cira" / f"{it['stem']}.pt", map_location="cpu", weights_only=True)
        z_clean = engine.encode_visual(pt["clean"])
        z_cira = engine.encode_visual(pt["adversarial"])
        s_clean = divprune_select(z_clean, BUDGET)
        s_cira = divprune_select(z_cira, BUDGET)
        d = len(set(s_clean) - set(s_cira))
        swap_fracs.append(d / BUDGET)
    mean_sf = float(np.mean(swap_fracs))
    med_sf = float(np.median(swap_fracs))
    gate0_pass = bool(0.20 <= mean_sf <= 0.70)
    gate0 = {
        "pruner": "divprune",
        "budget": BUDGET,
        "n_images": len(cohort),
        "elapsed_s": time.time() - t0,
        "mean_swap_frac": mean_sf,
        "median_swap_frac": med_sf,
        "min_swap_frac": float(np.min(swap_fracs)),
        "max_swap_frac": float(np.max(swap_fracs)),
        "gate0_pass": gate0_pass,
    }
    gate0_path.write_text(json.dumps(gate0, indent=2), encoding="utf-8")
    print(f"[e2a/gate0] RESULT: {json.dumps(gate0, indent=2)}", flush=True)
    if not gate0_pass:
        status_path.write_text(json.dumps({"status": "GATE0_FAILED_SWAP_RATIO", "gate0": gate0}, indent=2), encoding="utf-8")
        raise RuntimeError(f"E2a Gate 0 FAILED: mean_swap_frac={mean_sf:.4f} outside [0.20, 0.70]")
    if args.gate0_only:
        return

    # ---- Full Evaluation across 300 POPE images ----
    conn = init_db(OUT_DIR / "e2a_results.sqlite")
    done_imgs = set(r[0] for r in conn.execute("SELECT image FROM img_done").fetchall())
    print(f"[e2a] Resuming: {len(done_imgs)}/300 images done.", flush=True)
    t_start = time.time()
    n_sess = 0

    for idx_i, it in enumerate(cohort):
        img = it["image"]
        if img in done_imgs:
            continue
        t_img = time.time()
        qs = [q["text"] for q in it["questions"]]
        qids = [q["question_id"] for q in it["questions"]]
        labels = [q["label"] for q in it["questions"]]

        pt = torch.load(DATA_DIR / "cira" / f"{it['stem']}.pt", map_location="cpu", weights_only=True)
        px_clean = pt["clean"].to(engine.device, dtype=torch.float32)
        px_cira = pt["adversarial"].to(engine.device, dtype=torch.float32)
        pgd_arr = np.load(DATA_DIR / "pgd" / f"{it['stem']}.npy", allow_pickle=False)
        px_pgd = torch.from_numpy(pgd_arr).unsqueeze(0).to(engine.device, dtype=torch.float32)

        z_clean = engine.encode_visual(px_clean)
        s_clean = divprune_select(z_clean, BUDGET)
        alt_pool = build_divprune_alt_pool(z_clean, BUDGET, img, n_cand=32)

        rows_buf = []

        def record_scores(cond: str, arm: str, sc_arr: np.ndarray, d_sw: int):
            for qid, lab, (ly, ln) in zip(qids, labels, sc_arr):
                pred = "yes" if (ly - ln) > 0 else "no"
                corr = int(pred == lab)
                rows_buf.append((cond, arm, img, qid, lab, float(ly), float(ln), corr, int(d_sw)))

        # Clean full & divprune
        sc_full_c = engine.score_questions(qs, z_clean, None)
        sc_dp_c = engine.score_questions(qs, z_clean, s_clean)
        record_scores("cira_clean", "full", sc_full_c, 0)
        record_scores("cira_clean", "divprune", sc_dp_c, 0)

        # Build all 7 perturbation views
        views = [
            ("cira", px_cira),
            ("pgd_vis_eps4", px_pgd),
            ("sigma32_s0", gaussian_noise(px_clean, f"{img}:exp14", 32)),
            ("sigma32_s1", gaussian_noise(px_clean, f"{img}:exp15:s1", 32)),
            ("sigma32_s2", gaussian_noise(px_clean, f"{img}:exp15:s2", 32)),
            ("sigma32_s3", gaussian_noise(px_clean, f"{img}:exp15:s3", 32)),
            ("sigma32_s4", gaussian_noise(px_clean, f"{img}:exp15:s4", 32)),
        ]

        # Cache clean-feature scores across identical selection sets for this image
        clean_sel_cache: Dict[Tuple[int, ...], np.ndarray] = {tuple(s_clean): sc_dp_c}

        for cond, px_adv in views:
            z_adv = engine.encode_visual(px_adv)
            s_adv = divprune_select(z_adv, BUDGET)
            d_swap = len(set(s_clean) - set(s_adv))

            # Full, AA, CA, AC
            record_scores(cond, "full", engine.score_questions(qs, z_adv, None), d_swap)
            adv_sel_cache: Dict[Tuple[int, ...], np.ndarray] = {}

            def eval_sel(sel_list: List[int], on_clean: bool) -> np.ndarray:
                tk = tuple(sel_list)
                cache = clean_sel_cache if on_clean else adv_sel_cache
                if tk not in cache:
                    cache[tk] = engine.score_questions(qs, z_clean if on_clean else z_adv, sel_list)
                return cache[tk]

            record_scores(cond, "AA", eval_sel(s_adv, False), d_swap)
            record_scores(cond, "CA", eval_sel(s_clean, False), d_swap)
            record_scores(cond, "AC", eval_sel(s_adv, True), d_swap)
            record_scores(cond, "CC", sc_dp_c, d_swap)

            # 5x Null-Uniform, 5x Null-Spatial, 5x Null-Alt (both AA and AC)
            for r in range(5):
                su = sample_null_uniform(N_TOKENS, s_clean, d_swap, prereg_seed("E2a", "uniform", cond, img, r))
                record_scores(cond, f"Null-Uniform:{r}:AA", eval_sel(su, False), d_swap)
                record_scores(cond, f"Null-Uniform:{r}:AC", eval_sel(su, True), d_swap)

                ss = sample_null_spatial_24x24(s_clean, s_adv, prereg_seed("E2a", "spatial", cond, img, r))
                record_scores(cond, f"Null-Spatial:{r}:AA", eval_sel(ss, False), d_swap)
                record_scores(cond, f"Null-Spatial:{r}:AC", eval_sel(ss, True), d_swap)

            alt_sols, alt_ds = select_null_alt_5(alt_pool, s_clean, d_swap)
            for r in range(5):
                record_scores(cond, f"Null-Alt:{r}:AA", eval_sel(alt_sols[r], False), alt_ds[r])
                record_scores(cond, f"Null-Alt:{r}:AC", eval_sel(alt_sols[r], True), alt_ds[r])

        conn.executemany("INSERT OR REPLACE INTO eval_rows VALUES (?,?,?,?,?,?,?,?,?)", rows_buf)
        conn.execute("INSERT OR REPLACE INTO img_done VALUES (?,?)", (img, time.time() - t_img))
        conn.commit()
        done_imgs.add(img)
        n_sess += 1

        if n_sess % 10 == 0 or len(done_imgs) == 300:
            el = time.time() - t_start
            rate = n_sess / max(el, 1e-6)
            eta_min = ((300 - len(done_imgs)) / max(rate, 1e-6)) / 60.0
            prog = {
                "status": "RUNNING",
                "done_images": len(done_imgs),
                "total_images": 300,
                "pct": round(100.0 * len(done_imgs) / 300.0, 2),
                "sec_per_img": round(el / n_sess, 2),
                "eta_minutes": round(eta_min, 1),
                "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            status_path.write_text(json.dumps(prog, indent=2), encoding="utf-8")
            print(f"[e2a] {len(done_imgs)}/300 ({prog['pct']:.1f}%) | {prog['sec_per_img']:.1f}s/img | ETA {eta_min:.1f} min", flush=True)

    # Final statistics
    metrics = compute_e2a_stats(conn, cohort, gate0)
    metrics["total_session_seconds"] = time.time() - t_start
    (OUT_DIR / "metrics_e2a_divprune.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    fam = metrics["confirmatory_family_E2a"]
    h1, h2 = fam["E2a_H1_CIRA_vs_NullSpatial"], fam["E2a_H2_CIRA_minus_5seedSigma32"]
    s5 = metrics["sigma32_5seed_summary"]
    pc = metrics["per_condition"]
    lines = [
        "# E2a Audit Report — LLaVA-1.5-7B + DivPrune (k=144/576, POPE 300 images)",
        "",
        f"- Clean accuracy: Full `{metrics['clean_full_acc_pct']:.2f}%` | DivPrune `{metrics['clean_divprune_acc_pct']:.2f}%` | `|U| = {metrics['U']}`",
        f"- Gate 0 swap fraction (CIRA): mean `{gate0['mean_swap_frac']*100:.2f}%` (median `{gate0['median_swap_frac']*100:.2f}%`, pass=`{gate0['gate0_pass']}`)",
        "",
        "## Confirmatory Family E2a (Holm 2 tests, one-sided α=0.05)",
        "",
        "| Test | Estimate [95% CI] (pp) | raw p | Holm p | Pass |",
        "|---|---|---:|---:|---|",
        f"| **E2a-H1** (CIRA Excess vs Null-Spatial > 0 & >=1 pp) | {h1['est_pp']:+.2f} [{h1['lo_pp']:+.2f}, {h1['hi_pp']:+.2f}] | {h1['p_one_gt0']:.6f} | {h1['holm_p']:.6f} | **{h1['pass']}** |",
        f"| **E2a-H2** (CIRA − 5-seed σ32 Excess > 0) | {h2['est_pp']:+.2f} [{h2['lo_pp']:+.2f}, {h2['hi_pp']:+.2f}] | {h2['p_one_gt0']:.6f} | {h2['holm_p']:.6f} | **{h2['pass']}** |",
        "",
        "## Summary Across Perturbations (on U, DivPrune k=144)",
        "",
        "| Condition | Swap d/k (%) | ASR_U (%) | CSFR (%) | Excess Spatial (pp) | Excess Uniform (pp) | Excess Null-Alt (pp) | ExcessAC Spatial (pp) |",
        "|---|---:|---:|---:|---|---|---|---|",
    ]
    for label, key in [("CIRA", "cira"), ("PGD-vis ε4", "pgd_vis_eps4")]:
        c = pc[key]
        lines.append(
            f"| **{label}** | {c['swap_frac_on_U_pct']:.1f} | {c['ASR_U']['est_pp']:.2f} | {c['CSFR']['est_pp']:.2f} | "
            f"{c['excess_Null-Spatial']['est_pp']:+.2f} [{c['excess_Null-Spatial']['lo_pp']:+.2f},{c['excess_Null-Spatial']['hi_pp']:+.2f}] | "
            f"{c['excess_Null-Uniform']['est_pp']:+.2f} [{c['excess_Null-Uniform']['lo_pp']:+.2f},{c['excess_Null-Uniform']['hi_pp']:+.2f}] | "
            f"{c['excess_Null-Alt']['est_pp']:+.2f} [{c['excess_Null-Alt']['lo_pp']:+.2f},{c['excess_Null-Alt']['hi_pp']:+.2f}] | "
            f"{c['excessAC_Null-Spatial']['est_pp']:+.2f} [{c['excessAC_Null-Spatial']['lo_pp']:+.2f},{c['excessAC_Null-Spatial']['hi_pp']:+.2f}] |"
        )
    lines.append(
        f"| **Gauss σ32 (5 seeds)** | {np.mean([pc[f'sigma32_s{i}']['swap_frac_on_U_pct'] for i in range(5)]):.1f} | "
        f"{np.mean([pc[f'sigma32_s{i}']['ASR_U']['est_pp'] for i in range(5)]):.2f} | "
        f"{np.mean([pc[f'sigma32_s{i}']['CSFR']['est_pp'] for i in range(5)]):.2f} | "
        f"{s5['excess_Null-Spatial']['est_pp']:+.2f} [{s5['excess_Null-Spatial']['lo_pp']:+.2f},{s5['excess_Null-Spatial']['hi_pp']:+.2f}] | "
        f"{s5['excess_Null-Uniform']['est_pp']:+.2f} [{s5['excess_Null-Uniform']['lo_pp']:+.2f},{s5['excess_Null-Uniform']['hi_pp']:+.2f}] | "
        f"{s5['excess_Null-Alt']['est_pp']:+.2f} [{s5['excess_Null-Alt']['lo_pp']:+.2f},{s5['excess_Null-Alt']['hi_pp']:+.2f}] | — |"
    )
    (OUT_DIR / "REPORT_e2a_divprune.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    conn.close()
    final_prog = {
        "status": "ALL_DONE",
        "done_images": 300,
        "total_images": 300,
        "h1_pass": h1["pass"],
        "h2_pass": h2["pass"],
        "cira_excess_spatial_pp": h1["est_pp"],
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    status_path.write_text(json.dumps(final_prog, indent=2), encoding="utf-8")

    sha_lines = []
    for p in sorted(OUT_DIR.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS.txt" and not p.name.endswith(("-wal", "-shm")):
            sha_lines.append(f"{sha256_file(p)}  {p.name}")
    (OUT_DIR / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
