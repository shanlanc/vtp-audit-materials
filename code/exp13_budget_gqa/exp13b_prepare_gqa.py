#!/usr/bin/env python3
"""Exp13-B0: build the frozen GQA testdev-balanced Yes/No cohort (CPU only, no model).

Preregistration: PREREG_exp13 v0.2, section B.1. Steps (all deterministic, seed 20261206):
 1. download ONLY testdev_balanced_{instructions,images} parquet from HF lmms-lab/GQA (set HF_ENDPOINT for a mirror);
 2. eligible question: answer in {yes,no}, not an existence question (types.detailed contains 'exist');
 3. eligible image: >= 4 eligible questions;
 4. drop images that duplicate any POPE shared_300 image (pHash Hamming <= 6, or identical SHA-256);
 5. sample 300 formal images (no replacement); the rest form the pilot set;
 6. per image pick 6 questions: quota attr 2, rel 2, logical/compare 2; fill attr->rel->other; balance yes/no 3/3 when possible.
Writes cohort JSON + image files + a summary. Refuses to write into a non-empty out dir.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

SEED = 20261206
EXP12_DIR = Path("/root/autodl-tmp/project/exp12")


def phash(img: Image.Image, size=32, keep=8) -> np.ndarray:
    a = np.asarray(img.convert("L").resize((size, size), Image.LANCZOS), dtype=np.float64)
    n = np.arange(size)
    dct = np.cos(np.pi / size * (n[:, None] + 0.5) * n[None, :])  # DCT-II basis
    c = dct.T @ a @ dct
    low = c[:keep, :keep].flatten()[1:]
    return (low > np.median(low)).astype(np.uint8)


def as_types(t):
    if isinstance(t, str):
        try:
            t = json.loads(t)
        except json.JSONDecodeError:
            return {"structural": "", "semantic": "", "detailed": t}
    return t or {}


def load_parquets(root: Path, sub: str):
    import pandas as pd
    files = sorted((root / sub).rglob("*.parquet"))
    if not files:
        sys.exit(f"No parquet under {root / sub}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/root/autodl-tmp/project/data/gqa_exp13"))
    ap.add_argument("--n-formal", type=int, default=300)
    a = ap.parse_args()
    if a.out_dir.exists() and any(a.out_dir.iterdir()):
        sys.exit(f"{a.out_dir} not empty; refusing to overwrite.")
    (a.out_dir / "images").mkdir(parents=True, exist_ok=True)

    from huggingface_hub import snapshot_download
    raw = Path(snapshot_download("lmms-lab/GQA", repo_type="dataset", local_dir=a.out_dir / "hf_raw",
                                 allow_patterns=["testdev_balanced_instructions/*", "testdev_balanced_images/*"]))
    qdf = load_parquets(raw, "testdev_balanced_instructions")
    idf = load_parquets(raw, "testdev_balanced_images")
    print("instruction columns:", list(qdf.columns), "| image columns:", list(idf.columns), flush=True)
    need_q = {"imageId", "question", "answer", "types"}
    if not need_q <= set(qdf.columns) or not {"id", "image"} <= set(idf.columns):
        sys.exit(f"Schema mismatch: need {need_q} and id/image. STOP and report the printed columns.")
    qid_col = "id" if "id" in qdf.columns else ("question_id" if "question_id" in qdf.columns else None)
    if qid_col is None:
        sys.exit("No question id column. STOP and report.")

    # images -> files + hashes
    imgs = {}
    for _, r in idf.iterrows():
        b = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
        im = Image.open(io.BytesIO(b)).convert("RGB")
        p = a.out_dir / "images" / f"{r['id']}.{(Image.open(io.BytesIO(b)).format or 'jpg').lower()}"
        p.write_bytes(b)  # original bytes, no re-encoding
        imgs[str(r["id"])] = {"path": str(p), "sha": hashlib.sha256(b).hexdigest(), "ph": phash(im)}

    # POPE shared_300 duplicates
    sys.path.insert(0, str(EXP12_DIR))
    from assets import cohorts  # noqa: E402
    _, pope, _ = cohorts()
    pope_h = []
    for it in pope:
        with open(it["path"], "rb") as f:
            b = f.read()
        pope_h.append((hashlib.sha256(b).hexdigest(), phash(Image.open(io.BytesIO(b)).convert("RGB")), it["image"]))
    dups = {}
    for gid, g in imgs.items():
        for sha, ph, name in pope_h:
            if g["sha"] == sha or int(np.sum(g["ph"] != ph)) <= 6:
                dups[gid] = name
                break

    # eligible questions
    by_img = {}
    for _, r in qdf.iterrows():
        ans = str(r["answer"]).strip().lower()
        t = as_types(r["types"])
        det = str(t.get("detailed", "")).lower()
        if ans not in ("yes", "no") or "exist" in det:
            continue
        sem, struct = str(t.get("semantic", "")).lower(), str(t.get("structural", "")).lower()
        cat = "attr" if sem == "attr" else "rel" if sem == "rel" else "comp" if struct in ("logical", "compare") else "other"
        by_img.setdefault(str(r["imageId"]), []).append(
            {"question_id": str(r[qid_col]), "text": str(r["question"]), "label": ans, "cat": cat, "types": t})
    elig = sorted(g for g, qs in by_img.items() if len(qs) >= 4 and g in imgs and g not in dups)

    rng = np.random.default_rng(SEED)
    perm = [elig[i] for i in rng.permutation(len(elig))]
    if len(perm) < a.n_formal:
        sys.exit(f"Only {len(perm)} eligible images (< {a.n_formal}). STOP and report.")
    formal, pilot = perm[:a.n_formal], perm[a.n_formal:]

    def pick6(qs):
        qs = sorted(qs, key=lambda q: q["question_id"])
        r = np.random.default_rng([SEED, int(hashlib.sha256(qs[0]["question_id"].encode()).hexdigest()[:8], 16)])
        pool = {c: [qs[i] for i in r.permutation(len(qs)) if qs[i]["cat"] == c] for c in ("attr", "rel", "comp", "other")}
        chosen = []
        for c in ("attr", "rel", "comp"):
            chosen += pool[c][:2]
            pool[c] = pool[c][2:]
        rest = pool["attr"] + pool["rel"] + pool["comp"] + pool["other"]
        while len(chosen) < 6 and rest:
            n_yes = sum(q["label"] == "yes" for q in chosen)
            want = "no" if n_yes > len(chosen) - n_yes else "yes"
            j = next((i for i, q in enumerate(rest) if q["label"] == want), 0)
            chosen.append(rest.pop(j))
        return chosen[:6]

    def item(g):
        return {"image": g, "path": imgs[g]["path"], "questions": pick6(by_img[g])}

    cohort = {"seed": SEED, "source": "lmms-lab/GQA testdev_balanced", "formal": [item(g) for g in formal],
              "pilot": [item(g) for g in pilot]}
    (a.out_dir / "cohort_gqa_exp13.json").write_text(json.dumps(cohort, ensure_ascii=False, indent=1), encoding="utf-8")
    fq = [q for it in cohort["formal"] for q in it["questions"]]
    summary = {
        "n_images_total": len(imgs), "n_questions_total": int(len(qdf)), "n_duplicates_with_pope": len(dups),
        "duplicates": dups, "n_eligible_images": len(elig), "n_formal": len(formal), "n_pilot": len(pilot),
        "formal_items": len(fq), "formal_items_per_image_lt6": sum(len(it["questions"]) < 6 for it in cohort["formal"]),
        "formal_cat_counts": {c: sum(q["cat"] == c for q in fq) for c in ("attr", "rel", "comp", "other")},
        "formal_yes_share": round(float(np.mean([q["label"] == "yes" for q in fq])), 4),
        "cohort_sha256": hashlib.sha256((a.out_dir / "cohort_gqa_exp13.json").read_bytes()).hexdigest(),
    }
    (a.out_dir / "summary_gqa_cohort.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
