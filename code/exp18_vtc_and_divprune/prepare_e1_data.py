"""Prepare exact VTC-AUDIT seed=42 2,000-item dataset on firstextra with minimal disk footprint.

Loads each of the 4 pinned HuggingFace datasets one-by-one using VTC-AUDIT's exact shuffle(seed=42)
logic, verifies 100% exact equality against VTC-AUDIT's manifest.csv, saves lossless PNGs +
records_seed42.json to ./data_seed42/, and clears raw HF dataset cache
after each benchmark so <DATA_ROOT>/ stays clean for the 50 GB disk constraint.
"""
from __future__ import annotations
import hashlib
import io
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "<DATA_ROOT>/hf_cache")
os.environ.setdefault("HF_DATASETS_CACHE", "<DATA_ROOT>/hf_datasets_tmp")

import numpy as np
import pandas as pd
from datasets import load_dataset
from PIL import Image

SEED = 42
N_PER_TASK = 500
OUT_DIR = Path("./data_seed42")
IMG_DIR = OUT_DIR / "images"
MANIFEST_REF = Path("./vtc_public/_shared/manifest.csv")
TMP_DS_CACHE = Path("<DATA_ROOT>/hf_datasets_tmp")

DATASET_REVISIONS = {
    "HuggingFaceM4/ChartQA": "b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5",
    "lmms-lab/GQA": "a6e72d6e1b912da88af8b2f9eba05d5ea8ec2dd8",
    "lmms-lab/POPE": "4db1276663dfa5eb8ad16a52d24c31a09e470896",
    "lmms-lab/textvqa": "9c0699cd19768ac5ab97568f6b3cbac4c0062884",
}


def stable_hash(value: Any, length: int = 16) -> str:
    return hashlib.sha256(str(value).encode()).hexdigest()[:length]


def first_field(row: Dict[str, Any], names: Sequence[str], default=None):
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    return default


def rgb_image(value: Any) -> Image.Image:
    if isinstance(value, Image.Image):
        image = value
    elif isinstance(value, dict) and value.get("bytes") is not None:
        image = Image.open(io.BytesIO(value["bytes"]))
    elif isinstance(value, dict) and value.get("path"):
        image = Image.open(value["path"])
    elif isinstance(value, (str, os.PathLike, Path)):
        image = Image.open(value)
    elif isinstance(value, np.ndarray):
        image = Image.fromarray(value)
    else:
        raise TypeError(f"Unsupported image value: {type(value).__name__}")
    image.load()
    return image.convert("RGB")


def image_hash(image: Image.Image) -> str:
    image = image.convert("RGB")
    payload = str(image.size).encode() + image.tobytes()
    return hashlib.sha256(payload).hexdigest()[:20]


def one_answer(value: Any, bench: str) -> str:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError(f"{bench}: expected one answer, got {len(value)}")
        value = value[0]
    value = str(value).strip()
    if not value:
        raise ValueError(f"{bench}: empty answer")
    return value


def many_answers(value: Any, bench: str) -> List[str]:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{bench}: answers must be a list")
    values = [str(x).strip() for x in value if str(x).strip()]
    if not values:
        raise ValueError(f"{bench}: empty answer list")
    return values


def pinned_dataset(repo: str, config: Optional[str], split: str):
    kwargs = {
        "path": repo,
        "split": split,
        "revision": DATASET_REVISIONS[repo],
        "cache_dir": str(TMP_DS_CACHE),
    }
    ds = load_dataset(name=config, **kwargs) if config else load_dataset(**kwargs)
    return ds.add_column("__vtc_index", np.arange(len(ds), dtype=np.int64))


def make_record(
    bench: str,
    image: Image.Image,
    image_id: str,
    question_id: str,
    question: str,
    source_index: int,
    image_source_index: Optional[int] = None,
    answer: Optional[str] = None,
    answers: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    question = str(question).strip()
    image_id = str(image_id)
    question_id = str(question_id)
    uid = f"{bench}_{stable_hash(f'{bench}|{image_id}|{question_id}|{question}', 18)}"
    img_rel = f"images/{bench}/{uid}.png"
    img_path = OUT_DIR / img_rel
    img_path.parent.mkdir(parents=True, exist_ok=True)
    if not img_path.exists():
        image.convert("RGB").save(img_path, format="PNG")
    rec = {
        "uid": uid,
        "bench": bench,
        "image_id": f"{bench}:{image_id}",
        "cluster_id": f"{bench}:{image_id}",
        "question_id": f"{bench}:{question_id}",
        "question": question,
        "image_rel": img_rel,
        "source_index": int(source_index),
        "image_source_index": int(source_index if image_source_index is None else image_source_index),
    }
    if answers is not None:
        rec["answers"] = many_answers(answers, bench)
    elif answer is not None:
        rec["answer"] = one_answer(answer, bench)
    else:
        raise ValueError("Missing answer")
    return rec


def row_record(row: Dict[str, Any], bench: str) -> Dict[str, Any]:
    image = rgb_image(row["image"])
    image_id = str(first_field(row, ["image_id", "image_source", "image_path", "imgname"], ""))
    if not image_id:
        image_id = image_hash(image)
    question = str(first_field(row, ["question", "query"], ""))
    question_id = str(first_field(row, ["question_id", "id"], stable_hash(question, 18)))
    source_index = int(row["__vtc_index"])
    if bench == "textvqa":
        return make_record(
            bench, image, image_id, question_id, question, source_index,
            answers=first_field(row, ["answers"], []),
        )
    answer_names = ["label", "answer"] if bench == "chartqa" else ["answer", "label"]
    return make_record(
        bench, image, image_id, question_id, question, source_index,
        answer=first_field(row, answer_names, ""),
    )


def unique_records(dataset, bench: str, n: int) -> List[Dict[str, Any]]:
    records, seen = [], set()
    for row in dataset.shuffle(seed=SEED):
        rec = row_record(row, bench)
        if rec["image_id"] in seen:
            continue
        seen.add(rec["image_id"])
        records.append(rec)
        if len(records) == n:
            break
    if len(records) != n:
        raise RuntimeError(f"{bench}: got {len(records)} unique images, expected {n}")
    return records


def load_bench(bench: str) -> List[Dict[str, Any]]:
    print(f"[data] loading {bench}...", flush=True)
    if bench == "pope":
        recs = unique_records(pinned_dataset("lmms-lab/POPE", "Full", "adversarial"), "pope", N_PER_TASK)
    elif bench == "textvqa":
        recs = unique_records(pinned_dataset("lmms-lab/textvqa", None, "validation"), "textvqa", N_PER_TASK)
    elif bench == "chartqa":
        recs = unique_records(pinned_dataset("HuggingFaceM4/ChartQA", None, "test"), "chartqa", N_PER_TASK)
    elif bench == "gqa":
        instructions = pinned_dataset("lmms-lab/GQA", "val_balanced_instructions", "val")
        selected, order = {}, []
        for row in instructions.shuffle(seed=SEED):
            image_id = str(row["imageId"])
            if image_id in selected:
                continue
            selected[image_id] = {
                "question_id": str(row["id"]),
                "question": str(row["question"]),
                "answer": one_answer(row["answer"], "gqa"),
                "source_index": int(row["__vtc_index"]),
            }
            order.append(image_id)
            if len(order) == N_PER_TASK:
                break
        images = pinned_dataset("lmms-lab/GQA", "val_balanced_images", "val")
        positions = {str(v): i for i, v in enumerate(images["id"])}
        subset = images.select([positions[iid] for iid in order])
        recs = []
        for image_id, row in zip(order, subset):
            item = selected[image_id]
            recs.append(make_record(
                "gqa", rgb_image(row["image"]), image_id,
                item["question_id"], item["question"], item["source_index"],
                image_source_index=int(row["__vtc_index"]), answer=item["answer"],
            ))
    else:
        raise KeyError(bench)
    print(f"[data] {bench} done: {len(recs)} records saved.", flush=True)
    # Clear raw HF dataset cache immediately to save disk space
    if TMP_DS_CACHE.exists():
        shutil.rmtree(TMP_DS_CACHE, ignore_errors=True)
    hf_ds_hub = Path(os.environ["HF_HOME"]) / "hub"
    if hf_ds_hub.exists():
        for p in hf_ds_hub.glob("datasets--*"):
            shutil.rmtree(p, ignore_errors=True)
    return recs


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done_flag = OUT_DIR / "records_seed42.json"
    if done_flag.exists():
        recs = json.loads(done_flag.read_text(encoding="utf-8"))
        if len(recs) == 2000:
            print("[data] records_seed42.json already ready (2000 records).", flush=True)
            return

    all_recs = []
    for bench in ["pope", "chartqa", "textvqa", "gqa"]:
        bench_cache = OUT_DIR / f"records_{bench}.json"
        if bench_cache.exists():
            recs = json.loads(bench_cache.read_text(encoding="utf-8"))
            if len(recs) == N_PER_TASK:
                print(f"[data] reusing {bench_cache.name} ({len(recs)})", flush=True)
                all_recs.extend(recs)
                continue
        recs = load_bench(bench)
        bench_cache.write_text(json.dumps(recs, indent=2, ensure_ascii=False), encoding="utf-8")
        all_recs.extend(recs)

    # Verify 100% exact equality against VTC-AUDIT manifest.csv
    manifest_rows = []
    for r in all_recs:
        ans = r.get("answers", r.get("answer"))
        manifest_rows.append({
            "uid": r["uid"],
            "bench": r["bench"],
            "image_id": r["image_id"],
            "question_id": r["question_id"],
            "question": r["question"],
            "answer_json": json.dumps(ans, ensure_ascii=False),
            "source_index": r["source_index"],
            "image_source_index": r["image_source_index"],
        })
    built = pd.DataFrame(manifest_rows).sort_values(["bench", "uid"]).reset_index(drop=True)
    locked = pd.read_csv(MANIFEST_REF, keep_default_na=False).sort_values(["bench", "uid"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(locked, built, check_dtype=False)
    print("[data] MANIFEST VERIFICATION PASSED: 2000/2000 exact match!", flush=True)

    done_flag.write_text(json.dumps(all_recs, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[data] Saved {done_flag}", flush=True)


if __name__ == "__main__":
    main()
