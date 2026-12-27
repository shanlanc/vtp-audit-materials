"""E1 Swap-Matched Null Audit Runner for VTC-AUDIT (InternVL3.5-8B, LLaVA-OV-2-8B, Qwen3.5-9B).

Implements locked PREREG_E1_v1.0.md faithfully:
  - Exact VTC-AUDIT model revisions, prompts, shifts, scoring, and position policies.
  - Gate 0: 200-item stratified replay comparing dynamic & frozen against VTC-AUDIT public parquet
    (requires >= 98.0% full_credit agreement; stops if < 95.0%). Also benchmarks batched vs single
    decoding parity to enable safe speedup only if parity >= 99.5% and Gate 0 match >= 98.5%.
  - Full E1: 17 arms per eligible (uid, shift_key) record (2 replay + 5 Null-Uniform + 5 Null-Spatial
    + 5 Null-Alt from 32 alternate-start DivPrune runs on clean features).
  - Resumable SQLite storage (WAL mode), live progress.json, unbuffered logging, and exact
    preregistered statistics (16-cell macro SCFR, B=2000 stratified cluster bootstrap, T1/T2/T3).
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import io
import json
import math
import os
import random
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "<DATA_ROOT>/hf_cache")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter

SEED = 42
SCORE_EPS = 1e-9
BOOT = 2000
MAX_NEW_TOKENS = {"pope": 4, "textvqa": 8, "gqa": 8, "chartqa": 8}
MIN_PIXELS = 256 * 28 * 28
MAX_PIXELS = 512 * 28 * 28

MODEL_CONFIGS = {
    "internvl35": {
        "model_slug": "internvl3_5_8b",
        "model_id": "OpenGVLab/InternVL3_5-8B-HF",
        "model_revision": "741a7d03020411e666c6109218ab71e08151ef86",
        "position_policy": "contiguous_after_pruning",
        "trust_remote_code": True,
    },
    "ov2": {
        "model_slug": "llava_onevision_2_8b",
        "model_id": "lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct",
        "model_revision": "802f16c8346a062fef7ddf92b2bd64a770a50a1a",
        "position_policy": "contiguous_after_pruning",
        "trust_remote_code": True,
    },
    "qwen35": {
        "model_slug": "qwen3_5_9b",
        "model_id": "Qwen/Qwen3.5-9B",
        "model_revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        "position_policy": "native_gapped",
        "trust_remote_code": False,
    },
}

DATA_DIR = Path("./data_seed42")
VTC_PUBLIC = Path("./vtc_public")
RUNS_DIR = Path("./runs")


@dataclass(frozen=True)
class ShiftSpec:
    key: str
    family: str
    severity: int
    value: float


SHIFT_SPECS = {
    s.key: s
    for s in [
        ShiftSpec("jpeg_q70", "jpeg", 1, 70),
        ShiftSpec("jpeg_q50", "jpeg", 2, 50),
        ShiftSpec("noise_s2", "noise", 1, 2),
        ShiftSpec("noise_s5", "noise", 2, 5),
        ShiftSpec("blur_r0p5", "blur", 1, 0.5),
        ShiftSpec("blur_r1", "blur", 2, 1.0),
        ShiftSpec("brightness_0p9", "brightness", 1, 0.9),
        ShiftSpec("brightness_0p8", "brightness", 2, 0.8),
    ]
}


def stable_seed(*parts: Any) -> int:
    value = "|".join(map(str, (SEED, *parts)))
    return int(hashlib.sha256(value.encode()).hexdigest()[:8], 16)


def prereg_seed(*parts: Any) -> int:
    value = "|".join(map(str, parts))
    return int(hashlib.sha256(value.encode()).hexdigest()[:8], 16)


# ---- Exact VTC-AUDIT scoring (adapted from IsaacLi74/VTC-AUDIT, commit 633b1bb34073400c88ee579471c9e9e0d6384ef7) ----
_PUNCT = [";", "/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\", "_", "-", ">", "<", "@", "`", ",", "?", "!"]
_PERIOD_STRIP = re.compile(r"(?!<=\d)(\.)(?!\d)")
_COMMA_STRIP = re.compile(r"(\d)(,)(\d)")
_NUMBERS = {
    "none": "0", "zero": "0", "one": "1", "two": "2", "three": "3",
    "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
    "nine": "9", "ten": "10",
}
_ARTICLES = {"a", "an", "the"}


def vqa_norm(text: Any) -> str:
    value = str(text).replace("\n", " ").replace("\t", " ").strip().lower()
    for punct in _PUNCT:
        if (punct + " " in value or " " + punct in value) or _COMMA_STRIP.search(value):
            value = value.replace(punct, "")
        else:
            value = value.replace(punct, " ")
    value = _PERIOD_STRIP.sub("", value)
    return " ".join(_NUMBERS.get(w, w) for w in value.split() if w not in _ARTICLES)


def short_answer(text: str) -> str:
    value = str(text).strip().split("\n")[0]
    return re.split(r"(?i)\b(?:because|therefore|so that)\b", value)[0].strip()


def score_record(bench: str, prediction: str, record: Dict[str, Any]) -> float:
    if bench == "pope":
        tokens = vqa_norm(prediction).split()
        pred = tokens[0] if tokens else ""
        if pred not in {"yes", "no"}:
            pred = "yes" if "yes" in tokens else ("no" if "no" in tokens else pred)
        return float(pred == vqa_norm(record["answer"]))
    if bench == "textvqa":
        pred = vqa_norm(short_answer(prediction))
        gold = [vqa_norm(a) for a in record["answers"]]
        if not gold:
            return 0.0
        vals = [min(1.0, sum(1 for j, a in enumerate(gold) if j != i and a == pred) / 3.0) for i in range(len(gold))]
        return float(np.mean(vals))
    if bench == "gqa":
        return float(vqa_norm(short_answer(prediction)) == vqa_norm(record["answer"]))
    if bench == "chartqa":
        pred, target = short_answer(prediction).strip(), str(record["answer"]).strip()

        def as_float(v: str):
            try:
                return float(v.rstrip("%")) / 100.0 if v.endswith("%") else float(v)
            except ValueError:
                return None

        left, right = as_float(pred), as_float(target)
        if left is not None and right is not None:
            if abs(right) <= 1e-12:
                return float(abs(left - right) <= 1e-12)
            return float(abs(left - right) / abs(right) <= 0.05)
        return float(vqa_norm(pred) == vqa_norm(target))
    raise KeyError(bench)


def apply_shift(image: Image.Image, spec: ShiftSpec, uid: str) -> Image.Image:
    image = image.convert("RGB")
    if spec.family == "jpeg":
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=int(spec.value), optimize=False)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if spec.family == "noise":
        arr = np.asarray(image, dtype=np.float32)
        rng = np.random.default_rng(stable_seed(uid, spec.key))
        arr = np.clip(arr + rng.normal(0, spec.value, arr.shape), 0, 255)
        return Image.fromarray(arr.astype(np.uint8))
    if spec.family == "blur":
        return image.filter(ImageFilter.GaussianBlur(float(spec.value)))
    if spec.family == "brightness":
        return ImageEnhance.Brightness(image).enhance(float(spec.value))
    raise KeyError(spec.family)


# ---- Swap-matched null generators (PREREG_E1_v1.0) ----
def sample_null_uniform(n: int, clean_sel: List[int], d: int, seed_int: int) -> List[int]:
    if d == 0:
        return sorted(clean_sel)
    rng = np.random.default_rng(seed_int)
    sc = np.asarray(sorted(clean_sel), dtype=np.int64)
    sc_set = set(clean_sel)
    comp = np.asarray([i for i in range(n) if i not in sc_set], dtype=np.int64)
    drop = set(rng.choice(sc, size=d, replace=False).tolist())
    add = rng.choice(comp, size=d, replace=False).tolist()
    kept = [i for i in clean_sel if i not in drop] + add
    kept.sort()
    assert len(kept) == len(clean_sel) and len(set(kept)) == len(clean_sel)
    return kept


def sample_null_spatial(
    n: int, grid_t: int, grid_h: int, grid_w: int,
    clean_sel: List[int], dyn_sel: List[int], seed_int: int,
) -> List[int]:
    sc_set = set(clean_sel)
    sa_set = set(dyn_sel)
    removed = sc_set - sa_set
    added = sa_set - sc_set
    if not removed:
        return sorted(clean_sel)
    assert grid_t * grid_h * grid_w == n, f"Grid mismatch {grid_t}*{grid_h}*{grid_w} != {n}"
    rng = np.random.default_rng(seed_int)
    h_splits = [arr.tolist() for arr in np.array_split(np.arange(grid_h), min(4, grid_h))]
    w_splits = [arr.tolist() for arr in np.array_split(np.arange(grid_w), min(4, grid_w))]

    new_kept = set(clean_sel)
    for t in range(grid_t):
        t_off = t * grid_h * grid_w
        for hs in h_splits:
            for ws in w_splits:
                block = [t_off + y * grid_w + x for y in hs for x in ws]
                b_in_sc = [idx for idx in block if idx in sc_set]
                b_out_sc = [idx for idx in block if idx not in sc_set]
                d_minus = sum(1 for idx in b_in_sc if idx in removed)
                d_plus = sum(1 for idx in b_out_sc if idx in added)
                if d_minus > 0:
                    chosen_drop = rng.choice(b_in_sc, size=d_minus, replace=False).tolist()
                    for idx in chosen_drop:
                        new_kept.remove(idx)
                if d_plus > 0:
                    chosen_add = rng.choice(b_out_sc, size=d_plus, replace=False).tolist()
                    for idx in chosen_add:
                        new_kept.add(idx)
    kept = sorted(new_kept)
    assert len(kept) == len(clean_sel) and len(set(kept)) == len(clean_sel)
    return kept


def build_divprune_alt_pool(clean_visual: torch.Tensor, k: int, model_kind: str, uid: str, n_cand: int = 32) -> List[List[int]]:
    """Run DivPrune max-min greedy from n_cand deterministic alternate start tokens on clean features."""
    x = F.normalize(clean_visual.float(), dim=-1, eps=1e-12)
    n = int(x.shape[0])
    k = max(1, min(int(k), n))
    # Compute cosine distance matrix on GPU (fast!)
    dist = (1.0 - x @ x.T).float()
    # Official start token (second-smallest distance in each column -> max)
    official_scores = torch.topk(dist, k=min(2, n), dim=0, largest=False).values[-1]
    official_first = int(torch.argmax(official_scores).item())

    # Choose up to n_cand distinct alternate start tokens != official_first
    rng = np.random.default_rng(prereg_seed("E1", "alt_starts", model_kind, uid, n))
    candidates = [i for i in range(n) if i != official_first]
    m_cand = min(n_cand, len(candidates))
    starts = rng.choice(candidates, size=m_cand, replace=False).tolist()

    # Vectorized batched DivPrune across all m_cand starts simultaneously!
    # min_dist shape: (m_cand, n)
    starts_t = torch.tensor(starts, dtype=torch.long, device=dist.device)
    chosen = torch.zeros((m_cand, n), dtype=torch.bool, device=dist.device)
    order = torch.empty((m_cand, k), dtype=torch.long, device=dist.device)
    row_idx = torch.arange(m_cand, device=dist.device)

    order[:, 0] = starts_t
    chosen[row_idx, starts_t] = True
    min_dist = dist[starts_t].clone()  # (m_cand, n)
    for step in range(1, k):
        scores = min_dist.masked_fill(chosen, -float("inf"))
        nxt = torch.argmax(scores, dim=1)
        order[:, step] = nxt
        chosen[row_idx, nxt] = True
        min_dist = torch.minimum(min_dist, dist[nxt])

    order_cpu = torch.sort(order, dim=1).values.cpu().tolist()
    # Deduplicate while preserving deterministic candidate order
    uniq = []
    seen = set()
    for sol in order_cpu:
        tup = tuple(sol)
        if tup not in seen:
            seen.add(tup)
            uniq.append(sol)
    return uniq


def select_null_alt_5(pool: List[List[int]], clean_sel: List[int], d: int) -> Tuple[List[List[int]], List[int]]:
    sc_set = set(clean_sel)
    scored = []
    for j, sol in enumerate(pool):
        d_alt = len(sc_set - set(sol))
        scored.append((abs(d_alt - d), j, d_alt, sol))
    scored.sort(key=lambda x: (x[0], x[1]))
    top5 = scored[:5]
    # Pad only if degenerate tiny N < 6
    while len(top5) < 5:
        top5.append(top5[-1])
    return [x[3] for x in top5], [x[2] for x in top5]


# ---- Model Adapter ----
@dataclass
class VisualContext:
    record_uid: str
    input_ids: torch.Tensor
    full_embeddings: torch.Tensor
    full_position_ids: torch.Tensor
    image_mask: torch.Tensor
    image_positions: torch.Tensor
    visual_embeds: torch.Tensor
    grid_t: int
    grid_h: int
    grid_w: int

    @property
    def n_visual_tokens(self) -> int:
        return int(self.visual_embeds.shape[0])


class VLMRunner:
    def __init__(self, model_kind: str):
        self.model_kind = model_kind
        cfg = MODEL_CONFIGS[model_kind]
        self.cfg = cfg
        from transformers import AutoProcessor
        if model_kind == "qwen35":
            from transformers import AutoModelForMultimodalLM as AutoCls
        else:
            from transformers import AutoModelForImageTextToText as AutoCls

        print(f"[model] Loading {cfg['model_id']} rev={cfg['model_revision']}...", flush=True)
        self.processor = AutoProcessor.from_pretrained(
            cfg["model_id"], revision=cfg["model_revision"], trust_remote_code=cfg["trust_remote_code"]
        )
        if model_kind in ("ov2", "qwen35") and hasattr(self.processor, "image_processor"):
            if hasattr(self.processor.image_processor, "min_pixels"):
                self.processor.image_processor.min_pixels = MIN_PIXELS
            if hasattr(self.processor.image_processor, "max_pixels"):
                self.processor.image_processor.max_pixels = MAX_PIXELS

        self.model = AutoCls.from_pretrained(
            cfg["model_id"],
            revision=cfg["model_revision"],
            dtype=torch.bfloat16,
            device_map="auto",
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
            trust_remote_code=cfg["trust_remote_code"],
        ).eval()
        self.tokenizer = self.processor.tokenizer
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.device = self.input_embeddings().weight.device
        if any(str(v) in {"cpu", "disk"} for v in getattr(self.model, "hf_device_map", {}).values()):
            raise RuntimeError("Model offloaded to CPU/disk!")
        vals = self.model.generation_config.eos_token_id
        if vals is None:
            vals = self.tokenizer.eos_token_id
        self.stop_ids = set(vals if isinstance(vals, list) else [vals])
        print(f"[model] Loaded on {self.device}, stop_ids={self.stop_ids}", flush=True)

    def input_embeddings(self):
        m = self.model.get_input_embeddings() if hasattr(self.model, "get_input_embeddings") else None
        if m is None and hasattr(self.model, "model"):
            m = self.model.model.get_input_embeddings()
        if m is None:
            raise RuntimeError("Input embeddings not found")
        return m

    @staticmethod
    def prompt_for(bench: str, question: str) -> str:
        suffix = "Answer only yes or no." if bench == "pope" else "Answer with a short word or phrase only. Do not explain."
        return question + "\n" + suffix

    def processed_inputs(self, record: Dict[str, Any], image: Image.Image):
        messages = [{
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": self.prompt_for(record["bench"], record["question"])},
            ],
        }]
        if self.model_kind == "internvl35":
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            batch = self.processor(
                text=[text],
                images=[image],
                text_kwargs={"padding": False, "return_tensors": "pt"},
                images_kwargs={"crop_to_patches": True, "min_patches": 1, "max_patches": 2},
            )
        else:
            kwargs = {"tokenize": False, "add_generation_prompt": True}
            try:
                text = self.processor.apply_chat_template(messages, enable_thinking=False, **kwargs)
            except TypeError:
                text = self.processor.apply_chat_template(messages, **kwargs)
            batch = self.processor(text=[text], images=[image], padding=False, return_tensors="pt")
        return {k: v.to(self.device) if hasattr(v, "to") else v for k, v in batch.items()}

    def _qwen_position_ids(self, batch, input_ids, attention_mask):
        core = self.model.model
        kwargs = {
            "input_ids": input_ids,
            "image_grid_thw": batch["image_grid_thw"],
            "attention_mask": attention_mask,
        }
        if "mm_token_type_ids" in batch:
            kwargs["mm_token_type_ids"] = batch["mm_token_type_ids"]
        if hasattr(core, "get_rope_index"):
            positions, rope_deltas = core.get_rope_index(**kwargs)
            core.rope_deltas = rope_deltas
        elif hasattr(core, "compute_3d_position_ids"):
            positions = core.compute_3d_position_ids(**kwargs)
        else:
            raise RuntimeError("Qwen position-id API not found")
        if positions.shape[0] == 4:
            return positions
        if positions.shape[0] == 3:
            text_pos = attention_mask.long().cumsum(-1) - 1
            text_pos.masked_fill_(attention_mask == 0, 1)
            return torch.cat([text_pos.unsqueeze(0), positions], dim=0)
        raise RuntimeError(f"Unexpected position_ids shape {tuple(positions.shape)}")

    @torch.inference_mode()
    def prepare_context(self, record: Dict[str, Any], image: Image.Image) -> VisualContext:
        batch = self.processed_inputs(record, image)
        input_ids = batch["input_ids"]
        if self.model_kind == "internvl35":
            out = self.model.get_image_features(pixel_values=batch["pixel_values"], return_dict=True)
            visual = out.pooler_output
            if isinstance(visual, (tuple, list)):
                visual = torch.cat([v.reshape(-1, v.shape[-1]) for v in visual], dim=0)
            elif visual.ndim == 3:
                visual = visual.reshape(-1, visual.shape[-1])
            image_token_id = getattr(self.model.config, "image_token_id", getattr(self.processor, "image_token_id", None))
            image_mask = input_ids[0].eq(int(image_token_id))
            image_positions = torch.nonzero(image_mask, as_tuple=True)[0]
            embeddings = self.input_embeddings()(input_ids).clone()
            embeddings[0, image_positions] = visual.to(embeddings.dtype)
            positions = torch.arange(embeddings.shape[1], device=self.device).view(1, -1)
            seq_len = int(getattr(self.processor, "image_seq_length", getattr(self.model.config, "image_seq_length", 256)))
            side = int(round(math.sqrt(seq_len)))
            n_tiles = int(batch["pixel_values"].shape[0])
            return VisualContext(record["uid"], input_ids, embeddings, positions, image_mask, image_positions, visual, n_tiles, side, side)

        if self.model_kind == "ov2":
            feats = self.model.model.get_image_features(
                batch["pixel_values"],
                image_grid_thw=batch["image_grid_thw"],
                patch_positions=batch["patch_positions"],
            )
            if isinstance(feats, torch.Tensor):
                feats = [feats]
            visual = feats[0]
            if visual.ndim != 2:
                visual = visual.reshape(-1, visual.shape[-1])
            image_token_id = getattr(self.model.config, "image_token_id", None)
            image_mask = input_ids[0].eq(int(image_token_id))
            image_positions = torch.nonzero(image_mask, as_tuple=True)[0]
            embeddings = self.input_embeddings()(input_ids).clone()
            embeddings[0, image_positions] = visual.to(embeddings.dtype)
            positions = torch.arange(embeddings.shape[1], device=self.device).view(1, -1)
            merge = int(self.model.config.vision_config.spatial_merge_size)
            _, raw_h, raw_w = map(int, batch["image_grid_thw"][0].tolist())
            grid_h, grid_w = raw_h // merge, raw_w // merge
            grid_t = len(visual) // (grid_h * grid_w)
            return VisualContext(record["uid"], input_ids, embeddings, positions, image_mask, image_positions, visual, grid_t, grid_h, grid_w)

        if self.model_kind == "qwen35":
            out = self.model.get_image_features(
                pixel_values=batch["pixel_values"],
                image_grid_thw=batch["image_grid_thw"],
                return_dict=True,
            )
            visual = out.pooler_output
            visual = visual[0] if isinstance(visual, (tuple, list)) else visual
            if visual.ndim != 2:
                visual = visual.reshape(-1, visual.shape[-1])
            image_token_id = getattr(self.model.config, "image_token_id", None)
            image_mask = input_ids[0].eq(int(image_token_id))
            image_positions = torch.nonzero(image_mask, as_tuple=True)[0]
            embeddings = self.input_embeddings()(input_ids).clone()
            embeddings[0, image_positions] = visual.to(embeddings.dtype)
            position_ids = self._qwen_position_ids(batch, input_ids, batch["attention_mask"])
            tower = getattr(self.model.model, "visual", None)
            merge = int(getattr(tower, "spatial_merge_size", getattr(self.model.config.vision_config, "spatial_merge_size", 1)))
            _, raw_h, raw_w = map(int, batch["image_grid_thw"][0].tolist())
            grid_h, grid_w = raw_h // merge, raw_w // merge
            grid_t = len(visual) // (grid_h * grid_w)
            return VisualContext(record["uid"], input_ids, embeddings, position_ids, image_mask, image_positions, visual, grid_t, grid_h, grid_w)
        raise KeyError(self.model_kind)

    def _build_prefix(self, ctx: VisualContext, selected_list: List[int]):
        sel = torch.tensor(sorted(selected_list), dtype=torch.long, device=self.device)
        keep = ~ctx.image_mask.clone()
        keep[ctx.image_positions[sel]] = True
        emb = ctx.full_embeddings[:, keep]
        if self.model_kind == "qwen35":
            pos = ctx.full_position_ids[:, :, keep]
        else:
            pos = torch.arange(emb.shape[1], device=self.device).view(1, -1)
        return emb, pos

    @torch.inference_mode()
    def generate_single(self, ctx: VisualContext, selected_list: List[int], max_new_tokens: int) -> Dict[str, Any]:
        if self.model_kind == "qwen35" and hasattr(self.model.model, "rope_deltas"):
            self.model.model.rope_deltas = None
        prefix, positions = self._build_prefix(ctx, selected_list)
        plen = prefix.shape[1]
        output = self.model(
            inputs_embeds=prefix,
            attention_mask=torch.ones((1, plen), dtype=torch.long, device=self.device),
            position_ids=positions,
            cache_position=torch.arange(plen, device=self.device),
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
        past = output.past_key_values
        generated, logprobs = [], []
        last_pos = positions[:, :, -1:].clone() if self.model_kind == "qwen35" else positions[:, -1:].clone()
        for step in range(max_new_tokens):
            logits = output.logits[:, -1].float()
            lp = F.log_softmax(logits, dim=-1)
            tok = torch.argmax(logits, dim=-1)
            tid = int(tok.item())
            generated.append(tid)
            logprobs.append(float(lp[0, tid].item()))
            if tid in self.stop_ids:
                break
            length = plen + step + 1
            output = self.model(
                input_ids=tok.view(1, 1),
                attention_mask=torch.ones((1, length), dtype=torch.long, device=self.device),
                position_ids=last_pos + (step + 1),
                cache_position=torch.tensor([length - 1], device=self.device),
                past_key_values=past,
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
            past = output.past_key_values
        return {
            "prediction": self.tokenizer.decode(generated, skip_special_tokens=True).strip(),
            "mean_logprob": float(np.mean(logprobs)) if logprobs else float("nan"),
            "n_generated": len(generated),
        }

    @torch.inference_mode()
    def generate_batch(self, ctx: VisualContext, selected_lists: List[List[int]], max_new_tokens: int) -> List[Dict[str, Any]]:
        """Batch multiple same-k arms for a single (uid, shift_key) with ZERO padding."""
        B = len(selected_lists)
        if B == 1:
            return [self.generate_single(ctx, selected_lists[0], max_new_tokens)]
        if self.model_kind == "qwen35" and hasattr(self.model.model, "rope_deltas"):
            self.model.model.rope_deltas = None

        embs, poss = [], []
        for sl in selected_lists:
            e, p = self._build_prefix(ctx, sl)
            embs.append(e)
            poss.append(p)
        prefix = torch.cat(embs, dim=0)  # (B, plen, H)
        plen = prefix.shape[1]
        if self.model_kind == "qwen35":
            positions = torch.cat(poss, dim=1)  # (4, B, plen)
            last_pos = positions[:, :, -1:].clone()
        else:
            positions = torch.cat(poss, dim=0)  # (B, plen)
            last_pos = positions[:, -1:].clone()

        output = self.model(
            inputs_embeds=prefix,
            attention_mask=torch.ones((B, plen), dtype=torch.long, device=self.device),
            position_ids=positions,
            cache_position=torch.arange(plen, device=self.device),
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
        past = output.past_key_values
        gen_lists = [[] for _ in range(B)]
        lp_lists = [[] for _ in range(B)]
        done = [False] * B

        for step in range(max_new_tokens):
            logits = output.logits[:, -1].float()  # (B, V)
            lp = F.log_softmax(logits, dim=-1)
            toks = torch.argmax(logits, dim=-1)  # (B,)
            toks_cpu = toks.tolist()
            for i in range(B):
                if not done[i]:
                    tid = int(toks_cpu[i])
                    gen_lists[i].append(tid)
                    lp_lists[i].append(float(lp[i, tid].item()))
                    if tid in self.stop_ids:
                        done[i] = True
            if all(done):
                break
            length = plen + step + 1
            output = self.model(
                input_ids=toks.view(B, 1),
                attention_mask=torch.ones((B, length), dtype=torch.long, device=self.device),
                position_ids=last_pos + (step + 1),
                cache_position=torch.tensor([length - 1], device=self.device),
                past_key_values=past,
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
            past = output.past_key_values

        outs = []
        for i in range(B):
            outs.append({
                "prediction": self.tokenizer.decode(gen_lists[i], skip_special_tokens=True).strip(),
                "mean_logprob": float(np.mean(lp_lists[i])) if lp_lists[i] else float("nan"),
                "n_generated": len(gen_lists[i]),
            })
        return outs


# ---- Load eligible DivPrune records from VTC-AUDIT public parquet ----
def load_eligible_items(model_slug: str) -> pd.DataFrame:
    pq = VTC_PUBLIC / model_slug / "results.parquet"
    df = pd.read_parquet(pq)
    full_c = df[(df["method"] == "full") & (df["shift_key"] == "clean")].set_index("uid")["full_credit"].astype(bool)
    full_s = df[(df["method"] == "full") & (df["shift_key"] != "clean")].set_index(["uid", "shift_key"])["full_credit"].astype(bool)
    dp = df[df["method"] == "divprune"]
    comp_c = dp[(dp["shift_key"] == "clean") & (dp["support_mode"] == "clean")].set_index("uid")["full_credit"].astype(bool)
    dyn = dp[(dp["shift_key"] != "clean") & (dp["support_mode"] == "dynamic")].copy()
    frz = dp[(dp["shift_key"] != "clean") & (dp["support_mode"] == "frozen")].set_index(["uid", "shift_key"])[["prediction", "score", "full_credit"]]

    dyn["full_clean_ok"] = dyn["uid"].map(full_c).values
    dyn["comp_clean_ok"] = dyn["uid"].map(comp_c).values
    idx = pd.MultiIndex.from_arrays([dyn["uid"], dyn["shift_key"]])
    dyn["full_shift_ok"] = full_s.reindex(idx).values
    dyn["eligible"] = dyn["full_clean_ok"] & dyn["comp_clean_ok"] & dyn["full_shift_ok"]
    dyn["ref_dyn_pred"] = dyn["prediction"]
    dyn["ref_dyn_score"] = dyn["score"].astype(float)
    dyn["ref_dyn_fc"] = dyn["full_credit"].astype(int)
    dyn["ref_frz_pred"] = frz.reindex(idx)["prediction"].values
    dyn["ref_frz_score"] = frz.reindex(idx)["score"].astype(float).values
    dyn["ref_frz_fc"] = frz.reindex(idx)["full_credit"].astype(int).values

    elig = dyn[dyn["eligible"]].sort_values(["bench", "uid", "shift_key"]).reset_index(drop=True)
    return elig


def init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS arm_results (
            uid TEXT NOT NULL,
            shift_key TEXT NOT NULL,
            arm TEXT NOT NULL,
            bench TEXT NOT NULL,
            shift_family TEXT NOT NULL,
            cluster_id TEXT NOT NULL,
            d_swapped INTEGER NOT NULL,
            d_arm INTEGER NOT NULL,
            prediction TEXT NOT NULL,
            score REAL NOT NULL,
            full_credit INTEGER NOT NULL,
            mean_logprob REAL,
            n_generated INTEGER,
            PRIMARY KEY (uid, shift_key, arm)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS pair_done (
            uid TEXT NOT NULL,
            shift_key TEXT NOT NULL,
            n_arms INTEGER NOT NULL,
            elapsed_s REAL NOT NULL,
            PRIMARY KEY (uid, shift_key)
        )
    """)
    conn.commit()
    return conn


def select_gate0_200(elig: pd.DataFrame) -> pd.DataFrame:
    """Deterministic stratified sample of 200 eligible items across 4 benches x 8 shifts (32 cells)."""
    rng = np.random.default_rng(prereg_seed("E1", "gate0_200", SEED))
    chosen_idx = []
    groups = list(elig.groupby(["bench", "shift_key"], sort=True))
    # 32 cells -> 6 per cell = 192 + 8 extra from first 8 cells = 200
    for gi, ((b, s), g) in enumerate(groups):
        take = 7 if gi < 8 else 6
        take = min(take, len(g))
        picks = rng.choice(g.index.to_numpy(), size=take, replace=False).tolist()
        chosen_idx.extend(picks)
    sub = elig.loc[sorted(chosen_idx)].reset_index(drop=True)
    return sub


def compute_e1_stats(conn: sqlite3.Connection, elig: pd.DataFrame, model_kind: str) -> Dict[str, Any]:
    """Compute exact PREREG_E1_v1.0 statistics (16-cell macro SCFR, B=2000 stratified cluster bootstrap)."""
    df = pd.read_sql_query("SELECT uid, shift_key, arm, bench, shift_family, cluster_id, d_swapped, d_arm, score, full_credit FROM arm_results", conn)
    piv_fc = df.pivot(index=["uid", "shift_key"], columns="arm", values="full_credit").astype(float)
    piv_sc = df.pivot(index=["uid", "shift_key"], columns="arm", values="score").astype(float)
    meta = elig.set_index(["uid", "shift_key"])[["bench", "shift_family", "cluster_id", "ref_dyn_fc", "ref_frz_fc"]]
    common = meta.index.intersection(piv_fc.index)
    meta = meta.loc[common]
    piv_fc = piv_fc.loc[common]
    piv_sc = piv_sc.loc[common]

    # Build arm failure rate arrays per item
    def arm_fail(piv, name):
        if name in ("dynamic", "frozen"):
            return 1.0 - piv[name].to_numpy(float)
        cols = [f"{name}:{r}" for r in range(5)]
        return 1.0 - piv[cols].mean(axis=1).to_numpy(float)

    arms = ["dynamic", "frozen", "Null-Uniform", "Null-Spatial", "Null-Alt"]
    fail_fc = {a: arm_fail(piv_fc, a) for a in arms}
    fail_sc = {a: arm_fail(piv_sc, a) for a in arms}

    # Replay agreement over all evaluated items
    dyn_match = float((piv_fc["dynamic"].to_numpy(int) == meta["ref_dyn_fc"].to_numpy(int)).mean())
    frz_match = float((piv_fc["frozen"].to_numpy(int) == meta["ref_frz_fc"].to_numpy(int)).mean())

    # 16-cell (bench, shift_family) macro average + stratified cluster_id bootstrap (B=2000, seed=42)
    benches = sorted(meta["bench"].unique().tolist())
    families = sorted(meta["shift_family"].unique().tolist())
    rng = np.random.default_rng(SEED)
    clusters_by_b = {b: sorted(meta.loc[meta["bench"] == b, "cluster_id"].unique().tolist()) for b in benches}
    boot_idx_by_b = {b: rng.integers(0, len(clusters_by_b[b]), size=(BOOT, len(clusters_by_b[b]))) for b in benches}

    def macro_point_and_boot(fail_dict):
        cell_pts = {a: [] for a in arms}
        cell_bs = {a: [] for a in arms}
        meta_reset = meta.reset_index()
        for b in benches:
            cl_list = clusters_by_b[b]
            cl_to_i = {c: i for i, c in enumerate(cl_list)}
            idx_b = boot_idx_by_b[b]
            for f in families:
                m = (meta_reset["bench"] == b) & (meta_reset["shift_family"] == f)
                pos = np.nonzero(m.to_numpy())[0]
                if len(pos) == 0:
                    continue
                ci = np.asarray([cl_to_i[c] for c in meta_reset.loc[m, "cluster_id"]], dtype=np.int64)
                den_c = np.bincount(ci, minlength=len(cl_list)).astype(float)
                den_bs = den_c[idx_b].sum(axis=1)
                good = den_bs > 0
                for a in arms:
                    v = fail_dict[a][pos]
                    cell_pts[a].append(float(v.mean()))
                    num_c = np.bincount(ci, weights=v, minlength=len(cl_list))
                    num_bs = num_c[idx_b].sum(axis=1)
                    reps = np.divide(num_bs, den_bs, out=np.full(BOOT, np.nan), where=good)
                    cell_bs[a].append(reps)
        pts = {a: float(np.mean(cell_pts[a])) for a in arms}
        bss = {a: np.nanmean(np.stack(cell_bs[a], axis=1), axis=1) for a in arms}
        return pts, bss

    def pack_diff(pt, bs, scale=100.0):
        use = bs[np.isfinite(bs)]
        lo, hi = np.percentile(use, [2.5, 97.5])
        k_le0 = int(np.count_nonzero(use <= 1e-12))
        k_ge0 = int(np.count_nonzero(use >= -1e-12))
        p_gt0 = (k_le0 + 1) / (len(use) + 1)
        p_lt0 = (k_ge0 + 1) / (len(use) + 1)
        return {
            "est": float(pt * scale),
            "lo": float(lo * scale),
            "hi": float(hi * scale),
            "valid_B": int(len(use)),
            "b_le0": k_le0,
            "p_one_gt0": float(p_gt0),
            "p_two": float(min(1.0, 2.0 * min(p_gt0, p_lt0))),
        }

    def summarize(fail_dict):
        pts, bss = macro_point_and_boot(fail_dict)
        dyn_m_frz_pt = pts["dynamic"] - pts["frozen"]
        dyn_m_frz_bs = bss["dynamic"] - bss["frozen"]
        out = {
            "macro_scfr_pct": {a: float(pts[a] * 100.0) for a in arms},
            "dynamic_minus_frozen_pp": pack_diff(dyn_m_frz_pt, dyn_m_frz_bs, 100.0),
            "nulls": {},
        }
        for null_name in ["Null-Spatial", "Null-Uniform", "Null-Alt"]:
            t1_pt = pts[null_name] - pts["frozen"]
            t1_bs = bss[null_name] - bss["frozen"]
            t3_pt = pts["dynamic"] - pts[null_name]
            t3_bs = bss["dynamic"] - bss[null_name]
            valid_den = dyn_m_frz_bs > 1e-12
            phi_bs = np.divide(t1_bs, dyn_m_frz_bs, out=np.full(BOOT, np.nan), where=valid_den)
            phi_pt = (t1_pt / dyn_m_frz_pt) if dyn_m_frz_pt > 1e-12 else float("nan")
            out["nulls"][null_name] = {
                "T1_null_minus_frozen_pp": pack_diff(t1_pt, t1_bs, 100.0),
                "T2_phi_pct": pack_diff(phi_pt, phi_bs, 100.0),
                "T3_dynamic_minus_null_pp": pack_diff(t3_pt, t3_bs, 100.0),
            }
        return out

    # Also compute pooled overall (unweighted) sensitivity
    pooled_pts = {a: float(fail_fc[a].mean() * 100.0) for a in arms}
    # Alt swap mismatch stats
    alt_sub = df[df["arm"].str.startswith("Null-Alt:")]
    mean_abs_alt_diff = float(np.abs(alt_sub["d_arm"] - alt_sub["d_swapped"]).mean()) if len(alt_sub) else None

    primary = summarize(fail_fc)
    t1_sp = primary["nulls"]["Null-Spatial"]["T1_null_minus_frozen_pp"]
    # Conservative M=3 gate1 pre-check: 3*p < 0.05 and lo > 0
    gate1_pass_m3 = bool((3.0 * t1_sp["p_one_gt0"] < 0.05) and (t1_sp["lo"] > 0.0))

    return {
        "model_kind": model_kind,
        "n_eligible_evaluated": int(len(common)),
        "n_eligible_expected": int(len(elig)),
        "replay_match_dynamic": dyn_match,
        "replay_match_frozen": frz_match,
        "mean_abs_d_mismatch_null_alt": mean_abs_alt_diff,
        "primary_macro_full_credit": primary,
        "secondary_macro_partial_score": summarize(fail_sc),
        "pooled_unweighted_scfr_pct": pooled_pts,
        "gate1_pass_under_fixed_M3": gate1_pass_m3,
    }


def run_model(model_kind: str, mode: str, batch_size: int):
    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False

    cfg = MODEL_CONFIGS[model_kind]
    slug = cfg["model_slug"]
    out_dir = RUNS_DIR / f"e1_{slug}"
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "progress.json"

    records = {r["uid"]: r for r in json.loads((DATA_DIR / "records_seed42.json").read_text(encoding="utf-8"))}
    elig = load_eligible_items(slug)
    print(f"[e1] {model_kind} ({slug}): {len(elig)} eligible items across {elig['uid'].nunique()} unique uids", flush=True)

    runner = VLMRunner(model_kind)

    # ---- Gate 0 (always runs or loads verified gate0_report.json) ----
    gate0_path = out_dir / "gate0_report.json"
    if mode == "gate0" or not gate0_path.exists():
        g0_df = select_gate0_200(elig)
        print(f"[gate0] Replaying {len(g0_df)} stratified items (single + batch parity test)...", flush=True)
        t0 = time.time()
        dyn_ok_1, frz_ok_1 = 0, 0
        dyn_ok_b, frz_ok_b = 0, 0
        parity_dyn, parity_frz = 0, 0
        pred_exact_dyn, pred_exact_frz = 0, 0
        score_errs = []
        score_signed_diffs = []

        for idx_i, row in enumerate(g0_df.itertuples(index=False)):
            rec = records[row.uid]
            img = Image.open(DATA_DIR / rec["image_rel"]).convert("RGB")
            shifted_img = apply_shift(img, SHIFT_SPECS[row.shift_key], row.uid)
            ctx = runner.prepare_context(rec, shifted_img)
            sel_dyn = json.loads(row.selected)
            sel_frz = json.loads(row.clean_selected)
            mnt = MAX_NEW_TOKENS[row.bench]

            # Single-arm exact replay
            o_dyn1 = runner.generate_single(ctx, sel_dyn, mnt)
            o_frz1 = runner.generate_single(ctx, sel_frz, mnt)
            sc_dyn1 = score_record(row.bench, o_dyn1["prediction"], rec)
            sc_frz1 = score_record(row.bench, o_frz1["prediction"], rec)
            fc_dyn1 = int(sc_dyn1 >= 1.0 - SCORE_EPS)
            fc_frz1 = int(sc_frz1 >= 1.0 - SCORE_EPS)

            dyn_ok_1 += int(fc_dyn1 == int(row.ref_dyn_fc))
            frz_ok_1 += int(fc_frz1 == int(row.ref_frz_fc))
            pred_exact_dyn += int(o_dyn1["prediction"] == str(row.ref_dyn_pred))
            pred_exact_frz += int(o_frz1["prediction"] == str(row.ref_frz_pred))
            score_errs.append(abs(sc_dyn1 - float(row.ref_dyn_score)))
            score_errs.append(abs(sc_frz1 - float(row.ref_frz_score)))
            score_signed_diffs.append(sc_dyn1 - float(row.ref_dyn_score))
            score_signed_diffs.append(sc_frz1 - float(row.ref_frz_score))

            # Batched parity check (2-arm batch vs single), with safe fallback if model adapter disallows batching
            try:
                o_bat = runner.generate_batch(ctx, [sel_dyn, sel_frz], mnt)
                fc_dynb = int(score_record(row.bench, o_bat[0]["prediction"], rec) >= 1.0 - SCORE_EPS)
                fc_frzb = int(score_record(row.bench, o_bat[1]["prediction"], rec) >= 1.0 - SCORE_EPS)
                dyn_ok_b += int(fc_dynb == int(row.ref_dyn_fc))
                frz_ok_b += int(fc_frzb == int(row.ref_frz_fc))
                parity_dyn += int(fc_dynb == fc_dyn1)
                parity_frz += int(fc_frzb == fc_frz1)
            except Exception as be:
                if idx_i == 0:
                    print(f"[gate0] batch check disabled due to: {be}", flush=True)

            if (idx_i + 1) % 40 == 0 or (idx_i + 1) == len(g0_df):
                el = time.time() - t0
                print(
                    f"[gate0] {idx_i+1}/{len(g0_df)} ({el:.1f}s) | single fc match dyn={dyn_ok_1/(idx_i+1)*100:.2f}% frz={frz_ok_1/(idx_i+1)*100:.2f}% "
                    f"| batch parity={0.5*(parity_dyn+parity_frz)/(idx_i+1)*100:.2f}%",
                    flush=True,
                )

        n_g0 = len(g0_df)
        fc_match_single = 0.5 * (dyn_ok_1 + frz_ok_1) / n_g0
        fc_match_batch = 0.5 * (dyn_ok_b + frz_ok_b) / n_g0
        batch_parity = 0.5 * (parity_dyn + parity_frz) / n_g0
        mae_score = float(np.mean(score_errs))
        abs_mean_score_bias = float(abs(np.mean(score_signed_diffs)))
        gate0_pass = bool(fc_match_single >= 0.98 and abs_mean_score_bias < 0.01)
        use_batch_ok = bool(fc_match_batch >= 0.985 and batch_parity >= 0.995)

        g0_rep = {
            "model_kind": model_kind,
            "n_items": n_g0,
            "elapsed_s": time.time() - t0,
            "single_fc_match_dynamic": dyn_ok_1 / n_g0,
            "single_fc_match_frozen": frz_ok_1 / n_g0,
            "single_fc_match_overall": fc_match_single,
            "single_pred_exact_dynamic": pred_exact_dyn / n_g0,
            "single_pred_exact_frozen": pred_exact_frz / n_g0,
            "single_score_mae": mae_score,
            "single_abs_mean_score_bias": abs_mean_score_bias,
            "batch_fc_match_overall": fc_match_batch,
            "batch_vs_single_parity": batch_parity,
            "gate0_pass": gate0_pass,
            "recommended_use_batch": use_batch_ok,
        }
        gate0_path.write_text(json.dumps(g0_rep, indent=2), encoding="utf-8")
        print(f"[gate0] RESULT: {json.dumps(g0_rep, indent=2)}", flush=True)
        if not gate0_pass:
            status_path.write_text(json.dumps({"status": "STOPPED_AT_GATE0", "gate0": g0_rep}, indent=2), encoding="utf-8")
            raise RuntimeError(f"Gate 0 FAILED for {model_kind}: fc_match={fc_match_single:.4f}, mae={mae_score:.4f}")
        if mode == "gate0":
            return

    g0_rep = json.loads(gate0_path.read_text(encoding="utf-8"))
    if not g0_rep.get("gate0_pass", False):
        raise RuntimeError(f"Gate 0 previously failed for {model_kind}; refusing full run.")
    eff_bs = batch_size if (batch_size > 1 and g0_rep.get("recommended_use_batch", False)) else 1
    print(f"[e1] Starting FULL run for {model_kind} with effective arm batch_size={eff_bs} (recommended_use_batch={g0_rep.get('recommended_use_batch')})", flush=True)

    # ---- Full 17-arm evaluation grouped by uid (clean context computed ONCE per uid!) ----
    db_path = out_dir / "e1_results.sqlite"
    conn = init_db(db_path)
    done_pairs = set(conn.execute("SELECT uid, shift_key FROM pair_done").fetchall())
    total_pairs = len(elig)
    print(f"[e1] Resuming: {len(done_pairs)}/{total_pairs} pairs already done.", flush=True)

    t_start = time.time()
    n_done_session = 0
    uid_groups = list(elig.groupby("uid", sort=False))

    for ug_idx, (uid, group) in enumerate(uid_groups):
        pending_rows = [r for r in group.itertuples(index=False) if (r.uid, r.shift_key) not in done_pairs]
        if not pending_rows:
            continue

        rec = records[uid]
        clean_img = Image.open(DATA_DIR / rec["image_rel"]).convert("RGB")
        # Compute clean visual embeddings ONCE per uid for Null-Alt pool!
        clean_ctx = runner.prepare_context(rec, clean_img)
        k_val = int(pending_rows[0].k)
        alt_pool = build_divprune_alt_pool(clean_ctx.visual_embeds, k_val, model_kind, uid, n_cand=32)
        del clean_ctx

        for row in pending_rows:
            t_pair = time.time()
            sel_dyn = json.loads(row.selected)
            sel_frz = json.loads(row.clean_selected)
            n_vis = int(row.n_visual_tokens)
            d_swap = len(set(sel_frz) - set(sel_dyn))
            mnt = MAX_NEW_TOKENS[row.bench]

            shifted_img = apply_shift(clean_img, SHIFT_SPECS[row.shift_key], uid)
            ctx = runner.prepare_context(rec, shifted_img)
            assert ctx.n_visual_tokens == n_vis, f"n_vis mismatch {ctx.n_visual_tokens} vs {n_vis}"
            assert (ctx.grid_t, ctx.grid_h, ctx.grid_w) == (int(row.grid_t), int(row.grid_h), int(row.grid_w)), "grid mismatch"

            # Build all 17 arm definitions
            arm_specs: List[Tuple[str, List[int], int]] = [
                ("dynamic", sel_dyn, d_swap),
                ("frozen", sel_frz, 0),
            ]
            if d_swap == 0:
                # Zero-swap mathematical identity: Null-Uniform and Null-Spatial equal frozen; Null-Alt still uses closest alt pool
                pass
            for r_idx in range(5):
                s_u = sample_null_uniform(n_vis, sel_frz, d_swap, prereg_seed("E1", "uniform", model_kind, uid, row.shift_key, r_idx))
                arm_specs.append((f"Null-Uniform:{r_idx}", s_u, d_swap))
            for r_idx in range(5):
                s_s = sample_null_spatial(
                    n_vis, int(row.grid_t), int(row.grid_h), int(row.grid_w),
                    sel_frz, sel_dyn, prereg_seed("E1", "spatial", model_kind, uid, row.shift_key, r_idx),
                )
                arm_specs.append((f"Null-Spatial:{r_idx}", s_s, d_swap))
            alt_sols, alt_ds = select_null_alt_5(alt_pool, sel_frz, d_swap)
            for r_idx in range(5):
                arm_specs.append((f"Null-Alt:{r_idx}", alt_sols[r_idx], alt_ds[r_idx]))

            # Deduplicate identical sorted selections within this (uid, shift_key) to avoid redundant forward passes!
            uniq_keys: List[Tuple[int, ...]] = []
            key_to_out: Dict[Tuple[int, ...], Dict[str, Any]] = {}
            for _, sel_list, _ in arm_specs:
                tk = tuple(sorted(sel_list))
                if tk not in key_to_out:
                    key_to_out[tk] = None
                    uniq_keys.append(tk)

            # Evaluate unique selections in memory-safe chunks
            cur_bs = min(eff_bs, 4) if (k_val > 500) else eff_bs
            for b0 in range(0, len(uniq_keys), cur_bs):
                chunk_keys = uniq_keys[b0:b0 + cur_bs]
                chunk_lists = [list(tk) for tk in chunk_keys]
                try:
                    outs = runner.generate_batch(ctx, chunk_lists, mnt)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    outs = [runner.generate_single(ctx, sl, mnt) for sl in chunk_lists]
                for tk, o in zip(chunk_keys, outs):
                    key_to_out[tk] = o

            # Insert all 17 arms into SQLite
            rows_to_insert = []
            for arm_name, sel_list, d_arm in arm_specs:
                o = key_to_out[tuple(sorted(sel_list))]
                sc = score_record(row.bench, o["prediction"], rec)
                fc = int(sc >= 1.0 - SCORE_EPS)
                rows_to_insert.append((
                    uid, row.shift_key, arm_name, row.bench, row.shift_family, row.cluster_id,
                    int(d_swap), int(d_arm), o["prediction"], float(sc), fc,
                    float(o["mean_logprob"]), int(o["n_generated"]),
                ))
            conn.executemany(
                "INSERT OR REPLACE INTO arm_results VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                rows_to_insert,
            )
            dt_pair = time.time() - t_pair
            conn.execute(
                "INSERT OR REPLACE INTO pair_done VALUES (?,?,?,?)",
                (uid, row.shift_key, len(arm_specs), dt_pair),
            )
            done_pairs.add((uid, row.shift_key))
            n_done_session += 1
            del ctx

            if n_done_session % 20 == 0 or len(done_pairs) == total_pairs:
                conn.commit()
                elapsed = time.time() - t_start
                rate = n_done_session / max(elapsed, 1e-6)
                rem = total_pairs - len(done_pairs)
                eta_min = (rem / max(rate, 1e-6)) / 60.0
                prog = {
                    "status": "RUNNING",
                    "model_kind": model_kind,
                    "done_pairs": len(done_pairs),
                    "total_pairs": total_pairs,
                    "pct": round(100.0 * len(done_pairs) / total_pairs, 2),
                    "rate_pairs_per_sec": round(rate, 3),
                    "eta_minutes": round(eta_min, 1),
                    "elapsed_minutes": round(elapsed / 60.0, 1),
                    "eff_batch_size": eff_bs,
                    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                status_path.write_text(json.dumps(prog, indent=2), encoding="utf-8")
                if n_done_session % 100 == 0 or len(done_pairs) == total_pairs:
                    print(
                        f"[e1/{model_kind}] {len(done_pairs)}/{total_pairs} ({prog['pct']:.1f}%) | "
                        f"{rate:.2f} pairs/s | ETA {eta_min:.1f} min",
                        flush=True,
                    )

        if ug_idx % 50 == 0:
            torch.cuda.empty_cache()

    conn.commit()
    # Final stats computation
    print(f"[e1/{model_kind}] Computing preregistered statistics (B={BOOT})...", flush=True)
    metrics = compute_e1_stats(conn, elig, model_kind)
    metrics["gate0"] = g0_rep
    metrics["total_session_seconds"] = time.time() - t_start
    metrics_path = out_dir / f"metrics_e1_{slug}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Write Markdown summary
    prim = metrics["primary_macro_full_credit"]
    lines = [
        f"# E1 Audit Report — {model_kind} ({slug})",
        "",
        f"- Eligible items evaluated: `{metrics['n_eligible_evaluated']} / {metrics['n_eligible_expected']}`",
        f"- Full-run replay match: dynamic `{metrics['replay_match_dynamic']*100:.2f}%`, frozen `{metrics['replay_match_frozen']*100:.2f}%`",
        f"- Gate 0 match: `{g0_rep['single_fc_match_overall']*100:.2f}%` (batch parity `{g0_rep['batch_vs_single_parity']*100:.2f}%`, used batch_size=`{eff_bs}`)",
        f"- Mean |d_alt - d_real| (Null-Alt): `{metrics['mean_abs_d_mismatch_null_alt']:.2f}` tokens",
        f"- **Gate 1 Pass under fixed M=3 Holm (`3*p < 0.05` & `CI_lo > 0`)**: **`{metrics['gate1_pass_under_fixed_M3']}`**",
        "",
        "## Primary 16-Cell Macro SCFR (`full_credit`, B=2000 stratified cluster bootstrap)",
        "",
        f"- Dynamic SCFR: `{prim['macro_scfr_pct']['dynamic']:.2f}%` | Frozen SCFR: `{prim['macro_scfr_pct']['frozen']:.2f}%` | `dynamic − frozen`: `{prim['dynamic_minus_frozen_pp']['est']:+.2f} [{prim['dynamic_minus_frozen_pp']['lo']:+.2f}, {prim['dynamic_minus_frozen_pp']['hi']:+.2f}] pp`",
        "",
        "| Null Control | Null SCFR (%) | T1 (`Null − Frozen`, pp) [95% CI] | T1 raw p | T2 (`φ`, %) [95% CI] | T3 (`Dyn − Null`, pp) [95% CI] | T3 two-sided p |",
        "|---|---:|---|---:|---|---|---:|",
    ]
    for nn in ["Null-Spatial", "Null-Uniform", "Null-Alt"]:
        r = prim["nulls"][nn]
        t1, t2, t3 = r["T1_null_minus_frozen_pp"], r["T2_phi_pct"], r["T3_dynamic_minus_null_pp"]
        lines.append(
            f"| **{nn}** | {prim['macro_scfr_pct'][nn]:.2f} | "
            f"{t1['est']:+.2f} [{t1['lo']:+.2f}, {t1['hi']:+.2f}] | {t1['p_one_gt0']:.6f} | "
            f"{t2['est']:.1f} [{t2['lo']:.1f}, {t2['hi']:.1f}] | "
            f"{t3['est']:+.2f} [{t3['lo']:+.2f}, {t3['hi']:+.2f}] | {t3['p_two']:.6f} |"
        )
    rep_path = out_dir / f"REPORT_e1_{slug}.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Write final progress.json BEFORE SHA256SUMS.txt so every file matches 100%
    conn.close()
    final_prog = {
        "status": "ALL_DONE",
        "model_kind": model_kind,
        "done_pairs": len(done_pairs),
        "total_pairs": total_pairs,
        "gate1_pass_under_fixed_M3": metrics["gate1_pass_under_fixed_M3"],
        "t1_spatial_pp": prim["nulls"]["Null-Spatial"]["T1_null_minus_frozen_pp"]["est"],
        "phi_spatial_pct": prim["nulls"]["Null-Spatial"]["T2_phi_pct"]["est"],
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    status_path.write_text(json.dumps(final_prog, indent=2), encoding="utf-8")

    sha_lines = []
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS.txt" and not p.name.endswith(("-wal", "-shm")):
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            sha_lines.append(f"{h}  {p.name}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["internvl35", "ov2", "qwen35"])
    ap.add_argument("--mode", default="full", choices=["gate0", "full"])
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    run_model(args.model, args.mode, args.batch_size)
