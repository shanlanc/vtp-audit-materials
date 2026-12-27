"""Run a FastV answer-stability comparison on the exact FP16 LLaVA checkpoint."""

import argparse
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np


ROOT = Path(__file__).resolve().parent
MODEL = "llava-hf/llava-1.5-7b-hf"
REVISION = "b234b804b114d9e37bb655e11cbbb5f5e971b7a9"
K, T, D, M, TOKENS = 2, 32, 4096, 11008, 576
RATIOS = ("0.5", "0.75")
KEEP = {"0.5": 288, "0.75": 144}
EPS = {"clean": 0, "rnd_eps4": 4, "adv_eps2": 2, "adv_eps4": 4, "adv_eps8": 8}
PRIMARY_METHODS = ("full", "fastv0.5", "fastv0.75", "random0.5", "random0.75")
QUESTIONS = (
    "Is there a person in the image?", "Is there a car in the image?", "Is there a dog in the image?",
    "Is this photo taken outdoors?", "Is there text in the image?", "Is there a table in the image?",
)
LOG = logging.getLogger("exp3")


def args_for_main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--img_dir", type=Path, default=ROOT / "data" / "images")
    p.add_argument("--pope_file", type=Path)
    p.add_argument("--model_dir", type=Path, default=ROOT / "data" / "llava-full")
    p.add_argument("--out_dir", type=Path, default=ROOT / "results_exp3")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch_size", type=int, default=6, help="Maximum prompt batch in a decoder layer")
    p.add_argument("--stage", choices=("all", "smoke", "analyze"), default="all")
    args = p.parse_args()
    if args.n < 5 or args.batch_size < 1 or not 0 <= args.seed < 2**32:
        p.error("Use n >= 5, batch_size >= 1, and 0 <= seed < 2**32.")
    return args


def atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".part", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            write(handle)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def write_json(path, data):
    payload = (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    atomic(path, lambda stream: stream.write(payload))


def write_text(path, text):
    atomic(path, lambda stream: stream.write(text.encode("utf-8")))


def digest(*parts):
    return hashlib.blake2b("\0".join(map(str, parts)).encode("utf-8"), digest_size=12).hexdigest()


def seed_of(*parts):
    return int(digest(*parts)[:16], 16)


def selection(args):
    base = args.img_dir.resolve()
    if not base.is_dir():
        raise ValueError(f"Image directory not found: {base}")
    if args.pope_file:
        grouped = OrderedDict()
        with args.pope_file.open(encoding="utf-8-sig") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                label = row["label"]
                if isinstance(label, str):
                    label = {"yes": 1, "no": 0, "1": 1, "0": 0}.get(label.strip().lower())
                if label not in (0, 1) or not isinstance(row["text"], str) or not row["text"].strip():
                    raise ValueError("Each POPE row requires a nonempty question and yes/no label")
                questions = grouped.setdefault(row["image"], [])
                if len(questions) < 6:
                    questions.append({"text": row["text"].strip(), "label": int(label)})
        names = sorted(grouped)
        random.Random(args.seed).shuffle(names)
    else:
        with (ROOT / "results" / "per_image.csv").open(encoding="utf-8", newline="") as handle:
            names = [row["image"] for row in csv.DictReader(handle) if row["condition"] == "clean"]
        grouped = {name: [{"text": q, "label": None} for q in QUESTIONS] for name in names}
    if len(names) < args.n:
        raise ValueError(f"Requested {args.n} distinct images, only {len(names)} listed")

    images = []
    for name in names[:args.n]:
        path = (base / name).resolve()
        if not path.is_relative_to(base):
            raise ValueError(f"Image path escapes --img_dir: {name}")
        try:
            stamp = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as error:
            LOG.warning("Cannot fingerprint %s; it will be checked as a sample: %s", name, error)
            stamp = "unreadable"
        image_key = digest(REVISION, args.seed, name, stamp)
        question_key = digest(image_key, json.dumps(grouped[name], sort_keys=True))
        images.append(dict(image=name, path=str(path), image_key=image_key, key=question_key, questions=grouped[name]))
    return dict(n=args.n, seed=args.seed, source="POPE" if args.pope_file else "通用问题",
                has_labels=bool(args.pope_file), model_revision=REVISION, images=images)


def gpu_preflight(device):
    command = ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"]
    index = int(device.partition(":")[2] or 0)
    deadline = time.monotonic() + 8 * 3600
    while True:
        info = subprocess.run(command, check=True, capture_output=True, text=True)
        gpu = next((row for row in csv.reader(io.StringIO(info.stdout)) if int(row[0]) == index), None)
        if gpu is None:
            raise RuntimeError(f"nvidia-smi did not report {device}")
        _, name, total, free = gpu
        total, free = int(total), int(free)
        LOG.info("GPU %s total=%d MiB free=%d MiB", name.strip(), total, free)
        if free >= 16384 or total < 16384 or (ROOT / "results_exp2" / "summary.md").is_file():
            return
        if time.monotonic() >= deadline:
            LOG.info("Reached the eight-hour GPU wait limit; trying exact layer streaming")
            return
        LOG.info("Waiting for GPU memory or experiment 2 summary; next check in five minutes")
        time.sleep(min(300, max(0, deadline - time.monotonic())))


def ensure_model(directory):
    from huggingface_hub import hf_hub_download

    files = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "config.json",
             "model.safetensors.index.json", *(f"model-{i:05d}-of-00003.safetensors" for i in (1, 2, 3)))
    for filename in files:
        if not (directory / filename).is_file():
            LOG.info("Downloading pinned checkpoint file %s", filename)
            hf_hub_download(MODEL, filename, revision=REVISION, local_dir=directory)


def prompt(question):
    return f"USER: <image>\n{question} Answer the question using a single word or phrase. ASSISTANT:"


def answer_ids(tokenizer, questions):
    result = []
    for question in questions:
        text = prompt(question)
        stem = tokenizer.encode(text)
        pair = []
        for word in (" Yes", " No"):
            whole = tokenizer.encode(text + word)
            if whole[:len(stem)] != stem or len(whole) != len(stem) + 1:
                raise ValueError(f"Answer continuation is not one context token: {word!r}")
            pair.append(whole[-1])
        result.append(tuple(pair))
    if len(set(result)) != 1 or result[0][0] == result[0][1]:
        raise ValueError("Inconsistent contextual Yes and No token IDs")
    return result[0]


@dataclass
class State:
    hidden: object
    position: object
    valid: object
    mask: object
    rotary: tuple
    last: object


class StreamedLlava:
    """Use the installed HF decoder blocks with original FP16 weights, one block at a time."""

    def __init__(self, args, files):
        from safetensors import safe_open
        import torch
        import transformers
        from transformers import AutoTokenizer, LlavaConfig, LlavaForConditionalGeneration
        from exp1_spectral_entropy import load_vision, load_pixels, check_official_features, patch_features, pgd, cosine_distance

        self.torch = torch
        self.device = torch.device(args.device)
        self.batch_size = args.batch_size
        self.half = torch.float16
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("This exact FP16 layer-streaming experiment needs CUDA")
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, use_fast=True)
        cfg = LlavaConfig.from_pretrained(args.model_dir, local_files_only=True)
        cfg._attn_implementation = "sdpa"
        with torch.device("meta"):
            self.model = LlavaForConditionalGeneration(cfg).eval().requires_grad_(False)
        self.core = self.model.model
        self.text = self.core.language_model
        if not hasattr(self.text, "layers") or not hasattr(self.text, "rotary_emb"):
            raise RuntimeError("The installed HF model does not expose the expected Llama decoder blocks")
        if (len(self.text.layers), cfg.text_config.hidden_size, cfg.text_config.intermediate_size) != (T, D, M):
            raise ValueError("Checkpoint has unexpected language model dimensions")
        self.image_id = cfg.image_token_id
        self.pad_id = self.tokenizer.pad_token_id
        if self.tokenizer.convert_tokens_to_ids("<image>") != self.image_id or self.pad_id is None:
            raise ValueError("Tokenizer image or pad token does not match the configured checkpoint")
        self.answer_ids = answer_ids(self.tokenizer, QUESTIONS)
        LOG.info("Transformers %s | Torch %s | model=%s | core=%s | decoder=%s", transformers.__version__, torch.__version__,
                 list(self.model._modules), list(self.core._modules), list(self.text._modules))
        LOG.info("Contextual next tokens ' Yes'=%s, ' No'=%s; image=%s; pad=%s", *self.answer_ids, self.image_id, self.pad_id)
        self.weights = json.loads((args.model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        self.shards = {name: files.enter_context(safe_open(args.model_dir / name, framework="pt", device="cpu"))
                       for name in sorted(set(self.weights.values()))}
        self.mount(self.text.embed_tokens, "language_model.model.embed_tokens.")
        self.mount(self.text.norm, "language_model.model.norm.")
        self.mount(self.model.lm_head, "language_model.lm_head.")
        # Nonpersistent rotary buffers are deliberately built in FP32 from the same HF config.
        self.text.rotary_emb = type(self.text.rotary_emb)(cfg.text_config).to(self.device)
        _, vision, self.processor, self.mean, self.std = load_vision(self.device)
        self.core.vision_tower = vision.vision_tower
        self.core.multi_modal_projector = vision.multi_modal_projector
        self.clip = getattr(self.core.vision_tower, "vision_model", self.core.vision_tower)
        self.load_pixels = load_pixels
        self.check_official_features = check_official_features
        self.patch_features = patch_features
        self.pgd = pgd
        self.cosine_distance = cosine_distance
        LOG.info("Weights are memory-mapped. Embedding, norm and head stay on CUDA; other FP16 blocks stream per layer.")

    def mount(self, module, prefix):
        state = {name: self.shards[self.weights[prefix + name]].get_tensor(prefix + name).to(self.device, dtype=self.half)
                 for name, _ in module.named_parameters()}
        module.load_state_dict(state, strict=True, assign=True)

    @contextmanager
    def layer(self, index):
        block = self.text.layers[index]
        try:
            self.mount(block, f"language_model.model.layers.{index}.")
            self.text.config._attn_implementation = "eager" if index == K - 1 else "sdpa"
            yield block
        finally:
            self.text.config._attn_implementation = "sdpa"
            block.to("meta")

    def pixels(self, image):
        return self.load_pixels([Path(image["path"])], self.processor, self.device)

    def validate_vision(self, image):
        self.check_official_features(self.model, self.core, self.clip, self.pixels(image), self.mean, self.std)
        LOG.info("Official image features verified on a real image, Z=(576, 4096).")

    def make_pixels(self, image, seed, saved_adv=None):
        torch = self.torch
        clean = self.pixels(image)
        gen = torch.Generator().manual_seed(seed_of(seed, image["image_key"], "rnd_eps4"))
        signs = torch.randint(0, 2, clean.shape, generator=gen, dtype=torch.int8).to(self.device)
        rnd = (clean + (4 / 255) * (2 * signs - 1)).clamp(0, 1)
        result = {"clean": clean, "rnd_eps4": rnd}
        with torch.no_grad():
            reference = self.patch_features(self.clip, (clean - self.mean) / self.std)
        for name, e in EPS.items():
            if not name.startswith("adv"):
                continue
            if saved_adv is not None:
                result[name] = torch.from_numpy(saved_adv[name]).to(self.device)
                continue
            gen = torch.Generator().manual_seed(seed_of(seed, image["image_key"], name))
            noise = torch.empty(clean.shape, dtype=torch.float32).uniform_(-1, 1, generator=gen).to(self.device)
            result[name] = self.pgd(self.clip, clean, reference, self.mean, self.std, e / 255, noise)
            if (result[name] - clean).abs().max().item() > e / 255 + 2e-7:
                raise ValueError(f"PGD exceeded the L-infinity bound for {name}")
        return result, reference

    def features(self, image, args, pixel_cache):
        torch = self.torch
        destination = args.out_dir / "features" / (image["image_key"] + ".npz")
        saved_adv = None
        if destination.is_file():
            with np.load(destination, allow_pickle=False) as saved:
                if saved["mode"].item() == "z":
                    data = {name: torch.from_numpy(saved[name]).to(self.device) for name in EPS}
                    if any(z.shape != (TOKENS, D) or z.dtype != self.half for z in data.values()):
                        raise ValueError(f"Invalid cached Z shape or dtype: {destination}")
                    return data, json.loads(saved["metrics"].item())
                saved_adv = {name: saved[name] for name in EPS if name.startswith("adv")}
        inputs, reference = self.make_pixels(image, args.seed, saved_adv)
        projected, metrics = {}, {}
        with torch.no_grad():
            for name, pixels in inputs.items():
                f = reference if name == "clean" else self.patch_features(self.clip, (pixels - self.mean) / self.std)
                z = self.core.multi_modal_projector(f)[0]
                if z.shape != (TOKENS, D) or not torch.isfinite(z).all().item():
                    raise ValueError(f"Invalid Z for {name}")
                sigma = torch.linalg.svdvals(z.float())
                energy = sigma.square()
                total = energy.sum()
                p = energy / total
                metrics[name] = dict(tail_ratio=float(1 - energy[:32].sum() / total),
                                     H=float(-(p * (p + 1e-12).log()).sum()),
                                     mean_cos_dist=0.0 if name == "clean" else float(self.cosine_distance(reference, f)[0]),
                                     linf=float((pixels - inputs["clean"]).abs().max()), eps=EPS[name])
                projected[name] = z.to(self.half)
        if saved_adv is None:
            arrays = ({k: v.cpu().numpy() for k, v in inputs.items() if k.startswith("adv")} if pixel_cache
                      else {k: v.cpu().numpy() for k, v in projected.items()})
            arrays.update(mode=np.array("pixels" if pixel_cache else "z"), metrics=np.array(json.dumps(metrics, allow_nan=False)))
            atomic(destination, lambda handle: np.savez(handle, **arrays))
        return projected, metrics

    def layout(self, questions):
        torch = self.torch
        if answer_ids(self.tokenizer, questions) != self.answer_ids:
            raise ValueError("Prompt has inconsistent Yes/No continuations")
        tokens = []
        for question in questions:
            ids = self.tokenizer.encode(prompt(question))
            if ids.count(self.image_id) != 1:
                raise ValueError("Each prompt must contain one image placeholder")
            at = ids.index(self.image_id)
            tokens.append(ids[:at] + [self.image_id] * TOKENS + ids[at + 1:])
        size = max(map(len, tokens))
        if size > self.text.config.max_position_embeddings:
            raise ValueError("Prompt exceeds the configured context length")
        ids = torch.full((len(tokens), size), self.pad_id, dtype=torch.long, device=self.device)
        valid = torch.zeros_like(ids, dtype=torch.bool)
        for i, sequence in enumerate(tokens):
            ids[i, :len(sequence)] = torch.tensor(sequence, device=self.device)
            valid[i, :len(sequence)] = True
        pos = torch.arange(size, device=self.device).expand(len(tokens), -1)
        visual = pos[ids == self.image_id].reshape(len(tokens), TOKENS)
        text = pos[ids != self.image_id].reshape(len(tokens), size - TOKENS)
        return ids, valid, pos, visual, text

    def state(self, hidden, pos, valid):
        torch = self.torch
        batch, size = valid.shape
        indexes = torch.arange(size, device=self.device)
        blocked = (indexes[None, :] > indexes[:, None])[None, None] | (~valid[:, None, None, :])
        # An aligned backing stride keeps CUDA SDPA eligible with explicit masking.
        width = (size + 7) // 8 * 8
        mask = torch.zeros((batch, 1, size, width), device=self.device, dtype=self.half)[..., :size]
        mask.masked_fill_(blocked, torch.finfo(self.half).min)
        return State(hidden, pos, valid, mask, self.text.rotary_emb(hidden, pos), valid.sum(1) - 1)

    def unpruned(self, layout, z):
        ids, valid, pos, _, _ = layout
        hidden = self.text.embed_tokens(ids)
        visual_mask = (ids == self.image_id).unsqueeze(-1)
        features = z.unsqueeze(0).expand(len(ids), -1, -1).contiguous()
        hidden = hidden.masked_scatter(visual_mask, features)
        return self.state(hidden, pos, valid)

    def prune(self, state, layout, chosen):
        _, _, _, visual, text = layout
        keep = self.torch.cat((visual.gather(1, chosen), text), dim=1).sort(dim=1).values
        features = state.hidden.gather(1, keep[..., None].expand(-1, -1, D))
        return self.state(features, state.position.gather(1, keep), state.valid.gather(1, keep))

    def apply(self, block, state, visual=None):
        torch = self.torch
        result, ranks = [], []
        for begin in range(0, len(state.hidden), self.batch_size):
            selected = slice(begin, begin + self.batch_size)
            handle = None
            if visual is not None:
                def capture(_module, _inputs, outputs):
                    attn = outputs[1]
                    if attn is None:
                        raise RuntimeError("The FastV scoring layer must return eager attention")
                    last = state.last[selected]
                    rows = attn[torch.arange(len(last), device=self.device), :, last]
                    ranks.append(rows.mean(dim=1).gather(1, visual[selected]))
                handle = block.self_attn.register_forward_hook(capture)
            try:
                value = block(state.hidden[selected], attention_mask=state.mask[selected],
                              position_ids=state.position[selected],
                              position_embeddings=tuple(v[selected] for v in state.rotary), use_cache=False)
                result.append(value[0] if isinstance(value, tuple) else value)
            finally:
                if handle is not None:
                    handle.remove()
        state.hidden = torch.cat(result, dim=0) if len(result) > 1 else result[0]
        return torch.cat(ranks) if ranks else None

    def ending_score(self, state):
        torch = self.torch
        last = state.hidden[torch.arange(len(state.hidden), device=self.device), state.last]
        logits = self.model.lm_head(self.text.norm(last))
        yes, no = self.answer_ids
        return (logits[:, yes].float() - logits[:, no].float()).cpu().numpy()

    def official(self, layout, z):
        """Call HF LLaVA forward with cached image embeddings and exactly the same layer kernels."""
        from transformers.modeling_outputs import BaseModelOutputWithPooling

        torch = self.torch
        state = self.unpruned(layout, z)
        ids, _, pos, _, _ = layout
        yes, no = self.answer_ids
        output_scores = []
        with ExitStack() as stack:
            for i, module in enumerate(self.text.layers):
                def before(_module, _inputs, index=i):
                    self.mount(_module, f"language_model.model.layers.{index}.")
                    self.text.config._attn_implementation = "eager" if index == K - 1 else "sdpa"

                def after(_module, _inputs, _outputs):
                    self.text.config._attn_implementation = "sdpa"
                    _module.to("meta")

                stack.callback(module.register_forward_pre_hook(before).remove)
                stack.callback(module.register_forward_hook(after, always_call=True).remove)
            for begin in range(0, len(ids), self.batch_size):
                selected = slice(begin, begin + self.batch_size)
                last = state.last[selected]
                which = torch.unique(last, sorted=True)
                image_output = BaseModelOutputWithPooling(pooler_output=[z] * len(last))
                result = self.model(input_ids=ids[selected], attention_mask=state.mask[selected],
                                    position_ids=pos[selected], mm_encoder_outputs={"image": image_output},
                                    logits_to_keep=which, use_cache=False)
                logits = result.logits[torch.arange(len(last), device=self.device), torch.searchsorted(which, last)]
                output_scores.extend((logits[:, yes].float() - logits[:, no].float()).cpu().tolist())
        return output_scores

    def random_keep(self, image, q_count, seed):
        torch = self.torch
        result = []
        for replicate in range(3):
            orders = []
            for qi in range(q_count):
                gen = torch.Generator().manual_seed(seed_of(seed + replicate, image["image_key"], qi, "random"))
                orders.append(torch.randperm(TOKENS, generator=gen))
            result.append(torch.stack(orders).to(self.device))
        return result

    def run_image(self, image, args, pixel_cache, smoke):
        torch = self.torch
        z, metrics = self.features(image, args, pixel_cache)
        questions = image["questions"]
        with torch.no_grad():
            layout = self.layout([q["text"] for q in questions])
            pre = {name: self.unpruned(layout, z[name]) for name in EPS}
            orders = {}
            for index in range(K):
                with self.layer(index) as block:
                    for name, state in pre.items():
                        attention = self.apply(block, state, layout[3] if index == K - 1 else None)
                        if attention is not None:
                            orders[name] = attention.argsort(dim=1, descending=True, stable=True)
            rnd = self.random_keep(image, len(questions), args.seed)
            work = []

            def add(cond, method, group, feature, chosen=None, replicate=None):
                state = pre[feature] if chosen is None else self.prune(pre[feature], layout, chosen)
                work.append((cond, method, group, feature, state, chosen, replicate))

            for name in EPS:
                add(name, "full", "full", name)
                for ratio, size in KEEP.items():
                    add(name, f"fastv{ratio}", f"fastv{ratio}", name, orders[name][:, :size])
                    for i in range(3):
                        add(name, f"random{ratio}_seed{i}", f"random{ratio}", name, rnd[i][:, :size], args.seed + i)
                    if name.startswith("adv"):
                        add(name, f"sel_clean_feat_adv{ratio}", f"sel_clean_feat_adv{ratio}", name, orders["clean"][:, :size])
                        add(name, f"sel_adv_feat_clean{ratio}", f"sel_adv_feat_clean{ratio}", "clean", orders[name][:, :size])
            if smoke:
                add("clean", "r0", "r0", "clean", orders["clean"])

            for index in range(K, T):
                with self.layer(index) as block:
                    for _, _, _, _, state, _, _ in work:
                        self.apply(block, state)
            full = self.ending_score(pre["clean"])
            entries, r0 = [], None
            keep_sets = {name: {ratio: order[:, :size].cpu().tolist() for ratio, size in KEEP.items()}
                         for name, order in orders.items()}
            for name, method, group, feature, state, chosen, replicate in work:
                values = self.ending_score(state)
                if not np.isfinite(values).all():
                    raise ValueError("Non-finite language score")
                if group == "r0":
                    r0 = values.tolist()
                    continue
                n_full = layout[1].sum(1).cpu().tolist()
                kept = state.valid.sum(1).cpu().tolist()
                for qi, question in enumerate(questions):
                    jaccard = None
                    if group.startswith("fastv"):
                        ratio = group.removeprefix("fastv")
                        selected = set(keep_sets[name][ratio][qi])
                        base = set(keep_sets["clean"][ratio][qi])
                        if len(selected) != KEEP[ratio] or not all(0 <= i < TOKENS for i in selected):
                            raise ValueError("FastV selected invalid visual token indices")
                        jaccard = len(selected & base) / len(selected | base)
                    entries.append(dict(image=image["image"], question_id=qi, question=question["text"],
                        label=question["label"], condition=name, method=method, method_group=group, random_seed=replicate,
                        score=float(values[qi]), prediction=int(values[qi] > 0), flip=int((values[qi] > 0) != (full[qi] > 0)),
                        abs_delta_score=abs(float(values[qi]) - float(full[qi])), jaccard=jaccard,
                        tail_ratio=metrics[feature]["tail_ratio"], H=metrics[feature]["H"], n_full=n_full[qi], n_kept=kept[qi],
                        compute_ratio=relative_compute(n_full[qi], kept[qi])))
            audit = dict(full=full.tolist(), r0=r0, official=self.official(layout, z["clean"])) if smoke else None
        return dict(image=image["image"], n_questions=len(questions), entries=entries, selection=keep_sets,
                    conditions=metrics, audit=audit)


def relative_compute(n_full, n_kept):
    def layer(n):
        return 4 * n * D**2 + 2 * n**2 * D + 2 * n * D * M
    return (K * layer(n_full) + (T - K) * layer(n_kept)) / (T * layer(n_full))


def status(root, part1, optional="跳过：第一阶段完成后再检查触发条件。"):
    part0 = "完成" if (ROOT / "results_exp0" / "cumulative_energy.png").is_file() else "待完成"
    write_text(root / "status.txt", f"Part 0 累计能量：{part0}\nPart 1 FastV：{part1}\n可选 LLM 损失攻击：{optional}\n")


def process_image(engine, image, args, pixels, smoke):
    path = args.out_dir / "items" / (image["key"] + ".json")
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        if not smoke or old.get("audit") is not None:
            return old, True
    while True:
        start = time.perf_counter()
        try:
            result = engine.run_image(image, args, pixels, smoke)
            result["duration_seconds"] = time.perf_counter() - start
            write_json(path, result)
            return result, False
        except engine.torch.OutOfMemoryError as error:
            if engine.batch_size == 1:
                raise
            error.__traceback__ = None
            engine.batch_size = max(1, engine.batch_size // 2)
            engine.torch.cuda.empty_cache()
            LOG.warning("CUDA OOM, retrying %s with prompt batch %s", image["image"], engine.batch_size)


def run_samples(engine, args, images, pixels, smoke):
    results = []
    for index, image in enumerate(images, 1):
        start = time.perf_counter()
        try:
            result, reused = process_image(engine, image, args, pixels, smoke)
            results.append(result)
            LOG.info("%s %d/%d %s %s %.2fs", "smoke" if smoke else "main", index, len(images), image["image"],
                     "cached" if reused else "committed", time.perf_counter() - start)
        except Exception:
            LOG.exception("Sample skipped %s (%d/%d)", image["image"], index, len(images))
            engine.torch.cuda.empty_cache()
    return results


def main():
    args = args_for_main()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(args.out_dir / "log.txt", encoding="utf-8")])
    sys.dont_write_bytecode = True
    from exp3_report import report, selfcheck

    if args.stage == "analyze":
        manifest = json.loads((args.out_dir / "selection.json").read_text(encoding="utf-8"))
        results = []
        for image in manifest["images"]:
            path = args.out_dir / "items" / (image["key"] + ".json")
            if path.is_file():
                results.append(json.loads(path.read_text(encoding="utf-8")))
        enabled = (args.out_dir / "selfcheck.json").is_file() and json.loads(
            (args.out_dir / "selfcheck.json").read_text(encoding="utf-8"))["passed"]
        if not enabled:
            raise RuntimeError("A passed five-image self-check is required before main analysis")
        report(args.out_dir, manifest, results)
        return

    manifest = selection(args)
    desired = dict(version=1, seed=args.seed, revision=REVISION, source=manifest["source"], device=args.device,
                   requested_batch=args.batch_size)
    spec = args.out_dir / "cache_spec.json"
    if spec.is_file() and json.loads(spec.read_text(encoding="utf-8")) != desired:
        raise ValueError("Cache settings differ; choose another --out_dir")
    write_json(spec, desired)
    write_json(args.out_dir / "selection.json", manifest)
    status(args.out_dir, "进行中：等待 N=5 自检。")
    try:
        gpu_preflight(args.device)
        ensure_model(args.model_dir)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        with ExitStack() as files:
            engine = StreamedLlava(args, files)
            valid_for_probe = next((item for item in manifest["images"][:5] if Path(item["path"]).is_file()), None)
            if valid_for_probe is None:
                raise ValueError("No readable smoke image paths")
            engine.validate_vision(valid_for_probe)
            needed = args.n * len(EPS) * TOKENS * D * 2 + 1024**3
            pixel_cache = shutil.disk_usage(args.out_dir).free < needed
            LOG.info("Feature cache mode=%s", "PGD float32 pixels" if pixel_cache else "projected FP16 Z")
            start = time.perf_counter()
            first = run_samples(engine, args, manifest["images"][:5], pixel_cache, smoke=True)
            elapsed = time.perf_counter() - start
            passed = selfcheck(args.out_dir, first, engine.answer_ids, elapsed, args.n)
            if not passed:
                status(args.out_dir, "部分完成：五张图自检未通过，详见 selfcheck.md。")
                return 2
            if args.stage == "smoke":
                status(args.out_dir, "部分完成：五张图自检完成；正式运行尚未执行。")
                return 0
            status(args.out_dir, "进行中：自检完成，正式提取及推理进行中。")
            results = first + run_samples(engine, args, manifest["images"][5:], pixel_cache, smoke=False)
        summary = report(args.out_dir, manifest, results)
        state = "完成" if len(results) == args.n else "部分完成"
        reference = next(r["flip"]["mean"] for r in summary["flip_rate"] if r["condition"] == "adv_eps4" and r["method"] == "full")
        if len(results) != args.n:
            optional = "跳过：主实验有未完成样本。"
        elif reference >= 0.05:
            optional = f"跳过：默认 ε=4/255 的 full 翻转率 {reference:.2%}，未低于 5%。"
        else:
            optional = f"跳过：默认 ε=4/255 的 full 翻转率 {reference:.2%}，本机只配置了逐层 FP16 前向卸载。"
        status(args.out_dir, f"{state}：{len(results)}/{args.n} 张图已分析。", optional)
        return 0
    except Exception as error:
        LOG.exception("Experiment stopped")
        if not (args.out_dir / "selfcheck.md").is_file():
            write_text(args.out_dir / "selfcheck.md", f"# 五张图自检\n\n未完成。{type(error).__name__}: {error}\n")
        status(args.out_dir, f"部分完成：{type(error).__name__}，详见 log.txt 和 selfcheck.md。")
        return 2


if __name__ == "__main__":
    sys.modules.setdefault("exp3_fastv_robustness", sys.modules[__name__])
    raise SystemExit(main())
