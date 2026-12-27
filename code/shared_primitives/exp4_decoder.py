"""Group purification cases by decoder layer while reusing the experiment 3 FastV code."""

import json
import time

import numpy as np

from exp3_fastv_robustness import K, KEEP, T, State, StreamedLlava, write_json
from exp4_purification import LOG, case_path, prepared_cases, transform_adapter


class SharedPrefixKV:
    """Hold one causal question-independent prefix within a single decoder block."""

    def __init__(self, torch):
        self.torch = torch
        self.prefix = None

    def update(self, key, value, _layer):
        if self.prefix is None:
            self.prefix = (key, value)
            return key, value
        return tuple(self.torch.cat((prior.expand(cur.shape[0], -1, -1, -1), cur), dim=-2)
                     for prior, cur in zip(self.prefix, (key, value)))


class StudyDecoder(StreamedLlava):
    def __init__(self, args, files):
        super().__init__(args, files)
        self.aug = transform_adapter(self)

    def prefix_length(self, layout):
        ids, valid, _, visual, _ = layout
        match = (ids == ids[:1]).all(dim=0) & valid.all(dim=0)
        stop = int((~match).to(dtype=self.torch.int64).cumsum(0).eq(0).sum())
        stop = min(stop, int(valid.sum(1).min()) - 1)
        if stop <= int(visual.max()):
            raise ValueError("A shared prefix must contain all visual tokens and leave an answer suffix")
        return stop

    def split_state(self, state, n):
        torch = self.torch
        head = self.state(state.hidden[:1, :n].contiguous(), state.position[:1, :n], state.valid[:1, :n])
        length = state.valid.shape[1]
        backing = torch.zeros((len(state.hidden), 1, length - n, (length + 7) // 8 * 8),
                              dtype=self.half, device=self.device)
        tail_mask = backing[..., :length]
        tail_mask.copy_(state.mask[:, :, n:, :])
        tail = State(state.hidden[:, n:].contiguous(), state.position[:, n:], state.valid[:, n:], tail_mask,
                     tuple(v[:, n:].contiguous() for v in state.rotary), state.last - n)
        return head, tail

    def shared_apply(self, block, states):
        cache = SharedPrefixKV(self.torch)
        head, tail = states
        for state in (head, tail):
            out = block(state.hidden, attention_mask=state.mask, position_ids=state.position,
                        position_embeddings=state.rotary, past_key_values=cache, use_cache=True)
            state.hidden = out[0] if isinstance(out, tuple) else out

    def score_cases(self, layout, prepared, methods, prefix_mode):
        torch = self.torch
        with torch.no_grad():
            common = self.prefix_length(layout) if prefix_mode else 0
            shared, stages = {}, {}
            # Keep only one case's unpruned question states at a time up to the FastV cut.
            with self.layer(0) as first, self.layer(1) as second:
                for key, z in prepared:
                    wanted = methods[key]
                    state = self.unpruned(layout, z)
                    if "full" in wanted and prefix_mode:
                        compact = self.split_state(state, common)
                        self.text.config._attn_implementation = "sdpa"
                        self.shared_apply(first, compact)
                        self.text.config._attn_implementation = "eager"
                        self.shared_apply(second, compact)
                        shared[key] = compact
                    pruned = wanted - {"full"}
                    if pruned or "full" in wanted and not prefix_mode:
                        self.text.config._attn_implementation = "sdpa"
                        self.apply(first, state)
                        self.text.config._attn_implementation = "eager"
                        weights = self.apply(second, state, layout[3] if pruned else None)
                        if pruned:
                            order = weights.argsort(dim=1, descending=True, stable=True)
                            for method in pruned:
                                size = 576 if method == "r0" else KEEP[method.removeprefix("fastv")]
                                stages[key, method] = self.prune(state, layout, order[:, :size])
                        if not prefix_mode and "full" in wanted:
                            stages[key, "full"] = state
            for idx in range(K, T):
                with self.layer(idx) as block:
                    for states in shared.values():
                        self.shared_apply(block, states)
                    for state in stages.values():
                        self.apply(block, state)
            outputs = {(key, "full"): self.ending_score(states[1]) for key, states in shared.items()}
            outputs.update({pair: self.ending_score(state) for pair, state in stages.items()})
        if any(not np.isfinite(value).all() for value in outputs.values()):
            raise ValueError("Non-finite language score")
        return outputs

    def work(self, layout, cases, prefix_mode):
        lengths = layout[1].sum(1).cpu().numpy()
        common = self.prefix_length(layout) if prefix_mode else 0
        unpruned = int(lengths.sum())
        full = unpruned - (len(lengths) - 1) * common
        counts = {"full": full}
        for method in ("fastv0.5", "fastv0.75"):
            keep = KEEP[method.removeprefix("fastv")]
            counts[method] = (K * unpruned + (T - K) * (unpruned - len(lengths) * (576 - keep))) / T
        return sum(counts[method] for _, _, method in cases)


def uncached_scores(engine, args, image, cases, prefix_mode, layout=None):
    if layout is None:
        layout = engine.layout([question["text"] for question in image["questions"]])
    methods = {}
    for condition, purifier, method in cases:
        methods.setdefault((condition, purifier), set()).add(method)
    try:
        return engine.score_cases(layout, prepared_cases(engine, args, image, methods), methods, prefix_mode)
    except engine.torch.OutOfMemoryError as error:
        if len(methods) == 1 and engine.batch_size == 1:
            raise
        error.__traceback__ = None
        engine.torch.cuda.empty_cache()
        if len(methods) == 1:
            engine.batch_size = max(1, engine.batch_size // 2)
            LOG.warning("Reduced decoder question batch to %d on %s", engine.batch_size, image["image"])
            return uncached_scores(engine, args, image, cases, prefix_mode, layout)
        left = set(list(methods)[:len(methods) // 2])
        LOG.warning("Splitting %d purification cases into two on %s", len(methods), image["image"])
        a = [case for case in cases if case[:2] in left]
        b = [case for case in cases if case[:2] not in left]
        return uncached_scores(engine, args, image, a, prefix_mode, layout) | uncached_scores(engine, args, image, b, prefix_mode, layout)


def store_scores(root, image, values):
    for ((condition, purifier), method), scores in values.items():
        write_json(case_path(root, image, condition, purifier, method), {"scores": scores.tolist()})


def run_language(engine, args, images, cases, mode, phase):
    total = 0
    for i, image in enumerate(images, 1):
        missing = [case for case in cases if not case_path(args.out_dir, image, *case).is_file()]
        start = time.perf_counter()
        try:
            if missing:
                store_scores(args.out_dir, image, uncached_scores(engine, args, image, missing, mode))
            total += 1
            LOG.info("%s %d/%d | %s | %d new cases | %.2fs", phase, i, len(images), image["image"], len(missing),
                     time.perf_counter() - start)
        except Exception:
            LOG.exception("%s sample skipped: %s", phase, image["image"])
            engine.torch.cuda.empty_cache()
    return total


def read_scores(root, image, case):
    path = case_path(root, image, *case)
    if not path.is_file():
        return None
    return np.asarray(json.loads(path.read_text(encoding="utf-8"))["scores"], dtype=np.float64)
