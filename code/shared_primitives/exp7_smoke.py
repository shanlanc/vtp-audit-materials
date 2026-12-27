"""Clean-image checks for Experiment 7's preflight gate."""

import argparse
from contextlib import ExitStack
import csv
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import shutil
import string
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_exp7_smoke"
FINAL = ROOT / "results_exp7"
SNAPSHOT = ROOT / "results_exp6" / "inputs"
POPE = ROOT / "data" / "exp7_pope"
TEXT = ROOT / "data" / "exp7_textvqa"
KEEP = 144
PATCHES = 576
PINNED = {"torch": "2.7.1+cu126", "torchvision": "0.22.1+cu126", "transformers": "5.21.1",
          "Pillow": "10.3.0", "numpy": "1.26.4", "scipy": "1.13.1", "scikit-learn": "1.4.2",
          "pandas": "2.2.2", "pyarrow": "18.1.0"}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(key, ok, details):
    write_json(OUT / "checks" / f"{key}.json", {"passed": ok, "evidence": details})
    print(f"Check ({key}) passed={ok}", flush=True)


def stats_gpu():
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,temperature.gpu",
         "--format=csv,noheader,nounits"], text=True, timeout=15).strip()


def environment():
    import torch
    import torchvision
    from PIL import features

    metadata = {name: version(name) for name in PINNED}
    actual = {**metadata, "torch": torch.__version__, "torchvision": torchvision.__version__}
    pip = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True, timeout=60)
    value = {"python": sys.version.split()[0], "dependencies": actual,
             "distribution_metadata": metadata,
             "pip_check": pip.stdout.strip() or pip.stderr.strip(), "pip_check_exit": pip.returncode,
             "cuda_available": torch.cuda.is_available(), "torch_cuda": torch.version.cuda, "gpu": stats_gpu(),
             "libjpeg": features.version_codec("jpg"), "libjpeg_turbo": features.version_feature("libjpeg_turbo"),
             "free_bytes": shutil.disk_usage(ROOT).free}
    recorded = (actual == PINNED and value["python"].startswith("3.12.") and pip.returncode == 0
                and value["cuda_available"] and tuple(map(int, value["torch_cuda"].split("."))) >= (12, 6)
                and "RTX 4090" in value["gpu"] and value["free_bytes"] >= 15_000_000_000
                and (ROOT / "results_remote" / "MODEL_OK").is_file())
    write_json(FINAL / "run_env.json", value)
    check("a", recorded, value)
    if not recorded:
        raise RuntimeError("Runtime does not match Experiment 7 preflight")


def inputs():
    sets = read(POPE / "manifest.json")
    cal = {row["image"] for row in sets["calibration"]}
    tests = {row["image"] for cohort in ("adversarial", "popular") for row in sets[cohort]}
    shared = sorted(cal & tests)
    check("c", len(cal) == 300 and not shared,
          {"calibration_images": len(cal), "union_eval_images": len(tests), "overlap_images": len(shared),
           "overlap": shared, "pope_adversarial_images": len(sets["adversarial"]),
           "pope_popular_images": len(sets["popular"])})
    if len(cal) != 300 or shared:
        raise RuntimeError("Calibration split does not meet the isolation rule")
    return sets


def risk_view(engine, pixel, feature, distance):
    jpeg = engine.aug.transform(pixel, "jpeg", 50)
    z = feature(engine, engine.torch.cat((pixel, jpeg)))
    if z.shape != (2, PATCHES, 4096) or z.dtype != engine.torch.float32:
        raise ValueError(f"Unexpected projected features {tuple(z.shape)} {z.dtype}")
    d = distance(z[0], z[1])
    return z, d


def calibration(engine, rows, feature, distance):
    import math

    dest = OUT / "calibration_clean.json"
    scores = read(dest) if dest.is_file() else {}
    for i, row in enumerate(rows, 1):
        if row["image"] not in scores:
            if shutil.disk_usage(ROOT).free < 6_000_000_000:
                raise RuntimeError("Data disk below 6 GB")
            _, d = risk_view(engine, engine.pixels({"path": ROOT / row["path"]}), feature, distance)
            scores[row["image"]] = d.mean().item()
            write_json(dest, scores)
        if i % 30 == 0:
            print(f"Calibration {i}/{len(rows)}", flush=True)
    ordered = sorted(scores[row["image"]] for row in rows)
    n = len(ordered)
    thresholds = {"n": n, "alpha": .05, "single": ordered[math.ceil((n + 1) * .95) - 1],
                  "lower": ordered[max(1, math.floor((n + 1) * .025)) - 1],
                  "upper": ordered[math.ceil((n + 1) * .975) - 1]}
    write_json(OUT / "thresholds.json", thresholds)
    return thresholds


def short_layout(engine, ids, visual_size):
    t = engine.torch
    assert ids.count(engine.image_id) == 1
    at = ids.index(engine.image_id)
    tokens = t.tensor([ids[:at] + [engine.image_id] * visual_size + ids[at+1:]], device=engine.device)
    pos = t.arange(tokens.size(1), device=engine.device)[None, :]
    visual = pos[tokens == engine.image_id].reshape(1, visual_size)
    text = pos[tokens != engine.image_id].reshape(1, tokens.size(1) - visual_size)
    return tokens, t.ones_like(tokens, dtype=t.bool), pos, visual, text


def visionzip(engine, pixels):
    t = engine.torch
    import torch.nn.functional as F

    config = engine.clip.config
    old = config._attn_implementation
    config._attn_implementation = "eager"
    try:
        out = engine.core.vision_tower((pixels - engine.mean) / engine.std,
                                       output_hidden_states=True, output_attentions=True, return_dict=True)
        patches = out.hidden_states[-2][0, 1:]
        importance = out.attentions[-2][0, :, 0, 1:].mean(dim=0)
    finally:
        config._attn_implementation = old
    order = importance.argsort(descending=True, stable=True)
    dom = order[:int(.85 * KEEP)].sort().values
    rest = order[int(.85 * KEEP):].sort().values
    context_count = KEEP - len(dom)
    centers = rest[t.arange(context_count, device=engine.device) * len(rest) // context_count]
    unchosen = rest[~t.isin(rest, centers)]
    normal = F.normalize(patches.float(), dim=-1)
    bucket = (normal[unchosen] @ normal[centers].T).argmax(dim=-1)
    # Fixed iteration order avoids nondeterministic floating-point scatter reductions.
    merged = t.stack([t.cat((patches[centers[i]][None, :], patches[unchosen[bucket == i]]))
                      .mean(dim=0) for i in range(context_count)])
    z = engine.core.multi_modal_projector(t.cat((patches[dom], merged)))
    if z.shape != (KEEP, 4096) or not z.isfinite().all().item():
        raise ValueError(f"Invalid VisionZip projected tokens {tuple(z.shape)}")
    return z.half()


def forward_prefill(engine, layout, z):
    state = engine.unpruned(layout, z.half())
    engine.text.config._attn_implementation = "sdpa"
    for i in range(len(engine.text.layers)):
        with engine.layer(i) as layer:
            engine.apply(layer, state)
    last = state.hidden[engine.torch.arange(len(state.hidden), device=engine.device), state.last]
    return engine.model.lm_head(engine.text.norm(last))


def layout_batch(engine, questions, count, pope_prompt):
    t = engine.torch
    singles = [short_layout(engine, engine.tokenizer.encode(pope_prompt(q)), count) for q in questions]
    tokens = t.nn.utils.rnn.pad_sequence([one[0][0] for one in singles], batch_first=True, padding_value=engine.pad_id)
    valid = t.nn.utils.rnn.pad_sequence([one[1][0] for one in singles], batch_first=True)
    pos = t.arange(tokens.size(1), device=engine.device).expand(len(singles), -1)
    return tokens, valid, pos, pos[tokens == engine.image_id].reshape(len(singles), count), None


def cached_generate(engine, rendered, z, steps, prune=False, eos=False, verify=False):
    from transformers.cache_utils import DynamicCache

    t = engine.torch
    layout = short_layout(engine, engine.tokenizer.encode(rendered), PATCHES)
    state = engine.unpruned(layout, z.half())
    cache = DynamicCache()
    next_position = layout[0].size(1)
    lengths = {}
    output = []
    prefill_error = None
    for step in range(steps):
        for i, layer in enumerate(engine.text.layers):
            capture = prune and step == 0 and i == 1
            engine.text.config._attn_implementation = "eager" if capture else "sdpa"
            attention = []
            hook = (layer.self_attn.register_forward_hook(lambda _m, _inputs, out: attention.append(out[1]))
                    if capture else None)
            try:
                hidden = layer(state.hidden, attention_mask=state.mask if step == 0 else None,
                               position_ids=state.position, position_embeddings=state.rotary,
                               past_key_values=cache, use_cache=True)
            finally:
                if hook is not None:
                    hook.remove()
            state.hidden = hidden
            if capture:
                ranked = attention[0][:, :, -1].mean(dim=1).gather(1, layout[3])
                chosen = ranked.argsort(descending=True, stable=True)[:, :KEEP]
                state = engine.prune(state, layout, chosen)
        logits = engine.model.lm_head(engine.text.norm(state.hidden[:, -1]))
        if verify and step == 0:
            plain = forward_prefill(engine, layout, z)
            prefill_error = (plain.float() - logits.float()).abs().max().item()
        value = logits.argmax(dim=-1)
        output.append(value.item())
        if step in (0, steps - 1):
            lengths[str(step + 1)] = [cache.get_seq_length(i).item()
                                       if isinstance(cache.get_seq_length(i), t.Tensor)
                                       else int(cache.get_seq_length(i)) for i in (1, 2)]
        if eos and output[-1] == engine.tokenizer.eos_token_id:
            break
        pos = t.tensor([[next_position + step]], device=engine.device)
        state = engine.state(engine.text.embed_tokens(value[None, :]), pos, t.ones_like(pos, dtype=t.bool))
    return output, lengths, prefill_error


def answer_normalizer(rules):
    punctuation = '; / [ ] " { } ( ) = + \\ _ - > < @ ` , ? !'.split()
    period = re.compile(r"(?!<=\d)(\.)(?!\d)")
    comma = re.compile(r"(\d)(,)(\d)")

    def normalize(answer):
        base = answer.replace("\n", " ").replace("\t", " ").strip()
        value = base
        for mark in punctuation:
            replacement = "" if mark + " " in base or " " + mark in base or comma.search(base) else " "
            value = value.replace(mark, replacement)
        normalized = (rules["manualMap"].get(word, word) for word in period.sub("", value).lower().split())
        return " ".join(rules["contractions"].get(word, word) for word in normalized
                        if word not in ("a", "an", "the"))

    return normalize


def vqa_score(answer, refs, normalize):
    if len(refs) != 10:
        raise ValueError("VQA scoring requires exactly ten answers")
    key = normalize(answer)
    labels = [normalize(ref) for ref in refs]
    matches = labels.count(key)
    return sum(min(3, matches - (key == ref)) for ref in labels) / 30


def text_check(engine, vision, feature):
    rules = answer_normalizer(read(TEXT / "normalization.json"))
    expected = [0.0, 0.3, 0.6, 0.9, 1.0]
    got = [vqa_score("The two.", ["2"] * n + ["red"] * (10 - n), rules) for n in range(5)]
    if got != expected:
        raise ValueError(f"Unexpected leave-one-out scores {got}")
    row = read(TEXT / "manifest.json")["rows"][0]
    rendered = f"USER: <image>\n{row['question']}\nAnswer with a short phrase. ASSISTANT:"
    z = feature(vision, vision.pixels({"path": ROOT / row["path"]}))[0]
    output, _, _ = cached_generate(engine, rendered, z, 16, eos=True)
    answer = engine.tokenizer.decode(output, skip_special_tokens=True)
    check("h", True, {"question_id": row["question_id"], "prompt": rendered, "prediction": answer,
                      "scores_expected": expected, "scores_observed": got,
                      "one_question_leave_one_out_score": vqa_score(answer, row["answers"], rules)})
    return rendered, z


def gpu():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    os.environ["HF_HUB_OFFLINE"] = "1"
    environment()
    sets = inputs()
    sys.path.insert(0, str(SNAPSHOT))
    from exp3_fastv_robustness import prompt
    from exp4_purification import VisionStudy
    from exp6_core import distance, feature, make_decoder

    with torch.inference_mode():
        vision = VisionStudy("cuda:0")
        example = sets["calibration"][0]
        example_z, _ = risk_view(vision, vision.pixels({"path": ROOT / example["path"]}), feature, distance)
        print(f"Official projected feature pair shape {tuple(example_z.shape)} dtype={example_z.dtype}", flush=True)
        del example_z
        thresholds = calibration(vision, sets["calibration"], feature, distance)
        with ExitStack() as files:
            engine = make_decoder("resident", files, batch=6)
            label_check = []
            equal = []
            zipped = []
            checks_csv = []
            for i, row in enumerate(sets["adversarial"]):
                if i >= 10 and len(equal) == 5:
                    break
                if i >= 25:
                    break
                if shutil.disk_usage(ROOT).free < 6_000_000_000:
                    raise RuntimeError("Data disk below 6 GB")
                qs = [q["text"] for q in row["questions"]]
                pixels = vision.pixels({"path": ROOT / row["path"]})
                z, consistency = risk_view(vision, pixels, feature, distance)
                risk = consistency.mean().item()
                layout = engine.layout(qs)
                item = {"image_key": row["image"]}
                if i == 0:
                    logits = forward_prefill(engine, layout, z[0])
                    yes, no = engine.answer_ids
                    for j, q in enumerate(row["questions"][:5]):
                        y, n = logits[j, [yes, no]].float().tolist()
                        label_check.append(dict(image=row["image"], question=qs[j], label=q["label"], logit_yes=y,
                                                logit_no=n, score=y-n, prediction="yes" if y > n else "no"))
                    enc_yes = engine.tokenizer.decode([yes]).strip().lower()
                    enc_no = engine.tokenizer.decode([no]).strip().lower()
                    check("b", enc_yes == "yes" and enc_no == "no",
                          {"yes_id": yes, "no_id": no, "decoded_labels": [enc_yes, enc_no], "questions": label_check})
                if len(equal) < 5 and risk <= thresholds["single"]:
                    choice = ("fastv", "0.25", 0)
                    fast, _ = engine.variants(layout, z[0].half(), item, {}, (choice,), list(range(6)))
                    # Real gate evaluates a separate forward with the branch chosen at runtime.
                    alarm = risk > thresholds["single"]
                    selected = ("hyb_jpeg50_0.75", "0.25", 0) if alarm else choice
                    online, _ = engine.variants(layout, z[int(alarm)].half(), item,
                                                {"jpeg50": consistency.cpu().numpy()}, (selected,), list(range(6)))
                    equal.append({"image": row["image"], "risk": risk, "alarm": alarm,
                                  "max_absolute_score_diff": float(abs(fast[choice] - online[selected]).max())})
                if i < 10:
                    compressed = visionzip(vision, pixels)
                    zv = forward_prefill(engine, layout_batch(engine, qs, KEEP, prompt), compressed)
                    yes, no = engine.answer_ids
                    answers = ["yes" if score > 0 else "no" for score in (zv[:, yes] - zv[:, no]).tolist()]
                    count = sum(a == q["label"] for a, q in zip(answers, row["questions"]))
                    zipped.append({"image": row["image"], "tokens": int(compressed.size(0)), "finite": True,
                                   "correct": count, "questions": len(qs)})
                    for question, answer in zip(row["questions"], answers):
                        checks_csv.append({"image": row["image"], "question": question["text"],
                                           "label": question["label"], "prediction": answer})
                print(f"Clean POPE {i+1} image={row['image']} risk={risk}", flush=True)
            check("d", len(equal) == 5 and max(x["max_absolute_score_diff"] for x in equal) == 0,
                  {"threshold": thresholds["single"], "images": equal})
            total = sum(i["questions"] for i in zipped)
            correct = sum(i["correct"] for i in zipped)
            check("e", len(zipped) == 10 and correct > 0,
                  {"images": zipped, "correct": correct, "questions": total, "accuracy": correct/total if total else None,
                   "acceptance": "Ten finite 144-token outputs and an observed accuracy above zero; no accuracy floor specified."})
            with (OUT / "visionzip_clean_smoke.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=("image", "question", "label", "prediction"))
                writer.writeheader()
                writer.writerows(checks_csv)
            try:
                rendered, z = text_check(engine, vision, feature)
            except Exception as err:
                check("h", False, repr(err))
                first = sets["adversarial"][0]
                rendered = prompt(first["questions"][0]["text"])
                z = feature(vision, vision.pixels({"path": ROOT / first["path"]}))[0]
            _, full, error = cached_generate(engine, rendered, z, 32, verify=True)
            _, fastv, _ = cached_generate(engine, rendered, z, 32, prune=True)
            valid = all(full[step][1] - fastv[step][1] == PATCHES - KEEP
                        and full[step][0] == fastv[step][0] for step in ("1", "32"))
            check("g", valid, {"full_layer_2_and_3": full, "fastv_layer_2_and_3": fastv,
                               "cached_vs_no_cache_full_first_logit_max_abs_diff": error,
                               "source": "Clean 32-token cached generator smoke; formal S6 dataset benchmark not run."})
            metrics = {"cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(), "gpu": stats_gpu()}
            write_json(OUT / "gpu_smoke_metrics.json", metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("environment", "data", "gpu"))
    args = parser.parse_args()
    started = time.monotonic()
    {"environment": environment, "data": inputs, "gpu": gpu}[args.step]()
    print(f"{args.step} wall time {time.monotonic()-started:.3f}s", flush=True)


if __name__ == "__main__":
    main()
