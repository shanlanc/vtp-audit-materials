"""Stage ordering, smoke timing and fixed-priority budgeting for experiment 4."""

from contextlib import ExitStack
import json
import time

import numpy as np

from exp3_fastv_robustness import ensure_model, write_json
from exp4_purification import (CONDITIONS, DEV_CONDITIONS, FORCED, JPEG, LIMIT_HOURS, LOG, METHODS,
                               PRIORITY1_CONDITIONS, PURIFIERS, VisionStudy, gpu_preflight, run_a, update_status)
from exp4_decoder import StudyDecoder, read_scores, run_language, store_scores, uncached_scores
from exp4_checks import decoder_checks, intake_distance_check, visual_checks, write_checks


B_CASES = tuple((c, p, "full") for c in DEV_CONDITIONS for p in PURIFIERS)
SMOKE_PURIFIERS = ("P_none", *FORCED, "P_lr_k32")
C_PROBE = tuple((c, p, m) for c in PRIORITY1_CONDITIONS for p in SMOKE_PURIFIERS for m in METHODS[:2]) + tuple(
    (c, p, "fastv0.75") for c in PRIORITY1_CONDITIONS for p in ("P_none", "P_lr_k32"))


def c_priorities(selected, pstar):
    core = tuple(dict.fromkeys(("P_none", *(p for p in (pstar,) if p), *FORCED)))
    extra = tuple(p for p in selected if p not in core)
    high_prune = tuple(dict.fromkeys(("P_none", *(p for p in (pstar,) if p))))
    def grid(conditions, purifiers, methods):
        return [(c, p, m) for c in conditions for p in purifiers for m in methods]
    other = tuple(c for c in CONDITIONS if c not in PRIORITY1_CONDITIONS)
    return [grid(PRIORITY1_CONDITIONS, core, METHODS[:2]), grid(other, core, METHODS[:2]),
            grid(CONDITIONS, extra, METHODS[:2]), grid(CONDITIONS, high_prune, METHODS[2:])]


def smoke_language(args, splits):
    root = args.out_dir
    five = splits["dev"][:5]
    checks = json.loads((root / "selfcheck.json").read_text(encoding="utf-8"))
    visual = checks["vision"]
    if not visual["passes"]:
        raise RuntimeError("Visual smoke checks did not pass")
    timing_path = root / "smoke_timing.json"
    if checks["passed"] and timing_path.is_file():
        return bool(checks["decoder"]["prefix_mode"]), json.loads(timing_path.read_text(encoding="utf-8"))
    if not gpu_preflight(args, wait=True):
        raise RuntimeError("Insufficient memory for a streamed decoder after the eight-hour wait")
    ensure_model(args.model_dir)
    with ExitStack() as files:
        engine = StudyDecoder(args, files)
        language = decoder_checks(engine, args, five)
        if not write_checks(root, visual, language):
            raise RuntimeError("Decoder smoke checks did not pass")
        mode = bool(language["prefix_mode"])
        LOG.info("Decoder checks: %s", language)
        bench = []
        for image in five:
            layout = engine.layout([q["text"] for q in image["questions"]])
            start = time.perf_counter()
            data = uncached_scores(engine, args, image, B_CASES, mode, layout)
            seconds_b = time.perf_counter() - start
            store_scores(root, image, data)
            LOG.info("B smoke %s | %d combos | %.2fs", image["image"], len(data), seconds_b)
            start = time.perf_counter()
            data = uncached_scores(engine, args, image, C_PROBE, mode, layout)
            seconds_c = time.perf_counter() - start
            # Both passes run the same warmed decoder, so an already saved B score stays authoritative.
            store_scores(root, image, {pair: values for pair, values in data.items()
                         if read_scores(root, image, (*pair[0], pair[1])) is None})
            LOG.info("C smoke %s | %d combos | %.2fs", image["image"], len(data), seconds_c)
            bench.append(dict(image=image["image"], B_seconds=seconds_b, C_seconds=seconds_c,
                units={m: engine.work(layout, [("clean", "P_none", m)], mode) for m in METHODS},
                C_units=engine.work(layout, C_PROBE, mode)))
        engine.torch.cuda.empty_cache()
    a = json.loads((root / "A_smoke_timing.json").read_text(encoding="utf-8"))
    a_hours = float(a["seconds"] / a["n"] * 300 / 3600)
    b_hours = float(np.mean([r["B_seconds"] for r in bench]) * 100 / 3600)
    timing = dict(A_hours=a_hours, B_hours=b_hours, samples=bench, n_a=300, n_b=100, n_c=200)
    typical = c_priorities(("P_lr_k16", "P_lr_k32", "P_lr_k64", *FORCED), "P_lr_k32")
    c_hours = sum(estimate_c(timing, group) for group in typical)
    timing["C_before_selection_hours"] = c_hours
    timing["ABC_before_selection_hours"] = a_hours + b_hours + c_hours
    write_json(timing_path, timing)
    LOG.info("N=5 measured extrapolation | Part A %.2fh | B %.2fh | C before dev selection %.2fh | total %.2fh."
             " Part D is optional and will be timed only after A/B/C.", a_hours, b_hours, c_hours, timing["ABC_before_selection_hours"])
    return mode, timing


def estimate_c(timing, cases):
    return float(np.mean([r["C_seconds"] / r["C_units"] * sum(r["units"][m] for _, _, m in cases)
                          for r in timing["samples"]]) * timing["n_c"] / 3600)


def plan_c(timing, selected, pstar):
    available = LIMIT_HOURS - timing["A_hours"] - timing["B_hours"]
    schedule, dropped, stages = [], [], []
    halted = False
    for i, group in enumerate(c_priorities(selected, pstar), 1):
        cost = estimate_c(timing, group)
        if not group:
            stages.append(dict(priority=i, cases=0, estimate_hours=0, included=True))
            continue
        include = i == 1 or not halted and cost <= available
        stages.append(dict(priority=i, cases=len(group), estimate_hours=cost, included=bool(include)))
        if include:
            schedule.extend(group)
            available -= cost
        else:
            dropped.extend(group)
            halted = True
    return dict(cases=schedule, omitted=dropped, priorities=stages,
                estimate_hours=sum(r["estimate_hours"] for r in stages if r["included"]), remaining_hours=max(available, 0))


def ensure_visual_smoke(args, dev):
    root = args.out_dir
    prior = root / "selfcheck.json"
    if prior.is_file() and json.loads(prior.read_text(encoding="utf-8"))["vision"]["passes"]:
        return
    vision = VisionStudy(args.device)
    vision.check_shape(dev[0])
    start = time.perf_counter()
    if run_a(vision, args, dev[:5]) != 5:
        raise RuntimeError("Incomplete visual smoke data")
    elapsed = time.perf_counter() - start
    write_json(root / "A_smoke_timing.json", {"n": 5, "seconds": elapsed})
    result = visual_checks(vision, args, dev[:5])
    write_checks(root, result)
    if not result["passes"]:
        raise RuntimeError("Visual smoke checks did not pass")


def finish_a(args, manifest, dev):
    from exp4_report import metadata, vision_report

    root = args.out_dir
    timing_path = root / "A_formal_timing.json"
    if not timing_path.is_file() or json.loads(timing_path.read_text(encoding="utf-8"))["images"] != manifest["n"]:
        vision = VisionStudy(args.device)
        vision.check_shape(dev[0])
        start = time.perf_counter()
        update_status(root, A="进行中，视觉正式提取。")
        done = run_a(vision, args, manifest["images"])
        elapsed = time.perf_counter() - start
        intake = intake_distance_check(root, manifest["images"])
        write_json(timing_path, dict(images=done, seconds=elapsed, exp2_intake_check=intake))
        LOG.info("Regenerated Exp3-seed inputs versus original Exp2 input distances: %s", intake)
    a = json.loads(timing_path.read_text(encoding="utf-8"))
    update_status(root, A=f"{'完成' if a['images']==manifest['n'] else '部分完成'}，{a['images']}/{manifest['n']} 张。")
    data = metadata(root, manifest["images"])
    return data, vision_report(root, data)


def complete_plan(root, plan, c1, n):
    position = 0
    lookup = {(r["condition"], r["purification"], r["method"]): r["n_images"] for r in c1}
    for priority in plan["priorities"]:
        if priority["included"]:
            chunk = plan["cases"][position:position + priority["cases"]]
            priority["state"] = "完成" if all(lookup.get(tuple(key)) == n for key in chunk) else "部分完成"
            position += len(chunk)
        else:
            priority["state"] = "按预算裁剪"
    write_json(root / "C_plan.json", plan)
    return all(r["state"] == "完成" for r in plan["priorities"])


def budget_with_actuals(root, timing):
    adjusted = dict(timing)
    for part, smoke_seconds in (("A", json.loads((root / "A_smoke_timing.json").read_text(encoding="utf-8"))["seconds"]),
                                ("B", sum(row["B_seconds"] for row in timing["samples"]))):
        formal = root / f"{part}_formal_timing.json"
        if formal.is_file():
            seconds = json.loads(formal.read_text(encoding="utf-8"))["seconds"]
            adjusted[f"{part}_hours"] = (seconds + smoke_seconds) / 3600
    return adjusted


def confirm_width(engine, args, image, prefix):
    saved = args.out_dir / "decoder_width_check.json"
    if saved.is_file():
        return
    grid = [case for group in c_priorities(("P_lr_k16", "P_lr_k32", "P_lr_k64", *FORCED), "P_lr_k32") for case in group]
    start = time.perf_counter()
    trial = uncached_scores(engine, args, image, grid, prefix)
    seconds = time.perf_counter() - start
    existing = [(scores, prior) for (case, method), scores in trial.items()
                if (prior := read_scores(args.out_dir, image, (*case, method))) is not None]
    max_abs = max(float(np.abs(scores - prior).max()) for scores, prior in existing)
    sign_changes = sum(int(((scores > 0) != (prior > 0)).sum()) for scores, prior in existing)
    LOG.info("Wide decoder check dev | %d cases | %.2fs | matched %d cases | max %.8g | sign changes %d",
             len(grid), seconds, len(existing), max_abs, sign_changes)
    if max_abs > .05 or sign_changes:
        raise RuntimeError("Bounded-memory decoder grouping deviated from the smoke scores")
    write_json(saved, dict(cases=len(grid), seconds=seconds, matched_cases=len(existing), max_abs=max_abs, sign_changes=sign_changes))


def save_elapsed(path, images, seconds):
    prior = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if not prior or images != prior["images"] or images < (100 if path.name.startswith("B_") else 200):
        write_json(path, dict(images=images, seconds=seconds + prior.get("seconds", 0)))


def run(args, manifest, splits):
    from exp4_report import (dev_thresholds, detector_rates, gate_stats, load_language, output_language, report,
                             select_dev, summaries)

    root, stage = args.out_dir, args.stage
    dev, test = splits["dev"], splits["test"]
    active = "D" if stage == "D" else "A"
    try:
        if stage == "D":
            return run_d_only(args, manifest, splits)
        ensure_visual_smoke(args, dev)
        if stage == "A":
            if args.smoke_only:
                return 0
            _, a = finish_a(args, manifest, dev)
            summary = root / "summary.json"
            previous = json.loads(summary.read_text(encoding="utf-8")) if summary.is_file() else {}
            parts = {key: previous[key] for key in "BCD" if key in previous} | {"A": a}
            plan_path = root / "C_plan.json"
            plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.is_file() else None
            report(root, manifest, parts, plan)
            return 0
        data = a = None
        if not args.smoke_only and not gpu_preflight(args):
            data, a = finish_a(args, manifest, dev)
            report(root, manifest, {"A": a})
        prefix, timing = smoke_language(args, splits)
        if args.smoke_only:
            return 0
        if data is None:
            data, a = finish_a(args, manifest, dev)
        parts = {"A": a}
        if not (root / "summary.json").exists():
            report(root, manifest, parts)
        thresholds = dev_thresholds(data, dev)
        write_json(root / "gate_thresholds.json", thresholds)
        ensure_model(args.model_dir)
        if not gpu_preflight(args, wait=True):
            raise RuntimeError("Insufficient GPU memory for language inference")
        with ExitStack() as files:
            engine = StudyDecoder(args, files)
            if stage in ("B", "all"):
                active = "B"
                confirm_width(engine, args, dev[0], prefix)
                update_status(root, B="进行中，dev 筛选。")
                begin = time.perf_counter()
                complete = run_language(engine, args, dev, B_CASES, prefix, "B")
                save_elapsed(root / "B_formal_timing.json", complete, time.perf_counter() - begin)
                dev_seen = load_language(root, dev, B_CASES, data)
                output_language(root, "B_dev", dev_seen, data)
                chosen = select_dev(dev_seen, B_CASES)
                write_json(root / "selection.json", chosen)
                update_status(root, B=f"{'完成' if chosen['n_images']==100 else '部分完成'}，"
                    f"{chosen['n_images']}/100 张用于筛选，P*={chosen['P_star']}。")
            else:
                chosen = json.loads((root / "selection.json").read_text(encoding="utf-8"))
            parts["B"] = chosen
            saved_summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
            if stage == "B" or "C" not in saved_summary:
                report(root, manifest, parts)
            if stage == "B":
                return 0

            active = "C"
            adjusted = budget_with_actuals(root, timing)
            plan_path = root / "C_plan.json"
            plan = (json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.is_file()
                    else plan_c(adjusted, chosen["selected"], chosen["P_star"]))
            write_json(plan_path, plan)
            cases = [tuple(row) for row in plan["cases"]]
            LOG.info("C plan frozen from dev only | P* %s | %.2fh | priorities=%s | omitted=%d",
                     chosen["P_star"], plan["estimate_hours"], plan["priorities"], len(plan["omitted"]))
            update_status(root, C="进行中，已冻结 dev 入选、阈值和时间预算。")
            begin = time.perf_counter()
            done = run_language(engine, args, test, cases, prefix, "C")
            save_elapsed(root / "C_formal_timing.json", done, time.perf_counter() - begin)
            seen = load_language(root, test, cases, data)
            output_language(root, "C_test", seen, data)
            c1, c2, c3 = summaries(seen, cases, args.seed, manifest["has_labels"])
            c4, map_c1 = [], {(r["condition"], r["purification"], r["method"]): r for r in c1}
            for row in c1:
                if row["condition"] in JPEG and row["purification"] == "P_none":
                    other = map_c1.get((JPEG[row["condition"]][0], "P_none", row["method"]))
                    c4.append(dict(row, uncompressed=other["flip"] if other else None))
            c5, c6 = gate_stats(seen, data, chosen["P_star"], thresholds, args.seed)
            parts["C"] = dict(C1=c1, C2=c2, C3=c3, C4=c4, C5=c5, C6=c6, thresholds=thresholds,
                              detectors=detector_rates(data, test, thresholds, args.seed))
            all_c = complete_plan(root, plan, c1, len(test))
            update_status(root, C=f"{'完成' if all_c else '部分完成'}，{done}/200 张完成计划内全部组合，"
                f"预算裁剪 {len(plan['omitted'])} 个每图组合。")
            report(root, manifest, parts, plan)
            if stage == "C":
                return 0
            active = "D"
            adaptive(root, args, engine, manifest, dev, parts, data, thresholds, prefix, timing, plan, all_c)
        return 0
    except Exception as error:
        LOG.exception("Experiment stopped at a stage boundary")
        update_status(root, **{active: f"停止，{type(error).__name__}，见 log.txt。"})
        return 2


def adaptive(root, args, engine, manifest, dev, parts, data, thresholds, prefix, timing, plan, all_c):
    from exp4_eot import run_eot
    from exp4_report import report

    a = json.loads((root / "A_formal_timing.json").read_text(encoding="utf-8"))
    if not all_c or a["images"] != manifest["n"] or parts["B"]["n_images"] != len(dev):
        update_status(root, D="跳过，A、B、C 尚有不完整或预算裁剪的组合。")
        return
    adjusted = budget_with_actuals(root, timing)
    c = json.loads((root / "C_formal_timing.json").read_text(encoding="utf-8"))
    spent = adjusted["A_hours"] + adjusted["B_hours"] + c["seconds"] / 3600 + sum(r["C_seconds"] for r in timing["samples"]) / 3600
    update_status(root, D="进行中，核对 EOT 实测预算。")
    outcome, state = run_eot(engine, args, dev, data, thresholds, prefix, max(0, LIMIT_HOURS - spent))
    update_status(root, D=state)
    if outcome:
        parts["D"] = outcome
        report(root, manifest, parts, plan)


def run_d_only(args, manifest, splits):
    from exp4_report import metadata

    root = args.out_dir
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    plan = json.loads((root / "C_plan.json").read_text(encoding="utf-8"))
    if not {"run", "A", "B", "C"}.issubset(summary) or not all(r.get("state") == "完成" for r in plan["priorities"]):
        update_status(root, D="跳过，D 要求 A、B、C 全部完成。")
        return 2
    parts = {key: summary[key] for key in "ABC"}
    prefix, timing = smoke_language(args, splits)
    data = metadata(root, manifest["images"])
    with ExitStack() as files:
        engine = StudyDecoder(args, files)
        adaptive(root, args, engine, manifest, splits["dev"], parts, data, parts["C"]["thresholds"], prefix, timing, plan, True)
    return 0
