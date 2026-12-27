"""CSV, prespecified comparisons, and image-cluster bootstrap for experiment 4."""

from collections import defaultdict
import csv
import io
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from exp3_fastv_robustness import atomic, write_json, write_text
from exp4_purification import (CONDITIONS, DEV_CONDITIONS, FORCED, IMAGE_P, LOG, METHODS, PURIFIERS,
                               read_vision, vision_file)
from exp4_decoder import read_scores


def write_csv(path, rows, fields):
    def dump(handle):
        wrapper = io.TextIOWrapper(handle, encoding="utf-8", newline="")
        try:
            writer = csv.DictWriter(wrapper, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            wrapper.flush()
        finally:
            wrapper.detach()

    atomic(path, dump)


def metadata(root, images, conditions=CONDITIONS):
    result = {}
    for im in images:
        for condition in conditions:
            path = vision_file(root, im, condition)
            if path.is_file():
                result[im["image"], condition] = read_vision(path)
    return result


def vision_report(root, data):
    rows, groups = [], defaultdict(list)
    for (image, condition), entry in data.items():
        for p, row in entry["measurements"].items():
            rows.append(dict(image=image, split=entry["split"], condition=condition, purification=p,
                pair_cos_T1=entry["pair_cos_T1"], tail_ratio32=entry["tail_ratio32"], **row,
                attack_source=entry["attack_source"]))
            groups[condition, p].append(row)
    fields = ("image", "split", "condition", "purification", "pair_cos_T1", "tail_ratio32", "d_feat", "purification_ms", "k", "attack_source")
    write_csv(root / "partA_feature.csv", rows, fields)
    aggregate = []
    for (condition, p), entries in groups.items():
        values = np.array([r["d_feat"] for r in entries])
        ks = np.array([r["k"] for r in entries if r["k"] is not None])
        rank = None if not len(ks) else dict(mean=float(ks.mean()), p05=float(np.quantile(ks, .05)), p95=float(np.quantile(ks, .95)))
        aggregate.append(dict(condition=condition, purification=p, n=len(entries), mean=float(values.mean()),
            sd=float(values.std(ddof=1)) if len(values) > 1 else 0.0, rank=rank,
            mean_purification_ms=float(np.mean([r["purification_ms"] for r in entries]))))
    return aggregate


def load_language(root, images, cases, data):
    seen = {}
    for im in images:
        name = im["image"]
        baseline = read_scores(root, im, ("clean", "P_none", "full"))
        if baseline is None:
            continue
        labels = [q["label"] for q in im["questions"]]
        available = {}
        for case in cases:
            scores = read_scores(root, im, case)
            if scores is not None and (name, case[0]) in data:
                if scores.shape != baseline.shape or len(scores) != len(labels) or not np.isfinite(scores).all():
                    raise ValueError(f"Invalid score cache for {name}/{case}")
                available[case] = scores
        seen[name] = dict(image=im, baseline=baseline, scores=available, labels=labels)
    return seen


def output_language(root, phase, seen, data):
    fields = ("image", "split", "question_id", "question", "label", "condition", "purification", "method",
              "score", "reference_score", "prediction", "reference_prediction", "flip", "abs_delta_score", "tail_ratio32", "pair_cos_T1")

    def rows():
        for name, image in seen.items():
            base = image["baseline"]
            for (condition, purifier, method), scores in image["scores"].items():
                entry = data[name, condition]
                for i, (s, ref) in enumerate(zip(scores, base)):
                    yield dict(image=name, split=image["image"]["split"], question_id=i,
                        question=image["image"]["questions"][i]["text"], label=image["labels"][i], condition=condition,
                        purification=purifier, method=method, score=float(s), reference_score=float(ref), prediction=int(s > 0),
                        reference_prediction=int(ref > 0), flip=int((s > 0) != (ref > 0)), abs_delta_score=abs(float(s - ref)),
                        tail_ratio32=entry["tail_ratio32"], pair_cos_T1=entry["pair_cos_T1"])
    write_csv(root / f"part{phase}.csv", rows(), fields)


def select_dev(seen, cases):
    full = [row for row in seen.values() if all(case in row["scores"] for case in cases)]
    if not full:
        raise ValueError("No development image has all prespecified screening cases")

    def rate(c, p):
        return float(np.concatenate([(row["scores"][c, p, "full"] > 0) != (row["baseline"] > 0) for row in full]).mean())

    c1 = [dict(purification=p, cost=rate("clean", p), resid=float(np.mean([rate(c, p) for c in DEV_CONDITIONS[1:4]])))
          for p in PURIFIERS]
    eligible = sorted([row for row in c1 if row["cost"] <= .08], key=lambda row: (row["resid"], row["cost"]))
    selected = list(dict.fromkeys([row["purification"] for row in eligible[:3]] + list(FORCED)))
    star = eligible[0]["purification"] if eligible else None
    for row in c1:
        row.update(eligible=bool(row["cost"] <= .08), selected=row["purification"] in selected,
                   P_star=row["purification"] == star)
    return dict(n_images=len(full), n_questions=sum(len(row["baseline"]) for row in full),
                selected=selected, P_star=star, rows=c1)


class ClusterBootstrap:
    def __init__(self, seed):
        self.seed = seed
        self.indices = {}

    def rates(self, numerator, denominator):
        n, d = np.asarray(numerator, dtype=np.float64), np.asarray(denominator, dtype=np.float64)
        if len(d) == 0 or d.sum() == 0:
            return dict(mean=None, lower=None, upper=None, valid_draws=0, denominator=int(d.sum()))
        size = len(d)
        if size not in self.indices:
            self.indices[size] = np.random.default_rng(self.seed).integers(size, size=(1000, size))
        draw = self.indices[size]
        event, base = n[draw].sum(axis=1), d[draw].sum(axis=1)
        valid = base > 0
        distribution = event[valid] / base[valid]
        lo, hi = np.quantile(distribution, [.025, .975])
        return dict(mean=float(n.sum() / d.sum()), lower=float(lo), upper=float(hi),
                    valid_draws=int(valid.sum()), denominator=int(d.sum()))


def summaries(seen, cases, seed, labels):
    boot = ClusterBootstrap(seed)
    c1, c2, c3 = [], [], []
    for condition, purifier, method in cases:
        case = condition, purifier, method
        available = [item for item in seen.values() if case in item["scores"]]
        if not available:
            continue
        y = [item["scores"][case] for item in available]
        r = [item["baseline"] for item in available]
        q = [len(a) for a in y]
        flip = [int(((a > 0) != (b > 0)).sum()) for a, b in zip(y, r)]
        identity = dict(condition=condition, purification=purifier, method=method, n_images=len(y), n_questions=sum(q))
        main = dict(identity, flip=boot.rates(flip, q),
                    abs_delta_score=boot.rates([np.abs(a - b).sum() for a, b in zip(y, r)], q),
                    yes_fraction=boot.rates([(a > 0).sum() for a in y], q))
        if labels:
            pred = [a > 0 for a in y]
            true = [np.asarray(item["labels"], dtype=bool) for item in available]
            main["accuracy"] = boot.rates([(a == b).sum() for a, b in zip(pred, true)], q)
            main["F1"] = boot.rates([2 * (a & b).sum() for a, b in zip(pred, true)],
                                    [a.sum() + b.sum() for a, b in zip(pred, true)])
        c1.append(main)

        prior = condition, "P_none", method
        paired = [item for item in available if prior in item["scores"]]
        initial = [(item["scores"][prior] > 0) != (item["baseline"] > 0) for item in paired]
        after = [(item["scores"][case] > 0) != (item["baseline"] > 0) for item in paired]
        nq = [len(a) for a in initial]
        match = dict(identity, n_images=len(initial), n_questions=sum(nq))
        c2.append(dict(match, recovery=boot.rates([(a & ~b).sum() for a, b in zip(initial, after)], [a.sum() for a in initial]),
                       collateral_damage=boot.rates([(~a & b).sum() for a, b in zip(initial, after)], [(~a).sum() for a in initial])))
        c3.append(dict(match, paired_flip_difference=boot.rates([int(b.sum()) - int(a.sum()) for a, b in zip(initial, after)], nq)))
    return c1, c2, c3


def dev_thresholds(data, dev):
    clean = [data[image["image"], "clean"] for image in dev if (image["image"], "clean") in data]
    if not clean:
        raise ValueError("No development clean scores available to calibrate thresholds")
    return {score: {str(q): float(np.quantile([row[score] for row in clean], q / 100)) for q in (90, 95)}
            for score in ("pair_cos_T1", "tail_ratio32")}


def detector_rates(data, test, thresholds, seed):
    b = ClusterBootstrap(seed)
    rows = []
    for condition in CONDITIONS:
        retained = [data[im["image"], condition] for im in test if (im["image"], condition) in data]
        for name, cuts in thresholds.items():
            for label, threshold in cuts.items():
                rows.append(dict(condition=condition, score=name, quantile=int(label), threshold=threshold,
                    n_images=len(retained), rate=b.rates([r[name] > threshold for r in retained], np.ones(len(retained)))))
    return rows


def gate_stats(seen, data, star, thresholds, seed):
    if star is None:
        return [], []
    boot = ClusterBootstrap(seed)
    outputs, costs = [], []
    rules = {"never": None, "always": None, "gate_pair@95": ("pair_cos_T1", "95"),
             "gate_pair@90": ("pair_cos_T1", "90"), "gate_tail@95": ("tail_ratio32", "95"), "oracle": None}
    for purification in list(dict.fromkeys((star, "P_blur1.0"))):
        for condition in CONDITIONS[2:]:
            for method in METHODS[:2]:
                required = [(c, p, method) for c in ("clean", condition) for p in ("P_none", purification)]
                items = [row for row in seen.values() if all(case in row["scores"] for case in required)]
                if not items:
                    continue
                for policy, detector in rules.items():
                    paired = []
                    for item in items:
                        observations = []
                        for c in ("clean", condition):
                            meta = data[item["image"]["image"], c]
                            go = (policy == "always" or policy == "oracle" and c != "clean" or
                                  detector is not None and meta[detector[0]] > thresholds[detector[0]][detector[1]])
                            go = go and purification != "P_none"
                            pred = item["scores"][c, purification if go else "P_none", method]
                            p_ms = meta["measurements"][purification]["purification_ms"] if go else 0.0
                            d_ms, enc = 0.0, 0
                            if detector is not None:
                                pair = detector[0] == "pair_cos_T1"
                                d_ms = meta["pair_detector_extra_ms"] if pair else meta["tail_detector_extra_ms"]
                                reuse = pair and purification == "P_blur1.0"
                                enc = int(pair) + int(go and purification in IMAGE_P and not reuse)
                                if reuse:
                                    p_ms = 0.0
                            change = np.mean((pred > 0) != (item["baseline"] > 0))
                            observations.append((change, go, enc, p_ms, d_ms))
                        paired.append(observations)
                    values = np.asarray(paired)
                    for prevalence in (.5, .1):
                        mixture = (1 - prevalence) * values[:, 0] + prevalence * values[:, 1]
                        info = dict(condition=condition, purification=purification, method=method, policy=policy,
                                    attack_fraction=prevalence, n_images=len(values))
                        if purification == star:
                            outputs.append(dict(info, flip=boot.rates(mixture[:, 0], np.ones(len(mixture))),
                                purification_fraction=float(mixture[:, 1].mean())))
                        costs.append(dict(info, additional_visual_encodes=float(mixture[:, 2].mean()),
                                          purification_ms=float(mixture[:, 3].mean()), detector_ms=float(mixture[:, 4].mean())))
    return outputs, costs


def report(root, manifest, parts, plan=None):
    sections = {"run": dict(N=manifest["n"], dev=100, test=200, seed=manifest["seed"],
        has_labels=manifest["has_labels"], source=manifest["source"], priority=plan["priorities"] if plan else [],
        omitted=plan["omitted"] if plan else [], bootstrap_replicates=1000), **parts}
    markdown(root, sections)
    charts(root, sections)
    write_json(root / "summary.json", sections)
    LOG.info("Summary and figures saved in %s", root)


def markdown(root, summary):
    run = summary["run"]
    lines = ["# 实验 4 · 净化与开关", "", f"N={run['N']}，dev={run['dev']}，test={run['test']}，种子 {run['seed']}，"
             f"{run['source']}，{'有标签' if run['has_labels'] else '无标签'}。", "",
             "语言翻转参考为同图同题的 clean、P_none、full。区间由 1,000 次图片聚类 bootstrap 得到。", ""]

    def table(headers, values):
        lines.extend(["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"])
        lines.extend("| " + " | ".join(map(str, row)) + " |" for row in values)
        lines.append("")

    def heading(title, note=None):
        lines.extend(["## " + title, ""])
        if note:
            lines.extend([note, ""])

    def ci(value, fraction=True):
        if value is None or value["mean"] is None:
            return "—"
        unit = ".2%" if fraction else ".5g"
        return f"{value['mean']:{unit}} [{value['lower']:{unit}}, {value['upper']:{unit}}]"

    def cond(r):
        return r["condition"], r["purification"], r["method"], r["n_images"], r["n_questions"]

    if run["priority"]:
        table(("优先级", "每图组合", "是否排入计划", "完成情况", "冒烟外推小时"),
              ((r["priority"], r["cases"], "是" if r["included"] else "否", r.get("state", "待运行"),
                f"{r['estimate_hours']:.3f}") for r in run["priority"]))
    if run["omitted"]:
        lines.extend(["按时限裁剪的组合数（每图）如下。", ""])
        table(("条件", "净化", "方法"), run["omitted"])
    elif run["priority"]:
        lines.extend(["每图因预算裁剪的组合数为 0。", ""])
    if "A" in summary:
        a = {(r["condition"], r["purification"]): r for r in summary["A"]}
        heading("A1 · 视觉特征距离", "单元格为逐图逐 token 平均余弦距离的均值 ± 样本标准差，括号中为图片数。")
        def distance(c, p):
            value = a.get((c, p))
            return "—" if value is None else f"{value['mean']:.5f} ± {value['sd']:.5f} ({value['n']})"
        table(("净化", *CONDITIONS), ((p, *(distance(c, p) for c in CONDITIONS)) for p in PURIFIERS))
        adaptive = [r for r in summary["A"] if r["purification"].startswith("P_lr_e")]
        if adaptive:
            table(("条件", "净化", "k 均值", "k P05", "k P95"), ((r["condition"], r["purification"],
                f"{r['rank']['mean']:.2f}", f"{r['rank']['p05']:.2f}", f"{r['rank']['p95']:.2f}") for r in adaptive))

    if "B" in summary:
        b = summary["B"]
        heading("B1 · Dev 筛选", f"共 {b['n_images']} 张完整 dev 图，{b['n_questions']} 题，P* 为 `{b['P_star']}`。")
        table(("净化", "clean cost", "三种 PGD resid", "cost ≤ 8%", "入选", "P*"),
              ((r["purification"], f"{r['cost']:.2%}", f"{r['resid']:.2%}", r["eligible"], r["selected"], r["P_star"]) for r in b["rows"]))

    if "C" in summary:
        c = summary["C"]
        star = summary["B"]["P_star"]
        heading("预先声明的主要比较", "H1 与 H2 列在下表。H3 对应 C4。H4 对应 C5 的 P* 开关策略；其余组合为探索性。")
        main1 = next((r for r in c["C3"] if (r["condition"], r["purification"], r["method"]) == ("adv_eps4", star, "full")), None)
        main2 = next((r for r in c["C1"] if (r["condition"], r["purification"], r["method"]) == ("clean", star, "full")), None)
        table(("比较", "分数", "均值 [95% 区间]"), (("H1", f"PGD 4/255 · {star} 减 P_none · full",
              ci(main1["paired_flip_difference"] if main1 else None)), ("H2", f"clean · {star} · full 翻转率", ci(main2["flip"] if main2 else None))))
        heading("C1 · Test 翻转率及分数变化")
        extra = ("准确率", "F1") if run["has_labels"] else ()
        table(("条件", "净化", "方法", "图", "题", "翻转率", "平均绝对 score 差", "yes 比例", *extra),
              ((*cond(r), ci(r["flip"]), ci(r["abs_delta_score"], False), ci(r["yes_fraction"]),
                *((ci(r.get("accuracy")), ci(r.get("F1"), False)) if extra else ())) for r in c["C1"]))
        heading("C2 · 恢复率与附带损伤")
        table(("条件", "净化", "方法", "图", "题", "原翻转题数", "恢复率", "原未翻转题数", "附带损伤"),
              ((*cond(r), r["recovery"]["denominator"], ci(r["recovery"]), r["collateral_damage"]["denominator"],
                ci(r["collateral_damage"])) for r in c["C2"]))
        heading("C3 · 与同方法 P_none 的配对翻转率差")
        table(("条件", "净化", "方法", "图", "题", "差值 [95% 区间]"),
              ((*cond(r), ci(r["paired_flip_difference"])) for r in c["C3"]))
        heading("C4 · H3 JPEG 后 P_none 翻转率")
        table(("压缩条件", "方法", "图片", "JPEG 后翻转率", "相应未压缩翻转率"),
              ((r["condition"], r["method"], r["n_images"], ci(r["flip"]), ci(r["uncompressed"])) for r in c["C4"]))
        heading("C5 · H4 开关策略", "阈值来自 dev clean。开关及混合人群指标按图平均。")
        table(("条件", "分数", "分位数", "阈值", "Test FPR 或检出率"),
              ((r["condition"], r["score"], r["quantile"], f"{r['threshold']:.7g}", ci(r["rate"])) for r in c["detectors"]))
        table(("攻击", "攻击图片权重", "方法", "策略", "图", "混合翻转率", "净化比例"),
              ((r["condition"], f"{r['attack_fraction']:.0%}", r["method"], r["policy"], r["n_images"], ci(r["flip"]),
                f"{r['purification_fraction']:.2%}") for r in c["C5"]))
        heading("C6 · 开关视塔调用与计时", "每张图的协议额外编码次数基于执行路径。耗时为实测净化与检测步骤的混合人群平均。"
                "为 P_blur1.0 单列复用同一模糊编码的成本。")
        table(("攻击", "攻击图片权重", "净化", "方法", "策略", "额外编码次数", "净化 ms", "检测 ms"),
              ((r["condition"], f"{r['attack_fraction']:.0%}", r["purification"], r["method"], r["policy"],
                f"{r['additional_visual_encodes']:.4f}", f"{r['purification_ms']:.3f}", f"{r['detector_ms']:.3f}") for r in c["C6"]))

    if "D" in summary:
        d = summary["D"]
        heading("D · 自适应攻击预警（探索性）", f"Dev 的 {d['n_images']} 张图。阈值沿用 B 阶段保存的 dev clean 95% 分位数。")
        table(("攻击", "分数", "AUROC", "检出率"), ((r["condition"], r["score"], f"{r['auroc']:.5f}" if r["auroc"] is not None else "—", f"{r['detect_rate']:.2%}")
            for r in d["detection"]))
        table(("净化", "EOT 特征余弦距离均值", "样本标准差"), ((r["purification"], f"{r['mean']:.5f}", f"{r['sd']:.5f}") for r in d["feature"]))
        table(("净化", "方法", "图", "题", "EOT 翻转率"), ((r["purification"], r["method"], r["n_images"], r["n_questions"], ci(r["flip"])) for r in d["language"]))

    write_text(root / "summary.md", "\n".join(lines) + "\n")


def charts(root, summary):
    path = root / "figs"
    path.mkdir(exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    colors = ("#1b7283", "#a64f3b", "#de8864", "#7563a6", "#4b8366", "#7593ac")

    def save(fig, name):
        fig.savefig(path / name, dpi=155, facecolor="white")
        plt.close(fig)

    def err(st):
        return [max(0, st["mean"] - st["lower"]), max(0, st["upper"] - st["mean"])]

    if "A" in summary:
        lookup = {(r["condition"], r["purification"]): r for r in summary["A"]}
        fig, axes = plt.subplots(3, 3, figsize=(15, 13), layout="constrained", sharey=True, sharex=True)
        for ax, condition in zip(axes.flat, CONDITIONS):
            names = [p for p in PURIFIERS if (condition, p) in lookup]
            vals = [lookup[condition, p] for p in names]
            ax.barh([p.removeprefix("P_") for p in names], [r["mean"] for r in vals], xerr=[r["sd"] for r in vals],
                    capsize=1.2, color=colors[0], alpha=.78)
            ax.set(title=condition, xlabel="Distance to clean Z")
        axes[0, 0].invert_yaxis()
        fig.suptitle("Projected feature distance · mean and sample SD", fontsize=15)
        save(fig, "A1_feature_distance.png")

    if "C" not in summary:
        return
    c = summary["C"]
    first = c["C1"]
    if not first:
        return
    lookup = {(r["condition"], r["purification"], r["method"]): r["flip"] for r in first}
    purifiers = list(dict.fromkeys(r["purification"] for r in first))
    categories = [condition for condition in CONDITIONS if any(key[0] == condition for key in lookup)]
    x = np.arange(len(categories))
    methods = [method for method in METHODS if any(r["method"] == method for r in first)]
    fig, panels = plt.subplots(len(methods), 1, figsize=(13, 4 * len(methods)), sharex=True,
                               squeeze=False, layout="constrained")
    axes = panels[:, 0]
    width = .82 / max(len(purifiers), 1)
    for ax, method in zip(axes, methods):
        for i, p in enumerate(purifiers):
            indexes = [k for k, name in enumerate(categories) if (name, p, method) in lookup]
            vals = [lookup[categories[k], p, method] for k in indexes]
            if vals:
                ax.bar(x[indexes] + (i - (len(purifiers) - 1) / 2) * width, [v["mean"] for v in vals],
                       yerr=np.asarray([err(v) for v in vals]).T, width=width, capsize=1.25, label=p, color=colors[i % len(colors)])
        ax.set(title=method, ylabel="Flip rate")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(ncol=3, fontsize=8)
    axes[-1].set_xticks(x, categories, rotation=24, ha="right")
    fig.suptitle("Test answer flips relative to clean full · image-cluster 95% intervals", fontsize=14)
    save(fig, "C1_flip_rate.png")

    figures = [r for r in c["C2"] if r["condition"] == "adv_eps4" and r["method"] == "full" and r["purification"] != "P_none"]
    if figures:
        fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
        x = np.arange(len(figures))
        for i, (name, text) in enumerate((("recovery", "Recovery"), ("collateral_damage", "Collateral damage"))):
            indices = [j for j,r in enumerate(figures) if r[name]["mean"] is not None]
            vals = [figures[j][name] for j in indices]
            if vals:
                ax.bar(x[indices] + .36 * (i - .5), [v["mean"] for v in vals], width=.36,
                       yerr=np.asarray([err(v) for v in vals]).T, capsize=2, label=text, color=colors[i])
        ax.set_xticks(x, [r["purification"] for r in figures], rotation=15, ha="right")
        ax.set(title="PGD 4/255 · full · conditional recovery and damage", ylabel="Rate")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend()
        save(fig, "C2_recovery_damage.png")

    gate = [r for r in c["C5"] if r["condition"] == "adv_eps4"]
    if gate:
        fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharey=True, layout="constrained")
        for ax, (method, share) in zip(axes.flat, [(method, share) for method in METHODS[:2] for share in (.5, .1)]):
            rows = [r for r in gate if r["method"] == method and r["attack_fraction"] == share]
            x = np.arange(len(rows))
            ax.bar(x, [r["flip"]["mean"] for r in rows], color=colors[0], capsize=2,
                   yerr=np.asarray([err(r["flip"]) for r in rows]).T)
            ax.set_xticks(x, [r["policy"] for r in rows], rotation=18, ha="right")
            ax.set(title=f"{method} · {share:.0%} attack", ylabel="Mixture flip rate")
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        fig.suptitle("Gate strategies · PGD 4/255 · image-cluster 95% intervals", fontsize=14)
        save(fig, "C5_gate_strategies.png")
