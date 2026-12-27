"""Image-cluster bootstrap and numeric reports for FastV."""

from collections import defaultdict
import csv

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from exp3_fastv_robustness import EPS, LOG, PRIMARY_METHODS, RATIOS, write_json, write_text


ADV = tuple(name for name in EPS if name.startswith("adv"))
BOOT = 1000


def selfcheck(root, results, token_ids, elapsed, n_target):
    checks = {"images": len(results), "n_expected": 5, "answer_ids": {"Yes": token_ids[0], "No": token_ids[1]},
              "run_seconds": elapsed, "passed": False}
    if len(results) == 5 and all(result.get("audit") for result in results):
        audits = [r["audit"] for r in results]
        values = {name: np.concatenate([np.asarray(result[name], dtype=np.float64) for result in audits])
                  for name in ("full", "r0", "official")}
        same = [row["flip"] == 0 for result in results for row in result["entries"]
                if row["condition"] == "clean" and row["method"] == "fastv0.5"]
        rnd = np.array([r["conditions"]["rnd_eps4"]["mean_cos_dist"] for r in results])
        attacks = []
        for name in ADV:
            distances = np.array([r["conditions"][name]["mean_cos_dist"] for r in results])
            delta = distances - rnd
            attacks.append(dict(condition=name, adv_mean=float(distances.mean()), rnd_mean=float(rnd.mean()),
                                adv_greater_fraction=float((delta > 0).mean()),
                                passes=bool(delta.mean() > 0 and np.median(delta) > 0)))
        checks.update(prompts=len(same), official_r0_max_abs=float(np.abs(values["official"] - values["r0"]).max()),
                      official_full_max_abs=float(np.abs(values["official"] - values["full"]).max()),
                      clean_fastv05_sign_agreement=float(np.mean(same)), attack=attacks,
                      estimated_full_seconds=float(np.mean([r["duration_seconds"] for r in results]) * n_target))
        checks["passed"] = (checks["official_r0_max_abs"] <= 0.05 and checks["official_full_max_abs"] <= 0.05
                             and checks["clean_fastv05_sign_agreement"] >= 0.8 and all(row["passes"] for row in attacks))

    lines = ["# 五张图的实测自检", "", f"完成 {checks['images']}/5 张。",
             f"(e) 直接续写 ` Yes` 和 ` No` 的 token ID 分别为 `{token_ids[0]}` 和 `{token_ids[1]}`。"]
    if "official_r0_max_abs" in checks:
        lines.extend(["", f"(a) 官方前向 vs R=0 的最大绝对 score 差 {checks['official_r0_max_abs']:.8f}。",
                      f"(b) 官方前向 vs full 的最大绝对 score 差 {checks['official_full_max_abs']:.8f}。",
                      f"(c) clean 下 FastV 0.5 和 full 同向 {checks['clean_fastv05_sign_agreement']:.2%}"
                      f"（{checks['prompts']} 个问题）。", "", "(d) 投影前的逐 token 平均余弦距离。", "",
                      "| 条件 | adv 平均 | rnd 平均 | adv > rnd 比例 |", "| --- | ---: | ---: | ---: |"])
        for row in checks["attack"]:
            lines.append(f"| {row['condition']} | {row['adv_mean']:.6f} | {row['rnd_mean']:.6f} | {row['adv_greater_fraction']:.2%} |")
        lines.extend(["", f"从五张图的实测用时线性外推，N={n_target} 约 {checks['estimated_full_seconds'] / 3600:.3f} 小时。"])
    else:
        lines.extend(["", "(a)–(d) 缺少完整的五张图记录。样本错误见 log.txt。"])
    lines.extend(["", "自检状态：通过。" if checks["passed"] else "自检状态：未通过。", ""])
    write_json(root / "selfcheck.json", checks)
    write_text(root / "selfcheck.md", "\n".join(lines))
    LOG.info("Smoke figures: %s", checks)
    return checks["passed"]


def report(root, manifest, results):
    if not results:
        raise ValueError("There are no completed image records to analyze")
    rows = [row for result in results for row in result["entries"]]
    data = defaultdict(list)
    indexes = {item["image"]: i for i, item in enumerate(results)}
    sizes = np.array([item["n_questions"] for item in results], dtype=np.float64)
    for row in rows:
        data[row["condition"], row["method_group"]].append(row)
    generator = np.random.default_rng(manifest["seed"])
    draws = generator.integers(0, len(results), size=(BOOT, len(results)))
    denominators = sizes[draws].sum(axis=1)

    def grouped_flips(group):
        sums, counts = np.zeros(len(sizes)), np.zeros(len(sizes))
        for row in group:
            index = indexes[row["image"]]
            sums[index] += row["flip"]
            counts[index] += 1
        if (counts == 0).any() or len(set(counts / sizes)) != 1:
            raise ValueError("Missing image-condition predictions or unequal random replicate counts")
        return sizes * sums / counts

    image_flips = {key: grouped_flips(group) for key, group in data.items()}

    def bootstrap(terms):
        totals = sum(multiplier * image_flips[key] for key, multiplier in terms)
        distribution = totals[draws].sum(axis=1) / denominators
        lo, hi = np.quantile(distribution, (0.025, 0.975))
        return dict(mean=float(totals.sum() / sizes.sum()), lower=float(lo), upper=float(hi))

    summary = {"run": dict(n_requested=manifest["n"], images=len(results), questions=int(sizes.sum()),
                           source=manifest["source"], has_labels=manifest["has_labels"], seed=manifest["seed"],
                           bootstrap_replicates=BOOT, model_revision=manifest["model_revision"]),
               "flip_rate": [], "attack_effects": [], "cross_diagnostics": [], "jaccard": [],
               "classification": [], "compute": [], "exploratory_auc": []}
    for (condition, method), group in data.items():
        is_regular = method in PRIMARY_METHODS
        key = dict(condition=condition, method=method)
        record = dict(key, flip=bootstrap([((condition, method), 1)]),
                      mean_abs_delta=float(np.mean([row["abs_delta_score"] for row in group])))
        summary["flip_rate" if is_regular else "cross_diagnostics"].append(record)
        if method.startswith("fastv"):
            js = np.asarray([row["jaccard"] for row in group])
            summary["jaccard"].append(dict(key, mean=float(js.mean()), median=float(np.median(js))))
        if manifest["has_labels"]:
            variants = defaultdict(list)
            for row in group:
                variants[row["method"]].append(row)
            metrics = []
            for variant in variants.values():
                y = np.asarray([row["label"] for row in variant])
                p = np.asarray([row["prediction"] for row in variant])
                metrics.append(((p == y).mean(), f1_score(y, p, zero_division=0), p.mean()))
            acc, f1, yes = np.asarray(metrics).mean(axis=0)
            summary["classification"].append(dict(key, accuracy=float(acc), f1=float(f1), yes_fraction=float(yes)))
        summary["compute"].append(dict(key, mean=float(np.mean([row["compute_ratio"] for row in group])),
            n_full=float(np.mean([row["n_full"] for row in group])), n_kept=float(np.mean([row["n_kept"] for row in group]))))

    def effect(condition, method, label, terms):
        return dict(condition=condition, method=method, contrast=label, **bootstrap(terms))

    for condition in list(EPS)[1:]:
        for method in PRIMARY_METHODS:
            summary["attack_effects"].append(effect(condition, method, "condition − clean",
                [((condition, method), 1), (("clean", method), -1)]))
        for ratio in RATIOS:
            fastv = f"fastv{ratio}"
            for other in ("full", f"random{ratio}"):
                terms = [((condition, fastv), 1), ((condition, other), -1)]
                summary["attack_effects"].append(effect(condition, fastv, f"FastV − {other}", terms))
                summary["attack_effects"].append(effect(condition, fastv, f"FastV − {other}, clean-adjusted",
                    terms + [(("clean", fastv), -1), (("clean", other), 1)]))
    for row in summary["cross_diagnostics"]:
        condition, method = row["condition"], row["method"]
        ratio = next(ratio for ratio in RATIOS if method.endswith(ratio))
        row["vs_fastv"] = bootstrap([((condition, method), 1), ((condition, f"fastv{ratio}"), -1)])
        row["vs_full"] = bootstrap([((condition, method), 1), ((condition, "full"), -1)])
    for condition in (*ADV, "adv_all"):
        for method in ("full", "fastv0.5"):
            group = data[condition, method] if condition in ADV else [r for attack in ADV for r in data[attack, method]]
            y = np.asarray([r["flip"] for r in group])
            positive = int(y.sum())
            for metric in ("tail_ratio", "H"):
                acc = None if positive in (0, len(y)) else float(roc_auc_score(y, [r[metric] for r in group]))
                summary["exploratory_auc"].append(dict(condition=condition, method=method, metric=metric,
                    n=len(y), positive=positive, auroc=acc))

    fields = list(rows[0])
    with (root / "per_item.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    charts(root, summary, data)
    markdown(root, summary)
    write_json(root / "summary.json", summary)
    LOG.info("Written %s image clusters, %s questions, and %s output rows.", len(results), int(sizes.sum()), len(rows))
    return summary


def markdown(root, summary):
    info = summary["run"]
    lines = ["# 实验 3 · FastV 问答稳定性", "",
             f"N={info['n_requested']}，实际图片数 {info['images']}，问题数 {info['questions']}，"
             f"问题来源 {info['source']}，{'有标签' if info['has_labels'] else '缺少标签'}。", "",
             "翻转率及差值区间以图片为簇，使用 1,000 次有放回重采样。随机剪枝先在三个底种子间平均。", ""]

    def heading(name, note=None):
        lines.extend([f"## {name}", ""])
        if note:
            lines.extend([note, ""])

    def table(columns, rows):
        lines.extend(["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"])
        lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
        lines.append("")

    def percent(value):
        return f"{value:.2%}"

    def interval(r):
        return f"{r['mean']:.2%} [{r['lower']:.2%}, {r['upper']:.2%}]"

    by_key = {(r["condition"], r["method"]): r for r in summary["flip_rate"]}
    heading("表 1 · 答案翻转率", "基线为同一图片、同一问题的 clean full。单元格为均值与 95% 区间。")
    table(("条件", *PRIMARY_METHODS), ((cond, *(interval(by_key[cond, method]["flip"]) for method in PRIMARY_METHODS)) for cond in EPS))
    heading("表 1b · 平均绝对 score 差")
    table(("条件", *PRIMARY_METHODS), ((cond, *(f"{by_key[cond, method]['mean_abs_delta']:.5f}" for method in PRIMARY_METHODS)) for cond in EPS))
    heading("表 2 · 翻转率差异与攻击增量")
    table(("条件", "方法", "对照", "差异与 95% 区间"),
          ((r["condition"], r["method"], r["contrast"], interval(r)) for r in summary["attack_effects"]))
    heading("表 3 · 交叉诊断")
    table(("条件", "方法", "翻转率", "平均 |Δscore|".replace("|", ""), "诊断 − FastV", "诊断 − full"),
          ((r["condition"], r["method"], interval(r["flip"]), f"{r['mean_abs_delta']:.5f}", interval(r["vs_fastv"]),
            interval(r["vs_full"])) for r in summary["cross_diagnostics"]))
    heading("表 4 · FastV token 集合 Jaccard")
    table(("条件", "方法", "均值", "中位数"), ((r["condition"], r["method"], f"{r['mean']:.5f}", f"{r['median']:.5f}")
        for r in summary["jaccard"]))
    heading("表 5 · 准确率、F1 与 yes 比例")
    if summary["classification"]:
        table(("条件", "方法", "准确率", "F1", "yes 比例"), ((r["condition"], r["method"], percent(r["accuracy"]),
            f"{r['f1']:.5f}", percent(r["yes_fraction"])) for r in summary["classification"]))
    else:
        lines.extend(["未提供标签。", ""])
    heading("表 6 · 相对语言模型层计算量")
    table(("条件", "方法", "平均原长度", "平均保留长度", "相对 full"), ((r["condition"], r["method"],
        f"{r['n_full']:.3f}", f"{r['n_kept']:.3f}", percent(r["mean"])) for r in summary["compute"]))
    heading("表 7 · 探索性 AUROC", "按图像及问题记录翻转标签。一个图像的多个问题共享谱特征，样本量有限。")
    table(("条件", "方法", "分数", "记录数", "翻转数", "AUROC"), ((r["condition"], r["method"], r["metric"],
        r["n"], r["positive"], "—" if r["auroc"] is None else f"{r['auroc']:.5f}") for r in summary["exploratory_auc"]))
    write_text(root / "summary.md", "\n".join(lines))


def charts(root, summary, data):
    plt.style.use("seaborn-v0_8-whitegrid")
    directory = root / "figs"
    directory.mkdir(exist_ok=True)
    palette = ("#4c596a", "#247b8a", "#4fa4a0", "#aa5642", "#d4865b")

    def finish(fig, file):
        fig.savefig(directory / file, dpi=160, facecolor="white")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.9), layout="constrained")
    groups = {(r["condition"], r["method"]): r["flip"] for r in summary["flip_rate"]}
    x, width = np.arange(len(EPS)), .15
    for i, (name, color) in enumerate(zip(PRIMARY_METHODS, palette)):
        values = [groups[cond, name] for cond in EPS]
        heights = [v["mean"] for v in values]
        errors = np.maximum(0, [[v["mean"] - v["lower"] for v in values], [v["upper"] - v["mean"] for v in values]])
        ax.bar(x + width * (i - 2), heights, width, yerr=errors, capsize=2, label=name, color=color)
    ax.set_xticks(x, tuple(EPS))
    ax.set(title="Answer flips relative to clean full", ylabel="Flip rate · 95% image-cluster interval")
    ax.legend(ncols=3)
    finish(fig, "flip_rate.png")

    fig, ax = plt.subplots(figsize=(8, 4.3), layout="constrained")
    keys = list(EPS)[1:]
    x = np.arange(len(keys))
    groups = {(r["condition"], r["method"]): r["mean"] for r in summary["jaccard"]}
    for i, (r, color) in enumerate(zip(RATIOS, palette[1:])):
        ax.bar(x + .3 * (i - .5), [groups[c, f"fastv{r}"] for c in keys], .3, label=f"FastV R={r}", color=color)
    ax.set_xticks(x, keys)
    ax.set(title="Visual token selection vs the same clean image and prompt", ylabel="Mean Jaccard", ylim=(0, 1))
    ax.legend()
    finish(fig, "jaccard.png")

    fig, axes = plt.subplots(2, 3, figsize=(11, 6.8), layout="constrained")
    fig.suptitle("Exploratory score changes · one point per image, averaged over its prompts")
    for i, method in enumerate(("full", "fastv0.5")):
        for j, condition in enumerate(ADV):
            by_image = defaultdict(list)
            for row in data[condition, method]:
                by_image[row["image"]].append(row)
            x = [group[0]["tail_ratio"] for group in by_image.values()]
            y = [np.mean([row["abs_delta_score"] for row in group]) for group in by_image.values()]
            axes[i, j].scatter(x, y, s=16, color=palette[i], alpha=.68, edgecolors="none")
            axes[i, j].set(title=f"{condition} · {method}", xlabel="tail_ratio (k=32)", ylabel="Mean absolute score change")
    finish(fig, "tail_vs_score_change.png")
