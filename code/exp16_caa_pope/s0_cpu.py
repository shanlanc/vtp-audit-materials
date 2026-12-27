"""Exp16 S0: Pure CPU recomputation of A1 (ExcessAC), A2 (matched-ASR noise), A3 (Interaction).

Strictly calls Exp15 stats15.py functions (Frame, vectors, verify_frame, ro) without redefining metrics.
"""
from __future__ import annotations
from contextlib import ExitStack, closing
import numpy as np
from common16 import *
import stats15

MAP = {
    'CIRA': ['cira', 'cira_seed43'],
    'Sigma32': ['gauss_sigma32_cc'] + [f'sigma32_s{i}' for i in range(1, 5)],
    'PGD': ['pgd_vis_eps4_cc', 'pgd_p1', 'pgd_p2'],
}


def fmt_ratio(r):
    return f'{r:.3f}' if r is not None else '—'


def run_s0():
    guard()
    out_dir = R16 / 's0_cpu'
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = {'A1': {}, 'A2': {}, 'A3': {}, 'marginal_diagnostics': {}}
    lines = [
        '# S0 · 纯 CPU 补算报告（A1–A3，探索性）',
        '',
        '全部统计直接调用 Exp15 `stats15.py` 的 `vectors`、`Frame` 与层级 bootstrap (`resample_seeds=True`)，'
        '按图像聚类 B=1000，seed=42，单侧 p = (b+1)/(B+1)。',
        '样本列格式为：`n_items/n_images · |U| · valid_B`。注：Exp15 中 `cira_seed43` 与 `cira` 逐位相同，'
        'A1/A3 沿用 Exp15 F3/F4 的 `CIRA=[cira, cira_seed43]` 组结构并附加单种子核验。',
        '',
    ]

    with ExitStack() as st:
        db_e1 = st.enter_context(closing(stats15.ro(R14 / 'e1/eval_exp12.sqlite')))
        db_benign = st.enter_context(closing(stats15.ro(R14 / 'benign/eval_exp12.sqlite')))
        db_cira43 = st.enter_context(closing(stats15.ro(R15 / 'r1_cira43/eval_exp12.sqlite')))
        db_noise = st.enter_context(closing(stats15.ro(R15 / 'r1_noise/eval_exp12.sqlite')))
        db_r3 = st.enter_context(closing(stats15.ro(R15 / 'r3_benign/eval_exp12.sqlite')))

        # ---- A1 & A3 ----
        lines += [
            '## A1 · ExcessAC 配对差（层级 bootstrap）',
            '',
            '|任务|比较|Null|题/图 · U · B|层级 CI (pp)|仅图像 CI (pp)|宽度比|b/B|原始 p|',
            '|---|---|---|---|---|---|---:|---:|---:|',
        ]
        a3_rows = []
        diag_rows = []

        for task in TASKS:
            key, u, v_cira = stats15.vectors(db_e1, task, 'cira')
            fr = stats15.Frame(key, u)
            by_group = {}
            for gn, names in MAP.items():
                data = {}
                for j, name in enumerate(names):
                    db = db_e1 if j == 0 else (db_cira43 if gn == 'CIRA' else db_noise)
                    q, w, v = stats15.vectors(db, task, name)
                    stats15.verify_frame(key, u, q, w)
                    data[name] = v
                by_group[gn] = data

            # Marginal diagnostics for CIRA, Sigma32 mean, PGD mean
            metrics['marginal_diagnostics'][task] = {}
            for gn in ('CIRA', 'Sigma32', 'PGD'):
                metrics['marginal_diagnostics'][task][gn] = {}
                for metric_prefix in ('AC_', 'Interaction_'):
                    for n in NULLS:
                        fname = metric_prefix + n
                        vals = [v[fname] for v in by_group[gn].values()]
                        # Mean over seeds with image-only bootstrap for descriptive reference
                        m_arr = np.mean(vals, axis=0)
                        st_m = fr.stats(m_arr)
                        metrics['marginal_diagnostics'][task][gn][fname] = st_m
                        diag_rows.append(
                            f"|{task.upper()}|{gn}|{fname}|{stats15.ntext(st_m)}|{stats15.show(st_m)}|{st_m['b']}/{BOOT}|{st_m['p']:.6f}|"
                        )

            metrics['A1'][task] = {}
            for other in ('Sigma32', 'PGD'):
                for n in NULLS:
                    field = 'AC_' + n
                    aa = [v[field] for v in by_group['CIRA'].values()]
                    bb = [v[field] for v in by_group[other].values()]
                    h = fr.compare(aa, bb, resample_seeds=True)
                    img_only = fr.compare(aa, bb, resample_seeds=False)
                    # Single-seed CIRA sanity check
                    h_single = fr.compare([by_group['CIRA']['cira'][field]], bb, resample_seeds=True)
                    ratio = (h['hi'] - h['lo']) / (img_only['hi'] - img_only['lo']) if img_only['hi'] > img_only['lo'] else None
                    label = f'CIRA − {other} · {n}'
                    metrics['A1'][task][label] = dict(
                        hier=h, images=img_only, width_ratio=ratio, single_cira_check=h_single
                    )
                    lines.append(
                        f"|{task.upper()}|CIRA − {other}|{n}|{stats15.ntext(h)}|{stats15.show(h)}|"
                        f"{stats15.show(img_only)}|{fmt_ratio(ratio)}|{h['b']}/{BOOT}|{h['p']:.6f}|"
                    )

            metrics['A3'][task] = {}
            for n in NULLS:
                field = 'Interaction_' + n
                aa = [v[field] for v in by_group['CIRA'].values()]
                bb = [v[field] for v in by_group['Sigma32'].values()]
                h = fr.compare(aa, bb, resample_seeds=True)
                img_only = fr.compare(aa, bb, resample_seeds=False)
                h_single = fr.compare([by_group['CIRA']['cira'][field]], bb, resample_seeds=True)
                ratio = (h['hi'] - h['lo']) / (img_only['hi'] - img_only['lo']) if img_only['hi'] > img_only['lo'] else None
                label = f'CIRA − Sigma32 · {n}'
                metrics['A3'][task][label] = dict(
                    hier=h, images=img_only, width_ratio=ratio, single_cira_check=h_single
                )
                a3_rows.append(
                    f"|{task.upper()}|CIRA − Sigma32|{n}|{stats15.ntext(h)}|{stats15.show(h)}|"
                    f"{stats15.show(img_only)}|{fmt_ratio(ratio)}|{h['b']}/{BOOT}|{h['p']:.6f}|"
                )

        lines += [
            '',
            '## A2 · CIRA 与同 ASR_U 良性高斯噪声的配对超额差',
            '',
            '插值规则同附录 D.3 / E-e：在 R3 高斯曲线（σ4/8/16/32/48/64）上按 ASR_U 查找；'
            '若 CIRA 的 ASR_U 与某强度点重合（差 < 1e-9），直接使用该点做配对 bootstrap；'
            '否则在相邻区间内每个 bootstrap 样本重算线性插值权重（越界 [0,1] 剔除并记有效次数）。',
            '',
            '|任务|匹配方式|Null|题/图 · U · B|CIRA − 同ASR噪声 (pp)|同ASR噪声估计 (pp)|b/B|原始 p|',
            '|---|---|---|---|---|---|---:|---:|',
        ]

        curve = [
            ('gauss_sigma4_cc', 4, db_benign, False),
            ('gauss_sigma8_cc', 8, db_benign, False),
            ('gauss_sigma16_cc', 16, db_e1, False),
            ('gauss_sigma32_cc', 32, db_e1, False),
            ('gauss_sigma48', 48, db_r3, True),
            ('gauss_sigma64', 64, db_r3, True),
        ]

        for task in TASKS:
            key, u, v_cira = stats15.vectors(db_e1, task, 'cira')
            fr = stats15.Frame(key, u)
            vec = {'cira': v_cira}
            for cname, _, db, aa_only in curve:
                a, b, r = stats15.vectors(db, task, cname, aa_only=aa_only)
                stats15.verify_frame(key, u, a, b)
                vec[cname] = r

            cnames = [c[0] for c in curve]
            sigs = [c[1] for c in curve]
            yn, bs = fr.means([vec[c]['ASR_U'] for c in cnames])
            aim, ar = fr.means(vec['cira']['ASR_U'])

            task_a2 = {
                'cira_asr_u_pct': float(aim[0] * 100),
                'gaussian_asr_u_pct': {str(s): float(y * 100) for s, y in zip(sigs, yn)},
                'matches': [],
            }

            exact_idx = [j for j, y in enumerate(yn) if abs(aim[0] - y) <= 1e-12]
            if exact_idx:
                j = exact_idx[0]
                cname = cnames[j]
                sig_val = sigs[j]
                entry = {
                    'mode': 'exact',
                    'matched_sigma': float(sig_val),
                    'matched_condition': cname,
                    'nulls': {},
                }
                for n in NULLS:
                    c_m, c_b = fr.means(vec['cira'][n])
                    g_m, g_b = fr.means(vec[cname][n])
                    diff = fr.pack(c_m[0] - g_m[0], c_b[0] - g_b[0])
                    noise_stat = fr.pack(g_m[0], g_b[0])
                    entry['nulls'][n] = {'diff': diff, 'noise': noise_stat}
                    lines.append(
                        f"|{task.upper()}|精确重合 σ={sig_val} (ASR_U={aim[0]*100:.2f}%)|{n}|"
                        f"{stats15.ntext(diff)}|{stats15.show(diff)}|{stats15.show(noise_stat)}|"
                        f"{diff['b']}/{BOOT}|{diff['p']:.6f}|"
                    )
                task_a2['matches'].append(entry)
            elif aim[0] > max(yn):
                task_a2['status'] = 'UNESTIMATED_ABOVE_SIGMA64'
                lines.append(
                    f"|{task.upper()}|超出 σ64 范围 (CIRA ASR_U={aim[0]*100:.2f}% > σ64 {max(yn)*100:.2f}%)|—|—|未估计|—|—|—|"
                )
            else:
                found = False
                for j, (low, high) in enumerate(zip(yn, yn[1:])):
                    if min(low, high) <= aim[0] <= max(low, high) and low != high:
                        found = True
                        w = float((aim[0] - low) / (high - low))
                        nr = ar[0] - bs[j]
                        dr = bs[j + 1] - bs[j]
                        wb = np.divide(nr, dr, out=np.full(len(dr), np.nan), where=dr != 0)
                        wb[(wb < 0) | (wb > 1)] = np.nan
                        matched_sigma = float(sigs[j] + (sigs[j + 1] - sigs[j]) * w)
                        entry = {
                            'mode': 'interpolated',
                            'interval': [sigs[j], sigs[j + 1]],
                            'weight': w,
                            'matched_sigma': matched_sigma,
                            'nulls': {},
                        }
                        for n in NULLS:
                            c_m, c_b = fr.means(vec['cira'][n])
                            a, aa = fr.means([vec[cnames[j]][n], vec[cnames[j + 1]][n]])
                            noise_est = a[0] + (a[1] - a[0]) * w
                            noise_bs = aa[0] + (aa[1] - aa[0]) * wb
                            diff_est = c_m[0] - noise_est
                            diff_bs = c_b[0] - noise_bs
                            diff = fr.pack(diff_est, diff_bs)
                            noise_stat = fr.pack(noise_est, noise_bs)
                            entry['nulls'][n] = {'diff': diff, 'noise': noise_stat}
                            lines.append(
                                f"|{task.upper()}|区间 [{sigs[j]},{sigs[j+1]}] 插值 σ≈{matched_sigma:.2f} (w={w:.3f})|{n}|"
                                f"{stats15.ntext(diff)}|{stats15.show(diff)}|{stats15.show(noise_stat)}|"
                                f"{diff['b']}/{BOOT}|{diff['p']:.6f}|"
                            )
                        task_a2['matches'].append(entry)
                if not found:
                    task_a2['status'] = 'UNESTIMATED_OUT_OF_RANGE'
                    lines.append(f"|{task.upper()}|未落在相邻区间内 (ASR_U={aim[0]*100:.2f}%)|—|—|未估计|—|—|—|")

            metrics['A2'][task] = task_a2

        lines += [
            '',
            '## A3 · Interaction 配对差（CIRA − σ32 五种子均值，层级 bootstrap）',
            '',
            '|任务|比较|Null|题/图 · U · B|层级 CI (pp)|仅图像 CI (pp)|宽度比|b/B|原始 p|',
            '|---|---|---|---|---|---|---:|---:|---:|',
            *a3_rows,
            '',
            '## 附 · 边际 ExcessAC 与 Interaction 参考（按组种子均值，图像聚类 bootstrap）',
            '',
            '|任务|条件组|指标|题/图 · U · B|估计及 95% CI (pp)|b/B|原始 p|',
            '|---|---|---|---|---|---:|---:|',
            *diag_rows,
        ]

    save(out_dir / 'metrics_s0.json', metrics)
    render(out_dir / 'REPORT_s0_cpu.md', '\n'.join(lines))
    log('s0_cpu 完成 · 已写入 metrics_s0.json 与 REPORT_s0_cpu.md')


if __name__ == '__main__':
    run_s0()
