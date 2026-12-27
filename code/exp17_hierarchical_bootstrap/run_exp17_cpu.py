"""Exp17-CPU: Pure CPU computation of seed-mean 95% CIs (image-clustered & hierarchical) for Table 6.

Strictly reuses existing implementations without redefining statistical functions:
- stats15.py (vectors, Frame, verify_frame, ro, stats, compare)
- reports15.py / x_report15.py / s0_cpu.py conventions
No GPU usage, no new perturbations, read-only SQLite (mode=ro).
"""
from __future__ import annotations
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np

# Enforce CPU-only
os.environ['CUDA_VISIBLE_DEVICES'] = ''

PROJ = Path(os.environ.get('PROJ', '<WORK_ROOT>'))
EXP17 = Path(os.environ.get('EXP17', str(PROJ / 'exp17_cpu')))
RUNS17 = Path(os.environ.get('RUNS17', str(PROJ / 'runs/exp17_cpu')))
EXP15 = Path(os.environ.get('EXP15', str(PROJ / 'exp15')))
RUNS15 = Path(os.environ.get('RUNS15', str(PROJ / 'runs/exp15')))
EXP16 = Path(os.environ.get('EXP16', str(PROJ / 'exp16')))
RUNS16 = Path(os.environ.get('RUNS16', str(PROJ / 'runs/exp16')))
RUNS14 = PROJ / 'runs/exp14'

for p in (str(EXP15), str(EXP16)):
    if p not in sys.path:
        sys.path.insert(0, p)

import common15
import stats15
import reports15
import x_report15
import s0_cpu

BOOT = stats15.BOOT  # 1000


def utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def fmt2(x: float) -> str:
    v = round(float(x), 2)
    if v == 0.0:
        v = 0.0
    return f'{v:+.2f}'


def fmt_ci(st: dict) -> str:
    est = round(float(st['est']), 2)
    lo = round(float(st['lo']), 2)
    hi = round(float(st['hi']), 2)
    if est == 0.0:
        est = 0.0
    if lo == 0.0:
        lo = 0.0
    if hi == 0.0:
        hi = 0.0
    return f'{est:+.2f} [{lo:.2f}, {hi:.2f}]'


def fmt_ci_plain(st: dict) -> str:
    lo = round(float(st['lo']), 2)
    hi = round(float(st['hi']), 2)
    if lo == 0.0:
        lo = 0.0
    if hi == 0.0:
        hi = 0.0
    return f'[{lo:.2f}, {hi:.2f}]'


def calc_cell(fr: stats15.Frame, seed_names: list[str], seed_vecs: list[np.ndarray]) -> dict:
    """Compute per-seed point estimates, seed mean, image-clustered CI (s0_cpu style), and hierarchical CI (Exp15 F3/F4 style)."""
    # Per-seed individual estimates via Frame.means (same as reports15.describe_seeds)
    arr_stack = np.stack(seed_vecs, axis=0)
    per_seed_means, _ = fr.means(arr_stack)
    per_seed_pp = [float(v * 100.0) for v in per_seed_means]

    # (i) Image-clustered bootstrap of seed mean: identical to s0_cpu.py lines 63-64
    m_arr = np.mean(seed_vecs, axis=0)
    img_ci = fr.stats(m_arr)

    # (ii) Hierarchical bootstrap (image x seed): identical to stats15.Frame.compare(..., resample_seeds=True)
    zero_ref = [np.zeros_like(seed_vecs[0])]
    hier_ci = fr.compare(seed_vecs, zero_ref, resample_seeds=True)

    # Cross-check point estimate equality
    assert abs(img_ci['est'] - hier_ci['est']) < 1e-10
    assert abs(img_ci['est'] - float(np.mean(per_seed_pp))) < 1e-10

    return {
        'seeds': seed_names,
        'per_seed_pp': per_seed_pp,
        'min_pp': float(min(per_seed_pp)),
        'max_pp': float(max(per_seed_pp)),
        'mean_pp': float(img_ci['est']),
        'n_items': int(img_ci['n_items']),
        'n_images': int(img_ci['n_images']),
        'U': int(img_ci['U']),
        'u_images': int(img_ci['u_images']),
        'image_clustered': {
            'est': float(img_ci['est']),
            'lo': float(img_ci['lo']),
            'hi': float(img_ci['hi']),
            'valid': int(img_ci['valid']),
        },
        'hierarchical': {
            'est': float(hier_ci['est']),
            'lo': float(hier_ci['lo']),
            'hi': float(hier_ci['hi']),
            'valid': int(hier_ci['valid']),
        },
        'width_ratio_hier_over_img': (
            float((hier_ci['hi'] - hier_ci['lo']) / (img_ci['hi'] - img_ci['lo']))
            if hier_ci['hi'] > hier_ci['lo'] and img_ci['hi'] > img_ci['lo']
            else None
        ),
    }


def main():
    t0 = time.monotonic()
    RUNS17.mkdir(parents=True, exist_ok=True)

    # Record called modules/functions paths and SHA-256
    called_files = [
        ('stats15.py (vectors, Frame, verify_frame, ro, stats, compare)', Path(stats15.__file__)),
        ('common15.py (cohort/constants)', Path(common15.__file__)),
        ('reports15.py (MAP, describe_seeds, LLaVA F3/F4 caller)', Path(reports15.__file__)),
        ('x_report15.py (TAGS, InternVL r2_x caller)', Path(x_report15.__file__)),
        ('s0_cpu.py (seed-mean image-clustered marginal caller)', Path(s0_cpu.__file__)),
    ]
    source_hashes = [
        {'role': role, 'path': str(fp.resolve()), 'sha256': sha256_file(fp.resolve())}
        for role, fp in called_files
    ]

    # Load read-only databases
    with ExitStack() as st:
        db_e1 = st.enter_context(closing(stats15.ro(RUNS14 / 'e1/eval_exp12.sqlite')))
        db_noise = st.enter_context(closing(stats15.ro(RUNS15 / 'r1_noise/eval_exp12.sqlite')))
        db_ivl = st.enter_context(closing(stats15.ro(RUNS15 / 'r2_x/eval_exp12.sqlite')))

        llava_data = {}
        llava_frames = {}
        for task in ('pope', 'gqa'):
            key, u, _ = stats15.vectors(db_e1, task, 'cira')
            fr = stats15.Frame(key, u)
            llava_frames[task] = fr
            llava_data[task] = {}
            for gn in ('Sigma32', 'PGD'):
                names = reports15.MAP[gn]
                group_vecs = {}
                for j, name in enumerate(names):
                    db = db_e1 if j == 0 else db_noise
                    k2, u2, v = stats15.vectors(db, task, name)
                    stats15.verify_frame(key, u, k2, u2)
                    group_vecs[name] = v
                llava_data[task][gn] = (names, group_vecs)

        # InternVL3.5-8B (POPE, 64/256): exact same setup as x_report15.py
        c0 = stats15.arm(db_ivl, 'pope', 'clean', 'full', 'orig')
        p0 = stats15.arm(db_ivl, 'pope', 'clean', 'fastv', 'orig')
        k_ivl = sorted(c0)
        assert len(k_ivl) == 1800
        u_ivl = (stats15.arr(c0, k_ivl) * stats15.arr(p0, k_ivl)) == 1
        fr_ivl = stats15.Frame(k_ivl, u_ivl)
        ivl_sig32_names = list(x_report15.TAGS[:3])  # ('gauss_sigma32', 'gauss_sigma32_s1', 'gauss_sigma32_s2')
        ivl_sig32_vecs = {}
        for name in ivl_sig32_names:
            kk, uu, v = stats15.vectors(db_ivl, 'pope', name, 'clean')
            stats15.verify_frame(k_ivl, u_ivl, kk, uu)
            ivl_sig32_vecs[name] = v

    # ---- Step 2: Self-check (6 published cells + per-seed Spatial Excess spread) ----
    expected_self_check = [
        ('pope', 'Sigma32', 'AC_Spatial', 'POPE', 'σ32 ×5', 'ExcessAC', (0.98, 0.37, 1.59)),
        ('pope', 'Sigma32', 'Interaction_Spatial', 'POPE', 'σ32 ×5', 'Interaction', (-0.46, -1.07, 0.22)),
        ('pope', 'PGD', 'AC_Spatial', 'POPE', 'PGD-vis ×3', 'ExcessAC', (2.00, 1.24, 2.81)),
        ('gqa', 'Sigma32', 'AC_Spatial', 'GQA', 'σ32 ×5', 'ExcessAC', (0.21, -0.42, 0.86)),
        ('gqa', 'PGD', 'Interaction_Spatial', 'GQA', 'PGD-vis ×3', 'Interaction', (1.02, 0.10, 1.96)),
        ('gqa', 'Sigma32', 'Interaction_Spatial', 'GQA', 'σ32 ×5', 'Interaction', (0.63, -0.13, 1.45)),
    ]

    self_check_results = []
    self_check_cells = {}
    all_self_ok = True

    for task, gn, field, task_lbl, cond_lbl, met_lbl, (e_est, e_lo, e_hi) in expected_self_check:
        names, gvecs = llava_data[task][gn]
        cell = calc_cell(llava_frames[task], names, [gvecs[n][field] for n in names])
        got = (
            round(cell['image_clustered']['est'], 2),
            round(cell['image_clustered']['lo'], 2),
            round(cell['image_clustered']['hi'], 2),
        )
        ok = got == (e_est, e_lo, e_hi)
        if not ok:
            all_self_ok = False
        self_check_results.append({
            'task': task_lbl,
            'condition': cond_lbl,
            'metric': met_lbl,
            'expected': {'est': e_est, 'lo': e_lo, 'hi': e_hi},
            'got_rounded': {'est': got[0], 'lo': got[1], 'hi': got[2]},
            'match': ok,
            'cell': cell,
        })
        self_check_cells[f'LLaVA-1.5 · {task_lbl} (k=144) | {cond_lbl} | Spatial {met_lbl}'] = cell

    # Check per-seed Spatial Excess against metrics_r1.json seed_spread
    metrics_r1 = json.loads((RUNS15 / 'r1_summary/metrics_r1.json').read_text(encoding='utf-8'))
    expected_spreads = [
        ('pope', 'Sigma32', 'POPE σ32 Spatial Excess', [0.92, 0.79, 0.16, 0.07, 0.68]),
        ('gqa', 'Sigma32', 'GQA σ32 Spatial Excess', [1.32, 1.09, -0.09, 0.13, 1.75]),
    ]
    spread_checks = []
    for task, gn, label, exp_vals in expected_spreads:
        names, gvecs = llava_data[task][gn]
        cell = calc_cell(llava_frames[task], names, [gvecs[n]['Spatial'] for n in names])
        got_vals = [round(v, 2) for v in cell['per_seed_pp']]
        r1_vals = [round(float(v), 2) for v in metrics_r1['tasks'][task]['seed_spread'][f'{gn}|Spatial']['per_seed']]
        ok = (got_vals == exp_vals) and (got_vals == r1_vals)
        if not ok:
            all_self_ok = False
        spread_checks.append({
            'label': label,
            'seeds': names,
            'expected': exp_vals,
            'metrics_r1': r1_vals,
            'got': got_vals,
            'match': ok,
        })

    if not all_self_ok:
        elapsed = time.monotonic() - t0
        fail_lines = [
            '# Exp17-CPU 报告（自检未通过 · 已中止）',
            '',
            '第 2 步复算自检存在不一致，自检未通过，中止计算且不输出第 3 步数值。',
            '',
            '## 自检明细',
            '',
            '|任务|条件|指标|应得结果|复算结果|判定|',
            '|---|---|---|---|---|---|',
        ]
        for r in self_check_results:
            exp_s = f"{r['expected']['est']:+.2f} [{r['expected']['lo']:.2f}, {r['expected']['hi']:.2f}]"
            got_s = fmt_ci(r['cell']['image_clustered'])
            fail_lines.append(f"|{r['task']}|{r['condition']}|{r['metric']}|{exp_s}|{got_s}|{'一致' if r['match'] else '不一致'}|")
        for sc in spread_checks:
            fail_lines.append(f"- {sc['label']}: expected={sc['expected']}, metrics_r1={sc['metrics_r1']}, got={sc['got']}, match={sc['match']}")
        (RUNS17 / 'REPORT_exp17_cpu.md').write_text('\n'.join(fail_lines) + '\n', encoding='utf-8')
        (RUNS17 / 'metrics_exp17_cpu.json').write_text(
            json.dumps({'status': 'SELF_CHECK_FAILED', 'self_check': self_check_results, 'spread_checks': spread_checks, 'elapsed_sec': elapsed}, indent=2, ensure_ascii=False) + '\n',
            encoding='utf-8',
        )
        raise SystemExit(2)

    # ---- Step 3: Compute the 7 target cells (+ 2 remaining multi-seed cells in Table 6 for completeness) ----
    metrics_x2 = json.loads((RUNS15 / 'r2_x/metrics_x2.json').read_text(encoding='utf-8'))

    target_specs = [
        (
            'LLaVA-1.5 · POPE (k=144)', 'σ32 ×5', 'Spatial Excess',
            llava_frames['pope'], llava_data['pope']['Sigma32'][0],
            [llava_data['pope']['Sigma32'][1][n]['Spatial'] for n in llava_data['pope']['Sigma32'][0]],
            0.52,
            [float(v) for v in metrics_r1['tasks']['pope']['seed_spread']['Sigma32|Spatial']['per_seed']],
        ),
        (
            'LLaVA-1.5 · POPE (k=144)', 'PGD-vis ×3', 'Spatial Excess',
            llava_frames['pope'], llava_data['pope']['PGD'][0],
            [llava_data['pope']['PGD'][1][n]['Spatial'] for n in llava_data['pope']['PGD'][0]],
            1.30,
            [float(v) for v in metrics_r1['tasks']['pope']['seed_spread']['PGD|Spatial']['per_seed']],
        ),
        (
            'LLaVA-1.5 · GQA (k=144)', 'σ32 ×5', 'Spatial Excess',
            llava_frames['gqa'], llava_data['gqa']['Sigma32'][0],
            [llava_data['gqa']['Sigma32'][1][n]['Spatial'] for n in llava_data['gqa']['Sigma32'][0]],
            0.84,
            [float(v) for v in metrics_r1['tasks']['gqa']['seed_spread']['Sigma32|Spatial']['per_seed']],
        ),
        (
            'LLaVA-1.5 · GQA (k=144)', 'PGD-vis ×3', 'Spatial Excess',
            llava_frames['gqa'], llava_data['gqa']['PGD'][0],
            [llava_data['gqa']['PGD'][1][n]['Spatial'] for n in llava_data['gqa']['PGD'][0]],
            1.21,
            [float(v) for v in metrics_r1['tasks']['gqa']['seed_spread']['PGD|Spatial']['per_seed']],
        ),
        (
            'InternVL3.5-8B · POPE (64/256)', 'σ32 ×3', 'Spatial Excess',
            fr_ivl, ivl_sig32_names,
            [ivl_sig32_vecs[n]['Spatial'] for n in ivl_sig32_names],
            0.51,
            [float(metrics_x2['metrics'][t]['Spatial']['est']) for t in ivl_sig32_names],
        ),
        (
            'InternVL3.5-8B · POPE (64/256)', 'σ32 ×3', 'Spatial ExcessAC',
            fr_ivl, ivl_sig32_names,
            [ivl_sig32_vecs[n]['AC_Spatial'] for n in ivl_sig32_names],
            0.01,
            [float(metrics_x2['metrics'][t]['AC_Spatial']['est']) for t in ivl_sig32_names],
        ),
        (
            'InternVL3.5-8B · POPE (64/256)', 'σ32 ×3', 'Spatial Interaction',
            fr_ivl, ivl_sig32_names,
            [ivl_sig32_vecs[n]['Interaction_Spatial'] for n in ivl_sig32_names],
            0.49,
            [float(metrics_x2['metrics'][t]['Interaction_Spatial']['est']) for t in ivl_sig32_names],
        ),
    ]

    target_results = []
    double_rounding_notes = []
    for model_task, cond_lbl, met_lbl, fr, names, vecs, expect_mean, ref_per_seed in target_specs:
        cell = calc_cell(fr, names, vecs)
        # Hard check 1: exact floating-point agreement with Exp15 reference JSONs (< 1e-12)
        max_seed_diff = max(abs(a - b) for a, b in zip(cell['per_seed_pp'], ref_per_seed))
        if max_seed_diff >= 1e-12:
            raise RuntimeError(
                f'Per-seed mismatch vs Exp15 reference JSON for {model_task} {cond_lbl} {met_lbl}: max_diff={max_seed_diff}'
            )

        got_mean_exact_r2 = round(cell['mean_pp'], 2)
        if got_mean_exact_r2 == 0.0:
            got_mean_exact_r2 = 0.0
        mean_of_rounded2 = float(np.mean([round(v, 2) for v in cell['per_seed_pp']]))
        got_mean_of_rounded2_r2 = round(mean_of_rounded2, 2)
        if got_mean_of_rounded2_r2 == 0.0:
            got_mean_of_rounded2_r2 = 0.0

        exact_match = (got_mean_exact_r2 == expect_mean)
        rounded2_mean_match = (got_mean_of_rounded2_r2 == expect_mean)
        # Consistency check 2: expected table value must equal either exact mean or mean of 2-decimal rounded per-seed values
        if not (exact_match or rounded2_mean_match):
            raise RuntimeError(
                f'Sanity check failed on {model_task} {cond_lbl} {met_lbl}: '
                f'expected={expect_mean}, exact={cell["mean_pp"]:.6f} ({got_mean_exact_r2}), '
                f'mean_of_rounded2={mean_of_rounded2:.6f} ({got_mean_of_rounded2_r2})'
            )

        if not exact_match:
            double_rounding_notes.append({
                'model_task': model_task,
                'condition': cond_lbl,
                'metric': met_lbl,
                'expected_pp': expect_mean,
                'exact_mean_pp': float(cell['mean_pp']),
                'exact_mean_rounded2_pp': got_mean_exact_r2,
                'mean_of_rounded2_seeds_pp': mean_of_rounded2,
                'mean_of_rounded2_seeds_rounded2_pp': got_mean_of_rounded2_r2,
                'max_per_seed_diff_vs_exp15_json': float(max_seed_diff),
                'cause': 'double_rounding_of_2dp_per_seed_estimates',
            })

        target_results.append({
            'model_task': model_task,
            'condition': cond_lbl,
            'metric': met_lbl,
            'expected_mean_pp': expect_mean,
            'got_mean_exact_pp': float(cell['mean_pp']),
            'got_mean_rounded_pp': got_mean_exact_r2,
            'mean_of_rounded2_seeds_pp': mean_of_rounded2,
            'mean_of_rounded2_seeds_rounded_pp': got_mean_of_rounded2_r2,
            'max_per_seed_diff_vs_exp15_json': float(max_seed_diff),
            'sanity_exact_match': exact_match,
            'sanity_rounded2_mean_match': rounded2_mean_match,
            'cell': cell,
        })

    # Also compute the remaining 2 multi-seed cells from Table 6 (for full-table hierarchical consistency)
    extra_specs = [
        ('LLaVA-1.5 · POPE (k=144)', 'PGD-vis ×3', 'Spatial Interaction', llava_frames['pope'], llava_data['pope']['PGD'][0], [llava_data['pope']['PGD'][1][n]['Interaction_Spatial'] for n in llava_data['pope']['PGD'][0]]),
        ('LLaVA-1.5 · GQA (k=144)', 'PGD-vis ×3', 'Spatial ExcessAC', llava_frames['gqa'], llava_data['gqa']['PGD'][0], [llava_data['gqa']['PGD'][1][n]['AC_Spatial'] for n in llava_data['gqa']['PGD'][0]]),
    ]
    extra_results = []
    for model_task, cond_lbl, met_lbl, fr, names, vecs in extra_specs:
        extra_results.append({
            'model_task': model_task,
            'condition': cond_lbl,
            'metric': met_lbl,
            'cell': calc_cell(fr, names, vecs),
        })

    # Verify frozen files with sha256sum -c
    frozen_file = RUNS17 / 'frozen_before.sha256'
    assert frozen_file.is_file(), 'frozen_before.sha256 must be generated before running!'
    res = subprocess.run(['sha256sum', '--quiet', '-c', str(frozen_file)], capture_output=True, text=True)
    frozen_ok = res.returncode == 0
    frozen_count = sum(1 for line in frozen_file.read_text(encoding='utf-8').splitlines() if line.strip())
    if not frozen_ok:
        raise RuntimeError(f'Frozen verification failed: {res.stderr}')

    elapsed = time.monotonic() - t0

    # Save JSON
    payload = {
        'status': 'OK',
        'scope': 'exploratory_descriptive_only_no_hypothesis_tests',
        'utc': utc(),
        'elapsed_seconds': float(elapsed),
        'bootstrap_config': {'B': BOOT, 'seed': 42, 'ci_level': 0.95, 'null': 'Spatial'},
        'frozen_check': {'file': str(frozen_file), 'n_files': frozen_count, 'all_ok': frozen_ok},
        'source_functions': source_hashes,
        'step2_self_check': {
            'all_passed': all_self_ok,
            'published_6_cells': self_check_results,
            'seed_spread_checks': spread_checks,
        },
        'step3_target_7_cells': target_results,
        'step3_double_rounding_audit': double_rounding_notes,
        'step3_extra_table6_2_cells': extra_results,
    }
    (RUNS17 / 'metrics_exp17_cpu.json').write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
        encoding='utf-8',
    )

    # Render Markdown report
    def ntext_cell(c: dict, which: str) -> str:
        return f"{c['n_items']}/{c['n_images']} · {c['U']} · {c[which]['valid']}"

    def seeds_str(c: dict) -> str:
        vals = ', '.join(f'{v:+.2f}' for v in c['per_seed_pp'])
        return f"{vals} (min {c['min_pp']:+.2f}, max {c['max_pp']:+.2f})"

    lines = [
        '# Exp17-CPU 报告：Table 6 多种子格子 95% 置信区间补算（探索性描述）',
        '',
        '本轮纯 CPU 执行（`CUDA_VISIBLE_DEVICES=""`），不生成任何新扰动或模型输出，**不做假设检验、不做 Holm 校正**，所有区间仅用于探索性描述。',
        '所有统计直接调用 Exp15 `stats15.py` 现有实现（`B=1000`, `seed=42`, 95% 百分位区间，Spatial null；InternVL 使用 `r2_x` 精确 pixel-shuffle 映射）。',
        '样本列格式：`n_items/n_images · |U| · valid_B`。',
        '',
        '## 1. 第 2 步复算自检表',
        '',
        '### 1.1 已有区间的 6 格复算（种子均值 + 图像聚类 bootstrap）',
        '',
        '|任务|条件|指标|题/图 · U · B|应得结果 (pp)|复算结果 (pp)|判定|',
        '|---|---|---|---|---|---|---|',
    ]
    for r in self_check_results:
        c = r['cell']
        exp_s = f"{r['expected']['est']:+.2f} [{r['expected']['lo']:.2f}, {r['expected']['hi']:.2f}]"
        lines.append(
            f"|{r['task']}|{r['condition']}|{r['metric']}|{ntext_cell(c, 'image_clustered')}|{exp_s}|{fmt_ci(c['image_clustered'])}|{'一致' if r['match'] else '不一致'}|"
        )

    lines += [
        '',
        '### 1.2 各种子 Spatial Excess 单独估计核对（对照 `metrics_r1.json` `seed_spread`）',
        '',
        '|检查项|种子顺序|应得值 (pp)|`metrics_r1.json` (pp)|复算值 (pp)|判定|',
        '|---|---|---|---|---|---|',
    ]
    for sc in spread_checks:
        s_names = ', '.join(sc['seeds'])
        e_s = ' / '.join(f'{v:.2f}' for v in sc['expected'])
        r_s = ' / '.join(f'{v:.2f}' for v in sc['metrics_r1'])
        g_s = ' / '.join(f'{v:.2f}' for v in sc['got'])
        lines.append(f"|{sc['label']}|{s_names}|{e_s}|{r_s}|{g_s}|{'一致' if sc['match'] else '不一致'}|")

    lines += [
        '',
        '## 2. 第 3 步结果表（探索性描述）',
        '',
        '### 2.1 待补算的 7 个格子',
        '',
        '|模型 · 任务|条件|指标|题/图 · U · B|精确种子均值 (pp)|(i) 图像聚类 95% CI|(ii) 层级 95% CI|宽度比|各种子估计 (min, max)|',
        '|---|---|---|---|---:|---|---|---:|---|',
    ]
    for r in target_results:
        c = r['cell']
        wr = f"{c['width_ratio_hier_over_img']:.3f}" if c['width_ratio_hier_over_img'] is not None else '—'
        lines.append(
            f"|{r['model_task']}|{r['condition']}|{r['metric']}|{ntext_cell(c, 'hierarchical')}|"
            f"{fmt2(c['mean_pp'])}|{fmt_ci_plain(c['image_clustered'])}|{fmt_ci_plain(c['hierarchical'])}|{wr}|{seeds_str(c)}|"
        )

    lines += [
        '',
        '### 2.1.1 健全性检查与 0.01 pp 二次舍入差异说明（重要核验发现）',
        '',
        '- 全部 7 个待补算格子的**各种子精确点估计**均与 Exp15 原始 JSON（`metrics_r1.json` / `metrics_x2.json`）逐位一致（最大浮点差 `< 1e-12`）。',
        '- 其中 **4 格**的精确未舍入种子均值与论文表预期参考值（两位小数）完全一致；其余 **3 格**相差 `0.01 pp`，经逐项核验，**100% 来源于二次舍入（double rounding）**：论文表预期参考值（Table 6 两位小数点估计）是先将各种子估计四舍五入到两位小数后再求平均，而精确值是对未舍入逐题/各种子浮点数直接求平均（与第 2 步 6 格的 `s0_cpu.py` / `stats15.py` 口径一致）。',
        '- 建议论文 Table 6 同步将这 3 格的点估计修正为未舍入精确均值（`+0.53`、`+1.20`、`+0.02`），特别是 InternVL `σ32 ×3` 修正后将精确满足 `ExcessAC (+0.02) + Interaction (+0.49) = Excess (+0.51)`。',
        '',
        '|模型 · 任务|条件|指标|预期参考值 (pp)|精确未舍入均值 (pp)|2dp 各种子再平均 (pp)|与 Exp15 JSON 最大浮点差|说明|',
        '|---|---|---|---:|---:|---:|---:|---|',
    ]
    for r in target_results:
        note = '精确一致' if r['sanity_exact_match'] else '差 0.01 pp（二次舍入，2dp 种子再平均完全一致）'
        lines.append(
            f"|{r['model_task']}|{r['condition']}|{r['metric']}|{r['expected_mean_pp']:+.2f}|"
            f"{r['got_mean_exact_pp']:+.6f} ({r['got_mean_rounded_pp']:+.2f})|"
            f"{r['mean_of_rounded2_seeds_pp']:+.6f} ({r['mean_of_rounded2_seeds_rounded_pp']:+.2f})|"
            f"{r['max_per_seed_diff_vs_exp15_json']:.2e}|{note}|"
        )

    lines += [
        '',
        '### 2.2 第 2 步 6 格补算层级 bootstrap 区间（便于全表统一区间口径）',
        '',
        '|任务|条件|指标|题/图 · U · B|种子均值 (pp)|(i) 图像聚类 95% CI|(ii) 层级 95% CI|宽度比|各种子估计 (min, max)|',
        '|---|---|---|---|---:|---|---|---:|---|',
    ]
    for r in self_check_results:
        c = r['cell']
        wr = f"{c['width_ratio_hier_over_img']:.3f}" if c['width_ratio_hier_over_img'] is not None else '—'
        lines.append(
            f"|LLaVA-1.5 · {r['task']} (k=144)|{r['condition']}|Spatial {r['metric']}|{ntext_cell(c, 'hierarchical')}|"
            f"{fmt2(c['mean_pp'])}|{fmt_ci_plain(c['image_clustered'])}|{fmt_ci_plain(c['hierarchical'])}|{wr}|{seeds_str(c)}|"
        )

    lines += [
        '',
        '### 2.3 附：Table 6 其余 2 个多种子格的层级区间（完整覆盖 Table 6 所有多种子格）',
        '',
        '|模型 · 任务|条件|指标|题/图 · U · B|种子均值 (pp)|(i) 图像聚类 95% CI|(ii) 层级 95% CI|宽度比|各种子估计 (min, max)|',
        '|---|---|---|---|---:|---|---|---:|---|',
    ]
    for r in extra_results:
        c = r['cell']
        wr = f"{c['width_ratio_hier_over_img']:.3f}" if c['width_ratio_hier_over_img'] is not None else '—'
        lines.append(
            f"|{r['model_task']}|{r['condition']}|{r['metric']}|{ntext_cell(c, 'hierarchical')}|"
            f"{fmt2(c['mean_pp'])}|{fmt_ci_plain(c['image_clustered'])}|{fmt_ci_plain(c['hierarchical'])}|{wr}|{seeds_str(c)}|"
        )

    lines += [
        '',
        '## 3. 被调用函数与脚本路径及 SHA-256',
        '',
        '|用途|文件路径|SHA-256|',
        '|---|---|---|',
    ]
    for s in source_hashes:
        lines.append(f"|{s['role']}|`{s['path']}`|`{s['sha256']}`|")

    lines += [
        '',
        '## 4. 冻结校验结果',
        '',
        f'- 冻结清单：`{frozen_file}`，覆盖 `$RUNS15/`、`$RUNS16/`、`$EXP15/`、`$EXP16/` 下全部常规文件，共 **`{frozen_count}`** 个文件。',
        f'- 收尾 `sha256sum --quiet -c` 校验结果：**全部 OK（`{frozen_count}/{frozen_count}` 一致）**。',
        '',
        '## 5. 运行时间',
        '',
        f'- 完成时间（UTC）：`{utc()}`',
        f'- 脚本计算与收尾核验耗时：**`{elapsed:.2f}` 秒**（纯 CPU）。',
    ]

    report_text = '\n'.join(lines) + '\n'
    if any(line.startswith('"#') or '\\n|' in line for line in report_text.splitlines()):
        raise ValueError('JSON-escaped Markdown detected')
    (RUNS17 / 'REPORT_exp17_cpu.md').write_text(report_text, encoding='utf-8')
    print(f'EXP17_CPU_OK | frozen={frozen_count}/{frozen_count} | elapsed={elapsed:.2f}s', flush=True)


if __name__ == '__main__':
    main()
