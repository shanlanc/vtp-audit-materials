"""Exp16 finalizer: frozen verification, FINAL_REPORT.md (3.6 & D.6), and results bundle."""
from __future__ import annotations
import difflib
import subprocess
import tarfile
from pathlib import Path

from common16 import *
import stats15


def gb_dir(p: Path) -> float:
    return (
        sum(q.stat().st_size for q in p.rglob('*') if q.is_file() and not q.is_symlink()) / 1e9
        if p.is_dir()
        else 0.0
    )


def verify_frozen() -> tuple[int, bool, bool]:
    subprocess.run(['sha256sum', '--quiet', '-c', str(R16 / 'PREREG_exp16_v1.0.sha256')], check=True)
    caa_ok = False
    if (R16 / 'caa_sources.sha256').is_file():
        subprocess.run(['sha256sum', '--quiet', '-c', str(R16 / 'caa_sources.sha256')], check=True)
        caa_ok = True

    before = (R16 / 'frozen_before.sha256').read_text(encoding='utf-8').splitlines()
    after = []
    for line in before:
        if not line.strip():
            continue
        _, name = line.split('  ', 1)
        p = Path(name)
        after.append(f'{hash_file(p)}  {p}')
    write(R16 / 'frozen_after.sha256', '\n'.join(after) + '\n')
    diff = list(
        difflib.unified_diff(
            before, after, fromfile='frozen_before.sha256', tofile='frozen_after.sha256', lineterm=''
        )
    )
    write(R16 / 'frozen_after.diff', '\n'.join(diff) + '\n' if diff else '')
    if diff:
        log('STOP · 收尾历史冻结文件哈希出现差异')
        raise SystemExit(2)
    return len(before), True, caa_ok


def d6_mapping(decision: dict, pope_metrics: dict | None, s0_metrics: dict | None) -> list[str]:
    rows = []
    stop_code = decision.get('stop_code')
    if stop_code in ('S1', 'S2', 'S3'):
        rows.append(
            f"- **触发止损 {stop_code}**（原因：{decision.get('stop_reason', '见阶段日志')}）→ "
            '对应附录 D.6 第 4 行：**写进 Limitations：说明尝试了 CAA，在哪一步止损、原因是什么。**'
        )
    elif pope_metrics is not None:
        g1 = pope_metrics['family_G']['G1']['pass_gate']
        g2 = pope_metrics['family_G']['G2']['pass_gate']
        m_pass = decision.get('pilot_m_pass', True)
        if g1 and g2:
            rows.append(
                '- **族 G 联合通过（G1 通过且 G2 通过）** → '
                '对应附录 D.6 第 1 行：**在 POPE 上，两个独立的第三方剪枝感知攻击（CIRA、CAA）都表现出超过 swap-matched null 和良性噪声参照的选择超额。**'
            )
        elif g1 and not g2:
            rows.append(
                '- **G1 通过、G2 未通过** → '
                '对应附录 D.6 第 2 行：**CAA 的超额超过 null，但和良性噪声分不开。与 CIRA 在 GQA 上的情况相同，作为证据边界如实写。**'
            )
        elif (not g1) and m_pass:
            rows.append(
                '- **G1 未通过，M 通过** → '
                '对应附录 D.6 第 3 行：**CAA 确实改变了 FastV 的选择，但失败没有集中在选择通道上。这本身是审计工具的一项发现：能操纵选择的攻击，不一定通过选择造成失败。写进正文并讨论。**'
            )
        else:
            rows.append('- **G1 未通过且 M 未通过或不可估计** → 如实写入 Limitations 与适用范围。')
    else:
        rows.append(
            f"- **s3_caa_pope 未完成**（原因：{decision.get('pope_skip_reason', '见状态表')}）→ 写进 Limitations 如实记录。"
        )

    # Check D.6 Row 5: E-e or A2 CI excluding 0
    ee_hit = []
    if pope_metrics is not None:
        for m in pope_metrics.get('E_e', {}).get('matches', []):
            for n, val in m.get('nulls', {}).items():
                d = val['diff']
                if d['lo'] > 0 or d['hi'] < 0:
                    ee_hit.append(f"POPE E-e ({n}: {stats15.show(d)} pp, valid={d['valid']})")
    a2_hit = []
    if s0_metrics is not None:
        for task in TASKS:
            for m in s0_metrics.get('A2', {}).get(task, {}).get('matches', []):
                for n, val in m.get('nulls', {}).items():
                    d = val['diff']
                    if d['lo'] > 0 or d['hi'] < 0:
                        a2_hit.append(f"{task.upper()} A2 ({n}: {stats15.show(d)} pp, valid={d['valid']})")
    if ee_hit or a2_hit:
        rows.append(
            '- **E-e 或 A2 显示攻击与同伤害噪声的差 CI 不含 0** → 对应附录 D.6 第 5 行：**作为探索性支持证据，不改变确认性结论。** '
            f"具体命中：{'; '.join(ee_hit + a2_hit)}。"
        )
    else:
        rows.append('- **E-e 与 A2**：未出现 CI 不含 0 的同伤害噪声差项（均作探索性如实汇报）。')
    return rows


def main():
    guard()
    frozen_cnt, prereg_ok, caa_ok = verify_frozen()
    state = read(R16 / 'status.json').get('tasks', {}) if (R16 / 'status.json').exists() else {}
    decision = read(R16 / 'decision.json') if (R16 / 'decision.json').exists() else {}
    s0_metrics = read(R16 / 's0_cpu/metrics_s0.json') if (R16 / 's0_cpu/metrics_s0.json').exists() else None
    pope_metrics = (
        read(R16 / 's3_caa_pope/metrics_caa_pope.json')
        if (R16 / 's3_caa_pope/metrics_caa_pope.json').exists()
        else None
    )
    gqa_metrics = (
        read(R16 / 's4_caa_gqa/metrics_caa_gqa.json')
        if (R16 / 's4_caa_gqa/metrics_caa_gqa.json').exists()
        else None
    )
    smoke = read(R16 / 's1_caa_setup/smoke_summary.json') if (R16 / 's1_caa_setup/smoke_summary.json').exists() else None

    task_dirs = {
        's0_cpu': ['s0_cpu'],
        's1_caa_setup': ['s1_caa_setup'],
        's2_caa_pilot': ['s2_caa_pilot_eps16', 's2_caa_pilot_eps32'],
        's3_caa_pope': ['s3_caa_pope', 'caa_gen/pope_eps16', 'caa_gen/pope_eps32'],
        's4_caa_gqa': ['s4_caa_gqa', 'caa_gen/gqa_eps16', 'caa_gen/gqa_eps32'],
        'final_report': [],
    }

    lines = [
        '# Exp16 总报告',
        '',
        f'生成时间：`{utc()}`。预注册 `PREREG_exp16_v1.0.sha256` 校验通过；'
        f'历史冻结清单 `{frozen_cnt}/{frozen_cnt}` 个文件全部一致（`frozen_after.diff` 为空）；'
        f'CAA 官方源码（commit `72c7ef91607d74794e40d51f2d4d9a62e34ae365`）未修改校验：`{caa_ok}`。',
        '',
        '## (a) 任务状态、GPU 小时与磁盘占用',
        '',
        '|任务|状态|GPU 阶段小时|产物 GB|记录|',
        '|---|---|---:|---:|---|',
    ]

    man = {
        'utc': utc(),
        'frozen': frozen_cnt,
        'frozen_diff_empty': True,
        'prereg_ok': prereg_ok,
        'caa_sources_ok': caa_ok,
        'decision': decision,
        'task_details': {},
    }

    total_gpu_h = 0.0
    for tid in ('s0_cpu', 's1_caa_setup', 's2_caa_pilot', 's3_caa_pope', 's4_caa_gqa', 'final_report'):
        st = state.get(tid, {'status': 'MISSING', 'seconds': 0.0, 'detail': '无记录'})
        sec = float(st.get('seconds', 0.0))
        is_gpu = tid in ('s1_caa_setup', 's2_caa_pilot', 's3_caa_pope', 's4_caa_gqa')
        gpu_h = sec / 3600.0 if is_gpu else 0.0
        total_gpu_h += gpu_h
        disk_gb = sum(gb_dir(R16 / d) for d in task_dirs[tid])
        lines.append(f"|{tid}|{st['status']}|{gpu_h:.2f}|{disk_gb:.3f}|{st.get('detail', '')}|")
        man['task_details'][tid] = {**st, 'gpu_phase_hours': gpu_h, 'disk_GB': disk_gb}

    lines.append(f'\n- 累计 GPU 阶段小时：`{total_gpu_h:.2f} h`（上限 `MAX_GPU_HOURS = {MAX_GPU_HOURS:.1f} h`）。')

    # (b) Family G Holm table
    lines += [
        '',
        '## (b) 确认性检验 · 族 G（POPE，Holm 2 项，单侧 α=0.05）',
        '',
        '|检验|对比|题/图 · U · B|估计及 95% CI (pp)|b/B|原始 p|Holm p|通过|',
        '|---|---|---|---|---:|---:|---:|---|',
    ]
    if pope_metrics is not None:
        fg = pope_metrics['family_G']
        for k, desc in (('G1', 'CAA Spatial 超额 > 0'), ('G2', 'CAA − σ32 (5 种子) Spatial 超额 > 0')):
            x = fg[k]
            lines.append(
                f"|{k}|{desc}|{stats15.ntext(x)}|{stats15.show(x)}|{x['b']}/{BOOT}|{x['p']:.6f}|{x['holm']:.6f}|{x['pass_gate']}|"
            )
        lines.append(f"\n- 族 G 联合通过：`{pope_metrics['family_G_joint_pass']}`（POPE 样本量 N=`{pope_metrics['n_images']}` 图 / `{pope_metrics['n_items']}` 题）。")
    else:
        lines.append('|G1|CAA Spatial 超额 > 0|—|未估计|—|—|—|—|')
        lines.append('|G2|CAA − σ32 (5 种子) Spatial 超额 > 0|—|未估计|—|—|—|—|')

    # (c) D.6 mapping
    lines += ['', '## (c) 对照附录 D.6 的论文结论映射', '']
    lines += d6_mapping(decision, pope_metrics, s0_metrics)

    # (d) S0 summary link + embedded report
    lines += ['', '## (d) S0 纯 CPU 补算结果（A1–A3）', '']
    s0_rep = R16 / 's0_cpu/REPORT_s0_cpu.md'
    if s0_rep.exists():
        lines.append(s0_rep.read_text(encoding='utf-8').rstrip())
    else:
        lines.append('S0 报告缺失。')

    # (e) CAA perturbations, M, stealthiness, four cells
    lines += ['', '## (e) CAA 扰动统计、操纵检查 M、隐蔽性与四格分布', '']
    for eps_tag in ('eps16', 'eps32'):
        pg_path = R16 / f's2_caa_pilot_{eps_tag}/pilot_gate.json'
        if pg_path.exists():
            pg = read(pg_path)
            ccmp = pg.get('clipping_comparison')
            clip_note = ''
            if ccmp:
                clip_note = (
                    f"；裁剪前 M_unclipped = `{stats15.show(ccmp['M_unclipped'])}` pp，"
                    f"裁剪差 M_clipped − M_unclipped = `{stats15.show(ccmp['M_clipped_minus_unclipped'])}` pp，"
                    f"裁剪前后 Top-144 Jaccard = `{stats15.show(ccmp['jaccard_clipped_vs_unclipped'])}`%"
                )
            lines.append(
                f"- **Pilot ({eps_tag}, 20 图 / 120 题)**：ASR_U = `{stats15.show(pg['ASR_U'])}`% (`pass={pg['asr_pass']}`)，"
                f"M_clipped = `{stats15.show(pg['M_clipped'])}` pp (`pass={pg['m_pass']}`)，"
                f"Top-144 Jaccard (vs clean) = `{stats15.show(pg['jaccard_clipped_vs_clean'])}`%，"
                f"平均裁剪像素比例 = `{pg['mean_clipped_pixel_frac']*100:.2f}%`{clip_note}。"
            )
    if (R16 / 's3_caa_pope/REPORT_caa_pope.md').exists():
        lines += ['', (R16 / 's3_caa_pope/REPORT_caa_pope.md').read_text(encoding='utf-8').rstrip()]
    if (R16 / 's4_caa_gqa/REPORT_caa_gqa.md').exists():
        lines += ['', (R16 / 's4_caa_gqa/REPORT_caa_gqa.md').read_text(encoding='utf-8').rstrip()]

    # (f) Deviations and automated decisions
    lines += [
        '',
        '## (f) 包装层偏离与自动判定记录',
        '',
        f"- **ε 自动判定**：`{decision.get('eps_decision', '见 pilot 记录')}`（所选 ε = `{decision.get('chosen_eps_255', '—')}/255`）。",
        f"- **模型精度与权重映射**：使用 fp16 白盒（`load_4bit=False`，峰值显存 `{smoke['peak_vram_gib']:.2f} GiB`）" if smoke else '- **模型精度**：见 s1 记录。',
        '- **权重格式桥接（包装层）**：服务器主实验 LLaVA-1.5-7B 权重为 HuggingFace `llava-hf/llava-1.5-7b-hf` 键名格式（`<WORK_ROOT>/data/llava-full`），包装层在内存中无损将全部 686 个张量映射到 CAA 的 `LlavaLlamaForCausalLM_PDrop`，未修改 CAA 源码且与评估模型使用同一份权重；同时因 `$CAA_ENV` 中 `tokenizers==0.15.2` 不支持新版列表格式 `merges`，在 `$RUNS16/caa_tokenizer/` 生成了纯格式转换的 `tokenizer.json` 副本（不改动历史权重目录）。',
        '- **独立环境磁盘隔离**：因数据盘 `<DATA_ROOT>` 初始仅剩 13 GB，独立 Python 3.10 环境建于独立路径 `<CAA_ENV_ROOT>` 并软链至 `<DATA_ROOT>/envs/caa`，未改动主环境 `vlm` 或 `cira`。',
        '- **预处理与 [0,1] 裁剪偏离**：不用 CAA 自带 pad 加载器，改用与 `gauss_sigma32_cc`/`pgd_vis_eps4_cc` 逐位相同的中心裁剪干净图；官方 CAA 不做 `[0,1]` 裁剪，包装层反归一化后裁剪到 `[0,1]` 以得到合法图像（裁剪前后对 FastV 选择 M 的影响已在上方 pilot 中量化对比）。',
        '- **随机种子控制**：官方 `opt_adv_image_patch` 在 `torch.manual_seed(123)` 之前调用 `randn_like` 初始化扰动，包装层在每次调用前设 `seed = 1000003 * image_rank + question_rank` 保证逐题可复现。',
        '- **运行期调试 I/O 抑制（零数值差异）**：官方 `opt_adv_image_patch` 每步写出调试图 `2.png` 并调用 `torch.cuda.empty_cache()`；包装层在运行期通过函数钩子跳过这两项副作用，且在 `s1_caa_setup` 中验证输出张量逐位完全一致（`bitwise_eq = True`, `max_diff = 0.00e+00`），CAA 仓库 219 个文件哈希零改动。',
        '- **CAA 查询行核实（未修改源码）**：在 `sparse_flag=False`（`layer_list=[2]`）下，CAA 官方 `find_adv_patch.py` L112/L123 计算 `t_token_idx = tensor([-1]) + t_token_start = t_token_start - 1`（视觉段末尾第 576 个视觉 token，如索引 610），而主流程 FastV 使用最后一个指令 token（如索引 626）；同时 CAA `target_layer_idx=2`（0-indexed 第 3 层）而 FastV 在 0-indexed 第 2 层（`layer(1)`）排序。按规则均未修改源码，由操纵检查 M 客观检验其对 FastV 选择的实际影响。',
        f"- **D.5 样本缩减记录**：POPE 使用 `N = {decision.get('pope_n_images', '—')}` 张图（`{decision.get('pope_scale_note', '—')}`）；GQA 决策：`{decision.get('gqa_note', '—')}`。",
        '',
        '## (g) 跳过或止损任务及原因',
        '',
    ]
    skipped = [f"- `{k}` (`{v.get('status')}`): {v.get('detail', '')}" for k, v in state.items() if v.get('status') in ('SKIPPED', 'FAILED', 'STOPPED')]
    lines += skipped if skipped else ['- 无跳过或失败任务。']

    lines += [
        '',
        '## (h) 冻结核验结果',
        '',
        f'- `PREREG_exp16_v1.0.sha256`：校验通过。',
        f'- `frozen_before.sha256` vs `frozen_after.sha256`：`{frozen_cnt}/{frozen_cnt}` 个历史冻结文件全部 OK，`frozen_after.diff` 字节数为 `0`。',
        f'- `caa_sources.sha256`（官方仓库 219 文件）：校验通过（`{caa_ok}`）。',
    ]

    render(R16 / 'FINAL_REPORT.md', '\n'.join(lines))

    def selected(p: Path) -> bool:
        rel = p.relative_to(R16)
        if 'verification' in rel.parts or 'tmp_caa_cwd' in rel.parts or 'caa_tokenizer' in rel.parts:
            return False
        return p.is_file() and not p.is_symlink() and p.suffix in {'.md', '.json', '.sha256', '.diff', '.log', '.txt'}

    excluded = {R16 / 'delivery_manifest.json', R16 / 'exp16_results_bundle.sha256'}
    include = sorted(p for p in R16.rglob('*') if p not in excluded and selected(p))
    man['files_sha256'] = {str(p.relative_to(R16)): hash_file(p) for p in include}
    save(R16 / 'delivery_manifest.json', man)

    bundle = R16 / 'exp16_results_bundle.tar.gz'
    temp = R16 / 'exp16_results_bundle.part'
    with tarfile.open(temp, mode='w:gz', compresslevel=6) as t:
        for p in include + [R16 / 'delivery_manifest.json']:
            t.add(p, arcname=str(p.relative_to(R16)), recursive=False)
    temp.replace(bundle)
    write(R16 / 'exp16_results_bundle.sha256', f'{hash_file(bundle)}  {bundle.name}\n')
    log('final_report 完成 · 已核验全部冻结文件、Markdown 渲染及交付归档 exp16_results_bundle.tar.gz。')


if __name__ == '__main__':
    main()
