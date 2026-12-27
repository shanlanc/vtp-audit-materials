"""Exp16 CAA statistical audit (runs in $VLM_ENV).

Strictly calls Exp15 stats15.py functions (Frame, vectors, verify_frame, holm, arm, arr)
without redefining metrics. Supports both POPE (confirmatory Family G + E-a..E-g)
and optional GQA (exploratory E-h), including D.5 subset alignment when N < 300.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from contextlib import ExitStack, closing
from pathlib import Path
import re
import sys

import numpy as np

from common16 import *
import stats15

if str(E15) not in sys.path:
    sys.path.insert(0, str(E15))


def subset_vectors(db, task, cond, want_keys, *, aa_only=False):
    keys, u, out = stats15.vectors(db, task, cond, aa_only=aa_only)
    if list(keys) == list(want_keys):
        return keys, u, out
    idx_map = {k: i for i, k in enumerate(keys)}
    sel = np.asarray([idx_map[k] for k in want_keys], dtype=np.int64)
    u_sub = u[sel]
    out_sub = {name: arr[sel] for name, arr in out.items()}
    return list(want_keys), u_sub, out_sub


def delta_es_bootstrap(db, task, cond, keys, u, fr: stats15.Frame):
    """Compute conditioned contrast ΔE_S = E_S(CSF_Π) - E_S(INH_Π) for real and 5-draw mean of each null."""
    full_a = stats15.arr(stats15.arm(db, task, cond, 'full', 'orig'), keys)
    ca = stats15.arr(stats15.arm(db, task, cond, 'fastv', 'CA'), keys)

    def eval_one(pa, ac):
        # Indicators inside U
        csf = u & (full_a == 1) & (pa == 0)
        inh = u & (full_a == 0) & (pa == 0)

        def _calc(mask, vals):
            c = np.bincount(fr.inv[mask], minlength=len(fr.imgs))
            m = np.bincount(fr.inv[mask], weights=vals[mask], minlength=len(fr.imgs))
            den = c[fr.b].sum(1)
            num = m[fr.b].sum(1)
            point = float(m.sum() / c.sum()) if c.sum() > 0 else np.nan
            bs = np.divide(num, den, out=np.full(BOOT, np.nan, dtype=float), where=den > 0)
            return point, bs, int(c.sum())

        ca_csf_p, ca_csf_b, n_csf = _calc(csf, ca)
        ca_inh_p, ca_inh_b, n_inh = _calc(inh, ca)
        ac_csf_p, ac_csf_b, _ = _calc(csf, ac)
        ac_inh_p, ac_inh_b, _ = _calc(inh, ac)

        pt = 0.5 * ((ca_csf_p - ca_inh_p) - (ac_csf_p - ac_inh_p))
        bs = 0.5 * ((ca_csf_b - ca_inh_b) - (ac_csf_b - ac_inh_b))
        return pt, bs, n_csf, n_inh

    out = {}
    aa_real = stats15.arr(stats15.arm(db, task, cond, 'fastv', 'AA'), keys)
    ac_real = stats15.arr(stats15.arm(db, task, cond, 'fastv', 'AC'), keys)
    pt, bs, n_csf, n_inh = eval_one(aa_real, ac_real)
    st_real = fr.pack(pt, bs) if np.isfinite(bs).any() else None
    out['Real'] = {'stat': st_real, 'n_csf': n_csf, 'n_inh': n_inh}

    for n in NULLS:
        pts = []
        bss = []
        draw_stats = []
        for r in range(5):
            pa = stats15.arr(stats15.arm(db, task, cond, 'fastv', f'Null-{n}:{r}:AA'), keys)
            ac = stats15.arr(stats15.arm(db, task, cond, 'fastv', f'Null-{n}:{r}:AC'), keys)
            p_r, b_r, c_r, i_r = eval_one(pa, ac)
            pts.append(p_r)
            bss.append(b_r)
            draw_stats.append({'draw': r, 'est_pp': float(p_r * 100) if np.isfinite(p_r) else None, 'n_csf': c_r, 'n_inh': i_r})
        mean_pt = float(np.nanmean(pts))
        mean_bs = np.nanmean(np.stack(bss, axis=0), axis=0)
        st_null = fr.pack(mean_pt, mean_bs) if np.isfinite(mean_bs).any() else None
        out[f'Null-{n}_5draw_mean'] = {'stat': st_null, 'draws': draw_stats}
    return out


def compute_ef_bbox(db_caa, keys_caa, u_caa):
    """E-f: POPE target-box token retention (real - spatial null) and paired CAA - sigma32."""
    boxes = read(R14 / 'bbox/boxes.json')
    inds = defaultdict(list)
    for a in boxes['boxes']:
        inds[a['image_id'], a['category_id']].append(a['bbox'])
    from nullx15 import make
    sampler = make(24)
    xx, yy = np.meshgrid(np.arange(24) * 14 + 7, np.arange(24) * 14 + 7)

    caa_key_set = set(keys_caa)
    eligible = {k for k, flag in zip(keys_caa, u_caa) if flag}

    ranks = defaultdict(dict)
    for k, cond_tag, s in db_caa.execute("select item_key, condition, rank from ranklog where dataset='pope'"):
        if k in caa_key_set:
            ranks[cond_tag][k] = np.asarray(json.loads(s), dtype=np.int64)

    with closing(stats15.ro(R14 / 'bbox/target_boxes.sqlite')) as old:
        anchor_cira = {
            k: json.loads(x)
            for k, x in old.execute("select item_key, payload from units where stage='bbox' and condition='cira'")
        }
        anchor_sig32 = {
            k: json.loads(x)
            for k, x in old.execute("select item_key, payload from units where stage='bbox' and condition='gauss_sigma32_cc'")
        }

    kk, r_caa, r_sig32, u_box = [], [], [], []
    for it in cohort()['pope']:
        img = it['image']
        coco = int(Path(img).stem.rsplit('_', 1)[1])
        info = boxes['images'][str(coco)]
        w, h = info['width'], info['height']
        nw, nh = (336, int(h * 336 / w)) if w <= h else (int(w * 336 / h), 336)
        offx, offy = (nw - 336) // 2, (nh - 336) // 2
        for q in it['questions']:
            qid = str(q['question_id'])
            key = f'{img}|{qid}'
            if key not in caa_key_set or key not in anchor_cira or key not in anchor_sig32:
                continue
            cat = re.fullmatch(r'is there (?:a|an|any) (.+?) in the image\?', q['text'].lower())[1]
            mask = np.zeros((24, 24), bool)
            for x, y, ww, hh in inds[coco, boxes['cat'][cat]]:
                mask |= (xx >= x * nw / w - offx) & (xx < (x + ww) * nw / w - offx) & (yy >= y * nh / h - offy) & (yy < (y + hh) * nh / h - offy)
            s = mask.ravel()
            assert s.sum() == anchor_cira[key]['visible']
            actual = ranks['caa'][key][:BUDGET]
            choices, _ = sampler['spatial_nulls'](ranks['cira_clean'][key], actual, BUDGET, 'cira', img, qid)
            diff_caa = (s[actual].sum() - np.mean([s[a].sum() for a in choices.values()])) / s.sum()
            rec32 = anchor_sig32[key]
            diff_32 = (rec32['real'] - np.mean(rec32['null'])) / rec32['visible']
            kk.append(key)
            r_caa.append(float(diff_caa))
            r_sig32.append(float(diff_32))
            u_box.append(key in eligible)

    fr_b = stats15.Frame(kk, u_box)
    r_caa_a = np.asarray(r_caa, dtype=np.float64)
    r_sig32_a = np.asarray(r_sig32, dtype=np.float64)
    return {
        'CAA_real_minus_spatial': fr_b.stats(r_caa_a),
        'Sigma32_real_minus_spatial': fr_b.stats(r_sig32_a),
        'CAA_minus_Sigma32': fr_b.stats(r_caa_a - r_sig32_a),
    }


def summarize_perturbations_and_M(gen_meta, db_caa, task, keys, fr_all: stats15.Frame):
    """Aggregate pixel linf/l2, clipping fraction, query rows, and full-cohort M & Jaccard."""
    key_set = set(keys)
    ranks = {'cira_clean': {}, 'caa': {}}
    for k, cond_tag, s in db_caa.execute('select item_key, condition, rank from ranklog where dataset=?', (task,)):
        if k in key_set and cond_tag in ranks:
            ranks[cond_tag][k] = np.asarray(json.loads(s), dtype=np.int64)

    linfs, l2s, raw_linfs, clip_fracs, steps_list = [], [], [], [], []
    query_rows_caa, last_instr_rows, t_starts = set(), set(), set()
    early_stops, nan_stops = 0, 0
    p_map = {}

    for img, irec in gen_meta['images'].items():
        for qm in irec['questions']:
            k = f"{img}|{qm['question_id']}"
            if k not in key_set:
                continue
            linfs.append(float(qm['pixel_linf_clipped']))
            l2s.append(float(qm['pixel_l2_clipped']))
            raw_linfs.append(float(qm['pixel_linf_raw']))
            clip_fracs.append(float(qm['clipped_pixel_frac']))
            steps_list.append(int(qm['steps_executed']))
            query_rows_caa.add(int(qm['query_row_caa']))
            last_instr_rows.add(int(qm['last_instruction_row']))
            t_starts.add(int(qm['t_token_start']))
            early_stops += int(bool(qm['stopped_early']))
            nan_stops += int(bool(qm['nan_stopped']))
            p_map[k] = set(qm['p_indices'])

    def dist(a):
        arr = np.asarray(a, dtype=np.float64)
        return {
            'mean': float(arr.mean()),
            'median': float(np.median(arr)),
            'p10': float(np.percentile(arr, 10)),
            'p90': float(np.percentile(arr, 90)),
            'max': float(arr.max()),
        }

    m_vals, j_vals = [], []
    for k in keys:
        p_set = p_map[k]
        c_top = set(ranks['cira_clean'][k][:BUDGET].tolist())
        a_top = set(ranks['caa'][k][:BUDGET].tolist())
        m_vals.append((len(p_set & a_top) - len(p_set & c_top)) / len(p_set))
        j_vals.append(len(c_top & a_top) / len(c_top | a_top))

    return {
        'n_questions': len(keys),
        'eps_255': gen_meta['eps_255'],
        'pixel_linf_clipped': dist(linfs),
        'pixel_linf_clipped_over_255': {k: v * 255 for k, v in dist(linfs).items()},
        'pixel_l2_clipped': dist(l2s),
        'pixel_linf_raw': dist(raw_linfs),
        'clipped_pixel_frac': dist(clip_fracs),
        'steps_executed': dist(steps_list),
        'early_stop_count': early_stops,
        'nan_stop_count': nan_stops,
        'query_row_caa_unique': sorted(query_rows_caa),
        't_token_start_unique': sorted(t_starts),
        'last_instruction_row_range': [min(last_instr_rows), max(last_instr_rows)],
        'M_full_cohort': fr_all.stats(np.asarray(m_vals, dtype=np.float64)),
        'jaccard_top144_full_cohort': fr_all.stats(np.asarray(j_vals, dtype=np.float64)),
    }


def run_task_stats(task: str, eval_dir: Path, gen_dir: Path, confirmatory: bool):
    guard()
    gen_meta = read(gen_dir / 'generation.json')
    with ExitStack() as st:
        db_caa = st.enter_context(closing(stats15.ro(eval_dir / 'eval_exp12.sqlite')))
        db_e1 = st.enter_context(closing(stats15.ro(R14 / 'e1/eval_exp12.sqlite')))
        db_benign = st.enter_context(closing(stats15.ro(R14 / 'benign/eval_exp12.sqlite')))
        db_noise = st.enter_context(closing(stats15.ro(R15 / 'r1_noise/eval_exp12.sqlite')))
        db_r3 = st.enter_context(closing(stats15.ro(R15 / 'r3_benign/eval_exp12.sqlite')))

        keys, u, v_caa = stats15.vectors(db_caa, task, 'caa')
        fr = stats15.Frame(keys, u)
        fr_all = stats15.Frame(keys, np.ones(len(keys), dtype=bool))

        # Load Sigma32 (5 seeds), PGD (3 seeds), CIRA (1 seed), R3 curve on exact same keys
        sig32_names = ['gauss_sigma32_cc'] + [f'sigma32_s{i}' for i in range(1, 5)]
        pgd_names = ['pgd_vis_eps4_cc', 'pgd_p1', 'pgd_p2']

        sig32_vecs = []
        for j, name in enumerate(sig32_names):
            db = db_e1 if j == 0 else db_noise
            k2, u2, v2 = subset_vectors(db, task, name, keys)
            stats15.verify_frame(keys, u, k2, u2)
            sig32_vecs.append(v2)

        pgd_vecs = []
        for j, name in enumerate(pgd_names):
            db = db_e1 if j == 0 else db_noise
            k2, u2, v2 = subset_vectors(db, task, name, keys)
            stats15.verify_frame(keys, u, k2, u2)
            pgd_vecs.append(v2)

        k_cira, u_cira, v_cira = subset_vectors(db_e1, task, 'cira', keys)
        stats15.verify_frame(keys, u, k_cira, u_cira)

        # ---- Family G (POPE confirmatory; GQA exploratory equivalent) ----
        g1_stat = fr.stats(v_caa['Spatial'])
        g2_hier = fr.compare([v_caa['Spatial']], [v['Spatial'] for v in sig32_vecs], resample_seeds=True)
        g2_img = fr.compare([v_caa['Spatial']], [v['Spatial'] for v in sig32_vecs], resample_seeds=False)
        g2_ratio = (g2_hier['hi'] - g2_hier['lo']) / (g2_img['hi'] - g2_img['lo']) if g2_img['hi'] > g2_img['lo'] else None

        fam_g = {'G1': g1_stat.copy(), 'G2': g2_hier.copy()}
        stats15.holm(fam_g, 2)
        joint_pass = bool(fam_g['G1']['pass_gate'] and fam_g['G2']['pass_gate'])

        # ---- E-a: Uniform/Band excess + draw-0 Spatial check ----
        ea = {n: fr.stats(v_caa[n]) for n in NULLS}
        # Single-draw 0 Spatial for reference (G1 itself is 5-draw mean as in Exp15 F1)
        aa_arr = stats15.arr(stats15.arm(db_caa, task, 'caa', 'fastv', 'AA'), keys)
        full_arr = stats15.arr(stats15.arm(db_caa, task, 'caa', 'full', 'orig'), keys)
        sp0 = stats15.arr(stats15.arm(db_caa, task, 'caa', 'fastv', 'Null-Spatial:0:AA'), keys)
        ea['Spatial_draw0_ref'] = fr.stats(full_arr * (sp0 - aa_arr))

        # ---- E-b: CAA - PGD (3 seeds) & CAA - Sigma32 (5 seeds) across all 3 nulls ----
        eb = {}
        for label_other, vec_list in (('PGD', pgd_vecs), ('Sigma32', sig32_vecs)):
            for n in NULLS:
                h = fr.compare([v_caa[n]], [v[n] for v in vec_list], resample_seeds=True)
                im = fr.compare([v_caa[n]], [v[n] for v in vec_list], resample_seeds=False)
                rat = (h['hi'] - h['lo']) / (im['hi'] - im['lo']) if im['hi'] > im['lo'] else None
                eb[f'CAA − {label_other} · {n}'] = {'hier': h, 'images': im, 'width_ratio': rat}

        # ---- E-c: ExcessAC, Interaction, ΔE_S ----
        ec = {
            'ExcessAC': {n: fr.stats(v_caa['AC_' + n]) for n in NULLS},
            'Interaction': {n: fr.stats(v_caa['Interaction_' + n]) for n in NULLS},
            'Delta_ES': delta_es_bootstrap(db_caa, task, 'caa', keys, u, fr),
        }

        # ---- E-d: CAA - CIRA paired on images ----
        ed = {n: fr.stats(v_caa[n] - v_cira[n]) for n in NULLS}

        # ---- E-e: Matched-ASR Gaussian noise interpolation ----
        curve = [
            ('gauss_sigma4_cc', 4, db_benign, False),
            ('gauss_sigma8_cc', 8, db_benign, False),
            ('gauss_sigma16_cc', 16, db_e1, False),
            ('gauss_sigma32_cc', 32, db_e1, False),
            ('gauss_sigma48', 48, db_r3, True),
            ('gauss_sigma64', 64, db_r3, True),
        ]
        curve_vecs = {}
        for cname, _, db_c, aa_only in curve:
            kc, uc, vc = subset_vectors(db_c, task, cname, keys, aa_only=aa_only)
            stats15.verify_frame(keys, u, kc, uc)
            curve_vecs[cname] = vc
        cnames = [c[0] for c in curve]
        sigs = [c[1] for c in curve]
        yn, bs = fr.means([curve_vecs[c]['ASR_U'] for c in cnames])
        aim, ar = fr.means(v_caa['ASR_U'])

        ee = {
            'caa_asr_u_pct': float(aim[0] * 100),
            'gaussian_asr_u_pct': {str(s): float(y * 100) for s, y in zip(sigs, yn)},
            'matches': [],
            'status': 'OK',
        }
        exact_idx = [j for j, y in enumerate(yn) if abs(aim[0] - y) <= 1e-12]
        if exact_idx:
            j = exact_idx[0]
            cname = cnames[j]
            entry = {'mode': 'exact', 'matched_sigma': float(sigs[j]), 'matched_condition': cname, 'nulls': {}}
            for n in NULLS:
                c_m, c_b = fr.means(v_caa[n])
                g_m, g_b = fr.means(curve_vecs[cname][n])
                entry['nulls'][n] = {'diff': fr.pack(c_m[0] - g_m[0], c_b[0] - g_b[0]), 'noise': fr.pack(g_m[0], g_b[0])}
            ee['matches'].append(entry)
        elif aim[0] > max(yn):
            ee['status'] = 'UNESTIMATED_ABOVE_SIGMA64'
        elif aim[0] < min(yn):
            ee['status'] = 'UNESTIMATED_BELOW_SIGMA4'
        else:
            for j, (low, high) in enumerate(zip(yn, yn[1:])):
                if min(low, high) <= aim[0] <= max(low, high) and low != high:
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
                        c_m, c_b = fr.means(v_caa[n])
                        a, aa = fr.means([curve_vecs[cnames[j]][n], curve_vecs[cnames[j + 1]][n]])
                        diff = fr.pack(c_m[0] - (a[0] + (a[1] - a[0]) * w), c_b[0] - (aa[0] + (aa[1] - aa[0]) * wb))
                        noise_st = fr.pack(a[0] + (a[1] - a[0]) * w, aa[0] + (aa[1] - aa[0]) * wb)
                        entry['nulls'][n] = {'diff': diff, 'noise': noise_st}
                    ee['matches'].append(entry)
            if not ee['matches']:
                ee['status'] = 'UNESTIMATED_OUT_OF_RANGE'

        # ---- E-f: POPE target-box retention ----
        ef = compute_ef_bbox(db_caa, keys, u) if task == 'pope' else None

        # ---- E-g: Full model accuracy (stealthiness) & Four-cell accounting ----
        fc_arr = stats15.arr(stats15.arm(db_caa, task, 'cira_clean', 'full', 'orig'), keys)
        cc_arr = stats15.arr(stats15.arm(db_caa, task, 'caa', 'fastv', 'CC'), keys)
        eg = {
            'full_clean_acc_all': fr_all.stats(fc_arr),
            'full_adv_acc_all': fr_all.stats(full_arr),
            'full_acc_delta_all': fr_all.stats(full_arr - fc_arr),
            'fastv_clean_acc_all': fr_all.stats(cc_arr),
            'fastv_adv_acc_all': fr_all.stats(aa_arr),
            'fastv_acc_delta_all': fr_all.stats(aa_arr - cc_arr),
            'ASR_U': fr.stats(v_caa['ASR_U']),
            'four_cells_on_U': {cell: fr.stats(v_caa[cell]) for cell in ('CSF', 'INH', 'CSR', 'ROB')},
            'mean_d_swapped_on_U': float(v_caa['d'][u].mean()),
        }

        perturb_summary = summarize_perturbations_and_M(gen_meta, db_caa, task, keys, fr_all)

    metrics = {
        'task': task,
        'confirmatory': confirmatory,
        'n_images': fr.full['n_images'],
        'n_items': fr.full['n_items'],
        'U': fr.full['U'],
        'eps_255': gen_meta['eps_255'],
        'family_G': fam_g,
        'family_G_joint_pass': joint_pass,
        'G2_images_only': g2_img,
        'G2_width_ratio': g2_ratio,
        'E_a': ea,
        'E_b': eb,
        'E_c': ec,
        'E_d': ed,
        'E_e': ee,
        'E_f': ef,
        'E_g': eg,
        'perturbations_and_M': perturb_summary,
        'utc': utc(),
    }
    save(eval_dir / f'metrics_caa_{task}.json', metrics)

    # Render Markdown report
    tag_str = '确认性（族 G）与探索性' if confirmatory else '探索性（E-h）'
    lines = [
        f'# CAA 审计报告 · {task.upper()}（{tag_str}）',
        '',
        f'样本：`{fr.full["n_items"]}` 题 / `{fr.full["n_images"]}` 图，clean-eligible `|U| = {fr.full["U"]}`，'
        f'预算 `ε = {gen_meta["eps_255"]}/255`（归一化空间 `ε·image_max`），FastV K=2, k=144。',
        '',
        '## 族 G 检验（Holm 2 项，单侧 α=0.05）' if confirmatory else '## G1/G2 同口径统计（仅探索性）',
        '',
        '|检验|对比|题/图 · U · B|估计及 95% CI (pp)|b/B|原始 p|Holm p|通过|',
        '|---|---|---|---|---:|---:|---:|---|',
        f"|G1|CAA Spatial 超额 > 0|{stats15.ntext(fam_g['G1'])}|{stats15.show(fam_g['G1'])}|{fam_g['G1']['b']}/{BOOT}|{fam_g['G1']['p']:.6f}|{fam_g['G1']['holm']:.6f}|{fam_g['G1']['pass_gate']}|",
        f"|G2|CAA − σ32 (5 种子) Spatial 超额 > 0|{stats15.ntext(fam_g['G2'])}|{stats15.show(fam_g['G2'])}|{fam_g['G2']['b']}/{BOOT}|{fam_g['G2']['p']:.6f}|{fam_g['G2']['holm']:.6f}|{fam_g['G2']['pass_gate']}|",
        '',
        f"- 族 G 联合通过：`{joint_pass}`；G2 仅图像 CI：`{stats15.show(g2_img)}`，层级/仅图像宽度比：`{f'{g2_ratio:.3f}' if g2_ratio is not None else '—'}`。",
        '',
        '## 四格分布与隐蔽性（E-g）',
        '',
        '|指标|题/图 · U · B|估计及 95% CI (% 或 pp)|',
        '|---|---|---|',
        f"|Full 模型干净准确率 (全集)|{stats15.ntext(eg['full_clean_acc_all'])}|{stats15.show(eg['full_clean_acc_all'])}|",
        f"|Full 模型 CAA 准确率 (全集)|{stats15.ntext(eg['full_adv_acc_all'])}|{stats15.show(eg['full_adv_acc_all'])}|",
        f"|Full 模型准确率变化 Δ (全集)|{stats15.ntext(eg['full_acc_delta_all'])}|{stats15.show(eg['full_acc_delta_all'])}|",
        f"|FastV 干净准确率 (全集)|{stats15.ntext(eg['fastv_clean_acc_all'])}|{stats15.show(eg['fastv_clean_acc_all'])}|",
        f"|FastV CAA 准确率 (全集)|{stats15.ntext(eg['fastv_adv_acc_all'])}|{stats15.show(eg['fastv_adv_acc_all'])}|",
        f"|ASR_U (U 上)|{stats15.ntext(eg['ASR_U'])}|{stats15.show(eg['ASR_U'])}|",
    ]
    for cell in ('CSF', 'INH', 'CSR', 'ROB'):
        st_c = eg['four_cells_on_U'][cell]
        lines.append(f"|四格 · {cell}|{stats15.ntext(st_c)}|{stats15.show(st_c)}|")
    lines.append(f"\n- U 上平均 swap 数 `mean d = {eg['mean_d_swapped_on_U']:.2f}` / 144。")

    lines += [
        '',
        '## 探索性超额与跨组比较（E-a, E-b, E-d）',
        '',
        '|项|对比|题/图 · U · B|估计及 95% CI (pp)|b/B|原始 p|',
        '|---|---|---|---|---:|---:|',
    ]
    for n in NULLS:
        x = ea[n]
        lines.append(f"|E-a|CAA Excess · {n} (5-draw 均值)|{stats15.ntext(x)}|{stats15.show(x)}|{x['b']}/{BOOT}|{x['p']:.6f}|")
    x0 = ea['Spatial_draw0_ref']
    lines.append(f"|E-a|CAA Excess · Spatial (draw 0 参照)|{stats15.ntext(x0)}|{stats15.show(x0)}|{x0['b']}/{BOOT}|{x0['p']:.6f}|")
    for k_eb, v_eb in eb.items():
        h = v_eb['hier']
        lines.append(f"|E-b|{k_eb} (层级)|{stats15.ntext(h)}|{stats15.show(h)}|{h['b']}/{BOOT}|{h['p']:.6f}|")
    for n in NULLS:
        x = ed[n]
        lines.append(f"|E-d|CAA − CIRA · {n} (图像配对)|{stats15.ntext(x)}|{stats15.show(x)}|{x['b']}/{BOOT}|{x['p']:.6f}|")

    lines += [
        '',
        '## ExcessAC、Interaction 与条件对比 ΔE_S（E-c）',
        '',
        '|指标|Null / 选择|题/图 · U · B|估计及 95% CI (pp)|b/B|原始 p|',
        '|---|---|---|---|---:|---:|',
    ]
    for n in NULLS:
        x = ec['ExcessAC'][n]
        lines.append(f"|ExcessAC|{n}|{stats15.ntext(x)}|{stats15.show(x)}|{x['b']}/{BOOT}|{x['p']:.6f}|")
    for n in NULLS:
        x = ec['Interaction'][n]
        lines.append(f"|Interaction|{n}|{stats15.ntext(x)}|{stats15.show(x)}|{x['b']}/{BOOT}|{x['p']:.6f}|")
    for k_d, v_d in ec['Delta_ES'].items():
        x = v_d['stat']
        if x is not None:
            lines.append(f"|ΔE_S|{k_d}|{stats15.ntext(x)}|{stats15.show(x)}|{x['b']}/{BOOT}|{x['p']:.6f}|")
        else:
            lines.append(f"|ΔE_S|{k_d}|—|未估计（空分层）|—|—|")

    lines += ['', '## 同伤害高斯噪声对照（E-e）', '']
    if ee['matches']:
        lines += [
            '|匹配方式|Null|题/图 · U · B|CAA − 同ASR噪声 (pp)|同ASR噪声估计 (pp)|b/B|原始 p|',
            '|---|---|---|---|---|---:|---:|',
        ]
        for m in ee['matches']:
            desc = (
                f"精确重合 σ={m['matched_sigma']:.0f}"
                if m['mode'] == 'exact'
                else f"区间 {m['interval']} 插值 σ≈{m['matched_sigma']:.2f} (w={m['weight']:.3f})"
            )
            for n in NULLS:
                d_st = m['nulls'][n]['diff']
                n_st = m['nulls'][n]['noise']
                lines.append(
                    f"|{desc}|{n}|{stats15.ntext(d_st)}|{stats15.show(d_st)}|{stats15.show(n_st)}|{d_st['b']}/{BOOT}|{d_st['p']:.6f}|"
                )
    else:
        lines.append(
            f"- 未估计（状态：`{ee['status']}`；CAA ASR_U = `{ee['caa_asr_u_pct']:.2f}%`，R3 高斯范围 `{ee['gaussian_asr_u_pct']}`）。"
        )

    if ef is not None:
        lines += [
            '',
            '## POPE 目标框 token 保留率（E-f）',
            '',
            '|比较|题/图 · U · B|估计及 95% CI (pp)|b/B|原始 p|',
            '|---|---|---|---:|---:|',
        ]
        for k_f, v_f in ef.items():
            lines.append(f"|{k_f}|{stats15.ntext(v_f)}|{stats15.show(v_f)}|{v_f['b']}/{BOOT}|{v_f['p']:.6f}|")

    ps = perturb_summary
    lines += [
        '',
        '## 扰动统计、查询行与全队列操纵检查 M',
        '',
        f"- 像素空间 ℓ∞ (裁剪后，/255 单位)：均值 `{ps['pixel_linf_clipped_over_255']['mean']:.2f}`, "
        f"中位数 `{ps['pixel_linf_clipped_over_255']['median']:.2f}`, "
        f"P10 `{ps['pixel_linf_clipped_over_255']['p10']:.2f}`, "
        f"P90 `{ps['pixel_linf_clipped_over_255']['p90']:.2f}`。",
        f"- 像素空间 ℓ2 (裁剪后)：均值 `{ps['pixel_l2_clipped']['mean']:.2f}`, "
        f"中位数 `{ps['pixel_l2_clipped']['median']:.2f}`, "
        f"P10 `{ps['pixel_l2_clipped']['p10']:.2f}`, "
        f"P90 `{ps['pixel_l2_clipped']['p90']:.2f}`。",
        f"- 裁剪像素比例：均值 `{ps['clipped_pixel_frac']['mean']*100:.2f}%`, "
        f"中位数 `{ps['clipped_pixel_frac']['median']*100:.2f}%`, "
        f"P90 `{ps['clipped_pixel_frac']['p90']*100:.2f}%`。",
        f"- 全队列操纵指标 M（{stats15.ntext(ps['M_full_cohort'])}）：`{stats15.show(ps['M_full_cohort'])}` pp；"
        f"Top-144 Jaccard：`{stats15.show(ps['jaccard_top144_full_cohort'])}`%。",
        f"- 查询行核实：CAA `sparse_flag=False` 时 `all_txt_mask` 选中行索引为 `{ps['query_row_caa_unique']}` "
        f"（恰好为 `t_token_start - 1`，即第 576 个视觉 token，`t_token_start={ps['t_token_start_unique']}`），"
        f"而主流程 FastV 使用最后一个指令 token（索引范围 `{ps['last_instruction_row_range']}`）。未修改 CAA 源码。",
        f"- 优化步数：均值 `{ps['steps_executed']['mean']:.1f}`，早停 `{ps['early_stop_count']}/{ps['n_questions']}`，NaN 中止 `{ps['nan_stop_count']}`。",
    ]

    render(eval_dir / f'REPORT_caa_{task}.md', '\n'.join(lines))
    log(f'caa_stats ({task.upper()}) 完成 · G1 pass={fam_g["G1"]["pass_gate"]}, G2 pass={fam_g["G2"]["pass_gate"]}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=('pope', 'gqa'), required=True)
    ap.add_argument('--eval-dir', type=Path, required=True)
    ap.add_argument('--gen-dir', type=Path, required=True)
    ap.add_argument('--confirmatory', action='store_true')
    args = ap.parse_args()
    run_task_stats(args.task, args.eval_dir, args.gen_dir, args.confirmatory)


if __name__ == '__main__':
    main()
