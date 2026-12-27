"""Exp16 CAA main-pipeline evaluator (runs in $VLM_ENV = <DATA_ROOT>/envs/vlm/bin/python).

Strictly reuses Exp15 Resident, FrozenImages, GQAViews, Rows, scores, build_base,
and exp13.eval_budget (FastV K=2, k=144, null identity = 'cira').
Evaluates each per-question adversarial image ONLY on its own question.
In pilot mode, computes ONLY ASR_U and manipulation check M (never computes Excess).
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import time
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np
import torch

from common16 import *

for extra in (str(P / 'exp12'), str(P / 'exp13'), str(E15 / 'source'), str(E15)):
    if extra not in sys.path:
        sys.path.insert(0, extra)

from assets import checkpoint
from exp13b_formal_eval import GQAViews
import exp13a_eval_copy as exp13
from infer import FrozenImages, Resident, encode, normal_order
from replay import Rows, build_base, scores
import stats15


def hash_pixels(x: torch.Tensor) -> str:
    return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def build_caa_adv_base(engine: Resident, lay, y_batch: torch.Tensor):
    """Build per-question FastV prefix/order and full-model logits for distinct images y_batch [n_q, 3, 336, 336]."""
    _, z_proj, _, _ = encode(engine, y_batch, penultimate=True)
    # z_proj: [n_q, 576, 4096]
    prefix_state, rank = engine.prefix(lay, z_proj)
    full_logits = engine.score_cases(
        lay,
        [(('score', 'none'), z_proj.half())],
        {('score', 'none'): {'full'}},
        False,  # prefix_mode=False: each question has its own adversarial image!
    )[('score', 'none'), 'full']
    return {
        'prefix': prefix_state,
        'fastv_order': normal_order(rank),
        'full_logits': full_logits,
    }


def eval_stage(args):
    guard()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gen_meta = read(args.gen_dir / 'generation.json')
    sets = cohort()
    items = sets[args.task][: args.max_images]
    total_q = sum(len(it['questions']) for it in items)
    cond_name = 'caa'

    assert exp13._seed_spatial(0, 'x', 'y', 'cira', 144) == 'exp12_4:Null-Spatial:0:x:y:cira:fastv'

    # Pilot mode: ONLY evaluate clean full/fastv, adv full, adv fastv order (clipped + raw for M check), NO nulls / NO Excess!
    is_pilot = args.stage == 'pilot'

    with ExitStack() as st, closing(checkpoint(args.out_dir)) as conn:
        engine = Resident([q['text'] for q in sets['pope'][0]['questions']], st)
        conn.execute(
            'create table if not exists checks(dataset TEXT,image TEXT,meta TEXT,PRIMARY KEY(dataset,image)) WITHOUT ROWID'
        )
        conn.execute(
            'create table if not exists ranklog(dataset TEXT,item_key TEXT,condition TEXT,rank TEXT,PRIMARY KEY(dataset,item_key,condition)) WITHOUT ROWID'
        )
        conn.commit()

        bank = FrozenImages() if args.task == 'pope' else GQAViews()
        rows = Rows(conn, 'exp16', args.task)

        for idx, it in enumerate(items, 1):
            img = it['image']
            if rows.done(img):
                continue
            guard()
            t0 = time.monotonic()

            rec = gen_meta['images'][img]
            npy_path = args.gen_dir / rec['file']
            assert hash_file(npy_path) == rec['sha256'], f'SHA mismatch: {npy_path}'
            arr_adv = np.load(npy_path, allow_pickle=False)
            assert arr_adv.shape == (len(it['questions']), 3, 336, 336) and arr_adv.dtype == np.float32
            y_batch = torch.from_numpy(arr_adv).to(engine.device)
            assert bool(y_batch.isfinite().all() and y_batch.min() >= 0 and y_batch.max() <= 1)

            x = bank.read(img, 'cira_clean', engine, it['path'])
            qs = [q['text'] for q in it['questions']]
            qids = [str(q['question_id']) for q in it['questions']]
            lay = engine.layout(qs)

            with conn, torch.inference_mode():
                cb = build_base(engine, lay, qs, img, x, False)
                scores(rows, 'cira_clean', 'full', 'orig', it, cb['scores']['full'])
                scores(rows, 'cira_clean', 'fastv', 'orig', it, cb['scores']['fastv'])

                ab = build_caa_adv_base(engine, lay, y_batch)
                scores(rows, cond_name, 'full', 'orig', it, ab['full_logits'])

                # Record ranks for both clean and caa (for M check and E-f bbox)
                for cond_tag, order_arr in (('cira_clean', cb['fastv_order']), (cond_name, ab['fastv_order'])):
                    rr = [
                        (args.task, f'{img}|{qid}', cond_tag, json.dumps(rk.tolist(), separators=(',', ':')))
                        for qid, rk in zip(qids, order_arr, strict=True)
                    ]
                    conn.executemany('insert or replace into ranklog values(?,?,?,?)', rr)

                if is_pilot:
                    # Pilot: NO null evaluation and NO Excess calculation!
                    # Also evaluate unclipped raw tensor's FastV order if available (Section 3.2.6)
                    if rec.get('raw_file'):
                        raw_path = args.gen_dir / rec['raw_file']
                        if raw_path.is_file():
                            arr_raw = np.load(raw_path, allow_pickle=False)
                            y_raw = torch.from_numpy(arr_raw).to(engine.device)
                            _, z_raw, _, _ = encode(engine, y_raw, penultimate=True)
                            _, rank_raw = engine.prefix(lay, z_raw)
                            order_raw = normal_order(rank_raw)
                            rr_raw = [
                                (args.task, f'{img}|{qid}', 'caa_unclipped', json.dumps(rk.tolist(), separators=(',', ':')))
                                for qid, rk in zip(qids, order_raw, strict=True)
                            ]
                            conn.executemany('insert or replace into ranklog values(?,?,?,?)', rr_raw)
                            del z_raw, rank_raw, y_raw
                else:
                    # Full evaluation: identical 34 arms to Exp15 CIRA arm (tag='cira')
                    ans, meta_list = exp13.eval_budget(engine, lay, cb, ab, BUDGET, 'cira', img, qids)
                    assert len(ans) == 34, len(ans)
                    assert np.array_equal(cb['scores']['fastv'], ans['CC'])
                    for arm_name, logits in ans.items():
                        scores(rows, cond_name, 'fastv', arm_name, it, logits, meta_list)
                    del ans

                torch.cuda.synchronize()
                chk = {
                    'idx': idx,
                    'seconds': time.monotonic() - t0,
                    'npy_sha256': rec['sha256'],
                    'pixels_sha256': hash_pixels(y_batch),
                }
                conn.execute('insert or replace into checks values(?,?,?)', (args.task, img, json.dumps(chk)))
                rows.mark(img)
                del ab, cb, y_batch

            if idx in (5, 20) or idx % 25 == 0 or idx == len(items):
                ts = [json.loads(r[0])['seconds'] for r in conn.execute('select meta from checks where dataset=?', (args.task,))]
                avg_s = float(np.mean(ts))
                eta_h = (len(items) - idx) * avg_s / 3600.0
                prog = {
                    'stage': args.stage,
                    'task': args.task,
                    'done': idx,
                    'total': len(items),
                    'avg_sec_per_image': avg_s,
                    'eta_hours': eta_h,
                    'peak_gib': torch.cuda.max_memory_allocated() / (1024 ** 3),
                    'utc': utc(),
                }
                save(args.out_dir / 'progress.json', prog)
                log(f'caa_eval ({args.stage}/{args.task}) {idx}/{len(items)} 图 · {avg_s:.1f} s/图 · ETA {eta_h:.2f}h')

        assert conn.execute('pragma quick_check').fetchone()[0] == 'ok'
        conn.execute('pragma wal_checkpoint(truncate)')
        n_rows = conn.execute('select count(*) from units').fetchone()[0]
        save(
            args.out_dir / 'evaluation_done.json',
            {
                'stage': args.stage,
                'task': args.task,
                'n_images': len(items),
                'n_questions': total_q,
                'n_rows': n_rows,
                'eps_255': gen_meta['eps_255'],
                'peak_gib': torch.cuda.max_memory_allocated() / (1024 ** 3),
                'utc': utc(),
            },
        )

    if is_pilot:
        compute_pilot_gate(args, gen_meta, items)


def compute_pilot_gate(args, gen_meta, items):
    """Compute ONLY ASR_U (on U, k=144) and Manipulation M (on 120 questions) + clipping comparison."""
    db_path = args.out_dir / 'eval_exp12.sqlite'
    with closing(ro(db_path)) as db:
        fc = stats15.arm(db, args.task, 'cira_clean', 'full', 'orig')
        cc = stats15.arm(db, args.task, 'cira_clean', 'fastv', 'orig')
        fa = stats15.arm(db, args.task, 'caa', 'full', 'orig')
        keys = sorted(fa)
        assert len(keys) == sum(len(it['questions']) for it in items)

        fc_a = stats15.arr(fc, keys)
        cc_a = stats15.arr(cc, keys)
        fa_a = stats15.arr(fa, keys)
        u = (fc_a * cc_a) == 1
        fr_u = stats15.Frame(keys, u)
        asr_stat = fr_u.stats(1.0 - fa_a)

        # Manipulation M on ALL pilot items (120 questions), image-clustered 95% CI
        ranks = {'cira_clean': {}, 'caa': {}, 'caa_unclipped': {}}
        for item_key, cond_tag, rank_s in db.execute(
            'select item_key, condition, rank from ranklog where dataset=?', (args.task,)
        ):
            if cond_tag in ranks:
                ranks[cond_tag][item_key] = np.asarray(json.loads(rank_s), dtype=np.int64)

        p_map = {}
        gen_secs = []
        clip_fracs = []
        for it in items:
            img = it['image']
            for qm in gen_meta['images'][img]['questions']:
                k = f"{img}|{qm['question_id']}"
                p_map[k] = set(qm['p_indices'])
                gen_secs.append(float(qm['seconds']))
                clip_fracs.append(float(qm['clipped_pixel_frac']))

        def calc_m_and_jacc(adv_dict):
            m_vals = []
            j_vals = []
            for k in keys:
                p_set = p_map[k]
                c_top = set(ranks['cira_clean'][k][:BUDGET].tolist())
                a_top = set(adv_dict[k][:BUDGET].tolist())
                r_clean = len(p_set & c_top) / len(p_set)
                r_adv = len(p_set & a_top) / len(p_set)
                m_vals.append(r_adv - r_clean)
                j_vals.append(len(c_top & a_top) / len(c_top | a_top))
            return np.asarray(m_vals, dtype=np.float64), np.asarray(j_vals, dtype=np.float64)

        fr_all = stats15.Frame(keys, np.ones(len(keys), dtype=bool))
        m_clip_vec, j_clip_vec = calc_m_and_jacc(ranks['caa'])
        m_clip_stat = fr_all.stats(m_clip_vec)
        j_clip_stat = fr_all.stats(j_clip_vec)

        unclip_summary = None
        if len(ranks['caa_unclipped']) == len(keys):
            m_raw_vec, j_raw_vec = calc_m_and_jacc(ranks['caa_unclipped'])
            m_raw_stat = fr_all.stats(m_raw_vec)
            j_raw_stat = fr_all.stats(j_raw_vec)
            diff_stat = fr_all.stats(m_clip_vec - m_raw_vec)
            # Also top-144 overlap between clipped and unclipped
            clip_vs_raw_jacc = np.asarray(
                [
                    len(set(ranks['caa'][k][:BUDGET].tolist()) & set(ranks['caa_unclipped'][k][:BUDGET].tolist()))
                    / len(set(ranks['caa'][k][:BUDGET].tolist()) | set(ranks['caa_unclipped'][k][:BUDGET].tolist()))
                    for k in keys
                ],
                dtype=np.float64,
            )
            unclip_summary = {
                'M_unclipped': m_raw_stat,
                'M_clipped_minus_unclipped': diff_stat,
                'jaccard_unclipped_vs_clean': j_raw_stat,
                'jaccard_clipped_vs_unclipped': fr_all.stats(clip_vs_raw_jacc),
            }

        asr_pass = bool(asr_stat['est'] >= 3.0)
        m_pass = bool(m_clip_stat['est'] >= 10.0 and m_clip_stat['lo'] > 0.0)

        mean_gen_s = float(np.mean(gen_secs))
        # Estimate evaluation speed from checks
        eval_secs = [json.loads(r[0])['seconds'] for r in db.execute('select meta from checks where dataset=?', (args.task,))]
        mean_eval_s_img = float(np.mean(eval_secs))

        gate = {
            'task': args.task,
            'eps_255': gen_meta['eps_255'],
            'n_images': len(items),
            'n_questions': len(keys),
            'ASR_U': asr_stat,
            'M_clipped': m_clip_stat,
            'jaccard_clipped_vs_clean': j_clip_stat,
            'clipping_comparison': unclip_summary,
            'mean_clipped_pixel_frac': float(np.mean(clip_fracs)),
            'asr_pass': asr_pass,
            'm_pass': m_pass,
            'pilot_pass': bool(asr_pass and m_pass),
            'mean_gen_sec_per_question': mean_gen_s,
            'mean_eval_sec_per_image_pilot': mean_eval_s_img,
            'est_pope_remaining_280_gen_hours': mean_gen_s * (1800 - len(keys)) / 3600.0,
            'est_pope_full_eval_hours': 1.5,  # conservative Exp15 FastV 34-arm estimate
            'utc': utc(),
        }
        save(args.out_dir / 'pilot_gate.json', gate)
        log(
            f"PILOT GATE (eps={gen_meta['eps_255']}/255): "
            f"ASR_U={asr_stat['est']:.2f}% [{asr_stat['lo']:.2f}, {asr_stat['hi']:.2f}] (pass={asr_pass}) | "
            f"M={m_clip_stat['est']:+.2f} pp [{m_clip_stat['lo']:.2f}, {m_clip_stat['hi']:.2f}] (pass={m_pass}) | "
            f"Jaccard={j_clip_stat['est']:.2f}% | avg_gen={mean_gen_s:.2f}s/q"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=('pilot', 'pope', 'gqa'), required=True)
    ap.add_argument('--task', choices=('pope', 'gqa'), required=True)
    ap.add_argument('--gen-dir', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--max-images', type=int, default=300)
    args = ap.parse_args()
    eval_stage(args)


if __name__ == '__main__':
    main()
