"""Exp16 CAA adversarial image generator (runs in $CAA_ENV).

Generates per-question adversarial images with unmodified CAA opt_adv_image_patch,
checkpoints every image (and logs every 50 questions), reuses verified checkpoints
(including pilot images), and enforces disk (<5 GB) and MAX_GPU_HOURS guards.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from caa_wrapper import CleanImageLoader, generate_single_caa, load_caa_model

PROJ = Path('<WORK_ROOT>')
R16 = PROJ / 'runs/exp16'
POPE = PROJ / 'data/exp7_pope/manifest.json'
GQA = PROJ / 'data/gqa_exp13/cohort_gqa_exp13.json'


def utc() -> str:
    import datetime as dt
    return dt.datetime.now(dt.timezone.utc).isoformat()


def hash_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f'.part.{os.getpid()}')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(p)


def log_progress(msg: str):
    with (R16 / 'PROGRESS.md').open('a', encoding='utf-8') as f:
        f.write(f'\n{utc()} · {msg}\n')
    print(msg, flush=True)


def check_disk():
    if shutil.disk_usage(R16).free < 5_000_000_000:
        log_progress('STOP 数据盘少于 5 GB')
        raise SystemExit(5)


def elapsed_gpu_hours_so_far(run_start_monotonic: float) -> float:
    base = 0.0
    sp = R16 / 'status.json'
    if sp.exists():
        try:
            tasks = json.loads(sp.read_text(encoding='utf-8')).get('tasks', {})
            for k in ('s1_caa_setup', 's2_caa_pilot', 's3_caa_pope', 's4_caa_gqa'):
                v = tasks.get(k, {})
                if v.get('status') in ('DONE', 'FAILED', 'STOPPED'):
                    base += float(v.get('seconds', 0.0))
        except Exception:
            pass
    return (base + (time.monotonic() - run_start_monotonic)) / 3600.0


def load_cohort(task: str):
    if task == 'pope':
        items = json.loads(POPE.read_text(encoding='utf-8'))['adversarial']
        assert len(items) == 300
        return items
    if task == 'gqa':
        items = json.loads(GQA.read_text(encoding='utf-8'))['formal']
        assert len(items) == 300
        return items
    raise ValueError(task)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=('pope', 'gqa'), required=True)
    ap.add_argument('--eps-255', type=int, choices=(16, 32), required=True)
    ap.add_argument('--max-images', type=int, default=300)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--save-raw-upto', type=int, default=0)
    ap.add_argument('--max-gpu-hours', type=float, default=float(os.environ.get('MAX_GPU_HOURS', '12')))
    args = ap.parse_args()

    check_disk()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path('/dev/shm/caa_cwd')

    items = load_cohort(args.task)[: args.max_images]
    total_q = sum(len(it['questions']) for it in items)
    eps = args.eps_255 / 255.0

    gen_json = args.out_dir / 'generation.json'
    if gen_json.exists():
        state = json.loads(gen_json.read_text(encoding='utf-8'))
    else:
        state = {
            'task': args.task,
            'eps_255': args.eps_255,
            'epsilon': eps,
            'precision': 'fp16',
            'images': {},
        }

    # Check how many images are already verified & done
    pending = []
    done_q = 0
    for img_rank, it in enumerate(items):
        img_id = it['image']
        rec = state['images'].get(img_id)
        npy_path = args.out_dir / f'{Path(img_id).stem}.npy'
        raw_needed = img_rank < args.save_raw_upto
        raw_path = args.out_dir / f'{Path(img_id).stem}_raw.npy'
        if (
            rec is not None
            and npy_path.is_file()
            and hash_file(npy_path) == rec['sha256']
            and (not raw_needed or raw_path.is_file())
        ):
            done_q += len(it['questions'])
        else:
            pending.append((img_rank, it))

    if not pending:
        log_progress(
            f'caa_gen ({args.task}, eps={args.eps_255}/255, N={args.max_images}): 全部 {done_q}/{total_q} 题已核验复用。'
        )
        atomic_json(
            args.out_dir / f'gen_done_{args.max_images}.json',
            {
                'task': args.task,
                'eps_255': args.eps_255,
                'n_images': args.max_images,
                'n_questions': total_q,
                'reused_all': True,
                'utc': utc(),
            },
        )
        return

    run_start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    tokenizer, model, image_processor = load_caa_model(device='cuda:0', use_4bit=False)
    loader = CleanImageLoader()

    q_times = []
    last_ckpt_q = (done_q // 50) * 50
    for img_rank, it in pending:
        check_disk()
        used_h = elapsed_gpu_hours_so_far(run_start)
        if used_h >= args.max_gpu_hours:
            log_progress(
                f'STOP_TIME_CAP caa_gen ({args.task}): 已用 GPU 时间 {used_h:.2f}h >= {args.max_gpu_hours:.2f}h，停止于第 {img_rank} 图。'
            )
            atomic_json(
                args.out_dir / 'time_cap_reached.json',
                {'task': args.task, 'stopped_at_img_rank': img_rank, 'used_gpu_hours': used_h, 'utc': utc()},
            )
            raise SystemExit(12)

        img_id = it['image']
        x01 = loader.load_clean01('pope' if args.task == 'pope' else 'gqa', img_id)
        clipped_list = []
        raw_list = []
        q_metas = []
        save_raw = img_rank < args.save_raw_upto

        for q_rank, q in enumerate(it['questions']):
            clipped, raw, meta = generate_single_caa(
                model,
                tokenizer,
                image_processor,
                x01,
                q['text'],
                epsilon=eps,
                image_rank=img_rank,
                question_rank=q_rank,
                work_dir=work_dir,
                device='cuda:0',
                suppress_debug_io=True,
            )
            assert tuple(clipped.shape) == (1, 3, 336, 336) and clipped.dtype == torch.float32
            assert meta['outside_mask_max_diff'] <= 1e-6
            assert meta['norm_linf'] <= meta['norm_bound'] + 1e-3
            assert bool(torch.isfinite(clipped).all() and clipped.min() >= 0 and clipped.max() <= 1)

            clipped_list.append(clipped.squeeze(0).numpy())
            if save_raw:
                raw_list.append(raw.squeeze(0).numpy())
            q_metas.append({'question_id': str(q['question_id']), 'question_rank': q_rank, **meta})
            q_times.append(meta['seconds'])
            done_q += 1

        arr_clip = np.stack(clipped_list, axis=0).astype(np.float32)  # [n_q, 3, 336, 336]
        npy_path = args.out_dir / f'{Path(img_id).stem}.npy'
        tmp_npy = args.out_dir / f'{Path(img_id).stem}.part.{os.getpid()}.npy'
        np.save(tmp_npy, arr_clip)
        tmp_npy.replace(npy_path)
        sha = hash_file(npy_path)

        raw_sha = None
        if save_raw:
            arr_raw = np.stack(raw_list, axis=0).astype(np.float32)
            raw_path = args.out_dir / f'{Path(img_id).stem}_raw.npy'
            tmp_raw = args.out_dir / f'{Path(img_id).stem}_raw.part.{os.getpid()}.npy'
            np.save(tmp_raw, arr_raw)
            tmp_raw.replace(raw_path)
            raw_sha = hash_file(raw_path)

        state['images'][img_id] = {
            'image_rank': img_rank,
            'file': npy_path.name,
            'sha256': sha,
            'raw_file': f'{Path(img_id).stem}_raw.npy' if save_raw else None,
            'raw_sha256': raw_sha,
            'n_questions': len(it['questions']),
            'questions': q_metas,
            'utc': utc(),
        }
        atomic_json(gen_json, state)

        if done_q - last_ckpt_q >= 50 or done_q == total_q:
            last_ckpt_q = (done_q // 50) * 50
            avg_q = float(np.mean(q_times))
            eta_h = (total_q - done_q) * avg_q / 3600.0
            prog = {
                'task': args.task,
                'eps_255': args.eps_255,
                'done_images': len([k for k in state['images'] if any(i['image'] == k for i in items)]),
                'total_images': args.max_images,
                'done_questions': done_q,
                'total_questions': total_q,
                'avg_sec_per_question': avg_q,
                'eta_hours': eta_h,
                'peak_vram_gib': torch.cuda.max_memory_allocated() / (1024 ** 3),
                'free_disk_gb': shutil.disk_usage(R16).free / 1e9,
                'utc': utc(),
            }
            atomic_json(args.out_dir / 'progress.json', prog)
            log_progress(
                f"caa_gen ({args.task}, eps={args.eps_255}/255) {done_q}/{total_q} 题 · "
                f"{avg_q:.2f} s/题 · ETA {eta_h:.2f}h · 剩余磁盘 {prog['free_disk_gb']:.2f} GB"
            )

    atomic_json(
        args.out_dir / f'gen_done_{args.max_images}.json',
        {
            'task': args.task,
            'eps_255': args.eps_255,
            'n_images': args.max_images,
            'n_questions': total_q,
            'avg_sec_per_question': float(np.mean(q_times)) if q_times else 0.0,
            'peak_vram_gib': torch.cuda.max_memory_allocated() / (1024 ** 3),
            'utc': utc(),
        },
    )
    log_progress(f'caa_gen ({args.task}, eps={args.eps_255}/255, N={args.max_images}) 完成。')


if __name__ == '__main__':
    main()
