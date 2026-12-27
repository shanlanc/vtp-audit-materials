"""Exp16 S1 smoke test: 2 POPE images x 1 question + bitwise equivalence check."""
from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
import torch
from caa_wrapper import (
    CleanImageLoader,
    LLAVA_FULL,
    generate_single_caa,
    load_caa_model,
)

PROJ = Path('<WORK_ROOT>')
R16 = PROJ / 'runs/exp16'
POPE_MANIFEST = PROJ / 'data/exp7_pope/manifest.json'


def main():
    out_dir = R16 / 's1_caa_setup'
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path('/dev/shm/caa_cwd')

    t_load0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    tokenizer, model, image_processor = load_caa_model(device='cuda:0', use_4bit=False)
    load_sec = time.monotonic() - t_load0

    pope = json.loads(POPE_MANIFEST.read_text(encoding='utf-8'))['adversarial']
    loader = CleanImageLoader()
    eps = 16 / 255

    # Warm-up + verify bitwise equivalence with debug I/O on vs off on img 0 q 0
    x0 = loader.load_clean01('pope', pope[0]['image'])
    q0 = pope[0]['questions'][0]
    clip_ref, raw_ref, meta_ref = generate_single_caa(
        model, tokenizer, image_processor, x0, q0['text'],
        epsilon=eps, image_rank=0, question_rank=0, work_dir=work_dir, suppress_debug_io=False,
    )
    clip_fast, raw_fast, meta_fast = generate_single_caa(
        model, tokenizer, image_processor, x0, q0['text'],
        epsilon=eps, image_rank=0, question_rank=0, work_dir=work_dir, suppress_debug_io=True,
    )
    bitwise_eq = bool(torch.equal(clip_ref, clip_fast) and torch.equal(raw_ref, raw_fast))
    assert bitwise_eq, f"Runtime I/O suppression changed output! max_diff={(raw_ref - raw_fast).abs().max().item()}"

    records = []
    for img_rank in range(2):
        it = pope[img_rank]
        img_id = it['image']
        q = it['questions'][0]
        x01 = loader.load_clean01('pope', img_id)
        if img_rank == 0:
            clipped, raw, meta = clip_fast, raw_fast, meta_fast
        else:
            clipped, raw, meta = generate_single_caa(
                model, tokenizer, image_processor, x01, q['text'],
                epsilon=eps, image_rank=img_rank, question_rank=0, work_dir=work_dir, suppress_debug_io=True,
            )
        assert tuple(clipped.shape) == (1, 3, 336, 336), clipped.shape
        assert meta['outside_mask_max_diff'] <= 1e-6, meta['outside_mask_max_diff']
        assert meta['norm_linf'] <= meta['norm_bound'] + 1e-3, (meta['norm_linf'], meta['norm_bound'])
        assert bool(torch.isfinite(clipped).all() and clipped.min() >= 0 and clipped.max() <= 1)

        np.save(out_dir / f'smoke_img{img_rank}_q0_clipped.npy', clipped.numpy())
        rec = {
            'image': img_id,
            'question_id': str(q['question_id']),
            'question': q['text'],
            'label': q['label'],
            **meta,
        }
        records.append(rec)
        print(
            f"[SMOKE {img_rank}] {img_id} | {meta['seconds']:.2f}s ({meta['steps_executed']} steps) | "
            f"norm_linf={meta['norm_linf']:.5f} <= {meta['norm_bound']:.5f} (fp16 tol 1e-3) | "
            f"outside_diff={meta['outside_mask_max_diff']:.2e} | "
            f"pix_linf={meta['pixel_linf_clipped']*255:.2f}/255 | clip_frac={meta['clipped_pixel_frac']:.4f} | "
            f"patch_ir={meta['patch_inter_ratio']} least_ir={meta['least_inter_ratio']} | "
            f"query_row_caa={meta['query_row_caa']} vs last_instr={meta['last_instruction_row']}",
            flush=True,
        )

    peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    summary = {
        'status': 'PASS',
        'precision': 'fp16',
        'llava_weights_path': str(LLAVA_FULL),
        'load_seconds': float(load_sec),
        'peak_vram_gib': float(peak_gib),
        'bitwise_eq_suppress_debug_io': bitwise_eq,
        'ref_seconds_with_debug_io': float(meta_ref['seconds']),
        'mean_sec_per_question': float(np.mean([r['seconds'] for r in records])),
        'est_pope_1800_gen_hours': float(np.mean([r['seconds'] for r in records]) * 1800 / 3600),
        'epsilon_tested': eps,
        'records': records,
    }
    (out_dir / 'smoke_summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
    )
    print(
        f"S1_SMOKE_PASS | fp16 | bitwise_eq={bitwise_eq} | peak_vram={peak_gib:.2f} GiB | "
        f"mean={summary['mean_sec_per_question']:.2f}s/q | est_1800q={summary['est_pope_1800_gen_hours']:.2f}h",
        flush=True,
    )


if __name__ == '__main__':
    main()
