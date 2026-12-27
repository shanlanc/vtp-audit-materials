"""Strict seed-only CIRA replay using the official frozen configuration."""
import time,sys,hashlib
from dataclasses import asdict
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from transformers import CLIPImageProcessor
from cira import CIRAAttacker,CIRAConfig
from cira.encoder import denormalize_image
from common15 import *
OUT=R/'r1_cira43'
OFF=P.parent/'cira_repo/outputs/pope_cira'
GREF=P/'data/gqa_exp13/frozen_attacks/cira'
POREF=P/'runs/exp11_cira_eval_20261203T121227Z/sample_manifest_resume.json'
def payload(t):
    return hashlib.sha256(t.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()
def main():
    guard()
    OUT.mkdir(exist_ok=True)
    cfg=CIRAConfig(epsilon=EPS,alpha=1/255,steps=100,k_min=32,k_max=192,lambda_hep=.8,attn_score_layers=(-2,))
    if cfg.random_init:
        raise ValueError('Official frozen configuration requires random_init=False')
    model=CIRAAttacker(str(CLIP),cfg,device='cuda')
    proc=CLIPImageProcessor.from_pretrained(str(CLIP),local_files_only=True)
    pts={x['image_id']:x['tensors_sha256'] for x in read(POREF)['samples']}
    gqa=read(GREF/'cira_manifest.json')['entries']
    log('R1 CIRA seed43 冒烟启动。归档配置 random_init=False，先逐图检查 seed42 和 43 是否相同。')
    for task,items in cohort().items():
        base=OUT/task
        base.mkdir(exist_ok=True)
        p=base/'generation.json'
        out=read(p) if p.exists() else {'images':{},'seed':43,'source_seed':42,'config':asdict(cfg),'cohort':task}
        if task=='pope':
            first=OFF/Path(items[0]['image']).stem/'result.json'
            ref_cfg=read(first)['config']
            assert ref_cfg['random_init'] is False and ref_cfg['steps']==100
        t0=time.monotonic()
        for index,item in enumerate(items,1):
            im=item['image']
            path=base/(Path(im).stem+'.npy')
            if im in out['images']:
                assert path.is_file() and hash_file(path)==out['images'][im]['sha256']
                continue
            guard()
            tt=time.monotonic()
            if task=='pope':
                ref=OFF/Path(im).stem/'tensors.pt'
                dig=pts[im]
            else:
                meta=gqa[im]
                ref=GREF/meta['tensors']
                dig=meta['sha256']
            assert hash_file(ref)==dig,(task,im)
            ref_value=torch.load(ref,map_location='cpu',weights_only=True)
            with Image.open(P/item['path']) as img:
                x=denormalize_image(proc(images=img.convert('RGB'),return_tensors='pt')['pixel_values'].float(),proc)
            assert torch.equal(x,ref_value['clean']),(task,im,'clean mismatch')
            def run(seed):
                torch.manual_seed(seed)
                a=model.attack_image01(x).cpu()
                assert a.shape==(1,3,336,336) and a.dtype==torch.float32
                assert bool(torch.isfinite(a).all() and a.min()>=0 and a.max()<=1)
                linf=float((a-x).abs().max())
                assert linf<=EPS+1e-6,(im,linf)
                return a,linf
            arch=ref_value['adversarial']
            smoke=None
            if index<=5:
                a,lim=run(42)
                n,linf=run(43)
                smoke=dict(max42=float((a-arch).abs().max()),between_seeds_max=float((a-n).abs().max()),seed42_ref_bitwise=payload(a)==payload(arch),seed43_seed42_bitwise=payload(n)==payload(a))
                print(task,im,smoke,flush=True)
            else:
                n,linf=run(43)
            with path.with_suffix('.npy.tmp').open('wb') as f:
                np.save(f,n.numpy(),allow_pickle=False)
            path.with_suffix('.npy.tmp').replace(path)
            r=dict(index=index,file=path.name,sha256=hash_file(path),pixels_sha256=payload(n),linf=linf,
                   archive_max_delta=float((n-arch).abs().max()),archive_bitwise=payload(n)==payload(arch),seed_check=smoke,seconds=time.monotonic()-tt)
            out['images'][im]=r
            save(p,out)
            if index in (5,20) or index%50==0:
                same=sum(z['archive_bitwise'] for z in out['images'].values())
                log(f'CIRA seed43 {task.upper()} {index}/300 · 与 seed42 历史张量逐位相同 {same}/{index}。')
            if index==5:
                save(base/'smoke.json',[m for m in out['images'].values() if m['index']<=5])
            if index==20:
                arr=list(out['images'].values())
                # First five images include a separate seed42 archival check.
                if np.mean([z['seconds'] for z in arr[5:20]])>2*np.mean([z['seconds'] for z in arr[:5]]):
                    save(base/'timing_stop.json',dict(utc=utc(),done=index))
                    raise SystemExit(4)
        save(base/'generation_done.json',dict(n=300,seed=43,elapsed_sec=time.monotonic()-t0,
             archive_bitwise=sum(r['archive_bitwise'] for r in out['images'].values()),random_init=False))
    save(OUT/'generation_done.json',dict(utc=utc(),seed=43,n=600,config=asdict(cfg)))
    log('R1 CIRA seed43 图像生成完成，等待 FastV 推理与统计。')
if __name__=='__main__': main()

