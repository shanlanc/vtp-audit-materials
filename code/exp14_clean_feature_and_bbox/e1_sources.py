from pathlib import Path
import time,os,sys,json,hashlib,shutil,datetime
import numpy as np,torch
from types import SimpleNamespace
from assets import ROOT, cohorts
from infer import Resident, FrozenImages, gaussian, deterministic_seed
import exp7_gen_attacks as e7
import exp13b_gen_pgd_formal as gb
sys.path.insert(0,str(e7.SNAPSHOT))
from exp4_purification import VisionStudy
R=ROOT/'runs/exp14'
D=R/'e1'
def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def log(s):
    with (R/'PROGRESS.md').open('a') as f: print(s,file=f,flush=True)
    print(s,flush=True)
def space():
    if shutil.disk_usage(R).free < 5_000_000_000:
        log('STOP disk < 5 GB '+now())
        raise SystemExit(5)
def ph(x):
    return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
def clean_adapter(v):
    a=SimpleNamespace(processor=v.processor,device=v.device)
    a.pixels=lambda p:Resident.pixels(a,p)
    return a
def perturbed(v,img,x,task):
    cc={}
    for s in (16,32):
        cc[f'gauss_sigma{s}_cc']=gaussian(x,img+':exp14',s)
    if task=='pope':
        pg,_=e7.pgd_vision_attack(v,x,'pgd_vis_eps4',eps=e7.EPS4,steps=10,seed=e7.det_seed('pope_adv_pgd_vis_eps4',img))
    else:
        pg,_=gb.pgd_vis_attack(v.core.vision_tower,v.core.multi_modal_projector,v.mean,v.std,x,seed=gb.det_seed(img))
    cc['pgd_vis_eps4_cc']=pg
    return cc
def report(obj):
    (D/'smoke_generation.json').write_text(json.dumps(obj,indent=2)+'\n')
def main():
    space()
    v=VisionStudy("cuda:0")
    torch.use_deterministic_algorithms(True)
    v.core.requires_grad_(False)
    a=clean_adapter(v)
    bank=FrozenImages()
    data=cohorts()[1][:5]
    records=[]
    obj=dict(time=now(),rows=records,status='RUNNING',reference='Gaussian: Exp12 deterministic FrozenImages.read (no stored pixel tensor); PGD: Exp7 verified numpy archive')
    for item in data:
        space()
        im=item['image']
        def read(n): return bank.read(im,n,a,item['path'])
        x=v.pixels({'path':ROOT/item['path']}).detach().float().clamp(0,1)
        cc=read('cira_clean')
        torch.cuda.synchronize()
        start=time.monotonic()
        new=perturbed(v,im,cc,'pope')
        torch.cuda.synchronize()
        elapsed=time.monotonic()-start
        rec=dict(image=im,sec=elapsed,clean_cc_max=float((cc-x).abs().max()),clean_cc_mean=float((cc-x).abs().mean()),
                 hashes={n:ph(t) for n,t in new.items()},linf=float((new['pgd_vis_eps4_cc']-cc).abs().max()))
        for s in (16,32):
            # Reproduce the original seed and generation independently of FrozenImages.read.
            rng=np.random.Generator(np.random.PCG64(deterministic_seed(f'gauss:{s}:{im}')))
            z=(x+torch.from_numpy(rng.normal(0,s/255,tuple(x.shape)).astype('float32')).to(x.device)).clamp(0,1)
            rec[f'g{s}_bitwise']=ph(z)==ph(read(f'gauss_sigma{s}'))
        y,_=e7.pgd_vision_attack(v,x,'pgd_vis_eps4',eps=e7.EPS4,steps=10,seed=e7.det_seed('pope_adv_pgd_vis_eps4',im))
        ref=read('pgd_vis_eps4')
        diff=(y-ref).abs()
        rec.update(pgd_max=float(diff.max()),pgd_mean=float(diff.mean()),pgd_match=ph(y)==ph(ref),
                   pixel_range_ok=all(bool(t.isfinite().all() and t.min()>=0 and t.max()<=1) for t in new.values()))
        records.append(rec)
        print(im,{k:v for k,v in rec.items() if k!='hashes'},flush=True)
        report(obj)
        if not (rec['g16_bitwise'] and rec['g32_bitwise'] and rec['pixel_range_ok'] and rec['linf']<=4/255+1e-6): break
    ok=len(records)==5 and all(r['g16_bitwise'] and r['g32_bitwise'] and r['pgd_match'] and r['pixel_range_ok'] and r['linf']<=4/255+1e-6 for r in records)
    obj.update(status='PASS' if ok else 'STOP',peak_gpu=torch.cuda.max_memory_allocated(),mean_sec=float(np.mean([r['sec'] for r in records])))
    report(obj)
    log('\n## Gate 1B · 生成冒烟 '+obj['status']+' · '+now()+'\n\nGaussian 与原 FrozenImages 逐位核验，PGD 与归档张量逐位核验。任一失败停止；若 PGD 核验不一致则中止并人工复核。\n\n|image|G16|G32|PGD max|PGD mean|CC L∞|clean−cc max|秒|\n|---|---|---|---:|---:|---:|---:|---:|')
    for r in records: log('|{image}|{g16_bitwise}|{g32_bitwise}|{pgd_max:.10g}|{pgd_mean:.10g}|{linf:.10g}|{clean_cc_max:.10g}|{sec:.4f}|'.format(**r))
    if not ok: raise SystemExit(3)
if __name__=='__main__': main()

