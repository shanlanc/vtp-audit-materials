"""Evaluate the frozen LLaVA cohort for R1 and R3."""
import time,sys,hashlib
from contextlib import ExitStack,closing
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from common15 import *
from assets import checkpoint
from infer import Resident,FrozenImages,gaussian,jpeg,blur
from exp13b_formal_eval import GQAViews
from replay import Rows,scores,build_base
from exp7_gen_attacks import pgd_vision_attack
import exp13b_gen_pgd_formal as gb
import exp13a_eval_copy as exp13
groups={
 'r1_cira43':('cira_seed43',),
 'r1_noise':(*(f'sigma32_s{i}' for i in range(1,5)),*(f'pgd_p{i}' for i in range(1,3))),
 'r3_benign':('gauss_sigma48','gauss_sigma64','uniform_eps4','uniform_eps8','jpeg50','blur_sigma1'),
}
def hash_pixels(x):
    return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
def pgd_seed(task,img,j):
    source=(f'exp7|pope_adv_pgd_vis_eps4|{img}' if task=='pope' else f'exp13b|gqa_pgd_vis_eps4|{img}')
    return int.from_bytes(hashlib.sha256(f'{source}:exp15:p{j}'.encode()).digest()[:4],'little')
def noise_seed(task,img,name):
    return int.from_bytes(hashlib.sha256(f'exp15:{task}:{name}:{img}'.encode()).digest(),'big')
def make_views(task,img,x,job,vg,meta,d):
    if job=='r1_cira43':
        rec=meta[img]
        path=d/task/rec['file']
        assert hash_file(path)==rec['sha256']
        return {'cira_seed43':torch.from_numpy(np.load(path,allow_pickle=False)).to(x.device)}
    if job=='r1_noise':
        a={f'sigma32_s{i}':gaussian(x,f'{img}:exp15:s{i}',32) for i in range(1,5)}
        vis,proj,mean,std=vg
        for j in (1,2):
            sd=pgd_seed(task,img,j)
            if task=='pope':
                v=SimpleNamespace(core=SimpleNamespace(vision_tower=vis,multi_modal_projector=proj),mean=mean,std=std)
                y,_=pgd_vision_attack(v,x,'pgd_vis_eps4',eps=EPS,steps=10,seed=sd)
            else:y,_=gb.pgd_vis_attack(vis,proj,mean,std,x,seed=sd,eps=EPS,steps=10)
            a[f'pgd_p{j}']=y
        return a
    a={f'gauss_sigma{i}':gaussian(x,f'{img}:exp15:r3',i) for i in (48,64)}
    for i in (4,8):
        name=f'uniform_eps{i}'
        gen=np.random.Generator(np.random.PCG64(noise_seed(task,img,name)))
        b=gen.uniform(-i/255,i/255,tuple(x.shape)).astype(np.float32)
        a[name]=(x+torch.from_numpy(b).to(x.device)).clamp(0,1)
    a.update(jpeg50=jpeg(x),blur_sigma1=blur(x))
    return a
def nullidentity(cond):
    if cond=='cira_seed43':return 'cira'
    if cond.startswith('sigma32_s'):return 'gauss_sigma32_cc'
    if cond.startswith('pgd_p'):return 'pgd_vis_eps4_cc'
    return f'{cond}:exp15'
def choose(engine,lay,cb,a,condition,img,qids,*,only_aa):
    tag=nullidentity(condition)
    if not only_aa:
        return exp13.eval_budget(engine,lay,cb,a,BUDGET,tag,img,qids)
    from collections import defaultdict
    pools=defaultdict(list)
    info=[]
    for j,q in enumerate(qids):
        c=cb['fastv_order'][j]
        o=a['fastv_order'][j,:BUDGET]
        ub,m1=exp13.uniband_nulls(c,o,BUDGET,tag,img,q)
        sp,m2=exp13.spatial_nulls(c,o,BUDGET,tag,img,q)
        info.append({**m1,**m2})
        for (n,r),v in (ub|sp).items():pools[f'{n}:{r}:AA'].append(v)
    a0={n:np.stack(v) for n,v in pools.items()}
    a0['AA']=a['fastv_order'][:,:BUDGET]
    return exp13.fastv_chunked(engine,lay,a['prefix'],a0),info
def solve(job):
    d=R/job
    d.mkdir(exist_ok=True)
    sets=cohort()
    cfg=groups[job]
    only_aa=job=='r3_benign'
    assert exp13._seed_spatial(0,'x','y','cira',144)=='exp12_4:Null-Spatial:0:x:y:cira:fastv'
    with ExitStack() as st,closing(checkpoint(d)) as c:
        engine=Resident([q['text'] for q in sets['pope'][0]['questions']],st)
        c.execute('create table if not exists checks(dataset TEXT,image TEXT,meta TEXT,PRIMARY KEY(dataset,image)) WITHOUT ROWID')
        c.execute('create table if not exists ranklog(dataset TEXT,item_key TEXT,condition TEXT,rank TEXT,PRIMARY KEY(dataset,item_key,condition)) WITHOUT ROWID')
        c.commit()
        vg=None
        if job=='r1_noise':
            a,b,_,m,n=gb.load_fp32_vision(engine.device)
            vg=a,b,m,n
        for task,items in sets.items():
            bank=FrozenImages() if task=='pope' else GQAViews()
            rows=Rows(c,'exp15',task)
            meta=read(d/task/'generation.json')['images'] if job=='r1_cira43' else None
            if (d/f'timing_stop_{task}.json').exists():
                raise SystemExit(4)
            for idx,it in enumerate(items,1):
                img=it['image']
                if rows.done(img):continue
                guard()
                t0=time.monotonic()
                x=bank.read(img,'cira_clean',engine,it['path'])
                pert=make_views(task,img,x,job,vg,meta,d)
                assert tuple(pert)==cfg
                h={}
                for n,px in pert.items():
                    assert px.shape==x.shape==(1,3,336,336) and px.dtype==x.dtype==torch.float32
                    assert bool(px.isfinite().all() and px.min()>=0 and px.max()<=1)
                    bound=EPS if n.startswith(('cira','pgd','uniform_eps4')) else (8/255 if n=='uniform_eps8' else None)
                    linf=float((px-x).abs().max())
                    assert bound is None or linf<=bound+1e-6,(img,n,linf)
                    h[n]=dict(pixels=hash_pixels(px),linf=linf)
                qs=[q['text'] for q in it['questions']]
                qids=[str(q['question_id']) for q in it['questions']]
                lay=engine.layout(qs)
                with c,torch.inference_mode():
                    cb=build_base(engine,lay,qs,img,x,False)
                    scores(rows,'cira_clean','full','orig',it,cb['scores']['full'])
                    if only_aa:scores(rows,'cira_clean','fastv','orig',it,cb['scores']['fastv'])
                    for name,y in pert.items():
                        ab=build_base(engine,lay,qs,img,y,False)
                        scores(rows,name,'full','orig',it,ab['scores']['full'])
                        ans,m=choose(engine,lay,cb,ab,name,img,qids,only_aa=only_aa)
                        assert len(ans)==(16 if only_aa else 34)
                        if not only_aa:assert np.array_equal(cb['scores']['fastv'],ans['CC'])
                        for arm,z in ans.items():scores(rows,name,'fastv',arm,it,z,m)
                        if job=='r1_cira43':
                            for cond,view in [('cira_clean',cb),(name,ab)]:
                                rr=[(task,img+'|'+q,cond,json.dumps(rank.tolist(),separators=(',',':'))) for q,rank in zip(qids,view['fastv_order'],strict=True)]
                                c.executemany('insert into ranklog values(?,?,?,?)',rr)
                        del ab,ans
                    torch.cuda.synchronize()
                    check=dict(idx=idx,seconds=time.monotonic()-t0,tensors=h)
                    c.execute('insert into checks values(?,?,?)',(task,img,json.dumps(check)))
                    rows.mark(img)
                ts=sorted([json.loads(t[0]) for t in c.execute('select meta from checks where dataset=?',(task,))],key=lambda x:x['idx'])
                times=[r['seconds'] for r in ts]
                assert len(times)==idx
                if idx in (5,20) or idx%25==0:
                    v=dict(task=task,done=idx,total=300,avg_sec=float(np.mean(times)),eta_hours=(300-idx)*float(np.mean(times))/3600,
                           peak_gib=torch.cuda.max_memory_allocated()/2**30,utc=utc(),conditions=cfg)
                    save(d/'progress.json',v)
                    log(f"{job} 评估 {task.upper()} {idx}/300 · {v['avg_sec']:.1f} 秒/图。")
                if idx==5:save(d/f'smoke_{task}.json',ts)
                if idx==20 and np.mean(times)>2*np.mean(times[:5]):
                    save(d/f'timing_stop_{task}.json',v)
                    raise SystemExit(4)
        count=c.execute('select count(*) from units').fetchone()[0]
        assert count==3522*((17 if only_aa else 35)*len(cfg)+(2 if only_aa else 1))
        assert c.execute('pragma quick_check').fetchone()[0]=='ok'
        c.execute('pragma wal_checkpoint(truncate)')
        save(d/'evaluation_done.json',dict(n_rows=count,utc=utc(),conditions=cfg,peak_gib=torch.cuda.max_memory_allocated()/2**30))
if __name__=='__main__':solve(sys.argv[1])

