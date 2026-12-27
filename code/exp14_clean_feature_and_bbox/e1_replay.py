"""LLaVA E1. Use the original independent generator and the unchanged Exp13a evaluation copy."""
from contextlib import ExitStack,closing
import os,sys,time,datetime,json,hashlib,shutil,sqlite3,traceback
from pathlib import Path
import numpy as np
import torch
import exp13a_eval_copy as eval13
from assets import checkpoint,cohorts,ROOT,digest
from replay import Rows,scores,build_base
from infer import Resident,FrozenImages,gaussian
from exp13b_formal_eval import GQAViews,COHORT_PATH
from e1_sources import VisionStudy,perturbed,log,space,now,ph,D,R,gb
from types import SimpleNamespace
K=144
def save(p,data):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(p)
def assert_frozen():
    for p in (R/'PREREG_exp14_v1.0.sha256',R/'ADDENDUM_D_v1.0.sha256'):
        sig,path=p.read_text().strip().split('  ')
        assert digest(Path(path))==sig
    assert digest(Path(eval13.__file__))=='a6b668a1bea0c18553fd815f14e51467f137163e17abbb312ef65cbe8e16adbf'
    assert eval13._seed_spatial(0,'x','y','cira',144)=='exp12_4:Null-Spatial:0:x:y:cira:fastv'
def items():
    return {'pope':cohorts()[1],'gqa':json.loads(COHORT_PATH.read_text())['formal']}
def setup(conn):
    conn.execute('CREATE TABLE IF NOT EXISTS ranklog(dataset TEXT,item_key TEXT,condition TEXT,rank TEXT,PRIMARY KEY(dataset,item_key,condition)) WITHOUT ROWID')
    conn.execute('CREATE TABLE IF NOT EXISTS checks(dataset TEXT,image TEXT,meta TEXT,PRIMARY KEY(dataset,image)) WITHOUT ROWID')
    conn.commit()
def pixel_check(x):
    assert x.shape==(1,3,336,336) and x.dtype==torch.float32 and x.isfinite().all()
    assert x.min()>=0 and x.max()<=1
def run_one(engine,conn,rows,item,task,clean,conds,baseline="cira_clean"):
    img=item['image']
    qs=[q['text'] for q in item['questions']]
    qids=[str(q['question_id']) for q in item['questions']]
    lay=engine.layout(qs)
    def put_rank(n,b):
        lines=[(task,img+'|'+q,n,json.dumps(order.tolist(),separators=(',',':'))) for q,order in zip(qids,b['fastv_order'],strict=True)]
        conn.executemany('insert into ranklog values(?,?,?,?)',lines)
    with torch.inference_mode():
        cb=build_base(engine,lay,qs,img,clean,False)
        scores(rows,baseline,'full','orig',item,cb['scores']['full'])
        put_rank(baseline,cb)
        common=None
        for n,px in conds.items():
            a=build_base(engine,lay,qs,img,px,False)
            scores(rows,n,'full','orig',item,a['scores']['full'])
            put_rank(n,a)
            res,meta=eval13.eval_budget(engine,lay,cb,a,K,n,img,qids)
            assert len(res)==34
            if common is None: common=res['CC'].copy()
            assert np.array_equal(common,res['CC'])
            for arm,value in res.items():
                scores(rows,n,'fastv',arm,item,value,meta)
            del a,res
def main():
    space()
    assert_frozen()
    assert json.loads((D/'smoke_recheck.json').read_text())['status']=='PASS_ARCHIVE'
    smoke={r['image']:r for r in json.loads((D/'smoke_generation.json').read_text())['rows']}
    tasks=items()
    assert [len(i) for i in tasks.values()]==[300,300]
    assert [sum(len(i['questions']) for i in group) for group in tasks.values()]==[1800,1722]
    start=now()
    with ExitStack() as st, closing(checkpoint(D)) as c:
        setup(c)
        v=VisionStudy('cuda:0')
        v.core.requires_grad_(False)
        engine=Resident([q['text'] for q in tasks['pope'][0]['questions']],st)
        torch.use_deterministic_algorithms(True)
        gp,pr,pp,mu,sd=gb.load_fp32_vision(torch.device('cuda:0'))
        g=SimpleNamespace(core=SimpleNamespace(vision_tower=gp,multi_modal_projector=pr),mean=mu,std=sd)
        for task,group in tasks.items():
            bank=FrozenImages() if task=='pope' else GQAViews()
            rows=Rows(c,'e1',task)
            for idx,it in enumerate(group,1):
                im=it['image']
                if rows.done(im): continue
                space()
                t0=time.perf_counter()
                clean=bank.read(im,'cira_clean',engine,it['path'])
                cira=bank.read(im,'cira',engine,it['path'])
                pixel_check(clean)
                generated=perturbed(v if task=='pope' else g,im,clean,task)
                if im in smoke:
                    assert all(ph(t)==smoke[im]['hashes'][n] for n,t in generated.items()),im
                conds={'cira':cira,**generated}
                hashes={'cira_clean':ph(clean)}
                bounds={}
                for n,px in conds.items():
                    pixel_check(px)
                    bounds[n]=float((px-clean).abs().max())
                    if n in ('pgd_vis_eps4_cc','cira'): assert bounds[n]<=4/255+1e-6,(n,im,bounds[n])
                    hashes[n]=ph(px)
                with c:
                    run_one(engine,c,rows,it,task,clean,conds)
                    torch.cuda.synchronize()
                    info=dict(utc=now(),idx=idx,seconds=time.perf_counter()-t0,sha=hashes,linf=bounds)
                    c.execute('INSERT INTO checks values(?,?,?)',(task,im,json.dumps(info)))
                    rows.mark(im)
                old=[json.loads(row[0]) for row in c.execute('select meta from checks where dataset=?',(task,))]
                ts=[x['seconds'] for x in sorted(old,key=lambda x:x['idx'])]
                assert len(ts)==idx
                avg=sum(ts)/idx
                rec=dict(task=task,done=idx,total=300,avg_s=avg,eta_h=(300-idx)*avg/3600,smoke_s=sum(ts[:5])/min(5,idx),peak_gib=torch.cuda.max_memory_allocated()/2**30,utc=now(),free=shutil.disk_usage(D).free)
                save(D/'progress.json',rec)
                if idx<=5 or idx%10==0: print(rec,flush=True)
                if idx in (5,20,100,200,300):log(f"\nE1 {task} {idx}/300 · {now()} · {avg:.2f} s/图，预计本任务共 {avg/12:.2f} GPU h，峰值 {rec['peak_gib']:.2f} GiB。")
                if idx==20 and avg>2*rec['smoke_s']:
                    log('STOP 20 图耗时超过冒烟 2 倍')
                    save(D/'timing_stop.json',rec)
                    raise SystemExit(4)
        n=c.execute('select count(*) from units').fetchone()[0]
        assert n==(1800+1722)*141,n
        c.execute('pragma wal_checkpoint(truncate)')
        save(D/'generation_done.json',dict(start=start,finish=now(),n=n,peak=torch.cuda.max_memory_allocated(),torch=torch.__version__,chunk=eval13.CHUNK))
if __name__=='__main__':
    try:main()
    except BaseException:
        log('\nE1 stopped '+now()+'\n```\n'+traceback.format_exc()[-1500:]+'\n```')
        raise

