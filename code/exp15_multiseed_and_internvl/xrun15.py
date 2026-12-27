import time

from xcore15 import *
from replay import Rows,scores
import numpy as np
def init_checks(db):
    db.execute('CREATE TABLE IF NOT EXISTS audit_images(image TEXT PRIMARY KEY, audit TEXT NOT NULL) WITHOUT ROWID')
    db.execute('CREATE TABLE IF NOT EXISTS frozen_rgb(image TEXT, condition TEXT, shape TEXT, sha256 TEXT, zlib_float32 BLOB, PRIMARY KEY(image,condition)) WITHOUT ROWID')
    db.commit()
def record_float(db,im,cond,px):
    import zlib
    arr=px.detach().cpu().float().contiguous().numpy()
    data=arr.tobytes()
    h=hashlib.sha256(data).hexdigest()
    db.execute('insert into frozen_rgb values(?,?,?,?,?)',(im,cond,json.dumps(list(arr.shape)),h,zlib.compress(data,3)))
    return h
def eval_image(e,it,db=None,rows=None):
    disk()
    t0=time.monotonic()
    im=it['image']; x=pixels(it); l=e.layout(it)
    with torch.inference_mode():
        c=e.base(l,x)
        if rows:
            scores(rows,'clean','full','orig',it,c[2])
            scores(rows,'clean','fastv','orig',it,e.score(l,c[0],{'base':c[1][:,:64]})['base'])
    meta={'image':im,'linf':{},'hashes':{'clean':pixhash(x)}}
    if db:record_float(db,im,'clean',x)
    for n,adv in make_views(e,x,it):
        disk()
        gate(bool(adv.isfinite().all() and adv.min()>=0 and adv.max()<=1),'invalid pixels')
        linf=float((x-adv).abs().max())
        meta['linf'][n]=linf
        if n in TAGS[-2:]:gate(linf<=EPS+1e-6,'L∞ exceeded')
        meta['hashes'][n]=record_float(db,im,n,adv) if db else pixhash(adv)
        with torch.inference_mode():
            a=e.base(l,adv)
            res,info=eval_arms(e,it,l,c,a,n)
            if rows:
                scores(rows,n,'full','orig',it,a[2])
                for arm,arr in res.items():scores(rows,n,'fastv',arm,it,arr,info)
            del a,res,info
    torch.cuda.synchronize()
    meta.update(seconds=time.monotonic()-t0,peak_gib=torch.cuda.max_memory_allocated()/2**30)
    return meta
def pilot_gates(e,pilot):
    diagnostics(e,pilot)
    rec=[]
    with torch.inference_mode():
        for it in pilot:
            l=e.layout(it); _,r,f=e.base(l,pixels(it))
            h=e.prefix(l,e.feat(pixels(it)))[0]
            fast=e.score(l,h,{'fastv':r[:,:64]})['fastv']
            y=np.array([q['label']=='yes' for q in it['questions']])
            rec.append(dict(image=it['image'],n=len(y),full=int(((f[:,0]>f[:,1])==y).sum()),fast=int(((fast[:,0]>fast[:,1])==y).sum())))
    n=sum(r['n'] for r in rec)
    full=sum(r['full'] for r in rec)/n
    fast=sum(r['fast'] for r in rec)/n
    result=dict(rows=rec,pilot_acc=full,fastv_acc=fast,n=n,images=len(rec),smoke=[])
    save(X/'test2c.json',result)
    gate(full>=.75,'clean pilot below 75%')
    for idx,it in enumerate(pilot[:10]):
        t0=time.monotonic()
        xx=pixels(it)
        if idx<5:
            r=eval_image(e,it)
        else:
            measured={}
            for name,v in make_views(e,xx,it):
                norm=float((xx-v).abs().max())
                if name in TAGS[-2:]:gate(norm<=EPS+1e-6,'pilot L∞ exceeded')
                measured[name]=norm
            r=dict(image=it['image'],seconds=time.monotonic()-t0,linf=measured)
        result['smoke'].append(r)
        save(X/'test2c.json',result)
        print(utc(),'pilot',idx+1,r['seconds'],flush=True)
    result['eta_h']=np.mean([r['seconds'] for r in result['smoke'][:5]])*300/3600
    result['peak_gib']=torch.cuda.max_memory_allocated()/2**30
    save(X/'test2c.json',result)
    save(X/'pilot_done.json',dict(utc=utc(),eta_h=result['eta_h']))
    log(f"X″ Gate 2C · {utc()} · pilot {full:.2%}, FastV {fast:.2%}, {n} 题 / {len(rec)} 图，预计 {result['eta_h']:.2f} GPU h。")
def main():
    guard()
    assert sha(E/'PREREG_exp15_v1.0.md')==(R/'PREREG_exp15_v1.0.sha256').read_text().split()[0]
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    task=cohort()['pope']
    gate(len(task)==300,'formal image count')
    gate(sum(len(i['questions']) for i in task)==1800,'formal item count')
    for filename, digest0 in rd(X/'model.json')['sha256'].items():
        guard()
        gate(sha(M/filename)==digest0,'pinned model hash mismatch: '+filename)
    e=Model()
    if not (X/'pilot_done.json').exists():pilot_gates(e,rd(X/'pilot.json'))
    p=rd(X/'pilot_done.json')
    with closing(checkpoint(X)) as db:
        init_checks(db)
        rows=Rows(db,'x2','pope')
        for idx,im in enumerate(task,1):
            if rows.done(im['image']):continue
            with db:
                r=eval_image(e,im,db,rows)
                db.execute('insert into audit_images values(?,?)',(im['image'],json.dumps(r)))
                rows.mark(im['image'])
            ts=[json.loads(s[0])['seconds'] for s in db.execute('select audit from audit_images')]
            est=np.mean(ts)*300/3600
            save(X/'progress.json',dict(utc=utc(),done=idx,total=300,estimated_total_h=float(est),peak_gib=r['peak_gib']))
            if idx%10==0:print(utc(),idx,est,flush=True)
            if idx==20 and est>2*p['eta_h']:
                save(X/'timing_stop.json',rd(X/'progress.json'))
                log('X″ 20 图耗时超过冒烟 2 倍，暂停。');raise SystemExit(4)
        assert db.execute('select count(*) from units').fetchone()[0]==1800*(2+35*len(TAGS))
        assert db.execute('select count(*) from frozen_rgb').fetchone()[0]==300*(1+len(TAGS))
        db.execute('pragma wal_checkpoint(truncate)')
    save(X/'generation_done.json',dict(utc=utc(),status='DONE',model=rd(X/'model.json')))
if __name__=='__main__':
    try:
        main()
    except (GateError,torch.OutOfMemoryError) as e:
        stage='2D' if (X/'pilot_done.json').is_file() else ('2C' if (X/'test2c.json').is_file() else '2B')
        save(X/'status.json',dict(utc=utc(),status='FAILED',gate=stage,detail=str(e)))
        log(f'X″ {stage} FAILED · {utc()} · {e}')
        if stage=='2D':raise
        raise SystemExit(23)

