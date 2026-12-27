from e1_replay import *
from stats_d import rd,boot,fmt,manifest,utc
from nullx import make,deterministic_seed
from collections import defaultdict
import math
D2=R/'spatial'
setups={b:make(24,b,20 if b==4 else 5) for b in (2,4,6,8)}
def sr(order,actual,name,img,qid):
    clean=order[:144]
    groups=setups[4]['PATCH_BLOCK']
    pick=[]
    counts=0.
    for rep in range(5):
        parts=[]
        rng=np.random.Generator(np.random.PCG64(deterministic_seed(f'exp14:Spatial-Rank:{rep}:{img}:{qid}:{name}')))
        for side,n in [(clean,'drop'),(order[144:],'add')]:
            for grp in np.array_split(side,4):
                for b in range(16):
                    opts=grp[groups[grp]==b]
                    take=(~np.isin(opts,actual) if n=='drop' else np.isin(opts,actual)).sum()
                    if rep==0: counts+=math.log2(math.comb(len(opts),int(take)))
                    if take:
                        s=rng.choice(opts,int(take),replace=False)
                        if n=='drop':parts.append((s,None))
                        else:parts.append((None,s))
        drop=np.concatenate([p for p,q in parts if p is not None]) if any(p is not None for p,q in parts) else []
        add=np.concatenate([q for p,q in parts if q is not None]) if any(q is not None for p,q in parts) else np.array([],dtype=clean.dtype)
        s=np.r_[clean[~np.isin(clean,drop)],add]
        assert len(s)==len(set(s))==144
        pick.append(s)
    return pick,counts
def evaluate():
    space()
    D2.mkdir(exist_ok=True)
    tasks=items()
    src=R/'e1/eval_exp12.sqlite'
    with ExitStack() as st,closing(sqlite3.connect(f'file:{src}?mode=ro',uri=True)) as old,closing(checkpoint(D2)) as db:
        setup(db)
        eng=Resident([q['text'] for q in tasks['pope'][0]['questions']],st)
        pgd_source=VisionStudy('cuda:0')
        pgd_source.core.requires_grad_(False)
        for task,group in tasks.items():
            rows=Rows(db,'spatial',task)
            bank=FrozenImages() if task=='pope' else GQAViews()
            names=('cira','gauss_sigma32_cc','pgd_vis_eps4_cc') if task=='pope' else ('cira',)
            for idx,it in enumerate(group,1):
                im=it['image']
                if rows.done(im):continue
                space()
                tt=time.monotonic()
                qids=[str(x['question_id']) for x in it['questions']]
                lay=eng.layout([q['text'] for q in it['questions']])
                clean=bank.read(im,'cira_clean',eng,it['path'])
                meta=json.loads(old.execute('select meta from checks where dataset=? and image=?',(task,im)).fetchone()[0])
                views={'cira':bank.read(im,'cira',eng,it['path'])}
                if task=='pope':
                    views.update({n:z for n,z in perturbed(pgd_source,im,clean,task).items() if n in names})
                assert all(meta['sha'][n]==ph(z) for n,z in views.items())
                with db, torch.inference_mode():
                    zc=eng.visual(clean)[0][1]
                    cp,cr=eng.prefix(lay,zc)
                    for name,px in views.items():
                        za=eng.visual(px)[0][1]
                        ap,ar=eng.prefix(lay,za)
                        maps=defaultdict(list); metrics=defaultdict(list)
                        for j,qid in enumerate(qids):
                            order=np.argsort(-cr[j].float().cpu().numpy(),kind='stable')
                            actual=np.argsort(-ar[j].float().cpu().numpy(),kind='stable')[:144]
                            oi=json.loads(old.execute("select rank from ranklog where dataset=? and item_key=? and condition='cira_clean'",(task,im+'|'+qid)).fetchone()[0])
                            assert np.array_equal(order,oi)
                            def push(n,r,s,l):
                                maps[f'{n}:{r}'].append(s)
                                overlap=np.isin(s,actual).sum()
                                metrics[f'{n}:{r}'].append(dict(jaccard=float(overlap/(288-overlap)),freedom_log2=l))
                            for b,sampler in setups.items():
                                picks,_=sampler['spatial_nulls'](order,actual,144,name if b==4 else f'{name}:grid{b}',im,qid)
                                for (_,r),s in picks.items():push('Grid'+str(b),r,s,None)
                            sp,log2=sr(order,actual,name,im,qid)
                            for r,s in enumerate(sp):push('Spatial-Rank',r,s,log2)
                        mats={n:np.stack(a) for n,a in maps.items()}
                        for arm,prefix in [('AA',ap),('AC',cp)]:
                            out=eval13.fastv_chunked(eng,lay,prefix,mats)
                            for n,sc in out.items():scores(rows,name,'fastv',f'{n}:{arm}',it,sc,metrics[n])
                    torch.cuda.synchronize()
                    db.execute('insert into checks values(?,?,?)',(task,im,json.dumps(dict(idx=idx,seconds=time.monotonic()-tt))))
                    rows.mark(im)
                ts=sorted([json.loads(s[0]) for s in db.execute('select meta from checks where dataset=?',(task,))],key=lambda s:s['idx'])
                t=[a['seconds'] for a in ts]
                save(D2/'progress.json',dict(task=task,done=idx,total=300,eta_h=(300-idx)*float(np.mean(t))/3600,utc=utc()))
                if idx in [5,20,100,200,300]:log(f'空间对照 {task} {idx}/300 · {utc()}')
                if idx==20 and np.mean(t)>2*np.mean(t[:5]):
                    save(D2/'timing_stop.json',rd(D2/'progress.json'))
                    raise SystemExit(4)
        db.execute('pragma wal_checkpoint(truncate)')
def report():
    def read(db,t,n,m,arm,stage):
        return {key:json.loads(s) for key,s in db.execute('select item_key,payload from units where stage=? and dataset=? and condition=? and method=? and defense=?',(stage,t,n,m,arm))}
    out={}
    lines=['## 空间粒度、排名匹配和随机抽样数 · 探索性','','|任务|条件|对照|U|图数|B|AA 超额|AC 超额|真实 Jaccard|自由度 log2|','|---|---|---|---:|---:|---:|---|---|---:|---:|']
    with closing(sqlite3.connect(f'file:{R}/e1/eval_exp12.sqlite?mode=ro',uri=True)) as h,closing(sqlite3.connect(f'file:{D2}/eval_exp12.sqlite?mode=ro',uri=True)) as db:
        for t,names in [('pope',('cira','gauss_sigma32_cc','pgd_vis_eps4_cc')),('gqa',('cira',))]:
            fc=read(h,t,'cira_clean','full','orig','e1')
            keys=sorted(fc)
            for n in names:
                def vals(db,cond,m,arm,stage,field='correct'):
                    a=read(db,t,cond,m,arm,stage)
                    assert a.keys()==fc.keys()
                    return np.array([a[k][field] for k in keys])
                fa=vals(h,n,'full','orig','e1')
                cc=vals(h,n,'fastv','CC','e1')
                aa=vals(h,n,'fastv','AA','e1')
                ac=vals(h,n,'fastv','AC','e1')
                u=cc.astype(bool)&np.array([fc[k]['correct'] for k in keys],bool)
                for label,b,r in [('2×2','Grid2',5),('4×4 · 5','Grid4',5),('4×4 · 10','Grid4',10),('4×4 · 20','Grid4',20),('6×6','Grid6',5),('8×8','Grid8',5),('Spatial-Rank','Spatial-Rank',5)]:
                    result={}
                    jac=[];free=[]
                    for arm,ref in [('AA',aa),('AC',ac)]:
                        vv=[]
                        for j in range(r):
                            a=read(db,t,n,'fastv',f'{b}:{j}:{arm}','spatial')
                            assert a.keys()==fc.keys()
                            vv.append([a[k]['correct'] for k in keys])
                            if arm=='AA':
                                jac.append([a[k]['jaccard'] for k in keys])
                                if b=='Spatial-Rank':free.append([a[k]['freedom_log2'] for k in keys])
                        result[arm]=(np.mean(vv,axis=0)-ref)*(fa if arm=='AA' else 1)
                    zz=boot(keys,u,result); pp=zz['AA']
                    j=float(np.array(jac)[:,u].mean())
                    f=float(np.array(free)[:,u].mean()) if free else None
                    if label=='4×4 · 5':
                        for arm in ('AC','AA'):
                            orig=np.mean([vals(h,n,'fastv',f'Null-Spatial:{rep}:{arm}','e1') for rep in range(5)],axis=0)
                            orig=(orig-(aa if arm=='AA' else ac))*(fa if arm=='AA' else 1)
                            assert np.array_equal(orig,result[arm])
                    out['|'.join([t,n,label])]=dict(stats=zz,jaccard=j,freedom_log2=f)
                    lines.append(f"|{t}|{n}|{label}|{pp['U']}|{pp['n_images']}|{pp['valid']}|{fmt(zz['AA'])}|{fmt(zz['AC'])}|{j:.3f}|{f if f is not None else '—'}|")
    save(D2/'metrics_spatial.json',out)
    save(D2/'REPORT_spatial.md','\n'.join(lines)+'\n')
    log('\n'.join(lines))
    manifest(D2,[D2/f for f in ['metrics_spatial.json','REPORT_spatial.md','eval_exp12.sqlite']]+[R/'e1/eval_exp12.sqlite'])
if __name__=='__main__':
    evaluate()
    report()

