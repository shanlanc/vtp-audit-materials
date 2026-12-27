"""Exp14 Gate 1A. Frozen CPU replay, no model execution."""
import os, sqlite3, json, sys, hashlib, datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / 'runs'
OUT = R/'exp14/e2'
SRC = ['exp12_20261203T170814Z','exp12_4_null_spatial_300','exp13a_null_spatial_budget','exp13b_gqa']
DB = [R/s/'eval_exp12.sqlite' for s in SRC]
REF = [R/SRC[2]/'metrics_exp13a.json', R/SRC[3]/'metrics_exp13b.json']
STAGE = ['stage1','null_spatial','exp13a','exp13b']
COND = {'cira':'CIRA','pgd_vis_eps4':'PGD4','gauss_sigma16':'σ16','gauss_sigma32':'σ32'}
B, SEED, REPS = 1000, 42, 5
NAMES = ('Uniform','Band','Spatial')
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):
            h.update(block)
    return h.hexdigest()
def hashes(p):
    return {s.split('  ',1)[1]:s.split('  ',1)[0] for s in p.read_text().splitlines()}
def save(p, obj):
    with (OUT/p).open('x',encoding='utf-8') as f:
        f.write(obj if isinstance(obj,str) else json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def load(i,task,condition,method,arm):
    rows=cn[i].execute('SELECT item_key,payload FROM units WHERE stage=? AND dataset=? AND condition=? AND method=? AND defense=? ORDER BY item_key',
                       (STAGE[i],task,condition,method,arm))
    result={}
    for key,s in rows:
        a=json.loads(s)
        assert key==str(a['image_id'])+'|'+str(a['question_id']) and a['correct'] in (0,1)
        result[key]=(a['correct'],a['label'])
    return result
def stats(x,mask,inv,draws):
    # Integer units of 1/5 until division, so exact ties count toward b.
    idx=inv[mask]
    n=draws.shape[1]
    cnt=np.bincount(idx,minlength=n)
    sm=np.bincount(idx,weights=x[mask],minlength=n)
    den=cnt[draws].sum(1)
    num=sm[draws].sum(1)
    assert (den>0).all()
    v=num*20.0/den
    lo,hi=np.percentile(v,[2.5,97.5])
    b=int((num<=0).sum())
    return dict(est=float(sm.sum()*20/len(idx)),lo=float(lo),hi=float(hi),b=b,b_over_B=b/B,p=(b+1)/(B+1),
                valid=len(v),n_items=len(idx),n_images=int((cnt>0).sum()),U=len(idx)),v

def fmt(m):
    return f"{m['est']:+.2f} [{m['lo']:.2f}, {m['hi']:.2f}]"
def defense_md(inv):
    lines=['### defense 全库行数','', 'A、B、C、D 分别对应 '+ '、'.join('`'+s+'`' for s in SRC)+'。r=0…4，AA/AC 分别展开，每个取值的行数如下。横线表示该库没有此取值。','',
           '|defense|A|B|C|D|','|---|---:|---:|---:|---:|']
    groups=[(s,[s]) for s in ['AA','AC','CA','CC','orig','both-jp50','feat-jp50','sel-jp50','w1']]
    for n in NAMES:
        groups.append(('Null-'+n+':r:{AA,AC}',[f'Null-{n}:{r}:{a}' for r in range(5) for a in ('AA','AC')]))
    assert {a for d in inv.values() for a in d}=={a for _,arms in groups for a in arms}
    for desc,arms in groups:
        vals=[]
        for d in inv.values():
            counts={d.get(a,0) for a in arms}
            assert len(counts)==1
            vals.append(str(counts.pop() or '—'))
        lines.append('|'+desc+'|'+'|'.join(vals)+'|')
    return lines

before=hashes(OUT.parent/'frozen_before.sha256')
prereg=ROOT/'exp14/PREREG_exp14_v1.0.md'
assert digest(prereg)=='65aa93cf77bbdad13fe52f48ca011978ceaaf34494c65131bf381774eb4a27d8'
weights=hashes(OUT/'weights.sha256')
assert len(weights)==5
for p in DB+REF:
    assert before[str(p)]==digest(p)
refs=[json.loads(p.read_text())['cells'] for p in REF]
cn=[]
for path in DB:
    wal=Path(str(path)+'-wal')
    assert not wal.exists() or not wal.stat().st_size
    # Frozen, zero WAL. immutable additionally avoids writes to sidecar files.
    c=sqlite3.connect(f'file:{path}?mode=ro&immutable=1',uri=True)
    c.execute('PRAGMA query_only=ON')
    cn.append(c)
inventory={s:dict(c.execute('select defense,count(*) from units group by defense order by defense')) for s,c in zip(SRC,cn)}
schema={c.execute("select sql from sqlite_master where name='units'").fetchone()[0] for c in cn}
assert len(schema)==1
outdb=OUT/'eval_exp14_e2.sqlite'
assert not outdb.exists()
db=sqlite3.connect(outdb)
db.execute(schema.pop())
cells=[]; missing=[]; checked=0
md=['## REPORT_e2.md','',*defense_md(inventory),'','### FastV 配对结果','',
    '单位为百分点，方括号为 95% CI。每行按图像聚类重采样 1000 次，seed=42。U 为分析题数，图为 U 中图像数。b 按 AC、交互的顺序给出。每项的 b/B=b/1000，单侧 p=(b+1)/1001，详见 metrics_e2.json。','',
    'AC 在干净特征上计算。AA 沿用原文 Excess CSFR，交互为 AA−AC。两者使用同一组抽样。CIRA 用 cira_clean，其余用 clean。仅 k=144 的 CIRA Spatial AC 属于确认性检验，族 E 待 E1 后统一校正。']
for i,k in ((0,144),(2,96),(2,64),(3,144)):
    gqa=i==3
    task='gqa' if gqa else 'pope'
    method='fastv' if k==144 else 'fastv_k'+str(k)
    n_total=1722 if gqa else 1800
    md+=['',f'**{task.upper()} · k={k} · {n_total} 题 / 300 图**','',
        '|条件|Null|U|图|ExcessAC|Interaction|b|','|---|---|---:|---:|---|---|---:|']
    for cond,label in COND.items():
        base='cira_clean' if cond=='cira' else 'clean'
        fc=load(i,task,base,'full','orig')
        keys=list(fc)
        assert len(keys)==n_total
        imgs=np.array([key.split('|')[0] for key in keys])
        assert len(np.unique(imgs))==300
        def vec(j,cd,m,arm):
            a=load(j,task,cd,m,arm)
            if a.keys()!=fc.keys():
                raise KeyError((SRC[j],cd,m,arm,len(fc.keys()-a.keys()),len(a.keys()-fc.keys())))
            assert all(a[key][1]==fc[key][1] for key in keys)
            return np.array([a[key][0] for key in keys],dtype=np.int64)
        cc=vec(i,cond,method,'CC')
        u=np.array([fc[key][0] for key in keys],bool)&(cc==1)
        fa=vec(i,cond,'full','orig')
        aa=vec(i,cond,method,'AA')
        csf=int((u*fa*(1-aa)).sum())
        # Keep Exp13a's U-image resampling for POPE and Exp13b's formal-image resampling for GQA.
        cluster_set=np.unique(imgs if gqa else imgs[u])
        inv=np.searchsorted(cluster_set,imgs)
        draws=np.random.default_rng(SEED).integers(0,len(cluster_set),size=(B,len(cluster_set)))
        ref=refs[int(gqa)][cond+('|fastv' if gqa else '|k'+str(k))]
        assert u.sum()==ref['U_items' if gqa else 'U']
        for name in NAMES:
            j=1 if i==0 and name=='Spatial' else i
            errors=[]
            def safe(j,arm):
                try: return vec(j,cond,method,arm)
                except KeyError as e: errors.append(str(e))
            ac=safe(i,'AC')
            arms={a:[safe(j,f'Null-{name}:{r}:{a}') for r in range(REPS)] for a in ['AA','AC']}
            if errors:
                missing.append([task,k,cond,name,errors])
                continue
            ac5=np.sum(arms['AC'],0)-5*ac
            aa5=fa*(np.sum(arms['AA'],0)-5*aa)
            int5=aa5-ac5
            ma,a=stats(ac5,u,inv,draws)
            mb,b=stats(aa5,u,inv,draws)
            mi,d=stats(int5,u,inv,draws)
            np.testing.assert_allclose(d,b-a,rtol=0,atol=1e-12)
            old=ref['nulls'][name.lower()]['excess_CSFR'] if gqa else ref['excess_'+name.lower()]
            for field in ['est','lo','hi','valid','n_images','n_items']:
                assert abs(old[field]-mb[field])<0.000051,(task,k,cond,name,field,old[field],mb[field])
            checked+=1
            row=dict(task=task,k=k,condition=cond,null=name,baseline=base,n_items_total=len(keys),n_images_total=300,
                     U=ma['U'],n_items=ma['n_items'],n_images=ma['n_images'],valid=B,csf=csf,
                     low_power=ma['U']<900 or csf<30,bootstrap_frame_images=len(cluster_set),
                     confirmatory_E2=(k==144 and cond=='cira' and name=='Spatial'),
                     ExcessAC=ma,ExcessAA=mb,Interaction=mi)
            cells.append(row)
            flag='*' if row['low_power'] else ''
            md.append(f"|{label}|{name}|{ma['U']}{flag}|{ma['n_images']}|{fmt(ma)}|{fmt(mi)}|{ma['b']}/{mi['b']}|")
            def records():
                for t,key in enumerate(keys):
                    payload=dict(image_id=str(imgs[t]),question_id=key.split('|',1)[1],label=fc[key][1],eligible=bool(u[t]),
                                 fc=int(fc[key][0]),fa=int(fa[t]),cc=int(cc[t]),ac=int(ac[t]),aa=int(aa[t]),
                                 null_ac=[int(v[t]) for v in arms['AC']],null_aa=[int(v[t]) for v in arms['AA']],
                                 ac5=int(ac5[t]),aa5=int(aa5[t]),interaction5=int(int5[t]))
                    yield ('exp14_e2',task,cond,f'fastv_k{k}','Null-'+name,key,json.dumps(payload,separators=(',',':')))
            db.executemany('INSERT INTO units VALUES(?,?,?,?,?,?,?)',records())
    db.commit()
assert len(cells)+len(missing)==48
assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
units=db.execute('SELECT count(*) FROM units').fetchone()[0]
assert units==sum(c['n_items_total'] for c in cells)
db.close()
for c in cn: c.close()
assert all(before[str(p)]==digest(p) for p in DB+REF)
low=sum(c['low_power'] for c in cells)
md+=['',f"缺失清单：{missing or '无'}。有效组合 {checked}/48，AA 点估计和区间均与历史记录一致。检验力不足 {low} 格（U<900 或 CSF<30，以 * 标注）。"]
save('REPORT_e2.md','\n'.join(md)+'\n')
save('metrics_e2.json',dict(seed=SEED,B=B,draws_per_null=5,unit='pp',cells=cells,missing=missing,
    holm='Family E pending E1',defense_counts=inventory,matched_AA=checked))
save('defense_counts.tsv','defense\t'+'\t'.join(SRC)+'\n'+''.join(a+'\t'+'\t'.join(str(i.get(a,0)) for i in inventory.values())+'\n' for a in sorted({a for i in inventory.values() for a in i})))
save('manifest.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),stage='Gate 1A',python=sys.version,
    numpy=np.__version__,sqlite=sqlite3.sqlite_version,execution='CPU only, no model invocation',units=units,
    script_sha256={str(Path(__file__).resolve()):digest(Path(__file__))},
    protocol_sha256={str(prereg):digest(prereg)},inputs_sha256={str(p):before[str(p)] for p in DB+REF},
    historical_reference_code={str(p):digest(p) for p in [ROOT/'exp13/exp13a_null_spatial_budget.py',ROOT/'exp13/exp13b_formal_eval.py']},
    model_files_on_host_sha256=weights,method='5x contrasts stored as integers. Interaction5=AA5-AC5. AA5 is masked by full attacked correctness. Only eligible rows enter estimates. POPE cluster frame is U, GQA is all formal images.',
    outputs_sha256={p.name:digest(p) for p in OUT.iterdir() if p.is_file()}))
print('n_cells',checked,'missing',missing,'units',units,'low',low)
for c in cells:
    if c['confirmatory_E2']: print(c)

