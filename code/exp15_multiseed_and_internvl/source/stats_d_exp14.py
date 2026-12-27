import numpy as np
from pathlib import Path
import json,sqlite3,hashlib,sys,os,time,datetime
from contextlib import closing
P=Path(__file__).resolve().parent
R=P.parent/'runs/exp14'
N=('Uniform','Band','Spatial')
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(p,v):
    t=p.with_suffix('.part')
    t.write_text(v if isinstance(v,str) else json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    t.replace(p)
def rd(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def ro(p):
    assert p.exists(),p
    return sqlite3.connect(f'file:{p}?mode=ro',uri=True)
def log(txt):
    with (R/'PROGRESS.md').open('a') as f:print('\n'+txt,file=f,flush=True)
def manifest(d,paths,others=None):
    weights={line.split('  ')[1]:line.split('  ')[0] for line in (R/'e2/weights.sha256').read_text().splitlines()}
    save(d/'manifest.json',dict(utc=utc(),sha256={str(p):sha(p) for p in sorted(set(list(paths)+list(P.glob('*.py'))+list(P.glob('*.sh'))+list(P.glob('*.md')))) if p.is_file()},
           weights=weights,other=others))
def boot(keys,u,values):
    # integer counts on a common image bootstrap, grouped by image.
    n=len(keys)
    imgs=np.array([k.split('|')[0] for k in keys])
    uniq,inv=np.unique(imgs,return_inverse=True)
    m=len(uniq)
    draws=np.random.default_rng(42).integers(m,size=(1000,m))
    counts=np.bincount(inv[u],minlength=m)
    den=counts[draws].sum(1)
    valid=den>0
    out={}
    for k,v in values.items():
        s=np.bincount(inv[u],weights=np.asarray(v)[u],minlength=m)
        v0=s[draws].sum(1)[valid]
        x=100*v0/den[valid]
        b=int((v0<=1e-10).sum())
        lo,hi=np.percentile(x,[2.5,97.5])
        out[k]=dict(est=float(100*s.sum()/u.sum()),lo=float(lo),hi=float(hi),b=b,b_over_B=b/1000,p=(b+1)/1001,valid=int(valid.sum()),n_items=int(u.sum()),n_images=int((counts>0).sum()),U=int(u.sum()),n_total=n,images_total=m)
    return out
def fmt(a):
    return '{:+.2f} [{:.2f},{:.2f}] ({})'.format(a['est'],a['lo'],a['hi'],a['b'])
def score_db(con,task,base,conds,pairs,stage,method='fastv',expect=None):
    def get(n,m,arm):
        return {k:json.loads(v)['correct'] for k,v in con.execute('select item_key,payload from units where stage=? and dataset=? and condition=? and method=? and defense=? order by item_key',(stage,task,n,m,arm))}
    a=get(base,'full','orig')
    keys=sorted(a)
    assert len(keys)>0 and (expect is None or len(keys)==expect),(task,len(keys),expect)
    def v(n,arm,m=method):
        p=get(n,m,arm); assert a.keys()==p.keys(),(n,arm,len(p))
        return np.asarray([p[k] for k in keys],dtype='int64')
    fc=v(base,'orig','full')
    cc=v(conds[0],'CC')
    u=(fc*cc)==1
    vals={};groups={};diffs={}
    for c in conds:
        assert np.array_equal(cc,v(c,'CC'))
        full=v(c,'orig','full')
        ca,ac,aa=[v(c,r) for r in ['CA','AC','AA']]
        x={'ROB':full*aa,'CSF':full*(1-aa),'INH':(1-full)*(1-aa),'CSR':(1-full)*aa,
           'ASR_U':1-full,'EF':(cc-ca+ac-aa)/2,'ES':(cc-ac+ca-aa)/2}
        assert np.all(x['EF']+x['ES']==cc-aa)
        for nick in N:
            na,nc=[sum(v(c,f'Null-{nick}:{i}:{r}') for i in range(5)) for r in ('AA','AC')]
            x[nick]=full*(na-5*aa)/5
            x['AC_'+nick]=(nc-5*ac)/5
        vals[c]=x
        cnum=int(x['CSF'][u].sum())
        groups[c]=dict(metrics=boot(keys,u,x),counts={k:int(x[k][u].sum()) for k in ['ROB','CSF','CSR','INH']},low_power=bool(u.sum()<900 or cnum<30))
    for c,o in pairs:
        diffs[c+' - '+o]=boot(keys,u,{k:vals[c][k]-vals[o][k] for k in (*N,'ASR_U','CSF','ES','EF')})
    return dict(n_total=len(a),images_total=len({k.split('|')[0] for k in keys}),U=int(u.sum()),n_images=groups[conds[0]]['metrics']['CSF']['n_images'],cells=groups,paired=diffs)
def mdtext(t,a):
    lines=['### '+t.upper(),f"{a['n_total']} 题 / {a['images_total']} 图。共同 U={a['U']} 题 / {a['n_images']} 图。有效 B=1000。", '',
       '|条件|ROB/CSF/CSR/INH 计数|EF|ES|Uniform|Band|Spatial|','|---|---|---|---|---|---|---|']
    for name,c in a['cells'].items():
        lines.append('|'+name+(' *' if c['low_power'] else '')+'|'+'/'.join(map(str,c['counts'].values()))+'|'+'|'.join(fmt(c['metrics'][n]) for n in ('EF','ES',*N))+'|')
    if a['paired']:
        lines+=['','|配对超额差|Uniform|Band|Spatial|','|---|---|---|---|']
        for name,v in a['paired'].items():lines+=['|'+name+'|'+'|'.join(fmt(v[n]) for n in N)+'|']
    return lines+['']
def report_e1():
    d=R/'e1'
    assert (d/'generation_done.json').exists()
    names=('cira','gauss_sigma16_cc','gauss_sigma32_cc','pgd_vis_eps4_cc')
    pairs=[(names[i],names[j]) for i,j in [(0,2),(0,3),(3,2)]]
    out={}
    report=['## E1 · 共用干净张量的健全性检查','', '单位 pp，95% CI 后括号为 b，b/B=b/1000，单侧 p=(b+1)/1001。* 表示 U<900 或 CSF<30。按图像聚类，seed=42。两条历史路径均为中心裁剪，干净基线平均差异约 1.3e-5。E1 是使用统一输入和新高斯种子的 G1 复跑，与 E2-H 共享原定四项 Holm 校正。','']
    fam={}
    e2=rd(R/'e2/metrics_e2.json')
    with closing(ro(d/'eval_exp12.sqlite')) as db:
        assert db.execute('pragma quick_check').fetchone()[0]=='ok'
        for t,n in [('pope',1800),('gqa',1722)]:
            result=score_db(db,t,'cira_clean',names,pairs,'e1',expect=n)
            out[t]=result
            report+=mdtext(t,result)
            test=result['paired']['cira - gauss_sigma32_cc']
            ex=next(a for a in e2['cells'] if a['task']==t and a['confirmatory_E2'])['ExcessAC']
            for label,arms in [('E1-'+t,[test['Band'],test['Spatial']]),('E2-'+t,[ex])]:
                b=max(x['b'] for x in arms)
                fam[label]=dict(b=b,b_over_B=b/1000,p=(b+1)/1001,ci_positive=all(x['lo']>0 for x in arms),arms=arms)
    prev=0
    report+=['### 族 E · 校正表','|检验|b|原 p|Holm p|CI 均正|通过|','|---|---:|---:|---:|---|---|']
    for i,(k,r) in enumerate(sorted(fam.items(),key=lambda kv:kv[1]['p'])):
        prev=min(1,max(prev,(4-i)*r['p']))
        r.update(holm=prev,passed=bool(prev<.05 and r['ci_positive']))
        report.append(f"|{k}|{r['b']}|{r['p']:.6f}|{prev:.6f}|{r['ci_positive']}|{r['passed']}|")
    out.update(family_E=fam,utc=utc(),seed=42,B=1000)
    save(d/'metrics_e1.json',out)
    txt='\n'.join(report)+'\n'
    save(d/'REPORT_e1.md',txt)
    manifest(d,[d/n for n in ('eval_exp12.sqlite','REPORT_e1.md','metrics_e1.json','sources.sha256','generation_done.json','diagnostic_manifest.json')]+[R/'e2/metrics_e2.json',P.parent/'data/exp7_pope/manifest.json',P.parent/'data/gqa_exp13/cohort_gqa_exp13.json',P.parent/'data/gqa_exp13/frozen_attacks/cira/cira_manifest.json',P.parent/'runs/exp11_cira_eval_20261203T121227Z/sample_manifest_resume.json',P.parent/'results_exp6/inputs/data/llava-vision/model.safetensors'])
    log(txt);print(txt)
if __name__=='__main__':report_e1()

