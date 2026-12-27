from stats_d import *
X=R/'xmodel'
def stats_replicates(vals,estimate,n,ni,u,scale=100,null=0):
    valid=vals[np.isfinite(vals)]
    b=int((valid<=null).sum())
    ci=np.percentile(valid,(2.5,97.5)).tolist() if len(valid) else [None,None]
    return dict(est=float(estimate)*scale if np.isfinite(estimate) else None,lo=ci[0]*scale if len(valid) else None,
                hi=ci[1]*scale if len(valid) else None,valid=len(valid),b=b,b_over_B=b/1000,p=(b+1)/1001 if len(valid) else None,n_items=int(n),n_images=int(ni),U=int(u))
def analyze(db):
    p=score_db(db,'pope','clean',('gauss_sigma16','gauss_sigma32','pgd_vis_eps4','fastv_sel'),
             [('fastv_sel','gauss_sigma32'),('pgd_vis_eps4','gauss_sigma32'),('fastv_sel','pgd_vis_eps4')],'a2',expect=1800)
    lines=['## X′ · InternVL3.5-8B · POPE · 探索性','', '单位 pp（AUROC 除外）。95% CI 后括号为 b。有效重采样数、b/B、原始 p 保存在 JSON。','',*mdtext('pope',p)]
    def load(n,m,r):
        return dict((k,json.loads(a)) for k,a in db.execute("select item_key,payload from units where dataset='pope' and stage='a2' and method=? and condition=? and defense=?",(m,n,r)))
    cc0=load('clean','fastv','orig'); keys=sorted(cc0)
    img=np.array([k.split('|')[0] for k in keys])
    lookup,inv=np.unique(img,return_inverse=True); k=len(lookup)
    samples=np.random.default_rng(42).integers(0,k,size=(1000,k))
    inf=np.ones(k,int)
    cfull=load('clean','full','orig')
    def arr(data,k='correct'):
        assert data.keys()==cc0.keys()
        return np.array([data[i][k] for i in keys])
    fc=arr(cfull);cc=arr(cc0); u=(fc&cc).astype(bool)
    p['clean_baseline']=boot(keys,np.ones(len(keys),bool),{'full_accuracy':fc,'fastv_accuracy':cc,'eligible_fraction':u})
    lines.extend(['### Clean',f"全部 {len(keys)} 题、{k} 图。完整模型 {fmt(p['clean_baseline']['full_accuracy'])}%，FastV {fmt(p['clean_baseline']['fastv_accuracy'])}%。共同 U 的两种模型均答对，d=0 时三个随机对照等于真实选择，超额为 0。",""])
    margin=np.abs(arr(cc0,'score')); dm=np.abs(arr(cfull,'score'))-margin
    def raw(mask,v):
        ids=inv[mask]
        counts=np.bincount(ids,minlength=k)
        tot=np.bincount(ids,weights=v[mask],minlength=k)
        denom=counts[samples].sum(1)
        sims=np.divide(tot[samples].sum(1),denom,out=np.full(len(samples),np.nan),where=denom>0)
        return (tot.sum()/counts.sum() if counts.sum() else np.nan),sims
    def auc(y,z):
        order=np.argsort(z,kind='stable')
        z=z[order]; y=y[order]
        bins=np.cumsum(np.r_[True,z[1:]!=z[:-1]])-1
        j=len(np.unique(bins)); groups=np.asarray(inv[u])[order]
        def one(v):
            w=v[groups]
            pos=np.bincount(bins,weights=w*y,minlength=j)
            neg=np.bincount(bins,weights=w*(~y),minlength=j)
            d=pos.sum()*neg.sum()
            return (pos*(np.cumsum(neg)-.5*neg)).sum()/d if d else np.nan
        sims=np.array([one(np.bincount(s,minlength=k)) for s in samples])
        return stats_replicates(sims,one(inf),u.sum(),len(set(inv[u])),u.sum(),scale=1,null=.5)
    lines+=['### 干净特征超额和交互','|条件|Null|ExcessAC|Interaction|','|---|---|---|---|']
    for n,c in p['cells'].items():
        fa=arr(load(n,'full','orig')); ca=arr(load(n,'fastv','CA')); ac=arr(load(n,'fastv','AC')); aa=arr(load(n,'fastv','AA'))
        assert np.array_equal(cc,arr(load(n,'fastv','CC')))
        ac5={}; intr={}
        def arms(null,j):
            return [arr(load(n,'fastv',f'Null-{null}:{j}:{t}')) for t in ['AC','AA']]
        for typ in N:
            reps=[arms(typ,j) for j in range(5)]
            ac5[typ]=np.mean([r[0] for r in reps],axis=0)-ac
            excess=fa*(np.mean([r[1] for r in reps],axis=0)-aa)
            intr[typ]=excess-ac5[typ]
        c['interaction']=boot(keys,u,intr)
        for typ in N:lines+=['|'+n+'|'+typ+'|'+fmt(c['metrics']['AC_'+typ])+'|'+fmt(c['interaction'][typ])+'|']
        if n not in ('pgd_vis_eps4','fastv_sel'):continue
        good=fa.astype(bool)
        def delta(ra,rr):
            wrong=rr==0
            cm=u&good&wrong
            hm=u&(~good)&wrong
            es=(cc-ra+ca-rr)/2
            a,av=raw(cm,es); b,bv=raw(hm,es)
            return a-b,av-bv,cm,hm
        t,v,cm,hm=delta(ac,aa)
        c['conditioned']={'real':stats_replicates(v,t,cm.sum()+hm.sum(),len(set(inv[cm|hm])),u.sum())}
        for typ in N:
            vals=[delta(*arms(typ,j)) for j in range(5)]
            a,b,x,y=vals[0]
            rt=stats_replicates(b,a,x.sum()+y.sum(),len(set(inv[x|y])),u.sum())
            valid=all(np.isfinite(z[0]) for z in vals)
            sims=np.stack([z[1] for z in vals]).mean(axis=0)
            c['conditioned'][typ]={'draw0':rt,
                'mean5':stats_replicates(sims,np.mean([z[0] for z in vals]),rt['n_items'],rt['n_images'],u.sum()),
                'per_draw_counts':[{'CSF':int(z[2].sum()),'INH':int(z[3].sum()),'images':len(set(inv[z[2]|z[3]]))} for z in vals]}
        label=(u&good&(aa==0))[u]
        c['auroc']={'dm':auc(label,dm[u]),'negative_abs_prune_margin':auc(label,-margin[u])}
    lines+=['','### 条件对比与 AUROC','|条件|估计|draw 0 / 单值|均值 5 次|','|---|---|---|---|']
    def txt(a):return fmt(a) if a['est'] is not None else '不可估计'
    for n,c in p['cells'].items():
        if 'conditioned' not in c:continue
        for k,v in c['conditioned'].items():
            lines.append(f"|{n}|ΔES {k}|"+(txt(v)+'|—|' if k=='real' else txt(v['draw0'])+'|'+txt(v['mean5'])+'|'))
        for nm,v in c['auroc'].items(): lines.append(f'|{n}|AUROC {nm}|{txt(v)}|—|')
    return p,'\n'.join(lines)+'\n'
if __name__=='__main__':
    assert (X/'generation_done.json').exists()
    with closing(ro(X/'eval_exp12.sqlite')) as db:
        assert db.execute('pragma quick_check').fetchone()[0]=='ok'
        obj,txt=analyze(db)
    save(X/'metrics_xprime.json',obj)
    save(X/'REPORT_xprime.md',txt)
    manifest(X,[X/n for n in ('eval_exp12.sqlite','model.json','test2b.json','test2c.json','null_regression.json','REPORT_xprime.md','metrics_xprime.json','pilot.json','generation_done.json')]+list((P/'xmodel').glob('*.py'))+[P.parent/'data/exp7_pope/manifest.json'],rd(X/'model.json'))
    save(X/'status.json',dict(utc=utc(),status='DONE',gate='2D'))
    log(txt)
    print(txt)

