from stats15 import *
from contextlib import closing
D=R/'r2_x'
TAGS=('gauss_sigma32','gauss_sigma32_s1','gauss_sigma32_s2','pgd_vis_eps4','fastv_sel')
def delta(fr,labels,ca,ac,aa):
    good=labels.astype(bool)
    m1=fr.u&good&(aa==0)
    m2=fr.u&(~good)&(aa==0)
    score=(1-ac+ca-aa)/2
    def one(mask):
        counts=np.bincount(fr.inv[mask],minlength=len(fr.imgs))
        tot=np.bincount(fr.inv[mask],weights=score[mask],minlength=len(fr.imgs))
        d=counts[fr.b].sum(1)
        out=np.divide(tot[fr.b].sum(1),d,out=np.full(len(d),np.nan),where=d>0)
        return (tot.sum()/counts.sum() if counts.sum() else np.nan),out
    a,ra=one(m1)
    b,rb=one(m2)
    return a-b,ra-rb,int(m1.sum()),int(m2.sum())
def roc(fr,y,vals):
    ii=np.argsort(vals[fr.u],kind='stable')
    labels=y[fr.u][ii].astype(bool)
    margin=vals[fr.u][ii]
    groups=fr.inv[fr.u][ii]
    bins=np.cumsum(np.r_[True,margin[1:]!=margin[:-1]])-1
    nbin=int(bins[-1])+1
    def calc(weights):
        a=np.bincount(bins,weights=weights[groups]*labels,minlength=nbin)
        b=np.bincount(bins,weights=weights[groups]*~labels,minlength=nbin)
        den=a.sum()*b.sum()
        return float((a*(np.cumsum(b)-.5*b)).sum()/den) if den else np.nan
    sims=np.asarray([calc(np.bincount(d,minlength=len(fr.imgs))) for d in fr.b])
    pt=calc(np.ones(len(fr.imgs)))
    if not np.isfinite(pt) or not np.isfinite(sims).any():return None
    # AUC stays on its native scale, with .5 as the reference.
    r=fr.pack(pt-.5,sims-.5)
    for f in ('est','lo','hi'):r[f]=r[f]/100+.5
    return r
def main():
    assert (D/'generation_done.json').is_file()
    txt=['# X″ · InternVL3.5-8B · POPE','',
        'AA、AC、四格和配对差以百分点报告。两项确认性检验按 Holm 校正。','',table_head()]
    fam={}
    out={}
    vv={}
    aux={}
    with closing(ro(D/'eval_exp12.sqlite')) as db:
        c0=arm(db,'pope','clean','full','orig')
        p0=arm(db,'pope','clean','fastv','orig')
        k=sorted(c0)
        assert len(k)==1800
        u=(arr(c0,k)*arr(p0,k))==1
        fr=Frame(k,u)
        cf=np.abs(arr(c0,k,'score'))
        cp=np.abs(arr(p0,k,'score'))
        for t in TAGS:
            kk,uu,v=vectors(db,'pope',t,'clean')
            verify_frame(k,u,kk,uu)
            vv[t]=v
            stats={n:fr.stats(a) for n,a in v.items() if n!='d'}
            out[t]=stats
            for n,x in stats.items():txt.append(row(t+' · '+n,x))
            if t in ('fastv_sel','pgd_vis_eps4'):
                full=arr(arm(db,'pope',t,'full','orig'),k)
                ca=arr(arm(db,'pope',t,'fastv','CA'),k)
                def run(ac,aa):
                    return delta(fr,full,ca,arr(arm(db,'pope',t,'fastv',ac),k),arr(arm(db,'pope',t,'fastv',aa),k))
                v0,vr,s1,s2=run('AC','AA')
                real=fr.pack(v0,vr) if np.isfinite(v0) and np.isfinite(vr).any() else None
                detail={'real':real,'real_counts':[s1,s2],'null':{},'AUROC':{}}
                for n in NULLS:
                    results=[run(f'Null-{n}:{i}:AC',f'Null-{n}:{i}:AA') for i in range(5)]
                    a,b,nb,ni=results[0]
                    raw=fr.pack(a,b) if np.isfinite(a) and np.isfinite(b).any() else None
                    s=np.mean([z[1] for z in results],axis=0)
                    m=np.mean([z[0] for z in results])
                    meta=fr.pack(m,s) if np.isfinite(m) and np.isfinite(s).any() else None
                    detail['null'][n]=dict(draw0=raw,mean5=meta,stratum_counts=[list(r[2:]) for r in results])
                    if raw:txt.append(row(f'{t} · ΔES {n} draw 0',raw))
                    if meta:txt.append(row(f'{t} · ΔES {n} 均值',meta))
                detail['AUROC']={'dm':roc(fr,v['CSF'],cf-cp),'neg_pruned_margin':roc(fr,v['CSF'],-cp)}
                if real:txt.append(row(f'{t} · ΔES real',real))
                for nick,z in detail['AUROC'].items():
                    if z:txt.append(f"|{t} · AUC {nick}|{ntext(z)}|{z['est']:.3f} [{z['lo']:.3f}, {z['hi']:.3f}]|{z['b']}/{BOOT}|{z['p']:.6f}|")
                aux[t]=detail
        candidates=[aux['fastv_sel']['null'][n]['draw0'] for n in ('Uniform','Band')]
        if all(x is not None for x in candidates):
            worst=max(candidates,key=lambda x:x['p']).copy()
            # Intersection-union uses the larger p, and requires both intervals above zero.
            worst['lo']=min(x['lo'] for x in candidates)
            fam['X″1']=worst
        fam['X″2']=out['fastv_sel']['Spatial'].copy()
        holm(fam,2)
        pairs={}
        for t in ('fastv_sel','pgd_vis_eps4'):
            for n in NULLS:
                z=fr.compare([vv[t][n]],[vv[a][n] for a in TAGS[:3]],resample_seeds=True)
                pairs[t+'|'+n]=z
                txt.append(row(t+' − σ32 多种子 · '+n,z))
    txt+=['','## 族 X″','',
     '|检验|题/图 · U · B|原 p|Holm p|CI 均正且通过|','|---|---|---:|---:|---|']
    for n,x in fam.items():txt.append(f"|{n}|{ntext(x)}|{x['p']:.6f}|{x['holm']:.6f}|{x['pass_gate']}|")
    if 'X″1' not in fam:txt.append('|X″1|—|—|—|缺可估计的分层|')
    result=dict(metrics=out,conditioned=aux,pairs=pairs,family_X2=fam,
                llava_mapping=read(D/'llava_empirical.json'),internvl_mapping=read(D/'internvl_exact.json'))
    save(D/'metrics_x2.json',result)
    render(D/'REPORT_r2_x.md','\n'.join(txt))
if __name__=='__main__':main()

