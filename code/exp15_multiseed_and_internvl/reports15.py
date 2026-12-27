from stats15 import *
from contextlib import ExitStack, closing
from collections import defaultdict
from PIL import Image
import re

MAP={
 'CIRA':['cira','cira_seed43'],
 'Sigma32':['gauss_sigma32_cc']+[f'sigma32_s{i}' for i in range(1,5)],
 'PGD':['pgd_vis_eps4_cc','pgd_p1','pgd_p2'],
}
def get_metrics(frame,x,fields):
    return {n:frame.stats(x[n]) for n in fields}
def describe_seeds(frame,cond,name):
    arr=np.stack(cond)
    mean,draw=frame.means(arr)
    p=mean*100
    return dict(**frame.full,per_seed=p.tolist(),sd_seed_pp=float(np.std(p,ddof=1)) if len(p)>1 else None,
        range_pp=float(np.ptp(p)),names=name)
def fmt_counts(g):
    return ' · '.join(str(g[k]) for k in ('n_items','n_images','U','valid'))
def r1():
    a=R/'r1_cira43'
    b=R/'r1_noise'
    d=R/'r1_summary'
    d.mkdir(exist_ok=True)
    ao=(a/'evaluation_done.json').is_file()
    bo=(b/'evaluation_done.json').is_file()
    ana={}
    fam={}
    gtext=['# R1 · 扰动种子方差审计','',
    '单位为百分点。样本列为题数/图数 · U · 有效重采样。两重抽样先对共同图像有放回抽样，再按条件对种子有放回抽样。检验使用原 4 项 Holm 家族。','',
    '同一条件的各扰动实现复用同一组 null 抽样种子，使差异聚焦于扰动本身。不同组的种子独立重抽。','']
    try:
        gen=[read(a/t/'generation_done.json') for t in TASKS]
        identical=sum(r['archive_bitwise'] for r in gen)
        if identical==600:
            gtext+=['CIRA 的原配置关闭随机初始化。seed43 与 seed42 历史张量 600/600 逐位相同。F1/F2 可作算子复算，不能支持独立随机起点的复现。F3/F4 按原式计算时，CIRA 两个名义种子只提供一个独立实现。','']
        else:
            gtext+=[f'seed43 与 seed42 历史张量有 {identical}/600 逐位相同。官方关闭随机初始化，剩余像素差不能归为随机起点方差。','']
    except FileNotFoundError:
        identical=None
        gtext+=['CIRA seed43 全队列数据不可用。','']
    with ExitStack() as st:
        hist=st.enter_context(closing(ro(B/'e1/eval_exp12.sqlite')))
        fresh=st.enter_context(closing(ro(a/'eval_exp12.sqlite'))) if ao else None
        noise=st.enter_context(closing(ro(b/'eval_exp12.sqlite'))) if bo else None
        for ix,t in enumerate(TASKS):
            key,u,x=vectors(hist,t,'cira')
            fr=Frame(key,u)
            cond={}
            by_group={}
            text=['## '+t.upper(),'',table_head()]
            for gn,names in MAP.items():
                data={}
                for j,name in enumerate(names):
                    db=hist if j==0 else (fresh if gn=='CIRA' else noise)
                    if db is None:continue
                    q,w,v=vectors(db,t,name)
                    verify_frame(key,u,q,w)
                    data[name]=v
                    fields=[*NULLS,'AC_Spatial','ASR_U']
                    allstat=get_metrics(fr,v,fields)
                    cond[name]=allstat
                    for n,val in allstat.items():text.append(row(name+' · '+n,val))
                    if name=='cira_seed43':
                        fam['F'+str(ix+1)]=allstat['Spatial'].copy()
                by_group[gn]=data
            text+=['','### 种子离散度','',
              '|条件|null|题/图 · U · B|各种子估计 (pp)|SD|极差|','|---|---|---|---|---:|---:|']
            var={}
            for name,dd in by_group.items():
                for n in NULLS:
                    s=describe_seeds(fr,[v[n] for v in dd.values()],list(dd))
                    var[name+'|'+n]=s
                    vals=', '.join(f'{p:+.2f}' for p in s['per_seed'])
                    text.append(f"|{name}|{n}|{ntext(s)}|{vals}|{s['sd_seed_pp']}|{s['range_pp']:.2f}|")
            text+=['','### 配对超额差','',
              '|比较|题/图 · U · B|层级 CI|仅图像 CI|区间宽度比|原 p|b/B|','|---|---|---|---|---:|---:|---:|']
            comp={}
            for other in ('Sigma32','PGD'):
                l,r=by_group['CIRA'],by_group[other]
                if len(l)!=2 or len(r)!=len(MAP[other]):continue
                for n in NULLS:
                    aa,bb=[v[n] for v in l.values()],[v[n] for v in r.values()]
                    h=fr.compare(aa,bb,resample_seeds=True)
                    x=fr.compare(aa,bb,resample_seeds=False)
                    ratio=(h['hi']-h['lo'])/(x['hi']-x['lo']) if x['hi']>x['lo'] else None
                    label=f'CIRA − {other} · {n}'
                    comp[label]=dict(hier=h,images=x,width_ratio=ratio)
                    text.append(f"|{label}|{ntext(h)}|{show(h)}|{show(x)}|{ratio if ratio is not None else '—'}|{h['p']:.6f}|{h['b']}/{BOOT}|")
                    if n=='Spatial' and other=='Sigma32':
                        fam['F'+str(ix+3)]=h.copy()
            ana[t]=dict(conditions=cond,seed_spread=var,paired=comp)
            gtext+=text+['']
    holm(fam,4)
    gtext+=['## 族 F','',
      '|检验|题/图 · U · B|效应和 95% CI|b/B|原 p|Holm p|达到门槛|',
      '|---|---|---|---|---:|---:|---|']
    for n in ('F1','F2','F3','F4'):
        if n in fam:
            x=fam[n]
            gtext.append(f"|{n}|{ntext(x)}|{show(x)}|{x['b']}/{BOOT}|{x['p']:.6f}|{x['holm']:.6f}|{x['pass_gate']}|")
        else:gtext.append(f'|{n}|—|未估计|—|—|—|—|')
    if ao:
        m=box43()
        gtext+=['','## 目标框 · seed43','',table_head(),row('真实 − 空间匹配',m)]
    else:m=None
    save(d/'metrics_r1.json',dict(tasks=ana,family_F=fam,distinct_cira_pixel_replay=identical!=600 if identical is not None else None,
                                 identical_to_archive_images=identical,bbox=m))
    render(d/'REPORT_r1.md','\n'.join(gtext))
def box43():
    boxes=read(B/'bbox/boxes.json'); inds=defaultdict(list)
    for a in boxes['boxes']:inds[a['image_id'],a['category_id']].append(a['bbox'])
    d=R/'r1_cira43'
    from nullx15 import make
    sampler=make(24)
    xx,yy=np.meshgrid(np.arange(24)*14+7,np.arange(24)*14+7)
    with closing(ro(d/'eval_exp12.sqlite')) as db, closing(ro(B/'bbox/target_boxes.sqlite')) as old:
        c,uu,v=vectors(db,'pope','cira_seed43')
        eligible={k for k,s in zip(c,uu) if s}
        anchor={k:json.loads(x) for k,x in old.execute("select item_key,payload from units where stage='bbox' and condition='cira'")}
        ranks=defaultdict(dict)
        for k,n,s in db.execute("select item_key,condition,rank from ranklog where dataset='pope'"):
            ranks[n][k]=np.asarray(json.loads(s))
        kk=[]; r=[]; u=[]
        for it in cohort()['pope']:
            img=it['image']
            coco=int(Path(img).stem.rsplit('_',1)[1])
            info=boxes['images'][str(coco)]
            w,h=info['width'],info['height']
            nw,nh=(336,int(h*336/w)) if w<=h else (int(w*336/h),336)
            offx,offy=(nw-336)//2,(nh-336)//2
            for q in it['questions']:
                qid=str(q['question_id']);key=img+'|'+qid
                if key not in anchor:continue
                cat=re.fullmatch(r'is there (?:a|an|any) (.+?) in the image\?',q['text'].lower())[1]
                mask=np.zeros((24,24),bool)
                for x,y,ww,hh in inds[coco,boxes['cat'][cat]]:
                    mask|=(xx>=x*nw/w-offx)&(xx<(x+ww)*nw/w-offx)&(yy>=y*nh/h-offy)&(yy<(y+hh)*nh/h-offy)
                s=mask.ravel()
                assert s.sum()==anchor[key]['visible']
                actual=ranks['cira_seed43'][key][:144]
                choices,_=sampler['spatial_nulls'](ranks['cira_clean'][key],actual,144,'cira',img,qid)
                r.append((s[actual].sum()-np.mean([s[a].sum() for a in choices.values()]))/s.sum())
                kk.append(key);u.append(key in eligible)
        return Frame(kk,u).stats(r)
def r3():
    d=R/'r3_benign'
    lines=['# R3 · 损伤匹配的噪声对照 · 探索性','',
       'ASR_U 和超额单位为百分点。先找跨越 CIRA ASR_U 的相邻高斯强度，再用同一插值权重推断该强度的各超额。bootstrap 每次配对重算权重，记录有效次数。','']
    metrics={}
    with ExitStack() as st:
        new=st.enter_context(closing(ro(d/'eval_exp12.sqlite')))
        e1=st.enter_context(closing(ro(B/'e1/eval_exp12.sqlite')))
        old=st.enter_context(closing(ro(B/'benign/eval_exp12.sqlite')))
        for task in TASKS:
            k,u,y=vectors(e1,task,'cira')
            fr=Frame(k,u)
            vec={'cira':y}
            sets=[(old,[f'gauss_sigma{x}_cc' for x in (4,8)],False),
                  (e1,[f'gauss_sigma{x}_cc' for x in (16,32)],False),
                  (new,[f'gauss_sigma{x}' for x in (48,64)]+['uniform_eps4','uniform_eps8','jpeg50','blur_sigma1'],True)]
            for db,names,mode in sets:
                for c in names:
                    a,b,r=vectors(db,task,c,aa_only=mode)
                    verify_frame(k,u,a,b)
                    vec[c]=r
            lines+=['## '+task.upper(),'',table_head()]
            nums={}
            for n,vs in vec.items():
                nums[n]=get_metrics(fr,vs,('ASR_U',*NULLS))
                for e,x in nums[n].items():lines.append(row(f'{n} · {e}',x))
            curve=[n for n in vec if n.startswith('gauss_sigma')]
            sig=[int(n.removeprefix('gauss_sigma').split('_')[0]) for n in curve]
            yn,bs=fr.means([vec[n]['ASR_U'] for n in curve])
            aim,ar=fr.means(vec['cira']['ASR_U'])
            ip=[]
            for j,(low,high) in enumerate(zip(yn,yn[1:])):
                if min(low,high)<=aim[0]<=max(low,high) and low!=high:
                    w=(aim[0]-low)/(high-low)
                    nr=(ar[0]-bs[j]); dr=bs[j+1]-bs[j]
                    wb=np.divide(nr,dr,out=np.full(len(dr),np.nan),where=dr!=0)
                    wb[(wb<0)|(wb>1)]=np.nan
                    it={'interval':[sig[j],sig[j+1]],'matched_sigma':float(sig[j]+(sig[j+1]-sig[j])*w),'nulls':{}}
                    for n in NULLS:
                        a,aa=fr.means([vec[curve[i]][n] for i in (j,j+1)])
                        vv=aa[0]+(aa[1]-aa[0])*wb
                        if np.isfinite(vv).any():
                            z=fr.pack(a[0]+(a[1]-a[0])*w,vv)
                            it['nulls'][n]=z
                            lines.append(row(f"同 ASR 匹配 σ≈{it['matched_sigma']:.2f} · {n}",z))
                    ip.append(it)
            if not ip:lines+=['','CIRA ASR_U 未落在已测高斯曲线的相邻区间内，跳过插值。']
            metrics[task]=dict(cells=nums,ASR_interpolation=ip)
    save(d/'metrics_r3.json',metrics)
    render(d/'REPORT_r3_benign.md','\n'.join(lines))
if __name__=='__main__':
    import sys
    (r1 if sys.argv[1]=='r1' else r3)()

