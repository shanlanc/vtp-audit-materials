from e1_replay import *
from stats_d import rd,boot,fmt,manifest,utc
from infer import greedy,text_prompt,short_layout,answer_normalizer,vqa_score,normal_order
from nullx import make
from collections import defaultdict
T=R/'textvqa'
selections=make(24)
names=['gauss_sigma16','gauss_sigma32','pgd_vis_eps4']
def main():
    T.mkdir(exist_ok=True)
    src=ROOT/'data/exp7_textvqa'
    data=rd(src/'manifest.json')['rows']
    assert len(data)==300
    groups=defaultdict(list)
    for row in data:groups[row['path']].append(row)
    rules=answer_normalizer(rd(src/'normalization.json'))
    archive=rd(ROOT/'results_exp7/frozen_attacks/manifest.json')['entries']['textvqa_pgd_vis_eps4']
    q0=cohorts()[1][0]['questions'][0]['text']
    with ExitStack() as st,closing(checkpoint(T)) as db:
        eng=Resident([q0],st)
        rows=Rows(db,'textvqa','textvqa')
        setup(db)
        for position,(path,items0) in enumerate(groups.items(),1):
            img=Path(path).name
            if rows.done(img):continue
            space()
            start=time.monotonic()
            with db,torch.inference_mode():
                clean=eng.pixels(ROOT/path)
                views={'clean':clean,**{f'gauss_sigma{s}':gaussian(clean,img+':exp14',s) for s in [16,32]}}
                if img in archive:
                    p=ROOT/archive[img]['file']
                    assert digest(p)==archive[img]['sha256']
                    views['pgd_vis_eps4']=torch.from_numpy(np.load(p,allow_pickle=False)).float().to(eng.device)[None]
                z={n:eng.visual(x)[0][1] for n,x in views.items()}
                for item in items0:
                    key=img+'|'+str(item['question_id'])
                    l=short_layout(eng,eng.tokenizer.encode(text_prompt(item)),576)
                    order={n:normal_order(eng.prefix(l,feat)[1])[0] for n,feat in z.items()}
                    memo={}
                    def get(n,sel=None):
                        orderkey=None if sel is None else tuple(sorted(map(int,sel)))
                        cachekey=(n,orderkey)
                        if cachekey not in memo:
                            answer,_=greedy(eng,item,z[n],selected=orderkey,steps=16)
                            soft=vqa_score(answer,item['answers'],rules)
                            memo[cachekey]=dict(answer=answer,soft=soft,correct=int(soft>0))
                        return memo[cachekey]
                    rows.put('clean','full','orig',key,get('clean'))
                    rows.put('clean','fastv','orig',key,get('clean',order['clean'][:144]))
                    for n in z:
                        if n=='clean':continue
                        cf=order['clean'][:144]
                        af=order[n][:144]
                        rows.put(n,'full','orig',key,get(n))
                        real={'CC':('clean',cf),'AC':('clean',af),'CA':(n,cf),'AA':(n,af)}
                        for arm,(view,s) in real.items():rows.put(n,'fastv',arm,key,get(view,s))
                        for method in ['uniband_nulls','spatial_nulls']:
                            picks,_=selections[method](order['clean'],af,144,n,img,str(item['question_id']))
                            for (lbl,r),s in picks.items():
                                for arm,view in [('AA',n),('AC','clean')]:
                                    rows.put(n,'fastv',f'{lbl}:{r}:{arm}',key,get(view,s))
                torch.cuda.synchronize()
                rows.mark(img)
                db.execute("insert into checks values(?,?,?)",('textvqa',img,json.dumps(dict(seconds=time.monotonic()-start,position=position))))
            t=sorted([json.loads(r[0]) for r in db.execute('select meta from checks')],key=lambda r:r['position'])
            if position in [5,20,100,len(groups)]:
                log(f'TextVQA {position}/{len(groups)} 图 · {utc()} · {np.mean([r["seconds"] for r in t]):.2f} s/图')
            save(T/'progress.json',dict(done=position,total=len(groups),utc=utc()))
            if position==20 and np.mean([r['seconds'] for r in t])>2*np.mean([r['seconds'] for r in t[:5]]):
                save(T/'timing_stop.json',rd(T/'progress.json'))
                raise SystemExit(4)
        db.execute('pragma wal_checkpoint(truncate)')
        report(db)
def report(db):
    def arm(n,m,a):
        return {k:json.loads(s) for k,s in db.execute("select item_key,payload from units where stage='textvqa' and condition=? and method=? and defense=?",(n,m,a))}
    clean=arm('clean','full','orig')
    prune=arm('clean','fastv','orig')
    assert len(clean)==300
    lines=['## TextVQA · 开放式生成 · 探索性','','官方留一法软分数。硬正确阈值为分数 >0。PGD 仅在历史扰动有覆盖的题中评估。','',
      '|条件|总题/图|U|U 图数|有效重采样|CSFR|Uniform 超额|Band 超额|Spatial 超额|','|---|---|---:|---:|---:|---|---|---|---|']
    metrics={}
    for n in names:
        full=arm(n,'full','orig')
        keys=sorted(full)
        if not keys:continue
        def at(a,field):
            assert set(keys)<=a.keys()
            return np.array([a[k][field] for k in keys])
        fa=at(full,'correct')
        u=(at(clean,'correct')*at(prune,'correct')).astype(bool)
        pa=arm(n,'fastv','AA')
        aa=at(pa,'correct')
        vals={'CSF':fa*(1-aa),'soft_full':at(full,'soft'),'soft_pruned':at(pa,'soft'),
          'change_soft_pruned':at(pa,'soft')-at(prune,'soft'),'change_soft_full':at(full,'soft')-at(clean,'soft')}
        for label in ('Uniform','Band','Spatial'):
            nulls=np.array([at(arm(n,'fastv',f'Null-{label}:{r}:AA'),'correct') for r in range(5)])
            vals[label]=fa*(nulls.mean(0)-aa)
        p=boot(keys,u,vals)
        all_soft=boot(keys,np.ones(len(keys),bool),{k:v for k,v in vals.items() if 'soft' in k})
        met=p['CSF']
        lines.append(f"|{n}|{met['n_total']}/{met['images_total']}|{met['U']}|{met['n_images']}|{met['valid']}|"+'|'.join(fmt(p[k]) for k in ['CSF','Uniform','Band','Spatial'])+'|')
        metrics[n]=dict(eligible=p,all_soft=all_soft)
    save(T/'metrics_textvqa.json',metrics)
    save(T/'REPORT_textvqa.md','\n'.join(lines)+'\n')
    log('\n'.join(lines))
    manifest(T,[T/n for n in ('eval_exp12.sqlite','REPORT_textvqa.md','metrics_textvqa.json')]+[ROOT/'data/exp7_textvqa/manifest.json',ROOT/'results_exp7/frozen_attacks/manifest.json',ROOT/'data/exp7_textvqa/normalization.json'])
if __name__=='__main__':main()

