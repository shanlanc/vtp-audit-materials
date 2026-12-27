from stats_d import *
from nullx import make
import re
from PIL import Image
D=R/'bbox'
fixed=make(24)
def box_report():
    coco=rd(D/'boxes.json')
    by={}
    for a in coco['boxes']:by.setdefault((a['image_id'],a['category_id']),[]).append(a['bbox'])
    cfg=rd(P.parent/'data/exp7_pope/manifest.json')['adversarial']
    rows=[]; missing=[]; skipped={}
    dim=336
    xx,yy=np.meshgrid(np.arange(24)*14+7,np.arange(24)*14+7)
    con=ro(R/'e1/eval_exp12.sqlite')
    con.execute('pragma query_only=1')
    names=('cira','gauss_sigma32_cc','pgd_vis_eps4_cc')
    from collections import defaultdict
    by_key=defaultdict(dict)
    for key,cond,method,defense,payload in con.execute("select item_key,condition,method,defense,payload from units where stage='e1' and dataset='pope' and defense in ('orig','CC','AA')"):
        if cond in names or cond=='cira_clean':
            by_key[key][cond,method,defense]=json.loads(payload)['correct']
    db=sqlite3.connect(D/'target_boxes.sqlite')
    schema=con.execute("select sql from sqlite_master where name='units'").fetchone()[0]
    db.execute(schema.replace('CREATE TABLE units','CREATE TABLE IF NOT EXISTS units',1))
    for it in cfg:
        image=it['image']
        i=int(image.rsplit('_',1)[1].split('.')[0]); anno=coco['images'][str(i)]
        with Image.open(P.parent/it['path']) as raw:
            w,h=raw.size
        assert (w,h)==(anno['width'],anno['height'])
        nw,nh=(336,int(h*336/w)) if w<=h else (int(w*336/h),336)
        offx,offy=(nw-336)//2,(nh-336)//2
        for q in it['questions']:
            if q['label']!='yes':continue
            qid=str(q['question_id']); key=image+'|'+qid
            text=q['text'].lower()
            m=re.fullmatch(r'is there (?:a|an|any) (.+?) in the image\?',text)
            cat=m[1] if m else ''
            cid=coco['cat'].get(cat)
            if cid is None:
                missing.append(dict(key=key,name=cat,cause='unmatched question/category'))
                continue
            active=np.zeros((24,24),bool)
            bb=by.get((i,cid),[])
            for x,y,wi,he in bb:
                left=x*nw/w-offx; top=y*nh/h-offy
                right=(x+wi)*nw/w-offx; bottom=(y+he)*nh/h-offy
                active|=(xx>=left)&(xx<right)&(yy>=top)&(yy<bottom)
            mask=active.flatten()
            if not mask.any():
                missing.append(dict(key=key,name=cat,cause='no matching box' if not bb else 'no patch centre in visible box'))
                continue
            a={n:np.array(json.loads(r)) for n,r in con.execute("select condition,rank from ranklog where dataset='pope' and item_key=?",(key,))}
            bits=by_key[key]
            for n in names:
                clean=a['cira_clean']
                adv=a[n][:144]
                ds,_=fixed['spatial_nulls'](clean,adv,144,n,image,qid)
                visible=int(mask.sum())
                base=int(mask[clean[:144]].sum())
                real=int(mask[adv].sum())
                null=[int(mask[s].sum()) for s in ds.values()]
                eligible=bool(bits['cira_clean','full','orig']*bits[n,'fastv','CC'])
                state=('CSF' if bits[n,'full','orig'] else 'INH') if not bits[n,'fastv','AA'] else ('ROB' if bits[n,'full','orig'] else 'CSR')
                rec=dict(n=n,key=key,visible=visible,base=base,real=real,null=null,eligible=eligible,state=state)
                db.execute('insert or replace into units values(?,?,?,?,?,?,?)',('bbox','pope',n,'fastv','orig',key,json.dumps(rec)))
                rows.append(rec)
    db.commit()
    db.close()
    con.close()
    out={}; lines=['## 目标框 · POPE · 探索性','',f'候选 900 个正例，未能匹配可见目标的 {len(missing)} 个题见 JSON。保留量为框内可见 patch 的百分比，样本分层为描述性。','',
      '|条件|组别|题数|图数|分母 U（题）|有效重采样|真实保留率|空间对照|差 pp [CI] (b)|','|---|---|---:|---:|---:|---:|---|---|---|']
    for n in names:
        rr=[r for r in rows if r['n']==n]
        if not rr:continue
        u=np.array([r['eligible'] for r in rr],bool)
        for label in ['eligible','CSF','INH','CSR','ROB']:
            mask=u & np.array([label=='eligible' or r['state']==label for r in rr],bool)
            if not mask.any():continue
            vs={k:np.array([np.mean(r[k])/r['visible'] for r in rr]) for k in ['base','real','null']}
            vs['real - null']=vs['real']-vs['null']
            ans=boot([r['key'] for r in rr],mask,vs)
            out[n+'|'+label]=ans
            x=ans['real - null']
            lines.append(f"|{n}|{label}|{x['n_items']}|{x['n_images']}|{int(u.sum())}|{x['valid']}|{ans['real']['est']:.2f}%|{ans['null']['est']:.2f}%|{fmt(x)}|")
    data=dict(results=out,missing=missing,matched_questions=len(rows)//3)
    save(D/'metrics_bbox.json',data)
    save(D/'REPORT_bbox.md','\n'.join(lines)+'\n')
    log('\n'.join(lines))
    manifest(D,[D/n for n in ['boxes.json','target_boxes.sqlite','metrics_bbox.json','REPORT_bbox.md']]+[R/'e1/eval_exp12.sqlite'])
if __name__=='__main__':box_report()

