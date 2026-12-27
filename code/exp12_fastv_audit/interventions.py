"""Frozen JPEG views, zero-overlap W1 dose and decoder latency."""
import argparse
from contextlib import ExitStack,closing
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch

from assets import ROOT,checkpoint,cohorts,config,save
from infer import (FrozenImages,Resident,answer_normalizer,distance,encode,fuse,greedy,jpeg,normal_order,
                   render,tape,text_select,vqa_score)
from replay import Rows,scores

CHOICES=("orig","sel-jp50","feat-jp50","both-jp50")
VISION={"orig":(0,0),"sel-jp50":(1,0),"feat-jp50":(0,1),"both-jp50":(1,1)}
POPE3=("clean","cira","pgd_vis_eps4","pgd_e2e_eps4","adv_fastv_hijack","adv_vzip_hijack")
LAT=(("full","orig"),("fastv","orig"),("fastv","both-jp50"),("fastv","sel-jp50"),
     ("visionzip","orig"),("visionzip","sel-jp50"))


def put_text(rows,condition,method,defense,name,row,text,normalize,**extra):
    qid=str(row["question_id"])
    quality=vqa_score(text,row["answers"],normalize)
    rows.put(condition,method,defense,name+"|"+qid,dict(image_id=name,question_id=qid,
             answer=text,correct=float(quality),**extra))


def dose(engine,views,quantile,settings):
    first,second=views
    d=distance(first[1],second[1])
    w1=float(np.mean(abs(np.sort(d.cpu().numpy())[:,None]-quantile)))
    alpha=float(np.clip((w1-settings["w50_coco"])/(settings["w95_coco"]-settings["w50_coco"]),0,1))
    values=np.asarray(settings["levels"])
    level=float(values[abs(values-alpha).argmin()])
    return tuple(fuse(x,y,d.new_full(d.shape,level)) for x,y in zip(first,second)),w1,level


def pope_scores(engine,item,features):
    questions=[q["text"] for q in item["questions"]]
    lay=engine.layout(questions)
    pre,z,attention=features
    state,attention_f=engine.prefix(lay,z)
    ff=engine.fastv_forward(lay,state,{"fastv":normal_order(attention_f)[:,:144]})
    packed=render(engine,pre,tape(pre,normal_order(attention)[:122]))
    return {"full":engine.full(lay,z),"visionzip":engine.zipped(questions,packed),**ff}


def w1_phase(run,engine,source,pope,text):
    cal=config(run/"w1_recalibration.json")["calibration"]
    with np.load(run/"w1_reference.npz",allow_pickle=False) as f:
        quantile=f["reference"]
    normal=answer_normalizer(config(ROOT/"data/exp7_textvqa/normalization.json"))
    base=pope[0]
    views=engine.visual(source.read(base["image"],"cira",engine,base["path"]))
    mixed,test_value,level=dose(engine,views,quantile,cal)
    smoke=pope_scores(engine,base,mixed)
    if not all(v.shape==(6,2) and np.isfinite(v).all() for v in smoke.values()): raise ValueError("W1 smoke invalid")
    sample_name=next(iter(text))
    sample_text=text[sample_name][0]
    sample_mix,_,_=dose(engine,engine.visual(engine.pixels(ROOT/sample_text["path"])),quantile,cal)
    word,_=greedy(engine,sample_text,sample_mix[1])
    if not 0<=vqa_score(word,sample_text["answers"],normal)<=1: raise ValueError("W1 TextVQA smoke failed")
    save(run/"stage0_w1_smoke.json",{"passed":True,"single_image_w1":test_value,"level":level})
    with closing(checkpoint(run)) as db:
        score_rows=Rows(db,"w1","pope")
        for i,item in enumerate(pope,1):
            name=item["image"]
            if score_rows.done(name): continue
            for condition in (("cira","pgd_e2e_eps4") if i<=100 else ("cira",)):
                views=engine.visual(source.read(name,condition,engine,item["path"]))
                mixed,w1,level=dose(engine,views,quantile,cal)
                for m,logits in pope_scores(engine,item,mixed).items():
                    tags=[{"w1":w1,"alpha":level} for q in item["questions"]]
                    scores(score_rows,condition,m,"w1",item,logits,tags)
            score_rows.mark(name)
            if i%20==0 or i==len(pope): db.commit();print(f"W1 POPE {i}/{len(pope)}",flush=True)
        score_rows=Rows(db,"w1","textvqa")
        for i,(name,items) in enumerate(text.items(),1):
            if score_rows.done(name): continue
            v=engine.visual(engine.pixels(ROOT/items[0]["path"]))
            for policy,feature,w1,level in (("orig",v[0],None,None),("w1",*dose(engine,v,quantile,cal))):
                pre,z,attention=feature
                zz=render(engine,pre,tape(pre,normal_order(attention)[:122]))
                for row in items:
                    for method,feature,selection in (("full",z,None),("fastv",z,"native"),("visionzip",zz,None)):
                        answer,_=greedy(engine,row,feature,selected=selection)
                        put_text(score_rows,"clean",method,policy,name,row,answer,normal,w1=w1,alpha=level)
            score_rows.mark(name)
            if i%20==0 or i==len(text): db.commit();print(f"W1 TextVQA {i}/{len(text)}",flush=True)


def split_pope(engine,item,views):
    qs=[q["text"] for q in item["questions"]]
    layout=engine.layout(qs)
    prefix=[engine.prefix(layout,v[1]) for v in views]
    orders=[normal_order(rank)[:,:144] for _,rank in prefix]
    zs=[tape(v[0],normal_order(v[2])[:122]) for v in views]
    outputs={"fastv":{},"visionzip":{}}
    for f in (0,1):
        outputs["fastv"].update(engine.fastv_forward(layout,prefix[f][0],{
            arm:orders[selection] for arm,(selection,feature) in VISION.items() if feature==f
        }))
    for arm,(s,f) in VISION.items():
        outputs["visionzip"][arm]=engine.zipped(qs,render(engine,views[f][0],zs[s]))
    return outputs


def split_text(engine,item,views):
    z=[v[1] for v in views]
    choices=[text_select(engine,item,v) for v in z]
    zs=[tape(v[0],normal_order(v[2])[:122]) for v in views]
    for arm,(s,f) in VISION.items():
        yield "fastv",arm,greedy(engine,item,z[f],selected=choices[s])[0]
        zip_z=render(engine,views[f][0],zs[s])
        yield "visionzip",arm,greedy(engine,item,zip_z)[0]


def standard(engine,source,name,condition,path):
    return source.read(name,"cira_clean" if condition=="clean_cira" else condition,engine,path)


def split_phase(run,engine,source,pope,text):
    normal=answer_normalizer(config(ROOT/"data/exp7_textvqa/normalization.json"))
    item=pope[0]
    views=engine.visual(engine.pixels(ROOT/item["path"]))
    result=split_pope(engine,item,views)
    if {m:len(a) for m,a in result.items()}!={"fastv":4,"visionzip":4}:
        raise ValueError("Incomplete POPE intervention smoke")
    name,questions=next(iter(text.items()))
    rows=list(split_text(engine,questions[0],engine.visual(engine.pixels(ROOT/questions[0]["path"]))))
    if len(rows)!=8 or any(not 0<=vqa_score(answer,questions[0]["answers"],normal)<=1 for m,arm,answer in rows):
        raise ValueError("Incomplete TextVQA intervention smoke")
    save(run/"stage3_intervention_smoke.json",{"passed":True,"pope_views":8,"textvqa_views":8})
    with closing(checkpoint(run)) as db:
        records=Rows(db,"stage3","pope")
        for i,item in enumerate(pope,1):
            name=item["image"]
            if records.done(name): continue
            for condition in POPE3 if i<=100 else POPE3[:3]:
                px=standard(engine,source,name,condition,item["path"])
                for method,cases in split_pope(engine,item,engine.visual(px)).items():
                    for arm,logits in cases.items(): scores(records,condition,method,arm,item,logits)
            records.mark(name)
            if i%20==0 or i==len(pope): db.commit();print(f"Stage3 POPE {i}/{len(pope)}",flush=True)
        records=Rows(db,"stage3","textvqa")
        for i,(name,questions) in enumerate(text.items(),1):
            if records.done(name): continue
            for condition in ("clean","pgd_vis_eps4") if i<=150 else ("clean",):
                px=source.read(name,condition,engine,questions[0]["path"],kind="textvqa")
                views=engine.visual(px)
                for row in questions:
                    for method,arm,answer in split_text(engine,row,views):
                        put_text(records,condition,method,arm,name,row,answer,normal)
            records.mark(name)
            if i%20==0 or i==len(text): db.commit();print(f"Stage3 TextVQA {i}/{len(text)}",flush=True)


def measure(engine,item,method,arm):
    torch.cuda.synchronize()
    start=time.perf_counter()
    px=engine.pixels(ROOT/item["path"])
    if arm=="sel-jp50":
        orig,other=engine.visual(px)
    else:
        if arm=="both-jp50": px=jpeg(px)
        p,z,a,_=encode(engine,px,penultimate=True)
        orig=(p[0],z[0],a[0])
        other=orig
    select=None
    features=orig[1]
    if method=="fastv":
        select=text_select(engine,item,other[1]) if arm=="sel-jp50" else "native"
    if method=="visionzip":
        features=render(engine,orig[0],tape(other[0],normal_order(other[2])[:122]))
    _,first=greedy(engine,item,features,selected=select,steps=32,fixed=True,timing=True)
    finish=time.perf_counter()
    result={"ttft_ms":(first-start)*1000,"decode_ms":(finish-first)*1000,"total_ms":(finish-start)*1000,
            "new_tokens":32,"feature_cache":False,"views":2 if arm=="sel-jp50" else 1}
    if not 0<result["ttft_ms"]<result["total_ms"]: raise ValueError("Invalid TTFT/total")
    return result


def latency_phase(run,engine,text):
    roster=list(text.items())[:50]
    def trials(rep,i,row):
        order=np.random.default_rng(np.random.SeedSequence((42,rep,i))).permutation(len(LAT))
        for j in order:
            method,arm=LAT[j]
            yield method,arm,measure(engine,row,method,arm)
    for i,(_,items) in enumerate(roster[:5]):
        list(trials(0,i,items[0]))
        print(f"Latency warmup {i+1}/5",flush=True)
    save(run/"stage3_latency_smoke.json",{"passed":True,"warmups":5,"methods":len(LAT),"fixed_tokens":32})
    with closing(checkpoint(run)) as db:
        out=Rows(db,"latency","textvqa")
        for i,(name,rows) in enumerate(roster,1):
            if out.done(name): continue
            for rep in (1,2,3):
                for method,arm,seconds in trials(rep,i,rows[0]):
                    out.put("clean",method,arm,f"{name}|{rep}",dict(image_id=name,repeat=rep,**seconds))
            out.mark(name)
            if i%20==0 or i==len(roster): db.commit(); print(f"Latency {i}/50",flush=True)


def start(run,stage):
    _,pope,text=cohorts()
    with torch.inference_mode(),ExitStack() as stack:
        engine=Resident([q["text"] for q in pope[0]["questions"]],stack)
        source=FrozenImages()
        if stage=="w1": w1_phase(run,engine,source,pope,text)
        elif stage=="stage3": split_phase(run,engine,source,pope,text)
        elif stage=="latency": latency_phase(run,engine,text)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    parser.add_argument("stage",choices=("w1","stage3","latency"))
    args=parser.parse_args()
    start(args.run,args.stage)

