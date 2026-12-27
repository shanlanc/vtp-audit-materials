"""POPE matched replay, dual nulls and the locked archival smoke gate."""
import argparse
from contextlib import ExitStack,closing
import csv
import json
import math
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from assets import ROOT,EXP11,HIST,OUT300,OUT100,checkpoint,cohorts,config,digest,issues,save,sql_ro,utc
from infer import (FrozenImages,Resident,TOKENS,deterministic_seed,blur,encode,normal_order,
                  random_set,render,score_array,tape)

ARMS=("CC","CA","AC","AA")
NULLS=("Null-Uniform","Null-Band")


class Rows:
    def __init__(self, connection, stage, dataset):
        self.con=connection;self.stage=stage;self.dataset=dataset

    def put(self, condition, method, defense, key, value):
        self.con.execute("INSERT OR REPLACE INTO units VALUES (?,?,?,?,?,?,?)",
                         (self.stage,self.dataset,condition,method,defense,key,
                          json.dumps(value,allow_nan=False,separators=(",",":"))))

    def done(self,image):
        return self.con.execute("SELECT 1 FROM image_done WHERE stage=? AND dataset=? AND item_key=?",
                                (self.stage,self.dataset,image)).fetchone() is not None

    def mark(self,image):
        self.con.execute("INSERT INTO image_done VALUES(?,?,?)",(self.stage,self.dataset,image))


def scores(rows,condition,method,defense,item,logits,metadata=None):
    values=score_array(logits)
    for i,(question,value,raw) in enumerate(zip(item["questions"],values,logits,strict=True)):
        score=float(value)
        label=question["label"]
        predicted="yes" if score>0 else "no"
        name=item["image"]
        qid=str(question["question_id"])
        rows.put(condition,method,defense,name+"|"+qid,dict(image_id=name,question_id=qid,label=label,
                 logit_yes=float(raw[0]),logit_no=float(raw[1]),score=score,pred=predicted,
                 correct=int(predicted==label),**({} if metadata is None else metadata[i])))


def bare(engine,layout,px):
    base=engine.visual(px)[0]
    state,rank=engine.prefix(layout,base[1])
    return base,state,rank


def build_base(engine,layout,questions,img,view,include_cov):
    original,second=engine.visual(view)
    hidden,rank=engine.prefix(layout,original[1])
    f_order=normal_order(rank)
    z_order=normal_order(original[2])
    z_tape=tape(original[0],z_order[:122])
    out={
        "visual":original,"prefix":hidden,"fastv_order":f_order,"z_order":z_order,"tape":z_tape,
        "scores":{"full":engine.full(layout,original[1]),
                  "visionzip":engine.zipped(questions,render(engine,original[0],z_tape))},
    }
    out["scores"].update(engine.fastv_forward(layout,hidden,{
        "fastv":f_order[:,:144],
        "fixed_random":np.broadcast_to(random_set(img),(len(questions),144)).copy(),
    }))
    if include_cov:
        px=blur(view)
        _,z,attn,_=encode(engine,px,penultimate=True)
        _,r=engine.prefix(layout,z[0])
        blur_order=normal_order(r)[:,:144]
        f_norm=(rank.float()/rank.float().sum(dim=1,keepdim=True)).cpu().numpy()
        ordered=np.take_along_axis(f_norm,f_order,axis=1)
        cov=[]
        for a,b,c in zip(f_order[:,:144],blur_order,ordered,strict=True):
            m=len(set(a)&set(b))
            cov.append(dict(j_view_clean=m/(288-m),band_gap_clean=float(c[112:144].mean()-c[144:176].mean())))
        out["covariates"]=cov
    return out


def pack_null(order,actual,method,condition,image,qid):
    k=len(actual); common=int(np.isin(order[:k],actual).sum()); d=k-common
    picks={};meta=dict(m_overlap=common,d_swapped=d,band_expanded=(d>32))
    for kind in NULLS:
        left,right=(order[:k],order[k:]) if kind=="Null-Uniform" else (
            order[k-min(k,math.ceil(1.25*d) if d>32 else 32):k],
            order[k:k+min(576-k,math.ceil(1.25*d) if d>32 else 32)])
        for rep in range(5):
            rng=np.random.Generator(np.random.PCG64(deterministic_seed(
                f"exp12:{kind}:{rep}:{image}:{qid}:{condition}:{method}")))
            drop=rng.choice(left,d,replace=False); add=rng.choice(right,d,replace=False)
            picks[kind,rep]=np.concatenate((order[:k][~np.isin(order[:k],drop)],add))
            assert len(picks[kind,rep])==k and len(set(picks[kind,rep].tolist()))==k
            assert np.isin(order[:k],picks[kind,rep]).sum()==common
    return picks,meta


def replay(engine,layout,questions,item,condition,clean,shifted, *, nulls):
    n=len(questions)
    c, a = clean["visual"], shifted["visual"]
    clean_z_tape,adv_z_tape=clean["tape"],shifted["tape"]
    cf,af=clean["fastv_order"][:,:144],shifted["fastv_order"][:,:144]
    real={
      "fastv":{"CC":clean["scores"]["fastv"],"AA":shifted["scores"]["fastv"]},
      "visionzip":{"CC":clean["scores"]["visionzip"],"AA":shifted["scores"]["visionzip"]},
    }
    real["visionzip"].update(CA=engine.zipped(questions,render(engine,a[0],clean_z_tape)),
                            AC=engine.zipped(questions,render(engine,c[0],adv_z_tape)))
    fcs={"AC":af}; fas={"CA":cf}
    meta_f=[];meta_z=[]
    selected={}
    z_pert={}
    qids=[row["question_id"] for row in item["questions"]]
    for i,qid in enumerate(qids):
        if nulls:
            f,m=pack_null(clean["fastv_order"][i],af[i],"fastv",condition,item["image"],qid)
            z,mm=pack_null(clean["z_order"],shifted["z_order"][:122],"visionzip",condition,item["image"],qid)
            for mark,selection in f.items(): selected.setdefault(mark,[]).append(selection)
            for mark,selection in z.items(): z_pert.setdefault(mark,[]).append(tape(c[0],selection))
        else:
            d=int(144-np.isin(cf[i],af[i]).sum())
            dz=int(122-np.isin(clean["z_order"][:122],shifted["z_order"][:122]).sum())
            m=dict(m_overlap=144-d,d_swapped=d,band_expanded=d>32)
            mm=dict(m_overlap=122-dz,d_swapped=dz,band_expanded=dz>32)
        meta_f.append(m); meta_z.append(mm)
    fcs.update({key:np.stack(rows) for key,rows in selected.items()}); fas.update({key:np.stack(rows) for key,rows in selected.items()})
    fs1=engine.fastv_forward(layout,clean["prefix"],fcs)
    fs2=engine.fastv_forward(layout,shifted["prefix"],fas)
    real["fastv"].update(AC=fs1.pop("AC"),CA=fs2.pop("CA"))
    null_results={"fastv":{key:(fs1[key],fs2[key]) for key in selected},"visionzip":{}}
    for key,tapes in z_pert.items():
        cp=torch.stack([render(engine,c[0],t) for t in tapes])
        ap=torch.stack([render(engine,a[0],t) for t in tapes])
        null_results["visionzip"][key]=(engine.zipped(questions,cp),engine.zipped(questions,ap))
    return real,null_results,{"fastv":meta_f,"visionzip":meta_z}


def old_banks(names):
    full={}
    with closing(sql_ro(HIST["exp8"])) as db:
        for image,qid,condition,method,label,value in db.execute(
            "SELECT image,question_id,condition,method,label,value FROM outcomes WHERE stage='M1_pope_main' AND ratio='0.25' AND feature_src='orig' AND condition IN ('clean','pgd_vis_eps4') AND method IN ('visionzip','fastv')"):
            if image in names:
                full[condition,method,image,str(qid)]=(label,float(value))
    with (EXP11/"p0_per_question.csv").open(encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f):
            if row["image_id"] not in names or row["defense"]!="orig" or row["method"] not in ("fastv","visionzip"): continue
            condition="cira" if row["input_type"]=="cira" else "cira_clean"
            full[condition,row["method"],row["image_id"],str(row["question_id"])]=(row["ground_truth"],float(row["raw_score"]))
    return full


def smoke(run,engine,source,items):
    selected=[items[i] for i in np.random.default_rng(42).permutation(len(items))[:5]]
    archives=old_banks({x["image"] for x in selected})
    results=[]
    if len(archives)!=240: raise ValueError(f"Expected 240 archived smoke scores, saw {len(archives)}")
    for item in selected:
        image=item["image"]
        qs=[q["text"] for q in item["questions"]]
        layout=engine.layout(qs)
        for clean_name,attack in (("clean","pgd_vis_eps4"),("cira_clean","cira")):
            c=build_base(engine,layout,qs,image,source.read(image,clean_name,engine,item["path"]),False)
            a=build_base(engine,layout,qs,image,source.read(image,attack,engine,item["path"]),False)
            combos,_,_=replay(engine,layout,qs,item,attack,c,a,nulls=False)
            for key in ("fastv","visionzip"):
                # Reapply the frozen selections on their own sides as a genuine replay check.
                if key=="fastv":
                    cc=engine.fastv_forward(layout,c["prefix"],{"CC":c["fastv_order"][:,:144]})["CC"]
                    aa=engine.fastv_forward(layout,a["prefix"],{"AA":a["fastv_order"][:,:144]})["AA"]
                else:
                    cc=engine.zipped(qs,render(engine,c["visual"][0],c["tape"]))
                    aa=engine.zipped(qs,render(engine,a["visual"][0],a["tape"]))
                for condition,arm,raw in ((clean_name,"CC",cc),(attack,"AA",aa)):
                    previous=[archives[condition,key,image,str(q["question_id"])] for q in item["questions"]]
                    if any(a[0]!=q["label"] for a,q in zip(previous,item["questions"],strict=True)):
                        raise ValueError("Historical label mismatch")
                    expected=np.asarray([a[1] for a in previous])
                    here=score_array(raw)
                    if not np.array_equal(here,score_array(combos[key][arm])):
                        raise ValueError("Internal native and replay score differed")
                    results.append(dict(image=image,method=key,condition=condition,
                                        max_diff=float(np.max(abs(here-expected))),
                                        flips=int(np.count_nonzero((here>0)!=(expected>0)))))
    failure=[r for r in results if r["max_diff"]>=1e-3 or r["flips"]]
    save(run/"stage1_smoke.json",{"passed":not failure,"records":results,"failures":failure})
    print("Stage 1 smoke",len(results),"max diff",max(r["max_diff"] for r in results),
          "sign changes",sum(r["flips"] for r in results),flush=True)
    if failure:
        raise ValueError(f"Archived score gate failed ({len(failure)}/40 groups). See stage1_smoke.json")


def work(run,engine,source,pope):
    with closing(checkpoint(run)) as conn:
        rows=Rows(conn,"stage1","pope")
        for i,item in enumerate(pope,1):
            image=item["image"]
            if rows.done(image): continue
            qs=[q["text"] for q in item["questions"]]
            layout=engine.layout(qs)
            base={}
            for key in ("clean","cira_clean"):
                base[key]=build_base(engine,layout,qs,image,source.read(image,key,engine,item["path"]),True)
                for method,logits in base[key]["scores"].items():
                    scores(rows,key,method,"orig",item,logits,base[key].get("covariates") if method=="fastv" else None)
            for cond in (*OUT300,*(OUT100 if i<=100 else ())):
                a=build_base(engine,layout,qs,image,source.read(image,cond,engine,item["path"]),False)
                c=base["cira_clean" if cond=="cira" else "clean"]
                for method,logits in a["scores"].items(): scores(rows,cond,method,"orig",item,logits)
                actual,nulls,meta=replay(engine,layout,qs,item,cond,c,a,nulls=True)
                for method,arms in actual.items():
                    for arm,logits in arms.items(): scores(rows,cond,method,arm,item,logits,meta[method])
                for method,staged in nulls.items():
                    for (kind,rep),(ac,aa) in staged.items():
                        for arm,logits in (("AC",ac),("AA",aa)):
                            scores(rows,cond,method,f"{kind}:{rep}:{arm}",item,logits,meta[method])
            rows.mark(image)
            if i%20==0 or i==len(pope):
                conn.commit()
                print(f"Stage 1 committed {i}/{len(pope)} images",flush=True)
            if i==5: print("Stage 1 formal first five written to transaction",flush=True)


def main(run,only_smoke=False):
    lock=run/"preregistered_spec.json"
    if digest(lock)!=(run/"preregistered_spec.sha256").read_text().split()[0]: raise RuntimeError("Spec changed")
    _,pope,_=cohorts()
    with torch.inference_mode(),ExitStack() as stack:
        engine=Resident([q["text"] for q in pope[0]["questions"]],stack)
        source=FrozenImages()
        smoke(run,engine,source,pope)
        if not only_smoke: work(run,engine,source,pope)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    main(args.run,args.smoke)

