"""Prespecified paired image-cluster calculations for the primary and exploratory audits."""
import argparse
from collections import defaultdict
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3

import numpy as np
from sklearn.metrics import roc_auc_score

from assets import OUT100,OUT300,DRAWS,SEED,cohorts,save,HIST,EXP11,sql_ro

ARMS=("CC","CA","AC","AA")
NULLS=("Null-Uniform","Null-Band")


class Boot:
    def __init__(self,keys):
        self.labels=np.asarray([key.split("|",1)[0] for key in keys])
        self.names,self.image=np.unique(self.labels,return_inverse=True)
        self.draws=np.random.default_rng(SEED).integers(0,len(self.names),size=(DRAWS,len(self.names)))
        self.n=len(self.names)

    def estimate(self,y,mask=None):
        y=np.asarray(y,dtype=float)
        mask=np.ones(len(y),bool) if mask is None else np.asarray(mask,bool)
        n=int(mask.sum())
        index=self.image[mask]
        counts=np.bincount(index,minlength=self.n)
        totals=np.bincount(index,weights=y[mask],minlength=self.n)
        d=counts[self.draws].sum(axis=1)
        b=np.divide(totals[self.draws].sum(axis=1),d,out=np.full(DRAWS,np.nan),where=d>0)
        return (float(totals.sum()/n) if n else math.nan,b,n,int(np.count_nonzero(counts)))

    def auc(self, y, predictor, mask):
        labels=np.asarray(y,bool)[mask]
        scores=np.asarray(predictor,float)[mask]
        n=len(labels); group=self.image[mask]
        result=np.full(DRAWS,np.nan)
        if not n or labels.min()==labels.max(): return math.nan,result,n,len(set(group.tolist()))
        for i,draw in enumerate(self.draws):
            weights=np.bincount(draw,minlength=self.n)[group]
            if sum(weights[labels]) and sum(weights[~labels]):
                result[i]=roc_auc_score(labels,scores,sample_weight=weights)
        return float(roc_auc_score(labels,scores)),result,n,len(set(group.tolist()))


def record(stats, *, test=None):
    point,draws,n,images=stats
    draws=draws[np.isfinite(draws)]
    result={"estimate":None if not np.isfinite(point) else float(point),"questions":n,"images":images,
            "bootstrap_valid":len(draws),"bootstrap_total":DRAWS,"ci95":[None,None]}
    if len(draws):
        result["ci95"]=[float(x) for x in np.quantile(draws,[.025,.975])]
    if len(draws) and test is not None and np.isfinite(point):
        result["p_one_sided"]=(1+int(((draws-point)>=(point-test)).sum()))/(1+len(draws))
    if n and len(draws)<.95*DRAWS:
        result["unstable_bootstrap"]=True
    return result


def diff(a,b):
    return a[0]-b[0],a[1]-b[1],None,None


def fraction(a,b):
    point=(a[0]/b[0] if np.isfinite(a[0]) and np.isfinite(b[0]) and b[0]>0 else math.nan)
    out=np.divide(a[1],b[1],out=np.full(DRAWS,np.nan),where=np.isfinite(b[1])&(b[1]>0))
    return point,out,a[2],a[3]


def holm(entries):
    valid=[(name,values["p_one_sided"]) for name,values in entries.items() if values.get("p_one_sided") is not None]
    # Count planned endpoints in the family even if a data-gate leaves one unestimated.
    current=0.
    for i,(name,p) in enumerate(sorted(valid,key=lambda row:row[1])):
        current=max(current,min(1.,(len(entries)-i)*p))
        entries[name]["holm_p"]=current
        low=entries[name]["ci95"][0]
        entries[name]["passes"]=current<.05 and low is not None and low>entries[name].get("null",0)
    return entries


def bank(db,stage,dataset,cond,method,arm,*,required=True):
    result={k:json.loads(v) for k,v in db.execute(
        "SELECT item_key,payload FROM units WHERE stage=? AND dataset=? AND condition=? AND method=? AND defense=?",
        (stage,dataset,cond,method,arm))}
    if required and not result:
        raise KeyError(f"Missing bank {stage} {dataset} {cond} {method} {arm}")
    return result


def aligned(bank,keys,field="correct"):
    return np.asarray([bank[k][field] for k in keys])


def basic(boot,fc,pc,fa,pa):
    u=fc&pc
    cells={n:boot.estimate(x,u) for n,x in (
        ("ROB",fa&pa),("CSF",fa&~pa),("CSR",~fa&pa),("INH",~fa&~pa))}
    fx=boot.estimate(~fa,u)
    cols={"cells":{k:record(x) for k,x in cells.items()},
          "ASR_full_U":record(fx),"ASR_full_clean_correct":record(boot.estimate(~fa,fc)),
          "CSF_per_Full_fail":record(fraction(cells["CSF"],fx)),
          "CSF_share":record(fraction(cells["CSF"],boot.estimate(~pa,u))),
          "clean_accuracy":record(boot.estimate(pc)), "condition_accuracy":record(boot.estimate(pa)),
          "U":[int(u.sum()),len(set(boot.labels[u]))]}
    if u.any():
        assert abs(sum(x[0] for x in cells.values())-1)<1e-10
    return cols,u,cells["CSF"],fx


def factorial(boot,tables,mask):
    cc,ca,ac,aa=map(lambda a:np.asarray(a,dtype=float),tables)
    ef=(cc-ca+ac-aa)/2
    es=(cc-ac+ca-aa)/2
    if not np.allclose(ef+es,cc-aa,atol=1e-12,rtol=0):
        raise ValueError("Shapley closure failed")
    d={"CC":cc,"CA":ca,"AC":ac,"AA":aa,"delta":cc-aa,"E_F":ef,"E_S":es,
       "I":cc-ca-ac+aa,"E_F_minus_E_S":ef-es}
    raw={k:boot.estimate(v,mask) for k,v in d.items()}
    return {k:record(m) for k,m in raw.items()},raw


def c3(boot,full_c,prune_c,full_a,prune_a,clean_rows,full_scores):
    use=full_c&prune_c
    csf=full_a&~prune_a
    inh=~full_a&~prune_a
    prune_scores=np.asarray([row["score"] for row in clean_rows])
    predict={"dm_prune_clean":np.abs(full_scores)-np.abs(prune_scores),
             "m_full_clean":np.abs(full_scores)}
    for name in ("j_view_clean","band_gap_clean"):
        if all(name in row for row in clean_rows): predict[name]=np.asarray([row[name] for row in clean_rows])
    return (record(boot.auc(csf,predict["dm_prune_clean"],use),test=.5),
            {key:{endpoint:record(boot.auc(y,p, use)) for endpoint,y in (("CSF",csf),("INH",inh))}
             for key,p in predict.items() if key!="dm_prune_clean"},predict)


def strata(boot, U, full_adv, true_tuple):
    cc,ca,ac,aa=true_tuple
    csf=U&full_adv&~aa
    inherited=U&~full_adv&~aa
    states={}
    paths={}
    for name,mask in (("CSF",csf),("INH",inherited)):
        m,b=factorial(boot,true_tuple,mask)
        states[name]={"R_S":m["CA"],"R_F":m["AC"],"E_S":m["E_S"]}
        paths[name]=b["E_S"]
    states["delta_E_S"]=record(diff(paths["CSF"],paths["INH"]))
    return states


def condition_eval(db,cond,method,keys,*,full=True):
    b=Boot(keys)
    cl="cira_clean" if cond=="cira" else "clean"
    cfull=bank(db,"stage1","pope",cl,"full","orig")
    cprune=bank(db,"stage1","pope",cl,method,"orig")
    afull=bank(db,"stage1","pope",cond,"full","orig")
    aprune=bank(db,"stage1","pope",cond,method,"orig")
    fc,pc,fa,pa=(aligned(x,keys).astype(bool) for x in (cfull,cprune,afull,aprune))
    out,U,csf_rate,asr=basic(b,fc,pc,fa,pa)
    metadata={"fc":fc,"pc":pc,"fa":fa,"pa":pa,"U":U,
              "csf_rate":csf_rate,"asr":asr,"boots":b,"drop":b.estimate(pc.astype(float)-pa,U)}
    if method=="fixed_random" or not full:
        return out,metadata
    arm_banks=[bank(db,"stage1","pope",cond,method,k) for k in ARMS]
    arms=tuple(aligned(x,keys).astype(bool) for x in arm_banks)
    if not np.array_equal(arms[0],pc) or not np.array_equal(arms[-1],pa): raise ValueError("Formal CC/AA drift")
    actual,env=factorial(b,arms,U)
    out["factorial_U"]=actual
    out["exploratory_conditioned"]=strata(b,U,fa,arms)
    signs=np.asarray([1 if cprune[key]["label"]=="yes" else -1 for key in keys])
    margins=tuple(aligned(x,keys,"score")*signs for x in arm_banks)
    out["exploratory_margin_U"]=factorial(b,margins,U)[0]
    out["swaps"]={"mean_d":record(b.estimate(aligned(arm_banks[-1],keys,"d_swapped"))),
                  "band_expanded_pct":record(b.estimate(aligned(arm_banks[-1],keys,"band_expanded")))}
    enc={}
    reps={}
    for kind in NULLS:
        ac=np.stack([aligned(bank(db,"stage1","pope",cond,method,f"{kind}:{r}:AC"),keys) for r in range(5)])
        aa=np.stack([aligned(bank(db,"stage1","pope",cond,method,f"{kind}:{r}:AA"),keys) for r in range(5)])
        mt,raw=factorial(b,(arms[0],arms[1],ac.mean(0),aa.mean(0)),U)
        aux=b.estimate(fa*(1-aa.mean(0)),U)
        excess_s=diff(env["E_S"],raw["E_S"])
        excess_c=diff(csf_rate,aux)
        enc[kind]={"factorial_U":mt,"CSFR_U":record(aux),
                   "excess_E_S":record(excess_s,test=0),"excess_CSFR":record(excess_c,test=0),
                   "exploratory_conditioned_draw0":strata(b,U,fa,(arms[0],arms[1],ac[0].astype(bool),aa[0].astype(bool)))}
        reps[kind]=aa.mean(0)
    out["nulls"]=enc
    if method=="fastv" and cond in ("cira","pgd_vis_eps4"):
        main,extra,clean_scores=c3(b,fc,pc,fa,pa,[cprune[k] for k in keys],aligned(cfull,keys,"score"))
        out["c3_test"]=main
        out["exploratory_clean_predictors"]=extra
        ca,aa=arms[1],arms[-1]
        es=(arms[0].astype(float)-arms[2]+ca-aa)/2
        for_cov={"CSFR":fa&~pa,"E_S":es}
        for kind,mean in reps.items():
            for_cov[kind+"_excess_CSFR"]=fa*(mean-pa)
        quart={}
        masks={}
        if U.any():
            for s,vals in clean_scores.items():
                a,c=np.quantile(vals[U],[1/3,2/3])
                masks[s+"/lower"]=U&(vals<=a)
                masks[s+"/middle"]=U&(vals>a)&(vals<=c)
                masks[s+"/upper"]=U&(vals>c)
            f=clean_scores["m_full_clean"];d=clean_scores["dm_prune_clean"]
            fhigh=f>np.median(f[U]);dhigh=d>np.median(d[U])
            for i,j in ((0,0),(0,1),(1,0),(1,1)):
                masks[f"quadrant_full{i}_loss{j}"]=U&(fhigh==i)&(dhigh==j)
        for name,mask in masks.items():
            quart[name]={q:record(b.estimate(target,mask)) for q,target in for_cov.items()}
        out["exploratory_quantile_strata"]=quart
    return out,metadata


def matching(m,data,cohort):
    b=data["cira"]["boots"]
    c=data["cira"]
    condition="pgd_vis_eps4" if cohort=="shared_300" else "pgd_vis_eps2"
    o=data[condition]
    raw={}
    for tag,fn in (
        ("normalized_CSF",lambda row:fraction(row["csf_rate"],row["asr"])),
        ("absolute_CSF",lambda row:row["csf_rate"]),
        ("CSF_composition_share",lambda row:fraction(row["csf_rate"],b.estimate(~row["pa"],row["U"])))):
        raw[tag]=record(diff(fn(c),fn(o)),test=0)
    others={}
    def difference_from(condition):
        x=data[condition]
        return {"Full_ASR_U_difference":record(diff(c["asr"],x["asr"])),
                "CSFR_U_difference":record(diff(c["csf_rate"],x["csf_rate"])),
                "other_Full_ASR_U":record(x["asr"]),
                "other_CSF":record(x["csf_rate"])}
    if cohort=="shared_100":
        for name in ("adv_joint","pgd_vis_eps2"):
            others[name]=difference_from(name)
    else:
        candidates=sorted(k for k in data if k.startswith("gauss_sigma"))
        near=min(candidates,key=lambda k:abs(data[k]["asr"][0]-c["asr"][0]))
        for name in [near]:
            others[name]=difference_from(name)
        xp=np.array([data[k]["asr"][0] for k in candidates])
        yp=np.array([data[k]["csf_rate"][0] for k in candidates])
        bx=np.stack([data[k]["asr"][1] for k in candidates])
        by=np.stack([data[k]["csf_rate"][1] for k in candidates])
        def interpolate(x,y,v):
            good=np.isfinite(x)&np.isfinite(y)
            x=x[good];y=y[good]
            if len(x)<2 or not np.isfinite(v) or v<min(x) or v>max(x): return math.nan
            order=np.argsort(x,kind="stable")
            x=x[order];y=y[order]
            if len(set(x.tolist()))!=len(x): return math.nan
            return float(np.interp(v,x,y))
        val=interpolate(xp,yp,c["asr"][0])
        sim=np.array([interpolate(bx[:,r],by[:,r],c["asr"][1][r]) for r in range(DRAWS)])
        others["Gaussian_bracket_interpolated"]=record(diff(c["csf_rate"],(val,sim,None,None)))
    m1=min((k for k in data if k!="cira"),key=lambda k:abs(data[k]["drop"][0]-c["drop"][0]))
    return dict(M2_confirmatory=raw,M2_direct=others,M1_exploratory={"closest":m1,
            "pruned_accuracy_drop_difference":record(diff(c["drop"],data[m1]["drop"])),
            **difference_from(m1)})


def primary(run,db):
    _,pope,_=cohorts()
    group={}
    confirm={"C1":{},"C2":{},"C3":{}}
    for label,size,conditions in (("shared_300",300,OUT300),("shared_100",100,(*OUT300,*OUT100))):
        keys=sorted(x["image"]+"|"+str(q["question_id"]) for x in pope[:size] for q in x["questions"])
        ctx={}
        cells={}
        for cond in conditions:
            node={}
            for method in ("fastv","visionzip","fixed_random"):
                val,raw=condition_eval(db,cond,method,keys)
                node[method]=val
                if method=="fastv":ctx[cond]=raw
            cells[cond]=node
        mm=matching(cells,ctx,label)
        group[label]={"conditions":cells,"M2_M1":mm}
        for name,data in mm["M2_confirmatory"].items(): confirm["C2"][label+"/"+name]=data.copy()
        if label=="shared_300":
            for cond in ("cira","pgd_vis_eps4"):
                measured=cells[cond]["fastv"]
                entries={key:measured["nulls"][key]["excess_CSFR"] for key in NULLS}
                ci=[x["ci95"][0] for x in entries.values()]
                confirm["C1"][cond]=dict(null_models=entries,p_one_sided=max(x["p_one_sided"] for x in entries.values()),
                    ci95=[min(ci),max(x["ci95"][1] for x in entries.values())] if all(x is not None for x in ci) else [None,None],
                    ci_label="minimum lower and maximum upper; individual intervals stored by null",null=0)
                confirm["C3"][cond]={**measured["c3_test"],"null":.5}
    return dict(confirmatory={k:holm(v) for k,v in confirm.items()},exploratory_stage1_stage2=group)


def main(run,phase):
    with closing(sql_ro(run/"eval_exp12.sqlite")) as db:
        completed=db.execute("SELECT COUNT(*) FROM image_done WHERE stage='stage1' AND dataset='pope'").fetchone()[0]
        if completed!=300: raise RuntimeError(f"Full Stage1 required for prespecified summaries; {completed}/300 committed")
        trial=Boot(["a|0","a|1","b|0"])
        q=np.array([True,True,False])
        x,xr=basic(trial,q,q,q,q)[0:2]
        assert x["cells"]["ROB"]["estimate"]==1
        save(run/"stage2_smoke.json",{"passed":True,"cluster_images":2,"confirmed":300})
        result=primary(run,db)
        save(run/"metrics_primary.json",result)
    print("Primary C1–C3 and exploratory Stage1/2 tables committed.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    a=p.parse_args()
    main(a.run,"primary")

