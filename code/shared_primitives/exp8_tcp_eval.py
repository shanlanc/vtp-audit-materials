"""Forward-only token consistency purification evaluation on frozen inputs."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import time

import exp7_eval as previous

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_exp8"
FROZEN = ROOT / "results_exp7/frozen_attacks"
THRESHOLDS = ROOT / "results_exp7_smoke/thresholds.json"
VIS = previous.VIS
E2E = "pgd_e2e_eps4"
REST = ("pgd_eot_eps4","adv_match_j_5","adv_match_j_20","adv_selaware","adv_joint")
PRUNERS = ("full","visionzip","fastv","random")
SOURCES = ("orig","jp50","tcp_soft")
KEEP = 144
TOKENS = 576
QUANTS = (50,75,90,95,99)
COMPLETE = ("M0","M1_text_clean","M2_e2e","M1_pope_main",
            *("M2_"+name for name in REST),"M3_text_adv","M4","M5")
load, save = previous.load, previous.save


def guard():
    if shutil.disk_usage(ROOT).free < 6_000_000_000:
        raise RuntimeError("Data disk remaining below 6 GB")


def verify():
    guard()
    out = OUT / "frozen_integrity.json"
    try:
        marker = load(FROZEN / "ALL_FROZEN_DONE.json")
        if marker["smoke"] is not False:
            raise ValueError("Frozen completion marker refers to smoke")
        entries = load(FROZEN / "manifest.json")["entries"]
        pope,text = previous.collections()
        images = [row["image"] for row in pope["adversarial"]]
        cohorts = {"pope_adv_"+VIS:images,**{"pope_adv_"+condition:images[:100] for condition in (E2E,*REST)},
                   "textvqa_"+VIS:list(text)[:150]}
        if set(entries)!=set(cohorts) or len(images)!=300 or len(text)!=193:
            raise ValueError("Unexpected frozen or public data cohorts")
        if sum(len(text[name]) for name in list(text)[:150])!=237 or sum(map(len,text.values()))!=300:
            raise ValueError("Unexpected TextVQA cohort questions")
        if len({row["image"] for row in pope["calibration"]})!=300 or (
            {row["image"] for row in pope["calibration"]} &
            {row["image"] for name in ("adversarial","popular") for row in pope[name]}
        ):
            raise ValueError("Calibration split is not the 300-image zero-overlap cohort")
        paths = set()
        for name,roster in cohorts.items():
            if set(entries[name])!=set(roster):
                raise ValueError(f"Frozen roster differs for {name}")
            for image in roster:
                item = entries[name][image]
                path = (ROOT/item["file"]).resolve()
                if not path.is_relative_to(FROZEN.resolve()) or path.suffix!=".npy" or path in paths:
                    raise ValueError(f"Invalid or duplicate frozen path {path}")
                with path.open("rb") as handle:
                    if file_digest(handle,"sha256").hexdigest()!=item["sha256"]:
                        raise ValueError(f"Frozen SHA-256 mismatch {name} {image}")
                paths.add(path)
        if len(paths)!=1050 or paths!={p.resolve() for p in FROZEN.rglob("*.npy")}:
            raise ValueError("Expected exactly 1,050 listed frozen files")
        threshold = load(THRESHOLDS)
        if threshold["n"]!=300 or not math.isfinite(threshold["single"]):
            raise ValueError("Incorrect frozen image-level threshold")
    except (OSError,ValueError,KeyError,TypeError) as err:
        raise RuntimeError(f"Frozen input integrity check failed: {err}") from err
    result = {"count":len(paths),"cohorts":{name:len(rows) for name,rows in cohorts.items()},"image_gate":threshold,
              "manifest_sha256":sha256((FROZEN/"manifest.json").read_bytes()).hexdigest(),
              "calibration_overlap":0}
    save(out,result)
    print(f"Verified {len(paths)} frozen files, {len(cohorts)} conditions",flush=True)


def db(path):
    con = previous.database(path)
    con.execute("""CREATE TABLE IF NOT EXISTS token_info
                   (condition TEXT, image TEXT, vectors BLOB NOT NULL,
                    PRIMARY KEY (condition,image))""")
    return con


def array_record(con,condition,image,values):
    import numpy as np
    guard()
    vectors = np.asarray(values,dtype="<f4").reshape(-1,TOKENS)
    if not np.isfinite(vectors).all():
        raise ValueError(f"Non-finite token vectors {condition} {image}")
    with con:
        con.execute("INSERT INTO token_info VALUES(?,?,?)",(condition,image,vectors.tobytes()))


def token_done(con,condition,image):
    return con.execute("SELECT 1 FROM token_info WHERE condition=? AND image=?",(condition,image)).fetchone() is not None


def random_set(image_id):
    import numpy as np
    digest = sha256(f"42:{image_id}".encode()).digest()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(digest[:8],"little")))
    return np.sort(rng.choice(TOKENS,size=KEEP,replace=False))


def fuse(a,b,alpha):
    while alpha.ndim < a.ndim:
        alpha = alpha[...,None]
    return (1-alpha)*a+alpha*b


def weights(d,cal,method):
    if method=="tcp_hard":
        return (d>cal["q95"]).to(d.dtype)
    lo,hi = (cal["q50"],cal["q95"]) if method=="tcp_soft_wide" else (cal["q75"],cal["q99"])
    value = ((d-lo)/(hi-lo)).clamp(0,1)
    return value.mean().expand_as(value) if method=="tcp_uniform" else value


def cls_hook(layer,store,torch):
    attn = layer.self_attn
    cache = {}
    def q_capture(_mod,_args,out):
        cache["q"] = out[:,:1].reshape(out.size(0),1,attn.num_heads,attn.head_dim).transpose(1,2)
    def k_capture(_mod,_args,out):
        keys=out.reshape(out.size(0),out.size(1),attn.num_heads,attn.head_dim).transpose(1,2)
        scores=(cache.pop("q") @ keys.transpose(-1,-2))*attn.scale
        store.append(torch.softmax(scores,dim=-1,dtype=torch.float32)[:,:,0,1:].mean(dim=1))
    return attn.q_proj.register_forward_hook(q_capture),attn.k_proj.register_forward_hook(k_capture)


def encode(vision,pixels,*,penultimate=False,last=False):
    """Keep the Exp7 SDPA feature path and read a single CLS row from its Q/K tensors."""
    torch = vision.torch
    clip = vision.clip
    layers = clip.encoder.layers
    hidden = clip.pre_layrnorm(clip.embeddings((pixels-vision.mean)/vision.std))
    zip_attn, final_attn = [], []
    for index,layer in enumerate(layers):
        if index==len(layers)-1 and not last:
            break
        target = zip_attn if index==len(layers)-2 and penultimate else final_attn if index==len(layers)-1 else None
        with ExitStack() as hooks:
            if target is not None:
                for handle in cls_hook(layer,target,torch):
                    hooks.callback(handle.remove)
            hidden=layer(hidden,attention_mask=None)
        if index==len(layers)-2:
            pre=hidden[:,1:]
    z=vision.core.multi_modal_projector(pre)
    if z.shape!=(len(pixels),TOKENS,4096) or z.dtype!=torch.float32 or not z.isfinite().all().item():
        raise ValueError(f"Invalid projected tokens {tuple(z.shape)} {z.dtype}")
    return pre,z,zip_attn[0] if zip_attn else None,final_attn[0] if final_attn else None


def vision_pair(vision,pixels,core,**kwargs):
    jpeg=vision.aug.transform(pixels,"jpeg",50)
    pre,z,zip_attn,last=encode(vision,vision.torch.cat((pixels,jpeg)),**kwargs)
    return pre,z,zip_attn,last,core.distance(z[0],z[1])


def compress(vision,patches,importance):
    import torch.nn.functional as F
    t=vision.torch
    order=importance.argsort(descending=True,stable=True)
    dom=order[:122].sort().values
    rest=order[122:].sort().values
    count=KEEP-len(dom)
    centers=rest[t.arange(count,device=vision.device)*len(rest)//count]
    unchosen=rest[~t.isin(rest,centers)]
    normal=F.normalize(patches.float(),dim=-1)
    bucket=(normal[unchosen]@normal[centers].T).argmax(dim=-1)
    merged=t.stack([t.cat((patches[centers[i]][None,:],patches[unchosen[bucket==i]])).mean(dim=0)
                    for i in range(count)])
    z=vision.core.multi_modal_projector(t.cat((patches[dom],merged)))
    if z.shape!=(KEEP,4096) or not z.isfinite().all().item():
        raise ValueError(f"Invalid compressed token matrix {tuple(z.shape)}")
    return z


def source(vision,bank,src,cal,zip_enabled,alpha=None):
    pre,z,attn,_,d=bank
    if src in ("orig","jp50") and alpha is None:
        i=int(src=="jp50")
        packed=compress(vision,pre[i],attn[i]) if zip_enabled else None
        return z[i],packed
    alpha = weights(d,cal,src) if alpha is None else alpha
    packed = compress(vision,fuse(*pre,alpha),fuse(*attn,alpha)) if zip_enabled else None
    return fuse(*z,alpha),packed


def calibration(con,vision,core,rows):
    import numpy as np
    dest = OUT/"token_calibration.json"
    if dest.is_file():
        value=load(dest)
        if value["token_count"]!=300*TOKENS or value["q99"]<=value["q75"]+1e-6:
            raise ValueError("Saved token quantiles failed validation")
        return value
    for i,row in enumerate(rows,1):
        if not token_done(con,"calibration",row["image"]):
            pixels=vision.pixels({"path":ROOT/row["path"]})
            *_,d=vision_pair(vision,pixels,core)
            array_record(con,"calibration",row["image"],d.cpu().numpy())
        if i%25==0:
            print(f"Token calibration {i}/300 images",flush=True)
    vectors=[np.frombuffer(blob,dtype="<f4") for (blob,) in con.execute(
        "SELECT vectors FROM token_info WHERE condition='calibration'")]
    all_tokens=np.concatenate(vectors)
    quantiles=dict(zip((f"q{q}" for q in QUANTS),map(float,np.quantile(all_tokens,np.asarray(QUANTS)/100))))
    if len(all_tokens)!=172800 or quantiles["q99"]<=quantiles["q75"]+1e-6 or quantiles["q95"]<=quantiles["q50"]:
        raise ValueError("Calibration count or quantile gap invariant failed")
    value={"image_count":len(vectors),"token_count":len(all_tokens),"roster_overlap":0,
           "manifest_sha256":sha256((ROOT/"data/exp7_pope/manifest.json").read_bytes()).hexdigest(),**quantiles}
    save(dest,value)
    print("Token calibration "+json.dumps(value),flush=True)
    return value


def random_greedy(engine,smoke,rendered,z,keep):
    from transformers.cache_utils import DynamicCache

    t=engine.torch
    layout=smoke.short_layout(engine,engine.tokenizer.encode(rendered),TOKENS)
    state=engine.unpruned(layout,z.half())
    cache=DynamicCache()
    engine.text.config._attn_implementation="sdpa"
    keep=t.as_tensor(keep,device=engine.device)[None,:]
    offset=layout[0].size(1)
    result=[]
    for step in range(16):
        for index,layer in enumerate(engine.text.layers):
            state.hidden=layer(state.hidden,attention_mask=state.mask if step==0 else None,
                               position_ids=state.position,position_embeddings=state.rotary,
                               past_key_values=cache,use_cache=True)
            if step==0 and index==1:
                state=engine.prune(state,layout,keep)
        value=engine.model.lm_head(engine.text.norm(state.hidden[:,-1])).argmax(dim=-1)
        result.append(value.item())
        if result[-1]==engine.tokenizer.eos_token_id or step==15:
            break
        pos=t.tensor([[offset+step]],device=engine.device)
        state=engine.state(engine.text.embed_tokens(value[None,:]),pos,t.ones_like(pos,dtype=t.bool))
    return result


def score_pope(engine,core,smoke,prompt,questions,features,methods,keep):
    t=engine.torch
    z,zip_z=features
    qs=[q["text"] for q in questions]
    layout=engine.layout(qs)
    scores={}
    if "full" in methods:
        full=("full","all",0)
        raw,_=engine.variants(layout,z.half(),{}, {},(full,),list(range(len(qs))))
        scores["full"]=raw[full]
    if "visionzip" in methods:
        zip_logits=smoke.forward_prefill(engine,smoke.layout_batch(engine,qs,KEEP,prompt),zip_z)
        yes,no=engine.answer_ids
        scores["visionzip"]=(zip_logits[:,yes].float()-zip_logits[:,no].float()).cpu().numpy()
    prune=tuple(key for key in ("fastv","random") if key in methods)
    if prune:
        state=engine.unpruned(layout,z.half())
        with engine.layer(0) as layer:
            engine.apply(layer,state)
        with engine.layer(1) as layer:
            attention=engine.apply(layer,state,layout[3] if "fastv" in prune else None)
        selections={}
        if "fastv" in prune:
            selections["fastv"]=attention.argsort(dim=-1,descending=True,stable=True)[:,:KEEP]
        if "random" in prune:
            selections["random"]=t.as_tensor(keep,device=engine.device)[None,:].expand(len(qs),-1)
        states={name:engine.prune(state,layout,idx) for name,idx in selections.items()}
        for i in range(2,len(engine.text.layers)):
            with engine.layer(i) as layer:
                for state in states.values():
                    engine.apply(layer,state)
        scores.update({name:engine.ending_score(state) for name,state in states.items()})
    return scores


def plans(uniform=False,ablation=False):
    if ablation:
        return {mode:("visionzip","fastv") for mode in ("tcp_hard","tcp_soft_wide")}
    result=dict.fromkeys(SOURCES,PRUNERS)
    if uniform:
        result["tcp_uniform"]=("fastv",)
    return result


def evaluate(con,key,vision,engine,core,smoke,prompt,questions,pixels,cal,methods,normalize=None):
    stage,image,condition,ratio=key
    keep=random_set(image)
    bank=vision_pair(vision,pixels,core,penultimate=True)
    rows=[]
    for src,pruners in methods.items():
        features=source(vision,bank,src,cal,"visionzip" in pruners)
        if normalize is None:
            scores=score_pope(engine,core,smoke,prompt,questions,features,pruners,keep)
            for method,values in scores.items():
                rows.extend((q["question_id"],src,method,q["label"],float(v),"yes" if v>0 else "no")
                            for q,v in zip(questions,values))
        else:
            for q in questions:
                rendered=previous.text_prompt(q)
                for method in pruners:
                    z=features[int(method=="visionzip")]
                    if method=="random":
                        tokens=random_greedy(engine,smoke,rendered,z,keep)
                    else:
                        tokens,_=previous.greedy(engine,smoke,core,rendered,z,method)
                    answer=engine.tokenizer.decode(tokens,skip_special_tokens=True)
                    value=smoke.vqa_score(answer,q["answers"],normalize)
                    rows.append((q["question_id"],src,method,json.dumps(q["answers"],ensure_ascii=False),value,answer))
    if len(rows)!=len(questions)*sum(map(len,methods.values())):
        raise ValueError(f"Unexpected outcome count for {key}")
    guard()
    previous.commit(con,key,rows,{"risk":bank[-1].mean().item(),
                                  "random_index_sha256":sha256(keep.astype("<i4").tobytes()).hexdigest()})


def normalized_data(smoke):
    return smoke.answer_normalizer(load(ROOT/"data/exp7_textvqa/normalization.json"))


def selftest():
    import numpy as np
    x,y=np.arange(6).reshape(3,2),np.arange(6,12).reshape(3,2)
    assert np.array_equal(fuse(x,y,np.zeros(3)),x)
    assert np.array_equal(fuse(x,y,np.ones(3)),y)
    a=random_set("fixed")
    assert len(set(a))==KEEP and np.array_equal(a,random_set("fixed")) and not np.array_equal(a,random_set("other"))
    assert len(plans())==3 and sum(map(len,plans(True).values()))==13
    assert gate_source(.3,.3)=="orig" and gate_source(.4,.3)=="jp50"
    print("Dry run passed boundary, fixed Random sets, and gate routing",flush=True)


def gate_source(risk,threshold):
    return "jp50" if risk>threshold else "orig"


def span(values):
    import numpy as np
    return {"mean":float(np.mean(values)),"median":float(np.median(values)),
            "p5":float(np.quantile(values,.05)),"p95":float(np.quantile(values,.95))}


def smoke_run(con,vision,engine,core,smoke,prompt,pope,text,entries,cal):
    import numpy as np
    vectors=[]
    details=[]
    threshold=load(THRESHOLDS)["single"]
    out=OUT/"smoke"
    sc=sqlite3.connect(":memory:")
    sc.executescript("CREATE TABLE outcomes(stage,image,question_id,condition,feature_src,method,ratio,label,value,answer);"
                     "CREATE TABLE image_info(stage,image,condition,ratio,payload);")
    for i,item in enumerate(pope["adversarial"][:4],1):
        name=item["image"]
        px=previous.frozen_pixels(entries["pope_adv_"+E2E][name],vision)
        clean=vision.pixels({"path":ROOT/item["path"]})
        bank=vision_pair(vision,px,core,penultimate=True)
        old=previous.pair(vision,px,core)[1]
        feature_diff=float((bank[1]-old).abs().max().item())
        if feature_diff>1e-5:
            raise ValueError(f"Previous projected pair differs by {feature_diff}")
        eval_out={}
        max_diff={}
        for j,src in enumerate(("orig","jp50")):
            raw=source(vision,bank,src,cal,True)
            forced=source(vision,bank,"tcp_soft",cal,True,bank[-1].new_full((TOKENS,),j))
            expected=score_pope(engine,core,smoke,prompt,item["questions"],raw,PRUNERS,random_set(name))
            actual=score_pope(engine,core,smoke,prompt,item["questions"],forced,PRUNERS,random_set(name))
            max_diff[src]={method:float(np.max(abs(expected[method]-actual[method]))) for method in PRUNERS}
            if any(v!=0 for v in max_diff[src].values()):
                raise ValueError(f"Boundary logits are not identical: {max_diff}")
            eval_out[src]=expected["visionzip"]
        norm=(source(vision,bank,"tcp_soft",cal,False)[0].norm(dim=-1)/bank[1][0].norm(dim=-1))
        vectors.append(norm.cpu().numpy())
        gs=gate_source(bank[-1].mean().item(),threshold)
        online=score_pope(engine,core,smoke,prompt,item["questions"],source(vision,bank,gs,cal,True),
                          ("visionzip",),random_set(name))["visionzip"]
        gate_error=float(np.max(abs(online-eval_out[gs])))
        if gate_error!=0:
            raise ValueError(f"Offline Gate+VisionZip difference {gate_error}")
        for mode,pixels in (("clean",clean),(E2E,px)):
            key=("smoke",name,mode,"0.25")
            evaluate(sc,key,vision,engine,core,smoke,prompt,item["questions"],pixels,cal,plans(True))
        digests=[json.loads(r[0])["random_index_sha256"] for r in sc.execute(
            "SELECT payload FROM image_info WHERE image=?",(name,))]
        if len(digests)!=2 or len(set(digests))!=1:
            raise ValueError("Random retained set changed across frozen/clean conditions")
        details.append({"image":name,"boundary_max_abs_logit_diff":max_diff,"gate_source":gs,
                        "gate_max_abs_logit_diff":gate_error,"random_index_sha256":digests[0],
                        "seed_and_count":len(random_set(name)),"projected_exp7_max_abs_diff":feature_diff})
        print(f"Smoke frozen/clean POPE {i}/4",flush=True)
    name,questions=next(iter(text.items()))
    qpx=vision.pixels({"path":ROOT/questions[0]["path"]})
    qbank=vision_pair(vision,qpx,core,penultimate=True)
    qnorm=source(vision,qbank,"tcp_soft",cal,False)[0].norm(dim=-1)/qbank[1][0].norm(dim=-1)
    vectors.append(qnorm.cpu().numpy())
    evaluate(sc,("smoke",name,"text_clean","0.25"),vision,engine,core,smoke,prompt,questions,qpx,cal,plans(True),
             normalized_data(smoke))
    count=sc.execute("SELECT count(*) FROM outcomes").fetchone()[0]
    sc.close()
    if count!=(4*6*2+len(questions))*13:
        raise ValueError("Smoke base row count differs")
    result={"passed":True,"n_images":5,"pope_samples":details,"text_image":name,
            "text_questions":len(questions),"base_score_rows":count,
            "norm_token_count":len(vectors)*TOKENS,"tcp_token_norm_ratio":span(np.concatenate(vectors)),
            "gpu_peak_allocated_bytes":vision.torch.cuda.max_memory_allocated(),"token_calibration":cal}
    save(out/"summary.json",result)
    print(json.dumps(result),flush=True)


def diagnostics(con,vision,core,pope,text,entries,cal):
    ratios=("pope_adv_"+VIS,*("pope_adv_"+key for key in (E2E,*REST)))
    cohorts=[("pope_clean",[(row["image"],row["path"]) for row in pope["adversarial"]],ratios),
             ("text_clean",[(name,rows[0]["path"]) for name,rows in text.items()],("textvqa_"+VIS,))]
    for clean,records,groups in cohorts:
        for i,(name,path) in enumerate(records,1):
            group_keys=[key for key in groups if name in entries[key] and not token_done(con,key,name)]
            clean_needed=not token_done(con,clean,name)
            if clean_needed or group_keys:
                guard()
                px=vision.pixels({"path":ROOT/path})
                _,z,_,attention,d=vision_pair(vision,px,core,last=clean_needed)
                if clean_needed:
                    array_record(con,clean,name,[d.cpu().numpy(),attention[0].cpu().numpy()])
                for key in group_keys:
                    freezing=previous.frozen_pixels(entries[key][name],vision)
                    _,adv,_,_,dist=vision_pair(vision,freezing,core)
                    alpha=weights(dist,cal,"tcp_soft")
                    c_before=core.distance(adv[0],z[0])
                    c_after=core.distance(adv[1],z[0])
                    c_res=core.distance(adv[1],z[1])
                    c_tcp=core.distance(fuse(*adv,alpha),z[0])
                    matrix=vision.torch.stack((dist,c_before,c_after,c_res,c_tcp,c_before-c_after))
                    array_record(con,key,name,matrix.cpu().numpy())
            if i%20==0 or i==len(records):
                print(f"M0 {clean} {i}/{len(records)} images",flush=True)
    summarize_diagnostics(con,cal,pope)


def summarize_diagnostics(con,cal,pope):
    import numpy as np
    from scipy.stats import skew,spearmanr
    cut=np.asarray([cal[f"q{i}"] for i in QUANTS])
    labels=("0–q50","q50–q75","q75–q90","q90–q95","q95–q99",">q99")
    first100={row["image"] for row in pope["adversarial"][:100]}
    results={}
    def shape(d):
        def finite(a):
            return a[np.isfinite(a)].tolist()
        return {"std":previous.mean_ci(np.std(d,axis=-1).tolist()),
                "skew":previous.mean_ci(finite(skew(d,axis=-1,bias=True))),
                "q95":previous.mean_ci(np.quantile(d,.95,axis=-1).tolist()),
                "q99":previous.mean_ci(np.quantile(d,.99,axis=-1).tolist())}

    def corr(x,y):
        values = (spearmanr(a,b).statistic for a,b in zip(x,y))
        return previous.mean_ci([float(value) for value in values if math.isfinite(value)])

    for (condition,) in con.execute("SELECT DISTINCT condition FROM token_info"):
        keyed=[(name,np.frombuffer(blob,dtype="<f4").reshape(-1,TOKENS)) for name,blob in
               con.execute("SELECT image,vectors FROM token_info WHERE condition=? ORDER BY image",(condition,))]
        matrix=np.stack([value for _,value in keyed])
        ds=matrix[:,0]
        flat=ds.flatten()
        policy=np.clip((flat-cal["q75"])/(cal["q99"]-cal["q75"]),0,1)
        row={"n_images":len(ds),"n_tokens":flat.size,
             "d_distribution":{"mean":float(flat.mean(dtype=np.float64)),"median":float(np.median(flat)),
                "std":float(flat.std(dtype=np.float64)),"max":float(np.max(flat)),
                **{f"q{q}":float(np.quantile(flat,q/100)) for q in (75,90,95,99)}},
             "frac_gt_cal_q95":float((flat>cal["q95"]).mean()),"frac_gt_cal_q99":float((flat>cal["q99"]).mean()),
             "mean_alpha":float(policy.mean(dtype=np.float64)),"within_image_d":shape(ds)}
        if condition=="pope_clean":
            subset=np.stack([value[0] for name,value in keyed if name in first100]) if any(
                name in first100 for name,_ in keyed) else None
            if subset is not None:
                row["within_image_d_first100"]=shape(subset)
        if matrix.shape[1]==2:
            attn=matrix[:,1]
            overlap=[]
            for d,a in zip(ds,attn):
                rank_d=set(np.argsort(-d,kind="stable")[:KEEP])
                rank_a=set(np.argsort(-a,kind="stable")[:KEEP])
                overlap.append(len(rank_d&rank_a)/KEEP)
            row["high_attention_overlap"]=previous.mean_ci(overlap)
            row["high_attention_spearman"]=corr(ds,attn)
        elif matrix.shape[1]==6:
            field_names=("c_before","c_after","c_res","c_tcp","gain")
            row["pollution"]={name:previous.mean_ci(matrix[:,i].mean(axis=-1,dtype=np.float64).tolist())
                              for i,name in enumerate(field_names,1)}
            row["gain_spearman"]=corr(ds,matrix[:,5])
            bucket=np.searchsorted(cut,ds,side="left")
            gain=matrix[:,5]
            table=[]
            for i,label in enumerate(labels):
                member=bucket==i
                count=member.sum(axis=-1)
                total=np.where(member,gain,0).sum(axis=-1,dtype=np.float64)
                positive=(member&(gain>0)).sum(axis=-1)
                valid=count>0
                def ratio(numer):
                    return previous.cluster_ci(list(zip(numer[valid],count[valid])),
                                               lambda s:previous.safe_div(s[:,0],s[:,1]))
                table.append({"bin":label,"token_count":int(count.sum()),"mean_gain":ratio(total),
                              "positive_fraction":ratio(positive)})
            row["gain_bins"]=table
        results[condition]=row
    result={"quantiles":cal,"conditions":results,
            "high_attention_definition":"CLIP final layer, cross-head CLS attention, top 144; comparison is not OCR localization."}
    save(OUT/"token_diagnostics.json",result)
    return result


BENCH = ("full","fastv","visionzip","gate_fastv","tcp_fastv","tcp_visionzip")


def sample_latency(vision,engine,core,smoke,item,cal,thr,offset):
    t=engine.torch
    ordered=BENCH[offset%len(BENCH):]+BENCH[:offset%len(BENCH)]
    row={}
    for method in ordered:
        t.cuda.synchronize()
        t.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        px=vision.pixels({"path":ROOT/item["path"]})
        rendered=previous.text_prompt(item)
        if method in ("full","fastv"):
            _,batch,_,_=encode(vision,px)
            z=batch[0]
            pruner=method
        elif method=="visionzip":
            pre,_,attention,_=encode(vision,px,penultimate=True)
            z=compress(vision,pre[0],attention[0])
            pruner="visionzip"
        else:
            bank=vision_pair(vision,px,core,penultimate=method=="tcp_visionzip")
            if method=="gate_fastv":
                mode=gate_source(bank[-1].mean().item(),thr)
                z=bank[1][int(mode=="jp50")]
                row["gate_source"]=mode
                pruner="fastv"
            else:
                z,compressed=source(vision,bank,"tcp_soft",cal,method=="tcp_visionzip")
                if method=="tcp_visionzip":
                    z=compressed
                pruner=method.split("_",1)[1]
        tokens,first=previous.greedy(engine,smoke,core,rendered,z,pruner,steps=32,fixed=True,perf=True)
        stop=time.perf_counter()
        if len(tokens)!=32:
            raise ValueError("Latency did not produce 32 tokens")
        row[method]={"ttft_ms":(first-start)*1000,"decode_ms":(stop-first)*1000,"total_ms":(stop-start)*1000,
                     "peak_allocated_bytes":t.cuda.max_memory_allocated()}
    return row


def benchmark(con,vision,engine,core,smoke,text,cal):
    thr=load(THRESHOLDS)["single"]
    items=list(text.items())[:50]
    for i,(_,questions) in enumerate(items[:5],1):
        guard()
        sample_latency(vision,engine,core,smoke,questions[0],cal,thr,i-1)
        print(f"M4 warmup {i}/5",flush=True)
    for i,(image,questions) in enumerate(items,1):
        key=("M4",image,"clean","0.25")
        if previous.info(con,key) is None:
            guard()
            previous.commit(con,key,(),sample_latency(vision,engine,core,smoke,questions[0],cal,thr,i-1))
        print(f"M4 measured {i}/50",flush=True)


def latency_report(rows):
    import numpy as np
    stats=[]
    for method in BENCH:
        for field in ("ttft_ms","decode_ms","total_ms","peak_allocated_bytes"):
            values=[row[method][field] for row in rows]
            if values:
                stats.append({"method":method,"metric":field,"n_images":len(values),
                              "mean":float(np.mean(values)),"median":float(np.median(values)),
                              "p95":float(np.quantile(values,.95)),"maximum":max(values)})
    paired={}
    for method in ("tcp_visionzip","tcp_fastv"):
        paired[method+" / full"] = previous.cluster_ci([(row[method]["total_ms"],row["full"]["total_ms"]) for row in rows],
                                                       lambda a:previous.safe_div(a[:,0],a[:,1]))
    paired["tcp_fastv − gate_fastv TTFT (ms)"]=previous.mean_ci(
        [row["tcp_fastv"]["ttft_ms"]-row["gate_fastv"]["ttft_ms"] for row in rows])
    return {"measurements":stats,"comparisons":paired,
            "gate_counts":{mode:sum(row["gate_source"]==mode for row in rows) for mode in ("orig","jp50")}}


def gain_difference(base,new,base_r,new_r,label):
    def value(row):
        return row[1] if label=="VQA Accuracy" else float(row[0]==row[2])
    terms=[]
    for img in sorted(set(base)&set(new)&set(base_r)&set(new_r)):
        ids=sorted(set(base[img])&set(new[img])&set(base_r[img])&set(new_r[img]))
        if ids:
            terms.append((sum(value(new[img][q])-value(base[img][q])-value(new_r[img][q])+value(base_r[img][q])
                              for q in ids),len(ids)))
    return previous.cluster_ci(terms,lambda a:previous.safe_div(a[:,0],a[:,1]))


def report():
    pope,text=previous.collections()
    datafile=OUT/"eval.sqlite"
    con=db(datafile)
    data,features=previous.groups_from(con)
    cal=load(OUT/"token_calibration.json") if (OUT/"token_calibration.json").is_file() else {}
    diagnostics_data=load(OUT/"token_diagnostics.json") if (OUT/"token_diagnostics.json").is_file() else {}
    if cal and not diagnostics_data:
        diagnostics_data=summarize_diagnostics(con,cal,pope)
    con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    con.close()
    thr=load(THRESHOLDS)["single"]
    clean_pope = ("M1_pope_main","clean","0.25")
    clean_text = ("M1_text_clean","clean","0.25")
    vis = ("M1_pope_main",VIS,"0.25")
    e2e = ("M2_e2e",E2E,"0.25")
    eot = ("M2_pgd_eot_eps4","pgd_eot_eps4","0.25")
    match = ("M2_adv_match_j_5","adv_match_j_5","0.25")
    text_adv = ("M3_text_adv",VIS,"0.25")
    first100={row["image"] for row in pope["adversarial"][:100]}
    text150=set(list(text)[:150])
    def outcomes(key,src,pruner,include=None):
        out={}
        for image,banks in data.get(key,{}).items():
            if include is not None and image not in include:
                continue
            selected=gate_source(features[key,image]["risk"],thr) if src=="gate" else src
            qs=banks.get((selected,pruner))
            if qs:
                out[image]=qs
        return out
    def is_text(key):
        return key[0] in ("M1_text_clean","M3_text_adv") or (key[0]=="M5" and key[1]=="clean")
    def ci_table(metric_key=None):
        return "VQA Accuracy" if is_text(metric_key) else "Accuracy"
    clean_baseline=outcomes(clean_pope,"orig","full")
    rows=[]
    detectors=[]
    sets=[(key,"all",None) for key in data if key[0]!="M4"]
    sets.extend(((clean_pope,"pope_first_100",first100),(clean_text,"text_aligned_150",text150)))
    for key,scope,include in sets:
        groups=data.get(key,{})
        if not groups:
            continue
        used=set(groups) if include is None else set(groups)&include
        if not used:
            continue
        keys=sorted(set().union(*(set(group) for group in groups.values())))
        if key[0]!="M5":
            keys.extend(("gate",m) for m in PRUNERS)
            flags=[float(features[key,img]["risk"]>thr) for img in sorted(used)]
            detectors.append({"stage":key[0],"condition":key[1],"scope":scope,
                              "metric":"FPR" if key[1]=="clean" else "TPR",**previous.mean_ci(flags)})
        for src,pruner in keys:
            answers=outcomes(key,src,pruner,include)
            for metric,result in previous.metric_table(answers,clean_baseline,is_text(key)).items():
                rows.append({"stage":key[0],"condition":key[1],"scope":scope,"source":src,"pruner":pruner,
                             "questions":sum(map(len,answers.values())),"metric":metric,**result})
    contrasts=[]
    def label(key):
        return f"{key[0]}/{key[1]}"
    def paired(comp,key,a,b,include=None):
        metric=ci_table(key)
        first=outcomes(key,*a,include)
        second=outcomes(key,*b,include)
        value=previous.paired_difference(first,second,metric)
        common_questions=sum(len(set(first[img])&set(second[img])) for img in first.keys()&second.keys())
        contrasts.append({"id":comp,"condition":label(key),"contrast":"+".join(a)+" − "+"+".join(b),"metric":metric,
                          "questions":common_questions,**value})
    for comp,keys,others in (("C8",(clean_text,),("jp50","orig","gate")),
                             ("C9",(e2e,vis),("gate","jp50","orig")),
                             ("C10",(eot,),("orig","gate","jp50")),
                             ("C11",(match,),("orig","gate","jp50"))):
        for key in keys:
            for method in ("visionzip","fastv"):
                for src in others:
                    paired(comp,key,("tcp_soft",method),(src,method))
            if comp in ("C8","C9"):
                paired(comp,key,("tcp_soft","fastv"),("tcp_uniform","fastv"),first100 if key in (e2e,vis) else None)
    for key in (clean_pope,vis,e2e,clean_text):
        for method in PRUNERS:
            paired("C12",key,("tcp_soft",method),("orig",method))
        for method in ("visionzip","fastv"):
            for src in ("orig","jp50","tcp_soft","gate"):
                paired("C12",key,(src,method),(src,"random"))
            gain=gain_difference(outcomes(key,"orig",method),outcomes(key,"tcp_soft",method),
                                 outcomes(key,"orig","random"),outcomes(key,"tcp_soft","random"),ci_table(key))
            contrasts.append({"id":"C12","condition":label(key),"contrast":f"TCP gain ({method}) − TCP gain (random)",
                              "metric":ci_table(key),**gain})
    drop=[]
    attacks=[key for key in data if key[0]!="M5" and key[1]!="clean"]
    for key in attacks:
        baseline=clean_text if is_text(key) else clean_pope
        includes=text150 if is_text(key) else first100 if key[1]!=VIS else None
        for src in (*SOURCES,"tcp_uniform","gate"):
            for method in PRUNERS:
                a=outcomes(baseline,src,method,includes)
                b=outcomes(key,src,method,includes)
                if not a or not b:
                    continue
                aligned_questions=sum(len(set(a[im])&set(b[im])) for im in a.keys()&b.keys())
                drop.append({"condition":label(key),"source":src,"pruner":method,"questions":aligned_questions,
                             **previous.paired_difference(a,b,ci_table(key))})
    raw_latency=[features[("M4","clean","0.25"),image] for image in data.get(("M4","clean","0.25"),{})]
    timing=latency_report(raw_latency)
    for name,value in timing["comparisons"].items():
        contrasts.append({"id":"C13","condition":"TextVQA / 32 tokens","contrast":name,
                          "metric":"TTFT (ms)" if "TTFT" in name else "Total ratio",**value})
    results={"main":rows,"contrasts":contrasts,"aligned_accuracy_drop":drop,"detector":detectors,
             "latency":timing,"token_calibration":cal,"image_gate_threshold":thr}
    save(OUT/"eval_metrics.json",results)
    report_markdown(results,diagnostics_data)


def report_markdown(values,diagnostics_data):
    def number(x):
        return "未测" if x is None or x=="" else f"{x:.7g}" if isinstance(x,float) else str(x)
    def ci(x):
        return "未测" if x["value"] is None else f"{number(x['value'])} [{number(x['lower'])}, {number(x['upper'])}]"
    def table(header,rows):
        return ["| "+" | ".join(header)+" |","|"+"---|"*len(header),
                *("| "+" | ".join(map(number,row))+" |" for row in rows),""]
    status=load(OUT/"autopilot_status.json") if (OUT/"autopilot_status.json").is_file() else {}
    smoke=load(OUT/"smoke/summary.json") if (OUT/"smoke/summary.json").is_file() else {}
    conditions=diagnostics_data.get("conditions",{})
    lines=["# 实验 8 · 逐 Token 一致性净化（Phase 1）","",
           f"- 终态 {status.get('terminal','未记录')}。正式运行至收尾 {status.get('elapsed_seconds','未记录')} 秒。",
           f"- GPU {status.get('gpu','未记录')}。图级单侧门控阈值 {values['image_gate_threshold']}。",
           f"- 校准样本与分位数 {json.dumps(values['token_calibration'],ensure_ascii=False)}。","",
           "## 阶段","",*table(("阶段","状态","尝试","耗时（秒）","说明"),[
               (phase,row["state"],row.get("attempt"),row.get("elapsed_seconds"),row.get("reason") or "—")
               for phase,row in status.get("phases",{}).items()]),
           "## 投影、压缩与计算量","",
           "- Full、FastV、Random 在 4096 维多模态投影后融合。FastV 与 Random 均在 LLM 第 2 层后保留 144 个视觉 token。",
           "- VisionZip 风格（自实现，非官方代码）在 1024 维空间融合，随后压缩为 144 个 token 并投影，进入 LLM 第 0 层。"
           "使用 CLIP 倒数第二层的跨头平均 CLS 注意力。TCP 路径用同一逐 token 权重融合两视图注意力。"
           "注意力从 SDPA 前向的实际 Q/K 输出读取 CLS 行，和投影特征共用同一次双图视觉前向。"
           "主导 token 122 个，另外 22 个中心用余弦最近邻合并。",
           "- Random 按 SHA-256(42:图像 ID) 固定 PCG64 无放回集合，问题、条件、特征源与运行次数均不改变集合。"
           "FastV 的排名读取 LLM 第 2 层注意力，Random 不以该注意力排序。",
           "- 设 n 为含 576 个视觉 token 的序列长度，m 为含 144 个视觉 token 的长度，T=32。"
           "按原实验的近似，L(s)=4sd²+2s²d+2sdf（d=4096，f=11008）。"
           "Full 为 1，VisionZip 风格为 L(m)/L(n)，FastV 与 Random 为 [2L(n)+(T−2)L(m)]/[TL(n)]。"
           "此公式只计 LLM，视觉侧和 CPU 成本见延迟实测。",
           "- Gate 从同一图已经完成的 orig 与 jp50 结果选择。TCP-Uniform 与 TCP-Soft 的图级平均融合权重相同。"
           "本文 区间均为按图聚类的 1,000 次 bootstrap 95% 区间。","",
           "## 冒烟",""]
    if smoke:
        lines.append(f"- 5 张图，逐 token L2 范数比（融合后 / orig），{smoke['norm_token_count']} 个 token。"
                     f"{json.dumps(smoke['tcp_token_norm_ratio'],ensure_ascii=False)}。")
        bound=max(x for row in smoke["pope_samples"] for side in row["boundary_max_abs_logit_diff"].values() for x in side.values())
        gate=max(row["gate_max_abs_logit_diff"] for row in smoke["pope_samples"])
        lines.append(f"- 4 张 POPE 图的 4 种剪枝器，α=0/1 的最大绝对 logit 分数差为 {bound}。"
                     f"离线 Gate+VisionZip 最大差 {gate}。明细见 smoke/summary.json。")
    lines.extend(["","## C8–C13（预先声明）","",*table(
        ("对比","数据","配对差或比值","指标","图数","题数","估计 [95% CI]"),[
            (r["id"],r["condition"],r["contrast"],r["metric"],r["n_images"],r.get("questions","—"),ci(r)) for r in values["contrasts"]]),
        "## 主表与探索性分组",""])
    metrics=("Accuracy","F1","Precision","Recall","Yes-ratio","Flip-rate","VQA Accuracy")
    groups=defaultdict(dict)
    for r in values["main"]:
        k=tuple(r[name] for name in ("stage","condition","scope","source","pruner","n_images","questions"))
        groups[k][r["metric"]]=ci(r)
    lines.extend(table(("阶段","条件","切片","特征源","剪枝器","图数","题数",*metrics),[
        (*key,*(results.get(m,"—") for m in metrics)) for key,results in groups.items()]))
    lines.extend(["- pope_first_100 为前 100 张 POPE-Adv 清洁图，text_aligned_150 为与冻结 TextVQA 条件逐图逐题对齐的清洁切片。"
                  "Flip-rate 以同图同题的 POPE clean+orig Full 为基准。","",
                  "## 清洁对齐掉点与门控报警率（探索性）","",*table(
                      ("条件","特征源","剪枝器","图数","题数","Clean − frozen [95% CI]"),[
                          (r["condition"],r["source"],r["pruner"],r["n_images"],r["questions"],ci(r)) for r in values["aligned_accuracy_drop"]]),
                  *table(("阶段","条件","切片","指标","图数","估计 [95% CI]"),[
                      (r["stage"],r["condition"],r["scope"],r["metric"],r["n_images"],ci(r)) for r in values["detector"]]),
                  "## M0 逐 token 分布与净化收益（探索性）",""])
    columns=("mean","median","std","q75","q90","q95","q99","max")
    lines.extend(table(("条件","图数","token 数",*columns,">cal_q95",">cal_q99","平均 α"),[
        (key,r["n_images"],r["n_tokens"],*(r["d_distribution"][m] for m in columns),r["frac_gt_cal_q95"],
         r["frac_gt_cal_q99"],r["mean_alpha"]) for key,r in conditions.items()]))
    fields=("c_before","c_after","c_res","c_tcp","gain")
    lines.extend(table(("条件",*fields,"d 与 g 的逐图 Spearman"),[
        (key,*(ci(r["pollution"][field]) for field in fields),ci(r["gain_spearman"]))
        for key,r in conditions.items() if "pollution" in r]))
    lines.extend(table(("条件","校准桶","token 数","收益均值 [95% CI]","g>0 比例 [95% CI]"),[
        (key,b["bin"],b["token_count"],ci(b["mean_gain"]),ci(b["positive_fraction"]))
        for key,r in conditions.items() for b in r.get("gain_bins",[])]))
    lines.extend(["### 图像内分布与高注意力显著区","",*table(("条件","图数","std","偏度","q95","q99"),[
        (key,sub["std"]["n_images"],*(ci(sub[m]) for m in ("std","skew","q95","q99"))) for key,r in conditions.items()
        for sub in (r["within_image_d"],)])])
    match100=conditions.get("pope_clean",{}).get("within_image_d_first100")
    if match100:
        lines.extend(table(("配对清洁参照","图数","std","偏度","q95","q99"),[
            ("POPE clean 前 100 图",match100["std"]["n_images"],*(ci(match100[m]) for m in ("std","skew","q95","q99")))]))
    lines.extend(table(("条件","图数","Top-25% 重合率","逐图 Spearman"),[
        (k,r["n_images"],ci(r["high_attention_overlap"]),ci(r["high_attention_spearman"]))
        for k,r in conditions.items() if "high_attention_overlap" in r]))
    lines.extend(["- 高注意力显著区取 CLIP 最后一层 CLS 的跨头均值，重合率为交集大小除以 144。此指标不提供文字框标注。",""])
    latency=values["latency"]
    timing=["## M4 延迟（32 token，含解码）","",
            "- 每图取清单中的第一题。每种设置先预热 5 次，强制生成 32 token。TTFT 含图像读取、预处理、"
            "视觉编码及首 token，Decode 含之后 31 个 token。轮转六种跑法的执行顺序。延迟为毫秒，显存为字节。",
            f"- Gate 路径计数 {json.dumps(latency['gate_counts'])}。","",
            *table(("方法","指标","图数","均值","中位数","P95","最大值"),[
                (r["method"],r["metric"],r["n_images"],r["mean"],r["median"],r["p95"],r["maximum"])
                for r in latency["measurements"]])]
    (OUT/"latency_eval.md").write_text(f"# 实验 8 延迟\n\nGPU {status.get('gpu','未记录')}。\n\n"+"\n".join(timing)+"\n",encoding="utf-8")
    lines.extend(timing)
    lines.extend(["本轮仅测既有冻结攻击，尚未包含针对逐 token 融合的自适应攻击。",""])
    (OUT/"REPORT_exp8.md").write_text("\n".join(lines),encoding="utf-8")
    for name,rows in (("main_metrics.csv",values["main"]),("paired_comparisons.csv",values["contrasts"]),
                      ("aligned_accuracy_drop.csv",values["aligned_accuracy_drop"]),("latency.csv",latency["measurements"])):
        if not rows:
            continue
        with (OUT/name).open("w",encoding="utf-8",newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)


def perform(phase):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    os.environ["HF_HUB_OFFLINE"]="1"
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory<24_000_000_000:
        raise RuntimeError("CUDA GPU below 24 GB or unavailable")
    guard()
    core,prompt,VisionStudy,smoke=previous.imports()
    pope,text=previous.collections()
    entries=load(FROZEN/"manifest.json")["entries"]
    with torch.inference_mode(), ExitStack() as run:
        vision=VisionStudy("cuda:0")
        con=db(OUT/"eval.sqlite")
        run.callback(con.close)
        cal=calibration(con,vision,core,pope["calibration"])
        if phase=="M0":
            diagnostics(con,vision,core,pope,text,entries,cal)
            return
        engine=core.make_decoder("resident",run,batch=6)
        if phase=="smoke":
            smoke_run(con,vision,engine,core,smoke,prompt,pope,text,entries,cal)
            return
        if phase=="M4":
            benchmark(con,vision,engine,core,smoke,text,cal)
            return
        def text_group(condition,images,ablation=False):
            for i,name in enumerate(images,1):
                key=(phase,name,condition,"0.25")
                if previous.info(con,key) is None:
                    guard()
                    rows=text[name]
                    pixels=(vision.pixels({"path":ROOT/rows[0]["path"]}) if condition=="clean" else
                            previous.frozen_pixels(entries["textvqa_"+VIS][name],vision))
                    evaluate(con,key,vision,engine,core,smoke,prompt,rows,pixels,cal,
                             plans(uniform=condition=="clean",ablation=ablation),normalize)
                if i%10==0 or i==len(images):
                    print(f"{phase} text {condition} {i}/{len(images)}",flush=True)
        def pope_group(condition,limit,ablation=False):
            for i,row in enumerate(pope["adversarial"][:limit],1):
                name=row["image"]
                key=(phase,name,condition,"0.25")
                if previous.info(con,key) is None:
                    guard()
                    pixels=(vision.pixels({"path":ROOT/row["path"]}) if condition=="clean" else
                            previous.frozen_pixels(entries["pope_adv_"+condition][name],vision))
                    uniform=i<=100 and phase in ("M1_pope_main","M2_e2e")
                    evaluate(con,key,vision,engine,core,smoke,prompt,row["questions"],pixels,cal,
                             plans(uniform=uniform,ablation=ablation))
                if i%10==0 or i==limit:
                    print(f"{phase} POPE {condition} {i}/{limit}",flush=True)
        normalize=normalized_data(smoke) if phase in ("M1_text_clean","M3_text_adv","M5") else None
        if phase=="M1_text_clean":
            text_group("clean",list(text))
        elif phase=="M3_text_adv":
            text_group(VIS,list(text)[:150])
        elif phase=="M1_pope_main":
            pope_group("clean",300)
            pope_group(VIS,300)
        elif phase=="M5":
            text_group("clean",list(text),ablation=True)
            pope_group(VIS,100,ablation=True)
            pope_group(E2E,100,ablation=True)
        else:
            pope_group(E2E if phase=="M2_e2e" else phase[3:],100)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",nargs="?",choices=("verify","smoke","report",*COMPLETE))
    parser.add_argument("--dry_run",action="store_true")
    args=parser.parse_args()
    if args.dry_run:
        selftest()
    elif args.phase=="verify":
        verify()
    elif args.phase=="report":
        report()
    elif args.phase:
        perform(args.phase)
    else:
        parser.error("Select a phase or --dry_run")


if __name__=="__main__":
    main()
