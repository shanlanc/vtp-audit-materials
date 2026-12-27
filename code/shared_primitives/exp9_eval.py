"""Experiment 9A inference and evaluation on immutable frozen pixel inputs."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
from hashlib import file_digest, sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import time

import exp7_eval as e7
import exp8_tcp_eval as e8

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results_exp9"
F9=OUT/"frozen_attacks"
F7=ROOT/"results_exp7/frozen_attacks"
CAL=ROOT/"results_exp8/token_calibration.json"
GATE=ROOT/"results_exp7_smoke/thresholds.json"
HJK=("adv_vzip_hijack","adv_fastv_hijack")
EPS=("pgd_vis_eps2","pgd_vis_eps8")
E2E="pgd_e2e_eps4"
VIS="pgd_vis_eps4"
MATCH="adv_match_j_5"
FAMILIES=(VIS,MATCH)
PRUNERS=("full","fastv","visionzip")
QUALITY=("orig","jp50","jp75","jp90")
DOSES={f"alpha_{x:.2f}":x for x in (.25,.50,.75)}
BENCH=("full","fastv","visionzip","gate_fastv","tcp_fastv","tcp_visionzip")
STAGES=("N1","N2_eps","N2_pope_quality","N2_text_quality","N3","N4_iso","N4_dose","N5")
load,save=e7.load,e7.save


def guard():
    if shutil.disk_usage(ROOT).free<6_000_000_000:
        raise RuntimeError("Data disk below 6 GB")


def sources():
    pope,text=e7.collections()
    return pope["adversarial"][:100],text


def verify():
    guard()
    pope,text=sources()
    names=[row["image"] for row in pope]
    roster=set(names)
    conditions={f"pope_adv_{name}" for name in (*HJK,*EPS,*(f"{base}_s{s}" for base in FAMILIES for s in (1,2)))}
    checks={}
    try:
        for root,size in ((F9,800),(F7,1050)):
            marker=load(root/"ALL_FROZEN_DONE.json")
            entries=load(root/"manifest.json")["entries"]
            if marker["smoke"] is not False or (root==F9 and set(entries)!=conditions):
                raise ValueError(f"Unexpected frozen stage or conditions {root}")
            paths=set()
            for kind,rows in entries.items():
                if root==F9 and set(rows)!=roster:
                    raise ValueError(f"9A image roster mismatch {kind}")
                for name,rec in rows.items():
                    path=(ROOT/rec["file"]).resolve()
                    if not path.is_relative_to(root.resolve()) or path.suffix!=".npy" or path in paths:
                        raise ValueError(f"Invalid or duplicate frozen path {kind}/{name}")
                    with path.open("rb") as handle:
                        if file_digest(handle,"sha256").hexdigest()!=rec["sha256"]:
                            raise ValueError(f"SHA-256 mismatch {kind}/{name}")
                    paths.add(path)
            if len(paths)!=size or paths!={p.resolve() for p in root.rglob("*.npy")}:
                raise ValueError(f"{root} manifest coverage expected {size}, found {len(paths)}")
            checks[root.parent.name]={"files":len(paths),"sets":len(entries),
                                      "manifest_sha256":sha256((root/"manifest.json").read_bytes()).hexdigest()}
        if len(names)!=100 or sum(len(r["questions"]) for r in pope)!=600 or len(text)!=193 or sum(map(len,text.values()))!=300:
            raise ValueError("Unexpected POPE or TextVQA cohort size")
        exp7=load(F7/"manifest.json")["entries"]
        for name in (VIS,E2E,MATCH):
            if not roster<=set(exp7["pope_adv_"+name]):
                raise ValueError(f"Exp7 POPE roster is incomplete for {name}")
        if set(list(text)[:150])!=set(exp7["textvqa_"+VIS]) or sum(len(text[i]) for i in list(text)[:150])!=237:
            raise ValueError("TextVQA frozen/clean roster mismatch")
        thresholds=load(GATE)
        cal=load(CAL)
        if thresholds["single"]!=0.3172737658023834 or cal["token_count"]!=172800 or cal["q99"]<=cal["q75"]+1e-6:
            raise ValueError("Saved threshold or token calibration differs from the expected calibration")
        for name in ("run_env","exp7_meta_summary","selfcheck_exp9a","ref_attn_vzip_first3","ref_attn_fastv_q0_first3"):
            load(F9/(name+".json"))
    except (OSError,ValueError,TypeError,KeyError) as err:
        raise RuntimeError(f"Frozen input integrity check failed: {err}") from err
    save(OUT/"frozen_integrity.json",{"checks":checks,"gate":thresholds,"token_calibration":cal})
    print(json.dumps(checks),flush=True)


def layer_cost(s):
    d,m=4096,11008
    return 4*s*d*d+2*s*s*d+2*s*d*m


def iso_solution(text_lengths):
    n=sum(text_lengths)/len(text_lengths)
    fast=2*layer_cost(n+576)+30*layer_cost(n+144)
    low,high=144.,576.
    for _ in range(60):
        mid=(low+high)/2
        if 32*layer_cost(n+mid)<fast:
            low=mid
        else:
            high=mid
    exact=(low+high)/2
    count=round(exact)
    actual=32*layer_cost(n+count)
    gap=abs(actual-fast)/fast
    if gap>=.01:
        raise ValueError(f"Iso-FLOPs rounding error {gap}")
    dominant=round(count*122/144)
    return {"questions":len(text_lengths),"text_token_mean":n,"text_token_min":min(text_lengths),
            "text_token_max":max(text_lengths),"continuous_vision_tokens":exact,"vision_tokens":count,
            "dominant":dominant,"context":count-dominant,
            "fastv_cost":fast,"visionzip_cost":actual,"relative_gap":gap}


def text_lengths(engine,prompt,cohort):
    lengths=[]
    for row in cohort:
        for q in row["questions"]:
            encoded=engine.tokenizer.encode(prompt(q["text"]))
            if encoded.count(engine.image_id)!=1:
                raise ValueError("Prompt is missing one image placeholder")
            lengths.append(len(encoded)-1)
    if len(lengths)!=600:
        raise ValueError("Iso-FLOPs must solve on 600 real POPE questions")
    return lengths


def top(values,count):
    import numpy as np
    return np.argsort(-values,axis=-1,kind="stable")[...,:count]


def overlap(a,b):
    a,b=set(map(int,a)),set(map(int,b))
    return len(a&b)/len(a|b)


def fastv_prefix(engine,layout,z):
    state=engine.unpruned(layout,z.half())
    with engine.layer(0) as layer:
        engine.apply(layer,state)
    with engine.layer(1) as layer:
        scores=engine.apply(layer,state,layout[3])
    return state,scores.float().cpu().numpy()


def jpeg_reference(vision,pixels,quality):
    import numpy as np
    from PIL import Image

    # Independent decoding expectation using the same uint8 RGB and Pillow parameters.
    encoded=(pixels.mul(255).round().to(vision.torch.uint8).permute(0,2,3,1).contiguous().cpu().numpy())[0]
    with BytesIO() as buffer:
        Image.fromarray(encoded,mode="RGB").save(buffer,format="JPEG",quality=quality)
        buffer.seek(0)
        with Image.open(buffer) as image:
            rgb=np.array(image.convert("RGB"))
    return vision.torch.from_numpy(rgb.copy()).permute(2,0,1)[None].to(vision.device)


def smoke(vision,engine,core,smoke_base,prompt,pope,entries9):
    import numpy as np
    refs=[load(F9/"ref_attn_vzip_first3.json"),load(F9/"ref_attn_fastv_q0_first3.json")]
    rows=[]
    for kind,reference in zip(HJK,refs):
        if set(reference)!={i["image"] for i in pope[:3]}:
            raise ValueError(f"Different reference image roster {kind}")
        for row in pope[:3]:
            name=row["image"]
            pixels=e7.frozen_pixels(entries9["pope_adv_"+kind][name],vision)
            _,z,attn,_=e8.encode(vision,pixels,penultimate=True)
            expected=np.asarray(reference[name],dtype=np.float32)
            if expected.shape!=(576,) or not np.isfinite(expected).all():
                raise ValueError(f"Malformed attention reference {kind}/{name}")
            if kind==HJK[0]:
                observed=attn[0].cpu().numpy()
                count,limit=122,1e-5
            else:
                layout=engine.layout([row["questions"][0]["text"]])
                _,bank=fastv_prefix(engine,layout,z[0])
                observed=bank[0]
                count,limit=144,1e-4
            diff=float(np.max(np.abs(expected-observed)))
            jac=overlap(top(expected,count),top(observed,count))
            rows.append({"condition":kind,"image":name,"max_abs_diff":diff,"top_k":count,"jaccard":jac,
                         "passed":diff<limit and (kind==HJK[0] or jac>=.99)})
            print(f"Smoke attention {kind}/{name} diff={diff:.10g}, J={jac:.9g}",flush=True)
    jpeg=[]
    for row in pope[:5]:
        pixels=vision.pixels({"path":ROOT/row["path"]})
        for quality in (75,90):
            test=vision.aug.transform(pixels,"jpeg",quality)
            expected=jpeg_reference(vision,pixels,quality)
            actual=test.mul(255).round().to(vision.torch.uint8)
            byte_diff=(actual.to(vision.torch.int16)-expected.to(vision.torch.int16)).abs().max().item()
            diff=(test-expected.float().div_(255)).abs().max().item()
            bounds=[test.min().item(),test.max().item()]
            jpeg.append({"image":row["image"],"quality":quality,"max_abs_diff":diff,
                         "max_rgb_byte_diff":byte_diff,"min":bounds[0],"max":bounds[1],
                         "passed":diff==0 and byte_diff==0 and 0<=bounds[0]<=bounds[1]<=1})
    solved=iso_solution(text_lengths(engine,prompt,pope))
    save(OUT/"iso_flops_9a.json",solved)
    result={"passed":all(r["passed"] for r in rows+jpeg),"images":5,"attention":rows,"jpeg":jpeg,"iso_flops":solved}
    save(OUT/"eval_smoke/summary.json",result)
    if not result["passed"]:
        raise ValueError("Mandatory smoke failed; see eval_smoke/summary.json")
    print(json.dumps(result),flush=True)


def dry_run():
    result=iso_solution([12,20,28])
    assert result["relative_gap"]<.01 and result["dominant"]+result["context"]==result["vision_tokens"]
    assert overlap([0,1],[1,2])==1/3
    print("Dry-run arithmetic and ranking checks passed",flush=True)


def vzip(vision,patches,attention,count=144,dominant=122):
    if count==144 and dominant==122:
        return e8.compress(vision,patches,attention)
    import torch.nn.functional as F
    t=vision.torch
    order=attention.argsort(descending=True,stable=True)
    main=order[:dominant].sort().values
    rest=order[dominant:].sort().values
    contexts=count-dominant
    centers=rest[t.arange(contexts,device=vision.device)*len(rest)//contexts]
    other=rest[~t.isin(rest,centers)]
    unit=F.normalize(patches.float(),dim=-1)
    assignment=(unit[other]@unit[centers].T).argmax(dim=-1)
    merged=t.stack([t.cat((patches[c][None,:],patches[other[assignment==i]])).mean(dim=0)
                    for i,c in enumerate(centers)])
    z=vision.core.multi_modal_projector(t.cat((patches[main],merged)))
    if z.shape!=(count,4096) or not z.isfinite().all().item():
        raise ValueError(f"Invalid compressed matrix {tuple(z.shape)}")
    return z


def pope_scores(engine,smoke_base,prompt,questions,z,zipped,methods,keep):
    t=engine.torch
    qs=[row["text"] for row in questions]
    layout=engine.layout(qs)
    scores={}
    indices=None
    if "full" in methods:
        key=("full","all",0)
        scores["full"]=engine.variants(layout,z.half(),{}, {},(key,),list(range(len(qs))))[0][key]
    for method in ("visionzip","visionzip_iso"):
        if method in methods:
            compressed=zipped[method]
            logits=smoke_base.forward_prefill(engine,smoke_base.layout_batch(engine,qs,len(compressed),prompt),compressed)
            yes,no=engine.answer_ids
            scores[method]=(logits[:,yes].float()-logits[:,no].float()).cpu().numpy()
    if "fastv" in methods or "random" in methods:
        if "fastv" in methods:
            state,attention=fastv_prefix(engine,layout,z)
            indices=top(attention,144)
        else:
            state=engine.unpruned(layout,z.half())
            for j in range(2):
                with engine.layer(j) as layer:
                    engine.apply(layer,state)
        selected={}
        if "fastv" in methods:
            selected["fastv"]=t.as_tensor(indices,device=engine.device)
        if "random" in methods:
            selected["random"]=t.as_tensor(keep,device=engine.device)[None,:].expand(len(qs),-1)
        states={method:engine.prune(state,layout,ids) for method,ids in selected.items()}
        for j in range(2,len(engine.text.layers)):
            with engine.layer(j) as layer:
                for s in states.values():
                    engine.apply(layer,s)
        scores.update({method:engine.ending_score(s) for method,s in states.items()})
    return scores,indices


def reused(src_db,key,methods,target_qids):
    if src_db is None:
        return [],None
    data=e7.info(src_db,key)
    if data is None:
        return [],None
    stage,image,condition,ratio=key
    rows=[]
    for view,pruners in methods.items():
        for method in pruners:
            matches=src_db.execute("""SELECT question_id,feature_src,method,label,value,answer FROM outcomes
                WHERE (stage,image,condition,ratio,feature_src,method)=(?,?,?,?,?,?)""",
                (stage,image,condition,ratio,view,method)).fetchall()
            labels={str(row[0]):row[3] for row in matches}
            if labels==target_qids:
                rows.extend(matches)
    return rows,data.get("risk")


def make_views(vision,core,px,plan):
    bank=e8.vision_pair(vision,px,core,penultimate=True)
    pre,z,attention,_,d=bank
    result={"orig":(pre[0],z[0],attention[0]),"jp50":(pre[1],z[1],attention[1])}
    quality=[key for key in ("jp75","jp90") if key in plan]
    if quality:
        pair=vision.torch.cat([vision.aug.transform(px,"jpeg",int(key[2:])) for key in quality])
        p,zq,a,_=e8.encode(vision,pair,penultimate=True)
        result.update({key:(p[i],zq[i],a[i]) for i,key in enumerate(quality)})
    for key in plan.keys()&DOSES.keys():
        a=d.new_full(d.shape,DOSES[key])
        result[key]=(e8.fuse(*pre,a),e8.fuse(*z,a),e8.fuse(*attention,a))
    return result,d.mean().item()


def mechanism(vision,engine,core,questions,clean,raw,adv_indices,clean_data=None):
    import numpy as np

    if clean_data is None:
        _, clean_z, clean_attn, _=e8.encode(vision,clean,penultimate=True)
        layout=engine.layout([row["text"] for row in questions])
        _,clean_fast=fastv_prefix(engine,layout,clean_z[0])
        clean_data=(clean_z[0],top(clean_attn[0].cpu().numpy(),122),top(clean_fast,144))
    clean_z,clean_vis,clean_fast=clean_data
    _, z, attention=raw
    dist=core.distance(z,clean_z).cpu().numpy()
    dom=top(attention.cpu().numpy(),122)
    return {"visionzip_jaccard":overlap(dom,clean_vis),
            "fastv_jaccard":float(np.mean([overlap(a,b) for a,b in zip(adv_indices,clean_fast)])),
            "visionzip_retained_pollution":float(dist[dom].mean(dtype=np.float64)),
            "fastv_retained_pollution":float(dist[adv_indices].mean(dtype=np.float64))},clean_data


def evaluate(con,key,vision,engine,core,smoke_base,prompt,questions,px,plan,*,old_db=None,old_key=None,
             clean=None,normalize=None,iso=None):
    stage,image,condition,ratio=key
    unique={str(q["question_id"]):(q["label"] if normalize is None else json.dumps(q["answers"],ensure_ascii=False))
            for q in questions}
    rows,risk=reused(old_db,old_key,plan,unique)
    counted={(row[1],row[2]) for row in rows}
    todo={src:[m for m in methods if (src,m) not in counted] for src,methods in plan.items()}
    payload={"reused":[list(pair) for pair in sorted(counted)],"reference":list(old_key) if counted else None}
    if any(todo.values()):
        built,risk=make_views(vision,core,px,todo)
        clean_data=None
        for src,methods in todo.items():
            if not methods:
                continue
            pre,z,attn=built[src]
            zipped={}
            if "visionzip" in methods:
                zipped["visionzip"]=vzip(vision,pre,attn)
            if "visionzip_iso" in methods:
                zipped["visionzip_iso"]=vzip(vision,pre,attn,iso["vision_tokens"],iso["dominant"])
            if normalize is None:
                score,retained=pope_scores(engine,smoke_base,prompt,questions,z,zipped,methods,e8.random_set(image))
                for method,vals in score.items():
                    rows.extend((q["question_id"],src,method,q["label"],float(value),"yes" if value>0 else "no")
                                for q,value in zip(questions,vals))
                if clean is not None:
                    values,clean_data=mechanism(vision,engine,core,questions,clean,built[src],retained,clean_data)
                    payload.setdefault("mechanism",{})[src]=values
            else:
                for q in questions:
                    ran=e7.text_prompt(q)
                    for method in methods:
                        tokens,_=e7.greedy(engine,smoke_base,core,ran,zipped.get(method,z),method)
                        answer=engine.tokenizer.decode(tokens,skip_special_tokens=True)
                        value=smoke_base.vqa_score(answer,q["answers"],normalize)
                        rows.append((q["question_id"],src,method,unique[str(q["question_id"])],value,answer))
    if len(rows)!=len(questions)*sum(map(len,plan.values())) or risk is None:
        raise ValueError(f"Incomplete inference bank {key}")
    guard()
    e7.commit(con,key,rows,{"risk":risk,**payload})


def clock_sample():
    import subprocess
    args=["nvidia-smi","--query-gpu=temperature.gpu,clocks.current.graphics,clocks.current.sm,clocks.current.memory",
          "--format=csv,noheader,nounits"]
    text=subprocess.check_output(args,text=True,timeout=10).splitlines()[0]
    return {k:int(v.strip()) for k,v in zip(("temp_c","graphics_mhz","sm_mhz","memory_mhz"),text.split(","))}


def latency_run(con,vision,engine,core,smoke_base,text,cal):
    import numpy as np

    thr=load(GATE)["single"]
    cohort=list(text.items())[:50]
    def trial(item,seed):
        rng=np.random.default_rng(seed)
        order=tuple(rng.permutation(BENCH).tolist())
        # The Exp8 helper uses its module tuple to order the complete timed methods.
        previous=e8.BENCH
        e8.BENCH=order
        try:
            return order,e8.sample_latency(vision,engine,core,smoke_base,item,cal,thr,0)
        finally:
            e8.BENCH=previous
    for i,(_,rows) in enumerate(cohort[:5],1):
        guard()
        trial(rows[0],np.random.SeedSequence((42,0,i)))
        print(f"N5 warmup {i}/5",flush=True)
    for rep in range(1,4):
        for i,(image,rows) in enumerate(cohort,1):
            key=("N5",image,f"repeat_{rep}","0.25")
            if e7.info(con,key) is None:
                guard()
                before=clock_sample()
                order,results=trial(rows[0],np.random.SeedSequence((42,rep,i)))
                after=clock_sample()
                e7.commit(con,key,(),{"round":rep,"order":order,"before":before,"after":after,"measurements":results})
            print(f"N5 round {rep}/3, image {i}/50",flush=True)


def evaluate_stage(phase,con,vision,engine,core,smoke_base,prompt,pope,text,e9,prior):
    imported=ROOT/"results_exp8/eval.sqlite"
    with ExitStack() as cleanup:
        cache=None
        if imported.is_file():
            cache=sqlite3.connect(imported.as_uri()+"?mode=ro&immutable=1",uri=True)
            cleanup.callback(cache.close)

        def pixels(row,condition,frozen):
            if condition=="clean":
                return vision.pixels({"path":ROOT/row["path"]})
            return e7.frozen_pixels(frozen[row.get("image") or Path(row["path"]).name],vision)

        def pope_group(condition,plan,entries=None,old_db=None,old_stage=None,old_condition=None,clean=False,iso=None):
            for i,row in enumerate(pope,1):
                image=row["image"]
                key=(phase,image,condition,"0.25")
                if e7.info(con,key) is None:
                    guard()
                    base_condition=old_condition if old_condition is not None else condition
                    old_key=(old_stage,image,base_condition,"0.25")
                    source_condition="clean" if entries is None else condition
                    evaluate(con,key,vision,engine,core,smoke_base,prompt,row["questions"],pixels(row,source_condition,entries),
                             plan,old_db=old_db,old_key=old_key,
                             clean=pixels(row,"clean",None) if clean else None,iso=iso)
                if i%10==0 or i==100:
                    print(f"{phase} {condition} {i}/100",flush=True)

        def text_group(condition,plan,old_db=None,old_stage=None):
            normalize=e8.normalized_data(smoke_base)
            names=list(text) if condition=="clean" else list(text)[:150]
            frozen=None if condition=="clean" else prior["textvqa_"+VIS]
            for i,image in enumerate(names,1):
                key=(phase,image,condition,"0.25")
                if e7.info(con,key) is None:
                    guard()
                    evaluate(con,key,vision,engine,core,smoke_base,prompt,text[image],pixels(text[image][0],condition,frozen),
                             plan,old_db=old_db,old_key=(old_stage,image,condition,"0.25"),normalize=normalize)
                if i%10==0 or i==len(names):
                    print(f"{phase} TextVQA {condition} {i}/{len(names)}",flush=True)

        pair=dict.fromkeys(("orig","jp50"),PRUNERS)
        quality=dict.fromkeys(QUALITY,PRUNERS)
        if phase=="N1":
            for cond in HJK:
                pope_group(cond,dict.fromkeys(("orig","jp50"),(*PRUNERS,"random")),e9["pope_adv_"+cond],clean=True)
        elif phase=="N2_eps":
            for cond,source in (("clean",None),(EPS[0],e9),(VIS,prior),(EPS[1],e9)):
                from_old=cond in ("clean",VIS)
                pope_group(cond,pair,source["pope_adv_"+cond] if source else None,
                           cache if from_old else None,"M1_pope_main" if from_old else None)
        elif phase=="N2_pope_quality":
            for cond in ("clean",VIS,E2E):
                source_db=con if cond in ("clean",VIS) else cache
                source_stage="N2_eps" if cond in ("clean",VIS) else "M2_e2e"
                pope_group(cond,quality,prior["pope_adv_"+cond] if cond!="clean" else None,source_db,source_stage)
        elif phase=="N2_text_quality":
            text_group("clean",quality,cache,"M1_text_clean")
            text_group(VIS,quality,cache,"M3_text_adv")
        elif phase=="N3":
            for cond in FAMILIES:
                stage="N2_eps" if cond==VIS else "M2_adv_match_j_5"
                pope_group(cond+"_s0",pair,prior["pope_adv_"+cond],con if cond==VIS else cache,stage,cond)
                for seed in (1,2):
                    key=f"{cond}_s{seed}"
                    pope_group(key,pair,e9["pope_adv_"+key])
        elif phase=="N4_iso":
            iso=load(OUT/"iso_flops_9a.json")
            measured=iso_solution(text_lengths(engine,prompt,pope))
            if measured!=iso:
                raise ValueError("Tokenizer-derived Iso-FLOPs solution changed after smoke")
            for cond in ("clean",VIS,E2E):
                pope_group(cond,dict.fromkeys(("orig","jp50"),("visionzip_iso","fastv")),
                           prior["pope_adv_"+cond] if cond!="clean" else None,con,"N2_pope_quality",iso=iso)
        elif phase=="N4_dose":
            plan=dict.fromkeys(("orig","jp50",*DOSES),("fastv","visionzip"))
            pope_group(E2E,plan,prior["pope_adv_"+E2E],con,"N2_pope_quality")
            text_group("clean",plan,con,"N2_text_quality")
        elif phase=="N5":
            latency_run(con,vision,engine,core,smoke_base,text,load(CAL))
        else:
            raise ValueError(f"Unexpected phase {phase}")


def execute(phase):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    os.environ["HF_HUB_OFFLINE"]="1"
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory<24_000_000_000:
        raise RuntimeError("CUDA GPU unavailable or below 24 GB")
    guard()
    core,prompt,VisionStudy,smoke_base=e7.imports()
    pope,text=sources()
    e9=load(F9/"manifest.json")["entries"]
    e7_inputs=load(F7/"manifest.json")["entries"]
    with torch.inference_mode(), ExitStack() as stack:
        vision=VisionStudy("cuda:0")
        engine=core.make_decoder("resident",stack,batch=6)
        if phase=="smoke":
            smoke(vision,engine,core,smoke_base,prompt,pope,e9)
        else:
            con=e7.database(OUT/"eval_9a.sqlite")
            stack.callback(con.close)
            evaluate_stage(phase,con,vision,engine,core,smoke_base,prompt,pope,text,e9,e7_inputs)


def latency_stats(data,probs):
    import numpy as np

    grouped=defaultdict(list)
    rows=[]
    rounds=[]
    sensors=[]
    for key,images in data.items():
        if key[0]!="N5":
            continue
        for image in images:
            rec=probs[key,image]
            grouped[image].append(rec)
            for name,x in (("before",rec["before"]),("after",rec["after"])):
                sensors.append(dict(image=image,round=rec["round"],moment=name,**x))
            for method in BENCH:
                rows.append(dict(image=image,round=rec["round"],method=method,position=rec["order"].index(method)+1,
                                 **rec["measurements"][method]))
    def describe(values):
        return dict(mean=float(np.mean(values)),median=float(np.median(values)),p25=float(np.quantile(values,.25)),
                    p75=float(np.quantile(values,.75)),p95=float(np.quantile(values,.95)),maximum=float(np.max(values)))
    stats=[]
    for method in BENCH:
        for field in ("ttft_ms","decode_ms","total_ms","peak_allocated_bytes"):
            parts=[np.asarray([r["measurements"][method][field] for r in grouped[image]]) for image in sorted(grouped)]
            if not parts:
                continue
            n=len(parts)
            full=np.concatenate(parts)
            boot=[[],[],[]]
            rng=np.random.default_rng(42)
            for indices in rng.integers(n,size=(1000,n)):
                sampled=np.concatenate([parts[i] for i in indices])
                for a,v in zip(boot,(float(sampled.mean()),float(np.median(sampled)),float(np.quantile(sampled,.95)))):
                    a.append(v)
            ci={name:[float(np.quantile(v,.025)),float(np.quantile(v,.975))]
                for name,v in zip(("mean_ci","median_ci","p95_ci"),boot)}
            stats.append(dict(method=method,metric=field,n_images=n,n_measurements=len(full),**describe(full),**ci))
        for rep in range(1,4):
            times=[r["total_ms"] for r in rows if r["method"]==method and r["round"]==rep]
            if times:
                rounds.append(dict(method=method,round=rep,n=len(times),**describe(times)))
    env={field:describe([r[field] for r in sensors]) for field in ("temp_c","graphics_mhz","sm_mhz","memory_mhz")} if sensors else {}
    return {"summary":stats,"round_total":rounds,"gpu_telemetry":env,"samples":rows,"sensor_samples":sensors}


def seed_statistics(mapped,probs,data,thr):
    import numpy as np

    items=[]
    def spread(x):
        return {"mean":float(np.mean(x)),"std_sample":float(np.std(x,ddof=1)) if len(x)>1 else None}
    for base in FAMILIES:
        keys=[("N3",f"{base}_s{i}","0.25") for i in range(3)]
        detector=[{image:float(probs[key,image]["risk"]>thr) for image in data.get(key,{})} for key in keys]
        if all(detector):
            common=sorted(set.intersection(*(set(item) for item in detector)))
            center=[float(np.mean(list(a.values()))) for a in detector]
            if common:
                items.append({"family":base,"view":"pair_cos_jpeg50","method":"detector","metric":"TPR",
                              "seed_values":center,**spread(center),"across_seed_cluster_ci":e7.mean_ci(
                                  [float(np.mean([a[image] for a in detector])) for image in common])})
        for view in ("orig","jp50","gate"):
            for method in PRUNERS:
                scores=[mapped(key,view,method) for key in keys]
                if not all(scores):
                    continue
                common=sorted(set.intersection(*(set(one) for one in scores)))
                center=[]
                for s in scores:
                    observed=[row[0]==row[2] for group in s.values() for row in group.values()]
                    center.append(float(np.mean(observed)))
                parts=[]
                for image in common:
                    qs=sorted(set.intersection(*(set(a[image]) for a in scores)))
                    if qs:
                        parts.append((sum(a[image][q][0]==a[image][q][2] for a in scores for q in qs),3*len(qs)))
                items.append({"family":base,"view":view,"method":method,"metric":"Accuracy",
                              "seed_values":center,**spread(center),
                              "across_seed_cluster_ci":e7.cluster_ci(parts,lambda s:e7.safe_div(s[:,0],s[:,1]))})
    return items


def report():
    db=e7.database(OUT/"eval_9a.sqlite")
    data,probs=e7.groups_from(db)
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.close()
    pope,text=sources()
    text150=set(list(text)[:150])
    thr=load(GATE)["single"]
    is_text=lambda key: key[0]=="N2_text_quality" or (key[0]=="N4_dose" and key[1]=="clean")
    def mapped(key,view,method,subset=None):
        out={}
        for image,bank in data.get(key,{}).items():
            if subset is not None and image not in subset:
                continue
            use=e8.gate_source(probs[key,image]["risk"],thr) if view=="gate" else view
            if (use,method) in bank:
                out[image]=bank[use,method]
        return out
    baseline=mapped(("N2_eps","clean","0.25"),"orig","full")
    rows=[]
    detector_rows=[]
    mechanism_rows=[]
    reuse=defaultdict(int)
    dose=[]
    for key,images in data.items():
        stage,cond,ratio=key
        if stage=="N5" or not images:
            continue
        methods=sorted(set().union(*(set(items) for items in images.values())))
        detector=[float(probs[key,im]["risk"]>thr) for im in images]
        if stage in ("N1","N2_eps","N3","N4_iso"):
            methods.extend(("gate",method) for method in tuple(dict.fromkeys(m for _,m in methods)))
            detector_rows.append({"stage":stage,"condition":cond,"metric":"FPR" if cond=="clean" else "TPR",
                                  **e7.mean_ci(detector)})
        if stage=="N1":
            for view in ("orig","jp50"):
                observed=[probs[key,im]["mechanism"][view] for im in images]
                for metric in observed[0]:
                    mechanism_rows.append({"condition":cond,"view":view,"metric":metric,
                                           **e7.mean_ci([r[metric] for r in observed])})
        for im in images:
            reuse[stage]+=len(probs[key,im].get("reused",[]))
        scopes=[("all",None)]
        if stage=="N2_text_quality" and cond=="clean":
            scopes.append(("aligned_150",text150))
        for scope,subset in scopes:
            for view,method in methods:
                answers=mapped(key,view,method,subset)
                if not answers:
                    continue
                for kind,res in e7.metric_table(answers,baseline,is_text(key)).items():
                    row={"stage":stage,"condition":cond,"scope":scope,"view":view,"method":method,
                         "questions":sum(map(len,answers.values())),"metric":kind,**res}
                    rows.append(row)
                    if stage=="N4_dose" and kind in ("Accuracy","VQA Accuracy"):
                        dose.append({**row,"alpha":0 if view=="orig" else 1 if view=="jp50" else DOSES[view]})
    contrasts=[]
    def calculate(id,key,a,b):
        label="VQA Accuracy" if is_text(key) else "Accuracy"
        left,right=mapped(key,*a),mapped(key,*b)
        ci=e7.paired_difference(left,right,label)
        contrasts.append(dict(id=id,stage=key[0],condition=key[1],comparison="+".join(a)+" − "+"+".join(b),metric=label,
                              questions=sum(len(set(left[im])&set(right[im])) for im in left.keys()&right.keys()),**ci))
    for cond,pruner,cid in ((HJK[0],"visionzip","C14"),(HJK[1],"fastv","C15")):
        key=("N1",cond,"0.25")
        calculate(cid,key,("orig",pruner),("orig","full"))
        calculate(cid,key,("jp50",pruner),("orig",pruner))
        for method in ("visionzip","fastv"):
            calculate("C16",key,("gate",method),("jp50",method))
    for cond in ("clean",VIS,E2E):
        for view in ("orig","jp50","gate"):
            calculate("N4_iso",("N4_iso",cond,"0.25"),(view,"visionzip_iso"),(view,"fastv"))
    seeds=seed_statistics(mapped,probs,data,thr)
    lat=latency_stats(data,probs)
    cover={}
    families={stage:[key for key in data if key[0]==stage] for stage in STAGES}
    expected={"N1":dict.fromkeys(HJK,100),"N2_eps":dict.fromkeys(("clean",VIS,*EPS),100),
              "N2_pope_quality":dict.fromkeys(("clean",VIS,E2E),100),"N2_text_quality":{"clean":193,VIS:150},
              "N3":dict.fromkeys(tuple(f"{base}_s{i}" for base in FAMILIES for i in range(3)),100),
              "N4_iso":dict.fromkeys(("clean",VIS,E2E),100),"N4_dose":{"clean":193,E2E:100},
              "N5":dict.fromkeys(tuple(f"repeat_{i}" for i in range(1,4)),50)}
    for stage in STAGES:
        observed={key[1]:len(data[key]) for key in families[stage]}
        cover[stage]={condition:{"expected":n,"observed":observed.get(condition,0)} for condition,n in expected[stage].items()}
    iso=load(OUT/"iso_flops_9a.json") if (OUT/"iso_flops_9a.json").is_file() else {}
    values={"main_metrics":rows,"primary":[r for r in contrasts if r["id"].startswith("C")],
            "iso_comparisons":[r for r in contrasts if r["id"]=="N4_iso"],"dominant_attention_mechanism":mechanism_rows,
            "detection":detector_rows,"multi_seed":seeds,"iso_flops":iso,"dose_curves":dose,"latency":lat,
            "coverage":cover,"reused_base_view_pruner_image_cells":dict(reuse),"single_threshold":thr}
    save(OUT/"eval_metrics_9a.json",values)
    markdown(values)


def markdown(v):
    def value(x):
        return "未测" if x is None else f"{x:.8g}" if isinstance(x,float) else str(x)
    def ci(x):
        if x["value"] is None:
            return "未测"
        return f"{value(x['value'])} [{value(x['lower'])}, {value(x['upper'])}]"
    def table(title,cols,rows):
        return [title,"","| "+" | ".join(cols)+" |","|"+"---|"*len(cols),
                *("| "+" | ".join(map(value,row))+" |" for row in rows),""]
    def archive(name,rows):
        if rows:
            with (OUT/name).open("w",encoding="utf-8",newline="") as fp:
                writer=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
                writer.writeheader()
                writer.writerows(rows)
    status=load(OUT/"autopilot_status.json") if (OUT/"autopilot_status.json").is_file() else {}
    check=load(OUT/"eval_smoke/summary.json") if (OUT/"eval_smoke/summary.json").is_file() else {}
    lines=["# 实验 9A · 冻结输入评测","",f"- 终态 {status.get('terminal','未记录')}。运行至收尾 {status.get('elapsed_seconds','未记录')} 秒。",
           f"- 单侧 pair_cos_jpeg50 阈值 {v['single_threshold']}，沿用实验 7。",
           "- VisionZip 风格，自实现，非官方代码。Random 与实验 8 使用同图像 ID 的固定保留集合。",
           "- 区间为按图聚类 1,000 次、种子 42 的 bootstrap 95% CI。准确率、比例和准确率差以 0–1 比例单位列出。",
           "- 复用结果按个体题号与标签核对，旧库以只读方式打开。JP75/JP90 使用与 JP50 相同的 PIL 路径，未重校准门控。",
           f"- 复用的图像×基础视图×方法单元 {json.dumps(v['reused_base_view_pruner_image_cells'],ensure_ascii=False)}。",""]
    phases=status.get("phases",{})
    lines.extend(table("## 阶段和覆盖率",("阶段","状态","尝试","秒","备注"),[
        (stage,r["state"],r.get("attempt"),r.get("elapsed_seconds"),r.get("reason") or "—") for stage,r in phases.items()]))
    lines.extend(table("### 实测图数",("阶段","条件","实测","计划"),[
        (stage,name,r["observed"],r["expected"]) for stage,x in v["coverage"].items() for name,r in x.items()]))
    missing=[f"- {stage}/{name} {r['observed']}/{r['expected']} 图，{phases.get(stage,{}).get('reason') or '查看阶段日志'}。"
             for stage,group in v["coverage"].items() for name,r in group.items() if r["observed"]!=r["expected"]]
    lines.extend(["### 未完成项","",*(missing or ["- 无缺失条件。"]),""])
    lines.extend(table("## 冒烟",("条件","图","最大绝对差","Top-k","Jaccard","通过"),[
        (r["condition"],r["image"],r["max_abs_diff"],r["top_k"],r["jaccard"],r["passed"]) for r in check.get("attention",[])]))
    jpeg=check.get("jpeg",[])
    if jpeg:
        lines.append(f"JP75/JP90 共 {len(jpeg)} 个解码对照，最大 RGB 字节差 "
                     f"{max(r['max_rgb_byte_diff'] for r in jpeg)}，同一设备归一化后的最大差 "
                     f"{max(r['max_abs_diff'] for r in jpeg)}。")
        lines.append("")
    lines.extend(table("## C14–C16（预先声明）",("编号","条件","配对比较","图数","题数","准确率差 [95% CI]"),[
        (r["id"],r["condition"],r["comparison"],r["n_images"],r["questions"],ci(r)) for r in v["primary"]]))

    metrics=("Accuracy","F1","Precision","Recall","Yes-ratio","Flip-rate","VQA Accuracy")
    grouped=defaultdict(dict)
    for r in v["main_metrics"]:
        key=tuple(r[k] for k in ("stage","condition","scope","view","method","n_images","questions"))
        grouped[key][r["metric"]]=ci(r)
    for title,prefix in (("N1 劫持条件","N1"),("N2 eps 与 JPEG 扫描","N2"),("N3 逐种子结果","N3"),
                         ("N4 Iso-FLOPs 及剂量（完整指标）","N4")):
        lines.extend(table("## "+title,("阶段","条件","切片","视图","方法","图数","题数",*metrics),[
            (*key,*(cells.get(k,"—") for k in metrics)) for key,cells in grouped.items() if key[0].startswith(prefix)]))
    lines.extend(table("## N1 选择机理（探索性）",("条件","视图","指标","图数","估计 [95% CI]"),[
        (r["condition"],r["view"],r["metric"],r["n_images"],ci(r)) for r in v["dominant_attention_mechanism"]]))
    lines.extend(["VisionZip 风格以 122 个主导 token 计算 Jaccard 与保留污染。FastV 使用六题各自的 144 个保留 token，"
                  "先求图内均值。污染以原图干净投影特征为基准。",""])
    lines.extend(table("## 单侧门控检出率与误报率（探索性）",("阶段","条件","指标","图数","估计 [95% CI]"),[
        (r["stage"],r["condition"],r["metric"],r["n_images"],ci(r)) for r in v["detection"]]))
    lines.extend(table("## N3 跨种子（探索性）",("条件","视图","方法","指标","seed=0","seed=1","seed=2","均值","种子间样本 SD","图聚类 [95% CI]"),[
        (r["family"],r["view"],r["method"],r["metric"],*r["seed_values"],r["mean"],r["std_sample"],ci(r["across_seed_cluster_ci"]))
        for r in v["multi_seed"]]))
    lines.extend(["## N4 等计算量解算","",
                  "- 每层 F(s)=4sd²+2s²d+2sdm，d=4096，m=11008。FastV 为 2F(n+576)+30F(n+144)。"
                  "VisionZip 风格为 32F(n+m_vz)，n 是 600 道真实题目的 tokenizer 序列长度扣除一个图像占位后求均值。",
                  "","~~~json",json.dumps(v["iso_flops"],ensure_ascii=False,indent=2),"~~~",""])
    lines.extend(table("### 等计算量配对差（探索性）",("条件","对照","图数","题数","Accuracy 差 [95% CI]"),[
        (r["condition"],r["comparison"],r["n_images"],r["questions"],ci(r)) for r in v["iso_comparisons"]]))
    lines.extend(table("### N4 均匀 α 剂量曲线（探索性）",("条件","α","方法","指标","图数","题数","估计 [95% CI]"),[
        (r["condition"],r["alpha"],r["method"],r["metric"],r["n_images"],r["questions"],ci(r))
        for r in sorted(v["dose_curves"],key=lambda x:(x["condition"],x["method"],x["alpha"]))]))
    latency=v["latency"]
    timed=["# N5 延迟稳定重测","",
           "50 图 × 3 轮，含完整 32-token 生成，每种预热 5 次。每图每轮从固定种子打乱方法顺序。"
           "延迟单位 ms，显存单位 bytes。P25–P75 为 IQR；Median 的 95% CI 按图整簇抽样。",
           ""]
    timed.extend(table("## TTFT / Decode / Total / 显存",("方法","指标","图数","测量数","Mean","Median","P25","P75","P95","最大","Median 95% CI"),[
        (r["method"],r["metric"],r["n_images"],r["n_measurements"],r["mean"],r["median"],r["p25"],r["p75"],r["p95"],r["maximum"],
         f"[{value(r['median_ci'][0])}, {value(r['median_ci'][1])}]") for r in latency["summary"]]))
    timed.extend(table("## 各轮总延迟",("方法","轮次","观测数","Mean","Median","P25","P75","P95"),[
        (r["method"],r["round"],r["n"],r["mean"],r["median"],r["p25"],r["p75"],r["p95"]) for r in latency["round_total"]]))
    timed.extend(table("## GPU 温度与频率",("指标","Mean","Median","P25","P75","P95","最大"),[
        (field,*[r[k] for k in ("mean","median","p25","p75","p95","maximum")])
        for field,r in latency["gpu_telemetry"].items()]))
    timed.append("每个图像轮次阻塞同步计时前后各记录一次宿主 GPU 状态。")
    (OUT/"latency_9a.md").write_text("\n".join(timed)+"\n",encoding="utf-8")
    lines.extend(["## N5 延迟", "", *timed[2:], ""])
    lines.extend(["## 冻结环境与实验 7 诊断（只读存档）",""])
    for name in ("run_env","exp7_meta_summary"):
        path=F9/(name+".json")
        if path.is_file():
            lines.extend([f"### {name}.json","","~~~json",json.dumps(load(path),ensure_ascii=False,indent=2),"~~~",""])
        else:
            lines.append(f"- {name}.json 未找到。")
    (OUT/"REPORT_exp9A.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    for name,rows in (("main_metrics_9a.csv",v["main_metrics"]),("primary_9a.csv",v["primary"]),
                      ("dose_9a.csv",v["dose_curves"]),("latency_samples_9a.csv",latency["samples"]),
                      ("gpu_telemetry_9a.csv",latency["sensor_samples"])):
        archive(name,rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",nargs="?",choices=("verify","smoke","report",*STAGES))
    p.add_argument("--dry_run",action="store_true")
    args=p.parse_args()
    if args.dry_run:
        dry_run()
    elif args.phase=="verify":
        verify()
    elif args.phase=="report":
        report()
    elif args.phase:
        execute(args.phase)
    else:
        p.error("Choose a phase or --dry_run")


if __name__=="__main__":
    main()
