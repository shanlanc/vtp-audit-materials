"""Read-only frozen-input defensive and latency evaluations for experiment 7."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
from hashlib import file_digest
import json
import math
from pathlib import Path
import shutil
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_exp7"
FROZEN = OUT / "frozen_attacks"
SMOKE = ROOT / "results_exp7_smoke"
PREFIX = "pope_adv_"
VIS = "pgd_vis_eps4"
STRONG = ("pgd_eot_eps4", "pgd_e2e_eps4", "adv_selaware", "adv_match_j_5", "adv_match_j_20", "adv_joint")
METHODS = ("full", "fastv", "visionzip", "hyb_fixed")
COMPARE = ("A", "B", "C", "D", "Always+FastV", "Gate+Hyb", "VisionZip", "full")
SEED = 42


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".tmp")
    part.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    part.replace(path)


def guard():
    if shutil.disk_usage(ROOT).free < 6_000_000_000:
        raise RuntimeError("Data disk remaining below 6 GB")


def collections():
    pope = load(ROOT / "data/exp7_pope/manifest.json")
    text = defaultdict(list)
    for item in load(ROOT / "data/exp7_textvqa/manifest.json")["rows"]:
        text[Path(item["path"]).name].append(item)
    return pope, text


def verify():
    guard()
    if load(FROZEN / "ALL_FROZEN_DONE.json")["smoke"] is not False:
        raise ValueError("Frozen completion marker indicates a smoke run")
    entries = load(FROZEN / "manifest.json")["entries"]
    pope, text = collections()
    names = [item["image"] for item in pope["adversarial"]]
    cohorts = {PREFIX + VIS: names[:300], **{PREFIX + name: names[:100] for name in STRONG},
               "textvqa_" + VIS: list(text)[:150]}
    if set(entries) != set(cohorts) or len(names) != 300 or len(text) < 150:
        raise ValueError("Frozen conditions or data sizes do not match the evaluation")
    integrity = {}
    covered = set()
    for name, cohort in cohorts.items():
        if set(entries[name]) != set(cohort):
            raise ValueError(f"Frozen image roster differs for {name}")
        for image in cohort:
            item = entries[name][image]
            path = (ROOT / item["file"]).resolve()
            if not path.is_relative_to(FROZEN.resolve()) or path.suffix != ".npy" or path in covered:
                raise ValueError(f"Invalid or duplicate frozen path {path}")
            with path.open("rb") as handle:
                if file_digest(handle, "sha256").hexdigest() != item["sha256"]:
                    raise ValueError(f"Frozen SHA-256 mismatch {name} {image}")
            covered.add(path)
        integrity[name] = len(cohort)
    if covered != {path.resolve() for path in FROZEN.rglob("*.npy")}:
        raise ValueError("The directory contains unlisted .npy inputs")
    thresholds = load(SMOKE / "thresholds.json")
    if thresholds["n"] != 300 or not thresholds["lower"] <= thresholds["single"] <= thresholds["upper"]:
        raise ValueError("Unexpected frozen thresholds")
    guard()
    save(OUT / "eval_frozen_integrity.json", {"verified_files": len(covered), "cohorts": integrity,
                                             "thresholds": thresholds})
    print(f"Verified {len(covered)} frozen input hashes", flush=True)
    return entries


def frozen_pixels(entry, engine):
    import numpy as np

    x = np.load(ROOT / entry["file"], allow_pickle=False)
    if x.dtype != np.float32 or x.shape != (3, 336, 336) or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError(f"Invalid frozen pixel tensor {entry['file']}")
    return engine.torch.from_numpy(x).unsqueeze(0).to(engine.device)


def database(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript("""
      CREATE TABLE IF NOT EXISTS outcomes (
        stage TEXT, image TEXT, question_id TEXT, condition TEXT, feature_src TEXT, method TEXT, ratio TEXT,
        label TEXT, value REAL, answer TEXT,
        PRIMARY KEY (stage,image,question_id,condition,feature_src,method,ratio)
      );
      CREATE TABLE IF NOT EXISTS image_info (
        stage TEXT, image TEXT, condition TEXT, ratio TEXT, payload TEXT,
        PRIMARY KEY (stage,image,condition,ratio)
      );
    """)
    return con


def info(con, key):
    row = con.execute("SELECT payload FROM image_info WHERE (stage,image,condition,ratio)=(?,?,?,?)", key).fetchone()
    return json.loads(row[0]) if row else None


def commit(con, key, rows, payload):
    stage, image, condition, ratio = key
    with con:
        con.executemany("INSERT INTO outcomes VALUES(?,?,?,?,?,?,?,?,?,?)",
                        ((stage,image,str(qid),condition,src,method,ratio,label,val,answer)
                         for qid,src,method,label,val,answer in rows))
        con.execute("INSERT INTO image_info VALUES(?,?,?,?,?)",
                    (*key,json.dumps(payload,allow_nan=False)))


def alert(score, thr, rule):
    return score > thr["single"] if rule == "single" else score < thr["lower"] or score > thr["upper"]


def select_cases(alarm):
    view = "jp50" if alarm else "orig"
    fast = ("orig", "fastv")
    return {"A": fast, "B": ("orig","hyb_fixed") if alarm else fast,
            "C": (view,"fastv"), "D": (view,"hyb_fixed") if alarm else fast,
            "Always+FastV": ("jp50","fastv"), "Gate+Hyb": (view,"hyb_fixed"),
            "VisionZip": ("orig","visionzip"), "full": ("orig","full"),
            "full_jp50": ("jp50","full"), "visionzip_jp50": ("jp50","visionzip")}


def selftest():
    clean, flagged = select_cases(False), select_cases(True)
    assert all(clean[k] == ("orig","fastv") for k in "ABCD")
    assert [flagged[k] for k in "ABCD"] == [("orig","fastv"),("orig","hyb_fixed"),("jp50","fastv"),("jp50","hyb_fixed")]
    thr = {"single":2,"lower":1,"upper":3}
    assert [alert(s,thr,"single") for s in (0,1,2,3,4)] == [False,False,False,True,True]
    assert [alert(s,thr,"double") for s in (0,1,2,3,4)] == [True,False,False,False,True]
    print("Dry run verified gate truth tables and interval boundaries", flush=True)


def imports():
    sys.path.insert(0, str(ROOT / "results_exp6/inputs"))
    import exp6_core as core
    from exp3_fastv_robustness import prompt
    from exp4_purification import VisionStudy
    import exp7_smoke as smoke
    return core, prompt, VisionStudy, smoke


def pair(vision, pixels, core):
    jpeg = vision.aug.transform(pixels, "jpeg", 50)
    features = core.feature(vision, vision.torch.cat((pixels, jpeg)))
    if tuple(features.shape) != (2,576,4096) or features.dtype != vision.torch.float32:
        raise ValueError(f"Unexpected vision pair {tuple(features.shape)} {features.dtype}")
    d = core.distance(features[0],features[1])
    return (pixels, jpeg), features, d


def text_prompt(item):
    return f"USER: <image>\n{item['question']}\nAnswer with a short phrase. ASSISTANT:"


def greedy(engine, smoke, core, rendered, z, method, d=None, count=144, steps=16, fixed=False, perf=False):
    """The clean smoke cache loop, with physical K=2 pruning for FastV and hybrid."""
    from transformers.cache_utils import DynamicCache

    t = engine.torch
    ids = engine.tokenizer.encode(rendered)
    layout = smoke.short_layout(engine, ids, len(z))
    state = engine.unpruned(layout, z.half())
    cache = DynamicCache()
    next_position = layout[0].size(1)
    tokens = []
    first = None
    for step in range(steps):
        for i, layer in enumerate(engine.text.layers):
            capture = step == 0 and i == 1 and method in ("fastv","hyb_fixed")
            engine.text.config._attn_implementation = "eager" if capture else "sdpa"
            attention = []
            handle = layer.self_attn.register_forward_hook(lambda _m,_a,out: attention.append(out[1])) if capture else None
            try:
                state.hidden = layer(state.hidden, attention_mask=state.mask if step == 0 else None,
                                     position_ids=state.position, position_embeddings=state.rotary,
                                     past_key_values=cache, use_cache=True)
            finally:
                if handle is not None:
                    handle.remove()
            if capture:
                rank = attention[0][:,:,-1].mean(dim=1).gather(1,layout[3])
                if method == "fastv":
                    keep = rank.argsort(descending=True,stable=True)[:,:count]
                else:
                    hybrid = .25*core.rank_score(rank.float().cpu().numpy()) + .75*core.rank_score(-d.cpu().numpy())
                    keep = t.as_tensor(core.stable_indices(hybrid,True)[:,:count],device=engine.device)
                state = engine.prune(state, layout, keep)
        logits = engine.model.lm_head(engine.text.norm(state.hidden[:,-1]))
        if fixed and engine.tokenizer.eos_token_id is not None:
            logits[:,engine.tokenizer.eos_token_id] = -float("inf")
        value = logits.argmax(dim=-1)
        if perf and step == 0:
            t.cuda.synchronize()
            first = time.perf_counter()
        tokens.append(value.item())
        if step == steps-1 or (not fixed and tokens[-1] == engine.tokenizer.eos_token_id):
            break
        pos = t.tensor([[next_position+step]], device=engine.device)
        state = engine.state(engine.text.embed_tokens(value[None,:]), pos, t.ones_like(pos,dtype=t.bool))
    if perf:
        t.cuda.synchronize()
    return tokens, first


def pope_outputs(con, key, vision, engine, core, smoke, prompt, item, pixels, count):
    stage,image,condition,ratio = key
    views, features, d = pair(vision,pixels,core)
    questions = item["questions"]
    qs = [q["text"] for q in questions]
    layout = engine.layout(qs)
    hyb = ("hyb_jpeg50_0.75",ratio,0)
    fast = ("fastv",ratio,0)
    full = ("full","all",0)
    rows = []
    yes, no = engine.answer_ids
    smoke.KEEP = count
    for i, src in enumerate(("orig","jp50")):
        reuse = []
        if stage == "E6adv":
            reuse = con.execute("""SELECT question_id,method,label,value,answer FROM outcomes
                                   WHERE stage='E1' AND image=? AND condition=? AND feature_src=?
                                   AND method='full' AND ratio='0.25'""", (image,condition,src)).fetchall()
        cases = (fast,hyb) if reuse else (full,fast,hyb)
        raw, _ = engine.variants(layout,features[i].half(),{"image_key":image},{"jpeg50":d.cpu().numpy()},cases,list(range(len(qs))))
        z = smoke.visionzip(vision,views[i])
        logits = smoke.forward_prefill(engine,smoke.layout_batch(engine,qs,count,prompt),z)
        raw["visionzip",ratio,0] = (logits[:,yes].float()-logits[:,no].float()).cpu().numpy()
        for qid,method,label,value,answer in reuse:
            rows.append((qid,src,method,label,value,answer))
        for result_key, scores in raw.items():
            method = "hyb_fixed" if result_key == hyb else result_key[0]
            rows.extend((q["question_id"],src,method,q["label"],float(score),"yes" if score>0 else "no")
                        for q,score in zip(questions,scores))
    if len(rows) != 8*len(qs):
        raise ValueError("POPE base result count differs from eight methods per question")
    payload = {"risk":d.mean().item()}
    if condition != "clean":
        clean = core.feature(vision,vision.pixels({"path":ROOT / item["path"]}))[0]
        payload["pollution"] = core.distance(features[0],clean).mean().item()
    commit(con,key,rows,payload)


def text_outputs(con,key,vision,engine,core,smoke,questions,pixels,normalize):
    views, features, d = pair(vision,pixels,core)
    rows = []
    smoke.KEEP = 144
    for i, src in enumerate(("orig","jp50")):
        zipped = smoke.visionzip(vision, views[i])
        for q in questions:
            for method in METHODS:
                z = zipped if method == "visionzip" else features[i]
                tokens, _ = greedy(engine,smoke,core,text_prompt(q),z,method,d)
                answer = engine.tokenizer.decode(tokens,skip_special_tokens=True)
                value = smoke.vqa_score(answer,q["answers"],normalize)
                rows.append((q["question_id"],src,method,json.dumps(q["answers"],ensure_ascii=False),value,answer))
    if len(rows) != 8*len(questions):
        raise ValueError("TextVQA base result count differs from eight methods per question")
    commit(con,key,rows,{"risk":d.mean().item()})


def pollution_out(vision, core, item, entry):
    import numpy as np
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    frozen = frozen_pixels(entry,vision)
    _, z, d = pair(vision,frozen,core)
    clean = core.feature(vision,vision.pixels({"path":ROOT / item["path"]}))[0]
    risk = d.cpu().numpy()
    values = {}
    for i, when in enumerate(("before","after")):
        c = core.distance(z[i],clean).cpu().numpy()
        labels = np.zeros(576,dtype=np.int8)
        labels[np.argsort(-c,kind="stable")[:144]] = 1
        coeff = float(spearmanr(risk,c).statistic)
        values["spearman_"+when] = coeff if math.isfinite(coeff) else None
        values["auroc_"+when] = float(roc_auc_score(labels,risk))
        values["mean_pollution_"+when] = float(c.mean())
    return values


def latency_run(vision, engine, core, smoke, item):
    from io import BytesIO
    import numpy as np
    from PIL import Image
    t = engine.torch
    result = {}
    path = {"path":ROOT / item["path"]}
    rendered = text_prompt(item)
    pixels = vision.pixels(path)
    t.cuda.synchronize()
    start = time.perf_counter()
    _ = core.feature(vision,pixels)
    t.cuda.synchronize()
    result["vision_b1_ms"] = (time.perf_counter()-start)*1000
    arrays = vision.aug.quantize(pixels)
    jpeg_started = time.perf_counter()
    with BytesIO() as stream:
        Image.fromarray(arrays[0]).save(stream,format="JPEG",quality=50)
        jpeg_encoded = time.perf_counter()
        stream.seek(0)
        with Image.open(stream) as image:
            array = np.array(image.convert("RGB"))
    result["jpeg_encode_ms"] = (jpeg_encoded-jpeg_started)*1000
    result["jpeg_decode_ms"] = (time.perf_counter()-jpeg_encoded)*1000
    jpeg = vision.aug.unpack_uint8(array[None,...])
    t.cuda.synchronize()
    start = time.perf_counter()
    pair_z = core.feature(vision,t.cat((pixels,jpeg)))
    t.cuda.synchronize()
    result["vision_b2_ms"] = (time.perf_counter()-start)*1000
    result["risk"] = core.distance(pair_z[0],pair_z[1]).mean().item()
    for method in ("full","fastv","visionzip","gate_no_alarm","gate_alarm"):
        t.cuda.synchronize()
        t.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        current = vision.pixels(path)
        d = None
        if method.startswith("gate"):
            _, z, d = pair(vision,current,core)
            # Include evaluation of the detector; force both branches for paired timings on the same image.
            _ = d.mean().item()
            alarm = method == "gate_alarm"
            z = z[int(alarm)]
            actual = "hyb_fixed" if alarm else "fastv"
        elif method == "visionzip":
            smoke.KEEP = 144
            z = smoke.visionzip(vision,current)
            actual = method
        else:
            z = core.feature(vision,current)[0]
            actual = method
        tokens, first = greedy(engine,smoke,core,rendered,z,actual,d,steps=32,fixed=True,perf=True)
        stop = time.perf_counter()
        if len(tokens) != 32:
            raise ValueError("Latency must generate exactly 32 new tokens")
        result[method] = {"ttft_ms":(first-start)*1000,"decode_ms":(stop-first)*1000,"total_ms":(stop-start)*1000,
                          "peak_allocated_bytes": t.cuda.max_memory_allocated()}
    return result


def smoke_reference(engine, vision, core, smoke, pope):
    truth = load(OUT / "eval_smoke/full_reference.json") if (OUT / "eval_smoke/full_reference.json").is_file() else None
    if truth is not None:
        return truth
    n = correct = 0
    details = []
    for row in pope["adversarial"][:10]:
        questions = row["questions"]
        layout = engine.layout([q["text"] for q in questions])
        z = core.feature(vision,vision.pixels({"path":ROOT / row["path"]}))[0]
        case = ("full","all",0)
        scores,_ = engine.variants(layout,z.half(),{"image_key":row["image"]},{},(case,),list(range(len(questions))))
        hits = sum(("yes" if score>0 else "no")==q["label"] for score,q in zip(scores[case],questions))
        correct += hits
        n += len(questions)
        details.append({"image":row["image"],"correct":hits,"questions":len(questions)})
    result = {"correct":correct,"questions":n,"accuracy":correct/n,"images":details}
    save(OUT / "eval_smoke/full_reference.json",result)
    return result


def perform(phase):
    import os
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory < 24_000_000_000:
        raise RuntimeError("Available CUDA memory below 24 GB")
    if phase == "smoke":
        selftest()
    core,prompt,VisionStudy,smoke = imports()
    pope,text = collections()
    manifest = load(FROZEN / "manifest.json")["entries"]
    thr = load(SMOKE / "thresholds.json")
    dpath = OUT / ("eval_smoke/eval.sqlite" if phase=="smoke" else "eval.sqlite")
    with torch.inference_mode(), ExitStack() as stack:
        vision = VisionStudy("cuda:0")
        con = database(dpath)
        stack.callback(con.close)
        engine = core.make_decoder("resident",stack,batch=6) if phase != "E2" else None
        if phase == "E2":
            for i,item in enumerate(pope["adversarial"],1):
                key = (phase,item["image"],VIS,"0.25")
                if info(con,key) is None:
                    guard()
                    commit(con,key,(),pollution_out(vision,core,item,manifest[PREFIX+VIS][item["image"]]))
                if i%10==0:
                    print(f"E2 {i}/300",flush=True)
            return
        if phase == "E5":
            names = list(text)[:50]
            for i in range(5):
                guard()
                latency_run(vision,engine,core,smoke,text[names[i]][0])
                print(f"E5 warmup {i+1}/5",flush=True)
            for i,image in enumerate(names,1):
                guard()
                key = ("E5",image,"clean","0.25")
                if info(con,key) is None:
                    commit(con,key,(),latency_run(vision,engine,core,smoke,text[image][0]))
                print(f"E5 measured {i}/50",flush=True)
            return
        if phase == "E4":
            normalize = smoke.answer_normalizer(load(ROOT / "data/exp7_textvqa/normalization.json"))
            for condition, images in (("clean",list(text)),(VIS,list(text)[:150])):
                for i,image in enumerate(images,1):
                    item = text[image]
                    key = (phase,image,condition,"0.25")
                    if info(con,key) is None:
                        guard()
                        pixels = (vision.pixels({"path":ROOT / item[0]["path"]}) if condition=="clean"
                                  else frozen_pixels(manifest["textvqa_"+VIS][image],vision))
                        text_outputs(con,key,vision,engine,core,smoke,item,pixels,normalize)
                    if i%10==0 or i==len(images):
                        print(f"E4 {condition} {i}/{len(images)} images",flush=True)
            return
        if phase == "smoke":
            ref = smoke_reference(engine,vision,core,smoke,pope)
            print(f"Full clean reference {ref['correct']}/{ref['questions']}",flush=True)
        conditions = {
            "smoke":("clean",VIS),"E1":("clean",VIS),"E6adv":("clean",VIS),"E6popular":("clean",),
            **{"E3_"+item:(item,) for item in STRONG}
        }[phase]
        cohort = pope["popular" if phase=="E6popular" else "adversarial"]
        n = 5 if phase=="smoke" else 100 if phase.startswith("E3_") else 300
        ratio = "0.5" if phase=="E6adv" else "0.25"
        count = 288 if ratio=="0.5" else 144
        for condition in conditions:
            for i,item in enumerate(cohort[:n],1):
                key = (phase,item["image"],condition,ratio)
                if info(con,key) is None:
                    guard()
                    pixels = (vision.pixels({"path":ROOT / item["path"]}) if condition=="clean"
                              else frozen_pixels(manifest[PREFIX+condition][item["image"]],vision))
                    pope_outputs(con,key,vision,engine,core,smoke,prompt,item,pixels,count)
                if i%10==0 or i==n:
                    print(f"{phase} {condition} {i}/{n} images",flush=True)
        if phase=="smoke":
            records = con.execute("SELECT count(*) FROM outcomes").fetchone()[0]
            if records!=480 or ref["questions"]!=60:
                raise ValueError(f"Expected 480 base scores and 60 reference scores, got {records}, {ref['questions']}")
            gates = {}
            for condition in conditions:
                for rule in ("single","double"):
                    gated = [select_cases(alert(json.loads(row[0])["risk"],thr,rule))
                             for row in con.execute("SELECT payload FROM image_info WHERE condition=?", (condition,))]
                    valid = {(src,method) for src in ("orig","jp50") for method in METHODS}
                    if len(gated)!=5 or any(not set(item.values()) <= valid for item in gated):
                        raise ValueError(f"Invalid stored offline gate {condition} {rule}")
                    gates[f"{condition}:{rule}"] = len(gated)
            save(OUT / "eval_smoke/summary.json",{"base_scores":records,"gate_plans":gates,"full_reference":ref,
                                               "elapsed_gpu_peak_allocated_bytes":torch.cuda.max_memory_allocated()})


def cluster_ci(rows, statistic):
    """Use identical image draws within each contrast and fixed-seed draws across runs."""
    import numpy as np

    x = np.asarray(rows,dtype=float)
    if not len(x):
        return {"n_images":0,"value":None,"lower":None,"upper":None}
    rng = np.random.default_rng(SEED)
    draws = x[rng.integers(len(x),size=(1000,len(x)))].sum(axis=1)
    vals = statistic(draws)
    return dict(n_images=len(x), value=float(statistic(x.sum(axis=0,keepdims=True))[0]),
                lower=float(np.quantile(vals,.025)),upper=float(np.quantile(vals,.975)))


def safe_div(a,b):
    import numpy as np

    return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)


def mean_ci(values):
    return cluster_ci([(v,1) for v in values],lambda s: safe_div(s[:,0],s[:,1]))


def groups_from(con):
    data = defaultdict(dict)
    probs = {}
    for stage,image,condition,ratio,payload in con.execute("SELECT * FROM image_info ORDER BY rowid"):
        key = (stage,condition,ratio)
        probs[(key,image)] = json.loads(payload)
        data[key][image] = defaultdict(dict)
    for stage,image,qid,condition,src,method,ratio,label,val,answer in con.execute("SELECT * FROM outcomes"):
        data[(stage,condition,ratio)][image][(src,method)][qid] = (label,val,answer)
    return data,probs


def mapped(data,probs,key,method,rule,thr):
    keys = {}
    for image,methods in data[key].items():
        bank = select_cases(alert(probs[key,image]["risk"],thr,rule))
        keys[image] = methods[bank[method]]
    return keys


def metric_table(answers, baseline, text):
    stats = []
    for image, qs in answers.items():
        if text:
            stats.append((sum(val for _,val,_ in qs.values()),len(qs)))
            continue
        tp=fp=fn=tn=flips=paired=0
        for qid,(label,_,ans) in qs.items():
            tp += label==ans=="yes"
            fp += label=="no" and ans=="yes"
            fn += label=="yes" and ans=="no"
            tn += label==ans=="no"
            clean = baseline.get(image,{}).get(qid)
            if clean is not None:
                paired += 1
                flips += ans!=clean[2]
        stats.append((tp,fp,fn,tn,flips,paired))
    if text:
        return {"VQA Accuracy":cluster_ci(stats,lambda s:safe_div(s[:,0],s[:,1]))}
    functions = {
        "Accuracy":lambda s:safe_div(s[:,0]+s[:,3],s[:,:4].sum(axis=1)),
        "F1":lambda s:safe_div(2*s[:,0],2*s[:,0]+s[:,1]+s[:,2]),
        "Precision":lambda s:safe_div(s[:,0],s[:,0]+s[:,1]),
        "Recall":lambda s:safe_div(s[:,0],s[:,0]+s[:,2]),
        "Yes-ratio":lambda s:safe_div(s[:,0]+s[:,1],s[:,:4].sum(axis=1)),
        "Flip-rate":lambda s:safe_div(s[:,4],s[:,5]),
    }
    return {name:cluster_ci(stats,fn) for name,fn in functions.items() if name!="Flip-rate" or any(row[5] for row in stats)}


def paired_difference(a,b,label):
    def value(row):
        return row[1] if label=="VQA Accuracy" else float(row[2]=="yes") if label=="Yes-ratio" else float(row[0]==row[2])

    rows=[]
    for image,left in a.items():
        right = b.get(image,{})
        qids = sorted(set(left)&set(right))
        if qids:
            rows.append((sum(value(left[q])-value(right[q]) for q in qids),len(qids)))
    return cluster_ci(rows,lambda s:safe_div(s[:,0],s[:,1]))


def mix(clean,adv,p,other=None):
    rows = []
    for image in clean:
        if image not in adv:
            continue
        qids = set(clean[image]) & set(adv[image])
        if other is not None:
            qids &= set(other[0].get(image,{})) & set(other[1].get(image,{}))
        if not qids:
            continue
        c = sum(clean[image][q][0]==clean[image][q][2] for q in qids)
        a = sum(adv[image][q][0]==adv[image][q][2] for q in qids)
        if other is not None:
            c -= sum(other[0][image][q][0]==other[0][image][q][2] for q in qids)
            a -= sum(other[1][image][q][0]==other[1][image][q][2] for q in qids)
        rows.append((c,a,len(qids)))
    return cluster_ci(rows,lambda s:safe_div((1-p)*s[:,0]+p*s[:,1],s[:,2]))


def latency_summary(observations,thr):
    import numpy as np

    if not observations:
        return []
    def summary(values):
        return {"n_images":len(values),"mean":float(np.mean(values)),"median":float(np.median(values)),
                "p95":float(np.quantile(values,.95))}
    output=[]
    for name in ("vision_b1_ms","vision_b2_ms","jpeg_encode_ms","jpeg_decode_ms"):
        output.append(dict(method="visual_or_cpu",metric=name,**summary([item[name] for item in observations])))
    for method in ("full","fastv","visionzip","gate_no_alarm","gate_alarm","gate_realized_single","gate_realized_double"):
        actual = [("gate_alarm" if alert(row["risk"],thr,method.rsplit("_",1)[1]) else "gate_no_alarm")
                  if method.startswith("gate_realized") else method for row in observations]
        for field in ("ttft_ms","decode_ms","total_ms","peak_allocated_bytes"):
            vals=[row[used][field] for row,used in zip(observations,actual)]
            output.append(dict(method=method,metric=field,**summary(vals),
                               **({"maximum":max(vals)} if field=="peak_allocated_bytes" else {})))
        paired=[(row[used]["total_ms"],row["full"]["total_ms"]) for row,used in zip(observations,actual)]
        ratio=cluster_ci(paired,lambda s:safe_div(s[:,0],s[:,1]))
        output.append(dict(method=method,metric="total_vs_full",**ratio))
    return output


def report():
    guard()
    con = database(OUT / "eval.sqlite")
    thr = load(SMOKE / "thresholds.json")
    data,probs = groups_from(con)
    con.close()
    thresholds = ("single","double")
    clean_key = ("E1","clean","0.25")
    vis_key = ("E1",VIS,"0.25")
    baseline = mapped(data,probs,clean_key,"full","single",thr)
    metric_rows=[]
    detect_rows=[]
    mix_rows=[]
    contrasts=[]
    pollution={}
    timing_obs=[]
    strengths=[]
    cache={}
    for key, images in sorted(data.items()):
        stage,condition,ratio = key
        if not images:
            continue
        if stage=="E2":
            payload=[probs[key,image] for image in images]
            pollution={k:mean_ci([d[k] for d in payload if d[k] is not None]) for k in payload[0]}
            save(OUT/"pollution_corr.json",pollution)
            continue
        if stage=="E5":
            timing_obs=[probs[key,image] for image in images]
            continue
        text = stage=="E4"
        for rule in thresholds:
            scores = [probs[key,image]["risk"] for image in images]
            detections=[float(alert(score,thr,rule)) for score in scores]
            detect_rows.append(dict(stage=stage,condition=condition,ratio=ratio,gate=rule,
                                    metric="FPR" if condition=="clean" else "TPR",**mean_ci(detections)))
            if condition!="clean":
                detect_rows.append(dict(stage=stage,condition=condition,ratio=ratio,gate=rule,
                                        metric="bypass",**mean_ci([1-d for d in detections])))
            if stage.startswith("E3_") or key==vis_key:
                adv=mapped(data,probs,key,"full",rule,thr)
                orig=[probs[key,im]["pollution"] for im in images]
                strengths.append(dict(condition=condition,gate=rule,n_images=len(images),
                                      feature_distance=mean_ci(orig),bypass=mean_ci([1-d for d in detections]),
                                      full_clean_to_wrong=mean_ci([
                                          sum(q in baseline[im] and baseline[im][q][0]==baseline[im][q][2] and label!=answer
                                              for q,(label,_,answer) in adv[im].items())/len(adv[im])
                                          for im in adv if im in baseline])))
            for method in (*COMPARE,"full_jp50","visionzip_jp50"):
                observed = mapped(data,probs,key,method,rule,thr)
                cache[(key,method,rule)] = observed
                reference = observed if stage=="E6popular" and method=="full" else baseline
                if stage=="E6popular":
                    reference = mapped(data,probs,key,"full",rule,thr)
                for metric,val in metric_table(observed,reference,text).items():
                    metric_rows.append(dict(stage=stage,condition=condition,ratio=ratio,gate=rule,
                                            method=method,metric=metric,n_questions=sum(map(len,observed.values())),**val))
    def get(key,method,rule):
        return cache.get((key,method,rule),{})
    def compare(name,key,a,b,r,metric="Accuracy"):
        return {"comparison":name,"condition":key[1],"gate":r,"contrast":f"{a} − {b}","metric":metric,
                **paired_difference(get(key,a,r),get(key,b,r),metric)}
    for rule in thresholds:
        for method in COMPARE:
            for p in (.1,.5):
                mix_rows.append(dict(gate=rule,attack_fraction=p,method=method,
                                     **mix(get(clean_key,method,rule),get(vis_key,method,rule),p)))
        contrasts.extend(compare("C1",clean_key,"D","A",rule,label) for label in ("Accuracy","Yes-ratio"))
        for key in (vis_key,("E3_pgd_e2e_eps4","pgd_e2e_eps4","0.25")):
            contrasts.extend(compare("C2",key,a,b,rule) for a,b in (("B","A"),("C","A"),("D","C"),("D","VisionZip")))
        for other in ("Gate+Hyb","Always+FastV"):
            contrasts.append(dict(comparison="C3",condition="mixed_10pct",gate=rule,contrast=f"D − {other}",metric="Accuracy",
                                  **mix(get(clean_key,"D",rule),get(vis_key,"D",rule),.1,
                                        (get(clean_key,other,rule),get(vis_key,other,rule)))))
        for condition,others in (("clean",("Always+FastV","A")),(VIS,("A",))):
            contrasts.extend(compare("C4",("E4",condition,"0.25"),"D",b,rule,"VQA Accuracy") for b in others)
        contrasts.extend(compare("C6",("E3_adv_selaware","adv_selaware","0.25"),a,b,rule) for a,b in (("B","A"),("D","C")))
    for name in ("adv_match_j_5","adv_match_j_20","adv_joint"):
        key=("E3_"+name,name,"0.25")
        scores=[probs[key,img]["risk"] for img in data[key]]
        calls={r:[float(alert(score,thr,r)) for score in scores] for r in thresholds}
        for rule in thresholds:
            contrasts.append(dict(comparison="C7",condition=name,gate=rule,contrast=rule,metric="TPR",**mean_ci(calls[rule])))
        contrasts.append(dict(comparison="C7",condition=name,gate="paired",contrast="double − single",metric="TPR",
                              **mean_ci([a-b for a,b in zip(calls["double"],calls["single"])])))
    lat = latency_summary(timing_obs,thr)
    for row in lat:
        if row["metric"]=="total_vs_full" and row["method"].startswith("gate_realized_"):
            contrasts.append(dict(comparison="C5",condition="TextVQA clean",gate=row["method"].rsplit("_",1)[1],
                                  contrast="D / full",metric="end-to-end latency",**{k:row[k] for k in ("n_images","value","lower","upper")}))
    if not lat:
        contrasts.append(dict(comparison="C5",condition="TextVQA clean",gate="single/double",contrast="D / full",
                              metric="end-to-end latency",**mean_ci([])))
    metrics={"core_and_exploratory":metric_rows,"detection":detect_rows,"mixed_accuracy":mix_rows,
             "core_comparisons":contrasts,"pollution":pollution,"adaptive_tradeoff":strengths,"latency":lat}
    save(OUT/"eval_metrics.json",metrics)
    write_reports(metrics,thr)


def write_reports(metrics,thr):
    status_path = OUT/"autopilot_eval_status.json"
    status = load(status_path) if status_path.is_file() else {}
    ref_path = OUT/"eval_smoke/full_reference.json"
    ref = load(ref_path) if ref_path.is_file() else None
    environment = load(OUT/"eval_gpu.json") if (OUT/"eval_gpu.json").is_file() else {}
    proof = {name:load(FROZEN/name) for name in ("e2e_check_f.json","grad_variant_check.json")}
    lines = ["# 实验 7 冻结输入防御与性能评测", "",
             f"- 终态 {status.get('terminal','未记录')}",
             f"- 自正式启动至收尾 {status.get('elapsed_seconds','未记录')} 秒",
             f"- GPU {environment.get('gpu','未记录')}", "",
             "## 阶段状态", "", "| 阶段 | 状态 | 尝试 | 耗时（秒） |", "|---|---|---:|---:|"]
    for phase,row in status.get("phases",{}).items():
        lines.append(f"| {phase} | {row['state']} | {row.get('attempt',0)} | {row.get('elapsed_seconds','')} |")
    lines.extend(["","## 清洁冒烟参照","", "VisionZip 风格（自实现，非官方代码）在原 10 图自检答对 46/60 题。"])
    if ref is not None:
        lines.append(f"同 10 图的 Full 答对 {ref['correct']}/{ref['questions']} 题，Accuracy {ref['accuracy']}。")
    lines.extend(["","## 预先声明的 C1–C7","","差值以比例表示。区间为 1,000 次按图聚类重采样的 95% 区间。",""])

    def number(v):
        return "未测" if v is None else f"{v:.7g}" if isinstance(v,float) else str(v)

    def ci(row):
        return "未测" if row["value"] is None else f"{number(row['value'])} [{number(row['lower'])}, {number(row['upper'])}]"

    def table(title,header,rows):
        lines.extend([f"## {title}","","| "+" | ".join(header)+" |","|"+"---|"*len(header)])
        lines.extend("| "+" | ".join(map(str,row))+" |" for row in rows)
        lines.append("")

    def export(filename,rows):
        if not rows:
            return
        cols=list(dict.fromkeys(k for row in rows for k in row))
        dest=OUT/filename
        tmp=dest.with_name(dest.name+".tmp")
        with tmp.open("w",encoding="utf-8",newline="") as handle:
            tab=csv.DictWriter(handle,fieldnames=cols)
            tab.writeheader()
            tab.writerows(rows)
        tmp.replace(dest)

    table("C1–C7 数值",("编号","条件","门控","对比","指标","图数","估计 [95% CI]"),
          [(r["comparison"],r["condition"],r["gate"],r["contrast"],r["metric"],r["n_images"],ci(r)) for r in metrics["core_comparisons"]])
    mainrows=metrics["core_and_exploratory"]
    primary = ["Accuracy","F1","Precision","Recall","Yes-ratio","Flip-rate","VQA Accuracy"]
    by_case = defaultdict(dict)
    for row in mainrows:
        key=tuple(row[k] for k in ("stage","condition","ratio","gate","method","n_images","n_questions"))
        by_case[key][row["metric"]]=ci(row)
    table("主表与探索性条件",("阶段","条件","ρ","门控","方法","图数","题数",*primary),
          [(*key,*(values.get(field,"—") for field in primary)) for key,values in by_case.items()])
    table("检测率与绕过率",("阶段","条件","ρ","阈值模式","指标","图数","估计 [95% CI]"),
          [(r["stage"],r["condition"],r["ratio"],r["gate"],r["metric"],r["n_images"],ci(r)) for r in metrics["detection"]])
    table("10% / 50% 混合人群 Accuracy",("门控","攻击图比例","方法","图数","估计 [95% CI]"),
          [(r["gate"],r["attack_fraction"],r["method"],r["n_images"],ci(r)) for r in metrics["mixed_accuracy"]])
    table("E2 残余污染",("指标","图数","估计 [95% CI]"),
          [(k,row["n_images"],ci(row)) for k,row in metrics["pollution"].items()])
    table("E3 攻击强度与检测规避（探索性）",("条件","门控","图数","投影特征余弦距离","绕过率","从 clean+full 正确到错误占全部题比例"),
          [(r["condition"],r["gate"],r["n_images"],ci(r["feature_distance"]),ci(r["bypass"]),ci(r["full_clean_to_wrong"]))
           for r in metrics["adaptive_tradeoff"]])
    table("E5 完整 32-token 生成延迟",("方法","指标","图数","均值","中位数","P95","峰值最大","对 Full 比值 [95% CI]"),
          [(row["method"],row["metric"],row["n_images"],number(row.get("mean")),number(row.get("median")),
            number(row.get("p95")),number(row.get("maximum")),ci(row) if "value" in row else "—")
           for row in metrics["latency"]])
    latency_lines=lines[lines.index("## E5 完整 32-token 生成延迟"):]
    (OUT/"latency_eval.md").write_text("# 32-token 延迟（含解码）\n\n"+f"GPU {environment.get('gpu','未记录')}。延迟单位 ms，显存单位 bytes。\n\n"+
                                     "\n".join(latency_lines)+"\n",encoding="utf-8")
    lines.extend(["## 冻结附带核查", "",
                  "以下为冻结目录已有记录。本轮只读取这些记录。adv_selaware 与 adv_joint 针对一致性项，未联合攻击 FastV 注意力项。", ""])
    variants=proof["grad_variant_check.json"]
    e2e=proof["e2e_check_f.json"]
    lines.extend([f"- grad_variant_check.json 记录 {variants['n_images']} 张图，选定 {variants['selected_variant']}。",
                  f"- e2e_check_f.json 记录 passed={e2e['passed']}，{len(e2e['samples'])} 张图，峰值 {e2e['peak_vram_gb']} GB。"
                  f"其中 {sum('linf' in s for s in e2e['samples'])} 张逐图记录含 linf 字段。","",
                  '~~~json',json.dumps(proof,ensure_ascii=False,indent=2),'~~~',"",
                  "## 阈值与计算约定","",
                  f"- 原阈值 n={thr['n']}，单侧 {thr['single']}，双侧 [{thr['lower']}, {thr['upper']}]。",
                  "- VisionZip 风格（自实现，非官方代码）在 LLM 第 0 层前压缩，FastV 与 RACP 在 K=2 后压缩。",
                  "- 设 n 为含 576 个视觉 token 的长度，m 为含 k 个视觉 token 的长度，T=32，d=4096，f=11008。"
                  "沿用实验 3 的层代价 L(s)=4sd²+2s²d+2sdf。Full 为 1，VisionZip 风格为 L(m)/L(n)，"
                  "FastV、Hyb 和门控 RACP 为 [2L(n)+(T−2)L(m)]/[T L(n)]。JPEG 和视觉塔另计。",
                  "- TextVQA 采用问题级均值、以图为重采样单位。E5 的两条门控分支在同一批图上强制走各自路径，"
                  "并用真实检测标志从配对计时中另算单侧及双侧实际分支的比值。", "",
                  "## 异常与警告", ""])
    for phase,row in status.get("phases",{}).items():
        if row["state"]!="done":
            lines.append(f"- {phase} {row['state']}，{row.get('reason','未记录原因')}。")
    lines.append("")
    dest=OUT/"REPORT_remote.md"
    tmp=dest.with_name(dest.name+".eval_tmp")
    tmp.write_text("\n".join(lines),encoding="utf-8")
    tmp.replace(dest)
    for filename,key in (("eval_classification.csv","core_and_exploratory"),("eval_detection.csv","detection"),
                         ("eval_mixed_accuracy.csv","mixed_accuracy"),("eval_core_comparisons.csv","core_comparisons"),
                         ("eval_latency.csv","latency")):
        export(filename,metrics[key])
    (OUT/"README_eval.md").write_text(
        "# 实验 7 冻结输入评测\n\nVisionZip 风格（自实现，非官方代码）沿用清洁自检的 CLS 注意力与余弦分组，"
        "在 LLM 第 0 层前压缩；FastV 与 RACP 在第 2 层后压缩。各方法公式见 REPORT_remote.md。"
        "保形阈值沿用原 300 张零重叠校准图。\n\n"
        "adv_selaware 与 adv_joint 仅针对一致性项。冻结输入由 SHA-256 清单固定。"
        "SQLite 在每个图像条件完成后事务提交，主键为阶段、图像、题、条件、特征来源、方法和比例。"
        "POPE 用正分判 Yes；TextVQA 复用实际无 OCR prompt 和留一法；所有区间按图抽样 1,000 次（种子 42）。"
        "强度列是净化前对同图干净 Z 的平均余弦距离。\n\n"
        "E5 只对每图在数据顺序中最先出现的题测延迟。TTFT 含读取图像、预处理、视觉与首 token；"
        "Decode 含之后固定生成的 31 个 token，基准期间禁用 EOS 提前终止。"
        "门控两分支在同一图上分别测量，并另报按真实阈值分支加权的计时。\n",
        encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",nargs="?",choices=("verify","smoke","E1","E2","E4","E5","E6adv","E6popular","report",
                                                *("E3_"+name for name in STRONG)))
    p.add_argument("--dry_run",action="store_true")
    args = p.parse_args()
    if args.dry_run:
        selftest()
    elif args.phase=="verify":
        verify()
    elif args.phase=="report":
        report()
    elif args.phase:
        perform(args.phase)
    else:
        p.error("specify a phase or --dry_run")


if __name__ == "__main__":
    main()
