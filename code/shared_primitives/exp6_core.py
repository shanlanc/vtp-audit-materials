
"""Frozen inputs, image-level inference and paired estimators for Experiment 6."""

from collections import defaultdict
from contextlib import ExitStack
import csv
import json
import math
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np

from exp3_fastv_robustness import K, T, QUESTIONS, atomic, relative_compute, seed_of, write_json
from exp4_purification import VisionStudy, detection_tail, projected
from migration.exp5_common import group_means, write_rows
from migration.exp5_language import rank_score
from migration.portable_utils import load_attack_pixels, load_dataset, read_json
from migration.weights_mode import WeightsModeDecoder

ROOT = Path(__file__).resolve().parent
RATIOS = {"0.5":288, "0.25":144, "0.10":58}
VIEWS = {"blur1.0":("blur",1.), "resize0.5":("resize",.5), "jpeg50":("jpeg",50)}
HYBRIDS = tuple(f"hyb_{v}_{w}" for v in ("blur1.0","jpeg50") for w in ("0.25","0.5","0.75"))
DEFAULT = "hyb_blur1.0_0.5"
BASIC = ("clean","adv_eps4","adv_eps8")
EOT = ("adv_eot_jpeg","adv_evade_1.0","adv_evade_3.0")
DETECTORS = {"pair_cos_T1":"blur1.0","pair_cos_jpeg50":"jpeg50"}
VISUAL = (576,4096)
SEED = 42

class DiskLow(RuntimeError):
    pass

class FatalShape(RuntimeError):
    pass

def guard(path):
    if shutil.disk_usage(path).free < 8_000_000_000:
        raise DiskLow("Data disk remaining below 8 GB")

def named_rows(path):
    with path.open(encoding="utf-8-sig",newline="") as handle:
        yield from csv.DictReader(handle)

def new_assets(out):
    dataset = load_dataset(ROOT)
    attacks = {}
    path = ROOT/"results_exp5/partD_attack.csv"
    for row in named_rows(path):
        key = (row["image"],row["condition"])
        if key in attacks:
            raise ValueError(f"Duplicate Exp5 attack record: {key}")
        attacks[key] = row
    return SimpleNamespace(out=out, split=dataset, exp5_attacks=attacks)

def pixel_path(ctx, image, condition):
    return ctx.out/"pixels"/image["image_key"]/(condition+".npz")

def save_pixels(ctx, image, condition, pixels, **extra):
    guard(ctx.out)
    path = pixel_path(ctx,image,condition)
    array = pixels.detach().cpu().numpy()
    atomic(path,lambda handle: np.savez_compressed(handle,pixels=array,**extra))

def frozen_pixels(ctx, engine, image, condition):
    import torch
    if condition=="clean":
        return engine.pixels({**image,"path":ROOT/image["path"]})
    if condition in ("adv_eps4","adv_eps8"):
        array = load_attack_pixels(ROOT/image["attack"],condition)
    else:
        if condition in EOT:
            path = ROOT/"results_exp5/cache/D_attack"/image["image_key"]/(condition+".npz")
            row = ctx.exp5_attacks.get((image["image"],condition))
            if row is None or row["cache_path"].replace("\\","/").split("/")[-2:] != [image["image_key"],path.name]:
                raise FileNotFoundError(f"Missing or invalid Exp5 index: {image['image']} {condition}")
        else:
            path = pixel_path(ctx,image,condition)
        if not path.is_file():
            raise FileNotFoundError(f"Missing saved pixel input: {path}")
        with np.load(path,allow_pickle=False) as archive:
            array = archive["pixels"]
    if array.shape!=(1,3,336,336) or array.dtype!=np.float32 or not np.isfinite(array).all() or array.min()<0 or array.max()>1:
        raise ValueError(f"Bad pixels: {image['image']} {condition}")
    return torch.from_numpy(array).to(engine.device)

def feature(engine, pixels):
    try:
        z=projected(engine,pixels)
    except ValueError as error:
        if "projected Z" in str(error):
            raise FatalShape(str(error)) from error
        raise
    if z.shape[1:] != VISUAL:
        raise FatalShape(f"Z shape {tuple(z.shape)}")
    return z

def distance(a,b):
    import torch.nn.functional as F
    return (1-F.cosine_similarity(a.float(),b.float(),dim=-1)).clamp(0,2)

def stable_indices(x, reverse=False):
    return np.argsort(-x if reverse else x,axis=-1,kind="stable")

def image_features(engine, pixels, keys, transformed=None):
    z = feature(engine,pixels)[0]
    vectors = {}
    features = {}
    transformed = {} if transformed is None else transformed
    for key in keys:
        view = transformed.get(key)
        if view is None:
            view = engine.aug.transform(pixels,*VIEWS[key])
        other = feature(engine,view)[0]
        features[key] = other
        vectors[key] = distance(z,other).detach().cpu().numpy()
    if len(vectors)==3:
        vectors["mv"] = np.mean(list(vectors.values()),axis=0)
    return z,vectors,features

def cases(methods, ratios, include_full=True):
    result = [("full","all",0)] if include_full else []
    for method in methods:
        if method=="full":
            continue
        for ratio in ratios:
            result.extend((method,ratio,rep) for rep in range(2 if method=="random" else 1))
    return list(dict.fromkeys(result))

def view_keys(methods):
    keys=set()
    for method in methods:
        if method.startswith("hyb_"):
            keys.add(method[4:].rsplit("_",1)[0])
        if method.startswith("cons_"):
            keys.add(method[5:])
    return set(VIEWS) if "mv" in keys else keys

class Decoder(WeightsModeDecoder):
    def variants(self, layout, z, image, vectors, choices, qids):
        torch = self.torch
        scores, indices = {}, {}
        if ("full","all",0) in choices:
            key=("score","none")
            scores["full","all",0] = self.score_cases(layout,[(key,z)],{key:{"full"}},
                                                        prefix_mode=len(qids)>1)[(key,"full")]
        pruned=[choice for choice in choices if choice[0]!="full"]
        if not pruned:
            return scores,indices
        state=self.unpruned(layout,z)
        with self.layer(0) as first,self.layer(1) as second:
            self.text.config._attn_implementation="sdpa"
            self.apply(first,state)
            self.text.config._attn_implementation="eager"
            attention=self.apply(second,state,layout[3]).float().cpu().numpy()
        ranks=rank_score(attention)
        pure=stable_indices(attention,True)
        states={}
        for key in pruned:
            method,ratio,rep=key
            count=RATIOS[ratio]
            if method=="fastv":
                keep=pure[:,:count]
            elif method=="random":
                keep=np.stack([np.random.default_rng(seed_of(SEED,image["image_key"],q,rep,"B"))
                               .permutation(576)[:count] for q in qids])
            elif method.startswith("hyb_"):
                view,w=method[4:].rsplit("_",1)
                weight=float(w)
                keep=stable_indices((1-weight)*ranks+weight*rank_score(-vectors[view]),True)[:,:count]
            elif method.startswith("cons_") or method in ("oracle_min","oracle_max"):
                if method.startswith("cons_"):
                    order=stable_indices(vectors[method[5:]])
                else:
                    order=stable_indices(vectors["pollution"],method=="oracle_max")
                keep=np.broadcast_to(order[None,:count],(len(qids),count)).copy()
            else:
                raise ValueError(f"Unknown selection strategy: {method}")
            indices[key]=keep
            states[key]=self.prune(state,layout,torch.as_tensor(keep,device=self.device))
        for li in range(K,T):
            with self.layer(li) as block:
                for value in states.values():
                    self.apply(block,value)
        scores.update({key:self.ending_score(value) for key,value in states.items()})
        return scores,indices

    def score_image(self,image,z,vectors,choices,batch=6):
        torch = self.torch
        scores,indices = defaultdict(list),defaultdict(list)
        for begin in range(0,6,batch):
            qids=list(range(begin,min(begin+batch,6)))
            layout=self.layout([QUESTIONS[q] for q in qids])
            try:
                values,chosen=self.variants(layout,z.half(),image,vectors,choices,qids)
            except torch.cuda.OutOfMemoryError as error:
                if batch==1:
                    raise
                error.__traceback__=None
                self.torch.cuda.empty_cache()
                print(f"OOM {image['image']} retry with question batch {max(1,batch//2)}",flush=True)
                return self.score_image(image,z,vectors,choices,max(1,batch//2))
            for key,array in values.items():
                scores[key].append(array)
            for key,array in chosen.items():
                indices[key].append(array)
        return ({key:np.concatenate(value) for key,value in scores.items()},
                {key:np.concatenate(value) for key,value in indices.items()})

def make_decoder(mode,stack,batch=6):
    return Decoder(SimpleNamespace(weights_mode=mode, device="cuda:0", model_dir=ROOT/"data/llava-full",
                                   batch_size=batch),stack)

def measure(ctx,engine,image,condition,features,choice_grid,keys):
    name=image["image"]
    def tag(value):
        return value.replace("/","_")
    paths = {f:ctx.out/"items"/image["image_key"]/tag(condition)/f"{f}.json" for f in features}
    saved = {f:read_json(path) if path.is_file() else {} for f,path in paths.items()}
    remaining = {f:[choice for choice in choice_grid if "|".join(map(str,choice)) not in saved[f].get("cases",{})]
                 for f in features}
    if not any(remaining.values()) and all("detectors" in row for row in saved.values()):
        return saved
    guard(ctx.out)
    pixels=frozen_pixels(ctx,engine,image,condition)
    keys=set(keys) | {"blur1.0","jpeg50"}
    z,vecs,views=image_features(engine,pixels,sorted(keys))
    clean=z if condition=="clean" else feature(engine,frozen_pixels(ctx,engine,image,"clean"))[0]
    detector={n:float(vecs[v].mean()) for n,v in DETECTORS.items()}
    detector["tail_ratio32"]=detection_tail(engine.torch.linalg.svdvals(z.float()))
    for group in features:
        if not remaining[group] and "detectors" in saved[group]:
            continue
        zz=z if group=="orig" else views["jpeg50"]
        residual=np.zeros(576,dtype=np.float32) if condition=="clean" and group=="orig" else distance(zz,clean).cpu().numpy()
        if np.min(residual)<0 or np.max(residual)>2:
            raise ValueError("Pollution is outside [0,2]")
        collected=saved[group].setdefault("cases",{})
        if remaining[group]:
            scores,indices=engine.score_image(image,zz,{**vecs,"pollution":residual},remaining[group])
            for choice,values in scores.items():
                kept=indices.get(choice)
                collected["|".join(map(str,choice))]={
                    "scores":values.tolist(),"retained": float(residual.mean() if kept is None else residual[kept].mean())}
        row={**saved[group],"image":name,"condition":condition,"features":group,"detectors":detector,
             "distance":float(residual.mean())}
        write_json(paths[group],row)
        saved[group]=row
    return saved

def read_case(ctx,image,condition,group="orig"):
    path=ctx.out/"items"/image["image_key"]/condition/f"{group}.json"
    return read_json(path) if path.is_file() else None

def rows_for(ctx, images, conditions, choices, groups=("orig",)):
    rows=[]
    for image in images:
        clean=read_case(ctx,image,"clean")
        if clean is None or "full|all|0" not in clean["cases"]:
            continue
        ref=np.asarray(clean["cases"]["full|all|0"]["scores"])
        for condition in conditions:
            for group in groups:
                record=read_case(ctx,image,condition,group)
                if record is None:
                    continue
                for method,ratio,rep in choices:
                    cached=record["cases"].get(f"{method}|{ratio}|{rep}")
                    if cached:
                        scores=np.asarray(cached["scores"])
                        rows.append(dict(image=image["image"],condition=condition,features=group,method=method,
                                         ratio=ratio,rep=rep,flip=float(np.mean((scores>0)!=(ref>0))),
                                         retained=cached["retained"],distance=record["distance"],
                                         **record["detectors"]))
    return rows

def mean_groups(rows, keys, values):
    per_image=defaultdict(list)
    for row in rows:
        per_image[tuple(row[k] for k in keys)+(row["image"],)].append(row)
    collapsed=[]
    for key,replicates in per_image.items():
        row=dict(zip(keys,key[:-1]))
        for name in values:
            numbers=[item[name] for item in replicates if item.get(name) is not None]
            row[name]=float(np.mean(numbers)) if numbers else None
        collapsed.append(row)
    return group_means(collapsed,keys,values,SEED)

def paired(rows, target, reference, label, value="flip"):
    from migration.exp5_common import average
    from exp4_report import ClusterBootstrap
    def by_image(match):
        groups=defaultdict(list)
        for row in rows:
            if all(row.get(k)==v for k,v in match.items()):
                groups[row["image"]].append(row[value])
        return {key:np.mean(arr) for key,arr in groups.items()}
    a,b=by_image(target),by_image(reference)
    keys=sorted(a.keys() & b.keys())
    stats=average(ClusterBootstrap(SEED),[a[k]-b[k] for k in keys])
    return {"comparison":label,"target":target,"reference":reference,**stats}

def quantile_bounds(values, alpha=.05):
    ordered=np.sort(values)
    n=len(ordered)
    if n<39:
        raise ValueError(f"At least 39 valid dev clean scores required for two-sided alpha=.05, got {n}")
    return {"n":n,"single":float(ordered[math.ceil((n+1)*(1-alpha))-1]),
            "lo":float(ordered[max(1,math.floor((n+1)*alpha/2))-1]),
            "hi":float(ordered[math.ceil((n+1)*(1-alpha/2))-1]),
            "p95":float(np.quantile(ordered,.95)),"median":float(np.median(ordered))}

def score_changes(a,b):
    a,b=np.asarray(a),np.asarray(b)
    if a.shape!=b.shape or not a.size:
        raise ValueError(f"No matching scores: {a.shape} vs {b.shape}")
    return {"n":len(a),"max_abs_diff":float(np.max(np.abs(a-b))),"sign_changes":int(((a>0)!=(b>0)).sum())}

def compare_reference(rows, compute_groups, select):
    items=defaultdict(list)
    for row in rows:
        if select(row):
            items[tuple(row[k] for k in compute_groups)].append(row)
    return items
