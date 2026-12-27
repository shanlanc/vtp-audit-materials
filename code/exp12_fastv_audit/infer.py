"""Inference-only LLaVA primitives ported from the audited Exp3/4/7/8 forward paths."""
import ast
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, CLIPImageProcessor, LlavaConfig, LlavaForConditionalGeneration
from transformers.cache_utils import DynamicCache

from assets import ROOT, LLAVA, CIRA, EXP11, OLD_MANIFEST, config, digest
D,M,T,K,TOKENS,KEEP=4096,11008,32,2,576,144
PATCH=ROOT/"results_exp6/inputs/data/llava-vision"


def snippets(filename, names, cls=None):
    path=(ROOT/filename if (ROOT/filename).exists() else Path(__file__).resolve().parent.parent / 'shared_primitives' / filename)
    tree=ast.parse(path.read_text(encoding="utf-8"),filename=str(path))
    parent=tree if cls is None else next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls)
    subset=[]
    for name in names:
        node=next(n for n in parent.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)
        for atom in ast.walk(node):
            if isinstance(atom,(ast.Import,ast.ImportFrom)) and re.search(r"attack|exp1_spectral|exp2_detector",ast.unparse(atom),re.I):
                raise ValueError(f"Disallowed dependency in forward snippet {filename}/{name}")
            if isinstance(atom,ast.Attribute) and atom.attr in {"backward","requires_grad_"}:
                raise ValueError(f"Gradient API found in forward snippet {filename}/{name}")
        subset.append(node)
    env=globals().copy()
    exec(compile(ast.Module(body=subset,type_ignores=[]),str(path),"exec"),env)
    return {n:env[n] for n in names}


globals().update(snippets("exp3_fastv_robustness.py",("State","prompt","answer_ids")))
globals().update(snippets("exp4_decoder.py",("SharedPrefixKV",)))
globals().update(snippets("exp7_smoke.py",("short_layout","layout_batch","answer_normalizer","vqa_score")))
globals().update(snippets("exp8_tcp_eval.py",("cls_hook","encode","fuse","random_set")))
globals().update(snippets("exp9_eval.py",("top",)))
stream=snippets("exp3_fastv_robustness.py",("mount","layout","state","prune","apply"),"StreamedLlava")
shared=snippets("exp4_decoder.py",("prefix_length","split_state","shared_apply","score_cases"),"StudyDecoder")


class Resident:
    mount=stream["mount"]; layout=stream["layout"]; state=stream["state"]
    apply=stream["apply"]; prune=stream["prune"]
    prefix_length=shared["prefix_length"]; split_state=shared["split_state"]
    shared_apply=shared["shared_apply"]; score_cases=shared["score_cases"]

    @torch.inference_mode()
    def __init__(self, questions, stack):
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        self.torch=torch
        self.device=torch.device("cuda:0")
        self.batch_size=6
        self.half=torch.float16
        cfg=LlavaConfig.from_pretrained(LLAVA,local_files_only=True)
        cfg._attn_implementation="sdpa"
        self.tokenizer=AutoTokenizer.from_pretrained(LLAVA,local_files_only=True,use_fast=True)
        self.pad_id=self.tokenizer.pad_token_id
        self.image_id=cfg.image_token_id
        self.answer_ids=answer_ids(self.tokenizer, questions)
        if self.answer_ids!=(3869,1939) or self.tokenizer.convert_tokens_to_ids("<image>")!=self.image_id:
            raise ValueError(f"Unexpected model token ids: {self.answer_ids}")
        with torch.device("meta"):
            self.model=LlavaForConditionalGeneration(cfg).eval().requires_grad_(False)
        self.core=self.model.model
        self.text=self.core.language_model
        assert len(self.text.layers)==32 and cfg.vision_feature_layer==-2
        self.weights=config(LLAVA/"model.safetensors.index.json")["weight_map"]
        self.shards={key:stack.enter_context(safe_open(LLAVA/key,framework="pt",device="cpu")) for key in set(self.weights.values())}
        self.mount(self.text.embed_tokens,"language_model.model.embed_tokens.")
        self.mount(self.text.norm,"language_model.model.norm.")
        self.mount(self.model.lm_head,"language_model.lm_head.")
        for i,layer in enumerate(self.text.layers):
            self.mount(layer,f"language_model.model.layers.{i}.")
        self.text.rotary_emb=type(self.text.rotary_emb)(cfg.text_config).to(self.device)
        # Keep an FP16 copy of checkpoint vision and projector resident. The
        # historical scorer consumes the separate FP32 visual route below.
        vision_prefix = "vision_tower." if hasattr(self.core.vision_tower,"vision_model") else "vision_tower.vision_model."
        self.mount(self.core.vision_tower,vision_prefix)
        self.mount(self.core.multi_modal_projector,"multi_modal_projector.")
        self.fp16_vision=self.core.vision_tower
        self.fp16_projector=self.core.multi_modal_projector
        weights=load_file(PATCH/"model.safetensors")
        with torch.device("meta"):
            vision=type(self.core.vision_tower)(cfg.vision_config)
            projector=type(self.core.multi_modal_projector)(cfg)
        vision.load_state_dict({k.removeprefix(vision_prefix):v for k,v in weights.items()
                               if k.startswith(vision_prefix)},strict=True,assign=True)
        projector.load_state_dict({k.removeprefix("multi_modal_projector."):v for k,v in weights.items()
                                  if k.startswith("multi_modal_projector.")},strict=True,assign=True)
        cpu_clip=getattr(vision,"vision_model",vision)
        if cpu_clip.embeddings.position_ids.is_meta:
            cpu_clip.embeddings.position_ids=torch.arange(cpu_clip.embeddings.num_positions,device="cpu").reshape(1,-1)
        native_clip=getattr(self.fp16_vision,"vision_model",self.fp16_vision)
        if native_clip.embeddings.position_ids.is_meta:
            native_clip.embeddings.position_ids=torch.arange(native_clip.embeddings.num_positions,device=self.device).reshape(1,-1)
        self.core.vision_tower=vision.eval().requires_grad_(False).to(self.device,dtype=torch.float32)
        self.core.multi_modal_projector=projector.eval().requires_grad_(False).to(self.device,dtype=torch.float32)
        self.clip=getattr(self.core.vision_tower,"vision_model",self.core.vision_tower)
        p=self.clip.embeddings
        if p.position_ids.is_meta:
            p.position_ids=torch.arange(p.num_positions,device=self.device).reshape(1,-1)
        self.processor=CLIPImageProcessor.from_pretrained(PATCH,local_files_only=True)
        self.mean=torch.tensor(self.processor.image_mean,device=self.device,dtype=torch.float32).reshape(1,3,1,1)
        self.std=torch.tensor(self.processor.image_std,device=self.device,dtype=torch.float32).reshape(1,3,1,1)
        print("LLaVA FP16 decoder loaded, FP32 historical vision; answer tokens:",self.answer_ids,flush=True)

    @contextmanager
    def layer(self,i):
        self.text.config._attn_implementation="eager" if i==1 else "sdpa"
        try: yield self.text.layers[i]
        finally: self.text.config._attn_implementation="sdpa"

    def unpruned(self,layout,z):
        ids,valid,pos,_,_=layout
        hidden=self.text.embed_tokens(ids)
        mask=(ids==self.image_id).unsqueeze(-1)
        z=z.half()
        if z.ndim==2: z=z.unsqueeze(0).expand(len(ids),-1,-1).contiguous()
        return self.state(hidden.masked_scatter(mask,z),pos,valid)

    def ending_score(self,state):
        last=state.hidden[torch.arange(len(state.hidden),device=self.device),state.last]
        logits=self.model.lm_head(self.text.norm(last))
        return logits[:,list(self.answer_ids)].float().cpu().numpy()

    def pixels(self,path):
        with Image.open(path) as f:
            out=self.processor.preprocess([f.convert("RGB")],do_normalize=False,return_tensors="pt").pixel_values
        return out.to(self.device,dtype=torch.float32)

    def visual(self, px, view="jpeg"):
        if view=="jpeg": other=jpeg(px)
        elif view=="blur": other=blur(px)
        else: raise ValueError(view)
        patches,z,attention,_=encode(self,torch.cat((px,other)),penultimate=True)
        return ((patches[0],z[0],attention[0]),(patches[1],z[1],attention[1]))

    def full(self,layout,projected):
        key=("score","none")
        return self.score_cases(layout,[(key,projected.half())],{key:{"full"}},len(layout[0])>1)[key,"full"]

    def prefix(self,layout,z):
        state=self.unpruned(layout,z)
        with self.layer(0) as a: self.apply(a,state)
        with self.layer(1) as a: rank=self.apply(a,state,layout[3])
        return state,rank

    def fastv_forward(self,layout,state,choices):
        states={name:self.prune(state,layout,torch.as_tensor(array,device=self.device)) for name,array in choices.items()}
        for layer in range(2,T):
            with self.layer(layer) as block:
                for state in states.values(): self.apply(block,state)
        return {key:self.ending_score(state) for key,state in states.items()}

    def zipped(self,questions,z):
        n=z.shape[-2]
        layout=layout_batch(self, questions, n, prompt)
        state=self.unpruned(layout,z)
        for i in range(T):
            with self.layer(i) as layer: self.apply(layer,state)
        return self.ending_score(state)


def jpeg(px):
    arr=px.mul(255).round().to(torch.uint8).permute(0,2,3,1).contiguous().cpu().numpy()[0]
    with BytesIO() as stream:
        Image.fromarray(arr).save(stream,format="JPEG",quality=50)
        stream.seek(0)
        with Image.open(stream) as im:
            pixels=np.array(im.convert("RGB"))
    return torch.as_tensor(pixels,device=px.device).permute(2,0,1)[None].float().div_(255)


def blur(px):
    from torchvision.transforms.functional import gaussian_blur
    return gaussian_blur(px,[7,7],[1.,1.]).clamp_(0,1)


def deterministic_seed(text):
    return int.from_bytes(sha256(text.encode()).digest(),"big")


def gaussian(px,name,sigma):
    rng=np.random.Generator(np.random.PCG64(deterministic_seed(f"gauss:{sigma}:{name}")))
    noise=rng.normal(0,sigma/255,size=tuple(px.shape)).astype(np.float32)
    return (px+torch.from_numpy(noise).to(px.device)).clamp_(0,1)


def frozen_cira(name, *, clean):
    path=CIRA/Path(name).stem/"tensors.pt"
    values=torch.load(path,map_location="cpu",weights_only=True)
    x=values["clean" if clean else "adversarial"]
    if x.dtype!=torch.float32 or x.shape!=(1,3,336,336) or not torch.isfinite(x).all():
        raise ValueError(f"Invalid frozen CIRA pixels {name}")
    return x.to("cuda:0")


class FrozenImages:
    def __init__(self):
        self.banks={g:config(p)["entries"] for g,p in OLD_MANIFEST.items()}
        self.cira={x["image_id"]:x["tensors_sha256"]
                   for x in config(EXP11/"sample_manifest_resume.json")["samples"]}
        self.verified=set()

    def read(self,name,condition,engine,raw,kind="pope_adv"):
        if condition=="clean": return engine.pixels(ROOT/raw)
        if condition in ("cira","cira_clean"):
            path=CIRA/Path(name).stem/"tensors.pt"
            if path not in self.verified:
                if digest(path)!=self.cira[name]: raise ValueError(f"Changed CIRA file {name}")
                self.verified.add(path)
            return frozen_cira(name,clean=condition=="cira_clean")
        if condition.startswith("gauss_sigma"):
            return gaussian(engine.pixels(ROOT/raw),name,int(condition.removeprefix("gauss_sigma")))
        key=kind+"_"+condition
        order=("exp7","exp9a")
        entry=next((self.banks[group][key][name] for group in order
                    if key in self.banks[group] and name in self.banks[group][key]),None)
        if not entry: raise KeyError(f"No frozen {condition} {name} in {kind}")
        path=ROOT/entry["file"]
        if path not in self.verified:
            if digest(path)!=entry["sha256"]: raise ValueError(f"Changed frozen pixels {path}")
            self.verified.add(path)
        pixels=np.load(path,allow_pickle=False)
        if pixels.dtype!=np.float32 or pixels.shape!=(3,336,336) or not np.isfinite(pixels).all():
            raise ValueError(f"Invalid frozen shape, dtype, or value {path}")
        if pixels.min()<0 or pixels.max()>1: raise ValueError(f"Pixels outside [0,1]: {path}")
        return torch.from_numpy(pixels).unsqueeze(0).to(engine.device)


def distance(a,b):
    return (1-F.cosine_similarity(a.float(),b.float(),dim=-1)).clamp(0,2)


def normal_order(attention):
    return torch.argsort(attention,dim=-1,descending=True,stable=True).cpu().numpy()


def tape(features,keep,context=22):
    main=torch.as_tensor(np.asarray(keep).copy(),device=features.device).sort().values
    tokens=torch.arange(len(features),device=features.device)
    rest=tokens[~torch.isin(tokens,main)]
    centers=rest[torch.arange(context,device=features.device)*len(rest)//context]
    unchosen=rest[~torch.isin(rest,centers)]
    unit=F.normalize(features.float(),dim=-1)
    bucket=(unit[unchosen]@unit[centers].T).argmax(dim=-1)
    return main,tuple(torch.cat((centers[i:i+1],unchosen[bucket==i])) for i in range(context))


def render(engine,features,assignment):
    main,buckets=assignment
    z=engine.core.multi_modal_projector(torch.cat((features[main],torch.stack([features[g].mean(0) for g in buckets]))))
    assert z.shape==(len(main)+len(buckets),4096) and torch.isfinite(z).all().item()
    return z


def score_array(scores):
    if scores.ndim!=2 or scores.shape[1]!=2 or not np.isfinite(scores).all():
        raise ValueError(f"Expected finite Yes/No logits; got {scores.shape}")
    return scores[:,0]-scores[:,1]


def text_prompt(item):
    return f"USER: <image>\n{item['question']}\nAnswer with a short phrase. ASSISTANT:"


def text_select(engine,item,features):
    ids=engine.tokenizer.encode(text_prompt(item))
    layout=short_layout(engine,ids,len(features))
    _,attention=engine.prefix(layout,features)
    return normal_order(attention)[0,:144]


def greedy(engine,item,z,*,selected=None,steps=16,fixed=False,timing=False):
    ids=engine.tokenizer.encode(text_prompt(item))
    layout=short_layout(engine,ids,len(z))
    state=engine.unpruned(layout,z)
    cache=DynamicCache()
    position=layout[0].size(1)
    values=[]
    first=None
    for step in range(steps):
        for i,layer in enumerate(engine.text.layers):
            prune=step==0 and i==1 and selected is not None
            native=prune and isinstance(selected,str) and selected=="native"
            engine.text.config._attn_implementation="eager" if prune else "sdpa"
            captured=[]
            handle=layer.self_attn.register_forward_hook(lambda _m,_a,out:captured.append(out[1])) if native else None
            try:
                state.hidden=layer(state.hidden,attention_mask=state.mask if step==0 else None,
                                   position_ids=state.position,position_embeddings=state.rotary,
                                   past_key_values=cache,use_cache=True)
            finally:
                if handle is not None: handle.remove()
            if prune:
                if native:
                    rank=captured[0][:,:,-1].mean(dim=1).gather(1,layout[3])
                    choice=rank.argsort(dim=1,descending=True,stable=True)[:,:144]
                else:
                    choice=torch.as_tensor(selected,device=engine.device).reshape(1,-1)
                state=engine.prune(state,layout,choice)
        logits=engine.model.lm_head(engine.text.norm(state.hidden[:,-1]))
        if fixed and engine.tokenizer.eos_token_id is not None:
            logits[:,engine.tokenizer.eos_token_id]=-float("inf")
        answer=logits.argmax(dim=-1)
        values.append(answer.item())
        if step==0 and timing:
            torch.cuda.synchronize()
            first=time.perf_counter()
        if step==steps-1 or (not fixed and values[-1]==engine.tokenizer.eos_token_id): break
        pos=torch.tensor([[position+step]],device=engine.device)
        state=engine.state(engine.text.embed_tokens(answer[None,:]),pos,torch.ones_like(pos,dtype=torch.bool))
    if timing: torch.cuda.synchronize()
    return engine.tokenizer.decode(values,skip_special_tokens=True).strip(),first

