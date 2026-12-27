"""A2. InternVL single-tile assessment, no CIRA dependency."""
import os,sys,shutil,math,hashlib,importlib,random,traceback
from pathlib import Path
from stats_d import *
from nullx import make,validate_nulls,deterministic_seed
from PIL import Image
import torch,torch.nn.functional as F
from transformers import AutoTokenizer,AutoModel
from contextlib import closing
from assets import checkpoint
from types import SimpleNamespace
X=R/'xmodel'
M=X/'InternVL3_5-8B'
EPS=4/255
TAGS=('gauss_sigma16','gauss_sigma32','pgd_vis_eps4','fastv_sel')
selections=make()
class GateError(Exception):pass
def gate(ok,msg):
    if not ok: raise GateError(msg)
def disk():
    if shutil.disk_usage(X).free<5_000_000_000:
        log('磁盘低于 5 GB，停止。');raise SystemExit(5)
def pixhash(x):return hashlib.sha256(x.detach().cpu().float().contiguous().numpy().tobytes()).hexdigest()
def pixels(it):
    with Image.open(it['path']) as src:
        a=np.array(src.convert('RGB').resize((448,448),Image.Resampling.BICUBIC))
    return torch.from_numpy(a).permute(2,0,1).unsqueeze(0).float().cuda().contiguous()/255
def repeat(z,n):
    return z.repeat_interleave(n,0)
def take(z,i):
    return torch.gather(z,1,i[:,:,None].expand(-1,-1,z.shape[2]))
def cmask(ref,valid):
    size=ref.shape[1]
    upper=torch.ones((size,size),device='cuda',dtype=torch.bool).triu(1)
    mask=upper[None,None,:,:]|(~valid[:,None,None,:])
    return torch.zeros(mask.shape,device='cuda',dtype=ref.dtype).masked_fill_(mask,torch.finfo(ref.dtype).min)
class Model:
    def __init__(self):
        self.t=AutoTokenizer.from_pretrained(str(M),trust_remote_code=True,local_files_only=True,use_fast=False)
        self.m=AutoModel.from_pretrained(str(M),trust_remote_code=True,local_files_only=True,torch_dtype=torch.float16,use_flash_attn=False,low_cpu_mem_usage=True).eval().requires_grad_(False).cuda()
        self.llm=self.m.language_model
        self.text=self.llm.model
        self.text.config._attn_implementation='eager'
        self.vid=self.t.convert_tokens_to_ids('<IMG_CONTEXT>')
        self.m.img_context_token_id=self.vid
        self.get_template=importlib.import_module(type(self.m).__module__).get_conv_template
        self.mean=torch.tensor([.485,.456,.406],device='cuda').view(1,3,1,1)
        self.std=torch.tensor([.229,.224,.225],device='cuda').view(1,3,1,1)
        self.choice=[self.t.encode(s,add_special_tokens=False) for s in ('Yes','No')]
        gate(self.m.num_image_token==256,'expected 256 visual tokens')
    def feat(self,x):
        return self.m.extract_feature(((x-self.mean)/self.std).half())
    def prompt(self,q,expand=True):
        conv=self.get_template(self.m.template);conv.system_message=self.m.system_message
        conv.append_message(conv.roles[0],'<image>\n'+q+' Answer the question using a single word or phrase.')
        conv.append_message(conv.roles[1],None)
        s=conv.get_prompt()
        return s.replace('<image>','<img>'+'<IMG_CONTEXT>'*256+'</img>',1) if expand else s
    def layout(self,it):
        qs=[self.prompt(q['text']) for q in it['questions']]
        self.t.padding_side='right'
        r=self.t(qs,return_tensors='pt',padding=True)
        ids=r.input_ids.cuda();valid=r.attention_mask.bool().cuda()
        b,t=ids.shape
        vi=(ids==self.vid)
        gate(bool((vi.sum(1)==256).all()),'image token count')
        pos=torch.arange(t,device='cuda').expand(b,-1)
        return SimpleNamespace(ids=ids,valid=valid,pos=pos,vis=vi,idx=pos[vi].reshape(b,256),last=valid.sum(1)-1)
    def embed(self,l,z):
        h=self.text.embed_tokens(l.ids)
        return h.masked_scatter(l.vis.unsqueeze(-1),z.expand(len(l.ids),-1,-1).contiguous())
    def prefix(self,l,z):
        h=self.embed(l,z)
        m=cmask(h,l.valid);rope=self.text.rotary_emb(h,l.pos)
        stash=[]
        def record(mod,inp,out):
            w=out[1]
            row=w[torch.arange(len(w),device=h.device),:,l.last,:].float().mean(1).gather(1,l.idx)
            stash.append(row)
        for i in (0,1):
            block=self.text.layers[i]
            tag=block.self_attn.register_forward_hook(record) if i==1 else None
            try:h=block(h,attention_mask=m,position_ids=l.pos,position_embeddings=rope,use_cache=False)
            finally:
                if tag:tag.remove()
            if isinstance(h,tuple):h=h[0]
        return h,stash[0]
    def finish(self,h,pos,valid):
        m=cmask(h,valid)
        rope=self.text.rotary_emb(h,pos)
        for idx in range(2,len(self.text.layers)):
            h=self.text.layers[idx](h,attention_mask=m,position_ids=pos,position_embeddings=rope,use_cache=False)
            if isinstance(h,tuple):h=h[0]
        h=h[torch.arange(len(h),device=h.device),valid.sum(1)-1]
        return self.llm.lm_head(self.text.norm(h)).float()
    def selected(self,l,h,sel):
        d,b,k=sel.shape
        vis=l.idx.unsqueeze(0).expand(d,-1,-1).gather(2,sel)
        keep=(~l.vis).unsqueeze(0).expand(d,-1,-1).clone().scatter_(2,vis,True)
        pos=l.pos.unsqueeze(0).expand(d,-1,-1)[keep].view(d*b,-1)
        valid=l.valid.unsqueeze(0).expand(d,-1,-1)[keep].view(d*b,-1)
        return self.finish(take(h.repeat(d,1,1),pos),pos,valid).reshape(d,b,-1)
    def score(self,l,h,maps):
        s={}
        names=list(maps)
        start=0
        chunk=getattr(self,'replay_chunk',3)
        while start<len(names):
            ns=names[start:start+chunk]
            choice=torch.as_tensor(np.stack([maps[n] for n in ns]),device=h.device,dtype=torch.long)
            try:
                a=self.selected(l,h,choice)[:,:,self.ids].cpu().numpy()
            except torch.OutOfMemoryError:
                if chunk==1:
                    raise
                chunk=1
                self.replay_chunk=chunk
                torch.cuda.empty_cache()
                continue
            for n,sc in zip(ns,a):
                s[n]=sc
            start+=len(ns)
        return s
    @property
    def ids(self):return [v[0] for v in self.choice]
    def base(self,l,x):
        h,w=self.prefix(l,self.feat(x))
        order=torch.argsort(w,dim=1,descending=True,stable=True)
        logits=self.finish(h,l.pos,l.valid)[:,self.ids]
        return h,order.cpu().numpy(),logits.cpu().numpy()
def diagnostics(e,pilot):
    item=pilot[0];qs=item['questions'];xx=pixels(item)
    obj=dict(model='OpenGVLab/InternVL3_5-8B',template=e.prompt(qs[0]['text'],False),ids=e.choice,grid='16x16',criterion='top 16 feature L2 changes for each of 16 4x4 blocks, pooled fraction in intended block on first pilot image')
    save(X/'test2b.json',obj)
    gate(all(len(s)==1 for s in e.choice) and e.ids[0]!=e.ids[1],'Yes/No not distinct single tokens')
    for q in qs:
        seq=e.prompt(q['text'])
        a=e.t.encode(seq)
        gate(all(e.t.encode(seq+s)==a+t for t,s in zip(e.choice,('Yes','No'))),'context token mismatch')
    with torch.inference_mode():
        l=e.layout(item)
        def run():
            z=e.feat(xx)
            h,w=e.prefix(l,z)
            k=w.argsort(dim=1,descending=True,stable=True)
            return z,w,e.selected(l,h,k[None])[0],e.selected(l,h,k[None,:,:64])[0]
        z,w,full,prune=run()
        # Original model prefill, no cut, compare full vocab at each question's last prompt token.
        ref=e.llm(inputs_embeds=e.embed(l,z),attention_mask=l.valid.long(),use_cache=False,return_dict=True).logits
        ref=ref[torch.arange(len(ref),device='cuda'),l.last].float()
        delta=float((ref-full).abs().max())
        same=bool(torch.equal(full[:,e.ids].argmax(1),ref[:,e.ids].argmax(1)))
        det=all(torch.equal(a,b) for a,b in zip([z,w,full,prune],run()))
        obj.update(max_error=delta,same=same,repeat=det,peak_gib=torch.cuda.max_memory_allocated()/2**30)
        save(X/'test2b.json',obj)
        gate(np.isfinite(delta) and delta<.01 and same,'N=256 reference mismatch')
        gate(det,'non-repeatable forward')
        hits=[]
        for b in range(16):
            y,x=divmod(b,4)
            s=xx.clone()
            tile=s[:,:,y*112:(y+1)*112,x*112:(x+1)*112]
            tile.copy_(1-tile)
            top=(e.feat(s)-z).float().norm(dim=-1)[0].topk(16).indices.cpu().numpy()
            hits.append(int(((top//64==y)&(top%16//4==x)).sum()))
        obj.update(hits=hits,fraction=sum(hits)/256,regression=rd(X/'null_regression.json'))
        save(X/'test2b.json',obj)
        gate(obj['fraction']>=.9,'grid mapping below 90%')
    log('X′ Gate 2B · '+json.dumps(obj,ensure_ascii=False))
def make_views(e,x,item):
    # All tensors in memory are float32 in the same RGB space. No external inputs beyond this item.
    name=item['image']
    for sig in (16,32):
        seed=deterministic_seed(f'gauss:{sig}:{name}:exp14')
        noise=np.random.Generator(np.random.PCG64(seed)).normal(0,sig/255,tuple(x.shape)).astype(np.float32)
        yield f'gauss_sigma{sig}',(x+torch.from_numpy(noise).cuda()).clamp(0,1)
    with torch.no_grad():
        clean_z=e.feat(x).float()
        layouts=[e.layout(dict(questions=[q])) for q in item['questions']]
        top=[e.prefix(l,clean_z.half())[1].argsort(dim=1,descending=True,stable=True)[:,:64] for l in layouts]
    for name2,n in [('pgd_vis_eps4',10),('fastv_sel',20)]:
        seed=deterministic_seed(f'exp14:{name2}:{name}')%(2**63)
        gen=torch.Generator(device='cuda').manual_seed(seed)
        adv=(x+(torch.rand(x.shape,device='cuda',generator=gen)*2-1)*EPS).clamp(0,1)
        for _ in range(n):
            xx=adv.detach().requires_grad_(True)
            z=e.feat(xx)
            if name2=='pgd_vis_eps4':
                loss=(1-F.cosine_similarity(z.float(),clean_z,dim=-1)).mean()
                grad=torch.autograd.grad(loss,xx)[0]
            else:
                gz=torch.zeros_like(z,dtype=torch.float32)
                for l,t in zip(layouts,top):
                    leaf=z.detach().requires_grad_(True)
                    prob=e.prefix(l,leaf)[1]
                    mass=prob.gather(1,t).sum()/prob.sum()
                    loss=-torch.log(mass)/len(layouts)
                    gz.add_(torch.autograd.grad(loss,leaf)[0].float())
                grad=torch.autograd.grad(z,xx,grad_outputs=gz.half())[0]
            gate(bool(grad.isfinite().all() and grad.abs().max()>0),'invalid image gradient')
            adv=(adv+EPS/4*grad.sign()).clamp(x-EPS,x+EPS).clamp(0,1)
        yield name2,adv.detach()
def eval_arms(e,item,l,c,a,name):
    im=item['image']; meta=[]; picks={}
    for j,q in enumerate(item['questions']):
        info={}
        for f in ['uniband_nulls','spatial_nulls']:
            draws,info1=selections[f](c[1][j],a[1][j,:64],64,name,im,str(q['question_id']))
            info.update(info1)
            for key,sel in draws.items():picks.setdefault(key,[]).append(sel)
        meta.append(info)
    pools={f'{n}:{i}':np.stack(v) for (n,i),v in picks.items()}
    def side(h,arm):
        base={'CC' if arm=='AC' else 'CA':c[1][:,:64],arm:a[1][:,:64]}
        return e.score(l,h,{**base,**{n+':'+arm:v for n,v in pools.items()}})
    res={**side(c[0],'AC'),**side(a[0],'AA')}
    gate(len(res)==34 and all(np.isfinite(v).all() for v in res.values()),'invalid arms')
    return res,meta

