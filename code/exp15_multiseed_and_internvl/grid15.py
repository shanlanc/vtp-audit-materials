"""Use the A2 empirical diagnostic as a control and test the actual InternVL token mapping."""
from common15 import *
import inspect
from types import SimpleNamespace
import torch
D=R/'r2_x'

def llava_empirical():
    from exp13b_gen_pgd_formal import load_fp32_vision,project_vision_diff
    from PIL import Image
    d=read(B/'xmodel/pilot.json')[0]
    v,p,proc,mean,std=load_fp32_vision(torch.device('cuda:0'))
    with Image.open(d['path']) as image:
        clean=proc.preprocess([image.convert('RGB')],do_normalize=False,return_tensors='pt')['pixel_values'].float().cuda()
    assert clean.shape==(1,3,336,336)
    with torch.inference_mode():
        f=project_vision_diff(v,p,mean,std,clean)
        assert f.shape[1]==576
        hits=[]
        for block in range(16):
            y,x=divmod(block,4)
            changed=clean.clone()
            tile=changed[:,:,y*84:(y+1)*84,x*84:(x+1)*84]
            tile.copy_(1-tile)
            out=project_vision_diff(v,p,mean,std,changed)
            top=(out-f).float().norm(dim=-1)[0].topk(36).indices.cpu().numpy()
            hits.append(int(((top//144==y)&(top%24//6==x)).sum()))
    r=dict(pilot_image=d['image'],blocks=16,hits=hits,total=576,fraction=sum(hits)/576,threshold=.90,pass_test=sum(hits)/576>=.90)
    save(D/'llava_empirical.json',r)
    log(f"R2 经验网格对照 · LLaVA {sum(hits)}/576 ({r['fraction']:.2%})，沿用 90% 阈值。")

def exact(engine):
    # Inject position IDs at the ViT output, then capture the production projector input.
    model=engine.m
    vit=model.vision_model
    emb=vit.embeddings
    source=inspect.getsource(type(emb).forward)
    assert 'flatten(2).transpose(1, 2)' in source
    assert tuple(emb.patch_embedding.stride)==(14,14) and tuple(emb.patch_embedding.kernel_size)==(14,14)
    assert vit.config.image_size==448 and model.downsample_ratio==.5
    dtype=next(vit.parameters()).dtype
    dev=next(vit.parameters()).device
    dim=vit.config.hidden_size
    labels=torch.arange(1024,device=dev,dtype=dtype).view(1,32,32,1).expand(1,32,32,dim).contiguous()
    vt=torch.cat((torch.full((1,1,dim),-1,device=dev,dtype=dtype),labels.reshape(1,1024,dim)),1)
    hidden=[vt]*(1+vit.config.num_hidden_layers)
    captured=[]
    def fake(_a,_i,_o):
        return SimpleNamespace(last_hidden_state=vt,hidden_states=hidden)
    def spy(_m,inputs):
        captured.append(inputs[0].detach())
    with torch.inference_mode():
        hh=vit.register_forward_hook(fake)
        ph=model.mlp1.register_forward_pre_hook(spy)
        try:
            out=model.extract_feature(torch.zeros((1,3,448,448),dtype=dtype,device=dev))
        finally:
            hh.remove()
            ph.remove()
    v=captured[0]
    assert out.shape[1]==256 and v.shape==(1,256,4*dim)
    labels=v.reshape(256,4,dim).int()
    assert bool((labels==labels[:,:,:1]).all())
    observed=labels[:,:,0].cpu().tolist()
    expected=[[rr*32+cc for rr in (2*r,2*r+1) for cc in (2*c,2*c+1)] for r in range(16) for c in range(16)]
    valid=[sorted(o)==e for o,e in zip(observed,expected)]
    r=dict(tokens=256,matches=sum(valid),ps_version=model.ps_version,pass_test=all(valid),
           patch_embedding_order='Conv2d output H×W flattened row-major',patches_per_token=observed)
    save(D/'internvl_exact.json',r)
    if not all(valid):raise ValueError(f'Precise InternVL grid gate failed: {sum(valid)}/256')
    log('R2 精确网格测试 · InternVL 256/256 个 token 对应预定 2×2 ViT patch。')
    return r
if __name__=='__main__':llava_empirical()

