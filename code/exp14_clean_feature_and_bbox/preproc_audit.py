import sys, os, json, hashlib, shutil, platform
from pathlib import Path
import numpy as np, torch, PIL, transformers
from PIL import Image, ImageOps
from transformers import CLIPImageProcessor
P=Path('<WORK_ROOT>')
D=P/'runs/exp14/e1'
G=P/'data/gqa_exp13'
C=P.parent/'cira_repo'
R=D.parent
def read(p): return json.loads(p.read_text())
def sha(x):return hashlib.sha256(x).hexdigest()
def dump(p,obj):p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str)+'\n')
torch.set_num_threads(1)
mode=sys.argv[1]
procdir=P.parent/'clip-vit-large-patch14-336.from_844' if mode=='cira' else P/'results_exp6/inputs/data/llava-vision'
proc=CLIPImageProcessor.from_pretrained(procdir,local_files_only=True)
config=dict(env=mode,python=platform.python_version(),pillow=PIL.__version__,torch=torch.__version__,transformers=transformers.__version__,processor=type(proc).__name__,path=str(procdir),dump=proc.to_dict(),raw=read(procdir/'preprocessor_config.json'))
if mode=='cira':
    sys.path.insert(0,str(C))
    from cira.encoder import denormalize_image
else:
    from infer import Resident
    from types import SimpleNamespace
    engine=SimpleNamespace(processor=proc,device='cpu')
dump(D/f'processor_{mode}.json',config)
pm={r['image_id']:r['tensors_sha256'] for r in read(P/'runs/exp11_cira_eval_20261203T121227Z/sample_manifest_resume.json')['samples']}
gm=read(G/'frozen_attacks/cira/cira_manifest.json')['entries']
rows=[]
def edge(x):
    return np.concatenate([x[0,:,0,:],x[0,:,-1,:],x[0,:,1:-1,0],x[0,:,1:-1,-1]],axis=-1)
for task,items in [('POPE',read(P/'data/exp7_pope/manifest.json')['adversarial']),('GQA',read(G/'cohort_gqa_exp13.json')['formal'])]:
    assert len(items)==300
    for idx,it in enumerate(items):
        if shutil.disk_usage(R).free<5e9: raise SystemExit('disk below 5GB')
        img=it['image']
        src=P/it['path']
        if task=='POPE':
            fp=C/'outputs/pope_cira'/Path(img).stem/'tensors.pt'
            sig=pm[img]
        else:
            fp=G/'frozen_attacks/cira'/gm[img]['tensors']
            sig=gm[img]['sha256']
        assert sha(fp.read_bytes())==sig
        ref=torch.load(fp,map_location='cpu',weights_only=True)['clean'].numpy()
        with Image.open(src) as im: im=im.convert('RGB')
        w,h=im.size
        if mode=='cira':
            v=denormalize_image(proc(images=im,return_tensors='pt')['pixel_values'].float(),proc).numpy()
            assert v.shape==ref.shape==(1,3,336,336)
            r=dict(task=task,img=img,raw=[w,h],shape=list(v.shape),cc_match=bool(v.tobytes()==ref.tobytes()),cc_diff=float(np.max(np.abs(v-ref))),edge_match=bool(edge(v).tobytes()==edge(ref).tobytes()),cc_edge=ref[0,:,0,0].tolist())
        else:
            v=Resident.pixels(engine,src).numpy()
            assert v.shape==ref.shape==(1,3,336,336)
            # Explicitly resize the short side first, then slice the centre; use square padding as a negative control.
            large=proc.preprocess([im],do_normalize=False,do_center_crop=False,return_tensors='pt').pixel_values.numpy()
            y,x=[(k-336)//2 for k in large.shape[2:]]
            cut=large[:,:,y:y+336,x:x+336]
            assert x>=0 and y>=0
            bg=tuple(int(255*a) for a in proc.image_mean)
            padded=Image.new('RGB',(max(w,h),)*2,bg)
            padded.paste(im,((max(w,h)-w)//2,(max(w,h)-h)//2))
            pad=proc.preprocess([padded],do_normalize=False,return_tensors='pt').pixel_values.numpy()
            def mae(a,b):return float(np.abs(a-b).mean(dtype=np.float64))
            r=dict(task=task,img=img,raw=[w,h],shape=list(v.shape),resized=list(large.shape[2:]),crop_exact=bool(np.array_equal(v,cut)),non_square=w!=h,clean_edge=v[0,:,0,0].tolist(),edge_mae=mae(edge(v),edge(ref)),pad_edge_mae=mae(edge(pad),edge(ref)),pad_clean_edge_mae=mae(edge(pad),edge(v)),mae=mae(v,ref),maxdiff=float(np.abs(v-ref).max()),pad_mae=mae(pad,ref),pad_clean_mae=mae(pad,v))
        rows.append(r)
    print(mode,task,len(rows),flush=True)
dump(D/f'preproc_{mode}.json',rows)

