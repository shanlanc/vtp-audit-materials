from e1_sources import *
import platform,transformers,PIL,subprocess
from importlib.metadata import version
frozen=json.loads((ROOT/'results_exp7/run_env.json').read_text())
env={k:version(k) for k in frozen['dependencies']}
env.update(python=platform.python_version(),torch=torch.__version__,gpu=torch.cuda.get_device_name(),driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip())
print(env)
v=VisionStudy("cuda:0")
a=clean_adapter(v)
bank=FrozenImages()
v.core.requires_grad_(False)
prev=json.loads((D/'smoke_generation.json').read_text())['rows']
manifest=bank.banks['exp7']['pope_adv_pgd_vis_eps4']
out=dict(env=env,original=frozen,script_sha256=hashlib.sha256(Path(e7.__file__).read_bytes()).hexdigest(),tf32=torch.backends.cuda.matmul.allow_tf32,precision=torch.get_float32_matmul_precision(),weight_dtype=str(next(v.core.vision_tower.parameters()).dtype),records=[])
for i,item in enumerate(cohorts()[1][:5]):
    space()
    im=item['image']
    s=e7.det_seed('pope_adv_pgd_vis_eps4',im)
    assert s==int.from_bytes(hashlib.sha256(('exp7|pope_adv_pgd_vis_eps4|'+im).encode()).digest()[:4],'little')
    x=v.pixels({'path':ROOT/item['path']}).detach().float().clamp(0,1)
    cc=bank.read(im,'cira_clean',a,item['path'])
    ref=bank.read(im,'pgd_vis_eps4',a,item['path'])
    r=dict(image=im,seed=s,init_sha=ph(torch.rand(x.shape,device=x.device,generator=torch.Generator(device=x.device).manual_seed(s))),ref=ph(ref),ref_loss=manifest[im]['meta']['final_loss'],runs=[])
    for warn in (False,False,True,True):
        torch.use_deterministic_algorithms(True,warn_only=warn)
        t,meta=e7.pgd_vision_attack(v,x,'pgd_vis_eps4',eps=e7.EPS4,steps=10,seed=s)
        r['runs'].append(dict(warn_only=warn,sha=ph(t),max=float((t-ref).abs().max()),mean=float((t-ref).abs().mean()),loss=meta['final_loss']))
    torch.use_deterministic_algorithms(True)
    p=perturbed(v,im,cc,'pope')
    r['same_as_first_smoke']=all(ph(t)==prev[i]['hashes'][n] for n,t in p.items())
    r['new_linf']=float((p['pgd_vis_eps4_cc']-cc).abs().max())
    r['strict_repeats']=r['runs'][0]['sha']==r['runs'][1]['sha']
    r['warn_repeats']=r['runs'][2]['sha']==r['runs'][3]['sha']
    out['records'].append(r)
    print(im,s,r['strict_repeats'],r['warn_repeats'],r['same_as_first_smoke'],[round(z['mean'],8) for z in r['runs']])
    (D/'pgd_replay_modes.json').write_text(json.dumps(out,indent=2))

