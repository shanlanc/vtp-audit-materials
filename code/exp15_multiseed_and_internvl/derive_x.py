from pathlib import Path
import ast,difflib,sys
base=Path('<WORK_ROOT>/exp15')
source=base/'source'
def read(n):return (source/n).read_text(encoding='utf-8')
def upd(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
diffs=[]
def put(n,old,new):
    ast.parse(new,str(base/n))
    (base/n).write_text(new,encoding='utf-8')
    diffs.extend(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='Exp14/'+n,tofile='Exp15/'+n))
s=read('nullx_exp14.py')
o=s
s=upd(s,'from stats_d import *','from common15 import *\nfrom contextlib import closing\nrd=read\nsha=hash_file')
s=upd(s,"source=P/'exp13a_eval_copy.py'","source=E/'source/exp13a_eval_copy.py'")
s=s.replace("P.parent/'data/","P/'data/").replace("P.parent/'runs/","P/'runs/").replace("ro(R/'e1/eval_exp12.sqlite')","ro(B/'e1/eval_exp12.sqlite')")
s=s.replace("R/'xmodel/","R/'r2_x/")
s=upd(s,"    save(R/'r2_x/null.diff',''.join(","    write(R/'r2_x/null.diff',''.join(")
put('nullx15.py',o,s)
s=read('xcore.py')
o=s
s=upd(s,'from stats_d import *','from common15 import *\nfrom grid15 import exact\nimport numpy as np\nrd=read\nsha=hash_file')
s=upd(s,'from nullx import','from nullx15 import')
s=upd(s,"X=R/'xmodel'\nM=X/'InternVL3_5-8B'","X=R/'r2_x'\nM=B/'xmodel/InternVL3_5-8B'")
s=upd(s,"TAGS=('gauss_sigma16','gauss_sigma32','pgd_vis_eps4','fastv_sel')","NOISE=('gauss_sigma32','gauss_sigma32_s1','gauss_sigma32_s2')\nTAGS=NOISE+('pgd_vis_eps4','fastv_sel')")
a=s.index('        hits=[]');b=s.index('def make_views(',a)
s=s[:a]+"""        result=exact(e)
        obj.update(grid_exact=result['matches'],grid_total=result['tokens'],regression=rd(X/'null_regression.json'))
        save(X/'test2b.json',obj)
    log('X″ Gate 2B · '+json.dumps(obj,ensure_ascii=False))
"""+s[b:]
a=s.index('    for sig in (16,32):');b=s.index('    with torch.no_grad():',a)
s=s[:a]+"""    for i,cond in enumerate(NOISE):
        seedtext=f'gauss:32:{name}:exp14' if i==0 else f'gauss:32:{name}:exp15:s{i}'
        seed=deterministic_seed(seedtext)
        noise=np.random.Generator(np.random.PCG64(seed)).normal(0,32/255,tuple(x.shape)).astype(np.float32)
        yield cond,(x+torch.from_numpy(noise).cuda()).clamp(0,1)
"""+s[b:]
s=upd(s,"draws,info1=selections[f](c[1][j],a[1][j,:64],64,name,im,str(q['question_id']))","draws,info1=selections[f](c[1][j],a[1][j,:64],64,'gauss_sigma32' if name in NOISE else name,im,str(q['question_id']))")
put('xcore15.py',o,s)
s=read('xrun.py')
o=s
s=upd(s,'from xcore import *','from xcore15 import *')
s=s.replace('TAGS[2:]','TAGS[-2:]')
s=upd(s,"    assert (R/'e1/REPORT_e1.md').is_file()\n    assert sha(P/'PREREG_exp14_addendum_A2.md')==(R/'PREREG_exp14_addendum_A2.sha256').read_text().split()[0]",
"""    guard()
    assert sha(E/'PREREG_exp15_v1.0.md')==(R/'PREREG_exp15_v1.0.sha256').read_text().split()[0]""")
s=upd(s,"    task=rd(P.parent/'data/exp7_pope/manifest.json')['adversarial']","    task=cohort()['pope']")
s=upd(s,"300*(2+35*4)" if '300*(2+35*4)' in s else "1800*(2+35*4)","1800*(2+35*len(TAGS))")
s=upd(s,"==1500","==300*(1+len(TAGS))")
s=upd(s,"rows=Rows(db,'a2','pope')","rows=Rows(db,'x2','pope')")
s=upd(s,"    e=Model()","    for filename, digest0 in rd(X/'model.json')['sha256'].items():\n        guard()\n        gate(sha(M/filename)==digest0,'pinned model hash mismatch: '+filename)\n    e=Model()")
s=s.replace('X′','X″')
put('xrun15.py',o,s)
(base/'x_from_exp14.diff').write_text(''.join(diffs),encoding='utf-8')

