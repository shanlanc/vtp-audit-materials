import ast,math,hashlib,difflib
from pathlib import Path
from typing import Any,Dict,List
import numpy as np
from common15 import *
from contextlib import closing
rd=read
sha=hash_file
source=E/'source/exp13a_eval_copy.py'
assert sha(source)=='a6b668a1bea0c18553fd815f14e51467f137163e17abbb312ef65cbe8e16adbf'
s=source.read_text()
snips='\n\n'.join(ast.get_source_segment(s,z) for z in ast.parse(s).body if isinstance(z,ast.FunctionDef) and z.name in {'_seed_uniband','_seed_spatial','uniband_nulls','spatial_nulls','check_d0_invariant'})
def deterministic_seed(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest(),'big')
def make(g=16,b=4,reps=5,original=False):
    assert g%b==0
    n=g*g
    blocks=np.array([(t//g//(g//b))*b+t%g//(g//b) for t in range(n)])
    ns=dict(globals(),N_VIS=n,PATCH_BLOCK=blocks,N_BLOCKS=b*b,REPS=reps,H=math.ceil(32*n/576))
    raw=snips if original else snips.replace('d > 32','d > H').replace('else 32','else H')
    exec(compile(raw,str(source),'exec'),ns)
    return ns
def validate_nulls():
    old=make(24,original=True)
    updated=make(24)
    x=make()
    dat=rd(P/'data/exp7_pope/manifest.json')['adversarial'][:5]
    archive=rd(P/'runs/exp13a_null_spatial_budget/smoke_exp13a.json')
    origin={q.get('image') for q in archive['records']}
    assert {i['image'] for i in dat}<=origin
    tested=0
    with closing(ro(B/'e1/eval_exp12.sqlite')) as db:
        for it in dat:
            for q in it['questions']:
                image=it['image'];qid=str(q['question_id'])
                ranks=dict(db.execute("select condition,rank from ranklog where dataset='pope' and item_key=?",(image+'|'+qid,)))
                clean=np.array(json.loads(ranks['cira_clean']))
                act=np.array(json.loads(ranks['cira']))
                for k in (144,96,64):
                    for f in ['uniband_nulls','spatial_nulls']:
                        args=(clean,act[:k],k,'cira',image,qid)
                        a=old[f](*args);v=updated[f](*args)
                        assert a[1]==v[1] and a[0].keys()==v[0].keys()
                        for ix,y in a[0].items():
                            z=v[0][ix]
                            assert y.dtype==z.dtype and y.tobytes()==z.tobytes()
                            tested+=1
    rng=np.random.default_rng(42)
    for d in [0,1,15,16,32,64]:
        order=rng.permutation(256)
        actual=np.r_[order[d:64],order[64:64+d]]
        assert x['check_d0_invariant'](order,64)
        for f in ['uniband_nulls','spatial_nulls']:
            vals=x[f](order,actual,64,'audit','i','q')[0]
            for value in vals.values():
                assert len(set(value)&set(order[:64]))==64-d
                if d==0:assert np.array_equal(value,order[:64])
                if f=='spatial_nulls':
                    for left,right in [(order[:64],None),(None,order[:64])]:
                        counts=lambda sel:np.bincount(x['PATCH_BLOCK'][np.setdiff1d(sel if left is None else left,sel if right is None else right)],minlength=16)
                        assert np.array_equal(counts(value),counts(actual))
    return dict(file_sha256=sha(source),matching_draws=tested,images=5,questions=30,budgets=[144,96,64],conditions=['cira'],new_geometry=[256,16,4,15],checked_d=[0,1,15,16,32,64],source_ranks='E1 cira_clean and cira, first five verified Exp13a smoke IDs')
if __name__=='__main__':
    r=validate_nulls(); print(r)
    save(R/'r2_x/null_regression.json',r)
    write(R/'r2_x/null.diff',''.join(difflib.unified_diff(snips.splitlines(True),snips.replace('d > 32','d > H').replace('else 32','else H').splitlines(True),fromfile='exp13a',tofile='N, G, block count and H=ceil(32*N/576) parameterized')))

