"""Paired and seed-resampling statistics for the frozen Exp15 cohorts."""
from common15 import *
import numpy as np
def arm(db,task,cond,method,role):
    sql='select item_key,payload from units where dataset=? and condition=? and method=? and defense=? and stage NOT LIKE "gate%" order by item_key'
    return {key:json.loads(s) for key,s in db.execute(sql,(task,cond,method,role))}
def arr(a,keys,field='correct'):
    assert a.keys()==set(keys),f'record mismatch {len(a)} != {len(keys)}'
    return np.asarray([a[k][field] for k in keys],dtype=np.float64)
class Frame:
    def __init__(self,keys,u):
        self.keys=list(keys)
        self.u=np.asarray(u,bool)
        labs=[k.split('|',1)[0] for k in keys]
        self.imgs,self.inv=np.unique(labs,return_inverse=True)
        n=len(self.imgs)
        self.b=np.random.default_rng(42).integers(n,size=(BOOT,n))
        self.count=np.bincount(self.inv[self.u],minlength=n)
        self.den=self.count[self.b].sum(1)
        self.good=self.den>0
        self.full=dict(n_items=len(keys),n_images=n,U=int(self.u.sum()),u_images=int(np.count_nonzero(self.count)),valid=int(np.count_nonzero(self.good)))
        assert self.full['U']>0
    def means(self,vs):
        v=np.atleast_2d(vs)[:,self.u]
        mass=np.stack([np.bincount(self.inv[self.u],weights=row,minlength=len(self.imgs)) for row in v])
        a=mass[:,self.b].sum(axis=2)
        vbs=np.divide(a,self.den[None,:],out=np.full_like(a,np.nan,dtype=float),where=self.good[None,:])
        return mass.sum(axis=1)/self.u.sum(),vbs
    def pack(self,x,rep):
        use=rep[np.isfinite(rep)]
        assert len(use)
        n=len(use)
        a,b=np.percentile(use,[2.5,97.5])
        k=int(np.count_nonzero(use<=1e-12))
        return dict(**{**self.full,'valid':n},est=float(x*100),lo=float(a*100),hi=float(b*100),b=k,b_over_B=k/BOOT,p=(k+1)/(BOOT+1))
    def stats(self,x):
        a,b=self.means(x)
        return self.pack(a[0],b[0])
    def compare(self,left,right,*,resample_seeds):
        l,lb=self.means(left)
        r,rb=self.means(right)
        if resample_seeds:
            rng=np.random.default_rng(42)
            dl=rng.integers(len(l),size=(len(l),BOOT))
            dr=rng.integers(len(r),size=(len(r),BOOT))
            c=np.arange(BOOT)
            res=lb[dl,c].mean(0)-rb[dr,c].mean(0)
        else:res=lb.mean(0)-rb.mean(0)
        return self.pack(l.mean()-r.mean(),res)
def vectors(db,task,cond,base='cira_clean',aa_only=False):
    aa=arm(db,task,cond,'fastv','AA')
    keys=sorted(aa)
    assert keys,(task,cond)
    full=arr(arm(db,task,cond,'full','orig'),keys)
    pg=arr(aa,keys)
    fc=arr(arm(db,task,base,'full','orig'),keys)
    cc=arr(arm(db,task,base,'fastv','orig') if aa_only else arm(db,task,cond,'fastv','CC'),keys)
    u=(fc*cc)==1
    out={'CSF':full*(1-pg),'INH':(1-full)*(1-pg),'CSR':(1-full)*pg,'ROB':full*pg,'ASR_U':1-full,
        'd':arr(aa,keys,'d_swapped')}
    for n in NULLS:
        a=np.mean([arr(arm(db,task,cond,'fastv',f'Null-{n}:{r}:AA'),keys) for r in range(5)],axis=0)
        out[n]=full*(a-pg)
        if not aa_only:
            f=np.mean([arr(arm(db,task,cond,'fastv',f'Null-{n}:{r}:AC'),keys) for r in range(5)],axis=0)
            ac=arr(arm(db,task,cond,'fastv','AC'),keys)
            out['AC_'+n]=f-ac
            out['Interaction_'+n]=out[n]-out['AC_'+n]
    return keys,u,out
def verify_frame(keys,u,k2,u2):
    assert list(keys)==list(k2),'fixed item set mismatch'
    assert np.array_equal(u,u2),'clean eligibility mismatch'
def show(x):
    return f"{x['est']:+.2f} [{x['lo']:.2f}, {x['hi']:.2f}]"
def ntext(x):
    return f"{x['n_items']}/{x['n_images']} · {x['U']} · {x['valid']}"
def holm(records,family_size=None):
    family_size=len(records) if family_size is None else family_size
    top=0
    for rank,(name,a) in enumerate(sorted(records.items(),key=lambda z:z[1]['p'])):
        top=min(1,max(top,(family_size-rank)*a['p']))
        a.update(holm=top,pass_gate=bool(top<0.05 and a['lo']>0))
    return records
def table_head():
    return '|比较|题/图 · U · B|估计及 95% CI (pp)|b / B|原始 p|\n|---|---|---|---|---|'
def row(label,x):
    return f"|{label}|{ntext(x)}|{show(x)}|{x['b']}/{BOOT}|{x['p']:.6f}|"

