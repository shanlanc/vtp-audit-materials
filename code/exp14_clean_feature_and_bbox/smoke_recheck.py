from e1_sources import *
from contextlib import ExitStack,closing
import sqlite3
from replay import build_base
from infer import score_array
from assets import sql_ro
from exp13a_eval_copy import EXP12_DB
bank=FrozenImages()
data=cohorts()[1]
src=Path(e7.__file__)
m=bank.banks['exp7']['pope_adv_pgd_vis_eps4']
cut=src.stat().st_mtime_ns
legacy={name for name,r in m.items() if (ROOT/r['file']).stat().st_mtime_ns<cut}
assert len(legacy)==json.loads((e7.OUT_ROOT/'SMOKE_DONE.json').read_text())['tasks']['pope_adv_pgd_vis_eps4']==3
assert legacy=={r['image'] for r in data[:3]}
assert 'pope_adv_pgd_vis_eps4: total=300, cached=3' in (ROOT/'results_exp7/gen_attacks.log').read_text()
first=json.loads((D/'smoke_generation.json').read_text())['rows']
records=[]
out=dict(utc=now(),source_sha=hashlib.sha256(src.read_bytes()).hexdigest(),archive_split_rule='mtime before Exp7 script update; crosschecked 3 cached and 297 later files, prior to replay',legacy=sorted(legacy),new_mode='strict deterministic',rows=records,status='RUNNING')
def save_check():
    (D/'smoke_recheck.json').write_text(json.dumps(out,indent=2)+'\n')
def repeat():
    v=VisionStudy("cuda:0")
    a=clean_adapter(v)
    v.core.requires_grad_(False)
    for idx,item in enumerate(data[:5]):
        space()
        im=item['image']
        def read(n): return bank.read(im,n,a,item['path'])
        torch.use_deterministic_algorithms(True)
        x=v.pixels({'path':ROOT/item['path']}).float().clamp(0,1)
        cc=read('cira_clean')
        new=perturbed(v,im,cc,'pope')
        r=dict(image=im,cc_linf=float((new['pgd_vis_eps4_cc']-cc).abs().max()),
               cc_repeat=all(ph(t)==first[idx]['hashes'][k] for k,t in new.items()),
               pixels_ok=all(bool(t.isfinite().all() and t.min()>=0 and t.max()<=1) for t in new.values()))
        for s in (16,32):
            z=gaussian(x,im,s)
            r['gauss'+str(s)]=ph(z)==ph(read('gauss_sigma'+str(s)))
        ref=read('pgd_vis_eps4')
        for key,warn in [('strict',False),('archive',im not in legacy)]:
            torch.use_deterministic_algorithms(True,warn_only=warn)
            try:
                y,meta=e7.pgd_vision_attack(v,x,'pgd_vis_eps4',eps=e7.EPS4,steps=10,seed=e7.det_seed('pope_adv_pgd_vis_eps4',im))
            finally:
                torch.use_deterministic_algorithms(True)
            r[key]=dict(warn_only=warn,bitwise=ph(y)==ph(ref),max=float((y-ref).abs().max()),mean=float((y-ref).abs().mean()),loss_match=meta['final_loss']==m[im]['meta']['final_loss'])
        records.append(r)
        print(r)
        save_check()
repeat()
torch.cuda.empty_cache()
def verify_logits():
    with torch.inference_mode(), ExitStack() as st, closing(sql_ro(EXP12_DB)) as cn:
        eng=Resident([q['text'] for q in data[0]['questions']],st)
        for item,r in zip(data[:5],records):
            im=item['image']
            qs=[q['text'] for q in item['questions']]
            lay=eng.layout(qs)
            checks=[]
            for cond in ('gauss_sigma16','gauss_sigma32'):
                px=bank.read(im,cond,eng,item['path'])
                z=eng.visual(px)[0][1]
                for q,s in zip(item['questions'],score_array(eng.full(lay,z)),strict=True):
                    old=cn.execute("SELECT payload FROM units WHERE stage='stage1' AND dataset='pope' AND method='full' AND condition=? AND defense='orig' AND item_key=?",(cond,im+'|'+str(q['question_id']))).fetchone()[0]
                    checks.append(float(abs(s-json.loads(old)['score'])))
            r['gauss_score_diff_max']=max(checks)
            r['gauss_score_matches']=sum(t==0 for t in checks)
            r['gauss_scores_count']=len(checks)
            save_check()
verify_logits()
passed=all(r['archive']['bitwise'] and r['archive']['loss_match'] and r['cc_linf']<=4/255+1e-6 and r['cc_repeat'] and r['pixels_ok'] and r['gauss16'] and r['gauss32'] for r in records)
out.update(status='PASS_ARCHIVE' if passed else 'STOP',strict_matches=sum(r['strict']['bitwise'] for r in records),archive_matches=sum(r['archive']['bitwise'] for r in records))
save_check()
log('\n## Gate 1B · 五图复核 · '+now()+' · '+out['status']+'\n\n|图|严格 max|严格 mean|归档 max|归档 mean|新 PGD L∞|高斯分数精确复现|\n|---|---:|---:|---:|---:|---:|---:|')
for r in records:log('|{}|{:.8g}|{:.8g}|{}|{}|{:.10g}|{}/{}|'.format(r['image'],r['strict']['max'],r['strict']['mean'],r['archive']['max'],r['archive']['mean'],r['cc_linf'],r['gauss_score_matches'],r['gauss_scores_count']))
log('仅归档回放按历史批次复原 warn_only 设置。全严格复现 %d/5，历史批次复现 %d/5。新样本一律严格模式。'% (out['strict_matches'],out['archive_matches']))
if not passed:raise SystemExit(3)

