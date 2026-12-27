"""Run the remaining fixed LLaVA robustness cohorts."""
from e1_replay import *
from stats_d import rd,boot,mdtext,score_db,manifest,utc,sha
import exp9_gen_attacks as e9
from infer import prompt,short_layout
from types import SimpleNamespace
ROOT_D=R
cfgs={
    'benign': dict(names=('gauss_sigma4_cc','gauss_sigma8_cc'),ref=('gauss_sigma16_cc','gauss_sigma32_cc'),base='cira_clean'),
    'pgd100': dict(names=('pgd_vis_eps4_100_cc',),ref=('pgd_vis_eps4_cc',),base='cira_clean'),
    'hijack': dict(names=('adv_fastv_hijack',),ref=(),base='clean'),
}
def evaluate(name):
    d=R/name
    d.mkdir(exist_ok=True)
    tasks=items()
    cfg=cfgs[name]
    base=cfg['base']
    conds=cfg['names']
    if name=='hijack':
        del tasks['gqa']
        hist=rd(ROOT/'results_exp9/frozen_attacks/manifest.json')
        known=hist['entries']['pope_adv_adv_fastv_hijack']
        assert len(known)==100 and set(known)=={i['image'] for i in tasks['pope'][:100]}
    with ExitStack() as st, closing(checkpoint(d)) as db:
        setup(db)
        questions = [q['text'] for q in tasks['pope'][0]['questions']]
        if name == 'hijack':
            # Frozen weights still need ordinary tensors when autograd differentiates inputs.
            e = Resident.__new__(Resident)
            with torch.no_grad():
                Resident.__init__.__wrapped__(e, questions, st)
            assert all(not torch.is_inference(p) and not p.requires_grad
                       for layer in e.text.layers[:2] for p in layer.parameters())
        else:
            e = Resident(questions, st)
        v=None
        if name in ('pgd100','hijack'):
            v=VisionStudy('cuda:0')
            v.core.requires_grad_(False)
        for task,rows0 in tasks.items():
            if task=='gqa' and name=='pgd100':
                gv,gp,_,gm,gs=gb.load_fp32_vision(torch.device('cuda:0'))
            rows=Rows(db,name,task)
            bank=FrozenImages() if task=='pope' else GQAViews()
            for idx,item in enumerate(rows0,1):
                im=item['image']
                if rows.done(im):continue
                space()
                start=time.monotonic()
                clean=bank.read(im,base,e,item['path'])
                pixel_check(clean)
                if name=='benign':
                    variants={f'gauss_sigma{s}_cc':gaussian(clean,im+':exp14',s) for s in (4,8)}
                elif name=='hijack':
                    if im in known:
                        z=bank.read(im,'adv_fastv_hijack',e,item['path'])
                    else:
                        try:
                            torch.use_deterministic_algorithms(False)
                            z,_,_=e9.pgd_fastv_hijack(v,e,short_layout,prompt,clean,item['questions'],
                              lambda_h=hist['lambda_h_fastv'],eps=4/255,steps=20,seed=e9.det_seed('pope_adv_adv_fastv_hijack',im,0))
                        finally:
                            torch.use_deterministic_algorithms(True)
                    variants={conds[0]:z}
                else:
                    if task=='pope':
                        z,_=__import__('e1_sources').e7.pgd_vision_attack(v,clean,'pgd_vis_eps4',eps=4/255,steps=100,
                           seed=__import__('e1_sources').e7.det_seed('pope_adv_pgd_vis_eps4',im))
                    else:z,_=gb.pgd_vis_attack(gv,gp,gm,gs,clean,seed=gb.det_seed(im),steps=100)
                    variants={conds[0]:z}
                for n,z in variants.items():
                    pixel_check(z)
                    if name!='benign':assert float((clean-z).abs().max())<=4/255+1e-6,(n,im)
                with db:
                    run_one(e,db,rows,item,task,clean,variants,base)
                    torch.cuda.synchronize()
                    db.execute('insert into checks values(?,?,?)',(task,im,json.dumps(dict(seconds=time.monotonic()-start,hashes={n:ph(z) for n,z in variants.items()},idx=idx))))
                    rows.mark(im)
                ts=[json.loads(s[0]) for s in db.execute('select meta from checks where dataset=?',(task,))]
                lengths=[s['seconds'] for s in sorted(ts,key=lambda s:s['idx'])]
                pr=dict(task=task,done=idx,total=300,utc=utc(),est_h=sum(lengths)/len(lengths)/12,peak_gib=torch.cuda.max_memory_allocated()/2**30)
                save(d/'progress.json',pr)
                if idx in [5,20,100,200,300]:log(f"{name} {task} {idx}/300 · {utc()} · {pr['est_h']:.2f} GPU h")
                # The first 100 hijack images reuse the attack archive. A generation timing check
                # is done on the first 20 new cases rather than comparing against cached work.
                first=100 if name=='hijack' else 0
                if idx==first+20 and np.mean(lengths[first:idx])>2*np.mean(lengths[first:first+5]):
                    save(d/'timing_stop.json',pr)
                    raise SystemExit(4)
        db.execute('pragma wal_checkpoint(truncate)')
    with closing(sqlite3.connect(d/'eval_exp12.sqlite',uri=True)) as db:
        if cfg['ref']:
            db.execute('attach database ? as hist',(f"file:{R/'e1/eval_exp12.sqlite'}?mode=ro",))
            # Reuse the original E1 arms on precisely the same image-question cohort.
            cols='stage,dataset,condition,method,defense,item_key,payload'
            for ref in cfg['ref']:
                db.execute(f"INSERT OR IGNORE INTO main.units SELECT ?,dataset,condition,method,defense,item_key,payload FROM hist.units WHERE stage='e1' and condition=?", (name,ref))
            db.commit()
            db.execute('detach database hist')
        all_names=conds+cfg['ref']
        pairs=[('pgd_vis_eps4_100_cc','pgd_vis_eps4_cc')] if name=='pgd100' else []
        result={t:score_db(db,t,base,all_names,pairs,name,expect=1800 if t=='pope' else 1722) for t in tasks}
        assert db.execute('pragma quick_check').fetchone()[0]=='ok'
    doc=['## '+name+' · LLaVA · 探索性','']
    if name=='hijack':doc+=['前 100 图复用 Exp9 归档，后 200 图沿用原配置 λ=0.5 和原种子。基线为原 clean。','']
    for t,a in result.items():doc+=mdtext(t,a)
    save(d/f'metrics_{name}.json',result)
    text='\n'.join(doc)+'\n'
    save(d/f'REPORT_{name}.md',text)
    manifest(d,[d/f for f in [f'metrics_{name}.json',f'REPORT_{name}.md','eval_exp12.sqlite']]+
             [ROOT/'exp9_gen_attacks.py',ROOT/'results_exp9/frozen_attacks/manifest.json',R/'e1/eval_exp12.sqlite'])
    log(text)
if __name__=='__main__':
    evaluate(sys.argv[1])

