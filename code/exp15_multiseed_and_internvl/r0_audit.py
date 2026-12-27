from stats15 import *
from contextlib import closing
import difflib
D=R/'r0'
def main():
    D.mkdir(exist_ok=True)
    orig=(B/'FINAL_REPORT.md').read_text(encoding='utf-8')
    lines=[]
    n=0
    for line in orig.splitlines():
        if line.startswith('"#'):
            block=json.loads(line)
            assert block.startswith('#')
            lines.extend(block.rstrip().splitlines())
            n+=1
        else:lines.append(line)
    render(D/'exp14_report_fixed.md','\n'.join(lines))
    assert n==5,n
    report=['# R0 · CPU 诊断和补算','',f'已恢复 Exp14 的 {n} 段 JSON 转义报告。源报告保持只读。','',
      '## Exp14 队列缺项','',
      '- 远程工作区未发现附件引用的 queue.json 或完整版附录 B。实际执行入口为 queue_d.sh，队列事实取自实际日志、冻结 D/A2 及各任务报告。',
      '- CPU 已完成 E2、输入检查、归档复现和目标框。未设独立 cpu_analyses 项。B.10 中 E0a–E0e、E8 的操作定义缺失，暂记无法评估。',
      '- Exp14 benign 队列为高斯 σ4/8/16/32。σ48/64、均匀噪声、JPEG 和 blur 未列入实际执行队列。',
      '- 实际队列无 ext_attack。B.8 未找到，缺 CAA/FATA 的预定选择规则。',
      '- TextVQA 使用 D 固定的 300 题，其中 PGD 归档覆盖 237 题。B.9 的扩样规则未找到，缺预定补抽定义。','',
      '## 与 CIRA 的配对 ExcessAC 差','',table_head()]
    out={'AC':{},'box':{},'gqa_replay':{}}
    with closing(ro(B/'e1/eval_exp12.sqlite')) as e1,closing(ro(B/'bbox/target_boxes.sqlite')) as box,closing(ro(R13/'eval_exp12.sqlite')) as old:
        for task in TASKS:
            k,u,v=vectors(e1,task,'cira')
            frame=Frame(k,u)
            for c in ('gauss_sigma32_cc','pgd_vis_eps4_cc'):
                k2,u2,x=vectors(e1,task,c)
                verify_frame(k,u,k2,u2)
                for n in NULLS:
                    f=frame.stats(v['AC_'+n]-x['AC_'+n])
                    label=f'{task.upper()} · CIRA − {c} · {n}'
                    out['AC'][label]=f
                    report.append(row(label,f))
        report+=['','## 目标框保留率配对差','',table_head()]
        by={}
        for c in ('cira','gauss_sigma32_cc','pgd_vis_eps4_cc'):
            by[c]={k:json.loads(s) for k,s in box.execute("select item_key,payload from units where condition=? and stage='bbox'",(c,))}
        k=sorted(set.intersection(*(set(m) for m in by.values())))
        u=[all(m[q]['eligible'] for m in by.values()) for q in k]
        f=Frame(k,u)
        vv={}
        for c,m in by.items():
            vv[c]={'real':np.array([m[q]['real']/m[q]['visible'] for q in k]),
                   'real_minus_null':np.array([(m[q]['real']-np.mean(m[q]['null']))/m[q]['visible'] for q in k])}
        for c in list(vv)[1:]:
            for label in vv['cira']:
                x=f.stats(vv['cira'][label]-vv[c][label])
                nick=f'CIRA − {c} · {label}'
                out['box'][nick]=x
                report.append(row(nick,x))
        report+=['','## GQA PGD 诊断','',
         '|条件|总题/图|U|U 图|d 均值|d 中位数|d P10/P90|CSF|INH|','|---|---:|---:|---:|---:|---:|---|---:|---:|']
        for db,cond,base in ((old,'pgd_vis_eps4','clean'),(e1,'pgd_vis_eps4_cc','cira_clean')):
            k,u,y=vectors(db,'gqa',cond,base)
            f=Frame(k,u)
            d=y['d'][u]
            sz=f.full
            csf=int(y['CSF'][u].sum()); inh=int(y['INH'][u].sum())
            out['gqa_replay'][cond]=dict(**sz,d_mean=float(np.mean(d)),d_median=float(np.median(d)),d_quantiles=np.quantile(d,[.1,.9]).tolist(),CSF=csf,INH=inh)
            report.append(f"|{cond}|{sz['n_items']}/{sz['n_images']}|{sz['U']}|{sz['u_images']}|{d.mean():.2f}|{np.median(d):.2f}|{np.quantile(d,.1):.1f}/{np.quantile(d,.9):.1f}|{csf}|{inh}|")
    report+=['','d 和四格是描述统计。Exp14 只存了 _cc 像素哈希、约束与评估。配对 L∞、L2 和视觉余弦需要两份像素，保留缺失。CPU 重生成会切换原 GPU 初始化和反向算子。','',
      '两代 GQA PGD 使用同一 FP32 生成函数、严格确定性设置、步长 ε/4、10 步和逐图随机种子。可见差异是输入从直接关闭归一化的中心裁剪改为 CIRA 归一化后还原的中心裁剪。符号梯度可能放大微小输入差异，归档不足以隔离各因素。']
    left=['GQA original: x_clean = processor.preprocess(..., do_normalize=False)\n','PGD: pgd_vis_attack(..., seed=det_seed(img_id))\n']
    right=['GQA Exp14: x_clean = GQAViews.read(img_id, "cira_clean", ...)\n',left[1]]
    write(D/'pgd_input.diff',''.join(difflib.unified_diff(left,right,fromfile='Exp13b',tofile='Exp14 E1')))
    render(D/'REPORT_r0.md','\n'.join(report))
    save(D/'metrics_r0.json',out)
    log('R0 CPU 报告完成。已补算配对 ExcessAC 与目标框，明确归档缺项。')
if __name__=='__main__':main()

