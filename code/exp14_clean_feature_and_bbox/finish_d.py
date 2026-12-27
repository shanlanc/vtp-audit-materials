from stats_d import *
import subprocess
D=R
BASE=P.parent
STAGES=[
 ('E1',D/'e1/REPORT_e1.md'),('E2',D/'e2/REPORT_e2.md'),
 ('X′',D/'xmodel/REPORT_xprime.md'),('目标框',D/'bbox/REPORT_bbox.md'),
 ('空间和排名对照',D/'spatial/REPORT_spatial.md'),('良性扰动曲线',D/'benign/REPORT_benign.md'),
 ('100 步 PGD',D/'pgd100/REPORT_pgd100.md'),('POPE hijack 扩充',D/'hijack/REPORT_hijack.md'),
 ('TextVQA',D/'textvqa/REPORT_textvqa.md')]
DIRS=['exp12_20261203T170814Z','exp12_4_null_spatial_300','exp13a_null_spatial_budget','exp13b_gqa']
def checks():
    paths=sorted(p for d in DIRS for p in (BASE/'runs'/d).rglob('*') if p.is_file() and not p.is_symlink() and p.suffix in ('.sqlite','.json','.pt'))
    fresh=''.join(f'{sha(p)}  {p}\n' for p in paths)
    save(D/'frozen_after.sha256',fresh)
    result=subprocess.run(['diff','-u',str(D/'frozen_before.sha256'),str(D/'frozen_after.sha256')],capture_output=True,text=True)
    save(D/'frozen_after.diff',result.stdout)
    if result.returncode!=0:
        log('结束时发现历史冻结文件校验差异，暂停。详见 frozen_after.diff。')
        raise SystemExit(2)
    for n in ('PREREG_exp14_v1.0.sha256','ADDENDUM_D_v1.0.sha256','PREREG_exp14_addendum_A2.sha256'):
        subprocess.run(['sha256sum','-c',str(D/n)],check=True)
    return len(paths)
def main():
    n=checks()
    x=rd(D/'xmodel/status.json')
    missing=[a for a,p in STAGES if not p.is_file() and a!='X′']
    if missing:raise ValueError('Incomplete reports: '+str(missing))
    assert x['status'] in ('DONE','SKIPPED_DISK','FAILED')
    if x['status']=='DONE':assert (D/'xmodel/REPORT_xprime.md').exists()
    text=['# Exp14 总报告','',f'运行结束于 {utc()}。{n} 个历史冻结文件 SHA-256 与启动前一致，frozen_after.diff 为空。','',
    '## 预注册与实验范围','',
    '族 X **未执行**。CIRA 官方仓库（commit 629b9d5）没有提供 InternVL 或 Qwen-VL 的实现，按预注册 §5 止损。替代方案见附录 A2，全部为探索性。详见 [Gate 2A 记录](xmodel/GATE2A_STOP.md)。',
    'E1-H 和 E2-H 的 Holm 族保持 4 项。两条干净路径均为中心裁剪，平均像素差约 1.3e-5，E1 是与 G1 共用数据和模型的一次复跑，使用统一干净张量和 A2 之前规定的新高斯种子。详见 [输入核查](e1/PREPROC_CHECK.md)。',
    '历史 PGD 归档按批次恢复算子设置后 5/5 逐位复现，新 PGD 严格确定性生成。均保留原样本、阈值与停止规则。详见 [PGD 诊断](e1/PGD_DIAGNOSIS.md)。',
    'A2 中 FastV-sel 依赖第 2 层注意力，按 OneVision 计算图回传至视觉路和前两层。第 3 层输出位于目标下游，不贡献梯度。',
    '', '## 结果索引','', '|任务|状态|报告|','|---|---|---|']
    for t,p in STAGES:
        text.append(f"|{t}|"+('完成|['+p.name+']('+str(p.relative_to(D))+')|' if p.exists() else f"{x['status']}|[状态](xmodel/status.json)|"))
    fam=rd(D/'e1/metrics_e1.json')['family_E']
    text+=['','## 族 E','', '|检验|原始 p|Holm p|95% CI 均为正|判定|','|---|---:|---:|---|---|']
    for k,a in fam.items():
        text.append(f"|{k}|{a['p']:.6f}|{a['holm']:.6f}|{a['ci_positive']}|{a['passed']}|")
    text+=['',f"X′ 状态 {x['status']}。"+str(x.get('detail',''))]
    for stage,p in STAGES:
        if p.exists():text+=['',p.read_text().strip()]
    save(D/'FINAL_REPORT.md','\n'.join(text)+'\n')
    log(f'全队列结束 · {utc()} · {n} 个历史文件校验完全一致 · FINAL_REPORT.md')
if __name__=='__main__':main()

