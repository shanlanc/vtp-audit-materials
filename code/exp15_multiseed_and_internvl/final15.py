from common15 import *
import subprocess,tarfile,difflib
from pathlib import Path
def mb(p):
    return sum(q.stat().st_size for q in p.rglob('*') if q.is_file() and not q.is_symlink())/1e9 if p.is_dir() else 0
def checked():
    subprocess.run(['sha256sum','--quiet','-c',str(R/'PREREG_exp15_v1.0.sha256')],check=True)
    before=(R/'frozen_before.sha256').read_text().splitlines()
    after=[]
    for line in before:
        _,name=line.split('  ',1)
        p=Path(name)
        after.append(f'{hash_file(p)}  {p}')
    write(R/'frozen_after.sha256','\n'.join(after)+'\n')
    diff=list(difflib.unified_diff(before,after,fromfile='frozen_before.sha256',tofile='frozen_after.sha256',lineterm=''))
    write(R/'frozen_after.diff','\n'.join(diff)+'\n' if diff else '')
    if diff:
        log('STOP · 收尾历史文件哈希出现差异')
        raise SystemExit(2)
    return len(before)
def case_f(d,distinct):
    found={name:a.get('pass_gate') for name,a in d.items()}
    if not all(n in found for n in ('F1','F2','F3','F4')):
        return '族 F 有不可估计项，按缺失呈现。完整家族判断无法执行。'
    if found['F1'] and found['F2']:
        a='F1/F2 数字达到原门槛。' + ('官方配置关闭随机初始化，两次实现逐位相同，因此只能声称确定性复算。' if distinct is False else '按实际像素重合度说明 seed42/43 是否提供独立实现。')
    else:a='F1 或 F2 未通过，将 RQ2(a) 限定在原扰动实现。'
    f3,f4=found['F3'],found['F4']
    if f3 and f4:b='F3/F4 均通过，可在共同配置下报告超过多种子噪声参考。'
    elif f3:b='仅 F3 通过，超过噪声参考的证据限于 POPE。'
    elif not f4:b='F3/F4 均未通过，删除一般性的超过噪声参考主张。'
    else:b='仅 F4 通过，附录 C 无单独对应行。如实报告 GQA 的结果及 POPE 的限制，避免两任务通用主张。'
    return a+' '+b+' 同时报告层级区间和只对图像重采样的宽度比。'
def main():
    guard()
    frozen=checked()
    state=read(R/'status.json')['tasks']
    plan=read(R/'queue.json')
    ffpath=R/'r1_summary/metrics_r1.json'
    xxpath=R/'r2_x/metrics_x2.json'
    ff=read(ffpath) if ffpath.exists() else {}
    xx=read(xxpath) if xxpath.exists() else {}
    f=ff.get('family_F',{}); x=xx.get('family_X2',{})
    names={'r0':['r0'],'r1_cira43':['r1_cira43'],'r1_noise':['r1_noise'],
           'r2_x':['r2_x'],'r3_benign':['r3_benign'],'r4_ext':[],'r5_textvqa':[]}
    result=['# Exp15 总报告','',f'生成时间 {utc()}。历史冻结文件 {frozen}/{frozen} 个一致，frozen_after.diff 为空。','',
      '## 任务与开销','',
      '|任务|状态|GPU 阶段小时|产物 GB|记录|','|---|---|---:|---:|---|']
    man=dict(utc=utc(),frozen=frozen,task_details={},frozen_diff_empty=True)
    for tag in names:
        st=state.get(tag,dict(status='MISSING',seconds=0,detail='缺状态'))
        sec=float(st['seconds'])
        if tag=='r1_cira43':
            for t in TASKS:
                p=R/tag/t/'generation.json'
                if p.exists():sec+=sum(v['seconds'] for v in read(p)['images'].values())
        if tag=='r2_x':sec+=float(state.get('r2_llava_grid',{}).get('seconds',0))
        if tag=='r0':sec=0
        n=sum(mb(R/x) for x in names[tag])
        result.append(f"|{tag}|{st['status']}|{sec/3600:.2f}|{n:.3f}|{st['detail']}|")
        man['task_details'][tag]=dict(**st,gpu_phase_hours=sec/3600,disk_GB=n)
    result+=['','GPU 阶段小时为 GPU 进程内墙钟估算，包含对应的数据准备和写入。','',
             '## 确认性检验','',
             '|检验|题/图 · U · B|原始 p|Holm p|联合门槛通过|','|---|---|---:|---:|---|']
    for cohort,records in [(('F1','F2','F3','F4'),f),(('X″1','X″2'),x)]:
        for k in cohort:
            z=records.get(k)
            if z:
                result.append(f"|{k}|{z['n_items']}/{z['n_images']} · {z['U']} · {z['valid']}|{z['p']:.6f}|{z['holm']:.6f}|{z['pass_gate']}|")
            else:result.append(f"|{k}|未估计|—|—|—|")
    result+=['','## 对照附录 C.6','',case_f(f,ff.get('distinct_cira_pixel_replay')),'']
    if x.get('X″1',{}).get('pass_gate'):result+=['X″1 达到门槛，条件分组对比可在不同架构观察到。']
    if x.get('X″2',{}).get('pass_gate'):result+=['X″2 达到门槛，InternVL 上 FastV-sel 可产生相对于空间随机对照的超额。']
    if not all(x.get(n,{}).get('pass_gate') for n in ('X″1','X″2')):
        result+=['未通过或未估计的 X″ 结果进入论文适用范围。模型复现和门槛细节见 R2 记录。']
    result+=['','## 自动判定、偏离和缺项','',
        '- CIRA seed43 沿用官方 CIRA 的归档配置。random_init=false，所以实际像素是否变化取决于复算证据，不能把仅更换 seed 当成新的随机起点。',
        '- 保持同一扰动族的 null 抽样配对，以减少无关的随机对照 Monte Carlo 波动。',
        '- 高斯新种子从原种子规则扩展。PGD 新实现只改逐图随机初始种子，数学目标、预算和两套历史生成函数沿用。',
        '- R0 原 GQA PGD 与 Exp14 新张量缺完整成对像素，逐图 L∞、L2 和视觉余弦比较未估计。缺失 B.8/B.9/B.10 签名版，因此旧 CAA/FATA、TextVQA 补抽和未定义的 E0a–E0e/E8 暂缺。',
        '- 失败和跳过原因保留在队列状态和各阶段日志。','']
    files=(R/'r0/REPORT_r0.md',R/'r1_summary/REPORT_r1.md',R/'r2_x/REPORT_r2_x.md',R/'r3_benign/REPORT_r3_benign.md')
    for p in files:
        if p.exists():
            result+=[p.read_text(encoding='utf-8').rstrip(),'']
    render(R/'FINAL_REPORT.md','\n'.join(result))
    def selected(p):
        return p.is_file() and not p.is_symlink() and p.suffix in {'.md','.json','.sha256','.diff','.log'} and 'modules' not in p.relative_to(R).parts
    # The bundle checksum is generated after packaging and cannot be a member.
    excluded={R/'delivery_manifest.json', R/'exp15_results_bundle.sha256'}
    include=sorted(p for p in R.rglob('*') if p not in excluded and selected(p))
    man['files_sha256']={str(p.relative_to(R)):hash_file(p) for p in include}
    man['reports']=[str(p.relative_to(R)) for p in files if p.exists()]
    save(R/'delivery_manifest.json',man)
    bundle=R/'exp15_results_bundle.tar.gz'
    temp=R/'exp15_results_bundle.part'
    with tarfile.open(temp,mode='w:gz',compresslevel=6) as t:
        for p in include+[R/'delivery_manifest.json']:
            t.add(p,arcname=str(p.relative_to(R)),recursive=False)
    temp.replace(bundle)
    write(R/'exp15_results_bundle.sha256',f'{hash_file(bundle)}  {bundle.name}\n')
    log('已核对历史清单、Markdown 和交付归档。Exp15 收尾完成。')
if __name__=='__main__':main()

