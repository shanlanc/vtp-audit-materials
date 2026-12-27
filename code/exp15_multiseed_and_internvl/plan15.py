from common15 import *
from contextlib import closing
import statistics as st
def checks(path,table='checks',field='meta'):
    with closing(ro(path)) as db:
        return [json.loads(m) for (m,) in db.execute(f'select {field} from {table}')]
def main():
    e1=checks(B/'e1/eval_exp12.sqlite')
    benign=checks(B/'benign/eval_exp12.sqlite')
    p100=checks(B/'pgd100/eval_exp12.sqlite')
    xmodel=read(B/'xmodel/test2b.json')
    times={'Exp14_E1':sum(r['seconds'] for r in e1)/3600,'Exp14_benign':sum(r['seconds'] for r in benign)/3600,
          'Exp14_PGD100':sum(r['seconds'] for r in p100)/3600,
          'Exp13_CIRA_per_image_s':read(R13/'progress_cira_gen.json')['sec_per_img'],
          'Exp14_InternVL_GPU_peak_gib':xmodel['peak_gib']}
    values=[
      ('r0','cpu',0,'已开始，只读历史诊断'),
      ('r1_cira43','gpu',times['Exp13_CIRA_per_image_s']*600/3600+times['Exp14_E1']/4,'Exp13 CIRA 图像生成 + Exp14 E1 单条件评估外推'),
      ('r1_noise','gpu',times['Exp14_E1']*1.5,'Exp14 E1 推理 4 条件扩到 6 个扰动实现'),
      ('r2_x','gpu',None,'Exp14 InternVL 止于单元测试，缺全量实测。若过门槛，以 5 图 pilot 时长估算'),
      ('r3_benign','gpu',times['Exp14_benign']*1.65,'用 Exp14 高斯两条件评估按六条件及 AA-only 调整'),
      ('r4_ext','gpu',None,'依赖未找到的 Exp14 附录 B.8'),
      ('r5_textvqa','gpu',None,'依赖未找到的 Exp14 附录 B.9'),
    ]
    obj=[dict(id=n,device=v,est_gpu_h=h,basis=b,priority=i) for i,(n,v,h,b) in enumerate(values)]
    save(R/'queue.json',dict(max_gpu_hours='inf',tasks=obj,historical_timings=times))
    txt=['## 队列与耗时校准','','|任务|设备|估计 GPU 小时|依据|','|---|---|---:|---|']
    for n,v,h,b in values:txt.append(f"|{n}|{v}|{h:.2f}|{b}|" if h is not None else f"|{n}|{v}|待定|{b}|")
    txt+=['',f"可从旧运行校准的阶段合计约 {sum(t[2] or 0 for t in values):.2f} GPU 小时，另加通过门槛后的 R2。无硬性时长上限。"]
    render(R/'QUEUE_PLAN.md','\n'.join(txt))
    log('\n'.join(txt))
if __name__=='__main__':main()

