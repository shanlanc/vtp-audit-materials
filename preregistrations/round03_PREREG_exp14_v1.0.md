# Exp14 预注册 v1.0

- 冻结时间：以 Gate 0 记录的 UTC 时间与 SHA-256 为准。此后的任何改动都按预注册偏离处理，并写进论文。
- 目的：(1) E2 检验 CIRA 的超额是否来自“选错了位置”，而不是来自“换入了受损的 token”；(2) E1 消除 CIRA 与噪声、PGD 比较中的预处理混杂；(3) X 检验核心发现能否在一个非 LLaVA 架构上复现。

## 1. 通用设定
- U：完整模型和剪枝模型在干净输入上都答对的题（只用干净输入定义）。
- Bootstrap：按图像聚类，B=1000，seed=42，95% 百分位区间；单侧 p = (b+1)/(B+1)，其中 b 为统计量 ≤ 0 的次数。
- 判定：Holm 校正后 p < 0.05，且原始 95% CI 不含 0。
- 不按结果重新抽样，不改 prompt 或阈值。|U| < 900 或 CSF < 30 时，照常报告，并标注检验力不足。

## 2. 阶段 1（LLaVA-1.5-7B，FastV，k=144）
- **E1-H（确认性，族 E）**：基线统一为 `cira_clean` 后，在 POPE 和 GQA 上，CIRA − σ32_cc 的配对 Excess 差在 Band 和 Spatial 下都大于 0（交并规则，每个任务算一项检验）。
- **E2-H（确认性，族 E）**：在 POPE 上，CIRA 相对 Null-Spatial 的 ExcessAC 大于 0；GQA 上同样的量作为第二项检验。
- 族 E 共 4 项检验（E1-POPE、E1-GQA、E2-POPE、E2-GQA），做 Holm 校正。
- 探索性：PGD_cc − σ32_cc；k=96/64 的 ExcessAC；Interaction = Excess(AA) − ExcessAC。

## 3. 阶段 2（跨模型）
- 模型：按 Gate 2A 的规则选择（优先 InternVL3.5-8B 单 tile，N=256，G=16）。剪枝器为 FastV，K=2，保留 k = 0.25N。
- Null：Uniform；Band 的半宽 h = ⌈32·N/576⌉，d > h 时放宽到 ⌈1.25d⌉；Spatial 为 4×4 块（N=256 时每块 4×4 个 token）；每种 5 次抽样。
- CIRA 的预算区间：如果仓库有该模型的官方配置，就用官方配置；否则把 LLaVA 的 32–192/576 按比例换算为 ⌈32·N/576⌉ 到 ⌈192·N/576⌉。其余超参数不变（ε=4/255、步长 1/255、100 步、λ_hep=0.8）。
- 所有条件共用同一个预处理后的干净张量。
- **X1（确认性，族 X）**：CIRA 相对 Null-Spatial 的 Excess CSFR 大于 0。
- **X2（确认性，族 X）**：CIRA − σ32 的配对 Excess 差在 Band 和 Spatial 下都大于 0（交并规则）。
- **X3（确认性，族 X）**：在 CIRA/FastV 下，Null-Uniform 和 Null-Band 在各自分层上的 ΔE_S 都大于 0（交并规则，draw 0；同时报告五次抽样均值）。
- 族 X 共 3 项检验，做 Holm 校正。
- 探索性：PGD − σ32；ExcessAC；C3 的 AUROC（dm 和 −|m_prune|）。

## 4. 结果到论文的映射（提前写好，防止事后合理化）
| 结果 | 论文中的写法 |
|---|---|
| E1-H 在两个任务上都成立 | “CIRA exceeds the noise floor under matched preprocessing”；删除正文中关于预处理混杂的限定语 |
| E1-H 不成立 | 预注册的 G1 结果保留不动，但正文写明它在预处理匹配后不成立；RQ2 只保留“CIRA 超过自身的 swap-matched null”这一层 |
| E2-H 成立 | RQ2 写为“扰动引起的选择变化本身就有害（在干净特征上也成立）” |
| E2-H 不成立，且 Interaction > 0 | RQ2 改写为“超额来自选择变化与特征损伤的交互：剪枝器换入了受损的 token” |
| X1、X2、X3 都成立 | 核心发现可以在第二个架构上复现，列入摘要 |
| 只有 X3 成立 | 方法学主张（条件对比有偏）可以跨架构泛化；CIRA 的超额写成只限于 LLaVA-1.5 |
| X3 不成立 | 碰撞偏倚的强度依赖架构，在讨论部分如实写明 |

## 5. 止损
- 任一冒烟测试或单元测试不通过、出现无法通过减小 batch 解决的 OOM、CIRA 需要改 loss 才能用于新模型、pilot 准确率低于 75%：停止并报告。
- 只做**一个**新模型。不论结果如何，都不追加第二个模型来“挽救”结果。
