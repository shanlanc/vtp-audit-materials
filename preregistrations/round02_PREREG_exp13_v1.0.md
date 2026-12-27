# Exp13 预注册 v1.0（用户于 2026-12-07 选定"A + 带门控的 GQA"，以本文件冻结）

- 状态：**冻结版**。在 AutoDL 上运行任何 smoke 之前，先计算本文件的 SHA-256，写入 `runs/exp13_prereg/PREREG_exp13_v1.0.sha256`。此后任何改动都按预注册偏离处理。
- 对应脚本：`exp13a_null_spatial_budget.py`（A）、`exp13b_prepare_gqa.py`（B0）；B 的评估脚本在 Gate 3 之前编写，必须按 B.2 和 B.3 的规格实现
- 起草日期：2026-12-06；v0.2 修订：2026-12-07（修订记录见文末 G 节）
- 冻结方式：用户确认后，把本文件转写为 `preregistered_spec_exp13.json`，计算 SHA-256，写入 `exp13/manifest.json`，然后才运行正式实验。冻结之后对本文件的任何改动，都要在论文中作为预注册偏离列出。
- 目的：本轮是 ACM MM 投稿前最后一轮补实验，只补强两条已有证据链：(A) 预算越紧、超额越大的结论在最严格的零模型下是否仍然成立；(B) 核心主张在第二个判别任务上能否复现。**两项完成后冻结实验。**

---

## 0. 通用设定（与 Exp12 / Exp12-4 保持一致）

| 项 | 取值 |
|---|---|
| 模型 | LLaVA-1.5-7B，FP16 decoder，FP32 vision path（与 Exp12 相同的权重与代码哈希） |
| 打分 | 最后一个 prompt 位置上 logit("Yes") − logit("No") 的符号 |
| 剪枝器 | FastV（K=2，last-token 注意力在各 head 上取平均，删除 token 但保留位置） |
| 零模型 | Null-Uniform、Null-Band（±32 个排名，d>32 时放宽到 ⌈1.25d⌉）、Null-Spatial（24×24 网格划分成 4×4 个 6×6 子块，块内分别匹配 drop 数和 add 数），每种 5 次带种子的抽样 |
| 集合 | U = Full_clean 正确且 Prune_clean 正确（只用 clean 输入定义，不使用任何攻击后结果） |
| 统计 | 按图像聚类的配对 bootstrap，1,000 次，seed=42，95% 百分位区间；单侧 p 取 bootstrap 分布中 ≤0 的比例 |
| 报告 | 每个单元格都报告 n_items、n_images、\|U\|、点估计、95% CI、有效 bootstrap 次数 |
| 不可做的事 | 不按结果重新挑样本，不改评价标准，不覆盖已有 runs/、SQLite 或冻结张量；新的产物一律写入 `runs/exp13_*` |

---

## A. Null-Spatial 预算扫描（POPE shared_300，零生成，只做重放）

### A.1 实验矩阵（最小必要）
- 新跑预算 k ∈ {96, 64}；k=144 不重跑，直接使用已归档的 Exp12（真实臂与 Uniform/Band）和 Exp12-4（Spatial）结果，前提是通过 A.3 的逐位复现门控
- 在 k=96/64 下，四个臂（CC/CA/AC/AA）和三种零模型全部在同一次运行中新算，不与 B1 的数据库混用（B1 和 Exp12 之间已知约有 0.3 pp 的批处理差异；B1 也没有 σ32）。B1 只用作交叉核对
- 条件：`cira`（以 `cira_clean` 为基线）、`pgd_vis_eps4`、`gauss_sigma16`、`gauss_sigma32`（以 `clean` 为基线），全部复用已冻结的扰动图像
- 剪枝器：FastV。VisionZip 不纳入，原因是它在 k=144 的 Null-Spatial 下已经不显著，而且 Null-Spatial 还没有在官方 VisionZip 上实现
- 零模型：Uniform、Band、Spatial 在同一次运行中全部重算，构成统一对照
- 共 4 个条件 × 3 个预算 = 12 个单元格，每格 300 图 / 1,800 题

### A.2 假设（方向在运行前固定）
- **A1（确认性）**：CIRA/FastV 相对 Null-Spatial 的 Excess CSFR 在 k=96 和 k=64 下都大于 0。
- **A2（确认性）**：同图配对的 Excess_Spatial(k=64) − Excess_Spatial(k=144) > 0（k=144 使用归档行，在两者共同的 U 上计算）。
- **A3（探索性）**：在三个预算下，PGD 与 Gauss σ32 的 Spatial 超额之差，以及 CIRA 与 Gauss σ32 的 Spatial 超额之差。不预设方向。

### A.3 锚点门控（逐位复现，取代 v0.1 的 ±0.6 pp 容差）
- 在 5 张 POPE 图上，用新脚本在 k=144 下重放真实 AA 臂，以及 Null-Spatial 第 0–4 次抽样的 AA/AC 臂，分别与 `eval_exp12.sqlite` 和 Exp12-4 的数据库比对：要求 max|Δscore| < 1e-3（与 Exp12-4 冒烟测试的门槛相同）。不满足就停止，不进入正式运行。
- 种子规则：k=144 沿用 Exp12-4 的种子字符串，保证逐位复现；k=96/64 在字符串末尾追加 `:k{k}`。
- 交叉核对（不作为门控）：k=96/64 下新算的 CIRA、PGD、σ16 真实 CSFR 与 B1 相差超过 1 pp 时，在报告中标出。

---

## B. 第二任务：GQA testdev-balanced Yes/No 子集

### B.1 数据与抽样规则（先冻结，再看数据）
1. 来源：GQA **testdev-balanced**，共 398 张图、12,578 题。LLaVA-1.5 的训练数据只包含 GQA train，不包含 testdev。只下载这 398 张图的子集（HF `lmms-lab/GQA` 的 testdev_balanced_images 和 testdev_balanced_instructions），不下载完整的 VG/GQA 图像包。
   - 题型限定：只用答案为 yes/no 的题，与 POPE 一样用单步 Yes/No logit 打分，**不做开放式生成**。每张图固定 6 题，共 1,800 题。
2. 合格题：答案 ∈ {yes, no}，并**排除存在性判断**（`types.detailed` 含 `exist` 的题），以免与 POPE 的物体存在性重复。
3. 合格图：至少有 4 道合格题的图。
4. 去重：用 pHash（汉明距离 ≤ 6）和精确哈希，与 POPE shared_300 的全部图片比对；有元数据时再按 COCO id 交叉核对。命中的图在抽样前剔除，剔除数量要报告。
5. 抽样：seed = 20261206，从合格图中无放回抽 300 张作为正式集，剩下的图作为 **pilot 集**（只用来做 pipeline 和 prompt 验证，正式集在冻结前不做任何推理）。
6. 每张图取 6 题：配额为属性（`attr`）2 道、关系（`rel`）2 道、组合或逻辑（结构类型 `logical` 或 `compare`）2 道；某类不够时，按 attr → rel → 其他非 exist 题的顺序补足；在可能的情况下 yes/no 各 3 道；同一类内部按 seed 随机抽取。不足 6 题的图保留实际题数，并报告。
7. Prompt：直接复用 POPE 所用的 `prompt()` 函数（来自 `exp3_fastv_robustness.py`，经 `exp12/infer.py` 导入；该函数的源码不在资料包里，冻结前需要贴出原文），以及 Yes/No 的 token id（3869/1939）打分。只在 pilot 集上检查格式，不调任何参数。

### B.2 实验矩阵（只做支撑核心主张所必需的部分）
- 扰动：`cira`（官方代码，配置与 POPE 相同：ε=4/255，步长 1/255，100 步，λ_hep=0.8，k=32–192，seed=42；基线为 `cira_clean` 中心裁剪）、`pgd_vis_eps4`（10 步，步长 ε/4）、`gauss_sigma16`、`gauss_sigma32`（带种子）
- 剪枝器：FastV k=144（主）；VisionZip-style 122+22（次要，探索性）
- 零模型：Uniform、Band、Spatial，各 5 次抽样
- 指标：四格（CSFR、π_INH、π_CSR、ASR_U）、2×2 析因的 E_F(U) 和 E_S(U)、三种零模型下的 Excess CSFR、与 Gauss σ32 的配对差、碰撞偏倚 ΔE_S（真实剪枝器与各零模型的对比）、C3（−|m_prune_clean| 和 dm 的 AUROC）
- **不做**：通道干预、E2E、detector-aware 攻击、预算扫描、OneVision

### B.3 假设（FastV，k=144）
- **G1（确认性）**：在共同 U 上，CIRA − Gauss σ32 的配对 Excess 差在 Uniform 和 Band 下都大于 0（交并规则，intersection-union）。
- **G2（确认性）**：CIRA 相对 Null-Spatial 的 Excess CSFR 大于 0。
- **G3（确认性，检验碰撞偏倚）**：在 CIRA/FastV 下，Null-Uniform 和 Null-Band 各自在自身分层上得到的 ΔE_S 都大于 0（下界 > 0）。
- **探索性**：PGD − Gauss σ32（在 LLaVA/POPE 上接近 0）、VisionZip-style 的全部单元格、C3 的 AUROC。

### B.4 多重比较
A1（两个预算）、A2、G1、G2、G3 合起来作为一个家族做 Holm 校正，判定为单侧 p_Holm < 0.05 且原始 95% CI 不含 0。其余都标记为探索性。

---

## C. 小样本 pipeline 验证（正式运行前必须全部通过）
1. **A 的 smoke**（5 张 POPE 图）：d=0 时三种零模型都与 clean 选择完全一致；重放 FastV 与在线 FastV 的 logit max_diff = 0；Spatial 零模型的每块 drop 数和 add 数与真实换集精确相等。
2. **B 的 smoke**（在 pilot 集上取 10 张图）：CIRA 和 PGD 的 L∞ ≤ ε + 1e-6；CIRA 不使用问题文本（核对官方代码中的 loss 输入）；Full 模型在 pilot 集 yes/no 题上的 clean 准确率 ≥ 55%（只是排除 prompt 或解析故障的下限；LLaVA-1.5 官方报告的 GQA 62.0% 是全题型开放式精确匹配的成绩，不能直接作为 yes/no 子集的基准），否则**停止并报告，不允许在正式集上调 prompt**；三项零模型不变式同 A。
3. **CIRA 可行性门控（B 的前置条件）**：在 pilot 集中取 10 张图跑官方 CIRA，要求：(i) 只改图像路径和预处理，不改 loss；(ii) 单张图生成时间 ≤ 30 s，即 300 张约 2.5 h 以内。不满足就停止 B，只报告 A。
4. **计时**：用前 20 张图的耗时外推总时长；如果外推结果超过下文估计的 2 倍，暂停并报告。

## D. 止损与数据缺口
- 锚点门控不通过、smoke 不通过、出现 OOM 且无法通过减小 batch 解决时，停止并报告。
- |U| < 900 题时，或 CIRA/FastV 的 CSF 少于 30 题时，**照常完成并报告**，但在论文中标注检验力不足。这本身就是一个结果，不能作为重抽样本的理由。
- 结果不支持假设时，同样完整记录，并按 E 节的规则调整论文。

## E. 结果到论文的映射（提前写好，防止事后合理化）
| 结果 | 论文中的写法 |
|---|---|
| A1、A2 都成立 | "Budget amplification survives the spatially matched null." |
| A1 只在 k=64 成立，或 A2 不成立 | 预算结论限定为"相对 Uniform/Band 成立；在 Spatial 下只在最紧预算可见"或"不成立" |
| G1、G2、G3 都成立 | 第二任务复现了核心主张 |
| G3 成立、G1 或 G2 不成立 | 碰撞偏倚（方法学主张）可以泛化；"CIRA 劫持 selection"限定为 POPE 上的结论 |
| G3 不成立 | 方法学主张需要重写，碰撞偏倚的强度依赖任务 |

## F. 资源与产物
- 硬件：单张 RTX 4090 24 GB（与已有实验相同）。正式运行前检查 `nvidia-smi` 的空闲显存是否 ≥ 20 GB，`df -h /root/autodl-tmp` 的空闲空间是否 ≥ 15 GB（当前约为 32 GB；A 的增量小于 1 GB，B 的图像、冻结张量和 SQLite 预计 3–6 GB）。
- 新产物目录：`runs/exp13_null_spatial_budget/`、`runs/exp13_gqa/`。每个目录包含 SQLite、metrics JSON、REPORT、manifest（含代码与数据的 SHA-256）。


## G. v0.2 修订记录（对 Gemini 审查意见的取舍）
| Gemini 意见 | 处理 | 理由 |
|---|---|---|
| 65% 止损线会被误触发（官方 GQA 为 62.0%） | **部分采纳**，下调到 55% | 62.0% 是全题型开放式成绩，不是 yes/no 的 logit 成绩，两者不能直接比较；但 65% 确实没有依据。55% 只用来排除流程故障 |
| 每图题数未限定，开放生成要 25+ GPU 小时 | **不采纳** | v0.1 已经限定为 yes/no 单步 logit、每图 6 题。v0.2 把这一点写得更明确 |
| GQA 上 CIRA 生成成本未知 | **采纳**，加入 10 图可行性门控 | |
| 磁盘只剩 32 GB | **采纳**，只下载 398 图子集，门槛改为 15 GB | v0.1 的 40 GB 估计过于保守 |
| A 不重跑 k=144，改用 5 图逐位复现 | **采纳** | 比 ±0.6 pp 的容差更严格，也更省 |
| A 只补 Spatial，其余复用 B1 | **不采纳** | B1 没有 σ32，并且与 Exp12 有约 0.3 pp 的批处理差异。在 96/64 下统一新算四个臂和三种零模型，GPU 时间多约 1 小时 |
| 用 MME 替代 GQA | **不采纳** | MME 的 count/position/color 共 90 张图，来自 COCO，与 POPE 同源，可能重叠；OCR 只有 20 张；凑满 300 张要靠 200 张 scene 图（全局场景分类，几乎不依赖 token 选择）；每张图只有 2 题，总共约 620 题，是 GQA 方案 1,800 题的约三分之一，检验力明显不足 |
