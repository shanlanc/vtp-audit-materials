# E1 预注册定稿（PREREG_E1_v1.0 — LOCKED 2026-12-22）

> **状态**：**草稿（未锁定、未运行任何 GPU 推理）**。请审阅以下全部实验定义、单模型判定标准、Holm 校正范围及提前停止时的未跑模型处理规则；确认后将生成不可变定稿 `PREREG_E1_v1.0.md` 与 `PREREG_E1_v1.0.sha256` 再启动 `firstextra` GPU 推理。

---

## 1. 研究问题与实验范围

- **核心问题**：公开工作 **VTC-AUDIT**（Li, arXiv:2610.34545, repo commit `633b1bb340`）在自然图像偏移下报告了视觉 Token 剪枝的“重选择失败增量”（`dynamic − frozen` SCFR）。其中究竟有多少比例（$\phi$）可以仅由“随机替换同等数量 Token”的通用替换伤害复现？扣除该随机对照后，真实重选择是否仍有残余超额（或反而不如随机替换）？
- **不涉修改原则**：严格复现 VTC-AUDIT 官方环境、模型 commit、数据集 commit、prompt、图像偏移与评分函数（`transformers==5.14.1`, `datasets==4.0.0`, `greedy_decoding=True`）。
- **固定范围**：
  - 压缩方法：**`DivPrune`**，保留比例 `r25 = 0.25`；
  - 数据集种子：`seed = 42`（与 VTC-AUDIT 主表 Table 2 一致），覆盖全部 **4 个基准**（`pope`, `textvqa`, `gqa`, `chartqa`，各 500 题）× **8 种自然偏移**（`jpeg_q70/q50`, `noise_s2/s5`, `blur_r0p5/r1`, `brightness_0p9/0p8`，归属 4 个 `shift_family`）；
  - 三个模型（按固定顺序**单模型串行**执行，每次仅在 `firstextra` 保留 1 个模型权重）：
    1. **M1 (`InternVL3.5-8B`)**：`OpenGVLab/InternVL3_5-8B-HF`（rev `741a7d0302`），`position_policy=contiguous_after_pruning`，`grid_t ∈ {1, 3}, grid_h=16, grid_w=16`（256 或 768 tokens），官方 Table 2 基准 `dynamic − frozen = +9.60 [8.18, 11.13] pp`（合格记录 `8,226` 条，平均换位率 `47.5%`）。
    2. **M2 (`LLaVA-OV-2-8B`)**：`lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct`（rev `802f16c834`），`position_policy=contiguous_after_pruning`，`grid_t=1` 动态 `(grid_h, grid_w)`，官方 Table 2 基准 `dynamic − frozen = +3.52 [2.81, 4.25] pp`（合格记录 `10,465` 条，平均换位率 `37.9%`）。
    3. **M3 (`Qwen3.5-9B`)**：`Qwen/Qwen3.5-9B`（rev `c202236235`），`position_policy=native_gapped`，`grid_t=1` 动态 `(grid_h, grid_w)`，官方 Table 2 基准 `dynamic − frozen = +3.04 [2.21, 3.85] pp`（合格记录 `10,942` 条，平均换位率 `46.0%`）。
- **评估子集与零换位跳过优化（严格数学等价）**：
  - 仅在 VTC-AUDIT 的**合格集合**（`eligible = (full_clean==1) & (comp_clean==1) & (full_shift==1)`，另加 `clean-eligible U = (full_clean==1) & (comp_clean==1)` 作预定义敏感性报告——注意 `U \ eligible` 项仅在需算无条件 CSFR 时评估或确认是否全在 `U` 上跑，见下方说明）上推理。
  - **计算口径说明**：主检验与 VTC-AUDIT Table 2 完全对齐，仅需对 **`eligible` 记录**（每模型 8,226–10,942 条）评估 17 臂；对于 `d = |clean_selected \ dynamic_selected| == 0` 的零换位记录，所有等量随机对照在数学上恒等于 `frozen`，直接复用 `frozen` 输出而不重复推理。

---

## 2. 每条合格记录的 17 个推理臂（全部施加于扰动后特征）

记干净选择集为 $S_c$（来自 VTC-AUDIT 公开 `clean_selected`，$|S_c|=k$），扰动选择集为 $S_a$（来自公开 `selected`，$|S_a|=k$），换位数 $d = |S_c \setminus S_a|$。所有 17 个臂均使用同一份扰动后图像特征（post-projector visual embeddings），仅替换保留索引集合：

1. **2 个复现臂**：
   - `dynamic`：使用 $S_a$；
   - `frozen`：使用 $S_c$。
2. **`Null-Uniform`（5 次固定种子抽样，$r \in \{0..4\}$）**：
   - 从 $S_c$ 中均匀随机移除 $d$ 个索引，并从补集 $\{0..N-1\} \setminus S_c$ 中均匀随机补入 $d$ 个索引。种子：`sha256("E1|uniform|model|uid|shift|r")`。
3. **`Null-Spatial`（5 次固定种子抽样，$r \in \{0..4\}$）**：
   - 将索引按 `(grid_t, grid_h, grid_w)` 映射至三维坐标 $(t, y, x)$；对每个 tile $t \in \{0..\text{grid\_t}-1\}$，用 `np.array_split(np.arange(grid_h), min(4, grid_h))` 与 `np.array_split(np.arange(grid_w), min(4, grid_w))` 确定性划分为最多 $4 \times 4 = 16$ 个空间块（InternVL 为精确 $4 \times 4$ 块，每块 $4 \times 4$ tokens）。
   - 在每个 `(tile, block)` 内统计真实移除数 $d^-_b = |(S_c \setminus S_a) \cap B_b|$ 与真实补入数 $d^+_b = |(S_a \setminus S_c) \cap B_b|$，在该块内从 $S_c \cap B_b$ 随机移除 $d^-_b$ 个并从 $B_b \setminus S_c$ 随机补入 $d^+_b$ 个，保证块内移出数、补入数与总保留数 $k$ 严格逐块匹配。种子：`sha256("E1|spatial|model|uid|shift|r")`。
4. **`Null-Alt`（5 个备选多样性解，$r \in \{0..4\}$）**：
   - 专门用于回应“随机换位破坏 DivPrune 多样性”的反驳。
   - 在**干净视觉特征**上，从与官方起点不同的 $M_{\text{cand}} = 32$ 个确定性随机初始 token（覆盖全部候选空间）分别执行官方 `divprune_order` 贪心选点，产生 32 个合法的干净 DivPrune 多样性子集 $\{S^{(j)}_{\text{alt}}\}_{j=1}^{32}$；按换位数差距 $\big||S_c \setminus S^{(j)}_{\text{alt}}| - d\big|$ 从小到大排序（并列按 $j$ 升序），选取最接近真实换位数 $d$ 且互不重复的 5 个子集（并记录平均换位数偏差 $\Delta d_{\text{alt}}$）。

---

## 3. 统计估计量、单模型判定标准与 Holm 校正范围

### 3.1 主估计量（与 VTC-AUDIT Table 2 精确对齐）
- 对任意臂 $a$，在每个 `(bench, shift_family)` 单元（4 任务 × 4 偏移族 = 16 单元）上计算合格记录的失效率 $\text{SCFR}_{b,f}(a) = \text{mean}(1 - \text{full\_credit})$，再对 16 个单元取等权宏平均 $\overline{\text{SCFR}}(a)$。
- 对于 5 次抽样零模型（`Null-Uniform`, `Null-Spatial`, `Null-Alt`），先对每条记录取 5 次抽样的失效率均值，再按相同 16 单元宏平均口径计算 $\overline{\text{SCFR}}(\text{Null})$。
- **重采样协议**：按 `bench` 分层、在每个 `bench` 内对 `cluster_id` 做有放回聚类 bootstrap（$B = 2,000$，固定种子 `seed = 42`），采用百分位 95% 置信区间。单侧检验 $p = (b_{\le 0} + 1)/(B + 1)$，双侧检验 $p = 2 \min\big((b_{\le 0}+1)/(B+1), (b_{\ge 0}+1)/(B+1)\big)$。
- **附加敏感性报告（探索性，不改变主判定）**：同步报告（a）按 `1 - score` 的连续损失宏平均；（b）不按单元加权的全部合格记录合并均值；（c）全部 `clean-eligible U` 上的无条件 CSFR 差值（仅在若全部 $U$ 已推理或按比例换算时标注）。

### 3.2 确认性检验族（Family E1-T1）与 Holm 校正范围
- **唯一确认性检验族（Family E1-T1）**：包含 **3 个模型的 `T1` 单侧检验**，检验内容为：
  $$T1_m:\quad \Delta_{\text{null}, m} = \overline{\text{SCFR}}_m(\text{Null-Spatial}) - \overline{\text{SCFR}}_m(\text{frozen}) > 0,\qquad m \in \{\text{InternVL3.5-8B},\ \text{LLaVA-OV-2-8B},\ \text{Qwen3.5-9B}\}.$$
- **Holm 校正范围与固定分母**：
  - Holm-Bonferroni 校正仅覆盖 **Family E1-T1 的 3 项检验**，且**族大小分母永久锁定为 $M = 3$**（$\alpha = 0.05$，单侧）。
  - **关键纪律**：即使触发 Gate 1 提前停止导致 M3（`Qwen3.5-9B`）未运行，**已运行模型的 Holm 校正分母仍保持 $M = 3$**（绝不事后缩减为 $M = 2$ 以放大显著性）。
- **单模型 `T1_m` 通过标准（必须同时满足三条）**：
  1. 该模型通过 Gate 0 复现一致性门控（≥ 98%）；
  2. Holm 校正后单侧 $p_{\text{Holm}}(T1_m) < 0.05$（在固定 $M = 3$ 族内）；
  3. 95% 聚类 bootstrap 置信区间下界严格大于 0（$\text{CI}_{\text{lo}}(\Delta_{\text{null}, m}) > 0$）。

### 3.3 关键次级/描述性终点（每个已运行模型均报告，不纳入 Family E1-T1 的 Holm 族）
- **T2（通用替换占比 $\phi_m$）**：
  $$\phi_m = \frac{\overline{\text{SCFR}}_m(\text{Null-Spatial}) - \overline{\text{SCFR}}_m(\text{frozen})}{\overline{\text{SCFR}}_m(\text{dynamic}) - \overline{\text{SCFR}}_m(\text{frozen})}$$
  在每次 bootstrap 复制中计算比值，报告点估计与 95% CI（当某次复制分母 $\le 0$ 时记录有效复制次数）。
- **T3（扣除空间零模型后的残余选择效应，双侧检验）**：
  $$\Delta_{\text{res}, m} = \overline{\text{SCFR}}_m(\text{dynamic}) - \overline{\text{SCFR}}_m(\text{Null-Spatial})$$
  报告点估计、95% CI 与双侧 $p$ 值（仅在 95% CI 不含 0 且双侧 $p < 0.05$ 时按方向解读为“显著为正”或“显著为负”，否则解读为“不可区分”）。
- **稳健性对照**：对每个已运行模型同步报告 `Null-Uniform` 和 `Null-Alt`（换起点干净 DivPrune）对应的 `T1 / φ / T3`，用于核查结论是否对“多样性破坏”敏感。

---

## 4. 门控、提前停止规则与“未跑模型”的处理规范

### Gate 0：复现一致性门控（每个模型启动全量前必跑）
- 从该模型 4 个任务 × 8 种偏移的合格记录中按固定种子分层抽取 **200 条记录**，仅重放 `dynamic` 与 `frozen` 两臂。
- **通过标准**：与 VTC-AUDIT 公开 `results.parquet` 的 `full_credit` 一致率 **$\ge 98.0\%$**（同时检查 `prediction` 字符串一致率与 `score` 平均绝对误差 $< 0.01$）。
- **止损**：若一致率落在 $[95\%, 98\%)$，必须先定位并修复原因再重测；若 **$< 95\%$** 且 1 个工作日内无法查明原因，则该模型标记为 `STOPPED_AT_GATE0`，停止该模型后续推理并在论文 Limitations 如实披露。

### Gate 1：按模型顺序执行与提前停止（Early Stopping）规则
- **严格执行顺序**：**M1 (`InternVL3.5-8B`) → M2 (`LLaVA-OV-2-8B`) → M3 (`Qwen3.5-9B`)**。
- **提前停止触发条件（在 M1 跑完后检查）**：
  - **路径 A（正常全量）**：若 M1 在固定分母 $M = 3$ 下的单模型预判标准满足（即 $3 \times p(T1_{\text{M1}}) < 0.05$ 且 $\text{CI}_{\text{lo}} > 0$，确保无论后续如何 M1 必过 $M=3$ Holm）→ 继续跑 M2，跑完并校验回传后再跑 M3，最终对 3 个模型执行标准 $M = 3$ Holm 校正。
  - **路径 B（提前停止，仅复核 1 次）**：若 M1 **不满足**上述 $T1_{\text{M1}}$ 判定（即 M1 上随机空间替换不显著高于 `frozen`）→ **只再跑 M2 (`LLaVA-OV-2-8B`) 确认一次，不再跑 M3 (`Qwen3.5-9B`)**，节省算力。
- **未跑模型（M3）的强制处理与报告规范**：
  1. **状态标记**：在主表与原始 JSON 中显式保留 M3 所在行，标记为 **`UNRUN (Early-Stopped per Preregistered Gate 1)`**，**禁止**从表格中悄悄删除该行，也**禁止**做任何插补或猜测；
  2. **统计口径**：在 Family E1-T1 的 Holm 校正中，**M3 仍计入固定分母 $M = 3$**，且按最保守原则将其视作未通过检验（等价于 $p_{\text{M3}} = 1.0$），对 M1 与 M2 的 Holm 调整 $p$ 值严格按 $M = 3$ 计算（即最小 $p$ 乘以 3、次小 $p$ 乘以 2）；
  3. **结论边界**：一旦触发提前停止，不得宣称“跨三个新模型均成立”，论文主张严格限定在实测模型与注意力排名剪枝器范围内。

---

## 5. 结果到论文表述的预注册映射

| 实测结果（基于已运行模型与固定 $M=3$ Holm） | 论文允许写出的结论 | 禁止写出的过度宣称 |
|---|---|---|
| 全部 3 模型 `T1` 通过，且至少 2 模型 $\phi$ 的 95% CI 下界 $\ge 50\%$（且 `Null-Alt` 方向一致） | 公开自然偏移下的“重选择效应”中，过半可由等量随机替换复现；没有等量随机对照无法区分定向重选与通用替换 | 不得否定 VTC-AUDIT 的整体可靠性审计价值 |
| 至少 2 模型 `T1` 通过，且 `T3 > 0`（95% CI > 0） | 通用替换与偏移特定重选两种成分同时存在，等量随机对照将其拆分并给出比例 $\phi$ | 不得写成“全部是随机替换” |
| 至少 2 模型 `T1` 通过，且 `T3 < 0`（95% CI < 0） | 扰动后的真实重选反而优于等量随机替换，说明原始 `dynamic − frozen` 差值不能直接当作“选错”的证据 | 不得写成“动态重选完全无害” |
| M1 `T1` 未通过（触发 Gate 1 提前停止，M2 确认，M3 标 `UNRUN`） | DivPrune 在自然偏移下对等量随机替换不敏感；本协议对通用替换的分离主要适用于注意力排名类剪枝器（如 FastV） | 不得删去未跑模型行或事后改换指标挽救 |

---

## 6. 工程与算力安全约束

- **硬算力上限**：E1 总 GPU 时长上限 **20 GPU 小时**（若某模型单条实测耗时外推将超上限，按固定基准顺序或时间预算规则提前报告并止损，不看结果截断）。
- **50 GB 磁盘单模型串行纪律**：下载 M2 权重前，必须先完成 M1 全量结果回传本机并经 `SHA-256` 校验 0 错误，再清理 `/root/autodl-tmp/hf_cache` 中 M1 权重；M2 → M3 同理。
- **合规**：不将 VTC-AUDIT 仓库代码或原始 parquet 文件打包进我们的开源发布包。
