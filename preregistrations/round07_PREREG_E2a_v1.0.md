# E2a 预注册定稿（PREREG_E2a_v1.0 — LOCKED 2026-12-22，任何 E2a GPU 推理前锁定）

## 1. 研究问题与范围

- **核心问题**：在 `LLaVA-1.5-7B` + POPE 300 张图像（1,800 题）上，将完全冻结的既有扰动（CIRA、PGD-vis、5 个 $\sigma=32$ 高斯噪声种子，**绝不重新生成攻击**）迁移至非注意力剪枝器 **`DivPrune`**（$k = 144 / 576$，保留 25%，与 E1 相同压缩算法）时，CIRA 相对等量空间随机零模型（`Null-Spatial`）的超额压缩特有失效率（Excess CSFR）是否仍然显著为正？是否超过 5 种子良性噪声底线？
- **模型与输入对齐**：
  - 模型：`llava-hf/llava-1.5-7b-hf`（commit `b234b804b114d9e37bb655e11cbbb5f5e971b7a9`），FP32 CLIP ViT-L/14-336 视觉通路 + projector（`vision_feature_layer = -2`），FP16 LLaMA-7B 解码器；
  - 提示词与打分口径与论文主实验完全一致：`USER: <image>\n{question} Answer the question using a single word or phrase. ASSISTANT:`，末位 Yes/No logit 差（token IDs `3869, 1939`）；
  - 冻结输入（全部经原始 manifest SHA-256 校验）：
    - `cira_clean`（300 图）：来自 `cira_repo/outputs/pope_cira/*/tensors.pt["clean"]`；
    - `cira`（300 图）：来自 `cira_repo/outputs/pope_cira/*/tensors.pt["adversarial"]`；
    - `pgd_vis_eps4`（300 图）：来自 `results_exp7/frozen_attacks/pope_adv_pgd_vis_eps4/*.npy`；
    - `sigma32_s0..s4`（5 个种子）：与 Exp14/Exp15 逐位相同的确定性高斯噪声叠加在 `cira_clean` 上（种子键：`f"{img}:exp14"` 与 `f"{img}:exp15:s1..s4"`）。

## 2. 剪枝器与 Gate 0（换位率门控）

- **主选剪枝器**：`DivPrune`（post-projector visual embeddings 上官方 Max-Min 余弦距离贪心选择，$k = 144 / 576$）。
- **Gate 0（换位比例检查）**：先对 300 图计算 `cira` 相对 `cira_clean` 在 `DivPrune` 下的平均换位比例 $\overline{d / k}$。
  - **通过条件**：$20\% \le \overline{d / k} \le 70\%$（确保等量随机零模型具备充分抽样空间）；
  - **回退与止损**：若 `DivPrune` 未通过 Gate 0，按既定预案切换至 **`SparseVLM`**（文本引导视觉稀疏化，$k = 144$）复测 Gate 0 一次；若仍不落在 $[20\%, 70\%]$ 则止损停止 E2a 并在 Limitations 如实报告。
- **附加一致性检查**：验证完整模型（576 tokens）在 `cira_clean` 下的准确率与论文已有记录（`83.39%`）偏差 $< 0.5\text{ pp}$。

## 3. 确认性检验族（Family E2a，Holm 2 项，单侧 $\alpha = 0.05$）

仅在由干净输入固定的合资格集合 $U = \{i : f_i^c = 1 \land p_i^c = 1\}$ 上评估；`Null-Spatial` 按 $24 \times 24$ 网格的 $4 \times 4$ 空间块（每块 $6 \times 6$）逐块匹配移出/补入数，固定 5 次抽样取平均。图像聚类 / 层级 bootstrap 与 `stats15.py` 完全一致（$B = 1,000$，`seed = 42`，单侧 $p = (b_{\le 0}+1)/(B+1)$）。

1. **主检验（E2a-H1）**：CIRA 相对 `Null-Spatial` 的 Excess CSFR $> 0$（图像聚类 bootstrap）。
   - **成功标准**：Holm 校正 $p < 0.05$ **且** 95% CI 下界 $> 0$ **且** 点估计 $\ge 1.0\text{ pp}$。
2. **次检验（E2a-H2）**：`CIRA Excess (Null-Spatial) − 5 个 σ=32 噪声种子均值 Excess (Null-Spatial) > 0`（图像 × 种子层级 bootstrap）。
   - **成功标准**：Holm 校正 $p < 0.05$ **且** 95% CI 下界 $> 0$。

## 4. 探索性报告项（明确标为 Exploratory，不改变确认性判定）

- `PGD-vis` 的 Excess CSFR（`Null-Spatial`、`Null-Uniform`、`Null-Alt`）；
- `CIRA` 与 `σ=32` 在 `Null-Uniform` 与 `Null-Alt`（干净特征 32 备选起点 DivPrune 中最接近 $d$ 的 5 个解）下的 Excess CSFR；
- `ExcessAC`（干净特征上的超额）与交互项 `Interaction = Excess − ExcessAC`；
- 四格构成（`ROB / CSF / CSR / INH`）与选择恢复上限（$A_{CA} - A_{AA}$）。

## 5. 止损与结果表述规则

- **硬算力上限**：12 GPU 小时。
- **若 E2a-H1 与 E2a-H2 双通过**：报告 CIRA 的选择超额在非注意力剪枝器上同样成立且超过良性噪声底线。
- **若 E2a-H1 通过但 E2a-H2 未通过**：按功效说明写作“超过空间随机零模型，但在与 5 种子噪声对比中未能确认显著差异”（绝不写“证明无差别”，也不追加噪声种子）。
- **若 E2a-H1 未通过**：如实写成“剪枝器依赖（CIRA 针对编码器注意力生成，迁移到多样性剪枝器 DivPrune 上未呈现显著空间超额）”，**绝不追加种子、绝不更换指标**。
