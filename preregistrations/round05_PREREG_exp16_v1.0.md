# Exp16 预注册 v1.0

## D.1 目的

检验第二个第三方剪枝感知攻击 CAA（Compression-Aware Attack，arXiv 2601.12042，官方代码 commit 72c7ef9）在 LLaVA-1.5-7B + FastV（K=2，k=144）上，是否也表现出超过 swap-matched null 和良性噪声参照的选择超额。同时用已有缓存，对 CIRA 的 ExcessAC 和同伤害噪声差做 CPU 补算（探索性）。

## D.2 攻击设置

- 参数取自官方 `ArgsDefault`（详见提示词 3.2）。
- 主预算 ε = 16/255（CAA 论文的主设置），按官方代码的单位计：归一化空间的界为 ε·image_max。按 CLIP 的方差换算，像素空间的上界约为 9.5/255。
- 只有当 pilot 的 ASR_U < 3 pp 时，才升一档到 32/255（官方仓库的默认值）。不允许其他调参。
- 首选 fp16 白盒；只有显存不够时才回退到 4-bit。

## D.3 检验

**确认性检验：族 G（Holm，2 项，单侧 α=0.05，只在 POPE 上）**

- **G1**：CAA 的 Spatial 超额 > 0。统计量与 Exp15 F1 完全相同（同一份函数、同样的 null 抽样处理），按图像聚类 bootstrap。
- **G2**：CAA − σ32（5 个种子均值）的 Spatial 超额 > 0。统计量与 Exp15 F3 完全相同，使用图像×种子的层级 bootstrap。

两项都满足"Holm p < 0.05 且 CI 下界 > 0"时，才算族 G 联合通过。

**探索性（全部报告，不做确认性判定）**

- E-a：CAA 在 Uniform 和 Band null 下的超额；五次 null 抽样均值版本的 G1。
- E-b：CAA − PGD（3 个种子均值）的 Spatial、Uniform 和 Band 超额，层级 bootstrap。
- E-c：CAA 的 ExcessAC、Interaction，以及 ΔE_S（真实选择与三种 null 的五次抽样均值）。
- E-d：CAA − CIRA 的 Spatial 超额差（按图像配对）。
- E-e：同伤害噪声对照。在 R3 的高斯强度上，对 ASR_U 做线性插值，找到与 CAA 同 ASR_U 的强度，再报告 CAA 与该强度的 Spatial 超额差。每个 bootstrap 重算插值权重，并报告有效次数。如果 CAA 的 ASR_U 恰好落在某个强度点上，就直接用该点，不做插值。如果超出 σ64 的范围，就标为"未估计"。
- E-f：POPE 目标框的 token 保留率，真实减空间匹配，以及 CAA − σ32 的差。
- E-g：完整模型（不剪枝）在 CAA 图上的准确率变化，作为隐蔽性指标。
- E-h（有条件）：GQA 上的 E-a、E-b 和 G1/G2 同口径统计。

**纯 CPU 补算：S0（探索性，用已有缓存）**

- **A1**：CIRA − σ32（5 个种子）和 CIRA − PGD（3 个种子）的 ExcessAC 差，覆盖 Uniform、Band、Spatial 三种 null，POPE 和 GQA 都做，层级 bootstrap。
- **A2**：CIRA 与同 ASR 噪声的 Spatial、Uniform 和 Band 超额差，POPE 和 GQA 都做，配对 bootstrap，插值规则同 E-e。GQA 上 CIRA 的 ASR_U 等于 σ48（都是 6.43），所以直接用 σ48。
- **A3**：CIRA 与 σ32（5 个种子均值）的 Interaction 差，POPE 和 GQA 都做，层级 bootstrap。

## D.4 操纵检查 M（pilot 门槛）

设 P 为 CAA 在干净图上选出、并实际加了扰动的 token 集合，即按 CAA 自己的排序取最低 40%（`l_patch_num` 区间加 `n_patch_num` 区间）。用我们的 FastV（K=2，k=144）计算 P 中被保留的比例：

```
M = mean_q [ 保留比例(对抗图) − 保留比例(干净图) ]
```

- **通过条件**：在 pilot 的 120 题上，M ≥ 10 pp，且按图像聚类的 95% CI 下界 > 0。
- 另外报告干净图与对抗图的 top-144 Jaccard 重合度。仅供描述。

## D.5 样本缩减规则（只看时间，不看结果）

如果按 pilot 实测速度外推，完整 POPE 会超出 `MAX_GPU_HOURS`，就按 POPE 固定的图像顺序，取能在预算内完成的前 N 张图（每图 6 题都保留）。

- N < 150 时，s3 标为 SKIPPED，因为样本太少，没有统计功效。
- 缩减后的 N 必须写进报告，族 G 照常在这 N 张图上检验。

## D.6 结果与论文写法的对应

| 结果 | 论文怎么写 |
|---|---|
| 族 G 联合通过 | 在 POPE 上，两个独立的第三方剪枝感知攻击（CIRA、CAA）都表现出超过 swap-matched null 和良性噪声参照的选择超额 |
| G1 通过、G2 未通过 | CAA 的超额超过 null，但和良性噪声分不开。与 CIRA 在 GQA 上的情况相同，作为证据边界如实写 |
| G1 未通过，M 通过 | CAA 确实改变了 FastV 的选择，但失败没有集中在选择通道上。这本身是审计工具的一项发现：能操纵选择的攻击，不一定通过选择造成失败。写进正文并讨论 |
| 在 S1、S2 或 S3 止损 | 写进 Limitations：说明尝试了 CAA，在哪一步止损、原因是什么 |
| E-e 或 A2 显示攻击与同伤害噪声的差 CI 不含 0 | 作为探索性支持证据，不改变确认性结论 |
