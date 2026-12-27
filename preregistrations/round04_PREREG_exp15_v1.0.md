# Exp15 预注册 v1.0

- 冻结时间以落盘时记录的 UTC 时间和 SHA-256 为准。此后任何改动都按预注册偏离处理。
- 背景：Exp14 中，换用新的噪声种子、重新生成 PGD 之后，σ32 和 PGD 的 Spatial 超额变化了 0.6–2.3 pp。GQA 上的 E1 没有复现原来的 G1。也就是说，之前的区间没有计入扰动随机实现带来的方差。另外，Exp14 的 X′ 因为网格映射测试没通过而失败。
- 本轮目的：(1) 用多个种子重新估计 CIRA、噪声下限和 PGD 的超额，并把种子方差计入区间；(2) 判断网格映射测试本身是否有效，然后完成跨架构实验；(3) 补齐按损伤程度匹配的噪声曲线。

## C.1 通用设定
- 模型：LLaVA-1.5-7B；剪枝器：FastV，k=144；任务：POPE shared_300 和 GQA formal 300。所有条件都从 `cira_clean` 出发。
- U：完整模型和剪枝模型在干净输入上都答对的题（只用干净输入定义）。
- null：Uniform、Band、Spatial（4×4 块），每种 5 次抽样，AA 和 AC 臂都算。
- 种子命名：
  - σ32：Exp14 的 `_cc` 种子记为 s0，新增 s1–s4，种子字符串为原规则后加 `:exp15:s{i}`；
  - PGD-vis：Exp14 的 `_cc` 版本记为 p0，新增 p1–p2，只改随机起点的种子，在严格确定性模式下生成；
  - CIRA：原冻结版本记为 seed42，新增 seed43，用官方代码与配置，**只改 seed**。

## C.2 R0（只用 CPU，探索性或诊断性）
1. **报告格式修复**：重新渲染 Exp14 报告中被写成 JSON 字符串的几节，输出到 `$RUNS15/r0/exp14_report_fixed.md`。Exp14 的原文件不动。
2. **缺项状态**：从 Exp14 的 `queue.json` 和日志中，查明 `cpu_analyses`、`ext_attack`、`benign` 中 σ48/σ64/均匀噪声/JPEG/blur，以及 TextVQA 只有 300 题的原因。
3. **GQA PGD 差异诊断**：比较原 GQA PGD 张量与 Exp14 `_cc` 版本，报告每张图的 L∞ 和 L2 距离、两者的平均余弦距离目标值、d 的分布，以及 CSF/INH 计数，并对照生成脚本的 diff（算子设置、dtype、步长、随机起点）。给出最可能的原因。只做诊断，不改任何结果。
4. **补算**：
   - CIRA − σ32_cc、CIRA − PGD_cc 的配对 ExcessAC（三种 null，两个任务）；
   - 目标框分析中 CIRA − σ32 和 CIRA − PGD 的配对保留率差（只用“全部合格样本”这一组）；
   - Exp14 附录 B.10 中的 E0a–E0e 和 E8。

## C.3 R1：种子方差审计
- 新的扰动实现：CIRA seed43；σ32 s1–s4；PGD-vis p1–p2。每个实现都用 FastV k=144 评估，三种 null 都算，AA 和 AC 臂都算，两个任务都做。
- **层级 bootstrap**：每次重采样，先按图像有放回地抽样；然后在每个条件内部，对种子有放回地抽样（CIRA 2 个，σ32 5 个，PGD 3 个）；最后在抽到的图像上，对抽到的种子取超额的平均。B=1000，seed=42。
- 报告：每个实现各自的超额；同一条件跨种子的标准差和极差；层级区间与“只对图像 bootstrap”区间的宽度之比。
- **确认性检验（族 F，Holm 校正，共 4 项）**：
  - F1：在 POPE 上，CIRA seed43 相对 Null-Spatial 的超额 > 0（只对图像 bootstrap）；
  - F2：在 GQA 上，同上；
  - F3：在 POPE 上，CIRA（2 个种子的均值）− σ32（5 个种子的均值）的 Spatial 超额差 > 0（层级 bootstrap）；
  - F4：在 GQA 上，同上。
- 探索性：
  - Band 和 Uniform 下的同类比较；
  - CIRA − PGD（多种子均值）；
  - seed43 的 ExcessAC（E2 的复现）；
  - seed43 的目标框保留率差。

## C.4 R2：跨架构（X″）
1. **对照测试**：用 Exp14 附录 A2 中完全相同的经验网格测试（代码和 90% 阈值都不变）去测 LLaVA-1.5（24×24）。报告通过率。
2. **精确测试**（取代经验测试，作为 InternVL 的门控）：
   - 读模型代码，确认 ViT patch embedding 的展开顺序；
   - 构造一个合成输入：ViT 输出的每个 patch 特征都编码成它自己的下标；
   - 把这个输入送入模型实际使用的 pixel-shuffle 和 reshape 代码，读出每个 LLM 视觉 token 聚合了哪些 ViT patch；
   - 通过标准：256 个 token 全部与解析映射一致（token (r, c) 对应 ViT patch 的 (2r..2r+1, 2c..2c+1) 区域，或者代码实际给出的映射）。Spatial null 使用这个精确映射。
   - 不通过就停止 X″。
   - 理由：经验测试把“空间映射”和“ViT 全局注意力造成的扩散”混在一起了。如果 LLaVA 的对照测试也不通过，就说明经验测试本身无效。两种情况都如实写进报告。
3. 其余规格同 Exp14 附录 A2：
   - InternVL3.5-8B 单 tile，N=256，G=16，FastV K=2，k=64；
   - Band 半宽 15；Spatial 4×4 块；
   - 条件为 FastV-sel、PGD-vis ε4、σ32（3 个种子）；
   - POPE shared_300；
   - pilot 门槛 75%，保留全部 token 时 logit 的 max|Δ| < 1e-2。
4. **确认性检验（族 X″，Holm 校正，共 2 项）**：
   - X″1：在 FastV-sel 下，Null-Uniform 和 Null-Band 在各自分层上的 ΔE_S 都 > 0（交并规则，draw 0；同时报告五次抽样均值）；
   - X″2：FastV-sel 相对 Null-Spatial 的超额 > 0。
- 探索性：FastV-sel − σ32（3 个种子均值，层级 bootstrap）、PGD − σ32、ExcessAC、C3 的 AUROC。

## C.5 R3 到 R5（探索性）
- **R3**：σ48、σ64、均匀 ℓ∞ 4/255 和 8/255、JPEG50、blur σ1，基线为 `cira_clean`，两个任务都做，只算 AA 臂，三种 null 各 5 次抽样。报告每个条件的 ASR_U 和超额。在 σ 序列上做线性插值，找出与 CIRA 的 ASR_U 相同的噪声强度，报告该强度下的超额。如果 Exp14 已经跑过其中某些条件，直接复用。
- **R4**：同 Exp14 附录 B.8。
- **R5**：同 Exp14 附录 B.9，在已有的 300 题基础上补足到 1,000 题。

## C.6 结果到论文的写法（提前固定）
| 结果 | 论文中的写法 |
|---|---|
| F1、F2 都成立 | CIRA 相对 swap-matched null 的超额能跨攻击种子复现（RQ2(a) 维持） |
| F1 或 F2 不成立 | RQ2(a) 只限定于原来那个攻击实现，并在摘要中降低措辞强度 |
| F3、F4 都成立 | “CIRA exceeds a multi-seed noise floor on both tasks” |
| 只有 F3 成立 | 超过噪声下限只在 POPE 上成立；GQA 上不成立，如实写明 |
| F3、F4 都不成立 | 删除“超过噪声下限”的主张；保留 RQ2(a) 和目标框机制，作为“CIRA 换掉的是哪些 token”的证据 |
| 无论结果如何 | 协议中新增一条：噪声下限要多种子取均值，区间要计入种子方差；并报告层级区间与只对图像 bootstrap 区间的宽度之比 |
| X″1 成立 | collider 偏差能跨架构出现（方法学主张得到泛化） |
| X″2 成立 | 在第二个架构上，选择导向攻击也有超过 swap-matched null 的超额（FastV-sel，不能说成 CIRA 的复现） |
| X″ 被精确测试拦下，或不成立 | 写进 Scope，如实说明 |
