# Exp14 预注册附录 A2

- 性质：这是 `PREREG_exp14_v1.0.md` 和附录 A1 的补充，在任何跨模型 GPU 任务运行之前冻结。本附录**不新增确认性检验**。
- 背景：Gate 2A 确认 CIRA 官方仓库（commit 629b9d529406ec2079a3097e3012424dd4c20a75）只支持 LLaVA，按预注册 §5 止损，族 X 未执行。用户选择以下替代方案，原因是不想把一个自行适配的攻击称为 CIRA 的复现。

## A2.1 模型与输入

- InternVL3.5-8B，单 tile 448×448（`max_num=1`，不加 thumbnail），N=256 个视觉 token，网格 G=16。
- 先核实 repo id 存在，并记录 revision。
- 所有条件共用同一个预处理后的干净张量。
- 单元测试和 pilot 门槛与附录 A1 的 B.11 及原 Gate 2B/2C 相同：
  - 保留全部 token 时，logit 的 max|Δ| < 1e-2，并且 Yes/No 判定全部一致；
  - 网格映射测试中，≥ 90% 的 token 落在预期块内；
  - null 回归测试与原函数逐位一致；
  - pilot 集上 clean 准确率 ≥ 75%。
  - 任何一项不通过，X′ 就标记为 FAILED，并且不得为了通过而修改阈值。

## A2.2 剪枝器与 null

- FastV，K=2，保留 k = 64（即 25%）。
- Null：Uniform；Band 的半宽 h = ⌈32·256/576⌉ = 15，d > h 时放宽到 ⌈1.25d⌉；Spatial 为 4×4 块，每块 4×4 个 token。
- 每种 null 抽样 5 次，AA 和 AC 臂都算。

## A2.3 扰动（全部从同一个干净张量出发，用 float 张量冻结）

- **FastV-sel**（与论文中 OneVision 上的定义相同，见补件 S2）：
  - ε=4/255，20 步，步长 ε/4，均匀随机起点，带种子；
  - 最大化 (1/Q) Σ_q −log( Σ\_{t∈S_c,q} p̃^{L2}\_{q,t}(x) )。其中 S_c,q 是第 q 题在干净输入上的 FastV top-64 token；p̃ 是第 2 层最后一个 prompt token 对视觉 token 的注意力（各 head 取平均），并在视觉 token 上归一化；λ_pres = 0。
  - 梯度要穿过视觉编码器、projector 和 LLM 的前 3 层。显存不够时，可以逐题累加梯度，但目标函数不能改。
- **PGD-vis**：ε=4/255，10 步，步长 ε/4，目标为投影后视觉 token 的平均余弦距离。
- **Gaussian**：σ16 和 σ32，带种子，裁剪到 [0,1]。
- 冒烟测试：在 10 张 pilot 图上检查 L∞ ≤ ε + 1e-6、单张图耗时，并估计全量运行的总时长。

## A2.4 数据与指标

- 数据：POPE shared_300（1,800 题），prompt 规则与 LLaVA 流程一致。
- 每个条件报告：四格、E_F(U)、E_S(U)、三种 null 下的 Excess、ExcessAC 和 Interaction。
- 配对差：FastV-sel − σ32、PGD − σ32、FastV-sel − PGD。
- 条件对比 ΔE_S：真实剪枝和每种 null 各自在自身分层上计算，报告 draw 0 和五次抽样均值，条件为 FastV-sel 和 PGD-vis。
- C3：dm 和 −|m_prune| 的 AUROC。
- 统计约定与 v1.0 相同。**全部是探索性的，不做 Holm 校正，不写“通过”或“不通过”。**

## A2.5 结果到论文的写法（提前固定）

| **结果**                                                    | **论文中的写法**                                                                                               |
| --------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| Uniform 和 Band 在自身分层上的 ΔE_S 都 > 0                         | “The conditioned contrast is reproduced by random swaps on a second architecture”（探索性）                   |
| FastV-sel 的 Spatial 超额 > 0，且 FastV-sel − σ32 > 0（CI 不含 0） | “A selection-oriented attack shows excess beyond swap count and noise on InternVL3.5”（探索性；不能说成 CIRA 的复现） |
| 上一行不成立                                                    | 写进 Scope：在 InternVL3.5 上，没有检测到选择导向攻击的超额                                                                  |
| PGD − σ32 的 CI 不含 0                                       | 与 OneVision 的结果并列讨论（OneVision 上 PGD-vis 也超过了噪声下限）                                                        |

## A2.6 止损

- 只做这一个模型，不追加其他模型。
- 磁盘：权重约 17 GB。如果磁盘守卫判定放不下，就把 X′ 标记为 SKIPPED_DISK，继续执行队列里的其他任务。
