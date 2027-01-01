# 张量并行与序列并行（Tensor and Sequence Parallelism）
:label:`sec_lm_tensor_parallel`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“6.3 Tensor and Sequence Parallelism · T3 (T1 gloo)”）。
蓝图：docs/llm/blueprints/ch06_parallelism.md section 6.3。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 沿一个维度把权重（weight）矩阵拆到多块图形处理器（graphics processing unit, GPU）上，恰好花费恢复被拆分打断的依赖的那次集合通信（collective），而前向传播（forward pass）与反向传播（backward pass）的集合通信成共轭对（conjugate pair）出现。
**开篇：** 读者解过 `sec_sharding` 的练习 `ex_mgp-tensor`：多层感知机（multilayer perceptron）的第一个权重按列拆、第二个按行拆，一次全归约（all-reduce）求和，以及对照数据并行（data parallelism）的字节计数。一个具体例子：八块 GPU 上 Qwen3-8B 的注意力（attention）与多层感知机，每一层为激活（activation）付出四次全归约，而每块 GPU 上的计算缩小八倍；该层是否更快取决于链路，而不是取决于省下的内存。开放问题：哪些算子对使梯度（gradient）正确，哪些参数（parameter）需要额外归约，以及拆分应当在何处停止。
**要教的内容：**
- 列并行与行并行线性层、偏置（bias）只处理一次，以及作为导出规则的共轭算子 f（前向恒等，反向全归约）与 g（前向全归约，反向恒等），带删掉 f 的反向会使输入梯度恰好差非本秩项的反例。
- 按头的注意力：查询（query）头被拆分，键值（key–value）头在可被度数整除时拆分、否则复制，复制的梯度在副本组上求和；复制参数（归一化权重、QK 归一化）的规则用一句：当且仅当每个秩（rank）的损失（loss）经由计算的不同部分依赖该参数时做一次全归约。
- 序列并行（sequence parallelism）：全归约变成沿序列维的归约散射（reduce-scatter）与全收集（all-gather），归一化与暂退法（dropout）按词元（token）分片（sharding），字节相同而激活内存下降；作为库形式的 DTensor 放置（`ColwiseParallel`、`RowwiseParallel`、`SequenceParallel`、`loss_parallel`）。
- 每层字节对照每层 FLOPs、通信对照计算的比值，以及张量并行为何留在 NVLink 域内；张量并行除内存之外买到什么（更小的 logit、更小的权重读取、为重叠一步准备的更小全局批量）。
**推导：** 共轭算子与比值（蓝图 ch06 6.3 D1、D3）。对 Z = phi(X A) B，A 按列拆、B 按行拆，秩 i 计算 Z_i = phi(X A_i) B_i，前向求和是一次全归约 g，其反向是恒等，而 X 馈入每一支，因此对 X 的梯度是跨秩求和：f 的反向是一次全归约。每层每微批量（microbatch）每块 GPU 移动 8 ((t-1)/t) b s d e 线上字节（b s d 个元素的四次环形全归约）对照 6 b s P_L / t FLOPs，因此 rho_TP = (4/3)(t-1) d e eta F / (P_L beta)，与 b 和 s 无关。最小数值情形：Qwen3-8B 以 P_L 约 193M、d = 4,096、e = 2、t = 8、eta F = 200 TFLOP/s 以及 NVSwitch 行的 beta，给出单元打印并与 5.6 的 `axis_ratio` 比较的比值，同一 t 跨过慢二十倍的 NIC 把它乘以二十。
**笔记本：**
1. 问题：一个 Transformer 块的两路张量并行副本是否在输出与每一个梯度上匹配一个进程，Qwen3-8B 在 TP 2、4 与 8 的步时是否遵循该比值？
2. 预言机（oracle）：2 与 4 个 gloo 秩上 float64 的 `d2l.TPBlock.from_reference(block, group, sequence_parallel=False)` 对照参考块：输出与梯度相对误差在 1e-9 以内；对 f 与 g 的 `gradcheck`；反例单元；`CommCounter` 字节精确等于公式。
3. 序列并行：带归约散射与全收集形式的同一块、分片的归一化、每层 `saved_bytes` 对照逐项激活表。
4. T3：Qwen3-8B 的 TP 1、2、4、8，其余秩上做完全分片的数据并行（Fully Sharded Data Parallelism, FSDP），两种词元体制，每层 `comm_events` 字节对照公式（在 1% 以内），步时与暴露份额对照比值；带 `parallelize_module` 的 DTensor 运行作为库交叉核对。
5. 缩减的 T1 配置：gloo CPU 秩上 2 路与 4 路 TP，float64，隐藏 64、4 头、2 个键值头、序列 32 的 `d2l.TransformerBlock`；跳过计时单元。
6. 能经受噪声的主张：从零块在每一个度数上以所述容差匹配参考；测得每层字节等于公式；两个词元计数下的暴露份额在重复散布内一致，正如 b 与 s 无关所预测；暴露通信随度数增长。
**图：** `fig_lm_par_tp_fg`（列–行对周围的 f 与 g 算子，前向与反向箭头）；`fig_lm_par_tp_attention`（跨秩的头，键值头被复制或拆分）；`fig_lm_par_tp_scaling`（图：步时与暴露份额对照 TP 度数，预测与测得）。
**重述 / 前向：** `ex_mgp-tensor`（列–行拆分与字节计数，用一段回顾）；`sec_transformer-block`（`TransformerBlock`，带 `W_g`、`W_1`、`W_2` 的 `FeedForward`）；`subsec_kv-head-sharing`（GQA 头分组）；`sec_custom_layer`（`torch.autograd.Function`）；`sec_memory_precision`（每层激活内存）。前向：6.7。
**练习：** 7 到 9。推导带与不带序列并行以及带完全激活重计算的每层字节（推导）；推导 N = 512 块 GPU 且 t = 1、2、4、8 时重叠一步的最小全局批量（推导）；测量从零块的暴露份额随度数增长越过 15% 之处（测量）；测量 TP 与 TP 加 SP 块的激活字节对照逐项表（测量）；核对给复制的归一化权重的梯度加上一次全归约使它大 t 倍（核对）；开放：同一块上上下文并行（context parallelism）与张量并行结合（6.5 提供注意力一半）。
**作者笔记：** 陷阱（蓝图 6.3）：对梯度已经完整的复制参数做一次全归约使它大 t 倍；序列并行下忘记全归约；以不同方式拆分 `W_g` 与 `W_1`；词表（vocabulary）不能被 t 整除（填充）；用全矩阵标准差独立初始化的分片跨 t 不可复现（从一个随机种子初始化全矩阵再切片）；TP 区域中的暂退法需要每秩不同的流；“因为需要内存所以跨节点做 TP”而不检查比值。风险：本地形状下 Hugging Face 模块命名可能在钉住版本上打破 `parallelize_module`（退路：T3 运行用 TorchTitan 的 Qwen3 模型，HF 只用于形状）；异步 TP 需要 A100 构建上没有的对称内存（省略，把暴露份额陈述为上界）；`d2l.GQAAttention` 没有 QK 归一化而 Qwen3 有（从零块省略它，D2 的规则覆盖它，DTensor 运行包含它）；T3 的 BF16 容差在第一次运行之后设定，float64 容差不可谈判；跨节点预测依赖 5.6 的跨节点拟合。导出：`d2l.copy_to_tp`、`d2l.reduce_from_tp`、`d2l.ColumnParallelLinear`、`d2l.RowParallelLinear`、`d2l.TPBlock`、`d2l.tp_costs`。不要超出一段重教列–行拆分的结果、GQA、自动微分（autograd）函数。A6b 任务 1 到 3 从本节搭脚手架。细节：蓝图 ch06 6.3（D1 到 D5、单元 A 到 C、风险）。给出 Qwen3 的激活内存逐项，Megatron 常数（34 对照 10 + 24/t）用一句。
**来源：**
- 论文：[Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053)（列–行拆分与 f、g 对）；[Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)（序列并行与激活核算）；[Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473)（TP 为何留在节点内）。
- 代码与文档：[PyTorch tensor parallelism](https://docs.pytorch.org/docs/stable/distributed.tensor.parallel.html)（`parallelize_module`、放置）；[DTensor](https://docs.pytorch.org/docs/stable/distributed.tensor.html)（放置语义）；[Extending autograd](https://docs.pytorch.org/docs/stable/notes/extending.html)（自定义函数契约）；[Megatron-LM](https://github.com/NVIDIA/Megatron-LM)（生产层）。
- 课程、教程与博客：[Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)（TP 与 SP 图）；[Scaling Book: sharding](https://jax-ml.github.io/scaling-book/sharding/)（分片记号中的同一集合通信）；[Megatron Core developer guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/index.html)。
-->
