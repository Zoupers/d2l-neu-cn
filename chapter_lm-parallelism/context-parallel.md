# 上下文并行（Context Parallelism）
:label:`sec_lm_context_parallel`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“6.5 Context Parallelism · T3 (T1 gloo)”）。
蓝图：docs/llm/blueprints/ch06_parallelism.md section 6.5。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 一条序列的注意力（attention）可以拆到多块图形处理器（graphics processing unit, GPU）上，因为对键（key）的并集做 softmax 是部分结果的合并，因此每块 GPU 持有序列的一块，并把键和值（value）沿一个环传递。
**开篇：** 读者在一块 GPU 上实现了 `sec_attention-at-scale` 的分块精确注意力及其三个运行统计量。一个具体例子：一条 64k 词元（token）的序列穿过 Qwen3-8B，仅键和值在 bf16 下每层就是 9.4 GB，超过一块 GPU 为 36 层所允许的激活（activation）预算；把序列切成八块把一块放到每块 GPU 上，但每个查询（query）仍必须看见每一个键。开放问题：部分注意力结果如何合并且不改变答案，环每步花费什么，以及因果掩码（causal mask）如何被均衡。
**要教的内容：**
- 不相交键集上两个部分注意力结果由其输出与对数和指数（log-sum-exp）的合并，结合且交换并带单位元，对完全被掩码的行安全。
- 环形注意力（ring attention）：每个秩（rank）持有一块查询，并把其键值块传给邻居 c - 1 次，块到达时合并；反向只需要每个查询的输出与对数和指数，dK、dV 随来访块旅行；一步环移动什么，以及它何时藏到本地块的计算后面。
- 因果负载均衡：连续分片给最后一个秩 (2c-1)/c 倍的平均工作；之字形划分（zigzag partition）（秩 r 持有块 r 与 2c-1-r）使之相等。
- 变体及其字节：键和值的全收集（all-gather）（最简单，瞬时内存最大）、环（同样字节，c-1 步），以及把序列分片换成头分片的全到全（all-to-all）形式（Ulysses），字节小一个因子 (1 + d_q/d_kv)/c 并带头可整除约束；一段把上下文与张量并行（tensor parallelism）结合；位置、标签与文档掩码必须随分片旅行。
**推导：** 合并与重叠条件（蓝图 ch06 6.5 D1、D3）。以 lse_S = log sum_{j in S} exp(a_j) 且 o_S 为 S 上的归一化输出，并集的输出是 o = exp(lse_a - lse) o_a + exp(lse_b - lse) o_b，其中 lse = logaddexp(lse_a, lse_b)；与本书 (m, s, o) 形式的关系是 lse = m + log s。一步环重叠当且仅当本地块 4 (n/c)^2 d_q FLOPs 的计算至少与发送一块 2 (n/c) d_kv e 字节的键值块一样长，即当且仅当 n/c >= kappa eta F e d_kv / (2 beta d_q)，因果掩码下 kappa = 2；阈值取决于 GQA 比值（Qwen3-8B 比 MHA 低四倍）并且只取决于本地块长度。最小数值情形：两个秩、一个查询、两个键，float64 下 logit 为 900 与 901，按两种顺序合并并对照稠密 softmax，不安全版本在完全被掩码的行上返回 NaN。
**笔记本：**
1. 问题：从零实现的环形注意力是否在输出与全部三个梯度（gradient）上匹配稠密注意力，8 块 GPU 上的环、全收集与全到全变体是否按它们的字节计数与重叠条件所预测的随序列缩放？
2. 预言机（oracle）：2 到 4 个 gloo 秩上 float64 的 `d2l.ring_attention(q, k, v, group, causal=True, zigzag=True)` 对照稠密注意力：输出与 dq、dk、dv 在 1e-9 以内；logit 尺度 900 下的随机合并顺序；环、全收集与全到全变体的 `CommCounter` 字节在 c = 4 时精确等于公式。
3. 均衡单元：c = 8 时连续与之字形划分下来自计数掩码的每秩工作（精确求和），然后节点上 64k 词元的测得每秩注意力时间。
4. T3：带库的 `context_parallel`（旋转方法全收集与全到全）以及从零环的 Qwen3-8B，在 8 块 GPU 上于 16k、32k 与 64k 词元，组合网格上做 FSDP，分块损失强制；每层 `comm_events` 字节对照公式；暴露份额对照 n/c 与预测的阶跃函数；128k 词元只是预测（c = 8 时放不进 40 GB）。
5. 缩减的 T1 配置：2 到 4 个 gloo 秩，float64，序列 512，隐藏 64，8 个查询头与 4 个键值头；跳过计时单元。
6. 能经受噪声的主张：从零环在所述容差下匹配稠密注意力；之字形划分去掉每秩不平衡；当 n/c 落到预测阈值以下、因子在 1.5 以内时出现暴露通信；全到全变体按预测因子比环移动更少字节，并需要头可整除。
**图：** `fig_lm_par_cp_ring`（八个秩沿环传递键值块并合并；反向中 dK 与 dV 随块同行）；`fig_lm_par_cp_zigzag`（连续与之字形划分下的因果掩码，每秩工作着色）；`fig_lm_par_cp_scaling`（图：三种变体的步时与暴露份额对照序列长度）。
**重述 / 前向：** `eq_online-softmax` 与 `fig_online-softmax`（运行统计量；合并是它们的两块形式，重述而不再推导）；`subsec_kv-head-sharing`（GQA 头计数）；`sec_positional-information`（位置必须是全局的）；`sec_attention-scoring-functions` 的文档掩码（掩码随分片旅行）；4.5 拥有长上下文质量。前向：6.7。
**练习：** 6 到 8。推导环反向的字节以及 dK、dV 的额外一跳（推导）；推导 MHA 与 GQA 4:1 下 Ulysses 对照环的字节比（推导）；在 32k 词元测量全收集变体对照环的瞬时键值内存（测量）；在带打包序列的文档掩码下测量 c = 8 的每秩时间（测量）；核对分片之后再移动标签会在分片边界给出错误目标（核对）；开放：同一块上上下文并行与张量并行结合，每 GPU 的字节与内存。
**作者笔记：** 陷阱（蓝图 6.5）：完全被掩码的行上 `exp(-inf - -inf)` 是 NaN，用 `where(lse_new == -inf, 0, exp(lse_i - lse_new))`；连续因果分片；位置 id 未随词元分片（错误的 RoPE）；分片之后再移动标签；文档掩码与位置重置必须随分片旅行；参数在 CP 秩之间复制，需要组合网格归约；小 n/c 下带 MHA 的环暴露通信；只按内存评判 CP，因为在中等 n 下它可以慢于 FSDP 加 TP。风险：PyTorch CP API 是实验性的，`set_rotate_method` 住在私有模块（退路：全收集与全到全变体作为自己的代码，环仅当钉住版本暴露它时经库；从零环仍核验正确性）；偏移因果掩码因 SDPA 后端而异（退路：带基于位置的 `mask_mod` 的 FlexAttention）；128k 词元超过 40 GB（序列上限 64k，退路 32k）；A100 只跑 FlashAttention-2。导出：`d2l.merge_partial_attention`、`d2l.zigzag_split`、`d2l.zigzag_gather`、`d2l.ring_attention`（记载为预言机，不是快路径，GPU 上至多 16k 词元）、`d2l.cp_costs`。不要重教单设备在线 softmax、GQA、RoPE、文档掩码。细节：蓝图 ch06 6.5（D1 到 D5、变体、风险）。Striped Attention 的划分在之字形旁边用一句点名：同一目标，不同分块。
**来源：**
- 论文：[Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889)（环）；[Striped Attention: Faster Ring Attention for Causal Transformers](https://arxiv.org/abs/2311.09431)（用条带做因果负载均衡）；[DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models](https://arxiv.org/abs/2309.14509)（全到全变体）；[The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)（生产中的之字形划分与全收集 CP）；[FlashAttention-2](https://arxiv.org/abs/2307.08691)（反向对 O 与 lse 的依赖）。
- 代码与文档：[DTensor: context_parallel](https://docs.pytorch.org/docs/stable/distributed.tensor.html#torch.distributed.tensor.experimental.context_parallel)（钉住版本上的库 API）；[TorchTitan](https://github.com/pytorch/torchtitan)（生产运行中的 CP）；[flash-attention](https://github.com/Dao-AILab/flash-attention)（本地块背后的计算核（kernel））。
- 课程、教程与博客：[Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)（CP 图与之字形）；[Scaling Book: sharding](https://jax-ml.github.io/scaling-book/sharding/)（序列分片下的注意力）；[Megatron Core developer guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/index.html)（CP 旋钮）。
-->
