# 专家并行（Expert Parallelism）
:label:`sec_lm_expert_parallel`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“6.6 Expert Parallelism · T3 (T1 gloo; T2 pair profile)”）。
蓝图：docs/llm/blueprints/ch06_parallelism.md section 6.6。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 当专家（expert）住在不同设备上时，路由变成一次全到全（all-to-all），其代价由最忙的秩（rank）设定，而不是由平均设定。
**开篇：** 读者构建了 `sec_moe` 的混合专家（mixture of experts, MoE）层及其容量缓冲派发，并看见路由坍塌及其补救。一个具体例子：Qwen3-30B-A3B 的 128 个专家分到八块图形处理器（graphics processing unit, GPU）上，每设备十六个；每个词元（token）的 top-8 选择平均点名若干设备，因此每一层把大多数词元送走再带回来。开放问题：一层移动多少字节，路由偏斜时哪个秩设定该层的时间，以及跨节点改变什么。
**要教的内容：**
- 派发与合并作为前向中的两次全到全及其反向中的伴随（adjoint）；按目的地把词元副本分组的置换（permutation）（`d2l.dispatch_plan`，可在 CPU 上测试的纯函数）、每目的地计数与逆置换。
- 带静态缓冲的容量因子（无主机同步，丢弃溢出）对照带计数交换的无丢弃（dropless）执行（每层一次设备到主机同步）与分组矩阵乘；同步花费什么，填充花费什么。
- 梯度组：复制的参数（路由器（router）、注意力（attention）、归一化）在全部秩上归约，专家参数只在同一分片的副本上归约；按全局词元计数做损失（loss）归一化，使两组缩放相同。
- 偏斜：均匀多项路由下的秩负载比在现实词元计数下接近一，因此问题是偏斜而不是采样噪声；节点受限路由与每节点去重削减跨节点字节；把稠密前馈网络升格成专家并带再归一化门的保函数升格（upcycling）（带单元核对的练习）。
**推导：** 全到全字节与比值（蓝图 ch06 6.6 D1）。以每秩 n 个词元、top-k、隐藏大小 d、元素大小 e_b 以及均匀路由下 e 个专家并行秩，n k 份副本的 (e-1)/e 离开该秩，因此每秩每层每步的线上字节是 4 n k d e_b (e-1)/e（派发、合并及其伴随）；每词元专家计算对宽度 f 的 SwiGLU 专家是 18 k d f FLOPs，因此 rho_EP = (2 e_b / 9)((e-1)/e)(eta F / (f beta))，与 d 和 k 无关，细粒度专家（小 f）提高它。最小数值情形：d = 1,024、k = 2、e = 8、e_b = 2 给出每词元每层 4 x 2 x 1,024 x 2 x 7/8 = 14,336 字节，Qwen3-30B-A3B 以 f = 768 与 d = 2,048 对照 5.6 的 `axis_ratio` 打印。节点受限路由（D2）：E 个专家分到 N 个节点、k 个不同选择时，一个词元访问的不同节点的期望数是 N (1 - C(E - E/N, k) / C(E, k))，对 E = 256、k = 8 是 8 中的 5.29，对照无去重时的 7 份远端副本。
**笔记本：**
1. 问题：用 EP = 8 训练的小混合是否匹配一块 GPU 的损失，每层派发时间是否按最忙秩规则所预测的随秩负载比线性增长？
2. 预言机（oracle）：`d2l.EPMoE.from_reference(layer, group)` 在 4 个 gloo 秩上以 float64 分片 `sec_moe` 的 `MoELayer` 的专家；带两次归约的每参数梯度对照拼接词元上的单进程层；错误缩放变体恰好差因子 e；`CommCounter` 字节在均衡路由下等于公式。
3. T3：Qwen3 家族的 17 亿参数混合（16 层、64 专家、top-4，点名为本书自己的配置）用 EP = 8 训练 200 步对照一块 GPU：损失落在配对噪声带内；每层 `comm_events` 字节在 2% 以内。
4. 偏斜扫描：`d2l.sample_routing(n, E, k, skew)`，Zipf 偏斜 0、0.5、1、1.5、2，以及三种派发变体（每专家循环、分组矩阵乘、容量 1.25 的静态容量）；测得每层专家与全到全时间对照秩负载比（假设：在比值一处斜率线性，在 15% 以内）。
5. 真实路由器：在 T2 对上对固定 64k 词元样本给 Qwen3-30B-A3B 的路由器挂钩；每层专家频率提交到 `lm-qwen3-30b-a3b-expert-load`；测得剖面在连续与置换专家放置下的负载比。
6. 缩减的 T1 配置：2 到 4 个 gloo 秩，float64，8 个专家，top-2，隐藏 64，2 层；不计时。
7. 能经受噪声的主张：EP 运行的损失在带内匹配一块 GPU；派发时间线性跟踪最忙秩；无丢弃执行每层付出可见的主机同步，静态容量以丢弃词元为代价去掉它，函数比较单元展示这一点。
**图：** `fig_lm_par_ep_dispatch`（词元经两次全到全离开并返回一个秩，置换及其逆）；`fig_lm_par_ep_skew`（图：三种派发变体的层时间对照秩负载比）；`fig_lm_par_ep_nodes`（节点受限路由：跨节点的专家，去重发送）。
**重述 / 前向：** `eq_moe-layer` 与 `sec_moe`（路由、门控、均衡与容量因子练习，用一段连同其丢弃份额回顾）；`tab_moe-experts`（细粒度与共享专家）；`tab_collectives`（全到全）；6.3 对复制梯度的规则；5.5 的对分论证（专家并行需要交换机）。前向：13.7（跨节点的专家并行推理（inference））。
**练习：** 6 到 8。推导 E = 64 分到 4 个节点、M = 4 的节点受限路由下的跨节点字节（推导）；推导 Zipf 偏斜 1 下容量因子 1 的丢弃份额（推导）；在交叉专家计数处测量分组矩阵乘对照填充的批量乘积（测量）；用轨迹测量藏在 `.tolist()` 里的主机同步时间（测量）；核对带原始概率门的升格不保函数，而再归一化门保函数（核对）；开放：把 Qwen3-0.6B 的前馈网络升格成 8 个专家，并对照稠密模型继续预训练（pretraining）100 步。
**作者笔记：** 陷阱（蓝图 6.6）：藏在 `.tolist()` 或 `.item()` 里的每层主机同步；专家梯度在错误组上归约或缩放错误（D3）；容量丢弃静默改变函数，在信任吞吐量之前比较输出；基准中的均衡路由藏起已训练路由器的偏斜；只计全到全而忘记计数交换与排序；E 不能被 e 整除；带原始概率门控的升格；“EP 为正确性需要 NVLink”（它为速度需要它；节点的对分设定全到全）。风险：DeepEP 不能在 A100 上运行（其 README 要求 Hopper 或更新），因此它被描述为生产答案，主机同步补救用静态容量展示；`torch._grouped_mm` 是私有名，MegaBlocks 可能不可用（退路：每专家循环，交叉练习使用填充的 `bmm`）；这里没有多节点 MoE 运行（D2 由蒙特卡洛（Monte Carlo）与预测核对；6.7 的可选 EP = 16 运行提供一个测得点）；路由剖面取决于文本混合，工件记录这一点。导出：`d2l.dispatch_plan`、`d2l.EPMoE`、`d2l.sample_routing`、`d2l.a2a_bytes`（由 13.7 与 14.2 消费）、`d2l.ep_costs`；工件 `lm-qwen3-30b-a3b-expert-load`。不要重教路由、均衡、稠密对照 MoE 的比较。偿还 moe.md:116 与 :1136。细节：蓝图 ch06 6.6（D1 到 D6、偏斜扫描、风险）。17 亿混合从零训练以做损失相等核对；从 Qwen3-0.6B 升格仍是练习。
**来源：**
- 论文：[Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)（容量因子与专家放置）；[MegaBlocks: Efficient Sparse Training with Mixture-of-Experts](https://arxiv.org/abs/2211.15841)（带分组乘积的无丢弃执行）；[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)（训练系统中的节点受限路由）；[Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints](https://arxiv.org/abs/2212.05055)（升格练习）；[Insights into DeepSeek-V3](https://arxiv.org/abs/2505.09343)（宽专家并行向网络要什么）。
- 代码与文档：[DeepEP](https://github.com/deepseek-ai/DeepEP)（GPU 发起的派发与合并；描述，不在 A100 上运行）；[Megatron Core developer guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/index.html)（EP 与专家数据并行网格）；[PyTorch distributed](https://docs.pytorch.org/docs/stable/distributed.html)（带 split 大小的 `all_to_all_single`）。
- 课程、教程与博客：[Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)（EP 图）；[Scaling Book: sharding](https://jax-ml.github.io/scaling-book/sharding/)（专家分片与全到全）；[CMU 11-868 LLM Systems](https://llmsystem.github.io/llmsystem2026spring/)（MoE 讲义）。
-->
