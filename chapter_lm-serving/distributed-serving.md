# 面向服务的张量并行与专家并行（Tensor and Expert Parallelism for Serving）
:label:`sec_lm_distributed_serving`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“13.7 Tensor and Expert Parallelism for Serving · T3 (T2 pair; T1 on committed logs)”）。
蓝图：docs/llm/blueprints/ch13_serving.md section 13.4。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 对解码（decode）而言，张量并行（tensor parallelism）用每块图形处理器（graphics processing unit, GPU）的字节去换每一层上一次集合通信的延迟，专家并行（expert parallelism）则让每个请求的缓存留在本地，同时汇集专家所看到的批量，因此两种布局在批量与负载的不同区间获胜。
**开篇：** 读者有一个 300 亿参数的混合模型，其 61 GB 权重放不进一块 40 GB GPU。开篇单元仅从配置与数据手册打印：一个 8 GPU 节点在五种布局下持有什么（副本、度数 2、4 与 8 的张量并行组，以及专家铺到 8 上的数据并行注意力）：每 GPU 权重、每词元（token）每 GPU 缓存字节、总缓存词元；第一种布局放不下，其余在缓存容量上相差约五倍，8 路张量切分把每一个键值头存两遍。问题是哪一种布局最好地服务一种工作负载，以及如何在不把它们都试一遍的情况下知道；收尾问题是预填充（prefill）与解码是否应当共享一种布局。
**要教的内容：**
- 为何服务不同于训练：没有反向传播、没有优化器状态、消息很小（一步解码搬 `b × d` 个激活），目标是一个延迟百分位，因此集合通信的延迟 `α` 与其带宽同样要紧；一个 48 层模型的一步解码有 96 次全归约（allreduce）或全对全（all-to-all）。
- 面向解码的张量并行：每层两次全归约、每秩与合计的字节、度数超过键值头数时的键值头复制、专家宽度被八路切开时低效的专家瓦片，以及为何度数留在快链路域之内。
- 带数据并行注意力的专家并行：每个秩拥有请求、它们的缓存以及复制的注意力权重，并共享专家；作为带目的地去重的全对全的分发与合并；专家所看到的汇集批量；空闲秩上的空步。
- 混合模型的解码悖论：在中等批量下几乎每一个专家都被碰到，因此权重访存接近整个模型；每专家词元对照脊点（约每步 `ridge × E/k` 个词元），这正是宽专家并行存在的原因；负载不均衡（落后者因子）与热门专家复制（EPLB）；真实文本上记录的路由作为唯一诚实的输入。
- 每种布局的容量（权重、复制的键值头、缓存词元），以及从布局与链路表预测步时的拟合混合步时模型；生产形式（跨节点的宽专家并行、DeepEP 计算核（kernel））作为公式所延伸到的案例研究。
**推导：** 流量与不同专家。在度数 `t` 的张量并行下，每个秩每词元每层发送 `8 d (t − 1)/t` 字节（两次 `n d` 个元素的环全归约）；在度数 `e`、`E` 个专家、top-`k` 的专家并行下，期望远程目的地数是 `(e − 1)(1 − C(E − E/e, k)/C(E, k))`，因此一个词元每层发送 `2(e − 1)p × 2d` 字节；一步 `n` 个词元碰到 `E(1 − (1 − k/E)^n)` 个专家；`e` 个秩中最忙的一个大约承担均值负载的 `1 + z_e √((e − 1)/(nk))` 倍。最小情形：`d = 2048`、`t = 8` 给出每秩 14,336 字节、合计 114,688；`E = 128`、`k = 8`、`e = 8` 给出 4.67 个远程目的地以及每词元每层约 38 KB，比张量切分少三倍；`n = 16` 碰到 128 个专家中的 82 个；在 A100 上，专家在每步约 3,210 个词元时到达脊点。
**笔记本：**
1. 问题：Qwen3-30B-A3B 在一个节点上，张量并行与专家并行的交叉点在哪里，拟合的步时模型能否预测它们？T3：一个 8 GPU 的 A100 40 GB 节点、vLLM、`--max-model-len 8192`、关掉前缀缓存、预算 2,048 的分块预填充、用 `nvidia-smi topo -m` 记录的链路拓扑。
2. 预测单元，在加载日志之前写好并提交：由推导与拟合模型得到低负载与高负载下布局的预测排序。
3. 扫过的布局：四个 2 路张量并行副本、一个 8 路张量组，以及带专家并行的 8 路数据并行注意力；4 路张量对为容量线与空闲探针启动一次；单副本布局打印为不可行。工作负载：输出裁到 256 的 Azure 对话轨迹；闭环探针求饱和，然后开环负载取其 0.3 到 1.3，60 秒加排空，一个重复的中间负载；目标从空闲探针缩放。
4. 用 Transformers 跨节点记录一次路由统计（`lm-moe-routing-qwen3-30b-a3b`：4,096 个本书语料词元与 4,096 个 FineWeb-Edu 词元上每词元每层的 top-8 专家 id）：每步不同专家、带与不带复制最热专家的落后者因子。
5. 在已提交日志上的分析（T0）：每布局曲线、三种目标尺度下每 GPU 有效吞吐、每个引擎报告的容量对照预测、预测打分，以及在共置行上校准的混合步时模型。
6. T2 对（两块带 NVLink 桥的 A100）：Qwen3-1.7B 作为两个副本对照一个 2 路张量组、四个负载、从桥的全归约行预测的张量惩罚；在对上记录 Qwen3-30B-A3B 的路由统计（bf16 下 61 GB，其层拆到两块卡上），用于 `E = 128` 的落后者核对，使该核对无需节点即可运行。T1：已提交日志与已提交路由上的分析单元，不加载混合专家（mixture of experts, MoE）。
7. 能经受噪声的主张：在低负载与小批量下，若全归约延迟足够小，8 路张量组的每词元时间最低，副本最高（测得；一次重复运行给出散布）；过了某一负载，专家并行布局在每 GPU 有效吞吐上超过张量组，因为它汇集批量、拥有最大缓存并搬更少数据，除非落后者因子与全对全延迟抹掉增益（在 8 GPU 与 128 专家下符号确实不确定，两种结果都报告）；预测打分按布局报告对或错并给出原因。
8. 复用部件：`d2l.a2a_bytes`（6.6）以及 6.3 的张量并行结构重述；经由 `d2l.fit_alpha_beta` 的 `d2l.ServingModel` 与硬件章的 `alpha_beta.json` 行（5.5 与 5.6）；用于扫描脚本的 `d2l.launch`（6.1）；`d2l.ServeStepModel`（13.2）；`d2l.load_trace`、`d2l.replay`、`d2l.goodput`（13.1）；`d2l.config_memory`（1.1）。
**图：** `fig_lm_dist_layouts`（副本、一个张量组、带专家并行的数据并行注意力，画在一个节点的链路上）；（图）按布局的尾每词元时间与每 GPU 有效吞吐对照每 GPU 达到的每秒词元，带预测与报告的容量柱；（图）落后者因子对照每步词元，理论与记录路由，带与不带热门专家复制。
**重述 / 前向：** `sec_moe`（路由器、top-`k`、细粒度与共享专家；均衡损失不再重教）；`sec_multi_gpu`（`eq_ring_traffic`、alpha-beta 模型）；6.3 的列并行与行并行结构以及 6.6 的分发与合并（各一句）；`subsec_hw-interconnects` 与硬件章的机架域（为何张量度数留在快域之内）；`subsec_hw-two-workloads`。前向：13.8。
**练习：** 6 到 8。核对：为何 Qwen3-30B-A3B 的每 GPU 缓存在 8 路与 4 路张量并行下相同，以及每种布局的总容量。推导：`E = 128` 与 `E = 256` 时期望不同专家数，以及 95% 被碰到的批量。推导：节点受限路由下的分发量（每词元至多 `e` 个秩中的 `M` 个）对照不受限情形。测量：张量交叉：批量 1 到 256、度数 2、4、8 的步时，8 路不再最快的批量，先预测。测量：记录路由上每层的落后者因子，以及复制两个最热专家之后。开放：一个计入空闲数据并行秩的空步以及专家瓦片低效的成本模型，对照测量重新排序。
**作者笔记：** “更多 GPU、更低延迟”只在集合通信延迟相对该步仍小时成立；小批量下成本是延迟而不是带宽。张量度数高于键值头数会复制缓存（这里是 4 个头）。在吞吐–延迟平面上，或在每种布局各自饱和的相等占比上比较布局；相等提供负载会藏起交叉点。混合模型的解码步在中等批量下并不是“30 亿参数那么便宜”。用均匀路由做落后者分析会低估不均衡；记录的路由是输入，结论针对其两个文本域陈述。数据并行注意力秩即使没有请求也一起迈步（空批量）。只有一个节点：跨节点专家并行与网络用硬件章的行建模而不测量；LMSYS 与 DeepSeek 的撰文读作同一套公式在 96 块及以上 GPU 上的案例研究，不复现。T3 计划约 85 到 100 分钟（启动 3.5 分钟、探针 1.5、五个负载各 1.25、一次重复，按布局）并由一次干跑校准；若超过 2 小时，每布局丢掉一个负载。vLLM 的专家并行与数据并行旗标在钉住版本上核实；任何已陈述主张都不需要 SGLang，并从节点运行中裁掉。A100 没有 FP8 张量核：只用 BF16（FP8 检查点会经由 Marlin 一类计算核做仅权重运行并改变屋顶线）。若缺一条链路行，一次 3 分钟的 `torch.distributed` 微基准用 `d2l.fit_alpha_beta` 重新拟合。T2 对与模拟器路径是 `TIER` 下的同一套代码；构建主机没有可用的点对点，因此那里不做多 GPU 运行，笔记本这样说。不要重教：混合层、环全归约、6.3 与 6.6 的机制。库新增：`d2l.tp_ep_traffic`、`d2l.moe_routing_stats`、`d2l.expected_distinct_experts`、`d2l.MoEServeStepModel`（13.2 拟合模型的子类，其权重读取项计数不同专家）、`ServeStepModel.with_tp(t, link)`；工件 `lm-serving-t3-logs`（布局行）、`lm-serving-t2pair-logs`（张量行）、`lm-moe-routing-qwen3-30b-a3b`（节点运行）与 `lm-moe-routing-qwen3-30b-a3b-t2`（对运行）、校准后的模型 JSON、干跑校准。蓝图 ch13 13.4 有推导 D1（流量）、D2（不同专家、落后者）、D4（每布局容量），带编号步骤与核对单元、试点算术（重算；非权威）、T3 步骤与风险；其分离部分（D3、B 部分）属于 13.8。
**来源：**
- 论文：[Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102)（分片解码的解析处理）；[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)（生产中预填充 EP32 与解码 EP320，案例研究）；[MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism](https://arxiv.org/abs/2504.02263)（注意力与专家放在分开的 GPU 组上，只差一处的近亲）；[Mooncake](https://arxiv.org/abs/2407.00079)（节点规模服务语境）。
- 代码与文档：[EPLB](https://github.com/deepseek-ai/EPLB)（已部署的专家并行负载均衡器，落后者单元所模仿的复制）；[DeepEP](https://github.com/deepseek-ai/DeepEP)（分发与合并计算核，只读）；vLLM，[Expert Parallel Deployment](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment.html)（钉住版本上带专家并行的数据并行注意力）；DeepSeek，[DeepSeek-V3/R1 Inference System Overview](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)（生产部署及其数字）。
- 课程、教程与博客：LMSYS，[Deploying DeepSeek with PD Disaggregation and Large-Scale Expert Parallelism](https://lmsys.org/blog/2025-05-05-large-scale-ep/)（生产论证）；[How To Scale Your Model, All About Transformer Inference](https://jax-ml.github.io/scaling-book/inference/)（分片解码代数）；[CMU 11-868](https://llmsystem.github.io/llmsystem2026spring/)（混合专家与服务讲义）。
-->
