# 服务系统（Serving Systems）
:label:`chap_lm_serving`

读者已经有 :numref:`sec_lm_fast_decoder` 的解码器（decoder），它在接近带宽界处回答一个请求。一项服务从不会只看到一个请求：它看到的是到达过程（arrival process）、提示（prompt）与输出长度的混合、延迟契约（latency contract），以及一百个各自在等待的用户。本章构建服务引擎（serving engine）内部的机制，每一个都带有测试可核对的不变量（invariant），以及对照参考服务器（reference server）的测量，从服务所做的契约一直到把一个模型铺到一个节点上的布局。

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“Chapter 13 Serving Systems”）。
蓝图：docs/llm/blueprints/ch13_serving.md。
计划是规格说明，不是书的正文；本章写完后，这条注释会被替换。

**标签：** `chap_lm_serving`（9 节；T1 到 T3，每一节 T3 都有一对 T2 的现场缩减，以及一条基于已提交日志的 T1 路径）。
**钩子：** 读者已经有 12.1 的解码器，它在接近带宽界处回答一个请求。一项服务从不会只看到一个请求：它看到的是到达过程、提示与输出长度的混合、延迟契约，以及一百个各自在等待的用户。本章构建服务引擎内部的机制，每一个都带有测试可核对的不变量，以及对照参考服务器的测量，从服务所做的契约一直到把一个模型铺到一个节点上的布局。
**路线：** 服务器承诺什么，延迟曲线又在何处上翘（13.1）？按迭代调度如何让图形处理器（graphics processing unit, GPU）保持满载，同时一条长提示又不拖住其余所有人（13.2）？缓存内存如何停止碎片化，从而使批量（batch）由真实词元（token）而不是预留词元界定（13.3）？两个请求何时可以共享一个前缀的缓存，哪些工作负载共享得最多（13.4）？过载时，服务器服务谁、丢弃谁、暂停谁（13.5）？缓存长过一块 GPU 之后住在哪里，一个请求又如何在副本之间找到自己的前缀（13.6）？稠密模型与混合模型如何切到一个节点的各块 GPU 上（13.7）？为何预填充（prefill）与解码（decode）被分到各自的池，把缓存从一池搬到另一池又付出什么（13.8）？如何从一个基座模型服务许多微调变体（13.9）？
**范围之外：** 作为用户运行 vLLM、SGLang、llama.cpp 或 Ollama、它们的旗标、客户端契约以及引擎全景，仍留在 `sec_model_serving`（`subsec_model-serving-contract`、`subsec_model-serving-local`、`tab_serving_workloads`）；本章链接它们并对照它们测量。租用价格与每实例小时成本是 `sec_cloud_instances`；每词元成本算术与吞吐–交互前沿属于硬件章（5.3 与 5.8），并在这里重述。训练并行是第 6 章；本章只为解码重访张量并行与专家并行。计算核（kernel）是第 12 章。强化学习训练内部的展开引擎是 8.5；13.4 与 13.8 重述服务给它们什么。
**作者笔记：** 13.1 到 13.6 与 13.9 的引擎围绕 Qwen3-0.6B，经由 12.1 的 `d2l.FastGenerator` 建在本书自己的代码上（槽、`pos` 与 `kv_len`、`KVCache` 协议、带逐行位置的 `forward`）；13.2 加上 `d2l.RaggedLM`（在同一套槽与权重上的扁平词元前向），13.3 用 `d2l.PagedKV` 替换槽存储，13.4 加上 `d2l.RadixCache`，13.5 给 `d2l.ContinuousScheduler` 加上策略，13.6 加上主机层，模型代码一概不动。Qwen3-30B-A3B 是 13.7 与 13.8 的节点规模模型（BF16 下 61 GB，放不进一块 40 GB 的 A100，因此最小可行张量并行度数是 2）；Qwen3-1.7B 与 Qwen3-0.6B 是 T2 对的替身。参考服务器是钉住版本的 vLLM 与 SGLang，装在分开的虚拟环境里（它们的 torch 钉版本彼此不同，也不同于本书），只经由 `d2l.OpenAIServer` 走 HTTP 到达；`LIVE_VLLM=False` 回放已提交曲线。每一次延迟–吞吐实验都报告一条完整曲线，至少六个提供负载夹住饱和，至少三个到达随机种子，并在同一随机种子与同一批请求上配对两个系统；从不从单个工作点主张。轨迹：Azure 2023 与 2024 的大语言模型推理轨迹（CC-BY）、BurstGPT（提交任何摘录之前先读其仓库许可证）、Mooncake FAST'25 轨迹（对话、工具与智能体、合成；带 13.4 与 13.6 使用的块哈希 id），以及仅 ShareGPT 词元长度；提示是用 Qwen3 分词器（tokenizer）分词的本书语料的带种子窗口，因此词元计数精确。步时模型是 `d2l.ServeStepModel`（13.2；拟合的 `P_eff`、`β_eff`、`t_ovh`），不同于硬件章的解析 `d2l.ServingModel`；`d2l.SimExecutor` 把它插进同一调度器，使每一项策略都能在中央处理器（central processing unit, CPU）上扫过，并在三个现场负载上以所述误差验证。本章托管作业 A10（`sec_lm_a10`，在 13.3）：一个带分页键值、连续批处理、前缀缓存以及可选推测解码的推理引擎，按分配器不变量、精确 logit、12.3 的 `det_mode` 下的批量不变性、与预言机相等的命中率，以及固定轨迹上的吞吐与尾延迟目标评分；其钩子来自 12.1 到 12.4，其各部分对应 13.2、13.3、13.4 与 13.5。相对蓝图改过的共享名的所有者：`d2l.det_mode` 属于 12.3；`d2l.ReplicaRouter` 与 `d2l.kv_transfer_time` 属于 13.6；`d2l.ClusterSim`、`d2l.ServePool` 与 `d2l.handoff_kv` 属于 13.8；`d2l.tp_ep_traffic`、`d2l.moe_routing_stats`、`d2l.expected_distinct_experts` 与 `d2l.MoEServeStepModel` 属于 13.7；`d2l.swap_blocks`、`d2l.VirtualTokenCounter` 属于 13.5；`d2l.TieredKV` 属于 13.6。对硬件章与并行章的交叉引用使用其第二遍编号（5.3 步时模型、5.4 内存与存储层、5.5 与 5.6 链路成本、5.6 机架域、5.8 每词元成本、6.3 张量并行、6.6 专家并行）。本章共有的陷阱：平均数藏起尾部（始终用带区间的百分位）；闭环客户端从不使服务器过载（开环、打算发送的时刻、不要协调遗漏）；引擎在流式粒度与 `ignore_eos` 处理上不同，因此比较每秒词元之前必须强制输出长度相等；vLLM V1 默认打开前缀缓存，凡提示本意不重复之处必须关掉；最先的请求支付图捕获与自动调优（丢弃并计数预热）。
**教学来源：**
- [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](https://blog.vllm.ai/2025/09/05/anatomy-of-vllm.html)：V1 架构的引擎循环、调度器、键值缓存管理器与块池；在 13.2 之前阅读，其调度器镜像它的 `schedule()` 与 `update_from_output()` 划分。
- vLLM，[vLLM V1: A Major Upgrade to vLLM's Core Architecture](https://vllm.ai/blog/2025-01-27-v1-alpha-release)：把该步的 CPU 工作与 GPU 重叠的异步调度（13.2）。
- LMSYS，[Deploying DeepSeek with PD Disaggregation and Large-Scale Expert Parallelism](https://lmsys.org/blog/2025-05-05-large-scale-ep/) 与 DeepSeek，[DeepSeek-V3/R1 Inference System Overview](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)：宽专家并行与分离的生产论证（13.7、13.8），读作一个节点所约化到的目标架构。
- Harchol-Balter，[Performance Modeling and Design of Computer Systems](https://www.cs.cmu.edu/~harchol/PerformanceModeling/book.html)：Little 定律、Pollaczek–Khinchine 公式、开环对照闭环系统（13.1、13.5）。
- [ICML 2024 tutorial, Towards Efficient Generative LLM Serving](https://icml.cc/virtual/2024/tutorial/35229) 与 [EMNLP 2025 efficient inference tutorial](https://aclanthology.org/2025.emnlp-tutorials.1/)：从算法到系统的地图，以及用来交叉核对覆盖的第二套分类。
- [CMU 11-868 LLM Systems](https://llmsystem.github.io/llmsystem2026spring/)（用 Orca 与 SGLang 做服务、PagedAttention 与 vLLM、分离的预填充与解码、键值缓存存储）以及 [CMU 11-968 LLM Systems syllabus](https://www.cmu.edu/online/welcome/pdfs/11968-llm-systems-syllabus-f25.pdf)：服务主题清单及其作业风格。
- [UC Berkeley, Scalable AI](https://scalable-ai.eecs.berkeley.edu/)：其服务讲义（引擎、键值缓存管理、调度）以讲义深度覆盖 13.2 到 13.6。
- [vLLM documentation](https://docs.vllm.ai/) 与 [SGLang documentation](https://docs.sglang.io/)：按节引用的设计页（分页注意力、自动前缀缓存、混合键值缓存管理器、批量不变性、专家并行部署、分离预填充、HiCache、PD 分离），钉在所述版本。
- Alex Smola，[Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/)：权重与缓存状态的计算、带宽与容量界，以及 13.5 与 13.6 的拷贝对照重计算论证。
- [How To Scale Your Model, All About Transformer Inference](https://jax-ml.github.io/scaling-book/inference/)：13.7 的步时代数，带分片服务情形（JAX；只借用推导）。
**延伸阅读：** 无。
-->

```toc
:maxdepth: 2

serving-workloads
continuous-batching
paged-kv
prefix-caching
overload-scheduling
kv-stores
distributed-serving
disaggregation
multi-model-serving
```
