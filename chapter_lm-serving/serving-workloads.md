# 工作负载与服务目标（Workloads and Service Objectives）
:label:`sec_lm_serving_workloads`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“13.1 Workloads and Service Objectives · T1”）。
蓝图：docs/llm/blueprints/ch13_serving.md section 13.1。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 服务系统按它在延迟契约（latency contract）内每秒服务多少请求来评判，而排队模型在图形处理器（graphics processing unit, GPU）变忙之前很久，就能预测延迟曲线在何处上翘。
**开篇：** 读者向 12.1 的解码器（decoder）发送两个请求，第二个在等待；有十个客户端时，等待占主导。开篇单元把同样的 200 个请求对照同一台 vLLM 服务器回放三次（一次一个、32 个客户端的闭环、按轨迹到达率的开环），并为一台服务器打印三个不同的“性能数字”。问题是服务应当承诺哪一个数字，收尾问题是如何把拐点留在远处。
**要教的内容：**
- 一个请求经历什么：到达、排队、预填充（prefill）、第一个词元（token）、解码（decode）步、最后一个词元；首词元时间（time to first token）、每输出词元时间（time per output token）、词元间延迟（inter-token latency）、端到端延迟（end-to-end latency）、吞吐量（throughput）；客户端观察到的时间戳对照服务器测得的时间戳；作为一对上限的服务目标（service objective），以及有效吞吐（goodput）——至少 90% 的请求同时满足两者的速率（用一段从 `sec_model_serving` 的度量重述）。
- 工作负载：到达过程（泊松、带变异系数的 Gamma 更新、保持突发性的轨迹驱动与重缩放轨迹）、来自真实轨迹的提示与输出长度分布（对话对照代码对照智能体）、作为决定哪一种机制要紧的数字的预填充对解码词元比；开环对照闭环以及协调遗漏（coordinated omission）。
- 一个负载生成器：带打算发送时刻的开环异步回放、逐词元的流式时间戳、界定客户端开销的空服务器，以及对照引擎自己的基准工具的交叉核对。
- Little 定律与第一个排队模型：单服务器的平均等待、批量服务器的组批等待与完成屏障，以及一个负载相关的迭代级批处理生灭模型，其容量随批量增长直到脊点（ridge point）。
- 每词元的能量与成本：扫描期间 GPU 的功率、每输出词元焦耳随负载下降直到拐点，以及从硬件章重述并链接到 `sec_cloud_instances` 的每百万词元成本；一段关于导出图的文字（编译后的一步就是引擎回放的东西；`torch.export`、ONNX 与 TensorRT-LLM 作为导出路径），它偿还 comp-perf/further-reading.md:202。
**推导：** Little 定律 `L = λ W`（精确、无假设），然后从剩余寿命得到 Pollaczek–Khinchine 平均等待 `W_q = λ E[S²]/(2(1 − ρ))`，以及批量服务器扩展（服务时间是 `B` 个指数长度的最大值，约 `H_B E[S]`）。最小情形：`ρ = 0.8`、均值为一秒的指数服务给出四秒的平均等待，确定性服务把它减半。
**笔记本：**
1. 问题：在何种提供负载下，第 99 百分位首词元时间越过目标，对静态批处理以及对一台参考服务器，拐点是否落在排队模型所放的位置？Qwen3-0.6B；裁到提示至多 2,048、输出至多 128 个词元的 Azure 2023 对话轨迹；`d2l.StaticBatchServer(batch_size=8)` 经由 `FastGenerator` 放在 `d2l.serve_http` 后面，以及关掉前缀缓存并把内存封在 14 GiB 以下的 vLLM。
2. 工作负载单元：轨迹的长度直方图（`tab_lm_serve_traces`）、泊松对照同一平均速率下 Azure 轨迹的每十秒箱计数并带离散指数、闭环定律 `N = X(R + Z)`，以及一次 `queue_sim` 对协调遗漏的演示。
3. 排队核对：对指数、确定性与对数正态服务，模拟对照预测的平均等待对照 `ρ`；生灭模型对照迭代级批处理的离散事件模拟。
4. 扫描：由闭环探针得到每个系统的饱和速率；开环负载取 vLLM 饱和的 0.2 到 1.3 倍；30 秒到达加排空；三个随机种子（三个轨迹窗口）；目标从空闲测量缩放（`slo_ttft = max(0.25 s, 5 × idle)`、`slo_tpot = 3 × idle`），也在一半与两倍尺度报告；每行 `d2l.latency_report`；当 `nvidia-smi` 显示 GPU 上没有其他进程时，每次负载期间每 100 ms 采样 GPU 功率，否则能量列取自己提交工件。
5. 能经受噪声的主张：两个系统都有一段平坦区和一个靠近其预测容量的拐点（静态 `B/E[S_B]`；vLLM 是其测得最大值）；静态批处理在低负载下中位首词元时间更差（组批等待），并大约早 `E[max_B n]/E[n]` 饱和；过了拐点吞吐量仍高而有效吞吐崩溃；每输出词元焦耳随负载下降直到拐点，之后上升很少（测得）；在相等随机种子与负载下，两个系统之间的逐请求配对差，仅当区间排除零且超过种子散布时才陈述。
6. 复用部件：`d2l.FastGenerator`（12.1）；用于提示文本的 `d2l.book_corpus`（2.4）；`d2l.paired_bootstrap`（1.5）；`d2l.ServingModel` 与每词元成本算术（硬件章）。
**图：** `fig_lm_serve_timeline`（一个请求的各阶段，以及一批重叠请求，客户端对照服务器时钟）；（图）两个系统的第 50 与第 99 百分位首词元时间对照提供负载，带预测拐点、达到的吞吐量对照尾延迟曲线，以及有效吞吐对照提供负载；（图）每输出词元焦耳对照提供负载。
**重述 / 前向：** `sec_model_serving`（`tab_serving_workloads`、度量定义、客户端契约；链接，不吸收）；`subsec_kv-cache-prefill-decode`（预填充设定首词元时间，解码设定每词元时间）；`eq_hw_decode_bound`（目标从之缩放的空闲每词元时间）；硬件章的每百万词元成本与 `sec_cloud_instances`（价格）。前向：13.2。
**练习：** 6 到 8。核对：一次发布在同一负载下把吞吐量加倍并把尾延迟加倍；与两者都相容的两种机制，以及把它们分开的测量。核对：64 个闭环客户端、零思考时间、每秒 2,000 个输出词元、200 词元输出：平均延迟，再在 32 个客户端下，以及一个每秒 12 个请求的开环客户端看到什么。推导：用更新报酬得到剩余寿命 `E[S²]/(2E[S])`，以及确定性服务把指数等待减半。推导：负载相关模型的平坦区，以及批量上限被碰到 1% 时间的负载。测量：同一均值下变异系数 0.5 到 4 的 Gamma 到达，从 Kingman 近似预测尾部排序。测量：在运行中途让服务器停顿两秒，比较开环对照朴素闭环的尾延迟。开放：对代码与对话轨迹，在固定目标下搜索引擎的批量上限与词元预算以得到最佳有效吞吐，并说明该设定是否可迁移。
**作者笔记：** 用带区间的百分位，从不用均值。时间从打算发送的时刻起算（协调遗漏）。把引擎的流间隔设为一个词元并说明；强制 `ignore_eos` 与最小长度，使输出长度等于轨迹。丢弃并计数预热请求。在 13.1 与 13.2 保持 vLLM 的前缀缓存关闭（合成窗口不得重复）。把客户端与服务器钉到不同核上，并用空服务器界定客户端开销。目标从被测系统在零负载下的空闲测量缩放，从不从它在负载下的测量缩放。`StaticBatchServer` 每个词元驱动一次 `prefill` 与 `decode_step` 以便给每个词元打时间戳，因此其每步开销高于 `generate`，基线开销被测量并陈述。vLLM 与 SGLang 装在分开的环境；SGLang 的 CUDA 13 轮子可能无法在构建主机驱动上运行，此时它留在已提交的交叉核对里。轨迹许可证：Azure 是 CC-BY（署名）；提交任何摘录之前先读 BurstGPT 的许可证，回退只用长度；ShareGPT 内容从不再分发。能量：`nvidia-smi --query-gpu=power.draw` 按 GPU 归属功率，因此共享构建主机 GPU 上的同租户笔记本会污染它；只在槽独自占用时测量，否则使用已提交的 A100 运行；说明主机功率未计入。导出图一段点名路径后停下；用法是 `sec_model_serving`。不要重教：预填充对照解码、度量定义、四种引擎技术（13.2 到 13.4 与第 11 章教它们）。库新增：`d2l.ServeRequest`、`d2l.arrival_times`、`d2l.load_trace`、`d2l.ServeBackend`、`d2l.OpenAIServer`、`d2l.replay`、`d2l.latency_report`、`d2l.goodput`、`d2l.StaticBatchServer`、`d2l.serve_http`、`d2l.mg1_wait`、`d2l.queue_sim`、`d2l.gpu_power_log`；工件：轨迹摘录（`lm-trace-*`）、`lm-serving-curves-t1`、目标文件、引擎版本文件。蓝图 ch13 13.1 有度量表、轨迹表、带生灭链的推导 D1 到 D3、Azure 轨迹的试点统计（重算；非权威）以及练习草图。
**来源：**
- 论文：[DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://arxiv.org/abs/2401.09670)（有效吞吐与按阶段的目标）；[Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://arxiv.org/abs/2403.02310)（作为比较对象的吞吐–延迟曲线）；[BurstGPT: A Real-world Workload Dataset to Optimize LLM Serving Systems](https://arxiv.org/abs/2401.17644)（工作负载刻画、到达与长度模型）；[Splitwise: Efficient generative LLM inference using phase splitting](https://arxiv.org/abs/2311.18677)（Azure 2023 轨迹以及按阶段功率测量的来源）；[From Words to Watts: Benchmarking the Energy Costs of Large Language Model Inference](https://arxiv.org/abs/2310.03003)（每词元能量对照批量与模型大小）。
- 代码与文档：[Azure public dataset](https://github.com/Azure/AzurePublicDataset)（2023 与 2024 的大语言模型推理轨迹）；[Mooncake traces](https://github.com/kvcache-ai/Mooncake)（带块哈希 id 的 FAST'25 发布）；vLLM，[vllm bench serve](https://docs.vllm.ai/en/latest/cli/bench/serve/)（笔记本对照交叉核对的官方负载生成器）；[ML.ENERGY Leaderboard](https://ml.energy/leaderboard)（跨模型与引擎的每请求能量，为定向而读）。
- 课程、教程与博客：Harchol-Balter，[Performance Modeling and Design of Computer Systems](https://www.cs.cmu.edu/~harchol/PerformanceModeling/book.html)（排队结果）；[Inside vLLM](https://blog.vllm.ai/2025/09/05/anatomy-of-vllm.html)（引擎测量并暴露什么）；[CMU 11-968 syllabus](https://www.cmu.edu/online/welcome/pdfs/11968-llm-systems-syllabus-f25.pdf)（服务目标的框定）。
-->
