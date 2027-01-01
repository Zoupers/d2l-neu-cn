# 分布式运行的性能分析与性能调试（Profiling and Performance Debugging of Distributed Runs）
:label:`sec_lm_distributed_profiling`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“6.8 Profiling and Performance Debugging of Distributed Runs · T3 (T1 one GPU and committed traces)”）。
蓝图：无（计划新增本节）。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 在分布式一步里，一块图形处理器（graphics processing unit, GPU）花在等待上的时间只有在每一个秩（rank）的时间线被一起阅读时才可见，而跨秩的关键路径（critical path）点名瓶颈。
**开篇：** 读者在 `subsec_perf-profiler` 中读过单 GPU 性能分析，爬过 `sec_fast_transformer` 的优化阶梯，而 6.7 留下一个残差：一种布局比其预测低十个模型浮点运算利用率（model FLOPs utilization, MFU）点。一个具体例子：八 GPU 的 FSDP 一步在损失（loss）上每步多一次 `.item()`，会丢掉可测份额的吞吐量，而仅秩 0 的轨迹什么也不说另外七个为何等待。开放问题：如何找出哪个秩、哪条流、哪个调用点丢掉了时间，而不用手读八条轨迹。
**要教的内容：**
- 多秩轨迹：每秩一条计算流、一条通信流、复制引擎与主机线程；带 CUDA 活动、形状与集合通信参数事件的 `torch.profiler`；Chrome 轨迹格式与查看器；由 6.1 的同步事件得到的跨秩时钟对齐。
- 分解：对每个秩，一步是计算、暴露通信，以及被分类为主机等待（启动队列为空）、计算核等待（一个计算核（kernel）在等另一条流或另一个秩）与其他的空闲时间；`d2l.trace_breakdown` 重新实现这一分类，并在一条已提交轨迹上对照 Holistic Trace Analysis 测试。
- 关键路径：秩在集合通信处等待最后到达者，因此集合通信之间的每秩计算时间点名落后者（straggler）；仅抖动（jitter）就让同步一步付出跨秩期望最大值的代价；一个持续落后者让每一个秩付出其超额；对每秩计算时间的稳健 z 分数检测器及其假阳性率。
- 分布式性能缺陷目录，每一项带其轨迹签名：一次主机同步（`.item()`、`.tolist()`、`nonzero`、动态形状）作为计算流上带主机侧同步的空隙；启动受限的小计算核作为忙碌的主机线程与空闲的 GPU；数据加载停顿作为步之前带加载器工作进程事件的空隙；未融合的优化器（optimizer）作为步末数千个微小计算核；暴露通信作为没有并发计算的集合通信计算核（错误的包装或预取）；不均匀工作（一个流水线阶段、一个偏斜的专家秩、一个连续上下文分片）作为一个秩更长的计算；通信计算核拖慢并发计算（5.7 的 SM 上的通道）；分配器抖动作为步期间的 `cudaMalloc` 与 `cudaFree`；热或功率节流作为 NVML 样本中下降的时钟（5.8）；性能分析开销本身，以及只对少数秩、少数步做性能分析的规则。
**推导：** 抖动税与落后者的代价（蓝图 ch06 6.8 D5）。同步一步取 max_r t_r；n 个秩上标准差为 sigma 的独立每秩噪声下，期望最大值约 mu + sigma sqrt(2 ln n)，一个超额为 s 的持续落后者每步让每一个秩付出 s。最小数值情形：n = 64 个秩且 sigma 为均值的 2%，仅抖动就给一步加上 2% x sqrt(2 ln 64) = 5.8%，16,384 个秩加上 8.8%；检测器在阈值 k 下对一个秩的每步假阳性概率是 1 - Phi(k)，对连续 c 次标志是 (1 - Phi(k))^c，在 k = 5、c = 5 时可忽略。
**笔记本：**
1. 问题：轨迹分解能否在八 GPU 的 FSDP 一步中找出四个注入的性能缺陷，并把各自花费的时间归因于它们，去掉它们是否在噪声内恢复基线（baseline）？
2. 模型与数据：12 层 Qwen3-8B 宽度形状上 6.2 的 FSDP 配方（6.9 的形状）、合成词元（token）、预热后全部 8 个秩上 5 个被分析的步；轨迹下采样到 3 步并提交（`lm-par-traces`）。
3. 每秩基线分解：计算、暴露通信、按类的空闲；集合通信之间的每秩计算时间与检测器输出（无标志）。
4. 四次注入，一次一个：损失上每步一次 `.item()`（主机同步）；零工作进程与 CPU 分词（tokenization）的加载器（数据停顿）；秩 3 上校准到一步 10% 的哑矩阵乘（落后者）；整个模型放进一个 FSDP 组（暴露通信）。对每一次：分解、预测类别、检测器标志。
5. 去除：基线在步时的 3 x MAD 内恢复；每个缺陷预测对照测得丢失时间的表。
6. 缩减的 T1 配置：两个单 GPU 缺陷（主机同步、数据停顿）注入一块 GPU 上参考模型的一步，带同一分解；两个多秩缺陷从已提交的八秩轨迹读取。
7. 能经受噪声的主张：每个缺陷丢失的时间落在其预测类别内，相差在 20% 以内；检测器标志秩 3 而不标志其他；一组包装按 6.2 阈值所预测的量提高暴露份额。
**图：** `fig_lm_par_multirank_trace`（八个秩、计算与通信流、一次等待最后秩的集合通信）；`fig_lm_par_bug_signatures`（一个秩时间线上并排的四个签名）；`fig_lm_par_breakdown`（图：每个注入缺陷按类别的时间，预测与测得）。
**重述 / 前向：** `subsec_perf-profiler`（阅读单 GPU 轨迹）；`sec_fast_transformer`（主机开销、融合、优化阶梯）；`sec_performance-further-reading` “Device Timers and System Profilers”（Nsight Systems 与 Compute，点名而不运行）；`tab_perf_regimes`；6.2 的 `exposed_comm`（推广到跨秩）。前向：6.10（持续落后者作为可靠性问题）。
**练习：** 6 到 8。在 sigma = 1% 下对 n = 8、1,024 与 16,384 推导抖动税（推导）；在每秒一步下对 k = 4 与 c = 3 推导检测器每小时的假阳性率（推导）；把性能分析开销测成被分析对照未被分析的步时（测量）；测量带与不带 `expandable_segments` 的分配器事件（测量）；核对 CUDA 图区域内的 `.item()` 不可能，并说明图改做什么（核对）；开放：你自己的 Chrome 轨迹空闲时间分类器，及其与 Holistic Trace Analysis 的一致。
**作者笔记：** Holistic Trace Analysis 是分解的参考实现（时间分解、空闲时间分类、通信重叠、落后者分析）；本书的 `d2l.trace_breakdown(traces) -> DataFrame` 在跨单元约四十行里重新实现三个空闲类，并在一条已提交轨迹上对照 HTA 输出测试（每类相差在 5% 以内是测试）。Perfetto 是查看器（仅链接）。`record_param_comms` 事件需要 CUDA 活动与 `record_shapes=True`；`profile_memory` 在规模上保持关闭；8 个秩与 5 步的轨迹达到数百兆字节，提交 gzip、下采样的文件。时钟对齐使用 6.1 的同步事件；跨节点的亚毫秒甘特图可能太粗，笔记本如此说明。落后者推导与 `d2l.StragglerDetector(window=50, k=5.0, consecutive=5)` 属于本节；6.10 导入检测器并用一句重述持续落后者。Nsight Systems 被点名为全进程性能分析器（CPU 线程、NCCL、计算核）而不运行（主机上可能没有）。不再教：屋顶线（roofline）、性能分析器基础、`torch.compile`、`sec_fast_transformer` 的优化阶梯。MegaScale 的诊断节与 FALCON 是落后者的生产参考；what-if 论文是“模拟去掉落后者并预测增益”的来源。导出：`d2l.trace_breakdown`、`d2l.critical_path`（集合通信之间的每秩计算以及每个集合通信的最后到达秩）、`d2l.StragglerDetector`；工件 `lm-par-traces`。细节：注入列表与分解类别在这里规定（没有蓝图节；蓝图 ch06 6.8 D5 与 6.2 的 `exposed_comm` 是输入）。本节作为 6.7 的诊断跟随它（6.7 的残差是动机）；第五次注入（未融合的优化器）是练习。
**来源：**
- 论文：[MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs](https://arxiv.org/abs/2402.15627)（生产中诊断落后者与慢主机，0.7% MFU 观察）；[FALCON: Pinpointing and Mitigating Stragglers for Large-Scale Hybrid-Parallel Training](https://arxiv.org/abs/2410.12588)（规模上的落后者检测与缓解）；[Understanding Stragglers in Large Model Training Using What-if Analysis](https://arxiv.org/abs/2505.05713)（落后者的 what-if 去除）；[PyTorch Distributed: Experiences on Accelerating Data Parallel Training](https://arxiv.org/abs/2006.15704)（重叠与分桶作为“暴露通信”的参考）。
- 代码与文档：[torch.profiler](https://docs.pytorch.org/docs/stable/profiler.html)（轨迹采集）；[Holistic Trace Analysis](https://github.com/facebookresearch/HolisticTraceAnalysis) 及其[文档](https://hta.readthedocs.io/)（这里重新实现的分解）；[Perfetto](https://ui.perfetto.dev/)（查看器）；[Nsight Systems](https://docs.nvidia.com/nsight-systems/)（点名）；[Understanding GPU memory](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html)（分配器事件）。
- 课程、教程与博客：[GPU MODE lectures](https://github.com/gpu-mode/lectures)（性能分析讲义）；Stas Bekman，[Machine Learning Engineering: debugging](https://github.com/stas00/ml-engineering/tree/master/debug)（性能调试实践）；[TorchTitan debugging notes](https://github.com/pytorch/torchtitan/blob/main/docs/debugging.md)（生产训练器中的性能分析标志）。
-->
