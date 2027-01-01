# 预填充与解码分离（Prefill and Decode Disaggregation）
:label:`sec_lm_disaggregation`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“13.8 Prefill and Decode Disaggregation · T3 (T2 pair; T1 on committed logs)”）。
蓝图：docs/llm/blueprints/ch13_serving.md section 13.4。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 预填充（prefill）与解码（decode）想要不同的批量大小、并行乃至硬件，因此给各自一池图形处理器（graphics processing unit, GPU）去掉它们的干扰并解开它们的布局，代价是把缓存从一池搬到另一池。
**开篇：** 读者有 13.2 的分块预填充，它给长提示造成的停顿设界，但仍把解码步花在提示词元（token）上；以及 13.7 的布局，它们是为解码选的。开篇单元对 Azure 代码轨迹（长提示、短输出）打印：每一个共置步花在预填充块上的时间占比，以及紧目标下的尾每词元时间，然后是预填充在两块 GPU、解码在六块上的同一测量。问题是分离买到什么、付出什么，收尾问题是一个已缓存前缀属于哪一池。
**要教的内容：**
- 两个论证：干扰（每一块提示都拉长每一步解码；13.2 停顿率的另一种形式）与资源耦合（预填充想要计算与高张量度数，解码想要缓存容量与大批量；一种布局对两者都不服务得好）；DistServe 带独立目标的池、Splitwise 的机器与快背板、Mooncake 以缓存为中心的调度器。
- 成本：搬缓存（`α + n k_KV/β_link`），当链路相对每词元预填充计算足够快时由逐层流水线藏起；8 块 GPU 上的池不均衡与整数粒度；权重存两遍，这缩小解码池的缓存；除非路由器恢复，否则失去前缀局部性（13.6）。
- 传输路径：经 NVLink 或 RDMA 的 GPU 到 GPU，带传输库（NIXL、Mooncake 的 Transfer Engine），对照经主机暂存的拷贝；引擎中的连接器；一个请求的交接在调度器里看起来像什么（`add(req, prefilled=True)`）。
- 容量的流体模型：共置稳态，每步 `b` 行解码与 `b n_in/m` 个预填充词元，对照按其目标所允许利用率运行的预填充池，以及受缓存或每词元时间目标限制的解码池；两个极限（目标下的计算受限，此时分离无法胜过共置；紧的每词元时间目标，此时它能）。
- 由轨迹得到的预填充对解码 GPU 比（提示与输出长度设定它），以及对带长输出的推理（reasoning）工作负载（解码池变大）与带重复前缀的智能体工作负载（缓存命中时预填充池缩小）改变什么。
**推导：** 暴露的传输与流体模型。带 `L` 层时，把第 `l` 层的传输流水线藏在第 `l + 1` 层的预填充后面，给出暴露时间 `τ_x + max(0, T_x − T_pre)`，其中 `τ_x = T_x/L`；当 `β_link ≥ k_KV P_eff/(2N)` 时传输被藏起（除 `τ_x` 外）（13.6 的界重述，现在按请求）。共置容量在最大可行 `b*` 处是 `λ_col = b*/(m t_s(b*, b* n_in/m))`；分离容量是整数拆分 `n_p + n_d = 8` 上的 `min(n_p ρ_max/τ_p, n_d b_d/(m t_dec(b_d)))`，每 GPU 有效吞吐为 `λ/8`。最小情形：Qwen3-30B-A3B 的一条 4,096 词元提示是 403 MB 缓存，在 A100 峰值的一半下约 0.14 s 完成预填充；NVLink 在不到一毫秒内搬完，100 Gb/s 网络 32 ms（被藏起），10 Gb/s 网络 0.32 s（暴露约 0.18 s）。
**笔记本：**
1. 问题：共置与分离服务在提示对输出比与目标松紧上的交叉点在哪里，流体模型能否预测它？T3：13.7 的节点、带经节点链路的 NIXL 传输的 vLLM；共置的四个 2 路张量并行副本，对照 1 预填充与 3 解码、2 与 2、3 与 1（全部 2 路组）；工作负载 Azure 对话与 Azure 代码；负载取饱和的 0.5 到 1.3，60 秒加排空；目标来自空闲探针；有效吞吐在三种目标尺度下离线重算。
2. 预测单元：流体模型与 `d2l.ClusterSim`（共置与三种拆分，每个副本是架在 `SimExecutor` 上的 13.2 调度器，并在测得链路上用 `kv_transfer_time`）在加载日志之前，产出提示对输出比与目标尺度上的交叉图。
3. T2 对：Qwen3-0.6B 在 `PagedKV` 上，带 13.2 的调度器，作为一块共置 GPU 对照一块预填充 GPU 与一块解码 GPU，交接经由 NVLink 桥的 `d2l.handoff_kv(via='p2p')`，再经由锁页内存的 `via='host'`；裁剪 Azure 代码轨迹上的四个负载；两条路径的暴露传输被测量。T1：`ClusterSim` 回放已提交的对行与链路行；只有共置一侧与经主机暂存的拷贝（两池在同一设备上）现场运行，笔记本说明在这套硬件上没有测量现场拆分。
4. 在已提交日志上的分析：每配置与工作负载的曲线；交叉图上的测得点；在共置行上校准的模型以所述误差预测分离行。
5. 能经受噪声的主张：当每词元时间目标紧且提示相对输出较长时（代码轨迹），分离胜过共置布局；当目标宽松或拆分不均衡时（对话轨迹），它输掉或打平，交叉点落在图所放之处，在模型所述误差之内（测得；每配置一次重复运行给出散布）；经 NVLink 的传输被藏起，其暴露成本只出现在经主机暂存的路径上（在对上测量）；8 GPU 上的增益可能很小或为负，交叉点而不是峰值比才是交付物。
6. 复用部件：`d2l.kv_transfer_time`、`d2l.ReplicaRouter`（13.6）；`d2l.ContinuousScheduler.add(req, prefilled=True)`、`d2l.ServeStepModel`、`d2l.SimExecutor`（13.2）；`d2l.PagedKV`（13.3）；`d2l.MoEServeStepModel` 与布局行（13.7）；`d2l.launch`（6.1）；硬件章的链路行。
**图：** `fig_lm_pd_pools`（一个请求穿过预填充池、链路与解码池，逐层传输与预填充重叠）；（图）两种工作负载上共置与三种拆分的尾首词元时间、尾每词元时间与每 GPU 有效吞吐对照提供负载；（图）带按赢家着色的测得点的交叉图。
**重述 / 前向：** `subsec_hw-two-workloads` 与硬件章的分开的池（5.3：预填充计算受限，解码带宽与容量受限，吞吐–交互前沿）；13.2 的停顿率；13.6 的重载界与路由器；13.7 的布局。前向：无。
**练习：** 6 到 8。核对：对 4,096 词元提示，逐层流水线传输在 NVLink、100 Gb/s 与 10 Gb/s 链路上是否被藏起。推导：由轨迹的平均提示与输出长度以及两池的步时得到预填充对解码 GPU 比。推导：共置无法被胜过的计算受限极限，以及它可以的每词元时间目标条件。测量：在交接玩具上把暂存拷贝节流以模拟 1 到 16 GB/s 的链路，定位拆分越过共置的带宽，对照推导的盈亏平衡。测量：固定解码池时，预填充池中 2 路对照 4 路张量并行下的首词元时间。开放：一个用于拆分系统的路由器，只在请求的前缀尚未缓存在某个解码副本中时把它送到预填充池（13.6），带节省的预填充以及 Mooncake 智能体摘录上的命中率。
**作者笔记：** 单一头条比（DistServe 的或 Mooncake 的）不可迁移；结果取决于目标与提示对输出比，正文教这张图。空闲时测得的传输藏起负载下链路上的排队；对运行在负载下测量。经主机暂存的拷贝慢于任何生产链路，这是 T2 对第二条路径的教学点，不得读成关于 NVLink 的陈述。两池都存权重会缩小解码池的缓存（一个 2 路组每 GPU 持有 30.5 GB 权重，在 `M = 36 × 10⁹` 字节下约 111,000 个缓存词元）；若引擎的预留留下太少，把 B 部分改到 4 路组并失去三路拆分比较，并说明。一个节点内 NVLink 上的 NIXL，以及引擎的连接器，必须在钉住版本上核实；回退是共享内存上的 UCX 或 SGLang 的分离模式。经由 `add(req, prefilled=True)` 的交接是调度器钩子；`PagedKV.adopt_prefix` 安装传来的块。推理（reasoning）与智能体工作负载用 Mooncake 轨迹统计讨论（长输出把比推向解码；重复前缀把比推向缓存），不用一次新运行。不要重教：预填充对照解码、链路成本、路由器。库新增：`d2l.ClusterSim(pools, link, router, seed)`、`d2l.ServePool`、`d2l.handoff_kv(src, dst, seq_id, via, stream)`；工件：`lm-serving-t3-logs` 的分离行、`lm-serving-t2pair-logs` 的交接行、交叉图。蓝图 ch13 13.4 有推导 D3（传输、流水线、带两个极限以及对照模拟器的 15% 核对的流体模型）、T3 B 部分步骤、缩减配置与风险。
**来源：**
- 论文：[DistServe](https://arxiv.org/abs/2401.09670)（分离论证与有效吞吐最优的池）；[Splitwise](https://arxiv.org/abs/2311.18677)（经快背板跨机器的阶段拆分）；[Mooncake](https://arxiv.org/abs/2407.00079)（生产规模的以缓存为中心的分离）；[MegaScale-Infer](https://arxiv.org/abs/2504.02263)（把注意力从专家分离，混合模型特有的近亲）。
- 代码与文档：[NIXL](https://github.com/ai-dynamo/nixl)（跨内存与存储类型的点对点缓存传输）；NVIDIA Dynamo，[Disaggregated Serving](https://docs.nvidia.com/dynamo/knowledge-base/concepts/system-architecture/disaggregated-serving)（生产系统的规划器与传输路径）；vLLM，[Disaggregated Prefilling](https://docs.vllm.ai/en/latest/features/disagg_prefill.html) 与 SGLang，[PD Disaggregation](https://docs.sglang.io/advanced_features/pd_disaggregation.html)（带 Mooncake 与 NIXL 后端的引擎模式）；[Mooncake](https://github.com/kvcache-ai/Mooncake)（Transfer Engine）。
- 课程、教程与博客：LMSYS，[Deploying DeepSeek with PD Disaggregation and Large-Scale Expert Parallelism](https://lmsys.org/blog/2025-05-05-large-scale-ep/)；[CMU 11-868](https://llmsystem.github.io/llmsystem2026spring/)（其带 DistServe 的分离预填充与解码讲义）；[How To Scale Your Model, All About Transformer Inference](https://jax-ml.github.io/scaling-book/inference/)。
-->
