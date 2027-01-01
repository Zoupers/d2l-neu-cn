# 连续批处理与分块预填充（Continuous Batching and Chunked Prefill）
:label:`sec_lm_continuous_batching`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“13.2 Continuous Batching and Chunked Prefill · T1”）。
蓝图：docs/llm/blueprints/ch13_serving.md section 13.2。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 按迭代调度在解码（decode）步之间准入并退出请求，使没有槽去等最长的输出；在词元预算下的分块预填充（chunked prefill）让提示搭上内存受限的解码步，而不把它们拖住。
**开篇：** 读者在混合长度请求上运行 13.1 的八路静态批量，开篇单元打印槽利用率（有用词元步除以 `B` 乘步数），然后在运行中途加入一条长提示，并打印其余七个请求看到的相邻词元之间的最大间隙。问题是如何在槽空出时填满它们，以及如何接住一条长提示而不造成停顿；收尾问题是引擎在两次图形处理器（graphics processing unit, GPU）步之间做什么。
**要教的内容：**
- 迭代级调度：按步而不是按请求调度；在扁平词元上运行非注意力算子，因为只有注意力需要知道哪个词元（token）属于哪条序列；槽利用率陈述 `U_static = mean n / E[max n]`（指数长度时为 `1/H_B`）。
- 不规则前向：驱动旋转嵌入的是位置而不是长度；`seq_ids` 与位置索引缓存写入；在带掩码 `key_idx ≤ q_pos` 的填充收集上做注意力；每层两次注意力调用（`q_len = 1` 的解码行，填充到最长的预填充块）；一块相对完整因果注意力的精确性。
- 调度器一步的四个动作（先解码、继续正在运行的预填充、在预算与缓存空间仍有余时准入、否则推迟），每一步都断言不变量；三种策略（静态、预填充优先、分块）作为同一循环里的几行。
- 词元预算：内存受限的解码步可以无偿吸收的预填充词元自由块 `c_free ≈ P/β − n_dec`；未分块预填充的停顿率；把词元间延迟压在上限之下的预算。
- 两步之间：采样、去词元化、结构化输出掩码（10.2 的语法自动机用一句话重述：由语法状态得到每步一个掩码）、调度本身；为何这项中央处理器（central processing unit, CPU）工作落在小模型的关键路径上，以及引擎如何把它与 GPU 步重叠（异步调度、提前一步的掩码计算）；引擎的确定性模式，即把 12.3 的 `det_mode` 用到不规则步上。
**推导：** 自由块与停顿率。带 `n_dec` 行的解码步是内存受限的，时间为 `(W + n_dec L k_KV)/β`；加入 `c` 个预填充词元增加计算 `2N(n_dec + c)/P`，因此只要 `c ≤ P/β − n_dec` 步时保持平坦（在 RTX 4090 上、`n_dec = 16` 时约 150 个词元）；未分块时，一条 `n` 词元的提示把每一条正在运行的行拖住 `t_p(n)`，在到达率 `λ` 下停顿时间占比是 `λ t_p`，在 `λ = 0.01/t_p` 时超过 1%。最小情形：静态批处理下输出长度为 10、20、40 与 80 的行，留下 53% 的槽步空闲。
**笔记本：**
1. 问题：在一条轨迹上，连续批处理与分块预填充对吞吐量、尾首词元时间与尾词元间延迟做什么，拟合的步时模型能否预测它？Qwen3-0.6B、架在 12.1 槽上的 `d2l.RaggedLM`、裁剪后的 Azure 对话轨迹、`max_num_seqs = 32`、32 个各 2,560 词元的槽存储。
2. 精确性：对块大小 1、7、64 与 512，以及对两行解码加一块的混合步，`RaggedLM` 的 logit 对照完整序列前向在每一个位置（float32、关掉 TF32、`atol = rtol = 1e-4`）；在 BF16 下报告最大 logit 差与 top-1 一致率而不设阈值，这为确定性模式单元做铺垫。
3. 步时扫描：`n_dec` 取 {1, 8, 32}，块大小从 0 到 1,024；拐点对照 `c_free`；`d2l.ServeStepModel` 在约 280 个测得步上用非负最小二乘拟合，留出 20%，并报告中位与第 90 百分位相对误差。
4. 黄金调度测试：同一条 60 请求轨迹，经由带虚拟时钟的现场执行器，以及经由 `d2l.SimExecutor`；每步的批量组成必须完全相同。
5. 扫描：静态（`B = 8`）、预填充优先（预算 2,048）、预算 64、256 与 1,024 的分块；模拟器中从各策略饱和的 0.2 到 1.4 倍的十二个负载（五个随机种子）、每策略三个现场负载（三个随机种子）、在匹配 `--max-num-batched-tokens` 下的 vLLM，来自已提交工件或现场；一个带剖析的稳态窗口，含 GPU 忙碌占比与五个最大计算核（kernel）。
6. 确定性单元：在 `d2l.det_mode`（12.3）下，引擎在每一个生成位置的 logit 与它自己的批量 1 运行逐位相等，跨策略、块大小与共批请求，否则点名第一个不同的运算；两种模式下的每秒词元。
7. 能经受噪声的主张：高于停顿率时，预填充优先的尾词元间延迟高于预算靠近 `c_free` 的分块，大约差一条典型提示的停顿时间；除最长提示外，分块的尾首词元时间落在预填充优先的种子散布之内；步时在预算直到约 `c_free` 时平坦，超过后增长；静态大约早 `E[max]/E[mean]` 饱和；从零写的引擎落后于 vLLM，剖析把差距主要归到计算核之间的 GPU 空闲，而不是计算核时间；模拟器的现场对照模拟误差按负载陈述，任何落在加宽 15% 的种子带之外的现场点都被标出。
8. 复用部件：`d2l.ServeRequest`、`d2l.replay`、`d2l.latency_report`、`d2l.goodput`、`d2l.StaticBatchServer`、`d2l.load_trace`（13.1）；`d2l.FastGenerator` 的槽与 `KVCache`（12.1）；`d2l.det_mode`（12.3）；作为拟合起点的 `d2l.chip_specs` 与 `d2l.ServingModel`（硬件章）；`d2l.paired_bootstrap`（1.5）。
**图：** `fig_lm_cb_timeline`（同一八个请求上静态、预填充优先与分块的槽对照时间图，由调度器日志画出）；（图）步时对照块大小，带拟合模型与预测拐点；（图）各策略与 vLLM 的尾首词元时间、尾词元间延迟、每秒词元与有效吞吐对照提供负载，模拟器带与现场标记。
**重述 / 前向：** `sec_model_serving`（`fig_tools_continuous_batching`、玩具调度器；链接，被取代）；`subsec_kv-cache-cached-forward`（缓存步及其掩码；本节用显式偏移掩码去掉它的一词元限制）；`eq_online-softmax`（一块对已缓存前缀的注意力等于完整因果注意力的那些行）；`eq_hw_decode_bound` 与 `tab_gpu_specs`（设定预算的脊点）；10.2 的语法掩码用一句话。前向：13.3。
**练习：** 6 到 8。核对：预算 512、40 个正在解码的请求时，一条 1,500 词元提示所需的步数及其首词元时间下界，然后在预算 64 下再做。核对：为何对接到缓存上的一块，`is_causal=True` 是错的，以及正确的右下对齐掩码。推导：Qwen3-0.6B 在 `n_dec = 16` 与 `L = 1,024` 下带缓存读取与注意力项的 `c_free`，以及缓存项何时占主导。推导：在 `max_num_seqs ≤ budget − 1` 时，每条提示在 `⌈n/(budget − max_num_seqs)⌉` 步内完成预填充，且没有解码饿死。测量：在饱和的 0.9 处做预算扫描，从拟合的 `c_free` 预测词元间拐点。测量：在 `warmup` 之后经由 12.1 的 `decode_step` 对纯解码步开图，从剖析预测它们能合上多少对 vLLM 的差距，以及还剩下哪一个原因。开放：一条结构化输出实验臂，把 10.2 的语法掩码放在关键路径上计算，对照在第二条线程上提前一步计算，并在三个负载下报告尾词元间延迟。
**作者笔记：** 图桶的填充行是超出 `n_active` 且 `pos = 0` 的槽；手工构造的一步若把填充指向槽 0，会损坏一个活请求（只在批量未满时出现的缺陷）。一块第一个词元的旋转位置是 `n_computed`，不是 0；块大小扫描能抓住它。强制 `max_num_seqs < token_budget`，否则预填充饿死。用每请求生成器把采样随机性绑到 `(request, position)`，使抢占与重计算（13.5）改变时序而不改变输出。“连续批处理”不是“更大的批量”；它的好处是在可变输出长度下的利用率，这是工作负载性质。从不在没有它所伴随的两个尾延迟的情况下引用分块预填充加速。参考 `RaggedLM` 经由 `view` 加每层一次行拷贝读取缓存，因此其拟合的 `β_eff` 包含那次拷贝；拟合效率对 vLLM 的计算核什么也不说明。`RaggedLM` 对混合步不调用 `forward`（两次调用会把权重读两遍；一次填充调用会把解码行填到块长）；两次调用变体作为步时扫描中的对照实验臂保留。不规则步不做图捕获；纯解码步经由 12.1 可用图，那是一道练习。确定性模式属于 12.3；本节应用它并报告不规则步上的成本，A10 检查 4 继承 12.3 的回退（点名第一个分叉运算，按词元 id 相等评分）。两步之间一段点名 CPU 工作与重叠，引用 vLLM V1 的异步调度与 XGrammar 的掩码重叠，然后停下；语法自动机本身属于 10.2。不要重教：缓存步、缓存公式、GQA、CUDA 图、语法。库新增：`d2l.StepBatch`、`d2l.KVManager`（协议）、`d2l.SlotKV`、`d2l.RaggedLM`、`d2l.ContinuousScheduler`（带 `add(req, prefilled=False)`，作为 13.8 模拟器使用的钩子）、`d2l.ServeStepModel`、`d2l.SimExecutor`；工件 `lm-serving-step-model-r1`、`lm-serving-curves-t1` 的 13.2 行、剖析摘要、黄金调度日志。蓝图 ch13 13.2 有推导 D1（自由块）与 D2（停顿率）、带不变量的调度器四个动作、拟合模型公式（`eq_lm_cb_step_time`）以及练习草图；其 13.2.6（准入）与 13.2.7（批量不变性）由 13.5 与 12.3 覆盖。
**来源：**
- 论文：[Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)（迭代级调度与选择性批处理）；[SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills](https://arxiv.org/abs/2308.16369)（预填充词元搭解码步的便车）；[Sarathi-Serve](https://arxiv.org/abs/2403.02310)（无停顿调度与词元预算）；[Vidur: A Large-Scale Simulation Framework For LLM Inference](https://arxiv.org/abs/2405.05465)（拟合模拟器能预测什么、不能预测什么）；[XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models](https://arxiv.org/abs/2411.15100)（在关键路径之外计算的语法掩码，供两步之间一段使用）。
- 代码与文档：[vLLM V1 scheduler](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py) 与 [SGLang scheduler](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler.py)（笔记本之后要读的生产循环）；[nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)（一个紧凑引擎）；PyTorch，[`causal_lower_right`](https://docs.pytorch.org/docs/stable/generated/torch.nn.attention.bias.causal_lower_right.html)（右下对齐掩码）。
- 课程、教程与博客：[Inside vLLM](https://blog.vllm.ai/2025/09/05/anatomy-of-vllm.html)（引擎循环）；vLLM，[vLLM V1](https://vllm.ai/blog/2025-01-27-v1-alpha-release)（异步调度）；[CMU 11-868](https://llmsystem.github.io/llmsystem2026spring/)（Orca 与 SGLang 服务讲义）；[UC Berkeley, Scalable AI](https://scalable-ai.eecs.berkeley.edu/)（其服务引擎讲义）。
-->
