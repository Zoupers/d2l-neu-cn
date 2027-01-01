# 前缀缓存与共享前缀工作负载（Prefix Caching and Shared-Prefix Workloads）
:label:`sec_lm_prefix_caching`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“13.4 Prefix Caching and Shared-Prefix Workloads · T1”）。
蓝图：docs/llm/blueprints/ch13_serving.md section 13.3。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 以相同词元（token）在相同位置开头的请求可以共享存放该前缀的块，因此一个前缀只计算一次，缓存带来的增益是工作负载的性质。
**开篇：** 读者在一条每个请求都以同一条 512 词元系统提示开头的轨迹上运行 13.3 的引擎，开篇单元计数被重算的预填充（prefill）词元：每个请求都再为提示付一次。问题是哪些请求可以共享一个前缀以及如何快速找到它，收尾问题是共享块放不进图形处理器（graphics processing unit, GPU）时会发生什么。
**要教的内容：**
- 两个请求何时可以共享缓存：相同权重、相同适配器（adapter）、相同绝对位置上的相同词元（键经由旋转嵌入依赖位置，前缀按构造满足这一点）、相同执行配置（数据类型、缓存数据类型、注意力方案）；非前缀复用并不精确，并作为指针点名。
- 页对齐词元段上的基数树（radix tree）：匹配从根走起，插入在页边界分裂节点，正在运行的序列锁住其路径，驱逐按最近最少使用顺序去掉未锁定的叶，使一个节点活过其子孙；块所有权（树的一次引用，每条正在运行的序列一次）；测试所编码的规则（完整提示命中封顶在 `len − 1`，因为需要最后一个词元的 logit；只缓存完整页；在算出这些词元的那一步之后插入，因此一起准入的两条相同提示并不共享）。
- 哈希链块（vLLM）与词元级基数树（SGLang）作为不同粒度上的同一棵 trie，哈希里带额外键（适配器名、缓存盐）；缓存感知准入（按匹配前缀长度给等待队列排序并带老化项）对照先来先服务。
- 共享最多的工作负载：多轮对话（前缀每轮增长一轮）、智能体（每一次工具调用都重发整个上下文，因此命中接近整条提示，缓存必须熬过工具的延迟）、并行样本（每条提示 `n` 个输出，8.5 的组与第 9 章的 best-of-`n`，用写时复制分叉），以及为全部 `n` 行只读一次前缀缓存的共享前缀注意力计算核（kernel）。
- 预测命中率：无界容量下的精确预言机、最近最少使用驱逐的 Che 近似，以及所节省首词元时间的一阶模型。
**推导：** Che 近似。对请求率为 `λ_i` 的条目，在容量 `C` 的最近最少使用驱逐下，条目 `i` 的命中概率约为 `1 − e^{−λ_i T_C}`，其中 `T_C` 求解 `Σ_i (1 − e^{−λ_i T_C}) = C`；每请求节省的期望预填充是命中长度，首词元时间大约下降 `t_p(n) − t_p(n − hit)`。最小情形：两条共享 1,024 个词元中 512 个的提示，第二条计算 512 个词元（再加最后一个）而不是 1,024。
**笔记本：**
1. 问题：前缀缓存在三种工作负载上节省多少预填充，测得命中计数是否等于预言机？Qwen3-0.6B、架在 `B = 16` 的 `PagedKV` 上的 `RaggedLM`、13.2 的分块调度器。
2. 工作负载：缩小 16 倍的 Mooncake 对话摘录（32 词元页，每页一个块 id；计算比与原文不同，复用结构被保留，并陈述）、Mooncake 工具与智能体摘录，以及一组合成集，`K` 取 {1, 8, 64} 条各 512 词元的系统提示，按 Zipf 流行度，并用来自裁剪 Azure 提示分布的独特后缀。
3. 实验臂：缓存关闭；缓存打开且先来先服务准入；缓存打开且最长前缀匹配准入；模拟器中容量从池的 10% 到 100%，三个现场容量点。
4. 分叉单元：每条提示 `n` 取 {2, 4, 8} 个样本并用写时复制，块与预填充对照不共享；以及共享前缀注意力单元：12.2 的计算核为 `n` 行只读一次前缀块，对照 `n` 次独立读取，`n` 取 {1, 8, 32} 时的步时。
5. 能经受噪声的主张：无界容量下测得命中词元精确等于 `d2l.oracle_hit_rate`（无噪声）；智能体轨迹的命中率远高于对话轨迹（测得；方向来自轨迹结构）；在发生命中之处，首词元时间大约按一阶模型下降；最长前缀匹配准入相对先来先服务提高命中率，并以测得的最大等待为代价；Che 近似在 Zipf 集上跟踪模拟命中率对照容量；共享前缀读取按一个前缀加 `n` 个后缀缩放，而不是 `n` 个前缀（对照账本测量）。
6. 复用部件：带 `fork` 与 `adopt_prefix` 的 `d2l.PagedKV`、`d2l.BlockAllocator`（13.3）；`d2l.paged_decode_attention`（12.2）；带 `'lpm'` 排序的 `d2l.ContinuousScheduler`（13.2）；带 Mooncake 哈希 id 的 `d2l.load_trace`（13.1）；8.5 的组采样重述为 `n` 样本分叉。
**图：** `fig_lm_prefix_radix`（六条提示的基数树，带页对齐节点、锁与引用计数）；`fig_lm_prefix_workloads`（对话轮次、重发其上下文的智能体循环，以及 `n` 个分叉样本，各自画成共享块与私有块）；（图）命中率对照容量（模拟、Che、现场点），以及缓存关闭、先来先服务与最长前缀匹配的尾首词元时间对照负载。
**重述 / 前向：** `sec_model_serving`（`fig_tools_prefix_cache`；链接，被取代）；`sec_positional-information`（键依赖绝对位置）；13.3 的引用计数与写时复制；8.5 每条提示 `K` 个样本的组与第 9 章的 best-of-`n`，作为会分叉的工作负载。前向：13.6。
**练习：** 6 到 8。核对：给定适配器、数据类型与第一页，三个请求中哪些可以共享块。核对：为何完整命中时最后一个提示词元必须重算，以及存放部分页的缓存会损坏什么。推导：从特征时间得到 Che 近似，以及它对容量 8 的 64 条提示 Zipf(1) 集的命中率。推导：共享前缀计算核下 `n` 个带共享前缀的样本的块与读取，对照独立行。测量：Mooncake 摘录上页大小 1、16 与 64 的命中率（在相等页大小下比较；同一轨迹上 SGLang 的页大小 1 报告的命中高于 vLLM 的 16）。测量：最长前缀匹配准入下的最大等待对照老化参数。开放：一条多轮智能体实验臂，其中每轮工具调用带随机延迟，期间缓存必须保留，或驱逐并重新预填充；找出在给定负载下保留不再划算的延迟。
**作者笔记：** 前缀键必须包含适配器、缓存数据类型以及任何提示侧修饰，否则一次命中会返回另一个租户的状态（13.9；以及隐私问题：时序侧信道、vLLM 的 `cache_salt`）。只在相等页大小下比较命中率。缓存感知排序可能饿死运气不好的请求；在命中率旁边报告最大等待。把 Mooncake 的 512 词元块 id 当作 16 词元页会改变实验；缩小把一个 id 映射到一页并说明。共享前缀注意力单元是对 12.2 计算核为许多行读一个前缀的测量；它把 Hydragen 与 FlashInfer 的 cascade inference 点名为生产形式，并不构建它们。智能体轨迹的工具调用间隙在 Mooncake 工具与智能体时间戳里；开放练习对它们建模。提交摘录之前核对 Mooncake 许可证；回退：发放下载脚本与推导代码。不要重教：分配器、位置。库新增：带 `match/lock/unlock/insert/evict/stats` 的 `d2l.RadixCache(page_size, allocator, key_prefix=None)`、`d2l.oracle_hit_rate`、`d2l.che_hit_rate`、`d2l.shared_prefix_decode`（经由 12.2 计算核的 `n` 行读取）；工件 `lm-prefix-cache-t1`、`lm-mooncake-down16-blocks`、来自预言机比较的 vLLM 前缀缓存计数器。蓝图 ch13 13.3 有推导 D2（分叉计数）与 D3（预言机、Che、一阶节省）、树的规则、设计比较表以及练习草图。
**来源：**
- 论文：[SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)（RadixAttention 与分叉原语）；[Hydragen: High-Throughput LLM Inference with Shared Prefixes](https://arxiv.org/abs/2402.05099)（对所有后缀只读一次的共享前缀注意力）；[Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving](https://arxiv.org/abs/2407.00079)（带块哈希 id 的轨迹以及真实工作负载的复用结构）；[Large Language Monkeys: Scaling Inference Compute with Repeated Sampling](https://arxiv.org/abs/2407.21787)（并行样本工作负载）；[PagedAttention](https://arxiv.org/abs/2309.06180)（并行采样与束搜索的写时复制）。
- 代码与文档：vLLM，[Automatic Prefix Caching](https://docs.vllm.ai/en/latest/design/prefix_caching.html)（哈希链块及其额外键）；[SGLang radix cache](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py)（笔记本之后要读的树）；[Mooncake](https://github.com/kvcache-ai/Mooncake)（FAST'25 轨迹）；[FlashInfer](https://github.com/flashinfer-ai/flashinfer)（共享前缀的 cascade 注意力）。
- 课程、教程与博客：[Inside vLLM](https://blog.vllm.ai/2025/09/05/anatomy-of-vllm.html)（管理器中的前缀缓存）；[CMU 11-868](https://llmsystem.github.io/llmsystem2026spring/)（其服务讲义中的 SGLang）；Smola，[Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/)（拷贝对照重计算）。
-->
