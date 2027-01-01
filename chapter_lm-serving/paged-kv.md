# 分页键值内存（Paged KV Memory）
:label:`sec_lm_paged_kv`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“13.3 Paged KV Memory · T1”）。
蓝图：docs/llm/blueprints/ch13_serving.md section 13.3。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 经由每序列一张表定位的固定大小块，每条序列至多浪费一块，并且从不碎片化，因此并发请求数由它们持有的词元（token）界定，而不是由它们可能持有的词元界定。
**开篇：** 读者在高于槽存储饱和的负载下，用固定 8 GiB 池运行 13.2 的引擎。开篇单元打印槽数（29 个，每个 2,560 词元）、平均活长度、预留缓存中持有词元的占比，以及吞吐量：大部分预留缓存是空的，批量被槽封顶。问题是如何只预留一条序列已经拥有的量，收尾问题是两条开头相同的序列应当共享什么。
**要教的内容：**
- 连续分配中的三种浪费（内部、外部、重复），由带预留策略的分配器模拟、知道最终长度的预言机，以及分页（paging）展示；即便完美的长度知识也会碎片化。
- 块与块表：一条序列的逻辑块经由一张表映射到物理块（`physical = table[pos // B]`，`offset = pos % B`）；每层一个池张量；词元到达时按需分配；分配器状态是一张空闲列表与一个引用计数。
- 分配器的不变量（一块要么空闲要么被引用，从不两者兼有；引用等于表项；表长等于 `⌈ℓ/B⌉`；共享块从不被写；释放一切会归还每一块），以及一个核对它们的随机运算生成器。
- 分页读取：12.2 解码计算核（kernel）的块表变体，对照先收集再注意力的参考；间接寻址的成本；vAttention 的替代方案（虚拟内存让缓存保持连续，使普通计算核能工作）作为只差一处的近亲。
- 作为设计变量的块大小（浪费随 `B` 增长，簿记与收集开销缩小，前缀缓存粒度变粗）；用于并行采样与束搜索的写时复制分叉；混合模型的循环状态（每份快照大小恒定，因此前缀只在已保存边界可缓存）用一段，带基于配置的表。
**推导：** 期望浪费与并发增益。在 `ℓ mod B` 的余数均匀时，每序列浪费的均值是 `(B − 1)/2`、方差是 `(B² − 1)/12`；改为预留 `L_max` 则浪费 `L_max − ℓ`，因此固定池能多容纳 `G(B) = L_max/(ℓ̄ + (B − 1)/2)` 倍的序列；块表开销是每块 4 字节。从一条 `P = qB + r` 词元的提示分叉出 `n` 个样本、每个生成 `T` 之后，写时复制使用 `⌊P/B⌋ + n⌈(T + r)/B⌉` 块以及 `n − 1` 次部分拷贝。最小情形：64 个请求、最大 4,096、均值 500、块 16：`G = 8.1`；一条 70 词元提示、三个各 20 词元的样本、`B = 16`：写时复制 10 块，不共享则 18 块。
**笔记本：**
1. 问题：对同一池，分页买到多少并发，块大小又付出什么？Qwen3-0.6B、带 13.2 分块调度器的 `RaggedLM`（预算 256，`max_num_seqs = 128`），两种存储都用 8 GiB 池。
2. 先做性质测试：分配器在两个随机种子下、20,000 次随机运算（分配、追加、分叉、释放、驱逐）中的不变量；失败的不变量停止笔记本。
3. 精确性：`d2l.paged_attention_ref` 对照连续注意力（float32，`atol = 1e-5`），`B` 取 {1, 4, 16}；12.2 的分页计算核对照参考；`RaggedLM` 在 `PagedKV` 上的端到端 logit 对照完整前向（`atol = rtol = 1e-4`）；装上 `PagedKV` 的 `FastGenerator.generate(..., sampling=None)` 对照槽存储（float32，词元 id 相等）。
4. 扫描：每槽 2,560 词元的 `SlotKV` 对照 `B = 16` 的 `PagedKV`，在裁剪后的 Azure 轨迹上六个负载（三个现场随机种子、五个模拟）；随时间的并发、有用占比、吞吐量、有效吞吐、尾延迟；来自已提交工件的 vLLM。
5. 块大小扫描 `B` 取 {1, 4, 8, 16, 32, 64, 128}：测得的每序列浪费对照 `(B − 1)/2`、32 序列批量的每层收集时间，以及 Mooncake 摘录上的前缀命中率（13.4 的预览；只在完整块上命中）。
6. 分叉单元：从一条提示用写时复制取 `n` 取 {1, 2, 4, 8} 个样本；所用块对照公式以及对照不共享。
7. 能经受噪声的主张：在相等池字节下，分页存储把并发序列数提高推导出的因子（运行前由裁剪长度分布算出，然后测量），从而把饱和吞吐量提高到解码变为计算受限或缓存读取受限之处；低于饱和时延迟在噪声内不变；测得浪费与 `(B − 1)/2` 及其带匹配，等长序列的反例打破均匀余数假设；分叉后的块数精确等于公式。
8. 复用部件：`d2l.KVCache` 协议与 `KVPolicy.make_cache`（12.1）；`d2l.paged_decode_attention`（12.2）；`d2l.KVManager`、`d2l.SlotKV`、`d2l.RaggedLM`、`d2l.ContinuousScheduler`、`d2l.ServeStepModel`、`d2l.SimExecutor`（13.2）；用于混合状态表的 `d2l.config_memory`（1.1）；`d2l.load_trace`、`d2l.replay`、`d2l.latency_report`（13.1）。
**图：** `fig_lm_paged_tables`（三条序列、它们的块表、一块引用计数为 2 的共享块、空闲列表；由现场分配器状态画出）；`fig_lm_paged_frag`（图：预留、长度预言机与分页下随时间的占用）；（图）两种存储与 vLLM 的每秒词元、有效吞吐、尾首词元时间与并发序列对照提供负载。
**重述 / 前向：** `sec_kv-cache`（`eq_kv-cache-bytes`；缓存的存在；GQA 与潜在压缩是另一条轴，它们缩小值，分页去掉围着它们的浪费）；`eq_online-softmax`（对任意物理顺序的一组块做注意力）；`subsec_hw-bytes`（收集成本背后的带宽阶梯）；`sec_hybrids`（循环层为每条序列保持固定状态）。前向：13.4。
**练习：** 6 到 8。核对：Qwen3-30B-A3B 的每词元字节、`B = 16` 时每块字节、10 GiB 池中的块数以及期望浪费。核对：从一条 70 词元提示、在 `B = 16` 下分叉三个样本之后的块与拷贝。推导：使浪费加每块开销最小的块大小，以及它如何随平均长度移动。推导：宽度为 `w` 的束搜索每步至多需要 `w − p` 次拷贝，其中 `p` 是不同父节点数。测量：块大小扫描，在看到命中率损失之前预测拟合最优。测量：分页计算核对照收集，`B` 取 {1, 16, 256} 与三种上下文（引擎内部的 12.2 计算核）。开放：把分配器扩展到带滑动窗口层（窗口外的块被释放）以及每 `K` 个词元拍一次快照的循环层的两层类型玩具，并找出在 Mooncake 摘录上使状态字节与缓存字节相等的 `K`。
**作者笔记：** 分页并不缩小缓存；它去掉围着缓存的浪费（12.6 与 14.3 缩小值）。被两条序列共享的块从不就地写入；缺陷只在两条序列在共享块内分叉时出现（用部分最后一块测试）。分页存储上的 `copy_slot` 交换两张表、不搬字节，这正是 `FastGenerator.free` 的压紧在这里的成本。参考收集每层拷贝缓存，在长上下文下可以主导步时；单独报告收集时间，并用 12.2 的计算核作为快路径。两种存储在表与暂存之后必须得到相等字节（在 1% 内断言）。Qwen3.5-2B 的状态数字（每序列约 18 MiB 循环状态，与长度无关）是由其配置算出的算术，撰写时读取，不断言；不为它构建引擎。Mooncake 摘录在这里只用于块大小命中率预览；其缩小（一个 512 词元块 id 到一个 32 词元页）被陈述。不要重教：缓存为何存在、GQA、在线 softmax。库新增：`d2l.BlockAllocator`、`d2l.PagedKV`（带 `KVManager` 方法、`fork`、`truncate`、`blocks_of`、`adopt_prefix`、`copy_block` 的 `KVCache`）、`d2l.paged_attention_ref`、`d2l.paged_attention_online`（仅在线 softmax 核对）、`d2l.fragmentation_sim`；工件 `lm-paged-block-sweep`、曲线文件的 13.3 行。作业 A10（`sec_lm_a10`）在本节笔记中规定：起步代码 `a10_engine/`，给出 `requests.py`、`ragged_lm.py`、`kv_manager.py` 与 `harness.py`，由学生编写 `scheduler.py`（A 部分：三种策略、词元预算、按 13.2 与 13.5 的准入与按重计算的抢占）、`block_alloc.py` 与 `paged_kv.py`（B 部分：本节的分配器与存储，带不变量 I1 到 I5）、`radix.py`（C 部分：13.4 的前缀缓存）以及可选 D 部分（12.4 的 `Speculator`，以 `PagedKV.truncate` 作为回滚）；检查：两个随机种子下 20,000 次随机运算的不变量（精确）、分页对照连续注意力（`atol = rtol = 1e-5`）、引擎 logit 对照块大小 {1, 7, 64, 512} 的完整前向（`1e-4`）、12.3 的 `det_mode` 下的批量不变性（对照引擎自己的批量 1 运行逐位；对照 float32 预言机的词元 id 相等，排除并计数间隙低于 `1e-3` 的近并列，64 个请求中至多 3 个停在近并列）、无界容量下前缀命中计数等于 `d2l.oracle_hit_rate`（精确）、在饱和的 0.7 处吞吐量至少为已提交参考的 0.8 且尾延迟至多为 1.25、在饱和的 1.2 处有效吞吐至少为参考的 0.9 且队列有界，以及 D 部分有无推测的贪心相等加上第一个采样词元的卡方检验（`p > 0.001`）；这些因子是评分政策选择，参考数字由教师解答在构建主机上测量一次并与轨迹一起提交（`lm-a10-trace`、`lm-a10-reference`）。五道题的书面分析（拟合步时模型、按策略定位拐点、用本节公式选择块大小、从剖析把差距归到 vLLM、测量确定性模式的成本并找出第一个打破不变性的运算），每题至多 250 词并带一张图。约 16 学生小时，全程 T1，待用试点队列校准。蓝图 ch13 “Assignment A8” 是来源，凡它引用 13.2 的批量不变性与准入小节之处，替换为 12.3 与 13.5。
**来源：**
- 论文：[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)（内存管理模型、其浪费分解与写时复制）；[vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention](https://arxiv.org/abs/2405.04437)（作为块表替代的虚拟内存）；[FlashInfer](https://arxiv.org/abs/2501.01005)（生产计算核中的分页布局）。
- 代码与文档：vLLM，[Paged Attention](https://docs.vllm.ai/en/latest/design/paged_attention.html) 与 [KV cache manager](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_manager.py)（笔记本之后要读的块池与管理器）；vLLM，[Hybrid KV Cache Manager](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager.html)（一个分配器里的滑动窗口、完整与循环层）；[FlashInfer](https://github.com/flashinfer-ai/flashinfer)（分页计算核）；[nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)（一个紧凑块管理器）。
- 课程、教程与博客：[Inside vLLM](https://blog.vllm.ai/2025/09/05/anatomy-of-vllm.html)（块池与管理器）；[CMU 11-868](https://llmsystem.github.io/llmsystem2026spring/)（其 PagedAttention 与 vLLM 讲义）；Smola，[Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/)（缓存状态的容量界）。
-->
