# 键值缓存卸载、存储与前缀感知路由（KV-Cache Offload, Stores and Prefix-Aware Routing）
:label:`sec_lm_kv_stores`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“13.6 KV-Cache Offload, Stores and Prefix-Aware Routing · T1”）。
蓝图：docs/llm/blueprints/ch13_serving.md section 13.3；docs/llm/blueprints/ch13_serving.md section 13.4。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 活过一块图形处理器（graphics processing unit, GPU）内存的缓存，变成跨层与跨副本的存储；一旦如此，请求被路由到哪里，就决定它的前缀是否在近处。
**开篇：** 读者有 13.4 的前缀缓存，其命中率随 GPU 池填满而下降，以及 13.5 的交换，它把块搬到主机内存再搬回来。开篇单元对 Mooncake 智能体摘录打印：2 GiB GPU 池的命中率、8 GiB 的命中率，以及由 8 GiB 主机内存托底的 2 GiB 池的命中率，旁边是从主机内存重载一条 1,024 词元（token）前缀的测得时间，以及重算它的时间。问题是何时重载胜过重计算，以及缓存可以离 GPU 多远；收尾问题是有四个副本而前缀只在其中一个上时会发生什么。
**要教的内容：**
- 缓存可以居住的层（GPU、锁页主机内存、本地 NVMe、经网络的远程存储），其带宽与延迟从硬件章重述；唯一要紧的问题是重载对照重计算；把一次传输藏在一次预填充（prefill）后面的逐层流水线。
- 两层前缀缓存：一棵基数树下的 GPU 块加主机块，命中时提升、驱逐时降级；把 Che 近似用到合并容量上得到的两层命中率；作为 GPU 命中、主机命中与未命中之混合的期望首词元时间。
- 为传输压缩缓存（CacheGen：带质量感知比特率的键与值差分编码），以及带部分重计算的非前缀块复用（CacheBlend），作为两个只差一处的近亲。
- 副本：`R` 个独立缓存加随机路由时，每个副本看到一条被稀释的流，因此命中率等于速率 `λ/R` 下的一个缓存；前缀感知路由（哈希第一页，或查询已缓存块的全局索引）以负载不均衡为代价恢复单缓存命中率；这一权衡，以及混合局部性与负载的路由器（SGLang 路由器的缓存感知政策、Dynamo 的键值感知路由器、Preble）。
- 把放置与路由解耦的全局存储（Mooncake Store、LMCache）：任何副本都能经网络取一个前缀，因此路由器平衡负载而存储服务局部性，代价是第一段的传输成本。
**推导：** 重载对照重计算，以及两层命中率。重载 `n` 个词元花费 `α + n k_KV/β_link`，重计算花费 `n · 2N/P_eff`，因此一阶上重载在 `β* = k_KV P_eff/(2N)` 以上获胜，与 `n` 无关；对 Qwen3-0.6B，`β*` 约 10 GB/s（PCIe 主机链路赢，10 Gb/s 网络输），对 Qwen3-30B-A3B 约 3 GB/s。两层命中率在 GPU 上是 `H(C_gpu)`，在主机上是 `H(C_gpu + C_host) − H(C_gpu)`，`H` 来自 Che 近似（13.4），期望首词元时间是该混合。最小情形：64 条提示的 Zipf(1) 集、8 个 GPU 槽与 32 个主机槽。稀释：`R` 个副本加随机路由时，每个副本的命中率是在速率 `λ_i/R` 上求值的 `H`，对每一个容量都更低。
**笔记本：**
1. 问题：在固定 GPU 字节下，主机层增加多少命中率，知道前缀的路由器能否收回把缓存拆到副本上所失去的？Qwen3-0.6B 在 `PagedKV` 上，带 `d2l.TieredKV`（13.4 基数树下的锁页块主机层）；Mooncake 对话与工具–智能体摘录。
2. 校准：从前缀长度 64 到 4,096，从锁页主机内存以及从 NVMe 文件（丢掉页缓存）测得的重载时间，对照重计算，带由 13.2 拟合的 `P_eff` 与硬件章测得链路行预测的盈亏平衡。
3. 扫描：GPU 容量从 0.5 到 8 GiB，带与不带 8 GiB 主机层；按层的命中率、节省的预填充词元、三个负载下的尾首词元时间；叠上两层预测。
4. 副本单元（T0，在已提交哈希列表上）：总容量相等的 `R` 取 {1, 2, 4, 8} 个副本，在 `d2l.ReplicaSim` 中用轮询、最少负载、前缀哈希与缓存感知路由（每个副本是带负载计数器、由 13.2 步时模型驱动的 `RadixCache`）；每政策的命中率对照负载不均衡；池化存储作为第五实验臂。
5. 现场副本核对：一块 GPU 上两个各封顶 6 GiB 的 Qwen3-0.6B vLLM 实例，放在 `d2l.ReplicaRouter` 后面，轮询对照缓存感知，在一个负载下从引擎度量读取命中计数器。
6. 能经受噪声的主张：主机层在固定 GPU 字节下把命中率提高约两层预测，并在主机命中替代未命中之处降低尾首词元时间（测得）；重载在推导的链路带宽以上胜过重计算，`n` 上的测得交叉反映链路延迟（测得）；在随机路由下把缓存拆到 `R` 个副本上，按稀释预测降低命中率，前缀感知路由以测得的不均衡收回其中大部分，池化存储在传输成本下收回它而不带不均衡（在已提交列表上模拟；现场两副本核对方向一致）。
7. 复用部件：`d2l.PagedKV`、`d2l.BlockAllocator`（13.3）；`d2l.RadixCache`、`d2l.che_hit_rate`、`d2l.oracle_hit_rate`（13.4）；`d2l.swap_blocks`（13.5）；`d2l.ServeStepModel`（13.2）；`d2l.OpenAIServer`、`d2l.replay`（13.1）；硬件章的 `alpha_beta.json` 链路行与 `tiers.json`。
**图：** `fig_lm_kvstore_tiers`（GPU、主机、NVMe 与远程存储及其带宽，以及在第二层找到的一个请求的前缀）；`fig_lm_kvstore_routing`（四个带不同已缓存前缀的副本，一个请求被路由到持有其前缀的那个，对照最少负载）；（图）带与不带主机层的命中率与尾首词元时间对照 GPU 容量；（图）按路由政策的命中率对照负载不均衡。
**重述 / 前向：** 硬件章的层与重叠条件（5.4：每层的带宽、延迟与容量，以及传输藏在计算后面的条件）；13.4 的 Che 近似；13.5 的交换。前向：13.8（预填充池与解码池之间的同一传输）。
**练习：** 6 到 8。核对：Qwen3-8B 的盈亏平衡链路带宽，以及 25 Gb/s 网络是否赢。推导：从 Che 近似得到两层命中率，以及作为混合的期望首词元时间。推导：`R` 个副本的稀释论证，以及 64 条提示 Zipf(1) 集在容量 8 下失去的命中率。测量：主机层的提升政策（第一次命中提升对照第二次命中）对照命中率与主机流量。测量：已提交列表上缓存感知路由器的负载上限对照命中率与尾延迟。开放：用键上的简单差分码压缩主机层的块，并在 12.7 的任务上以两种比特率测量质量变化（小规模的 CacheGen 想法）。
**作者笔记：** 卸载分析把链路带宽与重计算成本比较，从不与高带宽显存（high-bandwidth memory, HBM）带宽比较。延迟 `α` 在小 `n` 时要紧；`n` 上的交叉就是它显现之处。主机层需要锁页内存；可换页拷贝是慢的那一行，只展示一次。NVMe 测量先丢掉页缓存。从主机层取来的块必须在相同逻辑位置被采纳（`adopt_prefix`），一项测试核对 logit 等于未中断的运行。一块 16 GB GPU 上两个 vLLM 副本在各 6 GiB、Qwen3-0.6B 下放得下；路由器是笔记本自己的 `ReplicaRouter`，生产路由器连同其政策被点名（`sgl-router` README 的 `cache_aware` 政策偏好持有最长已缓存前缀的引擎；Dynamo 的路由器把缓存感知预填充成本对照解码负载打分；Preble 是研究形式）。池化存储实验臂用硬件章的网络行模拟；LMCache 与 Mooncake Store 被通读，不装在 T1 路径上。CacheGen 与 CacheBlend 各用一段描述其只差一处，不实现。不要重教：层的推导、Che、分配器。库新增：`d2l.TieredKV`、`d2l.two_tier_hit_rate`、`d2l.kv_transfer_time(n_tokens, k_kv, link, layers=1, pipelined=False, prefill_time=None)`（所有者在这里；13.8 导入）、带 `round_robin`、`least_loaded`、`prefix_hash`、`cache_aware` 的 `d2l.ReplicaRouter(policy)`、`d2l.ReplicaSim`；工件：层计时、分层缓存行、副本模拟表。蓝图 ch13 13.3（13.3.7、D4）与 13.4（13.4.5、`ReplicaRouter`、`kv_transfer_time`）是来源，汇集在这里。
**来源：**
- 论文：[Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving](https://arxiv.org/abs/2407.00079)（带缓存感知调度的全局缓存池，生产范例）；[CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving](https://arxiv.org/abs/2310.07240)（为传输压缩缓存）；[CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion](https://arxiv.org/abs/2405.16444)（带部分重计算的非前缀复用）；[Preble: Efficient Distributed Prompt Scheduling for LLM Serving](https://arxiv.org/abs/2407.00023)（跨副本的前缀感知调度）；[Llumnix](https://arxiv.org/abs/2406.03243)（跨副本迁移，从 13.5 引用）。
- 代码与文档：[LMCache](https://github.com/LMCache/LMCache)（服务引擎的多层缓存存储）；[Mooncake](https://github.com/kvcache-ai/Mooncake)（Transfer Engine 与 Mooncake Store）；SGLang，[Hierarchical KV Caching (HiCache)](https://docs.sglang.io/advanced_features/hicache.html)（生产两层缓存）；[SGLang router](https://github.com/sgl-project/sglang/tree/main/sgl-router)（其缓存感知政策）；NVIDIA Dynamo，[Router Guide](https://docs.nvidia.com/dynamo/knowledge-base/modular-components/router/router-guide.md)（键值感知路由模式）；[llm-d](https://github.com/llm-d/llm-d)（带缓存感知路由的分布式服务栈，只读）。
- 课程、教程与博客：[CMU 11-868](https://llmsystem.github.io/llmsystem2026spring/)（其带 CacheGen 与 CacheBlend 的键值缓存存储讲义）；[UC Berkeley, Scalable AI](https://scalable-ai.eecs.berkeley.edu/)（其服务讲义中的键值缓存管理）；Smola，[Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/)（拷贝对照重计算）。
-->
