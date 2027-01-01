# 服务多个适配器（Serving Many Adapters）
:label:`sec_lm_multi_model_serving`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“13.9 Serving Many Adapters · T1”）。
蓝图：docs/llm/blueprints/ch13_serving.md section 13.5。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 共享一个基座模型的微调（fine-tuning）变体可以共享一个批量（batch），因为只有低秩项依赖请求，服务许多适配器（adapter）的成本是每个不同适配器的字节，而不是算术。
**开篇：** 读者有第 7 章在一个基座模型上的八个适配器，开篇单元打印 Qwen3-0.6B 八份完整拷贝的内存、一个基座加八个适配器的内存，以及一台在请求交错时靠合并与取消合并一次服务一个适配器的引擎的解码（decode）吞吐量：适配器放得下且还有余量，串行引擎的吞吐量随在飞适配器数下降。问题是一个批量能携带多少适配器以及付出什么，收尾问题是在一个适配器下算出的前缀对另一个是否还有价值。
**要教的内容：**
- 为何适配器共享一个批量：`y = x Wᵀ + s (x A_aᵀ) B_aᵀ`，基座项对每个词元（token）相同，低秩项按请求；合并服务（每词元免费，每个副本一个适配器）对照未合并服务（该步中每个不同适配器额外 `r(d_in + d_out)` 个权重）；一种流量混合想要哪一个区间。
- 计算批处理项的三种方式：按适配器分组（每个适配器段两次小矩阵乘；每个适配器读一次）、按词元收集（一次启动，每词元读一个适配器），以及稠密掩码（全部常驻适配器，两次稠密乘积）；生产计算核（kernel）（SGMV、BGMV、引擎自己的）作为前两种的融合形式。
- 引擎中的适配器：步批量中每词元一个适配器编号、作为带最近最少使用驱逐并为正在运行请求钉住的缓存的常驻适配器池、等待一个槽的准入、预取；池命中率的 Che 近似（13.4）；20 MB 适配器对照 350 MB 适配器的加载停顿。
- 缓存正确性：任何适配器都改变其后每一层的键与值，因此前缀缓存键包含适配器（13.4 的 `key_prefix`），没有它的缓存返回错误激活，而不是过期激活；适配器权重与缓存块在一个池中的统一分页。
- 一段关于模型之间的路由与级联（cascade）（一个便宜模型作答，并在置信信号上升级；路由器在生成之前挑选模型），陈述预言机界与随机混合线，评估留给一道练习。
**推导：** 异构批处理的字节。对一个带 `T` 个词元、`A_dist` 个秩为 `r` 的不同适配器以及 `N` 个常驻适配器的投影，分组批处理读取 `2 A_dist r (d_in + d_out)` 字节，对照基座的 `2 d_in d_out`，按词元收集读取 `2 T r (d_in + d_out)`，稠密掩码读取 `2 N r (d_in + d_out)`；在 Qwen3-0.6B 的七个投影、`r = 16` 上，分组开销是基座字节的 `0.0229 A_dist`，因此分组批处理在约 44 个不同适配器时把解码字节加倍，而串行合并花费约 `A_dist` 次权重遍历，并对每一个 `A_dist ≥ 2` 都输掉。最小情形：`T = 32`、`A_dist = 4`、`N = 16`，按字节与启动排序。
**笔记本：**
1. 问题：解码步时如何随一批中不同适配器数增长，批处理引擎能否在串行引擎输掉之处保住其有效吞吐？Qwen3-0.6B 经由带 `d2l.attach_adapters` 的 `RaggedLM`；全部七个投影上的秩 16 适配器（计时用随机，正确性用 7.4 训练好的秩 8 适配器 `lm-lora-r1-demo` 零填充到 16）；主机内存中 64 个适配器上的 16 槽池。
2. 正确性：每一种模式对每个适配器的词元等于合并权重输出（float32，`atol = rtol = 1e-5`），对一个适配器等于 PEFT，对适配器编号为 `−1` 的词元等于基座；在适配器 `a` 下缓存的前缀对 `a` 命中、对 `b` 未命中，没有该键的缓存返回错误词元（展示一次）。
3. 微基准：`T = 32`、`A_dist` 取 {1, 2, 4, 8, 16, 32} 时，分组、收集、稠密掩码、仅基座与串行合并的步时；拟合斜率对照理想的每适配器 0.0229。
4. 曲线：13.2 的调度器，在裁剪 Azure 轨迹上按 Zipf 流行度把适配器分给 64 个适配器，六个负载，三台引擎（仅基座、批处理、串行合并）；池命中率对照槽并带 Che 曲线；带拟合开销的模拟器扫描以及三个现场负载。
5. 能经受噪声的主张：分组步时大约随 `A_dist` 线性增长，斜率靠近理想字节乘以测得的低效；收集即使在一个适配器时也付出与 `T` 成比例的常数；稠密掩码付出常驻计数上的常数；串行合并按 `A_dist` 缩放（测得）；在 Zipf 流行度下，批处理引擎的有效吞吐在负载范围内保持靠近仅基座引擎，而串行引擎的饱和随不同适配器数下降（测得）；池命中率在几个百分点内跟随 Che 近似，20 MB 适配器的加载停顿可忽略（测得；8B 基座上秩 64 的 350 MB 适配器是表中的算术）。
6. 复用部件：`d2l.LoRALinear`、`d2l.add_lora`（7.4）；`d2l.RaggedLM`、`d2l.StepBatch.adapter_ids`、`d2l.ContinuousScheduler`、`d2l.ServeStepModel`、`d2l.SimExecutor`（13.2）；`d2l.RadixCache(key_prefix=...)`、`d2l.che_hit_rate`（13.4）；`d2l.replay`、`d2l.latency_report`（13.1）；用于加载时间的硬件章主机到设备带宽。
**图：** `fig_lm_lora_batch`（一步的词元按适配器分组、共享的基座乘积以及按适配器的低秩乘积）；（图）四种模式相对仅基座的解码步时对照不同适配器，带理想字节线；（图）三台引擎的有效吞吐对照提供负载，以及池命中率对照槽并带 Che 曲线。
**重述 / 前向：** 7.4 的适配器（`lora_A [r, d_in]`、`lora_B [d_out, r]`、缩放、合并与取消合并；不再重教）；`sec_mdl-svd-low-rank`（低秩更新，一句）；`eq_hw_decode_bound`（为何在解码处设定成本的是额外字节而不是额外算术）；13.4 的缓存键与 Che。前向：无。
**练习：** 6 到 8。核对：Qwen3-8B 全部投影上秩 64 适配器的大小，以及它在 25 与 5 GB/s 下的加载时间。核对：对 `T = 32`、`A_dist = 4`、`N = 16`，按字节与启动给三种模式排序。推导：串行合并对照分组批处理的盈亏平衡适配器数，以及为何在解码处把一个占主导的适配器合并进单独一遍从不划算。推导：秩 {8, 16, 32, 64} 在 `r_max` 下共享一个批量时的填充秩开销。测量：按填充对照按秩分组的秩异质性。测量：在第二条流上预取接下来 `k` 个等待请求的适配器，对照 70% 池命中率下的尾首词元时间，先由未命中率与加载时间预测。开放：模型之间的路由与级联：对 Qwen3-0.6B、1.7B 与 4B 在一项可验证任务上，画出置信路由器与学习路由器的准确率对照每查询平均成本，对照随机混合线与预言机界 `p_S + min(δ, q)`，带跨条目的配对区间，并说明级联何时以更低成本胜过单独的强模型。
**作者笔记：** 未合并适配器并不免费：在解码处成本是每个不同适配器的字节，按词元收集再把它乘以批量。当一个适配器主导一个副本的流量时合并是对的；对长尾，批处理是对的；盈亏平衡是流量统计，不是模型性质。跨适配器共享前缀缓存会返回错误激活；适配器身份属于键。填充到 `r_max` 使每个适配器都支付最大秩的字节；按适配器处理秩的分组计算核避免这一点。参考分组模式在大 `A_dist` 下受启动限制，对小池可能看起来比稠密掩码更差；这样说，并把融合计算核点名为补救，而不是去调参考。若 `lm-lora-r1-demo` 不可用，为正确性训练三个一轮适配器（各约两分钟），计时用随机适配器。路由与级联是这里的开放练习，随机线与预言机界的推导在正文中用三句陈述；Qwen3-0.6B、1.7B 与 4B 在 GSM8K 上已提交的逐条输出（`lm-cascade-items`，用 `d2l.generate(..., return_logprobs=True)` 生成并用 `d2l.extract_answer` 评分）在无需现场运行的情况下支持它。vLLM 的适配器服务（`--enable-lora`、`--max-loras`、`--max-lora-rank`）是钉住版本上的生产比较。不要重教：适配器、合并（7.9）、分配器。库新增：`d2l.multi_lora_linear(x, W, A_stack, B_stack, adapter_ids, scale, mode)`、`d2l.AdapterPool`、`d2l.attach_adapters`、`d2l.detach_adapters`、`d2l.cascade_curve` 与 `d2l.pgr`（供练习）；工件 `lm-multilora-timing`、`lm-cascade-items`。蓝图 ch13 13.5 有推导 D1（字节）、D2（作为缓存的池）与 D3（级联成本与准确率）、三种模式的契约、生产旗标清单以及练习草图。
**来源：**
- 论文：[S-LoRA: Serving Thousands of Concurrent LoRA Adapters](https://arxiv.org/abs/2311.03285)（统一分页、异构批处理、适配器感知张量并行）；[Punica: Multi-Tenant LoRA Serving](https://arxiv.org/abs/2310.18547)（分段收集矩阵–向量计算核与多租户调度）；[RouteLLM: Learning to Route LLMs with Preference Data](https://arxiv.org/abs/2406.18665)（路由器及其成本度量，供练习）；[FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance](https://arxiv.org/abs/2305.05176)（级联，供练习）。
- 代码与文档：[S-LoRA](https://github.com/S-LoRA/S-LoRA) 与 [Punica](https://github.com/punica-ai/punica)（参考系统与计算核）；vLLM，[LoRA Adapters](https://docs.vllm.ai/en/latest/features/lora.html)（生产引擎中的适配器服务）；[RouteLLM](https://github.com/lm-sys/RouteLLM)（路由器框架，供练习）。
- 课程、教程与博客：[CMU 11-868](https://llmsystem.github.io/llmsystem2026spring/)（其紧挨服务的 LoRA 与 QLoRA 讲义）；Thinking Machines，[LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)（适配器能捕获什么、不能捕获什么，从 7.4 引用）；[Inside vLLM](https://blog.vllm.ai/2025/09/05/anatomy-of-vllm.html)（适配器进入引擎循环之处）。
-->
