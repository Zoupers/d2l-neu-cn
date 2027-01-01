# 面向推理的量化（Quantization for Inference）
:label:`sec_lm_quant_inference`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“11.1 Quantization for Inference · T1”）。
蓝图：docs/llm/blueprints/ch11_compression.md section 11.1。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 解码（decode）时间跟踪每词元（token）读取的字节，因此仅权重量化加速解码，而同时量化激活（activation）才加速预填充（prefill）与大批量。
**开篇：** 读者有 7.5 的四比特模型（model），以及来自 `sec_hardware` 的事实：单流解码受权重（weight）字节除以带宽约束。开篇单元以 BF16 加载 Qwen3-1.7B，在由其字节计数算出的界旁边打印测得的解码每秒词元，然后把 7.5 的四比特往返施加到每一个线性层，并打印困惑度（perplexity）（还好）与每秒词元（噪声内不变），因为反量化权重又被存成 BF16。本节回答的问题是：要让更小的文件变成更快的模型，必须改变什么；收尾问题是：本应帮助预填充的八比特激活，为何以八比特权重所没有的方式伤害准确率（accuracy）。
**要教的内容：**
- 从微调（fine-tuning）到推理（inference）改变了什么：访存量（memory traffic）与算术速率而不是容量，激活以及权重，按留出质量与速度评判的已校准最终权重；7.5 的 absmax、分块与 NF4 量化器的一段回顾，带表 `tab_lm_q_vs_qlora`。
- 粒度与有效比特：权重的每张量、每通道、每组缩放，以及激活的每词元缩放；对称对照非对称网格；范围裁剪；`b_eff = b + (b_s + b_z)/g`，本章格式在 `tab_lm_q_effbits`（组 128 的 INT4 是 4.125 比特；GGUF Q4_0 是 4.5，Q4_K 是 4.5；MXFP4 是 4.25；NVFP4 是 4.5 加每张量一个浮点数）。
- 仅权重对照权重加激活量化，以及使各自变快的计算核（kernel）：在矩阵乘内部反量化（tinygemm、Marlin）对照带尾声缩放的整数或 FP8 矩阵乘；为何每输入通道的激活缩放不能放进整数尾声，这正是 11.2 解决的问题。
- 一个量化层的屋顶线（roofline）：仅权重格式停止有帮助的批量，以及为何 W8A8 在批量上平坦，帮助预填充而不是小批量解码。
- 作为两级方案的 GGUF 块格式（带亚缩放的超级块），对照真实张量的字节核对，以及为何 `Q4_K_M` 文件混合类型。
- 固定内存预算下比特对照参数：在四吉字节权重下，BF16 的 Qwen3-1.7B、INT8 的 Qwen3-4B 还是 INT4 的 Qwen3-8B 是更好的模型？
**推导：** 量化线性层的速度。权重每参数字节 `w_f`、激活字节 `a_f` 以及格式所用单元的峰值速率 `π_f` 下，`t_f(B) ≥ max((w_f mn + a_f B(m + n))/β, 2Bmn/π_f)`；仅权重格式在小批量至多增益 `16/b_eff`，并在 `B* = π w_f/(2β)` 失去增益；W8A8 在每一个批量增益整数对照浮点的速率比。最小情形：Qwen3-1.7B 的一个 2048 乘 6144 层，在 `B = 1` 与 `B = 256`，用 `tab_gpu_specs` 数字，然后整个模型：绑定的头与嵌入（embedding）仍是 16 比特，因此只量化块把解码加速封顶在字节比之下（12.1 字节核算的算术，用一行预览）。
**笔记本：**
1. 问题：一旦真实计算核读取打包格式，解码速度是否跟随权重字节？模型 Qwen3-1.7B；校准来自 `d2l.calib_tokens`；在 WikiText-2 窗口与 `d2l.EvalSuite(['arc_challenge', 'hellaswag', 'arc_easy', 'piqa'], n=500, seed=0)` 上评估。
2. 先在主机 GPU 上测量拷贝带宽与 INT8 对照 BF16 的速率比，并在每一次模型叠加中使用它们，而不是数据手册值。
3. A 部分，一层：Qwen3-1.7B 的两种 MLP 形状，`B` 从 1 到 512，用于 BF16、INT8 仅权重、INT4 组 128（tinygemm）、INT8 W8A8（动态每词元）与 FP8 W8A8（Ada 上原生；A100 上跳过并打印原因）；七次交错重复。
4. B 部分，模型：BF16；INT8 仅权重；组 32、64、128、256 的 INT4 仅权重（就近取整，torchao 计算核）；W8A8 INT 与 FP8；窗口上带配对区间的困惑度、带配对区间的任务分数、2,048 词元处的预填充每秒词元、批量 1 处带 `d2l.decode_tps`（CUDA 图开启）的解码每秒词元、峰值内存、`b_eff`、解码界的百分比；每个配置一行 `d2l.compression_row`。
5. GGUF 核对：参考 Q8_0 与 Q4_0 量化器（各十行）对照用 `gguf.GGUFReader` 读取的 `Qwen/Qwen3-0.6B-GGUF` 的一个张量，块大小对照 `gguf` 包的大小表断言。
6. 固定内存扫描：Qwen3-0.6B、1.7B、4B 与 8B，在 BF16、INT8 与 INT4 组 128，在权重吉字节对照困惑度的一张平面上（8B 从主机内存加载时量化，因为其 BF16 权重放不进 15 GiB 槽）。
7. 能经受噪声的主张：在一个格式家族内，解码每秒词元按每词元字节排序，落在字节比的约 10% 之内，从不高于重算的界；仅权重加速在测得的 `B*` 之后衰减；INT8 仅权重按配对区间在困惑度上与 BF16 不可区分；相邻组大小仅当其配对区间排除零时才称为不同。在固定字节预算下，更少比特的更大模型在这一家族上获胜或打平（待测；按测得陈述）。
8. 复用部件：`d2l.quantize_blockwise`、`d2l.quantize_nf4`、`d2l.dequantize`、`d2l.QTensor`（7.5）；`d2l.Benchmark`（`sec_perf_model`）；`d2l.load_hf`（1.1）；`d2l.EvalSuite`、`d2l.paired_bootstrap`（1.5）；`d2l.ServingModel`（5.3）用于该层变为计算受限的批量。
**图：** `fig_lm_q_granularity`（一行权重按张量、按通道、组 128 与组 32 量化，画成误差直方图，加上一行激活按词元对照按张量）；`fig_lm_q_layer_speed`（图：每种格式的加速对照批量，带推导的虚线曲线与 `B*` 刻度）；`fig_lm_q_pareto`（图：四种规模与三种格式的困惑度对照权重吉字节，带四吉字节线）。
**重述 / 前向：** `eq_hw_decode_bound`（解码每秒词元至多是带宽除以每词元读取字节）；`subsec_hw-two-workloads`（预填充计算受限，解码带宽受限）；`sec_memory_precision`（字节减半赢两次，在容量与在访存）；7.5 的量化器用一段；`subsec_comp-overhead`（解码循环的 CUDA 图回放，经由 `d2l.decode_tps` 使用）。前向：11.2。
**练习：** 6 到 8。核对：预测 8B 模型在 BF16、W8A16 与组 64 的 W4A16 下、在 3.35 TB/s GPU 上的批量 1 解码上限，然后加上每步读取 20 GB 键值缓存（key–value cache, KV cache）。推导：仅权重格式的 `B*_f = π w_f/(2β)`，以及 W4A16 相对 W8A8 的优势消失的批量；int8 乘积的 int32 溢出界。测量：在运行之前预测 INT4 计算核在主机 GPU 上输给 BF16 的批量，然后扫描到 `B = 2048`，并用反量化开销解释差距。测量：把 `lm_head` 量化到 INT8 与 INT4，并带配对区间报告解码与困惑度变化。开放：选一个内存预算，在 WikiText-2 与一项任务上找出最佳 Qwen3 检查点（checkpoint）、格式与组大小，带半页决定备忘录，点名未测量的内容。
**作者笔记：** 笔记本的第一课是准确率模拟不是加速；保持开篇单元的“每秒词元不变”可见，不要把它调掉。测得的带宽与速率比在每一次叠加中替换数据手册数字（数据手册脊点并不精确）。解码必须用 CUDA 图计时；即时计时在批量 1 藏起字节比（`subsec_comp-overhead`）。`d2l.quantize_blockwise` 的块在行主序展平张量上运行，因此整除 `d_in` 的块大小等于沿输入维的一组；断言 `d_in % block_size == 0`。`torch._int_mm` 有形状限制（最小行数与八的倍数），待对照钉住版本核实；解码路径填充或回退，计时说明是哪一种。FP8 W8A8 在 A100 上按设计跳过（无 FP8 张量核；仅存储加反量化）。量化头与嵌入不成比例地伤害质量，节省少于主体；标准选择跳过 `lm_head` 与嵌入，笔记本说明一次。预量化的 Hub 检查点（`Qwen/Qwen3-1.7B-FP8`、`Qwen/Qwen3-1.7B-GPTQ-Int8`、`Qwen/Qwen3-8B-AWQ`、`Qwen/Qwen3-4B-AWQ`）只是存在性核对，各自包在 try/except 中，若钉住的包集合无法运行则标为 `n/a`。参考实现与容差：参考 `fake_quant` 往返对照 torchao 的反量化权重（码精确相等，缩放在浮点容差内）；`pack_int4` 与 `unpack_int4` 精确。GGUF 字节计数（Q4_0 每 32 个 18 字节，Q8_0 每 32 个 34，Q4_K 每 256 个 144，Q6_K 每 256 个 210）对照 `gguf` 包表断言，而不是写进正文。不要重教：格式（`sec_numerics`）、解码界的推导（`sec_hardware`）、量化器（7.5）。库新增：章笔记中列出的导出，全部 `#@save`；工件 `data/compression_report.jsonl`。硬件回退：若量化张量子类的解码图捕获失败，报告层微基准以及带所述开销的即时解码。蓝图 ch11 11.1 有推导步骤（D1、D2 整数尾声）、规范性导出签名与 GGUF 布局核对；固定内存前沿为方向引用 k 比特缩放定律，并说明一个家族与一个度量没有展示什么。8B 行保留：加载时量化至少需要 20 GB 主机内存（撰写时在构建主机上确认）；若主机做不到，丢掉该行，而不是主张整块 24 GB 卡。
**来源：**
- 论文：[Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877)（仿射方案以及带定点尾声的整数矩阵乘）；[The case for 4-bit precision: k-bit Inference Scaling Laws](https://arxiv.org/abs/2212.09720)（固定总量下比特对照参数；固定内存扫描的方向）；[MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models](https://arxiv.org/abs/2408.11743)（为何打包四比特格式需要自己的计算核，以及批量能长到多大增益才衰减）；["Give Me BF16 or Give Me Death"? Accuracy-Performance Trade-Offs in LLM Quantization](https://arxiv.org/abs/2411.02355)（FP8、INT8 与 INT4 在一个模型家族上的代价，B 部分方向的校准点）。
- 代码与文档：[torchao](https://github.com/pytorch/ao) 及其[文档](https://docs.pytorch.org/ao/stable/index.html)（A 与 B 部分的计算核与配置）；[Marlin](https://github.com/IST-DASLab/marlin)（可选的融合 int4 行）；[llama.cpp](https://github.com/ggml-org/llama.cpp) 与 [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)（步骤 5 的块布局）；[llama.cpp quantize tool README](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md)（`Q4_K_M` 背后的类型混合）；[llm-compressor](https://github.com/vllm-project/llm-compressor)（生产对应物，只读）。
- 课程、教程与博客：[MIT 6.5940](https://hanlab.mit.edu/courses/2026-fall-65940)（量化讲义与实验）；Grootendorst，[A Visual Guide to Quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization)（图的词汇）；Smola，[Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/)（作为代价的访存）。
-->
