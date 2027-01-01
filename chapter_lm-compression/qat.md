# 量化感知训练与原生低比特格式（Quantization-Aware Training and Native Low-Bit Formats）
:label:`sec_lm_qat`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“11.5 Quantization-Aware Training and Native Low-Bit Formats · T1”）。
蓝图：docs/llm/blueprints/ch11_compression.md section 11.5。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 经由模拟量化器训练模型（model），带直通梯度（gradient），恢复校准恢复不了的东西，而模型现在交付的格式是模型被训练去拟合的块缩放四比特格式。
**开篇：** 读者有 11.3 的 int4 GPTQ 模型，它丢掉了一点困惑度（perplexity），任何校准集都恢复不了，以及 7.5 的经验：冻结量化权重（weight）上的适配器（adapter）能学习。开篇单元打印 Qwen3-0.6B 在 int4 下的三个困惑度：就近取整、GPTQ，以及 GPTQ 之后带量化器在前向中的几百步训练。问题是：导数为零的取整步骤，梯度如何穿过；收尾问题是：训练好的模型应当以哪种格式交付。
**要教的内容：**
- 前向中的伪量化，带潜在全精度权重，反向中的裁剪直通估计量（梯度在裁剪范围内通过，范围外为零），以及作为只差一处改进的可学习每组缩放；估计量是什么的梯度。
- 公平比较：匹配的词元（token）与优化器（optimizer）步数、在相同词元上训练的 BF16 对照（使领域适配不被记到量化感知账上），以及冻结量化权重上的适配器（7.5）作为第三臂；训练后的转换必须在测量任何速度之前精确复现伪量化前向。
- 量化感知蒸馏（distillation）：相同训练，带对照冻结 BF16 模型作为教师的 KL 损失（loss）；Nemotron 3 Nano 到达 NVFP4 的路线（待在 Nemotron 3 报告中确认的事实）。
- 作为部署目标的块缩放格式：MXFP4（E2M1 元素、32 的块、2 的幂共享缩放）与 NVFP4（16 的块、E4M3 块缩放以及每张量一个 float32）；缩放规则及其隐含的裁剪；已发布模型把哪些张量保持在 16 比特；gpt-oss 只把其专家矩阵以 MXFP4 交付，别无其他；Blackwell 上的原生算术，Ada 与 A100 上的模拟。
- 三值权重（BitNet b1.58）用一段，带 absmean 量化器，并陈述这类模型从一开始就在循环中带量化器训练；练习推导最优三值缩放。
**推导：** 作为替代目标梯度的直通估计量：裁剪范围内的恒等，因此在 absmax 缩放与 `clip = 1` 下权重梯度是恒等，在学到的缩放下 `[−n, p]·s` 之外的条目得到零权重梯度与非零缩放梯度（LSQ 规则）。最小情形：`u ∈ [−6, 6]` 上的三比特阶梯，画出真实导数、估计量与缩放导数。第二，短：MX 缩放规则的裁剪比例作为块最大值的函数（`κ = 6/r`），带对数均匀最大值的数值情形。
**笔记本：**
1. 问题：在匹配预算下，经由量化器训练是否胜过 int4 的训练后量化，胜过多少？经由 `d2l.load_qwen3` 的 Qwen3-0.6B，带 float32 主权重（master weight）、BF16 自动混合精度与激活检查点（activation checkpointing）（峰值在 14 GiB 内）；与校准抽取及评估切片不相交的 FineWeb-Edu 训练切片；WikiText-2 与留出的 FineWeb-Edu 切片；11.1 的任务套件。
2. INT4 组 128 的臂：(A) BF16 基座；(B) 用同一循环训练的 BF16 对照；(C) 就近取整；(D) 来自 11.3 的 GPTQ；(E) GPTQ 加全部线性层上秩 32 的 LoRA；(F) 带裁剪估计量的全权重量化感知训练；(G) 带对照冻结 BF16 模型的 `d2l.kd_loss` 的量化感知蒸馏。学习率（learning rate）在留出的 FineWeb-Edu 验证切片上选择（不是 WikiText-2），E、F 与 G 用同一两点网格；`STEPS` 设定使一次运行约两分钟；对 E、F 与 G 中最好的重复随机种子 1。
3. 对 F 与 G，记录逐层位移 `‖W − W₀‖/‖W₀‖` 以及从初始最近取整码改变的码比例；用 `d2l.qat_export` 导出，核实打包模型的前向精确等于伪量化前向，并用 11.1 的 int4 计算核（kernel）给一行计时。
4. 块格式：为 MXFP4、MXFP8 与 NVFP4 模拟 `d2l.quant_mx`，作为 Qwen3-0.6B 与 1.7B 的训练后量化（仅权重），对照匹配有效比特下组 64 与 32 的 INT4；然后用 HTTP 范围请求读取 gpt-oss-20b 的第 0 层专家张量（`d2l.read_safetensors`，约 0.45 GB），用 `d2l.decode_mxfp4` 解码，并打印码与指数直方图以及检查点（checkpoint）的每参数有效比特（专家是 4.25 比特；注意力（attention）、路由器（router）、嵌入（embedding）与头是 BF16）。
5. 在 `FULL=True` 下，用在 INT4 选好的学习率，在 INT3 组 128 重复 C 到 G。
6. 能经受噪声的主张：每一处差异在窗口上配对自助；E、F 与 G 的排序仅当两个种子与配对区间都一致时才陈述；若区间这么说，“量化感知训练在两分钟预算内于 int4 不胜过 GPTQ”是可接受的结果，三比特的增益预期更大（方向来自 LLM-QAT 与 ParetoQ；待测）。
7. 复用部件：11.1 的辅助函数与 `d2l.effective_bits`；`d2l.quantize_model_gptq`（11.3）；`d2l.kd_loss`（9.1）；`d2l.add_lora`（7.4）；`d2l.load_qwen3`（1.2）；`d2l.paired_bootstrap`、`d2l.EvalSuite`（1.5）。
**图：** `fig_lm_qat_ste`（三比特阶梯，带真实导数、直通导数与缩放导数）；`fig_lm_mx_formats`（MXFP4 下 32 个值的一块与 NVFP4 下 16 个值的一块：元素、共享缩放、裁剪区域）；（图）INT4 下臂 A 到 G 的 WikiText-2 困惑度柱，带配对区间误差棒（以及 `FULL` 下的 INT3）。
**重述 / 前向：** `sec_custom_layer`（直通估计量与 `RoundSTE` 单元；本节只定义其三行裁剪变体）；4.3 的块缩放误差及其模拟器（本节重述该误差，并把模拟器扩展到 MXFP4、MXFP8 与 NVFP4 权重）；`subsec_mdl-distillation`（软目标蒸馏）；7.5 的冻结量化权重上的适配器。前向：无。
**练习：** 6 到 8。核对：为何在 absmax 缩放与 `clip = 1` 下权重梯度是恒等，学到缩放时什么改变。核对：“以 MXFP4 发布”的模型把哪些张量存成四比特，以及整个文件的有效比特。推导：MX 规则的损失是 `κ = 6/r` 的函数，以及对对数均匀块最大值的裁剪比例。推导：高斯权重下三值量化器的 MSE 最优阈值与缩放，对照 absmean 规则。测量：两个学习率下翻转码比例对照训练步，以及它是否饱和。测量：从 MXFP4 训练后模型出发、循环中带 MX 量化器的 100 步恢复，对照相同有效比特下组 64 的 INT4。开放：在 BF16 模型自己生成的文本上做无数据量化感知蒸馏（LLM-QAT 配方），对照 INT3 下在 FineWeb-Edu 上的蒸馏。
**作者笔记：** 没有 BF16 对照就把量化感知训练与训练后量化比较，会把领域适配记到量化感知账上；对照不是可选的。在验证集上选择学习率，从不在 WikiText-2 上；每一臂使用相同数据顺序。冻结量化权重上的适配器不能改变基座的网格分配；当 E 输给 F 时说明这一点。伪量化困惑度不是已部署结果：转换、精确核对打包模型，然后用 11.1 的计算核计时。“MXFP4”不是一个数字：块大小与缩放格式决定误差，MXFP4 与 NVFP4 在二者上都不同。不要把 Ada 或 A100 运行称为“原生 FP4”；算术是模拟的，至多存储是原生的（蓝图 ch11 “Compute plan” 表，在 11.1 复现为 `tab_lm_q_hw`）。gpt-oss 的 MXFP4 专家没有 BF16 孪生，因此重新量化一份副本测量的是模拟器，不是训练配方。16 比特模型的三值训练后量化不是 BitNet；那些模型从一开始就带量化器训练。LSQ 与分离的 absmax 缩放是不同估计量；标明哪一个产生了一个数字。内存：0.6B 参数的 float32 主权重、梯度与 AdamW 状态约 9.6 GB；若超过 14 GiB，使用 8 比特优化器（7.5）或带累积的更小批量，保持匹配预算规则。gpt-oss 端到端运行（约 13 到 14 GiB 加键值缓存（key–value cache, KV cache），Triton 3.4 或更新）是可选的，由 `torch.cuda.mem_get_info` 守卫；张量级检视是交付物。`read_safetensors` 可能被 Xet 后端存储拒绝；回退到下载分片 0（约 5 GB）并打印确认。OCP MX 转换规则（取整、块最大值的处理）必须由作者对照规格 PDF 核对；仅当不同时才改变 `quant_mx('mxfp4')` 的缩放规则。Nemotron 3 报告是量化感知蒸馏到 NVFP4 的来源；作者在引用之前在报告中确认配方（`sota.md` B4 中的二手覆盖不可引用）。不要重教：估计量、格式、4.3 的块缩放误差。库新增：`d2l.FakeQuantSTE`、`d2l.FakeQuantLinear`、`d2l.quant_mx`、`d2l.decode_mxfp4`、`d2l.read_safetensors`、`d2l.qat_export`、`d2l.ternary_absmean`；工件：训练日志、gpt-oss 第 0 层统计 JSON、若低于 100 MB 则可选的 QAT 码与缩放。蓝图 ch11 11.5 有推导 D1（裁剪估计量、LSQ）与 D2（MX 缩放规则）、从 safetensors 头核实的 gpt-oss 张量形状，以及练习草图。
**来源：**
- 论文：[Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation](https://arxiv.org/abs/1308.3432)（直通估计量）；[Microscaling Data Formats for Deep Learning](https://arxiv.org/abs/2310.10537)（MX 格式）；[gpt-oss-120b & gpt-oss-20b Model Card](https://arxiv.org/abs/2508.10925)（专家以 MXFP4 交付的已发布模型）；[Nemotron 3 technical report](https://arxiv.org/abs/2512.20856)（生产中的 NVFP4 训练与量化感知蒸馏路线；在报告中确认配方）；[LLM-QAT: Data-Free Quantization Aware Training for Large Language Models](https://arxiv.org/abs/2305.17888)（开放练习背后的无数据蒸馏配方）；[ParetoQ: Improving Scaling Laws in Extremely Low-bit LLM Quantization](https://arxiv.org/abs/2502.02631)（一到四比特的训练感知比较；三比特方向）；[The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits](https://arxiv.org/abs/2402.17764)（三值权重，用于练习）。
- 代码与文档：[torchao](https://github.com/pytorch/ao)（QAT 准备与转换流程，转换交叉核对）；[NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer)（厂商库中的 FP8 与 NVFP4 量化以及量化感知蒸馏，只读）；[gpt-oss-20b on the Hub](https://huggingface.co/openai/gpt-oss-20b)（步骤 4 的 MXFP4 张量）；[BitNet inference code](https://github.com/microsoft/BitNet)（用于三值练习）。
- 课程、教程与博客：[MIT 6.5940](https://hanlab.mit.edu/courses/2026-fall-65940)（量化感知训练讲义与实验）；PyTorch，[Quantization-Aware Training for Large Language Models with PyTorch](https://pytorch.org/blog/quantization-aware-training/)（端到端流程以及 QAT 相对 PTQ 在 Llama 3 上恢复了什么）；NVIDIA，[NVFP4 Trains with Precision of 16-Bit and Speed and Efficiency of 4-Bit](https://developer.nvidia.com/blog/nvfp4-trains-with-precision-of-16-bit-and-speed-and-efficiency-of-4-bit/)（NVFP4 格式以及哪些张量保持更高精度）。
-->
