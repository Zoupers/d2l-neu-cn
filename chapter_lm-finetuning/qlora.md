# 量化微调（Quantized Fine-Tuning）
:label:`sec_lm_qlora`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“7.5 Quantized Fine-Tuning · T1”）。
蓝图：docs/llm/blueprints/ch07_finetuning.md section 7.6。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 冻结权重（weight）可以以四比特存放，而适配器（adapter）以十六比特训练，存储格式决定误差、字节与速度。
**开篇：** bf16 下的 Qwen3-8B 是 16.4 GB 权重，在任何激活之前就超过一个 15 GiB 槽位，而在 LoRA 下这些权重从不改变。一个单元把一个投影量化到 16 个水平，打印误差，并表明：一块 64 个值共用一个缩放时，若一个离群值定下缩放，这块里的大多数会被舍入到零。悬而未决的问题是适配器必须吸收多少量化（quantization）误差，LoftQ 单元来回答。
**要教的内容：**
- 本部分的量化器，由本节拥有：absmax 与仿射整数网格（缩放与零点）、按张量对照按块的缩放、`QTensor` 布局（码沿输入维每字节打包两个，偶数元素在高半字节，每 64 个一块一个缩放，元数据），以及如何测量误差（相对 Frobenius、信号对量化噪声、逐块保证）。
- NF4：正态分布分位数上的 16 个水平，由块的绝对最大值归一化，因此每个水平被同等频繁地使用；对缩放的双重量化（256 个缩放一块，围绕其均值量化到 8 比特），以及每参数比特核算（NF4 加 fp32 缩放为 4.5，双重量化为 4.127，int4 加 128 一组的 fp16 缩放为 4.125）。
- 在矩阵乘内部反量化，用一个自定义自动微分函数，保存码与缩放而不是反量化后的权重（否则内存收益消失）；梯度（gradient）流向适配器，从不流向码；什么仍留在 bf16（嵌入（embedding）与头，在 8B 上占量化权重字节的 41%）。
- LoftQ：交替量化与残差的秩为 $r$ 的 SVD，使适配器一开始就吸收量化误差；8 位与分页优化器（optimizer）用一段。
- 结果的三种部署（量化基座加适配器、合并后的 bf16、合并再重新量化），以及它们为何不同。
**推导：** 作为等概率箱的 NF4 对照 Lloyd–Max。等概率格子最大化码熵（$\log_2 k$ 比特），而 Lloyd–Max 最小化均方误差（mean squared error）；对 $k = 16$ 的高斯，Lloyd–Max 网格误差为 $0.0095\sigma^2$、熵 3.77 比特，带质心水平的等概率网格为 $0.0222\sigma^2$ 与 4.00 比特。标准正态上的四个水平：等概率边界在 $\pm 0.674$，质心 $\pm 0.32$ 与 $\pm 1.27$，对照 Lloyd–Max 边界 $\pm 0.98$，水平 $\pm 0.45$ 与 $\pm 1.51$。均匀误差 $\Delta^2 / 12$ 与按块 absmax 误差 $(1 - 1/B)\,\mathbb{E}[a_B^2] / (12 q_{\max}^2)$ 从 4.3 重述。笔记本从带偏移 0.9677 的逆正态 CDF 复现 16 个 NF4 值（−1、−0.6962、…、0.7230、1），并与 bitsandbytes 的表比较到 `1e-7`；$B = 64$ 时按块高斯误差：int4 为 0.0116，NF4 为 0.0084，拟合网格为 0.0076（以 $\sigma^2$ 为单位）。
**笔记本：**
1. 问题：15 GiB 之内的 Qwen3-8B QLoRA 是否在同一数据上匹配 Qwen3-1.7B 的 bf16 LoRA，LoftQ 在开始与结束时改变了什么？
2. 模型与数据：三个量化器作用在 Qwen3-0.6B 与 1.7B 权重上，带逐张量误差表（`lm-ch07-quant-errors`）；头条：NF4 加双重量化的 Qwen3-8B-Base（静态权重约 5.7 GiB：6.95B 线性参数按 4.127 比特，加 1.24B 的 bf16 嵌入与头参数），全部线性层上 LoRA 秩 16，分块损失（loss），梯度检查点（gradient checkpointing），微批量 1 到 2，序列 512 到 1,024，分页 8 位 AdamW，至多 100 步，记录 `max_memory_allocated` 与 `max_memory_reserved`；在 Qwen3-1.7B-Base 上约 180 步、每步 8,000 词元（token）的比较，数据顺序相同，随机种子 {0, 1, 2}，学习率（learning rate）取 7.4 的最优：bf16 LoRA、带双重量化的 QLoRA NF4、同样但加 LoftQ（5 次迭代），以及块 64 的 int4 absmax 网格 QLoRA。
3. 核对：4 比特打包与解包精确；逐块保证在一个高斯张量与三个真实 Qwen3 权重的每一块上成立，absmax 元素与零精确；`bitsandbytes.functional.quantize_4bit(w, blocksize=64, quant_type='nf4')` 在相同码上产生至少 99.99% 相同的码，以及逐位相同的反量化（它的双重量化使用动态 8 位映射，因此带上它时相对差至多 `5e-3`，待校准）；torchao 的 `NF4Tensor` 作为第二预言机；`QuantLinear` 的前向精确等于 `F.linear(x, dequantize(q))`，反向在 fp32 下到 `1e-5`，权重梯度为 `None`，10 步后码逐字节相等，适配器梯度有限；自定义函数的峰值内存低于八块堆叠上的朴素路径；LoftQ 第一次迭代的误差在 20 个权重上至多等于普通量化误差。
4. 能经受噪声的主张：8B QLoRA 运行的峰值内存在 15 GiB 之下（一次确定性测量，allocated 与 reserved 都报告）；在 1.7B 上，带双重量化的 NF4 在验证损失上落在 bf16 LoRA 的三种子噪声之内，线性层基座内存约低 3.5 倍；同等存储下 NF4 的权重与输出误差低于 int4，损失差距方向随之；LoftQ 缩小第 0 步损失差距，结束时优势更小或没有。
5. 复用：`d2l.LoRALinear`（量化基座用 `merged_weight`）、`d2l.add_lora`、`d2l.sft_train`、`d2l.ft_memory`（增加 `quant`）、`d2l.fake_quant_fp4`（4.3）用于存储表的类 MXFP4 行，以及 `d2l.Benchmark` 与 `d2l.chip_specs` 用于反量化代价单元。
**图：** `fig_lm_nf4_entropy`（NF4 的 16 个水平旁是高斯上的 Lloyd–Max 与 int4 网格）；`fig_lm_quant_blocksize`（图：按块大小与缩放格式，相对误差对照每参数比特）；`fig_lm_qlora_memory`（图：三种序列长度下，1.7B bf16 LoRA、1.7B QLoRA 与 8B QLoRA 的预言对照测得峰值内存）。
**重述 / 前向：** 4.3 的按块缩放误差（每块一个缩放，因此误差取决于块的范围；均匀网格为 $\Delta^2 / 12$）；`sec_numerics`（指数决定范围，尾数决定精度；fp16 缩放在 65,504 以上饱和）。前向：11.1（推理（inference）时的同一套量化器，那里激活与速度要紧）。
**练习：** 6 到 8。推导：标准正态上四个水平的 Lloyd–Max；双重量化省下的比特（每参数 0.373，8B 为 0.32 GB）；朴素对照融合矩阵乘的反量化字节，以及各自受限的区间。测量：双重量化的节省与误差；8B 的 `down_proj`（50,331,648 个参数：bf16 为 100.66 MB，NF4 为 28.31 MB，双重量化为 25.96 MB）。开放：吸收一层量化误差所需的秩，作为块大小的函数。
**作者笔记：**
- 头条是 15 GiB 之内 NF4 的 Qwen3-8B；蓝图里整张 24 GB GPU 上的 Qwen3-14B 已去掉，其算术（14B 按 4.127 比特：静态 9.93 GB）可以出现在练习里。8B 静态估计（约 5.7 GiB）在序列 1,024 加检查点下给适配器、激活与 logit 留出空间；笔记本报告能放下的最大序列长度。
- “4 比特”忽略缩放（0.125 到 0.5 比特）；NF4 是熵最优，不是误差最优；前向里一次普通自动微分的反量化会保存反量化权重并抹掉内存收益；嵌入与头留在 bf16，并占字节的很大份额；适配器加在量化上与合并后的 bf16 是不同的模型（model）（两者都报告；绝不要“合并进 NF4”）；半字节顺序与块轴在库之间不同（对字节做断言）；LoftQ 改变学习率敏感度。
- `QTensor` 布局是第 11 章与第 12 章读取的契约（12.1 的 int4 解码器读取沿 `in_features` 打包的 `codes`，组缩放形状为 `[out, in/block]`）；若那些章需要另一种半字节顺序（Marlin、torchao），它们用一个有文档的函数重新打包；本节未经编辑不得改布局。每个 Qwen3 投影宽度（1,024 到 12,288）都是 {16, 32, 64, 128, 256} 中每个块大小的倍数；`n % block_size != 0` 会抛出。
- 参考实现：bitsandbytes 0.50.2（`BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)`、`prepare_model_for_kbit_training`、`optim='paged_adamw_8bit'`；预言机 logit 在 bf16 下相对误差在 `1e-2` 之内，待校准）、torchao 0.18.0 的 `NF4Tensor`（块 64，缩放块 256）、PEFT LoftQ（`init_lora_weights='loftq'`、`LoftQConfig`）。若构建机上没有能对上钉住 torch 的 bitsandbytes 轮子，跳过它的预言机与分页优化器演示，保留 torchao。
- 范围：只谈冻结权重存储；激活、校准（calibration）、离群值、GPTQ 与 AWQ、旋转、速度与键值缓存（key–value cache, KV cache）属于第 11 章与 12.1；交接表 `tab_lm_quant_handoff` 说明每一项由哪一节拥有。
- 行数预算超过 150 行；若需要，编辑删减把 LoftQ 与 8 位优化器移到练习。
- 不要重教：浮点格式（`sec_numerics`）、按块缩放误差（4.3）、LoRA 层（7.4）。此处新的：整数与码本网格、NF4、双重量化、反量化矩阵乘、LoftQ、三种部署。
- 蓝图：ch07 §7.6（完整布局契约与存储表、四条布局保证、带数字的 D1 到 D5、四个 1.7B 臂与三种部署、`tab_lm_quant_bits`、`tab_lm_quant_error`）。
**来源：**
- 论文：[QLoRA](https://arxiv.org/abs/2305.14314)（NF4、双重量化、分页优化器）；[8-bit Optimizers via Block-wise Quantization](https://arxiv.org/abs/2110.02861)（优化器状态一侧）；[LoftQ](https://arxiv.org/abs/2310.08659)（感知量化的适配器初始化）；[The case for 4-bit precision: k-bit Inference Scaling Laws](https://arxiv.org/abs/2212.09720)（为何四比特是通常的最优）。
- 代码与文档：[bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes)（NF4 计算核（kernel）以及从其源码读出的半字节顺序）；[QLoRA reference code](https://github.com/artidoro/qlora)；[PEFT quantization guide](https://huggingface.co/docs/peft/developer_guides/quantization)；[torchao](https://github.com/pytorch/ao)（`NF4Tensor`，第二预言机）。
- 课程、教程与博客：[A Visual Guide to Quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization)（Maarten Grootendorst）；[Making LLMs even more accessible with bitsandbytes, 4-bit quantization and QLoRA](https://huggingface.co/blog/4bit-transformers-bitsandbytes)。
-->
