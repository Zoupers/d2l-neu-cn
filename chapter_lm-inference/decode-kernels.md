# 解码注意力计算核（Decode Attention Kernels）
:label:`sec_lm_decode_kernels`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“12.2 Decode Attention Kernels · T1”）。
蓝图：docs/llm/blueprints/ch12_inference.md section 12.1。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 解码（decode）以每头一个查询（query）做注意力（attention），因此给每个头一个线程块的计算核（kernel）在长上下文（context）下让 GPU 的大部分闲着；把缓存跨块切开并合并它们的 softmax 统计，以满带宽读取缓存。
**开篇：** 读者有 12.1 的解码器，在短提示下处于界的所述比例。开篇单元用缩放点积计算核给 Qwen3-0.6B 在批量 1、上下文 512、8,192 与 32,768 词元（token）的一步解码计时，从账本打印每步读取的缓存字节，并表明注意力计算核在该步中的份额从可忽略增长到大部分，而其达到的带宽是 GPU 的一小部分。问题是：读取 0.9 GB 缓存为何比读取 1.2 GB 权重（weight）慢许多倍；收尾问题是：当缓存不是一块连续板时，计算核必须做什么。
**要教的内容：**
- 解码注意力的形状：查询 `[b, H_q, 1, d]` 对照缓存 `[b, H_kv, L, d]`；FlashAttention 风格计算核的网格是 `b × H_kv` 个块，因此批量 1 时 Qwen3-0.6B 的八个键值头占用 128 个流式多处理器中的八个；少数块可达到的带宽是设备的一小部分。
- Split-KV（Flash-Decoding）：把 `L` 轴分成 `s` 块，每块并行运行在线 softmax 累加器，每块写一个 `(m, l, o)` 三元组，并用 `sec_attention-at-scale` 跨瓦片所用的同一重缩放规则合并；从批量、键值头与 SM 数选择 `s`；合并的额外流量（每头 `s (d + 2)` 个浮点数）。
- GQA 打包：共享一个键值头的 `g` 个查询头成为瓦片的行维，因此键值字节每组读一次，而不是每个查询头一次；为何这对 `g = 2` 的带宽要紧，对 `g = 8` 更要紧。
- Triton 计算核：唯一允许超过 30 行的单元；`(batch, KV head, split)` 上的程序 id、带运行最大值的键块循环、部分统计的存储，以及一个小的合并计算核；在 `kv_len` 处掩码（mask），使填充列什么也不贡献。
- 从页读取：带块表间接寻址的同一计算核（`physical = table[j // B]`），这正是第 13 章分页缓存所需；间接寻址对照连续板的代价。
- 作为预言机与量尺的生产计算核：`flash_attn_with_kvcache`、FlashInfer 的计划并运行接口（固定形状图带可变长度、其自身的切开启发式），以及各自在笔记本计算核之外增加什么。
**推导：** 作为并行度函数的带宽。若一个线程块至多维持 `β_1` 字节每秒、设备维持 `β`，`p` 个块的网格以 `min(p β_1, β)` 读取，因此缓存读取花费 `b L k_KV / min(p β_1, β)`，其中 `p = b H_kv s`；达到设备带宽所需的切开是 `s ≥ β/(b H_kv β_1)`，合并增加 `s H_kv (d + 2)` 个浮点数的流量，在 `s (d + 2) ≪ L d` 时可忽略。最小情形：`b = 1`、`H_kv = 8`、128 个 SM、`β_1 ≈ β/128`：十六次切开填满设备；在 `L = 8,192`、`d = 128` 时合并流量低于缓存字节的 0.01%。
**笔记本：**
1. 问题：split-KV 是否把长上下文下的解码一步带到账本的界，在什么批量它不再要紧？Qwen3-0.6B 在批量 1 至多 32,768 词元、批量 8 至多 8,192；Qwen3-4B 在批量 1 至多 16,384（权重 8 GB 加 2.4 GB 缓存）。
2. 正确性：Triton split-KV 计算核对照 float32 缩放点积注意力，在每行 `kv_len` 变化的随机缓存上（BF16 输入、float32 累加下相对误差低于 `1e-4`），切开 1、4、16 与 64，包括 `kv_len` 不是块倍数的行。
3. 按层与按步计时的注意力变体：`einsum`、PyTorch SDPA、笔记本计算核在 `s` 属于 {1, 4, 16, 64}、若已安装则 `flash_attn_with_kvcache` 与 FlashInfer；从账本缓存字节得到的达到带宽。
4. 分页变体：经由随机块表读取的同一计算核（块大小 16），对照连续板计时；间接寻址代价作为比例。
5. 整个解码器：12.1 的图化 `FastGenerator`，`attn='split_kv'` 对照 `'sdpa'`，跨上下文；每上下文账本界的百分比。
6. 能经受噪声的主张：在批量 1 与 32,768 词元，split-KV 步达到带宽界的所述比例，而单块计算核达到一小部分（待测；方向是 Flash-Decoding 的）；一旦 `b H_kv` 接近 SM 数，增益消失（对照推导的 `s` 测量）；分页读取在块大小 16 花费测得的几个百分点（方向：小；待测）。
7. 复用部件：`d2l.FastGenerator`、`d2l.decode_ledger`、`d2l.bench_decode`（12.1）；重述的 `sec_attention-at-scale` 在线 softmax 累加器；`d2l.Benchmark`。
**图：** `fig_lm_split_kv`（一个查询对照切成块的缓存，每块带其 `(m, l, o)`，以及合并）；`fig_lm_decode_grid`（批量 1 下线程块网格对照 128 个 SM，带与不带切开）；（图）注意力变体的步时对照上下文，带带宽界。
**重述 / 前向：** `sec_attention-at-scale`（`eq_online-softmax`、`fig_online-softmax`：分块累加器及其重缩放规则，用作合并；FlashAttention 作为拟合到内存层次的同一调度）；`subsec_kv-head-sharing`（GQA 在 `g` 个查询头之间共享一个键值头）；`subsec_hw-gpu`（流式多处理器，有多少个）。前向：13.3（分页变体所读的块表）。
**练习：** 6 到 8。核对：批量 4、8 个键值头、无切开时的线程块数，以及它们占用 132-SM 设备的比例。推导：作为批量与键值头函数的填满设备的切开，以及单次切开就够的批量。推导：两个部分 `(m, l, o)` 三元组的合并，以及它等于完整 softmax（重缩放恒等式）。测量：32,768 词元下切开从 1 到 256 对照步时；拐点对照预测。测量：块大小 1、16 与 256 的分页计算核对照连续计算核。开放：读取带每词元缩放的 int8 键与值并在寄存器中反量化的变体（12.6 的钩子），对照 BF16 计算核匹配并计时。
**作者笔记：** 计算核就是课；保持可读（程序 id、一个循环、一次存储、一次合并），并把不是该想法的每一项优化（瓦片调参、软件流水线）放进一句并指向 FlashInfer。掩码：一行的有效键在 `kv_len[row]` 结束，完全落在其后的切开必须写 `m = −inf, l = 0`，使合并忽略它们；带参差 `kv_len` 的测试抓住差一错误。GQA 打包要求一组的 `g` 个查询头在内存中连续；1.2 的 `Qwen3Attention` 布局满足这一点，测试检查头顺序。Triton 版本：钉住它；计算核按 `(block size, d)` 编译，第一次调用的编译时间从计时中排除。`l` 与 `o` 的 float32 累加，带 BF16 加载；BF16 累加器在长上下文下通不过容差，笔记本展示一次。若想要 12.3 的确定性，切开数不得依赖于批量组成：使用固定切开大小（因此切开数只依赖于 `kv_len`），并在这里用一句说明，因为 12.3 在其上构建。FlashInfer 与 `flash_attn` wheel 可能在构建镜像上缺失；两行都是可选的，静默省略。在 A100 上（T2，可选），界线改为 1,555 GB/s，SM 数改为 108。不要重教：在线 softmax、GQA、CUDA 图。库新增：`d2l.split_kv_attention`（Triton，`#@save`）、`d2l.merge_splits`、`d2l.paged_decode_attention`（块表变体，由 13.3 作为 `PagedKV` 背后的计算核复用；参考聚集 `d2l.paged_attention_ref` 仍由 13.3 拥有）。兑现 attention/further-reading.md:252 的承诺（“用于解码的计算核，把缓存跨线程块切开并从页读取”）。分页变体的块大小是参数，默认是 13.3 的 16。
**来源：**
- 论文：[FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving](https://arxiv.org/abs/2501.01005)（一个引擎中的解码形状注意力、split-KV 与块稀疏分页布局）；[FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608)（生产计算核在 Hopper 上增加什么，仅为对照而引用）；[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)（分页读取，用于步骤 4）。
- 代码与文档：[Triton](https://github.com/triton-lang/triton) 及其[教程](https://triton-lang.org/main/getting-started/tutorials/index.html)（融合注意力教程是计算核的起点）；[flash-attention](https://github.com/Dao-AILab/flash-attention)（`flash_attn_with_kvcache`，预言机）；[FlashInfer](https://github.com/flashinfer-ai/flashinfer)（计划并运行的解码计算核，生产比较）；vLLM，[Paged Attention](https://docs.vllm.ai/en/latest/design/paged_attention.html)（分页解码计算核的逐步描述）。
- 课程、教程与博客：PyTorch，[Flash-Decoding for long-context inference](https://pytorch.org/blog/flash-decoding/)（想法及其测量）；[CS336](https://cs336.stanford.edu/)（其计算核与 Triton 讲义及其系统作业的 FlashAttention-2 计算核，本节计算核在解码侧补充它）；[CMU 11-868](https://llmsystem.github.io/llmsystem2026spring/)（在 GPU 上加速 Transformer）。
-->
