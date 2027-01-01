# CPU 与设备上的推理（Inference on CPUs and Devices）
:label:`sec_lm_on_device`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“12.8 Inference on CPUs and Devices · T0”）。
蓝图：无（计划增加本节）。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 解码（decode）界在任何内存系统上都成立，因此在带宽只有 GPU 十分之一的笔记本上，第 11 章的四比特格式收益最大，而使它们跑起来的计算核（kernel）是整数块点积（integer block dot product）。
**开篇：** 读者有来自第 11 章的四比特检查点（checkpoint）、来自 12.1 的 GPU 解码器，以及一台没有 GPU 的笔记本。开篇单元用一次大数组拷贝测量主机的内存带宽，由该带宽与文件大小算出 Qwen3-1.7B 在 BF16、Q8_0 与 Q4_K_M 下的解码上限，并以三种格式运行 llama.cpp，在每一个上限旁边打印测得的每秒词元（token）。问题是：为何笔记本以可用速度解码四比特模型（model），却不能以可用速度解码十六比特模型；收尾问题是：计算受限的预填充（prefill）把 CPU 留在何处。
**要教的内容：**
- 设备的内存系统：DDR5 与 LPDDR5 带宽（每通道组数十 GB/s）对照高带宽显存（high-bandwidth memory, HBM），Apple 芯片（Apple silicon）上的统一内存（unified memory）（数百 GB/s），内存通道数作为线程必须饱和的并行度；上限 `β/bytes` 与 GPU 上相同，从 `eq_hw_decode_bound` 与 `subsec_hw-cpu` 重述。
- 作为计算核输入的 GGUF 块格式（从 11.1 重述）：带一个缩放（scale）的 32 个一组的 Q8_0 与 Q4_0 块、带亚缩放的 256 个一组的 k 量化（k-quant）超级块，以及 `Q4_K_M` 文件的类型混合；激活（activation）即时量化（quantization）成八比特块，使内循环是整数点积（dot-product）。
- 整数块点积：拆开半字节（nibble），用 SIMD 点积指令（x86 上的 AVX2 或 AVX-512 VNNI，Arm 上的 NEON 点积）把 int4 权重（weight）乘以 int8 激活，在 int32 中累加，再乘以两个块缩放的乘积；NumPy 中的参考实现及其达到的算术强度（arithmetic intensity）。
- 内存映射权重、无拷贝、线程对照通道；为何解码在接近通道数的线程数饱和，而预填充随核数扩展；GPU 或神经引擎（neural engine）在何处要紧（预填充）以及在何处不要紧（长缓存上的单流解码在每一种设备上都受缓存字节约束）。
- 为设备上的字节预算挑选模型：11.1 的固定内存发现重述（更少比特的更大模型）；MLX 作为同一套算术在 Apple 芯片上的对应物；带稀疏（sparsity）从闪存流式读取权重（DRAM 小于模型的设备的只差一处近亲）。
**推导：** CPU 上的解码与预填充时间。解码：`t ≥ max(bytes/β_DDR, 2N/π_int8)`，其中 `π_int8` 是聚合 SIMD 整数速率；`n` 个词元的预填充：`n · 2N/π_int8`，计算受限。最小情形：Q4_K_M 下的 Qwen3-1.7B（约 1.1 GB）在测得的 50 GB/s 上给出批量 1 接近每秒 45 个词元的上限，而在每秒一万亿次运算的聚合速率下，1,000 词元的预填充约需三秒；笔记本代入主机的测得数字。
**笔记本：**
1. 问题：这台主机 CPU 上的解码速度是否跟随文件字节，又在哪一个线程数饱和？经由钉住的 `llama-cpp-python` wheel 的 Qwen3-0.6B 与 Qwen3-1.7B，来自 `Qwen/Qwen3-0.6B-GGUF` 与 `Qwen/Qwen3-1.7B-GGUF` 的 Q8_0 与 Q4_K_M GGUF 文件（加上质量侧的一行 Q2_K），以及本地转换的 F16 文件。
2. 由重复七次的 1 GB 数组拷贝得到的主机带宽（每一个上限所用的数），并打印核数与通道数。
3. 一个 Q4_0 张量（tensor）上 NumPy 中的参考块点积，对照反量化浮点乘积（直到缩放取整都精确）；其吞吐量（throughput）作为主机带宽的比例，以表明为何需要 SIMD 计算核。
4. 每个文件在批量 1 与 512 词元上下文（context）下的解码每秒词元，线程从 1 到核数；另行测量 1,024 词元处的预填充每秒词元；每一种格式在 WikiText-2 窗口上的困惑度（perplexity），经由 llama.cpp 的 logit 使用 11.1 的 `d2l.window_nll`。
5. 能经受噪声的主张：解码每秒词元按文件字节排序，并达到带宽上限的所述比例（待测；该比例是计算核在这台主机上的效率）；线程曲线对解码在接近通道数处饱和，对预填充继续上升（方向；待测）；按配对区间，Q4_K_M 相对 Q8_0 丢掉所述比例的一点困惑度（待测），并且在固定字节预算下，Q4_K_M 的 1.7B 胜过 Q8_0 的 0.6B（待在这一家族上测量；按测得陈述）。
6. 复用部件：`d2l.effective_bits`、11.1 的 GGUF 读取器与参考量化器、`d2l.window_nll`（11.1）、适配到文件字节的 `d2l.decode_ledger`（12.1）。
**图：** `fig_lm_device_blockdot`（一块 Q4 乘一块 Q8：半字节、int8 激活、int32 累加、两个缩放）；（图）解码每秒词元对照文件吉字节，带主机上限线；（图）解码与预填充的每秒词元对照线程。
**重述 / 前向：** `eq_hw_decode_bound` 与 `subsec_hw-cpu`（主机内存带宽与延迟（latency）、钉住内存）；`tab_rules_of_thumb`；11.1 的 GGUF 布局与有效比特；11.1 的固定内存发现；`subsec_model-serving-local`（作为用户如何运行 llama.cpp 与 Ollama，本节链接它们而不重复）。前向：无。
**练习：** 5 到 8。核对：Qwen3-8B 在 Q4_K_M 下、在 100 GB/s 笔记本与 50 GB/s 手机上的解码上限，以及四比特、带 4,096 词元缓存时能放进 16 GB 统一内存的最大模型。推导：Q4 乘 Q8 块点积的算术强度，以及它变为计算受限的 SIMD 速率。推导：CPU 解码转为计算受限的批量，以及为何它远低于 GPU 的。测量：上下文 512、4,096 与 16,384 下的解码对照权重加缓存的字节，以看见缓存在 CPU 上如同在 GPU 上那样接手。测量：若有 Apple 芯片主机，同一批文件经由 MLX，对照其统一内存带宽。开放：把第 11 章迷你作业的压缩 Qwen3-1.7B 部署为 GGUF 文件，对照上限报告每秒词元，并列出每张量的量化类型。
**作者笔记：** 本节是 llama.cpp 在本书笔记本内运行的唯一地方；`sec_model_serving` 与 `subsec_model-serving-local` 拥有使用故事（命令、服务器、Ollama），本节链接它们一次，除线程数与上下文外不谈任何标志。钉住 `llama-cpp-python` wheel 与 GGUF 文件的 Hub 修订；构建盒是 Linux x86 主机（打印 AVX-512 是否可用），macOS 渲染主机仅 CPU，因此 T0 笔记本必须在二者上运行；笔记本打印主机的指令集并在讨论中使用它，而不是断言某一种。测得带宽替换任何数据手册数字；笔记本的带宽依赖于功耗状态，因此在每一个上限旁边打印测得值并重复拷贝。参考块点积是为了理解，不是为了速度；这么说。经由 llama.cpp 的 logit 的困惑度必须使用与 11.1 相同的窗口与分词器（tokenizer），否则不可比；笔记本断言分词器哈希。质量主张使用 11.1 在窗口上的配对自助。转换脚本（`convert_hf_to_gguf.py`）与 `llama-quantize` 工具带钉住的 llama.cpp 提交点名；quantize README 是类型混合的来源。MLX 是可选路径（仅 Apple 芯片），从不在构建路径上；其行如此标明。不要重教：解码界、格式、11.1 的扫描。库新增：`d2l.host_bandwidth()`、`d2l.block_dot_q4q8`（NumPy 参考）、`d2l.llama_cpp_bench(model_path, threads, ctx, n_tokens)`；工件：构建主机以及若有则 Apple 芯片主机的线程与格式表（JSON），各自带测得带宽与 CPU 型号字符串。若质量明显下降则提交一行 Q2_K（它作出字节对照质量的论点）；否则留作练习。
**来源：**
- 论文：[The case for 4-bit precision: k-bit Inference Scaling Laws](https://arxiv.org/abs/2212.09720)（在固定字节预算下更大的四比特模型获胜，本节施加到设备的规则）；[LLM in a flash: Efficient Large Language Model Inference with Limited Memory](https://arxiv.org/abs/2312.11514)（在 DRAM 小于模型的设备上从闪存流式读取权重，只差一处的近亲）；[Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102)（该界，它不在乎内存是什么）。
- 代码与文档：[llama.cpp](https://github.com/ggml-org/llama.cpp) 及其 [quantize tool README](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md)（转换、量化类型及其混合）；[GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)（块布局）；[MLX](https://github.com/ml-explore/mlx) 与 [mlx-lm](https://github.com/ml-explore/mlx-lm)（Apple 芯片路径）；[BitNet inference code](https://github.com/microsoft/BitNet)（CPU 上的三值计算核，给好奇的读者）。
- 课程、教程与博客：[MIT 6.5940](https://hanlab.mit.edu/courses/2026-fall-65940)（在笔记本上部署量化模型的实验）；[pull request 1684](https://github.com/ggml-org/llama.cpp/pull/1684) 中 llama.cpp 的 k 量化设计讨论（为何选择超级块布局）；Smola，[Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/)（每一种设备上作为代价的带宽）。
-->
