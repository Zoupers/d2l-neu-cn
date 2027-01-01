# 模型压缩（Model Compression）
:label:`chap_lm_compression`

在 :numref:`sec_lm_qlora` 中，读者把冻结模型（model）存成四比特，好让一次微调（fine-tuning）运行放得下，而模型并没有跑得更快。对外服务（serve）的模型必须快，它的激活（activation）进入算术，并且按所述速度下的留出质量来评判。本章一次一个机制地构建为此目的压缩已训练模型的方法，并用穷举、精确恒等式或配对区间核对每一种。

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“Chapter 11 Model Compression”）。
蓝图：docs/llm/blueprints/ch11_compression.md。
计划是规格说明，不是书的正文；本章写完后，这条注释会被替换。

**标签：** `chap_lm_compression`（6 节加一个延伸阅读笔记本；每一节是 T1，延伸阅读笔记本是 T0）。
**钩子：** 在 7.5 中，读者把冻结模型存成四比特，好让一次微调运行放得下，而模型并没有跑得更快。对外服务的模型必须快，它的激活进入算术，并且按所述速度下的留出质量来评判。本章一次一个机制地构建为此目的压缩已训练模型的方法，并用穷举、精确恒等式或配对区间核对每一种。
**路线：** 量化（quantization）加速什么，又只缩小什么（11.1）？为何少数激活通道会打破八比特网格，等价重缩放又如何把困难移进权重（weight）（11.2）？为何对一层的权重取整是最小二乘问题，逐列求解又恢复什么（11.3）？为何随机旋转把离群值变成普通坐标，这又使四比特下什么成为可能（11.4）？经由量化器训练恢复了校准恢复不了的什么，模型现在以哪些格式交付（11.5）？何时去掉权重才去掉工作（11.6）？
**范围之外：** 数值格式由 `sec_numerics` 与 `sec_hardware` 拥有（块格式及其布局；`tab_gpu_specs`）。量化器本身（absmax、分块、NF4）由 7.5 拥有，并在 11.1 重述。键值缓存（key–value cache, KV cache）在 12.6 与 12.7 压缩，不在这里。读取打包权重的计算核（kernel）在这里经由 torchao 与 Marlin 测量；编写这样的计算核是 12.1 与 12.2。在 CPU 或笔记本上运行量化模型是 12.8。下载哪一个量化检查点（checkpoint）以及如何钉住它是 `sec_software_ecosystem`。
**作者笔记：** 本章在 Qwen3-1.7B 上经由 Transformers 跑计算核与基准，在凡方法就地改写权重之处（11.4 的旋转、11.5 的量化感知训练）把 Qwen3-0.6B 检查点加载进本书自己的代码（`d2l.load_qwen3`，1.2），并且只为 11.1 的固定内存扫描使用 Qwen3-0.6B、4B 与 8B。校准数据是已提交的 `lm-c11-calib-fineweb-128x2048` 数组（来自 FineWeb-Edu 的 128 条各 2,048 个 Qwen3 词元（token）id 的序列，随机种子 0）；评估文本是 WikiText-2（测试划分），用不重叠的 2,048 词元窗口，因此困惑度（perplexity）差异在窗口上配对并用 `d2l.paired_bootstrap`（1.5）自助。本章共享工件是 `data/compression_report.jsonl`：每个压缩检查点一行，由 `d2l.compression_row`（11.1）写出并由之后每一节追加，字段列在蓝图 ch11 “Running examples”；11.6 从它构建本章收尾表 `tab_lm_comp_all`。11.1 导出之后每一节导入的辅助函数（`d2l.fake_quant`、`d2l.pack_int4`、`d2l.effective_bits`、`d2l.replace_linears`、`d2l.W8A8Linear`、`d2l.window_nll`、`d2l.calib_tokens`、`d2l.decode_tps`、`d2l.compression_row`）；11.3 的 `d2l.gptq_quantize` 由 11.4（先旋转再量化）、11.5（训练后比较器）与 11.6（SparseGPT 是带零网格的同一扫描）复用。每一项结果标为“原生”、“真实计算核，模拟格式”或“模拟（伪量化）”，从不从模拟结果主张速度；蓝图 ch11 “Compute plan” 中的硬件表（A100、Ada 与 Blackwell 上什么原生运行）在 11.1 复现一次为 `tab_lm_q_hw`。本章托管可选迷你作业 `sec_lm_a11_mini`（把 Qwen3-1.7B 压缩到字节预算，用 `d2l.effective_bits` 报告打包字节，困惑度落在 BF16 的所述带内并带其配对区间，层输出对照学生自己的伪量化参考在相对误差 `1e-3` 之内匹配，以及一页关于 Ada 上批量 1 对照 A100 上批量 64 的决定）；有了 12.8，作业增加可选部分，经由 llama.cpp 在 CPU 上部署压缩检查点，并对照主机测得的内存带宽报告解码（decode）每秒词元。跨章一致性：7.5 拥有量化器与 `d2l.QTensor` 类型（`codes, scales, zeros, block_size, shape, bits`；`q.scales`，从不 `absmax`）；4.3 拥有 MXFP4 与 NVFP4 的块缩放误差，11.5 重述它；`sec_custom_layer` 拥有直通估计量；12.1 消费 11.1 的 int4 打包约定（`pack_int4`，组 128，bf16 缩放与零点，每权重 4.25 比特），12.8 消费 11.1 的 GGUF 块布局。对硬件章的交叉引用使用其第二遍编号（5.3 用于解码步时模型 `d2l.ServingModel`）。本章共有的陷阱：伪量化从不更快；“4 比特”文件很少是每参数 4 比特（缩放、零点、头与嵌入（embedding）仍是 16 比特）；困惑度仅在相同分词器（tokenizer）、窗口大小与上下文（context）下可比；在评估文本上校准会抬高每一项增益；torchao 的配置 API 在发行版之间变化，因此笔记本钉住版本，并用把该行标为 `n/a` 的 try/except 门控每一行库结果。
**教学来源：**
- [MIT 6.5940 TinyML and Efficient AI Computing](https://hanlab.mit.edu/courses/2026-fall-65940)：量化、剪枝（pruning）、蒸馏（distillation）的讲义顺序，以及在检视之前从零实现线性与 k 均值量化的实验；本章遵循这一顺序（11.1 到 11.6）。
- Maarten Grootendorst，[A Visual Guide to Quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization)：11.1 与 11.2 图背后的视觉词汇（absmax 对照零点、离群值、校准）；重画，不要复制。
- [EMNLP 2025 tutorial on efficient inference for LLMs](https://aclanthology.org/2025.emnlp-tutorials.1/)：用来核对 11.1 到 11.6 覆盖训练后、训练感知与剪枝分支的分类。
- Alex Smola，[Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/)：访存框定以及从无损编码到权重压缩的推进（11.1、11.6、延伸阅读）。
- [torchao](https://github.com/pytorch/ao) 及其[文档](https://docs.pytorch.org/ao/stable/index.html)：仅权重与权重加激活量化、量化感知训练与稀疏（sparsity）的生产 API（11.1、11.5、11.6）。
- [llm-compressor](https://github.com/vllm-project/llm-compressor) 与 [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer)：服务栈的校准与部署工作流（11.2 的 SmoothQuant 与 AWQ 配方、11.3 的 GPTQ 设定、11.5 与 11.6 的 NVFP4 与剪枝）；为默认值而读，不在 T1 路径上运行。
- [llama.cpp](https://github.com/ggml-org/llama.cpp) 与 [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)：11.1 的块格式以及 12.8 的部署目标。
**延伸阅读：** `sec_lm_compression_fr`，本章末尾的条目：码本与格（QuIP#、AQLM）、无损指数编码（DFloat11、ZipNN）、带大规模蒸馏的结构化剪枝（Minitron）、k 比特推理（inference）缩放定律、大规模量化感知训练配方（LLM-QAT、ParetoQ）、从一开始就在循环中带量化器训练的三值模型（BitNet b1.58）。
-->

```toc
:maxdepth: 2

quant-inference
outliers
gptq
rotations
qat
pruning
further-reading
```
