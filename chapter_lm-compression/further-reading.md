# 延伸阅读（Further Reading）
:label:`sec_lm_compression_fr`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“FR Further Reading: Compression · T0”）。
蓝图：无（计划新增本节）。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 可教核心之外的压缩方法，每一项带一句说明它给本章所教内容增加了什么。
**开篇：** 已经重缩放、重构、旋转、再训练并剪枝（pruning）过模型（model）的读者，想知道三比特以下有什么、什么可以无损压缩、剪枝如何在模型家族的规模上做，以及比特对照参数的问题如何跨规模解决。收尾问题是：其中哪些会被新的硬件格式淘汰。
**要教的内容：** 码本与格（QuIP#、AQLM）：向量码本在三比特以下相对 11.1 的标量网格买到什么，以 11.4 练习的率失真差距为界，以及它在码本内存、查找与计算核（kernel）上花费什么；一个短单元在 Qwen3-1.7B 的一个旋转后 `down_proj` 上运行 `d2l.kmeans_vq`，对照相等比特的标量网格。无损指数编码（DFloat11、ZipNN）：BF16 指数携带约三比特熵，因此指数上的霍夫曼码精确节省约 30%；一个短单元用 `d2l.df11_encode` 与 `d2l.df11_decode` 逐比特编码并解码一个 400 万权重（weight）切片，并从指数直方图打印全模型比率；批量 1 的解压代价被点名，不被测量。大规模结构化剪枝加蒸馏（distillation）（Minitron）：从一个父模型用训练词元（token）的一小部分产出模型家族的配方，作为 11.6 C 部分的规模版本。k 比特推理（inference）缩放定律：跨规模与家族，四比特在固定总比特数下接近最优，这是 11.1 固定内存扫描背后的阅读。大规模量化感知训练配方（LLM-QAT、ParetoQ）以及二到三比特过渡，作为 11.5 的两分钟预算测不到的内容。从一开始就在循环中带量化器训练的三值模型（BitNet b1.58）及其仅整数推理计算核。
**推导：** 无。
**笔记本：** 无（阅读，带上面点名的两个短单元；没有训练运行）。
**图：** 无。
**重述 / 前向：** 11.4 的旋转与率失真练习；11.6 的剪枝粒度。前向：无。
**练习：** 无。
**作者笔记：** 每一条引用带一句说明它增加了什么；不要做方法名称的综述。两个单元复用 11.4 的 `d2l.kmeans_vq` 以及 11.6 笔记中列出的指数编码辅助函数，二者都在这里用 `#@save` 定义，因为不再有任何一节拥有它们。DFloat11 生产比较（`DFloat11/Qwen3-4B-DF11` 对照 `Qwen/Qwen3-4B`，八个提示上贪心输出相等）是可选的，由 `dfloat11` wheel 门控；无损是关于权重的，逐比特相同的输出还需要相同的计算核。保持在 1,000 到 2,000 词。
**来源：**
- 论文：[QuIP#](https://arxiv.org/abs/2402.04396)（Hadamard 非相干与格码本）；[Extreme Compression of Large Language Models via Additive Quantization (AQLM)](https://arxiv.org/abs/2401.06118)（加性多码本量化（quantization））；[70% Size, 100% Accuracy: Lossless LLM Compression for Efficient GPU Inference via Dynamic-Length Float (DFloat11)](https://arxiv.org/abs/2504.11651)（指数熵与精确重构）；[ZipNN: Lossless Compression for AI Models](https://arxiv.org/abs/2411.05239)（模型文件的无损编码）；[Minitron](https://arxiv.org/abs/2407.14679)（大规模剪枝与蒸馏）；[k-bit Inference Scaling Laws](https://arxiv.org/abs/2212.09720)；[LLM-QAT](https://arxiv.org/abs/2305.17888)；[ParetoQ](https://arxiv.org/abs/2502.02631)；[BitNet b1.58](https://arxiv.org/abs/2402.17764)。
- 代码与文档：[quip-sharp](https://github.com/Cornell-RelaxML/quip-sharp)；[AQLM](https://github.com/Vahe1994/AQLM)；[DFloat11](https://github.com/LeanModels/DFloat11)；[Minitron](https://github.com/NVlabs/Minitron)；[BitNet](https://github.com/microsoft/BitNet)。
- 课程、教程与博客：Smola，[Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/)（无损编码对照有损量化）；[MIT 6.5940](https://hanlab.mit.edu/courses/2026-fall-65940)（进阶量化与蒸馏讲义）。
-->
