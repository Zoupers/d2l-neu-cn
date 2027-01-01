# 剪枝与稀疏（Pruning and Sparsity）
:label:`sec_lm_pruning`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“11.6 Pruning and Sparsity · T1”）。
蓝图：docs/llm/blueprints/ch11_compression.md section 11.6。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 去掉权重（weight）只在去掉的模式是硬件或稠密计算核（kernel）能跳过的模式时才去掉工作，因此 11.3 选择码的同一套重构机制在这里选择零，模式按测得速度评判。
**开篇：** 读者有 11.3 的列扫描，以及一层权重有一半很小的事实。开篇单元按幅度把 Qwen3-1.7B 的一半权重置零，打印困惑度（perplexity）（毁掉了），然后打印解码（decode）每秒词元（token）（不变，因为稠密 BF16 矩阵中的零花费相同字节）。问题是哪些权重可以去掉，计算核能跳过哪些零的模式；收尾问题是：丢掉整层的模型（model）靠什么恢复。
**要教的内容：**
- 去掉的四种粒度（非结构化、2:4 半结构化、通道或神经元、整块）以及各自在字节与算术上改变什么；为何单独的稀疏掩码（mask）在稠密计算核上什么也不改变。
- 显著性：幅度；带对角 Hessian、无更新的 Wanda 的 `|w|·‖x_j‖`，按输出行比较；作为带零网格与按块掩码选择的 11.3 扫描的 SparseGPT（重述，不再推导）；为何按行比较要紧。
- 2:4 模式：每四个连续输入两个非零，计入元数据后每个 BF16 权重 9 比特（字节比 0.5625），稀疏张量核上预填充（prefill）与大批量的吞吐量翻倍，批量 1 解码很少；用 `torch.sparse` 转换以及后端报告什么。
- 结构化宽度与深度剪枝（来自 SwiGLU 乘积的神经元重要性，来自残差流（residual stream）余弦变化的块影响）以及从原始模型蒸馏（distillation）恢复（`d2l.kd_loss`，9.1）；不需要特殊计算核就能加速一切的仅有变体；Minitron 作为规模参考。
- 本章收尾表，列出每一个压缩检查点（checkpoint）（带区间的质量、字节、测得速度），以及部署目标的决定表。
**推导：** 带与不带补偿的去掉代价：对正定 `H`，`[H⁻¹]_jj ≥ 1/H_jj`，仅当 `e_j` 是特征向量时取等，因此无更新地把权重 `j` 置零花费 `w_j² H_jj`（Wanda 的分数，直到该行的激活（activation）范数），带最优补偿则花费 `w_j²/[H⁻¹]_jj`，从不更多；因子 `H_jj [H⁻¹]_jj` 在输入通道与其他通道相关时很大，补偿利用这一点而 Wanda 不能。最小情形：相关 0.9 的 2 乘 2 `H`。第二，短：2:4 字节比以及它给解码（1.78 倍）与预填充（2 倍）加速设下的界。
**笔记本：**
1. 问题：在一半稀疏下，哪种模式保持质量，哪种买到测得速度？Qwen3-1.7B BF16；来自 `d2l.collect_input_stats`（11.2）的激活范数与来自 `d2l.accumulate_hessian`（11.3）的 Hessian；11.1 的评估。
2. A 部分，质量：30% 到 70% 非结构化的幅度与 Wanda；50% 非结构化与 2:4 的幅度、Wanda 与 SparseGPT（SparseGPT 真正顺序，28 个块）；用随机种子 1 重复校准抽取。
3. B 部分，速度：MLP 线性转换成 2:4（`d2l.to_semi_structured`）；批量 1、16、256 与 2,048 下稠密、带零的稠密与 2:4 的层时间；2,048 词元的全模型预填充与批量 1 的解码，用 `d2l.decode_tps`；打印所用后端。
4. C 部分，结构：宽度剪枝（保留 6,144 个 MLP 神经元中的 4,608 个）与深度剪枝（丢掉影响最低的五个块），在无恢复以及在 FineWeb-Edu 上对照原始模型做 `STEPS` 步秩 64 的 LoRA 蒸馏之后评估（损失（loss）`d2l.kd_loss(..., kind='fkl')` 加 0.1 乘下一词元损失，所述选择）；两种配置在 `FULL` 下，否则只做宽度。
5. 从 `data/compression_report.jsonl` 构建的章表 `tab_lm_comp_all`，以及质量对照字节与对照测得解码速度的前沿。
6. 能经受噪声的主张：Wanda 在 50% 按配对区间远低于幅度剪枝，在两次抽取中都成立；SparseGPT 平均至少与 Wanda 一样好（排序仅当它在两次抽取中都成立时才陈述）；相等稀疏下 2:4 比非结构化 50% 花费更多困惑度；非结构化 50% 在稠密计算核上没有加速；2:4 在本栈上加速预填充与大批量，批量 1 很少或没有（待测；A100 数据手册主张被引用，不在 T1 复现）；无恢复的结构化剪枝在相同参数量下差于非结构化，蒸馏闭合差距的很大一部分（一次运行；仅由窗口上的配对区间支持，并如此标明）；剪枝后的稠密模型按去掉的参数成比例地更快。
7. 复用部件：11.1 的辅助函数；`d2l.collect_input_stats`（11.2）；`d2l.accumulate_hessian` 与 11.3 的扫描；`d2l.kd_loss`（9.1）；`d2l.add_lora`（7.4）；`d2l.paired_bootstrap`、`d2l.EvalSuite`（1.5）。
**图：** `fig_lm_prune_patterns`（一个权重矩阵上的四种粒度，带字节与各自所需的计算核）；（图）幅度与 Wanda 的困惑度对照稀疏，带 SparseGPT 与 2:4 标记；（图）带零的稠密与 2:4 的加速对照批量，带推导的界。
**重述 / 前向：** 11.3 的 Optimal Brain Surgeon 更新（一句：置零是取整到只有一个点的网格）；`sec_mdl-svd-low-rank`（`eq_mdl-eckart-young`，一个单元中的低秩分解基线（baseline））；`sec_hardware`（稠密张量核速率；稀疏翻倍是数据手册事实）；`subsec_mdl-distillation`。前向：无。
**练习：** 6 到 8。核对：以带零的稠密存储的 2:4 剪枝模型的字节、解码与预填充速度，以及转换成稀疏格式之后。核对：为何 Wanda 在输出行内比较权重而不是跨层比较。推导：`[H⁻¹]_jj ≥ 1/H_jj` 及其取等条件，以及 Wanda 的排名何时不同于带补偿的排名。推导：从字节比与算术翻倍得到 2:4 计算核首次胜过稠密的批量，然后与测量比较。测量：50% 下按层类型的 Wanda，从 11.2 的激活范数预测最敏感的类型。测量：主机 GPU 上的 2:4 交叉批量，若后端支持则再用 INT8 权重。开放：在所述字节预算下把 2:4 剪枝与 4 比特 GPTQ 结合，或把宽度剪枝与 AWQ 结合，带测得速度与配对困惑度区间，并解释为何把已发表加速相乘是错的。
**作者笔记：** 稀疏不是速度；开篇单元的每秒词元不变必须留下。按输出行剪枝，不是按层（行有不同缩放；11.3 的行独立）。2:4 需要每一行沿输入维每四个一组的合规权重；来自非结构化方法的掩码不能转换。计入元数据：实现的 2:4 字节比是 0.5625，不是 0.5。SparseGPT 扫描之后显式把掩码条目置零。只把带恢复的结构化剪枝与带相同恢复预算的非结构化剪枝比较，或说明它没有得到预算。困惑度藏起丢失的长尾知识；任务行是每一份报告的一部分。Ada 上的半结构化计算核：PyTorch 记载计算能力 8.0 或更高，其中包括 Ada，但 CUTLASS 或 cuSPARSELt 后端在那里对这些形状是否胜过稠密待测；若发现如此则报告“无收益”，以 A100 数据手册为主张、层计时为测量；若存在 A100 运行器（T2），计时单元在那里原样运行。带 LoRA 的恢复相对 Minitron 的全量蒸馏受容量限制；点名 T2 扩展（带 8 比特优化器（optimizer）的全权重蒸馏）。若宽度对照深度在噪声内，报告打平。参考实现与容差：SparseGPT 的掩码权重必须精确为零，其损失在同一 `H` 上按行至多等于 Wanda 的（性质测试）；`to_semi_structured` 必须在任何计时之前在 BF16 取整内复现稠密输出。不要重教：OBS（11.3）、格式、蒸馏（9.1）。库新增：`d2l.prune_masks`、`d2l.wanda_prune`、`d2l.sparsegpt_prune`、`d2l.to_semi_structured`、`d2l.block_influence`、`d2l.prune_mlp_width`、`d2l.prune_depth`；工件：若保留则 Wanda 掩码（约 0.2 GB，否则重新生成）、速度 CSV、`tab_lm_comp_all`、前沿图。蓝图 ch11 11.6 的指数编码导出（`d2l.bf16_fields`、`d2l.entropy_bits`、`d2l.df11_encode`、`d2l.df11_decode`）与 DFloat11 生产比较移到延伸阅读笔记本，作为带一个短单元的阅读。蓝图 ch11 11.6 有推导 D1（作为对角 OBS 的 Wanda）与 D2（2:4 界）、分类表、恢复配方与练习草图。
**来源：**
- 论文：[A Simple and Effective Pruning Approach for Large Language Models (Wanda)](https://arxiv.org/abs/2306.11695)（幅度乘激活范数、无更新、按行比较）；[SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot](https://arxiv.org/abs/2301.00774)（带零网格的重构扫描，2:4 与 4:8 变体）；[Accelerating Sparse Deep Neural Networks](https://arxiv.org/abs/2104.08378)（2:4 模式、其元数据与再训练工作流）；[Compact Language Models via Pruning and Knowledge Distillation (Minitron)](https://arxiv.org/abs/2407.14679)（带大规模蒸馏的结构化宽度与深度剪枝）；[The Unreasonable Ineffectiveness of the Deeper Layers](https://arxiv.org/abs/2403.17887)（按块相似性的深度剪枝）。
- 代码与文档：[wanda](https://github.com/locuslab/wanda)（参考打分）；PyTorch，[Accelerating BERT with semi-structured (2:4) sparsity](https://docs.pytorch.org/tutorials/advanced/semi_structured_sparse.html)（转换 API 及其硬件要求）；[Minitron](https://github.com/NVlabs/Minitron)（剪枝并蒸馏的家族，为其配方而读）；[NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer)（厂商库中的剪枝与蒸馏）；[llm-compressor](https://github.com/vllm-project/llm-compressor)（开放练习的稀疏加量化配方）。
- 课程、教程与博客：[MIT 6.5940](https://hanlab.mit.edu/courses/2026-fall-65940)（剪枝与稀疏讲义与实验，深入教剪枝的那一门课）；Smola，[Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/)（去掉对照编码作为缩小模型的两种方式）。
-->
