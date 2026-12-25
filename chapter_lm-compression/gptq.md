# 基于重构的量化（Reconstruction-Based Quantization）
:label:`sec_lm_gptq`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“11.3 Reconstruction-Based Quantization · T1”）。
蓝图：docs/llm/blueprints/ch11_compression.md section 11.3。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 对一层的权重（weight）取整是最小二乘问题，其 Hessian 是输入协方差，一次取整一列并用该 Hessian 补偿其余列，损失远小于一次全部取整。
**开篇：** 读者有 11.2 的已校准网格，并知道三比特的就近取整远差于四比特。开篇单元取一行六个权重，带已知输入协方差，用三种方式把它取整到 2 比特网格（最近、一次一列带补偿、以及对全部网格点的穷举搜索），并打印三个重构损失（loss）：带补偿的取整远低于最近，并接近穷举最优。问题是补偿从哪里来，它能否扩展到 6,144 列的层；收尾问题是：更好的局部损失是否就是更好的模型（model）。
**要教的内容：**
- 逐层目标 `‖X Wᵀ − X Ŵᵀ‖²`，`H = XᵀX` 由每一个输出行共享，其条件（`κ(XᵀX) = κ(X)²`）、校准词元（token）少于输入通道时的秩亏，以及作为把解拉向最近取整的岭的阻尼。
- Optimal Brain Surgeon 步骤：把一个权重固定到网格点花费 `Δ²/[H_F⁻¹]_qq`，其余自由权重沿 `H_F⁻¹` 的一列移动；去掉固定下标的 Schur 补更新。
- GPTQ 的三处改动：固定列序，使 `H⁻¹` 的一个 Cholesky 因子供给每一次更新；把秩一更新变成矩阵乘的懒惰块更新；以及阻尼常数；act-order 作为只差一处的变体，以及它对计算核（kernel）布局做什么。
- 作为方法一部分的校准：大小、领域，以及量化（quantization）经由块的“真正顺序”传播；随机词元对照。
- 作为代理的局部损失：逐层损失比只松散地预测困惑度（perplexity）；检验哪些层要紧的单位点交换。
**推导：** 从一个带一个等式约束的二次型得到 Optimal Brain Surgeon 更新（拉格朗日、闭式），然后 GPTQ 列扫描：列按固定顺序处理时，相继逆所需的条目是 `H⁻¹` 的一个上 Cholesky 因子的行，因此一次分解替换一串逆。最小情形：2 乘 2 权重行对照每一个网格点，画在 `H` 的损失椭圆上。
**笔记本：**
1. 问题：Hessian 补偿在四比特与三比特恢复就近取整差距的多少，答案如何依赖于校准？Qwen3-1.7B；11.1 的校准数组；WikiText-2 与留出的 FineWeb-Edu 切片；11.1 的任务套件。
2. 对照穷举核对：`d2l.gptq_quantize` 对照 `d2l.brute_force_quantize`，在六到八个权重的行上，带随机正定 `H`（贪心扫描不是最优的；微小行上的差距被展示，不被隐藏）。
3. 逐块量化模型，Hessian 从已经量化的前缀收集（`d2l.quantize_model_gptq`，顺序 `q,k,v`、`o`、`gate,up`、`down`），在 W4 组 128、W3 组 128 与 W4 每通道，以就近取整与 AWQ（11.2）为基线（baseline）；为二者记录逐线性代理损失。
4. W4 组 128 的校准消融：大小 4 到 512 条序列乘三个领域（FineWeb-Edu、WikiText-2 训练、随机词元）；16 条序列下阻尼 0 到 0.1 以暴露秩亏；两个位点上 `H` 的特征值谱。
5. 敏感性研究：一次把一种位点类型从最近换成 GPTQ，并记录困惑度变化。
6. 能经受噪声的主张：GPTQ 在三比特按配对区间低于就近取整，在两次校准抽取中都成立（随机种子 0 与 1）；增益随网格变粗而增长；更多校准有帮助并饱和；同领域校准帮助最大，随机词元最差（方向来自论文；幅度待测）；位点的代理损失排名与单位点交换比较，即使二者不一致也报告。
7. 工件：打包检查点（checkpoint）`lm-c11-qwen3-1p7b-gptq-w4g128`（由 12.1 作为量化目标复用）、逐层损失表、报告中的行。
8. 复用部件：11.1 的辅助函数；用于基线的 `d2l.awq_search`（11.2）；`d2l.QTensor`（7.5）用来包装码、缩放与零点，使 `d2l.dequantize` 复现反量化权重。
**图：** `fig_lm_gptq_toy`（六权重行：最近、带补偿与穷举点，画在两个坐标的 `H` 损失椭圆上）；（图）按层与线性类型的 GPTQ 对照最近的代理损失比；（图）按领域的困惑度对照校准大小，带对照最近的配对区间。
**重述 / 前向：** `sec_mdl-numerical-stability-conditioning`（`eq_mdl-opt-kappa-squared`：对矩阵平方使其条件数平方，这就是 `H` 病态、需要阻尼的原因）；`subsec_mdl-psd`（正定矩阵有 Cholesky 分解）；`sec_mdl-svd-low-rank`（`H` 的秩至多是校准词元数）。前向：11.6。
**练习：** 6 到 8。核对：为何一层的每一行共享一个 Hessian 与一个 Cholesky 因子。核对：6,144 通道输入在 4,096 个词元上校准的 `H` 的最大秩，以及 GPTQ 在零空间上做什么。推导：从块逆公式得到 Schur 补降阶。推导：大小 `B` 的懒惰块把权重矩阵读取从 `d_in` 降到 `d_in/B`，算术不变，并把更新的算术强度（arithmetic intensity）从约 1 提高到约 `B`。测量：逐层代理损失比对照激活能量 `Σ_j H_jj`，带与不带 act-order。测量：校准大小属于 {1, 2, 4, 16} 条序列对照阻尼，从秩论证预测阻尼何时接手。开放：混合专家（mixture of experts, MoE）层的校准，那里每个专家看见词元的一部分（Qwen3-30B-A3B 或 gpt-oss-20b）。
**作者笔记：** 从 BF16 输入以 float32 累积 `H`，带运行归一化（`d2l.accumulate_hessian`）；BF16 累积会溢出或丢失小特征值。从未量化模型的激活收集 `H`（`sequential=False`）是合法变体，结果不同且通常更差；笔记本运行顺序变体并点名另一种。带组的 act-order 会打破快速计算核所期望的连续组布局，除非支持静态组或 `g_idx`；在写出打包检查点处说明。扫描之后显式把“剪掉”的条目置零（取整留下 `1e-18`）。逐列循环在即时 PyTorch 中很慢（`down_proj` 6,144 次迭代）：128 的懒惰块把它保持在预算内；回退到内循环上的 `torch.compile` 或 `FAST` 标志（前 8 个块），完整结果被提交。最大的 Hessian（`down_proj`，6144 平方，float32 下 151 MB）放得下；把它留在主机上，若超过 10 GiB 再为 Cholesky 移动它。参考实现与容差：至多八个权重的行上的穷举（损失精确比较；GPTQ 的损失必须至多等于最近取整，允许超过穷举最优）；可选地逐行对照 IST-DASLab `gptq` 参考作为约定预言机（对称对照非对称网格、零点取整、组缩放规则）；已发布的 `Qwen/Qwen3-1.7B-GPTQ-Int8` 配置以及 `RedHatAI/Qwen3.8-27B-INT4` 的 `quantization_config`（本部分的评判模型，由 llm-compressor 的 GPTQ 在 AWQ 平滑之后做成的已交付 W4A16 检查点：组 128、对称、静态 act-order，`lm_head` 与嵌入（embedding）留在 16 比特；2026-11-24 读取）只作为文本读取，用于设定表 `tab_lm_gptq_defaults`。WikiText-2 训练对照测试的消融是领域内效应，不是泛化（generalization）；说明这一点。不要重教：条件、Cholesky、11.2 的重缩放。库新增：`d2l.accumulate_hessian`、`d2l.gptq_quantize`、`d2l.quantize_model_gptq`、`d2l.obs_step`、`d2l.brute_force_quantize`；工件 `lm-c11-qwen3-1p7b-gptq-w4g128`。蓝图 ch11 11.3 有推导 D1（OBS）与 D2（Cholesky 扫描），带编号步骤与核对单元、导出签名、校准消融设计与练习草图。打包检查点（约 1.1 GB）仅当存储预算允许时提交，因为 12.1 能在 15 分钟内重新生成它；否则笔记本重新生成。
**来源：**
- 论文：[GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)（算法：任意顺序、懒惰批量更新、Cholesky 改写及其消融）；[Optimal Brain Compression: A Framework for Accurate Post-Training Quantization and Pruning](https://arxiv.org/abs/2208.11580)（GPTQ 所近似的精确基于 OBS 的量化器与剪枝器（pruner））；[Second order derivatives for network pruning: Optimal Brain Surgeon](https://proceedings.neurips.cc/paper/1992/hash/303ed4c69846ab36c2904d3ba8573050-Abstract.html)（原始更新，为推导而引用）；[SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot](https://arxiv.org/abs/2301.00774)（带零网格的同一套机制；11.6 在其上构建）。
- 代码与文档：[GPTQ reference repository](https://github.com/IST-DASLab/gptq)（Hessian 累积与块循环，逐行预言机）；[GPTQModel](https://github.com/ModelCloud/GPTQModel) 与 [llm-compressor](https://github.com/vllm-project/llm-compressor)（阻尼、act-order、静态组与真正顺序量化的生产默认值）。
- 课程、教程与博客：[MIT 6.5940](https://hanlab.mit.edu/courses/2026-fall-65940)（训练后量化讲义）；[CMU 11-868 LLM Systems](https://llmsystem.github.io/llmsystem2026spring/)（其量化与 GPTQ 讲义）；Smola，[Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/)（作为重构问题的权重压缩）。
-->
