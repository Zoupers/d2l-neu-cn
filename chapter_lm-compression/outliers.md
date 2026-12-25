# 激活离群值与等价重缩放（Activation Outliers and Equivalent Rescaling）
:label:`sec_lm_outliers`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“11.2 Activation Outliers and Equivalent Rescaling · T1”）。
蓝图：docs/llm/blueprints/ch11_compression.md section 11.2。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 少数激活（activation）通道携带大部分范围，并且因为乘积 `a_j w_j` 在把一个因子放大、另一个缩小后不变，范围可以在任一方被量化（quantization）之前从激活移进权重（weight）。
**开篇：** 读者有 11.1 的发现：八比特权重是免费的，带每张量缩放的八比特激活不是。开篇单元在 W8A16 下运行 Qwen3-1.7B，然后在每张量一个静态激活缩放的 W8A8 下运行，并打印困惑度（perplexity）差距，随后打印一个 `down_proj` 输入处最大与中位的每通道绝对最大值及其比率。问题是：每张量缩放对权重有效时，为何对激活失败；收尾问题是：困难能否被去掉而不是被移动。
**要教的内容：**
- 离群值住在哪里：四个线性层输入位点（`qkv`、`o`、`gate` 与 `up`、`down`）跨层的通道调查，带流式统计（`absmax`、均方根、每通道带大条目的词元（token）比例）；通道离群值对照词元特定的巨大激活，以及为何每词元对照每通道的区分决定哪种缩放粒度能吸收它们。
- LLM.int8() 的混合分解：离群列保持 16 比特，其余 INT8，在浮点中精确；一种准确率（accuracy）工具，其双计算核（kernel）结构不是速度配方。
- 重缩放恒等式 `X Wᵀ = (X diag(s)⁻¹)(W diag(s))ᵀ` 以及 SmoothQuant 的平衡选择 `s_j = a_j^α / w_j^(1−α)`；`1/s` 与 `s` 可以融合到哪里（进先前的 RMSNorm 权重 `γ` 或进产生它的线性层），以及不能融合到哪里（SiLU 不与缩放交换；GQA 组共享的值投影必须按组缩放）。
- 作为仅权重近亲的 AWQ：同一恒等式，`s` 由激活统计上的网格搜索选择，以在三比特与四比特保护显著权重通道；无梯度（gradient），一个校准集，以及一次裁剪搜索。
- 增益为何依赖于粒度：每词元动态缩放已经吸收词元级幅度，因此 SmoothQuant 对每张量静态缩放帮助最大；更小的权重组已经隔离离群值，因此 AWQ 在每通道帮助最大。
**推导：** 重缩放恒等式与平衡选择。对每一个 `s`，每张量激活范围与每张量权重范围的乘积至少为 `max_j a_j w_j`；`α = 1/2` 使每个通道的两个范围都等于 `√(a_j w_j)` 并达到该界。最小情形：两个通道 `(a, w) = (64, 1)` 与 `(1, 1)`，未缩放激活上的 INT8 每张量网格在第二个通道上浪费六比特，平衡缩放给两个因子范围 8。带一个显著通道的一组的 AWQ 误差项在练习中推导。
**笔记本：**
1. 问题：重缩放与校准恢复 W8A8 与 W4 损失的多少，答案是否依赖于缩放粒度？Qwen3-1.7B BF16；11.1 的校准数组；WikiText-2 窗口与 11.1 的任务套件。
2. 带前向钩子的一次统计遍（`d2l.collect_input_stats`），提交为 `lm-c11-act-stats-qwen3-1p7b`；每位点与每层排序后的通道范围是第一张图。
3. 任何量化之前的精确性核对：融合缩放（`d2l.apply_smoothing`）并在 float64 下对照未缩放模型（model）比较 logit；这一单元必须在报告任何困惑度之前通过。
4. 带 INT8 每通道权重的 W8A8 臂：激活每张量静态、每张量动态、每词元动态；方法为就近取整、`α` 属于 {0.5, 0.75} 的 SmoothQuant、作为参考的 LLM.int8() 风格分解。每通道与组 128 的 W4A16 臂：就近取整、20 点网格的 AWQ、带裁剪的 AWQ。全程伪量化（模拟；不主张速度），INT8 每词元路径对照真实 `d2l.W8A8Linear` 交叉核对一次。
5. `α` 网格在 64 条校准序列上搜索，在另外 64 条上打分；主行用随机种子 1 重复校准抽取。
6. 能经受噪声的主张：两种方法之间的排序仅当它在两次校准抽取中都成立且窗口上的配对区间排除零时才陈述；每张量静态差距闭合最多，每词元差距闭合最少（方向来自推导；幅度待测）；AWQ 相对就近取整的增益在每通道大于组 128（方向；待测）。Qwen3 的 QK-norm 与 RMSNorm 布局可能把离群值放在与论文模型不同的位点，这就是调查先行并按发现报告的原因。
7. 复用部件：`d2l.fake_quant`、`d2l.W8A8Linear`、`d2l.replace_linears`、`d2l.window_nll`、`d2l.calib_tokens`、`d2l.compression_row`（11.1）；`d2l.paired_bootstrap`（1.5）。
**图：** `fig_lm_out_channels`（每位点排序后的通道绝对最大值，各三层，平滑前后）；`fig_lm_out_balance`（一层的每通道 `a_j`、`w_j` 之前与平衡对之后，两条曲线在 `√(a_j w_j)` 相遇）；（图）SmoothQuant 与 AWQ 的困惑度对照 `α`。
**重述 / 前向：** `sec_transformer-block`（RMSNorm 的可学习缩放是每通道因子可以被吸收的地方；SwiGLU 乘积有一条线性分支）；`subsec_kv-head-sharing`（一个值通道供给其组的每一个查询头）；11.1 的观察：每输入通道激活缩放不能坐在整数尾声里。前向：11.4。
**练习：** 6 到 8。核对：四个融合位点中哪些能把缩放吸收进先前的归一化，哪些需要相邻线性层，以及为何缩放门分支并不等价。核对：带每词元 INT8 激活时，出现一个巨大激活时哪些词元失去精度。推导：每张量范围乘积的下界，以及 `α = 1/2` 达到它。推导：带一个显著通道的一组的最优 AWQ 缩放，及其对照无缩放的误差比。测量：按位点类型把 `α` 从 0 扫到 1，并从通道调查预测哪个位点想要最大的 `α`。测量：校准集大小从 4 到 512 条序列，对照留出层误差与困惑度（为 11.3 的校准讨论做准备）。开放：在 Qwen3.5-2B 的 Gated DeltaNet 层与 gpt-oss-20b 的注意力（attention）输入上重复调查，并检验融合表是否仍然适用。
**作者笔记：** 恒等式在浮点中精确，只重新分配取整误差；融合之后始终在关闭量化时重新核对 logit。`q`、`k` 与 `v` 共用一个 `s`（它们读同一归一化输入）；GQA 下 `v_proj` 按组缩放；SiLU 分支不能吸收 `down_proj` 输入缩放，只有线性的 `up` 分支可以（蓝图 ch11 11.2 有位点表 `tab_lm_out_fuse`）。本章记号约定是 `Y = X Wᵀ`，`W` 按 `nn.Linear` 存储，因此恒等式缩放 `W` 的列；说明一次。离群值从激活读取，不是从权重（权重离群值温和；在 AWQ 中激活统计决定哪些权重通道显著）。不要把 `α = 0.5` 当作定律；扫描它。在 FineWeb-Edu 上校准，在 WikiText-2 上评估，从不用同一文本。一个合法结果是 Qwen3-1.7B 的离群值大多是词元特定的巨大激活，那时每词元量化已经足够，SmoothQuant 的增益很小；正文围绕“先测量位点”来写，合成两通道单元承载机制。手术写在本书的 `d2l.GPT` 模块树上（`d2l.load_qwen3`，名称来自 `01_interfaces.md`：`W_q, W_k, W_v, W_o`、`W_g, W_1, W_2`、`norm1`、`norm2`）；Hugging Face 模型只用于 torchao 计时，测试对照两棵树编写。可选的 `llmcompressor` 交叉核对由 try/except 门控。AWQ 的搜索代价（28 层乘 7 个线性乘 20 个网格点）由为搜索子采样 32 条序列来界定；若超过 12 分钟预算，把网格减到 10。`Qwen/Qwen3-8B-AWQ` 配置作为文本获取（组 128，零点），不下载权重。不要重教：格式、11.1 的有效比特、Transformer 块。库新增：`d2l.collect_input_stats`、`d2l.SimQuantLinear`（由 11.4 复用）、`d2l.smooth_scales`、`d2l.apply_smoothing`、`d2l.awq_search`、`d2l.llm_int8_matmul`；工件 `lm-c11-act-stats-qwen3-1p7b` 以及每种方法的最佳缩放。蓝图 ch11 11.2 有推导 D1 与 D2、融合表、陷阱与练习草图。
**来源：**
- 论文：[LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339)（涌现的离群特征与混合分解）；[SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2211.10438)（恒等式与 `α` 的选择；读其粒度表）；[AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)（来自激活的显著性与缩放搜索）；[Massive Activations in Large Language Models](https://arxiv.org/abs/2402.17762)（词元特定的巨大激活，每词元对照每通道的区分）。
- 代码与文档：[smoothquant](https://github.com/mit-han-lab/smoothquant) 与 [llm-awq](https://github.com/mit-han-lab/llm-awq)（笔记本复现其融合位点的参考实现）；[llm-compressor](https://github.com/vllm-project/llm-compressor)（作为可选生产交叉核对的 SmoothQuant 与 AWQ 修改器）；[bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes)（LLM.int8() 计算核，只读）。
- 课程、教程与博客：[MIT 6.5940](https://hanlab.mit.edu/courses/2026-fall-65940)（SmoothQuant 与 AWQ 讲义，由其作者的小组讲授）；Grootendorst，[A Visual Guide to Quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization)（离群值图）；[EMNLP 2025 efficient inference tutorial](https://aclanthology.org/2025.emnlp-tutorials.1/)（重缩放在分类中的位置）。
-->
