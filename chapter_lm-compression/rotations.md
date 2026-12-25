# 旋转与非相干性（Rotations and Incoherence）
:label:`sec_lm_rotations`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“11.4 Rotations and Incoherence · T1”）。
蓝图：docs/llm/blueprints/ch11_compression.md section 11.4。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 离群值是坐标系的性质，折进权重（weight）的随机正交旋转把每一个向量铺得如此均匀，使四比特激活（activation）变得可用。
**开篇：** 读者有 11.2 的重缩放，它们使八比特激活可用，仍把四比特激活留在远离模型（model）的地方。开篇单元取 Qwen3-1.7B 的一个残差流（residual stream）向量，打印其最大值除以其均方根（当一个通道占主导时接近最坏情形 `√d`），施加随机符号翻转再接 Hadamard 变换，并再次打印该比率（一个小常数）。问题是：缩放没有帮助时，旋转为何有帮助，网络为何注意不到旋转；收尾问题是：旋转应当有多随机。
**要教的内容：**
- Hadamard 矩阵（`2^k` 的 Sylvester，`12·2^k` 的 12 阶构造）以及 `O(d log d)` 的快速变换；作为小的最大值对照范数比的非相干性；哪些 Qwen3 宽度允许哪些阶。
- 计算不变性：若每一个写入者（嵌入（embedding）、每一块的输出投影）乘以 `R`、每一个读取者乘以 `Rᵀ`，残差流可以被任意正交 `R` 旋转，前提是 RMSNorm 缩放 `γ` 先折进随后的线性层；QuaRot 的四个旋转位点（残差、注意力（attention）内部、MLP 内部下投影之前，以及键值缓存（key–value cache, KV cache）），以及哪些是免费的（离线融合）、哪些在线运行。
- 为何需要随机性：固定 Hadamard 有对抗输入（全 1 向量）；随机符号给出亚高斯铺展。
- 对网格的效应：旋转后的激活在四比特按词元（token）量化（quantization）良好；权重本来就大致高斯，增益更少；与组大小 16 到 32 的相互作用（11.5 的块格式）。
- 作为只差一处近亲的学到的旋转（SpinQuant：在 Stiefel 流形上对照伪量化损失（loss）优化 `R`），以及促使它们的跨随机旋转方差；码本与格用一句点名，并指向延伸阅读笔记本。
**推导：** 集中界。对单位向量 `x` 与带随机符号 `D` 的 `R = H D/√d`，`Rx` 的每一个坐标是带亚高斯代理 `1/d` 的带符号和，因此 `max_j |(Rx)_j| ≤ √(2 log(2d/δ)/d)` 以至少 `1 − δ` 的概率成立，而均方根是 `1/√d`；比率是 `O(√log d)`，对照旋转前的最坏情形 `√d`。最小情形：`(8, 0, 0, 0)` 在 4 点 Hadamard 下，带与不带符号。第二个推导，短：折进 `γ` 并旋转读取者与写入者使函数不变（去掉均值减法的 RMSNorm 在其缩放被去掉之后与正交映射交换）。
**笔记本：**
1. 问题：旋转恢复四比特激活损失的多少，有多少依赖于哪一种旋转？作为 `d2l.GPT` 的 Qwen3-1.7B（隐藏 2048 与 MLP 6144 允许 Hadamard 阶）；Qwen3-0.6B 用于精确性核对。
2. 精确性先行：关闭量化的 `d2l.rotate_gpt` 必须对每一个随机种子把未旋转模型的 logit 复现到浮点容差，包括未绑定的头；漏掉一个矩阵会给出看似合理但错误的 logit。
3. 铺展统计：16 条校准序列上旋转前后每位点与每层的最大值对照均方根比，对照推导的界。
4. 经由 `d2l.SimQuantLinear`（11.2）的模拟量化臂：权重 16 或 4 比特，激活每词元 8、6 与 4 比特；旋转为无、`α = 0.5` 的 SmoothQuant（11.2 的基线（baseline））、仅残差旋转、残差加注意力加 MLP 旋转三个种子、稠密 Haar 随机残差旋转，以及若时间允许一个种子的旋转后接 GPTQ W4（11.3）。
5. 一层上的小型学到旋转玩具（`d2l.learn_rotation`，Cayley 参数化，200 步），作为通向 SpinQuant 的桥。
6. 能经受噪声的主张：在 W4A4，旋转模型的困惑度（perplexity）低于未旋转模型，超过配对区间与跨种子范围二者；大部分增益在残差与下投影旋转（方向；待测）；A8 在区间内不被旋转改变。小模型即使在旋转之后也可能在 W4A4 远高于 BF16，那被报告为结果，W4A8 与 W6A6 作为实用点。
7. 复用部件：`d2l.fake_quant`、`d2l.window_nll`、`d2l.calib_tokens`、`d2l.compression_row`（11.1）；`d2l.SimQuantLinear`、`d2l.apply_smoothing`（11.2）；`d2l.gptq_quantize`（11.3）；`d2l.load_qwen3`（1.2）。
**图：** `fig_lm_rot_spread`（随机 Hadamard 前后的一个向量：按幅度排序的坐标，带 `√d` 与 `√log d` 水平）；`fig_lm_rot_sites`（带四个旋转位点的残差流，写入者与读取者被标记，`γ` 已折叠）；（图）未旋转、重缩放与旋转在 W16 与 W4 下的困惑度对照激活比特。
**重述 / 前向：** `sec_mdl-geometry-linear-algebraic-ops`（正交映射保持范数与内积）；`sec_mdl-concentration-generalization`（`eq_mdl-subgaussian`：有界项的带符号和是亚高斯的；`d` 个这样的和的最大值是 `O(√log d)`）；`sec_transformer-block`（无均值减法的 RMSNorm 及其缩放 `γ`）；作为比较的 11.2 重缩放。前向：11.5（块格式及其组大小）。
**练习：** 6 到 8。核对：为何 `γ` 必须在残差旋转之前折叠，以及哪些参数变得未绑定。核对：哪些旋转离线融合，以及为何下投影之前的那一个不能（SiLU 乘积对任何权重都不是线性的）。推导：全 1 向量在固定 Hadamard 下达到最坏比率，随机符号去掉该对手。推导：标量网格对照高斯源的率失真差距（约 0.25 比特），以及格能恢复其中多少（剩下的那一个码本练习）。测量：一层上二十次随机旋转，A4 的层输出误差对照种子，预测的变异系数对照测得的，然后全模型困惑度上最好与最差的种子。测量：仅权重在 W3 每通道，带与不带残差旋转，从推导预测权重增益更少。开放：在 Qwen3-0.6B 上 SpinQuant 风格地学习残差旋转，对照 W4A4 下二十个随机 Hadamard 中最好的一个，带所花费的计算。
**作者笔记：** 旋转仅当残差流的每一个读取者与写入者都被变换时才精确：嵌入、头（先解绑）、作为读取者的每一个 `W_q, W_k, W_v` 与 `W_g, W_1`、作为写入者的每一个 `W_o` 与 `W_2`，以及两个范数的已折叠 `γ`；精确性单元在其他一切之前运行，失败时用 1.2 的匹配器按层二分。在线旋转需要计算核（`d2l.OnlineHadamard` 在 `W_2` 之前）；说明“免费”只适用于融合的那些。Hadamard 阶：Qwen3-0.6B 与 1.7B 的宽度是 `2^k` 或 `12·2^k`；Qwen3-4B 的 2560 与 9728 需要阶 20 与 76，这就是这里不用 4B 的原因（练习处理一般宽度）；Qwen3-8B 的宽度可用，是 T2 规模的扩展。组大小 16 到 32（11.5 的块格式）时，全宽旋转会跨组混合；那里使用组大小的旋转并说明原因。键值缓存旋转位点被点名并留给 12.6（那里键在 RoPE 之后被旋转）。参考实现：不变性测试是预言机；QuaRot 与 SpinQuant 代码是 try/except 背后的可选比较（任何内嵌之前核对许可证）。不要重教：正交性、亚高斯尾、11.2 的恒等式。库新增：`d2l.hadamard`、`d2l.fast_hadamard`、`d2l.random_hadamard`、`d2l.max_rms`、`d2l.OnlineHadamard`、`d2l.rotate_gpt`、`d2l.learn_rotation`；已提交的旋转种子（符号向量）与每位点铺展表。蓝图 ch11 11.4 有带编号步骤的集中推导 D1、带折叠顺序的不变性推导 D2、导出签名、Hadamard 阶表与练习草图；其 `d2l.kmeans_vq` 导出与码本小节移到延伸阅读笔记本。时间：模拟模型约十七次评估；若超预算，把 A8 与 A6 行砍到 80 个窗口。
**来源：**
- 论文：[QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs](https://arxiv.org/abs/2404.00456)（计算不变性与四个旋转位点）；[SpinQuant: LLM quantization with learned rotations](https://arxiv.org/abs/2405.16406)（学到的旋转以及跨随机旋转的方差）；[QuIP: 2-Bit Quantization of Large Language Models With Guarantees](https://arxiv.org/abs/2307.13304)（非相干处理，推导所遵循的界）；[QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks](https://arxiv.org/abs/2402.04396)（Hadamard 构造，以及为延伸阅读笔记本的格码本）。
- 代码与文档：[QuaRot](https://github.com/spcl/QuaRot) 与 [SpinQuant](https://github.com/facebookresearch/SpinQuant)（参考实现，可选预言机）；[torchao](https://github.com/pytorch/ao)（旋转检查点（checkpoint）遇见真实计算核之处，只读）。
- 课程、教程与博客：[MIT 6.5940](https://hanlab.mit.edu/courses/2026-fall-65940)（进阶量化讲义）；Grootendorst，[A Visual Guide to Quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization)（铺展图所延伸的离群值图）；[EMNLP 2025 efficient inference tutorial](https://aclanthology.org/2025.emnlp-tutorials.1/)（分类中的旋转）。
-->
