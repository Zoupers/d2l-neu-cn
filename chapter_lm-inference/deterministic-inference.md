# 确定性与批量不变推理（Deterministic and Batch-Invariant Inference）
:label:`sec_lm_deterministic_inference`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“12.3 Deterministic and Batch-Invariant Inference · T1”）。
蓝图：docs/llm/blueprints/ch13_serving.md section 13.2。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 同一请求在不同批量中返回不同 logit，因为计算核（kernel）按形状选择其归约顺序，固定该顺序使模型（model）的输出只成为请求的函数。
**开篇：** 读者在 12.1 的解码器上单独运行一个提示，然后作为八个一批中的一行，在几十个词元（token）之后得到两条不同的贪心续写，温度为零且权重（weight）相同。开篇单元在 64 个提示上计数有多少在 128 个词元内分叉，并打印第一个分叉位置的 top-2 logit 差距。问题是：确定性程序中什么依赖于其他行；收尾问题是：去掉该依赖花费什么。
**要教的内容：**
- 批量从哪里进入：GEMM 从 `M`（该步的行数）挑选其瓦片形状与 split-K 策略，因此一行的点积按依赖于批量的顺序求和；split-KV 注意力（attention）计算核从上下文（context）与批量挑选其切开数；分块预填充（prefill）改变哪些词元共享一次归约；浮点加法不满足结合律，因此和在最后几位不同。
- 为何小差异变成不同词元：当 top-2 差距低于扰动时贪心选择翻转，翻转改变之后每一个词元；翻转率是差距分布的性质。
- 批量不变计算核：GEMM 中固定瓦片配置且无 split-K；注意力中固定切开大小（不是固定切开数），使一行的归约树只依赖于其自身长度；RMSNorm 与头的同一规则；批量之外仍不确定的东西（原子操作、库自动调参、工作区大小）以及如何关掉它们。
- 代价：固定瓦片不是每一种形状的最快瓦片；跨批量大小测得的吞吐量损失；何时值得付（可复现评估、调试，以及采样器与训练器概率必须一致的同策略强化学习（reinforcement learning），从强化学习章重述）。
- 两级主张：引擎内部批量不变（对照引擎自身批量 1 运行的逐位相等）以及与 float32 预言机的一致（直到接近平局的相等词元 id，接近平局被计数）；第二级从不从第一级推出。
**推导：** 顺序依赖与翻转概率。在 float32 中，`(1e8 + 1) − 1e8 = 0`，而 `(1e8 − 1e8) + 1 = 1`；`K` 项点积按两种顺序求和相差至多约 `K ε max|x_i w_i|`，因此 logit 扰动是 `δ` 量级。贪心续写在步 `t` 以概率 `P(gap_t < δ)` 翻转，在独立下直到第一次翻转的期望位置数是该概率的倒数。最小情形：BF16 中给出两个不同答案的三项和；然后 Qwen3-0.6B 在 64 个提示上的经验差距分布，以及预测的首次分叉位置对照测得的。
**笔记本：**
1. 问题：批量组成多常改变贪心续写，批量不变模式是否去掉它，代价是什么？12.1 的 `FastGenerator` 中的 Qwen3-0.6B；书语料的 64 个提示；128 个贪心词元。
2. 分叉测量：每个提示单独、作为带随机同批提示的 8 与 32 批量中的一行，以及在 7 与 64 词元的分块预填充之后（13.2 的原语，经由带逐行位置的 `forward` 调用）；每提示首次分叉位置、那里的 top-2 差距、在 128 个词元内分叉的比例。
3. 全部位置上的差距分布，以及从推导得到的预测分叉率，对照测得率。
4. `d2l.det_mode`：固定 GEMM 瓦片（经由一种配置的 Triton 矩阵乘或 `batch_invariant_ops` 库替换）、把 12.2 的计算核设为固定切开大小、在没有计算核处强制 math SDPA 后端、关闭 TF32 并禁用库自动调参的上下文管理器；在其下，每一个生成位置的 logit 对照引擎批量 1 运行逐位相等（`torch.equal`），跨批量大小、块大小与同批请求，或第一个输出不同的运算名称。
5. 代价：快速与确定性模式下批量 1 到 32 的每秒词元，用屋顶线（roofline）解释（对批量 32 正确的固定瓦片在批量 1 浪费带宽，或在批量 32 浪费计算）。
6. 强化学习单元，在已提交工件上：快速模式采样器与训练器前向中同一权重（8.5 的 `d2l.token_logprobs`）之间、在 8.5 的已提交推演（rollout）上的逐词元对数概率比，在快速与确定性模式下：该比的散布，在确定性模式下应精确为 1，在快速模式下不是。
7. 能经受噪声的主张：快速模式下 64 条贪心续写的所述比例在 128 个词元内分叉（待测；该率与差距分布预测相符，落在所述因子内）；在 `det_mode` 下零条分叉且 logit 逐位相等，或点名第一个不同的运算并交付更弱的词元相等保证；吞吐量代价按批量大小报告，带最小与最大。
8. 复用部件：`d2l.FastGenerator`（12.1）、`d2l.split_kv_attention`（12.2）、`d2l.token_logprobs` 与 GRPO 推演（8.5）、`sec_repro` 的种子与确定性算法标志。
**图：** `fig_lm_det_reduction`（一行的点积按两种瓦片调度求和，树并排，最后几位不同）；（图）已分叉提示比例对照位置，快速与确定性；（图）两种模式下每秒词元对照批量。
**重述 / 前向：** `sec_repro`（`subsec_deterministic_arithmetic`：种子、`torch.use_deterministic_algorithms`、为何求和顺序要紧）；`subsec_perf-regimes`（为何固定瓦片花费带宽或计算）；`sec_rl_sequences` 与 8.5（采样器与训练器之间的重要性比，本节测量它）。前向：13.2（引擎的确定性模式与 A10 批量不变核对）。
**练习：** 5 到 8。核对：手工给出四项 BF16 和的两种不同归约顺序。推导：从经验 top-2 差距分布得到期望首次分叉位置，并与测得中位数比较。推导：为何固定切开大小而不是固定切开数使 split-KV 注意力对批量与分块不变。测量：主机 GPU 上 `det_mode` 的吞吐量代价对照批量大小，以及哪一处单一改动（固定瓦片、固定切开、math 注意力）花费最多。测量：发生在差距低于测得扰动的位置上的分叉比例，作为机制的核对。开放：在匹配种子下用快速模式采样器与确定性采样器运行 8.5 的 GRPO 步，并报告 50 步上重要性比与奖励（reward）的漂移。
**作者笔记：** 这不是采样噪声；它是批量组成的确定性函数，正文在其他一切之前这么说。主张层级要紧：`det_mode` 下对照引擎自身批量 1 运行的逐位相等（A10 核对 4(i)）是强主张；对照 float32 预言机、排除并计数接近平局的相等词元 id（A10 核对 4(ii)）是不同且更弱的；两个引擎之间的一致是第三种，二者都不蕴含它。逐位不变可能在普通 PyTorch 计算核下失败（cuBLAS 可能在不同流中或自动调参之后对一种形状选择不同调度）；回退是点名第一个分叉运算并交付词元 id 相等加最大 logit 差，从不静默放宽测试；把结果标给编辑，因为 A10 继承它。`batch_invariant_ops` 库经由 `torch.Library` 替换计算核；钉住其提交，并保留笔记本自己的固定瓦片 Triton 矩阵乘作为不需要外部包的路径。vLLM 的批量不变模式是生产比较（它列出计算能力 8.0 及更高，因此 Ada 与 A100 都合格；其已测模型列表可能省略 Qwen3-0.6B，因此比较使用 Qwen3-1.7B 并在钉住版本读取该页）。推测解码（speculative decoding）的验证遍（12.4）的 `T` 与解码行不同，因此归约也不同，除非 `det_mode` 开启或该遍在 float32 运行；在这里说明，并在 12.4 再说。强化学习单元在 8.5 的已提交推演上运行，从不训练。不要重教：`sec_repro` 的确定性设定、屋顶线。库新增：`d2l.det_mode(token_pad=None, key_pad=None, fixed_split=256)`（在此拥有；13.2 导入它）、`d2l.divergence_report(gen, prompts, batches, chunks, n_tokens)`、`d2l.fixed_tile_matmul`（Triton）。机制与强化学习后果的来源：Thinking Machines 的文章；数值侧：Yuan 等 2025。
**来源：**
- 论文：[Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference](https://arxiv.org/abs/2506.09501)（精度与批量效应如何改变推理（reasoning）输出以及什么缓解它们）；[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)（其批处理使问题可见的引擎，为上下文而引用）。
- 代码与文档：[batch_invariant_ops](https://github.com/thinking-machines-lab/batch_invariant_ops)（批量不变计算核与确定性 vLLM 例子）；vLLM，[Batch Invariance](https://docs.vllm.ai/en/latest/features/batch_invariance.html)（生产模式及其硬件列表）；[Triton](https://github.com/triton-lang/triton)（固定瓦片矩阵乘）。
- 课程、教程与博客：Thinking Machines，[Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)（论证、计算核与同策略强化学习后果）；[CMU 11-868](https://llmsystem.github.io/llmsystem2026spring/)（其强化学习系统讲义，采样器与训练器在那里相遇）。
-->
