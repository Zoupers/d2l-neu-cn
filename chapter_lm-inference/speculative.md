# 推测解码（Speculative Decoding）
:label:`sec_lm_speculative`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“12.4 Speculative Decoding · T1”）。
蓝图：docs/llm/blueprints/ch12_inference.md section 12.2。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 便宜的草稿模型（drafter）提出若干词元（token），目标在花费约一次权重（weight）读取的一遍中验证它们，接受或重采样规则使输出分布精确等于目标的分布。
**开篇：** 读者有 12.1 的解码器，它对每一个词元读取每一个权重，以及 `sec_kv-cache` 的练习，表明在步带宽受限时，五个词元的一遍花费大约与一个词元的一遍相同。开篇单元打印 Qwen3-4B 在批量 1 下、同一图机制上一步一词元与五词元验证遍的测得时间，几乎相等。问题是验证哪五个词元；收尾问题是草稿模型自身的代价何时吃掉增益。
**要教的内容：**
- 一轮：从草稿模型的分布 `q` 起草 `γ` 个词元，目标在 `[y, x_1, …, x_γ]` 上运行一次，以概率 `min(1, p/q)` 接受 `x_i`，在第一次拒绝时从归一化的 `max(p − q, 0)` 采样，全部接受时再取一个奖励词元；一轮之后每个缓存里有什么，以及 `rollback` 如何恢复它。
- 精确性：发出的词元服从 `p`，接受概率 `Σ min(p, q) = 1 − TV(p, q)` 是任何精确规则能做到的最好；`p` 与 `q` 都必须是同一采样器的已处理分布（温度、top-k、top-p）。
- 常数接受 `α` 下每次目标调用的期望词元 `(1 − α^{γ+1})/(1 − α)`，一般情形为 `Σ_i Π_{j ≤ i} α_j`；按位置、任务与采样器的接受。
- 带草稿代价比 `c`、目标更宽的一遍以及批量的墙钟模型：带宽受限理想化下 `S(γ) = E[N]/(1 + γ c)`，`γ` 上的内部最优，以及某个 `γ` 仅当 `α` 超过 `c` 才有帮助的规则。
- 推测在何处落败，各自带其修正：即时草稿模型（给它上图）、越过脊点（ridge point）的批量（降低 `γ` 或关掉）、带满缓存草稿模型的长上下文（context）（封顶草稿模型的上下文）、接受落到 `c` 以下的草稿模型（对齐更好的草稿模型，12.5）；从提示做 n 元起草作为文本重复时获胜的免费基线（baseline）。
**推导：** 精确性与期望接受长度。对一个位置，`P(Z = x) = min(p, q) + (1 − β) · max(p − q, 0)/(1 − β) = p`，其中 `β = Σ min(p, q)`；带奖励词元递归跨位置。然后 `E[N] = Σ_{i=0}^{γ} α^i`。最小情形：`p = (0.5, 0.3, 0.2)`、`q = (0.2, 0.5, 0.3)`：`β = 0.7`，残差 `(1, 0, 0)`，`Z` 的分布手工恢复 `p`。
**笔记本：**
1. 问题：测得加速是否跟随墙钟模型，它在何处落到 1 以下？目标 Qwen3-4B，草稿模型 Qwen3-0.6B（相同分词器（tokenizer）与对话模板），二者都在 12.1 的图化解码器中；来自对话集、HumanEval 与 GSM8K 的各 48 个提示；贪心、Qwen 推荐的采样，以及温度 1。
2. 玩具：带十行规则编码的六符号 `p, q`，`10⁶` 个输出对照 `p` 的直方图；三符号二元组对，其 27 条三词元序列用卡方检验与精确联合比较（这抓住奖励词元的差一错误）。
3. `γ = 8` 下按位置的接受统计（每一个更小的 `γ` 是这些轨迹的前缀；已提交）。
4. 目标在 `T` 从 1 到 9 以及草稿模型在图与即时模式下的微基准；模型在 `(b, γ)` 上的预测；在从未用于拟合的 12 个单元上的端到端测量，对照 12.1 的图化仅目标解码器。
5. 四种落败体制，各自测量并预测；退化草稿模型扫描（草稿模型权重上的高斯噪声在常数 `c` 下降低 `α`）在 `α = c` 附近穿过 `S = 1`。
6. n 元草稿模型（`d2l.NGramSpeculator`，提示查找，无训练），在对话上对照引用检索段落的提示。
7. 能经受噪声的主张：每一项任务上 `E[N] > 1`；按提示上的配对区间，代码高于对话、贪心高于采样；模型在留出单元上以所述中位误差预测端到端加速（仅当中位误差低于 10% 且重复散布低于它时才支持）；仅当 `S` 的整个最小–最大区间低于 1 时才主张落败；该对的小规模比（带图时 `c` 接近 0.15）使增益小于论文的两到三倍，正文这么说。
8. 复用部件：`d2l.FastGenerator`（`verify/commit/rollback`、`processed_probs`）、`d2l.decode_ledger`、`d2l.bench_decode`（12.1）；用于贪心相等核对的 `d2l.det_mode`（12.3）；`d2l.ServingModel`（硬件章）；`d2l.paired_bootstrap`（1.5）；作为从 logit 到分布的函数的 `sec_decoding` 采样器旋钮。
**图：** `fig_lm_spec_round`（一轮：草稿步、宽的目标遍、接受、拒绝、重采样、奖励；前后的缓存内容）；（图）按任务与采样器的按位置接受，带区间；（图）`(b, γ)` 上测得与预测的加速，带 `S = 1` 等高线。
**重述 / 前向：** `sec_transformers-further-reading`（接受规则 `min(1, p/q)` 带残差 `max(0, p − q)` 以及精确性主张在那里陈述；证明在这里是新的）；`sec_kv-cache` 关于一遍验证 `m` 个起草词元的练习；`sec_decoding`（温度、top-k、top-p、min-p）；`sec_mdl-divergences-distances`（全变差距离）；`eq_hw_decode_bound`。前向：12.5。
**练习：** 6 到 8。核对：在 `c = 0.15`、`γ = 4` 给出 `S = 2` 的常数 `α`，以及 `α = 0.6` 能否对任何 `γ` 达到它。核对：手工做一个残差。推导：边际 `γ` 规则以及 `S(γ)` 的单峰性。推导：依次尝试两个独立草稿、带两次缩减的残差，仍然产生 `p`（12.5 的树规则）。测量：代码上温度从 0 到 1.3 对照 `α_1` 与 `S`，从调温 softmax 对的 `TV(p, q)` 预测。测量：int4 草稿模型以及目标自身的前 12 层作为草稿模型，`S` 对照 `c`，带 `α = c` 线。开放：2.5 检索设定中书语料上的 n 元草稿模型，以及它输给 0.6B 草稿模型的检索上下文长度。
**作者笔记：** 推测不在分布上改变输出（证明），在贪心解码（decode）中只经由 `T` 词元遍与一词元遍之间的浮点噪声而不同；那些接近平局的翻转是真实的，在这里测量，也是贪心相等核对 `d2l.spec_greedy_check` 在 float32、关闭 TF32 或在 12.3 的 `det_mode` 下运行的原因（A10 核对 8 要求二者之一）。两个分布都必须来自带相同设定的 `processed_probs`；故意不匹配的单元展示错误输出。按每次目标调用计数词元，不是每次草稿调用；把草稿与接受时间计入 `S`；对照图化仅目标解码器测量，从不对照即时基线。接受依赖于任务、采样器、模板与草稿模型规模；它不是模型常数。追上草稿步（`κ = 1`）在简单批量实现中是真实代价。循环或混合目标（Qwen3.5）不能靠递减位置回滚被拒绝的后缀；12.5 回到这一点。4B 加 0.6B 加缓存，在批量 32、上下文 512 下内存约 11 到 13 GiB；若槽更紧，把批量减半并丢掉 `b = 32` 单元，把计算受限体制陈述为预测。Qwen 的采样器设定在撰写时从模型卡读取。Transformers `assistant_model` 路径是库预言机；vLLM 的单一 `--speculative-config` 被点名为生产开关。不要重教：已陈述的规则、预填充（prefill）对照解码、缓存字节。库新增：`d2l.sd_accept`、`d2l.Speculator`、`d2l.DraftModelSpeculator`、`d2l.NGramSpeculator`、`d2l.speculative_generate`、`d2l.spec_speedup_model`、`d2l.spec_greedy_check`、`d2l.SpecStats`；工件：接受轨迹、步时微基准以及测得对照预测网格。`Speculator` 协议（`reset/prefill/propose/commit`，链的 `tree = None`）是第 13 章交接：13.2 的调度器对选择加入的行每次迭代调用 `propose` 与 `commit`。蓝图 ch12 12.2 有带步骤与核对的推导 D1 到 D4、代码中的协议、采样器臂与练习草图。
**来源：**
- 论文：[Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)（算法与证明）；[Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318)（独立表述）；[MagicDec: Breaking the Latency-Throughput Tradeoff for Long Context Generation with Speculative Decoding](https://arxiv.org/abs/2408.11049)（为何上下文与批量改变权衡；封顶缓存的草稿模型）。
- 代码与文档：[gpt-fast](https://github.com/pytorch-labs/gpt-fast)（`generate.py` 的推测路径）；[prompt-lookup-decoding](https://github.com/apoorvumang/prompt-lookup-decoding)（n 元基线）；[SpecDecode-Bench](https://specdecode-bench.github.io/)（增益消失的条件，为落败体制而读）。
- 课程、教程与博客：Hugging Face，[Assisted Generation](https://huggingface.co/blog/assisted-generation)（草稿与验证的库侧视角）；vLLM，[EAGLE-3 speculative decoding on AMD Instinct](https://vllm.ai/blog/2026-07-13-eagle-3-amd-instinct)（覆盖草稿模型、n 元、EAGLE 与 MTP 的单一 `--speculative-config`）；Smola，[Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/)（最大耦合图景）；[CMU 11-868](https://llmsystem.github.io/llmsystem2026spring/)（其生成与推测解码讲义）。
-->
