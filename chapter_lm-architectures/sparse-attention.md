# 学到的稀疏注意力（Learned Sparse Attention）
:label:`sec_lm_sparse_attention`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“14.5 Learned Sparse Attention · T1”）。
蓝图：docs/llm/blueprints/ch14_architectures.md section 14.5。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 一个学到的索引器（indexer）选择查询（query）读取上下文（context）的哪些块，选择的代价是便宜地给每一个键（key）打分，训练与推理（inference）必须在同一选择上一致。
**开篇：** 12.7 的驱逐把词元（token）永远丢掉；模型（model）可以保留一切，并学会每个查询需要哪些块。具体例子是开篇单元：DeepSeek-V3.2 与 GLM-5 读取 131,072 个键中的 2,048 个（1.56%），MiniMax-M3 读取 16 个大小 128 的块加一个局部块（一百万的 0.21%），V4 读取其压缩条目中的 512 个加一个 128 词元窗口。开放问题：选择本身花费什么，何时它比读取一切更便宜？
**要教的内容：**
- 块选择：键按块池化（pooling）并对照查询打分（MoBA），或一条压缩分支加一条所选分支加一个窗口，在一个分组查询注意力（grouped-query attention, GQA）组内共享（NSA）；页界作为更便宜的得分（score）（Quest）；由闪电索引器（lightning indexer）做词元级选择，其头用 ReLU 计算核（kernel）给每一个键打分并留下顶部 2,048 个（DSA），主注意力（attention）取多头潜在注意力（multi-head latent attention, MLA）的多查询形式。
- 训练–推理一致性：索引器先被训练去匹配稠密（dense）的头求和注意力（一次 KL 预热（warmup）），然后冻结（frozen）进稀疏（sparse）阶段，那里它不接收语言模型（language model）梯度（gradient），损失（loss）限制在所选集合上；训练时与推理时的选择计算核相同；稠密模型上推理时的 top-k 是另一种体制（12.7）。
- 代价：选择给全部 n 个键打分，因此稀疏注意力不是 O(k)；交叉点 n 高于 k a 除以 (a 减 b)，加速上限为 a 除以 b（V3.2：上限 17.0，在 131,072 处 13.4，盈亏平衡约 2,176）；按头选择读取各头集合的并，而组共享选择付出 k，但按头最优更差；跨层索引复用（V4.1 的 `index_source_layer_ids`、GLM-5.3 的 21 个完整与 57 个共享索引器）以及层次压缩（V4 的比率 4 与 128）是已交付的答案。
- 选择质量：注意集合 S 的误差以两倍最大值（value）范数（norm）乘被省略质量为界，因此真实注意力的 top-k 是预言机；均值池化的键可能藏起一个尖锐的键。
**推导：** 全注意力对照打分加 k 个块的每查询浮点运算次数（FLOPs）（`eq_lm_sparse_cost`、`eq_lm_sparse_cap`）以及被省略质量误差界（`eq_lm_sparse_err`）。最小情形：64K 上下文、块大小 64、k 16；在 V3.2 维度上 a 等于 2H(2r 加 d_r)，278,528，b 等于 2 H_I d_I，16,384，k 2,048。核对单元：公式对照 V3.2 与 GLM-5 上 n 从 4K 到 1M 的 `config_stats(...).flops_per_token(n)`（相对 1e-9）；在 512 个键的带种子 Dirichlet 上对 1,000 个随机集合的界；期望并集大小 n(1 减 (1 减 k/n)^G) 对照 n 4,096、k 256、G 4 的蒙特卡洛（Monte Carlo）。
**笔记本：**
1. 问题：窗口加 top-k 块在检索上是否匹配全注意力，每条选择规则在固定预算下捕获多少头求和质量，选择在时间上花费什么？
2. T1 上的三次测量。冻结的 Qwen3-0.6B 上的选择质量：两层（头求和注意力熵（entropy）最大与最小），来自本书语料的 4,096 词元文档（200 训练、50 留出、无章节重叠），一个带 4 个宽度 64 的头的 `LightningIndexer`，由 KL 预热训练（1,000 步，1e-3）然后 300 步稀疏，预算 k 取 {64, 128, 256, 512}，对照 MoBA 的块门（块大小 32）与 Quest 的页界（页大小 16），两个索引器种子。训练进去的稀疏性：宽度 256、6 块、上下文 2K，在 `d2l.recall_task` 上（64 对，词表（vocabulary）512）与语言模型批量 1:1 混合；实验臂（arm）为全注意力、窗口 128、窗口加 top-4 个大小 64 的块；两个种子，在 2K、4K 与 8K 的回忆。选择开销：V3.2 维度上 bf16 多查询注意力（multi-query attention, MQA）形式的一层；实验臂为稠密吸收、词元 top-k（64 个宽度 128 的索引器头，顶部 2,048）、块 top-k（块大小 128，顶部 16）；n 从 4K 到 64K，批量 1 与 8；来自剖析器的打分、top-k、聚集与注意力时间，五次重复，拟合 tau0 加 tau1 n。
3. 核对：聚集对照掩码（mask）实现（fp32 下 1e-5）；覆盖每一块的 top-k 等于因果 SDPA（1e-5）；k 至少为 n 的词元 top-k（1e-6）；因果性精确；索引器对照 DSA 方程 1 的字面 einsum（1e-6）；`d2l.indexer_kl_loss` 等于 `F.kl_div`（1e-6），对固定目标梯度为零；预言机集合捕获的质量不少于任何集合。
4. 能经受噪声的主张：训练过的索引器捕获的头求和质量多于块门或页界，且差距随预算缩小而变宽（在文档上自助）；带窗口的臂在其窗口之外接近机会水平，块臂居中（若一分钟运行不收敛则报告“未收敛”）；选择时间按测得报告，浮点运算加速从不呈现为墙钟时间（wall-clock time）。
5. 复用部件：`d2l.MLAAttention`（14.3）、`d2l.RefinedAttention`（14.4）、`d2l.load_qwen3`（1.2）、`d2l.book_corpus`（2.4）、`d2l.config_stats`、`sec_windowed-linear-attention` 的窗口掩码、`d2l.paired_bootstrap`。
6. 全程 T1（至多 12 GiB，约 14 分钟）；工件 `lm-arch-sparse-profiles`（按 n 与臂，计算核类别时间、内存、选择回忆）。`config_stats` 在这里增加 `dsa` 与 `csa2` 层种类。
**图：** `fig_lm_block_select`（一个查询、块摘要、所选块与窗口；四条规则并排）；`fig_lm_sparse_recall`（每条规则捕获质量对照预算）（图）；`fig_lm_sparse_profile`（三个臂的每类时间对照上下文，画出浮点运算上限）（图）。表 `tab_lm_sparse_released`、`tab_lm_sparse_union`。
**重述 / 前向：** `sec_windowed-linear-attention`（固定窗口与 `subsec_attn-receptive-field`，当作给定）；`sec_kv-cache`；14.3 的吸收（`eq_lm_mla_absorb`）；`sec_mdl-divergences-distances`（预热的 KL）；12.7 的驱逐作为对照；5.3 的解码（decode）模型。前向：无。
**练习：** 7。推导：平衡打分与读取的块大小；GLM-5 的上限（a 139,264，b 8,192，上限 17.0）；相关头下的并集大小；MiniMax-M3 的被注意占比（0.21%）。测量：冻结模型单元上的预算扫描；拟合到稠密模型的事后索引器对照训练进去的臂。核对：V4.1-Flash 的 `index_source_layer_ids` 与 `kv_source_layer_ids` 对照其缓存公式。开放：14.3 的潜在量作为基底（在潜在量上做索引）以及按 GLM-5.3 的 21 对 57 比率做索引复用。
**作者笔记：**
- 会出错的三条主张：“稀疏注意力是 O(k)”（索引器给全部 n 个键打分）；“浮点运算加速就是墙钟加速”（去测量）；“稠密模型上的 top-k 是同一件事”（稀疏模型是训练出来或事后改装的；推理时体制属于 12.7）。压缩比率改变选择的单位（V4 在比率 128 下的 top-512 覆盖 65,536 个词元）。在 DSA 中索引器得不到语言模型梯度；当读者问它为何不漂移时要说明。
- 精度：按 V3.2 报告，DSA 在推理时以 fp8 打分；笔记本对训练与推理一律使用 bf16 并陈述该约定（每个被打分的键 2 H_I d_I 浮点运算）。V4.1 层次的“压缩除以被扫描条目”是一项假设，对照报告的 §2.3 核对。
- 硬件回退：NSA 的 Triton 计算核不保证在 Ada 上可用（仅 PyTorch 聚集，计算核作为设计参考）；FlashMLA 的稀疏计算核在 A100 上不可用（说明它，测量聚集路径）；若 Qwen3-0.6B 上的即时捕获很慢，使用 2K 文档与一层；若检索臂的一分钟训练失败，跑一对种子约 3 分钟或报告“未收敛”。
- 库新增：`d2l.block_gate_scores(q, k, block, *, causal=True)`、`d2l.page_bound_scores(q, k, page)`、`d2l.block_topk_attention(q, k, v, *, block, topk, window=0, init_blocks=1, group_shared=True, impl='mask'|'gather')`、`d2l.LightningIndexer(d, num_heads_I, dim_I)`、`d2l.token_topk_attention(q, k, v, scores, topk)`、`d2l.indexer_kl_loss(I, p, selected=None)`、`d2l.mass_recall(attn, selected)`、`d2l.recall_task(num_pairs, ctx_len, vocab, seed)`。细节：蓝图 ch14 §14.5（四条规则、DSA 的两阶段训练日程、练习数字）。
**来源：**
- 论文：[Native Sparse Attention](https://arxiv.org/abs/2502.11089)（压缩、所选与窗口分支，硬件对齐）；[MoBA](https://arxiv.org/abs/2502.13189)（上下文上的块路由）；[Quest](https://arxiv.org/abs/2406.10774)（页界；推理时对照）；[DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)（闪电索引器、两阶段日程、fp8 打分）；[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)（带索引器的层次压缩）；[DeepSeek-V4.1-Flash](https://arxiv.org/html/2609.19969v1)（跨层索引复用，§2.3）；[IndexCache](https://arxiv.org/abs/2603.12201)、[HISA](https://arxiv.org/abs/2603.28458)、[HySparse](https://arxiv.org/abs/2602.03560) 与 [You Only Index Once](https://arxiv.org/abs/2606.06467)（2026 年的索引复用、层次索引与混合稀疏变体，各一个短语）。
- 代码与文档：[fla-org/native-sparse-attention](https://github.com/fla-org/native-sparse-attention)（NSA 计算核）；[MoBA](https://github.com/MoonshotAI/MoBA)；[DeepSeek-V3.2-Exp](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp)（索引器参考）；[FlashMLA](https://github.com/deepseek-ai/FlashMLA)（稀疏计算核及其目标）；如 `sec_windowed-linear-attention` 所教的 FlexAttention。
- 课程、教程与博客：[How to Scale Your Model](https://jax-ml.github.io/scaling-book/)（注意力代价模型）；[CMU 11-711, Spring 2026](https://cmu-l3.github.io/anlp-spring2026)（缩放序列长度讲义）；[Stanford CS336, Spring 2026](https://cs336.stanford.edu/)（注意力替代）。
-->
