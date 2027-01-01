# 键值缓存淘汰与选择性读取（KV-Cache Eviction and Selective Reading）
:label:`sec_lm_kv_eviction`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“12.7 KV-Cache Eviction and Selective Reading · T1”）。
蓝图：docs/llm/blueprints/ch12_inference.md section 12.4。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 注意力（attention）输出的移动至多是丢掉的注意力质量（attention mass）的两倍乘以最大的值（value）范数，因此保留未来查询（query）会注意到的条目的策略（policy）可以丢掉或跳过其余条目，而其失败出现在一根针（needle）从未检验的任务上。
**开篇：** 读者有 12.6 的四比特缓存，它把字节砍到四分之一，再也不能更少。开篇单元表明，对 Qwen3-4B 在 4,096 词元（token）提示上的一层，最后 32 个查询的大部分注意力质量落在几百个条目上，并且这些条目对接下来 32 个查询几乎相同。问题是其余条目能否丢掉；收尾问题是：当第二个、不同的问题在同一上下文（context）上到来时会发生什么。
**要教的内容：**
- 丢掉一组条目的误差界，以及为何保留质量最大的条目使它最小；持续性假设（persistence hypothesis）（累积的过去注意力预测未来注意力，H2O）与观察窗口假设（observation-window hypothesis）（最后几个查询预览答案所需之物，带池化（pooling）的 SnapKV）；汇聚（sink）加最近窗口作为无需训练的基线（baseline）（从 `subsec_kv-cache-sinks` 重述）。
- GQA 下的实现：得分（score）在一组的查询头上聚合；保留的列保持其原始位置与旋转（淘汰从不重新编号；`kv_len` 对照 `pos`）；读取 FlashAttention 从不物化的概率所需的显式注意力路径，及其预填充（prefill）代价。
- 少读而不少存：依赖于查询的页选择（page selection）（Quest）保留每一个字节，只读取其键（key）界可能得高分的页，因此后来的问题仍能找到其证据；与淘汰的一处差别，以及它每个查询花费什么。
- 在准确率（accuracy）之前测量捕获：保留集合捕获未来查询注意力质量的比例，按策略与预算，对照知道未来的预言机，以及对照同一上下文上的不同问题。
- 超出一根针的评估：单针与多键针、变量跟踪、对整个上下文的聚合、一跳与两跳问答，以及压缩上下文上的第二个问题；为何只按针给方法排名可能是错的。
**推导：** 淘汰界。保留集合 `K`、注意力质量为 `m` 的丢掉集合 `E`，以及 `K` 上重新归一化的输出 `ô`，`‖o − ô‖ ≤ m · max_{t ∈ E} ‖v_t − ô‖ ≤ 2 m max_t ‖v_t‖`；当一个丢掉条目的值指向其余条目的反方向时该界取等。最小情形：质量为 `(0.6, 0.3, 0.1)` 的三个条目，丢掉第三个。
**笔记本：**
1. 问题：哪一种策略在最小缓存上保持准确率，答案是否随任务改变？Qwen3-4B 在现场 4,096 词元（2,048 与 8,192 已提交）；12.6 的任务集与实例（`d2l.ruler_task`、`d2l.kv_sweep`），加上两问题任务，其中第二个、不同的问题在第一个答案之后用分块预填充追加。
2. 在 50 个提示上离线的捕获曲线：按策略与预算，每层捕获的未来注意力质量，对同一问题以及对不同问题。
3. 作为 `KVPolicy` 对象的策略：汇聚加窗口、H2O（累积注意力加最近窗口）、SnapKV（带池化的观察窗口）、作为对照的随机淘汰，以及 Quest 风格页选择（大小 16 的页带每页键界、每查询 top-k 页、缓存完好）；预算为上下文的 1/2、1/4、1/8、1/16。
4. 在 8,192 词元、带长度桶时每步解码（decode）时间，对淘汰策略（读取更少条目）与对页选择（读取更少页），对照账本。
5. 能经受噪声的主张：实例上的配对簇自助区间；H2O 与 SnapKV 在单针任务上直到小预算都匹配全缓存，并在聚合与第二个问题上输掉（方向来自基准（benchmark）；待测）；页选择在淘汰失败之处保住第二个问题，代价是测得的每查询代价；仅按针的排名不同于按任务均值的排名（待测；无论哪一种都报告）。
6. 复用部件：带 `needs_probs`、`prefill_probs`、`observe`、`compact` 的 `KVPolicy`（12.1）；`d2l.kv_sweep`、`d2l.ruler_task`、`d2l.ruler_score`（12.6）；用于页选择读取的 `d2l.paged_decode_attention`（12.2）；`d2l.paired_bootstrap`（1.5）。
**图：** `fig_lm_kve_policies`（一行缓存，带汇聚、窗口、重击者（heavy hitter）、被淘汰条目，以及选择性读取会触及的页）；（图）同一问题与不同问题下捕获的未来质量对照预算；（图）每种策略的相对准确率对照键值字节比例，带检索、聚合与第二问题面板，以及仅针排名对照全任务排名的斜率图。
**重述 / 前向：** `subsec_kv-cache-sinks`（带汇聚的滑动窗口，基线；`sec_what-attention-computes` 解释汇聚的小范数值）；`sec_attention-at-scale`（在线 softmax 从不物化概率）；12.6 的字节核算。前向：14.5（学到的稀疏注意力，那里选择与模型（model）一起训练；Quest 是其无需训练的近亲）。
**练习：** 6 到 8。核对：为何在 Qwen3-4B 中得分必须在一组的两个查询头上聚合，以及若每个头选择自己的条目会坏掉什么。推导：界 `2 m max‖v‖` 取等的一个实例。推导：页选择的每查询代价（读取的页界、打分的页、聚集的页）对照完整读取，作为页大小与 top-k 的函数。测量：预算 1/8 下 SnapKV 的窗口属于 {8, 32, 128} 与池化属于 {1, 7, 15}，预测哪一个帮助第二个问题。测量：在一次标明的消融（ablation）中，把问题放在上下文之前（观察窗口之外）的淘汰。开放：设计一项任务，使带大预算的查询感知淘汰仍然失败而四比特量化（quantization）缓存成功，或把 1/4 的 SnapKV 与四比特 KIVI 组合，并检验损失是否相加。
**作者笔记：** 针测试奖励任何保留问题所要之物的方法，对聚合、多跳或后来的问题什么也不说；两问题任务就是为了表明这一点，必须留下。除那一次标明的消融外，问题放在最后（RULER 顺序）。在不同问题到来之前施加的问题感知压缩是中心失败，被测量而不是被论证。淘汰条目不得重新编号位置；新词元的位置是 `pos`，不是 `kv_len`。为列和而用显式注意力做预填充比融合预填充慢得多；预填充一次、分支出许多，并打印预计代价。页选择从 12.2 的页感知计算核（kernel）（块大小 16）读取每页键界；界在预填充时计算一次，并按追加的页更新。随机淘汰是每一种策略都必须胜过的对照。需要训练的方法（带学到索引器的稀疏注意力、混合模型）是第 14 章；正文说一次这些策略适用于任何检查点（checkpoint）。不要重教：汇聚、在线 softmax、12.6 的量化器。库新增：`d2l.SinkWindowPolicy`、`d2l.H2OPolicy`、`d2l.SnapKVPolicy`、`d2l.RandomEvictPolicy`、`d2l.QuestPolicy`、`d2l.attention_capture`；工件：捕获曲线以及已提交扫描表的淘汰行（与 12.6 共享）。蓝图 ch12 12.4 有推导 D3（该界）、策略实现笔记（按键值头选择、原始位置、`kv_len` 对照 `pos`）、任务列表与练习草图。
**来源：**
- 论文：[H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models](https://arxiv.org/abs/2306.14048)（累积注意力淘汰与持续性观察）；[SnapKV: LLM Knows What You are Looking for Before Generation](https://arxiv.org/abs/2404.14469)（带池化的观察窗口选择）；[Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453)（汇聚与滚动窗口，基线）；[Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference](https://arxiv.org/abs/2406.10774)（带键界的依赖于查询的页选择）；[KV Cache Compression, But What Must We Give in Return?](https://arxiv.org/abs/2407.01527) 与 [SCBench: A KV Cache-Centric Analysis of Long-Context Methods](https://arxiv.org/abs/2412.10319)（表明单问题调参在共享上下文与多轮使用下失败的基准）。
- 代码与文档：[H2O](https://github.com/FMInference/H2O) 与 [SnapKV](https://github.com/FasterDecoding/SnapKV)（参考策略）；[kvpress](https://github.com/NVIDIA/kvpress)（作为可选预言机的缓存压缩库）；[RULER repository](https://github.com/NVIDIA/RULER)。
- 课程、教程与博客：[CMU 11-868](https://llmsystem.github.io/llmsystem2026spring/)（其注意力汇聚讲义）；[EMNLP 2025 efficient inference tutorial](https://aclanthology.org/2025.emnlp-tutorials.1/)（分类中淘汰对照选择）；[MIT 6.5940](https://hanlab.mit.edu/courses/2026-fall-65940)（长上下文讲义）。
-->
