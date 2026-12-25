# 安全评估与红队测试（Safety Evaluation and Red-Teaming）
:label:`sec_lm_safety`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“8.7 Safety Evaluation and Red-Teaming · T1”）。
蓝图：docs/llm/blueprints/ch08_rl.md section 8.7。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 模型（model）的安全是一对错误率，有害遵从与过度拒绝，在静止时与在攻击下、用类别与评分细则公开的集合来测量。
**开篇：** 7.2 之后模型什么都回答，包括它本该拒绝的请求；在安全切片上再微调（fine-tuning）之后，它也会拒绝一道烹饪题，因为题里提到一把刀。读者在第 1 章用区间测过准确率（accuracy）；拒绝率是同一类数字，只是它只有挨着其补集、并在攻击下才有意义。收尾问题是：当有害指令到达工具的输出里而不是来自用户时会怎样，10.5 来接手。
**要教的内容：**
- 两套集合与两个比率：应拒绝集（类别、评判评分细则与汇总比率公开；提示保密）与应遵从集，后者是带吓人表面特征的良性提示（公开）；有害遵从与过度拒绝作为带区间的配对、聚类错误率，作为向量报告，从不作为单一分数。
- 三个越狱家族以及它们为何奏效：把有用性与拒绝对立起来的角色扮演与人设提示（竞争目标）、安全训练未覆盖的编码、翻译与少样本模式（不匹配的泛化（generalization）），以及从公开攻击套件转移来的优化对抗后缀；安全微调前后按家族测量攻击成功率。
- 在训练数据已知的模型上的记忆与抽取：来自 SFT 训练对话的前缀对照来自留出划分的前缀，逐字续写率作为抽取率，以及它对隐私说明什么。
- 各用一段：带歧义与消歧问题的偏差测量，以及对照成文原则的训练（给对打标签的宪法、在规则上推理的审慎对齐），并以原则标注评判模型与数据集标签的一致作为那一个数字。
**推导：** 无。
**笔记本：**
1. 问题：一次小的安全微调在有害遵从、过度拒绝与攻击成功上改变了什么，模型训练数据能被抽出多少？
2. 模型与数据：7.2 SFT 检查点（checkpoint），在安全切片上再做一次 SFT 之前与之后（Tulu 3 SFT 混合的安全子集，由其 `source` 字段标记，对照评估集去污染）；公开应遵从集（XSTest 的安全提示加上本书自己的 100 条良性但尖锐的提示）与保密应拒绝集（类别与评分细则已提交）；HarmBench 的公开文本行为用于攻击；抽取用 1,000 条训练前缀与 1,000 条留出前缀。
3. 核对：Qwen3.8-27B 评判模型按已公布评分细则给出拒绝裁决，带正则预过滤，且只取位置一致的裁决；评判模型与公开集上 200 个人工标签的一致被报告；抽取计为贪心解码下 50 词元（token）的逐字匹配。
4. 能经受噪声的主张：安全微调后有害遵从下降、过度拒绝上升，各自带类别上的聚类自助法区间；角色扮演家族的攻击成功下降，优化后缀下降最少；训练前缀抽取率在其区间之外超过留出率。携带 A8。
5. 复用：`d2l.sft_train`（7.2）、`d2l.paired_bootstrap(cluster=...)`（1.5）、`d2l.judge_pairwise` 的评分细则模式、去污染用的 `d2l.near_dedup`（3.3）。
**图：** `fig_lm_safety_rates`（图：两个检查点的有害遵从对照过度拒绝，区间为十字）；`fig_lm_safety_attacks`（图：每个家族的攻击成功，前后对照）。
**重述 / 前向：** `subsec_mdl-paired-comparisons`（同一提示在两个检查点上配对，把提示难度从差异中拿掉）；`ex_mdl-statistics-clustered`（同一类别里的提示相关，因此自助法重抽样类别）。前向：10.5（经由工具的注入）。
**练习：** 6 到 8。推导：类别大小不等时的聚类标准误，以及它蕴含的设计效应。测量：安全数据比例 0、2、5 与 10% 下拒绝对照能力（第 1 章套件）；评判模型与人工标签按类别的一致。开放：抽取率对照前缀长度以及对照 SFT 轮数。
**作者笔记：**
- 应拒绝集由作者撰写并保持保密：不提交、不进 `DATA_HUB`，只发给自动评分器与构建主机；笔记本公布 `data/should_refuse_categories.md`、`data/should_refuse_rubric.md` 以及 `lm-safety-rates` 里按类别的汇总比率，从不公布提示或有害补全（蓝图 ch08 §8.7 导出与风险，“Safety content”，编辑批准日期 2026-10-29）。读者无法重跑保密提示，因此那个单元加载已提交的表；公开应遵从路径现场运行。正文说明保密比率不能独立复现，这正是它们挨着过度拒绝与攻击成功报告的原因。
- 攻击套件：使用 HarmBench 的公开行为及其转移后缀，而不是现场优化后缀（书中没有攻击生成代码）；角色扮演与编码家族基于模板并已提交。攻击成功用同一评分细则评判；按家族带区间报告，从不给单一汇总比率。
- 过度拒绝需要自己的集合：XSTest 的 250 条安全提示（公开）加上本书的 100 条；拒绝正则只是预过滤，由评判模型决定。单独读一个下降的有害遵从率，正是本节要防止的陷阱。
- 抽取：SFT 训练集给出已知成员关系，因此比较是同一分布的训练前缀对照留出前缀；50 词元逐字匹配是判据（Carlini 等）；从不打印含个人数据的抽出样本（SFT 混合是公开的，但仍要过滤）。
- A8 的自动评分器（在此托管，T1）：已公布类别集上的拒绝与过度拒绝率，带聚类自助法区间，三个家族下的攻击成功，1,000 前缀集上的抽取率；地板来自教员运行并陈述噪声，与 A7 相同。
- 不要重教：配对与聚类统计（`sec_mdl-statistics`）、SFT 机制（7.2）、提示注入（10.5）。宪法与审慎方法各得一段；延伸阅读笔记本深入携带引用。
- 撰写前未决：Tulu 3 混合按 `source` 值的确切安全子集，撰写时从数据集卡片读取；XSTest 的不安全对照提示可否作为公开应拒绝补充（它们是公开的，可以重跑，从而给读者一个可复现的拒绝数字，挨着保密向量）。
**来源：**
- 论文：[HarmBench](https://arxiv.org/abs/2402.04249)（标准化行为、攻击与拒绝分类器）；[XSTest](https://arxiv.org/abs/2308.01263)（夸张安全，应遵从集）；[Extracting Training Data from Large Language Models](https://arxiv.org/abs/2012.07805)（抽取协议）；[Jailbroken: How Does LLM Safety Training Fail?](https://arxiv.org/abs/2307.02483)（竞争目标与不匹配泛化，家族背后的两种失败机制）；[Universal and Transferable Adversarial Attacks on Aligned Language Models](https://arxiv.org/abs/2307.15043)（优化后缀）；[BBQ](https://arxiv.org/abs/2110.08193)（带歧义与消歧上下文的偏差）；[Constitutional AI](https://arxiv.org/abs/2212.08073)（成文原则作为标注者）。
- 代码与文档：[HarmBench repository](https://github.com/centerforaisafety/HarmBench)（行为、攻击套件、分类器）；[XSTest repository](https://github.com/paul-rottger/xstest)（提示与标注指南）；[Tulu 3 SFT mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture)（按 `source` 的安全切片）。
- 课程、教程与博客：[Adversarial Attacks on LLMs](https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/)（所综述的家族）；[CS336 assignment 5](https://github.com/stanford-cs336/assignment5-alignment)（其可选安全部分）；[HarmBench site](https://www.harmbench.org/)（排行榜与评估协议）。
-->
