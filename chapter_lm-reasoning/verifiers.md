# 验证器与过程监督（Verifiers and Process Supervision）
:label:`sec_lm_verifiers`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“9.4 Verifiers and Process Supervision · T2”）。
蓝图：docs/llm/blueprints/ch09_reasoning.md section 9.4。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 逐步打分器看见结局打分器看不见的东西，即第一个错误步骤，并为此付出标签的代价，而标签只与产生它们的生成器一样好。
**开篇：** 两份候选解答经由不同路线到达同一个错误答案；结局打分器给它们相同的评分，而逐步打分器在每一份里找到第一个错误步骤。具体例子是一道 `chain` 题，两份候选被切成 `Step k:` 行，下面是蒙特卡罗（Monte Carlo）步骤标签。悬而未决的问题：谁为标签付钱，在一个生成器的错误上训练的打分器，在另一个生成器上是否仍然有效？
**要教的内容：**
- 结局对照过程奖励（reward）模型（model）（`tab_lm_verifier_kinds`）：各自读什么、在什么上训练、各自能定位什么。
- 蒙特卡罗步骤标签：从每个前缀做 K 次推演（rollout）；软标签是正确比例，方差为 V(1 减 V)/K，硬标签（任何一次推演正确）偏乐观，均值为 1 减 (1 减 V)^K（K 为 8 时：V 为 0.05 时 0.337，V 为 0.3 时 0.942）；标注代价是 K L (S 减 1)/2 个词元（token），在 S 为 6、K 为 8 时约为解答自身代价的 21 倍。
- 信用分配（credit assignment）：价值（value）鞅 V(s_j) 等于期望的下一价值，增量 Delta_j 是步骤优势（advantage），交叉相关为零，Var(R) 等于它们二阶矩之和，局部信用与结局权重有相同的期望梯度（gradient）；方差排序并不普遍，要测量而不是断言。
- 先批评再裁决的生成式验证器（verifier）（一段做完的例子，带一个零样本实例）以及跨生成器的校准：在 pi 上训练的打分器低估更强的生成器、高估更弱的生成器（方向是预测，在笔记本里检验）；AUROC 与 ECE 各用一小段定义。
**推导：** 蒙特卡罗步骤标签的方差对照每步推演次数，以及鞅恒等式。最小情形：四个独立步骤的链，每步以概率 0.8 正确，R 等于它们的乘积，在 16 种结局上枚举：鞅与方差恒等式成立到 1e-12（Var(R) 0.2418），结局权重、价值基线（baseline）与局部信用在每一步都有相同均值 0.0819，ORM 对照局部的方差比为 1.53、1.12、0.84、0.64，跨四个步骤（重新测量；这是“没有排序”的证据）；在 V 属于 {0.05, 0.3}、K 属于 {4, 8, 16} 上的一百万个蒙特卡罗标签与公式相符，落在 3 个标准误之内。
**笔记本：**
1. 问题：在相同候选池上，逐步重排序是否胜过结局重排序，按每份已标注解答与按每次浮点运算次数（FLOPs），增益是否经得住更换生成器？
2. 模型与数据：打分器骨干 Qwen3-0.6B，带秩 32 的 LoRA 与打分头（head）（`d2l.ProcessScorer`，按 8.1 的 `d2l.RewardModel` 模式构建，读取多个位置）；训练解答来自非思考模式的 Qwen3-1.7B，在 GSM8K 训练集与 `chain` 训练集上（1:1），每题四份解答，n_train 属于 {500, 2,000, 8,000} 道题；标签为 ORM、PRM-hard 与 PRM-soft，K 为 8；一轮（epoch），学习率（learning rate）1e-4，三个随机种子。评估池：三个生成器（Qwen3-0.6B、1.7B、4B）各自在每个测试划分 500 道题上每题 16 个样本。
3. 用 `d2l.select_by_score` 做 n 属于 {1, 2, 4, 8, 16} 的重排序（200 次试验）；基线为随机、多数（来自 9.5）与预言机 pass@n；三种 PRM 聚合（最小、乘积、最后）；代价为标注 FLOPs 加 6N 训练加每个候选 2N 推理（inference）。
4. 核对：上面的 `verifier-credit` 单元；桩引擎在 3 个标准误之内复现 2,000 次标注；因果核对：更早步骤的分数不依赖于更后的词元（fp32 下 1e-5）；20,000 次校准抽样的 `d2l.ece` 低于 0.02；`d2l.auroc` 等于穷举对计数；完美打分器下的 `select_by_score` 等于 1 减 C(m 减 c, n)/C(m, n)，对照 `d2l.pass_at_k` 到 1e-9。
5. 能经受噪声的主张：过程打分器在训练生成器上 best-of-16 的增益，以及在另外两个生成器上的下降，仅当配对区间（各打分器共用随机种子）排除零且三个种子符号一致时才陈述；ORM 可能按 FLOPs 获胜，笔记本允许发现这一点。报告：按生成器的 best-of-n 准确率（accuracy）、AUROC、ECE 与可靠性图。
6. 复用部件：`d2l.score_choices`、`d2l.pass_at_k`、`d2l.extract_answer`、`d2l.verify_math`、`d2l.sample_responses`、`d2l.add_lora`、`d2l.paired_bootstrap`、`d2l.ComputeLedger`。
7. T1 配置：已提交标签（`lm-prm-mc-labels-v1`）与池；在 2,000 份解答上一个种子的现场 ORM 与 PRM-soft 打分器；20 份解答上的标注演示；三个种子的表来自已提交结果。
**图：** `fig_lm_prm_labels`（一条轨迹上的步骤标签，软与硬，以及产生它们的推演）；`fig_lm_prm_rerank`（按打分器与生成器的 best-of-n 准确率，预言机虚线）（图）；`fig_lm_verifier_calibration`（可靠性图，15 个箱，按生成器）（图）。表 `tab_lm_verifier_kinds`、`tab_lm_verifier_credit`、`tab_lm_verifier_labelcost`（K 属于 {4, 8, 16}，S 属于 {3, 6, 10}）。
**重述 / 前向：** 8.1 的奖励头用一句（仅构造器模式）；`sec_regularized` 的稠密对照终止奖励一段（重述，然后定量化）；`subsec_rl_sequences_hacking`（没有防护就把打分器当作强化学习（reinforcement learning）奖励会招来它）；`subsec_mdl-paired-comparisons` 与 `sec_mdl-statistics` 用于配对检验与自助法。前向：无。
**练习：** 7。推导：达到目标标签置信度所需的每步推演次数；使硬标签偏差最大的 V，1 减 K^(减 1/(K 减 1))，K 为 8 时约 0.26。测量：已提交分数表上的三种步骤聚合（最小、乘积、最后）；`d2l.verify_math` 与 `chain` 上精确整数匹配的一致性。核对：四步链上的鞅恒等式。开放：先写批评再给裁决的生成式验证器，用本部分的 Qwen3.8-27B 评判模型零样本打分，并在 MATH-500 上与训练过的打分器比较。
**作者笔记：**
- 用蒙特卡罗训练的过程打分器学到的是标注生成器下的价值，不是步骤正确性；这是本节的中心警示，也是跨生成器下降被预测而不是被发现的原因。硬标签偏乐观，软标签有噪声；二者都报告。
- 步骤边界：`d2l.split_steps` 使用 `Step k:` 行，并以空行作为回退；评估时使用训练时的切分器；从 PRM 训练中丢掉少于 2 步或多于 12 步的解答并报告比例。Qwen3 可能忽略 `Step k:` 指令；空行切分器是回退。
- 绝不要把相同的题用于标注、训练与评估；在每一次 best-of-n 比较中计入验证器推理词元；同一生成器内的排名比跨生成器的阈值更稳定。
- 参考实现：钉住发行版中 TRL 的 `PRMTrainer` 或 `RewardTrainer`（待核实）作为可选生产单元；`search-and-learn` 作为回退预言机。已发布的 PRM 不是依赖。`peiyi9979/Math-Shepherd` 未声明许可证（2026-10-29 核对），仅可下载、仅可分析；`lm-prm-mc-labels-v1` 不含 Math-Shepherd 行。PRM800K（MIT）与 `Qwen/ProcessBench`（Apache-2.0）可选。
- 计算：标注主导 T2 预算；若放不下，把 K 降到 4、题数降到 2,000 并报告账本。用于标注的生成器在推演引擎下运行，从不与打分器训练同时进行。
- 库新增：`d2l.split_steps(text) -> list[tuple[int, int]]`、`d2l.mc_step_labels(engine, problem, steps, K=8, reward_fn=None, max_new_tokens=256, ledger=None) -> dict`、`d2l.ProcessScorer(model_id, mode='orm'|'prm', lora_rank=32)`，带 `.forward(input_ids, attention_mask, read_positions) -> Tensor[B, S]` 与 `.score_solution(problem, solution)`、`d2l.scorer_loss(logits, targets, mask, soft=True)`、`d2l.aggregate_prm(step_scores, how='min'|'prod'|'last'|'mean')`、`d2l.ece(probs, labels, bins=15)`、`d2l.auroc(scores, labels)`、`d2l.select_by_score(scores, correct, n, n_trials=200, seed=0)`（由 9.5 复用）。工件：`lm-prm-mc-labels-v1`（JSONL：problem_id、generator、step_spans、soft、hard、n_gen_tokens）、`lm-scorers-v1`（按模式与种子的 LoRA 打分器权重（weight））、带 `orm_score` 与 `prm_scores` 的逐候选分数表供 9.5 使用。细节：蓝图 ch09 §9.4。
**来源：**
- 论文：[Let's Verify Step by Step](https://arxiv.org/abs/2305.20050)（MATH 上带人工标签的过程对照结局监督）；[Math-Shepherd](https://arxiv.org/abs/2312.08935)（无人工标注的蒙特卡罗步骤标签）；[Solving math word problems with process- and outcome-based feedback](https://arxiv.org/abs/2211.14275)（轨迹误差度量；GSM8K 上最终答案误差相近，在摘要中确认）；[Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168)（GSM8K 上的结局验证器与 best-of-n）；[Generative Verifiers: Reward Modeling as Next-Token Prediction](https://arxiv.org/abs/2408.15240)（先批评再裁决的打分，开放练习）；[ProcessBench](https://arxiv.org/abs/2412.06559)（作为基准的步骤错误识别，可选数据）。
- 代码与文档：[PRM800K repository](https://github.com/openai/prm800k)（步骤标签与数据结构，MIT）；[search-and-learn](https://github.com/huggingface/search-and-learn)（PRM 引导搜索，预言机）；[TRL documentation](https://huggingface.co/docs/trl/index)（`PRMTrainer` 与 `RewardTrainer` 的生产指针；在钉住发行版中核实 API）。
- 课程、教程与博客：Hugging Face，[Scaling test-time compute with open models](https://huggingface.co/spaces/HuggingFaceH4/blogpost-scaling-test-time-compute)（PRM 引导搜索走读）；Lilian Weng，[Why We Think](https://lilianweng.github.io/posts/2025-05-01-thinking/)（PRM 与 ORM 词汇）；[Berkeley CS288, Spring 2026](https://cal-cs288.github.io/sp26)（测试时计算讲义）。
-->
