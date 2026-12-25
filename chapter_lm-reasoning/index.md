# 蒸馏与推理（Distillation and Reasoning）
:label:`chap_lm_reasoning`

读者有一个 1.7B 模型（model），在 :numref:`chap_lm_rl` 的强化学习（reinforcement learning）之后能解开算术家族，以及一个做不到的 0.6B 模型。本章把这项能力搬进较小的模型，然后说明如何在作答的那一刻用词元（token）而不是参数（parameter）去买准确率（accuracy）。

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“Chapter 9 Distillation and Reasoning”）。
蓝图：docs/llm/blueprints/ch09_reasoning.md。
计划是规格说明，不是书的正文；本章写完后，这条注释会被替换。

**标签：** `chap_lm_reasoning`（6 节，T1 到 T3；没有延伸阅读笔记本）。
**钩子：** 读者有一个 1.7B 模型，在第 8 章的强化学习之后能解开算术家族，以及一个做不到的 0.6B 模型。本章把这项能力搬进较小的模型，然后说明如何在作答的那一刻用词元而不是参数去买准确率。
**路线：** 学生能从教师的分布里学到什么、从教师的样本里学不到什么（9.1）？为何给学生自己的样本打分有帮助（9.2）？在轨迹上做监督微调（supervised fine-tuning）、从基座模型做强化学习、以及蒸馏（distillation），各自在推理（reasoning）模型里改变了什么（9.3）？逐步打分器看见了结局打分器看不见的什么（9.4）？为何更多样本不再有帮助（9.5）？推理预算如何在推理（inference）时设定或在训练中训进去（9.6）？
**范围之外：** 推理轨迹内部的工具调用与交错思考属于 `chap_lm_agents`（10.3）。思维链可监控性是 1.6（`sec_lm_interpretability`）里的那一段。偏好的奖励模型（reward model）与 GRPO 训练器是第 8 章（`sec_lm_reward_models`、8.4）；奖励黑客（reward hacking）从 `subsec_rl_sequences_hacking` 重述，不再推导。正文不教任何单一命名的高效推理方法（领域几个月就换一轮）；9.6 一般性地教长度惩罚，并只在其来源里引用一个当前范例。技术报告只在第 14 章深入阅读。
**作者笔记：**
- *运行模型。* 学生是 Qwen3-0.6B-Base 与 Qwen3-1.7B-Base；教师是 Qwen3-1.7B（T1）与 Qwen3-8B（T2 与 T3），全部 Apache-2.0，全部使用 Qwen3 分词器（tokenizer）（词表 151,936）。唯一的跨分词器例子是 Qwen3.5-2B（词表 248,320），只用来说明为何 logit 蒸馏需要共享词表（9.1 练习）。9.3 的轨迹教师是思考模式下的 Qwen3.5-4B（1.5 的评判模型与 10.3 的智能体（agent）；蓝图的 Qwen3-8B 不用）：轨迹是文本并被重新分词，因此词表不匹配在那里无害，只对 logit 匹配有害。9.6 的努力档位模型是 API 背后的 DeepSeek-V4.1-Flash-1017（1.7 的客户端；记录一次，在 T0 回放）。T1 的只读参考：思考模式下的 Qwen3-1.7B、DeepSeek-R1-Distill-Qwen-1.5B（MIT）。
- *共享工件与计算单位。* 9.1 定义本章的计算单位，由 `d2l.ComputeLedger` 从词元计数的浮点运算次数（FLOPs）（前向里每个处理过的词元 2 N_ne，无论生成还是打分，训练过的每个词元 6 N_ne，N_ne 是处理该词元的模型的非嵌入（embedding）参数量，来自 `sec_scaling-laws`）。注意力（attention）浮点运算次数被排除，每次使用都陈述这一排除。每张带词元或 FLOP 轴的图也报告同一运行的墙钟时间，因为解码（decode）内存受限而预填充（prefill）计算受限（`sec_kv-cache`），正文说明两种排序何时不一致。当比较中每个模型规模相同时，单位退化为生成词元，计入全部生成词元，包括丢弃的样本与思考词元。教师轨迹与池生成的代价报告为“摊销”，并计入“全包”列。
- *问题生成器。* 9.1 导出 `d2l.make_problems(family, n, seed, split, difficulty=None)`，划分 `train`、`test_seen_templates`、`test_unseen_templates`、`test_harder`；`chain` 家族有 24 个模板与 2 到 6 步推理（模板 0 到 15 训练；16 到 23 未见；`test_harder` 是模板 0 到 15 配 7 或 8 步）。条目携带 `question`、`prompt` 与 `answer`，因此可以直接作为 `tasks` 传给 `d2l.grpo_train`。本章每个训练实验都使用这些生成家族（GSM-Symbolic 的想法；笔记本自建生成器，不重新分发 `apple/GSM-Symbolic`，其卡片为 CC-BY-NC-ND-4.0）。公开集（GSM8K 测试、MATH-500、AIME 2024 与 2025）只作为“公开、可能见过”的现实核对出现，带配对、模型内比较；Qwen3 是在它们公开之后训练的。
- *格式与模板。* 每一对里的两个模型都用 7.2 的 `d2l_chatml_v1`（`d2l.render_chat`）渲染提示，因此教师与学生看到相同的词元 id；Qwen 自己的模板只在教师离线生成样本时使用，那些样本存放时去掉 Qwen3 非思考模板插入的空 `<think></think>` 块。`<think>...</think>` 是本章的回答文本约定（7.2 把思考块挡在 `d2l_chatml_v1` 之外）；答案格式是 `#### <integer>`，由一段短 SFT 预热（9.2 的 S0）教会，并由 `d2l.format_reward`（9.3）核对。`d2l.verify_math`（8.4）把 1.4 的 `d2l.extract_answer(kind='boxed')` 与 `d2l.canonical_answer` 组合起来。
- *此处引入的库导出*（全部 `#@save`，签名在各节条目里）：`d2l.nonembedding_params`、`d2l.ComputeLedger`、`d2l.make_problems`、`d2l.kd_loss`、`d2l.topk_compress`、`d2l.kd_topk_loss`、`d2l.uld_loss`（9.1）；`d2l.opd_loss`、`d2l.OnPolicyDistiller`、`d2l.privileged_prompt`（9.2）；`d2l.format_reward`、`d2l.grpo_train_with_reset`、`d2l.rejection_sample`、`d2l.behavior_stats`、`d2l.eval_families`、`d2l.compute_matched_grid`（9.3）；`d2l.split_steps`、`d2l.mc_step_labels`、`d2l.ProcessScorer`、`d2l.scorer_loss`、`d2l.aggregate_prm`、`d2l.ece`、`d2l.auroc`、`d2l.select_by_score`（9.4）；`d2l.load_tts_pool`、`d2l.answer_classes`、`d2l.majority_vote`、`d2l.accuracy_vs_cost`、`d2l.maj_accuracy_indep`、`d2l.maj_error_bound`、`d2l.coverage_beta`、`d2l.fit_beta_mle`（9.5）；`d2l.budget_force`、`d2l.vote_lead_stop`、`d2l.greedy_allocate`、`d2l.AllocationPolicy`、`d2l.fit_allocation`、`d2l.evaluate_policy`、`d2l.length_reward`、`d2l.overthinking_stats`、`d2l.pareto_front`、`d2l.match_budget`、`d2l.amortized_breakeven`（9.6；`pareto_front` 被 10.5 作为 `d2l.agent_pareto` 的底座消费）。从更早各章消费：`d2l.sft_train`、`d2l.render_chat`、`d2l.sft_collate`（7.2）、`d2l.LoRALinear`、`d2l.add_lora`（7.4）、`d2l.token_logprobs`、`d2l.RewardModel`（8.1）、`d2l.grpo_train`、`d2l.group_advantages`、`d2l.sample_responses`、`d2l.verify_math`、`d2l.canonical_answer`（8.4）、`d2l.sync_weights`（8.5）、`d2l.pass_at_k`、`d2l.extract_answer`、`d2l.score_choices`（1.4）、`d2l.EvalSuite`、`d2l.paired_bootstrap`（1.5）、`d2l.launch`（6.1）。第 11 章的量化感知蒸馏导入 `d2l.kd_loss(kind='fkl')`。
- *已提交工件*（`DATA_HUB` 键）：`lm-kd-qwen3-1p7b-samples-v1` 与 `lm-kd-qwen3-1p7b-topk32-v1`（9.1）；`lm-reasoning-logs-v1`（每步一条 JSONL 记录，带账本字段，由 9.2、9.3、9.6 共享）与 `lm-opd-student-sft0`（9.2）；`lm-reason-traces-v1`、`lm-reason-sft-q17b`、`lm-reason-rl-q17b`、`lm-reason-sftrl-q17b`（9.3）；`lm-prm-mc-labels-v1`、`lm-scorers-v1`（9.4）；`lm-tts-pools-v1`（Parquet，每道题每个样本一行，带 `model, mode, problem_id, sample_id, n_gen_tokens, think_tokens, answer, correct, orm_score, prm_scores, logprob_sum`；9.5，由一次数小时的 T2 作业生成）；`lm-tts-budget-v1`、`lm-alloc-policy-v1`、`lm-len-penalty-q17b`、`lm-effic-logs-v1`（9.6）。T2 或 T3 笔记本打印自己的账本；GPU 小时不超出档位预算引用。
- *作业。* 本章托管可选的蒸馏迷你作业（`sec_lm_a9_mini`，蓝图 ch09 “Assignment”）：9.2 的 T1 缩减，从读者的 A7 第 1 部分 SFT 检查点（checkpoint）（`sec_lm_a7_sft`）或教员检查点 `lm-sft-qwen3-0p6b` 继续，按估计量代码的正确性评分（`opd_loss` 夹具到 1e-10，两个玩具核对）以及书面报告，从不按增益阈值，因为 0.6B 模型上 40 步在线训练给出的准确率变化会被噪声淹没。估计 6 到 8 学生小时，全部 T1。
- *计算笔记。* T1 指两个调度槽、至多 15 GiB：9.1 的训练单元从不加载教师（它从缓存的 top-k 文件训练）；9.2 的 T1 教师打分只有在推演（rollout）批量至多 32、回答至多 256 词元时才放得下，配置强制这一点。T2 是一块 A100 40 GB，目标至多 38 GiB：9.2 的内存计划是冻结 bf16 1.7B 学生上的 LoRA（秩 16，3.44 GB），加推演引擎里的第二份学生副本，加 8B 教师（16.38 GB），常驻约 23.3 GB，教师打分的微批量至多 8 条序列并带分块 log-softmax；学生的全量微调（full fine-tuning）与教师并排放不下。9.3 的 T3 作业每次发布在一个 8× A100 节点上跑一次（三臂各两块 GPU，一块推演 GPU 与一块训练 GPU，其余两块 GPU 事先生成教师轨迹），至多约 2 小时；1.7B 学生的全量微调状态是 27.5 GB，因此梯度检查点（gradient checkpointing）、几千词元的微批量以及 4.1 的 `d2l.chunked_lm_loss` 是强制的。没有任何一节使用 T4。
- *噪声纪律（全章）。* 凡训练臂放得进档位处用三个随机种子；差异仅当问题上的配对自助法 95% 区间（未见划分上按模板聚类）排除零、且每臂的种子范围小于差距时才陈述；否则表写“未分辨”。T3 单种子运行仅当差异超过 T2 缩减处测得的最大种子散布的两倍时才可比较。9.5 的 `n_trials` 子集噪声不是问题级噪声，从不如此报告。
- *跨章一致性。* 第 8 章按本计划的编号引用：8.1 奖励模型，8.4 可验证奖励的强化学习（GRPO、验证器（verifier）、`lm-grpo-qwen3-0p6b` 与 `lm-grpo-qwen3-1p7b-base` 检查点；蓝图称之为 8.5），8.5 强化学习系统（`d2l.sync_weights`；蓝图的 8.6）。`tab_rl_notation`（所有者 `sec_mdp`）是记号表；蓝图里的 `tab_rl_notation_contract` 不存在。GKD 的混合系数写成 alpha（本部分里 beta 是 KL 系数）；蒸馏温度写成 kappa（T 是视界）。N 表示测试时样本，K 表示训练组大小，从不互换。
**教学来源：**
- Thinking Machines，[On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)：逐词元反向 KL 奖励以及与强化学习的代价比较；9.2 的设计来源，其目标由笔记本推导而不是引用。
- Lilian Weng，[Why We Think](https://lilianweng.github.io/posts/2025-05-01-thinking/)：并行与顺序测试时计算、过程与结局奖励模型的地图；9.4 到 9.6 的词汇与外部阅读，不是要照搬的结构。
- Sebastian Raschka，[Reasoning from Scratch](https://github.com/rasbt/reasoning-from-scratch)：从零的推理缩放、自洽与 GRPO；9.3 的代码参考以及 9.5 投票代码的测试预言机（钉住提交，核实调用签名）。
- Jay Alammar，[The Illustrated DeepSeek-R1](https://newsletter.languagemodels.co/p/the-illustrated-deepseek-r1)：R1 流水线的图景；`fig_lm_reason_pipeline` 的模型。
- Hugging Face，[Open R1](https://github.com/huggingface/open-r1)：`open-r1/OpenR1-Math-220k` 上可复现的 SFT 与 GRPO 配方；9.3 的参考。
- Qwen 团队，[Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)：用来构建小型 Qwen3 模型的由强到弱蒸馏阶段（先异策略再同策略）、思考与非思考融合，以及思考预算机制；记录本章所教蒸馏的唯一已发布家族（引用其段落，节号未核实）。
- Hugging Face，[Scaling test-time compute with open models](https://huggingface.co/spaces/HuggingFaceH4/blogpost-scaling-test-time-compute) 及其代码 [search-and-learn](https://github.com/huggingface/search-and-learn)（Apache-2.0）：Snell 等的一份可运行开放复现，带 PRM 引导搜索；9.4 到 9.6 的教程与代码库。
- [TRL GKD trainer](https://huggingface.co/docs/trl/gkd_trainer) 与 [verl OPD documentation](https://github.com/verl-project/verl/blob/main/docs/algo/opd.md)：9.1 与 9.2 的生产对应物，各用一句作为测试预言机（函数名在钉住版本中核实）。
- Nathan Lambert，[RLHF Book](https://rlhfbook.com/)：把蒸馏与推理强化学习放在第 8 章目标旁边的后训练（post-training）记述。
- 课程：[Stanford CS224N, Winter 2026](https://web.stanford.edu/class/cs224n/)（两讲推理；一学期处理的形状）、[Stanford CS336, Spring 2026](https://cs336.stanford.edu/)（作业 A5，数学上的 SFT 与强化学习，本章基于验证器的实验的模型）、[CMU 11-711, Spring 2026](https://cmu-l3.github.io/anlp-spring2026)（微调与蒸馏、测试时缩放讲义）、[Berkeley CS288, Spring 2026](https://cal-cs288.github.io/sp26)（测试时计算与推理模型讲义）。
**延伸阅读：** 无。
-->

```toc
:maxdepth: 2

distillation
onpolicy-distillation
reasoning-training
verifiers
parallel-tts
sequential-tts
```
