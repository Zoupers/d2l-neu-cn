# 训练推理模型（Training Reasoning Models）
:label:`sec_lm_reasoning_training`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“9.3 Training Reasoning Models · T3 (T2 reduced)”）。
蓝图：docs/llm/blueprints/ch09_reasoning.md section 9.3。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 推理（reasoning）模型（model）由轨迹上的冷启动监督微调（supervised fine-tuning）、可验证奖励（reward）的强化学习（reinforcement learning）以及蒸馏（distillation）做成，每一阶段改变的东西不同且可测量。
**开篇：** 在可核对算术上做完强化学习（8.4）之后，读者的基座模型写出更长的轨迹，准确率（accuracy）上升；在更强模型的轨迹上做完 SFT 之后，`<think>` 格式立刻出现。具体例子是两个检查点（checkpoint）对同一道题的两个回答，旁边是它们的长度与 `d2l.behavior_stats` 的标记计数。悬而未决的问题：在相同计算下，二者中哪一个泛化（generalization）到训练从未展示过的模板？
**要教的内容：**
- 流水线及其阶段（`tab_lm_reason_pipelines`）：几千条已验证轨迹上的冷启动 SFT、带格式奖励的可验证奖励强化学习、拒绝采样 SFT、蒸馏进更小模型；每一阶段的数据与信号是什么，按来源所述。
- 从基座模型做强化学习以及出现的行为（长度、格式、反思标记、pass@1），对照大 k 下 pass@k 所检验的东西；信号论证：一组 K 个二元奖励仅在混合时才携带非零优势（advantage），概率为 1 减 p^K 减 (1 减 p)^K（K 等于 8 时：p 为 0.02 时 0.149，0.05 时 0.337，0.2 时 0.832，0.5 时 0.992），因此接近零的基座模型给出全零组。
- 作为无基线（baseline）REINFORCE 的拒绝采样 SFT（在正确样本上微调的期望梯度（gradient）等于策略（policy）梯度）；GRPO 的差别在于组均值减法（负证据）、除以标准差，以及 (K 减 1)/K 的收缩。
- 延长的强化学习及其平台；参考重置；每一阶段改变什么（`tab_lm_reason_changes`：基座、SFT、强化学习、先 SFT 再强化学习、RFT）。
**推导：** 在新结果的意义上没有；上面的信号概率与 RFT 恒等式连同其核对单元一并陈述：p 属于 {0.02, 0.05, 0.2, 0.5}、K 属于 {4, 8, 16} 的 200,000 个模拟组落在 3 个标准误之内，以及 `sec_rl_sequences` 的四提示验证器（verifier）玩具，那里精确 RFT 梯度等于精确策略梯度到 1e-12，K 等于 2 时 GRPO 中心化更新等于它的 (K 减 1)/K 倍。
**笔记本：**
1. 问题：在匹配计算下，教师轨迹上的 SFT 或从基座做的强化学习，哪一个更好地泛化到未见模板，哪一阶段买到 pass@1 对照 pass@64？
2. 模型与数据：T3 学生 Qwen3-1.7B-Base，T2 缩减用 Qwen3-0.6B-Base（三个随机种子）；轨迹教师思考模式下的 Qwen3.5-4B（温度 0.6，top-p 0.95，top-k 20，从不贪心），仅文本，约 4,000 条已验证轨迹（每题至多四条），经由 `d2l_chatml_v1` 重新渲染；`chain` 训练划分流式读取，提示从不重复；每 C/8 浮点运算次数（FLOPs）在每划分 500 道题上评估；回答至多 1,024 个学生词元（token）（教师 2,048）；AdamW，bf16 权重（weight）配 fp32 优化器（optimizer）状态。
3. 臂：轨迹上的 SFT（两轮（epoch），学习率（learning rate）1e-5；教师词元计入全包账本）；从基座做强化学习（验证器加 0.1 乘 `d2l.format_reward`，GRPO 配 K 为 8，8.4 的配置，无对话模板的纯文本提示）；先 SFT 再强化学习（500 条轨迹，一轮，然后强化学习，预算按 FLOPs 以 10/90 切开）。仅在 T2 缩减处：拒绝采样 SFT（两轮）与参考重置变体（每 C/4）。强化学习臂在自己的 GPU 对上延长三倍（延长的强化学习，无重置），并在更难切片上以 pass@64 重新评估。
4. 核对：`d2l.rejection_sample` 只保留已验证样本；`d2l.format_reward` 在 12 条手写字符串上；`d2l.eval_families` 配 p 为 0.3 的桩引擎，在 2,000 道题上返回 pass@8 等于 1 减 0.7^8；生成器断言训练与每个测试划分之间 (模板, 数字) 不相交并打印结果。
5. 能经受噪声的主张：已见–未见差距在臂之间不同，200 道题、n 为 64 上 k 属于 {1, 8, 64} 的 pass@k 区间；T3 每臂一个种子，因此仅当差异超过 T2 缩减最大种子散布的两倍、且配对区间（按模板聚类）排除零时才陈述比较，否则“一个种子下未分辨”。按划分报告：1 处的准确率（贪心与采样）、pass@8 与 pass@64、平均词元、截断率、缺答案率、标记率、熵。
6. 复用部件：`d2l.grpo_train`（重置臂经由 `d2l.grpo_train_with_reset`）、`d2l.verify_math`、`d2l.sample_responses`、`d2l.sync_weights`、`d2l.sft_train`、`d2l.launch`（T3 作业脚本）、`d2l.pass_at_k`、`d2l.extract_answer`、`d2l.chunked_lm_loss`、`d2l.ComputeLedger`。
7. T1 配置：每张表与图从已提交日志与评估 JSON 重建；100 道题上的现场开篇单元，Qwen3-1.7B（思考与非思考）与 DeepSeek-R1-Distill-Qwen-1.5B 一次加载一个；可选的 LoRA SFT 冒烟运行，200 条轨迹、30 步。
**图：** `fig_lm_reason_pipeline`（四条流水线作为带其数据与信号的阶段）；`fig_lm_reason_passk`（按臂的已见对照未见准确率与 pass@k）（图）；`fig_lm_reason_flops`（准确率对照仅学生与全包 FLOPs，SFT 臂画两次）（图）。表 `tab_lm_reason_pipelines`、`tab_lm_reason_signal`、`tab_lm_reason_changes`、`tab_lm_reason_released`（标为公开）。
**重述 / 前向：** 8.4 的 GRPO、验证器与检查点用一段；`subsec_rl_sequences_group`、`subsec_leave_one_out`、`subsec_pg_loss_divisor` 与 `subsec_ppo_asymmetric` 用于组基线、除数与非对称裁剪（各一句）；`subsec_il_sft`（SFT 作为行为克隆（behaviour cloning））；9.1 的蒸馏与账本；`sec_mdl-statistics` 用于聚类自助法。前向：无。
**练习：** 7。推导：三阶段流水线为达到目标未见准确率而最小化全包 FLOPs 的计算切开，在已提交网格上；p 为 0.1 时 K 为 8（0.570）与 K 为 32（0.966）的信号概率。测量：轨迹长度对照强化学习步数；格式奖励的饱和步对照第一次准确率增益。核对：玩具上的 RFT 恒等式。开放：带最短优先过滤的拒绝采样 SFT，作为 T1 的第四臂。
**作者笔记：**
- “强化学习教会推理”不是可测量的主张；测得的效应是长度、格式、标记率与 pass@1，能力是大 k 下 pass@k 所检验的（Yue 等）。标记计数上升不是新内部算法的证据；检视回答。
- 计算核算：相等步数或仅学生 FLOPs 会藏起教师；SFT 臂画两次（仅学生，全包虚线）。网格 C 从 8.4 的测得账本以 FLOPs 设定（待测）。
- 格式奖励容易被黑客利用；核对它在准确率移动之前饱和。截断看起来像失败；报告截断率。在 `test_harder` 上 p 接近零的基座模型不给信号；在责怪优化器之前，从基座模型的测得通过率（已提交试点）选择难度范围。
- 模板：SFT 臂、先 SFT 再强化学习、RFT 与评估提示使用 `d2l_chatml_v1`；从基座做强化学习的臂使用纯文本提示（“Show your reasoning in `<think>` tags, then write `#### answer`”），无对话模板；教师使用开启思考的 Qwen 模板，其轨迹被重新渲染。教师是 Qwen3.5-4B（仅文本加载，思考模式）；若它在 T2 缩减处给出的已验证轨迹太少，Qwen3-4B 是回退。长于 1,024 个学生词元的教师轨迹被封顶，丢掉的比例记入全包账本。
- T3 预算：三臂各两块 GPU，一块推演（rollout）GPU 与一块训练 GPU；全量微调（full fine-tuning）状态 27.5 GB 给每块训练 GPU 留下约 10 GB，因此需要梯度检查点（gradient checkpointing）与分块损失（loss）；若峰值超过 38 GiB，把最大回答从 1,024 缩短到 768，然后把该臂移到 T2 缩减，但绝不要给一臂 LoRA、其他臂全量微调（混杂）。若预算紧，RFT 臂与重置变体从 T3 砍掉。T3 作业每次发布经由 `d2l.launch` 跑一次。
- 许可证：Qwen3 与 OpenR1 为 Apache-2.0；DeepSeek-R1-Distill-Qwen-1.5B 为 MIT；已发布推理模型的衍生权重不重新分发。参考重置经由 `d2l.grpo_train_with_reset(policy, tasks, cfg, reset_every, reward_fn=None)`；8.4 的训练器不变。
- 库新增：`d2l.format_reward(completion) -> float`、`d2l.grpo_train_with_reset`、`d2l.rejection_sample(engine, problems, n, keep, reward_fn, max_new_tokens, ledger=None)`（账本计入全部生成词元）、`d2l.behavior_stats(text) -> dict`（标记计数，不是关于认知的主张）、`d2l.eval_families(model_or_engine, problems_by_split, n_samples=1, k_list=(1, 8, 64), ledger=None) -> DataFrame`、`d2l.compute_matched_grid(logs, flops_grid)`（对数线性插值，从不外推）。工件：`lm-reason-traces-v1`、`lm-reason-sft-q17b`、`lm-reason-rl-q17b`、`lm-reason-sftrl-q17b`，日志在 `lm-reasoning-logs-v1`。细节：蓝图 ch09 §9.3。
**来源：**
- 论文：[DeepSeek-R1](https://arxiv.org/abs/2501.12948)（分阶段流水线；在小模型上蒸馏更强模型胜过大规模强化学习）；[ProRL](https://arxiv.org/abs/2505.24864)（带熵控制与重置的延长强化学习）；[GSM-Symbolic](https://arxiv.org/abs/2410.05229)（带留出实例化的模板家族，`make_problems` 背后的想法）；[A Careful Examination of Large Language Model Performance on Grade School Arithmetic](https://arxiv.org/abs/2405.00332)（GSM1k，污染政策的新鲜划分论证）；[Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783)（起始模型与优化效应）；[Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?](https://arxiv.org/abs/2504.13837)（pass@k 作为能力检验）；[Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)（带思考融合的已发布流水线）。
- 代码与文档：[Open R1](https://github.com/huggingface/open-r1)（SFT 与 GRPO 配方）；[OpenR1-Math-220k](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k)（带来源的候选轨迹，可选）；[Reasoning from Scratch](https://github.com/rasbt/reasoning-from-scratch)（代码参考）。
- 课程、教程与博客：Jay Alammar，[The Illustrated DeepSeek-R1](https://newsletter.languagemodels.co/p/the-illustrated-deepseek-r1)（流水线图景）；Lilian Weng，[Why We Think](https://lilianweng.github.io/posts/2025-05-01-thinking/)；[Stanford CS336, Spring 2026](https://cs336.stanford.edu/)（作业 A5，数学上的 SFT 与强化学习）。
-->
