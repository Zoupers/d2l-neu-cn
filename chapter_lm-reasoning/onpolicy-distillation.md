# 同策略蒸馏（On-Policy Distillation）
:label:`sec_lm_onpolicy_distillation`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“9.2 On-Policy Distillation · T2”）。
蓝图：docs/llm/blueprints/ch09_reasoning.md section 9.2。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 用教师给学生自己的样本打分，把蒸馏（distillation）变成带稠密奖励（reward）、没有评论家（critic）的强化学习（reinforcement learning），并在学生实际访问的状态（state）上训练学生。
**开篇：** 9.1 的学生在一份解答的第 40 个词元（token）走错，再也回不来，而教师的样本从不展示回头的路，因为教师从未犯过那个错。具体例子是 `fig_lm_opd_position_kl`：学生自己样本对教师的逐位置反向 KL，先平坦，然后在第一个坏词元处跳起。教师恰好就是 DAgger 所要的专家。悬而未决的问题：这比带验证器（verifier）的强化学习便宜多少，它复制了验证器不会复制的什么？
**要教的内容：**
- 同策略目标：从学生采样，用教师的对数概率减去学生的，给每个词元打分，得到没有评论家的稠密逐词元奖励 r_t；目标是 `eq_kl_objective`，beta 等于 1，参考等于学生，其最优就是教师。
- 两个估计量：待走回报（reward-to-go）形式（对序列反向 KL 梯度（gradient）无偏）与折扣为零的逐词元形式（仅当访问状态分布固定时无偏）；二者之差是状态分布项，在玩具上测量（余弦约 0.98，相对差约 0.3）。
- `tab_lm_opd_prefix`：谁生成前缀、谁给词元打标签，针对 SFT、序列级 KD、教师前缀上的前向 KL、带混合 lambda 的 GKD、同策略蒸馏、GRPO，以及带特权上下文（context）的自蒸馏（OPSD），各自是一行近亲。
- 对照强化学习的代价账本：每提示一个样本对照 K 等于 8，教师打分作为预填充（prefill）（计算受限）对照学生解码（decode）（内存受限），以及两种排序为何可能不一致。
**推导：** 带软专家的 DAgger。R(x, y) 等于 log P 减 log pi_ref（`eq_dpo_reward` 在 beta 为 1）：D_KL(Q||P) 等于 D_KL(Q||pi_ref) 减 E_Q R，因此最小化序列反向 KL 就是 KL 正则化目标；最优是 pi_ref e^R，也就是 P；R 逐词元分解；梯度是得分（score）乘待走回报的期望的负值。复合界：同策略蒸馏在学生的状态分布下最小化（`subsec_il_error_bounds` 的条件 (ii)），离线蒸馏最小化 D_KL(P||Q)（条件 (i)）；对 [0, 1] 中的终止奖励，遗憾（regret）由全变差界住，由 Pinsker 至多 sqrt(D_KL(P||Q)/2)，并由混合论证由逐步变差之和界住。最小情形：词表 3、长度 3 的表格学生与教师（13 个前缀、27 条序列，随机种子 0）：对随机参考恒等式成立到 1e-10，梯度下降在全变差 1e-6 之内到达教师，有限差分与枚举的待走回报梯度相符到 1e-8。
**笔记本：**
1. 问题：在匹配的生成词元下，离线蒸馏、同策略蒸馏与 GRPO 在未见模板与更难问题上如何比较，排名是否经得住全包浮点运算次数（FLOPs）计数？
2. 模型与数据：T2 学生 Qwen3-1.7B-Base，全部线性层上秩 16 的 LoRA（17,432,576 个适配器（adapter）参数），教师非思考模式的 Qwen3-8B；每一臂从 S0 出发，即学生在 500 个教师样本上的一轮（epoch）SFT，教会 `#### <integer>` 格式（提交为 `lm-opd-student-sft0`）。`chain` 训练划分流式读取；在 `test_unseen_templates`、`test_harder` 与 GSM8K 测试（公开）上各 500 道题评估。推演（rollout）温度 1.0，回答至多 512 词元；评估贪心；在校准到 GRPO 臂在一块 A100 上约一小时的生成词元预算上做八次等间隔评估（数值待测）；每臂三个随机种子；AdamW 1e-4。
3. 臂：离线（教师 top-32 前向 KL，用 9.1 的 `kd_topk_loss`）；同策略蒸馏（每提示一个样本，每步 64 个提示，`OnPolicyDistiller(mode='sampled')`）；GRPO（K 等于 8，每步 16 个提示，`d2l.grpo_train`）；OPSD（每提示一个样本，`teacher_context='privileged'`）。
4. 核对：上面的 `opd-kl-identity` 与 `opd-gradient-check` 单元；`d2l.token_logprobs` 对照 `F.cross_entropy(reduction='none')` 到 1e-6；32 个采样回答的训练器对数概率对照采样器的，落在教员容差之内；`d2l.opd_loss(mode='full')` 对照 TRL 的 `GKDTrainer`，在 beta 为 1、相同 logit 下于 fp32 到 1e-5。
5. 能经受噪声的主张：同策略蒸馏在更少生成词元下达到离线臂的准确率（accuracy），仅当至少两个种子的配对区间排除零且种子范围不重叠时才这么说；否则“未分辨”。每次评估：三个划分上的准确率、平均长度、对教师的逐词元反向 KL、不可解析比例、生成词元、教师词元、FLOPs 与墙钟。
6. 复用部件：`d2l.grpo_train`、`d2l.verify_math`、`d2l.sample_responses`、`d2l.sync_weights`、`d2l.token_logprobs`、`d2l.kd_topk_loss`、`d2l.ComputeLedger`、`d2l.make_problems`、`d2l.sft_train`、`d2l.add_lora`、`d2l.paired_bootstrap`。
7. T1 缩减（`scale='t1'`）：学生 Qwen3-0.6B-Base 带 LoRA，教师 Qwen3-1.7B，GRPO 12 步，同策略蒸馏 40 步，每划分 100 道题，然后每张图从已提交的 T2 日志重建。托管迷你作业。
**图：** `fig_lm_opd_toy`（表格玩具：离线对照在线的反向与前向 KL，20 个种子）；`fig_lm_opd_position_kl`（学生样本的逐位置反向 KL，首个坏词元阈值在 log 1e-3）（图）；`fig_lm_opd_tokens`（准确率对照生成词元，四臂）（图），`fig_lm_opd_flops` 与 `fig_lm_opd_kl` 作为伴随面板。表 `tab_lm_opd_prefix`、`tab_lm_opd_cost`（达到最佳臂最终准确率 80% 所需的词元）、`tab_lm_opd_estimators`。
**重述 / 前向：** `subsec_il_dagger` 与 `subsec_il_error_bounds`（DAgger 以及 epsilon T 对照 epsilon T 平方的命题，用一段框住，不再证明）；9.1 的散度表与账本；来自 `sec_regularized` 的 `eq_kl_objective`、`eq_kl_optimum`、`eq_dpo_reward` 与 `subsec_kl_direction`；`sec_baselines`（零均值引理与待走回报）；可选裁剪比率用的 `eq_ppo_clip`。前向：无。
**练习：** 7。推导：软专家的 DAgger 界，以及二次项何时回来（一次偏离丢掉全部剩余奖励）；一般 beta 的最优，Q* 正比于 pi_ref^(1 减 1/beta) P^(1/beta)。测量：教师规模对照学生增益（教师 Qwen3-4B 对照 Qwen3-8B）；奖励上截断偏差的方向（回答在 256 词元处切断）。核对：玩具上的两个估计量。开放：同策略蒸馏作为强化学习之后的最后阶段，以及若 OPSD 臂为零结果则作为警示基线（baseline）。
**作者笔记：**
- “去掉复合误差”这一主张对软教师过强，不得写下；二次项属于一次偏离就不可挽回地丢掉剩余奖励的那个模型（蓝图 ch09 §9.2，D2 步骤 6）。说明每种方法满足哪个条件，并展示该界。
- 玩具比较把样本多样性与训练方向混在一起；报告 KL 的两个方向，只主张配对计数（作者运行中在线反向 KL 在 20 个种子里有 16 个更低；重新测量）。
- 过时推演部分是异策略（off-policy）的，需要比率 rho_t 或刷新；采样词元反向 KL 无偏但高方差（完整分布模式以教师 logit 为代价去掉采样噪声）；截断回答没有序列结束奖励，必须计数；同策略蒸馏复制教师的错误，因此报告验证器准确率，从不只报 KL；相等步数不是相等工作（每步 64 对照 128 个样本）。
- 特权上下文（OPSD）：学生提示绝不能包含提示信息（`d2l.privileged_prompt` 断言这一点）；评估只给问题；教师可能复制答案并奖励捷径，正文点名这一点。OPSD 臂可能为零结果；那时它成为警示例子与开放练习的基线。
- T2 内存：权重（weight）常驻 23.3 GB；若峰值超过 38 GiB，缩小打分微批量与引擎的 `gpu_memory_utilization`，然后把教师换成 Qwen3-4B（bf16 下 8.04 GB，3.6B 非嵌入（embedding）），然后移到 T2 对，教师与引擎在一块 GPU、训练器在另一块（`d2l.sync_weights` 走 NVLink）。vLLM 对数概率与训练器的不同；在 `no_grad` 下重算并计入账本。若 `grpo_train` 无法从 LoRA 包装的 S0 启动，用从 `d2l.group_advantages` 写出的 40 行 GRPO 循环替换它。
- 模板核对：一个单元打印教师对前 8 个回答词元的对数概率，带与不带 Qwen 的空思考块；首词元奖励依赖于它。
- 库新增：`d2l.opd_loss(logp, old_logp, teacher_logp, mask, mode='sampled', clip=None) -> (loss, stats)`（stats：平均逐词元反向 KL、词元计数、被裁剪比例）；`d2l.OnPolicyDistiller(student, tokenizer, teacher, engine, config)`，带 `.step(problems)` 与 `.train(problems, gen_token_budget)`，`config.mode` 属于 {'sampled', 'full', 'jsd'}，`config.lam`（同策略比例，默认 1.0），`config.teacher_context` 属于 {'none', 'privileged'}；`d2l.privileged_prompt(problem, level='solution')`。前沿规模的多教师同策略蒸馏用一句指向 DeepSeek-V4.1-Flash 报告（其节号未核实；撰写时确认）；报告只在第 14 章分析。
- T1 缩减：从 0.6B 的 S0 出发（蓝图），或从读者的 A7 SFT 检查点（checkpoint）出发，并在一个单元里施加 S0 的 500 样本预热（迷你作业的路线，也是默认）。二者都可接受；陈述可解析答案率。
**来源：**
- 论文：[GKD](https://arxiv.org/abs/2306.13649)（学生生成的前缀、混合、散度选择）；[MiniLLM](https://arxiv.org/abs/2306.08543)（作为策略优化的反向 KL）；[Self-Distilled Reasoner](https://arxiv.org/abs/2601.18734)（特权上下文自蒸馏，OPSD 臂）；[On-Policy Context Distillation for Language Models](https://arxiv.org/abs/2602.12275)（经由学生推演把上下文吸收进参数；通向 9.6 简洁臂的桥）；[DeepSeek-V4.1-Flash report](https://arxiv.org/html/2609.19969v1)（前沿规模的多教师同策略蒸馏，一句）；[Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783)（Dr. GRPO 除数，为 GRPO 臂从 8.4 重述）。
- 代码与文档：[verl OPD documentation](https://github.com/verl-project/verl/blob/main/docs/algo/opd.md)（生产训练器里的教师打分与在线轨迹）；[OPSD repository](https://github.com/siyan-zhao/OPSD)（要检视的采样、掩码（mask）与教师更新选择）；[TRL GKD trainer](https://huggingface.co/docs/trl/gkd_trainer)（beta 为 1 时 `mode='full'` 的预言机）。
- 课程、教程与博客：Thinking Machines，[On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)（逐词元奖励以及假设取其方向的计算比较）；Lilian Weng，[Why We Think](https://lilianweng.github.io/posts/2025-05-01-thinking/)；[RLHF Book](https://rlhfbook.com/)。
-->
