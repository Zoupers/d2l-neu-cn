# 用强化学习训练智能体（Training Agents with Reinforcement Learning）
:label:`sec_lm_agentic_rl`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“10.4 Training Agents with Reinforcement Learning · T3 (T1 reduced)”）。
蓝图：docs/llm/blueprints/ch10_agents.md section 10.4。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 在多轮回合（episode）中，只有智能体（agent）的词元（token）是动作，环境（environment）的词元是转移，损失（loss）掩码（mask）才使策略（policy）梯度（gradient）正确。
**开篇：** 10.3 智能体的回合把它自己的词元与它从未产生的工具输出交错；把整份记录喂给 8.4 的训练器，它就会学会预测、然后发明那些观测（observation）。具体例子是开篇单元：10.1 的循环带 `search_book`，在 100 道开发问题上，Qwen3-1.7B 零样本，带精确匹配、平均搜索次数与没有最终答案的比例，旁边是单轮 RAG 基线（baseline）。悬而未决的问题：由早期搜索造成的晚期失败，奖励（reward）如何给出？
**要教的内容：**
- 作为带工具输出为转移的 MDP 的回合：轨迹（trajectory）概率分解为策略项与环境项，环境项不依赖于 theta，因此梯度只在智能体词元上对得分（score）求和；未掩码损失加上一项，只要奖励与观测相关该项就非零，依赖于观测的基线是有偏的。
- 轨迹级对照轮级奖励（带依赖于历史的基线的待走回报（reward-to-go）；更早的奖励从更后的轮次中掉出）；裁剪与组优势（advantage）只施加在掩码位置；三种聚合（词元均值、序列均值、常数除数）以及各自奖励什么。
- 作为代码的环境：书语料上的搜索环境，带只追加提示（词元进、词元出，关闭特殊词元（special token）解析，使检索到的段落不能伪造轮次边界），吞吐量为瓶颈（环境空闲比例、搜索延迟对照沙箱（sandbox）中的 `pytest`），以及用一段讲带过时上限的异步推演（rollout）（8.5 拥有系统）。
- 作为交付形式的搜索与软件智能体（Search-R1、SWE-RL）、大规模任务与环境合成（此处的问题合成配方；Kimi K2 的智能体数据合成作为指针），以及智能体设定中的奖励黑客（reward hacking）（编辑测试、为宽松验证器（verifier）列出若干答案）。
**推导：** 带其掩码的多轮策略梯度（`eq_lm_arl_mt_gradient`）：期望奖励的梯度是 (R 减 b) 乘以智能体词元上得分函数之和的期望，没有观测项；掩码裁剪损失除以掩码词元计数。最小情形：两轮玩具，三个查询上的 softmax，{0, 1} 中带固定环境概率的随机观测，以观测为条件的 softmax 答案，以及当答案匹配 f(query, observation) 时奖励为 1，外加一块给模型（model）自己的观测分布的参数；枚举全部（查询，观测，答案）三元组，掩码估计量的期望等于精确梯度到 1e-12，未掩码估计量相差一个打印出的非零范数。在 fp32 的两层随机 Qwen3 配置上，拼接三轮轨迹上的掩码损失梯度等于来自分开前向的逐轮梯度之和，相对在 1e-5 之内，把环境位置加入掩码使其改变超过 1e-3。
**笔记本：**
1. 问题：带结局奖励与掩码环境词元的 GRPO，是否胜过带同一工具的提示以及带同一检索器的单轮 RAG，它是否学会在两跳问题上搜索不止一次？
2. 模型与数据：T3 的 Qwen3-1.7B（T1 的 Qwen3-0.6B），非思考；环境 `d2l.SearchEnv(retriever, item, max_turns=4, k=3, obs_tokens=200)` 架在 2.4 的检索器上；`lm-book-search-qa`（过滤后至少 3,000 训练、300 开发、300 测试；60% 一跳块与 40% 由 `numref` 或共享标题链接的两跳对；问题与短答案由 Qwen3-8B 从金标准块逐字写出；逐字答案、闭卷可解、前 10 可检索与近重复的过滤器；100 项人工审计及其错误率；按来源节划分）；2.5 的 `d2l.book_qa(split='test')` 作为测试集。
3. T3 训练：每步 64 个提示，K 为 8（512 条轨迹），每轮至多 256 个新词元，温度 1.0，AdamW 1e-6 恒定带 10 步预热，梯度裁剪 1.0，epsilon 0.2，beta 0（0.001 作为练习），词元均值聚合，每批推演一次更新，2 小时上限内能放下的步数（约 100），每 10 步开发评估（贪心，300 道问题），FSDP2 训练器旁边一份 vLLM 副本；若超过一半的组退化则动态采样（8.4）。四种条件的最终测试：闭卷、提示智能体、单轮 RAG、强化学习智能体。
4. 核对：上面的表格与 Transformer 单元；掩码之和等于采样词元计数，观测位置为 0；`d2l.masked_pg_loss` 在全 1 掩码下退化为普通 GRPO 词元损失，在大裁剪下退化为减 A 乘对数概率之和；`d2l.group_advantages` 在组内零均值，对退化组为零；含字面 `<|im_end|>` 的段落不产生特殊词元 id；温度 0 下的确定性；重新分词核对（解码再编码 id 与采样 id 不同的推演比例；训练器对照引擎的每词元对数概率差距）。
5. 能经受噪声的主张：强化学习智能体在测试问题上的配对区间之外胜过提示（按来源节聚类），并且相对而言超过三个种子的 T1 散布；否则单次 T3 运行报告为一次运行。记录：奖励、开发精确匹配、平均搜索次数、没有最终答案的比例、长度、裁剪比例、对初始策略的 KL、观测词元的平均对数概率（推导所预测的漂移监视器）。
6. 复用部件：`d2l.turn_samples`、`d2l.parse_tool_calls`、`d2l.ToolRegistry`、`d2l.search_book`（10.1）、`d2l.Sandbox`（10.3）、`d2l.group_advantages`、`d2l.sample_responses`（8.4）、`d2l.sync_weights`（8.5）、`d2l.fsdp_wrap`（6.2）、`d2l.BookRetriever`、`d2l.book_qa`、`d2l.gold_chunk_ids`（2.4、2.5）、`d2l.pass_at_k`、`d2l.paired_bootstrap`。
7. T1 缩减（`--tier t1`）：Qwen3-0.6B，16 个提示乘 K 8，`max_turns` 3，120 个观测词元，40 步，低内存比例下同驻的 vLLM 或批量 HF 生成；三个种子给出包络；两个带已提交日志的离线探针：掩码消融（掩码对照全 1，三个种子；奖励、开发精确匹配、观测对数概率）与验证器黑客（`em_reward` 对照 `sloppy_reward`，两个种子；严格精确匹配、回答长度、列出三个或更多候选答案的比例）。
**图：** `fig_lm_multiturn_mask`（一个回合的词元时间线：智能体与环境跨度带掩码条）；`fig_lm_arl_comparison`（四种条件的测试精确匹配带区间；平均搜索次数与提示词元）（图）；`fig_lm_arl_mask`（奖励与观测对数概率对照步数，掩码对照未掩码）（图）。表 `tab_lm_arl_notation`、`tab_lm_arl_rewards`、`tab_lm_arl_qa_filters`、`tab_lm_arl_conditions`。
**重述 / 前向：** `sec_rl_sequences`（`eq_seq_factorization`；轨迹中工具输出的练习，在此完整处理）；`subsec_rl_sequences_hacking`（宽松验证器招来列举）；`tab_rl_notation`（所有者 `sec_mdp`），由轮次符号扩展；来自 `sec_policygradient` 的 `eq_traj_prob` 与得分函数恒等式；`sec_baselines`（零均值引理、组基线）；`eq_ppo_clip`；`subsec_il_dagger`（同策略数据修复状态（state）移位）。前向：无。
**练习：** 7。推导：作为轨迹奖励加塑形的轮级奖励，以及哪些更早奖励掉出；有偏的依赖于观测的基线；一份 120 提示、30 智能体、150 观测、20 智能体、150 观测、40 智能体词元的记录中携带损失的词元比例（390 中的 90，23%）。测量：环境吞吐量（搜索对照沙箱中的测试运行）；T1 上三个种子的三种聚合；0.1 的检索命中奖励。核对：确定性计算器仍然需要掩码。开放：在 `repair30` 上用隐藏测试奖励训练的软件智能体，或用学到的验证器代替精确匹配。
**作者笔记：**
- 两处静默破坏：重新渲染历史会改变 Qwen3 更早的词元，因此轨迹从采样 id 拼接（词元进、词元出；观测格式是固定文本，关闭特殊词元解析）；以及训练器对照引擎的对数概率不同，因此决定哪一个是“旧的”并测量差距（仅当差距很大时才用来自 8.5 的截断重要性校正）。截断或畸形回合得到奖励 0 并留在批量中；丢掉它会奖励放弃。
- 序列均值聚合奖励更短的回答，并对长失败惩罚不足；它表现为搜索次数。弱模型上的严格结局奖励给出大多为零优势的组；在责怪优化器（optimizer）之前检查退化比例。单次运行的奖励曲线不是证据；T1 包络才是。
- 第 8 章训练器是单轮的（`d2l.grpo_train` 没有外部掩码）；T3 运行可以使用 verl 或 AReaL，以本节的 `d2l.masked_pg_loss` 为预言机（fp32 下 1e-4，待确认），T1 运行直接使用本节的损失。编辑对齐两份蓝图。
- 0.6B 的地板风险（基座精确匹配接近零）：在几百条执行已验证轨迹上的冷启动 SFT（教师 Qwen3-8B，按精确匹配拒绝采样）、前 10 步的塑形奖励，或 T1 用更少步数的 Qwen3-1.7B。问题合成：若审计错误率超过约 10%，收紧逐字过滤器或加上第二模型答案核对。
- 内存：1.7B 策略的状态是 27.5 GB，由 FSDP2 在 8 块训练 GPU 上分片到每块 GPU 3.44 GB，旁边是 TP 1 的 vLLM 副本（3.44 GB 加缓存）；T1 上 0.6B 策略带 fp32 矩需要约 6 GB，vLLM 同驻可能放不进 15 GiB（批量 HF 生成与更小的 K，或顺序推演然后训练并把权重（weight）卸载）。仅 A100：bf16，无 FP8，无 FlashAttention-3。1.7B 检查点（checkpoint）（3.4 GB）放到模型中心，而不是 `DATA_HUB`（开放）。
- 库新增：`d2l.Turn`、`d2l.Trajectory(prompt_ids, token_ids, loss_mask, old_logprobs, reward, group_id, meta)`、`d2l.assemble_trajectory`、`d2l.masked_pg_loss(logp, old_logp, adv, loss_mask, clip_eps=0.2, agg='token_mean') -> (loss, stats)`、`d2l.group_advantages_by_id`、`d2l.SearchEnv` 带 `.reset()` 与 `.step(model_text)`、`d2l.search_rollout(gen_fn, tokenizer, envs, max_new_tokens=256)`、`d2l.em_reward`、`d2l.f1_reward`、`d2l.sloppy_reward`（不同于 8.7 的 `sloppy_math`）、`d2l.load_book_search_qa(split)`。工件 `lm-book-search-qa`、`lm-search-agent-logs`（T3 度量、200 条带 id、掩码与奖励的采样推演、四种条件的测试轨迹、T1 检查点与三个种子日志）。Qwen3.5-0.8B 是标志背后的前缀稳定替代。细节：蓝图 ch10 §10.4。
**来源：**
- 论文：[Search-R1](https://arxiv.org/abs/2503.09516)（检索词元掩码与结局奖励；它报告的相对 RAG 基线的增益是规模参考，不是预测）；[SWE-RL](https://arxiv.org/abs/2502.18449)（挖掘拉取请求上的基于规则的奖励）；[Kimi K2](https://arxiv.org/abs/2507.20534)（大规模智能体数据合成）；[ReTool](https://arxiv.org/abs/2504.11536)（带代码解释器的强化学习）；[ToolRL](https://arxiv.org/abs/2504.13958)（工具使用的奖励设计）；[RAGEN](https://arxiv.org/abs/2504.20073)（多轮强化学习不稳定性）；[Agent Lightning](https://arxiv.org/abs/2508.03680)（把智能体与训练解耦；`Trajectory` 背后的接口想法）；[SWE-smith](https://arxiv.org/abs/2504.21798)（软件智能体的环境合成）。
- 代码与文档：[verl](https://github.com/verl-project/verl) 与 [AReaL](https://github.com/inclusionAI/AReaL)（T3 的多轮强化学习；撰写时检查其多轮文档）；[Search-R1](https://github.com/PeterGriffinJin/Search-R1)；[RAGEN](https://github.com/RAGEN-AI/RAGEN)；[SkyRL](https://github.com/NovaSky-AI/SkyRL)。
- 课程、教程与博客：[Berkeley Advanced LLM Agents (Spring 2025)](https://rdi.berkeley.edu/adv-llm-agents/sp25)（智能体强化学习讲义）；[Princeton COS 484, Spring 2026](https://princeton-nlp.github.io/cos484)（语言智能体；软件工程智能体的客座讲义）；[RLHF Book](https://rlhfbook.com/)。
-->
