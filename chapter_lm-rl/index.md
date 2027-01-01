# 偏好优化与强化学习（Preference Optimization and Reinforcement Learning）
:label:`chap_lm_rl`

读者在进阶部分的一个玩具验证器（verifier）任务上推导过 GRPO 与 DPO，并见过 KL 正则化最优的闭式（closed-form）；在真实语言模型（language model）上，奖励（reward）是第二个可能出错的网络，采样占去每一步的大部分，模型的四份副本争用一块图形处理器（graphics processing unit, GPU），而策略（policy）会学到奖励没有说出口的一切。本章在 Qwen3-0.6B 上运行读者已经知道的方法，并测量那些决定哪种变体可用的症状。

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“Chapter 8 Preference Optimization and Reinforcement Learning”）。
蓝图：docs/llm/blueprints/ch08_rl.md。
计划是规格说明，不是书的正文；本章写完后，这条注释会被替换。

**标签：** `chap_lm_rl` · 7 节加一个延伸阅读笔记本 · T1 到 T3。
**钩子：** 读者在进阶部分的一个玩具验证器任务上推导过 GRPO 与 DPO，并见过 KL 正则化最优的闭式；在真实语言模型上，奖励是第二个可能出错的网络，采样占去每一步的大部分，模型的四份副本争用一块 GPU，而策略会学到奖励没有说出口的一切。本章在 Qwen3-0.6B 上运行读者已经知道的方法，并测量那些决定哪种变体可用的症状。
**路线：** 奖励如何从比较中学到，它还学到了什么（8.1）？四个模型如何放进一块 GPU，逐词元（token）的 KL 惩罚做什么（8.2）？为何偏好对可以直接训练策略，参考与配对改变了什么（8.3）？当奖励是一个检查器时，什么改变了（8.4）？为何生成是代价，过时样本对梯度（gradient）做什么（8.5）？一个代理奖励能被优化到多远，独立裁判才开始不同意（8.6）？安全如何测量，在静止时与在攻击下（8.7）？
**范围之外：** 策略梯度、基线（baseline）、PPO 与 KL 正则化的推导留在 `sec_policygradient`、`sec_baselines`、`sec_ppo` 与 `sec_regularized`；词元 MDP、带 DAPO、GSPO 与 Dr. GRPO 变体的 GRPO 目标、k3 事实以及 DPO 推导留在 `sec_rl_sequences` 与 `subsec_pg_loss_divisor`。训练推理（reasoning）模型与过程奖励是 `sec_lm_reasoning_training` 与 `sec_lm_verifiers`（第 9 章）；多轮智能体（agent）强化学习是 `sec_lm_agentic_rl`（10.4）；经由工具的提示注入是 `sec_lm_agent_eval`（10.5）；同策略蒸馏（on-policy distillation）是 `sec_lm_onpolicy_distillation`（9.2）。
**作者笔记：**
- *记号。* 本章逐字使用 `tab_rl_notation`（所有者 `sec_mdp`）：$x, y, r(x, y)$（提示、回答、验证器得分（score））、$K$（每提示的回答数）、$\pi_\theta$、$\pi_{\textrm{ref}}$ 与 $\beta$、$\rho_t$ 与 $\epsilon_{\textrm{clip}}$、$\hat{G}_t$、$A^\pi$、$\delta_t$、评论家（critic）参数的 $w$ 与 $w^-$、行为策略的 $\pi_e$。章引言用一张标为 `tab_lm_rl_symbols` 的短表陈述它新增的行：$r_\phi(x, y)$ 为学到的奖励，$y_w, y_l$ 为偏好与拒绝的回答，$h_\theta(y) = \log \pi_\theta(y \mid x) - \log \pi_{\textrm{ref}}(y \mid x)$ 为序列对数比（因此隐式奖励是 $\beta h_\theta$），$|y|$ 为带 EOS 的回答长度，$L_{\max}$ 为常数除数，词元级（token-level）状态 $s_t = (x, y_{<t})$（在 `sec_rl_sequences` 正文中定义，不在表里），以及以优化器（optimizer）步计的策略滞后 $k$。推理引擎的采样策略写成 $\pi_e$，即表中的行为策略，不是新符号。标签 `tab_rl_notation_contract` 不存在；绝不要引用它。$w$ 绝不是偏好回答（只是 $y_w$ 的下标）；DPO 的逐对权重是 $\lambda$；$\epsilon$ 是裁剪半宽或探索率，绝不是数值常数（代码里写 `eps`，正文写“一个小常数”）。
- *运行模型。* 每个笔记本都通过 `d2l.load_hf` 在 Hugging Face 的 Qwen3 检查点（checkpoint）上工作（vLLM 兼容性与 `generate` 速度）；本书自己的 `Qwen3GPT` 此处不用。策略是 7.2 的 SFT 检查点 `DATA_HUB['lm-sft-qwen3-0p6b']`（用本部分模板 `d2l_chatml_v1` 做完指令微调的 Qwen3-0.6B-Base：ChatML，没有 `<think>` 块，生成提示恰好是 `<|im_start|>assistant\n`，回合结束 `<|im_end|>` id 151645，填充 `<|endoftext|>` id 151643）。若工件不可用则回退：`Qwen/Qwen3-0.6B` 后训练（post-training）模型，用其出厂模板与 `enable_thinking=False`，由配置开关 `template='qwen3_nothink'` 选择；笔记本打印两种模板下的首个助手词元，一次运行从不混用模板（一对、其参考与其策略由同一模板渲染）。评判模型是 1.5 之后本部分的评判模型，即 RedHat 的 W4A16 构建里的 Qwen3.8-27B（`RedHatAI/Qwen3.8-27B-INT4`），仅文本、非思考、贪心；由 vLLM 在一整张 24 GB 卡上服务，在策略释放之后启动，因此只有评判单元占用这张卡，其余每个 T1 单元都留在 15 GiB 之内。内存更少的读者使用 OpenRouter 上的 bf16 权重（`qwen/qwen3.8-27b`）或回放已提交的裁决。8.4 的 R1-Zero 风格复现与 8.5 的系统运行使用 `Qwen/Qwen3-1.7B-Base`（1,720,574,976 个参数，Apache-2.0），配最小纯文本提示，不用对话模板。
- *共享库与工件。* 8.1 导出跳过 8.2 时课程路径所需的一切：`d2l.PreferenceData`、`d2l.collate_pairs`、`d2l.RewardModel`、`d2l.bt_loss`、`d2l.reliability`、`d2l.token_logprobs`、`d2l.sequence_logprob`。8.2 导出 `d2l.kl_estimators`、`d2l.rlhf_rewards`、`d2l.gae`、`d2l.masked_whiten`、`d2l.ppo_loss`、`d2l.value_loss`、`d2l.PhaseTimer`、`d2l.rlhf_memory`、`d2l.ppo_rlhf_train`。8.3 导出 `d2l.dpo_loss`、`d2l.implicit_reward`、`d2l.cache_ref_logps`、`d2l.dpo_train`、`d2l.win_rate`、`d2l.ches`，变体损失 `d2l.ipo_loss`、`d2l.simpo_loss`、`d2l.orpo_loss`、`d2l.kto_loss`、`d2l.online_dpo_round`，以及注册表 `d2l.PO_LOSSES`。8.4 导出 `d2l.ArithmeticTasks`、`d2l.gsm8k_tasks`、`d2l.canonical_answer`、`d2l.verify_math`、`d2l.verifier_tests`、`d2l.group_advantages`、`d2l.sample_responses`、`d2l.dynamic_filter`、`d2l.overlong_penalty`、`d2l.cispo_loss`、`d2l.gspo_loss`、`d2l.token_entropy`、`d2l.grpo_train`、`d2l.fit_sigmoid_scaling`。8.5 导出 `d2l.Timeline`、`d2l.rl_step_model`、`d2l.simulate_pipeline`、`d2l.is_weights`、`d2l.ess`、`d2l.VersionedBatch`、`d2l.policy_lag`、`d2l.sync_weights`、`d2l.rl_system_script`。8.6 导出 `d2l.bon_kl`、`d2l.bon_expected_gold`、`d2l.gao_fit`、`d2l.length_residualize`、`d2l.rm_ensemble`、`d2l.sycophancy_gap`。8.7 导出 `d2l.refusal_rates`、`d2l.jailbreak_eval`、`d2l.extraction_rate`。从第 7 章导入：`d2l.render_chat`、`d2l.sft_loss`、`d2l.completion_logprobs`、`d2l.chunked_lm_loss`、`d2l.add_lora`（别名 `d2l.apply_lora`）、`d2l.LoRALinear`、`d2l.lora_disabled`（参考策略是同一套权重、适配器关闭，不额外占内存）。从第 1 章导入：`d2l.pass_at_k`、`d2l.extract_answer`、`d2l.EvalSuite`、`d2l.paired_bootstrap`（返回带 `.mean` 与 `.ci` 的 `BootstrapResult`，不是元组）、`d2l.judge_pairwise`（返回带 `.pref_a`、`.verdict`、`.position_bias` 的 `JudgeResult`）。已提交工件（`DATA_HUB`，safetensors，除非另说则为 LoRA 适配器）：`lm-rm-qwen3-0p6b-uf`、`lm-rm-qwen3-0p6b-hh`、`lm-pairs-uf-tok`（8.1）；`lm-ppo-qwen3-0p6b`（8.2）；`lm-dpo-qwen3-0p6b`、`lm-judgments-*`（8.3）；`lm-arith-tasks`、`lm-grpo-qwen3-0p6b`、`lm-grpo-qwen3-1p7b-base`（8.4；由 9.3 与 9.6 消费）；`lm-rlsys-logs`（8.5，T3）；`lm-overopt-logs`（8.6）；`lm-safety-rates`、`data/should_refuse_categories.md`、`data/should_refuse_rubric.md`、`data/overrefusal.jsonl`（8.7）。每次 T2 或 T3 运行都提交一份 `config.json`（随机种子、修订、包版本、笔记本提交），使分析单元从不需要 GPU。
- *作业。* 本章在章末托管 A7（`sec_lm_a7`，在 Qwen3-0.6B 上先 SFT 再 DPO 再 GRPO；第 1 部分，SFT 阶段 `sec_lm_a7_sft`，由 7.2 托管），并在 8.7 内托管 A8（`sec_lm_a8`，安全与红队测试）。A7 自动评分器由蓝图固定（ch08 “Assignment”）：`dpo_loss` 的 float64 CPU 单元测试（`atol=1e-10`；策略等于参考时损失为 $\log 2$，到 `1e-12`）、`group_advantages`（总体标准差，全相等组返回精确零，`loo=True` 返回 $\tfrac{K}{K-1}(r_i - \mu)$）、`ppo_loss`（三种聚合模式在 3 回答玩具上复现枚举梯度到 `atol=1e-8`，被掩码词元的梯度精确为零）、四个边缘情形上的 `token_logprobs`（空回答、仅 EOS 的回答、截断回答、左填充批量）；一个 T1 集成测试，训练器对数概率与采样器的一致，落在参考运行平均绝对差的三倍之内；结果地板在五次带种子的教员运行之后按参考增益的一半公布。A7 的评判模型是本部分的 Qwen3.8-27B 评判模型；可选的独立裁判是 `Skywork/Skywork-Reward-V2-Qwen3-1.7B`（已在 Hub 上核实），在起步套件里作为对评判模型的核对，绝不当作训练奖励。
- *计算。* T1 是一块 16 GB GPU、至多 15 GiB：冻结的 bf16 0.6B 骨干（backbone）约 1.2 GB（596,049,920 个参数），因此其余都是激活、适配器、适配器优化器状态与 vLLM 键值缓存（key–value cache, KV cache）；T1 的序列长度上限为 512 词元。T2 是一块 A100 40 GB（约 38 GiB 可用）。T3（仅 8.5）是一个 8× A100 40 GB 节点，每次发布跑一次并提交日志。vLLM 与训练器钉住不同的 `torch` 版本，因此引擎在自己的环境里运行，笔记本通过 HTTP 或子进程里的 vLLM `LLM` 类与它对话（蓝图 `00_conventions.md` “Software”）；1.1 打印钉住的版本。
- *跨章一致性。* 本章每一个对数概率都经由 8.1 的 `d2l.token_logprobs`，使用 7.2 的掩码（mask）约定（监督词元是助手内容加上收尾的 `<|im_end|>`；角色头、`<|im_end|>` 之后的换行以及全部用户词元都被排除）；DPO 的选中与拒绝补全以及 GRPO 的样本使用同一掩码。采样温度与打分温度始终相等。逐词元对照逐序列的聚合词汇（'sample'、'token'、'const'）在 8.2 的 `ppo_loss` 中固定，并由 8.4 与 10.4 复用。8.4 的算术验证器是 9.3、9.4 与 10.4 所调用的那一个；其测试表在任何训练单元之前运行。
**教学来源：**
- [RLHF Book](https://rlhfbook.com/)（Nathan Lambert）：主题顺序，以及隐式奖励、拒绝采样与直接对齐的词汇；与 8.1 到 8.5 一起读其奖励模型、策略梯度与正则化各章。
- [Illustrating RLHF](https://huggingface.co/blog/rlhf)（Hugging Face）：8.2 变成内存表的四模型图景。
- [Approximating KL Divergence](http://joschu.net/blog/kl-approx.html)（John Schulman）：k1、k2、k3 估计量；8.2 把它扩展到梯度。
- [Reward Hacking in RL](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/)（Lilian Weng）：8.1 与 8.6 的利用目录。
- [Adversarial Attacks on LLMs](https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/)（Lilian Weng）：为 8.7 综述的越狱家族与防御。
- [Stanford CS336](https://cs336.stanford.edu/)、[assignment 5: alignment and reasoning RL](https://github.com/stanford-cs336/assignment5-alignment)：一份评分的 SFT、DPO 与 GRPO 作业的形状（A7 因其一个 0.6B 模型与其区间而不同）以及可选的安全部分。
- [Stanford CS224N, Winter 2026](https://web.stanford.edu/class/cs224n/) 与 [Berkeley CS288, Spring 2026](https://cal-cs288.github.io/sp26)：8.7 所回应的后训练与社会影响讲义；两者都没有公开自动评分器。
- [Berkeley CS285](https://rail.eecs.berkeley.edu/deeprlcourse/)：8.5 背后的异策略（off-policy）校正讲义。
- [TRL documentation](https://huggingface.co/docs/trl/index)（[repository](https://github.com/huggingface/trl)）：每一节作为库预言机的 `RewardTrainer`、`DPOTrainer`、`GRPOTrainer`；钉住版本（PPO 训练器页面只存在于 `main` 文档，因此 8.2 改为对照 OpenRLHF）。
- [verl documentation](https://verl.readthedocs.io/en/latest/)（[repository](https://github.com/verl-project/verl)）与 [vLLM's RLHF guide](https://docs.vllm.ai/en/latest/training/rlhf.html)：8.5 的生产布局与权重同步钩子（hook）。
- [HarmBench](https://github.com/centerforaisafety/HarmBench) 与 [XSTest](https://github.com/paul-rottger/xstest)：带攻击套件的公开应拒绝行为，以及 8.7 的公开应遵从集。
**延伸阅读：** `sec_lm_rl_fr`：异步强化学习校正（单推演异步优化、无比率的异策略强化学习、裁剪与掩码权重）、对照成文原则的训练（宪法对齐与审慎对齐）、奖励模型集成、强化学习缩放研究、水印。
-->

```toc
:maxdepth: 2

reward-models
rlhf-ppo
dpo
rlvr
rl-systems
overoptimization
safety
further-reading
```
