# 奖励过度优化（Reward Overoptimization）
:label:`sec_lm_overoptimization`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“8.6 Reward Overoptimization · T1”）。
蓝图：docs/llm/blueprints/ch08_rl.md section 8.7。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 代理奖励（reward）会被对准它的策略（policy）利用，而语言特有的利用，用策略从未见过的裁判来测量。
**开篇：** 8.1 那颗头的分数与长度相关；读者现在把 8.4 的循环对准它。第一个单元表明代理在四十步里上升，而答案变长，然后开始附和用户断言的任何东西。读者在 `sec_regularized` 的网格世界（gridworld）上见过古德哈特曲线，真实回报（return）沿 KL 预算先升后降；这里的问题是峰值在哪里，以及哪些语言特有的利用把它放到那里。收尾问题是策略究竟该拒绝做什么，8.7 来接手。
**要教的内容：**
- 代理对照真实奖励，作为离开参考的距离的函数，距离取 KL 的平方根：best-of-n 曲线（其 KL 为 $\log n - (n - 1)/n$，与奖励无关）与强化学习曲线，两者都由两个参数拟合。
- 作为症状、反事实测试与缓解表的语言利用：长度、格式（markdown、列表、奉承）、谄媚（附和错误断言）、骑墙（hedge）（一个框里多个答案），以及评判模型怪癖（位置、冗长）。
- 补救，各自作为同一运行上的一个单元：奖励模型（reward model）集成（均值、最小值、均值减去散布的倍数）、在拟合峰值处按 KL 早停、长度控制（把奖励对对数长度残差化），以及使骑墙保持在其参考率附近的阈值之上的 KL 系数。
- 独立裁判：不同代的评判模型（Qwen3.8-27B）两种顺序、带已知答案的谄媚探针，以及存在时的精确验证器（verifier）；为何代理自己的留出准确率（accuracy）检测不到它被利用。
**推导：** 过度优化曲线 $R(d) = d(\alpha - \beta \log d)$，其中 $d = \sqrt{D_{\textrm{KL}}}$，在 $\alpha - \beta \log d - \beta = 0$ 处取峰，即 $d^* = \exp(\alpha / \beta - 1)$，值为 $\beta d^*$；best-of-n 形式 $d(\alpha - \beta d)$ 在 $\alpha / (2\beta)$ 取峰，值为 $\alpha^2 / (4\beta)$。最小情形：$\alpha = 1.34$，$\beta = 0.13$（凹二次金标准对照高斯代理产生的值）给出 best-of-n 峰值在 $d^* = 5.2$，即 $n$ 远超 64（其 $d$ 为 1.78），因此笔记本的扫描落在上升一侧，区间必须排除零的是拟合的 $\beta$。笔记本还把 $n = 64$ 的 best-of-n 的 KL（3.1745）对照数值积分核对到 `1e-4`。
**笔记本：**
1. 问题：对着长度有偏的代理优化能走多远，独立裁判才说质量下降，哪种补救移动峰值？
2. 模型与数据：SFT 检查点（checkpoint）上 8.4 的 GRPO 循环，LoRA r=16，每步 32 个提示，40 步，奖励是 8.1 的头加上与对数长度成比例的一项（偏差是故意的并加以陈述）；200 个留出 UltraFeedback 提示，用于 $n \in \{1, \ldots, 64\}$ 的 best-of-n 扫描以及裁判；未惩罚设置下两个随机种子现场运行，惩罚臂来自已提交日志。
3. 核对：拟合曲线在其自助法区间内恢复合成参数；`d2l.length_residualize` 在拟合集上把与对数长度的 Spearman 相关留在 0.02 以下；集成的最小值等于逐元素最小值；谄媚探针的 40 项有已知答案。
4. 能经受噪声的主张：代理单调上升，而裁判对照 SFT 检查点的胜率先升后降，峰值位置作为提示上的区间报告；长度残差化后的代理拟合下降更小；补救只在种子范围不重叠处比较。
5. 复用：带自定义 `reward_fn` 的 `d2l.grpo_train`、`d2l.judge_pairwise`、`d2l.paired_bootstrap`、三颗 8.1 头的 `d2l.RewardModel.from_pretrained`。
**图：** `fig_lm_oo_gao`（图：best-of-n 与强化学习的代理与裁判分数对照 $\sqrt{D_{\textrm{KL}}}$，带拟合曲线及其峰值）；`fig_lm_oo_hedge`（图：有无长度控制下回答长度与谄媚率对照步数）。
**重述 / 前向：** `sec_regularized`（`subsec_kl_budget`：拟合奖励的最优对照 KL 预算描出，真实回报先升后降）；`subsec_rl_sequences_hacking`（宽松检查器为骑墙付钱，KL 惩罚按其倾斜最优所定的比率给漏洞定价）。前向：无。
**练习：** 6 到 8。推导：由拟合的 $\alpha$ 与 $\beta$ 得到峰值与停止 KL；倾斜最优下骑墙的概率 $\pi_h^* = h e^{1/\beta} / (h e^{1/\beta} + 1 - h)$，以及它为一半时的 $\beta$。测量：同一扫描上三头集成对照单头；裁判的位置一致性。开放：长度受控的胜率作为裁判，以及它是否移动峰值。
**作者笔记：**
- 独立裁判是 Qwen3.8-27B 评判模型（单家族规则）；蓝图的金标准奖励模型（`Skywork/Skywork-Reward-V2-Qwen3-1.7B`，已在 Hub 上核实）是练习里可选的第二裁判，绝不当作训练奖励。金标准与代理不得共享数据家族；核对各头在 RewardBench 类别上的分歧，并读前 n 个答案。
- 对照 $\sqrt{D_{\textrm{KL}}}$ 作图，不要对照代理值；best-of-n 用解析 KL，强化学习用采样的 k1（k3 作为交叉核对）。绝不要从一个 $\beta$ 或一个种子得出结论。
- 蓝图的骑墙实验（GRPO 对照子串验证器，骑墙率作为症状，$\beta_{1/2}$ 阈值）在这里是推导并测量的练习；若撰写运行在 40 步内发现骑墙，可以升格为一个单元。
- 不要重教：网格世界上的古德哈特曲线（`sec_regularized`）、骑墙及其 KL 代价（`sec_rl_sequences`）；两者各用一句话重述。
- 蓝图细节：ch08 §8.7 步骤 1 到 4 以及推导 D1（二次金标准模型与 $\kappa_n$ 常数）和 D2（骑墙阈值）；`tab_lm_oo_exploits`；从 8.1 扩展到 40 项的 `data/rm_probe.jsonl` 探针。“对照成文原则训练”一步与评估套件一步移到 8.7 与延伸阅读笔记本。
- 硬件：评判单元在策略释放之后、在一整张 24 GB 卡上运行（评判模型对 15 GiB 槽位的例外）；T1 的 best-of-n 扫描用 vLLM 做 200 乘 64 个至多 192 词元（token）的样本。
**来源：**
- 论文：[Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760)（两种曲线形式以及 best-of-n 与强化学习扫描）；[Towards Understanding Sycophancy in Language Models](https://arxiv.org/abs/2310.13548)（谄媚作为偏好模型的伪迹）；[Helping or Herding? Reward Model Ensembles Mitigate but do not Eliminate Reward Hacking](https://arxiv.org/abs/2312.09244)（集成买到什么）；[Length-Controlled AlpacaEval](https://arxiv.org/abs/2404.04475)（评判胜率的长度控制）。
- 代码与文档：[TRL GRPO trainer](https://huggingface.co/docs/trl/grpo_trainer)（库循环里的自定义奖励函数）；[Skywork-Reward-V2-Qwen3-1.7B](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-1.7B)（练习的可选第二裁判）。
- 课程、教程与博客：[Reward Hacking in RL](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/)（利用目录）；[RLHF Book, over-optimization](https://rlhfbook.com/)（实践者看法）。
-->
