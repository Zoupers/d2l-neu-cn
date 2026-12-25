# 直接偏好优化及其变体（Direct Preference Optimization and Its Variants）
:label:`sec_lm_dpo`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“8.3 Direct Preference Optimization and Its Variants · T2”）。
蓝图：docs/llm/blueprints/ch08_rl.md section 8.3；docs/llm/blueprints/ch08_rl.md section 8.4。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 策略（policy）本身就是奖励模型（reward model），参考的选择以及偏好对从哪里来，决定梯度（gradient）做什么。
**开篇：** 在进阶部分，把 KL 正则化最优反过来读，使奖励成为策略对参考的对数比，差一个逐提示项，因此比较可以在没有采样、没有奖励模型的情况下直接训练策略（`eq_dpo_reward`）。读者已经有那个方程；它没有说的是训练期间偏好回答的概率会怎样，而第一个单元表明它在下降。悬而未决的问题是：从策略本身抽出的对是否改变答案。
**要教的内容：**
- DPO 损失（loss）$-\log \sigma(\beta h_\theta(y_w) - \beta h_\theta(y_l))$ 及其梯度：隐式奖励间隔的 sigmoid 权重乘以对数概率梯度之差，回答的每个词元（token）上权重相同（回答内部没有信用分配）。
- 参考依赖：隐式奖励是对数比，因此同一批对配不同参考（SFT 检查点（checkpoint）、基座模型（model）、均匀）训练出不同策略；当对由另一个模型写出时的异策略（off-policy）差距。
- 似然位移：两个对数概率都可以下降而间隔增大，因为参数在回答之间共享；这对的中心化隐藏嵌入（embedding）相似度能预言它。
- 一张按各自改变的假定排列的近亲表：IPO（有界偏好，间隔上的平方目标 $1/(2\tau)$）、KTO（不成对反馈，用批量估计参考项）、SimPO（无参考，长度归一化的对数概率）、ORPO（无参考，把赔率比项加到 SFT 上）、在线 DPO（从当前策略采样并由奖励模型或评判模型标注的对）。
**推导：** 线性 softmax 策略中的似然位移，特征 $\phi$，核 $K = \Phi \Phi^\top$：一步 DPO 把 logit 改变 $\delta z = c K (e_w - e_l)$，其中 $c = \eta \beta \sigma(-\Delta)$，因此间隔移动 $c(K_{ww} - 2K_{wl} + K_{ll}) \ge 0$，而 $\delta \log \pi_w = c[(K_{ww} - K_{wl}) - \sum_v \pi_v (K_{vw} - K_{vl})]$ 可以为负；表格情形 $K = I$ 时它等于 $c(1 - \pi_w + \pi_l) > 0$，因此位移需要共享参数。最小情形：$\phi_w = (1, 0)$，$\phi_l = (0.99, 0.141)$，第三个回答 $\phi_v = (3, 0)$，$\pi = (0.05, 0.05, 0.90)$，给出 $\delta \log \pi_w / c = -0.0170$，而间隔改变 $+0.01998 c$。笔记本在 $\eta = 10^{-4}$ 下把一次真实梯度步对照公式核对到相对 `1e-3`。
**笔记本：**
1. 问题：DPO 下选中与拒绝的对数概率如何移动，在线配对是否改变评判胜率？
2. 模型与数据：7.2 SFT 检查点上的 DPO，配 8.1 的已分词对；T2：在 20,000 对长度过滤对上全量微调（full fine-tuning），一轮（epoch），$\beta \in \{0.05, 0.1, 0.3\}$，学习率（learning rate）来自 100 提示开发切片上的 $\{5 \cdot 10^{-7}, 10^{-6}\}$；T1：4,000 对上 LoRA r=16；参考对数概率在 `d2l.lora_disabled` 下缓存一次。那一次比较：臂 A 来自数据集的离线对；臂 C 三轮在线，每轮 256 个新提示，从当前策略各抽两个样本，由 8.1 的头标注（标注者从不充当评判模型）。
3. 核对：策略等于参考时损失为 $\log 2$，对 $\log \pi_w$ 的梯度为 $-\beta/2$；20 步后缓存的参考对数概率与重算的在 bf16 容差内相等；同一 4,000 对上 TRL 的 `DPOTrainer` 在 bf16 容差内匹配第一批损失。
4. 能经受噪声的主张：对照 SFT 检查点的评判胜率连同其配对区间超过 0.5，两个平均对数概率都下降而间隔增大（连同随机种子报告），在线臂仅当差异区间排除零且至少两个种子中符号一致时才胜过离线臂；否则“未检出差异”。
5. 复用：两种顺序的 `d2l.judge_pairwise`（一次胜利需要两种顺序给出同一裁决，不一致计为一半）、`d2l.paired_bootstrap`、`d2l.token_logprobs`。
**图：** `fig_lm_dpo_logps`（图：每词元的平均选中与拒绝对数概率以及间隔对照步数，胜率在右轴）；`fig_lm_po_family`（近亲放在两轴上：数据来源与建模假定）。
**重述 / 前向：** `sec_rl_sequences` 中的 `eq_dpo_reward`（每个策略对其参考的对数比乘以 $\beta$ 都是最优奖励，差一个提示的函数；代入 Bradley–Terry 得到损失）；`sec_offline`（固定的比较集继承离线强化学习的覆盖与悲观问题）。前向：无。
**练习：** 6 到 8。推导：DPO 梯度与 IPO 的目标；梯度流下的间隔动力学（DPO 像 $\log t$ 那样增长，IPO 收敛到 $1/(2\tau)$）。测量：$\beta$ 扫描对照位移与 KL；参考消融（ablation）（SFT、基座、均匀）。开放：同一对上的 SimPO，配长度受控的胜率。
**作者笔记：**
- DPO 推导不再推导：`sec_rl_sequences` 在 `eq_dpo_reward` 推导它，并在有限实例上练习；8.3 用一段重述。本节的新内容是梯度解剖、参考依赖、位移与变体表。
- `d2l.dpo_loss` 里逐词元对数概率用和而不是均值；均值是 SimPO 的选择，并改变目标。计算参考对数概率时适配器（adapter）必须关闭（`cache_ref_logps` 在 `d2l.lora_disabled` 内断言 eval 模式）。参考必须是写出这些对的那个模型，异策略差距才小；对 UltraFeedback 而言并不是，而这正是本节的要点。
- 参考实现：TRL `DPOTrainer` 配 `DPOConfig(loss_type="sigmoid", precompute_ref_log_probs=True)`；近亲方面，记录批量上的 TRL `ipo`、`CPOTrainer(loss_type="simpo")`、`KTOTrainer`、`ORPOTrainer`（计入库的归一化选择之后 `rtol=1e-4`：IPO 的长度平均、KTO 的批量统计）。策略等于参考时的单元测试：IPO 给出 $1/(4\tau^2)$，SimPO 给出 $-\log \sigma(-\gamma)$，ORPO 的赔率项给出 $\log 2$；单位长度、零参考对数概率且 $\gamma = 0$ 的 SimPO 等于 DPO。
- 在开发切片上选 $\beta$，从不在 300 个评估提示上；打印评判模型的位置一致性。
- `d2l.ches` 精确按位移论文实现中心化隐藏嵌入相似度；若定义无法对齐，回退到平均回答嵌入的余弦并如此标注。若 LoRA 规模下没有出现位移，报告零结果；推导仍演示它。
- 不要重教：KL 正则化最优（`sec_regularized`）、DPO 的推导（`sec_rl_sequences`）、约束对照惩罚的拉格朗日看法（`sec_mdl-constrained-optimization-duality`）。
- 蓝图细节：ch08 §8.3（推导、`tab_lm_dpo_reference`、`tab_lm_dpo_results`）与 §8.4（各损失、`tab_lm_po_family` 列：方法、数据、参考、损失、逐对权重、改变的假定、已知失败；带平局规则的在线对照离线协议）。蓝图 §8.4 的三臂头条变成 8.3 内部的那一次比较；离线奖励模型臂 B 从笔记本去掉，成为练习。
**来源：**
- 论文：[Direct Preference Optimization](https://arxiv.org/abs/2305.18290)（损失与原始实验）；[Unintentional Unalignment: Likelihood Displacement in Direct Preference Optimization](https://arxiv.org/abs/2410.08847)（位移与嵌入相似度预测器）；[A General Theoretical Paradigm to Understand Learning from Human Preferences](https://arxiv.org/abs/2310.12036)（IPO）；[KTO](https://arxiv.org/abs/2402.01306)（不成对反馈）；[SimPO](https://arxiv.org/abs/2405.14734)（无参考、长度归一化）；[ORPO](https://arxiv.org/abs/2403.07691)（加到 SFT 上的赔率比）；[Direct Language Model Alignment from Online AI Feedback](https://arxiv.org/abs/2402.04792)（在线对）。
- 代码与文档：[TRL DPO trainer](https://huggingface.co/docs/trl/dpo_trainer)（预言机及其损失变体；钉住版本）。
- 课程、教程与博客：[RLHF Book, direct alignment algorithms](https://rlhfbook.com/)（一套词汇下的这一家族）；[CS336 assignment 5](https://github.com/stanford-cs336/assignment5-alignment)（其可选 DPO 部分作为课程先例）。
-->
