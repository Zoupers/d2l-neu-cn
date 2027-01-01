# 可验证奖励的强化学习（RL with Verifiable Rewards）
:label:`sec_lm_rlvr`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“8.4 RL with Verifiable Rewards · T2”）。
蓝图：docs/llm/blueprints/ch08_rl.md section 8.5。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 有了验证器（verifier），奖励（reward）是精确的，剩下的选择是如何把词元（token）聚合成梯度（gradient），以及如何防止策略（policy）的熵坍塌。
**开篇：** 一道算术题有一个可核对的答案，因此没有可被愚弄的奖励模型（reward model）。检查器仍须在几百个生成词元里找到答案，而第一个单元从 SFT 检查点（checkpoint）对每道题抽八个答案，并数出八个全部一致的组，它们不携带信号。随着策略学习，它的熵下降，组更常一致。悬而未决的问题是：为何采样而不是更新决定每一步的代价，8.5 来接手。
**要教的内容：**
- 稳健验证：规范答案（分数、`\frac`、单位、千位分隔符）、只取最后一个框住的答案、空答案或多个答案计零分、任何训练之前运行的至少 20 条对抗回答的测试表；在参考解答上测得的 GSM8K 假阴性率。
- 多词元回答上的组相对策略优化（group relative policy optimization, GRPO），词元级（token-level）状态 $s_t = (x, y_{<t})$：组优势（advantage）、采样引擎、小批量（minibatch），以及诊断面板（准确率（accuracy）、正确与错误回答的平均长度、熵、裁剪比例、零方差组的比例）。
- 重述聚合选择并测量其后果：按样本、按词元或常数的除数，以及标准差归一化，改变哪些回答主导梯度以及长度如何漂移。
- 新的：超长过滤（长度上限附近的软惩罚）、CISPO（裁剪重要性权重而不是词元，并停止其梯度）、熵坍塌及其一阶原因，以及准确率随强化学习计算的可预言、sigmoid 形缩放。
**推导：** 一步策略更新下的一阶熵变。对带 logit $z$ 与更新 $\delta z$ 的 softmax 策略，$\delta H = -\textrm{Cov}_{a \sim \pi}(\log \pi(a), \delta z_a)$；自然梯度步 $\delta z = \eta A$ 给出 $\delta H = -\eta \,\textrm{Cov}(\log \pi, A)$，因此当高概率词元得到正优势时熵下降最快。最小情形：6 路 softmax，$\pi = (0.5, 0.2, 0.1, 0.1, 0.05, 0.05)$，优势 $(+1, 0, 0, 0, -1, 0)$，在 $\eta = 10^{-4}$，公式与重算熵相对一致到 `1e-3`。第二个小情形在练习里，是二元奖励的标准差权重 $w_K(p) = \mathbb{E}[\hat\sigma_K] / (p(1 - p))$：在 $K = 8$ 时，$p = 0.1, 0.3, 0.5$ 分别为 2.33、1.96 与 1.86，因此归一化会抬高容易与困难提示的权重。
**笔记本：**
1. 问题：Qwen3-0.6B 上的 GRPO 是否解开未见过的算术模板，一种聚合选择如何改变长度与熵？
2. 模型与数据：7.2 SFT 检查点，全部线性层上 LoRA r=16；`d2l.ArithmeticTasks('mixed')`（2 到 4 个操作数，整数至多 99，精确除法；训练种子 0 带 20,000 项，开发种子 1，评估种子 2026 带 500 项，按种子与按表达式字符串不相交）；$K = 8$，每步 64 个提示，100 步，温度 1，256 个新词元，$\beta = 0$，$\epsilon_{\textrm{clip}} = 0.2$，两个小批量；T1：32 个提示，40 步。臂：A 样本均值除数加标准差归一化（GRPO）与 D 常数除数不加归一化（Dr. GRPO）现场运行；B 与 C（词元均值、带归一化的常数）来自已提交日志。第二个单元在已提交工件上读取从纯文本提示、未经任何 SFT 训练的 Qwen3-1.7B-Base 复现。
3. 核对：`d2l.verifier_tests()` 通过；`d2l.group_advantages` 在 8 个一组、3 次成功时给出 $+\sqrt{5/3} = 1.2910$ 与 $-\sqrt{3/5} = -0.7746$（总体标准差），全相等组上给出精确零；`d2l.ppo_loss` 在 3 回答玩具上复现枚举梯度到 `atol=1e-8`；采样器与训练器在 32 个回答上的对数概率在测得的 bf16 差距之内一致；200 份参考解答上 GSM8K 验证器假阴性为零。
4. 能经受噪声的主张：留出准确率连同 500 道题上的 pass@k 区间升到 SFT 检查点之上；错误回答的平均长度在臂 A 下比臂 D 增长更快，仅当差异超过每臂的两种子范围时才这么说；打乱奖励的对照保持平坦。
5. 复用：`d2l.pass_at_k`、`d2l.extract_answer`（1.4）、带三种模式的 `d2l.ppo_loss`（8.2）、经由 vLLM 或 `d2l.generate` 的 `d2l.sample_responses`。
**图：** `fig_lm_grpo_loop`（采样、验证、归一化、更新，引擎与训练器作为两个框）；`fig_lm_grpo_curves`（图：臂 A 与 D 的准确率、正确与错误回答长度、熵对照步数）。
**重述 / 前向：** `sec_rl_sequences`（带标准化组权重与 k3 惩罚的 GRPO 目标；非对称裁剪带 `subsec_ppo_asymmetric`；GSPO 每个回答裁剪一次的序列比 `eq_seq_ratio`）；`subsec_pg_loss_divisor`（每个回合（episode）除以其自身长度会重加权回合，并可能改变梯度方向）。前向：9.3（同一循环，配冷启动 SFT 与延长的强化学习）。
**练习：** 7 到 9。推导：熵公式与最快坍塌情形；两回答玩具、长度 2 与 6 上每种除数下的期望梯度（样本均值优化每词元奖励；常数除数与真实梯度平行）；标准差权重 $w_K(p)$。测量：故意宽松的检查器（子串匹配）作为训练奖励，由精确检查器评估；训练过程中零方差组的比例。开放：在已提交日志上拟合 sigmoid 缩放形式，并预言两倍预算下的准确率。
**作者笔记：**
- `torch.std` 默认无偏；本章使用总体标准差（二者相差 $\sqrt{K/(K-1)}$），自动评分器夹具使这一选择可观察。组均值把梯度缩小 $(K - 1)/K$；留一法去掉它。
- 验证器错误就是优化目标：先跑测试表；行包括 `\boxed{12.0}`、`\boxed{\frac{24}{2}}`、`1,000`、两个框住的值、骑墙（hedge）的 `\boxed{12 or 13}`、unicode 减号、框后文本、推理中引用的框住值，以及框前截断。格式奖励默认关闭。
- 丢弃零方差组（DAPO 的动态采样）会改变提示分布；打开时要说明。校准任务剖面，使初始通过率落在 0.2 与 0.6 之间，否则大多数组不携带信号（回退：用 16 样本探针过滤提示）。
- 参考实现：TRL `GRPOTrainer`（生成数、`epsilon`、`epsilon_high`、`beta`、损失类型、截断补全掩码（mask）、`use_vllm` 共置或服务器模式；作者把已安装版本的选项名列表格）以及 verl 的优势估计量与损失聚合选项；在臂 A 与 D 上比较诊断面板，而不是最终准确率。
- 1.7B-Base 复现（R1-Zero 风格，无对话模板）是已提交的 T2 工件（`lm-grpo-qwen3-1p7b-base`），9.3 与 9.6 复用；LoRA r=16 使它在 vLLM `gpu_memory_utilization` 约 0.4 时保持在 38 GiB 之下（完整 AdamW 仅状态就要 27.5 GB）。
- 不要重教：clip-higher、GSPO 的序列比与 Dr. GRPO 的除数在 `sec_rl_sequences`；除数比较在 `subsec_pg_loss_divisor`；留一法在 `sec_baselines`。此处新的：真实模型上的 GRPO、稳健验证、超长过滤、CISPO、熵坍塌、强化学习缩放。
- 硬件：T1 在 15 GiB 下需要 vLLM 做采样（Hugging Face `generate` 是 128 词元下的慢回退）；32 个提示乘 8 个样本、512 词元的 Qwen3-0.6B 键值缓存（key–value cache, KV cache）与同一槽位里的 LoRA 训练器一起能放下。
- 蓝图细节：ch08 §8.5（四臂设计、D1 的归一化偏差代数及其枚举核对、D3 关于路由噪声下的序列级比率、`tab_lm_grpo_recipes`、`tab_lm_verifier_tests`）。Qwen3-30B-A3B 上的可选 T3 练习（序列比对混合专家（mixture of experts, MoE）路由噪声要紧之处）保持为练习。
**来源：**
- 论文：[DeepSeekMath](https://arxiv.org/abs/2402.03300)（在数学上引入 GRPO）；[Understanding R1-Zero-Like Training](https://arxiv.org/abs/2503.20783)（Dr. GRPO 对除数与归一化的分析）；[DAPO](https://arxiv.org/abs/2503.14476)（clip-higher、动态采样、词元级损失、超长过滤）；[Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)（序列级比率）；[MiniMax-M1](https://arxiv.org/abs/2506.13585)（CISPO）；[The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models](https://arxiv.org/abs/2505.22617)（熵变的协方差形式）；[The Art of Scaling Reinforcement Learning Compute for LLMs](https://arxiv.org/abs/2510.13786)（sigmoid 缩放形式）；[Back to Basics](https://arxiv.org/abs/2402.14740)（带留一法的 REINFORCE 作为无评论家（critic）替代）。
- 代码与文档：[TRL GRPO trainer](https://huggingface.co/docs/trl/grpo_trainer)（预言机的选项名）；[verl](https://github.com/verl-project/verl)（作为配置的优势估计量与损失聚合）；[GSM8K](https://huggingface.co/datasets/openai/gsm8k)（自然语言评估集）。
- 课程、教程与博客：[CS336 assignment 5](https://github.com/stanford-cs336/assignment5-alignment)（数学上的 GRPO 作为评分作业）；[LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)（为何低秩对强化学习更新足够）；[RLHF Book, verifiable rewards](https://rlhfbook.com/)（RLVR 的词汇）。
-->
