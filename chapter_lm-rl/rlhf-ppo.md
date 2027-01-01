# 语言模型规模的基于人类反馈的强化学习与近端策略优化（RLHF with PPO at Language-Model Scale）
:label:`sec_lm_rlhf_ppo`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“8.2 RLHF with PPO at Language-Model Scale · T2”）。
蓝图：docs/llm/blueprints/ch08_rl.md section 8.2。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 四个模型（model）共享图形处理器（graphics processing unit, GPU），折进奖励（reward）的逐词元（token）KL 惩罚把策略（policy）留在参考附近，而近端策略优化（proximal policy optimization, PPO）的裁剪比率把每次更新保持得很小。
**开篇：** 读者在 `sec_ppo` 里的 PPO 只有一个网络，以及一个返回状态（state）的仿真器。这里环境（environment）就是模型本身（下一状态是上下文（context）加上词元），奖励在回答末尾从 8.1 的头到达一次，而 0.6B 模型的四份副本——演员（actor）、评论家（critic）、参考与奖励——必须连同它们的激活一起放进一块 GPU。悬而未决的问题是奖励模型（reward model）能否整个跳过，8.3 来回答。
**要教的内容：**
- 四个角色，各自需要什么（梯度（gradient）、优化器（optimizer）状态、仅前向），以及随之而来的内存账本：按每参数 16 字节，0.6B 的演员与评论家各约 9.5 GB，冻结的参考与奖励各约 1.2 GB；用 LoRA 时，参考是同一套权重（weight）、适配器（adapter）关闭，评论家是演员隐藏状态（hidden state）上的价值头。
- 逐词元奖励：每个词元上的 $-\beta(\log \pi_{\theta_{\textrm{old}}} - \log \pi_{\textrm{ref}})$，以及最后一个回答词元上的奖励模型得分（score），截断回答得到固定惩罚；带掩码（mask）的回答上的广义优势估计（generalized advantage estimation, GAE）；优势（advantage）的白化（对有效词元取总体标准差，从不对填充取）。
- k1、k2 与 k3 作为 KL 值及其梯度的估计量：k1 对值无偏但期望梯度为零，k3 对值无偏且其梯度是前向散度的梯度，k2 的梯度是反向散度的梯度；各自属于何处（奖励里或损失（loss）里）。
- 改变结果的实现细节，作为一张表：每个角色关闭暂退法（dropout）、带显式位置的左填充、价值头初始化、价值裁剪、四个小批量（minibatch）上的一轮或两轮 PPO、fp32 log-softmax、EOS 惩罚。
**推导：** 在两词元词表上 k1 与 k3 的偏差与方差，比率 $\pi_{\textrm{ref}} / \pi_\theta$ 在一个词元上为 $1/2$、在另一个上为 $2$，且 $\pi_\theta = (2/3, 1/3)$：两个估计量的均值都等于 KL，$\tfrac{2}{3}\log 2 - \tfrac{1}{3}\log 2 \approx 0.231$，k1 取值 $\pm \log 2$，标准差 $\approx 0.65$，k3 取值 $\log 2 - 1/2 \approx 0.19$ 与 $1 - \log 2 \approx 0.31$，标准差 $\approx 0.05$；在样本固定时求导，k1 的期望梯度为零，k3 的等于 $D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi_\theta)$ 的梯度。笔记本在 float64 下于 5 结局分类分布上把四项事实核对到 `1e-9`，并用两个高斯做蒙特卡洛（$2 \cdot 10^6$ 个样本）。
**笔记本：**
1. 问题：代码算出的优势是否等于手算的，每个角色在秒与字节上各花多少？
2. 模型与数据：7.2 SFT 检查点（checkpoint）上的 PPO，配 8.1 的奖励头；提示来自 UltraFeedback `train_prefs`，与奖励模型的训练提示不相交；T2：全部线性层上 LoRA r=32，200 步、每步 64 个提示、256 个新词元，四个小批量上两轮 PPO，$\gamma = 1$，$\lambda = 0.95$，$\epsilon_{\textrm{clip}} = 0.2$，$\beta \in \{0, 0.05\}$；T1：60 步、每步 16 个提示、192 个新词元，一对 $\beta$，三个随机种子。
3. 核对：三个词元的夹具，$V = (0.5, 0.4, 0.3)$，对数比 $(0.2, -0.1, 0.3)$，$R = 1$，$\beta = 0.1$，$\lambda = 0.95$，给出优势 $(0.399175, 0.5465, 0.67)$ 与回报（return）$(0.899175, 0.9465, 0.97)$，等于 `1e-6`；把同一夹具填充到长度 8，优势不变，填充上放精确零；第一个小批量上每个比率在暂退法关闭时等于 1，到 `1e-4`。
4. 能经受噪声的主张：`d2l.rlhf_memory` 给出的逐角色内存与 `torch.cuda.max_memory_allocated` 在 10% 之内相符，`d2l.PhaseTimer` 给出的逐阶段秒数把生成排在第一；两个 $\beta$ 臂的代理奖励都上升，最后一步两臂之差连同 200 个留出提示上的配对区间一并报告。
5. 复用：`sec_ppo` 的 `d2l.ppo_epochs` 作为表格问题上裁剪目标的预言机；`d2l.token_logprobs`、`d2l.lora_disabled`、`d2l.paired_bootstrap`。
**图：** `fig_lm_ppo_roles`（四个模型以及它们之间流动的张量，带字节）；`fig_lm_ppo_curves`（图：两个 $\beta$ 下代理奖励、采样 KL 与回答长度对照步数）。
**重述 / 前向：** `sec_ppo`（裁剪替代目标相对采样策略限制每次更新；`eq_ppo_clip`）；`sec_actorcritic`（GAE 作为 TD 误差上的反向扫描；`eq_gae_deltas`）；`ex_rl-sequences-kl-loss`（验证器（verifier）任务上作为损失比较的 k1、k2、k3）。前向：8.5（生成何时移到引擎）。
**练习：** 6 到 8。推导：两词元情形下 k1、k2 与 k3 的均值与方差；各自的期望梯度。测量：白化对奖励曲线的影响；自适应 KL 控制器对照固定 $\beta$。开放：同一提示上带留一基线（baseline）的无评论家 PPO，作为通向 8.4 的桥。
**作者笔记：**
- k3 陷阱：把 k3 放进损失并以为它在正则化反向 KL。它的值估计 $D_{\textrm{KL}}(\pi_\theta \Vert \pi_{\textrm{ref}})$，但其梯度是前向散度的（本书在 `sec_rl_sequences` 陈述这一点，并引用 Tang 与 Munos）；笔记本在分类核对上展示 0.44 的最大范数差距。
- 参考对数概率必须在第一次更新之后、适配器关闭时计算，不能从已经移动的策略缓存；采样温度必须等于打分温度；白化优势而不是回报，绝不要在单词语批量上用无偏估计量。
- 参考实现：同一记录批量上 OpenRLHF 的 0.6B 配置（fp32 下优势在 `atol=1e-5` 之内，损失在 `rtol=1e-4` 之内）；仅当已安装版本带有 TRL 的 PPO 训练器时才用它（其文档页只存在于 `main`）。
- 不要重教：PPO 的替代目标与信任域（`sec_ppo`）、GAE 的望远镜恒等式（`sec_actorcritic`）、KL 正则化目标（`sec_regularized`、`eq_kl_objective`）、作为损失的 k1、k2、k3 比较（`ex_rl-sequences-kl-loss`）。此处新的：它们作为逐词元与逐序列价值估计量的偏差与方差，以及四角色的内存与时间账本。
- 共享骨干（backbone）的评论家可能使策略变差；蓝图的回退是给评论家单独一套 LoRA。`transformers.generate` 在 T1 很慢；回退是 128 个新词元或 vLLM。
- 蓝图细节：ch08 §8.2（`tab_lm_ppo_details` 及其在 N+ 论文中的来源，0.6B 与 8B、全量与 LoRA 的 `tab_lm_ppo_memory`，带 $\lambda \in \{0, 0.95, 1\}$ 值的可手算夹具）。
- 撰写前未决：内存表里是否保留一行 8B（它只读 `Qwen/Qwen3-8B` 配置，不运行）。
**来源：**
- 论文：[The N+ Implementation Details of RLHF with PPO](https://arxiv.org/abs/2403.17031)（细节表，引自其自身清单）；[OpenRLHF](https://arxiv.org/abs/2405.11143)（作为系统的四角色布局）；[Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)（裁剪目标）；[Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)（奖励里的逐词元 KL 惩罚）。
- 代码与文档：[OpenRLHF repository](https://github.com/OpenRLHF/OpenRLHF)（记录批量比较的参考实现）；[TRL documentation](https://huggingface.co/docs/trl/index)（训练器约定；钉住版本）。
- 课程、教程与博客：[Approximating KL Divergence](http://joschu.net/blog/kl-approx.html)（k1、k2、k3）；[Illustrating RLHF](https://huggingface.co/blog/rlhf)（四模型图景）；[RLHF Book, policy gradients](https://rlhfbook.com/)（实现核对清单）。
-->
