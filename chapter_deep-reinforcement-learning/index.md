# 深度强化学习（Deep Reinforcement Learning）
:label:`chap_deep_rl`

:numref:`chap_reinforcement_learning` 的最后一个智能体（agent），在几十万步之后把摆甩了起来。仿真器让这件事很便宜。一条机械臂会先磨坏，而一个在自己的回答上训练的语言模型（language model），不能在一次更新之后就把每一批回答丢掉。那个智能体要等每一个回合（episode）结束，每个批量（batch）只用一次，也从不限制一次更新把策略（policy）挪多远。一个样本（sample）能教多少，而当我们让它教得更多时，又会出什么错？

有四种想法来回答，每一种都带着自己的误差。智能体可以信任对回合剩余部分的一个学到的估计，而不必干等 :cite:`Samuel.1959,Sutton.1988`；估计年轻时是有偏（biased）的。它可以重加权或回放（replay）一个更旧策略的数据 :cite:`Lin.1992`；数据会过时，目标（target）也会动。它可以按策略行为的变化，给每一次更新加上界 :cite:`Kakade.Langford.2002,Schulman.Wolski.Dhariwal.ea.2017`；这个界限制每一步，并不限制这些步通向哪里。它可以学习环境的一个模型（model），并在其中规划（planning） :cite:`Sutton.1990`，于是继承模型的误差，并且每一步都要计算。合在一起，一个学到的目标、一张跨状态（state）共享的网络，以及另一个策略的数据，可以让价值（value）发散，而一张表从来不会。控制器、游戏玩家，以及后训练（post-training）过的语言模型，都是由这些想法搭成的。

本章分三段展开这些想法。我们从同策略（on-policy）的、以及正则化的策略优化开始：:numref:`sec_actorcritic` 用自举（bootstrapping）的评论家（critic）和多步优势（advantage），取代等完整回合结束；:numref:`sec_ppo` 经由概率比裁剪（clipping），把每一次推演（rollout）复用到若干次有防护的更新上；:numref:`sec_regularized` 在奖励（reward）本身是从比较中拟合出来时，把策略锚定到一个参考分布上。接下来转到异策略（off-policy）回放与规划：:numref:`sec_dqn` 用一份冻结的目标副本和双深度 Q 网络（Double DQN），在回放的转移（transition）上稳住神经 Q 学习（Q-learning）；:numref:`sec_sac` 把一对评论家配上一个最大熵（maximum-entropy）的连续演员（actor），在几千步里把摆甩起来；:numref:`sec_model_based` 从几百步里学到物理，并在模型内部规划。最后，我们研究没有在线探索（exploration）、也没有转移不确定性的设定：:numref:`sec_offline` 从一份固定日志里保守地学习，:numref:`sec_rl_sequences` 则把本章的工具专门用到词元（token）级的语言模型后训练上。

CartPole 沿着环境步这条共用的轴承载离散动作（action）的方法，Pendulum 承载软演员–评论家（soft actor-critic, SAC）和学到的模型，验证器（verifier）任务和两个小网格世界（gridworld）提供精确的闭式（closed-form）核对。所有例子都在 PyTorch 和 JAX 里、以 CPU 上的几分钟跑完。:numref:`fig_rl_roadmap` 与 :numref:`tab_rl_map` 安放这两章的每一种方法，:numref:`sec_deep_rl-further-reading` 综述超出我们范围的扩展，而*语言模型*部分则在大规模上处理基于偏好（preference）的后训练。

```toc
:maxdepth: 2

actor-critic
ppo
regularized
dqn
sac
model-based
offline-rl
rl-sequences
further-reading
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §15]{.kicker}

深度强化学习：样本效率与函数逼近（Deep Reinforcement Learning: Sample Efficiency and Function Approximation）<br>**自举的评论家 · 信任域（trust region） · KL 惩罚 · 回放缓冲区（replay buffer） · 世界模型（world model） · 离线（offline）日志 · 大语言模型（large language model, LLM）后训练**
:::
:::

::: {.slide title="为什么朴素的策略梯度浪费交互（Why Naive Policy Gradients Waste Interactions）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **等完整回合：** 蒙特卡洛（Monte Carlo）回报（return）$\hat{G}_t$ 要等一个回合终止或碰到时限（time limit），学习才会往前走。
- **经验只用一次：** 每一批 $1{,}600$ 个转移只驱动一次梯度（gradient）步，随即丢掉。
- **没有防护的参数步：** 没有东西限制一个有噪声的步把动作概率挪多远，策略有不可逆崩溃的风险。
:::

::: {.col .fig .big}
@fig:ch15-drl-naive-pg-waste
:::
:::
:::

::: {.slide title="从每个样本里多取出些什么的四种机制（Four Mechanisms to Extract More from Every Sample）"}
[核心想法]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 自举一个评论家（§{sec_actorcritic}，§{sec_dqn}–§{num:sec_sac}）：** 替换回合尾部 $\hat{G}_{t+1}$，代价是年轻评论家的偏差 $e(s')$。
- **2. 复用旧转移（§{sec_ppo}，§{sec_dqn}–§{num:sec_offline}）：** 替换新的推演，代价是分布偏移（distribution shift）和移动的目标。
- **3. 限制策略的移动（§{sec_ppo}–§{num:sec_regularized}，§{sec_rl_sequences}）：** 用比率裁剪，或一条拴向 $\pi_{\textrm{ref}}$ 的 KL 绳，约束步子。
- **4. 在世界模型里规划（§{sec_model_based}）：** 用测试时的想象代替真实试探，代价是复合的推演误差。
:::

::: {.col .fig .big}
@fig:ch15-drl-four-mechanisms
:::
:::
:::

::: {.slide title="致命三元组：价值网络何时发散（The Deadly Triad: When Value Networks Diverge）"}
[根本危险]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 自举：** 目标 $y = r + \gamma \hat{V}_w(s')$ 随网络自己的预测一起动。
- **2. 函数逼近（function approximation）：** 共享的参数（parameter）$w$ 把所有状态全局地耦在一起。
- **3. 异策略数据：** 转移来自回放缓冲区或固定日志，而不是当前策略，即便在 Baird 的线性马尔可夫决策过程（Markov decision process, MDP）上也会把 $\|\mathbf{w}\|_\infty$ 推向无穷（§{sec_dqn}）。
:::

::: {.col .fig .big}
@fig:ch15-drl-triad-overview
:::
:::
:::

::: {.slide title="深度强化学习的分类路线图（Taxonomic Roadmap of Deep Reinforcement Learning）"}
[算法地图]{.kicker}

::: {.cols .vc}
::: {.col}
- **两条组织轴：** 第 §{num:chap_reinforcement_learning} 章与第 §{num:chap_deep_rl} 章的每一种方法，都按*它学什么*（策略、动作价值（action-value），或动力学模型（dynamics model））以及*什么数据驱动更新*（同策略、异策略回放，或固定的离线日志）来定位。
- **从左到右：** 我们从严格的同策略推演（§{sec_actorcritic}）走到有界的多轮（epoch）批量复用（§{sec_ppo}）、异策略回放缓冲区（§{sec_dqn}–§{num:sec_model_based}），以及纯粹的离线数据集（§{sec_offline}–§{num:sec_rl_sequences}）。
:::

::: {.col .fig .big}
![](../img/mdl-rl-roadmap.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="贯穿全章的基准与样本效率的收益（Running Benchmarks and Sample-Efficiency Gains）"}
[实验套件]{.kicker}

::: {.cols .vc}
::: {.col}
- **连续的 Pendulum-v1（目标 $\ge -200$）：** 样本代价从约 $300\text{k}$ 步（REINFORCE）降到 $2.4\text{k}$–$11\text{k}$ 步（SAC，§{sec_sac}），以及 $200$–$800$ 步（世界模型的模型预测控制（model predictive control, MPC），§{sec_model_based}）。
- **离散的 CartPole-v1（上限 $500$）：** 多轮的近端策略优化（proximal policy optimization, PPO）（§{sec_ppo}）把单轮更新的样本代价减半（$\gtrsim 50\text{k} \to \sim 25\text{k}$ 步），深度 Q 网络（Deep Q-Network, DQN）（§{sec_dqn}）在约 $40\text{k}$ 步解出。
- **精确的表格与验证器审计：** 对照闭式最优，诊断奖励黑客（reward hacking）（§{sec_regularized}，§{sec_rl_sequences}）和离线过高估计（overestimation）（§{sec_offline}）。
:::

::: {.col .fig .big}
@fig:ch15-drl-benchmark-gains
:::
:::
:::

::: {.slide title="第 §{num:chap_deep_rl} 章路线图：八个核心问题（Chapter §{num:chap_deep_rl} Roadmap: Eight Core Questions）"}
[学习指南]{.kicker}

| 节 | 核心问题 | 核心数学机制 |
| :--- | :--- | :--- |
| **§{sec_actorcritic} 演员–评论家（actor-critic）与广义优势估计（generalized advantage estimation, GAE）** | 策略必须等回合结束吗？ | 时序差分（temporal difference, TD）误差 $\delta_t = r_t + \gamma \hat{V}(s_{t+1}) - \hat{V}(s_t)$，以及反向扫描（backward scan）$\sum_l (\gamma\lambda)^l \delta_{t+l}$ |
| **§{sec_ppo} 信任域与 PPO** | 一个批量能安全地驱动多少次更新？ | 逐步的重要性比率（importance ratio）$\rho_t(\theta)$，以及裁剪后的代理目标（surrogate）$\min(\rho_t \hat{A}_t, \textrm{clip}(\rho_t)\hat{A}_t)$ |
| **§{sec_regularized} KL 正则化的强化学习** | 策略可以离开偏好数据多远？ | 参考倾斜（reference tilt）$\pi^\star(a) \propto \pi_{\textrm{ref}}(a) e^{r(a)/\beta}$，以及软备份（soft backup）$V_\beta = \beta \log \sum_a \pi_{\textrm{ref}} e^{Q_\beta/\beta}$ |
| **§{sec_dqn} 深度 Q 网络** | 网络能从任意转移学到价值吗？ | 均匀的经验回放（experience replay）、冻结的目标网络（target network）$Q_{w^-}$，以及双深度 Q 网络的解耦 |
| **§{sec_sac} 软演员–评论家** | 怎样在 $3{,}000$ 步里学会连续控制？ | 最大熵目标 $-\beta \log \pi$、压缩高斯（squashed Gaussian）的雅可比矩阵（Jacobian）、双评论家 $\min_j Q_j$ |
| **§{sec_model_based} 世界模型与 MPC** | 学到的物理模型能规划一次起摆吗？ | 状态差分回归 $\hat{f}_\phi(s,a)$、热启动（warm start）的随机打靶（random shooting）、策略蒸馏（policy distillation） |
| **§{sec_offline} 离线强化学习** | 不允许新的试探时，能学到什么？ | 经验 MDP 的拼接（stitching），以及悲观惩罚 $-\kappa/\sqrt{n(s,a)}$（CQL / TD3+BC） |
| **§{sec_rl_sequences} 用于序列的强化学习** | 当动作是词元时，什么还留得住？ | 词元信用分解（credit decomposition）、可验证奖励（verifiable reward）、带 $k_3$ KL 损失的 GRPO，以及 DPO |
:::
