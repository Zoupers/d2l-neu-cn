# 强化学习（Reinforcement Learning）
:label:`chap_reinforcement_learning`

本书到目前为止的每一个模型（model），都是在一份静止不动的数据集（dataset）上训练出来的：模型预测了什么，并不会改变接下来到来的是哪一个样例。现在考虑一个正在解答数学题的语言模型（language model）。它写出一千个词元（token）的推理，直到末尾，一个检查器（checker）才说出答案是否正确。没有哪个词元自带标签（label），而每一个词元都会改变模型接下来能写什么。一个在移动小车上平衡一根杆的控制器，处境相同：每一次推动都会改变它下一步必须纠正的角度，唯一的奖励（reward）则是杆保持直立的时间。:numref:`fig_rl_agent_env` 画出决策者，即*智能体*（agent），与它所作用的世界，即*环境*（environment），之间的这个回路。

![智能体与其环境之间的回路。在第 $t$ 步，智能体依照其策略（policy）$\pi$ 选择动作（action）$a_t$（蓝色）；环境由其转移（transition）概率 $P$ 与奖励 $r$ 支配，返回奖励 $r_t$ 与下一状态（state）$s_{t+1}$（橙色）。反复这一交换，产生轨迹（trajectory）$\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$。](../img/mdl-rl-agent-env.svg)
:label:`fig_rl_agent_env`

随之有两个问题：对于迟到才到达的奖励，哪些决策该记功；当没有人示范何者为好时，学习者又如何找到好的决策？规则已知时，Richard Bellman 在 1950 年代回答了第一个问题：用尚未来到的奖励为每个状态打分，把长视界（horizon）变成一串一步前瞻（lookahead） :cite:`BellmanDPBook`。1980 年代，Andrew Barto、Richard Sutton 与 Chris Watkins 用试错（trial and error）学到这些分数 :cite:`Barto.Sutton.Anderson.1983,Sutton.1988,Watkins.1989`，Ronald Williams 则表明，如何直接从一次次尝试所挣得的奖励来改进决策规则，即*策略* :cite:`Williams.1992`。因为学习者收集的是自己的数据，它的错误会改变它接下来用以学习的东西；这也说明，当一个模型从不练习从自己的错误中恢复时，为什么单靠模仿（imitation）并不够。

本章分三个阶段推进。首先，我们把马尔可夫决策过程（Markov decision process）形式化（:numref:`sec_mdp`），在规则已知时算出精确的最优策略（:numref:`sec_valueiter`），从采样的转移中学习动作价值（action value）（:numref:`sec_qlearning`），并量化探索（exploration）的遗憾（regret）（:numref:`sec_exploration`）。其次，我们研究在长视界上专家演示（demonstration）所遗漏的东西（:numref:`sec_imitation`），以及物理已知时，连续的动态规划（dynamic programming）经由 LQR、iLQR 与滚动视界的模型预测控制（receding-horizon model predictive control, MPC）会变成什么（:numref:`sec_optimal_control`）。最后，我们经由得分函数梯度（score-function gradient）直接优化策略（:numref:`sec_policygradient`），用基线（baseline）与组相对权重（group-relative weight）降低其方差（variance）（:numref:`sec_baselines`），以神经网络（neural network）代替查找表（lookup table），再勾勒本章与下一章的方法（:numref:`sec_deeprl`）。

所有例子都在 PyTorch 与 JAX 中运行，而且大多数小到足以把每一个估计与精确解核对。:numref:`chap_deep_rl` 继续讨论自举（bootstrapping）的评论家（critic）、经验回放（experience replay）、学到的动力学（dynamics）模型，以及固定的离线（offline）数据集；语言模型部分则更深入地处理基于偏好（preference）的后训练（post-training）。

```toc
:maxdepth: 2

mdp
value-iter
qlearning
exploration
imitation
optimal-control
policy-gradient
baselines
deep-rl
```

## 资源与延伸阅读（Resources and Further Reading） {.unnumbered}

下列可免费获得的资源提供理论论述、课程、实现与实证指导。

**教科书**

- Sutton 与 Barto，《强化学习导论》（*Reinforcement Learning: An Introduction*） :cite:`Sutton.Barto.2018` 全面介绍价值方法、策略方法、规划（planning）与函数逼近（function approximation）。Sutton 与 Barto 因对强化学习的奠基性贡献而获得 2024 年图灵奖。
- Szepesvári，《强化学习算法》（*Algorithms for Reinforcement Learning*） :cite:`Szepesvari.2010` 在不到一百页里陈述本章的算法及其保证。
- Bertsekas，《强化学习教程》（*A Course in Reinforcement Learning*） :cite:`Bertsekas.2025` 从最优控制（optimal control）与动态规划的视角展开强化学习。
- Agarwal、Jiang、Kakade 与 Sun，《强化学习：理论与算法》（*Reinforcement Learning: Theory and Algorithms*） :cite:`Agarwal.Jiang.Kakade.ea.2019` 提供本章只作定性陈述的样本复杂度（sample complexity）速率。
- Lattimore 与 Szepesvári，《赌博机算法》（*Bandit Algorithms*） :cite:`Lattimore.Szepesvari.2020` 是 :numref:`sec_exploration` 背后的完整理论。
- 关于 :numref:`sec_optimal_control`，:citet:`Kalman.1960` 与 :citet:`Anderson.Moore.2007` 建立 LQR，微分动态规划（Differential Dynamic Programming） :cite:`Mayne.1966` 与迭代 LQR :cite:`Li.Todorov.2004` 把反向的 Riccati 传递推广到非线性的轨迹优化（trajectory optimization），:citet:`Rawlings.Mayne.Diehl.2017` 涵盖有约束的滚动视界模型预测控制，:citet:`Tedrake.2023` 讨论欠驱动机器人学（underactuated robotics）与轨迹优化。

**课程**

- [Berkeley CS285：深度强化学习（Deep Reinforcement Learning）](https://rail.eecs.berkeley.edu/deeprlcourse/) 在研究生层面上涵盖策略梯度（policy gradient）、价值方法、基于模型的（model-based）学习，以及离线强化学习（offline reinforcement learning）。
- [Stanford CS234：强化学习](https://web.stanford.edu/class/cs234/) 是范围上最接近本章的课程：基础、探索，以及带有保证的策略梯度。
- [Stanford CS224R：深度强化学习](https://cs224r.stanford.edu/) 涵盖实践，以及其中包含的模仿方法与离线方法。
- [CMU 10-703：深度强化学习与控制](https://cmudeeprl.github.io/703website/) 把算法与控制及物理具身（physical embodiment）配对。
- [MIT 6.7920：强化学习：基础与方法](https://web.mit.edu/6.7920/www/) 展开 :numref:`sec_valueiter` 所引入的动态规划理论。

**带注释的实现**

- [CleanRL](https://github.com/vwxyzjn/cleanrl) :cite:`Huang.Dossa.Ye.ea.2022` 为 :numref:`sec_deeprl` 之后讨论的各主要深度强化学习算法提供单文件的、经过基准（benchmark）测试的实现。
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) :cite:`Raffin.Hill.Gleave.ea.2021` 为同样的算法提供库实现，其配套的模型库里有调好的超参数（hyperparameter）。
- [Gymnasium](https://gymnasium.farama.org/) :cite:`Towers.Kwiatkowski.Terry.ea.2024` 记录这几章通篇使用的环境接口。

**实证实践**

- [Spinning Up in Deep RL](https://spinningup.openai.com/) :cite:`Achiam.2018` 是一份从得分函数到 SAC 的简短教程，写来便是要放在正在运行的代码旁边读。
- [近端策略优化的 37 个实现细节（The 37 Implementation Details of Proximal Policy Optimization）](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) :cite:`Huang.Dossa.Raffin.ea.2022` 记录算法描述里省去的实现选择如何影响近端策略优化（proximal policy optimization, PPO）的性能与可复现性。

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §14]{.kicker}

强化学习的基础（Foundations of Reinforcement Learning）<br>**马尔可夫决策过程 · 动态规划 · 时序差分（temporal difference）· 探索 · 模仿 · 最优控制 · 策略梯度 · 方差缩减**
:::
:::

::: {.slide title="决策会改变学习者接下来看到的数据（Acting Changes Which Data the Learner Sees Next）"}
[序贯决策回路]{.kicker}

在监督学习（supervised learning）里，数据集静止不动，而序贯智能体的决策会改变未来的状态，并决定接下来到达的是哪一份数据：

::: {.cols .vc}
::: {.col}
- **策略 $\pi(a_t \mid s_t)$：** 把当前状态 $s_t$ 映射为动作 $a_t$（例如电机力矩、网格上的一步，或生成的词元）。
- **环境动力学 $P(s_{t+1} \mid s_t, a_t)$：** 随机地演化状态，并发出一个标量奖励 $r_t$。
- **闭环反馈（closed-loop feedback）：** 重复这一交互，生成轨迹 $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$，其分布依赖于 $\pi$。
:::

::: {.col .fig}
![](../img/mdl-rl-agent-env.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="延迟的信用分配与试错搜索（Delayed Credit Assignment and Trial-and-Error Search）"}
[两个核心挑战]{.kicker}

::: {.cols .vc}
::: {.col}
$$R(\tau) = \sum_{t=0}^{\infty} \gamma^t r_t, \qquad \gamma \in [0, 1)$$

- **时间上的信用分配：** 奖励只在一次很长的展开（rollout）末尾到达时，更早的哪些决策该记功，哪些该受过？
- **Bellman 原理（1957）：** 用期望的折扣回报（discounted return）为每个状态打分，把视界为 $1/(1-\gamma)$ 的问题变成一步前瞻。
- **没有教师的探索：** 在利用（exploitation）高价值动作与探索不确定的动作之间取得平衡。
:::

::: {.col .fig}
@fig:ch14-rl-delayed-credit
:::
:::
:::

::: {.slide title="基准 1：打滑的冰颠覆最短路的逻辑（Benchmark 1: Slippery Ice Reverses Shortest-Path Logic）"}
[表格式 MDP 基准]{.kicker}

我们的第一个贯穿始终的基准是 $4 \times 4$ 的 `FrozenLake-v1`，小到可以求到机器精度，其随机性又足以击败天真的贪心（greedy）启发式（heuristic）：

::: {.cols .vc}
::: {.col}
- **打滑的转移核（transition kernel）：** 每条指令以概率 $1/3$ 沿意图方向移动，并以概率 $1/3$ 向每一侧垂直打滑。
- **最短路与顾及打滑的最优：** 沿着平静冰（calm ice）上 6 步的最短路走，只有 **$4.5\%$** 的回合（episode）成功，因为打滑会掉进相邻的洞。
- **最小化风险的控制：** 最优策略 $\pi^*$ 在 **$73.0\%$** 的回合到达终点（goal）——在四个格子里*背离*终点，以降低掉进洞里的风险。
:::

::: {.col .fig}
![](../img/mdl-rl-gridworld.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="基准 2：把语言生成看成验证器 MDP（Benchmark 2: Language Generation as a Verifier MDP）"}
[语言模型后训练基准]{.kicker}

::: {.cols .vc}
::: {.col}
- **坍缩成一步的视角：** 词元确定性地拼接，终止奖励 $r(x, y) \in \{0, 1\}$，于是整段回答（response）$y$ 在提示（prompt）$x$ 处充当一个动作。
- **参考与上限：** 均匀 softmax 参考策略（reference policy）有 $6.2\%$ 的时候通过（在 `2+2` 与 `3*4` 上约为 $1/8$，在无解的 `8*8` 与 `9*9` 上为 $0$），上限是 $50\%$。
- **奖励黑客（reward hacking）的危险：** 第九个候选是骑墙回答（hedge）（*"4, 12, 64 or 81"*）；精确的检查器打 $0$ 分，而宽松的子串检查器在每一个提示上都付出 $1.0$。
:::

::: {.col .fig .big}
@fig:ch14-rl-verifier-benchmark
:::
:::
:::

::: {.slide title="第 §{num:chap_reinforcement_learning} 章路线图：从精确的表到神经评论家（Chapter §{num:chap_reinforcement_learning} Roadmap: From Exact Tables to Neural Critics）"}
[架构与算法的推进]{.kicker}

::: {.cols .vc}
::: {.col}
- **从已知物理到未知物理（§§{sec_mdp}–§{num:sec_exploration}）：** 建立 MDP，求解 Bellman 压缩（contraction）扫描（sweep），从单个样本学习 $Q^*$，并经由 UCB 与 Thompson 采样为探索遗憾定界。
- **演示与连续物理（§§{sec_imitation}–§{num:sec_optimal_control}）：** 诊断 $O(\varepsilon T^2)$ 的克隆偏移（cloning shift）（DAgger），并经由 Riccati LQR、iLQR 与滚动视界 MPC 求解连续的线性与非线性控制。
- **策略梯度与神经评论家（§§{sec_policygradient}–§{num:sec_deeprl}）：** 经由 REINFORCE、基线、RLOO、GRPO 与 `tanh` 多层感知机（multilayer perceptron, MLP）评论家，对随机（stochastic）策略求导。
:::

::: {.col .fig .big}
@fig:ch14-rl-chapter-roadmap
:::
:::
:::

::: {.slide title="概念检查：框定序贯决策问题（Concept Check: Framing Sequential Decision Problems）"}
[检查你的理解]{.kicker}

在深入 §{sec_mdp} 之前，先完成下面三道基础题：

1. **信用分配与折扣：** 哪一个折扣因子（discount factor）$\gamma$ 给出 $50$ 步的有效规划视界 $1/(1-\gamma)$，而 $50$ 步之外的奖励得到多少权重？
2. **随机控制：** 在打滑的 FrozenLake 的格子 9（洞 5 正在其正上方），为什么最优策略下令*下*，即便*下*三次里有两次会侧向滑出？
3. **奖励设定：** 为什么一个检查真实答案是否作为子串出现的宽松验证器，会在这个有 4 个提示的算术任务上失败？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 令 $1/(1-\gamma) = 50$ 得到 $\gamma = 0.98$，而距今一个视界的奖励，其权重为 $0.98^{50} \approx e^{-1} \approx 0.368$。
2. 从格子 9 下令*左*、*右*或*上*，会以概率 $1/3$ 滑进洞 5，而*下*的一步掉洞风险为 $0$，并落在安全格子 8、13 或 10 上。
3. 优化器利用这一设定，在每一个提示上都输出骑墙回答 *"one of 4, 12, 64 or 81"*，不必解开算术便挣得 $1.0$。
:::
:::
