# 动态规划（Dynamic Programming）
:label:`sec_valueiter`

上一节把冰湖写成两个数组和一个折扣（discount），并留下一个问题。在格子 9，*下*是唯一不会把智能体（agent）滑进旁边那个洞的指令，但它三次里有两次把智能体侧向滑出。这份安全是否值得所损失的那些步？在平静的冰（calm ice）上本没有什么可决定的：到终点（goal）的最短路要六步，顺着它走就是最好的。在打滑的冰（slippery ice）上，最短路擦着那些洞走过，而一条多赢得一格的指令，一旦打滑，就可能结束这个回合（episode）。哪条指令最好，不能从下一格读出来。它取决于，如果智能体此后继续好好行动，它从自己可能落入的每一个格子还能期望到多少奖励（reward）。

Richard Bellman 在 1950 年代研究了这种多阶段的决策，并发现这个分数，即一个状态（state）的*价值*（value），满足一个局部的方程 :cite:`BellmanDPBook`。一个格子的价值是一步移动的奖励，加上该移动所通向的那个格子的折扣价值，再对打滑取平均。价值由整个未来来定义，然而每一个价值只与其邻居的价值拴在一起，因此全部价值都可以靠重复一步前瞻（lookahead）一起算出来。Bellman 把这个方法称为*动态规划*。它给出的答案，正是后面各节的学习方法试图逼近的精确答案；而在一个小问题上，这些答案让我们能够检验那些方法。

本节为一个固定的策略（policy）和那个最好的策略定义价值，推导出 Bellman 方程，并说明重复这个前瞻会收敛，同时给出一条说明何时停止的规则。在打滑的冰湖上，它所找到的策略到达终点的频繁程度大约是最短路的十六倍，而且在四个格子里它背离终点走；我们来计算这是为什么。最后我们回到上一节的靠近加成，并计算它对最佳策略做了什么。这里的一切都读取已知的转移表 $P$。

```{.python .input #value-iter-dynamic-programming}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #value-iter-dynamic-programming}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #value-iter-dynamic-programming-1}
%%tab pytorch, jax
import gymnasium as gym
```

## 价值与 Bellman 方程（Values and the Bellman Equations）

### 策略与价值（Policies and Values）

:numref:`sec_mdp` 把任何一条选择动作的规则都称作策略。一般而言，一个*策略* $\pi(a \mid s)$ 是给定状态 $s \in \mathcal{S}$ 时、动作（action）$a \in \mathcal{A}$ 上的一个条件分布：在冰湖的某个格子上，*左*、*下*、*右*与*上*的概率可能是 $(0.4, 0.2, 0.1, 0.3)$。我们把 $s$ 处的整个分布写成 $\pi(\cdot \mid s)$。一个*确定性*（deterministic）策略把全部概率放在一个动作上，我们把它写成 $\pi(s)$。

固定一个策略。从 $s_0$ 出发的智能体抽取 $a_t \sim \pi(\cdot \mid s_t)$，移动到 $s_{t+1} \sim P(\cdot \mid s_t, a_t)$，并收集 :numref:`sec_mdp` 里的折扣回报（return）$\sum_t \gamma^t r(s_t, a_t)$。不同的运行给出不同的轨迹（trajectory），因此我们用平均回报来给初始状态打分，

$$V^\pi(s_0) = \mathbb{E}_{a_t \sim \pi(\cdot \mid s_t),\ s_{t+1} \sim P(\cdot \mid s_t, a_t)} \Big[ \sum_{t=0}^\infty \gamma^t r(s_t, a_t) \Big].$$

这就是 $\pi$ 的*价值函数*（value function）。初始状态是任意的，因此 $V^\pi$ 为每一个状态指定一个数：一个从那里起遵循 $\pi$ 的智能体可以期望收集到的奖励。在冰湖上，唯一的奖励是进入终点的那一份，因此 $V^\pi(s)$ 就是从 $s$ 到达终点的概率，每一次成功都按它进入终点的那一步 $t$ 乘上 $\gamma^t$ 来加权。

格子 9 的问题比较的是一条条指令，而 $V^\pi$ 把它们平均掉了。*动作价值*（action value）把第一个动作钉住，此后再遵循策略：

$$
\begin{aligned}
Q^\pi(s_0, a_0) &= r(s_0, a_0) \\
&\quad + \mathbb{E}_{a_t \sim \pi(\cdot \mid s_t),\ s_{t+1} \sim P(\cdot \mid s_t, a_t)} \Big[ \sum_{t=1}^\infty \gamma^t r(s_t, a_t) \Big].
\end{aligned}
$$

这个和从 $t = 1$ 开始，是因为第一份奖励由 $a_0$ 固定：先按给定的动作走一步，然后永远遵循该策略。把动作价值对策略自己的第一个动作取平均，就回到了价值，

$$V^\pi(s) = \sum_{a \in \mathcal{A}} \pi(a \mid s)\, Q^\pi(s, a) \quad \textrm{for all } s \in \mathcal{S}.$$

因此 $V^\pi(s)$ 是那些数 $Q^\pi(s, \cdot)$ 的一个加权平均，并且永远不超过其中最大的一个：$\max_a Q^\pi(s, a) \geq V^\pi(s)$，等号只在策略把全部概率放在达到该最大值的那些动作上时才成立。本节的每一次改进，都从这个不等式出发。

### 期望形式（The Expectation Form）

价值由无穷和来定义，但马尔可夫性质（Markov property）把每一个价值拴到它的邻居上。在第一次转移（transition）之后把一条轨迹切开。前一部分包含动作 $a_0$、奖励 $r(s_0, a_0)$ 以及下一状态 $s_1$；其余部分是一条从 $s_1$ 开始的轨迹。由马尔可夫性质，其余部分的期望回报只通过 $s_1$ 依赖于过去，并且它等于 $V^\pi(s_1)$。因此 $s_0$ 处的价值，就是期望的即时奖励（immediate reward），加上下一状态的折扣期望价值：

$$V^\pi(s_0) = \mathbb{E}_{a_0 \sim \pi(\cdot \mid s_0)} \Big[ r(s_0, a_0) + \gamma\ \mathbb{E}_{s_1 \sim P(\cdot \mid s_0, a_0)} \Big[ V^\pi(s_1) \Big] \Big].$$
:eqlabel:`eq_dynamic_programming`

外层期望对策略所选择的 $a_0$ 取平均；内层期望则对给定该动作时、环境（environment）的下一状态 $s_1$ 取平均。当状态空间与动作空间有限时，这些期望就是和：

$$
\begin{aligned}
V^\pi(s) &= \sum_{a \in \mathcal{A}} \pi(a \mid s) \Big[ r(s, a) + \gamma\ \sum_{s' \in \mathcal{S}} P(s' \mid s, a) V^\pi(s') \Big], \\
&\quad \textrm{for all } s \in \mathcal{S}.
\end{aligned}
$$
:eqlabel:`eq_dynamic_programming_val`

再对第一个动作取条件，就得到动作价值的对应方程：

$$
\begin{aligned}
Q^\pi(s, a) &= r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a) \sum_{a' \in \mathcal{A}} \pi(a' \mid s')\ Q^\pi(s', a'), \\
&\quad \textrm{for all } s \in \mathcal{S}, a \in \mathcal{A}.
\end{aligned}
$$
:eqlabel:`eq_dynamic_programming_q`

这些就是*Bellman 期望方程*（Bellman expectation equation）。对一个固定的策略，:eqref:`eq_dynamic_programming_val` 是 $|\mathcal{S}|$ 个未知数 $V^\pi(s)$ 的 $|\mathcal{S}|$ 个线性方程：无穷视界（horizon）已经消失进这个递推之中。

冰湖的一个格子说明，这是怎样的一个方程组。取一个在格子 14——终点旁边——下令*下*的策略。*下*撞上底墙，把智能体留在格子 14，而两次打滑把它向左带到格子 13，或向右带进支付 1 的终点。每一种结果的概率都是 $1/3$，而终点作为一个终止（terminal）状态，其价值为零，因此格子 14 处的 :eqref:`eq_dynamic_programming_val` 写成

$$V^\pi(14) = \frac{1}{3} + \frac{\gamma}{3} \big[ V^\pi(13) + V^\pi(14) \big].$$

未知数 $V^\pi(14)$ 出现在两边，因为一次打滑可以把智能体留在原地，而 $V^\pi(13)$ 反过来又依赖于它自己的邻居，格子 14 也在其中。在一棵博弈树里，价值可以从叶子填回到根，一次填一个。打滑的冰湖却有环，它的方程必须一起解：或者作为一个线性系统，或者从一个猜测出发、把右端一遍遍施加。两种做法都出现在下面。

上面的每一个右端，都对一个状态–动作对计算同一个括号：即时奖励，加上下一状态的折扣期望价值。这个一步前瞻称为一次*备份*（backup），因为它把价值从后继带回到当前状态。在 :numref:`sec_mdp` 里 `TabularMDP` 的数组上，所有状态–动作对的备份是一次矩阵乘积，它把 `P[s, a, s']` 的最后一轴对着一个价值向量 `V` 作收缩。我们把它作为方法 `backup` 加到这个类上，返回按 $(s, a)$ 索引的括号数组：

```{.python .input #value-iter-the-expectation-form}
%%tab pytorch, jax
@d2l.add_to_class(d2l.TabularMDP)  #@save
def backup(self, V):
    """Q(s, a) = r(s, a) + gamma * sum_{s'} P(s'|s, a) V(s') for every
    state-action pair: the bracket of the Bellman equations."""
    return self.r + self.gamma * self.P @ V
```

### 最优方程（The Optimality Equation）
:label:`subsec_vi_optimality`

一个*最优*策略把价值最大化。原则上，最好的策略可以依赖于初始状态，可以查看回合的整段历史，也可以随机化。对一个带折扣的有限 MDP，这些都不需要，正如 :numref:`sec_mdp` 所说的那样：

**命题（存在一个一致最优（uniformly optimal）的策略）。** *在折扣满足 $0 \leq \gamma < 1$ 的有限 MDP 中，存在一个确定性的、平稳（stationary）的策略 $\pi^*$，它在每一个状态上同时最优：对所有 $s \in \mathcal{S}$ 以及所有策略 $\pi$，包括随机（stochastic）策略和依赖于历史的策略，都有 $V^{\pi^*}(s) \geq V^\pi(s)$* :cite:`Puterman.1994`。

一个依赖于历史的策略，其价值由同一个期望回报来定义。我们写 $V^* \equiv V^{\pi^*}$、$Q^* \equiv Q^{\pi^*}$，并问 $V^*$ 满足哪一个方程。两次比较给出答案。首先，$\pi^*$ 的期望方程说，$V^*(s)$ 等于动作 $a = \pi^*(s)$ 的那个括号 $r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V^*(s')$，因此 $V^*(s)$ 不能超过最大的括号。其次，一个在 $s$ 处一次性采取某个动作 $a$、此后遵循 $\pi^*$ 的策略，其价值等于 $a$ 的括号；由上述命题，没有任何策略能胜过 $\pi^*$，因此没有任何括号超过 $V^*(s)$。合在一起，这两次比较说明 $V^*(s)$ 就是那个最大的括号：

$$
\begin{aligned}
V^*(s) &= \max_{a \in \mathcal{A}} \Big[ r(s, a) + \gamma\ \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\ V^*(s') \Big], \\
&\quad \textrm{for all } s \in \mathcal{S}.
\end{aligned}
$$
:eqlabel:`eq_bellman_optimality`

这就是*Bellman 最优方程*（Bellman optimality equation） :cite:`BellmanDPPaper,BellmanDPBook`。用话来说，最优玩法之下一个状态的价值，就是最好的第一步的价值，再加上从该步所通向的任何地方继续最优地玩。与期望形式不同，这个方程并不提到任何策略：它是关于未知表 $V^*$ 的一个方程，并且因为那个最大值而是非线性的。第一次比较还表明，动作 $\pi^*(s)$ 达到这个最大值。因此给定 $V^*$，一个最优动作可以由借助模型做的一次前瞻找到：

$$\pi^*(s) = \underset{a \in \mathcal{A}}{\mathrm{argmax}} \Big[ r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\ V^*(s') \Big].$$
:eqlabel:`eq_optimal_policy`

:eqref:`eq_bellman_optimality` 的动作价值版本，是把 $V^*(s') = \max_{a'} Q^*(s', a')$ 代进括号得到的：

$$Q^*(s, a) = r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a) \max_{a' \in \mathcal{A}} Q^*(s', a').$$
:eqlabel:`eq_bellman_optimality_q`

两种形式的差别在于，提取最优动作时各自需要什么。从 $Q^*$ 出发，最优动作是 $\pi^*(s) = \mathrm{argmax}_a Q^*(s, a)$，并不需要模型；而经由 :eqref:`eq_optimal_policy` 从 $V^*$ 提取，则需要 $P$ 与 $r$。模型一旦未知，这个差别就变得要紧。当模型已知时，:eqref:`eq_optimal_policy` 的一步前瞻也可以延伸到许多步。下棋的程序向前搜索许多步，以游戏规则作为模型 :cite:`Silver.Hubert.Schrittwieser.ea.2018`，或者以它们学到的一个模型作为模型 :cite:`Schrittwieser.Antonoglou.Hubert.ea.2020`。

### 备份图（Backup Diagrams）

这四个方程共享同一个结构：根处的价值，由它下面一步的那些价值组装而成。:numref:`fig_rl_backups` 把它们并排画了出来。最后一幅图表示一个没有模型的学习者必须做的事：它不能对环境的各个下一状态取平均，于是它使用自己所观测到的那一次转移。

![备份图。空心圆是状态，实心点是状态–动作对，每一幅图都表示根处的价值如何由它下面一步的价值组装而成。从左到右：(a) 价值函数对策略的动作以及环境的下一状态取平均；(b) 动作价值函数钉住第一个动作，此后再取平均；(c) 最优算子把对动作的平均换成一个最大值，画成那段弧；(d) 一次采样的备份无法取环境的平均，于是它使用所观测到的单次转移，以蓝色画出，并在下一状态保留那个最大值。](../img/mdl-rl-backups.svg)
:label:`fig_rl_backups`

## 价值迭代（Value Iteration）
:label:`subsec_vi_value_iteration`

我们把 :numref:`sec_mdp` 的打滑冰湖装成一个 $\gamma = 0.95$ 的 `TabularMDP`，并给每个动作配上一个箭头字形，供打印之用：

```{.python .input #value-iter-three-algorithms}
%%tab pytorch, jax
gamma = 0.95
ARROWS = '<v>^'                    # left, down, right, up: actions 0 to 3
env = gym.make('FrozenLake-v1', is_slippery=True)
mdp = d2l.TabularMDP.from_gym(env, gamma)
```

### 算法（The Algorithm）

最优方程只是隐式地定义了 $V^*$。要计算它，把 :eqref:`eq_bellman_optimality` 的右端读成一个映射：*Bellman 最优算子*（Bellman optimality operator）$\mathcal{T}$ 取任意一张表 $V: \mathcal{S} \to \mathbb{R}$，并返回由最佳括号组成的那张表，

$$(\mathcal{T}V)(s) = \max_{a \in \mathcal{A}} \Big[ r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\ V(s') \Big].$$
:eqlabel:`eq_bellman_operator`

最优方程说的是 $V^* = \mathcal{T}V^*$：最优价值函数是 $\mathcal{T}$ 的一个*不动点*（fixed point）。寻找不动点最简单的办法，就是把这个映射反复施加。从 $V_0 = 0$ 出发，并作扫描（sweep）

$$
\begin{aligned}
V_{k+1}(s) &= \max_{a \in \mathcal{A}} \Big[ r(s, a) + \gamma\ \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\ V_k(s') \Big], \\
&\quad \textrm{for all } s \in \mathcal{S},
\end{aligned}
$$
:eqlabel:`eq_value_iteration`

也就是 $V_{k+1} = \mathcal{T}V_k$。这就是*价值迭代*（value iteration） :cite:`BellmanDPBook`。每一次扫描对每个状态–动作对做一次备份，并在每个状态上保留最好的那一次。在代码里这次扫描只有一行，因为 `backup` 一次就把所有括号算了出来。这个函数返回每一次迭代，好让我们看着这些价值如何移动：

```{.python .input #value-iter-value-iteration-1}
%%tab pytorch, jax
def value_iteration(mdp, num_iters):  #@save
    """Sweep V <- max_a backup(V); return the whole history of iterates."""
    V, history = np.zeros(mdp.num_states), []
    for _ in range(num_iters):
        V = mdp.backup(V).max(axis=1)
        history.append(V)
    return np.array(history)
```

这些迭代并不只是通往 $V^*$ 路上的踏脚石。每一次迭代都回答它自己的一个问题。假设智能体只剩下 $k$ 步可以行动，而此后什么也不再支付。一步都不剩时，它什么也收集不到，这就是 $V_0 = 0$。只剩一步时，它至多能做的就是最大的那份期望即时奖励 $\mathcal{T}V_0$，而由归纳，$V_k = \mathcal{T}V_{k-1}$ 就是 $k$ 步之上最好的期望回报。这就是*有限视界*（finite-horizon）的动态规划。一个在 $H$ 步之后结束的问题，要从它的尽头往回解：若 $V_t$ 表示从第 $t$ 步起的最佳回报，则 $V_H = 0$，或者等于所支付的那份终止奖励，并且 $V_t = \mathcal{T}V_{t+1}$。相对于平稳的情形，有一件事变了。价值既依赖于时间，也依赖于状态，最好的动作也是如此：一条在长期里最优的安全绕路，当剩下的步数很少时，可能并不值得走。:numref:`sec_optimal_control` 就是以这种向后的形式来解它的控制问题的。

### 平静的冰（Calm Ice）

最小的情形是没有打滑的冰湖，每一条指令都做它所宣称的那件事。终点的奖励是在进入终点的那次移动上支付的，因此离终点一步之遥的格子，其价值为 1。离终点两步的格子，其价值为 $\gamma$，因为它最好的一步会在再走一步之后到达一个价值为 1 的格子。一般地，一个其绕洞最短路线要走 $j$ 步的格子，价值为 $V^*(s) = \gamma^{j-1}$。从 $V_0 = 0$ 出发的价值迭代，一次找出一个环上的这些价值。第 $k$ 次扫描之后，距终点不超过 $k$ 步的格子有了非零的价值，而且每一个都已经是最终值，其余的仍然是零。:numref:`fig_rl_value_wavefront` 展示前六次扫描。

![平静的 FrozenLake 上的价值迭代，其价值有闭式。第 $k$ 次扫描到达距终点不超过 $k$ 步的那些格子，橙色轮廓标出新到达的格子，而一个距终点 $j$ 步的格子，其价值为 $\gamma^{j-1}$。起点格子距终点六步，因此它的估计在前五次扫描里停留在零，并从第六次起等于 $\gamma^5 = 0.774$。](../img/mdl-rl-value-wavefront.svg)
:label:`fig_rl_value_wavefront`

下面这个单元格在平静的冰湖上运行十次扫描，数出每次扫描之后价值非零的格子个数，并按 :eqref:`eq_optimal_policy` 提取贪心（greedy）策略 `shortest`：

```{.python .input #value-iter-what-the-optimal-policy-looks-like-on-ice-4}
%%tab pytorch, jax
calm = d2l.TabularMDP.from_gym(
    gym.make('FrozenLake-v1', is_slippery=False), gamma)
history_calm = value_iteration(calm, num_iters=10)
V_calm = history_calm[-1]
shortest = calm.backup(V_calm).argmax(axis=1)  # ties go to the lower action
print(f'cells with nonzero value after each sweep: '
      f'{(history_calm > 0).sum(axis=1)}')
print(f'V*(s0) on calm ice: {V_calm[0]:.4f};  gamma^5 = {gamma ** 5:.4f}')
```

这个计数按 1、3、5、7、10、11 增长，然后停在 11，也就是除终点以外那些结冰格子的个数。六次扫描之后，每一个价值都已是最终的，而起点格子持有 $\gamma^5 = 0.774$。在平静的冰上，价值迭代就是一个最短路算法：价值从终点出发，每次扫描往回走一步。它的贪心策略 `shortest` 从每一个格子沿着一条最短路线移动。在格子 0 与 9，有两个移动同样短，而 `argmax` 选取其中的第一个，也就是*下*。

打滑改变了一件事。一次打滑可以把智能体带回它刚才所在的格子，也可以把它留在原地，就像上面的格子 14 那样，于是这些价值彼此反馈。这时没有任何有限次数的扫描能够到达它们，而我们必须问：这个迭代究竟会不会收敛，有多快，以及该在何时停下来。

### 经由压缩的收敛（Convergence via Contraction）
:label:`subsec_vi_contraction`

这三个答案都依托 $\mathcal{T}$ 的一个性质：它把任何两张表拉得更近。我们用上确界范数（sup norm）$\|V\|_\infty = \max_{s} |V(s)|$ 来度量两张表之间的距离，也就是任何一个状态上最大的那点不一致。

**命题（Bellman 算子是一个 $\gamma$-压缩（contraction））。** *对任何两张表 $V, V': \mathcal{S} \to \mathbb{R}$，*

$$\|\mathcal{T}V - \mathcal{T}V'\|_\infty \leq \gamma\, \|V - V'\|_\infty.$$

**证明。** 固定 $s$，并把 $(\mathcal{T}V)(s)$ 与 $(\mathcal{T}V')(s)$ 里带括号的那些项写成 $f(a)$ 与 $g(a)$。对每一个 $a$，都有 $|f(a) - g(a)| = \gamma\, |\sum_{s'} P(s' \mid s, a)(V(s') - V'(s'))| \leq \gamma \|V - V'\|_\infty$，因为这些概率非负，并且和为一。两个最大值之差，被它们的输入之间的最大差所界定，$|\max_a f(a) - \max_a g(a)| \leq \max_a |f(a) - g(a)|$，因此对每一个 $s$ 都有 $|(\mathcal{T}V)(s) - (\mathcal{T}V')(s)| \leq \gamma \|V - V'\|_\infty$。$\blacksquare$

于是一次扫描把任何两张表之间最大的不一致至少缩小一个因子 $\gamma$，无论这两张表是什么。把它用到 $V_k$ 与 $V^*$ 上——$\mathcal{T}$ 把 $V^*$ 留在原地——就说明每一次扫描都把价值迭代的误差至少缩小 $\gamma$。:numref:`fig_rl_contraction` 在一个有两个状态的 MDP 上展示这一点；在那里，一张表就是平面上的一个点。

![价值迭代收敛，是因为 Bellman 算子 $\mathcal T$ 在上确界范数下是一个压缩。这个 MDP 有两个状态；在每一个状态里智能体可以留下或换过去，留在 $s_1$ 支付 1，其余每一种选择支付 0，而 $\gamma = 0.8$，因此 $V^* = (5, 4)$。方块是以 $V^*$ 为中心、半径为 $\gamma^k r_0$ 的上确界范数球，其中起点 $V_0 = (-2, 3)$ 给出 $r_0 = \|V_0 - V^*\|_\infty = 7$，而第 $k$ 次扫描落在第 $k$ 个方块之内。](../img/mdl-rl-contraction.svg)
:label:`fig_rl_contraction`

由此得到四个推论。第一个是不动点是唯一的。若 $V$ 与 $V'$ 都是不动点，则 $\|V - V'\|_\infty = \|\mathcal{T}V - \mathcal{T}V'\|_\infty \leq \gamma \|V - V'\|_\infty$，而 $\gamma < 1$ 迫使 $V = V'$。因此 $V^*$ 是最优方程的唯一解。

第二个是，价值迭代从任何一个起点都以几何速率收敛。把 $k$ 次扫描之后的误差写成 $e_k = \|V_k - V^*\|_\infty$。于是

$$e_k = \|\mathcal{T}V_{k-1} - \mathcal{T}V^*\|_\infty \leq \gamma\, e_{k-1} \leq \cdots \leq \gamma^k e_0,$$

因此误差至多在 $\log(e_0/10^{-6})/\log(1/\gamma)$ 次扫描之后降到 $10^{-6}$ 以下。当 $\gamma$ 接近 1 时，分母大约是 $1-\gamma$，而扫描的次数与 :numref:`sec_mdp` 中的有效视界 $1/(1-\gamma)$ 成比例地增长。

第三个是，这些迭代为自己的精度出具证书（certificate）。误差 $e_k$ 无法被观测到，因为 $V^*$ 正是我们正在计算的东西；但相继两次迭代之间的变化可以观测，并且它给误差以界（练习 :exref:`ex_value-iter-certificate` 推导这个界）：

$$\|V_k - V^*\|_\infty \leq \frac{\gamma}{1 - \gamma}\, \|V_k - V_{k-1}\|_\infty.$$
:eqlabel:`eq_vi_certificate`

右端只依赖于最后的两次迭代，因此一旦它降到目标之下，价值迭代就可以停下来。

第四个推论是关于策略的。把 $\mathcal{T}$ 里的最大值换成某个固定策略 $\pi$ 之下的平均，就得到算子 $\mathcal{T}^\pi$，它把一张表 $V$ 映到期望方程 :eqref:`eq_dynamic_programming_val` 的右端，其中用 $V$ 代替 $V^\pi$。上面那个证明若把最大值换成平均，就表明 $\mathcal{T}^\pi$ 同样是一个 $\gamma$-压缩，因此 $V^\pi$ 是它唯一的不动点 :cite:`Puterman.1994,Bertsekas.2025`。现在设 $\pi$ 关于 $V^*$ 是贪心的，如 :eqref:`eq_optimal_policy`。于是 $\mathcal{T}^\pi V^* = \mathcal{T}V^* = V^*$，因此 $V^*$ 是 $\mathcal{T}^\pi$ 的不动点，也就是 $V^\pi$。所以 $V^*$ 的每一个贪心策略都是最优的，无论那些达到最大的动作之间的平局如何被打破，而用 `argmax` 来提取一个策略是安全的。

这四个推论都需要 $\gamma < 1$。在 $\gamma = 1$ 时，证明只表明 $\mathcal{T}$ 并不增大距离，而唯一性和收敛都可能失败（练习 :exref:`ex_value-iter-undiscounted-lake`）。:numref:`sec_mdp` 里那个回合永不结束的、总是*上*的策略说明了这一点：若每步奖励为 $0.05$，它的未折扣价值就会随每一次扫描增加 $0.05$，并且永不收敛。若每一个策略都以概率 1 结束自己的回合，这样的问题称为随机最短路（stochastic shortest-path）问题；一旦把终止状态的价值固定为零，它们在 $\gamma = 1$ 仍有唯一解 :cite:`Bertsekas.2025`。

### 打滑的冰（Slippery Ice）

现在我们在打滑的冰湖上运行价值迭代。1,000 次扫描之后，保证 $\gamma^{1000} e_0$ 低于 $10^{-22}$，因此我们把最后一次迭代取作 $V^*$，并按 :eqref:`eq_optimal_policy` 提取它的贪心策略 $\pi^*$。这个单元格用算得的价值来检验格子 14 的方程，打印格子 9 那个问题的动作价值 $Q^*(9, \cdot)$，并把两个冰湖的价值与贪心指令画出来：

```{.python .input #value-iter-value-iteration-2}
%%tab pytorch, jax
history = value_iteration(mdp, num_iters=1000)
V_star = history[-1]
Q_star = mdp.backup(V_star)
pi_star = Q_star.argmax(axis=1)
print(f'V*(s0) = {V_star[0]:.4f}, V*(13) = {V_star[13]:.4f}')
print(f'state 14: V* = {V_star[14]:.4f};  1/3 + gamma (V*(13) + V*(14)) / 3 = '
      f'{1 / 3 + gamma * (V_star[13] + V_star[14]) / 3:.4f}')
print(f'cell 9: Q*(9, a) for a = {", ".join(ARROWS)}: {Q_star[9].round(3)}')
d2l.show_grid(env.unwrapped.desc, [V_calm, V_star], [shortest, pi_star],
              titles=['calm ice', 'slippery ice'])
```

格子 14 的方程在 $V^*(13) = 0.509$ 时成立：$\tfrac13 + 0.95\,(0.509 + 0.724)/3 = 0.724$，两边是同一个数。格子 9 的问题有了它的答案。下令*下*值 $0.375$，而*右*值 $0.289$，*右*是那些冒着掉进洞里的风险的指令之中较好的一条：*下*的这份安全，值得那些侧向的打滑。与平静的冰相比，打滑降低了每一个价值。起点格子从 $0.774$ 降到 $0.180$，即便紧挨终点的格子 14，也只值 $0.724$，而不是 $1$。指令同样改变了。在四个格子里，打滑情形下的最优指向远离终点的方向，在另外几个格子里则指向一堵墙；:numref:`subsec_vi_slippery_ice` 逐一解释它们。

这些扫描收敛得有多快？下面的单元格把前 170 次扫描的误差 $e_k$ 与保证 $\gamma^k e_0$ 画在一起，以容差 $10^{-6}$ 作为虚线，并断言这个保证从不被违反：

```{.python .input #value-iter-value-iteration-3}
%%tab pytorch, jax
err = np.concatenate([[np.abs(V_star).max()],
                      np.abs(history - V_star).max(axis=1)])
k = np.arange(171)
assert (err[k] <= err[0] * gamma ** k + 1e-12).all()
d2l.plot_curves({'value iteration': err[k],
                 r'guarantee $\gamma^k e_0$': err[0] * gamma ** k},
                xlabel='sweep k', ylabel='sup-norm distance to V*',
                yscale='log', reference=1e-6)
```

在对数尺度上，几何衰减是一条直线。保证按每次扫描一个因子 $\gamma = 0.95$ 下降；从 $e_0 = V^*(14) = 0.724$ 出发，它在第 264 次扫描到达 $10^{-6}$。测得的误差下降得更快，大约每次扫描一个因子 $0.92$，并在第 158 次扫描穿过那条虚线。这个保证对具有这一折扣的每一个 MDP 都成立，因此格子的个数、以及它们离终点有多远，都不进入这个保证（练习 :exref:`ex_value-iter-contraction-rate` 解释这个更快的速率）。

### 停止规则（Stopping Rules）

一次实现无法盯着真实的误差，因为它并不知道 $V^*$。它必须在自己看得见的东西上停下来。这个单元格把两条可观测的规则与真相作比较：当一次扫描到下一次扫描的变化 $\|V_k - V_{k-1}\|_\infty$ 降到 $10^{-6}$ 以下时停止，或者当证书 :eqref:`eq_vi_certificate` 降到那里时停止：

```{.python .input #value-iter-value-iteration-4}
%%tab pytorch, jax
gap = np.abs(np.diff(history, axis=0)).max(axis=1)
true_err = np.abs(history[1:] - V_star).max(axis=1)
certified = gamma / (1 - gamma) * gap
assert (true_err <= certified + 1e-12).all()
for name, e in [('sweep-to-sweep change', gap),
                ('certified error bound', certified),
                ('distance to V*', true_err)]:
    print(f'{name} first below 1e-6 at sweep {np.argmax(e <= 1e-6) + 2}')
print(f'distance to V* when the change first falls below 1e-6: '
      f'{true_err[np.argmax(gap <= 1e-6)]:.1e}')
k_cert = np.argmax(certified <= 1e-6) + 2
```

关于变化的那条规则在第 128 次扫描停止。那里的真实误差仍然是 $1.1 \times 10^{-5}$，是容差的十一倍有余，而这条规则所能看见的任何东西都揭示不了这一点。证书在第 164 次扫描停止，只比真实误差在第 158 次扫描第一次降到 $10^{-6}$ 以下晚了六次扫描。它是保守的，但也只保守一点点。

## 策略评估与策略迭代（Policy Evaluation and Policy Iteration）

价值迭代在每一次扫描中都隐含地改进策略。第二族方法把这两件事分开：先度量一个给定的策略有多好，再去改进它。度量本身也有用，因为它为任何一个策略打分，包括那些我们并没有去优化的策略。

### 策略评估（Policy Evaluation）

把扫描中的最大值换成该策略自己的平均，也就是施加 $\mathcal{T}^\pi$，而不是 $\mathcal{T}$：

$$
\begin{aligned}
V^\pi_{k+1}(s) &= \sum_{a \in \mathcal{A}} \pi(a \mid s) \Big[ r(s, a) + \gamma\ \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\ V^\pi_k(s') \Big], \\
&\quad \textrm{for all } s \in \mathcal{S}.
\end{aligned}
$$
:eqlabel:`eq_policy_eval`

这就是*策略评估*（policy evaluation）。它从任何一个起点都收敛到 $V^\pi$，因为 $\mathcal{T}^\pi$ 是一个 $\gamma$-压缩。代码就是价值迭代的那次扫描，只是把最大值换成了 `pi[s, a]` 之下的平均；我们把它用到均匀随机的策略上：

```{.python .input #value-iter-policy-evaluation}
%%tab pytorch, jax
def policy_evaluation(mdp, pi, num_iters):  #@save
    """Same sweep with the max replaced by an average under pi(a|s)."""
    V, history = np.zeros(mdp.num_states), []
    for _ in range(num_iters):
        V = (pi * mdp.backup(V)).sum(axis=1)
        history.append(V)
    return np.array(history)

uniform = np.ones((mdp.num_states, mdp.num_actions)) / mdp.num_actions
print(f'V(s0) for the uniformly random policy: '
      f'{policy_evaluation(mdp, uniform, 400)[-1][0]:.4f}')
```

均匀随机的策略，其起点价值为 $0.0078$，大约是最优值 $0.180$ 的百分之四：一个随机挑选指令的行走者很少到达终点，而即便到达，时间也已经很晚。

没有那个最大值，这些方程就是线性的，而一张表允许直接求解。把 $P_\pi(s' \mid s) = \sum_a \pi(a \mid s) P(s' \mid s, a)$ 写成 $\pi$ 下的转移核，也就是当动作从 $\pi$ 中抽取时、一步之内从 $s$ 走到 $s'$ 的概率，并把 $r_\pi(s) = \sum_a \pi(a \mid s) r(s, a)$ 写成它的期望奖励。于是 :eqref:`eq_dynamic_programming_val` 写成 $V^\pi = r_\pi + \gamma P_\pi V^\pi$，其解为

$$V^\pi = (I - \gamma P_\pi)^{-1} r_\pi.$$
:eqlabel:`eq_policy_value_solve`

矩阵 $I - \gamma P_\pi$ 在 $\gamma < 1$ 时是可逆的，因为 $\gamma P_\pi$ 在上确界范数下缩小每一个向量；练习 :exref:`ex_value-iter-linear-system` 把它的逆读成折扣后的访问计数。对一张表而言，一次线性求解就精确地给出 $V^\pi$。那些扫描把同一件工作一次一次地压缩着做完，而它们才是能够延伸到大得无法直接求解的问题上去的形式。我们把这个求解加进 `TabularMDP`：

```{.python .input #value-iter-policy-evaluation-1}
%%tab pytorch, jax
@d2l.add_to_class(d2l.TabularMDP)  #@save
def policy_value(self, pi):
    """V^pi = (I - gamma P_pi)^{-1} r_pi exactly, for pi[s, a] the
    probability of action a at state s (one-hot rows: deterministic).
    Needs gamma < 1 here: from_gym's terminal states loop on themselves."""
    P_pi = np.einsum('sa,sat->st', pi, self.P)
    r_pi = (pi * self.r).sum(axis=1)
    return np.linalg.solve(np.eye(self.num_states) - self.gamma * P_pi,
                           r_pi)

print(f'V(s0) for the uniformly random policy, solved exactly: '
      f'{mdp.policy_value(uniform)[0]:.4f}')
```

两种方法都给出 $0.0078$。`einsum` 用策略的概率，对转移核的各行在动作上取平均，从而形成 $P_\pi$。在这些数组上，求解需要 $\gamma < 1$：`from_gym` 把每一个终止状态存成一个其动作回到自身的状态，因此在 $\gamma = 1$ 时，矩阵 $I - P_\pi$ 在那里有一行零，并且是奇异的。$\gamma = 1$ 处的那些量，例如到达终点的概率，因此改用扫描。

### 策略迭代与广义策略迭代（Policy Iteration and Generalized Policy Iteration）
:label:`subsec_vi_policy_iteration`

评估与贪心的那一步合在一起，提示出另一种算法，它归之于 :citet:`Howard.1960`：精确地评估当前策略，关于它的价值贪心地行动，然后重复。贪心的那一步依托本节开头的不等式 $\max_a Q^\pi(s, a) \geq V^\pi(s)$，并且一次用在每一个状态上。

**命题（策略改进）。** *设 $\pi$ 为任意策略，并设 $\pi'$ 关于 $V^\pi$ 是贪心的，也就是 $\pi'(s) = \mathrm{argmax}_a \big[ r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V^\pi(s') \big]$。则在每一个状态都有 $V^{\pi'}(s) \geq V^\pi(s)$；而若等号处处成立，则两个策略都是最优的。*

**证明。** 贪心所说的是：$\pi'$ 的一步，再加上 $\pi$ 的价值，至少与 $\pi$ 的一步一样好，即 $\mathcal{T}^{\pi'} V^\pi = \mathcal{T} V^\pi \geq \mathcal{T}^\pi V^\pi = V^\pi$。算子 $\mathcal{T}^{\pi'}$ 是单调（monotone）的，因为它的系数是概率：若 $V \leq U$ 在每一个状态成立，则 $\mathcal{T}^{\pi'} V \leq \mathcal{T}^{\pi'} U$。反复施加它，就得到 $V^\pi \leq \mathcal{T}^{\pi'} V^\pi \leq (\mathcal{T}^{\pi'})^2 V^\pi \leq \cdots$，而这个序列收敛到 $\mathcal{T}^{\pi'}$ 的唯一不动点，也就是 $V^{\pi'}$。若 $V^{\pi'} = V^\pi$，第一行就写成 $\mathcal{T}V^\pi = V^\pi$，因此 $V^\pi$ 解出了最优方程；它唯一的解是 $V^*$，所以 $\pi$ 是最优的。$\blacksquare$

因此*策略迭代*（policy iteration）的每一轮，要么在某个状态上提高价值，要么让每一个价值都保持不变；在后一种情形，策略已经是最优的。价值从不下降，因此在到达最优之前，没有任何策略会再次出现，而一个有限的 MDP 只有有限多个确定性策略：策略迭代在有限轮之后结束 :cite:`Puterman.1994`。结束与否的检验，是命题里的那个等号条件，即贪心的一步在任何一个状态都毫无收获。改成去检验贪心策略是否已经不再改变，在出现平局时可能失败，而打滑的冰湖恰好有平局：在格子 6，*左*与*右*有相同的动作价值，舍入可以让 `argmax` 从一轮到下一轮在二者之间翻转。下面的循环从均匀策略出发，用 `policy_value` 评估每一个策略，并在没有任何动作能以超过舍入误差的幅度胜过当前价值时停下来：

```{.python .input #value-iter-policy-iteration-and-generalized-policy-iteration-1}
%%tab pytorch, jax
pi, num_outer = uniform, 0
while True:
    V = mdp.policy_value(pi)                           # evaluate pi exactly
    Q = mdp.backup(V)
    num_outer += 1
    if (Q.max(axis=1) <= V + 1e-12).all():             # greedy gains nothing:
        break                                          # pi is optimal
    pi = np.eye(mdp.num_actions)[Q.argmax(axis=1)]     # improve
assert np.abs(V - V_star).max() < 1e-12
```

这个断言检验的是：策略迭代与价值迭代在 $V^*$ 上一致到小数点后十二位。下一个单元格数一数各自做了多少工作。一次备份，就是对一个状态–动作对的括号作一次求值，因此价值迭代的一次扫描要花费 $|\mathcal{S}||\mathcal{A}| = 64$ 次备份：

```{.python .input #value-iter-policy-iteration-and-generalized-policy-iteration-2}
%%tab pytorch, jax
ok = [(mdp.backup(V_k).argmax(axis=1) == pi_star).all() for V_k in history]
assert all(ok[np.argmax(ok):])     # once optimal, the greedy policy stays so
first = mdp.backup(mdp.policy_value(uniform)).argmax(axis=1)
per_sweep = mdp.num_states * mdp.num_actions          # backups in one sweep
print(f'policy iteration: {num_outer} exact solves; the first greedy step '
      f'gives pi*: {(first == pi_star).all()}')
print(f'value iteration: certified at sweep {k_cert} '
      f'({k_cert * per_sweep:,} backups)')
print(f'its greedy policy already equals pi* from sweep {np.argmax(ok) + 1} '
      f'on ({(np.argmax(ok) + 1) * per_sweep:,} backups)')
```

策略迭代需要两次精确求解。均匀策略之价值的贪心策略已经就是 $\pi^*$，而第二轮只是确认贪心的一步毫无收获。价值迭代需要 10,496 次备份，才为自己的价值出具证书，但它的贪心策略在 14 次扫描、也就是 896 次备份之后，就已经是 $\pi^*$。一个策略只取决于哪一个动作价值最大，因此它可以在价值安定下来之前很久就先安定下来。策略迭代的每一轮求解一个有 16 个未知数的线性系统，在这里并不贵；状态一多，求解的三次方代价正是让扫描更为可取的原因（练习 :exref:`ex_value-iter-backup-budgets` 比较这些代价）。

评估与改进不必以完整的阶段交替进行。*广义策略迭代*（generalized policy iteration）是任何一种这样的方案的名字：它把推动价值走向 $V^\pi$ 的步骤，与推动策略走向贪心策略的步骤交织起来 :cite:`Sutton.Barto.2018`。策略迭代在每一次改进之前，都把评估做完；价值迭代则在评估的一次扫描之后就改进。从经验中学习的方法，采取的是同样这两种步骤的更小、噪声也更大的版本，它们由采样得到的转移算出来，而不是由模型算出来。:numref:`fig_rl_gpi` 画出四种这样的方案。

![广义策略迭代。直线 $V = V^\pi$ 上，是对其策略而言精确的那些价值估计；直线 $\pi = \mathrm{greedy}(V)$ 上，是对其估计而言贪心的那些策略；二者只在 $(V^*, \pi^*)$ 同时成立。从同一个起点出发，策略迭代在每一次改进之前一直评估到第一条直线，价值迭代朝它走一次扫描，采样的备份走短而带噪声的步，而同时更新一个策略及其价值估计的方法则让两个坐标各移动一点。两根轴代表价值函数的空间与策略的空间；这幅图是示意。](../img/mdl-rl-gpi.svg)
:label:`fig_rl_gpi`

## 打滑冰上的最优策略（The Optimal Policy on Slippery Ice）
:label:`subsec_vi_slippery_ice`

这些价值说明 $\pi^*$ 是最好的策略。它比那个显而易见的替代方案，也就是平静冰上的最短路，要好多少？它又为什么在四个格子里指向远离终点的方向？我们从模型精确地回答这两个问题，并用仿真来核对这些答案。

### 蒙特卡洛评估（Monte Carlo Evaluation）

一种不用模型的核对，是在仿真器里运行该策略，并对回报取平均。为此，我们把一个策略表示成函数 `policy(obs, rng)`，它从一个观测映到一个动作；若策略是随机的，它就从随机数发生器 `rng` 中抽取。函数 `evaluate` 返回若干个回合上的平均折扣回报：

```{.python .input #value-iter-what-the-optimal-policy-looks-like-on-ice-1}
%%tab pytorch, jax
def evaluate(env, policy, num_episodes, gamma=1.0, rng=None):  #@save
    """Mean discounted return of an acting policy over Monte Carlo episodes.

    A policy is any function `policy(obs, rng) -> action`; a deterministic
    policy ignores `rng`, a stochastic one draws from it."""
    total = 0.0
    for _ in range(num_episodes):
        obs, done, discount = env.reset()[0], False, 1.0
        while not done:
            obs, reward, terminated, truncated, _ = env.step(policy(obs, rng))
            done = terminated or truncated
            total, discount = total + discount * reward, discount * gamma
    return total / num_episodes
```

变量 `discount` 保存当前这一步的 $\gamma^t$，而一个回合在 `terminated` 或 `truncated` 之时结束。取默认的 $\gamma = 1$，再取冰湖进入终点的那唯一一份奖励，平均回报就是在仿真器的 100 步限制之内到达终点的那些回合所占的比例。

### 成功率（Success Rates）

同一个概率也可以从模型算出来。在 $\gamma = 1$ 时，从 $V_0 = 0$ 出发的策略评估做 $k$ 次扫描，就是把前 $k$ 步的期望奖励加起来。唯一的奖励是进入终点的那一份，因此 $s_0$ 处的第 $k$ 次迭代，就是在 $k$ 步之内到达终点的概率，而 $k = 100$ 与仿真器的限制相符。我们以 $\gamma = 1$ 把模型建成 `lake1`，并为 $\pi^*$、`shortest` 以及均匀策略计算这个概率，每一个旁边再放上一个 2,000 回合的蒙特卡洛估计：

```{.python .input #value-iter-what-the-optimal-policy-looks-like-on-ice-2}
%%tab pytorch, jax
lake1 = d2l.TabularMDP.from_gym(env, 1.0)    # gamma = 1: V(s0) = P(goal)
rng = np.random.default_rng(0)
env.reset(seed=0)
for name, p in [('slip-aware optimum', np.eye(4)[pi_star]),
                ('shortest-path policy', np.eye(4)[shortest]),
                ('uniformly random policy', uniform)]:
    exact = policy_evaluation(lake1, p, 100)[-1][0]   # within 100 steps
    mc = evaluate(env, lambda s, rng: int(rng.choice(4, p=p[s])), 2000,
                  rng=rng)
    print(f'{name:>23}: goal within 100 steps {exact:.3f} exactly, '
          f'{mc:.3f} in 2000 episodes')
```

最优策略在 100 步之内到达终点的概率是 $0.730$，最短路策略是 $0.045$，大约只有十六分之一那么频繁，而随机行走者是 $0.014$。每一个蒙特卡洛估计与其精确值之差，都不超出采样噪声所能解释的范围：2,000 个回合的标准误差（standard error），在 $0.73$ 附近大约是一个百分点，在 $0.014$ 附近大约是四分之一个百分点。时限让 $\pi^*$ 略有损失，因为它那些谨慎的指令造成很长的回合，而有些本会在超过 100 步之后才到达终点的回合被切断了。

### 背离终点的那些指令（Commands That Turn Away from the Goal）

最短路为什么失败得这么厉害？我们查看智能体在其中采取行动的那十一个结冰格子，并问两件事：$\pi^*$ 的指令指向何处，以及每个策略的指令在下一步把智能体移进一个洞的可能性有多大。方向从平静冰的价值读出：若一条指令在平静冰上的后继具有更大的价值 `V_calm`，它就是朝向终点；若后继就是这个格子本身，它就是朝向一堵墙；否则就是背离终点。进入一个洞或终点都算作背离，因为二者在平静冰上的价值都是零。数组 `risk[s, a]` 保存一步之内掉进洞的概率 $\sum_{s' \textrm{ a hole}} P(s' \mid s, a)$：

```{.python .input #value-iter-what-the-optimal-policy-looks-like-on-ice-3}
%%tab pytorch, jax
desc = env.unwrapped.desc.flatten()
hole, end = desc == b'H', np.isin(desc, [b'H', b'G'])
risk = mdp.P[:, :, hole].sum(axis=-1)       # risk[s, a] = P(hole next | s, a)
move = calm.P[np.arange(16), pi_star] @ V_calm - V_calm   # on calm ice
for s in np.flatnonzero(~end):
    kind = ('toward the goal' if move[s] > 1e-9 else
            'into a wall' if move[s] > -1e-9 else 'away from the goal')
    print(f's={s:>2}: pi* {ARROWS[pi_star[s]]} {kind:<18}  hole risk: pi* '
          f'{risk[s, pi_star[s]]:.2f}, shortest {risk[s, shortest[s]]:.2f}, '
          f'least {risk[s].min():.2f}')
```

最优策略只在两个格子里朝向终点移动，即 9 与 13。在五个格子，0、1、3、4 与 14，它下令朝向一堵墙。这样一条指令把意图中的移动变成留在原地，而留下两次打滑作为真正发生的移动。例如在格子 4，*左*让智能体沿着墙向上或向下滑，而从不向右滑进格子 5 的那个洞。在格子 14，*下*与*右*都是三次里有一次到达终点，并三次里有一次留在格子 14。第三种结果，对*下*而言是格子 13，对*右*而言是格子 10，而格子 10 更不值钱（上面那张网格里是 0.40 对 0.51）。

在四个格子，2、6、8 与 10，最优策略指向远离终点的方向。在格子 8 与 10，朝向终点的那些指令可能进入一个洞：格子 8 的下方是 12，格子 10 的旁边是 11；格子 8 的*上*与格子 10 的*左*则不会，而格子 10 的*左*仍然三次里有一次把智能体向下滑到格子 14。在格子 6，每一条指令都冒着掉洞的风险，因为两侧都有洞。*左*与*右*的风险是三分之一，*上*与*下*是三分之二，而 $\pi^*$ 选取风险最小的两条指令之一，它们打成平局；`argmax` 选取*左*，而*右*本会指向终点。它下令走那条进入洞 5 的移动，这件事三次里发生一次，是因为它的两次打滑都落在安全的格子上，而*上*与*下*的两次打滑都落进洞里。在格子 2，没有任何指令冒掉洞的风险，而*左*胜出，是因为它不会把智能体滑进角落格子 3，那是顶行里最不值钱的格子，从那里出发的每一条路线都要再经过格子 2。

在全部十一个格子上，最优指令的风险都是当时所能得到的最小风险，并且除了格子 6 之外处处为零。最短路策略在格子 1、3、4、8 与 10 承担三分之一的风险，在格子 6 承担三分之二。这些一步的风险还说明不了回合在何处结束，因为那也取决于每一个格子被访问得多频繁。对一个确定性策略 $\pi$，设 $P_\pi$ 是 $\pi$ 下的转移核，并把终止状态的那些行设成零，使得过程在那里停止。这里所研究的两个策略都以概率 1 结束每一个回合，因此 $I - P_\pi$ 可逆，而从 $s_0 = 0$ 出发、对各状态的期望访问次数，就构成 $(I - P_\pi)^{-1}$ 中属于 $s_0$ 的那一行；函数 `falls` 通过求解转置之后的系统得到它。再乘上每个格子中该指令的掉洞风险，就给出回合从那个格子掉进洞中而结束的概率：

```{.python .input #value-iter-the-optimal-policy-on-slippery-ice-1}
%%tab pytorch, jax
def falls(mdp, pi, risk, end):
    """P(the episode falls into a hole from s), for each s, without a time
    limit: expected visits to s before the end, times the hole risk at s."""
    S, I = np.arange(mdp.num_states), np.eye(mdp.num_states)
    P_pi = mdp.P[S, pi] * ~end[:, None]                # stop at the end
    visits = np.linalg.solve(I - P_pi.T, I[0])         # starting from s0 = 0
    return visits * risk[S, pi] * ~end

for name, p in [('pi*', pi_star), ('shortest', shortest)]:
    f = falls(mdp, p, risk, end)
    print(f'{name:>8}: P(falls into a hole) {f.sum():.2f}, from ' +
          ', '.join(f'{s}: {f[s]:.2f}' for s in np.argsort(-f) if f[s] > 0))
```

没有时限时，最优策略以概率 $0.22$ 掉进一个洞，而且全部发生在格子 6，并在其余的 $78\%$ 个回合里到达终点；100 步的限制把这一比例降到了上面的 $0.730$。最短路策略在它 $96\%$ 的回合里掉了进去。大约三分之一的掉落从格子 4 开始，格子 4 就在它的路线上；另有三分之一从格子 1 开始，而格子 1 根本不在路线上。第一条指令是格子 0 处的*下*，它三次里有一次把智能体向右滑到格子 1，而在那里 `shortest` 下令*右*，又三次里有一次向下滑进格子 5 的洞。其余的掉落从格子 8、6、3 与 10 开始。最短路在它自己的路线上失败得较少，更多是失败在打滑把它带去的那些格子里；而最优策略则在每一处尚有某条指令能够避开洞的格子里，都避开了洞。

## 奖励塑造与最优策略（Reward Shaping and the Optimal Policy）
:label:`subsec_vi_shaping`

:numref:`sec_mdp` 曾经提议，用一份加成来帮助稀疏冰湖上的学习者：按曼哈顿距离（Manhattan distance）$\ell(s)$，每一次更靠近终点的移动给予 $0.3$，并用平静冰上的算术表明，这份加成为绕圈子付钱。有了价值迭代和精确的策略评估，我们现在可以算出这份加成在打滑的冰上对最佳策略做了什么，并证明那里所提议的势的形式并不改变最佳策略。

### 一份靠近加成（An Approach Bonus）

对下一状态取过平均之后，这份加成在期望奖励上加上 $0.3$ 乘以变得更近的概率：

$$\tilde r(s, a) = r(s, a) + 0.3 \sum_{s'} P(s' \mid s, a)\, \mathbf{1}\big(\ell(s') < \ell(s)\big).$$

这个单元格为加成 $0.3$、$0.1$ 与 $0$ 构造这一奖励，用价值迭代找出每一个经塑造的 MDP 的最优策略，并用 `policy_value` 在原来的奖励之下评估该策略。加成为 $0$ 的那一行，就是原来的问题：

```{.python .input #mdp-model-based-versus-model-free}
%%tab pytorch, jax
row, col = np.divmod(np.arange(16), 4)
dist = abs(row - 3) + abs(col - 3)     # l(s): grid steps to the goal at (3, 3)
closer = dist < dist[:, None, None]    # closer[s, :, s'] = 1 iff l(s') < l(s)

for bonus in [0.3, 0.1, 0.0]:
    shaped = d2l.TabularMDP(mdp.P, mdp.r + bonus * (mdp.P * closer).sum(-1),
                            gamma)
    V_shaped = value_iteration(shaped, num_iters=500)[-1]
    pi_shaped = shaped.backup(V_shaped).argmax(axis=1)
    V_true = mdp.policy_value(np.eye(mdp.num_actions)[pi_shaped])
    print(f'bonus {bonus}: at s=14 goes {ARROWS[pi_shaped[14]]}, shaped V(0) '
          f'{V_shaped[0]:.2f}, V(13) {V_shaped[13]:.2f}, V(14) '
          f'{V_shaped[14]:.2f}; true V(0) {V_true[0]:.3f}')
```

当加成为 $0.3$ 时，塑造之后的最优在格子 14 下令*左*，它通向格子 13、10 或 14，而永远通不到终点。在塑造后的奖励之下，它的起点价值是 $2.15$，远高于原来那个最优的 $0.180$；在原来的奖励之下，它的价值是零，因为它永远到不了终点。塑造后的价值说明了原因。在塑造后的奖励下，格子 13 比格子 14 更值钱，是 $1.71$ 对 $1.52$，因为从 13 朝向 14 的一次移动收集到这份加成，而从 14 出发，智能体总可以回到 13，再收集一次。这就是 :numref:`sec_mdp` 里的那个环，现在附上了价值：在格子 13 与 14 之间来回穿梭，每一圈都挣到这份加成，这比进入终点一次所收集到的奖励加加成更为值钱。当加成为 $0.1$ 时，这个环不如终点值钱，塑造后的最优重新能够到达终点，但它的真实价值是 $0.115$ 而不是 $0.180$，因此它是一个不同的、而且更差的策略。一份看似合理的加成，把最优策略完全改变了；一份更小的加成，也仍然改变了它。

### 基于势的塑造（Potential-Based Shaping）

:numref:`sec_mdp` 转而提议的那份加成，是势的一个差，

$$\tilde r(s, a, s') = r(s, a) + \gamma \Phi(s') - \Phi(s),$$

其中 $\Phi$ 是状态上的一个有界函数。绕着一个环，它的各项直到折扣都会抵消，而下面的命题表明，它对每一个策略的价值都改变同一个量。

**命题（基于势的塑造）。** *设 $0 \leq \gamma < 1$，设终止状态如 `TabularMDP` 中那样是吸收（absorbing）的，并设 $\tilde V^\pi$ 与 $\tilde Q^\pi$ 是塑造后奖励之下的价值。则对每一个策略 $\pi$、每一个状态 $s$ 与每一个动作 $a$，*

$$\tilde V^\pi(s) = V^\pi(s) - \Phi(s), \qquad \tilde Q^\pi(s, a) = Q^\pi(s, a) - \Phi(s).$$

*特别地，$\tilde V^* = V^* - \Phi$，且 $\tilde Q^*(s, a) = Q^*(s, a) - \Phi(s)$，而经塑造的 MDP 与原来的 MDP 有相同的最优策略* :cite:`Ng.Harada.Russell.1999`。

**证明。** 沿任何一条轨迹，前 $T$ 步的塑造项作望远镜相消：

$$\sum_{t=0}^{T-1} \gamma^t \big( \gamma \Phi(s_{t+1}) - \Phi(s_t) \big) = \gamma^T \Phi(s_T) - \Phi(s_0).$$

当 $T \to \infty$ 时，第一项消失，因为 $\Phi$ 有界，且 $\gamma < 1$。因此每一条轨迹的塑造后回报，就是它原来的回报减去 $\Phi(s_0)$。在 $\pi$ 之下从 $s$ 取期望，得到第一个恒等式；从 $(s, a)$ 取期望，得到第二个。在每一个状态，平移 $\Phi(s)$ 对每一个策略、每一个动作都是相同的，因此策略之间的排序，以及 $Q^*(s, \cdot)$ 的那些最大化动作，都保持不变。$\blacksquare$

因此，一个势改变每一个价值，但每一个策略对这一改变的感受都相同，而策略之间的比较——这正是优化所使用的全部东西——保持不变。练习 :exref:`ex_mdp-reward-design-its-failure`c 在冰湖上检验 $\tilde V^* = V^* - \Phi$。:citet:`Ng.Harada.Russell.1999` 还证明了一个逆命题。若一个被加上的项 $F(s, a, s')$ 并不是势的差，那么在同样的状态与动作上，存在一个转移核和一份奖励，使得经塑造的 MDP 的任何一个最优策略，对原来的那个 MDP 都不是最优的。靠近加成就是这样的一项，而打滑的冰湖就是这样一个 MDP。

如果一个势并不能改变最优策略，为什么还要用它？对精确的规划（planning）而言并没有理由，因为有它或没有它，价值迭代找到的是同一个策略。它的用途，是给一个只看得到采样转移的学习者。一个朝向终点上升的势，例如 $\Phi = -0.3\,\ell$，把终点的奖励铺在整条路线上，于是学习者在每一次移动上都收到一个信号，而不是只在最后一次移动上才收到。

这个证明用到了 `TabularMDP` 的一个性质：它的终止状态是吸收的，因此轨迹永远继续下去，而项 $\gamma^T \Phi(s_T)$ 在极限之中消失。仿真器却在第一个终止状态就停下来。如果这发生在 $T$ 步之后，该回合的塑造后回报就是它原来的回报，加上 $\gamma^T \Phi(s_T) - \Phi(s_0)$。项 $\gamma^T \Phi(s_T)$ 取决于回合结束于哪一个终止状态，以及在何时结束，因此它可以改变哪一个策略是最好的，除非 $\Phi$ 在每一个终止状态都为零。这正是 :numref:`sec_mdp` 用文字陈述的那个条件。势 $\Phi = -0.3\,\ell$ 在终点处为零，在那些洞处却是负的。在仿真器里，它因此会因为掉进去而向智能体收费，掉得越早收得越多，而原来的任务里并没有这样一份惩罚。

本节里的一切都读取了那张表 $P$：每一次备份都按其精确概率对下一状态取了平均。我们现在可以算出一个已知的有限 MDP 中每一个状态、每一条指令的价值，带着一份证书找到一个最优策略，并检验奖励的一次改变对它做了什么。一个正在学习的智能体很少被给予这张表。它一次只看到一次转移，就是它自己的动作所产生的那一次。:numref:`sec_qlearning` 所问的是：单从这样的样本，是否就能学到这些价值，以及一个最优策略。

## 小结（Summary）

动态规划从一个已知 MDP 的各个状态的价值，算出它的最佳策略。价值 $V^\pi(s)$ 是在 $\pi$ 之下从 $s$ 出发的期望折扣回报，而 Bellman 方程把每一个价值拴到它的后继之上：对一个固定的策略，用的是对动作的平均；对最优的那个，用的是一个最大值。当 $\gamma < 1$ 时，Bellman 算子 $\mathcal{T}$ 是一个 $\gamma$-压缩，因此价值迭代从任何一个起点都几何地收敛到唯一的 $V^*$，而各次扫描之间的变化为其误差出具证书；策略迭代则把精确的评估，也就是一次线性求解，与一次贪心的改进交替进行。在打滑的冰湖上，最优策略到达终点的频繁程度大约是最短路的十六倍，因为在每一个格子里，它选择的都是掉洞风险最小的那条指令，即便那条指令指向远离终点的方向。一份为靠近终点而付钱的加成可以改变最优策略，而一份作为势之差的加成则不能。

## 练习（Exercises）

1. [code] **把策略评估写成线性系统。** 由 :eqref:`eq_policy_value_solve`，$V^\pi = M_\pi r_\pi$，其中 $M_\pi = (I - \gamma P_\pi)^{-1}$。
    1. 证明：当 $0 \leq \gamma < 1$ 时 $I - \gamma P_\pi$ 可逆，并且 $M_\pi = \sum_{t \geq 0} \gamma^t P_\pi^t$。
    1. 用一个从 $s$ 出发、在 :numref:`sec_mdp` 的问题 :exref:`ex_mdp-discount-as-termination`b 那个会终止的过程里遵循 $\pi$ 的智能体对 $s'$ 的访问，来解释元素 $M_\pi(s, s')$。由此得出 $M_\pi$ 的每一行都和为 $1/(1-\gamma)$，因此 $(1 - \gamma) M_\pi(s, \cdot)$ 是状态上的一个分布，即 $\pi$ 从 $s$ 出发的*折扣状态访问分布*（discounted state-visitation distribution）。把 $V^\pi(s)$ 写成 $1/(1-\gamma)$ 乘以 $r_\pi$ 在这个分布下的期望。
    1. 对打滑的冰湖上的策略 `uniform` 计算 $M_\pi$，并检验 $M_\pi r_\pi$ 重现 `policy_evaluation` 所打印的起点价值 $0.0078$。这个策略的回合平均不到八步，然而起点那一行的和是 $20$。其余的质量落在哪里？
   :exlabel:`ex_value-iter-linear-system`
1. **停止证书。** 证书 :eqref:`eq_vi_certificate` 用可观测的变化 $\|V_k - V_{k-1}\|_\infty$ 来界定不可观测的误差 $\|V_k - V^*\|_\infty$。
    1. 由 :numref:`subsec_vi_contraction` 的压缩命题，通过界定一个望远镜和的尾 $\sum_{j \geq k} \|V_{j+1} - V_j\|_\infty$ 来推导它。要保证误差低于一个给定的容差，扫描到扫描的变化必须小到什么程度？
    1. 推导一个先验的界，它在价值迭代开始之前就定下扫描的次数，并且只用到 $\gamma$、容差以及 $\|V_1 - V_0\|_\infty$。对打滑的冰湖、取 $V_0 = 0$ 与容差 $10^{-6}$ 来计算它，并与 :numref:`subsec_vi_value_iteration` 里这个冰湖上的价值迭代中证书所需要的 $164$ 次扫描相比较。
   :exlabel:`ex_value-iter-certificate`
1. **不折扣的冰湖。** :numref:`subsec_vi_contraction` 的压缩命题需要 $\gamma < 1$，然而 FrozenLake 上的价值迭代在 $\gamma = 1$ 时也收敛。在 FrozenLake 里，洞和终点是奖励为零的吸收状态，而唯一的非零奖励 $1$ 是在进入终点时收集到的。
    1. 把该命题的证明在 $\gamma = 1$ 时重做一遍。它还表明什么？然后证明：只要 :eqref:`eq_bellman_operator` 的算子 $\mathcal{T}$ 在 $\gamma = 1$ 有一个不动点，它就有无穷多个。
    1. 证明：从 $V_0 = 0$ 出发、在 $\gamma = 1$ 的价值迭代产生一个不降的序列 $V_0 \leq V_1 \leq V_2 \leq \cdots$，并且以 1 为上界，因此它收敛。$V_k(s)$ 度量的是什么？
    1. 构造一个只有单个动作的两状态 MDP，使 $V_k$ 在 $\gamma = 1$ 时无界增长。它缺少第 b 部分里用到的 FrozenLake 的哪一个性质？
   :exlabel:`ex_value-iter-undiscounted-lake`
1. [code] **原地扫描。** ● `value_iteration` 由 $V_k$ 算出全部的 $V_{k+1}$。一次*原地*（in-place）扫描则按固定的顺序访问状态，并立刻覆写 $V(s)$，于是同一次扫描里较后的状态已经用上了新的价值。
    1. 证明：对状态的每一种顺序，原地扫描在上确界范数下都是一个 $\gamma$-压缩，并且与 :eqref:`eq_bellman_operator` 的 $\mathcal{T}$ 有同一个不动点。由此得出，证书 :eqref:`eq_vi_certificate` 对它的迭代仍然有效。
    1. 实现原地扫描，并数一数证书要达到 $10^{-6}$ 需要多少次扫描；状态分别按升序与降序，地图取打滑的与平静的 $4 \times 4$ 和 $8 \times 8$。把这些次数与 `value_iteration` 的次数相比较。
    1. 为什么顺序在平静的冰上比在打滑的冰上要紧得多？用 :numref:`fig_rl_value_wavefront` 解释平静冰上的那些次数。

   *改编自 Sutton 与 Barto，[《强化学习导论》](http://incompleteideas.net/book/RLbook2020.pdf)（*Reinforcement Learning: An Introduction*），第 2 版，第 4.1 与 4.5 节。*
1. [code] **测得的压缩速率。** ● 在 :numref:`subsec_vi_value_iteration` 里，价值迭代的误差每次扫描大约缩小一个因子 $0.92$，快于所保证的 $\gamma = 0.95$。从第 14 次扫描起，每一次迭代的贪心策略都是 `pi_star`。
    1. 证明：从那时起，误差服从线性递推 $V_{k+1} - V^* = \gamma P_{\pi^*} (V_k - V^*)$，其中 $P_{\pi^*}$ 是 :eqref:`eq_policy_value_solve` 里 $\pi^*$ 下的转移核，并且误差在洞和终点处为零。由此得出，渐近速率是 $\gamma P_{\pi^*}$ 限制到非终止状态上的谱半径（spectral radius）$\rho$，并计算 $\rho$。
    1. 在 $\gamma = 0.999$ 处、用该折扣下的最优策略计算 $\rho$，并预测价值迭代要达到误差 $10^{-6}$ 需要多少次扫描。保证 $\gamma^k \|V_0 - V^*\|_\infty$ 需要超过 $13{,}000$ 次扫描。用 `value_iteration` 检验这个预测。FrozenLake 的哪一个性质使 $\rho$ 小于 $\gamma$？
    1. :numref:`subsec_vi_value_iteration` 的规则 $\|V_k - V_{k-1}\|_\infty \leq 10^{-6}$ 在第 128 次扫描停止。那里的真实误差是扫描到扫描的变化的 $11.7$ 倍，远低于证书的因子 $\gamma/(1-\gamma) = 19$。证明：一个以比值 $\rho$ 几何缩小的误差给出因子 $\rho/(1-\rho)$。为什么证书 :eqref:`eq_vi_certificate` 不能用 $\rho$ 来代替 $\gamma$？
   :exlabel:`ex_value-iter-contraction-rate`
1. [code] **把改进定量。** ● :numref:`subsec_vi_policy_iteration` 的策略改进命题说，贪心的一步不会降低价值。下面这个恒等式，即性能差分引理（performance-difference lemma）的一个矩阵形式 :cite:`Kakade.Langford.2002`，把收获度量出来。对一个策略 $\pi'$，设 $\mathcal{T}^{\pi'}$ 是 :eqref:`eq_policy_eval` 里 $\pi'$ 的策略评估算子，并设 $M_{\pi'}$ 是问题 :exref:`ex_value-iter-linear-system` 里的那个矩阵。
    1. 证明：对任何两个策略 $\pi$ 与 $\pi'$，

       $$V^{\pi'} - V^\pi = M_{\pi'} \big( \mathcal{T}^{\pi'} V^\pi - V^\pi \big),$$

       并且 $(\mathcal{T}^{\pi'} V^\pi - V^\pi)(s) = \sum_a \pi'(a \mid s)\, \big[ Q^\pi(s, a) - V^\pi(s) \big]$。
    1. 用这个恒等式重新证明策略改进命题。证明：在每一个满足 $Q^\pi(s, \pi'(s)) > V^\pi(s)$ 的状态 $s$，改进是严格的。
    1. 把 $\pi^*$ 放在 $\pi$ 的位置上使用这个恒等式，证明对每一个平稳策略 $\pi'$，包括随机的那些，都有 $V^{\pi'} \leq V^*$。
    1. 在起点状态、对 $\pi =$ `uniform` 与 $\pi' = \pi^*$ 数值地检验这个恒等式。
   :exlabel:`ex_value-iter-improvement-quantified`
1. [code] **基于势的塑造。** ● :numref:`subsec_vi_shaping` 的命题，在终止状态如 `TabularMDP` 中那样是吸收的时候，对每一个势都成立；但当回合像仿真器那样在那里停止时，它只对在终止状态处消失的那些势成立。
    1. 给 `mdp.r` 的每一个元素加上一个常数 $c$，吸收状态也包括在内。证明每一条轨迹的折扣回报都改变同一个量，并求出这个量。哪一个常数势 $\Phi$ 满足 $\gamma \Phi(s') - \Phi(s) = c$？
    1. 现在只在回合进行期间收取这个常数：只在非终止状态把 $c$ 加到 $r(s, a)$ 上。对 $c \in \{-0.02, -0.01, 0.01, 0.05\}$，用 `value_iteration` 计算最优策略，并报告它在状态 0 的动作、用 `mdp.policy_value` 得到的它在原来奖励下的价值，以及它在 100 步之内到达终点的概率，计算方式如 :numref:`subsec_vi_slippery_ice`。用常数势和终止条件解释 $c$ 的每一种符号的效应。
    1. 用势 $\Phi(s) = -0.3\, \ell(s)$ 替换 `shaped` 的靠近加成，其中 $\ell$ 是曼哈顿距离 `dist`，并把塑造后的奖励对下一状态取平均，这在每一个状态给出

        $$\tilde r(s, a) = r(s, a) + \sum_{s'} P(s' \mid s, a)\,[\gamma \Phi(s') - \Phi(s)].$$

       检验 `value_iteration` 所返回的价值 $\tilde V$ 在每一个状态满足 $\tilde V(s) = V^*(s) - \Phi(s)$，并且塑造后的最优在原来的奖励下与 `pi_star` 有相同的价值；在格子 6，*左*与*右*打成平局，两个策略可以不同。然后像一个在那里停止的仿真器那样，丢掉终止状态上的塑造项，并重新计算这个最优在原来奖励下的价值。最后把 $\Phi$ 在终止状态设为零，再重复一遍。

    *改编自 Sutton 与 Barto，[《强化学习导论》](http://incompleteideas.net/book/RLbook2020.pdf)（*Reinforcement Learning: An Introduction*），练习 3.15 与 3.16。*
   :exlabel:`ex_mdp-reward-design-its-failure`
1. [extended] **备份预算。** ●● :numref:`subsec_vi_policy_iteration` 里的策略迭代只需要两轮，每一轮一次精确的线性求解，而价值迭代需要 164 次扫描才为自己的价值出具证书。状态一多，求解就太贵，评估便改由扫描来做。用*备份*来度量代价：一次备份对一个状态–动作对求值 :eqref:`eq_value_iteration` 的括号，因此价值迭代的一次扫描花费 $|\mathcal{S}||\mathcal{A}|$ 次备份，而一个确定性策略的一次评估扫描花费 $|\mathcal{S}|$ 次。*修正策略迭代*（modified policy iteration） :cite:`Puterman.1994` 在两种算法之间插值。它从 $U_0 = 0$ 出发。第 $k$ 轮做一次价值迭代扫描，这一步也给出 $U_k$ 的贪心策略 $\pi_k$，随后对 $\pi_k$ 做 :eqref:`eq_policy_eval` 的 $m$ 次扫描，并从当前的表出发。用 :eqref:`eq_policy_eval` 的算子 $\mathcal{T}^{\pi_k}$，一轮写成 $U_{k+1} = (\mathcal{T}^{\pi_k})^{m+1} U_k$。当 $m = 0$ 时它就是价值迭代，而当 $m \to \infty$ 时它变成策略迭代。
    1. 设 $V_k = \mathcal{T}^k U_0$ 是价值迭代的各次迭代。证明：$\mathcal{T} U_0 \geq U_0$ 蕴含对每一个 $k$ 和每一个 $m$ 都有 $V_k \leq U_k \leq U_{k+1} \leq V^*$，并检验这个前提在 FrozenLake 上成立。由此得出：在同样的轮数之后，修正策略迭代离 $V^*$ 从不比价值迭代更远。
    1. 实现修正策略迭代，并对 $m \in \{0, 1, 5, 20, 100\}$，在 $\gamma = 0.95$ 的打滑 $4 \times 4$ 与 $8 \times 8$ 地图上，把当前表 $U$ 在每一次扫描之后的误差 $\|U - V^*\|_\infty$ 对累计备份次数作图。
    1. 解释 $m$ 很大时这些曲线的形状。为什么误差会在贪心步之间停住？
    1. 在 $\gamma = 0.99$ 重做第 b 部分。随着 $\gamma \to 1$，那个以最少备份达到误差 $10^{-6}$ 的 $m$ 如何移动？
   :exlabel:`ex_value-iter-backup-budgets`

[Discussions](https://d2l.discourse.group/t/36795)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §14.2]{.kicker}

动态规划（Dynamic Programming）<br>**状态价值与动作价值 · Bellman 期望方程与最优方程 · 压缩与证书 · 策略迭代 · 厌恶风险的控制**
:::
:::

::: {.slide title="为什么局部距离在打滑的冰上失效（Why Local Distance Fails on Slippery Ice）"}
[动机与心智模型]{.kicker}

在平静的冰上，顺着 6 步的最短路走总能到达终点；在打滑的冰上，同一个最短路策略只在 **$4.5\%$** 的回合里成功：

::: {.cols .vc}
::: {.col}
- **耦合的多阶段决策：** 在格子 9，*右*在平静的冰上更靠近终点，但在打滑的冰上它三次里有一次落进洞 5。
- **安全对延迟：** *下*从不进入洞 5，却三次里有两次侧向滑进格子 8 或 10。
- **Bellman 的核心洞见：** 我们不能用一步的距离来给动作排序；必须用从每个格子仍然能够得到的未来总回报来给它打分。
:::

::: {.col .fig}
![](../img/mdl-rl-gridworld.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="状态价值函数与动作价值函数（State-Value and Action-Value Functions）"}
[为状态和指令打分]{.kicker}

::: {.cols .vc}
::: {.col}
$$V^\pi(s_0) = \mathbb{E}_{\pi, P}\Big[\sum_{t=0}^{\infty} \gamma^t r(s_t, a_t)\Big]$$

- **在 FrozenLake 上的含义：** $V^\pi(s)$ 是从 $s$ 到达终点的概率，按到达的那一步 $t$ 乘以 $\gamma^t$ 加权。
- **动作价值 $Q^\pi(s, a)$：** 在第 0 步承诺动作 $a$，此后遵循 $\pi$，并满足 $V^\pi(s) = \sum_a \pi(a \mid s) Q^\pi(s, a)$。
:::

::: {.col .fig}
@fig:ch14-rl-v-vs-q
:::
:::
:::

::: {.slide title="Bellman 期望方程与张量备份（Bellman Expectation Equations and Tensor Backup）"}
[递归的一步前瞻]{.kicker}

在第一步之后切开一条轨迹，并调用马尔可夫性质，就把这个无穷视界的和变成跨相邻状态的一个耦合线性系统：

$$V^\pi(s) = \sum_{a \in \mathcal{A}} \pi(a \mid s)\Big[r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\,V^\pi(s')\Big]$$

- **一步备份的括号：** 对任何一个价值向量 $\mathbf{V} \in \mathbb{R}^{|\mathcal{S}|}$，所有 $(s, a)$ 对上带括号的前瞻是一次矩阵–向量乘积：

@value-iter-the-expectation-form
:::

::: {.slide title="Bellman 最优方程（The Bellman Optimality Equations）"}
[刻画最优的玩法]{.kicker}

::: {.cols .vc}
::: {.col}
$$V^*(s) = \max_{a \in \mathcal{A}} \Big[r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\,V^*(s')\Big]$$

- **动作价值的最优性：** $Q^*(s, a) = r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) \max_{a'} Q^*(s', a')$。
- **基于模型的提取对无模型的提取：** 从 $V^*$ 提取 $\pi^*$ 需要用 $P$ 与 $r$ 做一次前瞻，而 $\pi^*(s) = \mathrm{argmax}_a Q^*(s, a)$ 不需要模型。
:::

::: {.col .fig}
@fig:ch14-rl-bellman-optimality
:::
:::
:::

::: {.slide title="把精确的与采样的 Bellman 备份画出来（Visualizing Exact and Sampled Bellman Backups）"}
[备份树图]{.kicker}

每一个 Bellman 方程都由根节点下面一步的价值来组装根处的价值：

![](../img/mdl-rl-backups.svg){.nostretch width=95%}

- **期望对最优（a–c）：** $V^\pi$ 与 $Q^\pi$ 对策略的动作 $\pi(a \mid s)$ 取平均，而最优算子把对动作的平均换成 $\max_a$（画成一段弧）。
- **采样的备份（d）：** 当 $P$ 未知时（§{sec_qlearning}），学习者跟随环境里实现出来的单次转移（蓝色），而不是对 $P(s' \mid s, a)$ 求和。
:::

::: {.slide title="价值迭代：扫描 Bellman 算子（Value Iteration: Sweeping the Bellman Operator）"}
[不动点迭代]{.kicker}

**Bellman 最优算子** $\mathcal{T}$ 把任何一张价值表 $V$ 映到它最好的一步前瞻 $(\mathcal{T}V)(s) = \max_a \big[r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)V(s')\big]$：

@value-iter-value-iteration-1

- **不动点的刻画：** 最优价值表 $V^*$ 满足 $V^* = \mathcal{T}V^*$；价值迭代从 $V_0 = \mathbf{0}$ 出发，并反复施加 $V_{k+1} = \mathcal{T}V_k$。
:::

::: {.slide title="平静冰上的波前传播（Wavefront Propagation on Calm Ice）"}
[确定性最短路的极限]{.kicker}

当转移是确定的时候，价值迭代把精确的价值从终点往回传播，每次扫描一个环：

::: {.cols .vc}
::: {.col}
- **平静冰上的闭式价值：** 一个绕洞的最短路要 $j$ 步的格子，其精确价值为 $V^*(s) = \gamma^{j-1}$。
- **六次扫描之内结束：** 第 $k$ 次扫描把距离为 $k$ 的所有格子定稿；起点格子（$j = 6$）在前五次扫描停留在 $0$，并在第 6 次锁定为 $\gamma^5 = 0.774$。
- **为什么打滑需要分析：** 随机的打滑造成环（例如 $14 \leftrightarrow 13$），把所有状态在无穷多次扫描上耦合在一起。
:::

::: {.col .fig}
![](../img/mdl-rl-value-wavefront.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Bellman 算子在上确界范数下的压缩（Contraction of the Bellman Operator in Sup Norm）"}
[为什么价值迭代总是收敛]{.kicker}

在上确界范数 $\|V\|_\infty = \max_s |V(s)|$ 里，$\mathcal{T}$ 把任何两张价值表之间的差距至少缩小 $\gamma$：

::: {.cols .vc}
::: {.col}
$$\|\mathcal{T}V - \mathcal{T}V'\|_\infty \leq \gamma\,\|V - V'\|_\infty$$

- **用两个不等式证明：** 首先，对 $P(\cdot \mid s, a)$ 取平均不能超过 $\max_{s'} |V(s') - V'(s')|$；其次，$|\max_a f(a) - \max_a g(a)| \leq \max_a |f(a) - g(a)|$。
- **几何地套在一起的球：** 从距离 $r_0 = \|V_0 - V^*\|_\infty$ 出发，第 $k$ 次扫描落进以 $V^*$ 为中心、半径为 $\gamma^k r_0$ 的上确界范数方块之内。
:::

::: {.col .fig}
![](../img/mdl-rl-contraction.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="唯一性、收敛速率与证书（Uniqueness, Convergence Rate, and Certificates）"}
[压缩的四个推论]{.kicker}

::: {.cols .vc}
::: {.col}
$$\|V_k - V^*\|_\infty \leq \frac{\gamma}{1 - \gamma}\,\|V_k - V_{k-1}\|_\infty$$

1. **唯一的不动点：** $V = \mathcal{T}V$ 且 $V' = \mathcal{T}V'$ 蕴含 $V = V' = V^*$。
2. **几何衰减：** 误差 $e_k \leq \gamma^k e_0$ 每次扫描缩小一个因子 $\gamma$。
3. **可观测的停止证书：** 用相继的迭代以及视界因子 $\gamma/(1-\gamma)$ 来界定真实距离。
:::

::: {.col .fig}
@fig:ch14-rl-stopping-certificate
:::
:::
:::

::: {.slide title="平静与打滑的最优价值及策略（Calm vs. Slippery Optimal Values and Policies）" layout="tight"}
[精确求解 FrozenLake]{.kicker}

在打滑的 FrozenLake 上运行价值迭代，回答了格子 9 的问题，并揭示随机的打滑如何剧烈地重塑最优行为：

::: {.cols .vc}
::: {.col}
- **安全在格子 9 胜出：** $Q^*(9, \textrm{down}) = 0.375$ 胜过 $Q^*(9, \textrm{right}) = 0.289$；避开洞 5，值得三次里有两次的侧向滑动。
- **价值处处更低：** 打滑把起点价值 $V^*(s_0)$ 从 $0.774$ 削到 $0.180$，即便紧挨终点的格子 14 也从 $1.000$ 降到 $0.724$。
:::

::: {.col .fig}
@!value-iter-value-iteration-2
:::
:::
:::

::: {.slide title="经验上的收敛对停止规则（Empirical Convergence vs. Stopping Rules）" layout="tight"}
[为精度出具证书]{.kicker}

::: {.cols .vc}
::: {.col}
把真实距离 $\|V_k - V^*\|_\infty$ 与先验界 $\gamma^k e_0$ 以及可观测的证书放在一起比较，就突出了一个常见的停止陷阱：

- **在原始变化上停止为时过早：** 当 $\|V_k - V_{k-1}\|_\infty \leq 10^{-6}$ 时停止，会在第 128 次扫描停下，而真实误差仍是 $1.1 \times 10^{-5}$（是容差的 $11$ 倍）。
- **证书是可靠的：** 等到 $\frac{\gamma}{1-\gamma}\|V_k - V_{k-1}\|_\infty \leq 10^{-6}$ 才停，停在第 164 次扫描，只比真实误差在第 158 次扫描穿过 $10^{-6}$ 晚 6 次扫描。
:::

::: {.col}
@!value-iter-value-iteration-3
:::
:::
:::

::: {.slide title="策略评估：扫描对直接的线性求解（Policy Evaluation: Sweeps vs. Direct Linear Solve）" layout="tight"}
[为一个固定策略打分]{.kicker}

::: {.cols .vc}
::: {.col}
- **线性的 Bellman 系统：** 在固定策略 $\pi$ 下，$V^\pi = r_\pi + \gamma P_\pi V^\pi$，其中 $P_\pi(s' \mid s) = \sum_a \pi(a \mid s)P(s' \mid s, a)$。
- **精确的矩阵求解：** 当 $\gamma < 1$ 时，$V^\pi = (I - \gamma P_\pi)^{-1}r_\pi$ 用一次 $O(|\mathcal{S}|^3)$ 的求解给出均匀策略的起点价值 $V(s_0) = 0.0078$。

:::

::: {.col .fig}
@fig:ch14-rl-linear-solve
:::
:::
:::

::: {.slide title="策略评估：扫描对直接的线性求解（代码）（Policy Evaluation: Sweeps vs. Direct Linear Solve (Code)）" layout="tight"}
[为一个固定策略打分]{.kicker}

@value-iter-policy-evaluation-1

:::

::: {.slide title="策略改进与策略迭代（Policy Improvement and Policy Iteration）"}
[Howard 的单调改进循环]{.kicker}

关于 $V^\pi$ 贪心地行动，即 $\pi'(s) = \mathrm{argmax}_a Q^\pi(s, a)$，保证在每一个状态都有单调的改进 $V^{\pi'}(s) \geq V^\pi(s)$：

@value-iter-policy-iteration-and-generalized-policy-iteration-1

- **经由单调性的证明：** 贪心保证 $\mathcal{T}^{\pi'}V^\pi = \mathcal{T}V^\pi \geq \mathcal{T}^\pi V^\pi = V^\pi$；反复施加单调算子 $\mathcal{T}^{\pi'}$，得到 $V^\pi \leq (\mathcal{T}^{\pi'})^k V^\pi \to V^{\pi'}$。
- **对平局安全的终止：** 当处处都有 $\max_a Q^\pi(s, a) \leq V^\pi(s) + \varepsilon$ 时停止，而不是去检查 `argmax` 的下标是否改变了（在格子 6 这样的平局动作上，下标可能循环）。
:::

::: {.slide title="广义策略迭代（GPI）（Generalized Policy Iteration (GPI)）"}
[把评估与改进交织起来]{.kicker}

策略迭代与价值迭代是**广义策略迭代**的两个极端，它把走向 $V^\pi$ 的价值评估步骤与走向 $\textrm{greedy}(V)$ 的贪心改进步骤交替进行：

::: {.cols .vc}
::: {.col}
- **策略迭代：** 在每一次贪心步之前完成精确评估（$V = V^\pi$）；在 FrozenLake 上，对均匀策略的价值所做的第一次贪心步就已经给出 $\pi^*$（总共 2 次求解）。
- **价值迭代：** 在改进之前只做一次评估扫描；为 $V^*$ 出具证书要 164 次扫描（$10{,}496$ 次备份），而它的贪心策略在第 14 次扫描就锁定为 $\pi^*$（$896$ 次备份）。
:::

::: {.col .fig}
![](../img/mdl-rl-gpi.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="顾及打滑的最优以 16 比 1 胜过最短路（Slip-Aware Optimum Beats Shortest Path 16 to 1）"}
[精确的成功率对蒙特卡洛成功率]{.kicker}

在 $\gamma = 1$ 下做 100 次扫描来评估策略，就给出在 Gymnasium 的 100 步限制之内到达终点的精确概率，并与 2,000 回合的蒙特卡洛展开相符：

@!value-iter-what-the-optimal-policy-looks-like-on-ice-2

- **悬殊的存活差距：** 顾及打滑的最优策略 $\pi^*$ 在 **$73.0\%$** 的回合里到达终点，平静冰的最短路是 **$4.5\%$**，随机玩法则是 **$1.4\%$**。
:::

::: {.slide title="最优策略为什么背离终点走（Why the Optimal Policy Walks Away from the Goal）"}
[逐格的风险分析]{.kicker}

求解 $(I - P_\pi^\top)\,\mathbf{v} = \mathbf{e}_{s_0}$ 以得到终止之前对各格子的期望访问，正好揭示回合在何处掉进洞里：

@!value-iter-the-optimal-policy-on-slippery-ice-1

- **把撞墙当作盾牌：** 在五个格子（0、1、3、4、14）里，$\pi^*$ 下令*朝向一堵墙*，于是意图方向变成留在原地，而两次垂直的打滑都远离那些洞。
- **指向远离终点：** 在四个格子（2、6、8、10）里，$\pi^*$ 指向远离终点的方向，把一步掉洞的风险在除格子 6 之外的所有地方降到 $0$（格子 6 两侧是洞 5 与 7），它全部 $22\%$ 的掉落都发生在那里。
:::

::: {.slide title="天真的靠近加成如何败坏最优的玩法（How Naive Approach Bonuses Corrupt Optimal Play）"}
[奖励塑造的核验]{.kicker}

在塑造后的 MDP $\tilde{r}(s, a) = r(s, a) + b \sum_{s'} P(s' \mid s, a)\mathbf{1}(\ell(s') < \ell(s))$ 上使用价值迭代，证明天真的进展加成在打滑的冰上破坏了 $\pi^*$：

@!mdp-model-based-versus-model-free

- **灾难性的绕圈（$b = 0.3$）：** 塑造后的最优在格子 14 下令*左*（`<`），以便穿梭回格子 13 去收割加成，挣得塑造后的价值 $2.15$，但**真实的终点价值是 $0.000$**。
- **基于势的不变性（Ng et al., 1999）：** 经由 $\tilde{r} = r + \gamma\Phi(s') - \Phi(s)$ 的塑造，把每一个策略的价值移动同一个 $-\Phi(s)$（$\tilde{V}^\pi = V^\pi - \Phi$），使 $\pi^*$ 保持不变。
:::

::: {.slide title="概念检查：Bellman 方程与压缩（Concept Check: Bellman Equations and Contraction）"}
[检查你的理解]{.kicker}

做一做这三道关于动态规划的题：

1. **格子 14 的 Bellman 方程：** 格子 14 在底墙上、位于终点的左侧。若 $\pi$ 在格子 14 下令*下*，用 $V^\pi(13)$ 与 $V^\pi(14)$ 写出 $V^\pi(14)$ 的 Bellman 期望方程。
2. **压缩与证书：** 若 $\gamma = 0.95$，且价值迭代相继的两次扫描满足 $\|V_k - V_{k-1}\|_\infty = 10^{-5}$，证书给 $\|V_k - V^*\|_\infty$ 加上的上界是什么？
3. **动作价值对状态价值：** 一旦我们收敛到了最优的那些表，为什么一个智能体可以在不知道 $P(s' \mid s, a)$ 的情况下从 $Q^*$ 最优地行动，而从 $V^*$ 行动却仍然需要 $P$？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 下令*下*会撞上底墙（留在 14），或向左滑到 13，或向右滑进终点（奖励 1，价值 0），三者概率各为 $1/3$：$V^\pi(14) = \frac{1}{3} + \frac{\gamma}{3}[V^\pi(13) + V^\pi(14)]$。
2. 由证书不等式，$\|V_k - V^*\|_\infty \leq \frac{\gamma}{1-\gamma}\|V_k - V_{k-1}\|_\infty = 19 \times 10^{-5} = 1.9 \times 10^{-4}$。
3. 因为 $Q^*(s, a)$ 已经对转移分布 $P(\cdot \mid s, a)$ 取过平均，贪心提取就只是 $\mathrm{argmax}_a Q^*(s, a)$，而 $V^*$ 仍需要计算 $r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)V^*(s')$。
:::
:::

::: {.slide title="小结：动态规划方法（Summary: Dynamic Programming Methods）"}
[要点]{.kicker}

| 方法 / 算子 | 数学上的更新 | 计算代价与保证 |
|:--|:--|:--|
| **Bellman 期望 $\mathcal{T}^\pi$** | $(\mathcal{T}^\pi V)(s) = \sum_a \pi(a \mid s)[r + \gamma \sum_{s'} P V(s')]$ | 线性的 $\gamma$-压缩；不动点 $V^\pi = (I - \gamma P_\pi)^{-1}r_\pi$ |
| **Bellman 最优 $\mathcal{T}$** | $(\mathcal{T}V)(s) = \max_a [r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)V(s')]$ | 在 $\|\cdot\|_\infty$ 下的非线性 $\gamma$-压缩；唯一不动点 $V^*$ |
| **价值迭代** | 从 $V_0 = \mathbf{0}$ 出发，$V_{k+1} = \mathcal{T}V_k$ | 每次扫描 $O(|\mathcal{S}|^2|\mathcal{A}|)$；误差 $\leq \frac{\gamma}{1-\gamma}\|V_k - V_{k-1}\|_\infty$ |
| **策略迭代** | 求解 $V^{\pi_k} = \mathcal{T}^{\pi_k}V^{\pi_k}$，令 $\pi_{k+1} = \mathrm{argmax}_a Q^{\pi_k}$ | 每次精确求解 $O(|\mathcal{S}|^3)$；在冰湖上于 2 轮外循环内收敛 |
| **势塑造** | $\tilde{r}(s, a, s') = r(s, a) + \gamma\Phi(s') - \Phi(s)$ | 把价值平移为 $\tilde{Q}^*(s, a) = Q^*(s, a) - \Phi(s)$，并精确保持 $\pi^*$ |
:::

