# 时序差分学习（Temporal-Difference Learning）
:label:`sec_qlearning`

上一节靠读取转移表（transition table），找出了穿越湿滑的湖的最好走法：对每一个格子（cell）、每一条指令（command），它都对智能体（agent）可能滑向的三个位置求和。被放到真实湖面上的智能体没有这样的表。它只能行动，看看自己落在哪里，再收下随之而来的奖励（reward）。每一步只向它展示一个后继（successor），由环境（environment）选定，而不是带概率的全部可能后继。智能体还能不能从这样的单次抽取里，学会每条指令有多好，并由此得到最好的策略（policy）？

预测价值（value）的答案是 Richard Sutton 在 1988 年找到的，选择动作（action）的答案是 Chris Watkins 在 1989 年找到的 :cite:`Sutton.1988,Watkins.1989,Watkins.Dayan.1992`。把智能体看到的那一个后继，当作它算不出的那个和的单样本估计（one-sample estimate），再把表中条目朝这个估计挪一小步。多次访问（visit）之后，这些步把样本（sample）平均掉，而这个平均就是动态规划（dynamic programming）的备份（backup）。得到的方法是 Q 学习（Q-learning），它不需要环境的模型（model）。用神经网络（neural network）代替这张表，它就变成下一章的深度 Q 学习（deep Q-learning）。

从样本中学习引出两个问题。样本有噪声（noise），所以步必须随着访问的积累而缩小；缩多快？智能体从未尝试的指令，其条目永远不会被更新，所以它必须继续尝试自己的表评得很差的指令。本节回答第一个问题，并用最简单的规则应付第二个：以一个很小的比率随机行动；:numref:`sec_exploration` 研究这条规则要付出什么代价。本节最后把同样的转移（transition）再用一次，用来估计转移表本身，并在这个估计里做规划（planning）。

```{.python .input #qlearning-temporal-differences-q-learning-and-exploration}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #qlearning-temporal-differences-q-learning-and-exploration}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #qlearning-temporal-difference-learning-1}
%%tab pytorch, jax
import gymnasium as gym
```

## 抽样备份（The Sampled Backup）

我们从价值迭代（value iteration）所解的那个方程出发，问其中哪一部分需要模型。

### 从 Bellman 算子到一个样本（From the Bellman Operator to One Sample）

:numref:`sec_valueiter` 中的价值迭代反复做同一个运算，即 Bellman 最优性备份（Bellman optimality backup）。改写成动作价值（action value）而不是状态价值（state value）之后，Bellman 算子（Bellman operator）$\mathcal{T}$ 把一张表 $Q$ 映成另一张表

$$
\begin{aligned}
(\mathcal{T}Q)(s, a) &= r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a) \max_{a' \in \mathcal{A}} Q(s', a'), \\
&\quad \textrm{for all } s \in \mathcal{S},\ a \in \mathcal{A}.
\end{aligned}
$$
:eqlabel:`eq_qlearning_operator`

$\mathcal{T}Q$ 的每一个条目，都是期望的即时奖励，加上从智能体落地之处起、按 $Q$ 贪心（greedy）行动的折扣价值（discounted value）。它的不动点（fixed point）是 $Q^*$，并且从任何一张表出发反复施加都会收敛到 $Q^*$，因为 $\mathcal{T}$ 把两张表之间的最大差缩小一个因子 $\gamma$，这就是 :numref:`sec_valueiter` 的压缩（contraction）论证用到动作价值上。

模型只在备份的一处进入，就是对后继 $s'$ 取平均。平均可以从样本来估计。设智能体站在 $s$，发出指令 $a$，收到奖励 $r$，并落到 $s'$。数 $r + \gamma \max_{a'} Q(s', a')$ 是随机的。在这片湖上，奖励本身也取决于智能体落在哪里。对后继和奖励取平均之后，这个数等于 $(\mathcal{T}Q)(s, a)$。因此一次转移就是备份中一个条目的无偏（unbiased）单样本估计。

这就是无模型控制（model-free control）学习 $Q$ 而不是 $V$ 的原因。状态价值备份 $V(s) \leftarrow \max_a [r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V(s')]$ 把最大值放在对 $s'$ 的平均之外。一次转移只说明一个动作做了什么，对其他动作括号里的内容只字不提，因此估不出它们的最大值。在 $Q$ 的形式里，每个动作有自己的条目，平均落在该条目之内，最大值只作用在表中已经有的数上。同一形式还使贪心策略（greedy policy）$\mathrm{argmax}_a Q(s, a)$ 成为表中一行的一次查找，同样不需要模型。

Q 学习把被访问的条目朝样本挪动一个分数 $\alpha$，这个样本称为它的目标（target）：

$$Q(s, a) \leftarrow (1 - \alpha)\, Q(s, a) + \alpha \big( r + \gamma \max_{a'} Q(s', a') \big).$$
:eqlabel:`q_learning`

步长（step size）$\alpha \in (0, 1]$ 说明要挪多远：$\alpha = 1$ 用目标替换该条目，较小的 $\alpha$ 则把许多目标平均起来。因为目标是用表自己在下一状态的估计造出来的，所以这次更新称为自举（bootstrap）。重排之后，改变量正比于单独一个数，

$$\delta = r + \gamma \max_{a'} Q(s', a') - Q(s, a), \qquad Q(s, a) \leftarrow Q(s, a) + \alpha\, \delta.$$
:eqlabel:`eq_td_error`

数 $\delta$ 是时序差分误差（temporal-difference error） :cite:`Sutton.1988`：这一对在一步之后看起来值多少，减去这一步之前表上所写的。:numref:`fig_rl_backups` 的（d）画出了这个替换。精确备份对每一个后继求和；抽样备份沿着观察到的那一次转移走，并在下一状态保留最大值。

自举是一种选择。蒙特卡洛（Monte Carlo）估计一直等到回合（episode）结束，用实现了的回报（return）作为 $Q(s_t, a_t)$ 的目标。这个目标对产生该回合的策略的价值是无偏的，但它带着此后每一次转移的随机性。时序差分目标只向前看一步，其余交给这张表。表还不准确时它是有偏的（biased），方差通常却小得多 :cite:`Sutton.1988,Sutton.Barto.2018`。Q 学习在一步目标上再加最大值，于是估计的是 $Q^*$，而不是采集数据的那条策略的价值。

### 手算一次转移（One Transition by Hand）

从湿滑的湖上全零的表出发，取 $\gamma = 0.95$，为了算术方便取 $\alpha = 0.5$。在智能体第一次到达终点（goal）之前，每个目标都是零，因为别处的奖励都是零，而它能够用来自举的每一个条目也是零。设第一次成功来自格子 $14$，指令向右（right）滑进终点，即格子 $15$，概率为 $1/3$。终点是终止（terminal）的，所以目标只有奖励本身，并且

$$Q(14, \textrm{right}) \leftarrow 0.5 \cdot 0 + 0.5 \cdot 1 = 0.5.$$

表中其余条目都不变。稍后智能体站在格子 $13$，发出向右，并滑到 $14$。它的目标是 $0 + 0.95 \cdot \max_{a'} Q(14, a') = 0.95 \cdot 0.5 = 0.475$，所以 $Q(13, \textrm{right}) \leftarrow 0.5 \cdot 0.475 \approx 0.24$。在 $14$ 上的更新之前，从 $13$ 出发的同一次转移什么也教不会智能体。于是价值从终点沿着智能体恰好走出的转移，每次访问倒流一格。价值迭代则每次扫描（sweep）倒流一格，并且一次走完全部转移。

目标是有噪声的。若智能体下一步在 $14$ 上发出向右，并向上滑到格子 $10$，而那里的条目仍是零，则目标是 $0$，$Q(14, \textrm{right}) \leftarrow 0.25$。该条目在目标 $1$ 和 $0$ 之间跳动，后来又在从格子 $10$ 和 $14$ 自举出来的价值之间跳动。只有这些目标的平均才是备份，而步长该以多快的速度缩小才能形成这个平均，就是下面步长一节的主题。

### 最小二乘与双重抽样（Least Squares and Double Sampling）

这样有噪声的步为什么会走到某处？把表固定住，再对后继和奖励把时序差分误差取平均：

$$\mathbb{E}[\delta \mid s, a] = (\mathcal{T}Q)(s, a) - Q(s, a).$$

期望中的更新 $Q(s, a) \leftarrow Q(s, a) + \alpha \big((\mathcal{T}Q)(s, a) - Q(s, a)\big)$，是价值迭代在这一个条目上的一步阻尼步（damped step）。Q 学习就是一次只执行一个抽样条目的价值迭代，每一步都被均值为零的噪声扰动。

拟合过回归（regression）模型的读者会反对说，把一张表拟合到目标上，自然的办法是最小二乘（least squares）。给定 $N$ 条记录下来的转移 $(s_i, a_i, r_i, s_i')$，我们可以用梯度下降（gradient descent）最小化平方时序差分误差，

$$\ell(Q) = \frac{1}{N} \sum_{i=1}^{N} \Big( Q(s_i, a_i) - r_i - \gamma \max_{a'} Q(s_i', a') \Big)^2.$$
:eqlabel:`q_learning_optimization_problem`

一项的梯度有两部分：一部分穿过 $Q(s_i, a_i)$，一部分穿过目标内部的最大值。更新 :eqref:`eq_td_error` 保留第一部分、丢掉第二部分，把目标按住不动。因此它称为半梯度（semi-gradient）步，它并不是 $\ell$ 上的梯度下降。

丢掉第二部分，正是 Q 学习得以正确的原因。设数据中每一对 $(s, a)$ 以频率 $d(s, a)$ 出现，这是采集数据的策略的访问分布（visitation distribution），并且这样的数据有无穷多。在 $(s, a)$ 上取条件，把每一个期望平方项拆成其均值的平方与目标的方差（variance）：

$$
\begin{aligned}
L(Q) &= \mathbb{E}_{(s, a) \sim d} \Big[ \big( Q(s, a) - (\mathcal{T}Q)(s, a) \big)^2 \Big] \\
&\quad + \mathbb{E}_{(s, a) \sim d} \Big[ \textrm{Var} \big( r + \gamma \max_{a'} Q(s', a') \bigm| s, a \big) \Big].
\end{aligned}
$$
:eqlabel:`eq_double_sampling`

第一项是平方 Bellman 残差（Bellman residual），在 $Q^*$ 处为零。第二项是目标在后继和奖励上的方差，只要转移是随机的，它就依赖于 $Q$。最小化 $L$ 是在较小的残差与变化更小的目标之间做权衡（trade-off），所以它的最小值点不必是 $Q^*$。三个状态可以看出扭曲的方向。从 $s$ 出发，唯一的动作以各 $1/2$ 的概率通向 $u_1$，它付出 $1$ 并终止，或通向 $u_2$，它付出 $0$ 并终止；因此 $Q^*(u_1) = 1$，$Q^*(u_2) = 0$，$Q^*(s) = \gamma/2$。$s$ 处目标的方差是 $\gamma^2 (Q(u_1) - Q(u_2))^2/4$，$L$ 的最小值点把它压低的办法，是把两个后继价值朝彼此拉近，离开 $1$ 和 $0$。习题 :exref:`ex_qlearning-double-sampling-counterexample` 计算拉开多远。

残差梯度（residual-gradient）方法沿着平方残差的完整梯度下降，它们遇到同一个困难 :cite:`Baird.1995`。该梯度的无偏估计需要同一对的两个独立后继，一个放进目标，一个放进导数，而活在一条轨迹（trajectory）里的智能体只看得到一个。这就是双重抽样问题（double-sampling problem）。转移和奖励都是确定性（deterministic）的时候，方差项消失，两种做法一致。把目标按住不动，在网络里又以另一种形式回来：一个更新得很慢的第二份网络，专门用来计算目标，即 :numref:`sec_dqn` 的目标网络（target network）。

### 步长与收敛（Step Sizes and Convergence）

前面手算的那次转移表明，一个条目会收到一串有噪声的目标 $y_1, y_2, \ldots$。把它们合在一起的最朴素办法是取平均。取步长 $\alpha_n = 1/n$，在该对被第 $n$ 次访问时，更新写成 $Q_n = Q_{n-1} + (y_n - Q_{n-1})/n = \big((n-1) Q_{n-1} + y_n\big)/n$，并由归纳得到

$$Q_n = \frac{1}{n} \sum_{k=1}^{n} y_k,$$

即这些目标的样本均值（sample mean），不论初值是什么。若这些目标是均值固定的独立抽取，则由大数定律（law of large numbers），该条目会收敛到那个均值。Robbins 与 Monro 给出了递减步长在一般情况下具有这一效果的条件 :cite:`Robbins.Monro.1951`：

$$\sum_{n=1}^{\infty} \alpha_n = \infty, \qquad \sum_{n=1}^{\infty} \alpha_n^2 < \infty.$$

第一个条件让这些步可以走出任意距离，于是初值被忘掉。第二个条件使累积的噪声有限。样本均值 $\alpha_n = 1/n$ 两个都满足。常数步长违反第二个，它的条目会一直在均值附近波动，当 $\alpha$ 较小时方差的量级是 $\alpha$。

**命题（表格 Q 学习的收敛）。** 设状态集与动作集有限，奖励有界，且 $\gamma < 1$。若每一对 $(s, a)$ 都被更新无穷多次，且其步长满足 Robbins–Monro 条件，则 $Q$ 以概率 1 收敛到 $Q^*$ :cite:`Watkins.Dayan.1992,Jaakkola.Jordan.Singh.1994,Tsitsiklis.1994`。

单靠平均证明不了这一点，因为目标是从正在学习的那张表算出来的，并没有固定的均值。残差梯度下降也有一个在不动点处消失的期望步，只是那个不动点是错的。把 Q 学习单独挑出来的是压缩：不论当前的误差是什么，期望中的这一步都会把其中最大的那个缩小，而步长条件又使这些步周围的噪声被平均掉。

在平稳的冰（calm ice）上，每条指令都走到它所说的地方，每一对只有一个后继，目标也不带转移噪声。常数 $\alpha$ 的更新于是是一次阻尼备份，$Q(s, a) \leftarrow (1 - \alpha) Q(s, a) + \alpha (\mathcal{T}Q)(s, a)$，用到全部条目上时，压缩模是 $(1 - \alpha) + \alpha \gamma < 1$。这时大到 $\alpha = 0.9$ 的一步也是安全的。

这些条件说的是极限，不是一份有限的预算（budget）。样本均值给每个目标同样的权重，包括那些从一张几乎还是零的表算出来的早期目标，在这片湖上它们小得太多。取 $\alpha_n = 1/n$ 时，Q 学习需要的更新次数可以随 $1/(1 - \gamma)$ 指数（exponential）增长，这里是 $20$；取 $\alpha_n = 1/n^\omega$、$1/2 < \omega < 1$ 时，它只多项式（polynomial）增长 :cite:`EvenDar.Mansour.2003`。下面我们检验 $\alpha_n = 1/(1 + n)$，也就是把零初值再算作一个目标的样本均值。我们的默认 $\alpha_n = 1/(1 + 0.1\, n)$ 也满足两个条件，而且它的步长趋向样本均值的十倍。它把后面的目标加权得更重，第 $k$ 个大约正比于 $k^9$（习题 :exref:`ex_qlearning-step-sizes`），于是估计跟着正在变好的目标走。

### 终止掩码（Terminal Masking）

在回合式（episodic）任务上，目标需要一处修正。终止状态，这里是冰洞（hole）或终点，没有未来，所以它的延续价值是零，目标里只含即时奖励：

$$
\begin{aligned}
Q(s, a) &\leftarrow Q(s, a) \\
&\quad + \alpha \Big( r + \gamma\, \big(1 - \mathbf{1}(s' \textrm{ terminal})\big) \max_{a' \in \mathcal{A}} Q(s', a') - Q(s, a) \Big).
\end{aligned}
$$

掩码用的是 `terminated`，不是 `truncated`。正如 :numref:`sec_mdp` 所解释的，时间限制是在一个过程本来还会继续的状态上停止记录，所以它的延续并不是零。把截断（truncation）当成终止，会教这张表说：每一个长回合的最后一格都毫无价值。在代码里，这一修正是一个因子，`gamma * (1 - terminated) * Q[s_next].max()`。

## 湿滑的湖上的 Q 学习（Q-Learning on the Slippery Lake）

现在我们在 :numref:`sec_mdp` 的湿滑的湖上运行这一更新，取 $\gamma = 0.95$，并对照 :numref:`sec_valueiter` 的精确解来打分。学习器只通过 `reset` 和 `step` 接触环境。模型 `mdp`、最优价值 `V_star`、最优动作价值 `Q_star`（$V^*$ 的一次备份）和最优策略 `pi_star` 只用于打分。

```{.python .input #qlearning-the-implementation-1}
%%tab pytorch, jax
gamma, num_episodes, num_seeds = 0.95, 4000, 5
env = gym.make('FrozenLake-v1', is_slippery=True)
mdp = d2l.TabularMDP.from_gym(env, gamma)
V_star = d2l.value_iteration(mdp, num_iters=1000)[-1]
Q_star = mdp.backup(V_star)
pi_star = Q_star.argmax(axis=1)
```

### 行为策略（The Behavior Policy）

Q 学习在学习的同时需要一条选择动作的规则，即它的行为策略（behavior policy）$\pi_e$。按当前的表贪心行动会在两处失败。在全零的表上，每一行都是四路并列（tie），而 `np.argmax` 返回第一个下标，所以贪心的智能体会一直发出向左（left），永远找不到终点。当前条目偏低的动作也永远不会被尝试，于是它的条目永远不会被更新，低估就成了永久的。最简单的修补是以一个小概率 $\epsilon$ 随机行动：

$$\pi_e(a \mid s) = \begin{cases} 1 - \epsilon + \epsilon/|\mathcal{A}| & a = \mathrm{argmax}_{a'} Q(s, a'), \\ \epsilon/|\mathcal{A}| & \textrm{otherwise}. \end{cases}$$
:eqlabel:`epsilon_greedy`

这就是 $\epsilon$-贪心（epsilon-greedy）策略。它以概率 $\epsilon$ 进行探索（exploration），否则采取贪心动作，并在 argmax 的并列里均匀随机地打破并列。这个函数先抽一个均匀随机数来决定走哪一种，再挑选一个随机动作，或极大值集合中的一个随机成员：

```{.python .input #qlearning-the-implementation-3}
%%tab pytorch, jax
def epsilon_greedy(q, epsilon, rng):  #@save
    """Explore with probability epsilon, else act greedily on the values q."""
    if rng.random() < epsilon:
        return int(rng.integers(len(q)))
    # Ties are coin flips: np.argmax would always pick action 0 on a zero
    # table, and an agent that only ever moves left never finds the goal.
    return int(rng.choice(np.flatnonzero(q == q.max())))
```

一张什么都不知道的表应当大量探索，一张已经差不多正确的表则应当以利用（exploitation）为主。因此我们让 $\epsilon$ 在训练过程中下降。`linear_schedule` 把一个起始值、一个终止值和步数变成步的函数，先线性插值，然后保持在终止值：

```{.python .input #qlearning-the-implementation-2}
%%tab pytorch, jax
def linear_schedule(start, end, num_steps):  #@save
    """step -> value, interpolated from start to end, then held at end."""
    return lambda step: end + (start - end) * max(0.0, 1.0 - step / num_steps)
```

### 学习循环（The Learning Loop）

`q_learning` 带着终止掩码运行更新 :eqref:`q_learning`。它接收表 `Q` 和访问计数表 `visits`，并就地修改二者。计数通过函数 `alpha(n)` 设定每一对的步长，之后再记下哪些对被尝试过。探索率是回合的函数 `epsilon(k)`，默认在训练的前一半从 $1$ 降到 $0.05$，此后保持在 $0.05$。循环体选择一个动作，观察一次转移，并把一个条目改变 $\alpha\delta$；这个函数逐个产出每个回合的回报：

```{.python .input #qlearning-the-implementation-4}
%%tab pytorch, jax
def q_learning(seed, Q, visits, env, num_episodes, gamma,  #@save
               alpha=lambda n: 1 / (1 + 0.1 * n), epsilon=None):
    """Tabular Q-learning; updates Q in place, yields each episode's return.
    `alpha(n)` is the step size at the n-th visit of a pair; `epsilon(k)` is
    the exploration rate in episode k (default: 1 to 0.05 over the first
    half of the episodes, then held)."""
    rng = np.random.default_rng(seed)
    if epsilon is None:
        epsilon = linear_schedule(1.0, 0.05, num_episodes // 2)
    env.reset(seed=seed)
    for episode in range(num_episodes):
        s, done, ret = env.reset()[0], False, 0.0
        while not done:
            a = epsilon_greedy(Q[s], epsilon(episode), rng)
            s_next, r, terminated, truncated, _ = env.step(a)
            visits[s, a] += 1
            delta = r + gamma * (1 - terminated) * Q[s_next].max() - Q[s, a]
            Q[s, a] += alpha(visits[s, a]) * delta
            s, done, ret = s_next, terminated or truncated, ret + r
        yield ret
```

本节的每一个单元格都是普通的 NumPy，因为一张表只需要下标算术。我们为每个随机种子（seed）训练一张表，共 $4{,}000$ 个回合，并画出每个回合的回报：

```{.python .input #qlearning-the-implementation-5}
%%tab pytorch, jax
Q = np.zeros((num_seeds, mdp.num_states, mdp.num_actions))
visits = np.zeros_like(Q)
returns = np.array([list(q_learning(k, Q[k], visits[k], env, num_episodes,
                                    gamma)) for k in range(num_seeds)])
d2l.plot_curves({'Q-learning': returns}, xlabel='episode',
                ylabel='return per episode', smooth=200)
```

曲线上的每一点，都是以该点结束的 $200$ 个回合的平均，所以曲线从第 $200$ 个回合开始；色带跨过各次种子。成功还稀少时回报停在零附近，随着价值从终点倒流而上升，并在 $0.5$ 附近变平，此时探索率已在第 $2{,}000$ 个回合触到底。

### 学到的表与精确解（The Learned Table and the Exact Solution）

回报靠近 $0.5$ 算好吗？:numref:`sec_valueiter` 的最优策略在 $100$ 步的限制内大约有 $73\%$ 的时候到达终点。它最大化的是折扣回报，而折扣奖励的是速度，所以一条忽略折扣的策略成功次数大约再高出一个百分点。何况训练曲线量的是行为策略，它仍然每二十步就有一步随机行动，所以它并不给这张表本身打分。

因为这里的模型是已知的，我们可以精确地给这张表打分。取 $\gamma = 1$，并且只在终点给出奖励 $1$，则起始状态的价值就是到达终点的概率。从零出发做 $100$ 次扫描，`policy_evaluation`（:numref:`sec_valueiter`）算出 $100$ 步之内到达终点的概率，`success` 则把这件事包起来，用于一条以每个状态一行动作概率给出的策略。掩码 `live` 标出智能体采取行动的格子，`greedy` 保存每张表的贪心策略。这个单元格打印每张表的价值误差和动作价值误差、一个贪心动作在 $Q^*$ 下所放弃的最大价值、精确的成功率、$\pi^*$ 以概率 $0.05$ 随机行动时的成功率，以及一次运行用掉的步数：

```{.python .input #qlearning-reading-the-curve-honestly-1}
%%tab pytorch, jax
lake1 = d2l.TabularMDP.from_gym(env, 1.0)    # gamma = 1: V(s0) = P(goal)
success = lambda pi: d2l.policy_evaluation(lake1, pi, 100)[-1][0]
live = ~np.isin(env.unwrapped.desc.flatten(), [b'H', b'G'])  # agent acts
greedy = np.eye(mdp.num_actions)[Q.argmax(axis=-1)]    # (seed, s, a)
optimal = np.eye(mdp.num_actions)[pi_star]
taxed = 0.95 * optimal + 0.05 / mdp.num_actions        # pi* at epsilon = 0.05
v_err = np.abs(Q.max(axis=-1) - V_star).max(axis=-1)   # one entry per seed
q_err = np.abs(Q - Q_star)[:, live].max(axis=(1, 2))
regret = (V_star - (greedy * Q_star).sum(-1)).max(-1)  # what greedy gives up
wins = [success(g) for g in greedy]
for name, per_seed in [('max_s |V_Qhat(s) - V*(s)|', v_err),
                       ('max_(s,a) |Qhat - Q*|', q_err),
                       ('max_s V*(s) - Q*(s, greedy)', regret),
                       ('greedy success in 100 steps', wins)]:
    print(f'{name:>27}: {np.round(per_seed, 3)}')
steps = np.median(visits.sum(axis=(1, 2)))
print(f'success of pi* {success(optimal):.3f}, of pi* at epsilon = 0.05 '
      f'{success(taxed):.3f}; median environment steps {steps:,.0f}')
```

第三行对每一个种子都是零：没有一个格子上，学到的贪心动作会在 $Q^*$ 下损失价值，所以每条贪心策略在并列的意义下都是最优的，并以精确的 $73\%$ 成功，与 $\pi^*$ 相同。这是典型的一次运行，不是在这份预算下的保证。大约八次运行里有一次，某些贪心动作在 $4{,}000$ 个回合之后仍然次优，通常代价很小（成功率从 $71\%$ 到 $74\%$）。在罕见的最坏情形里，智能体在起点仍偏好向右，成功不到一半的时间。那里两个最好的动作相差不到 $0.01$，这是在 $Q^*$ 里，这次运行的估计又偏低，而偏低的估计纠正得很慢，因为贪心规则只在探索时才尝试那个动作。价值误差在各次种子上停留在大约 $0.03$ 以内，相对的是 $V^*$。动作价值误差要大上好几倍，大约从 $0.05$ 到 $0.17$：贪心策略不采取的那些动作，其条目主要在智能体探索时才被更新，所以它们平均到的目标更少。

被迫每二十步随机行动一次时，$\pi^*$ 自己也只有大约 $54\%$ 的时候成功。训练曲线在 $0.5$ 附近的平台，是探索的这笔代价，不是这张表的缺陷。

一次运行通常大约用掉 $96{,}000$ 个环境步。价值迭代认证了 $V^*$，用的是 $164$ 次扫描、每次 $64$ 个备份，大约 $10{,}500$ 个备份，但这两个计数量的是不同的东西：一次备份读转移表的一整行，而一步只揭示一个抽样后继。习题 :exref:`ex_qlearning-samples-backups` 在把这些信息需求写明确之后比较二者。

第一个种子学到的价值与箭头，并排放在精确解旁边：

```{.python .input #qlearning-reading-the-curve-honestly-2}
%%tab pytorch, jax
d2l.show_grid(env.unwrapped.desc, np.stack([Q[0].max(-1), V_star]),
              np.stack([Q[0].argmax(-1), pi_star]),
              titles=['Q-learning, seed 0', 'value iteration'])
```

学到的箭头重现了 :numref:`sec_valueiter` 那条顾及打滑的策略，只有格子 $6$ 例外：Q 学习在那里发出向右，$\pi^*$ 发出向左。格子 $6$ 夹在冰洞 $5$ 和 $7$ 之间，两条指令在 $Q^*$ 下价值相等，所以分歧只是一次精确并列的不同裁决。价值在智能体常去的格子上最准确，在很少访问的右上角则更粗。

### 步长调度的比较（Step-Size Schedules Compared）

在平稳的冰上，目标不带转移噪声，上面的压缩论证允许常数步 $\alpha = 0.9$。这时回合预算的八分之一几乎总是够用，而这里最终那张表的贪心策略在每一个回合都到达终点：

```{.python .input #qlearning-reading-the-curve-honestly-3}
%%tab pytorch, jax
calm = gym.make('FrozenLake-v1', is_slippery=False)
table = np.zeros((mdp.num_states, mdp.num_actions))
calm_visits = np.zeros_like(table)
list(q_learning(0, table, calm_visits, calm, 512, gamma,  # fills table
                alpha=lambda n: 0.9))
print(f'calm ice, 512 episodes ({calm_visits.sum():,.0f} steps), alpha = 0.9: '
      f'greedy policy succeeds '
      f'{d2l.evaluate(calm, lambda s, rng: int(table[s].argmax()), 100):.0%}')
```

平稳冰面上的一次运行大约用掉 $3{,}500$ 个环境步，湿滑冰面上的一次运行则大约是 $96{,}000$。在罕见的失败运行里，智能体到达终点的次数太少，价值还没有倒流回起点，这是 :numref:`sec_exploration` 所研究的探索失败。代价的大部分是转移噪声定下的，不是学习规则。在湿滑的冰上，步长就重要了。我们在相同的种子上比较三种调度（schedule），跟踪一个条目 $Q(s_0, \textrm{left})$，它的精确值 $0.180$ 是起点在 $\pi^*$ 下的价值。图上画出种子上的中位数（median），色带从最小画到最大：

```{.python .input #qlearning-reading-the-curve-honestly-4}
%%tab pytorch, jax
a0 = int(pi_star[0])          # FrozenLake's actions: left, down, right, up
trace = {}
for name, alpha in [('0.9 (constant)', lambda n: 0.9),
                    ('1/(1 + 0.1 n)', lambda n: 1 / (1 + 0.1 * n)),
                    ('1/(1 + n)', lambda n: 1 / (1 + n))]:
    runs = []
    for seed in range(num_seeds):
        Qa = np.zeros_like(Q[0])  # updated in place: read after each episode
        runs.append([Qa[0, a0] for _ in q_learning(
            seed, Qa, np.zeros_like(Qa), env, num_episodes, gamma, alpha)])
    trace[f'alpha = {name}'] = np.array(runs)
    print(f'alpha = {name:>14}: final estimates {np.round(runs, 3)[:, -1]}')
print(f'peak of each 1/(1 + 0.1 n) run:  '
      f'{np.round(trace["alpha = 1/(1 + 0.1 n)"].max(axis=1), 3)}')
d2l.plot_curves(trace, xlabel='episode', ylabel='estimate of Q(s0, left)',
                reference=Q_star[0, a0])
```

常数步永远安定不下来。每一个目标都把估计挪过其误差的 $90\%$，所以 $4{,}000$ 个回合之后，最终估计在 $0.180$ 周围散得很开，从接近 $0.05$ 到高于 $0.25$。默认调度在典型运行里停在与精确值相差大约 $0.02$ 以内。调度 $1/(1 + n)$ 同样满足 Robbins–Monro 条件，可是在这份预算下每一次运行都停在 $0.03$ 以下，只有精确值的六分之一，因为从全零的表算出来的早期目标仍保留着全部权重。这就是 Even-Dar 与 Mansour 所预言的那种慢速率。这些条件保证的是极限；它们并不为有限预算挑选调度。

### 估计与数据采集之间的反馈（Feedback between Estimation and Data Collection）

行为策略依赖于当前的估计，所以估计里的误差会改变下一步采集哪些数据。若 $Q(s, a)$ 太大，$\epsilon$-贪心策略就更常选择 $a$，并收集那些目标会把估计往下拉的转移。若 $Q(s, a)$ 太小，这个动作只在智能体探索时才被尝试，而且正如上面那次运行所示，误差纠正得很慢。于是高估（overestimate）会自行纠正，低估则不会，这也是上面那次偏低的运行要花这么久才改掉它的第一个动作的原因。

在更新的一个不动点上，对行为策略访问的每一对，期望中的修正都消失：那里 $Q(s, a) = (\mathcal{T}Q)(s, a)$。这还不是最优性方程（optimality equation），因为 $\mathcal{T}Q$ 内部的最大值仍然扫过那些从未被访问、因而从未被约束的条目。一张表可以在被访问的对上满足这些方程，同时仍然是错的，这就是收敛结果要求每一对都被尝试的原因。从一份固定的转移日志（log）里学习的智能体完全失去这种反馈（feedback）；下一章会回到那种情形。

## 异策略学习（Off-Policy Learning）

目标里的最大值使 Q 学习在遵循一条策略的同时，学习关于另一条策略的事情。下面两小节给这个性质以及随之而来的偏差命名。

### 异策略目标与 SARSA（The Off-Policy Target and SARSA）

:eqref:`eq_td_error` 里的 $\max_{a'}$ 评估的是贪心的延续，与行为策略下一步在 $s'$ 采取哪个动作无关。因此 Q 学习是异策略的：数据来自探索策略 $\pi_e$，它估计的却是贪心策略的价值。同策略（on-policy）的替代做法，从动作 $a'$ 上自举，也就是行为策略在 $s'$ 实际选择的那个，

$$\delta = r + \gamma\, Q(s', a') - Q(s, a).$$
:eqlabel:`eq_qlearning_sarsa`

这个方法称为 SARSA，得名于每次更新所用的元组 $(s, a, r, s', a')$ :cite:`Rummery.Niranjan.1994,Sutton.Barto.2018`。对一条固定的行为策略，期望中的 SARSA 更新以 $\pi_e$ 的 Bellman 期望方程（Bellman expectation equation）为不动点，所以 SARSA 学习的是 $Q^{\pi_e}$，即把随机动作也算进去的探索策略的价值。在湿滑的湖上，一个把 $\epsilon = 0.05$ 保持下去的 SARSA 智能体，会把冰洞旁边的格子估得低于 $\pi^*$ 在那里达到的价值，因为它自己的随机步有时会掉进去。Q 学习可以持续探索，同时仍然报告一条与 $\pi^*$ 一致的贪心策略，正如上面所做的那样。同一性质还让它能从较早的经验（experience）、从另一个智能体或从一份固定日志里学习，只要数据覆盖贪心策略所需要的那些对。用网络代替表之后，这种灵活性会使学习不稳定，如下一章所示。

### 最大化偏差（Maximization Bias）

有噪声的估计的最大值，倾向于超过它们均值的最大值，因为最大值挑出的是误差恰好为正的那些条目。由于最大值是凸（convex）的，$\mathbb{E}[\max_{a'} \hat{Q}(s', a')] \geq \max_{a'} \mathbb{E}[\hat{Q}(s', a')]$，而每一个从有噪声的一行上自举的目标都继承了这种最大化偏差。上面的步长轨迹显示了这一点。在默认调度下，$Q(s_0, \textrm{left})$ 的估计先爬到 $0.180$ 之上，然后才安定下来。没有噪声的话，估计做不到这一点。从全零的表出发，奖励又从不为负，每一次精确备份都只能把价值朝 $Q^*$ 抬高，所以价值迭代是从下方逼近 $0.180$。中位数轨迹却停在大约 $0.22$ 或更高，从第 $500$ 个回合直到第 $1{,}500$ 个回合；噪声穿过最大值，把它推了上去。打印出来的各次运行的峰值大约落在 $0.2$ 到 $0.33$ 之间，在十二个种子上，大多数运行都以这种方式过冲，从几个百分点到超过十分之一。常数步的估计更吵，过冲得更远，在前一千个回合的大部分时间里到了大约 $0.5$。

随着表格估计收敛，这个偏差会缩小，但在函数逼近（function approximation）下它可以持续存在，因为那里的噪声并不消失。双 Q 学习（double Q-learning）保留两个估计器，用一个来选择取最大的动作，用另一个来评估它，从而去掉向上的偏差，尽管它的估计可以偏低 :cite:`vanHasselt.2010`。习题 :exref:`ex_qlearning-maximization-bias` 在一个该偏差会误导智能体的任务上把它做出来。

## 在学到的模型中规划（Planning in a Learned Model）

Q 学习把每次转移只用一次。它挪动一个条目就丢掉样本，而下一次终点的价值改变时，旧的转移已经不在那里把改变倒传回去。同样的转移其实可以计数。设 $N(s, a, s')$ 计数从 $s$ 出发、在 $a$ 之下、到达 $s'$ 的已观察转移，并且 $N(s, a) = \sum_{s'} N(s, a, s')$。这些计数给出一个估计的模型，

$$
\begin{aligned}
\hat{P}(s' \mid s, a) &= \frac{N(s, a, s')}{N(s, a)}, \\
\hat{r}(s, a) &= \frac{1}{N(s, a)} \sum_{\textrm{visits of } (s, a)} r,
\end{aligned}
$$

即每个后继的经验频率（empirical frequency），以及每一对的平均奖励。在 $(\hat{P}, \hat{r})$ 上做价值迭代，把估计当成精确的来对待，称为确定性等价（certainty equivalence）。它把没有模型的问题变回 :numref:`sec_valueiter` 的问题。

`Counts` 包装一个环境：它把每一步原样传过去，并记录 $N(s, a, s')$ 与奖励之和。因为 `q_learning` 只通过 `reset` 和 `step` 接触环境，它在这个包装器（wrapper）上原样运行，并学到与没有包装器时相同的表。`learned_model` 把计数除成 $\hat{P}$ 和 $\hat{r}$，并以 `d2l.TabularMDP` 返回。从未尝试过的那些对的行保持为零，所以规划器把它们当成毫无价值的死路：

```{.python .input #qlearning-planning-in-a-learned-model-1}
%%tab pytorch, jax
class Counts(gym.Wrapper):
    """Pass every step through and count it: N[s, a, s'] and summed rewards."""
    def __init__(self, env):
        super().__init__(env)
        n_s, n_a = env.observation_space.n, env.action_space.n
        self.N, self.R = np.zeros((n_s, n_a, n_s)), np.zeros((n_s, n_a))

    def reset(self, **kwargs):
        self.s, info = self.env.reset(**kwargs)
        return self.s, info

    def step(self, a):
        s_next, r, terminated, truncated, info = self.env.step(a)
        self.N[self.s, a, s_next] += 1
        self.R[self.s, a] += r
        self.s = s_next
        return s_next, r, terminated, truncated, info

def learned_model(counts, gamma):
    """Certainty equivalence: the empirical kernel and mean rewards."""
    n = np.maximum(counts.N.sum(axis=-1), 1)   # unvisited pairs: zero rows
    return d2l.TabularMDP(counts.N / n[..., None], counts.R / n, gamma)
```

模型对数据的使用好多少？我们给 Q 学习一份 $500$ 个回合的短预算和一份 $2{,}000$ 个回合的长预算，每一次都是带自己探索调度的完整运行。在每次运行的转移上，我们比较两张表：Q 学习学到的那张，以及估计模型的动作价值，也就是它的价值迭代解的一次备份。`grade` 返回一张表相对 `V_star` 的上确界范数（sup-norm）价值误差，以及其贪心策略由 `success` 算出的精确成功率：

```{.python .input #qlearning-planning-in-a-learned-model-2}
%%tab pytorch, jax
def grade(Q, V_star, success):   # sup-norm error, success of greedy policy
    return (np.abs(Q.max(axis=-1) - V_star).max(),
            success(np.eye(Q.shape[-1])[Q.argmax(axis=-1)]))

for budget in [500, 2000]:
    rows = []
    for seed in range(num_seeds):
        counts, Qs = Counts(env), np.zeros((mdp.num_states, mdp.num_actions))
        list(q_learning(seed, Qs, np.zeros_like(Qs), counts, budget,
                        gamma))                    # fills Qs and the counts
        model = learned_model(counts, gamma)
        Q_model = model.backup(d2l.value_iteration(model, 500)[-1])
        rows.append([counts.N.sum(), *grade(Qs, V_star, success),
                     *grade(Q_model, V_star, success)])
    n, err_q, win_q, err_m, win_m = np.median(rows, axis=0)
    print(f'{budget} episodes, median {n:,.0f} steps '
          f'(medians over {num_seeds} seeds)')
    print(f'  Q-learning:        max |V - V*| {err_q:.3f}, success {win_q:.3f}')
    print(f'  planning in model: max |V - V*| {err_m:.3f}, success {win_m:.3f}')
```

数据很少时，大约 $10{,}000$ 步，规划出来的贪心策略更好。它通常大约三次里有两次到达终点，Q 学习的则大约两次里有一次，而且在大约十次运行里有九次它至少一样好。这份预算下最坏情形的价值误差，是由少数很少被访问的格子定下的。模型的通常更小，但并不总是如此，而这里打印的五次运行恰好偏向 Q 学习。大约 $47{,}000$ 步时，两条贪心策略在大多数运行里都是最优的，规划出来的价值大约准确一倍。它们在几乎每一个种子上都更好，而且大约和 Q 学习在两倍回合之后的表一样准确。原因就是手算那次转移所显示的。Q 学习每次访问只把价值沿一次转移往回挪，用的目标来自转移到达时已经是错的那张表。模型留住每一次转移，而价值迭代那几百次扫描中的每一次，都把终点的奖励传过所有这些转移。习题 :exref:`ex_qlearning-batch-td-monte-carlo` 在一个两状态过程里显示同一效果。

模型也有自己的代价。它存储 $|\mathcal{S}|^2 |\mathcal{A}|$ 个计数，这里大约是一千个数，对大的状态空间则远远太多，而且每一批（batch）新数据都意味着再解一次。规划器还完全信任这个估计：从未尝试过的一对看起来毫无价值，只试过一次又碰巧走运的一对看起来比实际更好。:numref:`sec_model_based` 在 Pendulum 上用回归代替计数来拟合这样一个模型，并在其中规划。

智能体现在可以只从样本学到最优动作价值并照之行动，也可以把同样的样本变成一个模型再去规划。两者都取决于它如何采集数据，而这里用的 $\epsilon$-贪心规则是粗糙的。被迫每二十步随机行动一次时，就连 $\pi^*$ 也只有大约 $54\%$ 的时候成功，而不是 $73\%$；一张贪心的表还需要一个有限的动作集才能在上面取最大。:numref:`sec_exploration` 问的是，另一条规则能否学到同样多、同时损失更少；本章后文里，策略本身成为被学习的对象。

## 小结

Q 学习用观察到的一次转移替换 Bellman 备份里的期望，并让被访问的条目走一步 $\alpha$，沿着时序差分误差 $\delta$。期望中的这一步是价值迭代的一步阻尼步，又因为 Bellman 算子是压缩的，所以当每一对都被尝试无穷多次、且步长满足 Robbins–Monro 条件时，表格 Q 学习收敛到 $Q^*$。它是一种半梯度方法：在平方时序差分误差上做梯度下降，当转移随机时会收敛到别处，这就是双重抽样问题。在湿滑的湖上，它的贪心表在典型运行里是最优的，步长调度决定它多快到达那里，而目标里的最大值使它成为异策略的，并在估计还有噪声时把估计向上偏。把同样的转移计数、并在估计的模型里规划，能从同样的数据得到更准确的价值，代价是存储并求解这个模型。

## 练习

1. **批量时序差分对照蒙特卡洛。** 马尔可夫奖励过程（Markov reward process）是没有动作的马尔可夫决策过程（Markov decision process, MDP）：每个状态对奖励和后继状态有一个固定的分布。这样一个过程有两个非终止（nonterminal）状态 $x$ 和 $y$，且 $\gamma = 1$。一份批量里有八个回合：一个从 $x$ 移到 $y$，奖励为 $0$，然后以奖励 $0$ 终止；六个从 $y$ 开始并以奖励 $1$ 终止；一个从 $y$ 开始并以奖励 $0$ 终止。时序差分 TD(0) 是 :eqref:`eq_td_error` 去掉最大值之后的状态价值形式，
   $V(s) \leftarrow V(s) + \alpha \big(r + \gamma V(s') - V(s)\big)$。
    1. 从这份批量算出 $V(x)$ 和 $V(y)$ 的蒙特卡洛估计，以及 TD(0) 以小步长把这份批量重放许多次之后收敛到的价值。
    1. 哪一对估计在八个已观察回报上的平方误差更小？
    1. 用计数估计这个过程的转移概率和期望奖励，并精确求解它的 Bellman 方程。解复现的是哪一对估计？
    1. 你预期哪一对能更好地预测未来从 $x$ 出发的回合的回报，这依赖于关于该过程的哪一条假设？

        *改编自 Richard S. Sutton 与 Andrew G. Barto，
    [《强化学习导论》（Reinforcement Learning: An Introduction）](http://incompleteideas.net/book/RLbook2020.pdf)，
    例 6.4。*
   :exlabel:`ex_qlearning-batch-td-monte-carlo`

1. **把截断当成终止。** 一个任务只有一个状态、一个动作，每一步付出奖励 $1$，并且永不终止。时间限制在 $H$ 步之后截断每一个回合，正如 `FrozenLake-v1` 在 $100$ 步之后所做的。一个有故障的实现用 `terminated or truncated` 而不是 `terminated` 来掩住自举。
    1. 在衰减的步长下，估计收敛到这样一个价值：一个回合的 $H$ 次转移上，期望更新在那里消失。把这个价值写成 $\gamma$ 和 $H$ 的函数，并与正确价值 $1/(1 - \gamma)$ 比较，取 $\gamma = 0.95$ 与 $H = 100$。这个有故障的实现实际上用的是哪个折扣因子（discount factor）？
    1. 反过来设时间限制是任务的一部分，于是回报确实在 $H$ 步之后结束。证明：没有单独一个数是该状态的正确价值。像问题 :exref:`ex_mdp-time-limits`（见 :numref:`sec_mdp`）那样，把剩余步数 $h$ 加进状态。求出每个状态 $(s, h)$ 的价值，并证明这时掩码 `terminated or truncated` 是对的。
   :exlabel:`ex_qlearning-truncation-termination`

1. **贪心的 SARSA 与 Q 学习。** SARSA 用动作 $a'$ 的价值替换 :eqref:`eq_td_error` 里的最大值，这个动作是行为策略在 $s'$ 选择的，如 :eqref:`eq_qlearning_sarsa`。一种实现先选出 $a'$，再更新 $Q(s, a)$，然后在下一步采取 $a'$。设两种方法都在自己当前的表上贪心选择动作，并用同一条固定规则打破并列。这时 SARSA 和 Q 学习是不是同一个算法，做出相同的动作选择和相同的更新？若它们不同，构造平稳的湖上的一次转移和一组表值，使两种方法在下一步选出不同的动作。

        *改编自 Richard S. Sutton 与 Andrew G. Barto，
    [《强化学习导论》（Reinforcement Learning: An Introduction）](http://incompleteideas.net/book/RLbook2020.pdf)，
    习题 6.12。*
   :exlabel:`ex_qlearning-greedy-sarsa`

1. [code] **双重抽样的反例。** ● 构造一个三状态的 MDP，每个状态一个动作。从状态 $s$ 出发，该动作给出奖励 $0$，并移到 $u_1$ 或 $u_2$，概率各为 $1/2$。从 $u_1$ 出发，它给出奖励 $1$ 并终止；从 $u_2$ 出发，它给出奖励 $0$ 并终止。把三个条目写成 $Q(s)$、$Q(u_1)$ 和 $Q(u_2)$。
    1. 把抽样目标 :eqref:`q_learning_optimization_problem` 的一项对这张表求导。哪些条目的导数非零，半梯度更新 :eqref:`eq_td_error` 丢掉的是其中哪些导数？
    1. 写下三个条目的 $Q^*$。
    1. 设 $d$ 在三对上均匀，把总体目标（population objective） :eqref:`eq_double_sampling` 显式写出来，并把它作为 $\gamma$ 的函数以闭式（closed form）最小化。最小值点相对 $Q^*$ 扭曲了哪些条目，朝哪个方向？
    1. 同等频繁地访问这三对，并用衰减的步长，同时运行半梯度更新，以及在（a）的完整导数上的随机梯度下降（stochastic gradient descent）。确认二者分别收敛到（b）和（c）所预言的点。
    1. 设环境可以重置到 $s$，于是每一次访问 $s$ 都给出两个独立的后继。把其中一个放进目标，另一个放进（a）的导数。证明得到的随机梯度对平方 Bellman 残差的梯度是无偏的，并用模拟确认它收敛到 $Q^*$。
   :exlabel:`ex_qlearning-double-sampling-counterexample`

1. [code] **有限预算下的步长。** ● 本节比较常数步长与调度 $\alpha = 1/(1 + c\, n)$，其中 $c = 0.1$ 和 $c = 1$，$n$ 计数对该条目的访问次数，包括当前这一次。为了分析，把一个条目收到的目标看成均值为 $m$、方差为 $\sigma^2$ 的独立抽取。
    1. 对常数 $\alpha$，求出许多次更新之后估计的方差。在 $\alpha = 0.9$ 处对 $Q(s_0, \textrm{left})$ 计算它，目标取 $r + \gamma V^*(s')$，$s'$ 从 `mdp.P[0, a0]` 抽取，`V_star` 用本节的，并把得到的标准差（standard deviation）与本节在精确值 $0.180$ 周围打印出来的常数步最终估计的散布比较。对这个条目，分析的哪一条假设失败了，其余的散布从哪里来？
    1. 对 $c = 1$，把 $n$ 次访问之后的估计写成初值与 $n$ 个目标的加权和。零初始化得到的是哪个权重？
    1. 对一般的 $c$，把第 $k$ 个目标在 $n$ 次访问之后的权重写成一个乘积，并把该乘积的对数与一个积分比较，以说明权重像 $k^{1/c - 1}$ 那样随 $k$ 增长，在较大的 $k \leq n$ 上。$c = 0.1$ 如何对待那些从早期、不准确的表算出来的目标？
    1. 在湿滑的湖上对 $c \in \{0.01, 0.03, 0.1, 0.3, 1\}$ 各做五个种子的扫描，并对 $c$ 画出最终误差 $|\hat{Q}(s_0, \textrm{left}) - Q^*(s_0, \textrm{left})|$ 以及全部条目上的上确界范数误差 $\|\hat{Q} - Q^*\|_\infty$。用（a）和（c）解释曲线的形状。两种误差度量选出的是同一个 $c$ 吗？
   :exlabel:`ex_qlearning-step-sizes`

1. [code] **样本对照备份。** ● 把 `Q_star` 当作真值（ground truth）。
    1. 在湿滑的湖上，记下 `q_learning` 每一个回合之后的 $\|\hat{Q} - Q^*\|_\infty$，并把它对环境步数作图，步数由 `visits` 这本账计数。在同一组坐标上，画出价值迭代的误差，其中 $Q_k$ 是第 $k$ 个迭代点（iterate）的 `mdp.backup`，这个迭代点来自 `d2l.value_iteration`，横轴是 Bellman 备份的次数，每次扫描 $64$ 个。价值迭代需要多少次备份，才能达到 Q 学习在 $4000$ 个回合之后达到的误差？
    1. 把 `q_learning` 跑在 `Counts(env)` 上，并在 $100$、$400$、$1000$ 和 $4000$ 个回合之后，像本节那样求解 `learned_model`，用的是 `d2l.value_iteration`。把模型的动作价值的误差，加到图上相同的环境步数处。模型需要多少环境步才能达到 Q 学习在 $4000$ 个回合之后的误差，而每次求解模型要花费多少次备份？
    1. 价值迭代消耗的是模型备份，Q 学习消耗的是环境步，而（b）的估计模型两者都消耗。设一个环境步的计算量相当于 $b$ 次备份。用你的测量，找出 $b$ 的哪个范围里，三种方法各自以最低的总代价达到 Q 学习在 $4000$ 个回合之后的误差。对一个读不到转移核（transition kernel）的智能体，其中哪些方法仍然可用？
   :exlabel:`ex_qlearning-samples-backups`

1. [code] **两状态任务中的最大化偏差。** ● 每个回合都从状态 $s_0$ 开始，它提供两个动作：向右以奖励 $0$ 终止，向左移到状态 $s_1$，奖励为 $0$。在 $s_1$，每一个共 $m$ 个动作都以从 $\mathcal{N}(-0.1, 1)$ 抽出的奖励终止，所以向左是一个错误。取 $\gamma = 1$，常数步长 $\alpha = 0.1$，零初值，以及 `epsilon_greedy`，其 $\epsilon = 0.1$。
    1. 对 $m = 10$ 实现表格 Q 学习，并对回合序号画出在 $s_0$ 采取向左的运行所占的比例，对 $1000$ 次、每次 $300$ 个回合的运行取平均。一个 $\epsilon$-贪心、在 $Q^*$ 上行动的智能体会显示多大的比例？
    1. 双 Q 学习 :cite:`vanHasselt.2010` 保留两张表 $Q_1$ 和 $Q_2$，以 $\epsilon$-贪心在 $Q_1 + Q_2$ 上行动，并在每次转移抛一枚公平硬币。正面时它更新
       $$Q_1(s, a) \leftarrow Q_1(s, a) + \alpha \big( r + \gamma\, Q_2(s', \mathrm{argmax}_{a'} Q_1(s', a')) - Q_1(s, a) \big),$$
       反面时它把两张表对调，施加同一次更新。把它的曲线加到图上。
    1. 经向左能够到达的每一个奖励，均值都是负的。解释 Q 学习对 $Q(s_0, \textrm{left})$ 的估计为什么仍然会变成正的。预言 $m = 1$ 和 $m = 100$ 时 Q 学习的曲线如何变化，并加以检验。$m = 100$ 处的效果，哪一部分来自有噪声的估计，哪一部分来自从未被尝试的动作？

        *改编自 Richard S. Sutton 与 Andrew G. Barto，
    [《强化学习导论》（Reinforcement Learning: An Introduction）](http://incompleteideas.net/book/RLbook2020.pdf)，
    例 6.7。*
   :exlabel:`ex_qlearning-maximization-bias`

1. [code] **悬崖上的 SARSA 与 Q 学习。** ● 在 `CliffWalking-v1` 里，智能体在一张 $4 \times 12$ 的网格上从左下角走到右下角。每一步花费 $-1$，踏进底边悬崖则花费 $-100$ 并把智能体送回起点。取 $\gamma = 1$，常数步长 $\alpha = 0.5$，以及常数 $\epsilon = 0.1$。
    1. 写一个 `sarsa`，它是 `q_learning` 的副本：在更新之前用 `d2l.epsilon_greedy` 选出下一个动作 $a'$，把它用进目标 :eqref:`eq_qlearning_sarsa`，然后再采取它。两种方法都在十个种子上训练 $500$ 个回合，并画出每个回合的回报。
    1. 从起点跟随每张最终表的贪心策略。每种方法学到哪一条路径，它有多长？哪种方法在学习期间收集到更多奖励，为什么两个答案不同？
    1. 让 $\epsilon$ 在训练过程中降到零。两条学到的路径会怎样，每种方法在极限里学到的是哪些价值？

        *改编自 Richard S. Sutton 与 Andrew G. Barto，
    [《强化学习导论》（Reinforcement Learning: An Introduction）](http://incompleteideas.net/book/RLbook2020.pdf)，
    例 6.6。*
   :exlabel:`ex_qlearning-cliff-walking`

[讨论](https://d2l.discourse.group/t/36797)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §14.3]{.kicker}

时序差分学习（Temporal-Difference Learning）<br>**抽样备份 · Q 学习与 SARSA · 双重抽样偏差 · Robbins–Monro 步长 · 最大化偏差 · 确定性等价规划**
:::
:::

::: {.slide title="没有转移表 P 时学习如何行动（Learning to Act Without the Transition Table P）"}
[动机与心智模型]{.kicker}

动态规划用已知的张量 $P(s' \mid s, a)$ 对所有可能的打滑求和，而被放到未知湖面上的智能体每一步只观察到一次实现了的转移：

::: {.cols .vc}
::: {.col}
- **单样本的现实：** 在格子 9 发出向下（down），只从环境得到一次抽取 $(r, s')$，而不是格子 8、13 和 10 上的完整分布 $(1/3, 1/3, 1/3)$。
- **随机逼近（stochastic approximation）：** Sutton（1988）与 Watkins（1989）用观察到的单个后继替换 Bellman 备份里的精确期望，并朝它走一小步阻尼步 $\alpha$。
:::

::: {.col .fig}
![](../img/mdl-rl-gridworld.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="为什么无模型控制学习的是动作价值 Q（Why Model-Free Control Learns Action Values Q）"}
[状态价值与动作价值]{.kicker}

::: {.cols .vc}
::: {.col}
$$(\mathcal{T}Q)(s, a) = r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a) \max_{a' \in \mathcal{A}} Q(s', a')$$

- **为什么 $V^*(s)$ 不能被抽样：** 在 $\max_a \mathbb{E}_{s'}[r + \gamma V(s')]$ 里，$\max_a$ 坐在期望的外面。
- **为什么 $Q^*(s, a)$ 能被抽样：** 对固定的 $(s, a)$，$\mathbb{E}_{s'}$ 坐在 $\max_{a'} Q(s', a')$ 的外面，于是 $r + \gamma \max_{a'} Q(s', a')$ 是 $(\mathcal{T}Q)(s, a)$ 的一个无偏样本。
:::

::: {.col .fig}
@fig:ch14-rl-max-expectation-order
:::
:::
:::

::: {.slide title="从精确的 Bellman 备份到抽样目标（From Exact Bellman Backups to Sampled Targets）"}
[Q 学习的备份]{.kicker}

分图（c）与分图（d）显示，Q 学习如何用观察到的单次转移替换环境的平均，同时在下一状态 $s'$ 保留贪心的最大化：

![](../img/mdl-rl-backups.svg){.nostretch width=95%}

$$\delta_t = r_t + \gamma \max_{a' \in \mathcal{A}} Q(s_{t+1}, a') - Q(s_t, a_t), \qquad Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha\,\delta_t$$

- **时序差分（TD）误差 $\delta_t$：** 度量一步自举目标 $y_t = r_t + \gamma \max_{a'} Q(s_{t+1}, a')$ 与当前估计 $Q(s_t, a_t)$ 之间的差。
:::

::: {.slide title="自举与蒙特卡洛估计（Bootstrapping vs. Monte Carlo Estimation）"}
[价值目标中的偏差–方差权衡]{.kicker}

::: {.cols .vc}
::: {.col}
- **蒙特卡洛目标（$R_t = \sum_{k \geq 0} \gamma^k r_{t+k}$）：** 必须等到回合终止；对行为 $Q^{\pi_e}$ 无偏，但在整个回合尾部累积很高的转移方差。
- **一步时序差分目标（$y_t = r_t + \gamma \max_{a'} Q(s_{t+1}, a')$）：** 每一次转移之后就在线更新，单步方差低，用当前表的偏差换掉尾部噪声，并异策略地估计 $Q^*$。
:::

::: {.col .fig .big}
@fig:ch14-rl-mc-vs-td
:::
:::
:::

::: {.slide title="追踪价值随访问倒流（Tracing Backward Value Flow Across Visits）"}
[手算示例]{.kicker}

::: {.cols .vc}
::: {.col}
- **第一次进入终点（$14 \xrightarrow{\textrm{right}} 15$）：** 终止目标 $y = 1$ 更新 $Q(14, \textrm{right}) \leftarrow 0.500$。
- **走进 14（$13 \xrightarrow{\textrm{right}} 14$）：** 自举得 $y = 0.95(0.500) = 0.475$，于是 $Q(13, \textrm{right}) \leftarrow 0.238$。
- **滑到未访问的 10（$14 \xrightarrow{\textrm{right}} 10$）：** 目标 $y = 0$ 更新为 $Q(14, \textrm{right}) \leftarrow 0.250$，说明为什么 $\alpha_n$ 必须衰减。
:::

::: {.col .fig .big}
@fig:ch14-rl-visit-propagation
:::
:::
:::

::: {.slide title="为什么 Q 学习是半梯度，而不是最小二乘（Why Q-Learning Is Semi-Gradient, Not Least Squares）"}
[双重抽样问题]{.kicker}

::: {.cols .vc}
::: {.col}
$$L(Q) = \mathbb{E}_d\big[(Q - \mathcal{T}Q)^2\big] + \mathbb{E}_d\big[\textrm{Var}(y \mid s, a)\big]$$

- **为什么 $\delta^2$ 上的完整梯度会失败（Baird，1995）：** 最小化经验的 $\delta_i^2$ 会惩罚转移方差 $\textrm{Var}(y \mid s, a)$，把随机分支的价值 $Q(u_1), Q(u_2)$ 朝彼此拉近。
- **半梯度的修补：** 在这一步里把 $y_i = r_i + \gamma \max_{a'} Q(s_i', a')$ 按住不动，于是 $\mathbb{E}[\delta \mid s, a] = (\mathcal{T}Q)(s, a) - Q(s, a)$。
:::

::: {.col .fig}
@fig:ch14-rl-double-sampling
:::
:::
:::

::: {.slide title="Robbins–Monro 步长与收敛（Robbins-Monro Step Sizes and Convergence）"}
[把转移噪声平均掉]{.kicker}

在第 $n$ 次访问对 $(s, a)$ 时取 $\alpha_n = 1/n$，算出的是目标的精确样本均值；更一般地，Robbins 与 Monro（1951）要求：

$$\sum_{n=1}^{\infty} \alpha_n = \infty, \qquad \sum_{n=1}^{\infty} \alpha_n^2 < \infty$$

- **渐近收敛定理（Watkins 与 Dayan，1992）：** 在有限 MDP 中，若 $\gamma < 1$，每一对 $(s, a)$ 被访问无穷多次，且 $\alpha_n(s, a)$ 满足 Robbins–Monro 条件，则 $Q_n \to Q^*$ 的概率为 $1$。
- **$\alpha_n = 1/n$ 在有限预算下的陷阱：** 等权重让早期目标（在 $Q$ 几乎还是零时自举出来的）与晚期目标权重相同，需要随 $1/(1-\gamma)$ 指数多的更新（Even-Dar 与 Mansour，2003）。
- **多项式权重的默认：** 我们的调度 $\alpha_n = 1/(1 + 0.1\,n)$ 满足 Robbins–Monro，同时把第 $k$ 个目标的权重取得正比于 $\approx k^9$，从而很快忘掉早期的零目标。
:::

::: {.slide title="只在终止时掩住自举（Masking Bootstraps on Termination Only）"}
[正确处理回合结束]{.kicker}

当一步落到 $s'$ 时，必须在物理终止（`terminated=True`）上把自举 $\max_{a'} Q(s', a')$ 置零，但在时钟截断（`truncated=True`）上保留它：

::: {.cols .vc}
::: {.col}
$$\delta = r + \gamma\big(1 - \mathbf{1}(s'\text{ terminal})\big)\max_{a'} Q(s', a') - Q(s, a)$$

- **终止的冰洞与终点：** 未来回报为零，所以 `(1 - terminated)` 把 `Q[s_next].max()` 掩掉。
- **100 步的时间限制：** 在仍可继续的冰面上切断记录；若在 `truncated` 上做掩码，会错误地把第 100 步附近的价值驱向零。
:::

::: {.col .fig}
![](../img/mdl-rl-termination.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="带打破并列的 ε-贪心行为策略（Epsilon-Greedy Behavior Policy with Tie-Breaking）"}
[确保每一对都被尝试]{.kicker}

为了避免贪心选择卡在一张未访问的全零表上，或永久忽略一个被低估的动作，行为策略 $\pi_e$ 以概率 $\epsilon$ 探索：

$$\pi_e(a \mid s) = \begin{cases} 1 - \epsilon + \epsilon / |\mathcal{A}| & \text{if } a = \mathrm{argmax}_{a'} Q(s, a') \\ \epsilon / |\mathcal{A}| & \text{otherwise} \end{cases}$$

@qlearning-the-implementation-3

- **为什么随机打破并列是必要的：** 在全零的表上，`np.argmax` 确定地返回下标 `0`（向左），而均匀打破并列即使在 $\epsilon$ 很小时也会探索。
:::

::: {.slide title="表格 Q 学习的训练循环（The Tabular Q-Learning Training Loop）"}
[用 NumPy 实现]{.kicker}

`q_learning` 在训练的前一半把 $\epsilon$ 从 $1.0$ 线性降到 $0.05$，并按每一对的访问计数 `visits[s, a]` 缩放它的步长：

```{.python #qlearning-exercises}
for episode in range(num_episodes):
    s, done, ret = env.reset()[0], False, 0.0
    while not done:
        a = epsilon_greedy(Q[s], epsilon(episode), rng)
        s_next, r, terminated, truncated, _ = env.step(a)
        visits[s, a] += 1
        delta = r + gamma * (1 - terminated) * Q[s_next].max() - Q[s, a]
        Q[s, a] += alpha(visits[s, a]) * delta
        s, done, ret = s_next, terminated or truncated, ret + r
```

- **纯粹的下标算术：** 每一个环境步在 $O(|\mathcal{A}|)$ 时间内更新单个表条目 `Q[s, a]`，用到的只有 `(s, a, r, s_next, terminated)`。
:::

::: {.slide title="为什么训练曲线在 0.50 附近进入平台（Why the Training Curve Plateaus Near 0.50）"}
[行为回报与贪心评估]{.kicker}

在湿滑的 FrozenLake 上，5 个种子、每个 $4{,}000$ 个回合，训练回报的 200 回合移动平均爬升并在 $0.50$ 附近变平：

::: {.cols .vc}
::: {.col}
- **曲线实际量的是什么：** 训练回报给行为策略 $\pi_e$ 打分，它仍然每二十步采取一次随机动作（$\epsilon = 0.05$），这是在第 $2{,}000$ 个回合之后。
- **探索税：** 就连精确的最优策略 $\pi^*$，被迫以 $\epsilon = 0.05$ 随机行动时，100 步成功率也从 **$73.0\%$ 降到 $53.7\%$**。
:::

::: {.col .fig}
@!qlearning-the-implementation-5
:::
:::
:::

::: {.slide title="对照精确的 V* 与 Q* 给学到的表打分（Grading Learned Tables Against Exact V* and Q*）"}
[精确的模型评估]{.kicker}

评估学到的贪心策略 $\mathrm{argmax}_a \hat{Q}(s, a)$，取 $\epsilon = 0$，并用精确的策略评估，可以看出每一个种子都恢复了一条最优策略：

@!qlearning-reading-the-curve-honestly-1

- **贪心遗憾为零：** 每一个种子的遗憾（regret）都是 $0.000$，这是在 $Q^*$ 下，并达到完整的 **$73.0\%$** 成功率，中位数为 $\approx 96{,}000$ 个环境步。
- **不对称的误差：** 状态价值 $\max_a \hat{Q}(s, a)$ 与 $V^*$ 相差在 $0.03$ 以内，而次优动作的条目误差更大（$0.05$–$0.17$），因为它们只在随机探索步上被访问。
:::

::: {.slide title="学到的 Q 表与精确价值迭代（Learned Q-Table vs. Exact Value Iteration）"}
[可视化贪心策略]{.kicker}

把种子 0 学到的价值 $\max_a \hat{Q}(s, a)$ 和贪心指令与精确价值迭代比较，可以确认那条顾及打滑的策略：

@!qlearning-reading-the-curve-honestly-2

- **格子 6 上精确并列的裁决：** 种子 0 在格子 6 发出向右（`>`），价值迭代选了向左（`<`）；两个动作有相同的 $Q^*(6, \textrm{left}) = Q^*(6, \textrm{right})$，以及 $1/3$ 的掉进冰洞的风险。
:::

::: {.slide title="平稳的冰与湿滑的冰上的步长调度（Step-Size Schedules on Calm vs. Slippery Ice）" layout="tight"}
[有限预算下的收敛动态]{.kicker}

::: {.cols .vc}
::: {.col}
在确定性的平稳冰面上，目标的转移方差为零，所以常数 $\alpha = 0.9$ 用 $3{,}500$ 步就解完这片湖；在湿滑的冰上，把 $Q(s_0, \textrm{left})$ 对着 $Q^*(s_0, \textrm{left}) = 0.180$ 来跟踪，可以把三种调度分开：

- **常数 $\alpha = 0.9$：** 永远安定不下来，随着一次次打滑到来，在 $0.05$ 与 $0.25+$ 之间剧烈振荡。
- **样本均值 $1/(1+n)$：** 被困在 $0.03$ 以下，因为早期的零目标保留着全部的 $1/n$ 权重。
- **默认 $1/(1+0.1n)$：** 衰减得足够慢，能忘掉早期的零，并在 $0.180$ 附近安定下来。
:::

::: {.col}
@!qlearning-reading-the-curve-honestly-4[out=2]
:::
:::

@!qlearning-reading-the-curve-honestly-4[out=1]
:::

::: {.slide title="异策略 Q 学习与同策略 SARSA（Off-Policy Q-Learning vs. On-Policy SARSA）"}
[目标策略与行为策略]{.kicker}

::: {.cols .vc}
::: {.col}
$$\delta_{\textrm{Q}} = r + \gamma \max_{a'} Q(s', a') - Q(s, a)$$
$$\delta_{\textrm{SARSA}} = r + \gamma\,Q(s', a') - Q(s, a)$$

- **异策略（Q 学习）：** 它为贪心的目标策略（target policy）学习 $Q^*$，不论哪条行为策略产生了 $(s, a, r, s')$。
- **同策略（SARSA）：** 从下一步实际采取的动作 $a' \sim \pi_e(\cdot \mid s')$ 自举，收敛到 $Q^{\pi_e}$。
:::

::: {.col .fig}
@fig:ch14-rl-q-vs-sarsa
:::
:::
:::

::: {.slide title="最大化偏差与双 Q 学习（Maximization Bias and Double Q-Learning）"}
[为什么有噪声的最大值会过冲]{.kicker}

在上面 $Q(s_0, \textrm{left})$ 的步长轨迹里，从零出发的精确备份从下方单调逼近 $0.180$，而 Q 学习在第 500 到第 1,500 个回合之间过冲到 $0.22$–$0.33$：

$$\mathbb{E}\Big[\max_{a' \in \mathcal{A}} \hat{Q}(s', a')\Big] \geq \max_{a' \in \mathcal{A}} \mathbb{E}\big[\hat{Q}(s', a')\big]$$

- **$\max$ 上的 Jensen 不等式（Jensen's inequality）：** 在有噪声的估计上取最大，会选中当前估计误差为正的那个动作，把每一个自举目标都向上偏。
- **双 Q 学习（van Hasselt，2010）：** 维持两张独立的表 $\hat{Q}_A$ 和 $\hat{Q}_B$，用 $\hat{Q}_A$ 选出 $a^* = \mathrm{argmax}_{a'} \hat{Q}_A(s', a')$，用 $\hat{Q}_B(s', a^*)$ 评估它的目标，从而消除向上的最大化偏差。
:::

::: {.slide title="在学到的模型中做确定性等价规划（Certainty-Equivalent Planning in a Learned Model）"}
[样本效率：无模型与基于模型]{.kicker}

与其在一步时序差分之后丢掉每次转移 $(s, a, r, s')$，我们可以把经验转移计数 $N(s, a, s')$ 累计成 $\hat{P}(s' \mid s, a) = N(s, a, s')/N(s, a)$，并在 $(\hat{P}, \hat{r})$ 上运行价值迭代：

@!qlearning-planning-in-a-learned-model-2

- **全局传播与局部传播：** 在 500 个回合（$\approx 10{,}000$ 步）时，在 $\hat{P}$ 里规划达到 $63.9\%$ 的中位成功率，Q 学习是 $48.6\%$，因为价值迭代同时把奖励扫过所有已记录的转移。
:::

::: {.slide title="概念检查：时序差分控制（Concept Check: Temporal-Difference Control）"}
[检查你的理解]{.kicker}

检验你对时序差分更新、步长和经验模型的理解：

1. **手算时序差分更新：** 设 $Q(14, \textrm{right}) = 0.25$，下一次访问时向右滑进终止的终点（$r = 1$）。取 $\alpha = 0.5$，时序差分误差 $\delta$ 和更新后的条目是什么？
2. **Robbins–Monro 条件：** 为什么 $\alpha_n = 1/(1 + n)$ 满足 Robbins–Monro 收敛定理，却在湿滑的 FrozenLake 上经过 $4{,}000$ 个回合之后表现很差？
3. **基于模型的陷阱：** 在确定性等价规划里，经验核 $\hat{P}$ 对一个只试过一次、又碰巧滑进冰洞的状态–动作对 $(s, a)$ 作了什么假设？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 因为终点是终止的，目标是 $y = 1.0$，时序差分误差是 $\delta = 1.0 - 0.25 = +0.75$，并且 $Q(14, \textrm{right}) \leftarrow 0.25 + 0.5(0.75) = 0.625$。
2. $\alpha_n = 1/(1+n)$ 给所有目标同样的权重（$1/n$ 的样本均值）；因为早期目标是从全零的表自举出来的，要洗掉那些零，需要随 $1/(1-\gamma) = 20$ 指数多的访问。
3. 当 $N(s, a) = 1$ 时，$\hat{P}(\textrm{hole} \mid s, a) = 1/1 = 1.0$；规划器完全信任这个经验估计，并把 $(s, a)$ 当成必定掉进冰洞，直到探索迫使再访问一次。
:::
:::

::: {.slide title="小结：无模型与基于模型的表格控制（Summary: Model-Free and Model-Based Tabular Control）"}
[要点]{.kicker}

| 方法 | 目标 / 更新规则 | 策略类型与关键性质 |
|:--|:--|:--|
| **蒙特卡洛** | $Q(s_t, a_t) \leftarrow Q + \alpha(R_t - Q(s_t, a_t))$ | 无偏目标；整个回合尾部上的方差高 |
| **SARSA** | $Q(s, a) \leftarrow Q + \alpha(r + \gamma Q(s', a') - Q(s, a))$ | 同策略时序差分；学习的 $Q^{\pi_e}$ 包含探索风险 |
| **Q 学习** | $Q(s, a) \leftarrow Q + \alpha(r + \gamma \max_{a'} Q(s', a') - Q(s, a))$ | 异策略半梯度时序差分；在 Robbins–Monro 条件下收敛到 $Q^*$ |
| **双 Q 学习** | $y = r + \gamma Q_B(s', \mathrm{argmax}_{a'} Q_A(s', a'))$ | 把动作选择与评估拆开，以去掉最大化偏差 |
| **经验规划** | 求解 $V = \mathcal{T}_{\hat{P}, \hat{r}} V$，其中 $\hat{P} = N(s,a,s')/N(s,a)$ | 样本效率（sample efficiency）高；需要 $O(|\mathcal{S}|^2|\mathcal{A}|)$ 的模型存储 |
:::

