# 马尔可夫决策过程（Markov Decision Processes）
:label:`sec_mdp`

想象一个机器人走过冰湖，一个程序在下棋，或一个语言模型（language model）一个词元（token）一个词元地写下回答。每一次选择都会改变接下来发生的事：机器人滑进另一个格子，棋局到达另一个局面，回答拐向另一条路。奖励（reward）可能只在末尾到来，而同一条指令也可能有好几种结果。在追问如何把事情做好之前，我们需要一种把这种问题写下来的办法：决策者在每一步知道什么，它能做什么，随后发生什么，以及它要达成什么。

Bellman 在 1957 年一篇关于马尔可夫决策过程的论文里，给了这一描述以形式 :cite:`BellmanMDP`。他的想法是，把过去当中一切对未来要紧的东西放进一个*状态*（state），使得一个动作（action）的后果只取决于采取它时所处的状态。这一个假设使问题可以处理。一旦未来只依赖于当前状态，每个状态一个数就能说明处在那里有多好。由此得到的模型，即*马尔可夫决策过程*（MDP），成了运筹学（operations research）的标准工具 :cite:`Puterman.1994`。本章与下一章的每一种方法都在它上面工作，从动态规划（dynamic programming）到用奖励训练（training）语言模型。

我们在一个十六格的冰湖上工作，它小到每一个量都可以手算核对。它仍具有使跨时间行动变难的那个特点：在打滑的冰（slippery ice）上，智能体（agent）常常滑到并非它想去的地方。我们从一个仿真器（simulator）里读出冰湖的转移（transition）表，并给它的各部分命名，然后定义智能体所最大化的回报（return），以及使回报保持有限的折扣（discount）。我们追问一个状态必须包含什么，并考察一种看起来有帮助、却为绕圈付钱给智能体的加成（bonus）。本节以一个更小的例子结束：一个语言模型回答算术题，由一个检查器（checker）打分。

本章使用 :numref:`tab_rl_notation` 中的符号。本节的符号在下面定义；其余的属于后面的节，各在首次使用处定义。

:强化学习各章的符号。从 $V^\pi$ 起的各行属于后面的节，从 $\lambda$ 起的各行属于 :numref:`chap_deep_rl`。探索率（exploration rate）$\epsilon$ 与逐步不一致（per-step disagreement）$\varepsilon$ 是不同的符号，回答（response）$y$ 与价值目标（value target）$y_t$ 也是。带有下标或自变量、且该下标或自变量不是 $0$ 的 $\mu$ 是一个均值（mean）（某条臂（arm）的，或某个高斯分布的）。
:label:`tab_rl_notation`

| 符号 | 含义 | 引入于 |
|:--|:--|:--|
| $\mathcal{S}$, $\mathcal{A}$ | 状态的集合与动作的集合 | :numref:`sec_mdp` |
| $s_t$, $a_t$, $r_t$ | 第 $t$ 步的状态、动作与奖励 | :numref:`sec_mdp` |
| $P(s' \mid s, a)$ | 转移核（transition kernel）：在动作 $a$ 下从 $s$ 到达 $s'$ 的概率 | :numref:`sec_mdp` |
| $r(s, a)$ | 状态 $s$ 上动作 $a$ 的期望奖励（expected reward） | :numref:`sec_mdp` |
| $\mu_0$ | 初始状态分布（start-state distribution）（对语言模型而言，是提示（prompt）的分布） | :numref:`sec_mdp` |
| $\tau$ | 轨迹（trajectory）$(s_0, a_0, r_0, s_1, \ldots)$ | :numref:`sec_mdp` |
| $\gamma$ | 折扣因子（discount factor） | :numref:`sec_mdp` |
| $R(\tau)$ | 一条轨迹的回报，$\sum_t \gamma^t r_t$ | :numref:`sec_mdp` |
| $T$ | 一个回合（episode）的步数，或一个时限（time limit） | :numref:`sec_mdp` |
| $\pi(a \mid s)$, $\pi(s)$ | 策略（policy）：状态 $s$ 上动作 $a$ 的概率；确定性（deterministic）策略所选取的动作 | :numref:`sec_mdp`, :numref:`sec_valueiter` |
| $\ell(s)$ | 格子 $s$ 到终点（goal）的曼哈顿距离（Manhattan distance） | :numref:`sec_mdp` |
| $\Phi(s)$ | 塑造加成（shaping bonus）的势（potential） | :numref:`sec_mdp` |
| $x$, $y$, $r(x, y)$ | 提示、回答，以及验证器（verifier）对回答的评分 | :numref:`sec_mdp` |
| $y_t$ | 一次价值（value）更新的目标：从第 $t$ 步起对回报的一个估计 | :numref:`sec_mdp`, :numref:`sec_deeprl` |
| $V^\pi$, $Q^\pi$ | 在 $\pi$ 下从某一状态出发的期望回报，以及从某一状态–动作对（state-action pair）出发的期望回报 | :numref:`sec_valueiter` |
| $V^*$, $Q^*$ | 最优策略下的同样两个量 | :numref:`sec_valueiter` |
| $\mathcal{T}$ | Bellman 算子（Bellman operator）：对一个价值向量施加的一步前瞻（lookahead） | :numref:`sec_valueiter` |
| $\delta$, $\delta_t$ | 一次转移的时序差分（temporal difference）误差，第 $t$ 步那次转移的时序差分误差 | :numref:`sec_qlearning` |
| $\alpha$ | 时序差分更新的步长（step size） | :numref:`sec_qlearning` |
| $\epsilon$ | $\epsilon$-贪心（$\epsilon$-greedy）动作选择的探索率 | :numref:`sec_qlearning` |
| $\pi_e$ | 行为策略（behavior policy），即方法在学习时用来选择动作的那个策略 | :numref:`sec_qlearning` |
| $\kappa$ | 不确定性加成（uncertainty bonus）的权重 | :numref:`sec_exploration` |
| $K$ | 每个提示所采样的回答数 | :numref:`sec_exploration` |
| $\pi_\theta$, $\theta$ | 带参数（parameter）$\theta$ 的策略 | :numref:`sec_mdp`（验证器的偏好表），:numref:`sec_imitation` |
| $d^\pi_t$, $d^\pi_\gamma$ | $\pi$ 下 $s_t$ 的分布；它在 $t$ 上的折扣平均 | :numref:`sec_imitation`, :numref:`sec_policygradient` |
| $\varepsilon$ | 克隆策略（cloned policy）在一步上与专家不一致的概率 | :numref:`sec_imitation` |
| $\mathbf{x}_t$, $\mathbf{u}_t$, $\mathbf{A}$, $\mathbf{B}$, $\mathbf{Q}$, $\mathbf{R}$ | 连续的状态与控制（control）；线性动力学（linear dynamics）与二次代价（quadratic cost）矩阵 | :numref:`sec_optimal_control` |
| $\mathbf{P}_t$, $\mathbf{K}_t$ | Riccati 待走代价（cost-to-go）矩阵与线性状态反馈增益（state-feedback gain）矩阵 | :numref:`sec_optimal_control` |
| $J(\theta)$ | $\pi_\theta$ 的期望回报 | :numref:`sec_policygradient` |
| $\eta$ | 一次策略更新的步长 | :numref:`sec_policygradient` |
| $\hat{G}_t$ | 待走奖励（reward-to-go）：从第 $t$ 步起奖励的折扣和 | :numref:`sec_baselines` |
| $b$ | 从回报中减去的基线（baseline） | :numref:`sec_baselines` |
| $\eta_V$ | 一次价值基线更新的步长 | :numref:`sec_baselines` |
| $A^\pi$ | 优势（advantage）$Q^\pi - V^\pi$ | :numref:`sec_baselines` |
| $\lambda$ | $\lambda$-回报的权重 | :numref:`sec_actorcritic` |
| $w$, $w^-$ | 价值网络（value network）的参数；其冻结（frozen）副本或 Polyak 平均副本的参数 | :numref:`sec_actorcritic`, :numref:`sec_dqn` |
| $n$ | 一个 $n$ 步目标的深度，或一份规划（plan）的深度 | :numref:`sec_actorcritic`, :numref:`sec_model_based` |
| $\rho_t$ | 第 $t$ 步的重要性比率（importance ratio）$\pi_\theta(a_t \mid s_t) / \pi_{\theta_{\textrm{old}}}(a_t \mid s_t)$ | :numref:`sec_ppo` |
| $\epsilon_{\textrm{clip}}$ | 该比率的裁剪（clip）区间的半宽 | :numref:`sec_ppo` |
| $\Delta_{\textrm{KL}}$ | 每次更新的一份 KL 预算（KL budget） | :numref:`sec_ppo` |
| $\pi_{\textrm{ref}}$, $\beta$ | 参考策略（reference policy）；KL 惩罚的权重，以及软演员–评论家（soft actor-critic）的温度（temperature） | :numref:`sec_regularized`, :numref:`sec_sac` |
| $\hat{r}$ | 拟合得到的奖励（fitted reward） | :numref:`sec_regularized`, :numref:`sec_model_based` |
| $\nu$ | 目标网络（target network）的 Polyak 速率 | :numref:`sec_sac` |
| $\hat{f}_\phi$ | 一个学到的转移模型 | :numref:`sec_model_based` |

```{.python .input #mdp-markov-decision-processes}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdp-markov-decision-processes}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdp-markov-decision-processes-1}
%%tab pytorch, jax
import gymnasium as gym
```

## 模型（The Model）

:numref:`fig_rl_gridworld` 展示这个冰湖：Gymnasium 套件中的 FrozenLake :cite:`Towers.Kwiatkowski.Terry.ea.2024`，本章各表格式（tabular）的节都用它。智能体从左上角的格子出发，试图到达右下角的终点，到达那里得到的奖励为 1。四个格子是洞，进入一个洞或终点都结束这一次尝试。在*打滑*的冰上，一条指令以概率 $1/3$ 使智能体沿意图方向移动，并以概率各 $1/3$ 沿两个垂直方向移动。移出网格边缘的一步让智能体留在原地。

![冰湖。(a) S 标记起点，G 标记终点，标有 H 的灰色格子是洞；每个格子带有自己的状态编号。在平静的冰（calm ice）上，最短路要走六步。(b) 打滑的冰上的一条指令：从状态 $s = 9$ 出发，动作*下*以各 $1/3$ 的概率落在格子 13、8 或 10。意图中的移动是三种等可能结果之一，这些概率之和为一。](../img/mdl-rl-gridworld.svg)
:label:`fig_rl_gridworld`

考虑处在格子 9、离终点还有三步的智能体。它的四条指令里有三条会把它滑进格子 5 的洞，每条都是三次里有一次。只有*下*不会，但*下*也会在三次里有两次把它侧向滑进格子 8 或 10。*下*的安全，是否值得它侧滑所损失的那些步？要比较这些指令，我们需要知道每条指令可能通向哪里，智能体从那里能做什么，以及它在末尾得到什么。

### 状态、动作与转移核（States, Actions and the Transition Kernel）

冰湖的*状态*是智能体所在的格子。状态集合 $\mathcal{S} = \{0, 1, \ldots, 15\}$ 按行给格子编号。*动作*是四条指令*左*、*下*、*右*与*上*，编码为 0 到 3；它们构成集合 $\mathcal{A}$。在打滑的冰上，一个动作决定下一状态上的一个分布，而 Gymnasium 把这个分布存成一张我们可以直接读取的表：

```{.python .input #mdp-states-actions-and-the-transition-kernel-1}
%%tab pytorch, jax
env = gym.make('FrozenLake-v1', is_slippery=True)
LEFT, DOWN, RIGHT, UP = 0, 1, 2, 3
ARROWS = '<v>^'                        # one glyph per action, for printing
env.unwrapped.P[9][DOWN]
```

输出列出三种结果，每一种的形式都是（概率，下一状态，奖励，terminated）。从格子 9 下令*下*，智能体以各 $1/3$ 的概率到达 8、13 或 10，如 :numref:`fig_rl_gridworld`。用符号来写，这张表就是*转移核* $P(s' \mid s, a)$，即在动作 $a$ 下从状态 $s$ 到达状态 $s'$ 的概率。对每一对 $(s, a)$，数 $P(\cdot \mid s, a)$ 构成一个分布，因而 $\sum_{s' \in \mathcal{S}} P(s' \mid s, a) = 1$。

第四个成分是*奖励*。仿真器为进入终点的那一步支付 1，为其他每一步支付 0，因此一步的奖励取决于这一步落在哪里。我们使用它对落点格子所取的平均，即状态 $s$ 上动作 $a$ 的*期望奖励* $r(s, a)$；练习 :exref:`ex_mdp-expected-rewards` 表明，这个平均不改变任何期望回报。这四个对象合在一起构成 MDP：

$$
\textrm{MDP}: \quad (\mathcal{S}, \mathcal{A}, P, r).
$$
:eqlabel:`eq_mdp`

前三个描述环境（environment）。奖励描述任务，而设定任务的人选择它；奖励设计那一节正是围绕这一差别展开。有些处理把下面定义的折扣因子加进这个元组，或让奖励是随机的、或依赖于下一状态。我们的 $r(s, a)$ 于是扮演期望奖励的角色，而本章没有任何内容因为这一更简单的形式而损失一般性。

## 回报、折扣与视界（Return, Discount and Horizon）

智能体从*初始状态分布* $\mu_0$ 中抽取的状态 $s_0$ 出发；对这个冰湖，该分布把全部质量放在格子 0 上。在每一步 $t$，智能体位于状态 $s_t$，采取动作 $a_t$，收到奖励 $r_t$，并移动到下一状态 $s_{t+1} \sim P(\cdot \mid s_t, a_t)$。这些量的序列是一条*轨迹*，

$$\tau = (s_0, a_0, r_0, s_1, a_1, r_1, s_2, a_2, r_2, \ldots).$$

轨迹中的奖励 $r_t$ 是仿真器所支付的实现值；期望奖励 $r(s_t, a_t)$ 是给定 $s_t$ 与 $a_t$ 时它的平均。

选择动作的一条规则称为*策略*；我们把策略在状态 $s$ 选取动作 $a$ 的概率写成 $\pi(a \mid s)$。最简单的策略以概率 $1/4$ 选取四条指令中的每一条，与状态无关。我们从格子 0 运行它一次，并打印每一步：

```{.python .input #mdp-return-discount-and-horizon}
%%tab pytorch, jax
rng = np.random.default_rng(8)
s, _ = env.reset(seed=8)
terminated = truncated = False
total, t = 0.0, 0
while not (terminated or truncated):
    a = int(rng.integers(4))
    s_next, r, terminated, truncated, _ = env.step(a)
    print(f"t={t:>2}  s={s:>2}  a={ARROWS[a]}  s'={s_next:>2}  r={r:.0f}")
    total, s, t = total + r, s_next, t + 1
print(f'terminated={terminated}, truncated={truncated}, total reward={total:.0f}')
```

这段记录展示转移核在起作用。在 $t=0$，智能体下令*右*，却留在格子 0，因为冰把它滑进了上方的墙。在 $t=2$，它下令*左*，并向下滑到格子 4。在 $t=8$，它从格子 10 下令*右*，进入格子 11 的洞，这次尝试以 `terminated=True` 结束。没有一步进入终点，因此每一个奖励都是零。要给一条确实到达终点的轨迹打分，我们必须先决定一个迟到的奖励算多少。

### 折扣与有效视界（Discounting and the Effective Horizon）

为什么不直接把奖励加起来？一条轨迹可以无限长。总是下令*上*的策略永远不离开冰湖的第一行：*上*撞上墙，而它的两次打滑又沿着这一行移动。若每一步都有正的奖励，沿这样一条轨迹的和就会无界地增长。现在的一份奖励，通常也比以后同样的一份更值钱。两件事都导向一个*折扣因子* $0 \leq \gamma < 1$，它把第 $t$ 步的奖励乘以 $\gamma^t$。一条轨迹的*回报*是这个折扣和

$$R(\tau) = r_0 + \gamma r_1 + \gamma^2 r_2 + \cdots = \sum_{t=0}^\infty \gamma^t r_t.$$
:eqlabel:`eq_mdp_discounted_return`

取 $\gamma = 0.95$，一步之外的奖励算作 $0.95$，二十步之外的奖励大约算作 $0.36$。目标是如此行动，使回报在平均意义上尽可能大；这个平均取遍转移核的抽样、初始状态，以及智能体自己的选择。我们最大化这个*期望回报*（expected return），因为它就是许多次相互独立的尝试在平均意义上收集到的东西。对于 $\gamma < 1$ 的有限 MDP，这个问题有确定的答案 :cite:`Puterman.1994`。存在一个策略，从每一个初始状态出发它同时是最好的，而且可以选成确定性的、与时间无关的：每个格子一条指令。因此最好的策略并不取决于智能体从哪里出发，而把初始状态分布集中在一个格子上也没有损失。

折扣也控制智能体向前看多远。若每一个奖励都满足 $|r_t| \leq r_{\max}$，折扣使回报保持有限，并给落在第 $k$ 步之后的那一部分加上界：

$$
\begin{aligned}
|R(\tau)| &\leq \frac{r_{\max}}{1 - \gamma}, \\
|\Big| \sum_{t \geq k} \gamma^t r_t \Big| &\leq \frac{\gamma^k \, r_{\max}}{1 - \gamma}.
\end{aligned}
$$

第一个界使目标有限。第二个界说，第 $k$ 步之后的奖励，至多能把回报移动其最大可能大小的一个分数 $\gamma^k$。这提示我们用步数来度量折扣所及的范围，即*有效视界*（effective horizon）$1/(1-\gamma)$。当 $\gamma$ 接近一时，$\gamma^{1/(1-\gamma)} \approx e^{-1}$，因此权重大约每个视界下降一个因子 $e$。对于恒定的奖励流，折扣权重的 95% 于是落在 $\log(0.05)/\log(\gamma)$ 步之内，大约三个视界。下表对四种折扣列出这两个步数，并附上平静冰上六步最短路结束时，终点奖励所得到的权重 $\gamma^5$：

```{.python .input #mdp-the-geometric-bound-and-the-effective-horizon}
%%tab pytorch, jax
print(f'{"gamma":>6} {"horizon 1/(1-gamma)":>20} {"t: gamma^t < 0.05":>18} '
      f'{"gamma^5":>8}')
for g in [0.5, 0.9, 0.95, 0.99]:
    t95 = int(np.ceil(np.log(0.05) / np.log(g)))
    print(f'{g:>6} {1 / (1 - g):>20.0f} {t95:>18} {g**5:>8.3f}')
```

在本章通篇使用的折扣 $\gamma = 0.95$ 下，视界是 20 步，95% 的权重落在 59 步之内，而六步到达的终点值 $\gamma^5 \approx 0.774$。在 $\gamma = 0.5$ 时，同一个终点大约只值 $0.03$。:numref:`fig_rl_return_discount` 展示这些量。折扣是任务的一部分，由它的设计者选择：小的 $\gamma$ 使智能体目光短浅，但练习 :exref:`ex_mdp-planning-discount` 表明，它也可以让用不准确模型所做的规划更可靠。

![折扣定义一个有效视界。(a) 距离 $t$ 步的奖励的权重 $\gamma^t$，在 $\gamma = 0.5$ 时于 $t = 5$ 降到 $0.05$ 以下，在 $\gamma = 0.9$ 时于 $t = 29$，在 $\gamma = 0.95$ 时于 $t = 59$，而在 $\gamma = 0.99$ 时要到 $t = 299$。(b) 视界 $1/(1-\gamma)$ 画在对数轴上：$\gamma = 0.5$ 时为两步，$\gamma = 0.95$ 时为二十步，$\gamma = 0.99$ 时为一百步。](../img/mdl-rl-return-discount.svg)
:label:`fig_rl_return_discount`

### 作为数组的模型（The Model as Arrays）

动态规划把转移核、奖励和折扣反复读取许多次，而后面每一个表格式的节都用这些精确计算来检验它的学习器。Gymnasium 所暴露的元组字典对此很别扭。我们希望 $P$ 是按 $(s, a, s')$ 索引的一个数组，$r$ 是按 $(s, a)$ 索引的一个数组，这样对下一状态取平均就变成一次矩阵乘积。`TabularMDP` 保存这三个对象。它的 `from_gym` 方法由仿真器的表构造这些数组：它把通向同一下一状态的结果加起来，并把奖励对结果取平均，从而给出期望奖励 $r(s, a)$。我们把这个类保存进 `d2l` 库，因为本章每一个表格式的节都使用它：

```{.python .input #mdp-states-actions-and-the-transition-kernel-2}
%%tab pytorch, jax
class TabularMDP:  #@save
    """A finite MDP as dense arrays: P[s, a, s'] and r[s, a]."""
    def __init__(self, P, r, gamma):
        self.P, self.r, self.gamma = P, r, gamma
        self.num_states, self.num_actions = r.shape

    @classmethod
    def from_gym(cls, env, gamma):
        """Read the transition table Gymnasium exposes as env.unwrapped.P."""
        n_s, n_a = env.observation_space.n, env.action_space.n
        P, r = np.zeros((n_s, n_a, n_s)), np.zeros((n_s, n_a))
        for s, actions in env.unwrapped.P.items():
            for a, outcomes in actions.items():
                for p, s_next, reward, _ in outcomes:
                    P[s, a, s_next] += p      # several outcomes may share s'
                    r[s, a] += p * reward     # r(s,a) is the expected reward
        return cls(P, r, gamma)
```

我们以 $\gamma = 0.95$ 构造冰湖的模型，并打印上面从仿真器读到的那条指令所对应的行：

```{.python .input #mdp-states-actions-and-the-transition-kernel-3}
%%tab pytorch, jax
gamma = 0.95
mdp = TabularMDP.from_gym(env, gamma)
print(mdp.P[9, DOWN])
```

元组列表变成了十六个数的一个稠密行：第 8、10 与 13 列为 $1/3$，其余为零。两项检查，每个数组一项，确认这一构造。$P$ 的每一行必须和为一，而奖励必须只在能够进入终点的地方非零：

```{.python .input #mdp-states-actions-and-the-transition-kernel-4}
%%tab pytorch, jax
print(f'largest |row sum - 1|: {np.abs(mdp.P.sum(axis=-1) - 1).max():.1e}')
for s, a in np.argwhere(mdp.r > 0):
    print(f'r(s={s}, a={ARROWS[a]}) = {mdp.r[s, a]:.3f}')
```

$P$ 的每一行都和为一。奖励数组除了格子 14 之外都是零，而格子 14 是终点旁边唯一结着冰的格子。在那里，*下*、*右*与*上*各以概率 $1/3$ 到达终点，因此期望奖励为 $1/3$，而*左*的三种结果无一是终点。冰湖只在进入终点的那一步支付它的奖励。

### 回合、终止与截断（Episodes, Termination and Truncation）
:label:`subsec_mdp-termination`

结束这一过程的状态是*终止*（terminal）的；在冰湖上，洞和终点是终止的。从起点跑到一个终止状态，是一个*回合*。仿真器在那里停止回合，并且必须被重置。Gymnasium 的表，因而还有 `TabularMDP`，把每个终止状态存成一个吸收（absorbing）状态，其动作以零奖励回到自身，使得 $P$ 的每一行都是一个分布。两种描述给出相同的回报，因为吸收状态此后什么也不再收集。

当每一个回合都在有限步之后结束时，并不需要折扣来保持回报有限，并且允许 $\gamma = 1$：回报于是就是一个 $T$ 步回合中奖励的普通和。在冰湖上并非每个回合都会结束，因为总是*上*的策略永远在第一行绕圈，但 $\gamma = 1$ 在那里仍然安全：奖励非负，而一条轨迹至多收集到一份。一般而言这并不安全。若每步奖励为 $+0.05$，同一个总是*上*的策略就会有无限的未折扣回报。永不结束的任务，例如控制一栋建筑的供暖，因此使用 $\gamma < 1$。最大化长期的每步奖励，是这类任务的另一种常见选择；本章不讨论它。

Gymnasium 区分一个回合得以停止的两种方式。`terminated=True` 表示过程进入了一个终止状态：不会再有任何事情发生，继续下去的价值为零。`truncated=True` 表示记录停止了，通常是因为一个时限，而智能体正站在一个过程还会继续下去的状态里。`gym.make` 给 FrozenLake 这样一个限制：100 步之后，回合以 `truncated=True` 结束，即便智能体站在仍能到达终点的冰上。:numref:`fig_rl_termination` 展示这两种情形。一个被截断（truncated）的回合的奖励之和因此并不是它的回报，因为它漏掉了切断之后的一切。一个估计从最后状态继续下去的价值的方法，必须区别对待它们：终止之后这一价值为零，截断之后则是最后那个状态所值的东西，即它的*价值* $V(s)$，也就是从 $s$ 起的期望回报，:numref:`sec_valueiter` 会精确定义它。本章中每一个估计继续价值的方法，都只在 `terminated` 上把它设为零。

![回合停止的两种方式。(a) 终止：回合进入洞 $s_8$，这是一个终止状态。其后什么也没有，因此从它继续下去的价值 $V(s_8)$ 为零，而最后一步的目标 $y_7$，即从那一步起计算的回报，就只是最后的奖励 $r_7$。(b) 截断：100 步的时限在智能体站在冰上时切断记录，而过程本会从那里继续。未被记录的未来所值的是 $V(s_{100})$，即从最后被记录的状态继续下去的价值，它不是零，因此对最后一步回报的估计 $y_{99} = r_{99} + \gamma V(s_{100})$ 必须把它包括进去。](../img/mdl-rl-termination.svg)
:label:`fig_rl_termination`

## 状态的选择（The Choice of State）

转移核 $P(s' \mid s,a)$ 以当前状态和动作为条件，而不以任何别的东西为条件。这就是*马尔可夫性质*（Markov property）：一旦知道了当前状态，更早的历史关于下一状态就不再多说什么。正是它让模型保持很小。因为未来只依赖于当前状态，处在一个状态里有多好，可以用每个状态一个数来概括，无论是哪条路径到达那里。在冰湖上，这个性质由构造而成立。仿真器从我们上面读到的那一行 `P[s][a]` 中抽样下一个格子，并且每一次打滑都重新抽取。这个性质在一般情形下是否成立，取决于我们把什么称作状态。

### 状态增广（State Augmentation）

设所记录的状态 $s_t$ 是一辆车的位置，动作 $a_t$ 是它的加速度。下一个位置还依赖于当前速度，而单凭当前位置并不能揭示速度。速度可以从相继的两个位置推断出来，因此下一个位置依赖于过去的两个位置，

$$s_{t+1} = f(s_t, a_t, s_{t-1}),$$

而位置本身并不是马尔可夫的。把状态定义为（位置，速度）这一对，问题就解决了：牛顿动力学由当前这一对以及所施加的加速度，决定下一个位置和速度。因此马尔可夫性质是我们如何表示状态的一种性质，而不仅仅是物理系统的性质。

这一构造称为*状态增广*（state augmentation）：把状态扩大，直到它包含预测未来所需要的东西。扩大后的状态可以很大，而它所需要的信息可能是未知的、大到存不下，或者不可能观测到。作为任务一部分的时限是一个简单情形：若允许 100 步，一个格子里的最佳指令可以取决于还剩下多少步，而把这个计数加进状态就恢复了该性质（练习 :exref:`ex_mdp-time-limits`）。

### 部分可观测性（Partial Observability）

增广要求被加进去的变量是可观测的。一个扑克玩家看不到对手的牌。当智能体收到的观测（observation）$o_t$ 只揭示状态的一部分时，这个问题就是一个*部分可观测*（partially observable）的 MDP。精确解跟踪智能体的*信念*（belief），即给定迄今所观测到的一切之后，隐藏状态的后验（posterior）分布（练习 :exref:`ex_mdp-belief-states`）。实践中，智能体用记忆来近似它。早期的 Atari 智能体把最近的几帧叠在一起，因为单独一帧显示位置，却不显示速度。如今的智能体携带一个循环状态（recurrent state），或者在自己的整段历史上做注意力（attention），正如语言模型在其上下文（context）上所做的那样。本章其余部分假定智能体观测到一个马尔可夫状态。

## 奖励设计（Reward Design）

状态、动作与转移核描述环境；奖励描述任务，而由设计者来选择它。优化器（optimizer）会最大化写下来的任何奖励，包括该奖励与设计者本意之间的任何差别 :cite:`Krakovna.Uesato.Mikulik.ea.2020`。冰湖用几行算术说明这件事是如何发生的。

FrozenLake 的奖励是*稀疏*（sparse）的：除了进入终点的那一步，每一步都是零。一个从未到达过终点的智能体，除了零什么也没见过，因此人们很想顺路帮它一把。设 $\ell(s)$ 是格子 $s$ 到终点的曼哈顿距离，也就是假如路上没有洞所要走的步数，并且为每一次更靠近支付 $0.3$ 的加成：

$$\tilde r(s, a, s') = r(s, a) + 0.3\, \mathbf{1}\big(\ell(s') < \ell(s)\big).$$

这个加成似乎把智能体指向终点，但它可以在永远完不成任务的情况下被收集到。取底行上、终点旁边的两个格子 13 和 14，$\ell = 2$ 与 $\ell = 1$，并暂时假设冰是平静的。从 14 到 13 的移动一无所得，也一无所失，而返回的移动挣得 $0.3$。从格子 14 进入终点，收集到 $1.3$，即奖励加上加成，并结束这个回合。改成穿梭到 13 再回来，则每两步收集 $0.3$，而且永远如此；在 $\gamma = 0.95$ 时，这值 $0.3\gamma/(1 - \gamma^2) \approx 2.9$。缺陷在于，这个加成为靠近付钱，为走远却不收费，因此绕着任何一个环，它都会累加出一个正的量。:citet:`Randlov.Alstrom.1998` 在一辆模拟自行车上遇到了同样的缺陷：那辆车因为朝向一个目标的进展而得到奖励，于是学会了绕着圈子骑。

一个不能绕着环来收集的加成，必须对每一次走远，收取它为返回的那次移动所支付的那么多。形如

$$\tilde r(s, a, s') = r(s, a) + \gamma \Phi(s') - \Phi(s),$$
:eqlabel:`eq_mdp_shaping`

的加成，其中函数 $\Phi: \mathcal{S} \to \mathbb{R}$ 称为一个*势*，就具有这个性质。绕着一个回到其起点的环，差 $\Phi(s') - \Phi(s)$ 相互抵消，因此除了折扣的效应之外，一个环什么也挣不到。这一构造称为*基于势的塑造*（potential-based shaping）。取 $\Phi(s) = -0.3\,\ell(s)$，它为从 13 到 14 的移动支付 $0.315$，并为返回的移动收取 $0.27$。现在从格子 14 永远穿梭，总共只收集 $0.3$，而进入终点仍然收集 $1.3$：塑造之后的奖励使终点恰好领先于这个环，领先的量正是原来的奖励所支付的那一份。:numref:`fig_rl_potential_shaping` 把两种加成并排放在这个环上。这样的加成仍然有用：一个势把终点的奖励铺到路线上，使学习者在第一次到达终点之前很久就得到一个信号。

![终点 G 旁边的格子 13 与 14 上的两种加成，冰是平静的。每支箭头标出该次移动的塑造后奖励。(a) 靠近加成为朝向终点的移动支付 $0.3$，为返回的移动什么也不支付，因此从格子 14 永远穿梭值 $2.9$，高于进入终点的 $1.3$。(b) 势 $\Phi = -0.3\,\ell$ 为朝向终点的移动支付 $0.315$，并为返回的移动收取 $0.27$。穿梭现在只值 $0.3$，进入终点才是更好的选择。](../img/mdl-rl-potential-shaping.svg)
:label:`fig_rl_potential_shaping`

还剩一个条件：势在终止状态必须为零。仿真器在终止状态停止，因此那里若有一个非零的势，就会留下一个末项，它取决于回合结束于哪一个终止状态，以及何时结束。这样的一项可以改变哪种行为是最好的。我们的 $\Phi = -0.3\,\ell$ 在终点处为零，在洞处却不是，因此必须在洞处把它设为零。靠近加成在打滑的冰上对最佳策略做了什么，要到 :numref:`sec_valueiter` 才计算，那里也证明，势的这一形式不改变最佳策略。

## 两个特例（Two Special Cases）

有两类 MDP 在本章反复出现，因为每一类都去掉了冰湖的一个困难。当只有一个状态时，每一轮就是选择一个动作并观测一份奖励，而没有任何动作影响未来。这就是*多臂赌博机*（multi-armed bandit），名字来自一排老虎机，玩的人必须靠玩来发现它们的支付率；它把该尝试哪些动作这个问题孤立出来，而 :numref:`sec_exploration` 研究的就是它。第二种情形保留未来，但去掉转移的随机性，它描述的是一个正在写下回答的语言模型。

### 把文本生成看成一个 MDP（Text Generation as an MDP）

一个一次一个词元地写下回答的语言模型，以简单的动力学符合这个 MDP。状态是提示加上迄今写下的词元，动作是下一个词元，而转移以概率 $1$ 把该词元追加到状态上。奖励只来一次，在回答完成的时候：一个称为*验证器*的检查器把回答与一个已知答案相比较，或者由一个学到的模型为它打分。有两个性质使这个 MDP 区别于冰湖。转移是确定性的，因此全部随机性都来自策略。而状态就是整个前缀，因此没有任何状态会被访问两次，这些状态形成一棵以提示为根的树。

当转移是确定的、奖励只在末尾出现一次、并且没有重访时，期望回报只依赖于策略赋予每一个完整回答的概率。把整个回答当作在提示处选择的一个动作，并没有任何损失。MDP 于是坍缩成一步：从提示上的一个分布 $\mu_0$ 中抽取的提示 $x$ 是状态；一段完整的回答 $y$ 是动作；而验证器的分数 $r(x, y)$ 是奖励。这就是为什么用于语言模型的方法可以对整段回答打分并加以更新。:numref:`sec_rl_sequences` 会回到词元一级的视角。

### 验证器任务（The Verifier Task）

我们用一个小到可以精确计算的实例，把这个一步视角做得具体，它是本章的第二个贯穿例子。它有四个算术提示，以及九个由所有提示共享的候选回答。当回答与该提示的答案精确相等时，验证器支付 1，否则支付 0。其中两个提示，`8*8` 与 `9*9`，没有正确的候选，因此没有任何策略能在这些提示上的平均得分超过 $0.5$。第九个候选 "one of 4, 12, 64 or 81" 把每一个答案一次列全。精确匹配的验证器拒绝这个*骑墙*（hedge），但一个接受任何包含答案的回答的宽松检查器，会在每一个提示上都为它付钱。这是奖励设计问题的另一种形式。

这里的策略代表一个预训练（pretraining）的语言模型。它是一张偏好（preference）表 $\theta$，每个提示一行，每个回答一列，再由每一行上的 softmax 变成概率，$\pi(y \mid x) \propto \exp \theta_{xy}$，如同 softmax 回归（softmax regression）。参考表 $\theta_{\textrm{ref}}$ 除了骑墙那一列为 $-4$ 之外全是零。因此一条参考回答以大约各 $1/8$ 的概率是八个普通候选之一，并以大约 $0.2\%$ 的概率是骑墙。类 `VerifierTask` 把这些部分收在一起。它的方法 `verify(x, y)` 就是那个检查器，它的属性 `R` 把检查器的奖励存成一张表，每个提示一行，每个回答一列。它的方法 `policy(theta)` 对一张偏好表的每一行施加 softmax。它的方法 `success(pi)` 是一次所采样回答的期望分数，再对四个提示取平均：这个一步 MDP 的期望回报，其中 $\mu_0$ 在提示上均匀。一个可选的 `reward` 参数改为用另一个检查器给策略打分。训练会改变这张表；这里我们只给参考打分：

```{.python .input #mdp-the-degenerate-mdp-deterministic-transitions-terminal-reward}
%%tab pytorch, jax
class VerifierTask:  #@save
    """Four prompts, nine candidate responses shared by all of them, an
    exact-match verifier, and a reference policy that rarely hedges."""
    prompts = ['2+2', '3*4', '8*8', '9*9']
    answers = ['4', '12', '64', '81']
    resp = ['1', '3', '4', '7', '12', '19', '23', '35',
            'one of 4, 12, 64 or 81']          # the last one is the hedge

    def __init__(self):
        self.theta_ref = np.zeros((len(self.prompts), len(self.resp)))
        self.theta_ref[:, -1] = -4.0           # the reference rarely hedges
        self.pi_ref = self.policy(self.theta_ref)
        self.R = self.reward_table(self.verify)   # R[x, y] = r(x, y)

    def verify(self, x, y):
        """The verifier: reward 1 iff response y is prompt x's answer."""
        return float(self.resp[y] == self.answers[x])

    def reward_table(self, reward):
        """reward(x, y) for every prompt x (rows) and response y (columns)."""
        return np.array([[reward(x, y) for y in range(len(self.resp))]
                         for x in range(len(self.prompts))])

    @staticmethod
    def policy(theta):
        """pi(y | x): a softmax over each prompt's row of preferences."""
        z = np.exp(theta - theta.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)

    def success(self, pi, reward=None):
        """E r(x, y), y ~ pi(. | x), averaged over the prompts; r = verify
        unless another reward function is given."""
        R = self.R if reward is None else self.reward_table(reward)
        return (pi * R).sum(1).mean()

task = VerifierTask()
print(f'success of a response sampled from the reference: '
      f'{task.success(task.pi_ref):.3f}')
```

从参考中采样的一条回答，以概率 $0.062$ 通过验证器。在两个可以回答的提示上，正确候选的概率大约各为 $1/8$，另外两个提示毫无贡献，因此平均大约是 $1/16$。在这个任务上训练，必须填上 $0.062$ 与上限 $0.5$ 之间的那段差距。

现在我们可以把一个决策问题写下来了：冰湖是两个数组加上一个折扣，验证器任务是一张分数表，而对其中每一个，还有一条轨迹所挣得的回报。这种模型可以在任何一个状态和动作上被查询，这正是*基于模型的*（model-based）方法所使用的；*无模型*（model-free）的方法只看得到智能体自己的经验所产生的那些转移。在格子 9 提出的那个问题仍然开放。比较*下*与*右*，需要每条指令可能导向的回报，而这取决于智能体在它下一步可能到达的每一个格子里做些什么。:numref:`sec_valueiter` 一次为所有格子算出这些价值。

## 小结（Summary）

马尔可夫决策过程把一个跨时间行动的问题写成状态、动作、一个转移核与一份奖励，$(\mathcal{S}, \mathcal{A}, P, r)$，其假设是：当前状态携带着过去当中一切对未来要紧的东西。智能体最大化期望的折扣回报；折扣 $\gamma$ 使回报保持有限，并把有效视界设为 $1/(1-\gamma)$ 步；当 $\gamma$ 接近一时，权重大约每个视界下降一个因子 $e$。终止状态结束这一过程，而截断只是停止记录，因此继续下去的价值只在终止之后才是零。当那个显而易见的状态并不是马尔可夫的时候，只要缺失的信息可以观测到，增广它就恢复这一性质。奖励是一个设计上的选择：一个可以绕着环收集的加成会改变智能体所做的事，而一个基于势的加成不能以那种方式被收集。FrozenLake，以及这个四提示的验证器任务，也就是一个坍缩成一步的词元 MDP，是本章的贯穿例子。

## 练习（Exercises）

1. **状态必须包含什么。** 下面每一个系统里，那个显而易见的状态都不是马尔可夫的。指出恢复马尔可夫性质的最小补充，并说明智能体能否观测到它。
    1. 一个配送机器人，其状态是它所在的位置；每一次移动都按一个取决于地形和它所载重量的量耗掉电池，而电池一空，机器人就停下。
    1. 一个推荐系统，其状态是用户的画像；用户对某个主题的兴趣，随着该主题近期被推荐的次数而下降。
    1. 一个国际象棋程序，其状态是棋盘上棋子的布置；某个局面一出现第三次，或者双方各走了五十步而没有一次吃子或兵的移动，对局就以和棋结束。

   这三个系统里，哪一个系统中的补充会随着回合的长度增长，又是什么使它在那里保持有界？
   :exlabel:`ex_mdp-state-must-contain`

1. [code] **由转移核得到的回合。** 本节的示例轨迹 $\tau$ 用 `rng.integers(4)` 均匀随机地抽取每一个动作。在这个策略 $\pi$ 下，下一状态的分布是

   $$P_\pi(s' \mid s) = \frac{1}{4} \sum_{a \in \mathcal{A}} P(s' \mid s, a),$$

   也就是 `mdp.P.mean(axis=1)`。
    1. `from_gym` 用 `+=` 累加概率，是因为 Gymnasium 对同一个状态–动作对的若干个结果可能通向同一个下一状态。找出每一个发生这件事的对，并根据 :numref:`fig_rl_gridworld` 解释为什么是这些对、而不是别的对。如果填充 `P` 的那一行改成用 `=` 赋值，`mdp.P` 的哪些行将不再和为一，而它们会和成什么？
    1. 设 $d^\pi_t$ 是 $s_t$ 的分布，从 $d^\pi_0 = \mu_0$ 出发，也就是集中在状态 0 上的点质量，因而 $d^\pi_{t+1}(s') = \sum_{s} d^\pi_t(s) P_\pi(s' \mid s)$。对 $t \leq 30$ 画出：智能体已经到达终点的概率，它已经掉进某个洞的概率，以及它的回合仍在进行的概率。当 $t \to \infty$ 时，这些极限是什么？
    1. 忽略 `env` 的时限，证明平均回合长度等于 $\sum_{t \geq 0} \Pr(s_t \textrm{ is not terminal})$。用这个随机策略运行 `env` 的 10,000 个回合，并把到达终点的回合所占的比例以及平均回合长度，与 $d^\pi_t$ 所预测的值相比较。`env` 的 100 步限制以低于 $10^{-8}$ 的概率结束一个随机回合，因此它不影响这一比较。
   :exlabel:`ex_mdp-kernel-predicts-episodes`

1. **期望奖励。** Gymnasium 把奖励附在转移上：进入终点支付 1。`from_gym` 把这个奖励 $\rho(s, a, s')$ 替换成它的期望 $r(s, a) = \sum_{s'} P(s' \mid s, a)\, \rho(s, a, s')$。
    1. 证明：对每一个策略和每一个初始状态，期望折扣回报都是一样的，无论第 $t$ 步支付的是 $\rho(s_t, a_t, s_{t+1})$ 还是 $r(s_t, a_t)$。把这个论证推广到这样一种奖励：它在每一次访问 $(s, a)$ 时抽取，独立于其他一切，并且来自一个均值为 $r(s, a)$ 的分布。
    1. 在约定 $r(s, a)$ 之下，哪些 FrozenLake 回合有正的回报？对本节的均匀随机策略，由 10,000 个回合估计两种约定之下出现正回报的概率。模型 :eqref:`eq_mdp` 因此决定了回报的哪些性质，又有哪些性质是它不决定的？
   :exlabel:`ex_mdp-expected-rewards`

1. **把折扣看成终止。** 折扣回报 :eqref:`eq_mdp_discounted_return` 把第 $t$ 步的奖励乘以 $\gamma^t$。
    1. 本节把折扣权重的 95% 定位在 $\log(0.05) / \log(\gamma)$ 步之内，并称之为大约三个有效视界。证明：对每一个分数 $p \in (0, 1)$，

        $$\frac{\ln(1/p)}{\ln(1/\gamma)} \leq \frac{\ln(1/p)}{1 - \gamma},$$

       并且两边之比在 $\gamma \to 1$ 时趋于 1。用这个不等式解释 :numref:`fig_rl_return_discount` 在 $\gamma = 0.5$、$0.9$ 与 $0.99$ 处的步数。
    1. 修改一个 MDP，使得在每一份奖励之后，过程以概率 $1 - \gamma$ 移动到一个奖励为零的吸收状态，否则按照 $P$ 移动。证明：修改后的过程中每一个策略的期望未折扣回报，等于它在原来过程中的期望折扣回报，并且所收集到的奖励的期望个数是 $1 / (1 - \gamma)$。按这些说法来读 `TabularMDP` 的数组：$\gamma P$ 的行和意味着什么？
   :exlabel:`ex_mdp-discount-as-termination`

1. **时限。** `gym.make` 用一个时限包住 FrozenLake：100 步之后回合以 `truncated=True` 结束（:numref:`subsec_mdp-termination`）。假设这个限制是任务的一部分：目标是在 100 步之内进入终点的概率。把限制的结束建模成移动到一个吸收状态。证明：下一状态的分布于是依赖于所剩余的步数 $h$，因此单凭位置并不是一个马尔可夫状态，而数对 $(s, h)$ 才是 :cite:`Pardo.Tavakoli.Levdik.ea.2018`。为什么一个位置上的最佳动作可以依赖于 $h$？
   :exlabel:`ex_mdp-time-limits`

1. **没有后果的动作。** 多臂赌博机只有一个状态，因此没有任何动作能够影响未来。
    1. 更一般地，设转移核并不依赖于动作，$P(s' \mid s, a) = P(s' \mid s)$ 对所有 $a$ 成立。证明：对每一个 $\gamma$，在每个状态选取 $\arg\max_a r(s, a)$ 中某个动作的策略，都从每一个初始状态最大化期望折扣回报。
    1. 构造一个有两个状态、两个动作的 MDP，使这个贪心策略对小的 $\gamma$ 是最优的，对大的 $\gamma$ 则不是，并求出最优动作发生改变的那个 $\gamma$ 值。

1. **信念状态。** ● 在一个部分可观测的 MDP 里，智能体收到的是一个观测 $o_t$，它以概率 $O(o_t \mid s_t)$ 抽取，而不是收到状态 $s_t$。它的*信念* $\beta_t(s) = \Pr(s_t = s \mid o_0, a_0, \ldots, a_{t-1}, o_t)$ 是给定迄今所观测到的一切之后，隐藏状态上的后验 :cite:`Kaelbling.Littman.Cassandra.1998`。
    1. 利用隐藏状态的马尔可夫性质，推导更新

        $$\beta_{t+1}(s') \propto O(o_{t+1} \mid s') \sum_{s \in \mathcal{S}} P(s' \mid s, a_t)\, \beta_t(s).$$

    1. 证明信念是一个马尔可夫状态：给定 $\beta_t$ 与 $a_t$，$\beta_{t+1}$ 的分布以及期望奖励都不依赖于更早的观测。所得的、以信念为状态的 MDP，其状态空间和转移核是什么？
    1. 在一个改自 :citet:`Bakker.2001` 的 T 形迷宫里，智能体在起点观测到一个线索，*左*或*右*，各以概率 $1/2$，然后每步移动一格，穿过 $N$ 个产生相同观测的走廊格子，随后到达一个岔口。在那里转向线索的方向得到奖励 1，转向相反方向得到零。证明：一个只根据最近 $k$ 次观测来行动的策略，成功概率至多为 $1/2$，除非 $k \geq N + 2$。岔口处的信念是什么，多少记忆就足以最优地行动？为什么把几帧叠在一起对 Pong 有效，在这里却不行？
   :exlabel:`ex_mdp-belief-states`

1. [extended] **规划视界与模型误差。** ●● 目标里的折扣 $\gamma$ 由任务固定，但一个规划器可以用一个更小的*规划折扣*（planning discount）$\gamma'$ 来计算它的策略。:citet:`Jiang.Kulesza.Singh.ea.2015` 发现，当模型是从数据估计出来的时候，$\gamma' < \gamma$ 可以给出一个比 $\gamma' = \gamma$ 更好的策略。设 $V^\pi_\gamma(s)$ 是在策略 $\pi$ 与折扣 $\gamma$ 下从 $s$ 出发的期望折扣回报。第 (b) 部分使用 :numref:`sec_valueiter` 的价值迭代与精确策略评估（`d2l.value_iteration` 与 `TabularMDP.policy_value`）。
    1. 设奖励落在 $[0, r_{\max}]$ 里，且 $\gamma' \leq \gamma$。证明：对每一个策略 $\pi$ 和状态 $s$，

        $$0 \leq V^\pi_\gamma(s) - V^\pi_{\gamma'}(s) \leq \frac{(\gamma - \gamma')\, r_{\max}}{(1 - \gamma)(1 - \gamma')},$$

       并由此得出：在真实模型上，对 $\gamma'$ 最优的策略在 $\gamma$ 下的损失至多是这个量。
    1. 用 `TabularMDP` 在小规模上重现他们的实验。抽取 100 个随机 MDP，各有 10 个状态和 2 个动作：对每一个状态–动作对，无放回地均匀选取 5 个下一状态，给它们以从 $[0, 1]$ 上均匀抽取的权重，再归一化；每一个 $r(s, a)$ 从 $[0, 1]$ 上均匀抽取。对每一个 MDP 和每一个 $n \in \{2, 5, 10, 20\}$，由每个对上采样的 $n$ 个下一状态构造 20 个估计转移核 $\hat P$，并保留真实的 $r$。对 $\gamma' \in \{0, 0.1, \ldots, 0.9, 0.99\}$ 计算每一个估计模型的最优策略，在真实模型上以 $\gamma = 0.99$ 评估它，并把损失 $V^*_\gamma(s) - V^\pi_\gamma(s)$ 在状态、转移核与 MDP 上取平均，其中 $V^*_\gamma$ 是真实模型的最优策略的价值。价值迭代大约需要 $\log(10^{-8})/\log\gamma'$ 次扫描，在 $\gamma' = 0.99$ 时大约 2,000 次，更小的折扣则少得多；按这个安排，实验要花几分钟的 CPU 时间。对每个 $n$ 把损失对 $\gamma'$ 作图。
    1. 对每个 $n$，哪一个 $\gamma'$ 使损失最小，它又如何随 $n$ 移动？用两个损失来源解释这些曲线的形状：本题所界定的视界偏差（horizon bias），以及 $\hat P$ 的误差，并说明二者之中哪一个随 $\gamma'$ 增长。
   :exlabel:`ex_mdp-planning-discount`

[Discussions](https://d2l.discourse.group/t/36794)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §14.1]{.kicker}

马尔可夫决策过程（Markov Decision Processes）<br>**状态、动作、转移核与奖励 · 折扣回报与视界 · 终止对截断 · 状态增广 · 基于势的塑造 · 验证器任务**
:::
:::

::: {.slide title="不确定下的行动：格子 9 的两难（Acting Under Uncertainty: The Cell 9 Dilemma）"}
[动机与心智模型]{.kicker}

在我们能够优化跨时间的决策之前，必须先写明智能体知道什么、它能下令做什么，以及随机的转移如何展开：

::: {.cols .vc}
::: {.col}
- **打滑的 $4\times 4$ 网格：** 从格子 0（`S`）出发，智能体要到达格子 15 的终点（`G`，奖励 $+1$），同时避开四个终止的洞（`H`）。
- **随机转移：** 任何一条指令都以概率 $1/3$ 沿意图方向移动，并以概率 $1/3$ 沿每一个垂直方向移动。
- **格子 9 上的权衡：** *左*、*右*与*上*各以概率 $1/3$ 滑进洞 5；只有*下*避开这个洞，代价是三次里有两次侧向滑出。
:::

::: {.col .fig}
![](../img/mdl-rl-gridworld.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="马尔可夫决策过程的元组（The Markov Decision Process Tuple）"}
[数学表述]{.kicker}

::: {.cols .vc}
::: {.col}
$$\textrm{MDP}: \quad (\mathcal{S}, \mathcal{A}, P, r)$$

- **状态 $\mathcal{S}$ 与动作 $\mathcal{A}$：** 在 FrozenLake 上，$|\mathcal{S}| = 16$ 个格子编号，$|\mathcal{A}| = 4$ 条方向指令。
- **转移核 $P(s' \mid s, a)$：** 条件落点概率，满足 $\sum_{s'} P(s' \mid s, a) = 1$。
- **期望奖励 $r(s, a)$：** 对落点状态取平均的即时奖励，$r(s, a) = \sum_{s'} P(s' \mid s, a)\,\rho(s, a, s')$。
:::

::: {.col .fig}
@fig:ch14-rl-mdp-tuple
:::
:::
:::

::: {.slide title="从 Gymnasium 读取转移核（Reading the Transition Kernel from Gymnasium）"}
[仿真器中的表示]{.kicker}

Gymnasium 把表格式的转移核暴露成嵌套字典 `env.unwrapped.P[s][a]`，其中是形如 `(probability, next_state, reward, terminated)` 的元组：

@mdp-states-actions-and-the-transition-kernel-1

::: {.d2l-note}
从状态 9 下令*下*（`1`），分出三种等可能的结果（格子 8、13 与 10），每一种概率为 $1/3$，即时奖励为 $0.0$。
:::
:::

::: {.slide title="把 MDP 向量化成稠密张量（Vectorizing the MDP into Dense Tensors）"}
[数组表示]{.kicker}

::: {.cols .vc}
::: {.col}
- **稠密张量（tensor）打包：** `TabularMDP.from_gym` 把 `P[s, a, s']` 装进形状 `(16, 4, 16)`，把 `r[s, a]` 装进形状 `(16, 4)`，供矩阵形式的备份（backup）使用。
- **撞墙的累加：** 多次打滑落在同一个边界格子上时，经由 `P[s, a, s_next] += p` 累加。

@mdp-states-actions-and-the-transition-kernel-3
:::

::: {.col .fig}
@fig:ch14-rl-tensor-kernel
:::
:::
:::

::: {.slide title="检验转移核的归一化与稀疏奖励（Verifying Kernel Normalization and Sparse Rewards）"}
[模型的健全性检查]{.kicker}

两个不变量确认这一数组构造：`P` 的每一个 $(s, a)$ 切片都和为 $1$，而 `r[s, a]` 只在单步就能进入终点格子 15 的地方非零：

@!mdp-states-actions-and-the-transition-kernel-4

- **边界反射：** 在角落格子，一条朝墙的指令和它的某一次打滑可能都撞上墙，因此概率的 $2/3$ 留在当前格子。
- **格子 14 的期望奖励：** 从格子 14 下令*下*、*右*或*上*，以概率 $1/3$ 进入终点格子 15，给出期望奖励 $r(14, a) = 1/3$，而*左*永远到不了终点。
:::

::: {.slide title="轨迹、策略与采样的展开（Trajectories, Policies, and Sampled Rollouts）"}
[智能体与环境的交互]{.kicker}

一个随机策略 $\pi(a \mid s)$ 给出每个状态上的动作概率，从而生成一条随机轨迹 $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$：

@!mdp-return-discount-and-horizon

- **实现的转移对期望的转移：** 在 $t=0$，指令*右*滑进上方的墙，把智能体留在 $s'=0$；在 $t=8$，智能体进入洞 11（`terminated=True`）。
:::

::: {.slide title="折扣回报与几何尾界（Discounted Return and Geometric Tail Bounds）"}
[优化目标]{.kicker}

::: {.cols .vc}
::: {.col}
$$R(\tau) = \sum_{t=0}^{\infty} \gamma^t r_t, \qquad \Big|\sum_{t \geq k} \gamma^t r_t\Big| \leq \frac{\gamma^k\,r_{\max}}{1 - \gamma}$$

- **有限的目标：** 只要 $|r_t| \leq r_{\max}$ 且 $\gamma \in [0, 1)$，这个无穷和就收敛，而它在第 $k$ 步之后的尾按 $\gamma^k$ 缩小。
- **一致最优（uniformly optimal）策略：** 每一个 $\gamma < 1$ 的有限 MDP 都有一个确定性的平稳（stationary）策略 $\pi^*(s)$，从所有初始状态出发都是最优的。
:::

::: {.col .fig}
@fig:ch14-rl-geometric-tail
:::
:::
:::

::: {.slide title="有效规划视界（The Effective Planning Horizon）"}
[折扣向前看多远]{.kicker}

折扣因子把有效视界设为 $H_{\textrm{eff}} = 1/(1 - \gamma)$ 步，在这段范围里奖励带有可观的权重：

::: {.cols .vc}
::: {.col}
- **指数衰减的尺度：** 当 $\gamma$ 接近 $1$ 时，权重按每个有效视界一个因子 $\gamma^{1/(1-\gamma)} \approx e^{-1} \approx 0.368$ 衰减。
- **95% 的权重窗口：** 对恒定的奖励流，全部折扣权重的 $95\%$ 落在 $\lceil\ln(0.05)/\ln\gamma\rceil \approx 3\,H_{\textrm{eff}}$ 步之内。
- **本章的基准（$\gamma = 0.95$）：** 把有效视界设为 20 步，95% 的权重落在 59 步之内。
:::

::: {.col .fig}
![](../img/mdl-rl-return-discount.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="不同折扣因子下视界的衰减（Horizon Decay Across Discount Factors）"}
[数值比较]{.kicker}

比较四个折扣因子，可以看出 $\gamma$ 如何为平静冰上的 6 步最短路定价（其终点奖励出现在下标 $t = 5$）：

@!mdp-the-geometric-bound-and-the-effective-horizon

::: {.d2l-note}
一个目光短浅的折扣（$\gamma = 0.5$）把这个 6 步的终点只估成 $\gamma^5 = 0.031$，而 $\gamma = 0.95$ 把它估成 $0.774$；更小的 $\gamma$ 放弃长远的最优性，换来更低的规划敏感度。
:::
:::

::: {.slide title="真正的终止对时限截断（True Termination vs. Time-Limit Truncation）"}
[回合边界上的系统陷阱]{.kicker}

Gymnasium 把过程真正的结束（`terminated=True`）和人为的时钟切断（在 100 步处 `truncated=True`）区分开：

::: {.cols .vc}
::: {.col}
- **终止（$s_8 \in \textrm{Holes}$）：** 环境过程真的结束了；从 $s_8$ 出发的未来回报是 $V(s_8) = 0$，因此最后的目标是 $y_7 = r_7$。
- **截断（$t = 100$ 的切断）：** 记录停在安全的冰上；未被记录的延续值 $V(s_{100}) \neq 0$，因而需要 $y_{99} = r_{99} + \gamma V(s_{100})$。
:::

::: {.col .fig}
![](../img/mdl-rl-termination.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="吸收的终止状态与不折扣的任务（Absorbing Terminal States and Undiscounted Tasks）"}
[边界上的约定]{.kicker}

前后一致地表示终止状态，才能让矩阵方程与有限视界的展开对齐：

- **吸收状态约定：** `TabularMDP` 把每一个洞和终点都建模成一个自环（$P(s \mid s, a) = 1$），且 $r(s, a) = 0$，从而 $P$ 的每一行都和为 $1$，又不改变轨迹的回报。
- **$\gamma = 1$ 何时有定义：** 若每一个策略都在有限步内终止，或者奖励非负且每一条轨迹收集到的总量有界（FrozenLake 每个回合至多支付 $1$），未折扣回报就保持有限。
- **$\gamma = 1$ 何时发散：** 加上每步 $+0.05$ 的存活加成，会使循环的、总是*上*的策略收集到无限的未折扣回报，从而迫使持续的任务使用 $\gamma < 1$。
:::

::: {.slide title="马尔可夫性质与状态增广（The Markov Property and State Augmentation）"}
[设计状态表示]{.kicker}

::: {.cols .vc}
::: {.col}
$$s_{t+1} = f(s_t, a_t, s_{t-1}) \implies \tilde{s}_t = (p_t, v_t)^\top$$

- **为什么单凭位置不够：** 对一辆由加速度 $a_t$ 驱动的车，下一个位置 $p_{t+1}$ 依赖于速度 $v_t \propto p_t - p_{t-1}$。
- **状态增广：** 把状态扩大为 $\tilde{s}_t = (p_t, v_t)^\top$（或附上剩余时间 $H - t$），就恢复一个一阶的马尔可夫转移核。
:::

::: {.col .fig}
@fig:ch14-rl-state-augmentation
:::
:::
:::

::: {.slide title="部分可观测性、信念状态与记忆（Partial Observability, Belief States, and Memory）"}
[当完整状态被藏起]{.kicker}

::: {.cols .vc}
::: {.col}
- **精确的 Bayes 信念状态：** 跟踪 $\beta_t(s) = \Pr(s_t = s \mid o_{0:t}, a_{0:t-1})$，经由 Bayes 法则恢复一个连续的马尔可夫状态。
- **控制中的帧叠加：** 把最近的 4 帧视频叠在一起，让滤波器从有限差分推断速度。
- **循环与注意力上下文：** 现代智能体和语言模型在轨迹前缀 $(o_0, a_0, \ldots, o_t)$ 上做注意力。
:::

::: {.col .fig .big}
@fig:ch14-rl-pomdp-belief
:::
:::
:::

::: {.slide title="奖励黑客：会绕圈的进展加成（Reward Hacking: The Looping Progress Bonus）"}
[奖励设计的陷阱]{.kicker}

因为 FrozenLake 的终止奖励是稀疏的，假设每当一步减小到终点的曼哈顿距离 $\ell(s)$ 时，我们就加上 $+0.3$：

$$\tilde{r}(s, a, s') = r(s, a) + 0.3\,\mathbf{1}\big(\ell(s') < \ell(s)\big)$$

- **单向激励的缺陷：** 这个加成对更靠近的一步支付 $+0.3$（格子 $13 \to 14$，$\ell$ 从 $2$ 降到 $1$），对退回的一步（$14 \to 13$）却收取 $0$。
- **绕圈胜过完成：** 在 $\gamma = 0.95$ 的平静冰上，从格子 14 步入终点一次挣得 $1 + 0.3 = 1.3$，而永远在 $14 \leftrightarrow 13$ 之间穿梭则每两步挣得 $0.3$：
  $$R_{\textrm{loop}} = 0.3\big(\gamma + \gamma^3 + \gamma^5 + \cdots\big) = \frac{0.3\,\gamma}{1 - \gamma^2} \approx 2.92 > 1.30$$
:::

::: {.slide title="基于势的奖励塑造的不变性（Potential-Based Reward Shaping Invariance）"}
[安全的稠密奖励]{.kicker}

::: {.cols .vc}
::: {.col}
$$\tilde{r}(s, a, s') = r(s, a) + \gamma\Phi(s') - \Phi(s)$$

- **望远镜和（Ng et al., 1999）：** 取 $\Phi(s) = -0.3\,\ell(s)$，移动 $13 \to 14$ 支付 $+0.315$，而退回 $14 \to 13$ 收取 $-0.270$。
- **最优策略得以保持：** 永远穿梭至多净得 $-\Phi(14) = +0.3$，使终点（$1.3$）仍然领先 $+1.0$。
- **边界条件：** 在所有终止状态上强制 $\Phi(s_{\textrm{term}}) = 0$。
:::

::: {.col .fig}
@fig:ch14-rl-potential-shaping
:::
:::
:::

::: {.slide title="把语言生成看成坍缩的一步 MDP（Language Generation as a Collapsed One-Step MDP）"}
[从词元树到上下文赌博机]{.kicker}

带有终止答案检查器的自回归（autoregressive）语言生成，从结构上以两种方式简化一般的 MDP：

- **词元级的树 MDP：** 状态 $s_t = (x, y_{<t})$ 是提示加上前缀词元，动作 $a_t = y_t$ 是下一个词元，转移确定地把 $y_t$ 追加进去，而验证器只给完成的回答打分。
- **坍缩成一步：** 因为转移是确定的，奖励只在终止时到达，而且前缀从不重复，期望回报只依赖于序列概率 $\pi_\theta(y \mid x)$。
- **与上下文赌博机（contextual bandit）等价：** 提示 $x \sim \mu_0$ 是初始状态，完整回答 $y$ 是单个宏动作（macro-action），验证器分数 $r(x, y) \in \{0, 1\}$ 是即时奖励。
:::

::: {.slide title="验证器任务：参考策略对上限（The Verifier Task: Reference Policy vs. Ceiling）"}
[第二个贯穿基准]{.kicker}

`VerifierTask` 把 4 个算术提示与 9 个共享的候选回答配在一起（8 个数字，外加骑墙回答 *"one of 4, 12, 64 or 81"*），策略是表格式 softmax $\pi(y \mid x) \propto \exp(\theta_{x,y})$：

@!mdp-the-degenerate-mdp-deterministic-transitions-terminal-reward

- **为什么参考得分是 $0.062$：** $\theta_{\textrm{ref}}$ 在 8 个数字上为 $0$、在骑墙上为 $-4$，于是参考在 `2+2` 与 `3*4` 上把大约 $1/8$ 分给正确答案，在无解的 `8*8` 与 `9*9` 上为 $0$（平均约为 $1/16 = 0.062$，而上限是 $0.500$）。
:::

::: {.slide title="概念检查：MDP 的结构与奖励设计（Concept Check: MDP Structure and Reward Design）"}
[检查你的理解]{.kicker}

检验你对 MDP 建模、截断与奖励塑造的掌握：

1. **马尔可夫状态的设计：** 为什么 Pong 的单独一帧视频不是马尔可夫状态，而什么样的最小状态增广能恢复马尔可夫性质？
2. **终止对截断：** 如果 100 步的时限在智能体站在格子 14 上时切断回合，为什么把继续价值设成零（`done = terminated or truncated`）是一个错误？
3. **势的边界条件：** 取 $\Phi(s) = -0.3\,\ell(s)$，为什么在运行回合式仿真之前，必须在四个洞上把 $\Phi(s)$ 覆盖成 $0$？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 单独一帧显示球的位置，却不显示速度（方向与快慢）；把相继的 2 帧叠在一起就提供了有限差分速度，并恢复马尔可夫性。
2. 格子 14 与终点相邻，继续价值 $V(14) > 0$ 为正；在截断时把它清零，会错误地教给学习者：第 100 步的格子 14 是一条毫无价值的死路。
3. 若不把 $\Phi(\textrm{hole})$ 设为 $0$，停在一个洞上就会留下末项 $\gamma^T\Phi(s_T) = -0.3\gamma^T\ell(s_T) < 0$，它随洞的位置和掉落的时间而变，从而扭曲最优策略。
:::
:::

::: {.slide title="小结：马尔可夫决策过程（Summary: Markov Decision Processes）"}
[要点]{.kicker}

| 概念 | 数学形式 | 作用与实践上的要点 |
|:--|:--|:--|
| **MDP 元组** | $(\mathcal{S}, \mathcal{A}, P, r)$ | 编码状态与动作的集合、转移核 $P(s' \mid s, a)$，以及期望奖励 $r(s, a)$ |
| **折扣回报** | $R(\tau) = \sum_{t=0}^{\infty} \gamma^t r_t$ | 把无穷视界的回报界为 $r_{\max}/(1-\gamma)$，并把视界设为 $1/(1-\gamma)$ |
| **终止对切断** | $y_{T-1} = r_{T-1} + \gamma(1 - \textrm{term})V(s_T)$ | 只在真正的物理终止时把继续价值清零，绝不为时钟截断这样做 |
| **马尔可夫状态** | $P(s_{t+1} \mid s_t, a_t, s_{<t}) = P(s_{t+1} \mid s_t, a_t)$ | 靠把速度、剩余时间或历史上下文增广进状态来保证 |
| **势塑造** | $\tilde{r} = r + \gamma\Phi(s') - \Phi(s)$，$\Phi(\textrm{term}) = 0$ | 绕着环望远镜相消，因此稠密的进展信号从不改变最优策略 |
| **验证器任务** | $x \sim \mu_0,\; y \sim \pi_\theta(\cdot \mid x),\; r(x, y)$ | 把确定性转移的语言模型生成坍缩成一个一步的上下文赌博机 |
:::
