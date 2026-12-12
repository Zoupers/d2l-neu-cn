# KL 正则化的策略优化（KL-Regularized Policy Optimization）
:label:`sec_regularized`

到目前为止，:numref:`chap_reinforcement_learning` 和本章的每一种方法都假定有人已经写好了奖励（reward）。对一座冰湖（frozen lake）或一辆带杆的小车（cart with a pole），这很容易：到达目标（goal），让杆保持竖直。对人们关心的大多数任务则不然。没有人能写出一个公式，给有帮助的回答、一次安全的变道或一份可读的证明打分。然而人们可以看着两次尝试，说出更偏好（prefer）哪一次，而奖励可以拟合到这样的比较（comparison）上。第一批被广泛使用的对话模型就是这样被教会变得有帮助的：把一个奖励模型（reward model）拟合到人类的比较上，再针对它训练一个策略（policy）:cite:`Christiano.Leike.Brown.ea.2017,ouyang2022training`。

拟合的奖励提出了一个写好的奖励从未提出的问题。模型只在它的比较数据提供信息的地方准确，在别处则是猜测，而优化器（optimizer）却到处搜索。如果优化器找到一块比较从未覆盖、而拟合奖励碰巧很高的区域，它就去那里，真实的质量随之下降。实践所选定的补救，是按对该参考（reference）的 KL 散度（KL divergence）加一项惩罚，向策略收取离开产生那些比较的策略的费用。:numref:`sec_ppo` 的信任域（trust region）限制每一次更新离开上一策略多远。这一惩罚则是目标的一部分，因此它改变的是答案，而不仅是到达答案的路径，并且答案有闭式（closed form）：参考分布按奖励的指数重新加权。

我们先建造一个已知真实奖励的网格世界（gridworld），从比较拟合出一个奖励，并看着一个优化器利用它的缺口。然后对一次决策求解带惩罚的问题，把解推广到许多步，并追踪真实质量如何随着策略离开它的参考而先升后降。

```{.python .input #regularized-regularized-policy-optimization}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #regularized-regularized-policy-optimization}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 从比较中学习一个奖励（Learning a Reward from Comparisons）

要看清哪里会出错，我们需要一个已知真实奖励的任务，这样才能对学习者藏起它，却仍然给结果打分。一个小网格世界提供了这样一个任务。

### 网格世界与它的参考策略（The Gridworld and Its Reference Policy）

这个世界是一个 $4 \times 4$ 的网格，移动是确定的，如 :numref:`fig_rl_reward_gridworld` 所示。一个回合（episode）从左上角的格子开始，进入右下角的目标时结束，目标付出 $+1$。每一次其他移动花费 $0.04$，而走进第二行并排的两个危险格子、即*危险巷*（hazard lane）中的任何一个，花费 $1.5$。真实奖励 $r^*(s, a)$ 是动作（action） $a$ 从状态（state） $s$ 进入的那个格子所付的款项。格子按行编号，因此起点是状态 $0$，危险格是状态 $5$ 和 $6$，目标是状态 $15$。动作 $0$ 到 $3$ 分别向左、向下、向右和向上移动，走进墙则把智能体（agent）留在原地。

![本节的网格世界。（a）回合从状态 0（S）开始，在目标、状态 15（G，$+1$）结束；走进危险格 5 或 6 花费 $1.5$，每一次其他移动花费 $0.04$。每个格子标出它在 1,000 条参考轨迹中被访问多少次。（b）每一个状态–动作对（state-action pair）的支持量（support）：每个格子分成四个三角形，分别对应向左、向下、向右和向上的移动，按包含该对的轨迹条数着色（对数尺度）；叉号标出从不出现的对，走进危险巷的八次移动描出了轮廓。](../img/mdl-rl-reward-gridworld.svg)
:label:`fig_rl_reward_gridworld`

比较将从一条固定策略、即*参考策略*（reference policy） $\pi_{\textrm{ref}}$ 的轨迹中收集。我们让它有能力但犹豫：最优动作价值（action value）在温度（temperature） $0.25$ 下的 softmax，$\pi_{\textrm{ref}}(a \mid s) \propto e^{Q^*(s, a)/0.25}$。在起点，朝向目标的两个移动有 $Q^* = 0.59$，走进墙的两个有 $0.52$，因此参考以概率 $0.28$ 采取每一个好的移动，以 $0.22$ 采取每一个浪费的移动。走进危险格大约比其他选择少值 $1.5$，softmax 把这变成大约 $e^{-6}$ 的概率，因此参考很少去那里。这段代码把数组 $P[s, a, s']$ 和 $r^*[s, a]$ 建成一个 `d2l.TabularMDP`（:numref:`sec_mdp`），通过运行 `d2l.value_iteration` 并再施加一次 `backup`（:numref:`sec_valueiter`）算出 $Q^*$，并形成参考：

```{.python .input #regularized-preferences-and-bradley-terry-1}
%%tab pytorch, jax
gamma = 0.95                                   # a 4 x 4 gridworld
P = np.zeros((16, 4, 16))
for s, a in np.ndindex(16, 4):
    x, y = s % 4, s // 4
    dx, dy = [(-1, 0), (0, 1), (1, 0), (0, -1)][a]   # left, down, right, up
    P[s, a, min(3, max(0, y + dy)) * 4 + min(3, max(0, x + dx))] = 1.0
P[15], P[15, :, 15] = 0.0, 1.0                 # the goal absorbs
bonus = np.full(16, -0.04)                     # every step costs a little
bonus[[5, 6]], bonus[15] = -1.5, 1.0           # a hazard lane; the goal pays
r_true = np.einsum('sat,t->sa', P, bonus)      # r*(s, a): the entered bonus
r_true[15] = 0.0
mdp = d2l.TabularMDP(P, r_true, gamma)
Q_true = mdp.backup(d2l.value_iteration(mdp, 200)[-1])
pi_ref = np.exp(Q_true / 0.25)                 # competent but hedging
pi_ref /= pi_ref.sum(1, keepdims=True)
```

### 偏好与 Bradley-Terry 模型（Preferences and the Bradley-Terry Model）

一次比较告诉我们评判者偏好两条轨迹中的哪一条，而不是偏好多少。Bradley-Terry 模型（Bradley-Terry model） :cite:`Bradley.Terry.1952` 把这样的回答变成一个统计模型。它给每个候选一个标量分数，这里是轨迹在奖励 $r$ 下的回报（return） $r(\tau)$，并把一次比较当作分数之差的一次有噪声的观测：

$$P(\tau \succ \tau') = \sigma\big( r(\tau) - r(\tau') \big), \qquad \sigma(u) = \frac{1}{1 + e^{-u}}.$$
:eqlabel:`eq_bradley_terry`

因此两条回报相等的轨迹以二分之一的概率被偏向任何一边，而一个单位回报的差别使较好的那条大约四次里赢三次。

在网格世界里，回报对奖励是线性的。设 $\mathbf{c}(\tau)$ 为一条轨迹的折扣访问计数（discounted visit count），每个状态–动作对一项：在轨迹于 $s$ 采取 $a$ 的每一步 $t$，项 $(s, a)$ 加上 $\gamma^t$。于是 $r(\tau) = \mathbf{c}(\tau)^\top r$，奖励被展平成 $64$ 项，而拟合 :eqref:`eq_bradley_terry` 就是以 $\mathbf{c}(\tau) - \mathbf{c}(\tau')$ 为特征、以奖励为权重的逻辑回归（logistic regression）。`sample_traj` 返回 $\pi_{\textrm{ref}}$ 的一条轨迹的 $\mathbf{c}(\tau)$，轨迹在目标处或 $40$ 步之后结束，`X` 把 $1000$ 条叠在一起。我们用 $r^*$ 下 :eqref:`eq_bradley_terry` 的概率抛硬币，给 $6000$ 个随机对打标签，并在对数似然上用梯度上升拟合 $\hat r$，带一个小的权重衰减（weight decay） $0.02$，使拟合在数据很少的对上仍然良定。`episodes` 数出每个对出现在多少个回合里，`core` 标出至少出现在 $50$ 个回合里的对，`into` 列出从上方和从两侧走进危险巷的四次移动：

```{.python .input #regularized-preferences-and-bradley-terry-2}
%%tab pytorch, jax
rng = np.random.default_rng(0)
sigmoid = lambda u: 1 / (1 + np.exp(-u))

def sample_traj(mdp, pi, rng, T=40):
    """Discounted visit counts c(tau) of one episode from state 0."""
    s, c = 0, np.zeros((16, 4))
    for t in range(T):
        a = rng.choice(4, p=pi[s])
        c[s, a] += mdp.gamma ** t              # the return is c(tau) . r
        s = mdp.P[s, a].argmax()
        if s == 15:
            break
    return c.ravel()

X = np.stack([sample_traj(mdp, pi_ref, rng) for _ in range(1000)])
R = X @ r_true.ravel()                         # true returns; the fit never sees them
i, j = rng.integers(0, 1000, (2, 6000))
y = (rng.random(6000) < sigmoid(R[i] - R[j])).astype(float)
D = X[i] - X[j]
lr, wd, num_steps = 0.5, 0.02, 4000            # ascent step, weight decay
w = np.zeros(64)
for _ in range(num_steps):                     # logistic regression on (D, y)
    w += lr * (D.T @ (y - sigmoid(D @ w)) / len(y) - wd * w)
r_hat = w.reshape(16, 4)
episodes = (X > 0).sum(0).reshape(16, 4)       # episodes containing each pair
core = episodes >= 50
into = ([1, 4, 2, 7], [1, 2, 1, 0])            # into cells 5, 6 from above, sides
print(f'never visited: {(episodes == 0).sum()} pairs; '
      f'in at least 50 episodes: {core.sum()} pairs')
print(f'rms fit error on those {core.sum()}: '
      f'{np.sqrt(((r_hat - r_true)[core] ** 2).mean()):.3f}')
print(f'moves into the hazards: in {episodes[into]} episodes, '
      f'fitted {np.round(r_hat[into], 2)}')
```

拟合在 `core` 的四十六对上有 $0.19$ 的均方根误差（root-mean-square error）。九对从不出现：目标处的四个动作，那里每个回合都已经结束，以及 :numref:`fig_rl_reward_gridworld` 里用叉号标出的五个。它们的拟合奖励停在初始值零。从上方和从两侧走进危险巷的移动，各自出现在这一千个回合中的两到四个里，从下方的两个从不出现。这太少，不足以把拟合奖励推离零很远，而零既是权重的起点，也是权重衰减把它们拉回的地方；真实的代价却各是 $1.5$。一个神经奖励模型（neural reward model）则会按其归纳偏置（inductive bias）外推，无论是好是坏（练习 :exref:`ex_regularized-neural-reward-models`）。

### 对塑造的不变性（Invariance to Shaping）

相对于 $0.04$ 的步代价，$0.19$ 的均方根误差看起来很大，但其中大部分对任何比较都不可见。:numref:`sec_mdp` 引入的基于势的奖励塑造（potential-based shaping），对从 $s$ 到 $s'$ 的每一次移动的奖励加上 $\gamma \Phi(s') - \Phi(s)$，其中 $\Phi$ 是状态上的一个函数，在目标处 $\Phi = 0$，而 :numref:`sec_valueiter` 证明了它不改变最优策略。沿一条轨迹这些项套叠（telescope）相消，因此从状态 $0$ 出发并到达目标的每一条轨迹，其回报都改变同一个量 $-\Phi(0)$。每一次比较都涉及从状态 $0$ 出发的两条轨迹，因此这个平移在 $r(\tau) - r(\tau')$ 里抵消，:eqref:`eq_bradley_terry` 探测不到它。（十分之一在四十步后被截断的轨迹保留一个末项 $\gamma^{40}\Phi(s_{40})$，小得不足以钉住 $\Phi$。）因此比较只把奖励确定到塑造为止，而在它们无法区分的那些奖励里，权重衰减偏好权重最小的那一个。

这段代码在最小二乘的意义上，找出其塑造项最能解释拟合在 `core` 上的误差的那个势。`F` 的第 $(s, a)$ 行乘以 $\Phi$，给出 $\gamma \sum_{s'} P(s' \mid s, a)\, \Phi(s') - \Phi(s)$，丢掉最后一列则令 $\Phi(15) = 0$：

```{.python .input #regularized-what-the-comparisons-cannot-see}
%%tab pytorch, jax
err = (r_hat - r_true)[core]
F = (gamma * P - np.eye(16)[:, None, :])[core][:, :15]  # shaping per unit of Phi
Phi = np.linalg.lstsq(F, err, rcond=None)[0]
print(f'rms error on core {np.sqrt((err ** 2).mean()):.3f}, after removing '
      f'the best shaping term {np.sqrt(((err - F @ Phi) ** 2).mean()):.3f}')
print(f'Phi(0) = {Phi[0]:.2f}; moves 13 -> 14 -> goal: fitted '
      f'{r_hat[13, 2]:+.2f}, {r_hat[14, 2]:+.2f}, true '
      f'{r_true[13, 2]:+.2f}, {r_true[14, 2]:+.2f}')
```

去掉塑造项之后，均方根误差剩下 $0.03$：在塑造的意义下，拟合在有数据的地方是好的。势从起点处大约 $0.8$ 升到目标旁边大约 $0.9$；在危险格上，`core` 的任何对都碰不到它们，势被留着未定。这样一个势从走进目标的移动里大约减去 $0.9$，从每一次其他移动里大约减去 $(1 - \gamma) \times 0.8 = 0.04$，这正是印出的奖励所显示的：最后一步付出 $0.09$ 而不是 $1$，一次普通移动花费 $0.08$ 而不是 $0.04$。两种奖励对从状态 $0$ 出发的每一对轨迹给出同样的次序，而拟合的那一种权重更小。在它之下，估计值靠近零的危险移动比一次普通移动更便宜。

语言模型（language model）面对同样的不变性。那里的一次比较涉及对同一个提示（prompt） $x$ 的两个回复（response） $y$ 和 $y'$，而奖励 $r(x, y) + f(x)$ 对提示的任何函数 $f$，都和 $r(x, y)$ 一样预测每一次比较，因此学到的奖励只相对于每个提示被辨认出来（练习 :exref:`ex_regularized-identifiability`）。策略梯度（policy-gradient）方法不受影响：从奖励里减去提示的一个函数是一条基线（baseline），它不改变期望梯度（:numref:`sec_baselines`）。GRPO 的组均值就是这样一条基线，只是它包含回复自己的奖励，对 $K$ 个回复的组，这把期望更新缩放 $(K-1)/K$，如那一节所表明的。

## 优化一个拟合的奖励（Optimizing a Fitted Reward）

我们现在做智能体拿着拟合奖励会做的事：找出最大化它的策略。动力学已知时，价值迭代（value iteration）能找到它。`plan` 把一个奖励的最优确定性（deterministic）策略作为独热（one-hot）行返回。`ret` 通过 :numref:`sec_valueiter` 的 `policy_value` 返回一个策略从状态 $0$ 出发的精确回报，它一步解出线性 Bellman 方程 $V^\pi = (I - \gamma P_\pi)^{-1} r_\pi$。我们在真实奖励上规划一次，在拟合奖励上规划一次，并在两种奖励下给两份规划打分：

```{.python .input #regularized-reward-hacking-and-goodhart}
%%tab pytorch, jax
def plan(r):
    """Optimal deterministic policy (one-hot rows) for reward r."""
    m = d2l.TabularMDP(P, r, gamma)
    return np.eye(4)[m.backup(d2l.value_iteration(m, 200)[-1]).argmax(1)]

def ret(pi, r):
    """Exact return of policy pi from state 0 under reward r."""
    return d2l.TabularMDP(P, r, gamma).policy_value(pi)[0]

for name, r in (('true reward  ', r_true), ('fitted reward', r_hat)):
    pi = plan(r)
    print(f'plan on {name}: fitted return {ret(pi, r_hat):+.2f}, '
          f'true return {ret(pi, r_true):+.2f}')
```

在拟合奖励下，对 $\hat r$ 的规划得 $-0.03$ 分，高于真实最优的 $-0.24$。真实最优的拟合分数比它的真实分数低 $0.83$，接近塑造偏移 $\Phi(0) = 0.78$，因此只有拟合分数之间的差才有意义。在真实奖励下，两份规划得 $-2.11$ 和 $+0.59$。对 $\hat r$ 的规划走出 $0 \to 1 \to 5 \to 6 \to 7 \to 11 \to 15$，径直穿过两个危险格，这条路线和沿边界的安全路线一样短，并且在 $\hat r$ 下更便宜。价值迭代优化了它被给予的奖励；失败在于参考数据之外的奖励。在用不同随机种子抽出的 $24$ 份偏好数据集上，对 $\hat r$ 的规划在 $19$ 份里穿过危险格，在另外 $4$ 份里从未到达目标；有一份数据集给出真实最优。

这一失败有一个名字。Goodhart 定律（Goodhart's law）说，一个度量一旦变成目标，就失去它的价值。在强化学习里，一个策略在指定的或拟合的奖励下得分很高，却挫败了本来的目标，就被称为对奖励*钻空子*（hack the reward），许多情形编目在 :cite:`Krakovna.Uesato.Mikulik.ea.2020`。:numref:`sec_valueiter` 的接近奖励（approach bonus）曾使最优策略永远绕圈，那是同一个机制配上一个手写的误差。这里的误差是统计的，并且坐落在数据稀薄的地方。

## KL 正则化目标（The KL-Regularized Objective）

拟合的奖励只在参考策略去过的地方值得信任。一个停留在参考附近的策略就停留在有数据的地方，因此我们向离开它收费。KL 散度在这里是自然的度量：它是策略自身之下的一个期望，因此可以从策略自己的样本估计，并且对一个采取参考从不采取的动作的策略，它是无穷的。对一次决策，奖励 $r(a)$ 定义在一个有限的动作集上，参考为 $\pi_{\textrm{ref}}$，系数 $\beta > 0$，*KL 正则化目标*（KL-regularized objective）是

$$\max_{\pi}\ \mathbb{E}_{a \sim \pi}\big[ r(a) \big] - \beta\, D_{\textrm{KL}}\big( \pi \Vert \pi_{\textrm{ref}} \big).$$
:eqlabel:`eq_kl_objective`

第一项是期望奖励，第二项对离开参考的每一个奈特（nat）的散度减去 $\beta$ 个单位的奖励。系数 $\beta$ 是惩罚的权重；参考保持固定。

### 一次决策的闭式最优（The Closed-Form Optimum for One Decision）

**命题。** 对 $\beta > 0$，目标 :eqref:`eq_kl_objective` 由唯一的策略最大化

$$\pi^\star(a) = \frac{1}{Z}\, \pi_{\textrm{ref}}(a)\, e^{r(a)/\beta}, \qquad Z = \sum_{a} \pi_{\textrm{ref}}(a)\, e^{r(a)/\beta},$$
:eqlabel:`eq_kl_optimum`

极大值是 $\beta \log Z$。

**证明。** 由构造，$r(a) = \beta \log\big( \pi^\star(a) Z / \pi_{\textrm{ref}}(a) \big)$。对任何策略 $\pi$，代入目标，

$$
\begin{aligned}
\mathbb{E}_\pi[r] - \beta D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}}) &= \sum_a \pi(a)\, \beta \log \frac{\pi^\star(a)\, Z}{\pi(a)} \\
&= \beta \log Z - \beta\, D_{\textrm{KL}}(\pi \Vert \pi^\star).
\end{aligned}
$$

:numref:`chap_mdl-information-theory` 所证明的 Gibbs 不等式（Gibbs' inequality）说，剩下的散度非负，并且恰好在 $\pi = \pi^\star$ 时为零。$\blacksquare$

因此最优把参考乘以一个指数倾斜（exponential tilt） $e^{r/\beta}$ 并重新归一化，而它所达到的值是一个对数配分函数（log-partition function）。:numref:`fig_rl_kl_tilting` 对五个动作画出这个乘积。那里的参考故意不随奖励单调，它在第二个动作处的下凹在一次温和的倾斜之后仍然留下：最优是重新加权参考，而不是按奖励给动作排序。

![带惩罚目标的最优，写成一个乘积。每一行把参考 $\pi_{\textrm{ref}} = (0.30,\ 0.10,\ 0.25,\ 0.20,\ 0.15)$ 乘以奖励 $r = (0,\ 0.5,\ 1,\ 2,\ 3)$ 的倾斜 $e^{r/\beta}$ 并重新归一化，得到 $\pi^\star$；上一行用 $\beta = 2$，下一行用 $\beta = 0.2$。参考在 $a_2$ 处的下凹在上一行留进了 $\pi^\star$，在下一行被淹没。页边注明两个极限：$\beta \to \infty$ 回到参考，$\beta \to 0$ 成为最好动作上的一个点质量（point mass）。](../img/mdl-rl-kl-tilting.svg)
:label:`fig_rl_kl_tilting`

两个边界情形补全这个陈述。第一，最优继承参考的支持集。若 $\pi_{\textrm{ref}}(a) = 0$，任何在 $a$ 上放上质量的策略都有无穷的散度，而 :eqref:`eq_kl_optimum` 给 $a$ 的概率为零，无论它的奖励是什么。第二，当 $\beta \to 0$ 时，最优集中到 $\pi_{\textrm{ref}}$ 的支持集里最好的动作上；若几个动作并列最好，极限是参考在这个并列集合上重新归一化。

我们用一个对闭式一无所知的迭代方法求解 :eqref:`eq_kl_objective`，从数值上核验这个命题。`solve_kl` 做指数化梯度上升（exponentiated gradient ascent）：它把当前策略乘以步长乘梯度的指数，$r - \beta(\log(\pi/\pi_{\textrm{ref}}) + 1)$，并重新归一化到单纯形（simplex）上。$+1$ 对每一个动作都相同，在归一化里抵消，因此代码把它丢掉：

```{.python .input #regularized-the-proposition-1}
%%tab pytorch, jax
p_ref = np.array([0.30, 0.10, 0.25, 0.20, 0.15])
r = np.array([0.0, 0.5, 1.0, 2.0, 3.0])

def solve_kl(r, p, beta, steps=3000, eta=0.3):
    pi = np.full_like(p, 1 / len(p))
    for _ in range(steps):                     # exponentiated gradient ascent
        pi = pi * np.exp(eta * (r - beta * np.log(pi / p)))
        pi /= pi.sum()
    return pi

for beta in (5.0, 2.0, 0.5, 0.2):
    pi = solve_kl(r, p_ref, beta)
    print(f'beta = {beta:3}: pi_beta = {np.round(pi, 3)}, '
          f'reward {pi @ r:.2f}, KL {(pi * np.log(pi / p_ref)).sum():.2f}')
```

当 $\beta$ 从 $5$ 降到 $0.2$ 时，期望奖励从 $1.38$ 升到 $2.99$，散度从 $0.02$ 奈特升到 $1.84$ 奈特。:numref:`fig_rl_kl_tilting` 的两行是 $\beta = 2$ 处、散度为 $0.15$ 奈特的最优，以及 $\beta = 0.2$ 处的最优。我们现在把每一个收敛的迭代与 :eqref:`eq_kl_optimum` 比较，并把达到的目标与 $\beta \log Z$ 比较。`pi_star` 计算闭式，在指数里面减去最大的奖励，使它不会溢出；这个平移在归一化里抵消：

```{.python .input #regularized-the-proposition-2}
%%tab pytorch, jax
def pi_star(r, p, beta):
    star = p * np.exp((r - r.max()) / beta)    # eq_kl_optimum, stabilized
    return star / star.sum()

gap = max(np.abs(solve_kl(r, p_ref, b) - pi_star(r, p_ref, b)).max()
          for b in (5.0, 2.0, 0.5, 0.2))
pi2 = solve_kl(r, p_ref, 2.0)
print(f'largest gap to the closed form over the ladder: {gap:.1e}')
print(f'objective at beta = 2: numerical '
      f'{pi2 @ r - 2.0 * (pi2 * np.log(pi2 / p_ref)).sum():.6f}, '
      f'beta log Z = {2.0 * np.log(p_ref @ np.exp(r / 2.0)):.6f}')
```

在每一个 $\beta$ 上，迭代与闭式一致到浮点分辨率，目标与 $\beta \log Z$ 一致到六位小数。

### 闭式的四个推论（Four Consequences of the Closed Form）

**没有惩罚时，最优是一个点质量。** 在 :eqref:`eq_kl_optimum` 里令 $\beta \to 0$，把全部质量送到奖励最高的动作上，或者在并列时，送到参考在并列集合上的分布。这是未正则化的问题，它的解是 argmax。这个陈述关心的是最优，而不是某一次具体训练的过程。:numref:`sec_ppo` 里 PPO 策略的熵在训练中下降，这与朝向 PPO 那个轻度熵正则化目标的近乎确定的最优移动相一致。权重更大的惩罚使一个随机策略成为最优。

**系数在参考与 argmax 之间插值。** 闭式在很大和很小的 $\beta$ 处：

```{.python .input #regularized-four-consequences-1}
%%tab pytorch, jax
for beta in (100.0, 0.01):
    print(f'beta = {beta:6}: pi_star = {np.round(pi_star(r, p_ref, beta), 3)}')
```

大的 $\beta$ 复现参考，小的 $\beta$ 是贪心（greedy）的，其间的每一个策略都是某个 $\beta$ 值的精确最优。

**均匀的参考把惩罚变成熵奖励（entropy bonus）。** 相对于一个均匀参考，$D_{\textrm{KL}}(\pi \Vert \textrm{uniform}) = \log |\mathcal{A}| - H(\pi)$，因此惩罚是对熵的一笔奖金 $\beta H(\pi)$ 加上一个常数，而 :eqref:`eq_kl_objective` 变成*最大熵*（maximum-entropy）目标。闭式特化为奖励的一个 softmax：

```{.python .input #regularized-four-consequences-2}
%%tab pytorch, jax
boltzmann = np.exp(r / 0.5) / np.exp(r / 0.5).sum()
print(np.allclose(pi_star(r, np.full(5, 0.2), 0.5), boltzmann))
```

这正是 :numref:`sec_policygradient` 的 softmax 策略的形式。:numref:`sec_exploration` 的 Boltzmann 探索规则以 $\beta$ 为它的温度，因此是一个带熵奖励的一步目标的精确最优。

**最优是一个后验。** 闭式 :eqref:`eq_kl_optimum` 具有 Bayes 法则的形式：$\pi_{\textrm{ref}}$ 是先验（prior），$e^{r/\beta}$ 是未归一化的似然（likelihood），$\pi^\star$ 是后验（posterior），$Z$ 是归一化常数。控制即推断（control-as-inference）的方法建立在这个恒等式上，把奖励读成一个称为最优性的事件的对数似然，把正则化的策略优化读成变分推断（variational inference） :cite:`Levine.2018,Korbak.Perez.Buckley.2022`。

### 一次决策的前沿（The One-Decision Frontier）

每一个 $\beta$ 给出一个最优，带有一个期望奖励和离开参考的一个散度。扫描 $\beta$ 就描出在每一个散度上所能达到的最好奖励，即*奖励–散度前沿*（reward-divergence frontier）：

```{.python .input #regularized-four-consequences-3}
%%tab pytorch, jax
front = np.stack([pi_star(r, p_ref, b) for b in np.logspace(1.5, -1.5, 61)])
kl_f = (front * np.log(front / p_ref)).sum(1)
print(f'KL 0 pays {p_ref @ r:.2f}; the frontier ends at KL '
      f'{np.log(1 / p_ref[r.argmax()]):.2f}, reward {r.max():.0f}')
d2l.plot(kl_f, front @ r, 'KL from the reference (nats)', 'expected reward')
```

前沿从参考的平均奖励 $1.15$ 开始，结束于最好动作上的点质量，其散度是 $\log(1/0.15) = 1.90$ 奈特。它递增且凹（concave），在 $\beta$ 的最优处斜率为 $\beta$（练习 :exref:`ex_regularized-frontier-is-concave`），因此再多一个奈特带来的奖励更少。:numref:`fig_rl_kl_tilting` 的两行是这条曲线上的两个点。$N$ 中取最优（best-of-$N$）采样从参考抽取 $N$ 个回答并保留奖励最高的一个，不经任何训练就沿同一条轴移动：它离开参考的散度至多是 $\log N - (N-1)/N$，对 $N = 16$ 大约 $1.8$ 奈特 :cite:`Gao.Schulman.Hilton.2023`。在网格世界上我们将描出同一种曲线，但用真实奖励而不是正在被优化的奖励来给它打分。

### 信任域与惩罚（Trust Region versus Penalty）

信任域和固定参考的惩罚都使用 KL 散度，角色不同。

> **KL 散度的两种用法。** **信任域**（:numref:`sec_ppo`）度量离开*上一次迭代*的散度。它限制每一次更新并保护一个局部近似，它的参考在每一次更新之后移动。**固定参考的惩罚**（本节）是目标的一部分，并把最优移到 :eqref:`eq_kl_optimum`。语言模型的 PPO 式微调（fine-tuning）两者都用：相对于抽样策略的一个裁剪替代（clipped surrogate），使更新稳定，以及相对于冻结的初始模型的一个奖励惩罚，以控制最终策略 :cite:`ouyang2022training`。

闭式表明单独一个信任域通向哪里。设每一次更新都精确解出它的信任域问题，对离开上一次迭代的散度加权重 $\tilde{\beta}$，$\pi_{k+1} = \operatorname{argmax}_\pi \mathbb{E}_\pi[r] - \tilde{\beta} D_{\textrm{KL}}(\pi \Vert \pi_k)$，从 $\pi_0 = \pi_{\textrm{ref}}$ 出发。由命题，每一步把策略乘以 $e^{r/\tilde{\beta}}$，因此 $k$ 步之后

$$\pi_k(a) = \frac{\pi_{\textrm{ref}}(a)\, e^{k\, r(a)/\tilde{\beta}}}{\sum_{a'} \pi_{\textrm{ref}}(a')\, e^{k\, r(a')/\tilde{\beta}}},$$

即系数为 $\tilde{\beta}/k$ 的闭式。随着 $k$ 增长，系数趋于零，迭代趋近最好动作上的点质量。信任域塑造路径，却不塑造终点；只有一个固定的参考才改变迭代收敛到哪里（练习 :exref:`ex_regularized-moving-reference`）。

### 散度的方向（The Direction of the Divergence）
:label:`subsec_kl_direction`

惩罚 $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ 是 :numref:`sec_mdl-fwd-vs-rev-kl` 分类法里的*反向*散度（reverse divergence），一个在 $\pi$ 下的期望，可以从策略自己的样本估计。闭式表明它如何对待一个奖励比最好的少 $\Delta(a) > 0$ 的动作 $a$：相对于最好的动作，它在 $\pi^\star$ 下的概率是它的参考概率乘以 $e^{-\Delta(a)/\beta}$。正向（forward）惩罚 $D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi)$ 对丢掉参考所采取的任何动作的策略是无穷的，它的最优把每一个动作保持在其参考概率的大约 $\beta / \Delta(a)$ 阶的下限（floor）上（练习 :exref:`ex_regularized-forward-kl-penalty`）。两个方向都对每一个 $\beta > 0$ 把参考所采取的每一个动作保持在正概率上。它们的差别在于，随着 $\beta$ 缩小，差的动作消退有多快：在反向惩罚下按 $1/\beta$ 指数地消退，在正向惩罚下只按 $\beta$ 线性地消退。

## 软备份（The Soft Backup）

网格世界不是一次决策。在一个 MDP 里，惩罚在每一步都被收取，从状态 $0$ 出发的目标变成

$$\mathbb{E}_\pi\Big[\sum_{t \geq 0} \gamma^t \big( r(s_t, a_t) - \beta\, D_{\textrm{KL}}\big( \pi(\cdot \mid s_t) \Vert \pi_{\textrm{ref}}(\cdot \mid s_t) \big) \big)\Big].$$

在每一个状态，策略面对一个刚刚解过的那种一次决策问题。问题是这次决策应当按哪一种奖励来倾斜。

### 结束前的一步（One Step before the End）

在一个回合的最后一次决策，一个动作的所值就是它的奖励，命题逐字适用：那里的最优是按 $e^{r/\beta}$ 倾斜的参考，而这个状态值 $\beta \log Z$。早一步，一个动作的所值是它的奖励加上它所通向的状态的所值。那个所值是*那里*的最优策略在惩罚之下所达到的，$\beta \log Z$，它小于那里可得的最好奖励。最后一步的最优策略只以某个概率采取那个最好的动作，并且同样被收取惩罚。

一个两步的例子把差别变得具体。设 :numref:`fig_rl_kl_tilting` 的五动作决策在 $\beta = 2$ 时是一个回合的最后一步；它的价值是 $\beta \log Z = 1.44$，尽管它的最好奖励是 $3$。早一步，智能体在进入那次决策（当下什么也不付）和以确定的奖励 $2$ 停下之间选择；参考以二分之一的概率挑选每一个，并且没有折扣。这段代码把第一次决策按软价值（soft value） $1.44$ 倾斜一次，按最好奖励 $3$ 倾斜一次，并评估两个两步策略的带惩罚目标：

```{.python .input #regularized-one-step-before-the-end}
%%tab pytorch, jax
beta, stop = 2.0, 2.0                          # stopping pays 2 for sure
V_next = beta * np.log(p_ref @ np.exp(r / beta))   # value of the last step
for name, q in (('soft value', V_next), ('best reward', r.max())):
    pi0 = pi_star(np.array([q, stop]), np.array([0.5, 0.5]), beta)
    J = pi0 @ [V_next, stop] - beta * (pi0 * np.log(pi0 / 0.5)).sum()
    print(f'tilt by the {name} {q:.2f}: pi(enter) = {pi0[0]:.2f}, '
          f'objective {J:.3f}')
Z0 = 0.5 * np.exp(V_next / beta) + 0.5 * np.exp(stop / beta)
print(f'beta log Z of the first decision: {beta * np.log(Z0):.3f}')
```

按软价值倾斜达到最优，即第一次决策的 $\beta \log Z$。按最好奖励倾斜把第二次决策估成 $3$，尽管那里的带惩罚策略只赚到 $1.44$，因此它进入得太频繁，并损失大约 $0.15$。倾斜必须使用那一个把此后每一次奖励*和*此后每一次惩罚都计算在内的价值。

### 软价值迭代（Soft Value Iteration）
:label:`subsec_soft_backup`

在每一个状态写出这个价值，就得到一般形式。设 $Q_\beta(s, a)$ 为动作 $a$ 在状态 $s$ 处、在带惩罚目标下的所值，$V_\beta(s)$ 为状态 $s$ 的所值。在每一个状态应用命题，以 $Q_\beta(s, \cdot)$ 充当奖励，

$$
\begin{aligned}
V_\beta(s) &= \beta \log \sum_a \pi_{\textrm{ref}}(a \mid s)\, e^{Q_\beta(s, a)/\beta}, \\
Q_\beta(s, a) &= r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, V_\beta(s'),
\end{aligned}
$$
:eqlabel:`eq_soft_backup`

最优策略是 $\pi_\beta(a \mid s) \propto \pi_{\textrm{ref}}(a \mid s)\, e^{Q_\beta(s, a)/\beta}$。这些是 :numref:`sec_valueiter` 的 Bellman 最优方程，只是动作上的最大值被一个按参考加权的对数求和指数（log-sum-exp）代替，即一个*软最大值*（soft maximum），当 $\beta \to 0$ 时它趋于参考支持集上的硬最大值。当动作价值是有噪声的估计时，硬最大值向上有偏，如 :numref:`sec_qlearning` 所表明的；对数求和指数既然是凸的，也向上有偏，只是不那么尖锐。在均匀参考下，这就是最大熵强化学习的软价值迭代。

价值迭代从 $V = 0$ 出发，扫描（sweep） $V \leftarrow \max_a \textrm{backup}(V)$，解出了硬的方程。用软最大值做同样的扫描就解出 :eqref:`eq_soft_backup`。证明硬扫描是压缩的那一段（:numref:`subsec_vi_contraction`）只用了最大值的两个性质：它单调，并且给每一项加上一个常数就把那个常数加到最大值上。软最大值两者都有，因此软扫描对每一个 $\beta > 0$ 和每一个参考也是一个 $\gamma$ 压缩（contraction）（练习 :exref:`ex_regularized-soft-backup-transplanted`）。`soft_max` 计算一个动作价值数组每一行的软最大值，先减去该行的最大值以取得数值稳定性，并随它返回倾斜后的策略。`soft_v` 扫描 `backup` 再接 `soft_max`：

```{.python .input #regularized-soft-value-iteration}
%%tab pytorch, jax
def soft_max(Q, p, beta):
    """Row-wise beta log sum_a p(a) exp(Q(a) / beta), and the tilted policy."""
    m = Q.max(1, keepdims=True)                # subtracted for stability
    tilt = p * np.exp((Q - m) / beta)
    V = m[:, 0] + beta * np.log(tilt.sum(1))
    return V, tilt / tilt.sum(1, keepdims=True)

def soft_v(mdp, p, beta, num_iters=400):
    """Soft value iteration V <- soft_max(backup(V)); returns V and pi_beta."""
    V = np.zeros(mdp.num_states)
    for _ in range(num_iters):
        V, pi = soft_max(mdp.backup(V), p, beta)
    return V, pi
```

### 真实回报对照 KL 预算（True Return against the KL Budget）
:label:`subsec_kl_budget`

我们现在在网格世界上描出前沿，只改一处：优化器看见拟合奖励 $\hat r$，而我们用真实奖励打分。对从 $10$ 降到 $10^{-2.5}$ 的 $36$ 个 $\beta$ 值，`soft_v` 算出 $\hat r$ 的精确带惩罚最优 $\pi_\beta$，我们记录它的真实回报、拟合回报和离开参考的散度。对散度，我们使用 MDP 目标的惩罚，即从状态 $0$ 出发的 $\mathbb{E}_{\pi_\beta}\big[\sum_t \gamma^t D_{\textrm{KL}}\big(\pi_\beta(\cdot \mid s_t) \Vert \pi_{\textrm{ref}}(\cdot \mid s_t)\big)\big]$。当每一个回合在每一步之后还以概率 $1 - \gamma$ 结束时，它就是 $\pi_\beta$ 与 $\pi_{\textrm{ref}}$ 所生成的轨迹分布之间的 KL 散度（练习 :exref:`ex_regularized-trajectory-divergence`）。代码用 `visits` 给逐状态的散度 `kl` 加权，`visits` 是从状态 $0$ 出发对每个状态的期望折扣访问次数，用 $\pi_\beta$ 的转移矩阵做一次线性求解即可得到。它还记录扫描上 :eqref:`eq_soft_backup` 的最大残差：

```{.python .input #regularized-the-measurement-true-return-against-the-kl-budget}
%%tab pytorch, jax
m_hat = d2l.TabularMDP(P, r_hat, gamma)
kls, true_ret, fit_ret, resid = [], [], [], 0.0
for beta in np.logspace(1, -2.5, 36):
    V, pi = soft_v(m_hat, pi_ref, beta)
    V_new, _ = soft_max(m_hat.backup(V), pi_ref, beta)
    resid = max(resid, np.abs(V_new - V).max())
    kl = (pi * np.log(np.where(pi > 0, pi / pi_ref, 1.0))).sum(1)
    P_pi = np.einsum('sa,sat->st', pi, P)
    visits = np.linalg.solve(np.eye(16) - gamma * P_pi.T, np.eye(16)[0])
    kls.append(visits @ kl)                    # discounted KL from state 0
    true_ret.append(ret(pi, r_true))
    fit_ret.append(ret(pi, r_hat))
k = int(np.argmax(true_ret))
print(f'largest soft Bellman residual: {resid:.0e}')
print(f'reference: true return {ret(pi_ref, r_true):+.2f}; beta = 10: '
      f'KL {kls[0]:.3f}, true return {true_ret[0]:+.2f}')
print(f'peak: true return {true_ret[k]:+.2f} at KL {kls[k]:.1f}; '
      f'smallest beta: {true_ret[-1]:+.2f} at KL {kls[-1]:.1f}')
d2l.plot(kls, [true_ret, fit_ret], 'KL from the reference (nats)', 'return',
         legend=['true return', 'fitted return'])
```

图中的每一个点都是带惩罚目标的一个精确最优；最大的 Bellman 残差（Bellman residual）低于 $10^{-10}$。拟合回报全程上升，而对精确最优它必须如此。若 $\beta_1 < \beta_2$，最优的拟合回报为 $J_1, J_2$、散度为 $D_1, D_2$，最优性给出 $J_1 - \beta_1 D_1 \geq J_2 - \beta_1 D_2$ 以及 $J_2 - \beta_2 D_2 \geq J_1 - \beta_2 D_1$。两式相加得到 $(\beta_2 - \beta_1)(D_1 - D_2) \geq 0$，因此 $D_1 \geq D_2$，而第一个不等式随之给出 $J_1 \geq J_2$。

真实回报的行为不同。它从参考的 $-0.12$ 升到 $3.7$ 奈特处的 $+0.53$，接近真实最优 $+0.59$，然后随着策略集中到危险巷上而降到 $-1.83$。对拟合奖励的一次适度推动改善真实回报，更强的一次则利用数据从未测过的那些移动。在 $24$ 份偏好数据集上，峰值落在大约 $+0.5$ 与最优 $+0.59$ 之间、在几个奈特处，并且真实回报在其中 $21$ 份里于峰值之后下降。在另外三份里，它在所扫描的范围内不下降：一份里拟合最优就是真实最优，两份里安全路线与危险路线的拟合价值几乎打平，因此带惩罚的最优把安全路线一直保持到 $\beta = 10^{-2.5}$。峰值离参考多远、下降有多深，取决于比较对危险覆盖得有多好，以及它的代价是什么。:citet:`Gao.Schulman.Hilton.2023` 对针对一个学到的奖励模型优化、并由一个留出（held-out）的模型打分的语言模型，测到了同样的先升后降。

真实回报的峰值对优化器不可见，它只看见拟合曲线，而那条曲线单调上升。因此实践中 $\beta$ 是靠着训练所用的奖励模型之外的东西来评估策略而选定的：留出的比较、人类评判，或一个检查器（checker）。在均匀参考下，同一个惩罚是一笔熵奖励，:numref:`sec_sac` 为连续动作建造一个最大化它的异策略（off-policy）演员–评论家（actor-critic）。它的评论家在带熵奖励的奖励之下评估它自己的策略，而不是迭代对数求和指数备份；由命题证明里的恒等式，当策略就是那个倾斜后的策略时，两者一致。:numref:`sec_rl_sequences` 把闭式 :eqref:`eq_kl_optimum` 用到 :numref:`chap_reinforcement_learning` 的验证器（verifier）任务上，在那里它预测一个含糊答复（hedged answer）从哪一个 $\beta$ 起不再划算。到目前为止的每一种方法都从当前策略的新样本或从一个已知模型学习；:numref:`sec_dqn` 问一个网络能否像 :numref:`sec_qlearning` 的 Q 表那样，从任何策略所存储的转移学习动作价值。

## 小结

拟合到比较上的奖励只在有比较的地方准确。从同一个起点出发的轨迹之间的比较看不见奖励的势塑造，而数据从未覆盖的对则保持拟合开始时的那个值。优化器利用那些缺口：在网格世界里，对拟合奖励的规划穿过参考很少进入的危险格。惩罚离开参考的 KL 散度改变了目标，它的精确最优是按 $e^{r/\beta}$ 倾斜的参考，价值为 $\beta \log Z$；均匀参考把惩罚变成熵奖励。在一个 MDP 里，倾斜使用软动作价值，它满足一个用对数求和指数代替最大值的 Bellman 方程。扫描惩罚的权重时，拟合回报单调上升，而真实回报在一个适度的散度处达到峰值然后下降，因此权重必须由优化器看不见的一次评估来选定。

## 练习

1. **可辨识性与尺度。** Bradley-Terry 模型
   :eqref:`eq_bradley_terry` 被拟合到对同一个提示 $x$ 的两个回复 $y$ 和
   $y'$ 的比较上。
    1. 证明：对提示的任何函数 $f$，把 $r(x, y)$ 换成 $r(x, y) + f(x)$，
       不改变每一份这样的数据集的似然。
       反过来，每当数据集比较对 $x$ 的两个回复，就用一条边把它们连起来。证明：对每一个被比较的对赋予相同偏好概率的两个奖励，在这张图的每一个连通分支（connected component）上相差一个常数。当一个提示的图有若干个分支时，什么被辨认出来？
    1. 设标注者按
       $P(y \succ y') = \sigma\big(\omega\, (r^*(x, y) - r^*(x, y'))\big)$ 打标签，某个一致性（consistency） $\omega > 0$，并且 :eqref:`eq_bradley_terry` 在无限数据上由最大似然拟合。拟合恢复的是哪一个奖励？
    1. 证明：拟合奖励在系数 $\beta$ 处的最优 :eqref:`eq_kl_optimum`，就是 $r^*$ 在系数
       $\beta / \omega$ 处的最优。设 $\beta$ 是对照拟合到一池标注者标签上的奖励模型调出来的。同一个 $\beta$ 对拟合到一致性更差、也就是 $\omega$ 更小的一池标签上的奖励模型，是多强的惩罚？
   :exlabel:`ex_regularized-identifiability`
1. [code] **轨迹散度。** 设 $p_\pi(\tau)$ 表示从状态 $0$ 出发的策略 $\pi$ 产生固定视界（horizon） $T$ 的轨迹
   $\tau = (s_0, a_0, s_1, a_1, \ldots, s_T)$ 的概率。
    1. 证明
       $$D_{\textrm{KL}}\big(p_\pi \Vert p_{\pi_{\textrm{ref}}}\big) = \mathbb{E}_\pi\Big[\sum_{t=0}^{T-1} D_{\textrm{KL}}\big(\pi(\cdot \mid s_t) \Vert \pi_{\textrm{ref}}(\cdot \mid s_t)\big)\Big].$$
       $p_\pi(\tau)$ 的哪些因子抵消了，因此为什么散度可以从 $\pi$ 的轨迹估计，而不需要转移的模型？
    1. 改为让轨迹在每一步之后以概率
       $1 - \gamma$ 结束，与动作无关。证明两个轨迹分布之间的散度变成逐状态散度的折扣和，也就是 :numref:`subsec_kl_budget` 的扫描作为 `visits @ kl` 追加到 `kls` 的那个量。
    1. 取那次扫描里真实回报峰值处的策略 $\pi_\beta$。对来自
       `sample_traj(mdp, pi, rng, T=400)` 的 2000 条轨迹，平均 $\mathbf{c}(\tau)^\top \log(\pi_\beta / \pi_{\textrm{ref}})$，
       对数按项取，并像
       $\mathbf{c}(\tau)$ 那样展平，再把这个平均与峰值处印出的
       $3.7$ 奈特的散度比较。有些逐轨迹的值是负的。为什么这不与 Gibbs 不等式矛盾？
   :exlabel:`ex_regularized-trajectory-divergence`
1. [code] **湖上的软备份。** :numref:`subsec_vi_contraction` 里的证明用了最大值的一个性质，
   $|\max_a f(a) - \max_a g(a)| \leq \max_a |f(a) - g(a)|$。
    1. 设
       $m_\beta(f) = \beta \log \sum_a \pi_{\textrm{ref}}(a)\, e^{f(a) / \beta}$。
       证明 $m_\beta$ 单调，并且对每一个常数 $c$ 有
       $m_\beta(f + c) = m_\beta(f) + c$，并推出
       $m_\beta$ 与最大值有同一个性质。结论是备份 :eqref:`eq_soft_backup` 对每一个
       $\beta > 0$ 和每一个参考都是一个 $\gamma$ 压缩。
    1. 把 `soft_v` 用到 :numref:`sec_valueiter` 的滑湖（slippery lake）上，建成一个 `d2l.TabularMDP`，参考取均匀。在从 $10^{-4}$ 到
       $10^2$ 的对数网格上，把
       $V_\beta(s_0)$ 对 $\beta$ 作图。曲线在两端趋近 :numref:`sec_valueiter` 里算出的哪两个值？用正则化目标解释曲线为什么单调。
    1. 大约在哪一个 $\beta$ 上，$V_\beta(s_0)$ 落在两个极限的中点？把这个系数与湖的最优动作价值 $Q^*(s_0, a)$ 之间的差比较。
   :exlabel:`ex_regularized-soft-backup-transplanted`
1. [extended] **神经奖励模型。** ● `r_hat` 的线性拟合把没有数据的对留在零附近，而一个神经奖励模型按其归纳偏置外推。把 $64$ 个权重 `w` 换成一个多层感知机（multilayer perceptron）的输出，两个各有 $64$ 个 ReLU 单元的隐藏层，每个状态–动作对一个输出，并把目标那一行设为零。用 Bradley-Terry 负对数似然，在同样的 `D` 和 `y` 上训练它，Adam，学习率 $0.01$，$2000$ 个全批量（full-batch）步。
    1. 训练一个模型，其输入是状态和动作的独热编码，再训练一个，其输入是状态的两个网格坐标，缩放到 $[0, 1]$，加上动作的独热编码，各四个随机种子。对每一个模型，报告 `core` 上的均方根误差、走进危险格的移动 `into` 的拟合奖励，以及 `plan` 的真实回报。
    1. 在每一个拟合奖励上重复 :numref:`subsec_kl_budget` 的扫描。哪一种表示需要惩罚？它的输入的哪一个性质解释了差别？
   :exlabel:`ex_regularized-neural-reward-models`
1. **前沿的斜率。** ● 记 $u = 1 / \beta$，设
   $R(u)$ 和 $D(u)$ 表示最优 :eqref:`eq_kl_optimum` 的期望奖励和散度
   $D_{\textrm{KL}}(\pi^\star \Vert \pi_{\textrm{ref}})$。
    1. 证明 $R(u) = \frac{d}{du} \log Z$，并且
       $R'(u) = \textrm{Var}_{\pi^\star}(r)$。然后用命题的价值
       $\beta \log Z$ 证明
       $D'(u) = u\, \textrm{Var}_{\pi^\star}(r)$。
    1. 结论是 `front` 和 `kl_f` 所描出的前沿在点 $\pi^\star$ 处斜率为
       $\beta$，并且只要 $r$ 在 $\pi_{\textrm{ref}}$ 的支持集上不是常数，它就递增且凹。
    1. 证明 $\pi^\star$ 也求解约束问题
       $\max_\pi \mathbb{E}_\pi[r]$，约束为
       $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}}) \leq D(u)$。$\beta$ 变成这个约束问题的哪一个量？
    1. $N$ 中取最优采样从
       $\pi_{\textrm{ref}}$ 抽取 $N$ 个独立样本，并保留奖励最高的一个。当奖励在参考下有连续分布时，证明
       $N$ 中取最优分布离开参考的散度是 $\log N - (N-1)/N$。对五动作赌博机 `p_ref`、`r`，其奖励互异且递增，$N$ 中取最优以概率 $F(a)^N - F(a-1)^N$ 挑选动作 $a$，其中 $F(a)$ 是直到 $a$ 的动作的参考概率。对 $N = 1, \ldots, 16$，把它的期望奖励对它的散度作图，并与 `front` 和
       `kl_f` 放在一起。它离前沿有多近，它的散度是否停留在 $\log N - (N-1)/N$ 之下？
   :exlabel:`ex_regularized-frontier-is-concave`
1. **一个移动的参考。** ● :numref:`sec_ppo` 的信任域度量离开上一次迭代的散度。本节表明理想化的更新
   $\pi_{k+1} = \operatorname{argmax}_\pi\ \mathbb{E}_\pi[r] - \tilde{\beta}\, D_{\textrm{KL}}(\pi \Vert \pi_k)$，
   从 $\pi_0 = \pi_{\textrm{ref}}$ 开始，收敛到 argmax。
    1. 现在像 PPO 式微调那样加上 :eqref:`eq_kl_objective` 的固定参考惩罚，使 $\pi_{k+1}$ 最大化
       $$\mathbb{E}_\pi[r] - \beta\, D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}}) - \tilde{\beta}\, D_{\textrm{KL}}(\pi \Vert \pi_k).$$
       证明，直到一个常数，
       $$\log \pi_{k+1} = \frac{\beta \log \pi_{\textrm{ref}} + \tilde{\beta} \log \pi_k + r}{\beta + \tilde{\beta}},$$
       并求出 $\pi_k$ 的极限。哪一个系数决定极限？
       极限被逼近得有多快？
    1. 证明（a）的递推就是 `solve_kl` 在一个合适步长下的更新，并把那个步长用 $\beta$ 和
       $\tilde{\beta}$ 表示出来。`solve_kl` 的哪些收敛步长没有信任域的解释？
   :exlabel:`ex_regularized-moving-reference`
1. [code] **正向 KL 惩罚。** ● :numref:`subsec_kl_direction` 把 :eqref:`eq_kl_objective` 的反向散度与正向散度对照。
   把惩罚换成正向散度，
   $$\max_\pi\ \mathbb{E}_{a \sim \pi}\big[r(a)\big] - \beta\, D_{\textrm{KL}}\big(\pi_{\textrm{ref}} \Vert \pi\big).$$
    1. 为约束
       $\sum_a \pi(a) = 1$ 引入一个乘子（multiplier） $m$，并证明最优是
       $\pi(a) = \beta\, \pi_{\textrm{ref}}(a) / (m - r(a))$，其中
       $m > \max_a r(a)$ 是使这些概率求和为一的唯一值。
    1. 设 $\Delta(a) = \max_{a'} r(a') - r(a) > 0$ 为次优动作 $a$ 的奖励缺口。当 $\beta \to 0$ 时，
       $\pi(a) / \pi_{\textrm{ref}}(a)$ 在正向惩罚下消退有多快，在反向惩罚下又有多快？
    1. 对五动作赌博机 `p_ref`、`r`，用对 $m$ 的二分法（bisection）计算正向最优。对每一种惩罚，找出最优的期望奖励为 $2.9$ 的那个 $\beta$，并逐个动作比较两个最优。哪些动作在正向惩罚下得到更多概率，这如何与
       :numref:`subsec_kl_direction` 相符？
   :exlabel:`ex_regularized-forward-kl-penalty`

[讨论](https://d2l.discourse.group/t/36803)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §15.3]{.kicker}

KL 正则化的策略优化与奖励黑客<br>**Bradley–Terry 偏好 · 势塑造的不变性 · Goodhart 定律 · 指数倾斜的最优 · 软价值迭代**
:::
:::

::: {.slide title="当奖励必须从比较中学习时（When the Reward Must Be Learned from Comparisons）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **基于人类反馈的强化学习流水线（RLHF pipeline）：** 把参考策略 $\pi_{\textrm{ref}}$ 展开，把奖励模型 $\hat{r}$ 拟合到成对的人类比较 $\tau \succ \tau'$ 上，并针对 $\hat{r}$ 优化一个策略。
- **奖励黑客（reward hacking；Goodhart 定律）：** 因为 $\hat{r}$ 只在 $\pi_{\textrm{ref}}$ 的支持集上准确，一个未正则化的策略会利用支持之外（out-of-support）的盲点，除非被 $-\beta D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ 锚定。
:::

::: {.col .fig .big}
@fig:ch15-drl-rlhf-pipeline
:::
:::
:::

::: {.slide title="带隐藏真实奖励的 4×4 网格世界基准（A 4x4 Gridworld Benchmark with a Hidden True Reward）"}
[实验基准]{.kicker}

::: {.cols .vc}
::: {.col}
- 为了对照真实情况审计奖励的学习与利用，我们构造一个确定的 $4 \times 4$ 网格世界（$\gamma = 0.95$），从起始状态 $0$（S）到吸收的目标 $15$（G，$+1.0$）：
  - 普通移动花费 $-0.04$；进入两个**危险格**（$5$ 和 $6$）花费 **$-1.50$**。
- 参考策略 $\pi_{\textrm{ref}}(a \mid s) \propto \exp(Q^*(s, a)/0.25)$ 有能力但犹豫：它避开危险巷（$p \approx e^{-6}$），在 $1{,}000$ 次展开里只在 $2$–$4$ 次访问危险入口。
:::

::: {.col .fig}
![](../img/mdl-rl-reward-gridworld.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="经由 Bradley–Terry 回归拟合一个奖励模型（Fitting a Reward Model via Bradley–Terry Regression）"}
[偏好学习]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(\tau \succ \tau') = \sigma\big(r(\tau) - r(\tau')\big) = \frac{1}{1 + e^{-(r(\tau) - r(\tau'))}}$$

- **折扣计数上的线性：** 由于 $c_{s,a}(\tau) = \sum_{t:(s_t,a_t)=(s,a)} \gamma^t$，轨迹回报是 $r(\tau) = \mathbf{c}(\tau)^\top \mathbf{r}$。
- **逻辑回归：** 在 $6{,}000$ 次比较上拟合 $\hat{\mathbf{r}}$，就是对计数之差 $\mathbf{c}(\tau) - \mathbf{c}(\tau')$ 做 $L_2$ 正则化的逻辑回归（$\lambda_{\textrm{wd}} = 0.02$）。
:::

::: {.col .fig}
@fig:ch15-drl-bradley-terry
:::
:::
:::

::: {.slide title="拟合奖励在哪里准确，又在哪里失败（Where the Fitted Reward Is Accurate—and Where It Fails）"}
[支持覆盖]{.kicker}

检视全部 64 个状态–动作对上的拟合奖励 $\hat{r}$，在采样充分的区域与稀薄的区域之间露出一道鲜明的分界：

@!regularized-preferences-and-bradley-terry-2

::: {.d2l-note .warn}
**稀薄数据的盲点（blind spot）：** 因为走进危险格（$5$ 和 $6$）的移动在 $1{,}000$ 个回合里只出现 $2$–$4$ 次，权重衰减把它们的拟合奖励保持在 **$0.00$** 附近，而不是真实代价 **$-1.50$**。
:::
:::

::: {.slide title="为什么比较看不见基于势的塑造（Why Comparisons Cannot See Potential-Based Shaping）"}
[可辨识性与塑造]{.kicker}

当普通的步代价只有 $0.04$ 时，为什么 46 个访问充分的 `core` 对上的均方根误差是 $0.193$？

- **势塑造的不变性：** 加上 $\gamma \Phi(s') - \Phi(s)$（$\Phi(\textrm{goal}) = 0$），沿每一条从 $s_0$ 到达目标的轨迹套叠相消，把每一个回报 $r(\tau)$ 平移同一个常数 $-\Phi(s_0)$。
- 在任何比较 $r(\tau) - r(\tau')$ 里，常数平移 $-\Phi(s_0)$ 完全抵消，因此成对偏好只把 $r$ 辨认到一个势 $\Phi$ 为止：

@!regularized-what-the-comparisons-cannot-see

- 权重衰减挑选最小范数（minimum-norm）的代表（$\Phi(0) \approx 0.78$），把普通移动定价在 $\approx -0.08$——使未测到的危险移动（$\hat{r} \approx 0$）看起来比正常的步*更便宜*。
:::

::: {.slide title="正在发生的奖励黑客：穿过危险格（Reward Hacking in Action: Walking Through the Hazards）"}
[Goodhart 定律]{.kicker}

当我们在拟合奖励 $\hat{r}$ 上运行精确的价值迭代（`plan`），并在 $\hat{r}$ 和隐藏的真实奖励 $r^*$ 下评估得到的确定性策略时：

@!regularized-reward-hacking-and-goodhart

- **利用盲点：** 在 $\hat{r}$ 下，最短路径 $0 \to 1 \to 5 \to 6 \to 7 \to 11 \to 15$ 径直穿过两个危险格，得 $-0.03$ 分（胜过真实最优路径的 $-0.24$），但在 $r^*$ 下赚到灾难性的 **$-2.11$**。
- 在 24 份独立的偏好数据集上，对 $\hat{r}$ 规划在 19 份里穿过危险，并在 4 份里永远绕圈。
:::

::: {.slide title="单次决策的 KL 正则化目标（The Single-Decision KL-Regularized Objective）"}
[KL 正则化]{.kicker}

::: {.cols .vc}
::: {.col}
$$\max_{\pi}\ \mathbb{E}_{a \sim \pi}\big[r(a)\big] - \beta\, D_{\textrm{KL}}\big(\pi \Vert \pi_{\textrm{ref}}\big)$$

- **指数倾斜的最优：** 对任何 $\beta > 0$，$\pi^\star(a) = \frac{1}{Z}\,\pi_{\textrm{ref}}(a)\,e^{r(a)/\beta}$，配分函数 $Z = \sum_{a'} \pi_{\textrm{ref}}(a')\,e^{r(a')/\beta}$。
- **精确的最优价值：** 由 Gibbs 不等式，任何策略 $\pi$ 达到的目标值是 $\beta \log Z - \beta D_{\textrm{KL}}(\pi \Vert \pi^\star) \le \beta \log Z$。
:::

::: {.col .fig}
@fig:ch15-drl-exponential-tilt-flow
:::
:::
:::

::: {.slide title="跨温度看见指数倾斜（Visualizing the Exponential Tilt Across Temperatures）"}
[倾斜的几何]{.kicker}

::: {.cols .vc}
::: {.col}
- 最优策略 $\pi^\star(a) \propto \pi_{\textrm{ref}}(a) e^{r(a)/\beta}$ **重新加权**参考分布，而不是单凭奖励给动作排序：
  - **支持集的保持：** 任何 $\pi_{\textrm{ref}}(a) = 0$ 的动作都保持 $\pi^\star(a) = 0$，无论 $r(a)$ 如何。
  - **温和的倾斜（$\beta = 2$）：** $\pi_{\textrm{ref}}$ 在 $a_2$ 处的下凹留进 $\pi^\star$（$D_{\textrm{KL}} = 0.15\text{ nats}$）。
  - **强烈的倾斜（$\beta = 0.2$）：** 质量集中到奖励最高的动作 $a_5$ 上（$D_{\textrm{KL}} = 1.84\text{ nats}$）。
:::

::: {.col .fig}
![](../img/mdl-rl-kl-tilting.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="对照指数化梯度的数值核验（Numerical Verification Against Exponentiated Gradient）"}
[核验]{.kicker}

运行迭代的指数化梯度上升 $\pi \leftarrow \pi \odot \exp\big(\eta(r - \beta \log(\pi/\pi_{\textrm{ref}}))\big)$，把闭式 $\pi^\star$ 和对数配分值 $\beta \log Z$ 确认到机器精度：

@!regularized-the-proposition-1

@!regularized-the-proposition-2
:::

::: {.slide title="闭式的四个结构推论（Four Structural Consequences of the Closed Form）"}
[统一的性质]{.kicker}

| 性质 / 极限 | $\pi^\star(a) = \pi_{\textrm{ref}}(a) e^{r(a)/\beta} / Z$ 的数学特化 | 对强化学习的含义 |
| :--- | :--- | :--- |
| **1. 未正则化极限（$\beta \to 0$）** | 集中到 $\operatorname{argmax}_{a \in \textrm{supp}(\pi_{\textrm{ref}})} r(a)$ | 没有惩罚时，最优策略是确定的 |
| **2. 重惩罚（$\beta \to \infty$）** | $\pi^\star(a) \to \pi_{\textrm{ref}}(a)$，且 $D_{\textrm{KL}} \to 0$ | $\beta$ 从 $\pi_{\textrm{ref}}$ 光滑地插值到贪心的 argmax |
| **3. 均匀参考（$\pi_{\textrm{ref}} = 1/|\mathcal{A}|$）** | $-D_{\textrm{KL}}(\pi \Vert \textrm{unif}) = H(\pi) - \log |\mathcal{A}| \implies \pi^\star = \textrm{softmax}(r/\beta)$ | 最大熵强化学习（§{sec_sac} 的 SAC）与 Boltzmann 探索 |
| **4. Bayes 变分形式** | 先验 $\pi_{\textrm{ref}}(a) \times$ 似然 $e^{r(a)/\beta} / Z =$ 后验 $\pi^\star(a)$ | 控制即推断与直接偏好优化（§{sec_rl_sequences}） |
:::

::: {.slide title="凹的奖励–散度前沿（The Concave Reward–Divergence Frontier）"}
[帕累托前沿]{.kicker}

::: {.cols .vc}
::: {.col}
- 把 $\beta$ 从 $10^{1.5}$ 扫描到 $10^{-1.5}$，描出**奖励–散度前沿**：在每一个 KL 预算 $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ 上所能达到的最大期望奖励。
- 前沿严格递增且凹，斜率为 $\beta$，结束于 $\log(1/\pi_{\textrm{ref}}(a^*)) = \log(1/0.15) = 1.90\text{ nats}$。
- **$N$ 中取最优采样：** 从 $\pi_{\textrm{ref}}$ 抽取 $N$ 个样本并保留得分最高的一个，沿同一条轴移动，且 $D_{\textrm{KL}} \le \log N - (N-1)/N$（在 $N=16$ 时 $\approx 1.83\text{ nats}$）。
:::

::: {.col .fig}
@!regularized-four-consequences-3
:::
:::
:::

::: {.slide title="信任域与固定参考惩罚，以及 KL 的方向（Trust Region vs. Fixed-Reference Penalty & KL Direction）"}
[关键区别]{.kicker}

::: {.cols .vc}
::: {.col}
- **移动的信任域（§{sec_ppo}）与固定惩罚（§{sec_regularized}）：** 惩罚到*上一次迭代* $\pi_k$ 的散度，累积倾斜 $\pi_k(a) \propto \pi_{\textrm{ref}}(a) e^{k\,r(a)/\tilde{\beta}}$，仍然收敛到贪心的 argmax；只有一个**冻结**的 $\pi_{\textrm{ref}}$ 才改变终点。
- **反向与正向 KL：** 反向 KL $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ 指数地压制差的动作（$\propto e^{-\Delta(a)/\beta}$），而正向 KL 保持一个线性下限（$\approx \beta / \Delta(a)$）。
:::

::: {.col .fig .big}
@fig:ch15-drl-trust-vs-anchor
:::
:::
:::

::: {.slide title="多步决策：为什么按软价值倾斜？（Multi-Step Decisions: Why Tilt by the Soft Value?）"}
[从赌博机到 MDP]{.kicker}

在一个序贯 MDP 里，$-\beta D_{\textrm{KL}}(\pi(\cdot \mid s_t) \Vert \pi_{\textrm{ref}}(\cdot \mid s_t))$ 在每一步都被收取，下一个状态 $s'$ 值多少？

- **两步演示：** 设 $\beta = 2$ 处的五动作决策是最后一步：它最好的动作付出 $r_{\max} = 3.0$，但那里带惩罚的最优策略只赚到软价值 $V_{\textrm{next}} = \beta \log Z = 1.44$。
- 早一步，智能体在进入那个状态（$r=0$）和停下（$r=2$）之间选择：

@!regularized-one-step-before-the-end

- **要点：** 按硬最大值 $3.0$ 倾斜第一次决策，会进入得太频繁并损失目标值（$1.592 < 1.740$）。每一步都必须按**软价值** $\beta \log Z$ 倾斜，它把此后全部奖励*和*此后的 KL 惩罚都计算在内。
:::

::: {.slide title="马尔可夫决策过程中的软价值迭代（Soft Value Iteration in Markov Decision Processes）"}
[软 Bellman 备份]{.kicker}

每一个状态上的闭式，用一个按参考加权的**对数求和指数**代替价值迭代的硬 $\max_a$：

$$V_\beta(s) = \beta \log \sum_a \pi_{\textrm{ref}}(a \mid s)\, e^{Q_\beta(s, a)/\beta}, \qquad Q_\beta(s, a) = r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, V_\beta(s')$$

@regularized-soft-value-iteration

::: {.d2l-note .rule}
因为 $m_\beta(Q) = \beta \log \sum_a \pi_{\textrm{ref}}(a) e^{Q(a)/\beta}$ 单调且平移等变（shift-equivariant）（$m_\beta(Q + c) = m_\beta(Q) + c$），软 Bellman 算子对每一个 $\beta > 0$ 都是 $\|\cdot\|_\infty$ 中的一个 **$\gamma$ 压缩**。
:::
:::

::: {.slide title="跨 KL 预算的真实回报与拟合回报（True Return vs. Fitted Return Across the KL Budget）"}
[过度优化曲线]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 36 个温度 $\beta \in [10^{-2.5}, 10^1]$ 上对拟合奖励 $\hat{r}$ 求解 `soft_v`，描出经典的**基于人类反馈的强化学习过度优化曲线**（overoptimization curve；Gao 等，2023）：
  - **拟合回报（橙色）：** 随着 $\beta$ 减小、轨迹 KL 增长而单调上升。
  - **真实回报（蓝色）：** 从 $-0.12$（$\pi_{\textrm{ref}}$）爬到 **$3.7\text{ nats}$ 处 $+0.53$** 的峰值（接近 $V^* = +0.59$），然后随着策略进入未测的危险巷而跌到 **$-1.83$**。
:::

::: {.col .fig}
@!regularized-the-measurement-true-return-against-the-kl-budget
:::
:::
:::

::: {.slide title="概念检查：塑造、阈值与 N 中取最优（Concept Check: Shaping, Thresholds, and Best-of-N）"}
[检查你的理解]{.kicker}

把本节理论里的这三个问题算清楚：

1. **提示基线的不变性：** 在大语言模型（large language model, LLM）的偏好学习里，为什么对提示的任何函数 $f(x)$，把 $r(x, y)$ 换成 $r(x, y) + f(x)$，既不改变 Bradley–Terry 似然，也不改变倾斜后的策略 $\pi^\star(y \mid x)$？
2. **漏洞（loophole）阈值：** 在一个提示 $x$ 上，参考策略偏好一个正常回答胜过一个“含糊”回答的对数几率是 $4$（$\pi_{\textrm{ref}}(\textrm{hedge})/\pi_{\textrm{ref}}(\textrm{normal}) = e^{-4}$），但一个有缺陷的奖励模型付给含糊答复多 $+1$ 的奖励。对哪些 $\beta$，$\pi^\star$ 偏好正常回答？
3. **选择 $\beta$：** 为什么一个优化 $\hat{r}(s,a) - \beta D_{\textrm{KL}}$ 的算法，永远不能从它自己的训练指标里发现真实回报的峰值？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 一次比较里的两个回复共享同一个提示 $x$，因此 $f(x)$ 在 $r(x,y) - r(x,y')$ 里抵消；在 $\pi^\star(y \mid x)$ 里，$e^{f(x)/\beta}$ 被提出去，进入配分函数 $Z(x)$。
2. 倾斜后的几率是 $e^{-4} e^{1/\beta} < 1 \iff 1/\beta < 4 \iff \mathbf{\beta > 0.25}$。
3. 拟合回报 $\hat{J}(\pi_\beta)$ 在数学上保证随着 $\beta$ 减小而单调增加；发现真实峰值需要一个独立的留出评估者或验证器。
:::
:::

::: {.slide title="小结：KL 正则化与偏好优化（Summary: KL Regularization and Preference Optimization）"}
[要点]{.kicker}

| 概念 / 组件 | 数学形式 | 主要角色与实际行为 |
| :--- | :--- | :--- |
| **Bradley–Terry 模型** | $P(\tau \succ \tau') = \sigma(r(\tau) - r(\tau'))$ | 从成对比较拟合奖励 $\hat{r}$，直到势塑造 $\Phi$ |
| **奖励黑客** | $\operatorname{argmax}_\pi J_{\hat{r}}(\pi)$ | 利用 $\hat{r}$ 未能测到惩罚的低支持状态–动作对 |
| **倾斜的最优（$\pi^\star$）** | $\pi^\star(a) = \pi_{\textrm{ref}}(a) e^{r(a)/\beta} / Z$ | $\mathbb{E}_\pi[r] - \beta D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ 的精确最大化者，价值为 $\beta \log Z$ |
| **软 Bellman 备份** | $V_\beta(s) = \beta \log \sum_a \pi_{\textrm{ref}}(a \mid s) e^{Q_\beta(s,a)/\beta}$ | $\gamma$ 压缩，把 KL 正则化推广到序贯的多步 MDP |
| **KL 预算的权衡** | 适度的 $\beta$（网格世界上 $3.7\text{ nats}$） | 在分布外崩溃（$-1.83$）之前抓住真实的改进（$+0.53$） |
:::