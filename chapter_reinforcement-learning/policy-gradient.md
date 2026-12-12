# 策略梯度（Policy Gradient）
:label:`sec_policygradient`

在 :numref:`sec_imitation` 里，策略（policy）从专家学来：对每一个被演示动作（action）的对数概率（log-probability）做一步上升，每个动作的权重（weight）都是一。在 :numref:`sec_optimal_control` 里，规划器（planner）对已知的转移方程 $f(\mathbf{x}_t, \mathbf{u}_t)$ 求导，算出反向的 Riccati 增益。现在假设既没有专家，也没有环境的已知可微模型，只有智能体（agent）自己的尝试，以及每次尝试挣到的奖励（reward）。一个明显的猜测是保留行为克隆（behavior cloning）的更新，只改权重：按该动作所属回合（episode）的回报（return）成比例地抬高智能体采取过的每一个动作的对数概率，使得到回报的回合里的动作变得更可能。这个猜测有根据吗？策略的参数（parameter）$\theta$ 移动时，期望回报怎样变化？

Ronald Williams 在 1992 年回答了这个问题 :cite:`Williams.1992`。所猜测的更新平均起来就是期望回报的梯度（gradient），因此这个猜测是随机梯度上升（stochastic gradient ascent），他把这个算法称为 REINFORCE。一个回合的回报依赖于环境的转移概率，智能体并不知道这些概率，然而估计只需要采样得到的回合，以及策略自己的对数概率。把策略写成函数 $\pi_\theta(a \mid s)$，也去掉了 :numref:`sec_qlearning` 的价值（value）表的一条限制。在一张表上贪心（greedy）地行动，需要对有限的动作列表取最大值，而参数化的策略可以输出一个力矩（torque），或者一个词表（vocabulary）上的词元（token）分布。把同一个恒等式（identity）用到语言模型（language model）的下一个词元分布上，就能用给予完成答案的单一奖励来训练推理模型（reasoning model）。

我们从带有策略梯度的最小问题导出这个估计器（estimator），并在 :numref:`sec_mdp` 的验证器（verifier）任务上运行它，那里每一个梯度都可以精确算出，也在湖面上运行它。它平均是对的，但每次更新之后都需要新的回合，而小的批量（batch）留下许多噪声（noise）。

```{.python .input #policy-gradient-setup}
%%tab jax
# Deterministic XLA kernels. On an accelerator XLA otherwise picks each
# matrix product's kernel by timing candidates, and kernels that add in
# different orders differ in the last bits; training runs at large step
# sizes can turn such differences into different outcomes. JAX reads
# XLA_FLAGS once, when it starts, so this cell runs before the imports.
import os
os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') +
                           ' --xla_gpu_deterministic_ops=true').strip()
```

```{.python .input #policy-gradient-policy-gradient}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #policy-gradient-policy-gradient}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #policy-gradient-1}
%%tab pytorch, jax
import gymnasium as gym
```

## 策略的参数化（Parameterizing the Policy）

梯度上升（gradient ascent）需要一条随参数光滑变化的策略。确定性（deterministic）策略是一个 argmax，因而是分段常数（piecewise constant）的：参数的微小变动要么什么也不改变，要么把动作换掉。随机（stochastic）策略的概率则可以移动任意小的量。

### Softmax 偏好（Softmax Preferences）

:numref:`sec_imitation` 的 `Policy.tabular` 为每一对状态（state）与动作存一个参数 $\theta_{s,a}$，称为*偏好*。对动作做 softmax，把状态 $s$ 处的偏好变成概率：

$$\pi_\theta(a \mid s) = \frac{e^{\theta_{s,a}}}{\sum_{a'} e^{\theta_{s,a'}}}.$$
:eqlabel:`eq_softmax_policy`

这就是 :numref:`sec_softmax` 的 softmax 回归（softmax regression），输入是状态的指标，也就是行为克隆所拟合的那条策略。零表给出均匀策略（uniform policy）。与 $Q(s,a)$ 不同，偏好并不是回报的估计；在一个状态上给每个偏好加上同一个常数，策略不变。

### 得分函数（The Score Function）

softmax 容易求导。由于 $\log \pi_\theta(a \mid s) = \theta_{s,a} - \log \sum_{a''} e^{\theta_{s,a''}}$，对同一状态上任一动作 $a'$ 的偏好 $\theta_{s,a'}$ 求导，导数（derivative）是

$$\frac{\partial \log \pi_\theta(a \mid s)}{\partial \theta_{s,a'}} = \mathbf{1}(a' = a) - \pi_\theta(a' \mid s),$$
:eqlabel:`eq_softmax_score`

而对其他每一个状态上的偏好，导数都是零。向量 $\nabla_\theta\log\pi_\theta(a\mid s)$ 称为*得分函数*。用文字来说，提高 $a$ 的对数概率，就是抬高它自己的偏好，并按各自的概率压低 $s$ 上的每一个偏好。把 $e_a$ 记为动作 $a$ 的指示向量（indicator vector），则得分在 $s$ 处的那一行是 $e_a - \pi_\theta(\cdot \mid s)$。它的各分量之和为零，因此得分在那个不改变策略的方向上没有分量，也就是在 $s$ 处给每个偏好加一个常数的方向。我们在一张随机的表上，用 `Policy.log_prob` 的自动微分（automatic differentiation）来检验这个公式：

```{.python .input #policy-gradient-the-score-function}
%%tab pytorch
rng = np.random.default_rng(0)
check = d2l.Policy.tabular(16, 4)
with torch.no_grad():   # move to a generic table, off the uniform start
    check.policy.weight.copy_(torch.as_tensor(rng.standard_normal((16, 4))))
check.log_prob(torch.tensor([6]), torch.tensor([2])).backward()
probs = np.exp(check.log_prob_np(np.repeat(6, 4), np.arange(4)))
hand = np.zeros((16, 4), dtype=np.float32)
hand[6], hand[6, 2] = -probs, 1 - probs[2]
print(bool(torch.allclose(check.policy.weight.grad, torch.as_tensor(hand),
                          atol=1e-6)))
```

```{.python .input #policy-gradient-the-score-function}
%%tab jax
rng = np.random.default_rng(0)
check = d2l.Policy.tabular(16, 4)
check.policy.embedding[...] = jnp.asarray(rng.standard_normal((16, 4)),
                                          jnp.float32)   # a generic table
score = nnx.grad(lambda policy: check.log_prob(
    jnp.array([6]), jnp.array([2]), policy).sum())(check.policy)
probs = np.exp(check.log_prob_np(np.repeat(6, 4), np.arange(4)))
hand = np.zeros((16, 4), dtype=np.float32)
hand[6], hand[6, 2] = -probs, 1 - probs[2]
print(bool(np.allclose(score.embedding[...], hand, atol=1e-6)))
```

:begin_tab:`jax`
JAX 求导的是一个函数，而不是就地求导一个模块，因此这个检查把策略网络传回 `log_prob`，再对它取 `nnx.grad`，正如 `policy_step` 所做的那样。
:end_tab:

库函数 `log_prob` 在状态 6、动作 2 处的梯度与 :eqref:`eq_softmax_score` 相符，并且在表的其他每一行都为零。

## 策略梯度（The Policy Gradient）

期望回报的梯度是什么，能不能从智能体自己的回合估计出来？用一个状态来回答最干净，换成轨迹（trajectory）之后形式仍然不变。

### 最小情形（The Smallest Case）

取一个状态、两个动作，偏好为 $\theta_1$ 与 $\theta_2$。动作 1 得到奖励 $1$，动作 2 得到 $0$。记 $p = \pi_\theta(1)$。期望奖励是 $J(\theta) = p$，由 :eqref:`eq_softmax_score`，它对 $\theta_1$ 的导数是 $p(1 - p)$。假设我们算不出 $p$，只能去试动作。导数仍然可以写成对策略自己的动作取平均。每一项都乘以并除以 $\pi_\theta(a)$：

$$
\begin{aligned}
\frac{\partial J}{\partial \theta_1} &= \sum_a r(a)\, \frac{\partial \pi_\theta(a)}{\partial \theta_1} = \sum_a \pi_\theta(a)\, r(a)\, \frac{\partial \log \pi_\theta(a)}{\partial \theta_1} \\
&= \mathbb{E}_{a \sim \pi_\theta}\Big[ r(a)\, \frac{\partial \log \pi_\theta(a)}{\partial \theta_1} \Big].
\end{aligned}
$$

于是，一个抽到的动作，把它的奖励乘上它的得分，就是导数的一个估计。以概率 $p$，样本是动作 1，奖励为 $1$，得分为 $1 - p$；以概率 $1 - p$，奖励为零，估计也是零。均值是 $p(1 - p)$，也就是导数本身。二阶矩是 $p(1-p)^2$，因此标准差（standard deviation）是 $(1-p)\sqrt{p(1-p)}$，即均值的

$$\sqrt{\frac{1 - p}{p}}$$

倍。当有奖励的动作很稀少时，估计平均是对的，几乎每一次单次抽取却都没用：它通常是零，偶尔大约大到应有值的 $1/p$ 倍。对 $n$ 次独立抽取取平均，把这个比值除以 $\sqrt n$。

学习刚开始时，湖面有同样的结构。均匀策略大约在 $1.4\%$ 的回合里到达目标（:numref:`sec_valueiter`），平静湖面（calm lake）与湿滑冰面（slippery ice）都如此，因为一条均匀随机的命令就是一步均匀随机的移动。没有到达的回合什么也得不到。在 $p = 0.014$ 处，这个比值是 $8.4$，而一个 16 个回合的批量里一次成功都没有的概率是 $(1 - 0.014)^{16} \approx 0.80$。于是五批里有四批给出的估计是零。本节余下的部分用轨迹代替这两个动作，做同样的计算。

### 轨迹上的优化问题（An Optimization Problem over Trajectories）

在湖面上，一个回合是一条轨迹 $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots, s_T)$，在第一个终止状态（terminal state）$s_T$ 处结束，因此长度 $T$ 是随机的。智能体选择每一个动作，环境选择每一个下一状态，因此一条轨迹的概率是策略的因子、转移核（transition kernel）的因子，以及 :numref:`sec_mdp` 的起始分布（start distribution）$\mu_0$ 三者的乘积：

$$P(\tau; \theta) = \mu_0(s_0) \prod_{t=0}^{T-1} \pi_\theta(a_t \mid s_t)\ P(s_{t+1} \mid s_t, a_t).$$
:eqlabel:`eq_traj_prob`

只有策略的因子依赖于 $\theta$。目标（objective）是这些轨迹上的期望回报，其中 $R(\tau) = \sum_{t=0}^{T-1} \gamma^t r_t$：

$$J(\theta) = \mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \big[ R(\tau) \big] = \sum_{\tau} R(\tau)\ P(\tau; \theta).$$
:eqlabel:`eq_pg_objective`

湖面的起始状态是固定的，因此按 :numref:`sec_valueiter` 的记号，$J(\theta) = V^{\pi_\theta}(s_0)$。在验证器任务上，$\mu_0$ 是四个提示（prompt）上的均匀分布。

### 对数导数技巧（The Log-Derivative Trick）

最小情形的那一步原样适用。一条固定轨迹的回报 $R(\tau)$ 不依赖于 $\theta$；只有它的概率依赖于参数。把梯度移进求和，再乘以并除以 $P(\tau;\theta)$，就得到

$$
\begin{aligned}
\nabla_\theta J(\theta) &= \sum_\tau R(\tau)\ \nabla_\theta P(\tau; \theta) = \sum_\tau P(\tau; \theta)\ R(\tau)\ \frac{\nabla_\theta P(\tau; \theta)}{P(\tau; \theta)} \\
&= \sum_\tau P(\tau; \theta)\ R(\tau)\ \nabla_\theta \log P(\tau; \theta),
\end{aligned}
$$

即

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \Big[ R(\tau)\ \nabla_\theta \log P(\tau; \theta) \Big].$$
:eqlabel:`eq_pg_gradient`

恒等式 $\nabla \log P = \nabla P / P$ 称为*对数导数技巧*。它把梯度变回对当前策略所产生的那些轨迹的平均，而那些轨迹是可以采样的。对轨迹求和是无穷和，因为一个回合可以持续任意多步。把梯度移到求和里面仍然是允许的：在 softmax 策略下，每一个状态都有正概率在几步之内到达终止状态，因此很长的回合按指数变得稀少，而每一步加上的得分长度有界。

### 转移概率的抵消（Cancellation of the Transition Probabilities）
:label:`subsec_pg-cancellation`

梯度里仍然含有 $\log P(\tau;\theta)$，而 $P(\tau;\theta)$ 含有转移核，智能体并不知道它。乘积 :eqref:`eq_traj_prob` 的对数是一个和，求导之后只有策略的那些项留下来：

$$
\begin{aligned}
\nabla_\theta \log P(\tau; \theta) &= \nabla_\theta \Big[ \log \mu_0(s_0) + \sum_{t=0}^{T-1} \log \pi_\theta(a_t \mid s_t) + \sum_{t=0}^{T-1} \log P(s_{t+1} \mid s_t, a_t) \Big] \\
&= \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t).
\end{aligned}
$$

:numref:`fig_rl_trajectory_chain` 画出这一串因子。起始分布与核都不依赖于 $\theta$，因此它们的对数的梯度为零。核仍然决定我们采样到哪些轨迹，但估计器从不去算它。正是这一点使该方法成为*无模型*（model-free）的，它也点明了推导所需的假设：动力学（dynamics）不得依赖于策略的参数（练习 :exref:`ex_policy-gradient-parameter-dependent-dynamics` 丢掉这一假设）。

![一条轨迹的概率是一串因子，$P(\tau;\theta) = \mu_0(s_0)\prod_t \pi_\theta(a_t \mid s_t)\,P(s_{t+1} \mid s_t, a_t)$。只有策略因子（链上方的蓝色）依赖于 $\theta$。起始分布与转移核（下方的灰色）并不依赖，因此它们的对数的梯度为零，而一条轨迹的得分是策略各得分之和，不必知道 $P$ 就能计算。](../img/mdl-rl-trajectory-chain.svg)
:label:`fig_rl_trajectory_chain`

### REINFORCE 估计器（The REINFORCE Estimator）

把得分之和代入 :eqref:`eq_pg_gradient`，再用从当前策略采样的 $n$ 条轨迹 $\tau_1, \ldots, \tau_n$ 上的平均代替期望，就得到

$$\hat{u} = \frac{1}{n} \sum_{i=1}^n R(\tau_i) \sum_{t=0}^{T_i-1} \nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i).$$
:eqlabel:`eq_reinforce`

每一条轨迹都按与其回报成比例的量，抬高它采取过的每一个动作的对数概率。这就是开头的那个猜测，而每一项的期望都是 $\nabla_\theta J(\theta)$，因此 $\hat u$ 是梯度的无偏（unbiased）估计。REINFORCE :cite:`Williams.1992` 以步长（step size）$\eta$ 走出上升步 $\theta \leftarrow \theta + \eta\, \hat u$，再从更新后的策略采样一个新批量。在湖面上每一个回报都非负，因此每一个被采样的动作都被往上推。没有被采样的动作经由得分中的 $-\pi_\theta(\cdot\mid s)$ 那一部分失去概率，而回报为零的回合什么也不改变。

:numref:`fig_rl_score_ascent` 为一个连续动作（continuous action）的一步问题画了一步；四个动作上的 softmax 画不出这样一条曲线。策略是高斯（Gaussian）分布 $\mathcal{N}(a; \mu, 1)$，它对均值的得分是 $a - \mu$。一个回合就是单个动作 $a$，因此它的回报 $R(a)$ 就是该动作的奖励，而这一步写成 $\mu \leftarrow \mu + \eta\, \frac{1}{n}\sum_i R(a_i)(a_i - \mu)$：均值移向报酬最高的那些被采样动作。十二个样本把它移到 $0.32$，精确梯度则会给出 $0.52$。

![一步问题上的一步 REINFORCE。策略为 $\pi_\theta(a) = \mathcal{N}(a; \mu, 1)$，$\mu = 0$，奖励为 $R(a) = 0.4 + 2e^{-(a-2)^2/2}$，因此期望奖励为 $J = 0.92$，精确梯度为 $\mathrm{d}J/\mathrm{d}\mu = 0.52$。(a) 十二个被采样的动作各自按其奖励加权，抬高自己的对数概率；奖励全都为正，因此每个箭头都朝上。(b) 以 $\eta = 1$ 走出的步 $\mu \leftarrow \mu + \eta\,\frac{1}{12}\sum_i R(a_i)(a_i - \mu)$ 把均值从 $0$ 移到 $0.32$，朝奖励更高的动作移动；精确梯度会把它移到 $0.52$。](../img/mdl-rl-score-ascent.svg)
:label:`fig_rl_score_ascent`

## 运行实例上的 REINFORCE（REINFORCE on the Running Examples）

验证器任务每个回合只有一步，也没有转移，因此每一个量都可以精确计算。湖面上的回合有好几步，而更新从不读取转移核。

### 验证器任务（The Verifier Task）

:numref:`sec_mdp` 的验证器任务有四个算术提示 $x$，以及它们共用的九个候选回答（response）$y$。策略是一张表 $\theta$，每个提示一行偏好，$\pi_\theta(y \mid x)$ 是第 $x$ 行的 softmax，验证器对正确答案付 $r(x, y) = 1$，否则付 $0$。一条轨迹就是对一个提示的单个回答，概率为 $\mu_0(x)\,\pi_\theta(y \mid x)$，根本没有核。$\theta$ 的第 $x$ 行只影响提示 $x$ 的期望奖励 $J_x(\theta) = \sum_y \pi_\theta(y \mid x)\, r(x, y)$；由 :eqref:`eq_softmax_score`，把提示放在状态的位置上，它的精确梯度是九项之和：

$$\nabla_{\theta_x} J_x(\theta) = \sum_{y} \pi_\theta(y \mid x)\, r(x, y)\, \big( e_y - \pi_\theta(\cdot \mid x) \big).$$

REINFORCE 用 $K$ 个被采样回答上的平均代替这个和。`verifier_step` 为每一个提示采样 $K$ 个回答，用函数 `weighting` 把它们的奖励变成权重，并把 $\theta$ 的这一行移动 `lr` $= \eta$ 乘以这 $K$ 个得分的加权平均。取 `weighting = lambda r: r` 时，权重就是奖励，这一步即 :eqref:`eq_reinforce`；:numref:`sec_baselines` 传入别的加权。检验函数就是参数 `reward`，因此同一步可以对着另一个验证器来训练。

```{.python .input #policy-gradient-the-reinforce-estimator-4}
%%tab pytorch, jax
def verifier_step(task, theta, K, reward, rng, weighting, lr=2.0):  #@save
    """One REINFORCE step on a VerifierTask: K responses per prompt, each
    score e_y - pi(.|x) (eq_softmax_score) weighted by weighting(rewards of
    the prompt's K responses), averaged over the K, one ascent step."""
    pi, g = task.policy(theta), np.zeros_like(theta)
    eye = np.eye(len(task.resp))
    for x in range(len(task.prompts)):         # one group of K per prompt
        ys = rng.choice(len(task.resp), K, p=pi[x])
        w = weighting(np.array([reward(x, y) for y in ys]))
        g[x] = (eye[ys] - pi[x]).T @ w / K
    return theta + lr * g
```

精确匹配的验证器只给正确回答 $y^*$ 付酬，因此提示 $x$ 的估计是 $\frac{c}{K}\big(e_{y^*} - \pi_\theta(\cdot \mid x)\big)$，其中 $c$ 是 $K$ 个回答里正确的个数。计数 $c$ 服从成功概率为 $p = \pi_\theta(y^* \mid x)$ 的二项分布（binomial），因此估计的均值是 $p\,(e_{y^*} - \pi_\theta(\cdot\mid x))$，即精确梯度，相对标准差是 $\sqrt{(1-p)/(Kp)}$，也就是最小情形的那个比值再除以 $\sqrt K$。在参照表上，两个答得出来的提示有 $p \approx 1/8$，因此一组 $K = 16$ 应当偏离梯度长度的大约 $0.66$。

下一个单元格检验这个预测。它在参照表上抽取 10,000 个估计（取 `lr=1.0` 时，这一步减去 $\theta$ 就是该估计），并用 $\eta = 2$ 走一步：

```{.python .input #policy-gradient-the-reinforce-estimator-5}
%%tab pytorch, jax
task = d2l.VerifierTask()
theta0, pi0, R = task.theta_ref, task.policy(task.theta_ref), task.R
exact = pi0 * R - pi0 * (pi0 * R).sum(axis=1, keepdims=True)  # nine terms
rng = np.random.default_rng(0)
U = np.stack([verifier_step(task, theta0, 16, task.verify, rng, lambda r: r,
                            lr=1.0) - theta0 for _ in range(10_000)])
err = lambda u: np.linalg.norm(u - exact) / np.linalg.norm(exact)
print(f'one K=16 estimate is off by '
      f'{np.sqrt(np.mean([err(u) ** 2 for u in U])):.2f} of the gradient (RMS)')
print('the mean of M of them: ' + ', '.join(
    f'M={M}: {err(U[:M].mean(axis=0)):.3f}' for M in (10, 100, 1000, 10_000)))
print(f'groups without a success, per prompt: '
      f'{np.round((U == 0).all(axis=-1).mean(axis=0), 2)}')
after = [task.success(task.policy(theta0 + 2.0 * u)) for u in U]
print(f'success {task.success(pi0):.3f}; one step with lr = 2 gives '
      f'{task.success(task.policy(theta0 + 2.0 * exact)):.3f} (exact gradient),'
      f' median {np.median(after):.3f} (sampled)')
```

一次估计偏离梯度长度的 $0.66$，正如所料。$M$ 个估计之均值的误差随 $M$ 增大持续下降，平均像 $0.66/\sqrt M$，并且不出现地板：这个估计器是无偏的。每个估计相当于每个答得出来的提示上的一次二项计数，因此单独一次平均可以落到远低于该速率的地方，也可以高出大约两倍。在每个答得出来的提示上，大约 $12\%$ 的组里没有正确回答，$(7/8)^{16} \approx 0.12$，因而什么也不贡献。在 `8*8` 与 `9*9` 上，没有候选能通过验证器，每一组都是空的：无论采样多少，都不会为一个没有任何回答能解出的提示产生梯度。$\eta = 2$ 的一步精确更新把成功率从 $0.062$ 提高到 $0.077$，采样走出的一步按中位数（median）差不多一样好。在这个任务上，采样走出的一步从不降低成功率，因为唯一被加权的得分属于正确回答。

### 湖面（The Lake）

在湖面上，一个回合有好几步，核也进来了。我们用的是平静湖面，每一条命令都让智能体按预期移动，而不是前面几节的湿滑冰面。原因在于，一个回合对一个动作能说明多少。在均匀的起点，两张地图给出同样的游走，成功概率也都大约是 $1.4\%$。但在湿滑冰面上，一条命令让智能体沿它自己的方向、或沿两个垂直方向之一移动，概率各为 $1/3$，因此它唯一控制得了的是智能体不朝相反的方向走。在均匀的起点，这使湿滑冰面上的精确梯度只有平静湖面上的三分之一长，而单回合估计的噪声差不多一样大，因此要达到同样的精度，批量必须大约大九倍（练习 :exref:`ex_policy-gradient-theorem-table` 推导这个因子）。

随着策略改进，差距拉大：湿滑冰面上的成功回合要走几十步，而不是六步，因此每一次成功被分摊到多得多的动作上，并被 $\gamma^{T-1}$ 折扣（discount）。REINFORCE 在湿滑冰面上仍然学得到，只是慢（练习 :exref:`ex_policy-gradient-softmax-plateaus`）。

我们去掉 Gymnasium 对这张地图默认的 100 步限制。目标 :eqref:`eq_pg_objective` 定义在完整的回合上，被切短的回合的奖励之和并不是它的回报（:numref:`sec_mdp`）。softmax 策略给每个动作正的概率，因此在这张地图上每一个回合都以概率一结束，10,000 步的封顶只是一道保险，远高于这些运行会产生的任何回合：

```{.python .input #policy-gradient-parameterizing-the-policy}
%%tab pytorch, jax
gamma = 0.95
env = gym.make('FrozenLake-v1', is_slippery=False, max_episode_steps=10_000)
```

`Batch` 把若干回合的转移存在拉平的数组里，每个回合的下标指向其最后一步的下一位。`episode_returns` 计算每个回合的 $R(\tau)$，`per_step` 把每个回合的一个值重复到该回合的各步上，从而把回报变成它每一个动作的权重。这个容器还记录下一状态，以及标记 `term`，它标的是*终止*（terminated），从来不是*截断*（truncated）：按 :numref:`sec_mdp` 的规则，被切短的回合并没有到达终止状态。这里的每一个湖面回合都会终止，因此只有在回合被切短时，这个标记才起作用。

```{.python .input #policy-gradient-an-optimization-problem-over-trajectories-1}
%%tab pytorch, jax
class Batch:  #@save
    """A flat batch of transitions, plus the episode boundaries."""
    def __init__(self, obs, act, rew, next_obs, term, ep_ends):
        self.obs, self.act, self.rew = obs, act, rew
        self.next_obs, self.term = next_obs, term
        self.ep_ends = ep_ends    # one past the last step of each episode

    def __len__(self):
        return len(self.rew)

    def episodes(self):
        """Yield one slice per episode."""
        start = 0
        for end in self.ep_ends:
            yield slice(start, end)
            start = end

    def episode_returns(self, gamma=1.0):
        """R(tau), the discounted return, one number per episode."""
        return np.array([(gamma ** np.arange(ep.stop - ep.start)
                          * self.rew[ep]).sum() for ep in self.episodes()])

    def per_step(self, values):
        """Repeat one value per episode over that episode's steps."""
        return np.repeat(values, np.diff(self.ep_ends, prepend=0))
```

`rollout` 填满一个批量。它用写成函数 `policy(obs, rng) -> action` 的任意策略把回合打完，这正是 :numref:`sec_valueiter` 中 `evaluate` 的行动协议，并把每一步的状态、动作、奖励、下一状态和终止标记追加进去。智能体的全部随机性都来自 NumPy 生成器 `rng`，因此随机种子（seed）固定了每一个被采样的回合。

```{.python .input #policy-gradient-an-optimization-problem-over-trajectories-2}
%%tab pytorch, jax
def rollout(env, policy, num_episodes, rng):  #@save
    """Collect complete episodes from `policy(obs, rng) -> action` as a
    Batch. `term` records `terminated`, never `truncated`: a time-limit cut
    is not a terminal state. All sampling runs through the numpy `rng`."""
    cols, ep_ends = [[] for _ in range(5)], []
    for _ in range(num_episodes):
        obs, done = env.reset()[0], False
        while not done:
            act = policy(obs, rng)
            next_obs, reward, terminated, truncated, _ = env.step(act)
            done = terminated or truncated
            for col, val in zip(cols, (obs, act, reward, next_obs,
                                       float(terminated))):
                col.append(val)
            obs = next_obs
        ep_ends.append(len(cols[0]))
    obs, act, rew, next_obs, term = (np.asarray(c) for c in cols)
    return Batch(obs, act, rew.astype(np.float32), next_obs,
                 term.astype(np.float32), np.asarray(ep_ends))
```

训练循环复用 :numref:`sec_imitation` 的 `policy_step`，它对一个批量的 $N$ 步上的 $\frac{1}{N}\sum_t w_t \log \pi_\theta(a_t \mid s_t)$ 做优化器（optimizer）的一步更新。行为克隆传入的是 $w_t = 1$；REINFORCE 传入的是包含步 $t$ 的那个回合的回报。在内部，`policy_step` 最小化这个和的相反数，这是一个*代理损失*（surrogate loss），它的取值说明不了策略表现如何；要紧的只是它在当前 $\theta$ 处的梯度，也就是那个估计。

有两处与 :eqref:`eq_reinforce` 不同。第一，`policy_step` 除以的是步数 $N$，而不是回合数 $n$，相当于把估计除以该批量的平均回合长度，这个因子逐批量变化。第二，优化器是 Adam，学习率（learning rate）取 `Policy.tabular` 的 $0.1$，而不是普通的一步 $\theta \leftarrow \theta + \eta\hat u$。普通上升在动作概率很小的地方爬行，因为由 :eqref:`eq_softmax_score`，该偏好的梯度把这个概率当作一个因子带着，而 Adam 把每个坐标大约移动它的学习率那么多（练习 :exref:`ex_policy-gradient-softmax-plateaus` 比较这二者）。循环收集一个新批量，按该步所属回合的回报给每一步加权，走一步，并交出该批量的平均回报及其步数：

```{.python .input #policy-gradient-the-reinforce-estimator-1}
%%tab pytorch, jax
def train_reinforce_tabular(ac, env, gamma, seed, num_updates=256,  #@save
                            batch_episodes=16):
    """REINFORCE: a fresh batch from the current policy, every step of a
    trajectory weighted by that trajectory's return, one ascent step.
    Yields the batch's mean return and its number of steps."""
    rng = np.random.default_rng(seed)      # one stream for all sampling
    env.reset(seed=seed)
    for _ in range(num_updates):
        batch = rollout(env, ac.act, batch_episodes, rng)
        R = batch.episode_returns(gamma)
        d2l.policy_step(ac, batch.obs, batch.act, batch.per_step(R))
        yield float(R.mean()), len(batch)
```

我们从均匀策略训练十二个智能体，各自有自己的随机种子，并把每个训练批量的平均回报——也就是 $J(\theta)$ 的一个估计——对六步路径的上限（ceiling）$\gamma^5 \approx 0.774$ 作图：

```{.python .input #policy-gradient-the-reinforce-estimator-2}
%%tab pytorch, jax
agents = [d2l.Policy.tabular(16, 4) for _ in range(12)]  # uniform policies
runs = np.array([list(train_reinforce_tabular(ac, env, gamma, seed))
                 for seed, ac in enumerate(agents)])     # (seed, update, 2)
curves, steps = runs[..., 0], runs[..., 1].astype(int)
d2l.plot_curves({'REINFORCE': curves}, xlabel='update',
                ylabel='mean return of the batch', reference=gamma ** 5)
```

图上是十二次运行的中位数，并有一条从最慢到最快的带。中位数开头是平的，因为正如最小情形所预测的，早期的大多数批量没有成功，给出的估计为零。一旦有一个批量成功，它的那些动作就变得更可能，成功变得更频繁，平均回报迅速上升。每一次运行都在几十次更新之内接近那条虚线上限，并停在略低的地方，因为策略仍然是随机的，有时会离开最短路径。下一个单元格给出第一个智能体学到的策略：每个格子上是最可能的动作及其概率。

```{.python .input #policy-gradient-the-reinforce-estimator-3}
%%tab pytorch, jax
probs = agents[0].probs(16, 4)
d2l.show_grid(env.unwrapped.desc, probs.max(axis=1), probs.argmax(axis=1))
```

策略集中到通往目标的三条最短路径之一上，由碰巧最先成功的那些回合选定。坑与目标保持均匀，因为那里从来不会采取动作。离开所选路径的格子，保留着早期经过它们的成功回合所留下的大部分偏好。只有当某个回合偏离路径、经过它们时，它们才会改变；路径一旦定下来，这种事就变少了。两次访问之间，Adam 的动量（momentum）把上一次改变再延续几十次更新，然后它们就停住。这个循环里没有任何一处计算过转移核：`rollout` 记下的是模拟器采样到的下一状态，更新只读取状态、动作和回报。这就是 :numref:`subsec_pg-cancellation` 里的抵消在起作用；验证器任务没有核，显示不了这一点。

## 策略梯度定理（The Policy Gradient Theorem）

REINFORCE 用整条轨迹的回报给每一个动作的得分加权，其中包括该动作被采取之前已经到达的奖励。一个动作影响不了已经收集到的奖励，因此那些奖励平均而言不该有贡献。策略梯度定理 :cite:`Sutton.McAllester.Singh.ea.2000` 把这一点说精确，并把梯度改写成对策略所访问的状态取平均，而不是对整条轨迹取平均。为了陈述它，让链在回合结束之后留在终止状态，奖励为零，从而使每一个 $t$ 都有 $s_t$ 的定义。把 $\pi_\theta$ 下 $s_t$ 的分布写成 $d^{\pi_\theta}_t(s) = \Pr(s_t = s)$，并记

$$d^{\pi_\theta}_\gamma(s) = (1 - \gamma) \sum_{t \geq 0} \gamma^t\, d^{\pi_\theta}_t(s)$$

为它在时间上的折扣平均，即*折扣状态占据分布*（discounted state-occupancy distribution）。因子 $1-\gamma$ 使权重 $\gamma^t$ 求和为一，因此 $d^{\pi_\theta}_\gamma$ 是状态上的一个概率分布。

### 陈述与证明（Statement and Proof）

**命题（策略梯度定理）。** *对于目标 $J(\theta) = \mathbb{E}_{s_0 \sim \mu_0} [V^{\pi_\theta}(s_0)]$，*

$$
\begin{aligned}
\nabla_\theta J(\theta) &= \mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \Big[ \sum_{t \geq 0} \gamma^t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)\ Q^{\pi_\theta}(s_t, a_t) \Big] \\
&= \frac{1}{1 - \gamma}\, \mathbb{E}_{s \sim d^{\pi_\theta}_\gamma,\ a \sim \pi_\theta(\cdot \mid s)} \Big[ \nabla_\theta \log \pi_\theta(a \mid s)\ Q^{\pi_\theta}(s, a) \Big]
\end{aligned}
$$
:eqlabel:`eq_pg_theorem`

**证明。** 由 :eqref:`eq_pg_gradient` 与上面的抵消，$\nabla_\theta J = \mathbb{E}\big[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, R(\tau)\big]$。在每一个 $t$，把回报拆成 $t$ 之前的奖励和从 $t$ 起的奖励。智能体站在 $s_t$ 时，$t$ 之前的奖励已经固定，而 $a_t$ 仍待抽出；给定 $s_t$，$a_t$ 的得分均值为零：$\sum_a \pi_\theta(a \mid s)\nabla_\theta \log\pi_\theta(a\mid s) = \sum_a \nabla_\theta \pi_\theta(a\mid s) = \nabla_\theta 1 = 0$。因此更早的奖励贡献为零。对从 $t$ 起的奖励，在 $(s_t, a_t)$ 上取条件：由马尔可夫性（Markov property），它们的期望折扣和等于 $\gamma^t Q^{\pi_\theta}(s_t, a_t)$。这就得到第一种形式。第二种形式按所访问的状态把对 $t$ 的求和分组：对任何函数 $f$，$\mathbb{E}\big[\sum_t \gamma^t f(s_t, a_t)\big] = \sum_s \sum_t \gamma^t d^{\pi_\theta}_t(s)\ \mathbb{E}_{a \sim \pi_\theta(\cdot\mid s)} f(s, a)$，再代入 $d^{\pi_\theta}_\gamma$ 的定义。终止状态上 $Q^{\pi_\theta} = 0$，因此回合结束之后的那些步什么也不贡献。$\blacksquare$

### 推论（Consequences）

这条定理有三个推论。第一，时刻 $t$ 的得分只需要从 $t$ 起的奖励，因为证明把更早的奖励当作零均值噪声去掉了，所以丢掉它们的估计器均值不变，噪声通常更小。第二，梯度是对策略所访问的状态的平均，按访问的频繁程度与早晚来加权，因此策略很少到达的状态几乎得不到梯度，而从未访问过它的批量，给它那一行的估计恰好是零；上面学到的路径之外的格子几乎不变，就是这个缘故。第三，许多实现从第一种形式里丢掉因子 $\gamma^t$。这就用状态的未折扣访问（undiscounted visitation）替换了 $d^{\pi_\theta}_\gamma$，改变了晚被访问的状态的相对权重，并且一般而言，得到的更新不是任何一个目标的梯度 :cite:`Nota.Thomas.2020`。练习 :exref:`ex_policy-gradient-discount-that-implementations-drop` 考察这一差别。

## 代价与局限（Costs and Limitations）

### 同策略数据的要求（The On-Policy Data Requirement）

估计器 :eqref:`eq_reinforce` 平均的是从*当前*策略抽出的轨迹。一次更新之后参数已经变了，已经收集到的轨迹不再服从 $P(\tau;\theta)$。带有这一要求的方法称为*同策略*（on-policy）方法，它们为每一次更新收集一个新批量。Q 学习（Q-learning）是*异策略*（off-policy）的：它的更新从任何行为策略（behavior policy）所产生的转移中，学习那条贪心策略（:numref:`sec_qlearning`）。我们用环境步（environment step）来数 REINFORCE 用掉的数据：

```{.python .input #policy-gradient-on-policy-fresh-data-after-every-update}
%%tab pytorch, jax
hit = (curves >= 0.7).argmax(axis=1) + 1   # batches until the mean is 0.7
to_hit = np.array([s[:k].sum() for s, k in zip(steps, hit)])
for name, x in [('batches until a batch mean reaches 0.7', hit),
                ('environment steps until then', to_hit),
                ('environment steps of the full run', steps.sum(axis=1))]:
    print(f'{name:>38}: median {np.median(x):>6,.0f}, '
          f'range {x.min():,} to {x.max():,}')
```

批量均值第一次达到 $0.7$，大约是上限的 $90\%$，出现在 25 到 50 次更新之后，也就是 3,000 到 7,000 个环境步。256 次更新的完整运行大约用掉 27,000 步，因为策略早已停止改进，每次更新却仍在收集新的批量。在同一张地图上，$\alpha = 0.9$ 的表格 Q 学习几乎在每一次运行里都找到一张能到达目标的贪心表，整个运行大约只用 3,500 步（:numref:`sec_qlearning`）。把一个批量重用于若干次更新是明显的补救，但不加修正并不成立（练习 :exref:`ex_policy-gradient-breaking-policy-rule-purpose`）。

### 无偏性与方差（Unbiasedness and Variance）

湖面与验证器任务一样，可以对照精确梯度来检验，因为它的模型是已知的。在 :numref:`sec_valueiter` 里，一条策略的价值是线性系统 $V^\pi = r_\pi + \gamma P_\pi V^\pi$ 的解，其中 $P_\pi(s' \mid s) = \sum_a \pi(a \mid s) P(s' \mid s, a)$，$r_\pi(s) = \sum_a \pi(a \mid s)\, r(s, a)$。因此目标是

$$J(\theta) = V^{\pi_\theta}(s_0) = \Big[ \big(I - \gamma P_{\pi_\theta}\big)^{-1} r_{\pi_\theta} \Big]_{s_0}.$$
:eqlabel:`eq_pg_exact_objective`

$P_{\pi_\theta}$ 与 $r_{\pi_\theta}$ 的每一个条目都是 $\theta$ 的光滑函数，因此穿过线性求解去做自动微分，就得到精确的 $\nabla_\theta J$。在 `TabularMDP.from_gym` 里，坑和目标是奖励为零的吸收（absorbing）状态，因此求解把终止算了进去。我们把随机种子为 3 的那次运行在 16 次更新后的策略 `probe` 冻结下来；到那时，它已经开始往上爬：

```{.python .input #policy-gradient-unbiasedness-and-variance-1}
%%tab pytorch, jax
probe = d2l.Policy.tabular(16, 4)
list(train_reinforce_tabular(probe, env, gamma, 3, num_updates=16))  # train
mdp = d2l.TabularMDP.from_gym(env, gamma)
```

`policy_objective` 由一张偏好表、核 `P[s, a, s']` 和奖励 `r[s, a]`，按 :eqref:`eq_pg_exact_objective` 计算 $J(\theta)$，框架的 `grad` 穿过这个求解对它求导。我们在探针处计算 $J$ 及其精确梯度：

```{.python .input #policy-gradient-unbiased-and-how-noisy-1}
%%tab pytorch
def policy_objective(theta, P, r, gamma):  #@save
    """J(theta) = V(s0) of the softmax policy, a differentiable linear solve."""
    pi = torch.softmax(theta, -1)
    P_pi = torch.einsum('sa,sat->st', pi, P)
    return torch.linalg.solve(torch.eye(len(P)) - gamma * P_pi,
                              (pi * r).sum(-1))[0]

P, r = torch.as_tensor(mdp.P).float(), torch.as_tensor(mdp.r).float()
theta = probe.policy.weight.detach()
g_exact = torch.func.grad(policy_objective)(theta, P, r, gamma).numpy()
print(f'J(theta) after 16 updates = '
      f'{float(policy_objective(theta, P, r, gamma)):.3f}, '
      f'against the ceiling gamma^5 = {gamma ** 5:.3f}')
```

```{.python .input #policy-gradient-unbiased-and-how-noisy-1}
%%tab jax
def policy_objective(theta, P, r, gamma):  #@save
    """J(theta) = V(s0) of the softmax policy, a differentiable linear solve."""
    pi = jax.nn.softmax(theta, -1)
    P_pi = jnp.einsum('sa,sat->st', pi, P)
    return jnp.linalg.solve(jnp.eye(len(P)) - gamma * P_pi,
                            (pi * r).sum(-1))[0]

P, r = jnp.asarray(mdp.P, jnp.float32), jnp.asarray(mdp.r, jnp.float32)
theta = probe.policy.embedding[...]
g_exact = np.asarray(jax.grad(policy_objective)(theta, P, r, gamma))
print(f'J(theta) after 16 updates = '
      f'{float(policy_objective(theta, P, r, gamma)):.3f}, '
      f'against the ceiling gamma^5 = {gamma ** 5:.3f}')
```

探针位于均匀策略与上限之间。现在把 $\theta$ 固定，把估计器抽取许多次。`tabular_score` 按 :eqref:`eq_softmax_score`，把一个批量的加权得分 $w_t\,(e_{a_t} - \pi_\theta(\cdot \mid s_t))$ 求和，每一项加进它所在状态的那一行。`reinforce_estimate` 用它算出 :eqref:`eq_reinforce` 的一次抽取，做法与 `verifier_step` 相同：每一步按其所属回合的回报加权，再把和除以 $n$。对每一个批量大小 $n$，我们抽取五十个估计，并打印相对于 $\|\nabla_\theta J\|$ 的三个数：一次抽取的均方根误差（root-mean-square error）、这五十次之均值的误差，以及一个无偏估计器会在这个均值里留下的误差，也就是第一个数除以 $\sqrt{50}$：

```{.python .input #policy-gradient-unbiased-and-how-noisy-2}
%%tab pytorch, jax
def tabular_score(obs, act, w, pi):  #@save
    """sum_t w_t (e_{a_t} - pi(.|s_t)), each term added into row s_t: the
    weighted softmax score (eq_softmax_score) of a batch, the shape of pi."""
    u = np.zeros(pi.shape)
    np.add.at(u, obs, w[:, None] * (np.eye(pi.shape[1])[act] - pi[obs]))
    return u

def reinforce_estimate(env, probe, gamma, n, rng):
    """One draw of eq_reinforce at the frozen tabular policy `probe`: each
    step adds its trajectory's return times its score to row s; the sum is
    divided by n."""
    pi = probe.probs(env.observation_space.n, env.action_space.n)
    batch = rollout(env, probe.act, n, rng)
    w = batch.per_step(batch.episode_returns(gamma))
    return tabular_score(batch.obs, batch.act, w, pi).ravel() / n

rng, g = np.random.default_rng(4), g_exact.ravel()
for n in [4, 16, 64]:
    U = np.stack([reinforce_estimate(env, probe, gamma, n, rng)
                  for _ in range(50)])
    zero = int((U == 0).all(axis=1).sum())
    one = np.sqrt(((U - g) ** 2).sum(axis=1).mean()) / np.linalg.norm(g)
    mean = np.linalg.norm(U.mean(axis=0) - g) / np.linalg.norm(g)
    print(f'n={n:>2}: {zero:>2}/50 zero; one draw off by {one:.2f}, the mean '
          f'of 50 by {mean:.2f} (if unbiased: {one / np.sqrt(50):.2f})')
```

在 $n = 4$ 时，一次抽取偏离它所估计的那条梯度的长度三倍以上，而且有的抽取可以是零，因为批量里没有回合到达目标。$n$ 每增到四倍，误差就减半，这正是最小情形的 $1/\sqrt n$ 定律。在每一个 $n$ 上，五十次抽取的均值偏离多少，大约就等于一个无偏估计器应有的偏离，因此这个检验没有发现偏差（bias）；练习 :exref:`ex_policy-gradient-testing-unbiasedness` 把它推到多得多的抽取上，很小的偏差会在那里显出来。

### 平台与收敛（Plateaus and Convergence）
:label:`subsec_pg-nonconcavity`

这个目标对 $\theta$ 不是凹（concave）的。在最小情形里，$J = p$ 已经是 $\theta_1 - \theta_2$ 的逻辑斯谛函数（logistic function），两侧都是平的。在非凹（nonconcave）函数上做梯度上升，一般可以停在一个较差的驻点（stationary point）。表格 softmax 策略则不会：不存在次优的驻点；只要起始分布给每一个状态正概率，步长足够小的精确梯度上升就收敛到一条最优策略 :cite:`Agarwal.Kakade.Lee.ea.2021,Mei.Xiao.Szepesvari.ea.2020`。收敛仍然可以很慢。某个状态上较好的那个动作概率很小时，它的偏好梯度把这个概率当作因子带着，上升就会爬过一座平台；而且存在一些马尔可夫决策过程（Markov decision process, MDP），精确的 softmax 上升所需的步数随状态个数指数增长 :cite:`Li.Wei.Chi.ea.2021`。

固定步长的采样更新又加上第二重风险。几个走运的批量，可以使某个状态上的策略对一个更差的动作近乎确定，此后能够撤销这一选择的梯度非常小，这次运行会在很长一段时间里坚持下去 :cite:`Mei.Dai.Xiao.ea.2021`。在平静湖面上，十二次运行全都停在距上限只有几个百分之几的地方；在湿滑冰面上，同一套做法随随机种子停在不同的水平上，有的远低于最优，练习 :exref:`ex_policy-gradient-softmax-plateaus` 要弄清原因。

现在我们可以只凭策略自己的回合及其奖励来改进策略，不需要模型，不需要专家，也不需要一张价值表。在验证器任务上，同一次更新已经具有语言模型后训练（post-training）的形状：一个回答是一条轨迹，奖励在结束时才到。估计平均是对的，但在探针这条策略上、每个批量四个回合时，一次抽取偏离梯度长度的三倍以上，而每一个失败的回合什么也不贡献。:numref:`sec_baselines` 要问的是，这些噪声里有多少可以去掉，同时又不移动均值。

## 小结

策略梯度方法改进一条参数化策略 $\pi_\theta$，靠的是直接对其期望回报 $J(\theta)$ 做梯度上升。对数导数技巧把 $\nabla_\theta J$ 写成对策略自己的轨迹取平均，被平均的是回报乘以该轨迹的得分；转移核从得分里消失，因此不必有模型，就能从采样的回合估计梯度。REINFORCE 用动作所属回合的回报给每个动作的得分加权，也就是把行为克隆更新里的单位权重换成回报。在验证器任务上，也在平静湖面上，估计平均起来与精确梯度相符；但在湖面上，小批量会偏离梯度长度的好几倍，误差只按 $1/\sqrt n$ 缩小。策略梯度定理表明，动作之前已经收集到的奖励只贡献噪声；每一次更新都需要来自当前策略的一个新批量。

## 练习

1. **依赖于参数的动力学。**
   :numref:`subsec_pg-cancellation` 的推导假设转移
   概率不依赖于 $\theta$。用户看到一件物品越频繁、点击它越少时，推荐系统就违反
   这一假设。
    1. 设动力学为 $P_\theta(s_{t+1} \mid s_t, a_t)$。重做
       $\nabla_\theta \log P(\tau; \theta)$ 的推导，并写出
       不再消失的那一项。智能体要计算它，需要知道
       什么？
    1. 在一步模型里，推荐系统以概率
       $\pi_\theta(1) = \sigma(\theta)$ 展示物品 1，否则展示物品 0，其中 $\sigma$
       是逻辑斯谛函数。被展示的物品 1 以概率
       $1 - \sigma(\theta)$ 被点击，物品 0 从不被点击，一次点击得到
       奖励 $1$。计算 $J(\theta)$ 与 $\mathrm{d}J/\mathrm{d}\theta$。
       把这个导数与 REINFORCE 估计
       :eqref:`eq_reinforce` 的期望比较，后者丢掉了那一项。两种情形下，普通
       梯度上升分别收敛到哪里？
   :exlabel:`ex_policy-gradient-parameter-dependent-dynamics`
1. [code] **稀疏奖励。** 正文的最小情形有一个状态、
   两个动作，动作 1 的奖励为 $1$，动作 2 的奖励为 $0$，并且
   $p = \pi_\theta(1)$；单样本估计的标准差
   是其均值的 $\sqrt{(1-p)/p}$ 倍。在湖面上，对应的量是
   均匀策略的一个回合到达目标的概率 $p_0 \approx 0.014$，
   :numref:`subsec_vi_slippery_ice` 在
   $\gamma = 1$ 处用策略评估算出它。
    1. 没有成功的批量给出的估计为零，于是 `policy_step`
       让零表保持不变，因此策略保持均匀，
       直到第一次成功。直到并包括第一个非零估计在内的
       更新次数服从什么分布，对 16 个回合的批量，
       它的均值是多少？对十二次训练运行的每一次
       记录这个数，并把它与预测以及
       训练曲线开头的平坦段比较。
    1. 证明 $n$ 个独立单样本估计的均值，其
       标准差是其均值的 $\sqrt{(1-p)/(np)}$ 倍。每个批量要放进多少
       回合，才能在 $p = p_0$ 处让标准差等于
       均值？随着训练提高
       成功概率，答案如何变化？
   :exlabel:`ex_policy-gradient-sparse-rewards`
1. [code] **表中的定理。** ● 对表格 softmax 策略，
   把对 $s$ 的折扣访问次数写成 $\rho_\gamma(s) = \sum_{t \geq 0} \gamma^t d^{\pi_\theta}_t(s)$，
   于是在 :eqref:`eq_pg_theorem` 中有
   $d^{\pi_\theta}_\gamma = (1 - \gamma)\rho_\gamma$。
    1. 把 :eqref:`eq_pg_theorem` 的占据形式与
       :eqref:`eq_softmax_score` 合在一起，证明
       $$\frac{\partial J}{\partial \theta_{s,a'}} = \rho_\gamma(s)\, \pi_\theta(a' \mid s) \big( Q^{\pi_\theta}(s,a') - V^{\pi_\theta}(s) \big).$$
    1. 由 :numref:`sec_valueiter` 的
       问题 :exref:`ex_value-iter-linear-system`b，$\rho_\gamma^\top$ 是
       $(I - \gamma P_{\pi_\theta})^{-1}$ 中属于 $s_0$ 的那一行。在
       `probe` 的参数处，用 `mdp.P` 与 `mdp.r` 做线性求解，算出
       $\rho_\gamma$、$V^{\pi_\theta}$ 与 $Q^{\pi_\theta}$，再组装
       这个公式，并把结果
       与 `g_exact` 比较。
    1. 在湿滑冰面上，命令 $a$ 使智能体沿方向 $a$、或沿
       任一垂直方向移动，概率各为 $1/3$。证明
       均匀策略下两张地图诱导同一条链，因此
       $\rho_\gamma$ 与 $V$ 相同，并且湿滑的 $Q(s, a)$
       满足 $Q_\textrm{slip}(s,a) - V(s) =
       -\tfrac{1}{3}\big(Q_\textrm{calm}(s, \bar a) - V(s)\big)$，其中
       $\bar a$ 是与 $a$ 相反的命令。由此得出，$\theta = 0$ 处的精确梯度
       在湿滑冰面上只有三分之一长，并用 `policy_objective` 在两张转移表上检验。
   :exlabel:`ex_policy-gradient-theorem-table`
1. [code] **重用一个批量。** ● 修改 `train_reinforce_tabular`，对每个批量调用
   `policy_step` $k$ 次，不做任何修正，
   $k \in \{1, 2, 5, 20\}$。把收集该批量的
   参数记为 $\theta_\textrm{old}$。
    1. 在平静湖面上记录批量的平均回报，并在
       第 $k$ 步之后，记录该批量上比值
       $\pi_\theta(a_t \mid s_t) / \pi_{\theta_\textrm{old}}(a_t \mid s_t)$ 的均值与最大值；
       `log_prob_np` 对两个策略都能求值。每一个 $k$ 需要多少环境步，
       批量平均回报才会达到 $0.7$，
       这个比值会增长到多大？
    1. 随着 $k$ 增大，这些步趋近固定批量上的代理
       $\sum_t w_t \log \pi_\theta(a_t \mid s_t)$ 的一个极大点，其中
       $w_t$ 是包含步 $t$ 的那个回合的回报。求出极大化的
       表格策略的闭式，并用它解释
       a 部分的结果。
    1. 在湿滑地图上，按最终的 $J(\theta)$ 比较 $k = 1$ 与 $k = 20$
       （`is_slippery=True`），由湿滑的转移表按
       :eqref:`eq_pg_exact_objective` 计算。
       每次运行只要几秒。用 b 部分的闭式
       解释它与平静湖面的差别。
   :exlabel:`ex_policy-gradient-breaking-policy-rule-purpose`
1. [code] **检验无偏性。** ● 正文中五十次抽取的检验
   看不出小于这五十次抽取之噪声的偏差。更锐利的
   检验对 $M$ 个估计取平均：对无偏估计器，平均的误差
   随 $M$ 增大持续缩小，而对有偏的估计器，误差会
   在偏差处走平。
    1. 在 `probe` 的参数处，用 `reinforce_estimate` 在 $n = 1$ 抽取
       $M = 25{,}600$ 个估计。把滑动
       平均相对于 $\|$`g_exact`$\|$ 的误差对 $M$ 画在对数
       坐标轴上。解释这条曲线的斜率。
    1. 换一个重建的环境重复测量，把
       `max_episode_steps` 降到 $20$ 和降到 $10$，并传给
       `reinforce_estimate`，从而使 `rollout` 以
       截断结束一部分回合。每条曲线停在什么水平上？被截断的估计是
       哪一个目标之梯度的无偏估计？
   :exlabel:`ex_policy-gradient-testing-unbiasedness`
1. **Softmax 平台。** ● 考虑单个状态、两个动作，
   奖励为 $1$ 与 $0$，初始偏好为 $\theta = (0, L)$，
   $L > 0$，于是较好的那个动作以概率
   $1/(1 + e^L)$ 起步。这就是 :numref:`subsec_pg-nonconcavity`
   中那座平台的最小形式。
    1. 证明 $J$ 对 $\theta$ 的依赖只经由
       $x = \theta_1 - \theta_2$，即 $J = \sigma(x)$，其中 $\sigma$ 为逻辑斯谛
       函数。由此得出 $J$ 不是凹的。
    1. 证明步长为 $\eta$ 的普通梯度上升，一步
       使 $x$ 增加 $2\eta\, \sigma(x)(1 - \sigma(x))$。把它看成
       一个微分方程，并证明当 $L$ 很大时，从 $x = -L$ 到达
       $\pi_\theta(1) = 1/2$ 大约需要 $e^L / (2\eta)$
       步。
    1. 若喂入同样的精确梯度，且梯度的符号
       保持不变，则 Adam 每一步把每个坐标大约移动
       它的学习率 $\eta$。估计它需要的步数，并在 $L = 10$、$\eta = 0.1$ 处与
       b 部分的答案比较。这一比较对 `Policy.tabular` 里使用 Adam 说明了什么？
    1. [code] 在湿滑地图上，用若干随机种子把 `train_reinforce_tabular`
       运行 1,024 次更新，并用
       :eqref:`eq_pg_exact_objective` 计算最终的 $J(\theta)$。若一次运行最终
       远低于 $V^*(s_0)$，其策略在哪些状态上近乎
       确定，又落在哪些动作上？计算 $\|\nabla_\theta J\|$，
       既在那里，也在均匀的起点。最终的 $\theta$ 是不是
       一个驻点？从它出发，也从 $\theta = 0$ 出发做精确梯度上升，
       并把你看到的与
       b 部分和 c 部分联系起来。
   :exlabel:`ex_policy-gradient-softmax-plateaus`
1. [code] **丢掉的折扣。** ●● 许多实现从 :eqref:`eq_pg_theorem` 的轨迹形式中省去
   因子 $\gamma^t$，
   由此得到的更新场（update field）为

   $$F(\theta) = \mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \Big[ \sum_{t \geq 0} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\ Q^{\pi_\theta}(s_t, a_t) \Big].$$

   :citet:`Nota.Thomas.2020` 证明 $F$ 不必是任何一个
   函数的梯度，并且构造了一个 MDP，其中沿 $F$ 的精确更新
   把策略推向尽可能差的策略。下面各问先在 FrozenLake 上检验
   前一个结论，再构造一个小的 MDP，其中
   沿 $F$ 走一步会降低 $J$，这是后一个结论的起点。
    1. 仿照问题 :exref:`ex_policy-gradient-theorem-table`a，证明
       下式

       $$F_{s,a'}(\theta) = \rho_1(s)\, \pi_\theta(a' \mid s) \big( Q^{\pi_\theta}(s,a') - V^{\pi_\theta}(s) \big),$$

       其中 $\rho_1(s) = \sum_{t \geq 0} \Pr(s_t = s,\ t < T)$ 是回合结束之前
       对 $s$ 的期望访问次数。计算
       $\rho_1$ 时做一次线性求解，把策略的转移矩阵中属于终止状态的那些
       行设为零。
    1. 连续可微梯度场的雅可比（Jacobian）是一个
       Hessian，因而对称。在零表处以及 `probe` 的参数处，用自动
       微分算出雅可比 $DF$，并按
       Frobenius 范数报告 $\|DF - DF^\top\| / \|DF\|$。
       对 $\nabla_\theta J$ 做同样的检验，作为对照。
    1. 在同样的两点测量 $F$ 与 $\nabla_\theta J$ 之间的余弦。
       给出一个实际理由，说明实现为什么仍然接受
       $F$。
    1. 证明对表格 softmax 策略，在每一个 $\theta$ 处都有
       $F(\theta)^\top \nabla_\theta J(\theta) \geq 0$，因此沿
       $F$ 的一小步在 FrozenLake 上从不降低 $J$。然后构造一个小型的回合式
       MDP，其中一个参数控制按顺序访问的两个状态上的
       策略，并给出一个 $\theta$，使得
       $F(\theta)\, \mathrm{d}J/\mathrm{d}\theta < 0$。
   :exlabel:`ex_policy-gradient-discount-that-implementations-drop`

[讨论](https://d2l.discourse.group/t/36798)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §14.7]{.kicker}

策略梯度与 REINFORCE（Policy Gradient and REINFORCE）<br>**softmax 偏好与得分函数 · 对数导数技巧 · 核的抵消 · REINFORCE · 策略梯度定理 · 同策略方差**
:::
:::

::: {.slide title="直接从回合回报学习策略（Learning a Policy Directly from Episode Returns）"}
[动机与心智模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **从克隆的权重到回报的权重：** 行为克隆在专家数据上对 $\frac{1}{N}\sum_t w_t \log \pi_\theta(a_t \mid s_t)$ 做上升，其中 $w_t = 1$；REINFORCE 则用 $\pi_\theta$ 自己去采样，并令 $w_t = R(\tau)$。
- **Williams 的洞察（1992）：** 把每个被采样动作的得分 $\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ 乘以 $R(\tau)$，就得到 $J(\theta) = \mathbb{E}[R(\tau)]$ 的一个无偏随机梯度。
:::

::: {.col .fig .big}
@fig:ch14-rl-cloning-to-reinforce
:::
:::
:::

::: {.slide title="Softmax 偏好与得分函数（Softmax Preferences and the Score Function）"}
[对随机策略求导]{.kicker}

确定性的 $\mathrm{argmax}$ 策略几乎处处梯度为零，并且跳变不连续，因此策略梯度方法参数化一条光滑的随机策略 $\pi_\theta(a \mid s)$：

$$\pi_\theta(a \mid s) = \frac{e^{\theta_{s,a}}}{\sum_{a''} e^{\theta_{s,a''}}}, \qquad \frac{\partial \log \pi_\theta(a \mid s)}{\partial \theta_{s,a'}} = \mathbf{1}(a' = a) - \pi_\theta(a' \mid s)$$

- **得分向量 $\nabla_\theta \log \pi_\theta(a \mid s)$：** 在状态 $s$，梯度是 $\mathbf{e}_a - \pi_\theta(\cdot \mid s)$，也就是把所选动作的偏好抬高 $1 - \pi_\theta(a \mid s)$，并按当前概率的比例压低其余每一个动作的偏好。
- **行和为零：** 因为 $\sum_{a'} (\mathbf{1}(a' = a) - \pi_\theta(a' \mid s)) = 0$，得分与常数的行平移正交。

@!policy-gradient-the-score-function
:::

::: {.slide title="最小情形：奖励稀少意味着高方差（The Smallest Case: Rare Rewards Mean High Variance）"}
[单状态估计器的偏差与方差]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{\partial J}{\partial \theta_1} = \mathbb{E}_{a \sim \pi_\theta}\Big[r(a)\,\frac{\partial \log \pi_\theta(a)}{\partial \theta_1}\Big] = p(1 - p)$$

- **无偏，但尖峰：** 以概率 $p$，动作 $1$ 给出估计 $1 - p$；以概率 $1 - p$，动作 $2$ 给出 $0$。
- **相对标准差 $\sqrt{(1 - p)/p}$：** 在 FrozenLake 上 $p \approx 0.014$ 时，单回合的噪声是真梯度的 $8.4\times$。
:::

::: {.col .fig}
@fig:ch14-rl-rare-reward-variance
:::
:::
:::

::: {.slide title="轨迹概率与对数导数技巧（Trajectory Probabilities and the Log-Derivative Trick）"}
[对期望求导]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(\tau; \theta) = \mu_0(s_0) \prod_{t=0}^{T-1} \pi_\theta(a_t \mid s_t)\,P(s_{t+1} \mid s_t, a_t)$$

- **对数导数技巧（$\nabla_\theta P = P\,\nabla_\theta \log P$）：** 乘以并除以 $P(\tau; \theta)$，把 $\nabla_\theta \sum_\tau P(\tau; \theta)R(\tau)$ 变回一个可以采样的期望 $\mathbb{E}_{\tau \sim P}[R(\tau)\,\nabla_\theta \log P(\tau; \theta)]$。
:::

::: {.col .fig}
@fig:ch14-rl-log-derivative
:::
:::
:::

::: {.slide title="未知的转移核为何消失（Why the Unknown Transition Kernel Drops Out）"}
[无模型的抵消]{.kicker}

对轨迹乘积 $P(\tau; \theta)$ 取对数，就把它变成一个和，其中只有策略的那些项依赖于 $\theta$：

![](../img/mdl-rl-trajectory-chain.svg){.nostretch width=95%}

$$\nabla_\theta \log P(\tau; \theta) = \nabla_\theta\Big[\log \mu_0(s_0) + \sum_{t=0}^{T-1} \log \pi_\theta(a_t \mid s_t) + \sum_{t=0}^{T-1} \log P(s_{t+1} \mid s_t, a_t)\Big] = \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$

- **无模型的梯度估计：** 环境动力学 $P(s_{t+1} \mid s_t, a_t)$ 决定采样到哪些轨迹，但它们对 $\theta$ 的导数恒为零。
:::

::: {.slide title="REINFORCE 估计器与几何直觉（The REINFORCE Estimator and Geometric Intuition）"}
[蒙特卡洛策略梯度]{.kicker}

把 $R(\tau)\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ 在 $n$ 条被采样轨迹 $\tau_1, \ldots, \tau_n$ 上取平均，就得到 Williams 的 **REINFORCE** 估计器：

::: {.cols .vc}
::: {.col}
$$\hat{u} = \frac{1}{n}\sum_{i=1}^n R(\tau_i) \sum_{t=0}^{T_i-1} \nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i)$$

- **一步高斯的图示：** 对 $\pi_\theta(a) = \mathcal{N}(a; \mu, 1)$，得分是 $\partial_\mu \log \pi_\theta(a) = a - \mu$。
- **按奖励加权的拉动：** 每个被采样的动作 $a_i$ 按 $R(a_i)$ 的比例把 $\mu$ 拉向 $a_i$，12 个样本把 $\mu$ 从 $0$ 移到 $0.32$（精确梯度为 $0.52$）。
:::

::: {.col .fig}
![](../img/mdl-rl-score-ascent.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="验证器任务上的 REINFORCE（REINFORCE on the Verifier Task）"}
[一步的语言模型后训练]{.kicker}

在 `VerifierTask`（4 个提示、9 个回答）上，一条轨迹就是单个回答 $y \sim \pi_\theta(\cdot \mid x)$，`verifier_step` 对每个提示把 $K$ 个按奖励加权的得分 $\mathbf{e}_y - \pi_\theta(\cdot \mid x)$ 取平均：

@policy-gradient-the-reinforce-estimator-4

- **灵活的加权接口：** 传入 `weighting = lambda r: r` 就是普通的 REINFORCE；在 §{sec_baselines} 里，传入按组标准化的奖励，同一个函数就变成 GRPO。
:::

::: {.slide title="在验证器任务上验证无偏性（Verifying Unbiasedness on the Verifier Task）"}
[采样估计对照精确的九项梯度]{.kicker}

把 $10{,}000$ 个独立的、$K = 16$ 的组估计，与精确的九项梯度 $\nabla_{\theta_x} J_x = \sum_y \pi_\theta(y \mid x)r(x, y)(\mathbf{e}_y - \pi_\theta(\cdot \mid x))$ 比较，就确认了我们的理论方差公式：

@!policy-gradient-the-reinforce-estimator-5

- **与 $\sqrt{(1-p)/(Kp)}$ 精确相符：** 在 $p \approx 1/8$、$K = 16$ 时，一组估计的相对均方根误差是 $\sqrt{7 / 16} = 0.66$，对 $M$ 个组取平均把误差大约按 $0.66/\sqrt{M}$ 缩小（单独一次平均可以高出大约两倍），并且没有偏差地板。
- **解不出的提示得到零梯度：** 在 `8*8` 与 `9*9` 上（所有候选的 $r = 0$），$100\%$ 的组给出 $\hat{u} = \mathbf{0}$。
:::

::: {.slide title="在 FrozenLake 上实现回合式 REINFORCE（Implementing Episodic REINFORCE on FrozenLake）"}
[回放批量与代理损失的上升]{.kicker}

`train_reinforce_tabular` 把 $n = 16$ 个完整回合收进一个拉平的 `Batch`，用 `batch.per_step(R)` 把每个回合的回报 $R(\tau_i)$ 重复到它的各步上，再调用 `d2l.policy_step`：

@policy-gradient-the-reinforce-estimator-1

- **为什么先用平静的冰面：** 在均匀的起点，湿滑冰面把每个动作的方向控制衰减到 $1/3$，使 $\|\nabla_\theta J\|$ 缩到三分之一，要达到同样的信噪比（signal-to-noise ratio）就需要大 $9\times$ 的批量。
:::

::: {.slide title="训练轨迹与学到的策略网格（Training Trajectories and the Learned Policy Grid）" layout="tight"}
[从平坦的探索到确定的最短路径]{.kicker}

在平静的 FrozenLake 上，把 `Policy.tabular(16, 4)` 的 12 个随机种子训练 256 次更新，呈现出策略梯度学习特有的 S 形曲线：

::: {.cols .vc}
::: {.col}
@!policy-gradient-the-reinforce-estimator-2
:::

::: {.col}
@!policy-gradient-the-reinforce-estimator-3
:::
:::

- **离开最初的平台：** 早期批量大多失败（$\hat{u} = \mathbf{0}$）；一旦某个批量到达目标，Adam 就抬高那 6 个动作，并锁定六步最短路径之一（$\gamma^5 \approx 0.774$）。
:::

::: {.slide title="策略梯度定理（The Policy Gradient Theorem）"}
[因果性与折扣状态占据]{.kicker}

::: {.cols .vc}
::: {.col}
$$\nabla_\theta J(\theta) = \mathbb{E}_\tau\Big[\sum_{t \geq 0} \gamma^t\,\nabla_\theta \log \pi_\theta(a_t \mid s_t)\,Q^{\pi_\theta}(s_t, a_t)\Big]$$

- **因果性抵消：** 过去的奖励 $r_{<t}$ 在 $s_t$ 处已经固定，而 $\mathbb{E}_{a_t}[\nabla_\theta \log \pi_\theta(a_t \mid s_t)] = \mathbf{0}$。
- **状态占据加权：** 在 $s$ 处的更新按 $d_\gamma^{\pi_\theta}(s) = (1-\gamma)\sum_{t \geq 0} \gamma^t \Pr(s_t = s)$ 来缩放。
:::

::: {.col .fig}
@fig:ch14-rl-causality-credit
:::
:::
:::

::: {.slide title="同策略数据采集的样本代价（Sample Cost of On-Policy Data Collection）"}
[为什么 REINFORCE 每一步都要新的回合]{.kicker}

因为期望 $\mathbb{E}_{\tau \sim P(\cdot; \theta)}$ 是在*当前*参数 $\theta$ 下取的，一次参数更新之后，旧的轨迹就过时了：

@!policy-gradient-on-policy-fresh-data-after-every-update

- **同策略的样本税（sample tax）：** 批量回报达到 $0.70$ 的中位数是 $32$ 次更新（$4{,}313$ 步），256 次更新用掉 $\approx 27{,}000$ 步，同一片平静湖面上的异策略 Q 学习则用掉 $\approx 3{,}500$ 步。
:::

::: {.slide title="经由可微线性求解的精确策略梯度（Exact Policy Gradient via Differentiable Linear Solve）"}
[FrozenLake 上的真值参照]{.kicker}

因为 $J(\theta) = V^{\pi_\theta}(s_0) = [(I - \gamma P_{\pi_\theta})^{-1}r_{\pi_\theta}]_{s_0}$ 是 $\theta$ 的光滑有理函数，我们可以穿过 `linalg.solve` 求导，得到精确梯度 $\nabla_\theta J(\theta)$：

@!policy-gradient-unbiased-and-how-noisy-1

- **冻结的探针策略：** 随机种子 3 经过 16 次更新后，探针达到 $J(\theta) = 0.313$（大约在均匀策略的 $0.008$ 与上限 $0.774$ 的正中），用来测量估计器噪声。
:::

::: {.slide title="用精确的梯度 J 测量 REINFORCE 的方差（Measuring REINFORCE Variance Against Exact Grad J）"}
[$1/\sqrt n$ 缩放律]{.kicker}

在冻结的探针上，对批量大小 $n \in \{4, 16, 64\}$ 各抽取 50 个独立的 REINFORCE 批量估计，可以量化原始回报加权的剧烈噪声：

@!policy-gradient-unbiased-and-how-noisy-2

- **$n = 4$ 时将近四倍梯度长度的噪声：** 一次 4 回合的抽取偏离 $\nabla_\theta J$ 达梯度范数的 **$3.85\times$**（而且 $3/50$ 个批量恒为零）；把 $n$ 乘以四，误差大约减半（$3.85 \to 1.78 \to 0.96$），而 50 次抽取的均值与 $\textrm{one}/\sqrt{50}$ 相符，确认偏差为零。
:::

::: {.slide title="非凹、Softmax 平台与锁定（Non-Concavity, Softmax Plateaus, and Locking）"}
[策略梯度的优化地形]{.kicker}

尽管 $J(\theta)$ 对 $\theta$ 非凹（哪怕只有 1 个状态、2 个动作，$J(\theta) = \sigma(\theta_1 - \theta_2)$ 也有平坦的 sigmoid 尾部），表格 softmax 的策略梯度仍有良性的全局几何，只是实践上有几条限制：

- **没有次优驻点（Agarwal 等人，2021；Mei 等人，2020）：** 当处处 $\mu_0(s) > 0$ 时，精确的表格 softmax 梯度上升全局收敛到 $\pi^*$。
- **稀有的最优动作上梯度消失（Li 等人，2021）：** 因为 $\partial_{\theta_{s,a}} J \propto \pi_\theta(a \mid s)$，若最优动作 $a^*$ 当前的概率 $\pi_\theta(a^* \mid s) \ll 1$ 很小，普通随机梯度下降（stochastic gradient descent, SGD）就会爬过一座指数长的平台（Adam 的二阶矩归一化能减轻这一点）。
- **噪声下的过早承诺（Mei 等人，2021）：** 大的噪声步可以把 $\pi_\theta(\cdot \mid s)$ 推到对一个次优动作近乎确定，等到足以把它扳回来的样本出现之前，它已经定住了。
:::

::: {.slide title="概念检查：策略梯度与 REINFORCE（Concept Check: Policy Gradients and REINFORCE）"}
[检查你的理解]{.kicker}

检验你对得分函数、对数导数的抵消以及方差缩放的掌握：

1. **一条走运的轨迹：** 在均匀策略（$\pi_\theta(a \mid s) = 1/4$）下，批量大小 $n = 16$，设 15 个回合掉进坑里（$R = 0$），1 个回合用 6 步到达目标（$R = \gamma^5 \approx 0.774$）。在访问过的 6 个状态上，REINFORCE 的更新向量 $\hat{u}$ 各是什么？
2. **无模型性质：** 转移概率 $P(s_{t+1} \mid s_t, a_t)$ 从 $\nabla_\theta \log P(\tau; \theta)$ 里消失了，它们又从哪里进入 $\nabla_\theta J(\theta)$？
3. **批量大小的缩放：** 在冻结的探针上，$n = 4$ 个回合的批量，相对均方根误差是 $3.85$。每个批量大约需要多少回合，才能把单批量的相对误差降到 $0.50$ 以下？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 只有那一个成功的回合有贡献：在它访问过的 6 个状态上，$\hat{u}_s = \frac{\gamma^5}{16}(\mathbf{e}_{a_t} - \frac{1}{4}\mathbf{1})$，采取的动作上是 $+0.0363$，其余三个动作上是 $-0.0121$。
2. $P(s_{t+1} \mid s_t, a_t)$ 决定采样分布 $P(\tau; \theta)$，期望 $\mathbb{E}_{\tau \sim P(\cdot; \theta)}[\cdots]$ 就是在这个分布上取的，环境模拟器替我们执行这一步。
3. 因为均方根误差按 $1/\sqrt{n}$ 缩放，需要 $n \approx 4 \times (3.85 / 0.50)^2 \approx 4 \times 59.3 \approx 237$ 个回合放进每个批量，这就引出 §{sec_baselines} 里用基线（baseline）来缩减方差。
:::
:::

::: {.slide title="小结：策略梯度的基础（Summary: Policy Gradient Foundations）"}
[要点]{.kicker}

| 概念 | 数学公式 | 作用与实践要点 |
|:--|:--|:--|
| **Softmax 得分函数** | $\nabla_{\theta_s} \log \pi_\theta(a \mid s) = \mathbf{e}_a - \pi_\theta(\cdot \mid s)$ | 零和向量，抬高选中的动作 $a$，压低其余动作 |
| **对数导数技巧** | $\nabla_\theta P(\tau; \theta) = P(\tau; \theta)\,\nabla_\theta \log P(\tau; \theta)$ | 把期望的梯度变成得分的期望 |
| **核的抵消** | $\nabla_\theta \log P(\tau; \theta) = \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ | 把未知动力学 $P(s' \mid s, a)$ 从梯度估计器里消去 |
| **REINFORCE 估计器** | $\hat{u} = \frac{1}{n}\sum_{i=1}^n R(\tau_i)\sum_{t=0}^{T_i-1} \nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i)$ | 无偏的同策略蒙特卡洛（Monte Carlo）梯度；方差高（$O(1/\sqrt{n})$） |
| **策略梯度定理** | $\nabla_\theta J = \mathbb{E}_\tau[\sum_{t \geq 0} \gamma^t \nabla_\theta \log \pi_\theta(a_t \mid s_t) Q^{\pi_\theta}(s_t, a_t)]$ | 证明过去的奖励 $r_{<t}$ 与步 $t$ 得分的期望乘积为零 |
:::

