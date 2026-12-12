# 基线与方差缩减（Baselines and Variance Reduction）
:label:`sec_baselines`

上一节里，我们训练策略（policy）的办法，是按该轨迹（trajectory）的回报（return）成比例地抬高每一个抽到的动作（action）的对数概率（log-probability），

$$\hat{u} = \frac{1}{n} \sum_{i=1}^n R(\tau_i) \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i).$$

平均而言，这个估计就是期望回报 $J(\theta)$ 的梯度（gradient）。单次抽取则不是：每次更新用四个回合（episode），在一个训练到一半的策略上，单次估计偏离梯度长度的三倍以上是常事，而一个没有成功的批量（batch）则完全不产生更新。权重（weight）解释了其中很大一部分。在平静湖面（calm lake）上，每一个回报要么是零，要么是 $\gamma^{T-1}$，因此一个动作要么被忽略，要么得到奖励（reward）。成功回合上的绕路被往上推，失败回合上走进坑里的那一步却从不被往下推。

Williams 在 1992 年引入 REINFORCE 的论文里就看到了这个问题，并在那里提出了补救：在加权之前，从回报里减去一个参照水平，即基线（baseline）:cite:`Williams.1992`。统计学家称之为控制变量（control variate）。减去一个均值已知的量，估计保持原来的均值，方差（variance）却可以下降。本节从一个事实出发：策略自己的动作的得分（score）平均为零。由此算出哪些量可以减去，以及每一个能去掉多少方差，对照精确梯度来衡量。下一章的演员–评论家（actor-critic）方法，以及用来后训练（post-training）语言模型（language model）的基于组的更新，都是这个估计器配上别的基线。

```{.python .input #baselines-setup}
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

```{.python .input #baselines-baselines-advantages-and-variance-reduction-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #baselines-baselines-advantages-and-variance-reduction-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #baselines-baselines-and-variance-reduction-1}
%%tab pytorch, jax
import gymnasium as gym
```

我们仍用平静湖面、$\gamma = 0.95$，以及 :numref:`sec_policygradient` 的 softmax 表。在平静湖面上，每一个动作都明显地影响回报；在湿滑冰面（slippery ice）上，成功多半靠运气，回报对任何一个动作都说明不了什么（在均匀策略（uniform policy）的起点，:numref:`sec_policygradient` 发现，要达到同样的精度，那里的批量大约要大九倍）。每次更新用四个回合，少到足以让方差的差别显出来；每一次训练比较跑二十个随机种子（seed），在最大的步长（step size）上则跑一百个。回合在 200 步处截断。只有卡在循环里的策略才会走那么久，而它的价值接近零，因此截断不会可测地改变任何权重；若没有截断，下面用到的大步长会产生长达数千步的回合。

```{.python .input #baselines-baselines-advantages-and-variance-reduction-2}
%%tab pytorch, jax
gamma, eta_v = 0.95, 0.1               # discount; value-table step size
num_updates, batch_episodes = 150, 4   # small batches, to expose variance
num_seeds = 20                         # twenty seeds per arm
num_seeds_large = 100                  # at the large step size, eta = 16
env = gym.make('FrozenLake-v1', is_slippery=False, max_episode_steps=200)
```

## 零均值恒等式（The Zero-Mean Identity）

本节的每一种方法都改变得分的权重，却必须把均值留在原地。一条恒等式（identity）保证这一点，策略梯度（policy gradient）定理的证明里已经用过它（:numref:`sec_policygradient`）；这里我们对每一个可微策略陈述它。

### 零均值引理（The Zero-Mean Lemma）

对 softmax 表而言，状态（state）$s$ 上动作 $a$ 的得分只有一块非零，位于状态 $s$ 的偏好（preference）处：

$$\frac{\partial \log \pi_\theta(a \mid s)}{\partial \theta_{s,a'}} = \mathbf{1}(a' = a) - \pi_\theta(a' \mid s).$$

对策略在 $s$ 上自己的动作取平均，指示量平均成 $\pi_\theta(a' \mid s)$，并抵消第二项。这一抵消对每一个可微策略都成立。

**引理。** 对每一个状态 $s$，$\ \sum_{a \in \mathcal{A}} \pi_\theta(a \mid s)\ \nabla_\theta \log \pi_\theta(a \mid s) = 0$。

**证明。** $\sum_a \pi_\theta(a \mid s) \nabla_\theta \log \pi_\theta(a \mid s) = \sum_a \nabla_\theta\, \pi_\theta(a \mid s) = \nabla_\theta \sum_a \pi_\theta(a \mid s) = \nabla_\theta 1 = 0.$ $\blacksquare$

用文字来说：在任何一个状态上，抽到的动作的得分均值为零。一个动作得到的概率质量，其余动作就失去。

### 条件恒等式（The Conditional Identity）

有用的推论还要稍强一点。设 $c$ 是智能体站在状态 $s_t$ 时已经确定的任何一个量：轨迹中更早收集到的奖励、一个常数，或者 $s_t$ 本身的函数。在轨迹前缀 $(s_0, a_0, r_0, \ldots, s_t)$ 的条件下，$c$ 是固定的，而动作 $a_t$ 仍然随机；又因为策略只查看 $s_t$，内层期望就是引理所覆盖的那个：

$$
\begin{aligned}
\mathbb{E}\big[ c\ \nabla_\theta \log \pi_\theta(a_t \mid s_t) \big] &= \mathbb{E}\Big[ c\ \underbrace{\mathbb{E}\big[ \nabla_\theta \log \pi_\theta(a_t \mid s_t) \mid s_0, a_0, \ldots, s_t \big]}_{=\,0 \textrm{ by the lemma}} \Big] \\
&= 0.
\end{aligned}
$$

因此，我们可以把 REINFORCE 估计器里的任何一个得分乘上这样一个量，或者从它的权重里减去这样一个量，而不移动平均值。条件说的是前缀：依赖于 $a_t$、或依赖于 $a_t$ 之后任何事情的量，不在覆盖之内。

## 待走回报、基线与控制变量（Reward-to-Go, Baselines, and Control Variates）

这条恒等式许可对步 $t$ 的权重做两种运算：丢掉在 $a_t$ 之前已经固定的项，以及减去一个在 $a_t$ 之前已经固定的量。两者都不移动均值。其中任何一种是否降低方差，是另一个问题。

### 待走回报与因果性（Reward-to-Go and Causality）

在 REINFORCE 估计器里，步 $t$ 的得分乘的是整条轨迹的回报 $R(\tau_i)$，其中包括动作 $a_t^i$ 抽出之前已经收集到的奖励。那些奖励由前缀固定，因此按条件恒等式，它们与步 $t$ 的得分之积均值为零。去掉它们，留下

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \Big[ \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\ \sum_{t'=t}^{T-1} \gamma^{t'} r_{t'} \Big].$$

这就是因果性（causality）：动作能影响未来，不能影响过去。内层求和等于 $\gamma^t \hat{G}_t$，其中

$$\hat{G}_t = \sum_{t'=t}^{T-1} \gamma^{t'-t}\, r_{t'}$$

是从步 $t$ 起的待走回报（reward-to-go），即该回合余下部分的折扣回报。普通估计器把 $T$ 个得分之和乘以一个本身是 $T$ 步之和的回报，因此当每一步都有奖励时，它的方差随回合长度迅速增长；去掉更早的奖励，缩短了乘在每个得分上的那个和。去掉一个均值为零的项，本身并不降低方差，因为被去掉的项可能与留下的部分相关；下面的测量两种结果都会出现。

实现里，包括我们的，还丢掉因子 $\gamma^t$，只用 $\hat{G}_t$ 给步 $t$ 的得分加权：

$$\hat{u} = \frac{1}{n} \sum_{i=1}^n \sum_{t=0}^{T-1} \hat{G}_t^i\ \nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i).$$
:eqlabel:`eq_rtg`

丢掉 $\gamma^t$ 并不为恒等式所许可。它把对一个状态的晚到访问和早到访问算得一样重，因此当 $\gamma < 1$ 时，:eqref:`eq_rtg` 的均值偏离 $\nabla_\theta J$。:citet:`Thomas.2014` 在演员–评论家算法里指出了这一偏差（bias），:citet:`Nota.Thomas.2020` 则证明这个更新根本不是任何一个目标的梯度。在下面研究的策略上，这一偏斜大约是八度（余弦为 $0.991$），均值大约长 $1.4$ 倍（练习 :exref:`ex_baselines-reward-to-go-taken-apart`）。我们保留这一惯例，建立在这个估计器上的方法都共用它，并同时测量两个版本。

每一步的待走回报来自每个回合的一次反向扫描，$\hat{G}_t = r_t + \gamma \hat{G}_{t+1}$，从最后一步之后的零开始。`backward_scan` 对任意向量和因子做这个递推（后面几节用别的因子扫描别的量），扫描对象是 :numref:`sec_policygradient` 的 `Batch.episodes` 所报告的每一个回合；`reward_to_go` 把它用到奖励上，因子为 $\gamma$：

```{.python .input #baselines-reward-to-go-and-causality}
%%tab pytorch, jax
@d2l.add_to_class(d2l.Batch)  #@save
def backward_scan(self, x, factor):
    """y_t = x_t + factor * y_{t+1}, restarted at every episode boundary."""
    y = np.zeros_like(x)
    for ep in self.episodes():
        running = 0.0
        for t in reversed(range(ep.start, ep.stop)):
            running = x[t] + factor * running
            y[t] = running
    return y

@d2l.add_to_class(d2l.Batch)  #@save
def reward_to_go(self, gamma):
    """G_t: the discounted return of the rest of its episode, by one scan."""
    return self.backward_scan(self.rew, gamma)
```

### 基线（Baselines）

第二种运算是减法。任何一个由直到 $s_t$ 的轨迹前缀所确定的量 $b$，无论是常数还是当前状态的函数 $b(s_t)$，都可以从待走回报里减去：

$$\hat{u} = \frac{1}{n} \sum_{i=1}^n \sum_{t=0}^{T-1} \big( \hat{G}_t^i - b(s_t^i) \big)\ \nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i).$$
:eqlabel:`eq_pg_baseline`

这样的 $b$ 称为基线。多出来的项是 $b(s_t)$ 乘以得分，按条件恒等式其均值为零，因此 :eqref:`eq_pg_baseline` 与 :eqref:`eq_rtg` 有相同的均值。

在湖面上，没有一个待走回报是负的，因此没有基线时，抽到的动作从不被往下推。减去一个接近典型待走回报的值，给好于典型的后续以正权重，给差于典型的以后续以负权重。若均值不变，学习怎么会变？通过方差，下一小节计算它。为什么不减去 $Q(s_t, a_t)$ 的一个估计，也就是权重的最佳预测？它依赖于 $a_t$，于是恒等式不再适用，均值会移动（练习 :exref:`ex_baselines-admissible`）。

### 控制变量（Control Variates）

基线减法是蒙特卡洛（Monte Carlo）估计的一种一般方法的实例。设我们想要 $\mathbb{E}[X]$，而每个样本还含有一个相关的量 $Y$，其期望已知。对任意标量 $c$，定义

$$X_c = X - c\, \big( Y - \mathbb{E}[Y] \big).$$
:eqlabel:`eq_control_variate`

由于 $\mathbb{E}[Y-\mathbb{E}[Y]]=0$，对每一个 $c$，估计器 $X_c$ 都与 $X$ 有相同的期望。它的方差是

$$\textrm{Var}(X_c) = \textrm{Var}(X) - 2c\, \textrm{Cov}(X, Y) + c^2\, \textrm{Var}(Y),$$

这是 $c$ 的一个二次式，最小值在

$$c^* = \frac{\textrm{Cov}(X, Y)}{\textrm{Var}(Y)}.$$

把 $c^*$ 代回去，方差留在 $(1 - \mathrm{corr}^2)\, \textrm{Var}(X)$，其中 $\mathrm{corr}$ 是 $X$ 与 $Y$ 的相关（correlation）。强相关允许大幅缩减：在 $\mathrm{corr}=0.9$ 时方差大约降到五分之一，而在 $\mathrm{corr}=0$ 时不变。量 $Y$ 称为 $X$ 的控制变量。

对策略梯度，取 $X = \hat{G}_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)$，$Y = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$。由引理，$\mathbb{E}[Y\mid s_t]=0$，而 $c=b(s_t)$ 就恢复 :eqref:`eq_pg_baseline`：基线是由得分建成的控制变量。最佳系数是 $c^*$，对每个状态分开计算；对向量值的得分，内积代替乘积，给出练习 :exref:`ex_baselines-optimal-constant-baseline` 的最优基线 $b^*$。:citet:`Greensmith.Bartlett.Baxter.2004` 为策略梯度发展了这一分析。

最小的情形显示效应有多大。取 :numref:`fig_rl_score_ascent` 的一步问题：在 $\mu = 0$ 处从正态分布 $\mathcal{N}(a; \mu, 1)$ 抽一个动作 $a$，奖励 $R(a)=0.4+2e^{-(a-2)^2/2}$。期望奖励是 $J = \mathbb{E}[R] = 0.92$，关于 $\mu$ 的得分是 $a - \mu = a$，精确梯度是 $\mathrm{d}J/\mathrm{d}\mu = 0.52$。单样本估计 $R(a)\,a$ 有这个均值，标准差（standard deviation）为 $1.34$，是它所估计的量的两倍半以上。减去平均奖励，$(R(a) - 0.92)\,a$，把标准差降到 $0.69$。最佳常数是 $b^* = \mathbb{E}[R(a)\,a^2] / \mathbb{E}[a^2] = 1.18$，高于平均奖励，因为远离零的动作得分大，而在这里奖励也大；它留下无基线方差的 $1-\mathrm{corr}^2 = 0.23$（:numref:`fig_rl_variance_reduction`）。

![平息得分函数估计器的两种办法。(a) 在多步回合里，动作之前收集到的奖励与它的得分的期望乘积为零，因此只留下待走回报 $\hat G_3$。(b) 在 :numref:`fig_rl_score_ascent` 的一步问题上，减去平均奖励把单样本估计的标准差从 $1.34$ 降到 $0.69$；两幅直方图都在第 1 与第 95 百分位处截断。(c) 方差作为常数基线 $b$ 的函数是一条抛物线，最小处在 $b^* = 1.18$，那里留下 $b = 0$ 处方差的 $0.23$。](../img/mdl-rl-variance-reduction.svg)
:label:`fig_rl_variance_reduction`

### 优势与学到的基线（The Advantage and the Learned Baseline）

在湖面上，一个常数拟合不了每一个状态：紧挨目标的格子，其期望待走回报比起点高得多。自然的、依赖于状态的基线是该状态的价值（value）。由 :numref:`sec_valueiter`，$V^\pi(s) = \sum_a \pi(a \mid s)\, Q^\pi(s, a)$，即策略对其各动作价值（action value）的平均。一个动作的优势（advantage）度量它比这个平均好多少，

$$
A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s), \qquad \mathbb{E}_{a \sim \pi(\cdot \mid s)} \big[ A^\pi(s, a) \big] = 0.
$$
:eqlabel:`eq_advantage`

均值按刚刚陈述的关系为零。正的优势标记一个在 $s$ 上胜过策略平均的动作。由于 $\mathbb{E}[\hat{G}_t \mid s_t, a_t] = Q^{\pi_\theta}(s_t, a_t)$，权重 $\hat G_t - V^{\pi_\theta}(s_t)$ 是所采取动作的优势的一个样本，因此更新抬高那些胜过该状态平均的动作，压低其余的。

我们不知道 $V^{\pi_\theta}$，但可以从同一批批量里估计它。保留一张表 $\hat{V}(s)$，每个批量之后，把每一个访问过的状态的条目移向在那里观察到的待走回报，

$$\hat{V}(s_t) \leftarrow \hat{V}(s_t) + \eta_V \big( \hat{G}_t - \hat{V}(s_t) \big),$$
:eqlabel:`eq_value_baseline`

步长为 $\eta_V$。这就是带基线的 REINFORCE :cite:`Williams.1992`。这张表用蒙特卡洛回报做回归（regression）来拟合，也就是完整回合的待走回报。由 $\hat{V}$ 自己一步之后的预测构成的目标，给出 :numref:`chap_deep_rl` 的演员–评论家方法；当它完全不自举（bootstrap）时，其优势估计退化为 $\hat{G}_t - \hat{V}(s_t)$。

## 中心化、缩放与归一化（Centering, Scaling, and Normalization）

实践者常常把每个批量的权重标准化，或者把一组样本互相比较，而每一次实现都必须决定一个求和损失除以什么。每一种选择要么改变估计器，要么只改变它的尺度，两者很容易混淆。把它们分开，需要一个固定的策略，并且我们知道它的精确梯度。

我们完全按 :numref:`sec_policygradient` 重建 `probe`，用 `d2l.train_reinforce_tabular`，同样是十六次更新、每次十六个回合。它的价值 $J(\theta)=V^{\pi_\theta}(s_0)$ 是 :numref:`sec_valueiter` 中线性系统 $V = r_\pi + \gamma P_\pi V$ 的解的第一项，其中 $P_\pi(s' \mid s) = \sum_a \pi_\theta(a \mid s)\, P(s' \mid s, a)$，$r_\pi(s) = \sum_a \pi_\theta(a \mid s)\, r(s, a)$。`probe.probs` 从探针（probe）读出 $\pi_\theta$，`mdp.policy_value(pi_np)` 在 NumPy 里解这个系统，并返回每一个状态上的 $V^{\pi_\theta}$，也就是精确的状态基线：

```{.python .input #baselines-centering-scaling-and-normalization-1}
%%tab pytorch, jax
mdp = d2l.TabularMDP.from_gym(env, gamma)
probe = d2l.Policy.tabular(16, 4)        # the probe of sec_policygradient
list(d2l.train_reinforce_tabular(probe, env, gamma, 3, num_updates=16))
pi_np = probe.probs(16, 4)
V_pi = mdp.policy_value(pi_np)           # the exact state baseline
```

`exact_gradient` 在探针的偏好表上对 :numref:`sec_policygradient` 的 `d2l.policy_objective` 求导，那是用框架数组写出的同一个系统。它把奖励表 `r` 当作参数，因此稍后也服务于一个改过的奖励：

```{.python .input #baselines-estimator-hygiene}
%%tab pytorch
theta_probe, P = probe.policy.weight.detach(), torch.as_tensor(mdp.P).float()

def exact_gradient(r):
    """grad J at the probe for the rewards r[s, a], flattened."""
    return torch.func.grad(d2l.policy_objective)(
        theta_probe, P, torch.as_tensor(r).float(), gamma).numpy().ravel()

g_exact = exact_gradient(mdp.r)
print(f'J(theta) = {V_pi[0]:.3f}, |grad J| = {np.linalg.norm(g_exact):.3f}')
```

```{.python .input #baselines-estimator-hygiene}
%%tab jax
theta_probe, P = probe.policy.embedding[...], jnp.asarray(mdp.P, jnp.float32)

def exact_gradient(r):
    """grad J at the probe for the rewards r[s, a], flattened."""
    return np.asarray(jax.grad(d2l.policy_objective)(
        theta_probe, P, jnp.asarray(r, jnp.float32), gamma)).ravel()

g_exact = exact_gradient(mdp.r)
print(f'J(theta) = {V_pi[0]:.3f}, |grad J| = {np.linalg.norm(g_exact):.3f}')
```

打印出的 $J(\theta) = 0.313$，对照最好可能的 $\gamma^5 \approx 0.77$，就是探针在 :numref:`sec_policygradient` 里的价值。它的精确梯度是下面每一次测量的参照。

### 批量中心化与方差缩放（Batch Centering versus Variance Scaling）

一种常见变体在每个批量内部把待走回报标准化。收集当前批量里的每一个 $\hat{G}_t^i$，计算它们的均值 $\bar{R}$ 和标准差 $\sigma$，并用

$$\tilde{G}_t^i = \frac{\hat{G}_t^i - \bar{R}}{\sigma + 10^{-8}}$$
:eqlabel:`eq_pg_normalized`

用来代替 $\hat{G}_t^i$，其中常数 $10^{-8}$ 避免除以零。减去 $\bar{R}$ 是一个基线：它改变样本的相对权重，也可以改变估计的方向。因为 $\bar{R}$ 来自同一个批量，它弱依赖于抽到的动作；下一小节对按轨迹的权重计算由此产生的偏差，练习 :exref:`ex_baselines-batch-centering` 则针对这里使用的按步权重。

除以 $\sigma + 10^{-8}$ 把整个批量的估计乘上一个正数，因此在一个批量内部，它起的是随奖励散布而自适应的步长的作用，而不是基线。跨批量时这个因子是随机的，并且与批量相关，因此期望更新也会偏斜；练习 :exref:`ex_baselines-sigma-objective` 算出一个在各提示之间不同的 $\sigma$ 的相关效应。在湖面上 $0\leq\hat{G}_t\leq1$ 意味着 $\sigma\leq1/2$，因此在固定步长下，归一化走出的步至少是中心化的两倍长；下面我们测到大约三倍。`standardize` 实现 :eqref:`eq_pg_normalized`：

```{.python .input #baselines-centering-is-a-baseline-dividing-by-sigma-is-a-step-size-rescaling}
%%tab pytorch, jax
def standardize(x, eps=1e-8):  #@save
    """Center a NumPy batch of weights and divide by its standard deviation
    (NumPy's std, which divides by the batch size)."""
    return (x - x.mean()) / (x.std() + eps)
```

### 留一基线（The Leave-One-Out Baseline）
:label:`subsec_leave_one_out`

批量均值包含了被减去的那个样本。留一（leave-one-out）中心化去掉这种自依赖，把其他轨迹的均值给每一条轨迹当作基线，

$$b_i = \frac{1}{n-1} \sum_{j \neq i} R(\tau_j).$$

各轨迹独立抽取，因此 $b_i$ 与轨迹 $i$ 独立，条件零均值恒等式无需修正即适用：估计器在每一个批量大小上都无偏（unbiased）。它的权重就是用 $\bar{R}$ 做中心化的那些权重，再乘上一个尺度，

$$R_i-b_i=\frac{n}{n-1}(R_i-\bar{R}),$$

因此按轨迹权重的普通中心化把估计器的均值乘以 $(n-1)/n$，在 $n = 2$ 时是一半。我们在一个小到可以枚举的问题上验证这两条陈述：两个状态按顺序访问，每个状态两个动作，奖励来自一张表。`leave_one_out` 计算一个批量的权重 $R_i - b_i$：

```{.python .input #baselines-leave-one-out}
%%tab pytorch, jax
def leave_one_out(R):
    """R_i - b_i, with b_i the mean of the other n - 1 returns: n/(n-1)
    times the centered returns."""
    return (R - R.mean()) * len(R) / (len(R) - 1)
```

下一个单元格从四条可能的轨迹算出精确梯度 `g`，并在全部十六个有序的、大小为二的批量上算出两个估计器的精确均值：

```{.python .input #baselines-the-leave-one-out-baseline-2}
%%tab pytorch, jax
rng = np.random.default_rng(0)
th = rng.standard_normal((2, 2))               # a generic two-state table
pi2 = np.exp(th) / np.exp(th).sum(1, keepdims=True)
r2 = np.array([[0.3, 1.0], [0.6, 0.1]])        # r[s, a]; s0 -> s1 -> done
trajs = [(a0, a1) for a0 in range(2) for a1 in range(2)]
p = np.array([pi2[0, a0] * pi2[1, a1] for a0, a1 in trajs])
R = np.array([r2[0, a0] + r2[1, a1] for a0, a1 in trajs])
S = np.zeros((4, 2, 2))                        # the score of each trajectory
for i, (a0, a1) in enumerate(trajs):
    S[i] = -pi2
    S[i, 0, a0] += 1
    S[i, 1, a1] += 1
g = (p[:, None, None] * R[:, None, None] * S).sum(0)    # exact gradient
u_loo = u_cen = 0.0
for i in range(4):
    for j in range(4):                         # every batch of n = 2
        w, wc = leave_one_out(R[[i, j]]), R[[i, j]] - R[[i, j]].mean()
        u_loo += p[i] * p[j] * (w[0] * S[i] + w[1] * S[j]) / 2
        u_cen += p[i] * p[j] * (wc[0] * S[i] + wc[1] * S[j]) / 2
print(f'E[leave-one-out] equals the exact gradient: {np.allclose(u_loo, g)}')
print(f'E[centered] equals (n-1)/n of it:           {np.allclose(u_cen, g / 2)}')
```

两条恒等式都精确到机器精度。:citet:`Kool.Hoof.Welling.2019` 为每个输入有多个样本的 REINFORCE 提出了留一基线；以 RLOO 之名，它被用来后训练语言模型 :cite:`Ahmadian.Cremer.Galle.ea.2024`：对一个提示采样 $n$ 个回答（response），每个回答的权重是它的奖励减去其余 $n-1$ 个的平均奖励。

### 组即批量（The Group as the Batch）
:label:`subsec_baselines_group`

在湖面上每个回合都从同一格出发，因此一个批量均值适用于全部。:numref:`sec_mdp` 的验证器（verifier）任务不同：四个算术提示（prompt），九个共用的候选回答，验证器对正确答案付 1；参照策略成功的概率是 $0.062$，而任何策略都不能超过 $0.5$，因为有两个提示没有正确候选。每个提示是自己的起始状态，有自己的成功率，因此基线必须按提示计算。:numref:`sec_policygradient` 的 `verifier_step` 对每个提示采样 $K$ 个回答，并用这 $K$ 个奖励的一个函数给每个回答 $y$ 的得分 $\mathbf{e}_y - \pi(\cdot \mid x)$ 加权。对一个提示的 $K$ 个回答，即这一组（group），提供基线。

奖励为 0 和 1 时，用组均值做中心化有简单的形式。若 $K$ 个回答里有 $k$ 个正确，组均值是 $k/K$，于是正确回答得到权重 $1 - k/K$，错误回答得到 $-k/K$。没有基线时，错误回答的权重是零；现在它被往下推，而且策略在该提示上已经成功得越频繁，推得越狠。再除以组的标准差 $\sqrt{\hat p(1 - \hat p)}$，其中 $\hat p = k/K$，两个权重变成

$$+\sqrt{\frac{1-\hat p}{\hat p}} \quad \textrm{and} \quad -\sqrt{\frac{\hat p}{1-\hat p}}.$$

当 $K = 16$ 且有两个正确答案时，每个正确回答大约得到 $+2.65$，每个错误回答大约得到 $-0.38$：困难提示上一次罕见的成功得到很大的推动。一组里每个回答得分相同，全错或全对，就没有什么可比较的，每个回答的权重都是零；:numref:`sec_exploration` 数过这种情况有多常出现。

回答 $j$ 在其组内的标准化权重是

$$\hat{A}_j = \frac{r_j - \bar{R}}{\sigma + 10^{-8}},$$

其中 $\bar{R}$ 与 $\sigma$ 是该组 $K$ 个奖励的均值和标准差。它是 :eqref:`eq_pg_normalized` 的按轨迹形式，提示当作起始状态，组当作批量：标准化的是每个回答的一个奖励，而不是每一步的一个待走回报。它就是组相对策略优化（Group Relative Policy Optimization, GRPO）的权重 :cite:`Shao.Wang.Zhu.ea.2024`，而 `group_step` 就是以 `standardize` 为加权函数的 `verifier_step`：

```{.python .input #baselines-the-leave-one-out-baseline-1}
%%tab pytorch, jax
def group_step(task, theta, K, reward, rng, lr=2.0):  #@save
    """verifier_step with the group-normalized weight (GRPO): the rewards
    of each prompt's K responses, standardized within the group."""
    return d2l.verifier_step(task, theta, K, reward, rng, standardize, lr)
```

组均值包含该回答自己的奖励，因此按留一的计算，期望的组中心化更新是梯度的 $(K-1)/K$ 倍。我们对大小为二的组精确检验这一点，不除以 $\sigma$。这个单元格计算每个回答的得分（`Sv`），每个提示成功概率的精确梯度，即九项和 $\sum_y \pi(y \mid x)\, r(x, y)\, (\mathbf{e}_y - \pi(\cdot \mid x))$（`gv`），以及在所有有序回答对上中心化更新的精确均值（`u`）：

```{.python .input #rl-sequences-the-group-is-the-baseline-3}
%%tab pytorch, jax
task = d2l.VerifierTask()                  # the instance of sec_mdp
K, pi, Rv = 2, task.policy(task.theta_ref), task.R
Sv = np.eye(len(task.resp))[None, :, :] - pi[:, None, :]  # eq_softmax_score
gv = np.einsum('xy,xy,xyv->xv', pi, Rv, Sv)          # the exact gradient
u = np.zeros_like(gv)
for y1, y2 in np.ndindex(len(task.resp), len(task.resp)):  # groups of K = 2
    w = (Rv[:, y1] - Rv[:, y2]) / 2                  # reward minus group mean
    u += (pi[:, y1] * pi[:, y2] * w)[:, None] * (Sv[:, y1] - Sv[:, y2]) / K
print(f'E of the group-centered update is (K-1)/K of the gradient: '
      f'{np.allclose(u, gv * (K - 1) / K)}')
print(f'rescaled by K/(K-1), leave-one-out, it is exact: '
      f'{np.allclose(u * K / (K - 1), gv)}')
```

偏差有多大？在 $K=1$ 时因子为零：组均值等于该回答自己的奖励，每个权重都是零，策略从不移动，尽管它的梯度不是零。对 $K \geq 2$，这个因子只是把步缩小。扫描把预算固定在每个提示 $6{,}400$ 个被打分的回答，因此更小的组走更多步（$K = 2$ 时 $3{,}200$ 步，$K = 32$ 时 $200$ 步）：

```{.python .input #rl-sequences-the-group-is-the-baseline-2}
%%tab pytorch, jax
budget = 6400                    # scored responses per prompt, matched
for K in (1, 2, 4, 8, 32):
    rng, theta = np.random.default_rng(1), task.theta_ref.copy()
    for _ in range(budget // K):
        theta = group_step(task, theta, K, task.verify, rng)
    print(f'K = {K:2d}: success of a sampled response '
          f'{task.success(task.policy(theta)):.3f}')
```

在 $K=1$ 时策略保持参照得分 $0.062$，正如所料；每一个 $K\geq2$ 都在同一预算内到达 $0.5$ 的上限，我们试过的十个随机种子各自如此。组提供了按提示的比较，否则就得由一张学到的价值表来提供。按提示除以 $\sigma$ 还有一个这个实例显示不出来的进一步效应：它改变更新偏向哪些提示（练习 :exref:`ex_baselines-sigma-objective`）。

### 损失的除数（The Loss Divisor）
:label:`subsec_pg_loss_divisor`

:eqref:`eq_rtg` 里的双重求和跑过回合和步，实现必须把它除以某个东西。除以回合数 $n$ 就得到那个式子。除以总步数，把每个批量按它的平均回合长度的倒数重缩放，而这个长度随策略改进而变。把每个回合除以它自己的长度，会重新加权各回合，并可能改变方向。一个固定常数只改变尺度。我们在一个由四个长度不同的回合组成的批量上计算这四种；`agg` 用 :numref:`sec_policygradient` 的 `d2l.tabular_score` 对策略 `pi` 下批量 `b` 的得分求和，每一项乘以它的待走回报再乘以一个按步的因子 `scale`：

```{.python .input #baselines-summing-over-episodes-of-different-lengths}
%%tab pytorch, jax
b = d2l.rollout(env, probe.act, 4, np.random.default_rng(6))
G, T = b.reward_to_go(gamma), np.diff(b.ep_ends, prepend=0)
print(f'episode lengths {T}, successes {int(b.rew.sum())}')

def agg(b, G, pi, scale):  # sum_t scale_t G_t score_t
    return d2l.tabular_score(b.obs, b.act, G * scale, pi).ravel()

grads = {'episodes': agg(b, G, pi_np, np.full(len(b), 1 / len(T))),
         'own length': agg(b, G, pi_np, np.repeat(1 / T, T) / len(T)),
         'total steps': agg(b, G, pi_np, np.full(len(b), 1 / len(b))),
         'a constant': agg(b, G, pi_np, np.full(len(b), 1 / 32))}
for k, u in grads.items():
    cos = u @ grads['episodes'] / (np.linalg.norm(u)
                                   * np.linalg.norm(grads['episodes']))
    print(f'{k:>12}: |grad| = {np.linalg.norm(u):.3f}, '
          f'cos to episodes = {cos:.3f}')
```

四个梯度里有三个互相平行，大小相差一个数量级；按长度的那个版本偏离其余的。:numref:`sec_imitation` 的 `policy_step` 除以总步数，即第三种选择，因此下面的训练循环把它的权重重新缩放，以恢复第一种。语言模型训练面对同样的选择，回答当作回合，词元（token）当作步：GRPO 把每个回答除以它自己的长度，DAPO 除以词元总数 :cite:`Yu.Zhang.Zhu.ea.2025`，Dr. GRPO 除以一个常数，这是唯一一种把每个批量按同一因子重缩放的选择 :cite:`Liu.Chen.Li.ea.2025`。

## 五个估计器的比较（Five Estimators Compared）

现在步 $t$ 的得分有五种加权。哪几种降低方差，降低多少？我们先在一个固定策略上回答，那里精确梯度已知，然后再到训练里。

### 冻结策略上的估计器（Estimators at a Frozen Policy）
:label:`subsec_five_estimators`

五种加权是：

1. **轨迹回报** $R(\tau)$，本节开头给出的无偏 REINFORCE 估计器。
2. **待走回报** $\hat{G}_t$，如 :eqref:`eq_rtg`，丢掉因子 $\gamma^t$。
3. **中心化的**待走回报 $\hat{G}_t - \bar{R}$，$\bar{R}$ 是批量各步上的均值。
4. **归一化的**待走回报 :eqref:`eq_pg_normalized`。
5. **价值基线** $\hat{G}_t - V(s_t)$：在固定策略上用线性求解得到的精确 $V^{\pi_\theta}$，这里我们负担得起；训练中则用 :eqref:`eq_value_baseline` 的学到的表 $\hat{V}$。

第六行是**因果的**，用 $\gamma^t \hat{G}_t$ 给步 $t$ 的得分加权，即因果性论证的无偏估计器；它把丢掉过去的奖励和丢掉 $\gamma^t$ 分开。

保持探针固定，我们抽取 $2{,}000$ 个、每个四个回合的批量，并在每一个上计算每个估计器。`estimate` 用 `d2l.tabular_score` 对一个批量的加权得分求和，再除以回合数，如 :eqref:`eq_rtg`；`discounted` 把每个待走回报乘以 $\gamma^t$，$t$ 从该回合的起点算起；`weightings` 把每个名字映到批量、它的待走回报和一张价值表的函数（`per_step` 把每个回合的回报重复到它的各步上）。`stats` 计算打印出的三列。`|mean|/|grad J|` 和 `cos` 给出估计器均值的尺度和方向：各次抽取的均值的长度相对于 $\nabla_\theta J$，以及二者之间的余弦。列 `noise` 是相对方差，各次抽取的协方差的迹除以它们自己的均值长度的平方。它相对于每个估计器自己的均值来测量，因为归一化权重是中心化权重除以 $\sigma$，一个被重缩放的估计器不该为它的尺度受罚。

```{.python .input #baselines-estimators-at-a-frozen-policy-1}
%%tab pytorch, jax
def estimate(b, w, pi):
    """One draw of the estimator: weighted scores, averaged over episodes."""
    return d2l.tabular_score(b.obs, b.act, w, pi).ravel() / len(b.ep_ends)

def discounted(b, G, gamma):
    """gamma^t G_t: reward-to-go with the factor gamma^t of the gradient kept."""
    t = np.concatenate([np.arange(ep.stop - ep.start) for ep in b.episodes()])
    return gamma ** t * G

weightings = {                   # V: exact V^pi here, the learned table later
    'return': lambda b, G, V: b.per_step(b.episode_returns(gamma)),
    'causal': lambda b, G, V: discounted(b, G, gamma),
    'reward-to-go': lambda b, G, V: G,
    'centered': lambda b, G, V: G - G.mean(),
    'normalized': lambda b, G, V: standardize(G),
    'value baseline': lambda b, G, V: G - V[b.obs]}

def stats(u, g):
    """The scale and direction of the mean of the draws u against g, and
    the variance of the draws relative to their own mean."""
    m = u.mean(axis=0)
    size_m, size_g = np.linalg.norm(m), np.linalg.norm(g)
    return (size_m / size_g, m @ g / (size_m * size_g),
            ((u - m) ** 2).sum(axis=1).mean() / (m @ m))
```

湖面上只有一处奖励，在目标处，因此没有过去的奖励可丢。为了看见因果性起作用，这个单元格用从活格子每走一步收费 $0.1$ 重复测量。每一个被记录的步都是这样的一步，因此从一个批量的每个奖励里减去 $0.1$，就得到新奖励下的同样回合；`costly` 是核相同、奖励被收费的马尔可夫决策过程（Markov decision process, MDP），它提供精确梯度和 $V^\pi$：

```{.python .input #baselines-five-estimators-1}
%%tab pytorch, jax
step_cost = 0.1                  # charged for every move from a live cell
live = ~np.isin(env.unwrapped.desc.ravel(), [b'H', b'G'])
costly = d2l.TabularMDP(mdp.P, mdp.r - step_cost * live[:, None], gamma)
cases = {'lake': (0.0, g_exact, V_pi),
         'step cost': (step_cost, exact_gradient(costly.r),
                       costly.policy_value(pi_np))}
rng = np.random.default_rng(4)
batches = [d2l.rollout(env, probe.act, 4, rng) for _ in range(2000)]
for case, (c, g, V) in cases.items():
    bs = [d2l.Batch(b.obs, b.act, b.rew - c, b.next_obs, b.term, b.ep_ends)
          for b in batches]
    for k, fn in weightings.items():
        u = np.stack([estimate(b, fn(b, b.reward_to_go(gamma), V), pi_np)
                      for b in bs])
        scale, cos, noise = stats(u, g)
        print(f'{case:>9} {k:>14}: |mean|/|grad J| = {scale:.2f}, '
              f'cos = {cos:.3f}, noise = {noise:5.1f}')
```

在湖面上，回报行和因果行每一次抽取都一致：成功回合的末尾只有一个奖励时，$\gamma^t \hat{G}_t = \gamma^{T-1}$ 在每一步都就是回报本身。待走回报与它们的差别只在丢掉的 $\gamma^t$，均值大约长 $1.4$ 倍，余弦略低。一个无偏估计器在 $2{,}000$ 次抽取上平均后，余弦接近 $0.997$，因此那一列显示的是这一偏斜，此外很少。噪声列给出用其他随机种子重复抽取时仍然成立的次序：价值基线最安静，中心化和归一化其次并且彼此一致，回报和待走回报最吵。中心化去掉待走回报噪声的大约 40%，价值基线大约一半。中心化还把均值缩短到待走回报的大约 0.8，接近按轨迹中心化的因子 $(n-1)/n = 3/4$。除以 $\sigma$ 把均值拉长大约三倍，并把噪声留在中心化放它的地方，步长就该如此。

加上每步的收费之后，丢掉过去的奖励在这里把回报的噪声大约砍到三分之一。这并不是必然的。丢掉的项均值为零，但与其余部分相关，而 $\textrm{Var}(X+Y) = \textrm{Var}(X) + \textrm{Var}(Y) + 2\,\textrm{Cov}(X, Y)$ 可以小于 $\textrm{Var}(X)$：每步收费 $0.01$ 时，丢掉它们会使噪声上升大约六分之一（练习 :exref:`ex_baselines-reward-to-go-taken-apart`）。其余各行的次序也属于这个策略；在均匀策略上中心化没有帮助（练习 :exref:`ex_baselines-variance-ordering`）。

### 训练中的步长与方差（Step Size and Variance in Training）

训练把许多步叠在一起，步长就进来了。下面的实验臂（arm）用相同的随机种子，差别只在传给 `policy_step` 的权重。它们用步长 $\eta$ 的普通随机梯度下降（stochastic gradient descent, SGD）更新，因为 Adam 会重缩放每个坐标，从而部分抵消我们正在研究的尺度差别。每一次运行都按 :eqref:`eq_value_baseline` 更新 $\hat{V}$，尽管只有价值基线那一臂使用它。`entropy` 把熵（entropy）$-\sum_a \pi(a \mid s) \log \pi(a \mid s)$ 对一个批量的各状态取平均，单位是奈特（nat），因此每个状态被计数的次数等于智能体访问它的次数：

```{.python .input #baselines-step-size-and-variance-in-training-1}
%%tab pytorch, jax
def entropy(theta, obs):
    """Entropy of pi(.|s) in nats, averaged over the states the batch visited."""
    logp = theta - np.logaddexp.reduce(theta, axis=1, keepdims=True)
    return float(-(np.exp(logp) * logp).sum(axis=1)[obs].mean())
```

`train` 是带 `weightings` 之一和步长 `eta` 的普通 SGD 的 REINFORCE。它的其他参数是环境和本节开头固定的设定。`policy_step` 对一个批量的 $N$ 步取平均，而冻结的那张表对它的 $n$ 个回合取平均；把每个权重乘以 $N/n$ 就把前一种平均变成后一种，因此每一臂运行的是那张表所测量的估计器。没有这个因子，有效步长会是 $\eta\, n/N$，它随回合变短而增长。若把 MDP 当作 `exact` 给出，`train` 就用即将被更新的策略的精确 $V^{\pi_\theta}$ 替换学到的表，在每一次更新之前重新求解，如同冻结策略处那样；我们把这一臂称为精确基线（exact baseline）。每次更新记录该批量的成功率、参数步的长度，以及沿该批量的熵。

:begin_tab:`pytorch`
`table` 把偏好表从策略里复制出来，`d2l.plain_sgd`（:numref:`sec_utils`）用普通 SGD 替换策略的 Adam 优化器，`d2l.run_seeds`（:numref:`sec_utils`）对每个随机种子调用一次 `train` 并叠起结果：
:end_tab:

:begin_tab:`jax`
`train` 一次跑完全部随机种子。每个种子保留自己的随机数生成器、环境和价值表，展开则在种子上循环，因为环境在 Python 里一次只推进一步。更新是一次 JAX 计算：`sgd_step` 是在一张偏好表上用普通 SGD 做的 `policy_step`，`jax.vmap` 把它映到种子的一个前导轴上，因此一次编译后的调用更新每一张表。每个种子抽到的随机数与它单独运行时相同：
:end_tab:

```{.python .input #baselines-five-estimators-2}
%%tab pytorch
def table(ac):
    """The policy's preference table, copied out to numpy."""
    return ac.policy.weight.detach().numpy().copy()
```

```{.python .input #baselines-five-estimators-2}
%%tab jax
def sgd_step(theta, obs, act, w, mask, eta):
    """policy_step by plain SGD on one preference table: a step on
    -(1/N) sum_t w_t log pi(a_t|s_t) over the N real rows of the batch."""
    def loss(theta):
        logp = jax.nn.log_softmax(theta[obs])[jnp.arange(len(act)), act]
        return -(mask * w * logp).sum() / mask.sum()
    return theta - eta * jax.grad(loss)(theta)

# Many independent runs at once: map the step over a leading axis of seeds
sgd_steps = jax.jit(jax.vmap(sgd_step, in_axes=(0, 0, 0, 0, 0, None)))
```

这些辅助函数就位之后，`train` 跑普通 SGD 的 REINFORCE 循环，共 `num_updates` 个批量，把 `weighting(batch, G, V)` 给出的每个按步权重乘以 `len(batch) / batch_episodes`，经由 :eqref:`eq_value_baseline` 更新价值表 `V`（或者在给出 `exact` 时精确求解 $V^\pi$），并记录平均回报、参数步的范数和策略熵：

```{.python .input #baselines-five-estimators-3}
%%tab pytorch
def train(seed, weighting, eta, env, gamma, num_updates, batch_episodes,
          eta_v, exact=None):
    """REINFORCE by plain SGD; the arms differ in one line, the weight. With
    an MDP as `exact`, V is the exact V^pi of the current policy."""
    S, A = env.observation_space.n, env.action_space.n
    rng, V = np.random.default_rng(seed), np.zeros(S, np.float32)
    ac = d2l.Policy.tabular(S, A, seed=seed)
    ac.opt_pi = d2l.plain_sgd(ac.policy, eta)
    env.reset(seed=seed)
    for _ in range(num_updates):
        batch = d2l.rollout(env, ac.act, batch_episodes, rng)
        G, before = batch.reward_to_go(gamma), table(ac)
        if exact is not None:              # V^pi of the policy that acted
            V = exact.policy_value(ac.probs(S, A))
        w = weighting(batch, G, V) * len(batch) / batch_episodes
        d2l.policy_step(ac, batch.obs, batch.act, w)  # sum over steps / n
        for s, g in zip(batch.obs, G):     # eq_value_baseline, every arm
            V[s] += eta_v * (g - V[s])
        yield (float(batch.episode_returns().mean()),
               float(np.linalg.norm(table(ac) - before)),
               entropy(before, batch.obs))
```

```{.python .input #baselines-five-estimators-3}
%%tab jax
def train(seeds, weighting, eta, env, gamma, num_updates, batch_episodes,
          eta_v, exact=None):
    """REINFORCE by plain SGD for all seeds at once; the arms differ in one
    line, the weight. With an MDP as `exact`, V is the exact V^pi of the
    current policy. Returns the curves, of shape (seeds, updates, 3)."""
    S, A = env.observation_space.n, env.action_space.n
    n, size = len(seeds), batch_episodes * env.spec.max_episode_steps
    rngs = [np.random.default_rng(seed) for seed in seeds]
    envs = [gym.make(env.spec) for _ in seeds]
    for e, seed in zip(envs, seeds):
        e.reset(seed=seed)
    theta = np.zeros((n, S, A), np.float32)  # Policy.tabular starts at zero
    Vs = [np.zeros(S, np.float32) for _ in seeds]
    curves = np.zeros((n, num_updates, 3))
    for k in range(num_updates):
        pi = np.exp(theta - theta.max(-1, keepdims=True))
        pi /= pi.sum(-1, keepdims=True)
        obs, act = (np.zeros((n, size), np.int32) for _ in range(2))
        w, mask = (np.zeros((n, size), np.float32) for _ in range(2))
        batches = []
        for i in range(n):                 # padded batches, one row per seed
            batch = d2l.rollout(envs[i], lambda s, rng: int(rng.choice(
                A, p=pi[i, s])), batch_episodes, rngs[i])
            G, N = batch.reward_to_go(gamma), len(batch)
            if exact is not None:          # V^pi of the policy that acted
                Vs[i] = exact.policy_value(pi[i])
            obs[i, :N], act[i, :N], mask[i, :N] = batch.obs, batch.act, 1
            w[i, :N] = weighting(batch, G, Vs[i]) * N / batch_episodes
            batches.append((batch, G))
        new = np.asarray(sgd_steps(theta, obs, act, w, mask, eta))
        for i, (batch, G) in enumerate(batches):
            for s, g in zip(batch.obs, G):  # eq_value_baseline, every arm
                Vs[i][s] += eta_v * (g - Vs[i][s])
            curves[i, k] = (batch.episode_returns().mean(),
                            np.linalg.norm(new[i] - theta[i]),
                            entropy(theta[i], batch.obs))
        theta = new
    return curves
```

各种加权的尺度不同，因此共用的 $\eta$ 让它们走出长度不同的步，而仅仅步长就会改变一次运行学得有多快。把平均步长配齐并不能去掉这一点。一步的长度包含它的噪声，带基线的一臂一旦策略成功，步就会缩短，而不带基线的一臂继续往上推它已经在采取的动作；因此按平均配齐的各臂，在学习过程中仍然走出长度不同的步。干净的检验改为保持期望更新不变。精确的 $V^{\pi_\theta}$ 在批量抽出之前就固定了，学到的 $\hat{V}$ 也是，它只在更早的批量上拟合过。按条件恒等式，待走回报、价值基线和精确基线因此在每一个 $\theta$ 上都有相同的期望更新，在同一个 $\eta$ 上它们的差别只在噪声。我们在 $\eta = 2$ 上跑全部六臂（`shared`），并在 `num_seeds_large` 个种子上以 $\eta = 16$ 再跑这三臂（`large`）。`setup` 收集每一次运行共用的设定，每一臂的运行被叠成形状为（种子，更新，3）的数组：

```{.python .input #baselines-five-estimators-4}
%%tab pytorch
variants = ['return', 'reward-to-go', 'centered', 'normalized',
            'value baseline']
arms = {v: dict(weighting=weightings[v]) for v in variants}
arms['exact baseline'] = dict(weighting=weightings['value baseline'],
                              exact=mdp)
setup = dict(env=env, gamma=gamma, num_updates=num_updates,
             batch_episodes=batch_episodes, eta_v=eta_v)
shared = {v: d2l.run_seeds(train, num_seeds, eta=2.0, **kw, **setup)
          for v, kw in arms.items()}
large = {v: d2l.run_seeds(train, num_seeds_large, eta=16.0, **arms[v],
                          **setup)
         for v in ('reward-to-go', 'value baseline', 'exact baseline')}
```

```{.python .input #baselines-five-estimators-4}
%%tab jax
variants = ['return', 'reward-to-go', 'centered', 'normalized',
            'value baseline']
arms = {v: dict(weighting=weightings[v]) for v in variants}
arms['exact baseline'] = dict(weighting=weightings['value baseline'],
                              exact=mdp)
setup = dict(env=env, gamma=gamma, num_updates=num_updates,
             batch_episodes=batch_episodes, eta_v=eta_v)
shared = {v: train(range(num_seeds), eta=2.0, **kw, **setup)
          for v, kw in arms.items()}
large = {v: train(range(num_seeds_large), eta=16.0, **arms[v], **setup)
         for v in ('reward-to-go', 'value baseline', 'exact baseline')}
```

在 $\eta = 16$ 上三支均值相同的臂的成功率，在十次更新的窗口上平滑，每条带子覆盖各随机种子围绕中位数的四分位距（interquartile range）：

```{.python .input #baselines-five-estimators-5}
%%tab pytorch, jax
d2l.plot_curves({v: r[:, :, 0] for v, r in large.items()}, xlabel='update',
                ylabel='batch success rate', smooth=10, band='iqr')
```

`to90` 找出最近十次更新的成功率第一次达到 90% 的那次更新；容差吸收十分之九的舍入。这个单元格对两种步长打印：各随机种子上的中位数，以及最快和最慢的种子，在 150 次更新内从未达到 90% 的运行数，以及一次运行达到 90% 之前各次更新上的平均步长：

```{.python .input #baselines-five-estimators-6}
%%tab pytorch, jax
def to90(curve):
    """Last update of the first 10-update window whose mean success is 0.9."""
    hit = np.convolve(curve, np.ones(10) / 10, 'valid') >= 0.9 - 1e-9
    return hit.argmax() + 9 if hit.any() else len(curve)

for name, runs in (('eta = 2', shared), ('eta = 16', large)):
    print(name)
    for v, r in runs.items():
        reach = np.array([to90(c) for c in r[:, :, 0]])
        climb = np.mean([c[:t, 1].mean() for c, t in zip(r, reach)])
        print(f'{v:>14}: to 90%: median {np.median(reach):5.1f} '
              f'[{reach.min():3d}, {reach.max():3d}], never '
              f'{(reach == num_updates).sum():2d}, |step| {climb:.2f}')
```

在共用步长上，次序是步长效应。归一化需要的更新最少，大约 30 次，对照 50 到 70 次，但在达到 90% 之前，它的步大约是中心化的三倍长，是待走回报的一倍半以上。中心化大约和普通回报一样快，比它所中心化的那个权重、即待走回报更慢，因为它把步缩小了。三支均值相同的臂在这个步长上分不出来：每一支都需要大约 50 次更新。

在 $\eta = 16$ 上它们分开了。三支都比 $\eta = 2$ 时学得更快，但精确基线得益最多：它的中位数从 50 降到大约 20 次更新，待走回报则从 51 降到大约 35。更大的差别在失败上。大约七次待走回报运行里有一次从未达到 90%，精确基线的运行则一次也没有。几乎每一次这样的运行都停滞了：沿噪声方向的长步使策略在一条循环到时限或掉进坑里的路径上近乎确定，此后每一个回合的回报都是零，每一个权重都是零，策略再也不动。学到的表落在二者之间（中位数 26 次更新，二十次运行里有一次从未达到 90%），因为在这个步长上策略变得比 $\hat{V}$ 跟得上的更快。步长那一列表明，收益并不是更长的步：在达到 90% 之前，精确基线每次更新至多比待走回报多走大约六分之一。更低的方差并不能让小步变得更好，因为许多小步会把噪声平均掉；它使更长的步变得可用（练习 :exref:`ex_baselines-step-size-confound-quantified`）。

在 $\eta = 2$ 上，每一臂最慢的种子需要最快种子的二到六倍更新；在 $\eta = 16$ 上，没有精确基线的运行散得还要更开。因此二十个种子可以重排靠得很近的中位数。在另一项每个臂 200 个种子的实验里，随机抽取其中二十个，待走回报与精确基线在 $\eta = 2$ 上的中位数相差超过六次更新的情况大约七次里有一次；而在 $\eta = 16$ 上，精确基线在 50 次抽取里大约有 49 次中位数更低，但单独一个改道的待走回报种子就可以把二十个种子的中位数移动超过十五次更新。因此 $\eta = 16$ 的各臂跑 100 个种子。我们报告中位数和范围，并在依赖一个结论之前用更多种子检验它 :cite:`Henderson.Islam.Bachman.ea.2018,Agarwal.Schwarzer.Castro.ea.2021`。

沿智能体访问的状态，策略变得有多确定？

```{.python .input #baselines-five-estimators-7}
%%tab pytorch, jax
d2l.plot_curves({v: large[v][:, :, 2] for v in ('reward-to-go',
                                                 'exact baseline')},
                xlabel='update', ylabel='entropy along the batch (nats)',
                reference=np.log(4), smooth=10, band='iqr')
```

在 $\eta = 16$ 上，两臂的中位数都在前 20 到 40 次更新内，从均匀策略的 $\ln 4 \approx 1.39$ 奈特降到沿批量低于 $0.1$ 奈特，待走回报的通常更早。一次停滞的运行和一次成功的运行一样确定，在它重复的路径上接近零奈特。对全部十六个状态取平均会留在 $0.4$ 奈特以上，因为四个坑和目标从不在其中行动，并保持 $\ln 4$。

现在我们可以说哪些权重可以用，每一个去掉多少方差，以及怎样把更好的估计器和更长的步区分开。这里的每一个估计器都索引一张表，十六行偏好和 $\hat{V}$ 的十六个条目。轨道上的一辆小车由四个实数描述，并且从不两次访问同一个状态；:numref:`sec_deeprl` 用网络替换这两张表。

## 小结

策略自己的动作的得分均值为零，它与动作之前已经固定的任何量的乘积也是。这让我们可以丢掉更早的奖励、减去一个基线，而不改变期望梯度。基线是控制变量；状态价值 $V^\pi$ 把权重变成一个采样的优势，在我们测量的策略上去掉了大约一半的噪声。用批量或组的均值把每条轨迹的回报中心化，把期望梯度乘以 $(n-1)/n$，留一把它去掉；逐步中心化则按另一个因子把它缩小。除以散布改变的是步长，而在二元奖励下，GRPO 的组归一化权重把失败往下推；大小为一的组无法学习。共用的步长偏向走出最长步的那种加权。在同一个步长、同一个均值上比较，精确价值基线和待走回报在小步长上学得一样快，而在大步长上基线学得更快，并且不会停滞。

## 练习

1. **可容许的基线。** 条件零均值恒等式允许把智能体站在 $s_t$ 时已经确定的任何量从 $\hat{G}_t$ 里减去。对下面每一个候选，判断在 :eqref:`eq_pg_baseline` 里减去它是否让期望梯度保持不变，并用那个条件说明理由：
    1. 时间指标 $t$；
    1. 步 $t$ 之前收集到的奖励之和 $r_0 + \cdots + r_{t-1}$；
    1. 回合中还剩下的步数 $T - t$；
    1. 下一状态 $s_{t+1}$ 的一个函数；
    1. 一个动作价值估计 $\hat{Q}(s_t, a_t)$。

对最后一个候选，取 $\hat{Q} = Q^{\pi_\theta}$，计算减法之后步 $t$ 的期望贡献。这个结果对依赖于动作的基线说明了什么？
   :exlabel:`ex_baselines-admissible`
1. **最优常数基线。** 固定一个状态 $s$，把抽到的动作的得分写成 $\boldsymbol{\psi} = \nabla_\theta \log \pi_\theta(a \mid s)$，并考虑带常数 $b$ 的单步估计器 $(\hat{G} - b)\, \boldsymbol{\psi}$。它的均值不依赖于 $b$，因此我们用它的协方差的迹来测量噪声，

   $$\mathbb{E}\big[\|(\hat{G} - b)\, \boldsymbol{\psi}\|^2\big] - \big\|\mathbb{E}[\hat{G}\, \boldsymbol{\psi}]\big\|^2.$$

    1. 对 $b$ 最小化这个迹，并证明最小值点是

       $$b^* = \frac{\mathbb{E}\big[\|\boldsymbol{\psi}\|^2\, \hat{G}\big]}{\mathbb{E}\big[\|\boldsymbol{\psi}\|^2\big]}.$$

       证明任何其他的 $b$ 都恰好把 $\mathbb{E}\big[\|\boldsymbol{\psi}\|^2\big]\, (b - b^*)^2$ 加到迹上，并且 $b^*$ 就是 :eqref:`eq_control_variate` 对 $X = \hat{G}\, \boldsymbol{\psi}$、$Y = \boldsymbol{\psi}$ 的系数 $c^*$，只是用内积代替乘积。
    1. 在 :numref:`fig_rl_variance_reduction` 的一步问题里，动作是 $\mu = 0$ 处的 $a \sim \mathcal{N}(\mu, 1)$，因此关于 $\mu$ 的得分是 $a$。对 $R(a) = 0.4 + 2e^{-(a-2)^2/2}$ 计算 $b^*$，并确认 $b^* = 1.18$。标准正态密度与 $e^{-(a-2)^2/2}$ 的乘积正比于另一个正态密度。为什么 $b^*$ 超过 $\mathbb{E}[R] = 0.92$？
   :exlabel:`ex_baselines-optimal-constant-baseline`
1. [code] **批量中心化的偏差。** ● :numref:`subsec_leave_one_out` 从留一恒等式 $R_i - b_i = \frac{n}{n-1}(R_i - \bar{R})$ 得到按轨迹的批量中心化把期望梯度缩小的因子 $(n-1)/n$。那个论证只适用于按轨迹的权重。
    1. 不借助留一基线，直接推导这个因子。把中心化估计写成 $\frac{1}{n}\sum_{i=1}^n \big(R(\tau_i) - \bar{R}\big)\, \mathbf{S}_i$，其中 $\mathbf{S}_i$ 是轨迹 $i$ 的得分之和，$\bar{R}$ 是批量的平均回报，把 $\mathbb{E}[\bar{R}\, \mathbf{S}_i]$ 展开成 $n$ 项，并利用各轨迹的独立性。哪些项的期望非零？
    1. `train` 的中心化臂改为逐步减去批量里全部待走回报的均值。把枚举推广到这种加权。两状态问题的每条轨迹有 $\hat{G}_0 = r_0 + r_1$ 和 $\hat{G}_1 = r_1$，因为枚举不用折扣，而 `S[i]` 的第 $s$ 行是在状态 $s$ 采取的那一步的得分。对 $n \in \{2, 4, 8\}$ 计算期望估计，并用范数之比和余弦把它与 `g` 比较。
    1. 解释这一比较。对两步中的每一步，批量均值内部哪些待走回报与该步得分的期望乘积非零？
   :exlabel:`ex_baselines-batch-centering`
1. **$\sigma$ 归一化的目标。** ● GRPO 把每一组的中心化奖励除以它们的标准差 $\sigma$，:citet:`Liu.Chen.Li.ea.2025` 分析了这一选择。考虑一个二元奖励的提示 $x$，正确回答 $r = 1$，否则 $r = 0$，当前策略在其上以概率 $p_x$ 成功。把组取得足够大，使 $\bar{R}$ 和 $\sigma$ 等于它们的总体值 $p_x$ 和 $\sqrt{p_x (1 - p_x)}$。
    1. 对 $p_x = 0.5$ 和 $p_x = 0.9$ 计算 $\sigma$。除法把第二个提示的更新相对于第一个放大多少倍？
    1. 令 $y$ 表示抽到的回答。证明

       $$\mathbb{E}\big[(r - p_x)\, \nabla_\theta \log \pi_\theta(y \mid x)\big] = \nabla_\theta\, p_x.$$

       由此得出，$\sigma$ 归一化的更新是在上升 $\sum_x h(p_x)$，其中函数 $h$ 满足 $h'(p) = 1/\sqrt{p(1-p)}$，并求出 $h$。
    1. 把 $h$ 与未归一化更新的目标 $\sum_x p_x$ 比较。哪些提示相对于它增加了权重？当训练集里大多数提示要么几乎总是被解出、要么几乎从不被解出时，这是实践者想要的加权吗？
    1. 对有限的 $K$ 个回答的组，当全部 $K$ 个奖励一致时，一个提示不贡献梯度。对 $p_x = 0.9$ 和 $K = 8$ 计算这一事件的概率，并解释它如何限制对 $\sigma$ 很小的提示的放大。
   :exlabel:`ex_baselines-sigma-objective`
1. [code] **跨策略的方差次序。** ● :numref:`subsec_five_estimators` 的冻结策略比较探测一个策略，即十六次更新之后的 `probe`，此时 $J(\theta) = 0.313$。在探针更新 $k \in \{0, 8, 32, 64\}$ 次之后到达的策略上重复它：改变训练 `probe` 的循环的迭代次数，并在抽取 $2{,}000$ 个批量之前重新计算 `theta_probe`、`pi_np`、`g_exact` 和 `V_pi`。
    1. 把五个估计器的噪声对 $k$ 列成表。十六次更新处找到的次序在每一个策略上都成立吗？在哪个策略上中心化不再有帮助，为什么？
    1. 当 $J(\theta)$ 接近它的最大值 $\gamma^5 \approx 0.77$ 时，两个没有基线的估计器表现如何，为什么？
    1. 在 $k = 0$ 处，数一数有多少批量不含成功，并解释这样一个批量对五个估计器各自贡献什么。
   :exlabel:`ex_baselines-variance-ordering`
1. [code] **步长的混杂。** ● 在共用步长上，`train` 的归一化臂用最少的更新达到 90% 的成功，但它走出的步也最长。在 $\sigma > 0$ 的批量上，归一化权重 :eqref:`eq_pg_normalized` 产生的是中心化权重在步长 $\eta / (\sigma + 10^{-8})$ 下的 SGD 更新。
    1. 在归一化臂里按批量记录 $\sigma$，并把各随机种子上 $1/(\sigma + 10^{-8})$ 的中位数对更新指标作图，跳过没有成功的批量。随着策略改进，步长的这个乘数如何变化？若试图把归一化臂的 $\eta$ 除以 $1/(\sigma + 10^{-8})$ 在整次运行上的平均，从而把两臂配齐，这意味着什么？
    1. 在 $\eta \in \{4, 8, 32\}$ 上重复待走回报、价值基线和精确基线的比较，并对每一臂，把达到 90% 的更新数的中位数、以及从未到达的运行所占比例对 $\eta$ 作图。对每一臂，哪个步长最好？解释为什么估计器的噪声下降时，最佳步长会增大。
    1. 改为配齐步长，会给更吵的一臂更小的 $\eta$。为 `shared` 的五臂各选一个步长，使其前 40 次更新上的平均步长大约是 $0.6$，并分别记录每次运行达到 90% 之前和之后的平均步长。哪些臂在学习过程中走出更长的步，为什么在配齐的平均步长上比较仍然把方差和步长混在一起？
   :exlabel:`ex_baselines-step-size-confound-quantified`
1. [code] **最优状态基线。** ●● 练习 :exref:`ex_baselines-optimal-constant-baseline` 推导了一个状态上方差最优的常数基线。逐状态应用，它给出 :citet:`Greensmith.Bartlett.Baxter.2004` 的最优基线函数，该函数最小化单步那一项的方差。本题把它对表格 softmax 策略算出来，并问它何时对回合估计 `estimate` 也是最优的。
    1. 由 softmax 得分证明

       $$\|\nabla_\theta \log \pi_\theta(a \mid s)\|^2 = 1 - 2\pi_\theta(a \mid s) + \sum_{a'} \pi_\theta(a' \mid s)^2.$$

       用 $\mathbb{E}[\hat{G}_t \mid s_t = s, a_t = a] = Q^{\pi_\theta}(s, a)$ 把最优基线 $b^*(s)$ 写成 $\pi_\theta(\cdot \mid s)$ 和 $Q^{\pi_\theta}(s, \cdot)$ 的式子。
    1. 一个回合的估计是它所有步的加权得分之和。证明在表格参数化里，不同状态上两步的得分正交，因此估计的平方范数拆成每步一项，再加上对同一状态多次访问之间的交叉项。在回合的什么条件下，$b^*(s)$ 恰好最小化 `estimate` 的协方差的迹？FrozenLake 满足它吗？
    1. 在 `probe` 处计算 $b^*(s)$，$Q^{\pi_\theta}$ 由 `mdp.backup(V_pi)` 给出，并把加权 `G - b_star[b.obs]` 以 `lambda b, G, V: G - b_star[b.obs]` 加进 :numref:`subsec_five_estimators` 的 `weightings`。把它的噪声与精确基线的噪声比较，分别在 `probe` 处和探针更新 64 次之后的策略处。
    1. 在哪些状态上 $b^*(s)$ 与 $V^{\pi_\theta}(s)$ 差得最多？用权重 $\|\nabla_\theta \log \pi_\theta(a \mid s)\|^2$ 解释，为什么一个近乎确定的状态会把 $b^*(s)$ 拉向它很少被选中的动作的动作价值，并把两条基线之间的差距与问题 :exref:`ex_baselines-optimal-constant-baseline`a 里找到的多余方差联系起来。
   :exlabel:`ex_baselines-optimal-state-baseline`
1. [code] **把待走回报拆开。** ● :eqref:`eq_rtg` 的待走回报权重对轨迹回报做了两处改动：它丢掉每个动作之前收集到的奖励，这是条件恒等式允许的；它丢掉因子 $\gamma^t$，这是不允许的。
    1. 令 $\rho(s) = \mathbb{E}\big[\sum_t \mathbf{1}(s_t = s)\big]$ 为一个回合里对 $s$ 的期望访问次数。如同问题 :exref:`ex_policy-gradient-discount-that-implementations-drop`a，:eqref:`eq_rtg` 的均值是 $\sum_s \rho(s) \sum_a \nabla_\theta \pi_\theta(a \mid s)\, Q^{\pi_\theta}(s, a)$，而策略梯度改为用 $\sum_t \gamma^t \Pr(s_t = s)$ 给状态加权。对哪些 $\gamma$，二者一致？
    1. 在 `probe` 处，在既不是坑也不是目标的十一个格子上求解 $\rho = \mathbf{e}_{s_0} + P_\pi^\top \rho$ 来计算 $\rho$，从 `mdp.backup(V_pi)` 取出 $Q^{\pi_\theta}$，并精确计算 :eqref:`eq_rtg` 的均值。把它与 `g_exact` 的余弦、以及它相对于 `g_exact` 的长度，与冻结策略表里待走回报那一行比较。
    1. 丢掉更早的奖励，是从一个估计 $X + Y$ 里去掉一个均值为零的项 $Y$。证明 $\textrm{Var}(X) < \textrm{Var}(X + Y)$ 恰好当 $\textrm{Var}(Y) + 2\,\textrm{Cov}(X, Y) > 0$。把回报行与因果行的比较改为每步收费 $0.01$ 而不是 $0.1$，并在探针更新 64 次之后到达的策略上再做一次。因果性总是降低噪声吗？用过去奖励与待走回报之间协方差的符号解释每一种情形。
   :exlabel:`ex_baselines-reward-to-go-taken-apart`

[讨论](https://d2l.discourse.group/t/36799)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §14.8]{.kicker}

基线与方差缩减（Baselines and Variance Reduction）<br>**零均值得分恒等式 · 待走回报 · 控制变量基线 · 优势与学到的 $V$ · RLOO 与 GRPO 组归一化**
:::
:::

::: {.slide title="原始回报加权为何噪声太大（Why Raw Return Weighting Is Too Noisy）"}
[动机与心智模型]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{u} = \frac{1}{n}\sum_{i=1}^n R(\tau_i) \sum_{t=0}^{T_i-1} \nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i)$$

- **全有或全无的权重：** 非负回报 $R(\tau) \in \{0, \gamma^{T-1}\}$ 把获胜回合里的无谓绕圈往上推，而走进坑里的致命步得到权重 $0$，从不被往下推。
- **控制变量的办法：** 减去 $b(s_t)$，把高于平均的动作往上推、低于平均的动作往下推，而不改变 $\mathbb{E}[\hat{u}]$。
:::

::: {.col .fig}
@fig:ch14-rl-all-or-nothing
:::
:::
:::

::: {.slide title="零均值得分引理与前缀恒等式（The Zero-Mean Score Lemma and Prefix Identity）"}
[减去基线为何无偏]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}_{a \sim \pi_\theta(\cdot \mid s)}\big[\nabla_\theta \log \pi_\theta(a \mid s)\big] = \nabla_\theta \sum_{a \in \mathcal{A}} \pi_\theta(a \mid s) = \mathbf{0}$$

- **条件前缀恒等式：** 对 $a_t$ 被抽出之前已经确定的任何量 $c(s_{0:t}, a_{0:t-1})$，$\mathbb{E}[c\,\nabla_\theta \log \pi_\theta(a_t \mid s_t)] = \mathbf{0}$。
- **可容许规则：** 任何前缀量都可以减去而不带来偏差；任何依赖于 $a_t$ 或 $s_{t+1}$ 的量都会使期望产生偏差。
:::

::: {.col .fig}
@fig:ch14-rl-prefix-admissibility
:::
:::
:::

::: {.slide title="因果性与待走回报（Causality and Reward-to-Go）"}
[用反向扫描丢掉过去的奖励]{.kicker}

丢掉 $R(\tau)$ 的前缀 $\sum_{t'<t} \gamma^{t'} r_{t'}$（它与步 $t$ 的得分的期望乘积为零），留下**待走回报**：

$$\hat{G}_t = \sum_{t'=t}^{T-1} \gamma^{t'-t}\,r_{t'} = r_t + \gamma\,\hat{G}_{t+1}$$

@baselines-reward-to-go-and-causality

- **实践惯例对照精确的 $\gamma^t\hat{G}_t$：** 大多数实现用 $\hat{G}_t$ 而不是 $\gamma^t\hat{G}_t$ 给步 $t$ 加权（把晚到的访问和早到的访问算得一样重，在我们冻结的探针上把均值偏斜约 $8^\circ$）。
:::

::: {.slide title="作为统计控制变量的基线（Baselines as Statistical Control Variates）"}
[最小化估计器方差]{.kicker}

在 $\mathbb{E}[X]$ 的蒙特卡洛估计里，减去一个零均值的相关变量 $c\,(Y - \mathbb{E}[Y])$，均值不变，而方差降成 $c$ 的一条抛物线：

$$\textrm{Var}\big(X - c(Y - \mathbb{E}[Y])\big) = \textrm{Var}(X) - 2c\,\textrm{Cov}(X, Y) + c^2\,\textrm{Var}(Y)$$

- **最优系数 $c^* = \textrm{Cov}(X, Y)/\textrm{Var}(Y)$：** 把方差砍到 $(1 - \textrm{corr}^2)\,\textrm{Var}(X)$（当 $\textrm{corr} = 0.9$ 时缩小到五分之一）。
- **策略梯度的特例：** 令 $X = \hat{G}_t\nabla_\theta \log \pi_\theta(a_t \mid s_t)$、$Y = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$（其中 $\mathbb{E}[Y \mid s_t] = \mathbf{0}$），就得到依赖于状态的基线估计器：
  $$\hat{u} = \frac{1}{n}\sum_{i=1}^n \sum_{t=0}^{T_i-1} \big(\hat{G}_t^i - b(s_t^i)\big)\,\nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i)$$
:::

::: {.slide title="在一步任务上看出方差缩减（Visualizing Variance Reduction on a 1-Step Task）"}
[因果性与方差抛物线]{.kicker}

在一步高斯问题 $a \sim \mathcal{N}(\mu, 1)$、$\mu = 0$、奖励 $R(a) = 0.4 + 2e^{-(a-2)^2/2}$（$\mathbb{E}[R] = 0.92$，精确梯度 $0.52$）上，减去常数基线 $b$ 会大幅收窄估计器的散布：

![](../img/mdl-rl-variance-reduction.svg){.nostretch width=77%}

- **方差缩小到四分之一以下：** 原始的 $R(a)\,a$ 标准差是 $1.34$；减去平均奖励 $b = 0.92$ 把散布减半到 $0.69$，而按得分加权的最优 $b^* = \mathbb{E}[R(a)a^2]/\mathbb{E}[a^2] = 1.18$ 只留下原来方差的 $23\%$。
:::

::: {.slide title="状态价值与优势函数（State Values and the Advantage Function）"}
[学习一个依赖于状态的基线]{.kicker}

::: {.cols .vc}
::: {.col}
$$A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s), \qquad \mathbb{E}_{a \sim \pi}\big[A^\pi(s, a)\big] = 0$$

- **采样的优势 $\hat{G}_t - V^{\pi_\theta}(s_t)$：** 减去 $V^{\pi_\theta}(s_t)$ 把每个状态中心化到零附近——把 $Q^\pi(s_t, a_t) > V^\pi(s_t)$ 的动作往上推，把更差的动作往下推。
- **在线价值表基线：** 维持 $\hat{V}(s)$，每个批量之后按 $\hat{V}(s_t) \leftarrow \hat{V}(s_t) + \eta_V(\hat{G}_t - \hat{V}(s_t))$ 更新。
:::

::: {.col .fig}
@fig:ch14-rl-advantage-centering
:::
:::
:::

::: {.slide title="批量中心化与标准差缩放（Batch Centering vs. Standard-Deviation Scaling）"}
[把基线减法与步长重缩放分开]{.kicker}

实践者经常把每个批量里的全部待走回报权重标准化为 $\tilde{G}_t^i = (\hat{G}_t^i - \bar{R})/(\sigma + 10^{-8})$：

@baselines-centering-is-a-baseline-dividing-by-sigma-is-a-step-size-rescaling

- **减去 $\bar{R}$ 是基线：** 移动相对权重，使低于平均的轨迹得到负权重（带一个很小的 $(n-1)/n$ 自包含缩小因子）。
- **除以 $\sigma$ 是自适应的步长乘数：** 把整个批量梯度乘以 $1/\sigma$；在 FrozenLake 上 $\hat{G}_t \in [0, 1]$，$\sigma \leq 0.5$，因此除以 $\sigma$ 把 SGD 的步放大约 $3\times$。
:::

::: {.slide title="留一（RLOO）消除中心化偏差（Leave-One-Out (RLOO) Eliminates Centering Bias）"}
[精确无偏的批量中心化]{.kicker}

因为批量均值 $\bar{R} = \frac{1}{n}\sum_{j=1}^n R_j$ 包含轨迹 $i$ 自己的回报 $R_i$，普通中心化把期望梯度缩小 $(n-1)/n$；**留一（RLOO）**（Kool 等人，2019；Ahmadian 等人，2024）用其余 $n-1$ 条轨迹的均值：

$$b_i = \frac{1}{n - 1}\sum_{j \neq i} R(\tau_j), \qquad R_i - b_i = \frac{n}{n - 1}\big(R_i - \bar{R}\big)$$

@!baselines-the-leave-one-out-baseline-2

- **对任何 $n \geq 2$ 都精确无偏：** 独立轨迹 $j \neq i$ 不依赖于 $\tau_i$ 的动作，因此 $\mathbb{E}[b_i \nabla_\theta \log P(\tau_i; \theta)] = \mathbf{0}$ 精确成立。
:::

::: {.slide title="组相对策略优化（Group Relative Policy Optimization (GRPO)）"}
[语言模型的无评论家基线]{.kicker}

在大语言模型（large language model, LLM）的后训练里，每个提示 $x$ 有自己的难度 $p_x$，因此 **GRPO**（Shao 等人，2024）对提示 $x$ 采样一组 $K$ 个回答，并用该组自己的均值和散布作为基线：

$$\hat{A}_j = \frac{r(x, y_j) - \bar{R}_x}{\sigma_x + 10^{-8}}, \qquad \text{binary rewards } (k \text{ of } K \text{ right}): \quad +\sqrt{\frac{1-\hat{p}}{\hat{p}}} \;\;\text{vs.}\;\; -\sqrt{\frac{\hat{p}}{1-\hat{p}}}$$

@!rl-sequences-the-group-is-the-baseline-2

- **为什么 $K = 1$ 永远学不会、而 $K \geq 2$ 能碰到上限：** 在 $K = 1$ 时，$r_1 - \bar{R}_x = 0$ 恒成立；对任何 $K \geq 2$，组中心化把错误回答往下推（$-k/K$）、把正确回答往上推（$1 - k/K$），无需价值网络就能到达 $0.500$ 的上限。
:::

::: {.slide title="损失的除数如何影响方向和尺度（How the Loss Divisor Affects Direction and Scale）"}
[回合、总步数与按回合长度]{.kicker}

当把加权得分在长度 $T_i$ 各不相同的回合上求和时（总步数 $N = \sum_{i=1}^n T_i$），四种常见除数表现不同：

@!baselines-summing-over-episodes-of-different-lengths

- **三个平行，一个偏斜：** 除以回合数 $n$、总步数 $N$（DAPO），或一个固定常数（Dr. GRPO），得到的梯度互相平行（`cos = 1.000`），差别只在尺度；而把每个回合除以它自己的长度 $T_i$（GRPO）会重新加权短回合与长回合，并使方向偏斜（`cos = 0.937`）。
:::

::: {.slide title="在冻结策略上给六个估计器做基准（Benchmarking Six Estimators at a Frozen Policy）" layout="tall-output"}
[尺度、方向与相对方差]{.kicker}

在我们冻结的探针上评估 $2{,}000$ 个四回合批量（$J = 0.313$，精确的 $\nabla_\theta J$ 和 $V^{\pi_\theta}$ 由线性求解已知），比较偏差和相对噪声 $\textrm{tr}(\textrm{Cov})/\|\textrm{mean}\|^2$：

@!baselines-five-estimators-1
:::

::: {.slide title="解读冻结策略的方差表（Interpreting the Frozen-Policy Variance Table）"}
[什么去掉噪声，以及因果性何时有帮助]{.kicker}

::: {.cols .vc}
::: {.col}
- **状态价值基线最安静：** 减去 $V^{\pi_\theta}(s_t)$ 把相对噪声砍到一半以下（从大约 $12$ 到 $6$ 以下），同时保持均值尺度（$1.38$）和方向（`cos = 0.990`）。
- **中心化对照归一化：** 批量中心化以 $(n-1)/n$ 的缩小把噪声砍掉约 $40\%$；除以 $\sigma$ 让相对噪声不变（$7.5$），同时把步长变成三倍（$3.28$）。
- **丢掉过去的奖励：** 每步收费 $-0.1$ 时，因果性把噪声砍到三分之一以下（$19.5 \to 5.8$）。
:::

::: {.col .fig .big}
@fig:ch14-rl-variance-mechanisms
:::
:::
:::

::: {.slide title="在训练中把步长和方差拆开（Disentangling Step Size from Variance in Training）" layout="tall-output"}
[共用的小步长对照大步长]{.kicker}

在普通 SGD 下比较全部六个估计器，$\eta = 2$（20 个种子），对照三个均值相同的估计器在 $\eta = 16$（100 个种子），暴露步长的混杂：

@!baselines-five-estimators-6

- **在 $\eta = 2$ 上，归一化纯粹靠走出 $3\times$ 更长的步取胜：** 归一化以中位数 $32.0$ 次更新达到 $90\%$ 的成功，因为它的步范数是 $0.93$，对照中心化的 $0.32$ 和待走回报的 $0.53$。
:::

::: {.slide title="更低的方差打开更大、更稳的步长（Lower Variance Unlocks Larger, Stable Step Sizes）"}
[为什么价值基线在 eta = 16 时胜出]{.kicker}

在 $\eta = 16$ 上让 `reward-to-go`、`value baseline`（学到的 $\hat{V}$）和 `exact baseline`（$V^{\pi_\theta}$）的期望更新向量保持相同，可以看出方差缩减实际买到了什么：

::: {.cols .vc}
::: {.col}
- **更快收敛且不停滞：** 在 $\eta = 16$ 上，`exact baseline` 以中位数**大约 $20$ 次更新、$0/100$ 次停滞运行**达到 $90\%$ 的成功。
- **没有基线时的灾难性停滞：** `reward-to-go` **大约七次运行里有一次**达不到 $90\%$，因为一个有噪声的大步把策略锁进一个零回报的循环，此后所有权重都是 $0$。
:::

::: {.col .fig}
@!baselines-five-estimators-5
:::
:::
:::

::: {.slide title="大步长下的策略熵坍缩（Policy Entropy Collapse Under Large Step Sizes）"}
[用批量上的熵诊断停滞的运行]{.kicker}

跟踪沿访问状态平均的香农熵 $\mathcal{H}(\pi_\theta(\cdot \mid s)) = -\sum_a \pi_\theta(a \mid s)\log\pi_\theta(a \mid s)$，可以看出大步多快使策略变得确定：

::: {.cols .vc}
::: {.col}
- **从均匀（$\ln 4 \approx 1.39$ 奈特）到确定（$< 0.1$ 奈特）：** 在 $\eta = 16$ 的 20 到 40 次更新内，两臂都坍缩到一条近乎确定的轨迹上。
- **为什么停滞的运行永不恢复：** 一次停滞的 `reward-to-go` 运行和一次获胜的运行一样确定（$\approx 0$ 奈特）——以零熵和零梯度重复一条走进坑里的循环。
:::

::: {.col .fig}
@!baselines-five-estimators-7
:::
:::
:::

::: {.slide title="概念检查：基线与方差缩减（Concept Check: Baselines and Variance Reduction）"}
[检查你的理解]{.kicker}

检验你对可容许基线、RLOO 和步长混杂的理解：

1. **可容许的基线：** 下面哪些可以从步 $t$ 的 $\hat{G}_t$ 里减去而不使期望梯度产生偏差：(a) 步指标 $t$，(b) 剩余回合长度 $T - t$，还是 (c) 动作价值估计 $\hat{Q}(s_t, a_t)$？
2. **中心化对照 RLOO：** 在 $n = 4$ 个回合的批量里，一个到达目标（$R_1 = 0.77$），三个掉进坑里（$R_2 = R_3 = R_4 = 0$），批量中心化（$R_i - \bar{R}$）和 RLOO（$R_i - b_i$）分别给获胜和失败的回合什么权重？
3. **评价归一化：** 在 $\eta = 2$ 上，为什么不能仅仅因为 `normalized` 用更少的更新达到 $90\%$ 的成功，就断定它是比 `value baseline` 方差更低的梯度估计器？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 只有 **(a) 步指标 $t$** 可容许，因为它在 $a_t$ 被抽出之前已经确定；$T - t$ 和 $\hat{Q}(s_t, a_t)$ 都依赖于抽到的动作 $a_t$，并使期望产生偏差。
2. 由于 $\bar{R} = 0.77/4 = 0.1925$，批量中心化给获胜 $+0.5775$，给每个失败 $-0.1925$；RLOO 把这些乘以 $\frac{n}{n-1} = \frac{4}{3}$，给获胜 $0.77 - 0 = +0.77$，给每个失败 $0 - 0.77/3 = -0.2567$。
3. 除以 $\sigma \leq 0.5$ 把有效的 SGD 学习率（learning rate）乘以约 $3\times$；在冻结的探针上，`normalized` 的相对噪声（$7.5$）实际上高于 `value baseline`（$5.7$）。
:::
:::

::: {.slide title="小结：策略梯度的方差缩减（Summary: Policy-Gradient Variance Reduction）"}
[要点]{.kicker}

| 估计器 / 技术 | 加权公式 $w_t^i$ | 期望与方差的性质 |
|:--|:--|:--|
| **轨迹回报** | $R(\tau_i) = \sum_{t'=0}^{T_i-1} \gamma^{t'} r_{t'}^i$ | 无偏（$\nabla_\theta J$）；整条轨迹上方差最高 |
| **因果待走回报** | $\gamma^t \hat{G}_t^i$，其中 $\hat{G}_t^i = \sum_{t' \geq t} \gamma^{t'-t} r_{t'}^i$ | 无偏（$\nabla_\theta J$）；经由零均值引理丢掉过去的奖励 $r_{<t}$ |
| **状态价值基线** | $\hat{G}_t^i - V(s_t^i)$（采样的优势 $A_t^i$） | 保持期望；在湖面上把相对方差砍掉约 $50\%$ |
| **留一（RLOO）** | $R(\tau_i) - \frac{1}{n-1}\sum_{j \neq i} R(\tau_j) = \frac{n}{n-1}(R_i - \bar{R})$ | 无偏的批量/组中心化，没有 $(n-1)/n$ 缩小因子 |
| **GRPO 组权重** | 在 $K \geq 2$ 次抽取上 $(r(x, y_j) - \bar{R}_x)/(\sigma_x + \varepsilon)$ | 无评论家的按提示基线，加上自适应的 $\sigma_x^{-1}$ 步长缩放 |
:::

