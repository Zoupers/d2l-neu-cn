# 信任域与近端策略优化（Trust Regions and Proximal Policy Optimization）
:label:`sec_ppo`

:numref:`sec_deeprl` 与 :numref:`sec_actorcritic` 的智能体（agent）收集八个回合（episode），走一步梯度（gradient），然后把这一批（batch）丢掉。一旦智能体把杆平衡得好，这八个回合就是四千步经验（experience），而全部经验只为一次更新（update）提供信息。这一步也没有防护。没有什么能阻止一次很大的更新把策略（policy）移动很长一段，而下一批就由那次更新所产生的策略来收集。我们能不能在同一批上走好几步，这些步又可以走多远？

答案从关于参数（parameter）的一个事实开始。参数同样的改变，可以让策略的行为几乎不变，也可以让它彻底改变，这取决于它从哪里出发，所以参数空间（parameter space）里的步长（step size）并不控制真正要紧的量，即行为的改变。2015 年，John Schulman 及其同事把这个改变本身变成要控制的对象。信任域策略优化（Trust Region Policy Optimization, TRPO）在访问过的状态（state）上，给旧的与新的动作（action）分布（distribution）之间的散度（divergence）加上界，所依据的定理说明这样一步能保证多少改进 :cite:`Schulman.Levine.Abbeel.ea.2015`。两年后，近端策略优化（Proximal Policy Optimization, PPO）用一个任何梯度优化器（optimizer）都能运行的裁剪目标（clipped objective）取代了这个约束（constraint） :cite:`Schulman.Wolski.Dhariwal.ea.2017`。PPO 成了默认的策略梯度（policy gradient）方法，从仿真机器人一直到依据人类反馈对语言模型（language model）做微调（fine-tuning），都是如此 :cite:`ouyang2022training`。

本节把两者都建立起来。一个两动作的策略说明，为什么参数距离是错误的量。随后，测度更换（change of measure）让旧策略收集的一批数据去评估新策略：评估是精确的，但方差（variance）随回合长度增长；每步只保留一个比率（ratio），复用才负担得起。一条短引理（lemma）说明这个近似漏掉了什么；TRPO 给误差加上界，PPO 则把它裁剪掉。然后我们在 CartPole 上测量：复用省下多少环境步，没有裁剪会出什么错，以及策略在训练（training）时该看哪些数。

```{.python .input #ppo-setup}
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

```{.python .input #ppo-trust-regions-and-proximal-policy-optimization-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #ppo-trust-regions-and-proximal-policy-optimization-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #ppo-trust-regions-and-proximal-policy-optimization-2}
%%tab pytorch, jax
import gymnasium as gym
```

```{.python .input #ppo-trust-regions-and-proximal-policy-optimization-3}
%%tab pytorch
torch.set_num_threads(1)
```

:begin_tab:`pytorch`
`torch.set_num_threads(1)` 让 PyTorch 不要把这些网络（network）里的小矩阵乘积摊到很多核上，那样只会把它们拖慢。
:end_tab:

## 参数空间与策略空间（Parameter Space versus Policy Space）

既然更新的是策略的参数，就该问一次参数更新对策略本身做了什么。一族只有单个参数 $\theta$、两个动作的策略可以回答；这个例子来自 Joshua Achiam 关于策略优化的讲义 :cite:`Achiam.2017`。令

$$\pi_\theta(a) = \begin{cases} \sigma(\theta) & a = 1 \\ 1 - \sigma(\theta) & a = 2, \end{cases} \qquad \textrm{where } \sigma(\theta) = \frac{1}{1 + e^{-\theta}}.$$

取两次同样大小的参数更新，$\Delta\theta = 2$，从两个不同的起点出发：

$$
\begin{aligned}
\pi_{\theta=0}(a{=}1) &= \sigma(0) = 0.50 \ \xrightarrow{\ \Delta\theta = 2\ }\ \sigma(2) = 0.88, \\
\pi_{\theta=6}(a{=}1) &= \sigma(6) = 0.9975 \ \xrightarrow{\ \Delta\theta = 2\ }\ \sigma(8) = 0.9997.
\end{aligned}
$$

第一次更新把智能体从对两个动作无所谓，推进到对其中一个的强烈偏好。第二次所改变的，观察这个智能体的人察觉不到。从参数到策略这一映射的斜率说明了原因：$\sigma'(\theta)=\sigma(\theta)(1-\sigma(\theta))$ 在 $\theta=0$ 处是 $0.25$，在 $\theta=6$ 处大约是 $0.0025$。:numref:`fig_rl-policy-vs-parameter` 把两次更新都画了出来。

![同样大小的两次参数更新，$\Delta\theta = 2$。左：映射 $\pi_\theta(a{=}1) = \sigma(\theta)$，以及两次更新和它们起点处的斜率。右：每次更新前后的两个动作分布。](../img/mdl-rl-policy-vs-parameter.svg)
:label:`fig_rl-policy-vs-parameter`

这个差别让同策略（on-policy）训练变得脆弱。$\theta=0$ 附近一次很大的噪声更新，可以把策略推进饱和（saturation）。在那里，经常被选中的动作的得分（score）几乎为零，$\nabla_\theta \log \pi_\theta(a{=}1) = 1 - \sigma(\theta) \approx 0.0025$（$\theta = 6$），而另一个动作的得分接近 $-1$，但每四百步才被采样一次。此后的同策略批量所携带的证据就太少，不足以把这次更新扳回来。限制参数步的欧几里得（Euclidean）长度并不能防止这一点，因为同样的长度在 $\theta = 6$ 处无害，在 $\theta = 0$ 处却很剧烈。

因此，一次更新应当限制的是策略之间的距离，而不是参数之间的距离。在这样的限制之内，优化器可以在策略改变很小的地方走很长的参数步，而且，我们将会看到，它可以在同一批上走好几步。

## 重要性采样（Importance Sampling）

### 测度更换（The Change of Measure）

自 :numref:`sec_policygradient` 以来，每一个估计器（estimator）用的都是从当前策略采样的轨迹（trajectory），所以一批数据在一步梯度之后就没用了。反过来假设这批数据是由更早的策略 $\pi_{\theta_{\textrm{old}}}$ 收集的。它还能告诉我们更新后的策略 $\pi_\theta$ 做得怎样吗？

重要性采样给出一个精确的答案。对轨迹的任意函数 $f$，

$$
\begin{aligned}
\mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \big[ f(\tau) \big] &= \sum_\tau P(\tau; \theta)\, f(\tau) = \sum_\tau P(\tau; \theta_{\textrm{old}})\ \frac{P(\tau; \theta)}{P(\tau; \theta_{\textrm{old}})}\, f(\tau) \\
&= \mathbb{E}_{\tau \sim P(\cdot;\, \theta_{\textrm{old}})} \Big[ \frac{P(\tau; \theta)}{P(\tau; \theta_{\textrm{old}})}\, f(\tau) \Big],
\end{aligned}
$$
:eqlabel:`eq_change_of_measure`

只要新策略所能产生的每一条轨迹在旧策略下都有正概率，上式就成立。softmax 策略满足这个条件，因为它们从不把某个动作的概率赋成零。取 $f = R$，即回报（return），这个恒等式把目标改写成*旧*策略下的期望（expectation）：

$$J(\theta) = \mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \big[ R(\tau) \big] = \mathbb{E}_{\tau \sim P(\cdot;\, \theta_{\textrm{old}})} \Big[ \frac{P(\tau; \theta)}{P(\tau; \theta_{\textrm{old}})}\, R(\tau) \Big].$$
:eqlabel:`eq_offpolicy_objective`

因此，来自旧策略的数据，每条轨迹按其似然比（likelihood ratio）加权，可以无偏（unbiased）地估计新策略的回报。一条轨迹的概率（probability）是起始状态的概率、策略的动作概率以及环境转移（transition）概率的乘积，如 :numref:`sec_policygradient`。在这个比里，除了策略之外一切都消去，所以这个权重不需要环境的模型（model）：

$$\frac{P(\tau; \theta)}{P(\tau; \theta_{\textrm{old}})} = \prod_{t=0}^{T-1} \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\textrm{old}}}(a_t \mid s_t)}.$$
:eqlabel:`eq_traj_ratio`

### 爆炸的乘积（The Exploding Product）

这个估计器是无偏的，但它的方差随回合的长度增长。考虑一个忽略状态的策略，用 $\pi_{\theta_{\textrm{old}}} = (0.5, 0.5)$ 收集数据，并在 $\pi_\theta = (0.6, 0.4)$ 处评估。:eqref:`eq_traj_ratio` 的每个因子以相等概率取 $1.2$ 或 $0.8$，所以它的均值是 $1$，均方是 $(1.44 + 0.64)/2 = 1.04$。不同步的因子相互独立，所以 $T$ 步回合的轨迹权重 $W_T$ 均值为 $1$，方差为

$$\textrm{Var}[W_T] = 1.04^T - 1,$$

$T = 10$ 时大约是 $0.5$，$T = 100$ 时大约是 $50$，CartPole 的 $500$ 步则大约是 $3 \times 10^8$。一个在每个决策上与数据的策略相差十个百分点的策略，因此无法用完整的 CartPole 回合来评估：少数几条权重很大的轨迹就决定了估计。

### 逐步替代（The Per-Step Surrogate）

第 $t$ 步的奖励（reward）只依赖于直到第 $t$ 步所采取的动作，所以对这份奖励的精确修正只需要比率 $\rho_0 \cdots \rho_t$，其中

$$\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\textrm{old}}}(a_t \mid s_t)}.$$

较早比率的乘积 $\rho_0 \cdots \rho_{t-1}$ 修正的是状态：它把旧策略下 $s_t$ 的分布变成新策略的。丢掉它，只为 $s_t$ 处的动作保留 $\rho_t$，得到的权重其方差不再随 $t$ 增长。这一个近似，是在旧策略的状态上评估新策略的动作。以轨迹 $i$ 第 $t$ 步的优势（advantage）估计 $\hat{A}_t^i$，得到的*替代目标*（surrogate objective）对 $n$ 条轨迹的一批里全部 $N = \sum_i T_i$ 步取平均：

$$\hat{L}(\theta) = \frac{1}{N} \sum_{i=1}^n \sum_{t=0}^{T_i-1} \rho_t^i(\theta)\ \hat{A}_t^i.$$
:eqlabel:`eq_surrogate`

按步而不是按轨迹取平均，这是代码所计算的，它也使下面的散度约束成为状态上的均值。在 $\theta = \theta_{\textrm{old}}$ 处，每个比率都等于一，且 $\nabla_\theta \rho_t = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$，所以 $\hat{L}$ 在那里的梯度与 :numref:`sec_baselines` 的估计器指向同一方向：每个得分按其优势加权，因子 $\gamma^t$ 被丢掉，此后的每一个实现都是这样做的。优势被标准化（standardize）到均值为零时，$\hat{L}(\theta_{\textrm{old}}) = 0$ 严格成立。一离开 $\theta_{\textrm{old}}$，替代目标就没那么准确，下一个问题是它能被信任多远。

## 信任域（Trust Regions）

### 性能差引理（The Performance Difference Lemma）

替代目标在旧策略的状态上评估新策略的动作。为了看出这个替换改变了什么，我们把两个回报精确地比较。把旧策略的优势写成 $A^{\textrm{old}}(s,a)=Q^{\pi_{\theta_{\textrm{old}}}}(s,a)-V^{\pi_{\theta_{\textrm{old}}}}(s)$：在 $s$ 处，动作 $a$ 比旧策略的平均好多少，而此后仍由旧策略来行动。下面的引理对结束于终止（terminal）状态的回合成立，也对 $\gamma < 1$ 的持续任务（continuing task）成立。我们的 CartPole 运行在 500 步的时限处自举（bootstrap），如 :numref:`sec_deeprl`，所以它们所优化的目标是持续的那一个。

**命题**（性能差引理，:citet:`Kakade.Langford.2002`）。

$$
J(\theta) - J(\theta_{\textrm{old}}) = \mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \Big[ \sum_{t \geq 0} \gamma^t\, A^{\textrm{old}}(s_t, a_t) \Big].
$$
:eqlabel:`eq_perf_diff`

**证明.** 把 $V^{\pi_{\theta_{\textrm{old}}}}$ 写成 $V$。沿任意轨迹，和 $\sum_t \gamma^t \big( r_t + \gamma V(s_{t+1}) - V(s_t) \big)$ 呈望远镜式：内部的 $V$ 项成对消去，最后一项在终止状态为零，或者当 $\gamma < 1$ 时随 $t \to \infty$ 消失。剩下的是 $R(\tau) - V(s_0)$。现在在 $\tau \sim P(\cdot;\, \theta)$ 下取期望。给定 $(s_t, a_t)$，对下一状态取 $r_t + \gamma V(s_{t+1})$ 的期望，由旧策略的 Bellman 方程，等于 $Q^{\pi_{\theta_{\textrm{old}}}}(s_t, a_t)$，所以第 $t$ 步的项变成 $\gamma^t\, \mathbb{E}\big[ A^{\textrm{old}}(s_t, a_t) \big]$。另一边，$\mathbb{E}[R(\tau)] = J(\theta)$，而 $\mathbb{E}[V(s_0)] = J(\theta_{\textrm{old}})$，因为两个策略都从同一个起始分布抽取 $s_0$。$\blacksquare$

引理说，新策略的改进，等于沿新策略自己的轨迹把旧策略的优势加起来。按状态把各项归组，与替代目标的比较就精确了。令 $d^{\pi}_\gamma(s) = (1 - \gamma) \sum_{t \geq 0} \gamma^t \Pr(s_t = s)$ 为 :numref:`sec_policygradient` 的折扣（discount）状态占据（state occupancy）分布，即一个策略所访问的状态的分布，第 $t$ 步以 $\gamma^t$ 加权。于是

$$J(\theta) - J(\theta_{\textrm{old}}) = \frac{1}{1-\gamma} \sum_s d^{\pi_\theta}_\gamma(s) \sum_a \pi_\theta(a \mid s)\, A^{\textrm{old}}(s, a).$$

替代目标计算这个和时，用旧策略的占据 $d^{\pi_{\theta_{\textrm{old}}}}_\gamma$ 替换新策略的占据；这个替换是它唯一的误差。误差取决于状态分布移动了多少，而这取决于策略改变了多少，不取决于参数移动了多远。

### 单调改进界（The Monotonic-Improvement Bound）

把上一式里的占据换掉，就定义了替代目标的总体（population）版本，

$$\bar{L}(\theta) = \frac{1}{1-\gamma} \sum_s d^{\pi_{\theta_{\textrm{old}}}}_\gamma(s) \sum_a \pi_\theta(a \mid s)\, A^{\textrm{old}}(s, a),$$
:eqlabel:`eq_pop_surrogate`

$\hat{L}$ 是它的采样估计，没有因子 $\gamma^t$。因为旧策略的优势在每个状态上都平均为零，$\bar{L}(\theta_{\textrm{old}}) = 0$。$\theta$ 可以移动多远，$\bar{L}$ 才不再预测改进？答案是一个界，用任意状态上动作分布的最大改变来表示。

**命题**（:citet:`Kakade.Langford.2002,Schulman.Levine.Abbeel.ea.2015`）。*对 $\gamma < 1$ 以及 $A_{\max} = \max_{s, a} \lvert A^{\textrm{old}}(s, a) \rvert$，*

$$
\begin{aligned}
J(\theta)\ &\geq\ J(\theta_{\textrm{old}}) + \bar{L}(\theta) \\
&\quad -\ \frac{4 \gamma A_{\max}}{(1-\gamma)^2}\ \max_s\, D_{\textrm{KL}}\big( \pi_{\theta_{\textrm{old}}}(\cdot \mid s)\ \Vert\ \pi_\theta(\cdot \mid s) \big).
\end{aligned}
$$
:eqlabel:`eq_trpo_bound`

替代目标是对的，误差不超过一项惩罚，该项与任意状态上旧、新动作分布之间的最大 Kullback--Leibler 散度成比例。练习 :exref:`ex_ppo-monotonic-bound` 让两个策略并排运行、动作相耦合（coupled），由此推导它。界的两边在 $\theta = \theta_{\textrm{old}}$ 处都等于 $J(\theta_{\textrm{old}})$，所以任何提高右端的步都提高真实回报：最大化这个界给出单调改进（monotonic improvement）。这个常数太大，不能照原样使用。在 $\gamma = 0.99$ 处，它是 $A_{\max}$ 的 $4 \cdot 0.99 / 0.01^2 \approx 40{,}000$ 倍，所以它能认证的步非常小。

TRPO 保留这个界的形状，并用一批数据能够估计的量替换其中各块。它最大化采样的替代目标，同时给这批数据的状态上的平均散度一个预算 $\Delta_{\textrm{KL}}$，

$$
\begin{aligned}
\max_\theta\ &\hat{L}(\theta) \\
\textrm{subject to}\ &\frac{1}{N}\sum_{i,t} D_{\textrm{KL}}\big( \pi_{\theta_{\textrm{old}}}(\cdot \mid s_t^i)\ \Vert\ \pi_\theta(\cdot \mid s_t^i) \big) \leq \Delta_{\textrm{KL}},
\end{aligned}
$$
:eqlabel:`eq_trpo_constraint`

用均值代替全体状态上的最大值，并用一个选定的预算，通常是 $\Delta_{\textrm{KL}} = 0.01$，代替那个保守的系数。它用二阶方法（second-order method）解这个问题，练习 :exref:`ex_ppo-trpo` 用本节的零件把它搭出来。:numref:`fig_rl_trust_region` 说明为什么这个约束位于策略空间。

![给一次策略更新加界。左：替代目标 $L$ 在 $\theta_{\textrm{old}}$ 处与真实目标 $J$ 相切，但在策略大幅改变之后变得不准确。$L$ 的无约束最大化者把 $J$ 从 $0.82$ 降到 $-0.38$，而阴影信任域内的最优点，$D_{\textrm{KL}} \leq \Delta_{\textrm{KL}}$（对一个参数而言是区间 $\theta_{\textrm{old}} \pm \delta$），把它提高到 $1.52$。右：对一个三动作的 softmax 策略，散度约束的二阶近似 $\frac{1}{2}\Delta\theta^\top F \Delta\theta \leq 0.02$（$F$ 是散度在 $\theta_{\textrm{old}}$ 处的海森矩阵（Hessian））在参数空间里是一个椭圆。两步欧几里得长度相等的参数步，使策略改变的散度分别为 $0.009$ 和 $0.062$：同样的参数距离，沿一个方向把策略移动的距离大约是另一个方向的七倍。](../img/mdl-rl-trust-region.svg)
:label:`fig_rl_trust_region`

### 裁剪目标（The Clipped Objective）

PPO 用一个自带限度的一阶目标，替换这个带约束的二阶问题。它并不裁剪比率本身；一旦某个样本（sample）的比率移出以一为中心、半宽为 $\epsilon_{\textrm{clip}}$ 的带（band），它就停止奖励这个样本：

$$
\begin{aligned}
L^{\textrm{CLIP}}(\theta) &= \frac{1}{N} \sum_{i,t} \min\Big( \rho_t^i(\theta)\, \hat{A}_t^i, \\
&\qquad\qquad \textrm{clip}\big(\rho_t^i(\theta),\ 1-\epsilon_{\textrm{clip}},\ 1+\epsilon_{\textrm{clip}}\big)\, \hat{A}_t^i \Big).
\end{aligned}
$$
:eqlabel:`eq_ppo_clip`

考虑一个样本。若 $\hat{A}_t > 0$，它的贡献只随 $\rho_t$ 增长到 $\rho_t = 1+\epsilon_{\textrm{clip}}$；超出之后，裁剪项是较小的那一个，它的梯度为零。若 $\hat{A}_t < 0$，阈值是 $1-\epsilon_{\textrm{clip}}$。取通常的 $\epsilon_{\textrm{clip}} = 0.2$，以及旧策略以概率 $0.5$ 选择的一个动作：优势为正的样本，一旦新策略把该动作的概率给到 $0.6$，就停止奖励这次更新；优势为负时，一旦概率降到 $0.4$。取最小值使这个限度成为单侧的：降低目标的改变总被计入，而沿有利方向的进一步移动什么也不增加。:numref:`fig_rl_ppo_clip` 对优势的两种符号，画出一个样本的贡献。

![一个样本对裁剪目标 :eqref:`eq_ppo_clip` 的贡献，以比率 $\rho_t$ 为横轴。优势为正时，它在 $1+\epsilon_{\textrm{clip}}$ 以上停止增加；优势为负时，它在 $1-\epsilon_{\textrm{clip}}$ 以下停止增加。在一的另一侧，最小值保留未裁剪项，所以降低目标的改变从不会被藏起来。](../img/mdl-rl-ppo-clip.svg)
:label:`fig_rl_ppo_clip`

因为比率本身没有被裁剪，它仍然可以离开这个带，原因有两个。所有样本共享网络的参数，所以为了一个样本而走的一步会移动其他样本的比率；而且自适应矩估计（Adam）的动量（momentum）在某个样本的梯度已经变为零之后，还会让参数再移动几步。:citet:`Engstrom.Ilyas.Santurkar.ea.2020` 测得，PPO 的比率确实会离开这个带，而且它每次更新的散度并不被压在任何固定预算之下。因此裁剪是一种激励，而不是约束，而且与 :eqref:`eq_trpo_bound` 不同，它不保证有改进。它所允许的，是在一批数据上做几遍优化，同时不去奖励单个动作概率越来越大的改变。

### 熵奖励（The Entropy Bonus）

实现常常加上一个小的*熵奖励*（entropy bonus），即权重 `entropy_coef` 乘以这批数据的状态上动作分布的平均熵（entropy）。这个奖励把概率从零和一推开；在那里，如两动作的例子，经常被选中的动作得分很小，恢复很慢。$K$ 个动作上一个分布的熵，是 $\log K$ 减去它与均匀分布（uniform distribution）的散度，所以这个奖励是对离开均匀策略的距离的惩罚。

## 实践中的 PPO（PPO in Practice）

### 优势估计（The Advantage Estimate）

任何优势估计都可以填进 :eqref:`eq_ppo_clip` 里 $\hat{A}$ 的位置。我们用 :numref:`sec_actorcritic` 的广义优势估计（generalized advantage estimation, GAE）：`Batch.gae` 把评论家（critic）的时序差分（temporal difference, TD）误差 $\delta_t = r_t + \gamma \hat{V}(s_{t+1}) - \hat{V}(s_t)$ 以权重 $(\gamma\lambda)^k$ 沿每个回合反向求和，$\lambda$ 设定每个优势向前看多远。那一节发现，这个估计的误差在 $\lambda = 0.9$ 到 $0.95$ 附近最小；$0.95$ 也是 PPO 论文的设定。优势用拟合到这批数据之前、评论家当时的样子来计算，这是 GAE 论文的顺序 :cite:`Schulman.Moritz.Levine.ea.2016`。:numref:`sec_actorcritic` 的 `td_weight` 用的是相反的顺序，因为它的演员（actor）的权重是一步 TD 误差，完全依赖于评论家。在 $\lambda = 0.95$ 处，优势主要是这批数据自己采样到的奖励，对评论家依赖很少，所以顺序不改变本节的任何结果，我们遵循论文。

### 实现（The Implementation）

我们保留 :numref:`sec_actorcritic` 的 CartPole 设定。智能体是 :numref:`sec_deeprl` 的 `ActorCritic.mlp(4, 2)`：一个策略网络和一个价值网络（value network），各有一个 64 个 tanh 单元的隐藏层（hidden layer），以及各自学习率（learning rate）为 $10^{-2}$ 的 Adam 优化器。每次更新收集八个回合的一批，评论家在上面做 `critic_steps = 20` 遍回归（regression）。三个超参数（hyperparameter）是新的：演员对每批数据的 `num_epochs = 20` 遍，带的半宽 `epsilon_clip = 0.2`，以及熵权重 `entropy_coef = 0.01`。二十遍也是 RL Baselines3 Zoo 在 CartPole 上的设定 :cite:`Raffin.Hill.Gleave.ea.2021`，但那个 zoo 的学习率是 $10^{-3}$，比我们的小十倍。按我们的学习率，每一遍都把策略移动得很远，这让训练变快，也正是裁剪起作用的设定；下面的消融（ablation）显示没有它会怎样。

```{.python .input #ppo-the-implementation-1}
%%tab pytorch, jax
gamma, lam, num_updates, batch_episodes = 0.99, 0.95, 60, 8
num_seeds, num_epochs, critic_steps = 8, 20, 20
epsilon_clip, entropy_coef = 0.2, 0.01
def cartpole_agent(seed):
    return d2l.ActorCritic.mlp(4, 2, seed=seed)
```

逐样本的目标作为函数传给更新。`clipped_surrogate` 就是 :eqref:`eq_ppo_clip`，而 `plain_surrogate`，即单独一项 $\rho_t \hat{A}_t$，供下面的消融使用；两者都接收带的半宽 $\epsilon_{\textrm{clip}}$，只有前者用到它。

```{.python .input #ppo-the-implementation-3}
%%tab pytorch
def clipped_surrogate(rho, adv, epsilon):  #@save
    """PPO's per-sample objective eq_ppo_clip: min(rho A, clip(rho) A)."""
    return torch.minimum(rho * adv,
                         rho.clamp(1 - epsilon, 1 + epsilon) * adv)

def plain_surrogate(rho, adv, epsilon):  #@save
    """The unclipped per-sample objective rho A."""
    return rho * adv
```

```{.python .input #ppo-the-implementation-3}
%%tab jax
def clipped_surrogate(rho, adv, epsilon):  #@save
    """PPO's per-sample objective eq_ppo_clip: min(rho A, clip(rho) A)."""
    return jnp.minimum(rho * adv,
                       jnp.clip(rho, 1 - epsilon, 1 + epsilon) * adv)

def plain_surrogate(rho, adv, epsilon):  #@save
    """The unclipped per-sample objective rho A."""
    return rho * adv
```

`ppo_epochs` 接收一批数据的状态和动作，以及复用之前冻结的两个量：优势，以及收集策略的对数概率 `logp_old`。它在负的平均替代目标减去熵奖励上，走演员优化器 `opt_pi` 的 `num_epochs` 步。熵需要每个状态上的整个分布，所以更新对全部动作计算一次 log-softmax，并从中读取 $\log\pi_\theta(a_t \mid s_t)$。每一遍之前，它记录一行诊断（diagnostics）：落在带外的比率所占的比例，$\log\pi_{\theta_{\textrm{old}}}-\log\pi_\theta$ 的样本均值，以及平均熵。第二个数称为*近似 KL*（approximate KL）：它在旧策略下的期望，是所访问状态上的散度 $D_{\textrm{KL}}(\pi_{\theta_{\textrm{old}}} \Vert \pi_\theta)$，尽管在有限的一批上它可能算出来是负的。因为这一行记在这一遍之前，第一行永远是零、零，以及旧策略的熵。

```{.python .input #ppo-the-implementation-4}
%%tab pytorch
def ppo_epochs(ac, obs, act, adv, logp_old, epsilon, num_epochs,  #@save
               entropy_coef=0.01, surrogate=clipped_surrogate):
    """num_epochs passes on the mean surrogate plus an entropy bonus, on one
    frozen batch of states and actions; returns [num_epochs, 3] numpy
    diagnostics, recorded before each pass: fraction of ratios outside the
    band, approximate KL, mean policy entropy."""
    obs, act, adv, logp_old = (torch.as_tensor(x)
                               for x in (obs, act, adv, logp_old))
    diag = []
    for _ in range(num_epochs):
        logp_all = torch.log_softmax(ac.policy(obs), dim=-1)
        logp = logp_all.gather(-1, act[:, None]).squeeze(-1)
        rho = torch.exp(logp - logp_old)
        entropy = -(logp_all.exp() * logp_all).sum(-1).mean()
        loss = -surrogate(rho, adv, epsilon).mean() - entropy_coef * entropy
        ac.opt_pi.zero_grad()
        loss.backward()
        ac.opt_pi.step()
        diag.append(torch.stack([((rho - 1).abs() > epsilon).float().mean(),
                                 (logp_old - logp).mean(), entropy]).detach())
    return torch.stack(diag).numpy()
```

```{.python .input #ppo-the-implementation-4}
%%tab jax
@nnx.jit(static_argnames='surrogate')  #@save
def _ppo_step(policy, opt, obs, act, adv, logp_old, mask, epsilon,
              entropy_coef, surrogate):
    """One step on the mean surrogate plus an entropy bonus over the real
    rows of a padded batch; returns, measured before the step, the fraction
    of ratios outside the band, the approximate KL and the mean entropy."""
    mean = lambda x: (mask * x).sum() / mask.sum()
    def loss_fn(policy):
        logp_all = jax.nn.log_softmax(policy(obs), axis=-1)
        logp = jnp.take_along_axis(logp_all, act[:, None], -1).squeeze(-1)
        rho = jnp.exp(logp - logp_old)
        entropy = -(jnp.exp(logp_all) * logp_all).sum(-1)
        loss = -mean(surrogate(rho, adv, epsilon) + entropy_coef * entropy)
        return loss, (rho, logp, entropy)
    (_, (rho, logp, entropy)), grads = nnx.value_and_grad(
        loss_fn, has_aux=True)(policy)
    opt.update(policy, grads)
    return jnp.stack([mean(jnp.abs(rho - 1) > epsilon),
                      mean(logp_old - logp), mean(entropy)])

def ppo_epochs(ac, obs, act, adv, logp_old, epsilon, num_epochs,  #@save
               entropy_coef=0.01, surrogate=clipped_surrogate):
    """num_epochs passes on the mean surrogate plus an entropy bonus, on one
    frozen batch of states and actions; returns [num_epochs, 3] numpy
    diagnostics, recorded before each pass: fraction of ratios outside the
    band, approximate KL, mean policy entropy."""
    batch = d2l.padded(obs, act, adv, logp_old)
    step = nnx.cached_partial(_ppo_step, ac.policy, ac.opt_pi)
    return np.asarray(jnp.stack([
        step(*batch, epsilon, entropy_coef, surrogate=surrogate)
        for _ in range(num_epochs)]))
```

:begin_tab:`jax`
`ppo_epochs` 用 `d2l.padded`（:numref:`sec_utils`）把这批数据填充到一个桶（bucket）长度，后者还返回真实行的掩码（mask）；`_ppo_step` 把填充行排除在每一个均值之外，所以编译好的这一步可以在不同长度的批次之间复用。替代目标是编译步的静态参数，所以两种替代目标各编译一次。诊断留在设备（device）上，直到所有遍都做完。
:end_tab:

训练循环是 :numref:`sec_actorcritic` 的演员–评论家（actor-critic）循环，只是把其中单次的演员步换成 `ppo_epochs`，并且在评论家的各遍之前计算优势。`rollout` 把八个回合放进一个 `Batch`。循环随后用 `Batch.gae` 和当前评论家计算优势，并用 `standardize` 在这批上把它们标准化。它还用 `log_prob_np` 读取 `logp_old`，后者对给定的状态和动作返回 $\log \pi(a \mid s)$，结果是一个 NumPy 数组。接下来，评论家朝着 $\lambda$-回报目标做它的回归遍，用的是 :numref:`sec_actorcritic` 的 `Batch.lambda_return` 和 :numref:`sec_deeprl` 的 `fit_value`，最后演员做它的各遍。每次更新给出到目前为止花费的环境步，以及这批的平均回报。每批的诊断进入调用者传入的列表 `diag`；`CLIPPED`、`KL` 和 `ENTROPY` 命名它们的三列。

```{.python .input #ppo-the-implementation-5}
%%tab pytorch, jax
CLIPPED, KL, ENTROPY = 0, 1, 2   # the columns of ppo_epochs' diagnostics

def train_ppo(seed, ac, diag, surrogate=clipped_surrogate,
              num_epochs=num_epochs):
    """PPO on CartPole: freeze the advantages and the collecting policy's
    log-probs, then take num_epochs surrogate passes on each batch. Appends
    each batch's diagnostics to diag; yields (env steps, mean return)."""
    rng, env = np.random.default_rng(seed), gym.make('CartPole-v1')
    env.reset(seed=seed)
    steps = 0
    for _ in range(num_updates):
        b = d2l.rollout(env, ac.act, batch_episodes, rng)
        adv = d2l.standardize(b.gae(ac.value_np, gamma, lam))  # pre-fit critic
        logp_old = ac.log_prob_np(b.obs, b.act)
        for _ in range(critic_steps):   # fresh lambda-return target, per pass
            d2l.fit_value(ac, b.obs, b.lambda_return(ac.value_np, gamma, lam))
        diag.append(ppo_epochs(ac, b.obs, b.act, adv, logp_old, epsilon_clip,
                               num_epochs, entropy_coef, surrogate))
        steps += len(b)
        yield steps, float(b.episode_returns().mean())
```

### 复用与环境步（Reuse against Environment Steps）
:label:`subsec_ppo_reuse`

复用省下多少环境步？我们用每批一、四、二十遍训练裁剪的 PPO，每种八个随机种子（seed），一旦某次运行花掉 50,000 个环境步就停下来，并把这批的平均回报对着到目前为止花费的步数作图。只有一遍时，每个比率都等于一，裁剪从不动作，所以这一实验臂（arm）接近 :numref:`sec_actorcritic` 的 $\lambda$ 扫描，带有熵奖励，梯度没有上限，优势在评论家的各遍之前计算。和那里一样，`d2l.on_grid` 把每次运行放到一个共同的步数网格上。这些运行不需要诊断，所以每次得到一个空列表。

```{.python .input #ppo-reuse-against-environment-steps-1}
%%tab pytorch, jax
budget = 50_000
grid = np.arange(0, budget + 1, 1000)
reuse = {}
for e in (1, 4, 20):
    runs_e = []
    for s in range(num_seeds):
        run = []
        for row in train_ppo(s, cartpole_agent(s), [], num_epochs=e):
            run.append(row)                   # (env steps, mean return)
            if row[0] >= budget:
                break
        runs_e.append(np.array(run))
    reuse[f'{e} epoch' + 's' * (e > 1)] = d2l.on_grid(runs_e, grid, 1)
```

把 `reuse` 里插值后的回报曲线对着 `grid` 作图，显示批量复用怎样用额外的梯度遍换取更少的环境交互：

```{.python .input #ppo-reuse-against-environment-steps-2}
%%tab pytorch, jax
d2l.plot_curves(reuse, xlabel='environment steps',
                ylabel='mean return of the batch', x=grid, reference=500)
```

把每批数据复用四轮（epoch），大约用一轮所需环境步的一半就到达天花板，大约是 25,000 对 50,000 或更多，更新次数也大约是一半；在 50,000 步的预算内，一轮的中位数（median）刚好够不到天花板。再增加到二十轮，相比之下改变不大，而且没有一次裁剪的运行崩溃。收益来自这批数据：几千步的一批所含的信息，多于一步梯度所能提取的，而裁剪让优化器走好几步，同时不把任何动作概率移动得太远。

### 裁剪消融（The Clipping Ablation）
:label:`subsec_ppo_ablation`

四遍就足以收集大部分收益；按我们的学习率，二十遍会在一批之内把策略移动很长一段。裁剪在那里要紧吗？我们在同样的八个随机种子上训练二十轮的 PPO，裁剪打开，把训练好的智能体留作后面的检查，并把完整的诊断留给下一小节：

```{.python .input #ppo-the-ablation-1}
%%tab pytorch, jax
arms = {'clipped (PPO)': clipped_surrogate, 'no clip': plain_surrogate}
agents = {arm: [cartpole_agent(s) for s in range(num_seeds)] for arm in arms}
runs, diag = {}, {arm: [] for arm in arms}
runs['clipped (PPO)'] = np.array(
    [list(train_ppo(s, agents['clipped (PPO)'][s], diag['clipped (PPO)']))
     for s in range(num_seeds)])
```

然后是对照，除了替代目标未经裁剪之外，每一行都相同。随后每个实验臂的诊断被重塑为 (seed, update, epoch, column)：

```{.python .input #ppo-the-ablation-2}
%%tab pytorch, jax
runs['no clip'] = np.array(
    [list(train_ppo(s, agents['no clip'][s], diag['no clip'],
                    surrogate=plain_surrogate))
     for s in range(num_seeds)])
diag = {arm: np.reshape(d, (num_seeds, num_updates, num_epochs, 3))
        for arm, d in diag.items()}
```

两个判据概括每次运行。一次运行*守住*任务，是指它的批量回报一旦首次达到 475，就再也不掉到 250 以下，即最大值的一半。一次运行以*死掉*结束，是指它最后十次更新的平均回报低于 100：

```{.python .input #ppo-the-ablation-3}
%%tab pytorch, jax
def holds(ret):   # reaches 475, then never falls below 250 again
    hit = np.flatnonzero(ret >= 475)
    return len(hit) > 0 and ret[hit[0]:].min() >= 250

for name, r in runs.items():
    held = sum(holds(ret) for ret in r[:, :, 1])
    dead = r[:, -10:, 1].mean(axis=1) < 100
    print(f'{name:>13}: {held} of {num_seeds} seeds hold the task, '
          f'{int(dead.sum())} end dead')
```

把全部更新上的批量回报轨迹 `r[:, :, 1]` 作图，对照 `'clipped (PPO)'` 平稳的平台与 `'no clip'` 的崩溃：

```{.python .input #ppo-the-ablation-4}
%%tab pytorch, jax
d2l.plot_curves({name: r[:, :, 1] for name, r in runs.items()},
                xlabel='update', ylabel='mean return of the batch',
                reference=500)
```

在二十轮、学习率 $10^{-2}$ 时，每一个裁剪的随机种子都到达天花板并守住它。没有裁剪，几乎没有随机种子守住，有些以死掉结束。在笔记本（notebook）之外的 64 个随机种子上，大约二十次运行里有一次守住任务，大约一半以死掉结束，其中大多数的回报大约是 9，即小车每一步都被推向同一方向的那个回合的长度。八个随机种子太少，不能可靠地显示这些比率，上面打印的死掉运行数可能远少于一半。反复的未裁剪遍把策略推进饱和；在那里，如两动作的例子，被选动作的对数概率的梯度很小；随后的批次就由饱和的策略收集，它们很少包含能把策略扳回来的动作。PPO 论文自己的消融发现了同样的事：既无裁剪也无惩罚的变体，是它测试过的所有变体里最差的 :cite:`Schulman.Wolski.Dhariwal.ea.2017`。大的学习率正是使裁剪成为必要的原因。演员学习率为 $10^{-3}$、小十倍时，未裁剪的 PPO 在十个随机种子上不再崩溃，并且和裁剪的 PPO 一样快地到达天花板；在 $3 \times 10^{-4}$ 处，裁剪几乎从不动作。然而两种学习率都比我们的慢：它们到达天花板大约需要 35,000 到 40,000 步，以及大约 85,000 到 90,000 步，而这里大约是 24,000 步。大的学习率让训练很快，裁剪则让大的学习率安全。

裁剪多久动作一次？每次更新在每一轮对每个样本检查一次，而第一轮开始时每个样本都有 $\rho_t=1$。我们报告全部逐轮检查中落在带外的比例，以及每批最后一轮的同一比例：

```{.python .input #ppo-the-ablation-5}
%%tab pytorch, jax
for name, d in diag.items():
    print(f'{name:>13}: ratio checks outside the band: '
          f'{d[..., CLIPPED].mean():.1%} across all epochs')
    print(f'{"":>13}  {d[:, :, -1, CLIPPED].mean():.1%} at the last epoch '
          f'of each batch')
```

对裁剪的运行，两个计数都接近二十次检查里有一次。在未裁剪的对照里，比率离开这个带的次数是好几倍，而且在一批的最后一轮比平均更频繁，因为没有什么阻止它们在每一遍进一步移动。

### 训练诊断（Training Diagnostics）
:label:`subsec_ppo_diagnostics`

:numref:`sec_deeprl` 表明，策略梯度损失（loss）的值说明不了进展：回报从 20 爬到 500 时，它仍停在零附近。值得看的是对更新本身的测量，而 `diag` 已经为每一次运行、每一个随机种子、每一次更新和每一轮保存了它们。我们先对更新取平均，看一批的二十轮：

```{.python .input #ppo-how-to-know-your-rl-is-broken-1}
%%tab pytorch, jax
clipped = diag['clipped (PPO)']
d2l.plot_curves({'ratio checks outside the band':
                 clipped[..., CLIPPED].mean(1)},
                xlabel='epoch within the batch', ylabel='fraction',
                x=np.arange(1, num_epochs + 1))
kl = np.median(clipped[..., KL].mean(1), axis=0)
print(f'approximate KL: peak {kl.max():.4f} at epoch {kl.argmax() + 1}, '
      f'{kl[-1]:.4f} at epoch {num_epochs}')
for name, d in diag.items():
    print(f'{name:>13}: approximate KL at the last epoch, median '
          f'{np.median(d[:, :, -1, KL]):.3f}')
```

在一批之内，带外比例在第一轮精确为零，那时每个比率都等于一。它在第五或第六轮附近升到峰值，然后到第二十轮降到大约峰值的一半。下降来自单侧的最小值。比率已经在不利一侧离开这个带的样本，保留其未裁剪项的梯度，这个梯度把比率拉回来；而在有利一侧越过这个带的样本得不到梯度，就停在原地。近似 KL 有同样的形状，并且大约小十倍；这个单元打印它的峰值。没有裁剪，散度在每一遍持续增长，在一批的最后一轮，它通常是裁剪运行的几十倍。

跨更新来看，裁剪策略的熵说明它们变得多么果断：

```{.python .input #ppo-training-diagnostics-1}
%%tab pytorch, jax
d2l.plot_curves({name: d[..., ENTROPY].mean(-1) for name, d in diag.items()},
                xlabel='update', ylabel='policy entropy (nats)')
print(f'clipped: entropy {clipped[:, :5, :, ENTROPY].mean():.2f} over the '
      f'first five updates, {clipped[:, -5:, :, ENTROPY].mean():.2f} over the '
      f'last five')
```

裁剪运行的熵从大约 $0.65$ 奈特（nat）降到大约 $0.25$：策略在学习中变得更果断，熵奖励减慢了这一点，但没有阻止它。未裁剪的运行失去熵要快得多，这就是让那些死掉的运行结束的饱和。

这些概括性的比例藏起了比率是怎样分布的。我们在训练开始时取两个相同的全新智能体，那时一批之内的漂移最大，给两者同一批数据、同样冻结的优势和对数概率，一个打开裁剪、一个关掉，各走二十遍，每一遍之后读取每一个比率。第三个孪生 `collector` 收集这批数据并保持原样，它是每一个比率的旧策略：

```{.python .input #ppo-how-to-know-your-rl-is-broken-2}
%%tab pytorch, jax
probe = {arm: cartpole_agent(2) for arm in arms}   # twins
collector = cartpole_agent(2)                     # a third twin, kept fresh
env = gym.make('CartPole-v1')
env.reset(seed=2)
batch = d2l.rollout(env, collector.act, batch_episodes,
                    np.random.default_rng(2))
adv = d2l.standardize(batch.gae(collector.value_np, gamma, lam))
logp_old = collector.log_prob_np(batch.obs, batch.act)
rhos = {}
for arm, surrogate in arms.items():
    R = []
    for _ in range(num_epochs):   # one pass at a time, ratios read after
        ppo_epochs(probe[arm], batch.obs, batch.act, adv, logp_old,
                   epsilon_clip, 1, entropy_coef, surrogate)
        R.append(np.exp(probe[arm].log_prob_np(batch.obs, batch.act)
                        - logp_old))
    rhos[arm] = np.array(R)
```

`d2l.plot_hist`（:numref:`sec_utils`）把最后一遍之后两组比率的直方图（histogram）叠在一起，并用虚线标出带的边缘：

```{.python .input #ppo-how-to-know-your-rl-is-broken-3}
%%tab pytorch, jax
d2l.plot_hist({arm: r[-1] for arm, r in rhos.items()},
              xlabel=rf'ratio $\rho_t(\theta)$ after {num_epochs} passes',
              ylabel='ratio checks',
              vlines=(1 - epsilon_clip, 1 + epsilon_clip))
```

二十遍之后，裁剪智能体的比率停在一附近，少数越过虚线标出的带边缘。未裁剪的比率堆积在零附近，其余大多数远在带之上，大约到二或三。二或三的比率是 $1/\pi_{\theta_{\textrm{old}}}(a)$，对应一个全新策略以二分之一或三分之一的概率选择、而新策略几乎总是选择的动作；接近零的比率属于另一个动作。这样重新加权的一批还值多少？$n$ 个重要性权重（importance weight）的*有效样本量*（effective sample size）回答这个问题，$N_{\textrm{eff}} = 1 / \sum_j \bar{w}_j^2$，其中 $\bar{w}_j$ 是第 $j$ 步的比率除以这批全部比率之和。所有权重相等时它等于 $n$，单个权重占主导时它等于一。

```{.python .input #ppo-how-to-know-your-rl-is-broken-4}
%%tab pytorch, jax
ess = {}
for arm, r in rhos.items():
    w = r / r.sum(axis=1, keepdims=True)   # normalized weights per epoch
    ess[arm] = 1 / (w ** 2).sum(axis=1) / r.shape[1]
d2l.plot_curves(ess, xlabel='epoch within the batch',
                ylabel='effective sample size / n',
                x=np.arange(1, num_epochs + 1))
print(f'after {num_epochs} epochs the batch is worth '
      + ' vs '.join(f'{v[-1]:.0%} ({k})' for k, v in ess.items())
      + f' of its {len(batch)} steps')
```

有裁剪时，权重直到第二十轮都几乎相等。没有它，有效样本量掉到远低于裁剪实验臂，大约是这批的一半。饱和解释了这个值。假设新策略确定地挑选动作 $a^*(s)$。那么 $s$ 处的一个样本，若其动作是 $a^*$，权重为 $1/\pi_{\theta_{\textrm{old}}}(a^* \mid s)$，而这以概率 $\pi_{\theta_{\textrm{old}}}(a^* \mid s)$ 发生，否则权重为零。平均权重是一，均方权重是 $1/\pi_{\theta_{\textrm{old}}}(a^* \mid s)$，所以随着批量增长，$N_{\textrm{eff}}/n$ 趋近于所访问状态上 $\pi_{\theta_{\textrm{old}}}(a^* \mid s)$ 的调和平均（harmonic mean）。对一个在两个动作上近乎均匀的全新策略，这大约是二分之一。要核对这一点，我们需要全部动作的概率，而不只是被采样的那一个；`action_probs` 把它们作为 NumPy 数组返回，未经训练的孪生 `collector` 就是收集策略。

```{.python .input #ppo-the-implementation-2}
%%tab pytorch
def action_probs(ac, obs):
    """pi(.|s) for a numpy batch of states, as numpy."""
    with torch.inference_mode():
        return torch.softmax(ac.policy(torch.as_tensor(obs)), -1).numpy()
```

```{.python .input #ppo-the-implementation-2}
%%tab jax
def action_probs(ac, obs):
    """pi(.|s) for a numpy batch of states, as numpy."""
    return np.asarray(jax.nn.softmax(d2l.forward_np(ac.policy, obs), -1))
```

:begin_tab:`jax`
`action_probs` 通过 `d2l.forward_np`（:numref:`sec_utils`）运行策略，这是 `act` 所用的、编译好的前向传播（forward pass）。
:end_tab:

```{.python .input #ppo-training-diagnostics-2}
%%tab pytorch, jax
p_old = action_probs(collector, batch.obs)     # the collecting policy
p_new = action_probs(probe['no clip'], batch.obs)
a_star = p_new.argmax(axis=1)                  # the unclipped choice
p_star = p_old[np.arange(len(batch)), a_star]
print(f'unclipped policy: median probability of its choice '
      f'{np.median(p_new.max(axis=1)):.3f}')
print(f'harmonic mean of the old probability of that choice: '
      f'{1 / (1 / p_star).mean():.2f}')
```

未裁剪的策略接近确定性（deterministic），调和平均与未裁剪实验臂的有效样本量相差大约十分之一以内，略低一些，因为策略并不完全确定。有效样本量计数的是权重摊得有多均匀；它忽略优势以及新策略会访问的状态，所以它补充散度和裁剪比例（clip fraction），而不是取代它们。

最后，一个训练好的裁剪智能体，贪心（greedy）地按照最可能的动作来行动，以去掉采样的噪声，应当把杆平衡到时限：

```{.python .input #ppo-how-to-know-your-rl-is-broken-5}
%%tab pytorch, jax
ac, env = agents['clipped (PPO)'][0], gym.make('CartPole-v1')
env.reset(seed=2)
score = d2l.evaluate(env, ac.act_greedy, num_episodes=100)
print(f'greedy mean return over 100 episodes: {score:.0f}')
```

### 向量化收集与小批量（Vectorized Collection and Minibatches）
:label:`subsec_ppo_vectorized`

我们的循环在一个环境里玩完整的回合，并做全批量的遍。`cleanrl/ppo.py` 这样的生产实现 :cite:`Huang.Dossa.Ye.ea.2022` 把环境的 $N$ 个副本并行地步进一个固定视界（horizon）$T$，产生一个 $N\times T$ 的转移矩形，并在矩形的边缘切断仍在进行的每一个回合。在切断处，评论家提供未记录的未来的价值，这与 :numref:`sec_deeprl` 在 CartPole 时限处所用的自举相同。我们用训练好的智能体收集这样一个矩形，八个环境、各 32 步：

```{.python .input #ppo-from-a-teaching-loop-to-a-real-one-1}
%%tab pytorch, jax
envs = gym.vector.SyncVectorEnv([lambda: gym.make('CartPole-v1')] * 8)
obs, _ = envs.reset(seed=0)
rng, steps = np.random.default_rng(3), []
for _ in range(32):                       # the fixed 32 x 8 rectangle
    u = rng.random((len(obs), 1))         # inverse-CDF sampling, per env
    act = (u > action_probs(ac, obs).cumsum(1)[:, :-1]).sum(1)
    obs, rew, term, trunc, _ = envs.step(act)
    steps.append((rew, term | trunc))
rew, done = map(np.array, zip(*steps))
print(f'a fixed {rew.shape} rectangle of steps, '
      f'{int(done.sum())} episode boundaries inside it')
print(f'V at the cut, the value of the unrecorded future: '
      f'{ac.value_np(obs).round(0)}')
```

训练好的智能体在 32 步之内不会倒下，所以八条轨迹都在切断处结束，它们的价值接近 $1/(1-\gamma)=100$，即永远平衡下去的折扣价值。没有这个自举，GAE 会把每次切断当成一次倒下，并给它之前的最后几个动作很大的负优势。Gymnasium 的向量环境也会自己重新开始一个已经结束的回合：回合结束后的那一步返回新回合的第一个观测（observation），奖励为零，并忽略动作，所以实现把那一步从优势和损失里掩掉。最后，生产代码把矩形打乱成小批量，并在上面走少数几轮，通常是四轮，所以每个比率被检查四次而不是二十次；更小的步需要更少的内存（memory），并加入梯度噪声（gradient noise）。练习 :exref:`ex_ppo-standard-recipe` 搭建这个循环。

向量化收集也改变一个样本的代价。本章计数环境步，因为在机械臂上每一步都是真实的。一个在图形处理器（graphics processing unit, GPU）上运行的物理仿真器一次步进一个机器人的几千个副本 :cite:`Makoviychuk.Wawrzyniak.Guo.ea.2021`，所以几千个环境宽的矩形不到一秒就到达，要紧的代价是墙钟时间（wall-clock time）。PPO 适合这个情形，因为非常大的批量使它少数几次更新中的每一次都准确。把仿真器的参数随机化，使策略迁移（transfer）到真实机器上，这种做法称为*域随机化*（domain randomization） :cite:`Tobin.Fong.Ray.ea.2017`，足式机器人在几分钟的训练里学会行走 :cite:`Rudin.Hoeller.Reist.ea.2022`。这就是 PPO 在那里仍是默认方法的原因，尽管后面几节的方法需要的步少得多。步是真实的时候，它们赢。

PPO 让智能体在每批上走好几步，在 CartPole 上四轮用一轮的一半环境步到达天花板。它的裁剪限制每一步把动作概率移动多远，但它约束的是路径，不是终点。裁剪运行的熵仍然从 $0.65$ 奈特降到 $0.25$ 奈特，因为目标仍然是带一个小熵奖励的回报，其最优几乎是确定性的。:numref:`sec_regularized` 改的是目标本身：它让策略保持在一个固定参考（reference）附近，这移动的是最优，而不只是路径。

## 小结

一批同策略的、有几千个环境步的数据，应当为不止一步梯度提供信息，但参数空间里相等的步可以让策略改变非常不同的量。重要性采样在旧数据上精确地评估新策略，方差随回合长度指数增长；每步只保留一个比率就去掉了这种增长，改为在旧策略的状态上评估新策略的动作。性能差引理表明，这个替换是替代目标唯一的误差，TRPO 通过约束旧、新动作分布之间的散度来给它加界。PPO 则在每个样本的比率离开以一为中心的带之后，裁剪该样本对目标的贡献，这让少数几轮复用每批数据：在 CartPole 上，四轮用大约一轮的一半环境步到达天花板，裁剪则防止大的学习率让策略崩溃。裁剪比例、近似 KL、熵，以及比率的有效样本量，显示每次更新把策略移动了多远。

## 练习

1. **单个 logit 的步长限制.** ● 取 :numref:`fig_rl-policy-vs-parameter` 的两动作策略 $\pi_\theta(a{=}1) = \sigma(\theta)$，以及限制一次更新 $\theta \to \theta + \Delta$ 的三种办法：散度上的信任域、PPO 的裁剪，以及对 $|\Delta|$ 的上限。
    1. 把 $D_{\textrm{KL}}\big(\pi_\theta \Vert \pi_{\theta+\Delta}\big)$ 对 $\Delta$ 展开到二阶，并证明它等于 $\frac{1}{2}\sigma'(\theta)\,\Delta^2$。计算图中画出的两次 $\Delta = 2$ 的更新的精确散度，一次从 $\theta = 0$ 出发，一次从 $\theta = 6$ 出发。哪一次留在 $\Delta_{\textrm{KL}} = 0.02$ 的信任域里？
    1. 用二阶形式求出这个信任域在 $\theta = 0$ 和 $\theta = 6$ 处所允许的最大 $|\Delta|$。在 $\theta = 6$ 处，计算这个大小的两步的精确散度，每个方向一步。为什么二阶形式在那里比在 $\theta = 0$ 处不准确得多？
    1. 现在让 :eqref:`eq_ppo_clip` 的裁剪以 $\epsilon_{\textrm{clip}} = 0.2$ 限制这一步，样本有一个，优势为正。更新提高被采样动作的概率，所以样本为 $a = 1$ 时 $\Delta > 0$，样本为 $a = 2$ 时 $\Delta < 0$。对两个动作，在 $\theta = 0$ 和 $\theta = 6$ 处，求裁剪目标仍然增加的最大 $|\Delta|$。
    1. 三种限制里，哪一种在策略对 $\theta$ 不敏感的地方允许大的参数步，而只在敏感的地方允许小步？在 $\theta = 6$ 处，对哪个被采样的动作，裁剪比信任域更松，对哪个更紧？
   :exlabel:`ex_ppo-step-limits`

1. **比率的爆炸乘积.** 一个忽略状态的策略用 $\pi_{\theta_{\textrm{old}}}$ 收集回合，数据被用来评估 $\pi_\theta$。把 $T$ 步回合的轨迹比 :eqref:`eq_traj_ratio` 写成 $W_T$。
    1. 证明在旧策略下 $\mathbb{E}[W_T] = 1$，且 $\textrm{Var}[W_T] = (1 + \chi^2)^T - 1$，其中 $\chi^2 = \sum_a \big(\pi_\theta(a) - \pi_{\theta_{\textrm{old}}}(a)\big)^2 / \pi_{\theta_{\textrm{old}}}(a)$。对 $\pi_{\theta_{\textrm{old}}} = (0.5, 0.5)$ 与 $\pi_\theta = (0.6, 0.4)$，核对正文中的值 $1.04^T - 1$。
    1. 随着回合数 $n$ 增长，权重 $W_T$ 的有效样本量趋近 $n / \mathbb{E}[W_T^2]$。对 (a) 的两个策略，$T = 200$ 时这个极限等于一的 $n$ 是多少？模拟一批这么多个回合（一个回合里 $a = 1$ 的步数服从二项分布（binomial）），并计算它的有效样本量。为什么这批报告的有效样本量比极限大得多？二者之中，哪一个描述的是重要性加权估计的方差？
    1. 逐步替代 :eqref:`eq_surrogate` 用单个比率 $\rho_t$ 给每一步加权。这里这个权重的方差是多少，:eqref:`eq_surrogate` 里的哪个近似使它与 $T$ 无关？
   :exlabel:`ex_ppo-exploding-product`

1. **诊断估计的是什么.** ● 固定一个状态 $s$，抽取 $a \sim \pi_{\theta_{\textrm{old}}}(\cdot \mid s)$，并令 $\rho = \pi_\theta(a \mid s) / \pi_{\theta_{\textrm{old}}}(a \mid s)$。
    1. `ppo_epochs` 的近似 KL 是 $k_1 = -\log \rho$ 在这批上的平均。证明 $\mathbb{E}[k_1] = D_{\textrm{KL}}\big(\pi_{\theta_{\textrm{old}}}(\cdot \mid s) \Vert \pi_\theta(\cdot \mid s)\big)$。再证明 $k_3 = (\rho - 1) - \log \rho$ 有同样的期望，并且对每一个样本都非负。把两个估计器对 $\rho - 1$ 展开到二阶。为什么策略改变很小时，$k_3$ 的方差比 $k_1$ 小得多？`cleanrl/ppo.py` 把两者都记下来。
    1. 习题 :exref:`ex_ppo-exploding-product`b 用的是 $n$ 个独立权重 $w$（$\mathbb{E}[w] = 1$）的有效样本量的极限 $n / \mathbb{E}[w^2]$。用大数定律（law of large numbers）推导这个极限。然后证明 $\mathbb{E}[\rho^2] = 1 + \chi^2$，因而权重 $\rho$ 的有效样本量除以 $n$ 趋近 $1 / (1 + \chi^2)$，其中

       $$\chi^2 = \sum_a \frac{\big(\pi_\theta(a \mid s) - \pi_{\theta_{\textrm{old}}}(a \mid s)\big)^2}{\pi_{\theta_{\textrm{old}}}(a \mid s)}.$$

       证明对策略改变展开到二阶时 $\chi^2 \approx 2 D_{\textrm{KL}}$。
    1. 状态从一批里抽取时，$\chi^2$ 变成它在所访问状态上的平均。:numref:`subsec_ppo_diagnostics` 的两个分数 `ess[name][-1]` 蕴含哪些 $\chi^2$ 的值？(b) 的二阶关系为每一个预测的近似 KL 是多少？把每个预测与同一批比率的 $k_1$ 估计比较，即对每个 `arm` 计算 `(-np.log(rhos[arm][-1])).mean()`。二阶关系对哪个智能体失效？除了策略改变的大小，在策略刚刚拿来训练的那一批上测得的比率，违反了 (b) 的哪一条假设？

   *改编自 John Schulman,
   [Approximating KL Divergence](http://joschu.net/blog/kl-approx.html),
   估计器 $k_1$ 与 $k_3$。*
   :exlabel:`ex_ppo-diagnostics-estimate`

1. [code] **KL 早停.** ● 除了裁剪，实现还可以在策略已经移动得够远时停止复用一批数据。Spinning Up 的 PPO 在每一遍之前计算近似 KL，一旦它超过 `target_kl` 的 $1.5$ 倍就结束这一批上的各遍，`target_kl` 默认是 $0.01$。
    1. 把 `train_ppo` 里对 `ppo_epochs` 的调用换成单遍的循环，`ppo_epochs(..., 1, ...)`，就像 :numref:`subsec_ppo_diagnostics` 里收集 `rhos` 的那个循环。每一遍之前，用 `log_prob_np` 计算近似 KL，并施加这条停止规则。记下每批花掉的遍数。
    1. 在消融的八个随机种子上，带早停（early stopping）运行未裁剪的变体。单靠这条停止规则能否防止崩溃？每批的遍数在训练过程中怎样变化？
    1. 也带早停运行裁剪的变体。在这次运行里，两种机制中哪一种限制了一批数据上的策略改变？这个答案对于把裁剪描述成信任域说了什么？

   *改编自 Joshua Achiam,
   [Spinning Up in Deep RL](https://github.com/openai/spinningup/blob/master/spinup/algos/pytorch/ppo/ppo.py),
   PPO 实现，在 `target_kl` 上早停。*

1. [code] **标准配方.** ●● 搭建 :numref:`subsec_ppo_vectorized` 所描述的循环：八个环境放在一个 `gym.vector.SyncVectorEnv` 里，每次更新步进 32 步，在 $32 \times 8$ 的矩形上做 GAE，切断处用评论家的价值，自动重置（autoreset）的那一步被掩掉，然后在矩形上走四轮，打乱成大小为 64 的小批量，每个小批量走一遍 `ppo_epochs`，用它自己标准化过的优势，并朝着各轮之前算好的 $\lambda$-回报目标走一步 `fit_value`。两个网络的学习率都用 $10^{-3}$。
    1. 训练三个随机种子，记录环境步，直到最近八个完成的回合平均至少达到 475。正确的实现大约需要 45,000 步，大多数随机种子在 35,000 到 55,000 之间：多于 :numref:`subsec_ppo_reuse` 里复用实验的四轮实验臂，那一支大约需要 25,000。
    1. 把评论家的学习率提高到 $10^{-2}$，即我们那个循环的学习率，演员保持 $10^{-3}$。正确的实现现在大约在 15,000 到 20,000 步达到 475，少于复用实验的任何一支。是哪个网络限制了 (a) 的运行？我们的循环用同样的两个学习率，不做向量化、也不用小批量，大约需要 35,000 到 40,000 步。短矩形改变了什么，使得每个环境步上策略被更新的频繁程度不同？
    1. 去掉自动重置那一步上的掩码。运行还学习吗？未掩码的版本把哪些转移加进了评论家的目标，为什么 CartPole 几乎注意不到它们？
   :exlabel:`ex_ppo-standard-recipe`

1. **单调改进界.** ●● 本题用 :citet:`Schulman.Levine.Abbeel.ea.2015` 的耦合论证推导 :eqref:`eq_trpo_bound`。取一个 $\gamma < 1$ 的无穷视界任务，并写下 $\pi = \pi_{\theta_{\textrm{old}}}$、$\tilde{\pi} = \pi_\theta$、$A = A^{\textrm{old}}$，以及 $\bar{A}(s) = \sum_a \tilde{\pi}(a \mid s)\, A(s, a)$。令 $\Delta_{\textrm{TV}} = \max_s D_{\textrm{TV}}\big(\pi(\cdot \mid s), \tilde{\pi}(\cdot \mid s)\big)$，其中全变差距离（total variation distance）为 $D_{\textrm{TV}}(p, q) = \frac{1}{2} \sum_a |p(a) - q(a)|$。
    1. 由 :eqref:`eq_perf_diff` 证明 $J(\theta) - J(\theta_{\textrm{old}}) = \sum_t \gamma^t \mathbb{E}_{s_t \sim \tilde{\pi}}\big[\bar{A}(s_t)\big]$，并且总体替代 :eqref:`eq_pop_surrogate` 是 $\bar{L}(\theta) = \sum_t \gamma^t \mathbb{E}_{s_t \sim \pi}\big[\bar{A}(s_t)\big]$，其中 $s_t \sim \pi$ 表示时刻 $t$ 在 $\pi$ 下的状态分布。
    1. 全变差距离为 $\Delta_{\textrm{TV}}$ 的两个分布可以耦合：存在 $(a, \tilde{a})$ 的一个联合分布（joint distribution），边缘分布（marginal）为 $\pi(\cdot \mid s)$ 与 $\tilde{\pi}(\cdot \mid s)$，并且在每个状态下 $P(a \neq \tilde{a}) \leq \Delta_{\textrm{TV}}$。用 $\mathbb{E}_{a \sim \pi}[A(s, a)] = 0$ 证明 $|\bar{A}(s)| \leq 2\Delta_{\textrm{TV}} A_{\max}$。
    1. 让两个策略从同一个起始状态出发，每一步用耦合的动作，并令 $m_t$ 计数 $t$ 之前两个动作不同的步数。在事件 $m_t = 0$ 上，两条轨迹直到时刻 $t$ 都重合。证明

       $$\big|\mathbb{E}_{s_t \sim \tilde{\pi}}[\bar{A}(s_t)] - \mathbb{E}_{s_t \sim \pi}[\bar{A}(s_t)]\big| \leq 4\Delta_{\textrm{TV}} \big(1 - (1 - \Delta_{\textrm{TV}})^t\big) A_{\max}.$$
    1. 对 $t$ 求和，得到

       $$\big|J(\theta) - J(\theta_{\textrm{old}}) - \bar{L}(\theta)\big| \leq \frac{4 \Delta_{\textrm{TV}}^2 \gamma A_{\max}}{(1-\gamma)^2},$$

       并用 $D_{\textrm{TV}}^2 \leq D_{\textrm{KL}}$ 完成证明。
    1. 在 $\gamma = 0.99$ 处计算系数 $4\gamma / (1-\gamma)^2$。用 (b) 证明 $\bar{L}(\theta) \leq 2\Delta_{\textrm{TV}} A_{\max} / (1-\gamma)$。借助 Pinsker 不等式（Pinsker's inequality）$D_{\textrm{KL}} \geq 2 D_{\textrm{TV}}^2$，证明这个界只有在 $\Delta_{\textrm{TV}} < (1-\gamma) / (4\gamma)$ 时才认证一次改进。一个被认证的步的 $\bar{L}(\theta)$ 以 $A_{\max}$ 为单位最大能有多大？把这个对 $\Delta_{\textrm{TV}}$ 的限制，与 Pinsker 不等式在某个状态上所允许的全变差 $\sqrt{\Delta_{\textrm{KL}} / 2}$ 比较，该状态的散度等于预算 $\Delta_{\textrm{KL}} = 0.01$，即 :citet:`Schulman.Levine.Abbeel.ea.2015` 在全部实验里所用的预算。
   :exlabel:`ex_ppo-monotonic-bound`

1. [extended] **用这些零件搭 TRPO.** ●● 把 `train_ppo` 里对 `ppo_epochs` 的调用换成一次 TRPO 更新 :cite:`Schulman.Levine.Abbeel.ea.2015`，解带约束的问题 :eqref:`eq_trpo_constraint`，$\Delta_{\textrm{KL}} = 0.01$，评论家和优势保持不变。把 `ac.policy` 的参数当成一个展平的向量，并冻结收集策略的动作概率 `action_probs(ac, b.obs)`，连同 `logp_old`。
    1. 计算替代目标 :eqref:`eq_surrogate` 在 $\theta_{\textrm{old}}$ 处的梯度 $\mathbf{g}$。写一个函数，返回 Fisher 向量积（Fisher-vector product）$F\mathbf{v}$，即这批状态上平均散度在 $\theta_{\textrm{old}}$ 处的海森矩阵作用在 $\mathbf{v}$ 上，做法是把该散度的梯度再求导一次。用梯度的有限差分（finite difference）核对它。
    1. 用十次共轭梯度（conjugate gradient）迭代近似求解 $F\mathbf{x} = \mathbf{g}$，并把这一步缩放到 $\xi\mathbf{x}$，其中 $\xi = \sqrt{2\Delta_{\textrm{KL}} / \mathbf{x}^\top F \mathbf{x}}$。把 $\xi$ 反复减半，直到测得的平均散度至多为 $\Delta_{\textrm{KL}}$，并且替代目标已经增加。
    1. 训练三个随机种子，并与 :numref:`subsec_ppo_ablation` 的裁剪运行比较：学习曲线、每次更新测得的散度，以及减半的次数。每种方法在每批上花费多少次梯度和 Fisher 向量计算？
    1. :citet:`Engstrom.Ilyas.Santurkar.ea.2020` 发现，当代码层面的选择对齐时，PPO 与 TRPO 表现相近。这里二者除了策略更新之外共享每一个选择。你的比较是否同意？
   :exlabel:`ex_ppo-trpo`

[讨论](https://d2l.discourse.group/t/36802)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §15.2]{.kicker}

信任域与近端策略优化（Trust Regions and Proximal Policy Optimization）<br>**参数距离与策略距离 · 重要性采样 · 性能差引理 · TRPO · PPO 裁剪 · 批量诊断**
:::
:::

::: {.slide title="为什么一步梯度浪费了一批四千步的数据（Why One Gradient Step Wastes a 4,000-Step Batch）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **信息提取不足：** 几千个转移所含的信号，远多于单个一阶步所能吸收的。
- **为什么朴素的多轮复用会失败：** $\theta$ 哪怕只更新一次，这批数据就来自一个更旧的策略 $\pi_{\theta_{\textrm{old}}}$，反复的无防护遍会把动作概率推进不可逆的崩溃。
:::

::: {.col .fig .big}
@fig:ch15-drl-single-vs-multi-epoch
:::
:::
:::

::: {.slide title="参数距离并不控制策略距离（Parameter Distance Does Not Control Policy Distance）"}
[策略空间的几何]{.kicker}

::: {.cols .vc}
::: {.col}
- 考虑一个单参数的伯努利（Bernoulli）策略 $\pi_\theta(a{=}1) = \sigma(\theta) = (1 + e^{-\theta})^{-1}$，两次相等的参数步 $\Delta \theta = 2$（Achiam，2017）：
  - 在 $\theta = 0$（斜率 $\sigma'(0) = 0.25$）：$\pi(a{=}1)$ 从 **$0.50 \to 0.88$** 跳起。
  - 在 $\theta = 6$（斜率 $\sigma'(6) \approx 0.0025$）：$\pi(a{=}1)$ 几乎不动，从 **$0.9975 \to 0.9997$**。
- **饱和陷阱：** 在 $\theta = 6$，得分 $\nabla_\theta \log \pi_\theta(a{=}1) = 1 - \sigma(6) \approx 0.0025$ 消失，而 $a{=}2$ 在 $400$ 次试验里只被采样一次，同策略的学习者就被困住。
:::

::: {.col .fig}
![](../img/mdl-rl-policy-vs-parameter.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="测度更换：在旧数据上评估新策略（Change of Measure: Evaluating New Policies on Old Data）"}
[重要性采样]{.kicker}

::: {.cols .vc}
::: {.col}
$$J(\theta) = \mathbb{E}_{\tau \sim P(\cdot;\, \theta_{\textrm{old}})}\Big[\frac{P(\tau; \theta)}{P(\tau; \theta_{\textrm{old}})}\, R(\tau)\Big]$$

- **物理量消去：** 初始分布 $\mu_0(s_0)$ 与转移动力学 $P(s_{t+1} \mid s_t, a_t)$ 在 $P(\tau; \theta) / P(\tau; \theta_{\textrm{old}})$ 里完全消去，留下 $\prod_{t=0}^{T-1} \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\textrm{old}}}(a_t \mid s_t)}$。
:::

::: {.col .fig}
@fig:ch15-drl-importance-cancellation
:::
:::
:::

::: {.slide title="为什么整条轨迹的重要性权重会爆炸（Why Whole-Trajectory Importance Weights Explode）"}
[视界的诅咒]{.kicker}

::: {.cols .vc}
::: {.col}
- **方差指数增长：** 即便每步比率 $\rho_t \in \{0.8, 1.2\}$ 的方差只有 $0.04$，乘积 $W_T = \prod_{t=0}^{T-1} \rho_t$ 的方差仍是 $\textrm{Var}(W_T) = 1.04^T - 1$。
- **500 步 CartPole 的崩溃：** 在 $T = 500$，$\textrm{Var}(W_T) = 3.3 \times 10^8$，于是单条轨迹主导这一批；PPO 改为只保留单步比率 $\rho_t(\theta)$。
:::

::: {.col .fig .big}
@fig:ch15-drl-ratio-explosion
:::
:::
:::

::: {.slide title="逐步替代目标（The Per-Step Surrogate Objective）"}
[局部近似]{.kicker}

为了去掉随视界指数增长的那一项，我们丢掉历史乘积 $\rho_0 \cdots \rho_{t-1}$（它修正时刻 $t$ 的状态分布），只保留**单步概率比** $\rho_t(\theta)$：

$$\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\textrm{old}}}(a_t \mid s_t)}, \qquad \hat{L}(\theta) = \frac{1}{N} \sum_{i=1}^n \sum_{t=0}^{T_i-1} \rho_t^i(\theta)\, \hat{A}_t^i$$

- **一阶一致性：** 在 $\theta = \theta_{\textrm{old}}$，每个比率都是 $\rho_t(\theta_{\textrm{old}}) = 1$，且 $\nabla_\theta \rho_t(\theta_{\textrm{old}}) = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$，所以 $\nabla_\theta \hat{L}(\theta_{\textrm{old}})$ 等于标准的策略梯度。
- **丢掉了什么：** 替代目标 $\hat{L}(\theta)$ 在*旧*策略的状态访问分布上，评估*新*策略的动作概率。
:::

::: {.slide title="性能差引理（The Performance Difference Lemma）"}
[回报的精确分解]{.kicker}

::: {.cols .vc}
::: {.col}
$$J(\theta) - J(\theta_{\textrm{old}}) = \frac{1}{1-\gamma} \sum_s d^{\pi_\theta}_\gamma(s) \sum_a \pi_\theta(a \mid s)\, A^{\textrm{old}}(s, a)$$

- **望远镜式证明（Kakade 与 Langford，2002）：** 把 $\gamma^t(r_t + \gamma V^{\textrm{old}}(s_{t+1}) - V^{\textrm{old}}(s_t))$ 加起来，呈望远镜式，得到 $R(\tau) - V^{\textrm{old}}(s_0)$。
- **替代目标的误差：** 总体替代 $\bar{L}(\theta)$ 只是用旧的状态占据 $d^{\pi_{\theta_{\textrm{old}}}}_\gamma(s)$ 替换新的 $d^{\pi_\theta}_\gamma(s)$。
:::

::: {.col .fig}
@fig:ch15-drl-perf-diff-lemma
:::
:::
:::

::: {.slide title="单调改进与信任域界（TRPO）（Monotonic Improvement and Trust Region Bounds (TRPO)）"}
[从理论到 TRPO]{.kicker}

::: {.cols .vc}
::: {.col}
- **Kakade–Langford / Schulman 界：** 真实改进 $J(\theta) - J(\theta_{\textrm{old}})$ 与 $\bar{L}(\theta)$ 之间的差距，被各状态上最坏情形的 KL 散度界住：
  $$J(\theta) \ge J(\theta_{\textrm{old}}) + \bar{L}(\theta) - \frac{4\gamma A_{\max}}{(1-\gamma)^2} \max_s D_{\textrm{KL}}(\pi_{\theta_{\textrm{old}}} \Vert \pi_\theta)$$
- **TRPO（Schulman 等人，2015）：** 因为 $\gamma=0.99$ 时 $4\gamma/(1-\gamma)^2 \approx 40{,}000$ 过于保守，TRPO 在平均 KL 约束 $\bar{D}_{\textrm{KL}} \le \Delta_{\textrm{KL}} = 0.01$ 下最大化 $\hat{L}(\theta)$，用的是共轭梯度。
:::

::: {.col .fig}
![](../img/mdl-rl-trust-region.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="PPO：策略比空间里的一阶裁剪（PPO: First-Order Clipping in Policy Ratio Space）"}
[近端策略优化]{.kicker}

::: {.cols .vc}
::: {.col}
- **PPO（Schulman 等人，2017）** 用一阶的裁剪替代（$\epsilon_{\textrm{clip}} = 0.2$）替换 TRPO 的二阶 Fisher 向量约束：
  $$L^{\textrm{CLIP}}(\theta) = \frac{1}{N} \sum_{i,t} \min\Big(\rho_t^i \hat{A}_t^i,\ \textrm{clip}(\rho_t^i, 1-\epsilon_{\textrm{clip}}, 1+\epsilon_{\textrm{clip}})\hat{A}_t^i\Big)$$
- **悲观下界：** $\hat{A}_t > 0$ 时，目标在 $\rho_t = 1 + \epsilon_{\textrm{clip}}$ 以上变平（梯度为零）；$\hat{A}_t < 0$ 时，它在 $1 - \epsilon_{\textrm{clip}}$ 以下变平，从而去掉把比率推出 $[0.8, 1.2]$ 的激励。
:::

::: {.col .fig}
![](../img/mdl-rl-ppo-clip.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="为什么比率仍然会离开这个带，以及熵奖励（Why Ratios Still Leave the Band—and the Entropy Bonus）"}
[优化上的细处]{.kicker}

::: {.cols .vc}
::: {.col}
- **共享网络的耦合与动量：** 一批里尚未裁剪的转移，会为已经裁剪的转移移动共享权重 $\theta$，而 Adam 的一阶矩累加器 $m_t$ 还会继续滑行。
- **不利一侧的斜率与熵奖励（`0.01`）：** 在不利一侧越过这个带的样本（$\hat{A} > 0$ 时 $\rho < 0.8$）保留把比率拉回来的斜率，而 $+\beta_H H(\pi_\theta)$ 让概率离开 $0$ 和 $1$。
:::

::: {.col .fig .big}
@fig:ch15-drl-clip-drift-entropy
:::
:::
:::

::: {.slide title="实现裁剪与未裁剪的替代目标（Implementing Clipped and Unclipped Surrogates）"}
[代码基本件]{.kicker}

我们同时实现裁剪的 PPO 目标，以及未裁剪的、按重要性加权的目标（$\rho_t \hat{A}_t$），好让消融在相同条件下比较它们：

@ppo-the-implementation-3

::: {.d2l-note}
在我们的 CartPole 设定里（`ActorCritic.mlp(4, 2)`，64 单元的 `tanh` 层，Adam 学习率 $10^{-2}$），GAE 取 $\gamma = 0.99$、$\lambda = 0.95$，`critic_steps = 20`，每八个回合的一批上演员走 `num_epochs = 20` 遍。
:::
:::

::: {.slide title="多轮的演员更新与实时诊断（Multi-Epoch Actor Updates and Live Diagnostics）" layout="tight" only="pytorch"}
[内层的轮循环]{.kicker}

在冻结的一批 `(obs, act, adv, logp_old)` 上，`num_epochs` 遍的每一遍之前，`ppo_epochs` 记下三个诊断标量——**裁剪比例**、**近似 KL** $\frac{1}{N}\sum (\log \pi_{\theta_{\textrm{old}}} - \log \pi_\theta)$，以及**策略熵**：

@-ppo-the-implementation-4[1-9]
:::

::: {.slide title="多轮的演员更新与实时诊断（续）（Multi-Epoch Actor Updates and Live Diagnostics (cont.)）" layout="tight" only="pytorch"}
[内层的轮循环]{.kicker}

每一遍在平均的裁剪替代加上熵奖励上更新演员，并记下这三个诊断：

@ppo-the-implementation-4[10-]
:::

::: {.slide title="多轮的演员更新与实时诊断（Multi-Epoch Actor Updates and Live Diagnostics）" layout="tight" only="jax"}
[内层的轮循环]{.kicker}

在冻结的一批 `(obs, act, adv, logp_old)` 上，`num_epochs` 遍的每一遍之前，`ppo_epochs` 记下三个诊断标量——**裁剪比例**、**近似 KL** $\frac{1}{N}\sum (\log \pi_{\theta_{\textrm{old}}} - \log \pi_\theta)$，以及**策略熵**：

@-ppo-the-implementation-4[1-14]
:::

::: {.slide title="多轮的演员更新与实时诊断（续）（Multi-Epoch Actor Updates and Live Diagnostics (cont.)）" layout="tight" only="jax"}
[内层的轮循环]{.kicker}

编译好的一步在更新之前返回测得的诊断；`ppo_epochs` 在填充后的一批上跑 `num_epochs` 个这样的步：

@ppo-the-implementation-4[15-]
:::

::: {.slide title="完整的 PPO 训练循环（The Complete PPO Training Loop）"}
[外层循环]{.kicker}

每一次外层迭代收集 8 个回合，冻结标准化的 GAE 优势（用拟合之前的评论家来评估）和旧的对数概率，把评论家朝着 $\lambda$-回报重新拟合 20 步，并运行 `ppo_epochs`：

@-ppo-the-implementation-5[1-10]
:::

::: {.slide title="完整的 PPO 训练循环（续）（The Complete PPO Training Loop (cont.)）"}
[外层循环]{.kicker}

每次迭代：展开、冻结优势和旧的对数概率、重新拟合评论家，然后跑演员的各轮：

@ppo-the-implementation-5[11-]
:::

::: {.slide title="批量复用把所需的环境步减半（Batch Reuse Halves the Environment Steps Required）"}
[样本效率]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 8 个随机种子上、以 $50{,}000$ 个环境步封顶，每批走 **4 轮**大约在 **$\sim 25{,}000$ 步**到达回报天花板（$475+$）——步数是 1 轮的一半，收集次数也是一半（1 轮需要 $\ge 50{,}000$ 步）。
- 每批 1 轮时，每个比率都是 $\rho_t = 1$，裁剪从不启动，PPO 就退化为带 GAE 的演员–评论家。
- 把复用从 4 轮增加到 20 轮，额外的加速很小，而在裁剪之下完全保持稳定。
:::

::: {.col .fig}
@!ppo-reuse-against-environment-steps-2
:::
:::
:::

::: {.slide title="消融：20 轮且没有裁剪时会怎样（Ablation: What Happens Without the Clip at 20 Epochs?）"}
[裁剪消融]{.kicker}

::: {.cols .vc}
::: {.col}
- 学习率 $10^{-2}$、每批 20 轮时，**每一个裁剪的 PPO 随机种子（8/8）**都到达 500，并把任务守在 250 以上。
- **没有裁剪**，反复的无防护遍把策略推进饱和：在 64 个随机种子上，大约 $20$ 次里只有 $\sim 1$ 次守住任务，**一半以死掉结束**，回报 $\sim 9$（把小车一直推向同一边，直到杆倒下）。
- 把演员学习率降低 $10\times$ 到 $10^{-3}$，可以防止未裁剪的崩溃，但把到达天花板的步数从 $24\text{k}$ 放慢到 $\sim 40\text{k}$。
:::

::: {.col .fig}
@!ppo-the-ablation-4

@!ppo-the-ablation-3
:::
:::
:::

::: {.slide title="监视 PPO：裁剪比例与近似 KL（Monitoring PPO: Clip Fraction and Approximate KL）"}
[训练诊断]{.kicker}

::: {.cols .vc}
::: {.col}
- 因为不论表现如何，策略梯度损失都停在零附近，我们监视一批内部 20 轮上的**裁剪比例**和**近似 KL**。
- 第 1 轮 $\rho_t = 1$，所以两者都是 $0$。在裁剪的 PPO 里，带外比例在第 5–6 轮附近达到峰值（$\sim 8$–$10\%$），到第 20 轮**回落到大约一半**。
- **为什么会下降？** 在*不利*一侧越过这个带的样本（$\hat{A} > 0$ 时 $\rho < 0.8$）保留未裁剪的梯度，被拉回带内。
:::

::: {.col .fig}
@!ppo-how-to-know-your-rl-is-broken-1
:::
:::
:::

::: {.slide title="策略熵的下降：裁剪与未裁剪的运行（Policy Entropy Decay: Clipped vs. Unclipped Runs）"}
[饱和诊断]{.kicker}

::: {.cols .vc}
::: {.col}
- **受控的果断：** 裁剪的 PPO 在 60 次更新里把策略熵从 $0.65$ 逐渐降到 $0.25\text{ nats}$，学会 CartPole，`entropy_coef = 0.01` 的奖励把这个下降放慢。
- **未裁剪的饱和：** 没有裁剪，策略熵迅速跌向 $0\text{ nats}$，反复的遍把动作概率推到 $0$ 和 $1$。
:::

::: {.col .fig}
@!ppo-training-diagnostics-1
:::
:::
:::

::: {.slide title="比率崩溃与有效样本量（Ratio Collapse and Effective Sample Size）" layout="tight"}
[重要性权重诊断]{.kicker}

::: {.cols .vc}
::: {.col}
- 在同一批初始数据上走 20 遍之后，裁剪的比率聚在 $1.0$ 附近，而未裁剪的比率堆积在 $0$ 和 $2 \approx 1/\pi_{\theta_{\textrm{old}}}(a^*)$ 附近。
:::

::: {.col .fig}
@!ppo-how-to-know-your-rl-is-broken-3
:::
:::
:::

::: {.slide title="比率崩溃与有效样本量（续）（Ratio Collapse and Effective Sample Size (cont.)）" layout="tight"}
[重要性权重诊断]{.kicker}

::: {.cols .vc}
::: {.col}
- **有效样本量（$N_{\textrm{eff}} = 1 / \sum_j \bar{w}_j^2$）：** 裁剪的 PPO 在第 20 轮仍保留这批的 **$N_{\textrm{eff}}/N \approx 96\%$–$97\%$**，而未裁剪的饱和把 $N_{\textrm{eff}}/N$ 砍到大约一半（$\approx 47\%$–$55\%$，接近 $\pi_{\theta_{\textrm{old}}}(a^* \mid s)$ 的调和平均）。
:::

::: {.col .fig}
@!ppo-how-to-know-your-rl-is-broken-4
:::
:::
:::

::: {.slide title="生产中的 PPO：向量化展开与切断处的自举（Production PPO: Vectorized Rollouts and Cut Bootstraps）"}
[系统架构]{.kicker}

生产实现（`cleanrl/ppo.py`）把 $N = 8$ 个并行环境步进一个固定视界 $T = 32$，形成 $32 \times 8$ 的展开矩形，在边缘自举，并在打乱的小批量上训练：

@!ppo-from-a-teaching-loop-to-a-real-one-1

::: {.d2l-note .warn}
**生产中的两个陷阱：** （1）在第 $T$ 步尚未结束的回合必须自举 $\hat{V}(s_T) \approx 100$，而不是零；（2）Gymnasium 的 `SyncVectorEnv` 在终止*之后*的那一步自动重置，所以那个转移必须从 GAE 里掩掉。
:::
:::

::: {.slide title="概念检查：裁剪阈值与切断（Concept Check: Clipping Thresholds and Truncation Cuts）"}
[检验你的理解]{.kicker}

用三个具体计算检验你的直觉：

1. **第一遍的恒等：** 在一批新数据的第 1 轮，优势 $\hat{A}_t$ 被标准化到均值 $0$、单位方差，$\rho_t(\theta_{\textrm{old}})$、$L^{\textrm{CLIP}}(\theta_{\textrm{old}})$ 和 $\nabla_\theta L^{\textrm{CLIP}}(\theta_{\textrm{old}})$ 各是什么？
2. **相对的带宽：** $\epsilon_{\textrm{clip}} = 0.2$ 且 $\hat{A}_t > 0$ 时，目标奖励把一个动作的概率提高，最多提高到哪个新概率 $\pi_\theta(a_t \mid s_t)$？比较 $\pi_{\theta_{\textrm{old}}} = 0.01$ 与 $\pi_{\theta_{\textrm{old}}} = 0.60$。
3. **忘记的切断自举：** 在 32 步展开的切断处，$\hat{V}(s_T) = 100$，$\gamma = 0.99$，$\lambda = 0.95$。若错误地把切断掩成终止（$\hat{V}(s_T) = 0$），GAE 优势在第 $T-1$ 步和第 $T-11$ 步各下降多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 每个 $\rho_t = 1$，所以 $L^{\textrm{CLIP}}(\theta_{\textrm{old}}) = \frac{1}{N}\sum \hat{A}_t = 0$，且 $\nabla_\theta L^{\textrm{CLIP}}(\theta_{\textrm{old}}) = \frac{1}{N}\sum \hat{A}_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$（精确的单步策略梯度）。
2. 罕见动作最多到 $1.2 \times 0.01 = \mathbf{0.012}$（绝对增益 $+0.002$），常见动作则到 $1.2 \times 0.60 = \mathbf{0.72}$（增益 $+0.12$）。
3. 在第 $T-1$ 步下降 $\gamma \hat{V}(s_T) = \mathbf{99}$；再早十步（$T-11$）下降 $(\gamma\lambda)^{10} \cdot 99 \approx \mathbf{54}$，错误地惩罚了切断之前的好动作。
:::
:::

::: {.slide title="小结：从 REINFORCE 到 PPO 的策略优化（Summary: Policy Optimization From REINFORCE to PPO）"}
[要点]{.kicker}

| 方法 | 每批的数据复用 | 步约束机制 | 优化代价 | 在 CartPole 上的表现（$50\text{k}$ 预算） |
| :--- | :--- | :--- | :--- | :--- |
| **演员–评论家 + GAE** | $1$ 遍（$\rho_t = 1$） | 可选的梯度范数裁剪 | $1$ 次一阶步 | 在 $50{,}000$ 步附近到达 $\sim 450$ |
| **未裁剪的重要性比** | 在 $\rho_t \hat{A}_t$ 上走 $K$ 遍 | 无（无防护的比率） | $K$ 次一阶步 | 在 $K=20$、$\eta=10^{-2}$ 时崩溃到回报 $\sim 9$ |
| **TRPO** | $1$ 次线搜索（line search）步 | 硬的平均 KL，$\bar{D}_{\textrm{KL}} \le \Delta_{\textrm{KL}}$ | 共轭梯度（$F\mathbf{x}=\mathbf{g}$） | 单调进展，每次更新的计算更高 |
| **裁剪的 PPO** | 在 $L^{\textrm{CLIP}}$ 上 $4$–$20$ 轮 | 单侧比率裁剪 $1 \pm \epsilon_{\textrm{clip}}$ | $K$ 次一阶 Adam 步 | 约 $25{,}000$ 步解出 CartPole（$475+$） |
:::
