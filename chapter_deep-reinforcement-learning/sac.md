# 软演员–评论家（Soft Actor-Critic）
:label:`sec_sac`

在 :numref:`sec_deeprl` 的末尾，一个策略网络（policy network）学会把摆甩上去并保持平衡，但那是在几十万个环境步之后。每一批（batch）1,600 步只驱动一次更新（update），然后就被丢掉。仿真器让这样的步很便宜。机械臂则不然：每一步都花真实的时间，磨损硬件，还可能弄坏东西。本节问的是，智能体（agent）怎样才能从几千步里学会同一个控制器（controller）。

我们已经见过的两个想法承担了大部分收益。回放（replay），即 :numref:`sec_dqn` 用来训练的、由过去转移（transition）组成的缓冲区，让每一次转移驱动许多次更新而不是一次，前提是评论家（critic）能从更旧的策略（policy）所选的动作（action）中学习。然后，:numref:`sec_deeprl` 的路径梯度（pathwise gradient）通过动作本身对该评论家求导，从而移动演员（actor）。深度确定性策略梯度（Deep Deterministic Policy Gradient, DDPG） :cite:`Lillicrap.Hunt.Pritzel.ea.2016` 把二者与一个确定性（deterministic）演员合在一起，结果很脆（brittle），因为一个顺着自己的评论家往上爬的演员，也顺着评论家的误差往上爬。双延迟深度确定性策略梯度（Twin Delayed DDPG, TD3） :cite:`Fujimoto.vanHoof.Meger.2018` 把其中很大一部分追溯到 :numref:`subsec_dqn-max-bias` 的最大化偏差（maximization bias），并训练两个评论家，信任较低的那一个。软演员–评论家（Soft Actor-Critic, SAC） :cite:`Haarnoja.Zhou.Abbeel.ea.2018,Haarnoja.Zhou.Hartikainen.ea.2018` 保留这两处修补，并加上第三个想法，即 :numref:`sec_regularized` 的熵奖励（entropy reward）。策略因为保持随机而得到报酬，所以对着自己的评论家训练的演员会继续探索（exploration），而不是坍缩到评论家当前所偏好的那个动作上。

用一句话说，SAC 把策略的熵（entropy）加进奖励（reward），从回放的转移里异策略（off-policy）地学习由此得到的价值（value），并通过演员自己采样的动作对评论家求导来移动演员。有两处需要小心。限制在 $[-2, 2]$ 里的力矩（torque）需要一个有界（bounded）的策略，并且密度（density）要正确，因为梯度（gradient）现在穿过动作。熵上的权重还必须配得上奖励的尺度，所以 SAC 把它学出来，而不是固定死。我们推导熵正则化（entropy-regularized）目标的评估步与改进步，建立并检查这个有界策略，把更新装配起来，然后测量摆需要多少步，以及评论家的预测能被信任多远。

```{.python .input #sac-setup}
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

```{.python .input #sac-soft-actor-critic-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #sac-soft-actor-critic-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #sac-soft-actor-critic-3}
%%tab pytorch
import copy
import gymnasium as gym
```

```{.python .input #sac-soft-actor-critic-3}
%%tab jax
import gymnasium as gym
```

```{.python .input #sac-soft-actor-critic-4}
%%tab pytorch
torch.set_num_threads(1)
```

贯穿全节的例子是 :numref:`sec_deeprl` 的 Pendulum。一个摆吊在电动转轴上。智能体观测 $(\cos\vartheta, \sin\vartheta, \dot\vartheta)$，其中 $\vartheta$ 是相对竖直向上的角度，并施加力矩 $u \in [-2, 2]$。每一步的代价是 $\vartheta^2 + 0.1\,\dot\vartheta^2 + 0.001\,u^2$，所以静止地吊在底部、$\vartheta = \pi$ 的摆每步代价 $\pi^2 \approx 9.9$，高于任何其他静止位置。一个回合（episode）持续 200 步。均匀随机的力矩回报（return）大约 $-1{,}200$，而一个甩上去并保持平衡的控制器回报大约 $-200$ 或更好。下面每一次运行最多取 20,000 个环境步，每种配置用三个随机种子（seed）训练；$c = 2$ 是动作的尺度。关于步数范围、以及某件事在各次运行里有多频繁的说法，都在每种配置的二十次运行上核对过。

```{.python .input #sac-soft-actor-critic-2}
%%tab pytorch, jax
num_env_steps, num_seeds, c = 20_000, 3, 2.0
```

## 最大熵目标（The Maximum-Entropy Objective）

### 作为奖励的熵（Entropy as Reward）

:numref:`sec_regularized` 让策略保持在一个固定的参考策略（reference policy）$\pi_{\textrm{ref}}$ 附近，做法是从期望（expectation）奖励里减去 $\beta\, D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$，其中 $\beta > 0$ 权衡散度（divergence）与奖励。当参考在 $|\mathcal{A}|$ 个动作上均匀时，$D_{\textrm{KL}}(\pi \Vert \textrm{uniform}) = \log|\mathcal{A}| - H(\pi)$，其中 $H(\pi) = -\mathbb{E}_{a \sim \pi}[\log \pi(a)]$ 是策略的熵。惩罚于是成为一个熵奖励，再加上一个任何策略都改变不了的常数。Pendulum 的力矩区间也是如此：$[-2, 2]$ 上的均匀密度的熵是 $\log 4 \approx 1.39$ 奈特（nat），这是该区间上任何密度里最大的，$\log 4$ 取代 $\log|\mathcal{A}|$ 的位置。SAC 在每一步都施加这个奖励：

$$
J(\pi) = \mathbb{E}_{\pi}\Big[ \sum_t \gamma^t \big( r_t + \beta\, H(\pi(\cdot \mid s_t)) \big) \Big].
$$
:eqlabel:`eq_maxent_objective`

智能体在它访问的每一个状态上，为每一奈特的熵收集 $\beta$ 个单位的奖励，所以*温度*（temperature）$\beta$ 的单位是每奈特的奖励。我们保留 :numref:`sec_regularized` 的字母 $\beta$。SAC 的论文写 $\alpha$，而在本书里 $\alpha$ 是时序差分（temporal-difference）学习的步长（step size）。

与 :numref:`sec_ppo` 里演员损失中可选的熵奖励不同，这一项是目标的一部分。它改变最优，最好的策略在好几个动作几乎一样好的地方保持随机。对连续动作，$H$ 是微分熵（differential entropy），即 $-\pi \log \pi$ 在一个密度上的积分，而集中在短于一的区间上的密度，其微分熵为负。最大熵强化学习（maximum-entropy reinforcement learning）比深度学习更早 :cite:`Ziebart.Maas.Bagnell.ea.2008`；SAC 是它的异策略演员–评论家（actor-critic）。

和本章的其他方法一样，SAC 交替两种步，正如广义策略迭代（generalized policy iteration）所做的那样（:numref:`fig_rl_gpi`）：评估把价值估计移向当前策略的价值，改进把策略移向这些估计所偏好的动作。熵改变了两种步。在任何网络出现之前，一个有两个动作的状态说明这是怎样发生的。

### 手算的两个动作（Two Actions by Hand）

取一个状态，两个动作的价值是 $Q = (1, 0)$，并令 $\beta = 0.5$。:numref:`sec_regularized` 表明，KL 正则化的（KL-regularized）最优把参考乘上 $e^{Q/\beta}$ 再重新归一化，其价值是 $\beta \log Z$。参考均匀时，

$$
\begin{aligned}
\pi^\star(a) &= \frac{e^{Q(a)/\beta}}{Z}, \qquad Z = \sum_a e^{Q(a)/\beta}, \\
\max_\pi \big(\mathbb{E}_\pi[Q] + \beta H(\pi)\big) &= \beta \log Z.
\end{aligned}
$$

这里 $\pi^\star = (e^2, 1)/(e^2 + 1) = (0.88, 0.12)$。它的熵是 $0.37$ 奈特，$\mathbb{E}_{\pi^\star}[Q] = 0.88$，所以软价值（soft value）是 $0.88 + 0.5 \cdot 0.37 = 1.06$，等于 $0.5 \log(e^2 + 1)$。软价值超过硬最大值 $1$：倾斜策略（tilted policy）放弃 $0.12$ 的期望价值，换来 $0.18$ 的熵奖励。还有第二件对后文要紧的事。括号项 $Q(a) - \beta \log \pi^\star(a)$ 对两个动作取同一个值，$1 + 0.5 \cdot 0.13$ 与 $0 + 0.5 \cdot 2.13$，都是 $1.06$。在最优处，一个采样的动作给出软价值，没有误差。下面这个单元把 $\pi^\star$ 与均匀策略、以及一个近乎贪心（greedy）的策略相比较：

```{.python .input #sac-soft-evaluation-one-new-term-in-the-target}
%%tab pytorch, jax
Q, beta = np.array([1.0, 0.0]), 0.5
pi_star = np.exp(Q / beta) / np.exp(Q / beta).sum()   # the tilted optimum
for name, pi in (('tilted', pi_star), ('uniform', np.array([0.5, 0.5])),
                 ('nearly greedy', np.array([0.99, 0.01]))):
    bracket = Q - beta * np.log(pi)        # one sampled action's soft value
    print(f'{name:>13}: pi = {pi.round(2)}, E[Q] + beta H = '
          f'{pi @ bracket:.3f}, bracket = {bracket.round(2)}')
print(f'beta log Z = {beta * np.log(np.exp(Q / beta).sum()):.3f}')
```

倾斜策略达到 $\beta \log Z = 1.063$，另外两个策略都达不到它，近乎贪心的是 $1.018$，均匀的是 $0.847$。在它们之下，括号项在两个动作之间不同，均匀策略相差一个单位，所以单个采样的动作给出它们软价值的一个有噪声的估计。只有在最优处，这个估计才是精确的。

### 软策略评估（Soft Policy Evaluation）
:label:`subsec_sac-soft-evaluation`

一个状态的软价值，把在那里收集到的熵和未来的奖励一起计入，$V^\pi(s) = \mathbb{E}_{a \sim \pi}\big[Q^\pi(s, a) - \beta \log \pi(a \mid s)\big]$，其中 $Q^\pi(s, a)$ 包含此后所有状态的熵奖励，但不包含 $s$ 自己的。:numref:`sec_actorcritic` 的评论家回归（regression）到一步目标 $r + \gamma V(s')$，在终止（terminal）状态截成 $r$。SAC 的评论家学习的是 $Q$，所以它需要下一状态的价值，并且要用 $Q$ 来表示，它从上式用一个采样的动作得到这个价值。令 $Q_{w^-}$ 为评论家 $Q_w$ 的一份缓慢变化的副本，即 :numref:`sec_dqn` 的目标网络（target network），它使回归目标不随每一次更新而移动。目标是

$$
\begin{aligned}
y &= r + \gamma\, \big(1 - \mathbf{1}(s' \textrm{ terminal})\big) \Big( Q_{w^-}(s', \tilde{a}') - \beta \log \pi_\theta(\tilde{a}' \mid s') \Big), \\
\tilde{a}' &\sim \pi_\theta(\cdot \mid s').
\end{aligned}
$$
:eqlabel:`eq_sac_target`

新增的一项，$-\beta \log \pi_\theta(\tilde{a}' \mid s')$，是 $s'$ 处的熵奖励，经由刚刚抽到的动作来估计。转移 $(s, a, r, s')$ 来自回放缓冲区（replay buffer），但 $\tilde{a}'$ 是从当前策略重新抽取的，因为 $V^\pi$ 是在被评估的策略下的期望。缓冲区提供发生过的事；策略提供它下一步会做什么。

一次抽取就估计当前策略的软价值，所以这一步是软策略评估。它不是 :numref:`sec_regularized` 的对数求和指数（log-sum-exp）备份（backup），后者计算的是倾斜最优的价值。二者只在当前策略就是那个最优时才一致，那时括号项对每个动作都相同，如两个动作的情形。软评估就是对一份被熵奖励增广了的奖励做普通的策略评估，所以 :numref:`sec_valueiter` 的论证适用：评估算子每用一次，就把最大误差收缩一个因子 $\gamma$，反复使用收敛到 $Q^\pi$。这个论证需要有界的增广奖励，所以熵和奖励一样必须有界。动作有限个时这成立，密度保持有界的连续策略也成立，我们假定如此。

### 软策略改进（Soft Policy Improvement）
:label:`subsec_sac-soft-improvement`

改进步同样来自 :numref:`sec_regularized`，那里表明，任何策略的正则化目标都比最优的价值短少一个 KL 散度：

$$
\mathbb{E}_{\pi}[r] - \beta\, D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}}) = \beta \log Z - \beta\, D_{\textrm{KL}}(\pi \Vert \pi^\star),
$$
:eqlabel:`eq_sac_kl_identity`

其中 $\pi^\star \propto \pi_{\textrm{ref}}\, e^{r/\beta}$ 是倾斜最优（tilted optimum）。把 $r$ 换成 $Q(s, \cdot)$，参考取均匀，在一个状态上最大化 $\mathbb{E}_\pi[Q] + \beta H(\pi)$，就等于最小化 $D_{\textrm{KL}}\big(\pi \Vert e^{Q/\beta}/Z\big)$，因为二者相差 $\beta \log Z$，而它不依赖于 $\pi$。网络策略通常表示不了这个倾斜分布，所以 SAC 把它移向族中在这个散度下最近的成员，即*反向 KL 投影*（reverse-KL projection）。在这个方向上，散度惩罚策略放在 $e^{Q/\beta}$ 很小之处的任何质量，所以当倾斜分布有两个分开的峰时，一个高斯（Gaussian）会落在其中一峰上，而不是摊在两峰之上（:numref:`subsec_kl_direction`）。把动作写成噪声的可微（differentiable）函数，就给出演员损失（loss）

$$
\begin{aligned}
L_{\pi}(\theta) &= \mathbb{E}_{s \sim \mathcal{D},\, z}\Big[ \beta \log \pi_\theta\big(\tilde{a}_\theta(s, z) \mid s\big) - Q_{w}\big(s, \tilde{a}_\theta(s, z)\big) \Big], \\
\tilde{a}_\theta(s, z) &= c \tanh\big(\mu_\theta(s) + \sigma_\theta(s)\, z\big),
\end{aligned}
$$
:eqlabel:`eq_sac_actor`

其中 $z \sim \mathcal{N}(0, I)$，状态从回放缓冲区 $\mathcal{D}$ 抽取。这个损失是一个新动作的软价值的相反数，所以降低它会同时提高评论家的价值和熵；压缩（squash）$c \tanh$ 把动作留在范围内，是下一部分的主题。它的梯度就是 :numref:`sec_deeprl` 的路径梯度。对高斯动作 $a = \mu + \sigma z$，这个梯度是 $\nabla_\mu \mathbb{E}[Q(a)] = \mathbb{E}[Q'(\mu + \sigma z)]$：它穿过动作求导，而不是给得分加权，在那一节的例子里，它的单样本方差（variance）是 $1.0$，而得分函数（score function）是 $21.75$。它需要一个对动作可微的评论家。动作离散时，改为对各个动作把期望加起来。

若每个状态上的最大化都是精确的，改进步就会处处提高软价值。

**命题.** 设奖励和熵有界，族 $\Pi$ 包含 $\pi_{\textrm{old}}$，并且允许每个状态上的策略独立选取，就像一张表那样。若 $\pi_{\textrm{new}}(\cdot \mid s)$ 在每个 $s$ 上对 $\Pi$ 最大化 $\mathbb{E}_{a \sim \pi}\big[ Q^{\pi_{\textrm{old}}}(s, a) \big] + \beta H(\pi(\cdot \mid s))$，则处处 $V^{\pi_{\textrm{new}}} \geq V^{\pi_{\textrm{old}}}$。

**证明.** 把 $\pi_{\textrm{new}}$ 在 $s_t$ 的熵写成 $H_t$。因为 $\pi_{\textrm{old}} \in \Pi$，在 $s_0 = s$ 处的最优性，再加上 $Q^{\pi_{\textrm{old}}}(s, a) = r(s, a) + \gamma\, \mathbb{E}[V^{\pi_{\textrm{old}}}(s_1)]$，给出

$$
\begin{aligned}
V^{\pi_{\textrm{old}}}(s) &\leq \mathbb{E}_{a \sim \pi_{\textrm{new}}}\big[ Q^{\pi_{\textrm{old}}}(s, a) - \beta \log \pi_{\textrm{new}}(a \mid s) \big] \\
&= \mathbb{E}_{\pi_{\textrm{new}}}\big[ r_0 + \beta H_0 + \gamma\, V^{\pi_{\textrm{old}}}(s_1) \big].
\end{aligned}
$$

把同一个不等式用到 $V^{\pi_{\textrm{old}}}(s_1)$，再到 $V^{\pi_{\textrm{old}}}(s_2)$，如此 $n$ 次，得到 $V^{\pi_{\textrm{old}}}(s) \leq \mathbb{E}_{\pi_{\textrm{new}}}\big[ \sum_{t < n} \gamma^t (r_t + \beta H_t) \big] + \gamma^n\, \mathbb{E}\big[V^{\pi_{\textrm{old}}}(s_n)\big]$。价值有界，所以最后一项随 $n \to \infty$ 消失，而这个和趋于 $V^{\pi_{\textrm{new}}}(s)$。$\blacksquare$

SAC 在评论家仍在学习时，对每个损失只走一步梯度，所以这个命题描述的是精确算法，不是我们运行的循环；:citet:`Haarnoja.Zhou.Abbeel.ea.2018` 在他们的附录 B 里给出完整论证。

## 压缩高斯策略（The Squashed Gaussian Policy）

### 裁剪与路径梯度（Clipping and the Pathwise Gradient）

:numref:`sec_deeprl` 的高斯策略抽取一个无界的力矩，让环境把它裁剪（clipping）到 $[-2, 2]$。这对得分函数估计器没有损害，因为它从不对动作求导。SAC 的路径梯度估计器要求导，裁剪造成两个问题。区间之外，裁剪的导数为零，所以越过边界的样本不给演员梯度，即便在边界力矩就是最好动作的状态上也是如此。而且裁剪把每个边界之外的全部概率都移到边界本身上，所以裁剪后的分布在那里没有密度，:eqref:`eq_sac_target` 和 :eqref:`eq_sac_actor` 里的 $\log \pi$ 没有定义。一个有界分布，带一个从高斯出发的光滑、可逆（invertible）映射，把两个问题都去掉。:numref:`fig_rl_clip_vs_tanh` 把裁剪和我们将用的映射 $2 \tanh u$ 并排放在一起。

![把高斯样本 $u$ 裁剪或压缩到 $[-2, 2]$。（a）裁剪在界外斜率为零，所以那里的样本不给演员梯度；$2 \tanh u$ 处处斜率为正。（b）对 $u \sim \mathcal{N}(0.7, 0.8^2)$，裁剪把超出上界的概率，大约 $0.05$，移到单个动作 $a = 2$ 上，裁剪后的分布在那里没有密度；压缩则在整个区间上给出密度。](../img/mdl-rl-clip-vs-tanh.svg)
:label:`fig_rl_clip_vs_tanh`

### tanh 变量替换（The Tanh Change of Variables）

抽取 $u \sim \mathcal{N}\big(\mu_\theta(s), \sigma_\theta(s)^2\big)$ 并压缩它，$a = c \tanh u$。这个映射光滑且递增，所以 $u$ 附近的一个短区间和它在 $a$ 附近的像有相同的概率，而像短一个因子 $da/du = c\,(1 - \tanh^2 u)$。因此 $a$ 的密度是高斯密度除以这个因子，逐个坐标（coordinate）：

$$
\log \pi(a \mid s) = \sum_i \Big[ \log \mathcal{N}\big(u_i;\, \mu_i, \sigma_i\big) - \log\big(1 - \tanh^2 u_i\big) - \log c \Big].
$$
:eqlabel:`eq_tanh_logdet`

和里的每一项，都为了一个坐标的压缩而修正高斯对数密度。:numref:`fig_rl_squashed_density` 对一个均值和展宽显示这个效果。在 $a = 2$ 附近，压缩把 $u$ 的整个上尾塞进动作的一个短区间，所以密度在那里上升。没有这项修正，表达式就漏掉了这个压缩，积分是 $1.13$ 而不是 $1$。

![压缩高斯。（a）$u \sim \mathcal{N}(0.7, 0.8^2)$ 的密度。（b）动作 $a = 2\tanh u$ 的密度。带有 :eqref:`eq_tanh_logdet` 的雅可比（Jacobian）项时，密度积分为 1，并在 $a = 2$ 附近上升，压缩把 $u$ 的上尾压进一个短区间。没有这一项时，表达式是在 $\operatorname{arctanh}(a/2)$ 处读取的高斯密度，积分为 1.13，漏掉了那一堆积。](../img/mdl-rl-squashed-density.svg)
:label:`fig_rl_squashed_density`

$\log c$ 这一项不改变演员的梯度，但它把每一个对数密度，连同所报告的熵以及目标里的项 $\beta \log \pi$，都移动 $\log 2 \approx 0.69$ 奈特。我们保留它，这样所报告的熵就是实际力矩分布的熵。

策略网络是 :numref:`sec_deeprl` 的 `GaussianHead`。一个*主干*（trunk）计算特征（feature），一个线性层（linear layer）把它们映射到均值 $\mu_\theta(s)$，而 `state_std=True` 时第二个线性层给出 $\log \sigma_\theta(s)$，钳制（clamp）到 $[-5, 2]$。SAC 需要依赖于状态的展宽（spread），因为它的熵奖励在每个状态上支付：在顶部保持平衡的摆需要窄的策略，正在被甩上去的摆可以用宽的，单个共享的 $\sigma$ 无法两者兼备。主干用两层 64 单元的修正线性单元（rectified linear unit, ReLU），即下面评论家的形状，代替 :numref:`sec_deeprl` 的单层 tanh；已发表的 SAC 实现用同样的形状、256 个单元。在我们的运行里钳制从不生效，$\log \sigma$ 保持在大约 $-3.5$ 以上，去掉它不改变结果。我们留着它作为防护：它让 $\sigma$ 离开零，这样目标里的 $\log\pi$ 就不会因为展宽坍缩而爆掉。它并不给压缩后动作的熵加上界，一个远越过压缩的均值仍然会把熵压下去。常见实现钳制到 $[-20, 2]$。

`SquashedGaussianPolicy` 包住这个头。`sample` 抽取 $u = \mu + \sigma z$，并返回压缩后的动作及其对数概率，二者都可微，供损失使用。`log_prob_u` 从采样器保留的、压缩之前的 $u$ 计算 :eqref:`eq_tanh_logdet`，所以可微路径上不出现反双曲正切。`act` 为环境抽取一个 NumPy 动作，`act_logp` 返回这样的动作及其对数概率，供本节末尾的测量使用，二者的样本 $u$ 都来自 `_draw`；`act_greedy` 返回压缩后的均值 $c \tanh \mu_\theta(s)$。这个类被存进库，因为下一节要复用它。

```{.python .input #sac-the-change-of-variables}
%%tab pytorch
class SquashedGaussianPolicy(nn.Module):  #@save
    """d2l.GaussianHead with SAC's network (two ReLU layers and a
    state-dependent standard deviation), squashed through
    a = scale * tanh(u)."""
    def __init__(self, obs_dim, act_dim, hidden=64, scale=2.0, seed=None):
        super().__init__()
        with d2l.seeded(seed):
            trunk = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
            self.policy = d2l.GaussianHead(obs_dim, act_dim, hidden,
                                           state_std=True, trunk=trunk)
        self.scale = scale

    def log_prob_u(self, u, mean, std):
        """log pi at a = scale tanh(u), from the pre-squash u the sampler
        keeps."""
        logdet = 2 * (np.log(2) - u - nn.functional.softplus(-2 * u))
        return (torch.distributions.Normal(mean, std).log_prob(u)
                - logdet - np.log(self.scale)).sum(-1)

    def sample(self, obs):
        """A reparameterized action and its log-probability, differentiable."""
        mean, std = self.policy(obs)
        u = mean + std * torch.randn_like(std)
        return self.scale * torch.tanh(u), self.log_prob_u(u, mean, std)

    @torch.inference_mode()
    def _draw(self, obs, rng):
        """A pre-squash sample u with the head's mean and std, from numpy
        states and the noise of rng."""
        mean, std = self.policy(torch.as_tensor(obs))
        noise = rng.standard_normal(mean.shape, dtype=np.float32)
        return mean + std * torch.as_tensor(noise), mean, std

    def act(self, obs, rng):
        """A sampled action, numpy in and out."""
        return self.scale * np.tanh(self._draw(obs, rng)[0].numpy())

    @torch.inference_mode()
    def act_logp(self, obs, rng):
        """A sampled action and its log-probability, numpy in and out."""
        u, mean, std = self._draw(obs, rng)
        return (self.scale * np.tanh(u.numpy()),
                self.log_prob_u(u, mean, std).numpy())

    @torch.inference_mode()
    def act_greedy(self, obs, rng=None):
        """The squashed mean scale * tanh(mean), numpy in and out."""
        mean = self.policy(torch.as_tensor(obs))[0].numpy()
        return self.scale * np.tanh(mean)
```

```{.python .input #sac-the-change-of-variables}
%%tab jax
class SquashedGaussianPolicy(nnx.Module):  #@save
    """d2l.GaussianHead with SAC's network (two ReLU layers and a
    state-dependent standard deviation), squashed through
    a = scale * tanh(u)."""
    def __init__(self, obs_dim, act_dim, hidden=64, scale=2.0, seed=None):
        rngs = nnx.Rngs(d2l.get_key() if seed is None else seed)
        trunk = nnx.Sequential(
            d2l.Linear(obs_dim, hidden, rngs=rngs), jax.nn.relu,
            d2l.Linear(hidden, hidden, rngs=rngs), jax.nn.relu)
        self.policy = d2l.GaussianHead(obs_dim, act_dim, hidden,
                                       state_std=True, trunk=trunk, rngs=rngs)
        self.scale = scale

    def log_prob_u(self, u, mean, std):
        """log pi at a = scale tanh(u), from the pre-squash u the sampler
        keeps."""
        logdet = 2 * (jnp.log(2.0) - u - jax.nn.softplus(-2 * u))
        return (jax.scipy.stats.norm.logpdf(u, mean, std)
                - logdet - jnp.log(self.scale)).sum(-1)

    def sample(self, obs, key):
        """A reparameterized action and its log-probability, differentiable."""
        mean, std = self.policy(obs)
        u = mean + std * jax.random.normal(key, std.shape)
        return self.scale * jnp.tanh(u), self.log_prob_u(u, mean, std)

    def _draw(self, obs, rng):
        """A pre-squash sample u with the head's mean and std, from numpy
        states and the noise of rng."""
        mean, std = d2l.forward_np(self.policy, obs)   # compiled forward
        noise = rng.standard_normal(mean.shape, dtype=np.float32)
        return mean + std * noise, mean, std

    def act(self, obs, rng):
        """A sampled action, numpy in and out."""
        return self.scale * np.tanh(self._draw(obs, rng)[0])

    def act_logp(self, obs, rng):
        """A sampled action and its log-probability, numpy in and out."""
        u, mean, std = self._draw(obs, rng)
        return (self.scale * np.tanh(u),
                np.asarray(self.log_prob_u(u, mean, std)))

    def act_greedy(self, obs, rng=None):
        """The squashed mean scale * tanh(mean), numpy in and out."""
        return self.scale * np.tanh(d2l.forward_np(self.policy, obs)[0])
```

:begin_tab:`jax`
`act` 与 `act_logp` 共用的 `_draw`，以及 `act_greedy`，都通过 `d2l.forward_np` 运行这个头。它为每个网络编译一次前向传播（forward pass），并在每次调用时读取当前参数（parameter）（:numref:`sec_utils`），所以一次一个状态地行动，更新之后不需要重新编译。
:end_tab:

在 `log_prob_u` 内部，高斯项和雅可比项先在动作坐标上求和，然后才对这批做任何平均。一个求和、一个平均，对 Pendulum 的单个坐标给出正确答案，对每一个更大的动作空间则给出错误答案。

### 数值稳定的对数行列式（A Numerically Stable Log-Determinant）

直接形式 `log(1 - tanh(u)**2)` 在 $\tanh u$ 接近 $1$ 时是两个几乎相等的数相减，而当 float32 把 $\tanh u$ 舍入成恰好 $1$ 时它就失败。因为 $1 - \tanh^2 u = 4 e^{-2u} / (1 + e^{-2u})^2$，取对数得到

$$
\log\big(1 - \tanh^2 u\big) = 2\, \big( \log 2 - u - \operatorname{softplus}(-2u) \big),
$$
:eqlabel:`eq_tanh_logdet_stable`

这是一个对每一个 $u$ 都成立的恒等式，不涉及几乎相等的数相减；`log_prob_u` 用的就是它。下面的 float32 计算比较直接形式、一种常见的加上 $10^{-6}$ 的防护形式，以及稳定形式：

```{.python .input #sac-the-stable-form-and-what-the-epsilon-hides-1}
%%tab pytorch, jax
u = np.float32([0, 3, 8, 10, 20])
t = np.tanh(u)
with np.errstate(divide='ignore'):
    naive = np.log(1 - t ** 2)
guarded = np.log(1 - t ** 2 + np.float32(1e-6))
stable = 2 * (np.log(np.float32(2)) - u - np.logaddexp(np.float32(0), -2 * u))
print(f'{"u":>4} {"naive":>10} {"guarded":>10} {"stable":>10}')
for row in zip(u, naive, guarded, stable):
    print(f'{row[0]:4.0f} {row[1]:10.4f} {row[2]:10.4f} {row[3]:10.4f}')
```

直接形式在 $u = 8$ 处已经略有偏差，那里 float32 为 $1 - \tanh^2 u$ 剩下的位数很少，并且从 $u = 10$ 起它是 $-\infty$。防护避免了无穷，但它在 $u = 8$ 处高出不止一奈特，并且从 $u = 10$ 起停在 $\log 10^{-6} = -13.8155$，所以它不再登记进一步的饱和（saturation）。于是所报告的熵以及 :eqref:`eq_sac_actor` 的熵项会出错，而回报曲线看起来正常。

归一化（normalization）给出变量替换的第二项独立核对。我们在动作的一张细网格上计算密度，在这张网格上反转压缩，并用梯形法则（trapezoid rule）对 :eqref:`eq_tanh_logdet` 积分，带雅可比项和不带都做：

```{.python .input #sac-the-stable-form-and-what-the-epsilon-hides-2}
%%tab pytorch, jax
def squashed_logp(a, mu, sigma, logdet=True):
    up = np.arctanh(a / c)          # only here: the training path keeps u
    lp = (-0.5 * ((up - mu) / sigma) ** 2 - np.log(sigma)
          - 0.5 * np.log(2 * np.pi))
    if logdet:
        lp -= 2 * (np.log(2) - up - np.logaddexp(0, -2 * up)) + np.log(c)
    return lp

a_grid = np.linspace(-c + 1e-6, c - 1e-6, 200_001)
for m, s in ((0.0, 0.5), (0.7, 0.8)):
    w = np.trapezoid(np.exp(squashed_logp(a_grid, m, s)), a_grid)
    wo = np.trapezoid(np.exp(squashed_logp(a_grid, m, s, False)), a_grid)
    print(f'mu = {m}, sigma = {s}: integrates to {w:.6f} with the '
          f'log-det, {wo:.3f} without')
```

有这项修正时，两种设定下密度都积分到 $1.000000$；没有它，积分是 $1.65$ 和 $1.13$。这个误差几乎不改变 Pendulum 上的回报，却让每一个所报告的熵都错了，而这项核对不用任何训练就能发现它。网格在 $\pm c$ 之前 $10^{-6}$ 处停下，那里 $\operatorname{arctanh}$ 为无穷，所以核对用的是适中的 $\sigma$。

## 算法（The Algorithm）

### 双评论家与 Polyak 目标（Twin Critics and Polyak Targets）

有噪声的估计的最大值向上偏（:numref:`subsec_dqn-max-bias`）：同一价值的两个独立估计，各自偏离一个均值为零、标准差（standard deviation）为 $\sigma$ 的噪声，它们的最大值平均超出该价值大约 $0.56\sigma$。一个顺着自己评论家的梯度往上爬的演员，连续地做着同一件事。它移向评论家碰巧高估了价值的动作，自举（bootstrap）把这个误差带进下一个目标。遵循 TD3，SAC 从不同的初始化（initialization）训练两个评论家 $Q_{w_1}$ 和 $Q_{w_2}$，并在目标里用它们的逐点最小值，

$$
y = r + \gamma\, \big(1 - \mathbf{1}(s' \textrm{ terminal})\big) \Big( \min_{j=1,2} Q_{w_j^-}(s', \tilde{a}') - \beta \log \pi_\theta(\tilde{a}' \mid s') \Big),
$$
:eqlabel:`eq_sac_target_twin`

在演员损失 :eqref:`eq_sac_actor` 里也是如此，那里 $\min_j Q_{w_j}$ 替换 $Q_w$。两个评论家都回归到同一个目标 $y$。它们不一致的地方，最小值相信较低的那一个，所以这是一个刻意悲观（pessimistic）的估计。本节末尾我们测量这种悲观代价是什么、又防止了什么。

每个评论家有一份目标副本 $w_j^-$，如深度 Q 网络（Deep Q-Network, DQN）那样，但这份副本并不像 :numref:`sec_dqn` 那样每 250 个环境步被覆盖一次。每次更新之后，它向在线（online）权重移动一小段比例 $\nu$：

$$w_j^- \leftarrow \nu\, w_j + (1 - \nu)\, w_j^-, \qquad \nu = 0.005.$$

这个*Polyak 平均*（Polyak averaging）是一个指数移动平均（exponential moving average），半衰期（half-life）为 $\ln 2/\nu \approx 139$ 次更新，所以回归目标缓慢漂移，而不是停着不动然后跳一下。只有评论家有副本。目标里的动作 $\tilde{a}'$ 来自当前策略，目标不需要对这个动作再做额外平滑，因为随机策略在自己的展宽上把目标平均掉了。:numref:`fig_rl_sac_update` 显示一次更新的各块怎样连起来。

![一次 SAC 更新。上排：软目标 $y$，由目标评论家在 $s'$ 处从当前演员新抽取的动作 $\tilde a'$ 上计算（两者的最小值，再减去 $\beta \log \pi_\theta(\tilde a' \mid s')$）。中排：评论家把 $Q_{w_j}(s, a)$ 回归到 $y$。下排：演员损失经由评论家和新抽取的动作 $\tilde a$ 到达演员（红色，路径梯度），温度在同一个对数概率上有自己的损失；橙色虚线箭头是 Polyak 更新，是唯一写入目标评论家的边。](../img/mdl-rl-sac-update.svg)
:label:`fig_rl_sac_update`

### 自动温度（Automatic Temperature）
:label:`subsec_sac-temperature`

固定的 $\beta$ 固定了奖励与熵之间的兑换率，而正确的兑换率取决于奖励的单位。把每个奖励乘以 $10$，对最优策略的效果与把 $\beta$ 除以 $10$ 相同（练习 :exref:`ex_sac-quadratic-critic`），所以为一个任务调好的温度，用到以其他单位度量的同一任务上就是错的。第二篇 SAC 论文 :cite:`Haarnoja.Zhou.Hartikainen.ea.2018` 改为固定熵。它要求的是最好的策略，并且该策略在所访问状态上的熵至少为目标熵（target entropy）$\bar H$，

$$\max_\pi \; \mathbb{E}_\pi\Big[\sum_t \gamma^t r_t\Big] \quad \textrm{subject to} \quad \mathbb{E}_{s}\big[H(\pi(\cdot \mid s))\big] \geq \bar H,$$

并把 $\beta$ 当作这个约束（constraint）的 Lagrange 乘子（Lagrange multiplier）。常见选择是 $\bar H = -\dim \mathcal{A}$，这里是 $-1$ 奈特。这个乘子通过对

$$J(\beta) = -\log\beta \; \mathbb{E}_{s \sim \mathcal{D},\, a \sim \pi_\theta}\big[\log \pi_\theta(a \mid s) + \bar H\big],$$

做梯度下降（gradient descent）来学习，它对 $\log\beta$ 的导数是 $\hat H - \bar H$，即这批的熵估计 $\hat H = -\mathbb{E}[\log \pi_\theta]$ 超出目标的部分。因此，策略比目标更随机时，一步就降低 $\beta$，这使放弃随机变得更便宜；比目标更不随机时，就提高 $\beta$。我们学习 $\log\beta$，使 $\beta$ 保持为正，从 $\beta = 1$ 出发，这是常见实现的默认值，并用自适应矩估计（Adam），学习率（learning rate）与网络相同，为 $3 \times 10^{-4}$。梯度保持符号时，Adam 每步大约把一个参数移动一个学习率，所以只要熵停在目标之上，$\log \beta$ 每次更新大约下降 $3 \times 10^{-4}$。6,000 次更新之后，这预测 $\beta \approx e^{-1.8} \approx 0.17$，我们将把它与测得的轨迹比较。

第一篇 SAC 论文已经训练两个评论家，外加一个单独的状态价值网络。这里搭建的算法没有价值网络（value network），并学习自己的温度，如第二篇论文；这是常见实现所用的版本。

### 更新步与循环（The Update Step and the Loop）

:numref:`sec_dqn` 的回放缓冲区 `d2l.ReplayBuffer` 把转移 $(s, a, r, s', \textrm{term})$ 存在预分配的数组里。`add` 存入一次转移，缓冲区满了就覆盖最旧的，`sample` 均匀地抽取一批并作为 `d2l.Batch` 返回。它的动作列存的是整数。`ReplayBufferC` 把这一列加宽成浮点向量，其他什么都不改。和策略一样，它被存下来，因为下一节要复用它。

```{.python .input #sac-nothing-here-needs-a-ratio-1}
%%tab pytorch, jax
class ReplayBufferC(d2l.ReplayBuffer):  #@save
    """d2l.ReplayBuffer with the action column widened to float vectors."""
    def __init__(self, capacity, obs_dim, act_dim):
        super().__init__(capacity, obs_dim)
        self.act = np.zeros((capacity, act_dim), np.float32)
```

SAC 不靠重要性比（importance ratio）做异策略学习。评论家目标 :eqref:`eq_sac_target_twin` 不依赖于收集这次转移的策略，因为下一个动作是重新抽取的，演员损失也抽取自己的动作。回放仍然改变损失在其上取平均的状态分布，因为缓冲区里的状态是更旧的策略访问的，而且没有动作概率的比去修正这一点。

:numref:`sec_deeprl` 的 `ActorCritic` 容器，即一个策略配上一个状态价值网络和它的优化器（optimizer），装不下 SAC，SAC 有的是动作价值（action-value）评论家、它们的目标副本和温度。`SoftActorCritic` 持有演员、一份评论家列表和一份目标副本列表、$\log\beta$，以及各一个 Adam 优化器，分别给演员、评论家和 $\log\beta$。`beta=None` 时温度被学习，从 $\beta = 1$ 出发；一个数则把它固定。`beta` 把温度作为标量数组返回。`min_q` 计算一份评论家列表上的最小值，默认是在线的那些，`q_np` 对 NumPy 输入做同样的事，供末尾的测量使用。

```{.python .input #sac-nothing-here-needs-a-ratio-2}
%%tab pytorch
class SoftActorCritic:
    """One actor, a list of action-value critics, their frozen copies, and
    the temperature beta = exp(log_beta), learned if beta is None."""
    def __init__(self, actor, qs, targets, lr, beta=None):
        self.actor, self.qs, self.targets = actor, qs, targets
        self.opt_pi = torch.optim.Adam(actor.parameters(), lr=lr)
        self.opt_q = torch.optim.Adam(
            [p for q in qs for p in q.parameters()], lr=lr)
        start = 1.0 if beta is None else beta   # a learned beta starts at 1
        self.log_beta = torch.tensor(float(np.log(start)),
                                     requires_grad=beta is None)
        self.opt_beta = (torch.optim.Adam([self.log_beta], lr=lr)
                         if beta is None else None)

    @property
    def beta(self):
        """The temperature exp(log_beta), a scalar tensor without gradient."""
        return self.log_beta.detach().exp()

    def min_q(self, obs, act, nets=None):
        """min_j Q_j(s, a) over the online critics, or over `nets`."""
        x = torch.cat([obs, act], -1)
        return torch.min(torch.stack(
            [q(x).squeeze(-1) for q in (self.qs if nets is None else nets)]),
            0).values

    def q_np(self, obs, act):
        """min_j Q_j(s, a), numpy in and out."""
        with torch.inference_mode():
            return self.min_q(torch.as_tensor(obs),
                              torch.as_tensor(act)).numpy()
```

```{.python .input #sac-nothing-here-needs-a-ratio-2}
%%tab jax
class SoftActorCritic(nnx.Module):
    """One actor, a list of action-value critics, their frozen copies, and
    the temperature beta = exp(log_beta), learned if beta is None."""
    def __init__(self, actor, qs, targets, lr, beta=None):
        self.actor = actor
        self.qs, self.targets = nnx.List(qs), nnx.List(targets)
        self.opt_pi = nnx.Optimizer(actor, optax.adam(lr), wrt=nnx.Param)
        self.opt_q = nnx.Optimizer(self.qs, optax.adam(lr), wrt=nnx.Param)
        self.learn_beta = beta is None
        start = 1.0 if beta is None else beta   # a learned beta starts at 1
        self.temp = nnx.Dict(log_beta=nnx.Param(jnp.log(start)))
        self.opt_beta = nnx.Optimizer(self.temp, optax.adam(lr),
                                      wrt=nnx.Param)

    @property
    def beta(self):
        """The temperature exp(log_beta), a scalar array."""
        return jnp.exp(self.temp.log_beta[...])

    def min_q(self, obs, act, nets=None):
        """min_j Q_j(s, a) over the online critics, or over `nets`."""
        nets = self.qs if nets is None else nets
        x = jnp.concatenate([obs, act], -1)
        return jnp.min(jnp.stack([q(x).squeeze(-1) for q in nets]), 0)

    def q_np(self, obs, act):
        """min_j Q_j(s, a), numpy in and out, through compiled forwards."""
        x = np.concatenate([obs, act], -1)
        return np.min([d2l.forward_np(q, x) for q in self.qs], 0)[..., 0]
```

`make_critic` 搭建一个评论家，一个从拼接后的状态和动作到一个数的网络，两层 64 单元的 ReLU。`make_sac` 搭建一个智能体，其目标副本一开始等于它们的评论家。

```{.python .input #sac-the-update-step-and-the-loop-1}
%%tab pytorch
def make_critic(in_dim):
    """Q(s, a) from the concatenated state and action."""
    return nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(),
                         nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

def make_sac(seed, obs_dim, act_dim, num_critics=2, lr=3e-4, beta=None):
    """A seeded agent whose target critics start as copies of the critics."""
    torch.manual_seed(seed)
    actor = SquashedGaussianPolicy(obs_dim, act_dim)
    qs = [make_critic(obs_dim + act_dim) for _ in range(num_critics)]
    return SoftActorCritic(actor, qs, [copy.deepcopy(q) for q in qs], lr,
                           beta)
```

```{.python .input #sac-the-update-step-and-the-loop-1}
%%tab jax
def make_critic(in_dim, *, rngs):
    """Q(s, a) from the concatenated state and action."""
    return nnx.Sequential(d2l.Linear(in_dim, 64, rngs=rngs), jax.nn.relu,
                          d2l.Linear(64, 64, rngs=rngs), jax.nn.relu,
                          d2l.Linear(64, 1, rngs=rngs))

def make_sac(seed, obs_dim, act_dim, num_critics=2, lr=3e-4, beta=None):
    """A seeded agent whose target critics start as copies of the critics."""
    rngs = nnx.Rngs(seed)          # one stream: the actor's key, then critics
    actor = SquashedGaussianPolicy(obs_dim, act_dim, seed=rngs())
    qs = [make_critic(obs_dim + act_dim, rngs=rngs)
          for _ in range(num_critics)]
    return SoftActorCritic(actor, qs, [nnx.clone(q) for q in qs], lr, beta)
```

一次更新遵循 :numref:`fig_rl_sac_update`，三个函数盛着它的损失。`soft_target` 在来自当前策略的一个新动作上计算目标 :eqref:`eq_sac_target_twin`；它是回归的数据，所以没有梯度流入它。`critic_loss` 把每一个评论家回归到那同一个目标，`actor_loss` 是 :eqref:`eq_sac_actor`，用评论家的最小值，作用在一个新的重参数化（reparameterized）动作上；它还返回对数概率，温度的损失再拿去用。

```{.python .input #sac-the-update-step-and-the-loop-2}
%%tab pytorch
def soft_target(agent, rew, next_obs, term, beta, gamma):
    """eq_sac_target_twin at a fresh action from the live policy."""
    with torch.no_grad():                     # the critic target is data
        a2, logp2 = agent.actor.sample(next_obs)
        return rew + gamma * (1 - term) * (
            agent.min_q(next_obs, a2, agent.targets) - beta * logp2)

def critic_loss(qs, obs, act, y):
    """Squared error of every critic against the one shared target y."""
    x = torch.cat([obs, act], -1)
    return sum(((q(x).squeeze(-1) - y) ** 2).mean() for q in qs)

def actor_loss(actor, min_q, obs, beta):
    """beta log pi - min_j Q_j at a fresh reparameterized action; also
    returns log pi."""
    a, logp = actor.sample(obs)
    return (beta * logp - min_q(obs, a)).mean(), logp
```

```{.python .input #sac-the-update-step-and-the-loop-2}
%%tab jax
def soft_target(agent, rew, next_obs, term, beta, gamma, key):
    """eq_sac_target_twin at a fresh action from the live policy."""
    a2, logp2 = agent.actor.sample(next_obs, key)
    return rew + gamma * (1 - term) * (
        agent.min_q(next_obs, a2, agent.targets) - beta * logp2)

def critic_loss(qs, obs, act, y):
    """Squared error of every critic against the one shared target y."""
    x = jnp.concatenate([obs, act], -1)
    return sum(((q(x).squeeze(-1) - y) ** 2).mean() for q in qs)

def actor_loss(actor, min_q, obs, beta, key):
    """beta log pi - min_j Q_j at a fresh reparameterized action; also
    returns log pi."""
    a, logp = actor.sample(obs, key)
    return (beta * logp - min_q(obs, a)).mean(), logp
```

`sac_step` 执行这次更新。评论家在 `critic_loss` 上走一步，然后演员在 `actor_loss` 上走一步。若智能体学习 $\beta$，温度就用演员的对数概率在 $J(\beta)$ 上走一步。最后目标评论家移动 $\nu$，代码里叫 `polyak`。这一步返回 $\log\pi_\theta$ 的批均值，它的相反数估计策略的熵，并把它留在设备（device）上，这样训练（training）循环就不必等待每一次更新。

```{.python .input #sac-one-update-1}
%%tab pytorch
def descend(opt, loss):
    """One optimizer step on a loss."""
    opt.zero_grad()
    loss.backward()
    opt.step()

def sac_step(agent, obs, act, rew, next_obs, term, gamma, polyak,
             target_entropy):
    """One SAC update: soft critic regression, pathwise actor step, Polyak
    averaging, and, if the agent learns beta, one temperature step toward
    the target entropy. Returns the batch mean of log pi."""
    beta = agent.beta
    y = soft_target(agent, rew, next_obs, term, beta, gamma)
    descend(agent.opt_q, critic_loss(agent.qs, obs, act, y))
    loss_pi, logp = actor_loss(agent.actor, agent.min_q, obs, beta)
    descend(agent.opt_pi, loss_pi)
    if agent.opt_beta is not None:   # entropy above target: beta falls
        descend(agent.opt_beta, -agent.log_beta * (logp.detach().mean()
                                                   + target_entropy))
    with torch.no_grad():                     # Polyak: the drifting copy
        for q, tnet in zip(agent.qs, agent.targets):
            for pt, pq in zip(tnet.parameters(), q.parameters()):
                pt.lerp_(pq, polyak)
    return logp.detach().mean()
```

```{.python .input #sac-one-update-1}
%%tab jax
@nnx.jit
def sac_step(agent, obs, act, rew, next_obs, term, key, gamma, polyak,
             target_entropy):
    """One SAC update: soft critic regression, pathwise actor step, Polyak
    averaging, and, if the agent learns beta, one temperature step toward
    the target entropy. Returns the batch mean of log pi."""
    k1, k2 = jax.random.split(key)
    beta = agent.beta
    y = soft_target(agent, rew, next_obs, term, beta, gamma, k1)
    agent.opt_q.update(agent.qs, nnx.grad(critic_loss)(agent.qs, obs, act, y))
    grads, logp = nnx.grad(actor_loss, has_aux=True)(agent.actor,
                                                     agent.min_q, obs, beta, k2)
    agent.opt_pi.update(agent.actor, grads)
    if agent.learn_beta:          # entropy above target: beta falls
        grads = nnx.grad(lambda temp: -temp.log_beta[...] * (
            logp.mean() + target_entropy))(agent.temp)
        agent.opt_beta.update(agent.temp, grads)
    for q, tnet in zip(agent.qs, agent.targets):   # Polyak: the drifting copy
        nnx.update(tnet, optax.incremental_update(
            nnx.state(q, nnx.Param), nnx.state(tnet, nnx.Param), polyak))
    return logp.mean()
```

:begin_tab:`pytorch`
`descend` 在一个损失上走一步优化器；`lerp_` 把每个目标权重向它的评论家移动 `polyak` 那么大的一段比例。
:end_tab:

:begin_tab:`jax`
`sac_step` 用 `nnx.jit` 编译，所以它接收的是这批的数组和一个随机键，而不是一个 `d2l.Batch`。`nnx.grad` 对每个损失关于它的第一个参数求导，即评论家或演员；目标 `y` 作为数据进入评论家的损失。批的形状从不改变，所以这一步只编译一次。`optax.incremental_update` 计算每个评论家的参数与其副本的参数的 Polyak 平均。
:end_tab:

`train_sac` 在 Pendulum 上运行一个智能体。开头 `warmup` 步取均匀随机的力矩；此后由演员来行动，每一个环境步之后跟 `utd` 次更新。这个*更新对数据比*（update-to-data ratio）是每个环境步所走的梯度步数。循环存的是 `terminated`，不是 `truncated`。Pendulum 从不终止，它的回合只在 200 步的时限处结束，所以存下的标志永远是零，评论家跨过切断处自举，正如时限所要求的（:numref:`sec_deeprl`）。每个回合结束时，循环交出步数、该回合的回报、该回合各次更新上 $-\log\pi_\theta$ 的均值作为熵的估计，以及当前的 $\beta$。更新比和缓冲区是参数，这样下面每一个实验都用这同一个循环，它就是 :numref:`sec_dqn` 里 `train_dqn` 的异策略循环，换成连续动作。`make_update` 把 `sac_step` 绑到智能体上，并把采样到的 `d2l.Batch` 变成数组。它还给这次运行的采样噪声设下随机种子，所以一次运行单独跑和排在其他运行之后跑，结果相同。

```{.python .input #sac-one-update-2}
%%tab pytorch
def make_update(agent, seed, **hp):
    """sac_step bound to the agent, on a d2l.Batch; seeds this run's
    sampling noise."""
    torch.manual_seed(seed)
    def update(b):
        return sac_step(agent, *map(torch.as_tensor, (
            b.obs, b.act, b.rew, b.next_obs, b.term)), **hp)
    return update
```

```{.python .input #sac-one-update-2}
%%tab jax
def make_update(agent, seed, **hp):
    """sac_step bound to the agent, on a d2l.Batch; every update folds its
    count into this run's key, for fresh sampling noise."""
    step_fn = nnx.cached_partial(sac_step, agent)
    key, n = jax.random.key(seed), 0
    def update(b):
        nonlocal n
        n += 1
        return step_fn(*map(jnp.asarray, (b.obs, b.act, b.rew, b.next_obs,
                                          b.term)),
                       jax.random.fold_in(key, n), **hp)
    return update
```

:begin_tab:`jax`
`nnx.cached_partial` 把智能体绑到编译好的这一步上，只绑一次，所以循环不必在每次调用时遍历智能体的模块（module）。
:end_tab:

```{.python .input #sac-the-update-step-and-the-loop-3}
%%tab pytorch, jax
def train_sac(seed, agent, buffer, num_env_steps, utd=1, warmup=1_000,
              batch_size=256, gamma=0.99, polyak=0.005, target_entropy=-1.0):
    """SAC on Pendulum: `warmup` uniformly random steps, then `utd` updates
    per environment step. Yields (env step, episode return, policy
    entropy, beta) at the end of every episode."""
    update = make_update(agent, seed, gamma=gamma, polyak=polyak,
                         target_entropy=target_entropy)
    rng, env = np.random.default_rng(seed), gym.make('Pendulum-v1')
    scale, act_dim = agent.actor.scale, buffer.act.shape[1]
    obs, ep_return = env.reset(seed=seed)[0], 0.0
    logp_sum, n_upd = 0.0, 0
    for t in range(1, num_env_steps + 1):
        a = (rng.uniform(-scale, scale, act_dim).astype(np.float32)
             if t <= warmup else agent.actor.act(obs, rng))
        next_obs, rew, terminated, truncated, _ = env.step(a)
        buffer.add(obs, a, rew, next_obs, float(terminated))
        obs, ep_return = next_obs, ep_return + rew
        for _ in range(utd if t >= warmup else 0):
            logp_sum = logp_sum + update(buffer.sample(batch_size, rng))
            n_upd += 1
        if terminated or truncated:   # read the device sum once per episode
            yield (t, ep_return, float(-logp_sum / n_upd) if n_upd else np.nan,
                   float(agent.beta))
            obs, ep_return = env.reset()[0], 0.0
            logp_sum, n_upd = 0.0, 0
```

`run_arm` 在若干随机种子上训练一种配置，并把智能体留作后面的测量。它的缓冲区保存一次运行的每一次转移。我们从双评论家、学习温度的两种配置开始：20,000 步、每个环境步一次更新，以及 4,000 步、每步十次更新。

```{.python .input #sac-one-update-3}
%%tab pytorch, jax
def run_arm(seeds, num_env_steps, utd=1, num_critics=2, beta=None):
    """Train one SAC configuration per seed. Returns the agents and, per
    seed, an array of per-episode rows (step, return, entropy, beta)."""
    agents = [make_sac(seed, 3, 1, num_critics, beta=beta) for seed in seeds]
    runs = [np.array(list(train_sac(seed, agent,
                                    ReplayBufferC(num_env_steps, 3, 1),
                                    num_env_steps, utd=utd)))
            for seed, agent in zip(seeds, agents)]
    return agents, runs

seeds, agents, runs = range(num_seeds), {}, {}
agents['UTD 1'], runs['UTD 1'] = run_arm(seeds, num_env_steps)
agents['UTD 10'], runs['UTD 10'] = run_arm(seeds, 4_000, utd=10)
```

## 样本效率与校准（Sample Efficiency and Calibration）

### 回报对环境步（Return against Environment Steps）
:label:`subsec_sac-sample-efficiency`

图上是每个回合的回报，对最近五个回合取平均，横轴是环境步，$-200$ 标成一个甩上去并保持平衡的控制器的水平。`crossings` 列出一个实验臂（arm）的每个随机种子上，一次运行的五回合平均首次达到这个水平的步，由 :numref:`sec_actorcritic` 的 `d2l.steps_to` 找到；`inf` 会标记一次从未达到的运行。

```{.python .input #sac-sample-efficiency-on-the-axis-that-bills}
%%tab pytorch, jax
def crossings(arm):
    """Per seed of an arm, the env step at which the five-episode average
    return first reaches -200."""
    return ', '.join(f'{d2l.steps_to(r, -200, 5):.0f}' for r in runs[arm])

grid = np.arange(1_000, num_env_steps + 1, 200)
curves = {arm: d2l.on_grid(runs[arm], grid, 1, smooth=5) for arm in runs}
curves['UTD 10'][:, grid > 4_000] = np.nan      # those runs end at 4,000
d2l.plot_curves(curves, x=grid / 1000, xlabel='thousand environment steps',
                ylabel='episode return', reference=-200)
for arm in runs:
    print(f'{arm}: steps to a five-episode average of -200, per seed '
          f'{crossings(arm)}')
```

每个环境步一次更新时，每个随机种子都在大约五千到一万一千个环境步之后越过 $-200$。带学习基线（baseline）的 REINFORCE 在同一任务上越过同一水平，要到几十万步之后（:numref:`sec_deeprl`），多出一到两个数量级。三个变化解释了这个差别。回放让每一个环境步都推动一次梯度步，而 REINFORCE 把 1,600 步花在一次更新上。自举目标让评论家从单次转移学习，而不是从整段回报学习。路径梯度则把评论家关于价值如何随力矩变化的知识，直接送进演员。

曲线上升之前，它们先下降。随机预热力矩下的回合回报大约 $-1{,}200$；一旦演员接手，回报在 1,500 到 3,000 步之间掉到大约 $-1{,}600$，比随机更差，然后才爬上来。两种行为都可能付出这么多代价。演员可能把摆转起来，承担速度代价，也可能把摆按在底部，承担最大的角度代价。为了把它们分开，我们测量一个策略对摆做了什么：`behavior` 跑十个回合，报告平均回报、$\cos\vartheta$ 的均值（底部为 $-1$，顶部为 $1$），以及平均速率 $|\dot\vartheta|$。三个固定控制器作为参照：零力矩、一个始终沿运动方向以力矩 $2\,\mathrm{sign}(\dot\vartheta)$ 推的旋转控制器，以及一个对抗每一次运动的阻尼（damping）控制器 $-2\tanh(2\dot\vartheta)$。

```{.python .input #sac-return-against-environment-steps-1}
%%tab pytorch, jax
def behavior(policy, num_episodes=10, seed=0):
    """Mean return, cos(theta) and |theta dot| over a policy's episodes."""
    env, rng = gym.make('Pendulum-v1'), np.random.default_rng(seed)
    env.reset(seed=seed)
    ret, states = 0.0, []
    for _ in range(num_episodes):
        obs, done = env.reset()[0], False
        while not done:
            obs, rew, terminated, truncated, _ = env.step(policy(obs, rng))
            done, ret = terminated or truncated, ret + rew
            states.append(obs)
    s = np.array(states)
    return ret / num_episodes, s[:, 0].mean(), np.abs(s[:, 2]).mean()

policies = {'zero torque': lambda obs, rng: np.zeros(1, np.float32),
            'spin': lambda obs, rng: 2 * np.sign(obs[2:]),
            'damp': lambda obs, rng: -2 * np.tanh(2 * obs[2:])}
```

我们把它们与每个随机种子的演员在 2,000 步之后、正处于下跌中段时比较，也与一个训练好的智能体比较。因为每次运行都设下自己的随机种子，把一个随机种子再训练 2,000 步，就是重走它上面那次运行的开头。我们测量演员的平均动作 $c \tanh \mu_\theta(s)$：

```{.python .input #sac-return-against-environment-steps-2}
%%tab pytorch, jax
for seed in seeds:
    agent = make_sac(seed, 3, 1)
    for _ in train_sac(seed, agent, ReplayBufferC(2_000, 3, 1), 2_000):
        pass
    policies[f'SAC at 2k, seed {seed}'] = agent.actor.act_greedy
policies['SAC at 20k, seed 0'] = agents['UTD 1'][0].actor.act_greedy
print(f'{"policy":>18} {"return":>8} {"cos theta":>10} {"|theta dot|":>12}')
for name, policy in policies.items():
    ret, cos, speed = behavior(policy)
    print(f'{name:>18} {ret:8.0f} {cos:10.2f} {speed:12.2f}')
```

2,000 步之后，每个演员都把摆保持在底部附近，$\cos\vartheta$ 大约 $-0.9$，并且几乎静止，速率大约每秒一弧度或更低。它的行为像阻尼控制器，而那是三个参照里得分最差的，训练好的智能体则把摆保持在顶部附近。旋转控制器以非常不同的运动赚到相近的回报，又快，$\cos\vartheta$ 又接近零，没有任何演员表现出这一点。所以演员先学会阻尼摆动，这把摆留在它代价最高的位置上，然后才学会向它注入能量并把它甩上去。全部二十次运行里，演员在 2,000 步之后的平均动作都以同样的方式把摆按在底部。一个可能的原因，我们没有单独检验过：年轻的评论家只把代价向前传播了几步，而在几步之内，一个动作所改变的是速度代价和力矩代价，所以阻尼看起来最好。

第二条曲线每个环境步做十次更新。它在 2,400 到 4,000 个环境步之后越过 $-200$，而每步一次更新是 5,400 到 11,200，大约少了 2.5 倍。它的下跌来得更早，靠近 1,200 步，到 1,600 步就消失了。省下的环境步花费的是计算：直到越过之前，更高的比大约多走三倍的梯度步，而整个 4,000 步的运行要走 30,000 步，大约是 20,000 步那次运行的 19,000 步的 1.6 倍。更高的更新比用计算换交互，这正是机械臂想要的交换。2,400 步以下，这条路上剩下的收益已经很少，因为开头 1,000 步是随机的，五回合平均在第 2,000 步之前也不可能达到 $-200$。在更难的任务上，这种交换遇到两个限度。一个是下面要考察的高估。另一个是*首因偏差*（primacy bias）：一个网络在它最初的几次转移上更新很多次，把它们拟合得太紧，以至于从后来的数据里学得很差，而时不时重置网络、同时保留缓冲区，是一种标准的补救 :cite:`Nikishin.Schwarzer.DOro.ea.2022`。

### 熵与温度（Entropy and Temperature）
:label:`subsec_sac-entropy`

为了看学习到的温度做了什么，我们把它与固定的 $\beta = 0.2$ 比较，这是许多实现所用的值，再跑三次，每个环境步一次更新：

```{.python .input #sac-entropy-and-temperature-1}
%%tab pytorch, jax
agents['beta = 0.2'], runs['beta = 0.2'] = run_arm(seeds, num_env_steps,
                                                    beta=0.2)
print(f'beta = 0.2: steps to -200, per seed {crossings("beta = 0.2")}')
```

固定温度在与学习温度相同的步数范围内越过 $-200$，二者都没有稳定地更早越过。二者的熵估计，对照 $-1$ 奈特的目标：

```{.python .input #sac-the-entropy-the-policy-keeps-1}
%%tab pytorch, jax
pair = {'learned beta': runs['UTD 1'], 'beta = 0.2': runs['beta = 0.2']}
grid = np.arange(2_000, num_env_steps + 1, 200)
d2l.plot_curves({arm: d2l.on_grid(r, grid, 2, smooth=5)
                 for arm, r in pair.items()},
                x=grid / 1000, xlabel='thousand environment steps',
                ylabel='policy entropy (nats)', reference=-1)
for arm, r in pair.items():
    print(f'{arm}: entropy over the last 20 episodes, per seed '
          f'{np.round([np.nanmean(x[-20:, 2]) for x in r], 2)}')
```

学习温度下，熵从一奈特以上稳定下降到目标上，并从大约 15,000 步起停在目标附近。固定 $\beta = 0.2$ 时，它在甩起正在被学习的时候掉到零以下零点几奈特，然后又升回来。摆一旦平衡，评论家在最佳力矩附近几乎是平的，所以展宽只花费很少的价值：对一个关于动作二次、曲率（curvature）为 $h$ 的评论家，最好的高斯方差为 $\beta/h$（练习 :exref:`ex_sac-quadratic-critic`），更平的评论家允许更宽的策略。在 20,000 步时，回升仍在进行，所以固定温度下的最终熵取决于运行何时停下。两种配置的温度，用对数刻度：

```{.python .input #sac-entropy-and-temperature-2}
%%tab pytorch, jax
d2l.plot_curves({arm: d2l.on_grid(r, grid, 3) for arm, r in pair.items()},
                x=grid / 1000, xlabel='thousand environment steps',
                ylabel='temperature beta', yscale='log')
print('learned beta, median over seeds at 2k, 7k and 20k steps:',
      np.median(d2l.on_grid(pair['learned beta'], [2_000, 7_000, 20_000], 3),
                axis=0).round(3))
```

直到大约 10,000 步，学习到的 $\beta$ 在对数刻度上从 $1$ 沿一条直线下降：熵超出目标时，Adam 每次更新大约走一个学习率。运行越过 $-200$ 时它靠近 $0.2$，接近 6,000 次更新后 $0.17$ 的预测。熵一旦达到目标，下降就变慢，$\beta$ 停在百分之几。通过在评论家变平时降低 $\beta$，学习到的温度去掉了熵的下跌和回升；它并不改变摆被学会的速度。

训练回报来自随机策略，因为熵是该策略所最大化的一部分。我们也评估每个训练好的智能体的平均动作 $c\tanh\mu_\theta(s)$，各二十个回合：

```{.python .input #sac-the-entropy-the-policy-keeps-2}
%%tab pytorch, jax
env = gym.make('Pendulum-v1')
for arm in runs:
    greedy_return, cost = [], []
    for seed, agent in zip(seeds, agents[arm]):
        env.reset(seed=100 + seed)
        g = d2l.evaluate(env, agent.actor.act_greedy, num_episodes=20)
        env.reset(seed=100 + seed)
        s = d2l.evaluate(env, agent.actor.act, num_episodes=20,
                         rng=np.random.default_rng(1000 + seed))
        greedy_return.append(g)
        cost.append(g - s)
    print(f'{arm:>10}: mean action {np.round(greedy_return)}, '
          f'cost of sampling {np.round(cost, 1)}')
```

每个智能体的平均动作回报大约在 $-120$ 到 $-190$ 之间，改为从策略里采样，回报至多改变大约十分。学习到的、依赖状态的展宽，以很小的回报代价保持策略随机。

### 评论家校准（Critic Calibration）
:label:`subsec_sac-calibration`

演员顺着自己的评论家往上爬，所以评论家的误差就变成演员的误差。为了看两个评论家的最小值是否做了它被造出来要做的事，我们把一个回合第一个状态上的预测，与策略随后收集到的东西比较。对每个智能体，我们跑二十个随机回合，把 $\min_j Q_{w_j}(s_0, a_0)$ 记在实现的折扣软回报旁边，$r_0 + \sum_{t \geq 1} \gamma^t \big(r_t - \beta \log \pi_\theta(a_t \mid s_t)\big)$，这正是软评论家所预测的。实现的回报还计入 $-\beta \log \pi_\theta(a_0 \mid s_0)$，其均值是 $s_0$ 处熵的 $\beta$ 倍，对这些智能体大小在 $0.1$ 以下。它在第 200 步停下，而评论家跨过时限自举，预测的是没有尽头的回报；缺掉的尾部是 $\gamma^{200} \approx 0.13$ 乘以第 200 步的价值，对一个平衡的摆这接近零。

对于没有最小值的评论家，我们以每个环境步十次更新训练单评论家智能体，这正是上面双评论家学得最快的设定：

```{.python .input #sac-critic-calibration-1}
%%tab pytorch, jax
agents['single'], runs['single'] = run_arm(seeds, 4_000, utd=10,
                                            num_critics=1)
print(f'single critic, UTD 10: steps to -200, per seed '
      f'{crossings("single")}')
```

单评论家在与这个比下的双评论家相同的步数范围内达到 $-200$，所以回报分不开二者。校准分得开：

```{.python .input #sac-honest-promises-predicted-against-delivered}
%%tab pytorch, jax
def calibration(agent, seed, gamma=0.99, num_episodes=20):
    """Mean predicted min_j Q(s0, a0) and mean realized discounted soft
    return, at the agent's temperature beta."""
    rng, env = np.random.default_rng(seed), gym.make('Pendulum-v1')
    env.reset(seed=seed)
    beta, preds, softs = float(agent.beta), [], []
    for _ in range(num_episodes):
        obs, done, disc, soft = env.reset()[0], False, 1.0, 0.0
        a, logp = agent.actor.act_logp(obs, rng)
        preds.append(float(agent.q_np(obs, a)))
        while not done:
            obs, rew, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            soft += disc * (rew - beta * logp)
            disc *= gamma
            if not done:
                a, logp = agent.actor.act_logp(obs, rng)
        softs.append(soft)
    return np.mean(preds), np.mean(softs)

for name, arm in (('twin, UTD 1', 'UTD 1'), ('twin, UTD 10', 'UTD 10'),
                  ('single, UTD 10', 'single')):
    for seed, agent in zip(seeds, agents[arm]):
        pred, soft = calibration(agent, 200 + seed)
        print(f'{name:>14}, seed {seed}: predicted {pred:7.1f}, '
              f'realized {soft:7.1f}, gap {pred - soft:+6.1f}')
```

双评论家的最小值在几乎每一次运行上都停在实现的回报以下，在其余运行上至多高出几点。单评论家在每一次运行上预测得都比双评论家最小值多，在大多数运行上比实现的回报多。每种配置的二十次运行上，这些符号都如所述成立，而差距的大小在各次运行之间相差几十点。因此最小值防止了单评论家在这里表现出的高估，而最小值本身预测得太少；在 Pendulum 上二者都不改变回报。更高的更新比是否让单评论家高估得更多，是练习 :exref:`ex_sac-update-ratio` 的题目。

摆现在从几千个环境步里被学会，更高的更新比用计算换进一步的环境步。每一次转移仍然只教给评论家一个数，即一次回归的目标，即便每个环境步十次更新，甩起也花了几千次转移。一个把秋千推过几次的人，能预测它下一步会去哪里。:numref:`sec_model_based` 问的是，一个从自己的转移里学会摆的物理的智能体，能否凭几百次转移规划（planning）出甩上去的路。

## 小结

SAC 用一个异策略的演员–评论家最大化奖励加熵。软策略评估把 $-\beta \log \pi$ 加进评论家的自举目标，软策略改进则用穿过评论家的路径梯度，把演员移向 $e^{Q/\beta}$ 的反向 KL 投影。tanh 压缩使动作保持有界，它的对数密度需要变量替换项，并以稳定形式计算。带 Polyak 平均副本的双评论家使评论家不至于高估，学习到的温度把熵保持在一个目标上，而不是固定奖励与熵之间的兑换率。在 Pendulum 上，SAC 在每步一次更新时大约五千到一万一千个环境步内甩起，十次更新时大约三千步内甩起，比 REINFORCE 少一到两个数量级。

## 练习

1. **目标里的熵.** :eqref:`eq_sac_target` 里的项 $-\beta \log \pi_\theta$ 让评论家为后来状态上收集到的熵赋值，而 :numref:`sec_ppo` 的熵奖励只作用在演员损失里。考虑一个起始状态 $s_0$，两个动作 L 和 R，奖励都是 $0$。动作 L 通向状态 $s_L$，那里只有一个可用动作，动作 R 通向状态 $s_R$，那里有 $n$ 个可用动作。$s_L$ 和 $s_R$ 上的每一个动作奖励都是 $0$，并结束回合。
    1. 在 :eqref:`eq_maxent_objective` 下，计算 $s_L$ 和 $s_R$ 的最优软价值，以及 $s_0$ 处 R 的最优概率。对 $n = 10$、$\gamma = 0.99$ 求这个概率。它怎样依赖于 $\beta$？
    1. 设评论家目标省去 $-\beta \log \pi_\theta$，而演员损失保留 $\beta \log \pi_\theta$。演员收敛到 R 的哪个概率，这个变体优化的是哪个目标？
    1. :numref:`sec_regularized` 的 KL 惩罚，若参照在每个状态的可用动作上均匀，则在差一个常数（constant）的意义上等于熵奖励。用这个惩罚重做 a。为什么这个常数在这里改变最优策略，又为什么它不改变 Pendulum 上的最优策略？
   :exlabel:`ex_sac-entropy-in-target`

1. [code] **二次评论家.** 在它的最佳动作 $a^\star$ 附近，设评论家关于一维动作是二次的，$Q(s, a) = Q(s, a^\star) - \frac{h}{2} (a - a^\star)^2$，曲率 $h > 0$，并设策略是未压缩的高斯 $\mathcal{N}(\mu, \sigma^2)$。
    1. 对 $\mu$ 和 $\sigma$ 最大化 $\mathbb{E}_{a \sim \pi}[Q(s, a)] + \beta H(\pi)$。证明最大化者就是倾斜分布 $e^{Q(s, \cdot)/\beta}/Z$，因此 :numref:`subsec_sac-soft-improvement` 的反向 KL 投影对这个族是精确的。
    1. 证明最优策略所损失的 $Q(s, a^\star) - \mathbb{E}_{a \sim \pi}[Q(s, a)] = \beta/2$ 对每一个 $h$ 都成立。
    1. :numref:`sec_regularized` 的练习 :exref:`ex_regularized-identifiability`c 对单次决策表明，缩放奖励与把 KL 系数除以同一个因子效果相同。证明，在任何一个马尔可夫决策过程（Markov decision process, MDP）里，把每个奖励乘以 $k > 0$，在 :eqref:`eq_maxent_objective` 下得到与把 $\beta$ 除以 $k$ 相同的最优策略。为什么奖励的单位改变时，固定的 $\beta$ 必须重调？
    1. 令 $\beta \to 0$。$\sigma$ 会怎样？在 $\beta = 0$ 且 $\sigma_\theta = 0$ 时，损失 :eqref:`eq_sac_actor` 变成 $-Q_w\big(s, c \tanh \mu_\theta(s)\big)$，即 DDPG 确定性演员的损失 :cite:`Lillicrap.Hunt.Pritzel.ea.2016`。这样的智能体，探索必须从哪里来？这个极限与 :numref:`sec_deeprl` 的问题 :exref:`ex_deep-rl-gaussian-score`b 有什么关系？
    1. 在每个奖励进入缓冲区之前乘以 $10$，所报告的回合回报保持不缩放，用固定的 $\beta = 0.2$ 训练一个随机种子，再用学习到的温度训练一个。用 c 预测第一次运行的熵、第二次运行的最终 $\beta$ 与 :numref:`subsec_sac-entropy` 的运行相比如何，然后核对。:citet:`Haarnoja.Zhou.Abbeel.ea.2018` 在他们的图 3(b) 里表明，固定温度的 SAC 对奖励尺度（reward scale）敏感。
   :exlabel:`ex_sac-quadratic-critic`

1. [code] **压缩策略的熵.** 设 $u \sim \mathcal{N}(\mu, \sigma^2)$，$a = c \tanh u$，$c = 2$，如 `SquashedGaussianPolicy` 中那样。
    1. 用 :eqref:`eq_tanh_logdet` 证明

       $$H(\pi) = \tfrac{1}{2} \log(2 \pi e \sigma^2) + \mathbb{E}_u\big[\log(1 - \tanh^2 u)\big] + \log c.$$

       在 $\mu = 0$ 时，哪一项随 $\sigma$ 增长，哪一项缩小？
    1. 对 $\sigma \in \{0.1, 0.3, 1, 3\}$，在 $\mu = 0$ 处把 $H$ 作为关于 $u$ 的期望来求值，用 `log_prob_u` 做蒙特卡洛（Monte Carlo），或在 $u$ 上求积（quadrature）。$H$ 在哪个 $\sigma$ 附近达到峰值？把这个峰值与 $\log 2c$ 比较，后者是 $[-c, c]$ 上均匀分布的熵，这个区间上没有任何密度超过它。
    1. 为 Pendulum 构造一个刚刚初始化的 `SquashedGaussianPolicy`。用 `sample` 做蒙特卡洛来估计它的熵，对均匀随机力矩下访问的 $1{,}000$ 个状态取平均，如 `train_sac` 的预热那样。估计值离 b 在 $\mu = 0$、$\sigma = 1$ 处的值有多近？这个新网络在这些状态上的哪些输出解释了任何差别？若演员损失只保留它的项 $\beta \log \pi_\theta$，:numref:`subsec_sac-entropy` 的熵轨迹会趋近哪个值？

    *改编自 Berkeley CS 285，
    [Assignment 3](https://rail.eecs.berkeley.edu/deeprlcourse/static/homeworks/hw3.pdf)，
    Section 3.3.*
   :exlabel:`ex_sac-squashed-entropy`

1. **没有比率的异策略.** `train_sac` 的缓冲区保留一次运行的每一次转移，包括 $1{,}000$ 个均匀随机的预热动作，而 :eqref:`eq_sac_target` 和 :eqref:`eq_sac_actor` 从当前策略抽取新的动作。
    1. `sac_step` 的一个变体用收集策略下一步在 $s'$ 采取的动作替换 $\tilde{a}'$。评论家随后估计的是哪个策略的价值，而项 $-\beta \log \pi_\theta(a' \mid s')$ 在这样的动作上度量的是什么？哪个比率会修正这个目标，为什么它不能由这个缓冲区算出来？
    1. 两个损失都是在从缓冲区抽取的状态上取平均，而不是从当前策略。:numref:`subsec_sac-soft-improvement` 的命题在每一个状态上改进策略。为什么状态的加权对精确的逐状态最大化无关紧要？为什么它对容量（capacity）有限的演员网络就有关系？
   :exlabel:`ex_sac-off-policy-without-ratios`

1. [code] **雅可比的恢复力.** ● 在演员损失 :eqref:`eq_sac_actor` 里，项 $\beta \log \pi_\theta$ 对每个动作坐标含有 $-\beta \log(1 - \tanh^2 u)$，其中 $u = \mu_\theta(s) + \sigma_\theta(s) z$。
    1. 用 :eqref:`eq_tanh_logdet_stable` 证明，这项对损失的梯度贡献 $2 \beta \tanh(u)\, \partial u / \partial \theta$。它把 $u$ 往哪个方向移动，这股恢复力（restoring force）能变得多强？
    1. 用 float32 里的自动微分（automatic differentiation），求稳定形式以及防护表达式 `log(1 - tanh(u)**2 + 1e-6)` 关于 $u$ 的导数，取 $u \in \{3, 5, 7, 10, 20\}$，并把二者都与 $-2 \tanh u$ 比较。从哪个 $|u|$ 起，用防护表达式训练的演员失去 a 的那股推力？
    1. 从 `log_prob_u` 中删去 `logdet`。证明剩下的熵项按每单位 $\sigma$ 以 $-\beta/\sigma$ 的速率改变损失，并且不依赖于 $\mu$。为什么 $u$ 一旦饱和，损失里的评论家项就拉不住 $\sigma$？若 $\sigma$ 达到钳制 $e^2$，轨迹报告的是哪个熵，这个值与问题 :exref:`ex_sac-squashed-entropy`b 的界相比如何？
    1. 用被删去的那一项重训一个随机种子。记录回报曲线、熵轨迹，以及对修改后的密度做的 `squashed_logp` 求积核对。三个读数中哪几个暴露了这个误差？
   :exlabel:`ex_sac-jacobian-force`

1. [code] **更新比.** :numref:`subsec_sac-sample-efficiency` 的运行每个环境步取一次和十次更新。
    1. 用 `utd=20` 训练三个随机种子，共 3,000 个环境步，双评论家与单评论家都做。越过是否比每步十次更新来得更早？再用 `warmup=200` 重复。
    1. 用 `calibration` 测量 a 的智能体。从每步十次更新到二十次，单评论家的差距是否变大？双评论家的最小值是否停在实现的回报处或以下？
    1. 数每次运行在越过 $-200$ 之前所走的梯度步，每步一次、十次、二十次更新各算。更高的比用什么去换环境步，又是什么限制了这种交换能走多远？
   :exlabel:`ex_sac-update-ratio`

1. [extended] **离散的软演员–评论家.** ● 动作集有限时，策略网络经 softmax 输出概率 $\pi_\theta(\cdot \mid s)$，每个评论家对每个动作输出一个价值，正如 :numref:`sec_dqn` 的 Q 网络所做的那样 :cite:`Christodoulou.2019`。
    1. 写下评论家目标和演员损失，其中对 $\tilde{a}'$ 和 $\tilde{a}$ 的期望通过对动作求和精确算出。`SquashedGaussianPolicy` 的哪些部分不再需要？为什么演员梯度不再要求一个对动作可微的评论家？
    1. 为什么 :numref:`subsec_sac-temperature` 中自动温度的目标 $\bar{H} = -\dim \mathcal{A}$ 对一个离散（discrete）策略没有意义，针对 $|\mathcal{A}|$ 个动作的目标必须落在哪个区间里？
    1. 在 CartPole 上实现这个方法，使用双评论家和 Polyak 目标，并在相同的预算和随机种子下，把它的回报对环境步与 :numref:`sec_dqn` 的 `train_dqn` 比较。
   :exlabel:`ex_sac-discrete`

[讨论](https://d2l.discourse.group/t/36805)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §15.5]{.kicker}

连续控制：DDPG、TD3 与软演员–评论家（Continuous Control: DDPG, TD3, and Soft Actor–Critic）<br>**最大熵强化学习 · 路径梯度 · 压缩高斯的雅可比 · 双评论家 · 自动温度 · 更新对数据比**
:::
:::

::: {.slide title="为什么连续控制需要回放和路径斜率（Why Continuous Control Needs Replay and Pathwise Slopes）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么深度 Q 网络不能直接套用：** 连续力矩 $u \in [-2, 2]$ 时，在每一个 Bellman 目标内部求 $\max_{u'} Q_w(s', u')$，每一步都要解一个内层优化（inner optimization）问题。
- **路径演员 + 回放：** 我们保留深度 Q 网络的回放缓冲区和目标网络，并训练一个演员 $\tilde{a}_\theta(s, z)$ 直接顺着 $\partial Q_w(s, a)/\partial a$ 往上爬——把 Pendulum 的样本代价从 $\sim 300{,}000$ 步砍到 $\sim 3{,}000$ 步。
:::

::: {.col .fig .big}
@fig:ch15-drl-dqn-vs-sac-actor
:::
:::
:::

::: {.slide title="从 DDPG 和 TD3 到软演员–评论家（SAC）（From DDPG and TD3 to Soft Actor–Critic (SAC)）"}
[算法的演进]{.kicker}

::: {.cols .vc}
::: {.col}
- **DDPG（2016）：** 确定性演员 $\mu_\theta(s)$ 加单个评论家 $Q_{w^-}$；很脆，因为演员利用评论家误差的窄峰。
- **TD3（2018）：** 加上**双评论家** $\min_{j=1,2} Q_{w_j^-}(s', \tilde{a}')$，以消除向上的最大化偏差，但仍然依赖临时加上的探索噪声。
- **SAC（2018）：** 把双评论家与一个**随机的压缩高斯演员**以及最大熵奖励 $-\beta \log \pi_\theta$ 配在一起。
:::

::: {.col .fig .big}
@fig:ch15-drl-ddpg-td3-sac
:::
:::
:::

::: {.slide title="最大熵强化学习目标（The Maximum-Entropy Reinforcement Learning Objective）"}
[最大熵强化学习]{.kicker}

::: {.cols .vc}
::: {.col}
$$J(\pi) = \mathbb{E}_{\pi}\Big[\sum_{t \ge 0} \gamma^t \big(r_t + \beta\, H(\pi(\cdot \mid s_t))\big)\Big]$$

- **温度 $\beta > 0$：** 以每奈特微分熵多少奖励为单位设定兑换率，$H(\pi) = -\mathbb{E}[\log \pi(a \mid s)]$。
- **未来熵的功劳：** 在评论家目标里支付 $\beta H(\pi(\cdot \mid s'))$，奖励那些通向高熵、多种选择的未来状态的动作。
:::

::: {.col .fig}
@fig:ch15-drl-maxent-objective
:::
:::
:::

::: {.slide title="手工算两个动作：精确的单样本软价值（Two Actions by Hand: Exact Single-Sample Soft Values）"}
[具体直觉]{.kicker}

考虑单个状态，两个动作的价值为 $Q = (1, 0)$，温度 $\beta = 0.5$。由 §{sec_regularized}，倾斜最优是 $\pi^\star \propto e^{Q/\beta} = (e^2, 1)/(e^2 + 1) = (0.88, 0.12)$，软价值为 $\beta \log(e^2 + 1) = 1.063$：

@!sac-soft-evaluation-one-new-term-in-the-target

::: {.d2l-note .rule}
**$\pi^\star$ 处的零方差（zero-variance）性质：** 在倾斜最优 $\pi^\star(a) = e^{Q(a)/\beta}/Z$ 处，软括号 $Q(a) - \beta \log \pi^\star(a) = \beta \log Z = 1.063$ 对**每一个动作 $a$ 取完全相同的值**。
:::
:::

::: {.slide title="软策略评估：目标里的一个新动作（Soft Policy Evaluation: One Fresh Action in the Target）"}
[软策略评估]{.kicker}

::: {.cols .vc}
::: {.col}
$$y = r + \gamma\,(1 - \textrm{term})\Big(Q_{w^-}(s', \tilde{a}') - \beta \log \pi_\theta(\tilde{a}' \mid s')\Big)$$

- **不需要重要性比：** 转移 $(s, a, r, s')$ 从回放中抽取，而延续 $\tilde{a}' \sim \pi_\theta(\cdot \mid s')$ 则从当前策略*重新*采样。
- **收缩保证：** 对有界的奖励和熵，精确的软策略评估是一个 $\gamma$-收缩（contraction）。
:::

::: {.col .fig}
@fig:ch15-drl-soft-target-sampling
:::
:::
:::

::: {.slide title="经由反向 KL 投影的软策略改进（Soft Policy Improvement via Reverse-KL Projection）"}
[软策略改进]{.kicker}

在每个状态 $s$，最大化 $\mathbb{E}_{a \sim \pi}[Q_w(s, a)] + \beta H(\pi(\cdot \mid s))$ 等价于把到玻尔兹曼分布（Boltzmann distribution）$e^{Q_w(s, \cdot)/\beta} / Z(s)$ 的**反向 KL 散度**最小化：

$$L_\pi(\theta) = \mathbb{E}_{s \sim \mathcal{D},\, z \sim \mathcal{N}(0, I)}\Big[\beta \log \pi_\theta\big(\tilde{a}_\theta(s, z) \mid s\big) - Q_w\big(s, \tilde{a}_\theta(s, z)\big)\Big]$$

- **寻求模式（mode-seeking）的行为：** 当 $Q_w(s, \cdot)$ 有两个分开的峰时，最小化反向 KL $D_{\textrm{KL}}(\pi_\theta \Vert e^{Q/\beta}/Z)$ 会惩罚把概率质量放进它们之间的谷里，于是一个单峰（unimodal）策略干净地锁在其中一个峰上。
- **重参数化（路径梯度）：** 写成 $\tilde{a}_\theta(s, z) = c \tanh\big(\mu_\theta(s) + \sigma_\theta(s) z\big)$，就让 $\nabla_\theta L_\pi(\theta)$ 能经由链式法则（chain rule）直接穿过 $\partial Q_w(s, a) / \partial a$。
- **软策略改进定理：** 若每个状态上的反向 KL 投影都改进了 $\pi_{\textrm{old}}$，则对所有状态 $s$ 都有 $V^{\pi_{\textrm{new}}}(s) \ge V^{\pi_{\textrm{old}}}(s)$。
:::

::: {.slide title="为什么硬裁剪会破坏路径梯度（Why Hard Clipping Breaks the Pathwise Gradient）"}
[有界的连续动作]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么硬裁剪（hard clipping）会失败：** 对 $|u| > c$，$\frac{d}{du}\textrm{clip}(u, -c, c) = 0$ 杀掉路径演员梯度，把尾部质量堆在 $\pm c$ 则使连续密度 $\log \pi(a \mid s)$ 没有定义。
- **光滑的压缩高斯：** 采样 $u \sim \mathcal{N}(\mu_\theta(s), \sigma_\theta(s)^2)$ 并令 $a = c\tanh(u) \in (-c, c)$，就使 $da/du = c(1 - \tanh^2 u) > 0$ 处处成立。
:::

::: {.col .fig .big}
@fig:ch15-drl-clip-vs-tanh
:::
:::
:::

::: {.slide title="tanh 变量替换的雅可比（The Tanh Change-of-Variables Jacobian）"}
[密度推导]{.kicker}

::: {.cols .vc}
::: {.col}
- 因为 $a_i = c \tanh(u_i)$ 以雅可比因子 $da_i / du_i = c(1 - \tanh^2 u_i)$ 压缩 $\pm c$ 边界附近的区间，概率守恒（conservation of probability）$\pi(a)\,da = \mathcal{N}(u; \mu, \sigma)\,du$ 给出：
  $$\log \pi(a \mid s) = \sum_{i=1}^d \Big[\log \mathcal{N}(u_i; \mu_i, \sigma_i) - \log(1 - \tanh^2 u_i) - \log c\Big]$$
- 在 $a = \pm 2$ 附近，压缩 $u$ 的上尾产生一个边界密度尖峰；省掉雅可比就漏掉这处堆积，积分得到 $1.13 \neq 1$。
:::

::: {.col .fig}
![](../img/mdl-rl-squashed-density.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="实现压缩高斯策略（Implementing the Squashed Gaussian Policy）"}
[策略实现]{.kicker}

`SquashedGaussianPolicy` 包住一个两层 ReLU 主干和依赖状态的均值头与对数标准差头（`state_std=True`），直接从压缩之前的抽取 $u$ 计算 $\log \pi(a \mid s)$，从不调用 `arctanh`：

@-sac-the-change-of-variables[1-12]
:::

::: {.slide title="实现压缩高斯策略（续）（Implementing the Squashed Gaussian Policy (cont.)）"}
[策略实现]{.kicker}

变量替换：`log_prob_u` 给压缩之前的抽取 $u$ 打分，`sample` 抽取一个带对数概率的重参数化动作：

@-sac-the-change-of-variables[14-25]
:::

::: {.slide title="实现压缩高斯策略（行动）（Implementing the Squashed Gaussian Policy (acting)）"}
[策略实现]{.kicker}

在环境中行动接收的是 numpy 状态：`_draw` 用 `rng` 的噪声从头中采样 $u$，`act` 把它压缩：

@-sac-the-change-of-variables[27-37]
:::

::: {.slide title="实现压缩高斯策略（行动，续）（Implementing the Squashed Gaussian Policy (acting, cont.)）"}
[策略实现]{.kicker}

`act_logp` 还返回 $\log \pi(a \mid s)$，`act_greedy` 为评估而压缩均值：

@sac-the-change-of-variables[38-]
:::

::: {.slide title="数值稳定的对数行列式与求积核对（Numerically Stable Log-Determinant and Quadrature Check）"}
[数值精度]{.kicker}

在 `float32` 中，$|u| \ge 10$ 时 $\tanh(u)$ 舍入为 $1.000000$，使 $\log(1 - \tanh^2 u) = -\infty$（而一个朴素的 $+10^{-6}$ 防护会冻在 $-13.82$，并杀掉恢复梯度 $-2\tanh u$）。代数改写消除了灾难性抵消（catastrophic cancellation）：

$$\log\big(1 - \tanh^2 u\big) = \log \frac{4 e^{-2u}}{(1 + e^{-2u})^2} = 2\big(\log 2 - u - \operatorname{softplus}(-2u)\big)$$

@!sac-the-stable-form-and-what-the-epsilon-hides-1

@!sac-the-stable-form-and-what-the-epsilon-hides-2
:::

::: {.slide title="双评论家与 Polyak 平均的目标网络（Twin Critics and Polyak-Averaged Target Networks）"}
[评论家结构]{.kicker}

::: {.cols .vc}
::: {.col}
- **裁剪双 Q（clipped double-Q）：** 因为一个顺着 $\nabla_a Q_w(s, a)$ 往上爬的演员会系统地去找被高估的动作，SAC 训练两个独立的评论家 $Q_{w_1}, Q_{w_2}$，并在目标和演员损失里都取它们的**逐点最小值**：
  $$y = r + \gamma(1 - \textrm{term})\Big(\min_{j=1,2} Q_{w_j^-}(s', \tilde{a}') - \beta \log \pi_\theta(\tilde{a}' \mid s')\Big)$$
- **Polyak 平均（$\nu = 0.005$）：** 不再每 $250$ 步硬跳一次，目标权重在每次更新之后漂移：$w_j^- \leftarrow \nu w_j + (1 - \nu) w_j^-$（半衰期 $\ln 2 / \nu \approx 139$ 次更新）。
:::

::: {.col .fig}
![](../img/mdl-rl-sac-update.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="经由对偶梯度下降的自动温度调节（Automatic Temperature Tuning via Dual Gradient Descent）"}
[熵约束]{.kicker}

::: {.cols .vc}
::: {.col}
$$J(\beta) = -\log \beta\, \mathbb{E}_{s \sim \mathcal{D},\, a \sim \pi_\theta}\big[\log \pi_\theta(a \mid s) + \bar{H}\big]$$

- **目标熵 $\bar{H} = -\dim(\mathcal{A})$：** 在 Pendulum 上强制 $-1.0\text{ nat}$，与奖励尺度无关。
- **自动反馈回路（feedback loop）：** 由 $\partial J / \partial \log\beta = \hat{H}_{\textrm{batch}} - \bar{H}$，过多的随机（$\hat{H} > \bar{H}$）降低 $\log\beta$，偏窄的熵（$\hat{H} < \bar{H}$）则提高 $\log\beta$。
:::

::: {.col .fig}
@fig:ch15-drl-dual-temperature
:::
:::
:::

::: {.slide title="SoftActorCritic 容器与损失函数（The SoftActorCritic Container and Loss Functions）"}
[模块化组件]{.kicker}

`SoftActorCritic` 装入压缩高斯演员、双动作价值评论家 $Q_{w_1}, Q_{w_2}$（接收拼接后的 $[s, a] \in \mathbb{R}^4$）、它们的 Polyak 目标副本，以及 $\log \beta$：

@sac-the-update-step-and-the-loop-2
:::

::: {.slide title="执行一次完整的 SAC 更新步（Executing One Complete SAC Update Step）" layout="tight" only="pytorch"}
[更新步]{.kicker}

每次调用 `sac_step`，都把两个评论家回归到共享的、双评论家最小值的软目标 $y$，经由 $\beta \log \pi_\theta - \min_j Q_{w_j}$ 的路径梯度更新演员，更新 $\log \beta$ 使策略熵跟上 $\bar{H} = -1$，并以 $\nu = 0.005$ 混合目标网络：

@-sac-one-update-1[1-16]
:::

::: {.slide title="执行一次完整的 SAC 更新步（续）（Executing One Complete SAC Update Step (cont.)）" layout="tight" only="pytorch"}
[更新步]{.kicker}

温度步调整 $\log \beta$，把策略熵推向它的目标，Polyak 平均则让目标评论家漂移：

@sac-one-update-1[17-]
:::

::: {.slide title="执行一次完整的 SAC 更新步（Executing One Complete SAC Update Step）" layout="tight" only="jax"}
[更新步]{.kicker}

每次调用 `sac_step`，都把两个评论家回归到共享的、双评论家最小值的软目标 $y$，经由 $\beta \log \pi_\theta - \min_j Q_{w_j}$ 的路径梯度更新演员，更新 $\log \beta$ 使策略熵跟上 $\bar{H} = -1$，并以 $\nu = 0.005$ 混合目标网络：

@-sac-one-update-1[1-13]
:::

::: {.slide title="执行一次完整的 SAC 更新步（续）（Executing One Complete SAC Update Step (cont.)）" layout="tight" only="jax"}
[更新步]{.kicker}

温度步调整 $\log \beta$，把策略熵推向它的目标，Polyak 平均则让目标评论家漂移：

@sac-one-update-1[14-]
:::

::: {.slide title="异策略的连续训练循环（The Off-Policy Continuous Training Loop）"}
[训练循环]{.kicker}

在 `warmup = 1000` 步均匀随机之后，`train_sac` 每个环境步执行 `utd`（**更新对数据比**）次梯度步——于是可以用计算去换真实世界里的交互：

@-sac-the-update-step-and-the-loop-3[1-11]
:::

::: {.slide title="异策略的连续训练循环（续）（The Off-Policy Continuous Training Loop (cont.)）"}
[训练循环]{.kicker}

每一个环境步都去行动（预热期间是均匀的），存下这次转移，并跑 `utd` 次更新；回合结束时报告回报、熵和 $\beta$：

@sac-the-update-step-and-the-loop-3[12-]
:::

::: {.slide title="Pendulum 上的样本效率：UTD 1 对 UTD 10（Sample Efficiency on Pendulum: UTD 1 vs. UTD 10）"}
[样本效率]{.kicker}

::: {.cols .vc}
::: {.col}
- **每步 1 次更新（`UTD 1`）：** 在 20 个随机种子上于 **$5{,}400$ 到 $11{,}200$ 步**越过 $-200$（所示三个为 $5{,}400$–$6{,}600$）——步数几乎比 REINFORCE 少 $50\times$。
- **每步 10 次更新（`UTD 10`）：** 在 20 个随机种子上于 **$2{,}400$ 到 $4{,}000$ 步**越过 $-200$（所示三个为 $2{,}400$–$2{,}600$，靠近 $2{,}000$ 步的预热加窗口下限），直到越过为止多付出 $\sim 3\times$ 的梯度步。
:::

::: {.col .fig}
@!sac-sample-efficiency-on-the-axis-that-bills
:::
:::
:::

::: {.slide title="诊断早期的回报下跌：先阻尼，再注入能量（Diagnosing the Early Return Dip: Damping Before Pumping）"}
[行为分析]{.kicker}

为什么回报会从随机策略的 $-1{,}200$ 掉到第 $2{,}000$ 步附近的 $-1{,}700$，然后才爬向 $-170$？把 $2{,}000$ 步时的演员与三个解析（analytic）控制器比较，就解释了这次下跌：

@!sac-return-against-environment-steps-2

::: {.d2l-note}
**短视（myopic）的阻尼阶段：** 在 $2{,}000$ 步，年轻的评论家只把奖励向前传播了几步，此时降低角速度代价 $0.1\dot\vartheta^2$ 占主导。演员于是**阻尼运动**（$|\dot\vartheta| < 1\text{ rad/s}$），把摆静止地留在底部（$\cos\vartheta \approx -0.93$，每步代价 $\pi^2 \approx 9.9$），直到多步甩起的价值传播过来。
:::
:::

::: {.slide title="策略熵的动态：学习到的与固定的 Beta（Policy Entropy Dynamics: Learned vs. Fixed Beta）"}
[熵轨迹]{.kicker}

::: {.cols .vc}
::: {.col}
- **学习到的 $\beta$（蓝色）：** 把策略熵从大约 $+1.3\text{ nats}$ 平滑地带到目标 $\bar{H} = -1.0\text{ nat}$ 上，并从 $15{,}000$ 步起保持平坦。
- **固定的 $\beta = 0.2$（橙色）：** 熵在学习甩起期间掉到零以下零点几奈特，掌握平衡之后又**向上回升**——因为平衡时的评论家曲率 $h$ 是平的，而二次评论家的最优高斯方差按 $\sigma^2 = \beta / h$ 缩放。
:::

::: {.col .fig}
@!sac-the-entropy-the-policy-keeps-1
:::
:::
:::

::: {.slide title="对偶温度轨迹与采样代价（Dual Temperature Trajectory and Sampling Cost）" layout="tight"}
[温度与评估]{.kicker}

::: {.cols .vc}
::: {.col}
- **对数线性（log-linear）衰减：** 当 $\hat{H} > -1$ 时，Adam 每次更新都以它的学习率把 $\log \beta$ 向下走 $\approx 3 \times 10^{-4}$，在 $6{,}000$ 次更新（$7\text{k}$ 个环境步）处与预测的 $e^{-1.8} \approx 0.17$ 相符，然后停在 $0.03$ 附近。
:::

::: {.col}
@!sac-entropy-and-temperature-2
:::
:::
:::

::: {.slide title="对偶温度轨迹与采样代价（续）（Dual Temperature Trajectory and Sampling Cost (cont.)）" layout="tight"}
[温度与评估]{.kicker}

::: {.cols .vc}
::: {.col}
- **收敛处的零代价探索：** 比较确定性平均动作 $c\tanh\mu_\theta(s)$ 与随机采样可见，依赖状态的展宽至多花费 $\sim 10$ 个回报点。
:::

::: {.col}
@!sac-the-entropy-the-policy-keeps-2
:::
:::
:::

::: {.slide title="评论家校准：双评论家最小值对单评论家（Critic Calibration: Twin Minimum vs. Single Critic）"}
[价值校准]{.kicker}

把起始状态的预测 $\min_j Q_{w_j}(s_0, a_0)$ 与实现的 200 步折扣软回报 $\sum_{t=0}^{199} \gamma^t (r_t - \beta \log \pi_\theta(a_t \mid s_t))$ 比较，就看出双评论家的最小值防止了什么：

@!sac-honest-promises-predicted-against-delivered

::: {.d2l-note}
二者在 Pendulum 上都达到 $-200$，但**单评论家系统地高估**几乎每一个随机种子上的真实软回报，而**双评论家最小值**在几乎每一次运行上都停在实现的回报以下（至多高出几点）。
:::
:::

::: {.slide title="概念检查：极限、曲率与雅可比的力（Concept Check: Limits, Curvature, and Jacobian Forces）"}
[检验你的理解]{.kicker}

检验你对 SAC 数学机制的理解：

1. **确定性极限：** 若在 SAC 的演员损失和双评论家目标里同时令温度 $\beta = 0$、策略标准差 $\sigma_\theta = 0$，你恢复的是哪个算法，它又必须如何探索？
2. **奖励的重缩放：** 若把 Pendulum 的全部奖励乘以 $10$，要让精确的最优策略 $\pi^\star$ 不变，$\beta$ 必须如何改变，自动温度调节又如何响应？
3. **雅可比恢复力：** 利用 $\log(1 - \tanh^2 u) = 2(\log 2 - u - \operatorname{softplus}(-2u))$，演员损失中的 $\frac{\partial}{\partial u}\big[-\beta \log(1 - \tanh^2 u)\big]$ 是什么？若在 `float32` 中于 $u = 12$ 使用防护公式 $\log(1 - \tanh^2 u + 10^{-6})$，会发生什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 演员损失变成 $-\min_{j=1,2} Q_{w_j}(s, c\tanh\mu_\theta(s))$：**带有 TD3 双评论家的 DDPG**。因为策略是确定性的，收集时必须给动作加上外部噪声。
2. 把 $r \to 10r$ 需要 **$\beta \to 10\beta$**，以使 $r/\beta$ 保持不变；自动温度调节会自动停在大了 $10\times$ 的 $\beta$ 处，因为 $\partial J(\beta)/\partial \log\beta = \hat{H} - \bar{H}$ 只依赖于熵。
3. 精确导数是 **$+2\beta \tanh(u)$**，它把饱和的、压缩之前的激活 $u$ 拉回 $0$；在 `float32` 中 $u = 12$ 时，$1 - \tanh^2(12)$ 下溢（underflow）为 $0$，于是防护公式的导数消失为 **$0$**。
:::
:::

::: {.slide title="小结：软演员–评论家的组件与角色（Summary: Soft Actor–Critic Components and Roles）"}
[要点]{.kicker}

| SAC 组件 | 数学表达式 | 所解决的问题 | 在 Pendulum 上测得的效果 |
| :--- | :--- | :--- | :--- |
| **软评论家目标** | $r + \gamma(1-\textrm{term})\big(\min_j Q_{w_j^-}(s', \tilde{a}') - \beta \log \pi_\theta(\tilde{a}' \mid s')\big)$ | 不用重要性比的异策略价值估计 | 从一次新抽取的 $\tilde{a}'$ 评估奖励加未来的熵 |
| **路径演员损失** | $\mathbb{E}_{s, z}\big[\beta \log \pi_\theta(\tilde{a}_\theta \mid s) - \min_j Q_{w_j}(s, \tilde{a}_\theta)\big]$ | 得分函数梯度的高方差 | 直接的 $\partial Q / \partial a$ 斜率；步数比 REINFORCE 少 $\sim 50\times$ |
| **tanh 对数行列式雅可比** | $-2\big(\log 2 - u - \operatorname{softplus}(-2u)\big) - \log c$ | 硬裁剪造成的密度无定义与死亡梯度 | 密度积分到 $1.000000$，且没有 `float32` 下溢 |
| **双评论家 + Polyak** | $\min(Q_{w_1^-}, Q_{w_2^-})$，$w_j^- \leftarrow 0.005 w_j + 0.995 w_j^-$ | 演员顺着 $Q$ 往上爬时连续的最大化偏差 | 在几乎每一次运行上，把预测的软价值保持在实现回报处或以下 |
| **对偶温度（$\beta$）** | $\min_{\log\beta} -\log\beta\, \mathbb{E}[\log \pi_\theta(a \mid s) + \bar{H}]$ | 固定 $\beta$ 对奖励尺度和评论家曲率的敏感 | 评论家变平时把策略熵锁在 $\bar{H} = -1\text{ nat}$ |
:::
