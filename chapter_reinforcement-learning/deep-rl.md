# 强化学习中的函数逼近（Function Approximation in Reinforcement Learning）
:label:`sec_deeprl`

除了 :numref:`sec_optimal_control` 里那些从已知运动方程出发的规划器（planner）之外，我们到目前为止学过的每一个量都住在一张表里：冰湖的格子占十六行，验证器（verifier）任务的每个提示（prompt）占一行。现在想象一辆小车，要平衡铰接在它顶部的一根杆。它的状态（state）是四个实数，即小车的位置与速度，以及杆的角度与角速度；在一千个回合（episode）里，智能体（agent）永远不会两次看到同样的四个数。这样的状态若做成一张表，每次访问都要新的一行，而一次访问上学到的东西，对下一次什么也说明不了。我们要一个函数，给相似的状态以相似的值，使得智能体在杆以某一速度向左倾时学到的东西，能够沿用到它以略微不同的速度向左倾的那一刻。

这个问题与这个领域一样古老。Bellman 把表随状态变量个数而增长称为*维数灾难*（curse of dimensionality） :cite:`BellmanDPBook`，而 1959 年 Arthur Samuel 的西洋跳棋程序已经用特征（feature）的加权和给棋盘局面打分，而不是去查表 :cite:`Samuel.1959`。用一个带参数（parameter）的函数代替一张表，称为*函数逼近*。以神经网络（neural network）充当这样的函数，它把强化学习带到了西洋双陆棋 :cite:`Tesauro.1995`、Atari 游戏 :cite:`mnih2015human` 和围棋 :cite:`Silver.Huang.Maddison.ea.2016`。

对策略梯度（policy gradient）而言，这一步很短，因为 :numref:`sec_policygradient` 与 :numref:`sec_baselines` 的推导都没有用到表。REINFORCE 只需要得分（score）$\nabla_\theta \log \pi_\theta(a \mid s)$，网络提供它，和从表的一行取出来一样直接。变了的是：一次更新现在会移动每一个状态上的估计。这种共享使连续状态上的学习成为可能，也是学习出错的一种新方式。我们在两个小型控制任务上走出这一步，一辆带着杆的小车，以及由连续力矩（torque）驱动的摆；测量一次更新传播多远，并以所得智能体仍然做不到的事情结束。

```{.python .input #deep-rl-setup}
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

```{.python .input #deep-rl-from-tables-to-networks}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #deep-rl-from-tables-to-networks}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #deep-rl-function-approximation-in-reinforcement-learning-1}
%%tab pytorch, jax
import gymnasium as gym
```

## 用网络代替表（Networks in Place of Tables）

前面各节的表在两处变成网络：策略（policy），以及充当基线（baseline）的价值（value）估计。写下任何一个网络之前，我们先看一张表，看它以网络能够延伸的形式出现。

### 作为独热状态上线性网络的表（Tables as Linear Networks on One-Hot States）

:numref:`sec_imitation` 的 `Policy.tabular` 把偏好（preference）存在一张 $16 \times 4$ 的嵌入（embedding）表 $\theta$ 里，状态 $s$ 处的偏好就是该表的第 $s$ 行。第 $s$ 行等于 $\theta^\top \mathbf{e}_s$，其中 $\mathbf{e}_s$ 是状态 $s$ 的独热向量。因此一张表就是输入特征为固定独热向量的线性网络。连续状态的经典补救形式相同：把状态空间切成盒子，并令 $\mathbf{e}_s$ 为含有 $s$ 的那个盒子的独热向量。下面这辆小车与这根杆的一个早期学习控制器用了 162 个这样的盒子，划分由手工设计 :cite:`Barto.Sutton.Anderson.1983`。带一层隐藏层（hidden layer）的网络保持这一形式，并用学到的特征替换固定特征：偏好变成 $\mathbf{W}_2 \tanh(\mathbf{W}_1 \mathbf{s} + \mathbf{b}_1) + \mathbf{b}_2$，其中 $\mathbf{s}$ 现在就是实值观测（observation）本身构成的向量。

两种形式的差别在于一次更新做了什么。取参数为 $w$ 的价值估计 $\hat{V}_w$，并在 $\frac{1}{2}\big(y - \hat{V}_w(s_0)\big)^2$ 上以步长（step size）$\eta_V$ 走一步梯度（gradient），它把单个状态 $s_0$ 处的估计推向目标（target）$y$。到 $\eta_V$ 的一阶，任意状态 $s$ 处的估计改变

$$\Delta \hat{V}(s) = \eta_V \big(y - \hat{V}(s_0)\big)\, k(s, s_0), \qquad k(s, s_0) = \nabla_w \hat{V}(s)^\top \nabla_w \hat{V}(s_0).$$
:eqlabel:`eq_deeprl_kernel`

因此 $s$ 处的改变，就是在 $s_0$ 处所要求的改变，再按两个状态的梯度重叠多少来缩放。对一张表，$\nabla_w \hat{V}(s) = \mathbf{e}_s$，所以 $s = s_0$ 时 $k(s, s_0)$ 为 $1$，否则为 $0$：在一个状态上的梯度步让其他每一项留在原地。（Adam 是 `Policy` 的默认优化器（optimizer），仍可能经由所存储的动量（momentum）移动当前批量（batch）里梯度为零的一项，因此这一陈述针对的是梯度，而不是每一次优化器步。）对一个网络，$k$ 是两个状态的光滑函数，这就是该网络的*正切核*（tangent kernel） :cite:`Jacot.Gabriel.Hongler.2018`。于是 $s_0$ 处的一步会连带移动相似状态上的估计。练习 :exref:`ex_deep-rl-tangent-kernel` 推导 :eqref:`eq_deeprl_kernel`，:numref:`subsec_deeprl_coupling` 则测量我们所训练的网络上 $k$ 的形状。

### 策略网络与价值网络（The Policy and Value Networks）

:numref:`sec_imitation` 的 `Policy` 容器持有一个策略网络及其优化器。在 :numref:`sec_baselines` 里，学到的基线是一张单独的 NumPy 表：每个批量之后，它把每个被访问状态上的 $\hat{V}(s_t)$ 朝那里观测到的待走回报（reward-to-go）$\hat{G}_t$ 移动一步 $\eta_V$。这里基线也变成网络，并移进这个容器。`ActorCritic` 作为 `Policy` 的子类，加上价值模块（module）`value`，并配有它自己的 Adam 优化器 `opt_v`。`V` 把价值作为框架数组返回，这是损失（loss）能够求导的形式；`value_np` 接受并返回 NumPy 数组，如同 `Policy` 的边界方法。这个名字指的是两部分：策略常被称为*演员*（actor），价值估计被称为*评论家*（critic）。它的 `tabular` 构造器把两者都建成零初始化的表，使一张表可以代替其中任何一个网络，正如本节末尾的测量那样：

```{.python .input #deep-rl-replacing-the-table-with-a-network-1}
%%tab pytorch
class ActorCritic(d2l.Policy):  #@save
    """A policy and a value function, each with its own optimizer."""
    def __init__(self, policy, value, lr=1e-2):
        super().__init__(policy, lr)
        self.value = value
        self.opt_v = torch.optim.Adam(value.parameters(), lr=lr)

    def V(self, obs):
        """V(s) for a batch of states, as a tensor."""
        return self.value(obs).squeeze(-1)

    def value_np(self, obs):
        """V(s) for a numpy batch of states, as numpy."""
        with torch.inference_mode():
            return self.V(torch.as_tensor(obs)).numpy()

    @classmethod
    def tabular(cls, num_states, num_actions, lr=0.1, seed=None):
        """Preference and value tables: two zero-initialized embeddings."""
        with d2l.seeded(seed):
            policy, value = (nn.Embedding(num_states, num_actions),
                             nn.Embedding(num_states, 1))
        nn.init.zeros_(policy.weight), nn.init.zeros_(value.weight)
        return cls(policy, value, lr)
```

```{.python .input #deep-rl-replacing-the-table-with-a-network-1}
%%tab jax
class ActorCritic(d2l.Policy):  #@save
    """A policy and a value function, each with its own optimizer."""
    def __init__(self, policy, value, lr=1e-2):
        super().__init__(policy, lr)
        self.value = value
        self.opt_v = nnx.Optimizer(value, d2l.shared_adam(lr), wrt=nnx.Param)

    def V(self, obs, value=None):
        """V(s) for a batch of states; `value` plays the part of `policy`
        in log_prob, for the update that differentiates it."""
        value = self.value if value is None else value
        return value(obs).squeeze(-1)

    def value_np(self, obs):
        """V(s) for a numpy batch of states, as numpy, through a forward
        pass on the batch padded to a bucket length."""
        obs_p, _ = d2l.padded(obs)
        return d2l.forward_np(self.value, obs_p)[:len(obs), 0]

    @classmethod
    def tabular(cls, num_states, num_actions, lr=0.1, seed=None):
        """Preference and value tables: two zero-initialized embeddings."""
        rngs = nnx.Rngs(d2l.get_key() if seed is None else seed)
        zeros = nnx.initializers.zeros_init()
        return cls(d2l.Embed(num_states, num_actions,
                             embedding_init=zeros, rngs=rngs),
                   d2l.Embed(num_states, 1, embedding_init=zeros, rngs=rngs),
                   lr)
```

构造器 `mlp` 提供的是网络而不是表，每个都由 `tanh_mlp` 建成：一个策略网络，有 `obs_dim` 个输入、每个动作（action）一个偏好，以及一个同样形状、只有一个输出的价值网络。每个都有一层 64 个单元的隐藏层，对这么小的任务这是常见的宽度，激活（activation）用 tanh；一项关于同策略（on-policy）方法的大型研究发现，它对策略网络效果最好 :cite:`Andrychowicz.Raichuk.Stanczyk.ea.2021`。:numref:`sec_policygradient` 的 softmax，$\pi_\theta(a \mid s) \propto \exp(\textrm{preference}_a)$，作用在网络输出上，正如它作用在表的一行上。得分现在包含隐藏层，自动微分（automatic differentiation）再施加额外的链式法则（chain rule）：

```{.python .input #deep-rl-the-swap-as-a-three-line-diff-1}
%%tab pytorch
def tanh_mlp(in_dim, hidden, out_dim):  #@save
    """A network with one tanh hidden layer."""
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(),
                         nn.Linear(hidden, out_dim))

@d2l.add_to_class(ActorCritic)  #@save
@classmethod
def mlp(cls, obs_dim, num_actions, hidden=64, lr=1e-2, seed=None):
    """The same container with the tables replaced by one-hidden-layer nets."""
    with d2l.seeded(seed):
        policy, value = (tanh_mlp(obs_dim, hidden, num_actions),
                         tanh_mlp(obs_dim, hidden, 1))
    return cls(policy, value, lr)
```

```{.python .input #deep-rl-the-swap-as-a-three-line-diff-1}
%%tab jax
def tanh_mlp(in_dim, hidden, out_dim, *, rngs):  #@save
    """A network with one tanh hidden layer."""
    return nnx.Sequential(d2l.Linear(in_dim, hidden, rngs=rngs), jnp.tanh,
                          d2l.Linear(hidden, out_dim, rngs=rngs))

@d2l.add_to_class(ActorCritic)  #@save
@classmethod
def mlp(cls, obs_dim, num_actions, hidden=64, lr=1e-2, seed=None):
    """The same container with the tables replaced by one-hidden-layer nets."""
    rngs = nnx.Rngs(d2l.get_key() if seed is None else seed)
    return cls(tanh_mlp(obs_dim, hidden, num_actions, rngs=rngs),
               tanh_mlp(obs_dim, hidden, 1, rngs=rngs), lr)
```

:begin_tab:`jax`
这些层是 `d2l.Linear`（:numref:`sec_multihead-attention`），即一个 `nnx.Linear`，其权重（weight）与偏置（bias）对 $n_\textrm{in}$ 个输入均匀抽自 $[-1/\sqrt{n_\textrm{in}}, 1/\sqrt{n_\textrm{in}}]$。Flax 的默认抽取 lecun-normal 权重，其散布大约是这种均匀抽取的 1.7 倍，并把偏置设为零。本章与下一章的每一个网络都用这种均匀初始化（initialization），因为它更可靠地训练这些小网络。在 :numref:`sec_dqn` 的深度 Q 网络（Deep Q-Network, DQN）里，每种初始化各跑 50 个随机种子（seed），均匀初始化在大约三分之二的运行上解出 CartPole，Flax 的默认大约是四分之一。
:end_tab:

### 价值回归（Value Regression）

对一张表，学到的基线的更新把一项推向一个观测到的目标。对一个网络，对应的做法是回归：在 $\hat{V}(s_t)$ 与整个批量的目标之间的均方误差（mean squared error）上走优化器步。`fit_value` 在上面那个 `ActorCritic` 的价值网络 `ac.value` 上，朝一个固定的目标向量走 `num_steps` 步。

基线每个批量需要多少步？下面两个任务上，目标都是大小约为 $100$ 的折扣（discount）回报（return），而一步 Adam 移动每个参数大约一个学习率（learning rate），即 $0.01$。每个批量只走一步，基线就落在目标后面。在下面的摆任务上，基线所解释的目标方差（variance）的那一份，$1 - \textrm{Var}(\hat{G} - \hat{V}) / \textrm{Var}(\hat{G})$，到一次运行结束时在大多数随机种子上只爬到 $0.4$ 与 $0.8$ 之间，在有些种子上还更低。权重 $\hat{G}_t - \hat{V}(s_t)$ 的其余部分是噪声，一个好的基线本会把它去掉。每个批量四十步把这一份提高到大约 $0.99$，下面的训练循环用的就是四十。

```{.python .input #deep-rl-the-swap-as-a-three-line-diff-2}
%%tab pytorch
def fit_value(ac, obs, target, num_steps=1):  #@save
    """Regress the value head on a fixed target: eq_value_baseline for nets."""
    obs, target = torch.as_tensor(obs), torch.as_tensor(target)
    for _ in range(num_steps):
        loss = ((ac.V(obs) - target) ** 2).mean()
        ac.opt_v.zero_grad()
        loss.backward()
        ac.opt_v.step()
    return loss.item()
```

```{.python .input #deep-rl-the-swap-as-a-three-line-diff-2}
%%tab jax
@nnx.jit  #@save
def _value_pass(ac, obs, target, mask):
    """One step on the mean squared error of V over the real rows."""
    loss, grads = nnx.value_and_grad(lambda value: (
        mask * (ac.V(obs, value) - target) ** 2).sum() / mask.sum())(ac.value)
    ac.opt_v.update(ac.value, grads)
    return loss

def fit_value(ac, obs, target, num_steps=1):  #@save
    """Regress the value head on a fixed target: eq_value_baseline for nets.
    The batch is padded to a bucket length, so the compiled pass is reused."""
    batch = d2l.padded(obs, np.float32(target))
    for _ in range(num_steps):
        loss = _value_pass(ac, *batch)
    return float(loss)
```

:begin_tab:`jax`
`value_np` 经由 `d2l.forward_np` 运行价值网络，`fit_value` 则在用 `d2l.padded` 填充到某个桶（bucket）长的批量上运行它编译好的一遍 `_value_pass`，正如 `policy_step` 所做的那样；掩码把损失限制在真实的行上。这些辅助函数在 :numref:`sec_utils`。
:end_tab:

### 时限（Time Limits）

本节的两个任务都用时钟停止回合：CartPole 在 500 步之后，Pendulum 在 200 步之后。:numref:`sec_mdp` 推出了后果：被时限切断的回合，其奖励（reward）之和并不是它的回报，因为过程本来还会继续。待走回报把切断当成结束。考虑一个把杆平衡到时限的 CartPole 回合。靠近切断处，它的待走回报缩向 $1$，而价值网络把一根平衡的杆看成任何别的平衡的杆，预测的大约就是它在回合早期、直立状态上所预测的。于是最后几步的权重 $\hat{G}_t - \hat{V}(s_t)$ 强烈为负，更新把那些让杆保持朝上的动作往下推。取 $\gamma = 0.99$、$T = 500$，以及一个预测 $1/(1-\gamma) = 100$ 的价值网络，也就是永远平衡下去的价值。在 $t = 490$，待走回报是 $\hat{G}_t = (1 - 0.99^{10})/0.01 \approx 9.6$，权重接近 $-90$。练习 :exref:`ex_deep-rl-time-limit` 沿整个回合计算这些权重。

这一修正把切断所藏起的未来价值加回去 :cite:`Pardo.Tavakoli.Levdik.ea.2018`。这把时限当成训练上的方便，而不是任务的一部分；若时限是任务的一部分，剩余的时间就该放进状态（:numref:`sec_mdp`）。设一个回合有步 $t = 0, \ldots, T-1$，设 $s_T$ 为其最后一个动作所到达的状态，并设 $\mathrm{term} \in \{0, 1\}$ 记录该状态是否终止（terminal）。第 $t$ 步的目标变成

$$y_t = \hat{G}_t + (1 - \mathrm{term})\, \gamma^{T-t}\, \hat{V}(s_T).$$

已经终止的回合什么也不加。被截断（truncation）的回合里，每一步都收到记录停止处那个状态的折扣价值，仿佛回合从那里继续。在上面的 $t = 490$，修正加上 $0.99^{10} \cdot 100 \approx 90.4$，于是 $y_t \approx 100$，权重回到大约 $0$。:numref:`sec_policygradient` 的 `Batch` 已经记下这里所需的一切：`next_obs` 为每一步保存 $s_{t+1}$，`term` 记录终止、从不记录截断，这是 :numref:`sec_mdp` 的规则。`truncation_bootstrap` 构造一个向量，除了每个回合的最后一步之外都是零，最后一步放着 $\gamma (1 - \mathrm{term}) \hat{V}(s_T)$，并在它上面运行 :numref:`sec_baselines` 的反向扫描 $x_t + \gamma x_{t+1} + \gamma^2 x_{t+2} + \cdots$，以因子 $\gamma^{T-t}$ 把那个价值带回更早的每一步：

```{.python .input #deep-rl-replacing-the-table-with-a-network-2}
%%tab pytorch, jax
@d2l.add_to_class(d2l.Batch)  #@save
def truncation_bootstrap(self, gamma, V):
    """gamma^(T-t) (1 - term_T) V(s_T) for every step t of each episode:
    the discounted value of the future that a time-limit cut did not see.
    V maps a batch of numpy states to numpy values."""
    tail = np.zeros_like(self.rew)
    last = self.ep_ends - 1
    tail[last] = gamma * (1 - self.term[last]) * V(self.next_obs[last])
    return self.backward_scan(tail, gamma)
```

## CartPole 上的 REINFORCE（REINFORCE on CartPole）

策略网络、价值网络和目标都已就位，我们组装训练循环，并在带着杆的小车上运行它。

### 训练循环（The Training Loop）

`train_reinforce` 是带学到的基线的 REINFORCE，适用于任何策略对象：`make_agent(seed)` 建造智能体，`env_name` 命名环境（environment）。每次更新用 `rollout` 收集八个回合，算出目标 $y_t$，用由 $y_t - \hat{V}(s_t)$ 算得的权重走一步策略，再用四十步回归把 $\hat{V}$ 拟合到这些目标上。除了网络，有四件事不同于 :numref:`sec_baselines` 里那些带学到的基线的运行。优化器是 Adam，即每个 `Policy` 自己拥有的那个，而不是普通的随机梯度下降（stochastic gradient descent, SGD）。权重经过 `d2l.standardize`，它减去批量均值（mean）并除以批量的标准差（standard deviation）。基线用回归来拟合，而不是逐项去改。被截断的回合要做自举（bootstrapping）。

在 Adam 之下，把每个权重除以一个正数几乎不改变这一步，因为 Adam 把每个坐标除以它自己尺度的一个滑动估计（练习 :exref:`ex_deep-rl-normalization-adam` 把这一点说精确）。归一化（normalization）仍然做两件事。它的中心化（centering）充当第二个基线，由批量本身算出。它的除法在回报随一次运行增长时，把权重的尺度保持稳定；回报的这种漂移，Adam 缓慢衰减的平均只能滞后地跟上。

由此得到的更新并不是目标 $J(\theta)$ 的梯度。批量中有 $N$ 步，归一化后的权重为 $\tilde{w}_t$，策略步遵循

$$\hat{g} = \frac{1}{N} \sum_{t} \tilde{w}_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t), \qquad \tilde{w} = \mathrm{standardize}\big(y - \hat{V}(s)\big).$$

有四件事把 $\hat{g}$ 与 $\nabla_\theta J$ 分开。因子 $\gamma^t$ 被丢掉，因此晚一步的得分与早一步的得分一样算数；这是 :numref:`sec_baselines` 的待走回报估计器，它一般并不是任何目标的梯度 :cite:`Nota.Thomas.2020`。被截断回合的目标 $y_t$ 含有 $\hat{V}(s_T)$，因此切断处评论家的误差作为偏差进入权重。中心化用的是批量自己的均值，它弱依赖于抽到的动作。除以 $N$ 以及批量的标准差，是用每个批量自己的数据重缩放该批量，此后 Adam 走出大小大致固定的一步。没有随机逼近（stochastic approximation）定理直接适用于这个组合，因此这个循环能工作的证据来自运行，而不是来自收敛（convergence）的证明。

```{.python .input #deep-rl-the-swap-as-a-three-line-diff-3}
%%tab pytorch, jax
def train_reinforce(seed, make_agent, env_name, gamma=0.99, num_updates=60,
                    batch_episodes=8, value_steps=40):
    """REINFORCE with a learned baseline for the agent `make_agent` builds."""
    rng, env = np.random.default_rng(seed), gym.make(env_name)
    ac = make_agent(seed)
    env.reset(seed=seed)
    for _ in range(num_updates):
        batch = d2l.rollout(env, ac.act, batch_episodes, rng)
        G = (batch.reward_to_go(gamma)
             + batch.truncation_bootstrap(gamma, ac.value_np))   # time limits
        w = d2l.standardize(G - ac.value_np(batch.obs))
        L = d2l.policy_step(ac, batch.obs, batch.act, w)
        fit_value(ac, batch.obs, G, num_steps=value_steps)  # fit V-hat well
        yield float(batch.episode_returns().mean()), L
```

### 小车立杆（CartPole）

CartPole 是经典的立杆问题 :cite:`Barto.Sutton.Anderson.1983`。它的状态就是开头那四个数，它的两个动作把小车向左或向右推。杆朝上的每一步挣得奖励 $1$。杆倾得太远或小车离开轨道时回合终止，500 步之后被截断，因此最好的可能回报是 500。与湖上的运行相比，三处设置变了：构造器是 `ActorCritic.mlp(4, 2)` 而不是 `Policy.tabular(16, 4)`，环境是 `'CartPole-v1'`，折扣是 $0.99$，它把 :numref:`sec_mdp` 的有效视界（effective horizon）$1/(1-\gamma)$ 从 20 步提高到 100 步。`d2l.run_seeds`（:numref:`sec_utils`）对每个随机种子把训练生成器运行一次，并把所产出的堆叠起来。我们训练三个随机种子，各 60 次更新：

```{.python .input #deep-rl-the-swap-as-a-three-line-diff-4}
%%tab pytorch, jax
def cartpole_agent(seed):
    return ActorCritic.mlp(4, 2, seed=seed)

runs = d2l.run_seeds(train_reinforce, 3, make_agent=cartpole_agent,
                     env_name='CartPole-v1')
d2l.plot_curves({'REINFORCE + learned baseline': runs[:, :, 0]},
                xlabel='update', ylabel='mean return of the batch',
                reference=500)
```

未经训练的策略把杆平衡大约 20 步。每个随机种子的批量均值大约在第 50 次更新到达 500 步的上限，并且大多留在那里，尽管单个批量仍会掉到下面。在这个任务上，时限修正在我们的运行里几乎不改变平均回报，因为只有成功的回合才会被截断；但没有它，策略在运行后期更常离开这个上限。

### 代理损失（The Surrogate Loss）

`train_reinforce` 在每次更新还给出第二个数，即 `policy_step` 所最小化的代理损失的值 `L`（:numref:`sec_policygradient`）。深度学习（deep learning）框架通过标量损失来表达更新，因此 `policy_step` 并不显式组装 $\hat{g}$，而是最小化

$$L(\theta) = -\frac{1}{N} \sum_{t} \tilde{w}_t\, \log \pi_\theta(a_t \mid s_t),$$
:eqlabel:`eq_pg_surrogate_loss`

权重 $\tilde{w}_t$ 保持固定。它们作为 NumPy 数组到来，不携带梯度图。$L$ 的梯度是 $-\hat{g}$，因此在 $L$ 上下降一步就是沿 $\hat{g}$ 走一步。然而 $L$ 的值并不估计策略表现得多好。$L$ 被造出来，只为了在当前参数处有正确的导数（derivative），除此之外再无其他，因此 $L$ 下降不必意味着回报上升。CartPole 的运行把两者都记录了下来：

```{.python .input #deep-rl-the-estimator-written-as-a-loss}
%%tab pytorch, jax
d2l.plot_curves({'CartPole': runs[:, :, 1]}, xlabel='update',
                ylabel='policy loss L')
```

回报从 20 升到 500 的过程中，$L$ 保持很小，大小低于 $0.1$，并且在第一次更新之后几乎每一次都为负。因为归一化权重的均值为零、散布为一，$L$ 等于批量中对数概率的标准差乘以它们与权重的相关（correlation），再取负（练习 :exref:`ex_deep-rl-surrogate-value`）。当正权重的动作已经具有高于平均的概率时它为负，而它的大小说明不了回报。要跟上训练，去看回报，以及描述更新本身的量，例如策略移动了多远。

## 连续动作（Continuous Actions）

softmax 需要一份有限的动作清单。许多控制问题的动作却是实值的，一个力矩或一个转向角。:numref:`sec_policygradient` 的得分函数（score function）推导从未用到动作集合的有限性；它只需要 $\log \pi_\theta(a \mid s)$ 对 $\theta$ 可微。因此，一个在实数动作上的密度（density）具有这一性质的策略，可以用同一个循环来训练。

### 高斯策略（The Gaussian Policy）

我们回到 :numref:`sec_optimal_control` 的摆（`Pendulum-v1`）。一根摆吊在电动枢轴上，动作是力矩 $u \in [-2, 2]$。我们用 $\vartheta$ 表示摆离开直立位置的角度，把 $\theta$ 留给策略参数。:numref:`sec_optimal_control` 的规划器知道运动方程并对它们求导。策略梯度智能体对这些一无所知：它只看见观测 $(\cos\vartheta, \sin\vartheta, \dot{\vartheta})$，并且每一步看见奖励 $-(\vartheta^2 + 0.1\,\dot{\vartheta}^2 + 0.001\,u^2)$，其中 $\vartheta$ 被折到 $[-\pi, \pi]$，因此摆静止在顶端时代价（cost）最低。每个回合从一个随机角度开始，并在 200 步后被截断。不受控的摆收集到接近 $-1200$ 的回报，而把摆荡起来并平衡住的控制器（controller）收集到大约 $-200$ 或更好。

我们使用高斯策略 $\pi_\theta(a \mid s) = \mathcal{N}\big(a; \mu_\theta(s), \sigma^2\big)$，其网络产出均值动作。`GaussianHead` 就是那个网络。一个*主干*（trunk）计算隐藏特征，默认是一层 tanh；参数 `trunk` 可以用任何一个有 `hidden` 个输出的模块替换它。一个线性层把特征映射到均值 $\mu_\theta(s)$；在 `zero_mean=True` 时，它的权重和偏置从零开始，下面的 Pendulum 运行用的就是这个。对数标准差 $\log \sigma$ 默认是一个学到的向量，因此 $\sigma$ 在每个状态都相同。`state_std=True` 时，它变成特征上的第二个线性层，并钳制（clamp）到 $[-5, 2]$，使 $\sigma$ 依赖于状态；练习 :exref:`ex_deep-rl-gaussian-score` 使用这个选项。因为 $\log \sigma$ 属于策略模块，策略步把它与均值一起更新：

```{.python .input #deep-rl-the-gaussian-policy-1}
%%tab pytorch
class GaussianHead(nn.Module):  #@save
    """A Gaussian over actions: a trunk of hidden features, a linear mean,
    and a log standard deviation that is one learned vector or, with
    `state_std=True`, a second linear head clamped to [-5, 2]. The default
    trunk is one tanh layer; any module with `hidden` outputs will do.
    `zero_mean=True` sets the mean layer to zero, so that mu = 0 at first."""
    def __init__(self, obs_dim, act_dim, hidden, state_std=False, trunk=None,
                 zero_mean=False):
        super().__init__()
        self.trunk = trunk if trunk is not None else nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh())
        self.mean = nn.Linear(hidden, act_dim)
        if zero_mean:
            nn.init.zeros_(self.mean.weight), nn.init.zeros_(self.mean.bias)
        self.state_std = state_std
        self.log_std = (nn.Linear(hidden, act_dim) if state_std
                        else nn.Parameter(torch.zeros(act_dim)))

    def forward(self, obs):
        h = self.trunk(obs)
        if self.state_std:
            return self.mean(h), self.log_std(h).clamp(-5, 2).exp()
        return self.mean(h), self.log_std.exp()
```

```{.python .input #deep-rl-the-gaussian-policy-1}
%%tab jax
class GaussianHead(nnx.Module):  #@save
    """A Gaussian over actions: a trunk of hidden features, a linear mean,
    and a log standard deviation that is one learned vector or, with
    `state_std=True`, a second linear head clamped to [-5, 2]. The default
    trunk is one tanh layer; any module with `hidden` outputs will do.
    `zero_mean=True` sets the mean layer to zero, so that mu = 0 at first."""
    def __init__(self, obs_dim, act_dim, hidden, state_std=False, trunk=None,
                 zero_mean=False, *, rngs):
        self.trunk = trunk if trunk is not None else nnx.Sequential(
            d2l.Linear(obs_dim, hidden, rngs=rngs), jnp.tanh)
        self.mean = d2l.Linear(hidden, act_dim, rngs=rngs)
        if zero_mean:
            self.mean.kernel[...] = 0.0
            self.mean.bias[...] = 0.0
        self.state_std = state_std
        self.log_std = (d2l.Linear(hidden, act_dim, rngs=rngs) if state_std
                        else nnx.Param(jnp.zeros(act_dim)))

    def __call__(self, obs):
        h = self.trunk(obs)
        if self.state_std:
            return self.mean(h), jnp.exp(jnp.clip(self.log_std(h), -5, 2))
        return self.mean(h), jnp.exp(self.log_std[...])
```

`GaussianPolicy` 是 `ActorCritic` 的子类，用 `tanh_mlp` 建造一个 `GaussianHead` 和一个价值网络，如同 `mlp` 的那个，并覆盖三个依赖于分布（distribution）的方法：`log_prob`、`act` 与 `act_greedy`。`rollout`、`policy_step`、`fit_value` 与 `train_reinforce` 只用这个接口，无需改动：

```{.python .input #deep-rl-the-gaussian-policy-3}
%%tab pytorch
class GaussianPolicy(ActorCritic):  #@save
    """The same interface over a Normal instead of a softmax; nothing that
    consumes the interface changes. `head_args` go to GaussianHead."""
    def __init__(self, obs_dim, act_dim, hidden=64, lr=1e-2, seed=None,
                 **head_args):
        with d2l.seeded(seed):
            policy = GaussianHead(obs_dim, act_dim, hidden, **head_args)
            value = tanh_mlp(obs_dim, hidden, 1)
        super().__init__(policy, value, lr)

    def log_prob(self, obs, act):
        """log pi(a|s): the Normal density, summed over action dimensions."""
        mean, std = self.policy(obs)
        return torch.distributions.Normal(mean, std).log_prob(act).sum(-1)

    def act(self, obs, rng):
        """Sample mu(s) + sigma(s) z, z ~ N(0, I) from the numpy rng."""
        with torch.inference_mode():
            mean, std = self.policy(torch.as_tensor(obs))
        return mean.numpy() + std.numpy() * rng.standard_normal(
            mean.shape, dtype=np.float32)

    def act_greedy(self, obs, rng=None):
        """The mean action mu(s)."""
        with torch.inference_mode():
            return self.policy(torch.as_tensor(obs))[0].numpy()
```

```{.python .input #deep-rl-the-gaussian-policy-3}
%%tab jax
class GaussianPolicy(ActorCritic):  #@save
    """The same interface over a Normal instead of a softmax; nothing that
    consumes the interface changes. `head_args` go to GaussianHead."""
    def __init__(self, obs_dim, act_dim, hidden=64, lr=1e-2, seed=None,
                 **head_args):
        rngs = nnx.Rngs(d2l.get_key() if seed is None else seed)
        super().__init__(GaussianHead(obs_dim, act_dim, hidden, **head_args,
                                      rngs=rngs),
                         tanh_mlp(obs_dim, hidden, 1, rngs=rngs), lr)

    def log_prob(self, obs, act, policy=None):
        """log pi(a|s): the Normal density, summed over action dimensions."""
        mean, std = (self.policy if policy is None else policy)(obs)
        return jax.scipy.stats.norm.logpdf(act, mean, std).sum(-1)

    def act(self, obs, rng):
        """Sample mu(s) + sigma(s) z, z ~ N(0, I) from the numpy rng."""
        mean, std = d2l.forward_np(self.policy, obs)   # compiled, as in tabular
        return mean + std * rng.standard_normal(mean.shape, dtype=np.float32)

    def act_greedy(self, obs, rng=None):
        """The mean action mu(s)."""
        return d2l.forward_np(self.policy, obs)[0]
```

环境把每个抽到的力矩裁剪（clip）到 $[-2, 2]$，因此 `act` 可以返回无界的高斯抽取；`log_prob` 给未裁剪的样本（sample）打分，练习 :exref:`ex_deep-rl-gaussian-score` 说明估计为什么仍然无偏（unbiased）。更新只用 `log_prob` 的梯度，也就是得分。令 $z = (a - \mu)/\sigma$，高斯的得分是

$$\frac{\partial \log \pi}{\partial \mu} = \frac{z}{\sigma}, \qquad \frac{\partial \log \pi}{\partial \log \sigma} = z^2 - 1.$$

权重为正时，高于均值的样本把 $\mu$ 往上拉，任一方向上远离均值的样本把 $\sigma$ 往上拉，靠近均值的样本把 $\sigma$ 往下拉。我们对照高斯密度的公式检查 `log_prob`，并在 $\sigma = 0.5$ 以及五个随机的状态和动作上，对照这两个公式检查它的梯度。均值层的偏置以导数 $1$ 进入 $\mu$，因此它的梯度就是这五个样本上关于 $\mu$ 的得分之和：

```{.python .input #deep-rl-the-gaussian-policy-2}
%%tab pytorch
sigma = 0.5
gp = GaussianPolicy(3, 1, seed=1)
gp.policy.log_std.data.fill_(np.log(sigma))
rng = np.random.default_rng(1)
obs = rng.standard_normal((5, 3)).astype(np.float32)
act = rng.standard_normal((5, 1)).astype(np.float32)
z = (act - np.stack([gp.act_greedy(o) for o in obs])) / sigma
hand = -0.5 * z ** 2 - np.log(sigma) - 0.5 * np.log(2 * np.pi)
print('density:', np.allclose(gp.log_prob_np(obs, act), hand.sum(-1), atol=1e-5))
gp.log_prob(torch.as_tensor(obs), torch.as_tensor(act)).sum().backward()
g_mu, g_ls = gp.policy.mean.bias.grad.numpy(), gp.policy.log_std.grad.numpy()
print('score in mu:', np.allclose(g_mu, (z / sigma).sum(0), atol=1e-4),
      '| score in log sigma:', np.allclose(g_ls, (z ** 2 - 1).sum(0), atol=1e-4))
```

```{.python .input #deep-rl-the-gaussian-policy-2}
%%tab jax
sigma = 0.5
gp = GaussianPolicy(3, 1, seed=1)
gp.policy.log_std[...] = jnp.full(1, np.log(sigma))
rng = np.random.default_rng(1)
obs = rng.standard_normal((5, 3)).astype(np.float32)
act = rng.standard_normal((5, 1)).astype(np.float32)
z = (act - np.stack([gp.act_greedy(o) for o in obs])) / sigma
hand = -0.5 * z ** 2 - np.log(sigma) - 0.5 * np.log(2 * np.pi)
print('density:', np.allclose(gp.log_prob_np(obs, act), hand.sum(-1), atol=1e-5))
g = nnx.grad(lambda p: gp.log_prob(obs, act, p).sum())(gp.policy)
g_mu, g_ls = np.asarray(g.mean.bias[...]), np.asarray(g.log_std[...])
print('score in mu:', np.allclose(g_mu, (z / sigma).sum(0), atol=1e-4),
      '| score in log sigma:', np.allclose(g_ls, (z ** 2 - 1).sum(0), atol=1e-4))
```

三项检查都打印出 `True`：`log_prob` 就是高斯密度，它的梯度就是更新所用的得分。

### 摆（Pendulum）

曲线报告的是未折扣的 200 步回报，而更新按 $\gamma = 0.95$ 折扣，有效视界为 20 步。这里的折扣是我们的选择，不是任务的一部分。一个力矩对接下来几十步要紧得多，远胜过对一百步之后那份代价的影响；更短的视界给出方差更低、但相对所报告的目标带有一些偏差的目标。在我们的运行里，$\gamma = 0.9$ 训练得大约一样好。

`pendulum_agent` 把均值层的权重和偏置设为零（`zero_mean=True`），使每个随机种子都从 $\mu = 0$、$\sigma = 1$ 出发，不论其他层怎么随机抽取。均值落在 $[-2, 2]$ 之外会使学习停住。环境会把几乎每一个样本裁剪到同一个边界，奖励不再依赖于抽到的是哪一个样本，得分则被乘上不携带动作信息的权重。我们这些层的初始化把初始均值稳稳留在边界之内，但权重更大的初始化会在某些种子上把它放到边界外，那些种子就停住。策略的最后一层用非常小或为零的权重，是同策略方法的一条标准建议 :cite:`Andrychowicz.Raichuk.Stanczyk.ea.2021`。策略必须先学会把摆荡起来，然后才能平衡它，因此我们训练 300 次更新，每次八个回合：

```{.python .input #deep-rl-the-score-does-not-care-that-the-action-is-real}
%%tab pytorch, jax
def pendulum_agent(seed):   # every seed starts at mu = 0
    return GaussianPolicy(3, 1, seed=seed, zero_mean=True)

runs_p = d2l.run_seeds(train_reinforce, 3, make_agent=pendulum_agent,
                       env_name='Pendulum-v1', gamma=0.95, num_updates=300)
d2l.plot_curves({'REINFORCE + learned baseline': runs_p[:, :, 0]},
                xlabel='update', ylabel='mean return of the batch',
                reference=-200, smooth=10)
```

回报从接近 $-1200$ 开始。每一次运行都学会把摆荡起来并平衡住。它的十次更新平均大约在 150 到 300 次更新之后越过 $-200$，也就是在几十万个环境步之后，而它最好的成绩留在大约 $-150$ 与 $-200$ 之间。后来的更新大多留在那个水平附近，尽管一次运行可以在几次更新里回落几百。整个运行中 $\sigma$ 降到初始值的大约一半，正是练习 :exref:`ex_deep-rl-gaussian-score` 在好动作附近所预测的方向。这里时限修正是要紧的：每个 Pendulum 回合都被截断，而没有这一修正时，我们的运行里只有大约一半的随机种子在同样的预算内到达 $-200$。

几十万步，对这么小的任务是大量的经验（experience）。每个 1,600 步的批量驱动一次更新，然后就被丢掉，而权重来自整段回报，不是来自对每个动作之价值的一份学到的估计。软演员–评论家（soft actor-critic, SAC）（:numref:`sec_sac`）在同一任务上大约 5,000 到 11,000 步之内到达 $-200$。一种方法怎样才能从每个样本里多学出这么多，正是 :numref:`chap_deep_rl` 要问的问题。

### 得分函数与路径梯度（Score-Function and Pathwise Gradients）

连续动作还允许第二种方式，对一份期望（expectation）奖励求导。考虑单个状态、高斯策略 $a \sim \mathcal{N}(\mu, \sigma^2)$，以及一个已知的、可微的奖励 $Q(a)$。$\mathbb{E}[Q(a)]$ 相对于 $\mu$ 的梯度有两个等价的形式：

$$
\begin{aligned}
\nabla_\mu\, \mathbb{E}\big[ Q(a) \big] &= \mathbb{E}\Big[ Q(a)\, \frac{a - \mu}{\sigma^2} \Big] = \mathbb{E}\big[ Q'(\mu + \sigma z) \big], \\
z &\sim \mathcal{N}(0, 1).
\end{aligned}
$$
:eqlabel:`eq_score_vs_pathwise`

第一个等式是本章通篇使用的得分函数恒等式。第二个代入 $a = \mu + \sigma z$，从而把 $\mu$ 从分布移进 $Q$，并穿过样本求导。这就是*路径*梯度，或重参数化（reparameterization）梯度 :cite:`Kingma.Welling.2014`，:numref:`fig_rl_score_vs_pathwise` 画出每个估计器的梯度流向何处。$Q$ 已知时，两者都无偏。我们在 $Q(a) = -(a - 1)^2$、$\mu = 0$、$\sigma = 0.5$ 上比较它们的噪声，那里的精确梯度是 $2$：

```{.python .input #deep-rl-score-function-versus-pathwise-gradients}
%%tab pytorch
def Q(a):                     # a stand-in critic, differentiable in the action
    return -(a - 1.0) ** 2

sigma, N = 0.5, 100000
a = sigma * np.random.default_rng(2).standard_normal(N, dtype=np.float32)
g_score = Q(a) * a / sigma ** 2               # score-function samples, mu = 0
at = torch.as_tensor(a).requires_grad_(True)  # pathwise: grad through a
Q(at).sum().backward()
g_path = at.grad.numpy()                      # per-sample dQ/da (da/dmu = 1)
print(f'score:    mean {g_score.mean():.2f}, variance {g_score.var():.1f}')
print(f'pathwise: mean {g_path.mean():.2f}, variance {g_path.var():.2f}')
print(f'score variance if Q gains a constant +10: '
      f'{((Q(a) + 10) * a / sigma ** 2).var():.0f}; pathwise is unchanged')
```

```{.python .input #deep-rl-score-function-versus-pathwise-gradients}
%%tab jax
def Q(a):                     # a stand-in critic, differentiable in the action
    return -(a - 1.0) ** 2

sigma, N = 0.5, 100000
a = sigma * np.random.default_rng(2).standard_normal(N, dtype=np.float32)
g_score = Q(a) * a / sigma ** 2               # score-function samples, mu = 0
g_path = np.asarray(jax.vmap(jax.grad(Q))(jnp.asarray(a)))  # per-sample dQ/da
print(f'score:    mean {g_score.mean():.2f}, variance {g_score.var():.1f}')
print(f'pathwise: mean {g_path.mean():.2f}, variance {g_path.var():.2f}')
print(f'score variance if Q gains a constant +10: '
      f'{((Q(a) + 10) * a / sigma ** 2).var():.0f}; pathwise is unchanged')
```

两个样本均值都接近 $2$。精确的单样本方差，得分函数是 $21.75$，路径估计器是 $1.0$，比值大约是二十；把常数 $10$ 加到 $Q$ 上，把得分函数的方差提高到 $281.75$，因为 $Q$ 乘在得分上。路径估计器只依赖于 $Q'$，因此一个常数并不改变它。练习 :exref:`ex_deep-rl-score-pathwise-variance` 推导这些方差；比值依赖于 $Q$、$\sigma$ 以及偏移。更低方差的代价，是必须把 $Q$ 当作动作的一个可微函数来用。实践中 $Q$ 是一个学到的评论家 $Q_w$，于是它的动作梯度 $\partial Q_w / \partial a$ 的误差就变成策略梯度里的偏差。

![同一梯度的两个估计器。(a) 得分函数估计器只经由返回的奖励使用环境，因此环境不必可微。(b) 路径估计器把样本写成 $a = \mu_\theta(s) + \sigma_\theta z$，这里只有一个学到的 $\sigma_\theta$，并穿过 $\partial Q_w / \partial a$ 与 $\partial a / \partial \theta$ 求导。评论家 $Q_w$ 必须对动作可微。它可以在回放（replay）的数据上用回归来训练，而它在 $\partial Q_w / \partial a$ 上的误差会变成梯度中的偏差。](../img/mdl-rl-score-vs-pathwise.svg)
:label:`fig_rl_score_vs_pathwise`

路径形式也是连续控制得以避免在动作上做最大化的办法。基于价值的方法靠计算 $\max_a Q(s, a)$ 来行动：在湖上，这是四个动作里的一次查找；而对每一步的 $a \in \mathbb{R}^d$，这是一个优化问题。确定性策略梯度（deterministic policy gradient）改为训练一个演员网络去输出高价值的动作，穿过一个学到的评论家跟随 $\partial Q_w / \partial a$ :cite:`Silver.Lever.Heess.ea.2014`。

## 跨状态的泛化（Generalization across States）

开头所要的，是一个给相似状态以相似值的函数。:eqref:`eq_deeprl_kernel` 说，一步梯度按照核 $k$ 在各状态之间铺开。我们现在对一个刚建好的价值网络测量这一铺开，其形状与训练 CartPole 的那个相同。

### 状态耦合的一次探测（A Probe of State Coupling）
:label:`subsec_deeprl_coupling`

这次探测在 $[-1, 1]^4$ 的 256 个随机状态中取一个，用一步梯度把 $\hat{V}$ 推向比它当前估计高一个单位的目标，并记下全部 256 个状态上的改变。然后对一张有十六项的表做同样的事。每次探测都用普通 SGD（`d2l.plain_sgd`，:numref:`sec_utils`）换掉 Adam 优化器 `opt_v`，使这一步遵循 :eqref:`eq_deeprl_kernel`；Adam 会按每个参数自己的滑动尺度去重缩放。`fit_value` 最小化的是均方误差，其梯度是半平方误差之梯度的两倍，因此表用 $0.25$ 的步把它的那一项移动 $0.5$。这个单元格按与被推动状态的距离，给其余 255 次探测排序：

```{.python .input #deep-rl-generalization-couples-states-measured}
%%tab pytorch, jax
net_probe = ActorCritic.mlp(4, 2, seed=0)
tab_probe = ActorCritic.tabular(16, 4, seed=0)
for ac, lr in ((net_probe, 0.02), (tab_probe, 0.25)):  # one plain step
    ac.opt_v = d2l.plain_sgd(ac.value, lr)
S = np.random.default_rng(0).uniform(-1, 1, (256, 4)).astype(np.float32)
before = net_probe.value_np(S)
fit_value(net_probe, S[:1], before[:1] + 1.0)      # raise ONE state
dV = net_probe.value_np(S) - before
order = 1 + np.argsort(np.linalg.norm(S[1:] - S[0], axis=1))  # nearest first
before_t = tab_probe.value_np(np.arange(16))
fit_value(tab_probe, np.arange(1), before_t[:1] + 1.0)
dV_t = tab_probe.value_np(np.arange(16)) - before_t
print(f'network: nudged state {dV[0]:+.2f}; 10 nearest probes '
      f'{dV[order[:10]].mean():+.2f}, 10 farthest {dV[order[-10:]].mean():+.2f}; '
      f'{(dV[1:] < 0).sum()} of 255 moved down')
print(f'table:   nudged entry {dV_t[0]:+.2f}; '
      f'largest move among the other fifteen: {np.abs(dV_t[1:]).max():.6f}')
```

被推动的状态上升，离它最近的十次探测上升得几乎一样多，超过它的改变的百分之八十。改变随距离衰减，在最远的探测上接近零或略为负：有些探测朝另一边移动。表把被推动的那一项移动 $+0.50$，其他任何一项都不动。最远的探测向下移多远、有多少探测向下移，取决于网络的随机初始化；形状则不取决于它。:numref:`fig_rl_table_vs_network` 在一维状态上画出同一对照。

![一次价值更新碰到什么。一维状态上的价值估计，分别拟合成一张十六项的表，以及一个有 64 个 tanh 单元的网络；每一个都朝一个目标走一步梯度，该目标比它在标记状态 $x_0$ 处的估计高出一个单位，各自的步长 $\eta_V$ 选得使 $x_0$ 移动 $+0.50$。(a) 表移动一项，此外什么也不动。(b) 网络移动整条曲线，因为每个状态的估计都与 $x_0$ 的估计共享参数。(c) 两种改变并排放着。到一阶，对目标 $y$，网络的改变是 $\eta_V\,\big(y - \hat{V}(x_0)\big)\,k(x, x_0)$，其中 $k$ 是参数梯度在 $x$ 与 $x_0$ 处的内积（inner product）：$x_0$ 周围的一个隆起，在 $x \approx 0.7$ 之外转为负，并在远端达到 $-0.20$。](../img/mdl-rl-table-vs-network.svg)
:label:`fig_rl_table_vs_network`

正的隆起就是泛化：一个状态上的经验告诉与它相似的那些状态上的估计，这就是一个网络无需手工划分状态空间也能学会 CartPole 的原因。负的远场是干扰（interference）：拟合状态空间的一块区域，会改变批量并不包含的区域里的估计。一个平衡得很好的 CartPole 策略，收集到的是几乎直立的状态所组成的批量，拟合它们会移动批量从未访问过的、杆角很大处的估计（练习 :exref:`ex_deep-rl-tangent-kernel` 把这一点追下去）。这样的改变可以使训练曲线下跌，即便每一次更新都把自己的批量拟合得很好。

### 蒙特卡洛智能体的局限（Limits of the Monte Carlo Agent）

本节的价值网络拟合的是观测到的回报，只有在时限切断处例外，那里的目标含有它自己的估计 $\hat{V}(s_T)$。离开切断处，拟合它就是普通的回归。那些在每一步都*自举*的方法，把下一状态的估计放进每一个目标，就失去这一性质。它们的目标随着每一次更新而移动，更新不再是某个固定目标的梯度；一旦用了非线性逼近器，或用了来自另一条策略的数据，迭代（iteration）就可能发散（diverge） :cite:`Tsitsiklis.VanRoy.1997`。

我们现在可以带着 REINFORCE 估计器、一个拟合好的基线和时限修正，在连续状态与连续动作上训练一个策略网络。这个智能体仍有三个局限。它要等每一个回合结束，因为它的目标是整段回报；:numref:`sec_actorcritic` 靠自举更早地学习。它把每个批量用于一步然后丢掉；:numref:`sec_ppo` 把一个批量复用于少数几个加以约束的步，:numref:`sec_dqn` 则回放旧的转移（transition）。它不限制一次更新把策略移动多远，而一次大的移动既可能毁掉当前的回报，也可能毁掉接下来收集到的数据。:numref:`chap_deep_rl` 把这三件局限，连同这里几十万步与软演员–评论家一万步之间的差距，一起接下来。

## 方法地图（A Map of the Methods）

本章和下一章给出许多方法。两个问题给每一种定位：它学习什么，以及哪些数据可以驱动它的更新？:numref:`fig_rl_roadmap` 沿着这两个问题把这些方法排开。

![本章与 :numref:`chap_deep_rl` 的方法，按它们学习什么、以及哪些数据可以驱动其更新来排列。实线框放的是本章的方法；虚线框和灰色的名字属于 :numref:`chap_deep_rl`。行为克隆（behavior cloning）从一份固定的演示（demonstration）集合学习，而数据集聚合（dataset aggregation, DAgger）从学习器自己的、由一位专家（expert）重新标注的状态学习，因此落在同策略那一列。价值迭代（value iteration）落在异策略（off-policy）那一列，因为它的更新用的是已知的核，而不是来自任何一条策略的数据。从同策略的策略框出发的箭头，标出对近期批量的复用；这需要一次修正，因为自这些批量被收集以来，策略已经变了。异策略一列里学到的模型，拟合的是智能体自己存下来的经验，智能体在其中做规划（planning）（:numref:`sec_model_based`）。](../img/mdl-rl-roadmap.svg)
:label:`fig_rl_roadmap`

:numref:`tab_rl_map` 列出两章的算法，每一种估计什么、可以使用哪些数据，以及在何处引入。

:这两章的算法地图。"点名于"标出本书加以描述、但并不实现的方法。
:label:`tab_rl_map`

| 算法 | 它估计什么 | 哪些数据可以驱动更新 | 何处 |
|:--|:--|:--|:--|
| 价值迭代、策略迭代（policy iteration） | 通过扫描 Bellman 算子（Bellman operator）得到精确的 $V^*$；通过策略评估（policy evaluation）得到 $V^\pi$ | 无：它使用核 $P$ 与奖励 $r$ | :numref:`sec_valueiter` |
| 行为克隆 | 在演示上用交叉熵（cross-entropy）拟合 $\pi(a \mid s)$ | 一份固定的专家数据集 | :numref:`sec_imitation` |
| DAgger | 同样的拟合 | 学习器自己的状态，由随叫随到的专家重新标注 | :numref:`sec_imitation` |
| LQR、iLQR、滚动视界的模型预测控制（receding-horizon model predictive control, MPC） | 经由 Riccati 递推得到的精确二次待走代价（cost-to-go）$V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$，以及线性反馈 $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ | 无：它对已知动力学（dynamics）$f(\mathbf{x}, \mathbf{u})$ 与二次代价（quadratic cost）求导 | :numref:`sec_optimal_control` |
| 表格式 Q 学习（Q-learning） | 由抽样备份（sampled backup）得到的 $Q^*$ | 任何行为的转移（异策略） | :numref:`sec_qlearning` |
| SARSA | 行为自己的 $Q$，把探索（exploration）包括在内 | 它自己的转移（同策略） | :numref:`sec_qlearning` |
| 确定性等价规划（certainty-equivalent planning） | 按样本计数得到的那个模型的 $Q^*$ | 任何行为的转移，经过计数 | :numref:`sec_qlearning` |
| UCB、Thompson 抽样 | 臂（arm）的均值，加上它们的不确定性 | 它自己在赌博机（bandit）上的拉动 | :numref:`sec_exploration` |
| REINFORCE | 由得分函数得到的 $\nabla_\theta J$ | 仅来自当前策略的新轨迹（trajectory） | :numref:`sec_policygradient` |
| 带基线的 REINFORCE、RLOO | 方差更低的同一梯度 | 来自当前策略的新轨迹 | :numref:`sec_baselines` |
| 组相对策略优化（Group Relative Policy Optimization, GRPO） | 组归一化的优势（advantage），没有价值网络 | 每个提示的新组，每一组复用于少数几个裁剪步 | 权重见 :numref:`sec_baselines`；机制见 :numref:`sec_rl_sequences` |
| 带学到的基线的 REINFORCE，用在网络上 | 作为网络的 $\pi_\theta$ 与 $\hat{V}$ | 来自当前策略的新轨迹 | :numref:`sec_deeprl` |
| 演员–评论家（A2C） | $\pi_\theta$，加上一个自举的评论家 | 新的、接近当前策略的轨迹 | :numref:`sec_actorcritic` |
| 近端策略优化（proximal policy optimization, PPO） | 概率比经过裁剪的 $\pi_\theta$ | 一个批量，复用若干步 | :numref:`sec_ppo` |
| KL 正则化的（KL-regularized）策略优化（基于人类反馈的强化学习（RLHF）背后的目标） | 按奖励从一份参考（reference）倾斜开的策略 | 由学到的奖励打分的展开（rollout） | :numref:`sec_regularized`；大规模的 RLHF 留给语言模型部分，那里会更深入地讨论 |
| DQN、双深度 Q 网络（Double DQN） | 作为网络的 $Q$ | 存放过时经验的回放缓冲区（replay buffer） | :numref:`sec_dqn` |
| Rainbow | DQN 加上它那些被测量过的组成部分 | 一个回放缓冲区 | 点名于 :numref:`sec_deep_rl-further-reading` |
| 深度确定性策略梯度（deep deterministic policy gradient, DDPG）、双延迟深度确定性策略梯度（Twin Delayed DDPG, TD3） | 一个评论家，以及一个被训练来最大化它的确定性演员 | 一个回放缓冲区（异策略） | 点名于 :numref:`sec_sac` |
| SAC | 孪生软评论家，以及一个最大化奖励加熵（entropy）的随机压缩（squashed）演员 | 一个回放缓冲区（异策略） | :numref:`sec_sac` |
| 学到的模型里的模型预测控制；蒸馏（distill）进策略的搜索 | 用回归拟合的动力学模型与奖励模型（reward model），以及在其中搜出的规划 | 智能体自己存储的经验，重新拟合进模型 | :numref:`sec_model_based` |
| Dyna、基于模型的策略优化（model-based policy optimization, MBPO） | 同一个模型，用来给一个异策略学习器想象出额外的转移 | 一个回放缓冲区，加上模型展开 | 点名于 :numref:`sec_model_based` |
| 带悲观（pessimism）的离线（offline）Q 学习、保守 Q 学习（conservative Q-learning, CQL） | 在数据稀薄处受到惩罚的 $Q$ | 一份固定的日志数据集，完全没有交互 | :numref:`sec_offline` |
| Decision Transformer | 一个以回报为条件的序列模型 | 一份固定的日志数据集 | 点名于 :numref:`sec_offline` |
| MuZero、Dreamer | 环境的一个学到的模型，用来在其中规划或想象 | 它自己的交互，经由模型回放 | 点名于 :numref:`sec_deep_rl-further-reading` |
| 直接偏好优化（direct preference optimization, DPO） | 直接从偏好得到的正则化最优 | 一份固定的偏好数据集 | :numref:`sec_rl_sequences`；大规模的偏好优化留给语言模型部分，那里会更深入地讨论 |

## 小结

连续状态上的一张表，每次访问都要一行，因此策略和价值估计变成网络；表是独热状态上的线性网络这一特例。策略梯度的推导只需要得分，因此带学到的基线的 REINFORCE 可以搬到网络上，再加三件实际的事：基线用足够多的回归步去跟上它的目标，权重经过归一化，被时限切断的回合用它们最后那个状态的价值做自举。这个循环所跑的更新是逐步的代理，而不是 $J$ 的无偏梯度，并且它的损失值说明不了表现。高斯策略把这个循环扩展到连续的力矩上；有了它，每一次 Pendulum 运行都把摆荡起来并平衡住，用掉几十万步。一次更新会移动每一个状态上的估计，抬高相似的状态，压低远处的状态。这个智能体要等完整的回合，每个批量只用一次，也不限制自己走出的步，:numref:`chap_deep_rl` 就从这里开始。

## 练习

1. **时限处的折扣。** `train_reinforce` 给出每个批量里各回合的未折扣平均回报，而它的更新按 $\gamma = 0.99$ 处的待走回报给每一步加权。CartPole 的每一步挣得奖励 $1$，环境把任何到达 500 步的回合截断。
    1. 证明长度为 $T$ 的回合，其折扣回报是 $(1 - \gamma^T)/(1 - \gamma)$，并对 $T \in \{20, 100, 200, 500\}$ 求值。由此得出：未折扣回报与折扣回报给各回合的排序相同。当一个回合从 200 步延长到 500 步时，两者各自按什么因子增长？
    1. 没有时限修正时，计算一个到达时限的回合在 $t \in \{0, 400, 450, 490\}$ 处的待走回报 $\hat{G}_t$。价值网络只看得到状态，而成功回合后期的状态与它早期的状态相似。成功回合最后几步的权重倾向于取什么符号，策略更新又对这些步上所采取的动作做了什么？
    1. `train_reinforce` 把 `batch.truncation_bootstrap(gamma, ac.value_np)` 加到这些目标上。设 $\hat{V}$ 在杆朝上的每一个状态都预测 $1/(1 - \gamma)$。证明一个被截断回合的每一步，其目标 $y_t$ 于是都等于 $1/(1 - \gamma)$，不论它离时限有多远。为什么一个以杆倒下而结束的回合，其目标仍然朝结束处收缩，而这又为什么是对的？
    1. 每个 Pendulum 回合都被截断，而在 CartPole 上只有成功的回合被截断。用这一点解释，为什么去掉修正使 Pendulum 变慢的程度远大于 CartPole。
   :exlabel:`ex_deep-rl-time-limit`

1. [code] **高斯得分。** `GaussianHead` 用均值 $\mu$ 与对数标准差 $\ell = \log \sigma$ 来参数化一个一维动作，$\ell$ 就是 `log_std`。对一个抽到的动作 $a$，记 $z = (a - \mu)/\sigma$。
    1. 证明 $\partial \log \pi / \partial \mu = z / \sigma$ 与 $\partial \log \pi / \partial \ell = z^2 - 1$，并且两者在该策略下的均值都为零。
    1. 设 $Q$ 是动作的一个二次函数，二阶导数为 $Q''$。利用 $\mathbb{E}[z^4] = 3$，证明 $\mathbb{E}\big[Q(a)\,(z^2 - 1)\big] = \sigma^2 Q''$。在 $Q$ 的一个极大值附近，期望中的策略梯度步把 $\sigma$ 往哪个方向移动？这对一个均值正在接近最佳动作的策略的探索意味着什么？
    1. Pendulum 把每个抽到的力矩裁剪到 $[-2, 2]$，而 `log_prob` 给未裁剪的样本打分。解释为什么得分函数估计对于被裁剪的环境的回报仍然无偏。
    1. 用 `GaussianPolicy(3, 1, state_std=True)` 建造 `pendulum_agent` 的智能体，使 $\sigma$ 依赖于状态，并像 Pendulum 那次运行一样，用 `train_reinforce` 训练三个随机种子。每 25 次更新，在下垂状态 $(\cos\vartheta, \sin\vartheta, \dot{\vartheta}) = (-1, 0, 0)$ 与直立状态 $(1, 0, 0)$ 处记录 $\sigma$。$\sigma$ 先在哪里缩小，这与第 (b) 问如何相符？把回报曲线与 `runs_p` 比较。

    *改编自 Richard S. Sutton 与 Andrew G. Barto，[《强化学习导论》](http://incompleteideas.net/book/RLbook2020.pdf)（*Reinforcement Learning: An Introduction*），练习 13.4。*
   :exlabel:`ex_deep-rl-gaussian-score`

1. [code] **不连续的奖励。** :eqref:`eq_score_vs_pathwise` 的第二个等式穿过 $Q$ 求导。取 $\mu = 0$ 与 $\sigma = 0.5$，如同计算 `g_score` 与 `g_path` 时那样，并取阈值奖励：$a > 1$ 时 $Q(a) = 1$，否则 $Q(a) = 0$。
    1. 计算精确梯度 $\nabla_\mu \mathbb{E}[Q(a)]$。路径估计器对每一个样本返回什么？第二个等式的推导在哪一步失败？
    1. 把该计算中的 `Q` 换成光滑的阶跃 $Q_k(a) = 1 / \big(1 + e^{-k(a - 1)}\big)$，其中 $k \in \{1, 10, 100, 1000\}$，并记录 `g_score` 与 `g_path` 的均值和方差。样本是单精度的，因此当 $k \geq 100$ 时，因子 $e^{-k(a - 1)}$ 在最小的那些样本上溢出，按所写公式求出的导数在那里是 NaN；请用一个数值稳定的 sigmoid 来实现 $Q_k$。把两个方差对 $k$ 作图。大的 $k$ 处，哪一个估计器的方差更低？说明 `g_path` 的方差如何经由 $Q_k'$ 的高度与宽度依赖于 $k$，以及 `g_score` 的方差如何经由 $Q_k$ 依赖于 $k$。
    1. Pendulum 把每个抽到的力矩裁剪到 $[-2, 2]$。穿过被裁剪的力矩所做的路径估计，在这个区间之外的样本上返回什么？为什么练习 :exref:`ex_deep-rl-gaussian-score`c 的得分函数估计不会丢掉这些样本？

1. **代理损失的值。** `policy_step` 在当前策略刚刚收集到的批量上计算代理 :eqref:`eq_pg_surrogate_loss`。来自 `d2l.standardize` 的权重，在该批量的 $N$ 步上均值为 $0$、标准差为 $1$。
    1. 证明 $L(\theta) = -s\, c$，其中 $s$ 是 $\log \pi_\theta(a_t \mid s_t)$ 在批量上的标准差，$c$ 是这些权重与这些对数概率之间的相关系数（correlation coefficient）。由此得出 $|L(\theta)| \leq s$。
    1. 对只有一个动作维的 `GaussianPolicy`，证明对每一个均值网络、每一个 $\sigma$，都有 $s \approx 1/\sqrt{2}$。这对 Pendulum 运行的策略损失意味着什么？
    1. 当策略在 CartPole 上变得近乎确定性（deterministic）时，$s$ 如何表现？这对训练后期 $L$ 的值意味着什么？
   :exlabel:`ex_deep-rl-surrogate-value`

1. [code] **Adam 下的归一化。** ● 在普通 SGD 下，把权重除以它们的标准差会改变有效学习率（练习 :exref:`ex_baselines-step-size-confound-quantified`，见 :numref:`sec_baselines`）。`train_reinforce` 改为用 Adam 来更新。它对每个坐标的一步是 $-\eta\, \hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon_0)$，其中 $\hat{m}_t$ 与 $\hat{v}_t$ 是梯度 $g_t$ 以及 $g_t^2$ 的、经过偏差校正的移动平均，衰减率分别为 $\beta_1 = 0.9$ 与 $\beta_2 = 0.999$。
    1. 证明当 $\epsilon_0 = 0$ 时，把每一个梯度乘以同一个常数 $c > 0$，不会改变任何一步 Adam。
    1. 证明

       $$\hat{v}_t = \frac{1 - \beta_2}{1 - \beta_2^t} \sum_{i=1}^{t} \beta_2^{t-i} g_i^2.$$

       在 $t = 300$、也就是 Pendulum 运行的长度上，最老的与最新的平方梯度，其权重相差什么因子？设某个坐标的梯度保持固定的符号，并在 300 次更新的运行走到一半时，尺度下降到十分之一。运行结束时的步比开始时的步小什么因子？
    1. 在 `train_reinforce` 里保留 `d2l.standardize` 的中心化，但丢掉它的除法，使权重成为 `A - A.mean()`，其中 `A = G - ac.value_np(batch.obs)`，于是两个变体只在尺度上不同。记下每个批量的权重标准差，并在 CartPole 与 Pendulum 上把两个变体各训练三个随机种子。每个任务上，权重的尺度如何演化？第 (b) 问预言，丢掉除法会在哪一个任务上更多地改变回报曲线？
   :exlabel:`ex_deep-rl-normalization-adam`

1. **得分方差与路径方差。** ● 样本 `g_score` 与 `g_path` 估计 :eqref:`eq_score_vs_pathwise` 的两种形式，其中 $Q(a) = -(a - 1)^2$ 且 $\mu = 0$。对 $z \sim \mathcal{N}(0, 1)$，使用 $\mathbb{E}[z^4] = 3$ 与 $\mathbb{E}[z^6] = 15$。
    1. 证明得分函数估计的单样本方差是 $15\sigma^2 + 14 + 1/\sigma^2$，路径估计的是 $4\sigma^2$。在 $\sigma = 0.5$ 处计算两者，并与打印出的方差比较。
    1. 把常数 $c$ 加到 $Q$ 上，等同于减去基线 $b = -c$。利用 :numref:`sec_baselines` 的练习 :exref:`ex_baselines-optimal-constant-baseline` 里 $b^*$ 的公式中的得分 $a/\sigma^2$，证明 $b^* = -(1 + 3\sigma^2)$，并且得分函数方差的最小值是 $6\sigma^2 + 8$。用你的公式核对 $c = 10$ 时打印出的方差。
    1. 令 $\sigma \to 0$。有最优基线时和没有最优基线时，两种方差各自如何表现？借助 $Q$ 在 $\mu$ 附近的泰勒展开，解释得分函数方差的极限 $8$。两个估计器中，哪一个对一个确定性的演员仍然可用？
   :exlabel:`ex_deep-rl-score-pathwise-variance`

1. [code] **正切核。** ● 对 `dV` 的测量，用 `fit_value` 的一步普通 SGD，在一个探测状态上抬高 $\hat{V}$。用 $w$ 记价值网络的参数，并写

   $$k(s, s') = \nabla_w \hat{V}(s)^\top \nabla_w \hat{V}(s')$$

   为其正切核，如 :eqref:`eq_deeprl_kernel`。
    1. 证明在 $\frac{1}{2}\big(y - \hat{V}(s_0)\big)^2$ 上、大小为 $\eta$ 的一步梯度，把 $s$ 处的估计改变 $\eta\, \big(y - \hat{V}(s_0)\big)\, k(s_0, s) + O(\eta^2)$。`fit_value` 最小化的却是 $\big(y - \hat{V}(s_0)\big)^2$；这一来，预测如何改变？
    1. 对一个刚刚构造的 `net_probe`，在 256 个探测状态 `S` 上计算梯度 $\nabla_w \hat{V}$，并计算 $s_0$ = `S[0]` 时的核值 $k(s_0, s)$。不用 Adam，以 $\eta = 10^{-3}$ 朝 $y = \hat{V}(s_0) + 1$ 走一步普通梯度，并把每个探测上测得的改变与预测相比较。
    1. 把 $k(s_0, s) / k(s_0, s_0)$ 对距离 $\|s - s_0\|$ 作图。有多少个探测的核值为负，这个数目与单元格所报告的、向下移动的探测数相比如何？
    1. 一个平衡得很好的 CartPole 策略，收集到的批量大多是近乎竖直的状态。用这个核说明：拟合这样的一个批量，如何改变批量从不包含的、杆角很大处的价值估计与策略。为什么这一改变可以使策略在那些角度上变差？
   :exlabel:`ex_deep-rl-tangent-kernel`

[讨论](https://d2l.discourse.group/t/36800)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §14.9]{.kicker}

强化学习中的函数逼近（Function Approximation in Reinforcement Learning）<br>**作为独热线性网络的表 · 神经正切核 · ActorCritic 多层感知机 · 截断自举 · 高斯策略 · 得分函数与路径梯度**
:::
:::

::: {.slide title="为什么连续控制需要函数逼近（Why Continuous Control Requires Function Approximation）"}
[动机与心智模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **`CartPole-v1` 上状态从不重复访问：** 因为 $\mathbf{s}_t = (x_t, \dot{x}_t, \vartheta_t, \dot{\vartheta}_t)^\top \in \mathbb{R}^4$ 是连续的，智能体在 $1{,}000$ 个回合里永远不会两次访问完全相同的状态向量。
- **共享权重的泛化：** 查找表（lookup table）从 $\vartheta$ 处的一次更新里，对 $\vartheta + 10^{-4}$ 什么也学不到，而神经网络在整个状态空间上共享权重 $\theta$。
:::

::: {.col .fig .big}
@fig:ch14-rl-continuous-generalization
:::
:::
:::

::: {.slide title="作为独热线性网络的表与正切核（Tables as One-Hot Linear Nets and the Tangent Kernel）"}
[一次更新如何铺到各个状态]{.kicker}

::: {.cols .vc}
::: {.col}
$$\Delta \hat{V}_w(s) \approx \eta_V\big(y - \hat{V}_w(s_0)\big)\,k(s, s_0)$$

- **表的隔离（$k(s, s_0) = \mathbf{1}(s = s_0)$）：** 独热特征 $\nabla_w \hat{V}_w(s) = \mathbf{e}_s$ 使每一个未被访问的状态不受触动。
- **神经耦合（$k(s, s_0) = \nabla_w \hat{V}_w(s)^\top \nabla_w \hat{V}_w(s_0)$）：** 对附近的状态 $s \approx s_0$ 为正（泛化），但在远处的状态上为非零或为负（干扰）。
:::

::: {.col .fig}
@fig:ch14-rl-ntk-coupling
:::
:::
:::

::: {.slide title="ActorCritic 容器与 tanh 多层感知机（The ActorCritic Container and Tanh MLPs）"}
[用网络替换策略表与价值表]{.kicker}

::: {.cols .vc}
::: {.col}
- **分开的、64 个单元的 `tanh` 多层感知机：** `ActorCritic` 把一个演员网络（`opt_pi`）与一个评论家基线网络（`opt_v`）配成一对。
- **为什么用 `tanh` 激活：** 在低维的同策略控制基准（benchmark）上，光滑的激活曲面胜过 ReLU（Andrychowicz 等人，2021）。

@deep-rl-the-swap-as-a-three-line-diff-1
:::

::: {.col .narrow}
@fig:ch14-rl-actor-critic-mlps
:::
:::
:::

::: {.slide title="每个批量上的多步价值回归（Multi-Step Value Regression per Batch）"}
[让评论家基线保持准确]{.kicker}

与就地的表格式更新（$\eta_V = 0.1$）不同，价值网络用大小为 $10^{-2}$ 的 Adam 步去拟合 $y_t \sim 100$ 的目标：

@deep-rl-the-swap-as-a-three-line-diff-2

- **为什么每个批量只走一步梯度会落后：** 在 Pendulum 上，每个批量取 `num_steps=1` 只能解释回报方差的 $40\%$–$80\%$（$1 - \textrm{Var}(y - \hat{V})/\textrm{Var}(y)$），在策略权重里留下大量噪声；`num_steps=40` 把所解释的方差提高到 $\approx 99\%$。
:::

::: {.slide title="对时限截断做自举（Bootstrapping Time-Limit Truncations）"}
[避免给长回合加上人为的惩罚]{.kicker}

::: {.cols .vc}
::: {.col}
$$y_t = \hat{G}_t + (1 - \textrm{term}_T)\,\gamma^{T - t}\,\hat{V}_w(s_T)$$

- **CartPole 上数值有多严重（$\gamma = 0.99$）：** 在一次 500 步获胜的第 $t = 490$ 步（$\hat{V} \approx 100$），未经自举的 $\hat{G}_{490} \approx 9.6$ 给出优势 $-90.4$，从而惩罚本来平衡的打法。

@deep-rl-replacing-the-table-with-a-network-2
:::

::: {.col .fig}
@fig:ch14-rl-truncation-bootstrap
:::
:::
:::

::: {.slide title="神经 REINFORCE 的训练循环（The Neural REINFORCE Training Loop）"}
[把展开、截断自举与价值回归合在一起]{.kicker}

`train_reinforce` 每次更新收集 8 个回合，把 `truncation_bootstrap` 加到 `reward_to_go` 上，把经验优势 $y_t - \hat{V}_w(s_t)$ 标准化，把演员更新一次，并把评论家拟合 40 步：

@deep-rl-the-swap-as-a-three-line-diff-3

- **离开精确 $\nabla_\theta J$ 的四件实际做法：** (1) 丢掉 $\gamma^t$，使所有步的权重相等；(2) 在 $s_T$ 上自举，于切断处注入评论家的偏差；(3) 批量中心化把各个样本耦合在一起；(4) 除以批量的 $\sigma$ 与 $N$，在 Adam 的逐坐标归一化之前重缩放梯度。
:::

::: {.slide title="CartPole 上带学到的基线的 REINFORCE（REINFORCE with a Learned Baseline on CartPole）"}
[到达 500 步的上限]{.kicker}

在 `CartPole-v1` 上以 $\gamma = 0.99$（有效视界为 100 步）训练 `ActorCritic.mlp(4, 2)` 的 3 个随机种子，在 50 次更新之内解出这一任务（约 $120{,}000$ 个环境步）：

::: {.cols .vc}
::: {.col}
- **从随机打法迅速爬升：** 未经训练的多层感知机大约在 $20$ 步后让杆倒下；全部 3 个随机种子都在第 50 次更新到达 $500$ 步的上限。
- **截断自举的作用：** 没有 `truncation_bootstrap` 时，后期的更新经常掉到 $500$ 以下，因为成功的轨迹会惩罚自己的最后几步。
:::

::: {.col .fig}
@!deep-rl-the-swap-as-a-three-line-diff-4
:::
:::
:::

::: {.slide title="为什么代理策略损失的值没有信息（Why the Surrogate Policy Loss Value Is Uninformative）"}
[正确地监视强化学习的训练]{.kicker}

深度学习框架通过对标量**代理损失**求导来计算策略梯度，即 $L(\theta) = -\frac{1}{N}\sum_t \tilde{w}_t \log \pi_\theta(a_t \mid s_t)$，其中 $\tilde{w}_t$ 是被分离开的：

::: {.cols .vc}
::: {.col}
$$L(\theta) = -\frac{1}{N}\sum_{t=1}^N \tilde{w}_t\,\log \pi_\theta(a_t \mid s_t) = -s_{\log\pi}\,\textrm{corr}(\tilde{w}, \log\pi)$$

- **梯度对得上，标量值对不上：** CartPole 的回报从 $20$ 爬到 $500$ 时，$L(\theta)$ 徘徊在 $-0.05$ 附近，因为标准化之后的权重 $\tilde{w}_t$ 均值为 $0$、方差为 $1$。
- **调试时的规则：** 始终去监视回合回报、价值所解释的方差，以及策略的熵，决不要去监视 $L(\theta)$ 的那个标量值。
:::

::: {.col .fig}
@!deep-rl-the-estimator-written-as-a-loss
:::
:::
:::

::: {.slide title="连续动作：高斯策略（Continuous Actions: The Gaussian Policy）"}
[给实值力矩做参数化]{.kicker}

对连续控制（`Pendulum-v1`，力矩 $u \in [-2, 2]$），`GaussianPolicy` 用一个多层感知机的均值头 $\mu_\theta(s)$，以及一个可学习的对数标准差参数 $\log\sigma$，把策略写成 $\pi_\theta(a \mid s) = \mathcal{N}(a;\; \mu_\theta(s), \sigma^2)$：

$$\log \pi_\theta(a \mid s) = -\frac{1}{2}z^2 - \log\sigma - \frac{1}{2}\log(2\pi), \qquad \frac{\partial \log \pi_\theta}{\partial \mu} = \frac{z}{\sigma}, \qquad \frac{\partial \log \pi_\theta}{\partial \log\sigma} = z^2 - 1$$

其中 $z = (a - \mu_\theta(s))/\sigma$。

@!deep-rl-the-gaussian-policy-2

- **$\mu$ 与 $\sigma$ 如何适应：** 正的优势权重 $\tilde{w}_t > 0$ 经由 $z/\sigma$ 把均值 $\mu_\theta(s)$ 拉向 $a_t$；离群的 $|z| > 1$ 成功时把 $\sigma$ 加宽，靠近均值的 $|z| < 1$ 成功时把 $\sigma$ 缩小。
:::

::: {.slide title="用神经 REINFORCE 把摆荡起来（Swinging Up Pendulum with Neural REINFORCE）"}
[零均值初始化与样本代价]{.kicker}

在 `Pendulum-v1` 上训练 `GaussianPolicy(3, 1, zero_mean=True)`，共 300 次更新、每次 8 个回合（合计 $480{,}000$ 步），在全部随机种子上把摆荡起来并平衡住：

::: {.cols .vc}
::: {.col}
- **为什么 `zero_mean=True` 要紧：** 把最后的均值层初始化为零（$\mu_0(s) = 0, \sigma_0 = 1$），以免早期的力矩饱和在 $[-2, 2]$ 的裁剪边界上，那里的奖励反馈会消失。
- **同策略的样本代价很高，对照 §{sec_optimal_control} 与 §{sec_sac}：** 与 §{sec_optimal_control} 的 iLQR 规划器不同（它直接对已知的物理求导），无模型（model-free）的 REINFORCE 只从三角观测 $(\cos\vartheta, \sin\vartheta, \dot{\vartheta})$ 和标量奖励学习，要 $150$–$300$ 次更新（约 $300{,}000$ 步）才越过 §{sec_optimal_control} 那条 $-200$ 的平衡线，而异策略的 SAC（§{sec_sac}）将在 $5{,}000$–$11{,}000$ 步内把它解出。
:::

::: {.col .fig}
@!deep-rl-the-score-does-not-care-that-the-action-is-real
:::
:::
:::

::: {.slide title="得分函数与路径动作梯度（Score-Function vs. Pathwise Action Gradients）"}
[穿过连续动作求导的两种方式]{.kicker}

当回报或评论家 $Q(a)$ 是连续动作 $a = \mu + \sigma z$（$z \sim \mathcal{N}(0, 1)$）的可微函数时，可以把得分函数梯度与**路径梯度**相比较（Kingma 与 Welling，2014）：

$$\nabla_\mu\,\mathbb{E}_{a \sim \mathcal{N}(\mu, \sigma^2)}\big[Q(a)\big] = \underbrace{\mathbb{E}\Big[Q(a)\,\frac{a - \mu}{\sigma^2}\Big]}_{\text{score-function estimator}} = \underbrace{\mathbb{E}_{z \sim \mathcal{N}(0, 1)}\big[Q'(\mu + \sigma z)\big]}_{\text{pathwise (reparameterization) estimator}}$$

@!deep-rl-score-function-versus-pathwise-gradients

- **方差低到二十分之一，并且对平移不变：** 在 $\mu = 0$、$\sigma = 0.5$ 的 $Q(a) = -(a-1)^2$ 上，路径估计器的方差是 $1.00$，得分函数是 $21.5$（精确值为 $21.75$），而且给 $Q(a)$ 加上 $+10$ 时它完全不变（那会把得分函数的方差胀到 $281$）。
:::

::: {.slide title="信息流：得分函数与路径评论家（Information Flow: Score Function vs. Pathwise Critic）"}
[黑箱奖励与评论家偏差之间的取舍]{.kicker}

比较这些计算图（computational graph）可以看出，为什么同策略的 REINFORCE 用得分函数，而异策略的连续演员–评论家（DDPG、TD3、SAC）用路径梯度：

![](../img/mdl-rl-score-vs-pathwise.svg){.nostretch width=76%}

- **得分函数 (a)：** 把环境当成一个不可微的黑箱（black box），只返回标量 $R$，因此它适用于离散（discrete）动作和未知的动力学，也不会带上评论家斜率所造成的偏差。
- **路径梯度 (b)：** 穿过一个学到的神经评论家 $Q_w(s, a)$，对 $\partial Q_w / \partial a \cdot \partial a / \partial \theta$ 求导，用对 $\partial Q_w / \partial a$ 中误差的敏感，换来大幅度的方差缩减（variance reduction）。
:::

::: {.slide title="用正切核测量状态耦合（Measuring State Coupling via the Tangent Kernel）"}
[价值多层感知机里的泛化与干扰]{.kicker}

在一个状态 $s_0 \in [-1, 1]^4$ 上走一步普通 SGD，把 $\hat{V}_w(s_0)$ 抬高 $+0.50$，以此来测量这个 64 单元的 `tanh` 多层感知机如何移动另外 255 个随机状态；这些状态按欧氏距离 $\|s - s_0\|$ 排序：

@!deep-rl-generalization-couples-states-measured

- **近处的泛化与远处的漂移：** $\mathbb{R}^4$ 里最近的 10 个状态上升 $+0.43$ 到 $+0.49$（接近 $s_0$ 那次 $+0.49$ 到 $+0.55$ 移动的 $90\%$），而最远的 10 个状态略微漂向负的一侧（$-0.01$ 到 $-0.06$，255 个状态里有 $6$–$15$ 个*向下*移动）；查找表则在 $s_0$ 处移动 $+0.50$，其余处处都是 $0.000000$。
:::

::: {.slide title="把表的隔离与网络的耦合画出来（Visualizing Table Isolation vs. Network Coupling）"}
[函数逼近的两面]{.kicker}

把价值函数（value function）在 $x_0$ 处一次 $+0.50$ 更新之前与之后的一维切片画出来，就可以看出神经强化学习为什么既有力、又脆弱：

![](../img/mdl-rl-table-vs-network.svg){.nostretch width=62%}

- **泛化（$x_0$ 周围那个正的隆起）：** $x_0$ 处的经验立刻告知附近的状态，无需真的去访问它们。
- **干扰与致命三元组：** 去拟合那些直立的 CartPole 状态所组成的批量，会改变大倾斜角处的 $\hat{V}_w(s)$；再与自举以及异策略数据合在一起（这就是 §{sec_dqn} 的**致命三元组**（deadly triad）；Tsitsiklis 与 Van Roy 在 1997 年证明了那种发散），参数在全局上的耦合可以使自举的价值学习发散。
:::

::: {.slide title="综合：第 §{num:chap_reinforcement_learning} 章与第 §{num:chap_deep_rl} 章的路线图（Synthesis: Roadmap of Chapter §{num:chap_reinforcement_learning} and Chapter §{num:chap_deep_rl}）"}
[每种方法学什么、用掉什么数据]{.kicker}

第 §{num:chap_reinforcement_learning} 章与第 §{num:chap_deep_rl} 章的每一种算法，都由两根轴来定位：**它参数化的是什么对象**（价值、策略，或动力学模型），以及**驱动其更新的是哪一种数据分布**：

::: {.cols .vc}
::: {.col}
- **实线框（第 §{num:chap_reinforcement_learning} 章）：** 在 $P$ 上的精确动态规划（dynamic programming），表格式的时序差分（temporal difference）（Q 学习/SARSA），赌博机（UCB/Thompson 抽样），模仿（imitation）（行为克隆/DAgger），最优控制（optimal control）（LQR/iLQR/MPC），以及同策略的蒙特卡洛策略梯度（REINFORCE/RLOO/GRPO）。
- **虚线框（第 §{num:chap_deep_rl} 章）：** 自举的演员–评论家（A2C），经过裁剪的批量复用（PPO），回放缓冲区上的价值网络（DQN、SAC），学到的动力学模型，以及悲观的离线强化学习。
:::

::: {.col .fig}
![](../img/mdl-rl-roadmap.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="概念检查：强化学习中的函数逼近（Concept Check: Function Approximation in RL）"}
[检查你的理解]{.kicker}

检验你对时限处的自举、高斯得分以及路径梯度的理解：

1. **截断自举：** 在一个 500 步的 CartPole 回合里，于第 $t = 490$ 步（$\gamma = 0.99$），若所有直立状态都有 $\hat{V}_w(s) \approx 100$，未经自举的待走回报 $\hat{G}_{490}$ 是多少，自举之后的目标 $y_{490}$ 又是多少？
2. **高斯探索的衰减：** 在高斯得分 $\partial_{\log\sigma} \log \pi_\theta(a \mid s) = z^2 - 1$ 之下，为什么当均值网络 $\mu_\theta(s)$ 收敛到最优动作 $a^*(s)$ 时，$\sigma$ 会自动缩小？
3. **不连续奖励上的得分与路径：** 若一个验证器支付阶跃奖励 $Q(a) = \mathbf{1}(a > 1)$，路径估计器 $\mathbb{E}[Q'(\mu + \sigma z)]$ 返回的梯度是什么，得分函数估计器又为什么仍然有效？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 没有自举时，$\hat{G}_{490} = \sum_{k=0}^9 0.99^k = (1 - 0.99^{10})/0.01 \approx 9.56$，给出一个虚假的负优势 $9.56 - 100 = -90.44$。加上 $\gamma^{10}\hat{V}_w(s_{500}) = 0.99^{10}(100) \approx 90.44$，就恢复 $y_{490} \approx 100.0$，优势回到零。
2. 一旦 $\mu_\theta(s) \approx a^*(s)$，靠近均值的样本（$|z| < 1$，那里 $z^2 - 1 < 0$）取得最高的回报，并收到正的优势权重 $\tilde{w}_t > 0$，而远处的样本（$|z| > 1$）收到负的权重；两边都把 $\log\sigma$ 往下推。
3. 因为除了 $a = 1$ 处的那个跳跃，$Q'(a)$ 处处为零，路径估计器对每一个样本都返回 $0$，于是完全失败；得分函数估计器求导的是 $\log \pi_\theta(a)$ 而不是 $Q(a)$，因此对不连续的奖励仍然无偏。
:::
:::

::: {.slide title="小结：从表格式强化学习到函数逼近（Summary: From Tabular RL to Function Approximation）"}
[要点]{.kicker}

| 组成部分 | 数学形式 | 目的与系统行为 |
|:--|:--|:--|
| **正切核** | $k(s, s_0) = \nabla_w \hat{V}_w(s)^\top \nabla_w \hat{V}_w(s_0)$ | 决定 $s_0$ 处的一步如何泛化到附近的 $s$，并在远处造成干扰 |
| **截断自举** | $y_t = \hat{G}_t + (1 - \textrm{term}_T)\gamma^{T-t}\hat{V}_w(s_T)$ | 当一个回合碰到时钟限制时，把未被记录的未来价值补回去 |
| **代理损失** | $L(\theta) = -\frac{1}{N}\sum_t \tilde{w}_t \log \pi_\theta(a_t \mid s_t)$ | 经由自动微分产生 $-\hat{g}$；它的标量值 $-s_{\log\pi}\textrm{corr}$ 并不跟着回报走 |
| **高斯策略** | $\pi_\theta(a \mid s) = \mathcal{N}(a;\; \mu_\theta(s), \sigma^2)$ | 经由 $\partial_\mu \log\pi = z/\sigma$ 与 $\partial_{\log\sigma}\log\pi = z^2 - 1$ 给连续动作打分 |
| **路径梯度** | $\nabla_\mu \mathbb{E}[Q(a)] = \mathbb{E}_{z \sim \mathcal{N}(0, 1)}[Q'(\mu + \sigma z)]$ | 方差比得分函数低 $20$ 倍，但需要一个可微的评论家 $Q_w$ |
:::

