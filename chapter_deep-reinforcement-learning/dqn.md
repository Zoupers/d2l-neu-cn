# 深度 Q 网络（Deep Q-Networks）
:label:`sec_dqn`

在 :numref:`sec_qlearning` 里，智能体（agent）一次一个转移（transition）地学一张动作价值（action-value）表，这些转移可以由任何行为产生。在 :numref:`sec_deeprl` 里，我们用一个网络换掉策略（policy）表，并在 CartPole 上训练它。对 Q 学习（Q-learning）做同样的事，看起来只是改一行：让网络输出两个动作价值，更新照旧。对策略梯度（policy gradient）来说，这次替换没有代价，因为它的推导里没有一处用到那张表。对 Q 学习来说，表坐在目标（target）里面，$r + \gamma \max_{a'} Q(s', a')$。一旦表变成网络，每一次更新都让目标跟着预测一起动，一次更新会改变它从未访问过的状态（state）的价值（value），而让表格方法收敛的那个压缩（contraction）论证也不再适用。网络还能保有那张表的许可，从任意转移里学习吗？

2013 年 DeepMind 的一个小组让这次替换成功了：一个网络从屏幕像素学会玩七个 Atari 游戏，训练用的是过去转移的一份存储 :cite:`mnih2013playing`。他们称之为深度 Q 网络（Deep Q-Network, DQN）。到 2015 年，同一个网络和同一组超参数（hyperparameter），现在用网络的一份冻结副本来计算目标，玩了 49 个游戏，其中一半以上大致和一个人类测试员一样好 :cite:`mnih2015human`。保住稳定的两件装置，转移的存储和冻结副本，此后几乎成了每一种异策略（off-policy）深度方法的一部分。它们也给了智能体前面几节给不了的东西：演员–评论家（actor-critic）每个批量（batch）只用一次，近端策略优化（proximal policy optimization, PPO）用几轮（epoch），而 DQN 对它存下的每一个转移训练许多遍。

我们先说明为什么朴素的替换会失败，用一个七状态的例子，其中权重无界地增长，尽管没有抽样噪声。然后我们在 CartPole 上搭建 DQN，去掉冻结副本以看清它防止了什么，最后处理目标里的最大值造成的偏差（bias），以及一个减小它的小改动。:numref:`sec_regularized` 把那个最大值换成了一个软的；这里它保持为硬的。

```{.python .input #dqn-setup}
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

```{.python .input #dqn-deep-q-networks-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #dqn-deep-q-networks-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #dqn-deep-q-networks-4}
%%tab pytorch
import copy
import gymnasium as gym
```

```{.python .input #dqn-deep-q-networks-4}
%%tab jax
import gymnasium as gym
```

```{.python .input #dqn-deep-q-networks-5}
%%tab pytorch
torch.set_num_threads(1)
```

我们再次使用 CartPole，折扣（discount）为 $0.99$，但把训练（training）预算指定为 $50{,}000$ 个环境步，因为回合（episode）长度会随着策略变好而改变。智能体每两个环境步做一次梯度（gradient）步，用的是 128 个已存储转移的小批量（minibatch）。它的 Q 网络把一个状态经两个各 128 个单元的隐藏层（hidden layer），映射到每个动作（action）一个价值，贪心（greedy）动作是 argmax。探索（exploration）是 $\epsilon$-贪心（$\epsilon$-greedy），$\epsilon$ 在前 10,000 步上从 1 线性降到 0.05，即 :numref:`sec_qlearning` 的 `linear_schedule`。`make_env` 构建环境，它的可选参数 `copies` 把每个动作提供若干次（它服务于本节最后一个实验，在那之前为 1）。

```{.python .input #dqn-deep-q-networks-2}
%%tab pytorch, jax
gamma, num_env_steps, num_seeds = 0.99, 50_000, 3
buffer_size, batch_size, lr = 200_000, 128, 1e-3
train_freq, sync_every, warmup, grad_clip = 2, 250, 1_000, 10.0
epsilon = d2l.linear_schedule(1.0, 0.05, 10_000)

def make_env(copies=1):
    """CartPole; with copies > 1 each of its two actions is offered `copies`
    times (action a moves the cart as action a % 2), which leaves Q* as is."""
    env = gym.make('CartPole-v1')
    return env if copies == 1 else gym.wrappers.TransformAction(
        env, lambda a: a % 2, gym.spaces.Discrete(2 * copies))
```

接下来，`make_qnet(seed, copies=1)` 构造一个带随机种子（seed）的、两层隐藏层的多层感知机（multilayer perceptron, MLP），把 4 维的 CartPole 状态映射到 $2 \times \text{copies}$ 个动作价值：

```{.python .input #dqn-deep-q-networks-3}
%%tab pytorch
def make_qnet(seed, copies=1):
    """A seeded Q-network with one output per action."""
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(4, 128), nn.ReLU(),
                         nn.Linear(128, 128), nn.ReLU(),
                         nn.Linear(128, 2 * copies))
```

```{.python .input #dqn-deep-q-networks-3}
%%tab jax
def make_qnet(seed, copies=1):
    """A seeded Q-network with one output per action."""
    rngs = nnx.Rngs(seed)
    return nnx.Sequential(d2l.Linear(4, 128, rngs=rngs), jax.nn.relu,
                          d2l.Linear(128, 128, rngs=rngs), jax.nn.relu,
                          d2l.Linear(128, 2 * copies, rngs=rngs))
```

:begin_tab:`jax`
Q 网络的层是 `d2l.Linear`，其均匀初始化 :numref:`sec_deeprl` 有说明。用 Flax 的默认初始化时，这个 DQN 在我们的运行里于更少的随机种子上解出了 CartPole。
:end_tab:

## 不稳定的来源（Sources of Instability）

### 半梯度更新（The Semi-Gradient Update）

用参数（parameter）为 $w$ 的网络 $Q_w$ 替换 :numref:`sec_qlearning` 的表，更新仍是原来的样子：朝自举（bootstrapping）目标走的一个半梯度（semi-gradient）步。采样一个转移 $(s, a, r, s')$，构成目标

$$y = r + \gamma\, \big(1 - \mathbf{1}(s' \textrm{ terminal})\big) \max_{a'} Q_w(s', a'),$$

把 $y$ 固定住，再做一步优化器（optimizer）步，把 $Q_w(s, a)$ 推向 $y$。指示函数在 $s'$ 结束回合时去掉自举。每一步都是朝一个固定的数做的普通回归（regression）。这一串步却不是在任何一个固定目标上的下降，因为那个数跟着 $w$ 动，:numref:`sec_deeprl` 对每一个自举目标都观察到了这一点。因此损失（loss）下降只说明网络拟合它当前的目标，并不说明目标是对的。

对一张表，期望的更新是价值迭代（value iteration）的一个阻尼步，Bellman 备份（backup）是一个压缩（:numref:`sec_valueiter`）：它把所有状态上的最大误差按因子 $\gamma$ 缩小。网络不能表示每一个备份后的函数，因此每次回归返回它的函数类里最接近目标的那个函数。「最近」用训练数据上的最小二乘（least squares）来度量，其中一个状态上的误差按其被数据访问的频率成比例地计入；对线性特征，这次拟合是一个投影（projection）。备份缩小最大误差，而拟合缩小的是按访问加权的平均误差。两种度量并不一致，一次减小加权误差的拟合可以放大一个很少被访问的状态上的误差，下一次备份再把它带进通向那里的那些状态的目标。当数据来自正在被评估的策略时，两种度量对线性特征一致到足以收敛 :cite:`Tsitsiklis.VanRoy.1997`。数据来自另一个策略时，即便线性特征也可能发散。

### 相关的数据与移动的目标（Correlated Data and Moving Targets）

两种耦合使网络情形在实践中比表格情形更难。第一种在数据里。一个回合里连续的转移几乎相同，因为小车和杆从一步到下一步只移动一点点，因此按到来的流来训练，会在状态空间的一个窄区域上一连更新许多次。表只改变被访问的那一格，所以相关只是让它变慢。网络每一步都改变许多状态上的预测（:numref:`fig_rl_table_vs_network`），因此一串相似的更新可以覆盖它在别处学到的东西。

第二种耦合在目标里。目标 $y$ 含有 $Q_w$，因此每一步优化器步既改变预测，也改变它被回归过去的那个数。:numref:`sec_actorcritic` 的评论家有同样的耦合，但它在每次更新之后都在当前策略的新转移上重新拟合，因此策略所访问的状态上的误差很快就会暴露并被纠正。

### 致命三元组与 Baird 的反例（The Deadly Triad and Baird's Counterexample）
:label:`subsec_dqn-deadly-triad`

三种成分在 Q 学习的网络版本里相遇：*函数逼近（function approximation）*、*自举*，以及*异策略数据*，也就是由另一个策略收集的数据，而不是其价值正在被学习的那个策略。:numref:`fig_rl_deadly_triad` 按它们用到的成分，安放本章和上一章的算法。每一个含两种成分的区域里，都有一个在自己的条件下收敛的方法。表格 Q 学习从异策略数据自举，并在 :numref:`sec_qlearning` 的步长（step size）条件下收敛。线性时序差分（temporal-difference）学习，也就是演员–评论家最简单形式里的评论家，带着函数逼近做自举，当数据来自被评估的策略时对线性特征收敛。行为克隆（behavior cloning）把网络拟合到没有自举的异策略数据上，这是对固定标签（label）的监督回归。这些是充分条件，不是关于成对成分的定理：非线性的时序差分学习即便同策略（on-policy）也可能发散 :cite:`Tsitsiklis.VanRoy.1997`。*致命三元组（deadly triad）*这个名字指的是三种成分同时出现 :cite:`Sutton.Barto.2018,vanHasselt.Doron.Strub.ea.2018`。

Baird 的反例把这个三元组隔离在一个七状态的线性问题里 :cite:`Baird.1995`。每一份奖励（reward）都是零，因此真实的价值函数（value function）是零，并且恰好由 $w = 0$ 表示。计算用的是期望的时序差分更新，所以没有抽样噪声。它对七个状态均匀加权，这是一个异策略分布，同时它评估的策略总是移到状态 7：

```{.python .input #dqn-the-deadly-triad}
%%tab pytorch, jax
w = np.ones(8)                             # eight weights for seven states
w[6] = 10.0                                # the classic starting point
Phi = np.zeros((7, 8))                     # linear values v = Phi w
Phi[:6, :6], Phi[:6, 7] = 2 * np.eye(6), 1.0   # v(i) = 2 w_i + w_8
Phi[6, 6], Phi[6, 7] = 1.0, 2.0                # v(7) = w_7 + 2 w_8
sup = []
for _ in range(1000):
    v = Phi @ w                            # every reward is 0
    delta = gamma * v[6] - v               # the next state is always state 7
    w += 0.01 * (delta[:, None] * Phi).mean(0)   # uniform state weighting
    sup.append(np.abs(w).max())
print(f'sup norm of w after 0, 500, 1000 sweeps: 10, {sup[499]:.0f}, '
      f'{sup[-1]:.0f}')
print(f'the value the weights claim for state 7: {(Phi @ w)[6]:.0f}, '
      f'true value 0')
d2l.plot(np.arange(1, 1001), sup, 'sweeps over all seven states',
         'sup norm of w', yscale='log')
```

经过一段瞬态之后，权重按每一遍（sweep）一个因子增长，这个因子安定到一个常数：一千遍之后，它们的上确界范数（sup norm）从 $10$ 增长到 $335$，权重声称状态 7 的价值是 $677$，尽管它的真实价值是零。这里没有抽样误差，更小的步长会放慢发散，但去不掉它。既然真实的价值函数可以表示，原因也不是逼近误差。在异策略加权下，期望的更新有一个权重沿其增长的方向 :cite:`Sutton.Barto.2018`。改用被评估策略自己的访问来给状态加权，发散就停下来，尽管它到达的价值在这种加权从不访问的状态上是错的（练习 :exref:`ex_dqn-baird-on-policy`）。

回放（replay）和目标网络（target network）并不去掉三元组的一种成分。它们减弱时间上的相关，并放慢目标的变化，这使训练在实践中稳定得多，但并不恢复一般的收敛保证。

![致命三元组。每个圆是一种成分，每个区域都由这两章教过的一个算法占据；中心是三种成分同时出现的地方，DQN 和离线（offline）Q 学习住在这里，Baird 的反例也表明发散是可能的。丢掉任何一种成分，就有一个收敛论证可用，各自带上自己的步长、覆盖（coverage）和表示（representation）条件：三元组是一种警告模式，不是一条当且仅当的定理。](../img/mdl-rl-deadly-triad.svg)
:label:`fig_rl_deadly_triad`

## 回放与目标网络（Replay and Target Networks）

DQN 用两件装置回答这两种耦合，一种对一种。:numref:`fig_rl_dqn_dataflow` 显示它们怎样拼在一起。

![深度 Q 学习作为一条数据流。行为策略（behavior policy）用在线网络（online network）行动；转移进入回放缓冲区（replay buffer），均匀抽样的小批量打乱时间，使数据近乎独立、并且可以复用。回归目标由网络的一份冻结副本计算，每 $C$ 步刷新一次，因此目标在两次同步之间站着不动。梯度恰好沿一条路径流入在线网络；从冻结副本画出的那条边不携带梯度。每个存下的转移带有标志 $\mathrm{term}$，目标里的掩码 $1 - \mathrm{term}$ 只在真正终止（termination）时停掉自举。画出的缓冲区是满的，正在驱逐最旧的条目，这是一次长运行的稳态；本节的运行里，$50{,}000$ 步的预算从来填不满 $200{,}000$ 个槽的环，因此什么都不会被驱逐。](../img/mdl-rl-dqn-dataflow.svg)
:label:`fig_rl_dqn_dataflow`

### 经验回放（Experience Replay）

相关数据的补救是一个*经验回放缓冲区* :cite:`Lin.1992`。每一个转移存在一个大数组里，每个训练小批量从数组里均匀抽出。一个小批量于是组合不同时刻收集的转移，每个转移用在许多次更新里。Q 学习允许这样做，因为 $(s, a, r, s')$ 的目标并不依赖于选择了 $a$ 的那个策略。回放有一个缺点：存下的转移大多是由更旧的策略收集的，因此目标里的一处误差可以在许多次更新里持续，直到当前的行为重新访问它住着的那些状态。

`ReplayBuffer` 把一个转移的五个字段放在预先分配的数组里：状态、动作、奖励、下一状态，以及记录终止的标志 `term`。`add` 把一个转移写到下一个空槽，数组满了就覆盖最旧的一个，`sample` 均匀抽出 `batch_size` 个槽，并把它们作为 :numref:`sec_policygradient` 的 `Batch` 返回：

```{.python .input #dqn-replay-and-the-off-policy-licence}
%%tab pytorch, jax
class ReplayBuffer:  #@save
    """A ring of transitions in preallocated numpy; sample() returns a Batch."""
    def __init__(self, capacity, obs_dim):
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.act = np.zeros(capacity, np.int64)
        self.rew = np.zeros(capacity, np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.term = np.zeros(capacity, np.float32)
        self.capacity, self.size, self.ptr = capacity, 0, 0

    def add(self, obs, act, rew, next_obs, term):
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i] = obs, act, rew
        self.next_obs[i], self.term[i] = next_obs, term
        self.ptr, self.size = (i + 1) % self.capacity, min(self.size + 1,
                                                           self.capacity)

    def __len__(self):
        return self.size

    def sample(self, batch_size, rng):
        """batch_size transitions drawn uniformly, each a one-step
        fragment: ep_ends marks every transition as its own episode."""
        i = rng.integers(self.size, size=batch_size)
        return d2l.Batch(self.obs[i], self.act[i], self.rew[i],
                         self.next_obs[i], self.term[i],
                         np.arange(1, batch_size + 1))
```

本节的容量是 $200{,}000$ 个转移，大于 $50{,}000$ 步的预算，因此没有转移被驱逐；练习 :exref:`ex_dqn-shrink-buffer` 研究一个更小的缓冲区。`sample` 把每个转移声明为长度为 1 的回合片段，因为均匀抽取没有回合顺序。在这样的一个批量上，`reward_to_go` 就是奖励本身，:numref:`sec_deeprl` 的 `truncation_bootstrap` 对给定的价值估计 $\hat V$ 加上 $\gamma (1 - \mathrm{term})\, \hat{V}(s')$，因此它们的和就是 :numref:`sec_actorcritic` 的 `td_target` 所计算的一步目标。回放只留下一步目标，这就是它与一步自举配对的原因。一个 $n$ 步目标需要连续的转移，因此缓冲区必须保持它们的顺序（练习 :exref:`ex_dqn-nstep-replay`）。

### 目标网络（The Target Network）

移动目标的补救是*目标网络* :cite:`mnih2015human`。在线网络的一份冻结副本 $Q_{w^-}$ 计算每一次自举，

$$y = r + \gamma\, \big(1 - \mathbf{1}(s' \textrm{ terminal})\big) \max_{a'} Q_{w^-}(s', a'),$$
:eqlabel:`eq_dqn_target`

副本每 $C$ 个环境步与在线权重同步（synchronization），$w^- \leftarrow w$，这里是 250。两次同步之间目标站着不动，在线网络解一个普通的回归问题。预测反馈进目标的频率是每次同步一次，而不是每个梯度步一次。:numref:`sec_actorcritic` 的评论家从它最新的权重自举，因为每个批量都是新的；回放去掉了那份新鲜，DQN 接受几百步之旧的目标，换一个变化缓慢的回归问题。

还有两道控制给一步的大小加上界。Huber 损失（Huber loss）在残差低于 1 时是二次的，高于 1 时是线性的，因此它对预测的导数从不超过 1。完整的梯度还含有 $\nabla_w Q_w(s, a)$，Huber 损失并不给它加界，因此更新把参数梯度的范数裁剪（clipping）在 10，这是 Stable-Baselines3 的默认，而不是原论文的 :cite:`Raffin.Hill.Gleave.ea.2021`。在代码里，`q_values` 在一个 NumPy 状态上跑网络，不记录梯度，`fit_q` 把 $Q_w(s, a)$ 朝固定目标 $y$ 做一步带裁剪的 Huber 步，`q_step` 是 DQN 更新：目标是 `batch.td_target`，自举用冻结副本的 $\max_{a'} Q_{w^-}(s', a')$。

```{.python .input #dqn-the-target-network-1}
%%tab pytorch
def q_values(qnet, obs):
    """The acting forward: numpy in, numpy out, no gradient recorded."""
    with torch.inference_mode():
        return qnet(torch.as_tensor(obs)).numpy()

def fit_q(qnet, opt, batch, y):
    """One clipped Huber regression step of Q_w(s, a) toward the fixed y."""
    pred = qnet(torch.as_tensor(batch.obs)).gather(
        -1, torch.as_tensor(batch.act)[:, None]).squeeze(-1)
    loss = nn.functional.huber_loss(pred, torch.as_tensor(y))
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(qnet.parameters(), grad_clip)
    opt.step()

def q_step(qnet, target, opt, batch):
    """The DQN update: the critic's own td_target, bootstrapped by the copy."""
    fit_q(qnet, opt, batch, batch.td_target(
        lambda s: q_values(target, s).max(-1), gamma))
```

```{.python .input #dqn-the-target-network-1}
%%tab jax
def fit_q(qnet, opt, obs, act, y):
    """One Huber regression step of Q_w(s, a) toward the fixed y; traced
    inside the jitted steps, with the norm clip in the optimizer chain."""
    _, grads = nnx.value_and_grad(lambda q: optax.huber_loss(
        jnp.take_along_axis(q(obs), act[:, None], -1).squeeze(-1),
        y).mean())(qnet)
    opt.update(qnet, grads)

@nnx.jit
def q_step(qnet, target, opt, obs, act, rew, next_obs, term):
    """The DQN update: the critic's own td_target, bootstrapped by the copy."""
    batch = d2l.Batch(obs, act, rew, next_obs, term, None)
    fit_q(qnet, opt, obs, act,
          batch.td_target(lambda s: target(s).max(-1), gamma))

q_values = d2l.forward_np   # the acting forward: numpy in, numpy out
```

:begin_tab:`jax`
`q_values` 是 `d2l.forward_np`，它对每种网络结构编译一次前向传播（forward pass）（:numref:`sec_utils`）。范数裁剪是优化器链的一部分，`q_step` 连同内部的 `td_target` 计算一起被编译。编译后的函数接受数组，不接受 `d2l.Batch`，因此 `q_step` 接收批量的各列，只在内部重建一个 `Batch`，以便调用 `td_target`。
:end_tab:

### 训练循环（The Training Loop）

学习器里随框架而不同的部分来自 `make_learner`：冻结副本、优化器、`update`（它在一个抽样批量上把更新规则 `step` 走一步），以及 `sync`（它把在线权重复制进冻结副本）。

```{.python .input #dqn-the-target-network-3}
%%tab pytorch
def make_learner(qnet, step):
    """DQN's moving parts: the frozen copy, Adam, the update and the sync."""
    target = copy.deepcopy(qnet)
    opt = torch.optim.Adam(qnet.parameters(), lr=lr)
    update = lambda b: step(qnet, target, opt, b)
    sync = lambda: target.load_state_dict(qnet.state_dict())
    return update, sync
```

```{.python .input #dqn-the-target-network-3}
%%tab jax
def make_learner(qnet, step):
    """DQN's moving parts: the frozen copy, Adam with the norm clip, the
    update and the sync; the jitted step is bound to them once per run."""
    target = nnx.clone(qnet)
    opt = nnx.Optimizer(qnet, optax.chain(
        optax.clip_by_global_norm(grad_clip), optax.adam(lr)), wrt=nnx.Param)
    step_fn = nnx.cached_partial(step, qnet, target, opt)
    update = lambda b: step_fn(*map(jnp.asarray, (b.obs, b.act, b.rew,
                                                  b.next_obs, b.term)))
    sync = lambda: nnx.update(target, nnx.state(qnet, nnx.Param))
    return update, sync
```

:begin_tab:`jax`
`nnx.cached_partial` 把网络、它的副本和优化器一次性绑到编译后的步上，于是循环不必在每次调用时遍历模块。
:end_tab:

循环用 :numref:`sec_qlearning` 的 `epsilon_greedy` 做 $\epsilon$-贪心，它以概率 $\epsilon$ 取一个随机动作，否则取 argmax，存下每一个转移，并在 1,000 步的预热（warm-up）之后，每两步在一个抽样小批量上调用 `update`。一个开关设定本节的实验。`use_target=True` 时，副本每 `sync_every` 步刷新一次。`use_target=False` 时，它每一步之后刷新，因此目标由在线网络自己计算，这是没有目标网络的朴素配方。参数 `step` 选择更新规则，`copies` 是每个动作的副本数。每个回合结束时，生成器交出步数、该回合的回报（return），以及网络在居中的起始状态 $s_0 = \mathbf{0}$ 上的估计 $\max_a Q_w(s_0, a)$。

```{.python .input #dqn-the-training-loop-1}
%%tab pytorch, jax
def train_dqn(seed, qnet, use_target=True, step=q_step, copies=1):
    """DQN on CartPole; yields (env step, episode return, max_a Q(s0, a))."""
    rng, env = np.random.default_rng(seed), make_env(copies)
    update, sync = make_learner(qnet, step)
    buffer, s0 = ReplayBuffer(buffer_size, 4), np.zeros(4, np.float32)
    obs, ep_return = env.reset(seed=seed)[0], 0.0
    for t in range(1, num_env_steps + 1):
        a = d2l.epsilon_greedy(q_values(qnet, obs), epsilon(t), rng)
        next_obs, rew, terminated, truncated, _ = env.step(a)
        buffer.add(obs, a, rew, next_obs, float(terminated))
        obs, ep_return = next_obs, ep_return + rew
        if terminated or truncated:
            yield t, ep_return, q_values(qnet, s0).max()
            obs, ep_return = env.reset()[0], 0.0
        if len(buffer) >= warmup and t % train_freq == 0:
            update(buffer.sample(batch_size, rng))
        if t % (sync_every if use_target else 1) == 0:
            sync()
```

缓冲区存的是 `terminated`，从来不是 `truncated`。一个在 500 步被截断的 CartPole 回合，结束在一个仍有未来的状态上，:numref:`sec_qlearning` 表明在那里掩掉自举，会教网络活下去毫无价值；练习 :exref:`ex_dqn-terminated-not-done` 追这会错在哪里。

### 目标网络的消融（The Target-Network Ablation）
:label:`subsec_dqn-ablation`

冻结副本是必需的吗？每个实验臂（arm）我们训练三个随机种子，除了那个开关之外完全相同。下面关于某件事跨种子发生得多频繁的陈述，是在每个实验臂二十个种子上核对过的。网络建在训练循环之外，以便后面的单元格评估训练好的智能体。`train_checked` 包住 `train_dqn`。它收集逐回合的记录，并在每过 5,000 个环境步的第一个回合结束时，在环境的一份单独副本上把*贪心策略*跑十个回合，预算结束时再跑一次；贪心策略总是取 $\mathrm{argmax}_a Q_w(s, a)$。`d2l.evaluate` 是 :numref:`sec_valueiter` 的蒙特卡洛（Monte Carlo）评估，它对一个策略在若干回合上的回报取平均，`greedy` 把一个 Q 网络变成这样一个策略。这些核对不改变训练；我们等价值估计被理解之后再读它们。

```{.python .input #dqn-the-ablation-1}
%%tab pytorch, jax
def greedy(qnet):
    """The greedy policy of a Q-network, (obs, rng) -> argmax_a Q(obs, a)."""
    return lambda s, rng: int(q_values(qnet, s).argmax())

def train_checked(seed, qnet, every=5_000, episodes=10, **kwargs):
    """train_dqn, plus a greedy evaluation over a few episodes at the first
    episode end past every multiple of `every` steps, and one at the end."""
    env, run, checks = make_env(kwargs.get('copies', 1)), [], []
    env.reset(seed=10_000 + seed)
    for t, ret, v0 in train_dqn(seed, qnet, **kwargs):
        run.append((t, ret, v0))
        if t >= every * (len(checks) + 1):
            checks.append(d2l.evaluate(env, greedy(qnet), episodes))
    checks.append(d2l.evaluate(env, greedy(qnet), episodes))
    return run, checks
```

用 `train_checked`，我们现在对 `arms = ('DQN', 'no target network')` 里的每个实验臂训练三个随机种子，把逐回合的训练记录存进 `runs`，把周期性的贪心评估分数存进 `checks`：

```{.python .input #dqn-the-target-network-ablation-1}
%%tab pytorch, jax
arms = ('DQN', 'no target network')
qnets = {arm: [make_qnet(seed) for seed in range(num_seeds)] for arm in arms}
runs, checks = {}, {}
for arm in arms:
    out = [train_checked(seed, qnets[arm][seed], use_target=arm == 'DQN')
           for seed in range(num_seeds)]
    runs[arm], checks[arm] = [r for r, _ in out], [c for _, c in out]
```

种子结束的回合数不同，因此我们对着环境步来画，这是预算书写用的单位。`d2l.on_grid` 把每次运行的逐回合记录重采样到一条共用的环境步网格上，`d2l.plot_curves` 画出种子上的中位数，并带一条从最低种子到最高种子的带：

```{.python .input #dqn-the-ablation-2}
%%tab pytorch, jax
grid = np.arange(1, num_env_steps // 1000 + 1) * 1000
d2l.plot_curves({arm: d2l.on_grid(runs[arm], grid, 1) for arm in runs},
                x=grid / 1000, xlabel='thousand environment steps',
                ylabel='return of the behavior policy', smooth=5,
                reference=500)
```

有目标网络时，每个种子都从随机策略大约 20 的回报改善到几百，尽管曲线一直是锯齿状的。行为回报低估了策略，因为最终的探索率 $\epsilon = 0.05$ 仍然在二十步里强迫一步随机动作。没有目标网络时，回报从不升到随机策略之上，并很快落到大约 9，也就是每一步都把小车往同一边推的那个回合的长度。

价值估计显示出错在哪里。训练循环在居中的起始状态记录 $\max_a Q_w(s_0, a)$，我们可以事先说出它应当停在哪里。缓冲区只在 `terminated` 上掩掉自举，因此更新跨过 500 步的限制继续自举，而状态里没有时钟。网络于是学到一个持续任务（continuing task）的价值，时限（time limit）停掉的是数据收集，不是过程。一个永远平衡杆的策略从起点挣得 $\sum_t \gamma^t = 1/(1-\gamma) = 100$，没有策略挣得更多，因为每一步付 1。虚线标出这个上限：

```{.python .input #dqn-the-ablation-5}
%%tab pytorch, jax
ceiling = 1 / (1 - gamma)
d2l.plot_curves({'DQN': d2l.on_grid(runs['DQN'], grid, 2)},
                x=grid / 1000, xlabel='thousand environment steps',
                ylabel='value estimate at the start state',
                reference=ceiling)
print(f'continuing-task ceiling: {ceiling:.0f}; the no-target arm ends at ' +
      ', '.join(f'{np.asarray(r)[-1, 2]:.0e}' for r in
                runs['no target network']))
```

DQN 的估计朝上限爬，而没有目标网络的估计越过 $10^8$。失控往上走，而不是往任意方向，因为 CartPole 每一步付 1。一个不结束回合的转移的每个目标都是 $1 + \gamma \max_{a'} Q_w(s', a')$，比网络自己的一个折扣输出多 1，而把 $Q_w(s, a)$ 抬向它的那些共享参数也抬起 $Q_w(s', \cdot)$，因为 $s'$ 靠近 $s$。目标在每一步都领先于预测，没有东西阻止这次攀升。:numref:`fig_rl_target_feedback` 画出这个循环，以及冻结副本切断的那一条边。

![没有目标网络的 Q 学习，在 CartPole 上。一步梯度把 $Q_w(s, a)$ 抬向它的目标 $y$；共享权重也抬起 $Q_w(s', \cdot)$；下一个目标由 $Q_w(s', \cdot)$ 算出，并跟着它上升，下一步就跟着更高的目标走。一份冻结副本 $Q_{w^-}$ 改为计算目标，于是切断画出的那条边，直到下一次同步。](../img/mdl-rl-target-feedback.svg)
:label:`fig_rl_target_feedback`

一份冻结副本把目标按住 125 个梯度步，因此价值每次同步只能爬一截。设每个价值从零开始，并且在线网络在两次同步之间精确拟合它的目标。那么 $n$ 次同步之后，没有价值超过

$$\sum_{k=0}^{n-1} \gamma^k = \frac{1 - \gamma^n}{1 - \gamma},$$

也就是 $n$ 步奖励为 1 的折扣回报。预算在第一个梯度步之后大约有 196 次同步，这把起始状态的价值界在大约 86。画出的估计紧跟着这个界，从大约 10,000 步起高出几点，并且在每个种子上都结束在 86 之上，因为网络会泛化（generalization）：抬起一个状态的价值的一步也抬起它的邻居，因此价值比每次同步一次备份传播得更快（练习 :exref:`ex_dqn-sync-period`）。

目标网络是对这种反馈的一种修补，不是唯一的一种。PQN :cite:`Gallici.Fellows.Ellis.ea.2025` 丢掉冻结副本和回放缓冲区，归一化每一个隐藏层的激活（activation），并从许多环境并行地收集数据；练习 :exref:`ex_dqn-layernorm` 在 CartPole 上试这个归一化。

### 贪心策略的评估（Evaluation of the Greedy Policy）

回报曲线是一次运行的糟糕摘要。它包含探索性的动作，它的终值取决于运行碰巧何时停下，而它的最佳值是在看完整条曲线之后挑出来的，这让每一种方法都显得好看。因此我们在事先固定的预算上评估贪心策略。这些就是 `train_checked` 记录的核对：每 5,000 个环境步之后的一个十回合贪心回报，以及预算结束时的一次：

```{.python .input #dqn-the-ablation-3}
%%tab pytorch, jax
print('greedy return (10 episodes) every 5,000 environment steps')
for arm in arms:
    for seed, c in enumerate(checks[arm]):
        print(f'{arm:>17}, seed {seed}: ' + ' '.join(f'{x:3.0f}' for x in c))
```

这样核对时，DQN 的贪心策略在前 30,000 步大多停在大约 50 到 250 的回报上，偶尔有一次早期核对达到 500，然后在 35,000 到 45,000 步之间在大多数种子上达到 500。一次好的核对不是终局：有些种子后来回落几百点，打印输出里的一个种子就是这样，二十个里大约一半如此。没有目标网络时，贪心策略在任何一次核对上都持续不了大约 10 步，因此把训练拉长也救不了它。尽管 DQN 对每个存下的转移训练许多遍，它要平衡杆走完整个回合，需要的环境步仍多于 :numref:`sec_ppo` 里每个批量四轮的 PPO。

一份贪心回报说出策略有多好，并不说出网络是否知道它有多好。:citet:`Hasselt.Guez.Silver.2016` 把价值估计拿去对贪心策略实际挣得的折扣回报做检验，那正是估计声称要预测的量。`audit` 为一个训练好的网络计算三个数：100 个回合上的贪心回报、贪心策略在 20 个回合上的折扣回报（带 `gamma` 的 `d2l.evaluate`），以及估计 $\max_a Q_w(s_0, a)$。回合从靠近居中状态的地方开始，因此折扣回报度量的是 $s_0$ 的价值。在 500 步的限制下，即便完美的策略也只挣得 $(1 - \gamma^{500})/(1 - \gamma) \approx 99.3$，略低于持续任务的上限。

```{.python .input #dqn-the-ablation-4}
%%tab pytorch, jax
def audit(qnet, seed, copies=1):
    """Greedy return over 100 episodes, its discounted return over 20, and
    the network's own estimate max_a Q(s0, a) of the latter."""
    env = make_env(copies)
    env.reset(seed=100 + seed)
    score = d2l.evaluate(env, greedy(qnet), 100)
    env.reset(seed=100 + seed)
    disc = d2l.evaluate(env, greedy(qnet), 20, gamma=gamma)
    return score, disc, q_values(qnet, np.zeros(4, np.float32)).max()

audits = {arm: [audit(qnets[arm][seed], seed) for seed in range(num_seeds)]
          for arm in arms}
for arm in arms:
    for seed, (score, disc, v0) in enumerate(audits[arm]):
        print(f'{arm:>17}, seed {seed}: return {score:3.0f}, discounted '
              f'{disc:5.1f}, max_a Q(s0) {v0:8.3g}')
```

在贪心策略平衡住杆的地方，估计落在策略挣得的折扣回报大约八点之内，通常低于它，因为价值在预算结束时仍在爬：上面起始状态价值的图还没有走平。在贪心策略失败的地方，大约五分之二的种子如此，估计高于策略挣得的，在大约一半这样的运行上高出 20 点以上。只有两个动作时，这些失败的运行是网络许诺多于其策略所交付的唯一迹象，太少，又和其他误差混在一起，测不出这个效应。更干净的检验需要对更多动作取最大值。

## 过高估计（Overestimation）

### 用数字看最大化偏差（The Maximization Bias in Numbers）
:label:`subsec_dqn-max-bias`

目标 :eqref:`eq_dqn_target` 对估计的动作价值取最大。对有噪声的估计，$\mathbb{E}[\max_{a'}\hat{Q}(s',a')]\geq\max_{a'}\mathbb{E}[\hat{Q}(s',a')]$，当噪声能够改变哪个动作最大时，不等式是严格的。:numref:`sec_qlearning` 在一张表里演示了这个偏差，:numref:`sec_regularized` 表明硬最大值是均匀参考下软备份（soft backup）的 $\beta\to0$ 极限。有了函数逼近，一个状态上的偏差会喂进通向它的那些状态的目标 :cite:`Thrun.Schwartz.1993`。

下面的模拟给四个动作同一个真实价值零，并给每个估计加上独立的单位噪声。单估计器（single estimator）用同一组有噪声的值既选择又评估一个动作。双估计器（double estimator）用一组有噪声的值来选择，用独立的第二组来评估 :cite:`vanHasselt.2010`：

```{.python .input #dqn-the-max-bias-measured}
%%tab pytorch, jax
rng = np.random.default_rng(0)
est = rng.standard_normal((100_000, 4))     # four values, all truly zero
second = rng.standard_normal((100_000, 4))  # an independent second estimate
sel = est.argmax(1)
print(f'single estimator, E[max of the estimates]: {est.max(1).mean():.3f}')
print(f'select with one, evaluate with the other: '
      f'{second[np.arange(100_000), sel].mean():+.3f}')
```

四个单位噪声估计的最大值有大约一个单位的向上偏差。选择和评估用独立的估计时，无论选中哪个动作，评估者的噪声均值都是零，测得的偏差接近零。:numref:`fig_rl_max_bias` 显示单估计器的偏差随动作数增长，而独立的双估计器停在零。一个语言模型（language model）在 $10^5$ 个动作里选下一个词元（token），会面对有噪声估计的最大值带来的大得多的偏差，这也是语言模型后训练（post-training）用策略梯度而不是 Q 网络的若干原因之一。一份固定的数据集（dataset）把偏差弄得更糟，因为没有新的交互来纠正一个被高估的动作（:numref:`sec_offline`）。

![对有噪声估计取最大值是向上有偏的。左：同一个真实价值为零的四个独立估计里最大的那个的分布，对照单个估计的分布；最大值带有测得的偏差 $1.03$。右：单估计器的偏差随动作数增长，而独立双估计器的偏差——一组估计选择动作，一组独立的估计给它打分——从头到尾都与零无法区分。](../img/mdl-rl-max-bias.svg)
:label:`fig_rl_max_bias`

### 双深度 Q 网络（Double DQN）
:label:`subsec_dqn-double-dqn`

双估计器需要两份价值估计，而 DQN 已经有两个网络。双深度 Q 网络 :cite:`Hasselt.Guez.Silver.2016` 用在线网络选择动作，用目标网络评估它：

$$y = r + \gamma\, \big(1 - \mathbf{1}(s' \textrm{ terminal})\big)\ Q_{w^-}\big(s',\ \underset{a'}{\mathrm{argmax}}\ Q_w(s', a')\big).$$
:eqlabel:`eq_double_dqn`

一个被在线网络偶然高估的动作，随后由另一个网络打分。这个改动不需要新的网络，只需要在线网络在 $s'$ 上再做一次前向传播。两个网络并不独立，因为副本至多是 125 个梯度步之前的在线网络，因此双深度 Q 网络只去掉一部分偏差。若评估用的估计与选择用的估计以系数 $\rho$ 相关，留下的偏差是单估计器的 $\rho$ 倍（练习 :exref:`ex_dqn-max-bias-closed-form`）。对 `q_step` 的改动是三行：

```{.python .input #dqn-double-dqn-in-three-lines-1}
%%tab pytorch
def q_step_double(qnet, target, opt, batch):
    """q_step with selection split from evaluation, eq_double_dqn."""
    sel = q_values(qnet, batch.next_obs).argmax(-1)
    fit_q(qnet, opt, batch, batch.td_target(
        lambda s: q_values(target, s)[np.arange(len(s)), sel], gamma))
```

```{.python .input #dqn-double-dqn-in-three-lines-1}
%%tab jax
@nnx.jit
def q_step_double(qnet, target, opt, obs, act, rew, next_obs, term):
    """q_step with selection split from evaluation, eq_double_dqn."""
    sel = qnet(next_obs).argmax(-1)
    batch = d2l.Batch(obs, act, rew, next_obs, term, None)
    fit_q(qnet, opt, obs, act, batch.td_target(lambda s: jnp.take_along_axis(
        target(s), sel[:, None], -1).squeeze(-1), gamma))
```

### 重复的动作（Duplicated Actions）

CartPole 给最大值的选择很少。两个独立单位噪声估计里较大者的偏差是 $1/\sqrt{\pi} \approx 0.56$，大约是四动作时的一半，而消融里两个动作的估计被同步的滞后拉向另一边。要在一个训练好的网络上看见偏差、又不改变任务，我们把 CartPole 的每个动作提供九次。`make_env(copies=9)` 露出 18 个动作，这是完整 Atari 动作集的大小，动作 $a$ 按动作 $a \bmod 2$ 的方式推小车；`make_qnet(seed, copies=9)` 有 18 个输出。这些重复既不改变最优价值，也不改变 100 的上限。18 个输出是两个价值各自的九个有噪声估计，目标里的最大值挑出九个里最走运的那个，也就是 :numref:`fig_rl_max_bias` 的右图落在一个真实网络上。下一个单元格用 18 个动作训练 DQN 和双深度 Q 网络，并用两个动作训练双深度 Q 网络，然后审计每一个训练好的网络；两个动作的 DQN 就是消融的那个实验臂：

```{.python .input #dqn-double-dqn-in-three-lines-2}
%%tab pytorch, jax
arms2 = {'Double DQN, 2 actions': (q_step_double, 1),   # (update, copies)
         'DQN, 18 actions': (q_step, 9),
         'Double DQN, 18 actions': (q_step_double, 9)}
names = ('DQN, 2 actions', *arms2)
qnets[names[0]], runs[names[0]] = qnets['DQN'], runs['DQN']
audits[names[0]] = audits['DQN']
for name, (step, copies) in arms2.items():
    qnets[name] = [make_qnet(seed, copies) for seed in range(num_seeds)]
    runs[name] = [list(train_dqn(seed, qnets[name][seed], step=step,
                                 copies=copies)) for seed in range(num_seeds)]
    audits[name] = [audit(qnets[name][seed], seed, copies)
                    for seed in range(num_seeds)]
```

对每个实验臂，我们按种子打印贪心回报、贪心策略的折扣回报和起始状态的估计：

```{.python .input #dqn-double-dqn-in-three-lines-3}
%%tab pytorch, jax
print(f'{"per seed:":>22} {"greedy return":>17}   {"discounted":>17}'
      f'   {"max_a Q(s0)":>17}')
for name in names:
    res = np.array(audits[name]).T
    print(f'{name:>22} ' + '   '.join(' '.join(f'{x:5.1f}' for x in row)
                                     for row in res))
```

18 个动作那一对的起始状态估计，对照上限，在训练过程中：

```{.python .input #dqn-duplicated-actions-1}
%%tab pytorch, jax
d2l.plot_curves({name: d2l.on_grid(runs[name], grid, 2) for name in names[2:]},
                x=grid / 1000, xlabel='thousand environment steps',
                ylabel='value estimate at the start state',
                reference=ceiling)
```

每个动作被提供九次时，DQN 的起始状态估计在每个种子上都结束在上限之上，通常高出 10 到 30 点。在它的贪心策略平衡住杆、挣得大约 99 的地方，估计超出那份回报大约同样多。任务允许的任何价值都不在上限之上，因此过高估计是确定的，不需要进一步评估。在图里，DQN 的估计在 40,000 步之前越过上限并继续上升，而双深度 Q 网络的估计停在它附近或之下。双深度 Q 网络的估计在几乎每个种子上都低 10 到 25 点，靠近上限，尽管一个策略失败的种子仍可能冲过去。二十次 18 动作的 DQN 运行里有几次在 50,000 步时仍在爬，偏差经由自举反馈回来。两个动作时，两个目标在几点之内一致，在这个预算上，哪个实验臂的贪心回报都不超出种子之间的变异。在 CartPole 上，双估计器让价值更准确，而不改变贪心策略把杆平衡得多好。

我们现在可以在来自任何策略的转移上训练一个价值网络，回放许多遍，用一份冻结副本让目标站着不动，再用第二份估计不让最大值把它们抬高。两种修补都假定对动作的最大值可以算出来：CartPole 的两下推动和 Atari 的 18 个手柄动作构成一张列表。电机的力矩是一个区间里的数，对它取 argmax 在每一步都是一个单独的优化问题。下一节保留回放和冻结副本，并用第二个受训来提出最佳动作的网络替换最大值，从而补全 :numref:`fig_rl_roadmap` 的异策略一列。

## 小结

用网络替换 Q 表，就把函数逼近、自举和异策略数据合在一起，Baird 的七个状态表明，即便真实价值可以表示、也没有抽样噪声，这个组合仍可能发散。DQN 保留全部三种成分，并修补两种耦合：回放缓冲区打断连续转移的相关，并把每一个复用许多次；冻结的目标网络让回归目标在两次同步之间站着不动。在 CartPole 上，去掉冻结副本会把起始状态的价值送过 $10^8$；有了它，价值每次同步爬一截，朝向 100 的上限，贪心策略在大多数种子上于 35,000 到 45,000 个环境步之后把杆平衡满 500 步。目标里的最大值把价值向上偏，它在其中选择的动作越多，偏得越多；每个动作提供九次时，DQN 的估计在每个种子上都结束在上限之上。双深度 Q 网络用在线网络选择动作、用冻结副本评估它，以多一次前向传播的代价去掉这个偏差的大部分。

## 练习

1. [code] **同策略加权下的 Baird。** :numref:`subsec_dqn-deadly-triad` 里 Baird 反例的计算通过 `.mean(0)` 对七个状态等权。写成矩阵，一遍是 $\mathbf{w} \leftarrow \mathbf{w} + \alpha A \mathbf{w}$，$\alpha = 0.01$，并且

   $$A = \Phi^\top D (\gamma P - I) \Phi,$$

   其中 $D$ 是状态权重的对角矩阵，$P$ 是被评估策略的转移矩阵，它的每一行都把全部概率放在状态 7 上。
    1. 对 $D = I/7$ 计算 $A$ 的特征值（eigenvalue）。把实部最大的特征值 $\lambda$ 的 $1 + \alpha\lambda$，与一次 $20{,}000$ 遍运行后期 $\mathbf{w}$ 的上确界范数的每遍增长因子比较。
    1. 被评估的策略移到状态 7 并留在那里，因此它的访问分布把全部权重放在状态 7 上。用这种加权重跑迭代。它收敛到哪些权重、哪些状态价值，这些价值与真实价值相比如何？
    1. 混合两种加权，$\mathbf{d} = (1 - p)\,\mathbf{1}/7 + p\,\mathbf{e}_7$，用二分法（bisection）对 $\gamma \in \{0.9, 0.95, 0.99\}$ 找出使 $A$ 没有正实部特征值的最小 $p$。迭代能够容忍的异策略权重的量怎样依赖于折扣？
   :exlabel:`ex_dqn-baird-on-policy`

1. **终止，而不是结束。** `train_dqn` 存的是 `float(terminated)`，因此进入 CartPole 500 步时限的转移仍然自举。考虑一个改为存 `float(terminated or truncated)` 的实现。
    1. 当贪心策略仍在几百步内失败时，这个改动影响哪些存下的转移？一旦每个回合都到达限制，又影响哪些？
    1. 观测（observation）里没有时钟，因此网络分不出第 499 步的一个状态和与它相似的、第 50 步的平衡状态。用单个数 $q$ 为它在平衡状态上的估计建模，这是一个单状态任务的价值：每一步付奖励 1，并在 $H$ 步后被切断。用错误的掩码，一个回合的 $H$ 个转移里有 $H - 1$ 个的目标是 $1 + \gamma q$，最后一个的目标是 $1$。证明平均更新的不动点（fixed point）是 $q = H / \big(H - \gamma (H - 1)\big)$，并在 $H = 500$、$\gamma = 0.99$ 处求值。:numref:`subsec_dqn-ablation` 的起始状态价值图把 $1/(1 - \gamma)$ 标为上限。把 $q$ 与剩余时间已知时一个 500 步回合的起始状态价值 $(1 - \gamma^{H})/(1 - \gamma)$ 比较。对一个没有时钟的网络，二者哪一个是错误实现的上限？一个最终估计 $94$ 会表明什么？
   :exlabel:`ex_dqn-terminated-not-done`

1. [code] **最大化偏差的闭式。** 设 $m$ 个真实价值同为 $0$ 的动作的估计 $X_1, \ldots, X_m$ 联合正态，各自方差为 $\sigma^2$。
    1. 对 $m = 2$ 且估计独立，用 $\max(x, y) = (x + y)/2 + |x - y|/2$ 证明 $\mathbb{E}[\max(X_1, X_2)] = \sigma/\sqrt{\pi}$。
    1. 一个网络的输出共享它的隐藏层，因此它们的误差相关。对 $m = 2$、$X_1$ 与 $X_2$ 的相关为 $c$，证明偏差变成 $\sigma \sqrt{(1 - c)/\pi}$。
    1. 在双深度 Q 网络里，目标网络评估在线网络选中的动作，两个网络的误差相关。把动作 $a$ 的评估估计建模为 $Y_a = \rho X_a + \sqrt{1 - \rho^2}\, Z_a$，其中 $Z_1, \ldots, Z_m$ 各自均值为零、方差为 $\sigma^2$，并且独立于 $X_1, \ldots, X_m$，于是 $Y_a$ 的方差为 $\sigma^2$，与 $X_a$ 的相关为 $\rho$。证明 $Y_{\mathrm{argmax}_a X_a}$ 的偏差是 $\rho\, \mathbb{E}[\max_a X_a]$。
    1. 修改 :numref:`subsec_dqn-max-bias` 的模拟来核对 (a) 和 (c)：用两个动作，把第二份估计画成 `rho * est + np.sqrt(1 - rho**2) * noise`，`noise` 是新的标准正态，取 $\rho \in \{0, 0.5, 0.9\}$。
   :exlabel:`ex_dqn-max-bias-closed-form`

1. [code] **回放的复用与缓冲区容量。** ● 一旦缓冲区持有 `warmup` 个转移，`train_dqn` 每 `train_freq` $= 2$ 个环境步，就在 `batch_size` $= 128$ 个均匀抽样的转移上做一次梯度步。默认容量下，没有转移被驱逐。
    1. 证明一个在步 $t_0 \geq 1000$ 存下的转移，在整次运行的期望上大约被抽到 $64 \ln(50{,}000/t_0)$ 次，并对 $t_0 \in \{1000, 25{,}000, 49{,}000\}$ 求值。训练的哪个阶段的数据主导更新？
    1. 容量为 500 个转移时，一个转移在它留在已满的缓冲区里的期间，期望上被抽到多少次？与 (a) 比较。
    1. 把 `buffer_size` 设为 $500$ 和 $5000$，并对较小的容量把 `warmup` 降到 500，因为 `train_dqn` 要等到缓冲区持有 `warmup` 个转移。每种容量训练一个种子，把回报曲线和起始状态价值的轨迹与默认运行比较。损害出现在训练的哪个阶段？
    1. 小缓冲区既让一个小批量的转移相关，又丢掉旧状态。为了分开这两种效应，保持默认容量，并改 `ReplayBuffer.sample`，使它从一个均匀抽出的起始下标返回 `batch_size` 个连续转移。把这次运行与容量 500 的运行比较。(c) 的损害由两种效应里的哪一种解释？
   :exlabel:`ex_dqn-shrink-buffer`

1. [code] **同步周期。** ● `train_dqn` 每 `sync_every` $= 250$ 个环境步把在线权重复制进目标网络，也就是每 125 个梯度步。
    1. :numref:`subsec_dqn-ablation` 用 $(1 - \gamma^n)/(1 - \gamma)$ 给 $n$ 次同步之后的每个价值加界。对 `sync_every` $\in \{10, 50, 250, 1000, 5000\}$，在预算结束时求这个界，计入第一个梯度步之后的那些同步。
    1. 用这五个值重跑 DQN 实验臂，每个两个种子，记录预算之后的贪心评估和起始状态价值的轨迹。遍历的哪一端表现得像没有目标网络的运行？(a) 的界在哪一端限制运行能够到达的地方？
    1. 这个界假定每个价值从零开始，并且在线网络在两次同步之间精确拟合它的目标。取 `sync_every` $= 250$，记录一个种子在前 40 次同步的每一次之前的 $\max_a Q_w(s_0, a)$，并对照这个界作图。运行第一次在哪里越过这个界，越过违反了两个假定里的哪一个？
   :exlabel:`ex_dqn-sync-period`

1. **来自回放的 $n$ 步目标。** ● DQN 的若干后继者把一步目标 :eqref:`eq_dqn_target` 换成一个 $n$ 步目标，即 :numref:`sec_actorcritic` 的 $n$ 步回报，末尾带一个最大值，

   $$y^{(n)}_t = \sum_{i=0}^{n-1} \gamma^i r_{t+i} + \gamma^n \max_{a'} Q_{w^-}(s_{t+n}, a'),$$

   这里写的是一个在步 $t + n$ 之后仍继续的回合。
    1. `ReplayBuffer.sample` 返回孤立的转移。缓冲区必须存什么，`sample` 必须怎样选择它的下标，才能构成 $y^{(n)}_t$？
    1. 为一个在步 $t + j$、$j < n$ 处终止的回合写出 $y^{(n)}_t$。若回合改为在步 $t + j$ 被截断，它怎样改变？
    1. 动作 $a_{t+1}, \ldots, a_{t+n-1}$ 是由一个更旧网络的 $\epsilon$-贪心行为策略选择的。对 $n = 2$ 且 $Q_{w^-} = Q^*$，写出 $\mathbb{E}[y^{(2)}_t \mid s_t, a_t]$，并证明它等于 $Q^*$ 的一步目标，仅当 $a_{t+1}$ 以概率一是 $Q^*$ 的贪心动作。$n$ 步目标估计的是哪个策略的价值？
    1. :numref:`sec_actorcritic` 的 $n$ 步回报没有提出 (c) 的问题。为什么？
   :exlabel:`ex_dqn-nstep-replay`

1. [code] **带目标网络的 Baird。** ●● DQN 从权重的一份冻结副本计算它的自举。在 :numref:`subsec_dqn-deadly-triad` 的 Baird 反例计算里，从一份副本 `w_target` 计算 `delta`，即 `gamma * (Phi @ w_target)[6] - Phi @ w`，并每 $k$ 遍设 `w_target = w.copy()`。
    1. 对 $k \in \{1, 10, 30, 100, 300, 1000\}$ 跑 $100{,}000$ 遍，并同时画出 $\mathbf{w}$ 的上确界范数和最大价值误差 $\max_i |(\Phi \mathbf{w})_i|$。对哪些 $k$ 迭代收敛，它的速度怎样依赖于 $k$？为什么在价值趋于零的地方，$\mathbf{w}$ 的上确界范数不趋于零？
    1. 证明 `Phi` 的七行线性无关（linearly independent），因此每一个目标价值向量都由某个 $\mathbf{w}$ 精确表示。由此推出：若两次同步之间的回归被精确解出，每一次同步都会在每一种正的状态加权下把价值 $\mathbf{v}$ 映到 $\gamma P \mathbf{v}$。用这一点解释 (a) 的两端。
    1. 在 Tsitsiklis 与 Van Roy 的反例里，两个非终止状态对一个权重 $w$ 的价值是 $w$ 和 $2w$，每一份奖励都是零。第一个状态移到第二个，第二个以概率 $1 - \xi$ 留在原地，否则终止。对两个状态等权。证明：对一个冻结权重 $w_k$ 的目标做精确最小二乘回归，给出 $w_{k+1} = \gamma (6 - 4\xi)\, w_k / 5$，并且没有目标网络的半梯度迭代在同样的 $\gamma$ 与 $\xi$ 条件下发散。
    1. 两个例子都含有三元组的全部三种成分。函数类的哪个性质把目标网络能够修补的例子和它不能修补的例子分开？

    *改编自 Richard S. Sutton 与 Andrew G. Barto 的[《强化学习导论》](http://incompleteideas.net/book/RLbook2020.pdf)，例 11.1。*
   :exlabel:`ex_dqn-baird-target-network`

1. [extended] **用 LayerNorm 代替目标网络。** ●●
   :citet:`Gallici.Fellows.Ellis.ea.2025` 证明，一个足够宽的、带层归一化（layer normalization, LayerNorm）的 Q 网络，若在最后一层的权重上加 $\ell_2$ 惩罚（penalty）来训练，就满足没有目标网络的时序差分学习的一个稳定性条件，即便在异策略数据上也是如此。在他们的实验里，除了 Baird 的反例，每个环境里只图层归一化就够了。
    1. 在 `make_qnet` 的每个隐藏线性层之后、ReLU 之前插入一个 LayerNorm，并在三个种子上重跑没有目标网络的实验臂。把起始状态价值的轨迹和贪心评估与 :numref:`subsec_dqn-ablation` 的两个实验臂比较。
    1. 把同样的层加到保留目标网络的 DQN 实验臂上。层归一化在那里改变什么？
    1. 若 (a) 的一个种子仍然发散，在最后一层线性层的权重上加 $\ell_2$ 惩罚，并找出防止发散的最小系数。一个大系数对学到的价值做什么？
    1. 定理关心的是足够宽的网络和一次正则化（regularized）的更新。你的实验满足它的哪些假定？(a) 到 (c) 的哪些结果会与论文的主张矛盾，哪些只是落在它的范围之外？
   :exlabel:`ex_dqn-layernorm`

[讨论](https://d2l.discourse.group/t/36804)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §15.4]{.kicker}

深度 Q 网络、回放缓冲区与双深度 Q 网络（Deep Q-Networks, Replay Buffers, and Double DQN）<br>**致命三元组 · Baird 的反例 · 经验回放 · 目标网络 · 最大化偏差 · 双深度 Q 网络**
:::
:::

::: {.slide title="为什么朴素的神经 Q 学习会炸过 10^8（Why Naive Neural Q-Learning Explodes Past 10^8）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **失控的反馈环：** 在 CartPole 上（$\gamma = 0.99$ 时 $V^\infty = 100$），把 $Q_w(s, a)$ 直接回归到 $1 + \gamma \max_{a'} Q_w(s', a')$，会经由共享权重抬起 $Q_w(s', \cdot)$，把预测送过 **$10^8$**，同时贪心回报塌到约 $9$。
- **DQN 的突破（Mnih 等人，2015）：** 经验回放和一份冻结的目标网络 $Q_{w^-}$ 稳住异策略的价值学习。
:::

::: {.col .fig .big}
@fig:ch15-drl-naive-q-explosion
:::
:::
:::

::: {.slide title="为什么半梯度备份与最小二乘冲突（Why Semi-Gradient Backups Conflict with Least Squares）"}
[不稳定的来源]{.kicker}

::: {.cols .vc}
::: {.col}
$$y = r + \gamma\, \big(1 - \mathbf{1}(s' \textrm{ terminal})\big) \max_{a'} Q_w(s', a')$$

- **移动的目标：** 半梯度步在更新 $w$ 时把 $y$ 固定住，因此它们不是在任何一个固定损失上的梯度下降。
- **范数不匹配：** Bellman 备份在上确界范数 $\|\cdot\|_\infty$ 里压缩，而神经回归在一个按访问加权的 $L_2(d)$ 范数里投影，这个范数可以放大 $\|\cdot\|_\infty$。
:::

::: {.col .fig}
@fig:ch15-drl-norm-mismatch
:::
:::
:::

::: {.slide title="致命三元组与 Baird 的反例（The Deadly Triad and Baird's Counterexample）"}
[基本理论]{.kicker}

::: {.cols .vc}
::: {.col}
- **致命三元组（Sutton 与 Barto，2018）：** 当**函数逼近**、**自举**和**异策略数据**同时相遇，不稳定就出现。
- **Baird 的 7 状态反例（1995）：** 线性价值函数 $v = \Phi \mathbf{w}$（8 个权重，7 个状态），处处奖励为零（$V^* = \mathbf{0}$，恰好由 $\mathbf{w} = \mathbf{0}$ 表示），以及精确的期望更新（零噪声）。
- 在均匀的异策略状态加权下评估一个总是跳到状态 7 的策略时，$\|\mathbf{w}\|_\infty$ 从 $10 \to 335$ 指数发散。
:::

::: {.col .fig}
@!dqn-the-deadly-triad
:::
:::
:::

::: {.slide title="算法住在致命三元组的哪里（Where Algorithms Live Inside the Deadly Triad）"}
[算法分类]{.kicker}

::: {.cols .vc}
::: {.col}
- **任意两种成分都可以收敛：**
  - *自举 + 异策略（没有网络）：* **表格 Q 学习**靠 $\|\cdot\|_\infty$ 压缩收敛。
  - *函数逼近 + 自举（同策略）：* **线性 TD($0$) / 演员–评论家**在被评估策略的稳态分布（steady-state distribution）下收敛（Tsitsiklis 与 Van Roy，1997）。
  - *函数逼近 + 异策略（没有自举）：* **行为克隆**是对固定目标的标准监督学习。
- **中心的交集：** DQN 和离线强化学习把三种合在一起，需要架构上的稳定化。
:::

::: {.col .fig}
![](../img/mdl-rl-deadly-triad.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="两件架构装置：回放与目标网络（Two Architectural Devices: Replay and Target Networks）"}
[DQN 的架构]{.kicker}

::: {.cols .vc}
::: {.col}
- **装置 1 — 经验回放缓冲区：** 把转移 $(s, a, r, s', \textrm{term})$ 存在一个环里，并抽样均匀的小批量，打断时间相关，并把每个转移复用几十次。
- **装置 2 — 冻结的目标网络（$Q_{w^-}$）：** 从只每 $C = 250$ 个环境步同步一次的权重副本计算自举 $\max_{a'} Q_{w^-}(s', a')$，让目标在 $125$ 个梯度步里保持静止。
:::

::: {.col .fig}
![](../img/mdl-rl-dqn-dataflow.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="经验回放：预先分配的环形缓冲区（Experience Replay: Preallocated Ring Buffer）" layout="tight"}
[回放的机制]{.kicker}

::: {.cols .vc}
::: {.col}
- **环形缓冲区（$200{,}000$ 个槽）：** 在 `ptr = (ptr + 1) % cap` 处覆盖最旧的转移，并抽样 $128$ 个不相关的 1 步片段的均匀小批量。

:::

::: {.col .fig}
@fig:ch15-drl-ring-buffer
:::
:::
:::

::: {.slide title="经验回放：预先分配的环形缓冲区（代码）（Experience Replay: Preallocated Ring Buffer (Code)）" layout="tight"}
[回放的机制]{.kicker}

@dqn-replay-and-the-off-policy-licence

:::

::: {.slide title="带裁剪 Huber 损失的目标网络回归（Target Network Regression with Clipped Huber Loss）"}
[更新的实现]{.kicker}

两次同步之间（每 $C = 250$ 步），$Q_w$ 解一个静止的 Huber 回归，梯度范数裁剪在 `10.0`：

@dqn-the-target-network-1
:::

::: {.slide title="CartPole 上的 DQN 训练循环（The DQN Training Loop on CartPole）" layout="tight"}
[训练循环]{.kicker}

经过 $1{,}000$ 步预热之后，`train_dqn` 做 $\epsilon$-贪心（$\epsilon$ 在 $10\text{k}$ 步上从 $1.0 \to 0.05$），每 `train_freq = 2` 步更新一次，并每 `sync_every = 250` 步同步 $w^- \leftarrow w$（`use_target=False` 时则每一步同步）：

@-dqn-the-training-loop-1[1-6]
:::

::: {.slide title="CartPole 上的 DQN 训练循环（续）（The DQN Training Loop on CartPole (cont.)）" layout="tight"}
[训练循环]{.kicker}

每个环境步先行动、存下转移，再按各自的日程训练和同步：

@dqn-the-training-loop-1[7-]

::: {.d2l-note .rule}
始终存 `float(terminated)`，绝不存 `terminated or truncated`，这样到达 CartPole 500 步时限的回合仍然自举它们的后续价值。
:::
:::

::: {.slide title="消融：有无目标同步时的行为回报（Ablation: Behavior Returns With and Without Target Sync）"}
[目标网络的消融]{.kicker}

::: {.cols .vc}
::: {.col}
- 冻结的目标网络每 $250$ 步刷新一次（**DQN**）时，每个种子都从随机策略的回报（约 $20$）爬到几百步（$\epsilon = 0.05$ 的探索仍然把 $20$ 步里的 $1$ 步随机化）。
- **没有目标网络**（`use_target=False`，每一步之后同步）时，策略在每个种子上都塌到约 $9$ 步，再也不恢复。
:::

::: {.col .fig}
@!dqn-the-ablation-2
:::
:::
:::

::: {.slide title="跨目标同步给价值传播加界（Bounding Value Propagation Across Target Syncs）"}
[目标网络为什么起作用]{.kicker}

::: {.cols .vc}
::: {.col}
- 没有目标网络时，共享权重在抬起 $Q_w(s, a)$ 的同时也抬起 $Q_w(s', \cdot)$，把 $\max_a Q_w(s_0, a)$ 送到 $10^8$ 之上。
- **同步界：** 若价值从 $0$ 开始，并在两次同步之间精确拟合目标，那么 $r=1$ 时 $n$ 次同步之后没有价值能超过：
  $$Q \le \sum_{k=0}^{n-1} \gamma^k = \frac{1 - \gamma^n}{1 - \gamma}$$
- 在 $50{,}000$ 步上（预热之后 $n \approx 196$ 次同步），这个界约为 $86$；神经泛化把 $\max_a Q_w(s_0, a)$ 抬到这条曲线稍上，朝向真实上限 $100$。
:::

::: {.col .fig}
@!dqn-the-ablation-5
:::
:::
:::

::: {.slide title="在固定的步数预算上做周期性的贪心评估（Periodic Greedy Evaluation at Fixed Step Budgets）"}
[策略评估]{.kicker}

训练回报曲线把探索性的 $\epsilon$-贪心动作和策略的改进混在一起。在固定的 $5{,}000$ 步里程碑上，把确定性的**贪心策略**（$\operatorname{argmax}_a Q_w(s, a)$）评估 10 个回合，给出一条无偏的进展轨迹：

@!dqn-the-ablation-3

- **DQN 的进展：** 贪心回报在前 $30{,}000$ 步大约停在 $50$–$250$，然后在 $35{,}000$ 到 $45{,}000$ 步之间于大多数种子上到达 $500$ 步的上限（尽管有些种子会暂时掉回去）。
- **没有目标网络：** 在整个 $50{,}000$ 步的运行里，任何一次评估检查点都不超过约 $10$ 步。
:::

::: {.slide title="用实现的回报审计价值估计（Auditing Value Estimates Against Realized Returns）"}
[价值校准]{.kicker}

高的贪心回报表明*argmax 的排序*是好的，并不表明*价值预测*是准的。遵循 van Hasselt、Guez 与 Silver（2016），`audit` 把 $\max_a Q_w(s_0, a)$ 与策略实际的 500 步折扣回报比较（上限 $(1 - 0.99^{500})/0.01 \approx 99.3$）：

@!dqn-the-ablation-4

- 在解出的种子上，$Q_w(s_0, a)$ 落在 $99.3$ 的约 $8$ 点之内；在失败的种子上（策略早早掉了杆），网络常常把自己的折扣回报**过高估计** $20$ 点以上。
:::

::: {.slide title="最大化偏差：为什么取最大会过高估计（Maximization Bias: Why Taking the Max Overestimates）"}
[过高估计偏差]{.kicker}

::: {.cols .vc}
::: {.col}
- 由 Jensen 不等式（Jensen's inequality），有噪声估计的最大值向上有偏：$\mathbb{E}[\max_a \hat{Q}(s', a)] \ge \max_a \mathbb{E}[\hat{Q}(s', a)]$（Thrun 与 Schwartz，1993）。
- 对 $m = 4$ 个真实价值为 $0$、带独立 $\mathcal{N}(0, 1)$ 噪声的动作，单估计器 $\max_a \hat{Q}(a)$ 的平均是 **$+1.03$**。
- **双估计器（van Hasselt，2010）：** 用一份估计选择 $a^\star = \operatorname{argmax}_a \hat{Q}^{(1)}(a)$，再用一份独立的第二估计评估 $\hat{Q}^{(2)}(a^\star)$，对任何动作数 $m$ 的期望都是 **$0.000$**。
:::

::: {.col .fig}
![](../img/mdl-rl-max-bias.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="双深度 Q 网络：把选择和评估拆开（Double DQN: Decoupling Selection from Evaluation）"}
[双深度 Q 网络]{.kicker}

::: {.cols .vc}
::: {.col}
$$y^{\textrm{DDQN}} = r + \gamma\,(1 - \textrm{term})\, Q_{w^-}\Big(s',\ \underset{a'}{\operatorname{argmax}}\, Q_w(s', a')\Big)$$

- **拆开的选择与评估（van Hasselt 等人，2016）：** 复用在线网络 $Q_w$ 来*选择* $a^\star$，用目标网络 $Q_{w^-}$ 来*评估*它。

@dqn-double-dqn-in-three-lines-1
:::

::: {.col .fig}
@fig:ch15-drl-double-dqn-split
:::
:::
:::

::: {.slide title="用 18 个重复动作暴露过高估计（Exposing Overestimation with 18 Duplicated Actions）"}
[18 个动作的审计]{.kicker}

把 CartPole 的 2 下推动各提供 $9$ 次（`copies=9`，18 个动作，即 Atari 动作集的大小），$Q^*$ 和上限 $V^\infty = 100$ 都不变，但迫使 $\max_{a'}$ 挑出 $9$ 个有噪声的动作头里最走运的那个：

@!dqn-double-dqn-in-three-lines-3

- 有 18 个动作时，**标准 DQN 在每个种子上都结束在不可能的上限 $100$ 之上 10 到 30 点**，而**双深度 Q 网络**把估计拉低 $10$–$25$ 点，停在 $100$ 附近。
:::

::: {.slide title="双深度 Q 网络把 18 动作的估计按在上限附近（Double DQN Holds 18-Action Estimates Near the Ceiling）"}
[价值轨迹的比较]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 18 动作的 CartPole 任务上跟踪训练过程中的 $\max_a Q_w(s_0, a)$，标准 DQN 在 $40{,}000$ 步之前越过理论上限 $100$，并随着最大化偏差经由自举反馈而继续爬。
- 双深度 Q 网络拆开的目标把价值轨迹限制在真实的持续上限 $100$ 附近。
:::

::: {.col .fig}
@!dqn-duplicated-actions-1
:::
:::
:::

::: {.slide title="概念检查：三元组、同步速率与词元空间（Concept Check: Triad, Sync Rates, and Token Spaces）"}
[检查你的理解]{.kicker}

把下面三个设计问题做一遍：

1. **辨认三元组：** 致命三元组的哪些成分在 (a) 表格 Q 学习、(b) 带神经网络的同策略 REINFORCE、(c) 行为克隆里是缺的？
2. **放慢同步周期：** 若在我们 $50{,}000$ 步的预算（$1{,}000$ 步预热）上把 `sync_every` 从 $C = 250$ 增到 $C = 1{,}000$，$\gamma = 0.99$、$n = 49$ 次同步之后，$Q(s_0, a)$ 的理论上界 $(1 - \gamma^n)/(1 - \gamma)$ 是多少？
3. **用于大语言模型的 Q 学习：** 为什么我们不在一个语言模型的 $m = 10^5$ 个词元的词表（vocabulary）上训练一个标准 DQN？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. (a) 没有**函数逼近**；(b) 没有**自举**，也没有**异策略数据**；(c) 没有**自举**。
2. $n = 49$ 次同步时，$(1 - 0.99^{49}) / 0.01 \approx \mathbf{38.9}$——一次很慢的目标同步稳住回归，却饿着价值的传播。
3. $m = 10^5$ 个单位方差噪声变量的期望最大值约为 $\mathbf{4.4\sigma}$（上界是 $\sqrt{2 \ln 10^5} \approx 4.8\sigma$，而且 $Q_{w^-}$ 与 $Q_w$ 仍然高度相关），在 $10^5$ 个头上造成巨大的最大化偏差。
:::
:::

::: {.slide title="小结：稳住异策略的深度价值学习（Summary: Stabilizing Off-Policy Deep Value Learning）"}
[要点]{.kicker}

| 成分 / 变体 | 机制 | 防止的失败模式 | 代价 / 权衡 |
| :--- | :--- | :--- | :--- |
| **经验回放** | 从环形缓冲区均匀抽样小批量 | 时间相关与灾难性遗忘（catastrophic forgetting） | 需要异策略目标；使用 1 步片段 |
| **目标网络（$Q_{w^-}$）** | 每 $C = 250$ 步同步一次的冻结副本 | 失控的反馈环（$Q(s_0) > 10^8$） | 每次同步传播奖励 $1$ 的一个视界（horizon）步 |
| **终止掩码** | 在 `terminated` 上掩掉自举，不在 `truncated` 上 | 错误地教给网络：活到第 500 步价值为 $0$ | 学到持续价值 $V^\infty = 1/(1-\gamma) = 100$ |
| **双深度 Q 网络** | $Q_{w^-}(s', \operatorname{argmax}_{a'} Q_w(s', a'))$ | 跨许多动作的向上最大化偏差 | 每次更新多一次在线前向传播 |
:::
