# 演员–评论家方法与多步回报（Actor-Critic Methods and Multi-Step Returns）
:label:`sec_actorcritic`

:numref:`sec_deeprl` 的智能体（agent）学会平衡杆，但学得晚。它的每一次更新都要等八个完整回合（episode），最多 4,000 步的平衡，然后才问每一个动作（action），它的回合余下的部分是否好于预期。:numref:`sec_qlearning` 的 Q 学习（Q-learning）智能体不需要这样的耐心：它在每个转移（transition）之后改表格的一格，用它自己对接下来会发生什么的估计，代替回合的余下部分。一个策略梯度（policy gradient）智能体能用同样的方式学习吗？

能，而且它需要的那一块已经在手里。:numref:`sec_deeprl` 学到的基线（baseline）$\hat{V}$ 被训练来预测待走回报（reward-to-go），也就是跟随一个状态（state）的那些奖励（reward）打过折扣（discount）之后的和。如果它预测回合的余下部分，智能体就不必等它：一份奖励加上在下一状态的预测，可以代替抽到的尾部。策略于是成为*演员*，价值（value）估计成为它的*评论家*。:citet:`Barto.Sutton.Anderson.1983` 为这同一个倒立摆问题造出第一对这样的东西，他们论文里的「自适应评论家元件（adaptive critic element）」给了评论家这个名字。

这次替换用评论家的误差换掉未来的随机性。本节把这笔交易算清楚：一个转移能告诉演员什么，抽到的尾部要留下多少，以及这笔交易在 CartPole 上怎样收场——那里评论家的误差结果比它去掉的方差（variance）更要紧。本章其余部分的大多数方法都带着某种评论家，而这里造出的估计器，一步目标与多步目标的一个几何混合，就是近端策略优化（proximal policy optimization, PPO）用的那个。

```{.python .input #actor-critic-setup}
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

```{.python .input #actor-critic-actor-critic-and-the-credit-assignment-dial-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #actor-critic-actor-critic-and-the-credit-assignment-dial-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #actor-critic-actor-critic-methods-and-multi-step-returns-1}
%%tab pytorch, jax
import gymnasium as gym
```

```{.python .input #actor-critic-actor-critic-methods-and-multi-step-returns-2}
%%tab pytorch
torch.set_num_threads(1)
```

我们保留 :numref:`sec_deeprl` 的任务和智能体。CartPole 的状态是四个数：小车的位置和速度，以及杆的角度和角速度；它的两个动作把小车向左或向右推；杆立着的每一步付 $1$；回合在 500 步后被切断，因此最大可能的回报（return）是 500。折扣是 $\gamma = 0.99$。智能体是 `ActorCritic.mlp`，一个策略（policy）网络和一个价值网络，各有一个 64 单元的隐藏层（hidden layer），各有自己的 Adam 优化器（optimizer）。下面的主要训练跑 150 次更新，每次八个回合，最多 600,000 个环境步。新的超参数（hyperparameter）`critic_steps` 设定评论家每个批量（batch）做多少次回归（regression），`grad_clip` 给演员梯度（gradient）的范数加上限；二者都随训练（training）循环说明。

```{.python .input #actor-critic-actor-critic-and-the-credit-assignment-dial-2}
%%tab pytorch, jax
gamma, num_updates, batch_episodes = 0.99, 150, 8
num_seeds, critic_steps, grad_clip = 3, 20, 0.5
def cartpole_agent(seed):
    return d2l.ActorCritic.mlp(4, 2, seed=seed)
```

## 时序差分优势（The Temporal-Difference Advantage）

### 自举待走回报（Bootstrapping the Reward-to-Go）

要看清评论家能替换什么，把待走回报的一步写出来：

$$\hat{G}_t = r_t + \gamma\, \hat{G}_{t+1}.$$

学到的基线被回归向待走回报，因此 $\hat{V}(s_{t+1})$ 预测的正是 $\hat{G}_{t+1}$ 所抽样的那个量。我们不必等样本，而是代入预测，$\hat{G}_t \approx r_t + \gamma \hat{V}(s_{t+1})$。第 $t$ 步上得分（score）的权重曾经是 $\hat{G}_t - \hat{V}(s_t)$；替换之后它变成

$$\delta_t = r_t + \gamma\, \hat{V}(s_{t+1}) - \hat{V}(s_t),$$
:eqlabel:`eq_td_error_v`

当 $s_{t+1}$ 终止时 $\hat{V}(s_{t+1}) = 0$。这个*时序差分（temporal-difference, TD）误差*比较对同一回报的两个预测：一个在 $s_t$ 作出，一个在一步之后、手里有一份真实奖励时作出。

:numref:`sec_qlearning` 的 TD 误差形式相同，只有一处差别。Q 学习自举（bootstrapping）在最好的后继上，$\max_{a'} \hat{Q}(s', a')$，因为它估计的是最优价值；这里的自举是当前策略自己的后继价值，正如那一节的 SARSA 目标。终止掩码跟着 `terminated`，不跟着 `truncated`：时限（time limit）停掉的是观测（observation），不是任务，因此切断处那个状态的价值不是零（:numref:`sec_mdp`）。`td_target` 为一个 `Batch` 的每个转移计算目标 $r_t + \gamma \hat{V}(s_{t+1})$，`Batch` 是 `d2l.rollout` 填入的转移与回合边界的扁平记录（:numref:`sec_policygradient`），自举来自任何一个把状态映到价值的函数。它返回一个 NumPy 数组，因此评论家的梯度不流过目标。

```{.python .input #actor-critic-the-td-error}
%%tab pytorch, jax
@d2l.add_to_class(d2l.Batch)  #@save
def td_target(self, bootstrap, gamma):
    """r_t + gamma (1 - terminated) V(s'), by a numpy bootstrap."""
    return self.rew + gamma * (1 - self.term) * bootstrap(self.next_obs)
```

和 :numref:`sec_baselines` 的待走回报估计器一样，演员的更新省掉因子 $\gamma^t$，那个因子会相对早的步折扣一个回合里晚的步。

### 手工算一个转移（One Transition by Hand）

三个数说明新的权重在说什么。设评论家在每个状态都预测 $100$，也就是 $\gamma = 0.99$ 时永远平衡的价值 $1/(1-\gamma)$。在杆保持立着的一步上，$\delta_t = 1 + 0.99 \cdot 100 - 100 = 0$：这一步如预测那样过去，采取的动作既不被鼓励也不被劝阻。在杆倒下的那一步，回合终止，自举被掩掉，$\delta_t = 1 - 100 = -99$：结束回合的那个动作被用力往下推。

一个刚初始化的评论家在处处预测接近 $0$ 的价值。于是每一步都给出 $\delta_t \approx 1$，无论它的动作让杆立着还是让它倒下。每一个被采取的动作都被抬起同样的量，演员学不到什么，直到评论家能把二者分开。

### 精确的评论家给出优势（An Exact Critic Gives the Advantage）

有一个完美的评论家时，TD 误差估计的量和蒙特卡洛（Monte Carlo）权重相同。暂时设 $\hat{V} = V^\pi$。动作价值满足 $Q^\pi(s, a) = r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, V^\pi(s')$，这是用 $V^\pi$ 写出的 :numref:`sec_valueiter` 的 Bellman 方程。因此把 :eqref:`eq_td_error_v` 对下一状态取平均，得到

$$
\begin{aligned}
\mathbb{E}\big[ \delta_t \mid s_t, a_t \big] &= r(s_t, a_t) + \gamma \sum_{s'} P(s' \mid s_t, a_t)\, V^{\pi}(s') - V^{\pi}(s_t) \\
&= Q^{\pi}(s_t, a_t) - V^{\pi}(s_t).
\end{aligned}
$$

右边是优势（advantage）$A^\pi(s_t, a_t)$，即采取的动作比策略在该状态的平均好多少。:numref:`sec_baselines` 学到的基线用 $\hat{G}_t - \hat{V}(s_t)$ 估计它。一个转移，一份奖励和两次评论家求值，给出优势的一个无偏样本，而蒙特卡洛权重需要回合的整个余下部分。

训练期间 $\hat{V}$ 不等于 $V^\pi$，于是 $\delta_t$ 是优势的一个有偏（biased）估计。:numref:`sec_baselines` 的零均值恒等式说，任何在动作之前就固定的东西都可以从权重里减去，而不移动梯度的均值。它覆盖 $\hat{V}(s_t)$，后者只依赖于当前状态。它不覆盖 $\hat{V}(s_{t+1})$，后者通过下一状态依赖于动作，因此评论家在动作通向的那些状态上的误差作为偏差进入更新（练习 :exref:`ex_actor-critic-why-baseline-argument-does`）。这个偏差叠在丢掉 $\gamma^t$ 已经引入的倾斜之上（:numref:`sec_baselines`）。

评论家自己的更新是抽样的策略评估（policy evaluation）。:numref:`sec_valueiter` 里的策略评估施加 Bellman 期望备份（backup），其不动点（fixed point）是 $V^\pi$。把 $\hat{V}(s_t)$ 回归向 $r_t + \gamma \hat{V}(s_{t+1})$，用一个抽样的转移替换那个期望，正如 Q 学习用一个样本替换最优性备份。评论家估计当前策略的价值，演员对着那个估计改进策略，因此演员–评论家是 :numref:`sec_valueiter` 的广义策略迭代（generalized policy iteration）的一种近似形式。因为回归目标含有 $\hat{V}$ 本身，梯度穿过预测 $\hat{V}(s_t)$ 来取，不穿过目标。这样的更新称为一个*半梯度（semi-gradient）*步：它的期望更新不是任何一个固定目标的梯度。

### 链的例子（The Chain Example）

自举去掉多少方差，又加上多少偏差？一条小链用闭式（closed form）同时回答二者。取十个状态 $0, 1, \ldots, 9$。从状态 $s$ 智能体总是移到 $s+1$，离开状态 $9$ 的转移结束回合并付 $1$。每一份奖励带独立的高斯噪声，标准差 $\sigma = 0.15$，并且 $\gamma = 0.97$。评论家错在 $e(s) = 0.5\,(1 - s/9)^2$：开头错得厉害，结尾一点不错。从零初始化的 TD 学习倾向于产生这种形状的误差，因为结尾的奖励先到达靠后的状态。

一个抽样 $n$ 份奖励、然后从状态 $n$ 的评论家自举的目标，继承评论家在那里的误差，经过折扣，以及 $n$ 份奖励的噪声。它的偏差和方差是

$$\textrm{bias} = \gamma^n e(n), \qquad \textrm{variance} = \sigma^2\, \frac{1 - \gamma^{2n}}{1 - \gamma^2},$$

对 $n \leq 9$；蒙特卡洛目标 $n = 10$ 没有偏差。$n = 1$ 时偏差是 $0.38$、方差是 $0.02$；$n = 10$ 时偏差是零、方差是 $0.17$。均方误差，偏差的平方加方差，从 $n = 1$ 的 $0.17$ 降到 $n = 4$ 的 $0.10$，再回到 $n = 10$ 的 $0.17$。

最佳深度在内部，因为更深的目标从了解得更好的状态自举。一个在每个状态都错同一个 $0.5$ 的评论家，会让误差在自举的深度上单调（练习 :exref:`ex_actor-critic-optimal-bootstrap-depth`）。:numref:`fig_rl_td_mc_spectrum` 画出这族目标和测得的曲线。

![自举目标的一族。左：深度为一、二、$n$ 以及直到终止的备份图，绿节点标出目标停止抽样、信任评论家的那个状态，并标出本节的 $\lambda$-回报在 $\lambda = 0.9$ 时放在它们上的权重 $(1-\lambda)\lambda^{n-1}$；右：正文那条十状态链上深度 $n$ 的目标的偏差、方差和均方误差，在 $20{,}000$ 次推演（rollout）上测得，最小误差在 $n = 4$。](../img/mdl-rl-td-mc-spectrum.svg)
:label:`fig_rl_td_mc_spectrum`

## 演员–评论家更新（The Actor-Critic Update）

### 一个数驱动两次更新（Two Updates from One Number）

两个学习器现在从同一个标量更新。用 $w$ 记评论家的参数（parameter），用 $\hat{V}_w$ 记评论家。转移 $(s_t, a_t, r_t, s_{t+1})$ 之后，两次更新是

$$w \leftarrow w + \alpha\, \delta_t\, \nabla_w \hat{V}_w(s_t), \qquad \theta \leftarrow \theta + \eta\, \delta_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t),$$
:eqlabel:`eq_actor_critic`

评论家的步长（step size）是 $\alpha$，如同 :numref:`sec_qlearning` 的 TD 学习，演员的是 $\eta$，如同 :numref:`sec_policygradient` 的策略梯度。评论家的更新是朝一步目标的半梯度步。演员的更新是 :numref:`sec_baselines` 的策略梯度步，以 $\delta_t$ 为权重。一个数做两件事：$\delta_t$ 告诉评论家它的预测错了多少，也告诉演员刚刚采取的动作结果比评论家预期的更好还是更差（:numref:`fig_rl_actor_critic_loop`）。因为 $\delta_t$ 只需要一个转移，:eqref:`eq_actor_critic` 可以在智能体行动的每一步施加，就像 Q 学习更新它的表，学习开始之前什么都不必终止。

![演员–评论家循环：一个转移产生一个 TD 误差，它纠正评论家的预测，并给演员的一步加权。](../img/mdl-rl-actor-critic-loop.svg)
:label:`fig_rl_actor_critic_loop`

评论家的目标随着两个网络一起动。演员的一步改变评论家应当预测的价值，评论家的一步改变它自己的目标。如果演员比评论家跟得上的速度更快，演员就被一个过时评论家的误差加权。:citet:`Konda.Tsitsiklis.2000` 证明，对线性评论家和衰减的步长，当评论家的步长比演员的缩得更慢、从而使评论家跟上当前策略时，演员–评论家收敛。下面的循环用每个批量给评论家若干次回归来得到同样的效果。

### 成批的循环（The Batched Loop）

代码并不在每个转移之后施加 :eqref:`eq_actor_critic`。它保留 :numref:`sec_deeprl` 的八回合批量，并改变对每个批量做的事。评论家先朝批量的一步目标做 `critic_steps` 次回归，每次之前都从当前评论家重新计算目标。朝含有回归器自己的预测的目标做回归，称为*拟合时序差分（fitted TD）*，重新计算目标使它们成为移动的目标。演员然后用重新拟合的评论家的 TD 误差加权，走一步。我们称这个循环为成批的一步演员–评论家。它最著名的亲戚是 :citet:`Mnih.Badia.Mirza.ea.2016` 的优势演员–评论家，用 $n$ 步优势给同一个得分加权，并加上熵奖励（entropy bonus）。最初的那个，异步优势演员–评论家（asynchronous advantage actor-critic, A3C），让许多工人异步地跑。实现现在用的同步形式 *A2C*（同步优势演员–评论家），对从许多环境并行收集的一次推演做一次联合梯度步。

演员的权重是原始的 TD 误差，不像 :numref:`sec_deeprl` 的蒙特卡洛权重那样在批量内归一化（normalization），这是因为 Adam 缩放它的步的方式。Adam 把每个梯度坐标除以它过去平方的一个运行平均的平方根，这个平均用默认衰减大约记得一千步，比我们的 150 次更新更长。因此它的最初几步无论权重的尺度如何，大小都差不多，后来的步只在梯度缩到它们早期的大小之下时才缩小。随着评论家变好，TD 误差从训练早期大约 $3$ 的标准差降到上限附近的 $0.1$ 或更小，那时大多是评论家自己的噪声，Adam 的步跟着它们降，一次运行大约降到八分之一。归一化的 TD 误差会把梯度保持在它早期的大小附近，Adam 就会继续在由那份噪声定下的方向上迈大步（练习 :exref:`ex_actor-critic-gradient-norms`）。

训练早期，原始权重以及随它们而来的演员梯度，大于一个归一化权重会给出的。我们把梯度的范数上限设在 $0.5$，这是一个常用的值。在 Adam 下，这个上限并不限制一步的大小；它限制这些早期的大批量在 Adam 的运行平均里占多少。`policy_step_clip` 是 :numref:`sec_imitation` 的 `policy_step`，在批量动作的加权对数概率上做一次梯度步，并加上这个上限；它返回上限之前测得的范数。

```{.python .input #actor-critic-a2c-by-name-1}
%%tab pytorch
def actor_loss(ac, obs, act, weight):
    """-(1/n) sum_t w_t log pi(a_t|s_t), the loss of d2l.policy_step."""
    w, obs, act = (torch.as_tensor(x) for x in (weight, obs, act))
    return -(w * ac.log_prob(obs, act)).mean()

def policy_step_clip(ac, obs, act, weight, clip=grad_clip):
    """d2l.policy_step with the actor's gradient norm capped at `clip`;
    returns the norm measured before the cap."""
    loss = actor_loss(ac, obs, act, weight)
    ac.opt_pi.zero_grad()
    loss.backward()
    gnorm = nn.utils.clip_grad_norm_(ac.policy.parameters(), clip)
    ac.opt_pi.step()
    return float(gnorm)
```

```{.python .input #actor-critic-a2c-by-name-1}
%%tab jax
@nnx.jit
def actor_grads(ac, obs, act, w, mask):
    """Gradient of -(1/n) sum_t w_t log pi(a_t|s_t) over the n real rows,
    the loss of d2l.policy_step."""
    return nnx.grad(lambda policy: -(mask * w * ac.log_prob(
        obs, act, policy)).sum() / mask.sum())(ac.policy)

@nnx.jit
def _actor_pass(ac, obs, act, w, mask, clip):
    """One actor step with the gradient norm capped at `clip`; returns the
    norm before the cap."""
    grads = actor_grads(ac, obs, act, w, mask)
    gnorm = optax.global_norm(grads)
    grads = jax.tree.map(lambda g: g * jnp.minimum(1.0, clip / gnorm), grads)
    ac.opt_pi.update(ac.policy, grads)
    return gnorm

def policy_step_clip(ac, obs, act, weight, clip=grad_clip):
    """d2l.policy_step with the actor's gradient norm capped at `clip`;
    returns the norm measured before the cap."""
    return float(_actor_pass(ac, *d2l.padded(obs, act, np.float32(weight)),
                             clip))
```

:begin_tab:`pytorch`
单独的损失是 `actor_loss`，本节末尾的探针会复用它。
:end_tab:

:begin_tab:`jax`
`policy_step_clip` 用 `d2l.padded` 把批量填充到一个桶长度，正如 `d2l.policy_step` 所做的，以便编译后的 `_actor_pass` 在不同长度的批量上被复用；掩码把填充的行排除在损失（loss）之外。单独的梯度是 `actor_grads`，本节末尾的探针会复用它。
:end_tab:

`train` 就是这个循环。每次更新用 `d2l.rollout` 收集一个批量，向函数 `weight(ac, b)` 询问演员在批量 `b` 的每一步上的权重，用这些权重走一步带上限的演员步，并交出到目前为止的环境步数、批量的平均回报，以及上限之前的演员梯度范数。权重函数也拟合评论家，因此对本节的每一个估计器循环都一样，变的只有权重。演员–评论家的权重是 `td_weight`：`d2l.fit_value`（:numref:`sec_deeprl`）在评论家的预测与一个目标向量的平方误差上做一步 Adam，`ac.value_np` 在一批状态上评估评论家，评论家的各次通过之后，权重是重新拟合的评论家的原始 TD 误差。

```{.python .input #actor-critic-a2c-by-name-5}
%%tab pytorch, jax
def train(seed, ac, weight, num_updates=num_updates,
          batch_episodes=batch_episodes):
    """Batched policy gradient with the per-step weights weight(ac, b);
    yields (env steps, mean return of the batch, actor grad norm)."""
    rng, env = np.random.default_rng(seed), gym.make('CartPole-v1')
    env.reset(seed=seed)
    steps = 0
    for _ in range(num_updates):
        b = d2l.rollout(env, ac.act, batch_episodes, rng)
        gnorm = policy_step_clip(ac, b.obs, b.act, weight(ac, b))
        steps += len(b)
        yield steps, float(b.episode_returns().mean()), gnorm

def td_weight(ac, b):
    """Actor-critic: refit the critic toward its one-step target, then
    weight each step by the raw TD error of the refitted critic."""
    for _ in range(critic_steps):   # fresh target, one pass, repeat
        d2l.fit_value(ac, b.obs, b.td_target(ac.value_np, gamma))
    return b.td_target(ac.value_np, gamma) - ac.value_np(b.obs)
```

先拟合评论家、再计算演员的权重，是一个选择。A2C 和大多数广义优势估计（generalized advantage estimation, GAE）的实现，用收集批量时当前的那个评论家计算 TD 误差，然后再更新两个网络。像 A2C 那样每次推演只给评论家一步时，次序几乎无关。每个批量二十次通过时它就有关系：重新拟合的评论家在批量自己的状态上离 $V^\pi$ 近得多，因此这里完全依靠评论家的演员权重，携带的误差更少（练习 :exref:`ex_actor-critic-critic-passes` 比较两种次序）。

新的批量以第二种方式帮助评论家。每个批量来自当前策略和它访问的状态，因此一个对当前行为要紧的评论家误差，很可能在下一个批量里遇到相关的转移。这种反馈并不保证收敛：带非线性评论家的半梯度 TD，即便在它自己策略的数据上也可能发散 :cite:`Tsitsiklis.VanRoy.1997`。在更旧策略被回放（replay）的转移上训练时，同一次更新把函数逼近（function approximation）、自举和异策略（off-policy）数据合在一起，也就是 :citet:`Sutton.Barto.2018` 的*致命三元组（deadly triad）*，发散就变得常见；:numref:`sec_dqn` 接手那种情形。

### CartPole 上的自举权重与蒙特卡洛权重（Bootstrapped and Monte Carlo Weights on CartPole）

自举的权重比它替换的蒙特卡洛权重要学得更快吗？参照是带学到的基线的 REINFORCE，即 :numref:`sec_deeprl` 的循环，写成第二个权重函数 `mc_weight`，使两个实验臂（arm）共享其余每一行。还有两处细节让只有权重不同：演员的步经过 `policy_step_clip`，评论家每个批量做同样的 `critic_steps` 次回归，这里朝向固定的蒙特卡洛目标 $\hat{G}_t$。和 :numref:`sec_deeprl` 一样，`truncation_bootstrap` 把评论家在时限切断处的折扣价值加到待走回报上，`d2l.standardize` 在批量内标准化权重，而且权重在评论家的各次通过之前计算；演员和评论家是分开的网络，因此这次序不改变演员的步。

```{.python .input #actor-critic-a2c-by-name-4}
%%tab pytorch, jax
def mc_weight(ac, b):
    """REINFORCE with a learned baseline: the standardized Monte Carlo
    advantage G - V, after which the critic fits G."""
    G = (b.reward_to_go(gamma)
         + b.truncation_bootstrap(gamma, ac.value_np))   # time limits
    w = d2l.standardize(G - ac.value_np(b.obs))
    d2l.fit_value(ac, b.obs, G, num_steps=critic_steps)
    return w
```

每种我们训练三个随机种子（seed），并把批量的平均回报对着环境步数来画，这是本章其余部分使用的代价度量。`d2l.plot_curves`（:numref:`sec_utils`）画出种子上的中位数，并带一条从最低种子到最高种子的带。种子每次更新走的步数不同，因此 `d2l.on_grid` 先把每次运行插值到一条共用的步数网格上。

```{.python .input #actor-critic-a2c-by-name-6}
%%tab pytorch, jax
runs = {'REINFORCE + baseline': np.array(
    [list(train(s, cartpole_agent(s), mc_weight)) for s in range(num_seeds)])}
```

现在我们用 `td_weight` 在同样的三个种子上训练 `'actor-critic'` 实验臂，用 `d2l.on_grid` 把两个实验臂插值到一条共用的步数 `grid` 上，并画出种子上的中位批量回报和最小–最大带：

```{.python .input #actor-critic-a2c-by-name-9}
%%tab pytorch, jax
runs['actor-critic'] = np.array(
    [list(train(s, cartpole_agent(s), td_weight)) for s in range(num_seeds)])
grid = np.arange(0, 250_001, 5_000)
d2l.plot_curves({name: d2l.on_grid(r, grid, 1) for name, r in runs.items()},
                xlabel='environment steps', ylabel='mean return of the batch',
                x=grid, reference=500)
```

要按种子读这张图，我们数每次运行直到它最后十个批量的平均回报第一次达到 450 所用的步数，以及演员梯度的上限有多频繁地起作用。`steps_to` 找出一次运行的各行里第一个这样的步；:numref:`sec_sac` 会再用它。

```{.python .input #actor-critic-bootstrapped-and-monte-carlo-weights-on-cartpole-2}
%%tab pytorch, jax
def steps_to(run, level, window):  #@save
    """Env steps at which the mean return of the last `window` rows of
    run = [(env step, return, ...), ...] first reaches `level`; inf if it
    never does."""
    mean = np.convolve(run[:, 1], np.ones(window) / window, 'valid')
    hit = np.flatnonzero(mean >= level)
    return run[hit[0] + window - 1, 0] if len(hit) else np.inf
```

把 `steps_to(run, 450, 10)` 用到 `runs` 里的每个种子上，汇总每个实验臂需要多少千个环境步，才能在十个批量上维持 450 的平均回报，以及演员梯度范数超过 `grad_clip` 的更新所占的比例：

```{.python .input #actor-critic-bootstrapped-and-monte-carlo-weights-on-cartpole-1}
%%tab pytorch, jax
for name, r in runs.items():
    k = [f'{steps_to(run, 450, 10) / 1000:.0f}' for run in r]
    print(f'{name:>20}: 450 after {", ".join(k)} thousand steps; '
          f'cap active {(r[:, :, 2] > grad_clip).mean():.0%}')
```

蒙特卡洛权重在画出的三个种子里至少两个上先到达上限。三个种子是一个小样本；在 40 个种子上，每个批量同样二十次评论家通过，REINFORCE 在至少 35 个上先到达 450，通常少用大约六分之一到三分之一的环境步，而且没有一次 REINFORCE 运行结束时远低于上限，而有两次演员–评论家的运行如此。上限在演员–评论家的更新里有五分之一到五分之二起作用，在 REINFORCE 的更新里一次也没有，后者归一化的权重把梯度保持得很小。

在 CartPole 上，自举甚至没有让运行更稳。奖励是确定性的每步 $+1$，时限处的自举已经用评论家的价值替换每个被切断回合的长尾，因此蒙特卡洛权重比它最坏的情形安静得多。剩下的是评论家的偏差，而它在评论家年轻时最大，也就是演员–评论家落后的那个阶段。未训练评论家的均匀 $\delta_t \approx 1$ 是极端情形。

### 同一批上的两种权重（The Two Weights on Shared Batches）

如果自举在这里并不加快学习，它改变了什么？我们在同一批上测量两种权重。下面的单元格用一个调用 `td_weight` 的权重，为一个种子重跑演员–评论家实验臂，并在每次更新时也记录 TD 误差的标准差，以及蒙特卡洛优势 `A_mc` 的标准差，也就是标准化之前 `mc_weight` 的权重。

```{.python .input #actor-critic-why-the-critic-s-moving-target-is-survivable-here-and-fatal-later}
%%tab pytorch, jax
trace = []   # per update: std of the TD error, std of the MC advantage

def traced_td_weight(ac, b):
    """td_weight, recording the spread of both weights on its batch."""
    delta = td_weight(ac, b)
    A_mc = (b.reward_to_go(gamma)   # G of mc_weight, minus V
            + b.truncation_bootstrap(gamma, ac.value_np) - ac.value_np(b.obs))
    trace.append((delta.std(), A_mc.std()))
    return delta

for _ in train(0, cartpole_agent(0), traced_td_weight):
    pass
trace = np.array(trace)
```

从 `trace` 出发，我们比较前 10 次和后 50 次更新上 TD 误差的中位标准差与蒙特卡洛优势的中位标准差，计算它们的中位方差比，并把两种逐批量的方差画在对数尺度上：

```{.python .input #actor-critic-why-the-critic-s-moving-target-is-survivable-here-and-fatal-later-1}
%%tab pytorch, jax
for name, rows in (('first 10', trace[:10]), ('last 50', trace[-50:])):
    print(f'{name:>8} updates: std of the TD error {np.median(rows[:, 0]):.2f}'
          f', of the MC advantage {np.median(rows[:, 1]):.2f}')
print(f'median variance ratio, MC over TD: '
      f'{np.median((trace[:, 1] / trace[:, 0]) ** 2):.0f}x')
d2l.plot_curves({'TD error': trace[:, 0] ** 2, 'MC advantage': trace[:, 1] ** 2},
                xlabel='update', ylabel='variance of the weight', smooth=10,
                yscale='log')
```

在同样的转移上，最初几次更新里蒙特卡洛优势的标准差是 TD 误差的两到三倍，方差大到五到十倍，而在整个运行上它的方差是 TD 误差的几十倍；图的尺度是对数的。TD 误差依赖于一份奖励和一个转移；蒙特卡洛优势依赖于回合里剩下的每一份奖励和每一个转移。一旦几乎每个回合都到达 500 步的切断，两种方差都急剧下降：TD 误差的，是因为评论家那时已经准确；蒙特卡洛优势的，是因为自举用评论家的价值替换每个被切断回合的尾部。

方差上的节省是真的，但在 CartPole 上它并不是限制学习的东西。REINFORCE 每次更新平均八个回合，并归一化它的权重，配上一个拟合得好的基线，这就够了；相比之下，评论家的偏差放慢每一次更新，直到评论家赶上来。

自举持久的长处是结构上的：TD 误差只需要一个转移，因此更新可以在回合结束之前到来。在一个持续任务（continuing task）里回报永远不到来，而在回合长达几千步的任务里，每次更新八个回合就要几万步。那里评论家是唯一的选择（练习 :exref:`ex_actor-critic-fully-online` 搭出完全在线的形式）。这两个极端之间有一个旋钮：不要在一步之后自举，而在若干步之后自举，留下大部分方差上的节省，同时少承担一些评论家的偏差。

## 多步回报与广义优势估计（Multi-Step Returns and GAE）

### $n$ 步回报（n-Step Returns）

一步目标和蒙特卡洛回报是一族的两个端点。纳入 $n$ 份抽样的奖励，然后从评论家自举：

$$\hat{G}^{(n)}_t = r_t + \gamma\, r_{t+1} + \cdots + \gamma^{n-1} r_{t+n-1} + \gamma^n\, \hat{V}(s_{t+n}),$$
:eqlabel:`eq_nstep_return`

并用 $\hat{G}^{(n)}_t-\hat{V}(s_t)$ 作为优势估计。$n=1$ 时这就是 $\delta_t$；当 $n$ 到达回合的结尾，它就是蒙特卡洛优势。每多一步，就把评论家的误差再折扣一个因子 $\gamma$，并在一个更后的状态上评估它，同时再加上一份抽样的奖励和一个转移。这就是链的例子里的那笔交易，$n = 4$ 平衡了两边。

### $\lambda$-回报与裂项恒等式（The $\lambda$-Return and the Telescoping Identity）

与其挑一个深度，我们可以把它们全部平均，用使平均可以计算的几何权重：

$$\hat{A}^{\textrm{GAE}}_t = (1 - \lambda) \sum_{n=1}^{\infty} \lambda^{n-1} \big( \hat{G}^{(n)}_t - \hat{V}(s_t) \big), \qquad \lambda \in [0, 1].$$
:eqlabel:`eq_lambda_return`

权重 $(1-\lambda)\lambda^{n-1}$ 求和为 1。$\lambda = 0$ 时全部权重在一步估计上。在一个终止的回合上，超过结尾的每个深度都等于蒙特卡洛优势，因此当 $\lambda \to 1$ 时，混合趋于蒙特卡洛优势。写成这样，估计器似乎需要把每个深度分开计算。其实不用，因为混合会坍缩。

**命题。** 这个混合是 TD 误差的一个折扣和：

$$
\hat{A}^{\textrm{GAE}}_t = \sum_{l=0}^{\infty} (\gamma\lambda)^l\, \delta_{t+l}.
$$
:eqlabel:`eq_gae_deltas`

**证明。** 每个深度裂项（telescoping）成 TD 误差：$\sum_{l=0}^{n-1} \gamma^l \delta_{t+l} = \sum_{l=0}^{n-1} \gamma^l r_{t+l} + \gamma^n \hat{V}(s_{t+n}) - \hat{V}(s_t) = \hat{G}^{(n)}_t - \hat{V}(s_t)$，中间的 $\hat{V}$ 项成对抵消。把这个代进 :eqref:`eq_lambda_return` 并交换两个求和：满足 $l < n$ 的对 $(n, l)$ 贡献 $(1-\lambda)\lambda^{n-1} \gamma^l \delta_{t+l}$，因此 $\hat{A}^{\textrm{GAE}}_t = \sum_{l \ge 0} \gamma^l \delta_{t+l}\, (1-\lambda) \sum_{n \ge l+1} \lambda^{n-1}$。内层的几何和是 $\lambda^l$。$\blacksquare$

这个恒等式把对所有深度的平均变成沿回合的一次反向扫描（backward scan），长度是线性的，实现就是这样计算它的 :cite:`Schulman.Moritz.Levine.ea.2016`。在分回合的（episodic）任务上，求和在终止处停下，那里 $\hat{V} = 0$ 并且后面没有奖励，因此结尾之后的每个 $\delta$ 都是零，无穷和也就是有限和。

### 作为反向扫描的广义优势估计（GAE as a Backward Scan）

和式 :eqref:`eq_gae_deltas` 是*广义优势估计*的一个算法：先计算 TD 误差，再以因子 $\gamma\lambda$ 反向累加，在每个回合边界重新开始。:numref:`sec_baselines` 的方法 `Batch.backward_scan` 用递推 $\hat{G}_t = r_t + \gamma \hat{G}_{t+1}$ 计算待走回报，已经实现了这个递推；变的只有它的输入和它的因子。

```{.python .input #actor-critic-gae-in-one-old-function-1}
%%tab pytorch, jax
@d2l.add_to_class(d2l.Batch)  #@save
def gae(self, value_fn, gamma, lam):
    """GAE(gamma, lam): the reward-to-go scan, run on the TD errors."""
    delta = self.td_target(value_fn, gamma) - value_fn(self.obs)
    return self.backward_scan(delta, gamma * lam)
```

两个端点都是我们可以在一个批量上检查的恒等式。$\lambda = 0$ 时扫描返回 TD 误差本身。$\lambda = 1$ 时，在终止的回合上，裂项一直跑到终止，返回待走回报减去基线，也就是 :numref:`sec_baselines` 的蒙特卡洛优势。

```{.python .input #actor-critic-gae-in-one-old-function-2}
%%tab pytorch, jax
env = gym.make('CartPole-v1')
env.reset(seed=0)
fresh = cartpole_agent(0)
b = d2l.rollout(env, fresh.act, 8, np.random.default_rng(0))
V = fresh.value_np(b.obs)
delta = b.td_target(fresh.value_np, gamma) - V
assert np.allclose(b.gae(fresh.value_np, gamma, 0.0), delta)
assert np.allclose(b.gae(fresh.value_np, gamma, 1.0),
                   b.reward_to_go(gamma) - V, atol=1e-4)
print('lambda = 0 is the TD error; lambda = 1 is the Monte Carlo advantage')
```

$\lambda = 1$ 的恒等式需要终止的回合。在被时限切断的回合上，`gae` 通过它最后的 TD 误差自举缺失的未来，而 `reward_to_go` 把未来当作空的，直到 `truncation_bootstrap` 把它加回来；上面那个未训练的策略在切断之前很久就把杆掉下去了，因此断言成立。同一个反向和有一个在线形式 TD($\lambda$)，它为每个评论家参数保留一条衰减的*资格迹（eligibility trace）*，适合从不存储回合、从一条流里学习的智能体 :cite:`Sutton.1988,Elsayed.Vasan.Mahmood.2024`。

## $\lambda$-回报的偏差与方差（Bias and Variance of the $\lambda$-Return）

### $\lambda$ 的遍历（The $\lambda$ Sweep）

哪个 $\lambda$ 训练得最好？这个旋钮需要一个新的权重和一个新的评论家目标。演员由 GAE 优势加权，评论家拟合向 $\lambda$-回报，也就是优势加上测量它时所依据的价值，由 `lambda_return` 计算；$\lambda = 0$ 时它就是 `td_weight` 的一步目标。:numref:`sec_ppo` 以同样的方式拟合它的评论家。

```{.python .input #actor-critic-the-lambda-sweep-1}
%%tab pytorch, jax
@d2l.add_to_class(d2l.Batch)  #@save
def lambda_return(self, value_fn, gamma, lam):
    """The critic's target for GAE: the advantage plus the value it is
    measured from."""
    return self.gae(value_fn, gamma, lam) + value_fn(self.obs)
```

`gae_weight(lam)` 返回旋钮的一个设定的权重函数，`gae_run` 用它训练一个种子。和 `td_weight` 不同，这个权重被标准化，因为靠近 $\lambda = 1$ 时它具有蒙特卡洛优势的尺度，方差有几十，原始权重会在大的 $\lambda$ 上撞到上限，而在小的 $\lambda$ 上不会。预算很短，50 次更新、每次四个回合，因此比较显示的是，哪个估计器帮助一个评论家仍在被学习的智能体。

```{.python .input #actor-critic-measuring-the-dial-1}
%%tab pytorch, jax
lams = [0.0, 0.5, 0.9, 0.95, 1.0]

def gae_weight(lam):
    """The weight of GAE(gamma, lam), standardized so that every lam steps
    alike; the critic first fits the lambda-return."""
    def weight(ac, b):
        for _ in range(critic_steps):
            d2l.fit_value(ac, b.obs, b.lambda_return(ac.value_np, gamma, lam))
        return d2l.standardize(b.gae(ac.value_np, gamma, lam))
    return weight

def gae_run(seed, lam):
    """The returns of one short run: 50 updates of four episodes."""
    return [ret for _, ret, _ in train(seed, cartpole_agent(seed),
                                       gae_weight(lam), num_updates=50,
                                       batch_episodes=4)]

sweep = {lam: d2l.run_seeds(gae_run, 5, lam=lam) for lam in lams}
```

对 `sweep` 里的每个 $\lambda$，我们报告每个种子上最好的 20 次更新移动平均回报（以及跨种子的中位数），并画出 50 次更新上的中位批量回报：

```{.python .input #actor-critic-measuring-the-dial-2}
%%tab pytorch, jax
for lam, r in sweep.items():
    best = np.array([np.convolve(c, np.ones(20) / 20, 'valid').max()
                     for c in r])
    print(f'lambda = {lam:4}: best 20-update window, '
          f'median {np.median(best):5.1f}, seeds {np.round(np.sort(best))}')
d2l.plot_curves({f'lambda = {lam:g}': np.median(r, axis=0)
                 for lam, r in sweep.items()},
                xlabel='update', ylabel='median return of the batch',
                smooth=10, reference=500)
```

在种子上的中位数里，$\lambda = 0$ 和 $\lambda = 0.5$ 到达大约 150 到 250 的最好 20 次更新窗口，远低于上限，而 $\lambda \geq 0.9$ 到达大约两倍高。单个种子在这条分界两边有重叠，因此我们比较中位数。在短预算上，评论家在训练的大部分时间里都是错的，最不倚靠它的那些估计器学得最快。这就是上面 CartPole 比较从另一端看到的样子：在 CartPole 上，年轻评论家的偏差比它去掉的方差代价更高。

### 冻结策略的探针（A Frozen-Policy Probe）

训练曲线把估计器的质量与优化（optimization）和变化的数据混在一起。要单独检查估计器，我们冻结一个部分训练过的智能体，在它固定的参数上抽许多批量，并把每个 $\lambda$ 的策略梯度估计与一个参照比较。参照是所有抽取上 $\lambda = 1$ 估计的均值。当回合在时限之前终止时，这近似无偏的蒙特卡洛梯度，而不需要环境的模型（练习 :exref:`ex_actor-critic-lambda-return-recursion` 处理被切断的回合）。`grad_vec` 把一个批量的加权对数概率的梯度作为一个扁平向量返回。

```{.python .input #actor-critic-measuring-the-dial-3}
%%tab pytorch
def grad_vec(ac, b, w):
    """The actor's gradient on batch b with weights w, as one flat vector."""
    g = torch.autograd.grad(actor_loss(ac, b.obs, b.act, w),
                            list(ac.policy.parameters()))
    return np.concatenate([x.numpy().ravel() for x in g])
```

```{.python .input #actor-critic-measuring-the-dial-3}
%%tab jax
def grad_vec(ac, b, w):
    """The actor's gradient on batch b with weights w, as one flat vector."""
    g = actor_grads(ac, *d2l.padded(b.obs, b.act, np.float32(w)))
    return np.concatenate([np.asarray(x).ravel()
                           for x in jax.tree.leaves(g)])
```

接下来，`freeze` 用 `td_weight` 为一个新的智能体训练 `warmup=40` 次演员–评论家更新（大约完整运行的四分之一），以便我们在它的评论家仍然不准时检查它的策略梯度估计：

```{.python .input #actor-critic-a-frozen-policy-probe-2}
%%tab pytorch, jax
def freeze(seed, warmup=40):
    """An agent after `warmup` actor-critic updates: its critic still
    wrong."""
    ac = cartpole_agent(seed)
    for _ in train(seed, ac, td_weight, num_updates=warmup):
        pass
    return ac
```

`probe` 在一个冻结的智能体上抽 200 个批量、每个四个回合，并对每个 $\lambda$ 返回均值估计的偏差和单次估计的方差，偏差相对于参照的长度，方差相对于它长度的平方。它们的和，偏差的平方加方差，是一次抽取的期望平方误差。

```{.python .input #actor-critic-measuring-the-dial-4}
%%tab pytorch, jax
def probe(ac, seed, num_draws=200):
    """Relative bias and variance of the batch gradient for every lambda,
    against the mean of the lambda = 1 estimates."""
    rng, env = np.random.default_rng(seed), gym.make('CartPole-v1')
    env.reset(seed=seed)
    draws = {lam: [] for lam in lams}
    for _ in range(num_draws):
        b = d2l.rollout(env, ac.act, 4, rng)
        for lam in lams:
            draws[lam].append(grad_vec(ac, b, b.gae(ac.value_np, gamma, lam)))
    u = {lam: np.stack(d) for lam, d in draws.items()}
    u_ref = u[1.0].mean(axis=0)   # the many-rollout reference
    bias = [np.linalg.norm(u[l].mean(0) - u_ref) for l in lams]
    var = [((u[l] - u[l].mean(0)) ** 2).sum(1).mean() for l in lams]
    return (np.array(bias) / np.linalg.norm(u_ref),
            np.array(var) / (u_ref ** 2).sum())
```

一个冻结的智能体只是许多可能的智能体里的一次抽取，而对一个智能体最好的 $\lambda$ 取决于它那个特定的评论家错到什么程度。因此我们冻结八个智能体，并按 $\lambda$ 报告智能体上的中位偏差、中位方差，以及误差除以同一个智能体在 $\lambda = 1$ 的误差：

```{.python .input #actor-critic-a-frozen-policy-probe-1}
%%tab pytorch, jax
stats = np.array([probe(freeze(s), s) for s in range(8)])  # agent, stat, lam
err = stats[:, 0] ** 2 + stats[:, 1]
ratio = err / err[:, -1:]
for i, lam in enumerate(lams):
    print(f'lambda = {lam:4}: bias {np.median(stats[:, 0, i]):4.2f}, '
          f'variance {np.median(stats[:, 1, i]):4.2f}, '
          f'error / error at 1: {np.median(ratio[:, i]):4.2f}')
hits = np.isin(np.array(lams)[err.argmin(axis=1)], [0.9, 0.95]).sum()
print(f'{hits} of {len(stats)} agents have their smallest error at lambda = 0.9 '
      f'or 0.95')
```

在八个冻结的智能体上，中位误差在 $\lambda = 0.9$ 或 $0.95$ 最小，大约是 $\lambda = 1$ 处误差的一半到五分之三。它也低于 $\lambda = 0$ 处的误差，差距从一次运行到另一次变化很大。从 $\lambda = 0$ 到 $\lambda = 1$，偏差降到零，方差上升十倍以上，上升的大部分在最后一步，那里远处 TD 误差的权重 $(\gamma\lambda)^l$ 不再衰减。单个智能体各不相同：大多数的最小误差在 $0.9$ 或 $0.95$，其余的是更小的 $\lambda$ 获胜，正如下面的命题对一个已经准确的评论家所预言的。$\lambda = 1$ 那一行的偏差按构造为零，因为它自己的均值就是参照。PPO 实现里常见的默认值是 $\lambda = 0.95$ :cite:`Schulman.Wolski.Dhariwal.ea.2017`。

### 内部最优的来源（The Source of the Interior Optimum）

最好的 $\lambda$ 为什么应当严格落在两个端点之间？一个完美的评论家用对比给出答案。

**命题。** 设评论家是精确的，$\hat{V} = V^\pi$，并且回合没有时限。那么每个 $\lambda$ 都给出 $A^\pi(s_t, a_t)$ 的一个无偏估计，并且

$$
\mathbb{E}\big[ (\hat{A}^{\textrm{GAE}}_t)^2 \mid s_t, a_t \big] = \sum_{l \geq 0} (\gamma\lambda)^{2l}\, \mathbb{E}\big[ \delta_{t+l}^2 \mid s_t, a_t \big],
$$

因此估计的误差在 $\lambda = 0$ 最小。

**证明。** 评论家精确时，任何状态上的 TD 误差在给定该状态时均值为零：$\mathbb{E}[\delta_{t+l} \mid s_{t+l}] = \sum_a \pi(a \mid s_{t+l})\, Q^\pi(s_{t+l}, a) - V^\pi(s_{t+l}) = 0$，这是上一节的恒等式对动作取平均。由马尔可夫性（Markov property），给定直到 $s_{t+l}$ 的全部历史时这也成立，而对 $l \geq 1$，这段历史包含 $s_t$、$a_t$ 和每一个更早的 TD 误差。因此 :eqref:`eq_gae_deltas` 里每一个 $l \geq 1$ 的项在给定 $(s_t, a_t)$ 时均值为零，估计的均值是 $\mathbb{E}[\delta_t \mid s_t, a_t] = A^\pi(s_t, a_t)$。对 $k < l$，交叉项 $\mathbb{E}[\delta_{t+k}\, \delta_{t+l} \mid s_t, a_t]$ 因同样的理由消失，留下平方和。每一项平方非负，它的权重 $(\gamma\lambda)^{2l}$ 随 $\lambda$ 增长，而均值不变，因此均方误差随 $\lambda$ 增长。$\blacksquare$

评论家精确时，抽到的尾部只增加噪声，一步 TD 误差最好。因此一个内部最优度量的是评论家的误差：它存在是因为评论家是错的，并且应当随着评论家变好而移向 $\lambda = 0$，练习 :exref:`ex_actor-critic-bias-of-gae` 在一个冻结的策略上检验这一点。默认的 $\lambda = 0.95$ 在这个意义上是一句关于评论家在训练期间通常有多准确的话。

### 评论家还是组基线（A Critic or a Group Baseline）

学到的评论家是估计优势的一种方式。:numref:`sec_baselines` 见过另一种，组基线（group baseline），它把来自同一起始状态的若干样本互相比较。用哪一种，由本节的这笔交易决定。在奖励每一步都到来、回合很长、状态评估起来便宜的地方，评论家是更好的估计器：它的误差随着学习缩小，并且它让更新在回合结束之前就能到来。在每个回合以单独一份奖励结束、样本又昂贵的地方，组基线是更好的估计器，例如一个语言模型（language model）回答一个提示、一个检查器给答案打分。评论家得从每个回答的每个前缀预测最终的分数，这本身就是一个困难的回归问题，而同一提示的其他回答给出一个基线，不需要第二个网络。GRPO 做的就是这个选择，:numref:`sec_baselines` 推导过它的权重。

部署的演员–评论家实现也不收集完整回合。它们让许多环境并行走固定的步数，在那里切断每一段，无论它的回合是否已经结束，然后更新。切断的处理像时限：未完成的段的最后一个 TD 误差从切断处评论家的价值自举，这正是 `td_target` 在被切断的回合上所做的，而 `gae` 的反向扫描在每一次切断处重新开始。固定长度的段使更新之间的间隔与回合长度无关，这是自举的结构性质，整回合的批量把它留着没用。

现在我们可以从一个转移更新策略，并选择抽到的尾部留下多少：一步用 TD 误差，所有深度的几何混合用 $\lambda$-回报，一次反向扫描算出这个混合用广义优势估计。在 CartPole 上最好的选择留下大部分尾部，$\lambda$ 靠近 $0.95$，因为评论家在训练的很大部分时间里都年轻。:numref:`sec_deeprl` 的两个限制还在：每个批量只用一次演员步然后丢掉，而且没有东西限制那一步把策略移动多远。:numref:`sec_ppo` 接手二者。

## 小结

演员–评论家方法用学到的评论家的 TD 误差给策略梯度加权，而不是用抽到的回报。评论家精确时，TD 误差是优势的一个无偏的单转移样本；评论家是学到的时，它用评论家的偏差换掉抽到的尾部的方差，而评论家自己的更新是抽样策略评估的一个半梯度步。在 CartPole 上，评论家的预算相同时，蒙特卡洛权重用更少的环境步到达上限，因为年轻评论家的偏差比它去掉的方差危害更大；自举持久的长处是，一次更新不需要已经结束的回合。$n$ 步回报和 $\lambda$-回报在两种权重之间插值，广义优势估计把 $\lambda$-回报算成 TD 误差的一次反向扫描。在冻结的策略上，误差在 $\lambda = 0.9$ 到 $0.95$ 附近最小；评论家精确时它会在 $\lambda = 0$ 最小，因此内部最优度量的是评论家的误差。

## 练习

1. **自举权重的偏差。** :numref:`sec_baselines` 的条件零均值恒等式允许把当前状态的任何函数 $b(s_t)$ 从得分
   $\boldsymbol{\psi}_t = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$
   的权重里减去，而不使梯度产生偏差。记
   $e(s) = \hat{V}(s) - V^{\pi}(s)$ 为评论家的误差，在终止状态
   $e = 0$，那里两个价值都是零。
    1. 证明 :eqref:`eq_td_error_v` 的 TD 误差分解为
       $\delta_t = \delta^{\pi}_t + \gamma\, e(s_{t+1}) - e(s_t)$，
       其中 $\delta^{\pi}_t$ 是精确评论家 $V^{\pi}$ 的 TD 误差。
       该恒等式去掉两个误差项中的一个。对另一个，
       恒等式证明的哪一步失败了？
    1. 证明第 $t$ 步那一项
       $\mathbb{E}[\delta_t\, \boldsymbol{\psi}_t]$ 相对于
       $\mathbb{E}[A^{\pi}(s_t, a_t)\, \boldsymbol{\psi}_t]$ 的偏差是
       $\gamma\, \mathbb{E}\big[\bar{e}(s_t, a_t)\, \boldsymbol{\psi}_t\big]$，
       其中 $\bar{e}(s, a) = \mathbb{E}[e(s_{t+1}) \mid s_t = s, a_t = a]$。
       偏差在 $e$ 的什么条件下消失？
       $\hat{V} = V^{\pi}$ 对它是必要的吗？
    1. 设评论家把每个非终止状态都高估同一个
       常数 $c > 0$。在一个状态上，一个动作结束回合，
       另一个不结束，偏差偏爱哪个动作，
       $c < 0$ 时又改变什么？在 CartPole 上，每步付 $1$，刚
       初始化的评论家预测接近零的价值，而 $V^{\pi}$ 为
       正。这个模型预测偏差在训练早期把策略往哪个方向推？
   :exlabel:`ex_actor-critic-why-baseline-argument-does`
1. [code] **最优自举深度。** 取本节的链的例子：$\sigma = 0.15$，$\gamma = 0.97$，评论家误差
   $e(s) = 0.5\,(1 - s/9)^2$。
    1. 从状态 $0$ 推导深度为 $n$ 的目标的偏差 $\gamma^n e(n)$ 和方差
       $\sigma^2 (1 - \gamma^{2n}) / (1 - \gamma^2)$。然后模拟每个
       深度的 $20{,}000$ 次推演，把测得的均方误差与公式比较，
       并确认最优是 $n = 4$。
    1. 把评论家的误差换成每个
       非终止状态上的常数 $e(s) = 0.5$。证明对 $n \leq 9$，均方误差
       是

       $$\frac{\sigma^2}{1 - \gamma^2} + \gamma^{2n} \Big( 0.25 - \frac{\sigma^2}{1 - \gamma^2} \Big),$$

       因此对每个
       $\sigma$，它在自举的深度上是单调的。一旦纳入蒙特卡洛目标
       $n = 10$，它还保持单调吗？对这样的
       评论家，哪些深度可以是最优的，$\sigma = 0.15$ 时哪一个是最优的？
    1. 回到渐缩的误差，找出
       $\sigma = 0.04$ 和 $\sigma = 0.3$ 的最优深度。解释最优移动的
       方向。
   :exlabel:`ex_actor-critic-optimal-bootstrap-depth`
1. [code] **评论家的通过次数与更新的次序。** `td_weight` 每个批量给
   评论家 `critic_steps` 次回归，并在每次通过之前重新计算
   `td_target`。
    1. 用 `critic_steps` 属于 $\{1, 5, 20\}$ 重跑演员–评论家实验臂，
       各两个种子，并画出曲线。通过次数怎样改变学习的
       速度，以及靠近 $500$ 这个上限时的行为？
    1. 改为每个批量只计算一次目标，并用
       `d2l.fit_value(ac, b.obs, target, num_steps=critic_steps)` 拟合它。
       在 $20$ 次通过上训练同样的两个种子。先不管状态之间的泛化（generalization），
       目标固定时，一份奖励对 $\hat{V}$ 的影响在一个批量里能沿回合往回走多少步？
       每次通过之前重新计算目标时，它最多能走多少步？用这两个答案解释
       $20$ 次通过上固定目标与重新计算目标的曲线之间的差别。
    1. 把计算 `delta` 的那一行移到评论家的各次通过之上，使
       演员由收集批量时当前的那个评论家的 TD 误差加权。两种
       次序各训练十个种子，并数最后十个批量平均低于 300 的运行。
       为什么二十次通过时次序比一次通过时更要紧？
   :exlabel:`ex_actor-critic-critic-passes`
1. **$\lambda$-回报的递推。** 记
   $G^{\lambda}_t = \hat{A}^{\textrm{GAE}}_t + \hat{V}(s_t)$ 为
   `gae_weight` 用来拟合评论家的目标。
    1. 由 :eqref:`eq_gae_deltas` 证明，在一个回合内部
       $\hat{A}^{\textrm{GAE}}_t = \delta_t + \gamma \lambda\, \hat{A}^{\textrm{GAE}}_{t+1}$，
       并得出：在一个非终止的、且不是其所在回合最后一步的步上

       $$G^{\lambda}_t = r_t + \gamma \big( (1 - \lambda)\, \hat{V}(s_{t+1}) + \lambda\, G^{\lambda}_{t+1} \big).$$

       在终止的回合的最后一步，以及被时限
       切断的回合的最后一步，这个递推变成什么？
    1. 设一个回合在 $T$ 步之后被切断，并设 $s_T$ 是它
       最后的 `next_obs`。证明在这个回合的第 $t$ 步，
       `b.gae(value_fn, gamma, 1.0)` 比
       `b.reward_to_go(gamma) - value_fn(b.obs)` 恰好多出
       $\gamma^{T-t}\, \hat{V}(s_T)$。对一般的 $\lambda$，计算
       $G^{\lambda}_t$ 对 $\hat{V}(s_T)$ 的
       导数。$\lambda < 1$ 时，评论家在
       切断点的价值影响被切断回合的哪些步？
    1. :eqref:`eq_gae_deltas` 里 $\delta_{t+l}$ 的权重是
       $(\gamma \lambda)^l$。推导半衰期（half-life）$\tau$，即这个权重降到
       $l = 0$ 处的值的一半所经过的步数，并在 $\gamma = 0.99$、
       $\lambda \in \{0.5, 0.9, 0.95, 1\}$ 处求它的值。
       冻结策略的探针打印的方差在 $\lambda = 0.95$ 与
       $\lambda = 1$ 之间增长最多。把这一点与半衰期联系起来。

   *改编自 Richard S. Sutton 与 Andrew G. Barto，
   [《强化学习导论》](http://incompleteideas.net/book/RLbook2020.pdf)，
   练习 12.1 与 12.2。*
   :exlabel:`ex_actor-critic-lambda-return-recursion`
1. [extended] **完全在线。** ● 更新 :eqref:`eq_actor_critic` 可以
   在每个转移之后施加，完全没有批量：朝单个目标 $r_t + \gamma\, \hat{V}(s_{t+1})$ 走一步评论家，
   在终止处掩掉，再走一步由 $\delta_t$ 本身加权的演员步，正如
   `td_weight`。
    1. 用 `d2l.fit_value` 和 `policy_step_clip`
       作用在长度为 1 的数组上实现这个变体。数一次 `train` 的演员–评论家运行的环境步数，
       并给在线变体同样的数目。
       在 `ActorCritic.mlp` 的默认学习率（learning rate）上、以及小十倍的学习率上各训练三个种子，后者作为 `lr` 传进 `cartpole_agent`，
       并把曲线与成批循环的曲线比较。
    1. 相继的更新现在来自一个回合的相继状态。
       出了什么问题？回放缓冲区（replay buffer）存储过去的转移，并在从中均匀抽出的小批量（minibatch）上训练。
       它会处理哪些失败？为什么演员的得分函数更新不能简单地
       在回放的转移上训练？
    1. 并行的环境不用回放缓冲区就把数据去相关
       :cite:`Mnih.Badia.Mirza.ea.2016`。让八个 CartPole 环境
       同步步进，并在每一片八个转移上更新，每个环境一个。这修复哪些失败，又留下
       哪些？
   :exlabel:`ex_actor-critic-fully-online`
1. [code] **梯度范数与上限。** ● `policy_step_clip`
   报告的范数是
   $\hat{\mathbf{g}} = \frac{1}{N} \sum_t \hat{A}_t\, \boldsymbol{\psi}_t$
   的范数，其中 $\hat{A}_t$ 是演员的权重，即 `mc_weight` 的归一化蒙特卡洛
   优势和 `td_weight` 的原始 TD 误差，并且
   $\boldsymbol{\psi}_t = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$。
   `runs` 的最后一列对每次更新记录它。
    1. 比较 `runs` 里两个实验臂的中位范数。把这 $N$
       项当作独立同分布的，并证明

       $$\mathbb{E}\big[\|\hat{\mathbf{g}}\|^2\big] = \big\|\mathbb{E}[\hat{A}_t\, \boldsymbol{\psi}_t]\big\|^2 + \frac{1}{N} \Big( \mathbb{E}\big[\|\hat{A}_t\, \boldsymbol{\psi}_t\|^2\big] - \big\|\mathbb{E}[\hat{A}_t\, \boldsymbol{\psi}_t]\big\|^2 \Big).$$

       把权重分成它的信号 $\mathbb{E}[\hat{A}_t \mid s_t, a_t] - \mathbb{E}[\hat{A}_t \mid s_t]$
       和其余部分，并证明只有信号贡献于
       $\mathbb{E}[\hat{A}_t\, \boldsymbol{\psi}_t]$。单位方差权重的一个大的
       剩余部分对范数做什么？
    1. 在智能体 `freeze(0)` 上，用
       `d2l.rollout` 抽 50 个批量、每个八个回合。对每个批量，计算
       TD 误差以及蒙特卡洛优势 `b.reward_to_go(gamma) - ac.value_np(b.obs)` 的
       `grad_vec(ac, b, d2l.standardize(w))` 的范数，
       并在批量内随机置换每个权重向量之后再算一次。
       把两种权重都归一化，去掉 `td_weight` 的原始 TD 误差所携带的尺度
       差别。置换去掉了什么？每个估计器的范数与它
       置换后的版本相比如何？
    1. 修改演员–评论家实验臂，使每个批量记录
       `delta`（在 `td_weight` 里）的标准差，以及这一步造成的
       演员参数变化的范数（在 `train` 里）。在三条规则下训练十个
       种子：按所写的，用 `clip=float('inf')`，以及
       用 `d2l.standardize(delta)` 作为权重。
       比较每条规则下前十次更新和后五十次
       更新上的参数变化，并数到达 475 之后又掉到
       300 的运行均值以下的运行。用记录的标准
       差和 Adam 的逐坐标缩放解释，为什么
       归一化一个朝评论家噪声收缩的权重会在训练后期有害，
       以及在 Adam 下上限改变了什么。
   :exlabel:`ex_actor-critic-gradient-norms`
1. [code] **广义优势估计的偏差。** ● 问题
   :exref:`ex_actor-critic-why-baseline-argument-does` 用评论家的误差
   $e = \hat{V} - V^{\pi}$ 找到了权重 $\delta_t$ 的偏差。这个问题把结果推广到
   每一个 $\lambda$；取会终止的回合，在终止处
   以及终止之后 $e = 0$。
    1. 证明

       $$\hat{A}^{\textrm{GAE}}_t = \sum_{l \geq 0} (\gamma \lambda)^l\, \delta^{\pi}_{t+l} - e(s_t) + (1 - \lambda) \sum_{k \geq 1} \gamma^k \lambda^{k-1}\, e(s_{t+k}),$$

       其中 $\delta^{\pi}$ 是 $V^{\pi}$ 的 TD 误差。用关于
       内部最优的命题得出，梯度估计的
       第 $t$ 步那一项的偏差是
       $\mathbf{b}(\lambda) = (1 - \lambda) \sum_{k \geq 1} \gamma^k \lambda^{k-1}\, \mathbf{c}_k$，
       其中 $\mathbf{c}_k = \mathbb{E}[e(s_{t+k})\, \boldsymbol{\psi}_t]$。
    1. 设对一个固定向量
       $\mathbf{c}_1$ 和某个 $0 \leq q \leq 1$ 有 $\mathbf{c}_k = q^{k-1} \mathbf{c}_1$：动作对更后状态上
       评论家误差的影响按几何衰减。证明
       $\|\mathbf{b}(\lambda)\| / \|\mathbf{b}(0)\| = (1 - \lambda) / (1 - \gamma \lambda q)$，
       并在 $\gamma = 0.99$、
       $q = 1$ 与 $q = 0.9$ 处对 `lams` 里的值求这个比。对冻结策略探针的八个智能体中的每一个，
       把它在每个 $\lambda$ 的偏差除以它在
       $\lambda = 0$ 的偏差，并与预言的比比较。
       哪个 $q$ 拟合？如果一个比超过 $1$，这对
       向量 $\mathbf{c}_k$ 说明什么？
    1. 保持 `freeze(0)` 的策略固定，并只继续拟合它的
       评论家：再跑 50 个批量的评论家通过，不做
       演员的步，并重复探针。随着评论家在固定策略上
       被拟合得更久，相对偏差和
       单次抽取误差最小的那个 $\lambda$ 怎样移动？测得的最优是否移
       向命题对精确
       评论家所预言的 $\lambda = 0$？
   :exlabel:`ex_actor-critic-bias-of-gae`

[讨论](https://d2l.discourse.group/t/36801)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §15.1]{.kicker}

演员–评论家方法与广义优势估计<br>**把 TD 误差当作优势 · 半梯度评论家 · 偏差–方差权衡 · $n$ 步回报 · 广义优势估计的反向扫描**
:::
:::

::: {.slide title="为何要等回合结束才更新？（Why Wait for an Episode to End Before Updating?）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **蒙特卡洛的瓶颈：** 用 $\hat{G}_t - \hat{V}(s_t)$ 加权要等到终止，并在所有剩余的步上积累很高的尾部方差。
- **演员–评论家的综合：** 既然 $\hat{V}(s_{t+1})$ 已经预测 $\hat{G}_{t+1}$，我们用评论家的预测替换抽到的尾部——用年轻评论家的偏差换掉回合余下部分的方差。
:::

::: {.col .fig .big}
@fig:ch15-drl-mc-tail-vs-critic
:::
:::
:::

::: {.slide title="用评论家自举待走回报（Bootstrapping the Reward-to-Go with a Critic）"}
[时序差分优势]{.kicker}

把待走回报的递推 $\hat{G}_t = r_t + \gamma \hat{G}_{t+1}$ 展开一步，并用 $\hat{V}(s_{t+1})$ 替换 $\hat{G}_{t+1}$，就把减去基线的权重 $\hat{G}_t - \hat{V}(s_t)$ 变成**时序差分误差**：

$$\delta_t = r_t + \gamma\, \hat{V}(s_{t+1}) - \hat{V}(s_t)$$

@actor-critic-the-td-error

::: {.d2l-note .rule}
**终止对切断：** 只有 `terminated` 为真时自举才被置零（$\hat{V}(s_{\textrm{term}}) = 0$）；在 500 步时限的 `truncated` 切断处，杆还没有倒下，未来的价值不是零。
:::
:::

::: {.slide title="在 CartPole 上手工追踪一个转移（Tracing One Transition by Hand on CartPole）"}
[具体直觉]{.kicker}

::: {.cols .vc}
::: {.col}
- **校准过的评论家（$\hat{V}(s) = 100$）：** 存活给出 $\delta_t = 1 + 0.99(100) - 100 = 0$；杆倒下（`terminated`）给出 $\delta_t = 1 + 0 - 100 = -99$。
- **刚初始化的评论家（$\hat{V}(s) \approx 0$）：** 存活和倒下产生完全相同的正 TD 误差 $\delta_t \approx +1$，在评论家赶上来之前，演员什么也学不到。
:::

::: {.col .fig .big}
@fig:ch15-drl-cartpole-td-trace
:::
:::
:::

::: {.slide title="精确的评论家给出优势的无偏样本（An Exact Critic Yields an Unbiased Advantage Sample）"}
[理论基础]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\big[\delta_t \mid s_t, a_t\big] = Q^\pi(s_t, a_t) - V^\pi(s_t) = A^\pi(s_t, a_t)$$

- **当前状态的误差消失：** 误差 $e(s_t) = \hat{V}(s_t) - V^\pi(s_t)$ 只依赖于 $s_t$，在策略梯度里平均为零。
- **下一状态的耦合：** 误差 $\gamma e(s_{t+1})$ 通过 $s_{t+1} \sim P(\cdot \mid s_t, a_t)$ 依赖于动作 $a_t$，并使演员的更新产生偏差。
:::

::: {.col .fig}
@fig:ch15-drl-critic-error-decomp
:::
:::
:::

::: {.slide title="评论家里的半梯度策略评估（Semi-Gradient Policy Evaluation in the Critic）"}
[评论家的机制]{.kicker}

::: {.cols .vc}
::: {.col}
$$\Delta w = \alpha\, \delta_t\, \nabla_w \hat{V}_w(s_t)$$

- **抽样的 Bellman 备份：** 把 $\hat{V}_w(s_t)$ 回归向一步目标 $y_t = r_t + \gamma \hat{V}_w(s_{t+1})$。
- **为什么是半梯度？** `td_target` 挡住穿过 $y_t$ 的梯度，因此导数只穿过预测 $\hat{V}_w(s_t)$ 来取。
:::

::: {.col .fig}
@fig:ch15-drl-semi-gradient-stop
:::
:::
:::

::: {.slide title="十状态链上的偏差–方差权衡（Bias–Variance Trade-off on a Ten-State Chain）"}
[闭式分析]{.kicker}

::: {.cols .vc}
::: {.col}
- 考虑一条 10 状态的确定性链（$s \to s+1$，奖励噪声 $\sigma = 0.15$，$\gamma = 0.97$），年轻的评论家有渐缩的误差 $e(s) = 0.5(1 - s/9)^2$。
- $n$ 步目标抽样 $n$ 份奖励，并在状态 $n$ 自举：
  $$\textrm{Bias}(n) = \gamma^n e(n), \quad \textrm{Var}(n) = \sigma^2 \frac{1 - \gamma^{2n}}{1 - \gamma^2}$$
- **内部最优（$n = 4$）：** $\textrm{MSE} = \textrm{Bias}^2 + \textrm{Var}$ 从 $n=1$ 的 $0.17$ 降到 $n=4$ 的 $0.10$，再回到 $n=10$（蒙特卡洛）的 $0.17$。
:::

::: {.col .fig}
![](../img/mdl-rl-td-mc-spectrum.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="一个标量驱动两次参数更新（Two Parameter Updates Driven by One Scalar）"}
[演员–评论家循环]{.kicker}

::: {.cols .vc}
::: {.col}
- 每个转移 $(s_t, a_t, r_t, s_{t+1})$ 产生一个标量 TD 误差 $\delta_t = r_t + \gamma \hat{V}_w(s_{t+1}) - \hat{V}_w(s_t)$，驱动两个网络：
  $$w \leftarrow w + \alpha\, \delta_t\, \nabla_w \hat{V}_w(s_t)$$
  $$\theta \leftarrow \theta + \eta\, \delta_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$
- **两个时间尺度的要求（Konda 与 Tsitsiklis，2000）：** 如果演员比评论家动得更快，它就在爬过时的价值估计；评论家必须更新得更快（每个批量 `critic_steps = 20` 次通过），才能跟上 $V^{\pi_\theta}$。
:::

::: {.col .fig}
![](../img/mdl-rl-actor-critic-loop.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="在 Adam 下给演员梯度加上限（Capping Actor Gradients Under Adam）" only="pytorch"}
[优化机制]{.kicker}

我们在原始（未归一化）的 TD 误差上走演员的步，同时把梯度范数的上限设在 `grad_clip = 0.5`：

@actor-critic-a2c-by-name-1

::: {.d2l-note}
**为什么 Adam 配原始的 $\delta_t$？** 随着评论家收敛，$\textrm{std}(\delta_t)$ 从 $\sim 3.0$ 缩到 $\le 0.1$（大多是评论家的噪声）。因为 Adam 除以平方梯度的一个很长的运行平均（$\beta_2 = 0.999$），缩小的原始 TD 误差自然地把有效步长退火（anneal）大约 $8\times$，靠近上限时如此，而批量标准化的 TD 误差会放大后期的评论家噪声。
:::
:::

::: {.slide title="在 Adam 下给演员梯度加上限（Capping Actor Gradients Under Adam）" only="jax"}
[优化机制]{.kicker}

我们在原始（未归一化）的 TD 误差上走演员的步，同时把梯度范数的上限设在 `grad_clip = 0.5`：

@-actor-critic-a2c-by-name-1[1-16]
:::

::: {.slide title="在 Adam 下给演员梯度加上限（续）（Capping Actor Gradients Under Adam (cont.)）" only="jax"}
[优化机制]{.kicker}

`policy_step_clip` 填充批量，并运行编译后的、带上限的那一步：

@actor-critic-a2c-by-name-1[17-]

::: {.d2l-note}
**为什么 Adam 配原始的 $\delta_t$？** 随着评论家收敛，$\textrm{std}(\delta_t)$ 从 $\sim 3.0$ 缩到 $\le 0.1$（大多是评论家的噪声）。因为 Adam 除以平方梯度的一个很长的运行平均（$\beta_2 = 0.999$），缩小的原始 TD 误差自然地把有效步长退火大约 $8\times$，靠近上限时如此，而批量标准化的 TD 误差会放大后期的评论家噪声。
:::
:::

::: {.slide title="成批的拟合时序差分演员–评论家循环（The Batched Fitted-TD Actor-Critic Loop）"}
[实现]{.kicker}

每次更新收集一次 8 回合的推演，对着重新计算的一步目标把评论家重新拟合 `critic_steps = 20` 次通过（*拟合时序差分*），并走一步带上限的演员步：

@actor-critic-a2c-by-name-5
:::

::: {.slide title="成批演员–评论家里的三个系统设计（Three Systems Choices in Batched Actor-Critic）"}
[设计决定]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 先重新拟合评论家，再计算演员的得分：** `b` 上的 20 次拟合时序差分通过在评估 $\delta_t$ 之前跑完，因此演员的权重少携带一些评论家的误差。
- **2. 每次通过都重新计算目标：** 在 20 步的循环里调用 `b.td_target`，使奖励在每个批量里最多往回传播 20 步。
- **3. 原始的 $\delta_t$ 加梯度上限 $0.5$：** 避免放大后期的评论家噪声，同时在 Adam 下给早期很大的 TD 步加上限。
:::

::: {.col .fig .big}
@fig:ch15-drl-fitted-td-loop
:::
:::
:::

::: {.slide title="CartPole 上的自举权重对蒙特卡洛权重（Bootstrapped vs. Monte Carlo Weights on CartPole）"}
[实验比较]{.kicker}

::: {.cols .vc}
::: {.col}
- 为了单独隔离权重的效果，`mc_weight` 给 REINFORCE 完全相同的 `critic_steps = 20` 次回归和梯度范数上限 `0.5`。
- 在 40 个种子上，**REINFORCE 加基线**在至少 35 个种子上先到达 450 的回报，比一步演员–评论家少用 $15\%$–$35\%$ 的环境步。
- 梯度上限在演员–评论家的更新里有 $20\%$–$40\%$ 被触发（因为早期未归一化的 $\delta_t$），在 REINFORCE 的更新里是 $0\%$。
:::

::: {.col .fig}
@!actor-critic-a2c-by-name-9

@!actor-critic-bootstrapped-and-monte-carlo-weights-on-cartpole-1
:::
:::
:::

::: {.slide title="年轻评论家的偏差为何放慢 CartPole 的早期学习（Why Young-Critic Bias Slows Early CartPole Learning）"}
[诊断分析]{.kicker}

::: {.cols .vc}
::: {.col}
- 在完全相同的轨迹上测量两种权重，确认 TD 误差的方差比蒙特卡洛优势的方差**小 $25\times$ 到 $60\times$**。
- **为什么更低的方差在 CartPole 上并不获胜？** CartPole 的奖励是确定性的每步 $+1$，500 步切断处的自举已经去掉无穷尾部的方差。
- 每个批量八个回合时，蒙特卡洛方差已经可控，而年轻评论家的**偏差**把早期的演员更新指错方向。
:::

::: {.col .fig}
@!actor-critic-why-the-critic-s-moving-target-is-survivable-here-and-fatal-later-1
:::
:::
:::

::: {.slide title="用 $n$ 步回报插值视界（Interpolating Horizons with n-Step Returns）"}
[多步回报]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{G}^{(n)}_t = \sum_{l=0}^{n-1} \gamma^l r_{t+l} + \gamma^n\, \hat{V}(s_{t+n})$$
$$\hat{A}^{\textrm{GAE}}_t = (1 - \lambda) \sum_{n=1}^{\infty} \lambda^{n-1} \big( \hat{G}^{(n)}_t - \hat{V}(s_t) \big)$$

- **端点 $\lambda = 0$：** 全部权重放在 $n = 1$ 上，恢复一步 TD 误差 $\delta_t$。
- **端点 $\lambda \to 1$：** 全部权重放在整个回合的回报上，恢复 $\hat{G}_t - \hat{V}(s_t)$。
:::

::: {.col .fig}
@fig:ch15-drl-gae-mixture
:::
:::
:::

::: {.slide title="把 $\lambda$-回报裂项成 TD 误差（Telescoping the Lambda-Return into TD Errors）"}
[数学推导]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{A}^{\textrm{GAE}}_t = \sum_{l=0}^{\infty} (\gamma\lambda)^l\, \delta_{t+l}$$

- **裂项抵消：** 每一个 $n$ 步优势 $\hat{G}^{(n)}_t - \hat{V}(s_t)$ 坍缩成 $\sum_{l=0}^{n-1} \gamma^l \delta_{t+l}$，中间的 $\pm \gamma^l \hat{V}(s_{t+l})$ 项成对抵消。
- **几何和：** 项 $\gamma^l \delta_{t+l}$ 出现在每一个深度 $n \ge l + 1$ 里，总权重 $(1 - \lambda) \sum_{n > l} \lambda^{n-1} = \lambda^l$。
:::

::: {.col .fig}
@fig:ch15-drl-gae-telescoping
:::
:::
:::

::: {.slide title="两行里的广义优势估计（Generalized Advantage Estimation in Two Lines）"}
[广义优势估计的实现]{.kicker}

因为 $\hat{A}^{\textrm{GAE}}_t = \delta_t + \gamma\lambda\, \hat{A}^{\textrm{GAE}}_{t+1}$，广义优势估计与第 §{num:chap_reinforcement_learning} 章里用于待走回报的 `backward_scan` 相同，作用在 $\delta_t$ 上，折扣因子是 $\gamma\lambda$：

@actor-critic-gae-in-one-old-function-1

@!actor-critic-gae-in-one-old-function-2
:::

::: {.slide title="在短预算的 CartPole 运行上遍历 $\lambda$（Sweeping Lambda on Short-Budget CartPole Runs）" layout="tight"}
[经验遍历]{.kicker}

::: {.cols .vc}
::: {.col}
- 有了广义优势估计，评论家拟合**$\lambda$-回报** $G^\lambda_t = \hat{A}^{\textrm{GAE}}_t + \hat{V}(s_t)$；演员使用标准化的优势。
- 在短预算上（50 次更新、每次 4 个回合、5 个种子），重度自举的估计器（$\lambda = 0$ 和 $\lambda = 0.5$）停在 $150$–$250$ 的中位回报。
- 更长视界的混合（$\lambda \in \{0.9, 0.95, 1.0\}$）到达大约两倍高（中位数大约 $350$–$450$），因为压低年轻评论家的偏差，比多出来的奖励噪声更值。
:::

::: {.col .narrow}
@!actor-critic-measuring-the-dial-2[out=2]
:::
:::

@!actor-critic-measuring-the-dial-2[out=1]
:::

::: {.slide title="在冻结的策略上测量梯度的偏差与方差（Measuring Gradient Bias and Variance at Frozen Policies）"}
[冻结策略的探针]{.kicker}

为了把估计器的质量与训练动态拆开，我们冻结 8 个部分训练过的智能体（在 40 次更新处），各抽 200 个批量、每个 4 个回合，并相对 $\lambda = 1$ 的 200 个批量的均值测量相对的梯度偏差和方差：

@!actor-critic-a-frozen-policy-probe-1

::: {.d2l-note}
在这 8 个冻结的智能体上，把 $\lambda$ 从 $0$ 增到 $1$ 把偏差驱到 $0$，同时把方差增加 $10\times$ 以上（在 $0.95$ 与 $1.0$ 之间最陡，那里 $(\gamma\lambda)^l$ 的半衰期从 $11$ 步跳到 $69$ 步）。总误差 $\textrm{Bias}^2 + \textrm{Var}$ 在 **$\lambda \in [0.9, 0.95]$** 最小。
:::
:::

::: {.slide title="为什么精确的评论家使 $\lambda = 0$ 最优（Why an Exact Critic Makes Lambda = 0 Optimal）"}
[理论与实践]{.kicker}

- **命题（精确的评论家 $\hat{V} = V^\pi$）：** 由马尔可夫性，对所有 $l \ge 1$ 有 $\mathbb{E}[\delta_{t+l} \mid s_t, a_t, \delta_t, \dots, \delta_{t+l-1}] = 0$，因此所有交叉项消失，并且：
  $$\mathbb{E}\big[(\hat{A}^{\textrm{GAE}}_t)^2 \mid s_t, a_t\big] = \sum_{l=0}^{\infty} (\gamma\lambda)^{2l}\, \mathbb{E}\big[\delta_{t+l}^2 \mid s_t, a_t\big]$$
  它在 **$\lambda = 0$** 严格最小。因此一个内部最优（$\lambda \approx 0.95$）*仅仅*因为评论家不完美而存在。

| 估计器结构 | 奖励结构 | 回合视界 | 额外代价 | 典型用途 |
| :--- | :--- | :--- | :--- | :--- |
| **学到的评论家 + 广义优势估计** | 每步都有的稠密奖励 | 长，或持续 | 价值网络 + 评论家偏差 | 机器人、游戏、PPO（§{sec_ppo}） |
| **组基线（GRPO）** | 单独的终止裁决 | 单次完成 | 每个提示 $K$ 次并行推演 | 带验证器的大语言模型（LLM）推理（§{sec_rl_sequences}） |
:::

::: {.slide title="概念检查：TD 误差、广义优势估计的视界与评论家偏差（Concept Check: TD Errors, GAE Horizons, and Critic Bias）"}
[检查你的理解]{.kicker}

算出这三个诊断问题：

1. **有效视界：** 在 $\gamma = 0.99$，广义优势估计的权重 $(\gamma\lambda)^l$ 在多少步 $l$ 之后衰减到 $0.5$，$\lambda = 0.95$ 时与 $\lambda = 1.0$ 时各是多少？
2. **日程的调整：** 在一次长训练的后期，你的评论家 $\hat{V}_w$ 在所有访问过的状态上已经接近精确。你应当把 $\lambda$ 朝 $1$ 增大，还是朝 $0$ 减小？
3. **常数过高估计：** 设在每个非终止状态 $\hat{V}(s) = V^\pi(s) + c$，其中正常数 $c > 0$（终止状态上 $\hat{V} = 0$）。$\delta_t$ 还保持无偏吗？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 半衰期 $l_{1/2} = \ln 2 / (-\ln(\gamma\lambda))$：对 $\lambda = 0.95$（$\gamma\lambda = 0.9405$），**$l_{1/2} \approx 11.3$ 步**；对 $\lambda = 1.0$（$\gamma\lambda = 0.99$），**$l_{1/2} \approx 69.0$ 步**。
2. **把 $\lambda$ 朝 $0$ 减小：** 一旦评论家的偏差消失，未来的 TD 误差 $\delta_{t+l}$（$l \ge 1$）的条件均值为零，只增加方差。
3. **只在非终止的转移上**，那里 $\gamma c - c = (\gamma - 1)c$ 与状态无关；在任何一个有动作可能终止的状态（$e(s') = 0$），$+c$ 使演员*偏向不*终止。
:::
:::

::: {.slide title="小结：TD–蒙特卡洛谱上的优势估计器（Summary: Advantage Estimators Across the TD–MC Spectrum）"}
[要点]{.kicker}

| 估计器 | 优势权重 $\hat{A}_t$ 的公式 | 偏差（当 $\hat{V} \neq V^\pi$） | 单样本方差 | 需要结束的回合吗？ |
| :--- | :--- | :--- | :--- | :--- |
| **一步 TD（$\lambda = 0$）** | $\delta_t = r_t + \gamma \hat{V}(s_{t+1}) - \hat{V}(s_t)$ | **最高**（$\gamma \mathbb{E}[e(s_{t+1})]$） | **最低**（$1$ 个转移） | **否**（完全在线 / 1 步） |
| **$n$ 步回报** | $\sum_{l=0}^{n-1} \gamma^l r_{t+l} + \gamma^n \hat{V}(s_{t+n}) - \hat{V}(s_t)$ | 按 $\gamma^n \mathbb{E}[e(s_{t+n})]$ 衰减 | 随视界 $n$ 增长 | **否**（$n$ 步前瞻） |
| **广义优势估计（$\lambda \in (0, 1)$）** | $\sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}$（`backward_scan`） | 可用 $1 - \lambda$ 调节 | 在 $\lambda \approx 0.95$ 平衡 | 段的切断 + 自举 |
| **蒙特卡洛（$\lambda = 1$）** | $\hat{G}_t - \hat{V}(s_t) = \sum_{l=0}^{T-t-1} \gamma^l r_{t+l} - \hat{V}(s_t)$ | **零**（精确的基线） | **最高**（整段尾部和） | **是**（或切断） |
:::
