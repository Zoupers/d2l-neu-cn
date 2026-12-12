# 离线强化学习（Offline Reinforcement Learning）
:label:`sec_offline`

本章到目前为止的每一种方法都可以去试。当 Q 学习（Q-learning）高估了某个动作（action）时，智能体（agent）最终会采取它，看到发生了什么，并修正自己的表；:numref:`sec_model_based` 的规划器（planner）只在自己的回合（episode）到过的状态（state）附近信任学到的模型（model），需要时再收集更多回合。现在假设不再有回合。一家医院有多年的治疗记录，但不会在病人身上做实验。一家公司有去年部署的推荐系统的日志。一个机器人实验室有数小时的遥操作演示。能否仅从这样一份固定记录中学到策略（policy），它又能有多好？

记录由某个*行为策略*（behavior policy）$\pi_e$ 收集，而 Q 学习的目标（target）并不依赖于是谁选择了动作，因此我们可以在记录下来的转移（transition）上运行 Q 学习。困难随之而来。要想做得比行为策略更好，学到的策略必须偏好行为策略很少采取的那些动作，而这些动作的价值（value）所依靠的样本最少。目标里的最大值挑出最大的估计，最大的估计往往是最走运的那些，而且再也没有新的试验会去检验它们。称为*悲观*（pessimism）的补救办法，按一份估计所依靠的数据有多么少来不信任它。它是 :numref:`sec_exploration` 里驱动探索（exploration）的那种乐观的镜像。

我们在 :numref:`sec_valueiter` 的滑湖上工作，那里精确最优是已知的，因此学到的表所预测的每一个价值都可以对照真相来检查。我们先问哪些更新规则根本能使用另一策略的数据。然后从两份固定日志中学习，度量预测超出任何策略所能获得的程度，并看悲观修补了什么、在什么时候并不必要。

```{.python .input #offline-rl-which-data-may-drive-which-update}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #offline-rl-which-data-may-drive-which-update}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #offline-rl-offline-reinforcement-learning-1}
%%tab pytorch, jax
import gymnasium as gym
```

## 从固定记录中学习（Learning from a Fixed Record）

### 能使用另一策略之数据的目标（Targets That Can Use Another Policy's Data）

前两章的更新规则分成两族。策略梯度（policy gradient）是对当前策略自身轨迹（trajectory）的期望，因此来自另一策略的样本估计的是另一个量。REINFORCE 和演员–评论家（actor-critic）因此是*同策略*（on-policy）的，而近端策略优化（proximal policy optimization, PPO）只是用比率校正每个动作的概率，才把一个批量（batch）拉长到几个轮（epoch）。Q 学习的目标 $r + \gamma \max_{a'} \hat{Q}(s', a')$ 依赖于环境对 $(s, a)$ 的响应，而不依赖于选择 $a$ 的策略。由更早的策略、另一个智能体或一份固定日志收集的转移，因此是同一次备份（backup）的有效样本，Q 学习是*异策略*（off-policy）的。:numref:`fig_rl_data_rules` 把使用数据的三种方式并排放在一起。

![三种数据体制。（a）同策略：每一批量都来自当前策略，更新之后就过时了；PPO 的比率允许再用几个轮。（b）异策略：缓冲区（buffer）保留更早的转移，因为 Bellman 目标并不依赖于收集它们的策略。（c）离线：一份固定的数据集（dataset）被反复扫描，没有任何新的转移去检验部署的策略所选择的动作。](../img/mdl-rl-data-rules.svg)
:label:`fig_rl_data_rules`

SARSA 是 :numref:`sec_qlearning` 里 Q 学习的同策略近亲，它在 $s'$ 处自举（bootstrap）的是行为策略实际采取的动作 $a'$，而不是最好的那个。我们重述 :numref:`sec_qlearning` 里它的时序差分（temporal-difference）误差：

$$\delta_{\textrm{SARSA}} = r + \gamma\, Q(s', a') - Q(s, a).$$
:eqlabel:`eq_sarsa`

对 $a' \sim \pi_e(\cdot \mid s')$ 取平均后，这个目标是 $\pi_e$ 的 Bellman 期望备份，因此 SARSA 学到的是 $Q^{\pi_e}$，也就是收集数据的那条策略的价值。别人的日志只能教给 SARSA 关于那个人自己的事。Q 学习从任何日志学到 $Q^*$，:numref:`sec_qlearning` 的习题 :exref:`ex_qlearning-cliff-walking` 在悬崖上把二者并排展示。

异策略并不意味着任何数据都可以。Q 学习的表里一项有多好，只取决于它背后的转移，因此贪心（greedy）策略在它到达的每一个状态上所选择的那些对，必须被试过，而且试得足够多次才能估出来。这个要求称为*覆盖条件*（coverage condition）。在线时，智能体靠走向估计不确定的地方来修补糟糕的覆盖。在*离线强化学习*中，智能体收到一份固定的数据集，此外什么也没有 :cite:`Levine.Kumar.Tucker.ea.2020`，因此日志的覆盖就是全部。

### 滑湖的两份日志（Two Logs of the Slippery Lake）

滑湖有 16 个格子和 4 个动作。11 个格子既不是洞也不是目标，因此智能体可以在 44 个状态–动作对（state-action pair）上行动，而且每一步有三分之二的时候会向侧面滑。实验者知道湖的转移表，并把它读进一个 `d2l.TabularMDP`，也就是 :numref:`sec_mdp` 的数组 $P(s' \mid s, a)$ 与 $r(s, a)$；下面的学习器永远看不到它。每种日志我们抽取 40 份：

```{.python .input #offline-rl-sarsa-one-symbol-the-opposite-rule-1}
%%tab pytorch, jax
gamma, num_datasets = 0.95, 40      # discount; logs of each kind
env = gym.make('FrozenLake-v1', is_slippery=True)
mdp = d2l.TabularMDP.from_gym(env, gamma)
```

:numref:`sec_valueiter` 在真实模型上的价值迭代（value iteration）给出标尺：没有任何策略能从起始格获得比 $V^*(s_0)$ 更多。`greedy` 把一张动作价值的表变成它的贪心策略，写成一张动作概率的表，并把平局均分，正如 `d2l.epsilon_greedy` 所做的那样；一条把每个平局都送给第一个动作的规则，会从每一行零出发向左走。`mdp.policy_value` 精确地评估这样一张表，办法是求解 :numref:`sec_valueiter` 的线性 Bellman 方程 $V^\pi = (I - \gamma P_\pi)^{-1} r_\pi$。下面一个策略所*获得*的每一个价值都这样计算，不用展开。

```{.python .input #offline-rl-the-experiment-with-a-behavior-cloning-bar-3}
%%tab pytorch, jax
V_star = d2l.value_iteration(mdp, num_iters=1000)[-1]
Q_star = mdp.backup(V_star)

def greedy(Q):
    """The greedy policy of Q as a table of probabilities, ties split
    evenly, the rule of d2l.epsilon_greedy."""
    best = Q == Q.max(axis=1, keepdims=True)
    return best / best.sum(axis=1, keepdims=True)

print(f'V*(s0) = {V_star[0]:.3f}')
```

第一种日志来自一个完全没有能力的智能体：500 个回合的均匀随机动作。它到处都试每个动作，但很少到达目标。第二种来自一个能干但不完美的操作者（operator）：在 $Q^*$ 上以 $\epsilon = 0.2$ 做 100 个回合的 $\epsilon$-贪心动作，因此操作者以概率 $0.8 + 0.2/4 = 0.85$ 采取最好的动作，否则随机取一个。我们称它为*窄*日志（narrow log），因为它把样本集中在操作者的选择上。`make_log` 用 `d2l.rollout` 收集一份日志，后者把一条策略跑完完整的回合，并把转移作为带有字段 `obs`、`act`、`rew`、`next_obs` 和 `term` 的 `d2l.Batch` 返回；随机种子（seed）固定这份日志。`count` 统计 $n(s, a)$，即日志试过每一对的次数。`logs` 的每一项还带着行为的动作概率表，以便我们评估行为本身：

```{.python .input #offline-rl-distribution-shift-measured}
%%tab pytorch, jax
def make_log(env, behavior, num_episodes, seed):
    """A fixed log: complete episodes of behavior(obs, rng), seeded."""
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    return d2l.rollout(env, behavior, num_episodes, rng)

def count(batch, shape=(16, 4)):
    """n(s, a): how often the log tried each state-action pair."""
    n = np.zeros(shape)
    np.add.at(n, (batch.obs, batch.act), 1)
    return n

def uniform(s, rng):
    return int(rng.integers(4))

def expert_eps(s, rng):          # the operator: epsilon-greedy on Q*, 0.2
    return d2l.epsilon_greedy(Q_star[s], 0.2, rng)

logs = {'uniform': (uniform, np.full((16, 4), 1 / 4), 500),
        'narrow': (expert_eps, 0.8 * greedy(Q_star) + 0.2 / 4, 100)}
live = np.isin(env.unwrapped.desc.flatten(), [b'S', b'F'])  # 11 cells
for name, (behavior, pi_e, num_episodes) in logs.items():
    batch = make_log(env, behavior, num_episodes, seed=0)
    n = count(batch)[live]
    print(f'{name:>7}: {len(batch):,} transitions, {(n > 0).sum()}/{n.size} '
          f'pairs tried, median support {np.median(n):.0f}; '
          f'behavior earns {mdp.policy_value(pi_e)[0]:.3f}')
```

随机智能体从起始格获得 $0.008$，大约是最优 $0.180$ 的二十分之一，但它的 500 个回合试过每一个可行动的（live）对，典型的一对大约四十次。操作者获得 $0.087$，大约是最优的一半，日志却只有一半那么长。它把样本堆到自己的选择上，留下两对没试，并且典型的一对只有八个样本。覆盖与能力朝相反的方向拉，两份日志坐在两端。

### 相对于精确最优的分布偏移（Distribution Shift against the Exact Optimum）

Q 学习在日志上运行，正如它在环境上运行。`offline_q_sweeps` 打乱记录下来的转移，用 :numref:`sec_qlearning` 的更新以及 `d2l.q_learning` 里衰减的步长 $1/(1 + 0.1\, n)$，其中 $n$ 计的是这一对到目前为止的更新次数，并把这件事重复 200 次扫描（sweep）：

```{.python .input #offline-rl-the-experiment-with-a-behavior-cloning-bar-1}
%%tab pytorch, jax
def offline_q_sweeps(batch, gamma, num_sweeps=200, shape=(16, 4), seed=0):
    """The Q-learning loop of d2l.q_learning, step 1 / (1 + 0.1 n(s, a)),
    swept over the fixed log in a fresh random order each time."""
    Q, visits = np.zeros(shape), np.zeros(shape)
    rng = np.random.default_rng(seed)
    for _ in range(num_sweeps):
        for i in rng.permutation(len(batch)):
            s, a, s2 = batch.obs[i], batch.act[i], batch.next_obs[i]
            visits[s, a] += 1
            Q[s, a] += (batch.rew[i] + gamma * (1 - batch.term[i])
                        * Q[s2].max() - Q[s, a]) / (1 + 0.1 * visits[s, a])
    return Q
```

每一次扫描都重访同样的转移，因此表停在一个只依赖于日志的不动点（fixed point）上。把日志计成一个估计的模型：$\hat{P}(s' \mid s, a)$ 是 $(s, a)$ 的那些尝试中落到 $s'$ 的比例，$\hat{r}(s, a)$ 是它们的平均奖励（reward）。这个不动点是这个*经验马尔可夫决策过程*（empirical MDP）的最优动作价值表，也就是 :numref:`sec_qlearning` 的确定性等价（certainty-equivalent）表。`offline_q` 直接算出它，办法是在计出来的模型上做价值迭代。它的参数 `kappa` 是每一次备份内部减去的、按对计算的惩罚，在我们下面转到悲观之前保持为零。未试过的一对有一行零，因此它通向无处，也不值什么。在零处裁剪（clip）——因为奖励从不为负，这个湖上任何策略所能有的最小值——使惩罚不能把价值压到它下面。`kappa` 为正时，函数还对未试过的一对收取无穷惩罚，但裁剪把它送回同样的零这个下限（floor），因此悲观把未试过的对留在朴素表已经放它们的地方：

```{.python .input #offline-rl-distribution-shift-against-the-exact-optimum-1}
%%tab pytorch, jax
def offline_q(batch, gamma, kappa=0.0, num_iters=500, shape=(16, 4)):
    """Where offline Q-learning with decaying steps converges: value
    iteration on the log's empirical MDP. kappa > 0 subtracts
    kappa / sqrt(n(s, a)) inside every backup, distrusts untried pairs
    entirely, and clips at zero, the floor this environment guarantees."""
    n = count(batch, shape)
    P, r = np.zeros(shape + shape[:1]), np.zeros(shape)
    np.add.at(P, (batch.obs, batch.act, batch.next_obs), 1)
    np.add.at(r, (batch.obs, batch.act), batch.rew)
    m = np.maximum(n, 1)                         # untried: rows of zeros
    mdp_hat = d2l.TabularMDP(P / m[..., None], r / m, gamma)
    penalty = np.where(n > 0, kappa / np.sqrt(m),
                       np.inf if kappa > 0 else 0.0)
    Q = np.zeros(shape)
    for _ in range(num_iters):
        Q = np.maximum(mdp_hat.backup(Q.max(axis=1)) - penalty, 0.0)
    return Q
```

循环与直接解一致吗？我们在第一份均匀日志上把二者都跑一遍：

```{.python .input #offline-rl-distribution-shift-against-the-exact-optimum-2}
%%tab pytorch, jax
batch = make_log(env, uniform, 500, seed=0)
Q_loop, Q_solve = offline_q_sweeps(batch, gamma), offline_q(batch, gamma)
print(f'largest difference between the two tables: '
      f'{np.abs(Q_loop - Q_solve).max():.3f}')
print(f'their greedy policies earn {mdp.policy_value(greedy(Q_loop))[0]:.3f}'
      f' and {mdp.policy_value(greedy(Q_solve))[0]:.3f}')
```

两张表的每一项相差都不到百分之一，它们的贪心策略获得的也一样。循环每份日志要几秒，直接解只要几毫秒，因此下面的实验调用 `offline_q`。习题 :exref:`ex_offline-rl-dataset-size` 问表的剩余误差如何随日志的大小缩小。

第二个学习器是 :numref:`sec_imitation` 的行为克隆（behavior cloning），它拟合收集日志的那条策略。在一张表上，交叉熵（cross-entropy）训练恢复日志在每个状态上的动作频率，因此 `clone_policy` 把它们数出来，并在日志从未访问的状态上均匀地行动。克隆预测的是日志所达到的，即它那些回合的平均折扣回报（discounted return）：

```{.python .input #offline-rl-the-experiment-with-a-behavior-cloning-bar-2}
%%tab pytorch, jax
def clone_policy(batch, shape=(16, 4)):
    """Behavior cloning on a table: the log's empirical action
    distribution, uniform wherever the log is silent."""
    n = count(batch, shape)
    total = n.sum(axis=1, keepdims=True)
    return np.where(total > 0, n / np.maximum(total, 1), 1 / shape[1])
```

在每种的 40 份日志上，我们拟合没有惩罚的朴素（naive）表和克隆，并记录每一个在起始格预测什么、它的策略在那里获得什么。`fit_and_score` 对表做这件事，惩罚 `kappa` 任意，`Batch` 的方法 `episode_returns` 给出每一个记录回合的折扣回报，也就是克隆的预测：

```{.python .input #offline-rl-the-experiment-with-a-behavior-cloning-bar-4}
%%tab pytorch, jax
def fit_and_score(batches, kappa=0.0):
    """Per log: the table's own prediction max_a Q(s0, a) and the exact
    value of its greedy policy."""
    fits = [offline_q(batch, gamma, kappa) for batch in batches]
    return (np.array([Q[0].max() for Q in fits]),
            np.array([mdp.policy_value(greedy(Q))[0] for Q in fits]))

datasets, pred, value = {}, {}, {}   # predicted and earned values
for name, (behavior, _, num_episodes) in logs.items():
    datasets[name] = [make_log(env, behavior, num_episodes, seed)
                      for seed in range(num_datasets)]
    pred[name, 'naive'], value[name, 'naive'] = fit_and_score(datasets[name])
    pred[name, 'clone'] = np.array(
        [batch.episode_returns(gamma).mean() for batch in datasets[name]])
    value[name, 'clone'] = np.array(
        [mdp.policy_value(clone_policy(batch))[0]
         for batch in datasets[name]])
```

`summary` 打印 40 份日志上的中位数，以及有多少份日志上预测超过最优、超过该策略自己的精确价值；`tally` 计有多少份日志上一个学习器的策略比另一个获得更多、更少或相同：

```{.python .input #offline-rl-the-experiment-with-a-behavior-cloning-bar-5}
%%tab pytorch, jax
def summary(pred, value, v_star):
    """Medians; on how many logs the prediction exceeds V*(s0) and the
    exact value of the learner's own policy."""
    return (f'predicts {np.median(pred):.2f}, earns '
            f'{np.median(value):.2f}; above V* on {(pred > v_star).sum():2d}'
            f', above own value on {(pred > value + 1e-9).sum():2d}')

def tally(value, other):
    """On how many logs value is higher, lower, equal to other."""
    diff = value - other
    return (diff > 1e-9).sum(), (diff < -1e-9).sum(), (abs(diff) <= 1e-9).sum()

for name in logs:
    for arm in ['clone', 'naive']:
        print(f'{name:>7} {arm}: ' + summary(pred[name, arm],
                                             value[name, arm], V_star[0]))
    wins = tally(value[name, 'naive'], value[name, 'clone'])[0]
    print(f'{"":>7} the naive table beats the clone on {wins} of '
          f'{num_datasets} logs')
```

在均匀日志上，朴素表在 40 份中的 36 份上预测得比它自己的策略所获得的更多，并在 28 份上超过任何策略所能获得的；中位预测大约是 $0.20$，高于最优 $0.18$。在窄日志上缺口更宽：预测在 40 份中的 39 份上超过 $V^*$，中位数为 $0.25$，而策略只获得大约 $0.1$。把学习器的预测与它的策略所获得的相比较，是离线强化学习的标准诊断，而用深度网络（deep network）时这个缺口可以大得多 :cite:`Fujimoto.Meger.Precup.2019`。

虚高的预测从何而来？我们取第一份窄日志，把每一个试过的可行动对画在它的支持量（support）$n(s, a)$ 上，对照朴素表的误差 $\hat{Q}(s, a) - Q^*(s, a)$，并标出贪心策略在每一格选取的那一对（两个动作平局时，`argmax` 标第一个，而 `greedy` 把平局拆开；这些日志上选取之间的平局很少）：

```{.python .input #offline-rl-the-experiment-with-a-behavior-cloning-bar-6}
%%tab pytorch, jax
batch = datasets['narrow'][0]
n, Q = count(batch), offline_q(batch, gamma)
err, tried = Q - Q_star, live[:, None] & (n > 0)
cells = np.flatnonzero(live)
picks = Q[cells].argmax(axis=1)
print('picks with n <= 5: ' + ', '.join(
    f'cell {s} (n = {n[s, a]:.0f}, {err[s, a]:+.2f})'
    for s, a in zip(cells, picks) if n[s, a] <= 5))
d2l.plot([n[tried], n[cells, picks]], [err[tried], err[cells, picks]],
         xlabel='samples of the pair in the log, n(s, a)',
         ylabel='error of the naive table', legend=['pair', 'greedy pick'],
         xscale='log', fmts=('C0o', 'C1^'), figsize=(5, 3.5))
```

样本多于二十的每一对都向上偏，大约 $0.05$ 到 $0.15$。它们自己的转移估得很好，但它们的目标从后面格子的价值自举，而那些价值带着它们之后的格子的误差，每一次后面的备份里的最大值都把误差向上倾斜。大约十个样本以下，误差向两个方向散开，从 $-0.15$ 到 $+0.26$，而贪心策略那些支持很薄的选取包含图中最大的两个误差：两个选取依靠两个样本，一个依靠五个，其中两个被高估了 $0.26$ 和 $0.20$，比最优本身还多。一份日志可能是巧合，因此我们把全部 40 份窄日志上的选取合在一起，并把依靠一到五个样本的选取与所有支持这么少的对相比较：

```{.python .input #offline-rl-distribution-shift-against-the-exact-optimum-3}
%%tab pytorch, jax
pick_n, pick_err, all_n, all_err = [], [], [], []
for batch in datasets['narrow']:
    n, Q = count(batch), offline_q(batch, gamma)
    picks = Q[cells].argmax(axis=1)
    pick_n.append(n[cells, picks])
    pick_err.append((Q - Q_star)[cells, picks])
    all_n.append(n[live].ravel())
    all_err.append((Q - Q_star)[live].ravel())
pick_n, pick_err, all_n, all_err = map(
    np.concatenate, (pick_n, pick_err, all_n, all_err))
thin, thin_all = (pick_n >= 1) & (pick_n <= 5), (all_n >= 1) & (all_n <= 5)
print(f'greedy picks resting on 1 to 5 samples: {thin.mean():.0%} of picks')
print(f'their median error {np.median(pick_err[thin]):+.2f}; all pairs '
      f'with 1 to 5 samples {np.median(all_err[thin_all]):+.2f}')
```

贪心策略的选取大约有四分之一依靠五个或更少的样本，而这些选取被高估大约 $0.2$，是支持这么少的对的典型误差的两到三倍。最大值并不是随机地挑选薄的对。它挑选误差碰巧为正的那些薄的对，也就是 :numref:`subsec_dqn-max-bias` 的最大化偏差（maximization bias），而下一次备份把它们虚高的价值传给它们前面的格子。日志所含的动作与学到的策略所采取的动作之间由此产生的不匹配，称为*分布偏移*（distribution shift）。在线时它会自己纠正：智能体会采取被高估的动作，收集把价值拉下来的转移，然后继续。离线时日志永不改变，因此误差留下来。

### 克隆与拼接（The Clone and Stitching）

克隆近乎校准（calibrated）。它的预测是日志自己的平均回报，是行为价值的无偏（unbiased）估计，克隆的价值与之靠得很近；预测在大约一半的日志上高于克隆的价值，在其余的上低于它。在均匀日志上，同一个性质正是它的弱点：它复现一次随机游走（random walk），获得 $0.01$。

朴素表在全部 40 份均匀日志上打败克隆，并获得大约 $0.14$，是最优的四分之三，而数据的收集者只获得 $0.008$。原因是按转移的备份。假设一个随机回合到达格子 10 然后掉进洞里，而另一个经由不同路线到达格子 10 并滑向目标（:numref:`fig_rl_stitching`）。备份用第二个回合的后继来给格子 10 计价，并把那个价值沿第一个回合的路线传回去，组成一条没有任何单个回合走过的路径。这种组合称为*拼接*（stitching），它让离线 Q 学习能够改进收集其数据的那条策略。在窄日志上，克隆变成一条强的基线（baseline）：它复制一个获得 $0.087$ 的操作者，自己获得大约 $0.09$，而朴素表被它那些支持很薄的选取误导，只在 40 份中的 27 份上打败它。

![湖上的拼接。（a）两个记录下来的回合经过格子 10（描了边）。第一个（蓝色）沿左边缘下来，结束于洞 11；第二个（橙色）沿顶行过来，并继续走向目标。（b）按转移的备份把第一个回合的路线接到第二个回合的后继上，这是一条没有任何记录回合走过的路径。](../img/mdl-rl-stitching.svg)
:label:`fig_rl_stitching`

## 悲观（Pessimism）

### 手算的两臂赌博机（A Two-Armed Bandit by Hand）

在改动湖上的学习器之前，我们取最小的情形。一份两臂赌博机（two-armed bandit）的离线日志含有臂（arm）1 的 100 次拉动，它总是付出 $1/2$，以及臂 2 的一次拉动，它以概率 $1/4$ 付出 $1$，否则付出 $0$。假设那一次拉动付出了 $1$，这在四次里发生一次。经验均值最好的臂于是是臂 2，$1$ 对 $0.5$，而选择它平均获得 $0.25$。

*下置信界*（lower confidence bound）从每个经验均值 $\hat{r}(a)$ 中减去一个随该臂的计数 $n(a)$ 缩小的半径。奖励在 $[0, 1]$ 中时，Hoeffding 不等式（Hoeffding's inequality）给出半径

$$b(a) = \sqrt{\frac{\log(2K/q)}{2\, n(a)}}$$

其中 $K$ 是臂数，$q$ 是失败概率：以至少 $1 - q$ 的概率，每一臂的真实均值都落在其经验均值的 $b(a)$ 之内。取 $K = 2$、$q = 0.1$，则 $b(1) = \sqrt{\log 40 / 200} \approx 0.136$，$b(2) = \sqrt{\log 40 / 2} \approx 1.358$。下界对臂 1 是 $0.5 - 0.136 = 0.364$，对臂 2 是 $1 - 1.358 = -0.358$，因此这条规则选取臂 1 :cite:`Rashidinejad.Zhu.Ma.ea.2021`。对那一次拉动可能付出的结果取平均，经验最好的臂获得 $\frac34 \cdot 0.5 + \frac14 \cdot 0.25 \approx 0.44$，而下界规则每次都获得 $0.5$。

悲观有代价。若臂 2 平均付出 $0.7$，且它的经验均值是 $0.7$，这条规则会一直拒绝它，直到 $0.7 - \sqrt{\log 40 / (2 n_2)}$ 超过 $0.364$，这第一次发生在 $n_2 = 17$ 次拉动。悲观的学习器放弃好的动作，直到数据为它们作保。

### 写成一行的惩罚（The Penalty as One Line）

湖上的学习器得到同样的处理。朴素表的每一项对 $n(s, a)$ 个有噪声的目标取平均，因此它的采样误差像 $1/\sqrt{n(s, a)}$ 那样缩小。当 $\kappa > 0$ 时，`offline_q` 在每一次备份内部减去 $\kappa/\sqrt{n(s, a)}$，并把结果在零处裁剪，

$$Q(s, a) \leftarrow \max\Big( \hat{r}(s, a) + \gamma \sum_{s'} \hat{P}(s' \mid s, a) \max_{a'} Q(s', a') - \frac{\kappa}{\sqrt{n(s, a)}},\ 0 \Big).$$
:eqlabel:`eq_offline_pessimistic`

更新就是朴素的那个；唯一的差别是惩罚，它在日志最薄的地方最大。从未试过的一对停在零这个下限上，有没有惩罚都一样。这个形式是悲观价值迭代（pessimistic value iteration）的表格式版本 :cite:`Jin.Yang.Wang.2021`。这里 $\kappa$ 是一个自由的尺度，而不是 Hoeffding 不等式里的那个常数，因为一对的目标从同样的估计后继自举，并不独立。

这个惩罚映照 :numref:`sec_exploration` 的上置信界（upper confidence bound）规则的奖金，那条规则选取 $\hat{\mu}(a) + \kappa\sqrt{\log t / n(a)}$ 最大的臂。两项都像 $1/\sqrt{n}$ 那样缩小；它们的符号不同，是因为反馈不同。在线时，一份乐观的估计把智能体送去试那个动作，试验纠正估计。离线时不可能有试验，因此同样的不确定性被减去，一个动作只有在数据支持它时才被选中。

### 窄数据与均匀数据（Narrow Data and Uniform Data）

现在我们在同样的 80 份日志上重跑 `offline_q`，即 $\kappa = 0.1$ 的备份 :eqref:`eq_offline_pessimistic`：

```{.python .input #offline-rl-kappa-over-root-n}
%%tab pytorch, jax
kappa = 0.1
for name in logs:
    pred[name, kappa], value[name, kappa] = fit_and_score(datasets[name],
                                                          kappa)
    print(f'{name:>7} kappa {kappa}: ' + summary(
        pred[name, kappa], value[name, kappa], V_star[0]))
    better, worse, tied = tally(value[name, kappa], value[name, 'naive'])
    print(f'{"":>7} against naive: better on {better}, worse on {worse}, '
          f'tied on {tied}; beats the clone on '
          f'{tally(value[name, kappa], value[name, "clone"])[0]}')
```

在窄日志上，悲观做到了赌博机所许诺的。预测从 $0.25$ 降到大约 $0.13$，只在 4 份日志上超过最优。策略在 40 份中的 29 份上比朴素表获得更多，只在 1 份上更少，中位数大约 $0.14$，并且在 40 份中的 39 份上打败克隆。

在均匀日志上，同样的惩罚去掉了高估，没有任何预测高于最优，但它在 40 份中的 28 份上降低回报，在 4 份上提高。每个动作都被试了几十次，没什么走运的估计需要防备，而一个随对而变的惩罚只会改变哪个支持充分的动作看起来最好。悲观离线学习的理论说明何时该期待哪一种结果：下置信学习器的保证需要日志覆盖*最优*策略的那些对，而不是每一对 :cite:`Rashidinejad.Zhu.Ma.ea.2021`。窄日志把最优策略的选择盖得很厚，其余的盖得很薄，这正是悲观有帮助的地方；均匀日志覆盖一切，朴素表不需要保护。

### 选择惩罚（Choosing the Penalty）

$\kappa$ 该有多大？更大的值让表更谨慎，我们在同样的日志上试 $\kappa = 0.3$：

```{.python .input #offline-rl-choosing-the-penalty}
%%tab pytorch, jax
kappa = 0.3
for name in logs:
    p, v = fit_and_score(datasets[name], kappa)
    better, worse, _ = tally(v, value[name, 'naive'])
    print(f'{name:>7} kappa {kappa}: predicts {np.median(p):.2f}, earns '
          f'{np.median(v):.2f}; against naive better on {better}, '
          f'worse on {worse}')
```

在 $\kappa = 0.3$ 时，起始价值在几乎每一份日志上都被压到零，策略在 40 份窄日志中的 36 份上、以及全部 40 份均匀日志上输给朴素表。原因是惩罚在每一次备份上都收取，而价值是一条路径上的折扣和。沿一条各对大约有 $n$ 个样本的路径，罚项（charge）加起来至多大约是 $\kappa / (\sqrt{n}\,(1 - \gamma))$，在 $\gamma = 0.95$ 时是每步罚项的二十倍；回合在目标或洞里结束，因此沿一条路径实际收到的罚项更少。即便这个界，一旦路径上每一对都有超过一千个样本，在 $\kappa = 0.3$ 时也仍低于 $V^*(s_0) = 0.18$，而 100 个回合的日志在起始格有几百个样本，再往前就少得多。来自同一操作者的五倍数据使每步罚项按 $\sqrt{5}$ 缩小。最优路径上的大多数对于是有几百个样本，还不到界所要求的一千，而如习题 :exref:`ex_offline-rl-how-much-pessimism` 所示，$\kappa = 0.3$ 在那里几乎无害：实际收到的罚项已经足够小。惩罚必须与数据的多少相配，因此选择 $\kappa$ 是一个模型选择（model selection）问题。

### 校准与模型选择（Calibration and Model Selection）

上面每一次比较都用了实验者对湖的精确模型，而任何离线部署（deployment）都没有它。一次部署有的是日志，并且必须仅从那份日志估计一条候选策略会做得如何，对 $\kappa$ 的每一个值或每一张学到的表都如此。一个估计器用候选策略与行为策略下每个动作的概率比，给记录的回合重新加权。它的权重是这些比率在一个回合上的乘积，也就是 :numref:`sec_ppo` 里方差随视界（horizon）增长的那个乘积，而对一条贪心候选，大多数回合的权重为零。另一个在日志留出（held-out）部分的经验 MDP 里评估候选，这只在那一部分覆盖候选的选择时才可靠。校准可以部分地检查：一张表若预测得比它自己日志里最好的折扣回报还多，就可疑。在这个湖上这项检查从不触发：每一份日志的最好回合回报大约 $0.5$ 或更多，高于本节的每一个预测。习题 :exref:`ex_offline-rl-what-you-cannot-measure` 在均匀日志上把两个估计器都试一遍。

## 表之外（Beyond the Table）

### 约束策略或价值（Constraining the Policy or the Values）

有了连续的状态和动作就没有计数，但本节的两种回应仍在：让策略靠近日志所支持的动作，或者把日志所不支持的动作的价值往下推。第一种是 :numref:`sec_regularized` 的 KL 正则化的目标，以行为策略为参考（reference）。在每个状态，策略最大化

$$\mathbb{E}_{a \sim \pi(\cdot \mid s)}\big[\hat{Q}(s, a)\big] - \beta\, D_{\textrm{KL}}\big(\pi(\cdot \mid s) \,\Vert\, \pi_e(\cdot \mid s)\big),$$

而日志从未采取的动作带有无穷惩罚。实践中 $\pi_e$ 未知，由日志代替。例如 TD3+BC 在演员（actor）的目标上加上策略的动作与记录动作之间的平方距离 :cite:`Fujimoto.Gu.2021`。除去一个常数，平方距离是以策略动作为中心的高斯（Gaussian）下记录动作的负对数似然（negative log-likelihood），因此这一项是另一个方向上的散度（divergence）的样本估计，$D_{\textrm{KL}}(\pi_e \Vert \pi)$。直接偏好优化（direct preference optimization, DPO）收束下一节，它在同样的约束下，从一份固定的、成对回复之间的偏好（preference）数据集学习，参考策略扮演 $\pi_e$ 的角色。

第二种回应把需要计数的 $\kappa/\sqrt{n}$ 换成只需要网络输出的惩罚。保守 Q 学习（conservative Q-learning, CQL）在时序差分损失上加一项，降低一个记录状态上所有动作的价值，并提高记录动作的价值；动作为离散时，这一项是 $\alpha_{\textrm{c}}\big(\log\sum_{a'} e^{Q(s, a')} - Q(s, a)\big)$ :cite:`Kumar.Zhou.Tucker.ea.2020`。这一项的前半是动作上的软最大值（soft maximum），因此它的梯度按 softmax 权重成比例地降低每一个价值：看起来最好的动作降得最多，无论日志是否支持它们，只有记录的动作被提高（:numref:`fig_rl_cql_push_pull`）。:numref:`tab_rl_offline_families` 把两族与本节用计数所做的事对照。

![一个记录状态上的保守惩罚，六个动作中日志持有 $a_3$。（a）惩罚是价值的软最大值 $\log\sum_{a'} e^{Q(s, a')}$（虚线）与记录动作的价值之间的缺口。（b）在惩罚上做一步大小为一的梯度步，按 softmax 权重降低每一个价值，最大的价值降得最多，并给记录的价值加一，那是唯一上升的。这些改变加起来为零。](../img/mdl-rl-cql-push-pull.svg)
:label:`fig_rl_cql_push_pull`

:离线方法的两族，以及它们在湖上的对应。
:label:`tab_rl_offline_families`

| 族 | 它约束什么 | 在本节中 | 代表 |
|:--|:--|:--|:--|
| 策略约束 | 策略停留在记录动作附近 | 克隆，在极端处 | TD3+BC |
| 价值惩罚 | 无支持动作的价值被往下推 | `offline_q` 中的 $\kappa/\sqrt{n}$ | CQL |

一条只允许最大值内部出现记录动作的硬规则，在这个湖上什么也不会改变：未试过的一对已经有价值零，即下限，因此它永远赢不了最大值。那里的困难是支持薄，而不是支持缺失。本章的延伸阅读（:numref:`sec_deep_rl-further-reading`）比较建立在这两个想法上的深度方法。

### 以回报为条件（Return Conditioning）

第三种做法完全避开最大值。Decision Transformer 把每一条记录轨迹当作待实现回报（return-to-go）、状态和动作的序列，训练一个自回归（autoregressive）模型去预测每一个动作，并在测试时以一个高的期望回报为条件 :cite:`Chen.Lu.Rajeswaran.ea.2021`。一个用普通监督学习（supervised learning）对回报做条件的小网络就能恢复它的大部分性能，因此增益的很大一部分来自对回报做条件，而不是来自序列架构 :cite:`Emmons.Eysenbach.Kostrikov.ea.2022`。在日志里存在好轨迹的基准上，以回报为条件的方法大致和基于价值的方法一样好。在好的策略必须由不同回合的片段拼接而成的地方，它们落在后面，并且它们在随机环境里可能失败，那里日志中的高回报可能是运气 :cite:`Paster.McIlraith.Ba.2022,Brandfonbrener.Bietti.Buckman.ea.2022`。

最小的情形展示了这种失败。在一个一步任务里，动作 A 以概率 $1/2$ 付出 $1$，否则付出 $0$，动作 B 总是付出 $0.6$；一个均匀随机的行为把二者都记录了很多次。每一个回报为 $1$ 的记录回合都采取了动作 A，因此以日志中最高回报为条件的策略总是采取 A，获得 $0.5$，少于 B 的 $0.6$。以回报为条件的策略模仿走运的回合，而一个 Q 学习器对每个动作的结果取平均并挑选 B。

我们现在可以从一份固定日志学到一条策略，把预测与获得相比较，并把有支持的估计和走运的估计区分开。日志窄时，悲观改进朴素表；日志覆盖一切时，应当把它拿掉。计数表明一份日志把这些对盖得多么均匀，但不表明它是否盖住最优策略的那些对，日志里也没有什么能定下 $\kappa$。常见的实际答案是不再纯粹离线：从日志学习，然后收集一点新数据并微调（fine-tune）。本节的一个想法通到 :numref:`sec_rl_sequences`：在那里，DPO 在上面的 KL 约束下从一份固定的偏好数据集学习一个语言模型。

## 小结

离线强化学习从一份固定日志学习策略，只有 Q 学习的目标这样的异策略目标才能使用它，而且只在日志覆盖学到的策略所选择的那些对的地方。没有交互时，备份里的最大值选出估计碰巧过高、支持又薄的动作，没有任何新的试验纠正它们：在滑湖上，朴素表在大多数日志上预测得比最优更多，获得的却远少于它的预测。悲观在备份内部减去一个不确定性惩罚 $\kappa/\sqrt{n}$，是探索奖金的镜像。日志窄时它改进策略，日志已经覆盖每个动作时它付出回报的代价，而它的尺度必须在没有这里的实验所依靠的那种评估的情况下选定。深度离线方法把策略约束向记录的动作，或者惩罚无支持的价值，而以回报为条件的方法避开最大值，代价是拼接，以及信任走运的回合。

## 练习

1. [code] **要多悲观。** 在均匀日志和窄日志上，以及另外两种各 40 份的日志上，用 $\kappa \in \{0, 0.02, 0.05, 0.1, 0.2, 0.3, 1\}$ 重跑 `offline_q`：$\epsilon = 0.2$ 的操作者的 500 个回合，以及 $\epsilon = 0.1$ 的操作者的 100 个回合。
    1. 对每一种日志，把贪心策略的精确价值的中位数对 $\kappa$ 作图，并以克隆的价值为一条水平线。惩罚在哪里有帮助，在哪里无害，在哪里有害？
    1. 贪心策略在 $\kappa = 1$ 时做什么，它的预测校准得如何？这个情形对把校准当作选择 $\kappa$ 的准则说明了什么？
    1. 当日志从同一操作者的 100 个回合增长到 500 个回合时，最好的 $\kappa$ 怎样移动？把你的答案与累计罚项的界 $\kappa / (\sqrt{n}\,(1 - \gamma))$ 联系起来，并解释实际收到的罚项为什么更小。
    1. 你用了哪些信息才找到最好的 $\kappa$，而一次离线部署并没有这些信息？
   :exlabel:`ex_offline-rl-how-much-pessimism`

1. **以运气为条件。** 以回报为条件的监督学习是 Decision Transformer 最简单的表格式形式，它在状态 $s$、目标回报 $g$ 上，按达到了 $g$ 的那些回合里日志的动作分布来行动，$\pi(a \mid s, g) = P_{\mathcal{D}}(a \mid s, G = g)$ :cite:`Brandfonbrener.Bietti.Buckman.ea.2022`。取正文里的一步任务，但令动作 A 以概率 $p$ 付出 $1$。
    1. 对哪些 $p$，以日志中最高回报为条件会选出最优动作？
    1. 离线 Q 学习从同样的数据学到什么，走运的回合为什么误导不了它？
    1. [code] 在滑湖上，只保留每份均匀日志里到达了目标的回合，用 `clone_policy` 克隆它们，并精确地评估结果。它与整份日志的克隆、与朴素表相比如何？比较展示了正文所说的、以回报为条件的两个局限中的哪一个？

1. [code] **数据集大小与误差下限。** 朴素表的每一项对 $n(s, a)$ 个目标取平均，这提示误差像 $1/\sqrt{n}$ 那样下降。各抽五份 $100$、$500$ 和 $2{,}000$ 个回合的均匀日志。把可行动对的支持量 $n$ 与绝对误差 $e = |\hat{Q} - Q^*|$ 合在一起，并对 $n$ 落在 $[1, 10)$、$[10, 30)$、$[30, 100)$ 和 $[100, \infty)$ 里的情形计算 $e\sqrt{n}$ 的中位数。$e\sqrt{n}$ 保持常数吗？若它随 $n$ 上升，误差就比 $1/\sqrt{n}$ 下降得更慢。用一对采样充分的目标来解释剩余：那个目标除了这一对自己的样本之外还含有什么，它的误差如何随日志增长而缩小？
   :exlabel:`ex_offline-rl-dataset-size`

1. **两臂赌博机里的悲观。** ● 一份两臂赌博机的离线日志含有臂 1 的 $n_1$ 次拉动，它总是付出 $1/2$，以及臂 2 的 $n_2$ 次拉动，它以概率 $1/4$ 付出 $1$，否则付出 $0$。记 $r(a)$ 为臂 $a$ 的平均奖励，$\hat{r}(a)$ 为其经验均值，$a^*$ 为最好的臂。平局归臂 1。
    1. 经验最好的臂最大化 $\hat{r}(a)$。对 $n_2 \in \{1, 5, 20\}$，计算它是臂 2 的概率，以及期望缺口 $r(a^*) - r(\hat{a})$。答案如何依赖于 $n_1$？
    1. 正文的下置信界规则选取 $\hat{a} = \operatorname{argmax}_a \hat{r}(a) - b(a)$，其中 $b(a) = \sqrt{\log(2K/q) / (2 n(a))}$。假设每一臂至少被拉动一次。用 :numref:`sec_exploration` 的习题 :exref:`ex_qlearning-ucb-logarithmic-regret` 所陈述的 Hoeffding 不等式，以及一个联合界，证明 $r(a^*) - r(\hat{a}) \leq 2 b(a^*)$ 以至少 $1 - q$ 的概率成立。
    1. 乐观规则 $\operatorname{argmax}_a \hat{r}(a) + b(a)$ 具有上置信界规则的形式。为它推导类似的界。这个界现在依赖于谁的计数，为什么这种依赖在线时无害、离线时有害？
    1. 改为令臂 2 以概率 $0.7$ 付出 $1$，并取 $n_1 = 100$、$q = 0.1$。对 $n_2 \in \{5, 10, 17, 30\}$，计算每条规则——经验最好的臂和下界——选出臂 2 的精确概率，以及每条规则的期望奖励。与（a）比较，那里臂 2 是更差的臂：悲观防的是什么，它的代价是什么？

1. [code] **没有模拟器的评估。** ● 本节的每一次比较都在真实模型里精确地评估学到的策略，真正的离线部署做不到这一点。普通的重要性采样（importance sampling）用行为策略 $\pi_e$ 的 $m$ 个回合，以 $\frac{1}{m} \sum_i w_i G_i$ 估计目标策略 $\pi$ 的价值，加权重要性采样（weighted importance sampling）则以 $\sum_i w_i G_i / \sum_i w_i$ 估计，其中 $G_i$ 是回合 $i$ 的折扣回报，$w_i = \prod_t \pi(a_t \mid s_t) / \pi_e(a_t \mid s_t)$ 是它各步上的乘积。
    1. 对第一份均匀日志的朴素表的贪心策略，日志的 500 个回合中有多少个得到非零权重？用回合的长度解释这个数目。
    1. 改为评估每份均匀日志的朴素表的 $\epsilon$-贪心版本，$\epsilon = 0.3$，就在训练它的那份日志上评估。计算两个估计以及权重的有效样本量（effective sample size）$(\sum_i w_i)^2 / \sum_i w_i^2$，并把估计与精确价值 `mdp.policy_value(pi)[0]` 比较，后者只有实验者能算。对一条固定的目标策略，普通重要性采样是无偏的。权重的散布如何解释两个估计的误差？
    1. 两个估计器中的任何一个，能否可靠地选出习题 :exref:`ex_offline-rl-how-much-pessimism` 里的 $\kappa$？

    *改编自 Richard S. Sutton 与 Andrew G. Barto 的[《强化学习导论》（Reinforcement Learning: An Introduction）](http://incompleteideas.net/book/RLbook2020.pdf)，第 5.5 节。*
   :exlabel:`ex_offline-rl-what-you-cannot-measure`

1. **表里的保守 Q 学习。** ●● 保守 Q 学习 :cite:`Kumar.Zhou.Tucker.ea.2020` 在平方 Bellman 误差上加一项，在选定的动作分布 $\mu(a \mid s)$ 下降低价值，并在日志的经验动作分布 $\hat{\pi}_e(a \mid s) = n(s, a) / n(s)$ 下提高它们，其中 $n(s) = \sum_a n(s, a)$。在一张表上，一次迭代选择
   $$
   \begin{aligned}
   \hat{Q}_{k+1} &= \operatorname*{argmin}_Q\; \alpha_{\textrm{c}} \Big( \mathbb{E}_{s \sim \mathcal{D},\, a \sim \mu(\cdot \mid s)}\big[Q(s, a)\big] - \mathbb{E}_{(s, a) \sim \mathcal{D}}\big[Q(s, a)\big] \Big) \\
   &\quad + \frac{1}{2} \mathbb{E}_{(s, a) \sim \mathcal{D}} \Big[ \big( Q(s, a) - \hat{\mathcal{T}} \hat{Q}_k(s, a) \big)^2 \Big],
   \end{aligned}
   $$
   其中 $\mathbb{E}_{\mathcal{D}}$ 对日志的转移取平均，$\alpha_{\textrm{c}} > 0$ 设定惩罚的强度，$\hat{\mathcal{T}} \hat{Q}_k(s, a)$ 把 Q 学习目标 $r + \gamma \max_{a'} \hat{Q}_k(s', a')$ 对日志里从 $(s, a)$ 出发的转移取平均。假设 $\mu(a \mid s) > 0$ 只在 $n(s, a) > 0$ 的地方成立；否则目标下方无界。
    1. 证明每一个 $n(s, a) > 0$ 的对满足
       $$\hat{Q}_{k+1}(s, a) = \hat{\mathcal{T}} \hat{Q}_k(s, a) - \alpha_{\textrm{c}} \Big( \frac{\mu(a \mid s)}{\hat{\pi}_e(a \mid s)} - 1 \Big).$$
       惩罚降低哪些对，提高哪些对？
    1. 令 $\mu = \pi$，其中 $\pi$ 是某条策略。证明一次迭代把 $\sum_a \pi(a \mid s) \hat{Q}_{k+1}(s, a)$ 相对于备份的同一平均降低了 $\alpha_{\textrm{c}} \big( \sum_a \pi(a \mid s)^2 / \hat{\pi}_e(a \mid s) - 1 \big)$，并且这个量非负。
    1. 取 $\mu$ 为第一份窄日志的朴素表的贪心策略。对其可行动的对，把（a）的 CQL 惩罚和 `offline_q` 的惩罚 $\kappa / \sqrt{n(s, a)}$ 对 $n(s, a)$ 作图。每种惩罚响应数据的哪一种性质，二者把哪些对区别对待？

[讨论](https://d2l.discourse.group/t/36806)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §15.7]{.kicker}

离线强化学习：分布偏移与悲观<br>**固定数据集 · 轨迹拼接 · 分布外外推 · 下置信界 · CQL 与策略约束**
:::
:::

::: {.slide title="不能再试新动作时的学习（Learning When No New Action May Be Tried）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **纯粹离线的设定：** 临床日志、推荐系统和机器人遥操作日志提供一份固定数据集 $\mathcal{D}$，**此后与环境没有任何交互**。
- **不受制约的最大化偏差：** 在 100 个窄的 FrozenLake 回合上（$V^*(s_0) = 0.180$），朴素离线 Q 学习预测 **$0.25$**，获得的却只有 **$0.11$**，因为没有任何展开去反驳那些走运的、支持很薄的动作。
:::

::: {.col .fig .big}
@fig:ch15-drl-online-vs-offline
:::
:::
:::

::: {.slide title="三种数据体制：同策略、异策略与离线（Three Data Regimes: On-Policy, Off-Policy, and Offline）"}
[数据与目标的相容]{.kicker}

::: {.cols .vc}
::: {.col}
- **同策略（REINFORCE、优势演员–评论家（advantage actor-critic, A2C）、PPO）：** 需要来自当前策略 $\pi_\theta$ 的轨迹；比率 $\rho_t$ 只把一个批量拉长几个轮。
- **同策略时序差分（$\delta_{\textrm{SARSA}} = r + \gamma Q(s', a') - Q(s, a)$）：** 因为 $a' \sim \pi_e(\cdot \mid s')$，固定日志上的 SARSA 收敛到 $Q^{\pi_e}$（评估收集者，而不是改进它）。
- **异策略最优（$r + \gamma \max_{a'} Q(s', a')$）：** 不依赖于 $\pi_e$，目标是 $Q^*$——只要 $\mathcal{D}$ 对贪心策略访问的所有对满足**覆盖条件**。
:::

::: {.col .fig}
![](../img/mdl-rl-data-rules.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="滑的 FrozenLake 上的两份固定日志（Two Fixed Logs on the Slippery FrozenLake）"}
[实验基准]{.kicker}

在 $4 \times 4$ 的滑 FrozenLake 上（$11$ 个非终结格 $\times 4$ 个动作 $= 44$ 个可行动对，精确的最优起始价值 $V^*(s_0) = 0.180$），我们对两种对照的行为策略各生成 40 个数据集：

@!offline-rl-distribution-shift-measured

- **覆盖与能力的权衡：**
  - **均匀日志（500 个随机回合）：** 行为回报很差（$0.008$），但试过全部 $44/44$ 个可行动对，中位支持量 $n(s, a) = 42$。
  - **窄日志（100 个 $\epsilon$-贪心专家回合，$\epsilon = 0.2$）：** 行为回报强（$0.087$），但把 $85\%$ 的动作集中在 $\pi^*$ 上，每对的中位支持量只剩 $8$ 个样本。
:::

::: {.slide title="在固定日志上扫描表格式 Q 学习（Sweeping Tabular Q-Learning Over a Fixed Log）"}
[增量式离线 Q]{.kicker}

我们可以在固定日志 $\mathcal{D}$ 上跑标准的表格式 Q 学习（`offline_q_sweeps`），把记录的转移打乱，做 200 轮，步长衰减为 $\alpha_n = 1/(1 + 0.1 n(s, a))$：

@offline-rl-the-experiment-with-a-behavior-cloning-bar-1
:::

::: {.slide title="确定性等价：求解经验 MDP（Certainty Equivalence: Solving the Empirical MDP）"}
[经验不动点]{.kicker}

因为每一次扫描都重访完全相同的记录转移，增量式 Q 学习收敛到日志的**经验 MDP** 的最优价值表（$\hat{P}(s' \mid s, a) = n(s, a, s')/n(s, a)$，$\hat{r}(s, a) = \sum r / n(s, a)$）：

@offline-rl-distribution-shift-against-the-exact-optimum-1
:::

::: {.slide title="确定性等价：求解经验 MDP（核对）（Certainty Equivalence: Solving the Empirical MDP (check)）"}
[经验不动点]{.kicker}

在来自均匀策略的一份 500 回合日志（大约 4,000 次转移）上，增量扫描与直接求解一致：

@offline-rl-distribution-shift-against-the-exact-optimum-2
:::

::: {.slide title="行为克隆与轨迹拼接（Behavior Cloning and Trajectory Stitching）"}
[拼接子轨迹]{.kicker}

::: {.cols .vc}
::: {.col}
- **行为克隆（`clone_policy`）：** 复制经验频率 $\hat{\pi}_e(a \mid s) = n(s, a)/n(s)$，不做改进。
- **轨迹拼接：** Bellman 备份把回合 2 在格子 10 走向目标的后继，沿回合 1 的快速前缀往回传播。

@offline-rl-the-experiment-with-a-behavior-cloning-bar-2
:::

::: {.col .fig}
@fig:ch15-drl-trajectory-stitching
:::
:::
:::

::: {.slide title="朴素离线 Q 学习与行为克隆（Naive Offline Q-Learning vs. Behavior Cloning）"}
[实证比较]{.kicker}

比较每个学习器在起始格**预测**的（$\max_a \hat{Q}(s_0, a)$）与它的策略**实际获得**的（在真实 MDP 里精确解出的 $V^\pi(s_0)$），跨 40 份均匀日志和 40 份窄日志：

@!offline-rl-the-experiment-with-a-behavior-cloning-bar-5

- **均匀日志上的轨迹拼接：** 行为克隆复制一次随机游走，获得 **$0.01$**，而朴素 Q 学习把不同随机回合里的好片段拼接起来，获得 **$0.14$**（在 $40/40$ 份日志上打败克隆）。
- **窄日志上的高估：** 朴素 Q 学习在 $39/40$ 份窄日志上预测 **$0.25 > V^* = 0.18$**，获得的却只有 **$0.11$**（只在 $27/40$ 份上勉强超过克隆的 $0.09$）。
:::

::: {.slide title="虚高的预测从何而来（Where the Inflated Predictions Come From）"}
[分布外的选取]{.kicker}

::: {.cols .vc}
::: {.col}
- 在第一份窄日志上，把估计误差 $\hat{Q}(s, a) - Q^*(s, a)$ 对这一对的样本数 $n(s, a)$ 作图，就看出朴素 Q 学习为什么失败：
- 对采样很薄的对（$n \le 10$），经验转移的方差很大，误差从 $-0.15$ 散到 **$+0.26$**。
- 贪心算子 $\operatorname{argmax}_a \hat{Q}(s, a)$ 系统地挑选那些遭受了走运的正误差、支持又薄的对（$n = 2$ 或 $n = 5$）。
:::

::: {.col .fig}
@!offline-rl-the-experiment-with-a-behavior-cloning-bar-6
:::
:::
:::

::: {.slide title="把全部 40 份窄日志上的贪心选取合在一起（Pooling Greedy Picks Across All 40 Narrow Logs）"}
[测得的分布偏移]{.kicker}

把贪心策略所选的状态–动作对在全部 40 个窄数据集上合在一起，证实 $\max_a$ 算子充当一个选择过滤器，挑出薄的、被高估的动作：

@!offline-rl-distribution-shift-against-the-exact-optimum-3

::: {.d2l-note .warn}
**离线分布偏移：** 贪心策略的选取中整整有 **$23\%$** 只依靠 $1$ 到 $5$ 次记录转移，中位向上误差为 **$+0.22$**（大于真实最优价值 $V^*(s_0) = 0.180$ 本身）。因为日志是固定的，没有任何在线展开去反驳这些幻影价值。
:::
:::

::: {.slide title="不确定下的悲观：两臂赌博机（Pessimism Under Uncertainty: A Two-Armed Bandit）"}
[下置信界]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{r}_{\textrm{LCB}}(a) = \hat{r}(a) - \sqrt{\frac{\log(2K/q)}{2\,n(a)}}$$

- **朴素的经验 argmax：** 被臂 2 的 1 次走运抽取骗到（$\hat{r}(2) = 1.0$，真实均值 $0.25$），期望回报为 $0.4375$。
- **下置信界（LCB）：** 减去不确定性半径 $b(1) = 0.136$ 对 $b(2) = 1.358$，安全地选出支持充分的臂 1（$+0.364 > -0.358$）。
:::

::: {.col .fig}
@fig:ch15-drl-lcb-bandit
:::
:::
:::

::: {.slide title="湖上的悲观价值迭代（Pessimistic Value Iteration on the Lake）"}
[表格式悲观]{.kicker}

在一个 MDP 里，**悲观价值迭代**（Jin、Yang 与 Wang，2021）在每一次 Bellman 备份内部减去一个平方根倒数的计数惩罚 $\kappa / \sqrt{n(s, a)}$（在环境已知的下限 $0$ 处裁剪）：

$$Q(s, a) \leftarrow \max\Big(\hat{r}(s, a) + \gamma \sum_{s'} \hat{P}(s' \mid s, a) \max_{a'} Q(s', a') - \frac{\kappa}{\sqrt{n(s, a)}},\ 0\Big)$$

- **上置信界（UCB）探索的镜像（§{sec_exploration}）：** 在线 UCB *加上* $+\kappa \sqrt{\log t / n(s, a)}$，引诱智能体去访问不确定的对并收集纠正性的数据；离线 LCB *减去* $-\kappa / \sqrt{n(s, a)}$，把策略从不会再有新数据到来的无支持对上推开。
:::

::: {.slide title="悲观何时有帮助——又何时有害（When Pessimism Helps—and When It Hurts）"}
[窄日志与均匀日志]{.kicker}

在全部 40 份窄日志和 40 份均匀日志上以 $\kappa = 0.1$ 运行悲观价值迭代，展示离线悲观的精确理论边界（Rashidinejad 等，2021）：

@!offline-rl-kappa-over-root-n

- **在窄的专家日志上（$\kappa = 0.1$ 赢）：** 消除高估（$0.25 \to 0.13$），在 **$29/40$ 份日志**上打败朴素 Q 学习（只在 $1$ 份上输），并在 **$39/40$ 份日志**上打败行为克隆。
- **在均匀随机日志上（$\kappa = 0.1$ 有害）：** 当每一对都已被充分覆盖（$n \approx 42$）时，没有薄的走运离群点可剪，不均匀的计数惩罚扭曲了有效的价值差（在 $28/40$ 份日志上输给朴素 Q）。
:::

::: {.slide title="过度悲观与离线的模型选择困境（Over-Pessimism and the Offline Model-Selection Dilemma）"}
[选择 $\kappa$]{.kicker}

若把惩罚拧到 $\kappa = 0.3$，在 100 个回合的窄日志上会发生什么？

@!offline-rl-choosing-the-penalty

- **视界上的累计罚项：** 因为 $-\kappa/\sqrt{n(s,a)}$ 在*每一次*备份步上都被减去，惩罚沿一条轨迹累加，至多大约 $\sim \frac{\kappa}{\sqrt{n}(1 - \gamma)} = 20 \frac{\kappa}{\sqrt{n}}$，在 $\kappa = 0.3$ 时把起始价值压到 $0.00$。
- **为什么离线调节 $\kappa$ 很难：** 没有模拟器时，经由轨迹重要性权重 $\prod_t \frac{\pi(a_t \mid s_t)}{\pi_e(a_t \mid s_t)}$ 做的异策略评估，对确定性策略下的大多数回合赋予权重 $0$，并在其余回合上使方差爆炸。
:::

::: {.slide title="深度离线强化学习：策略约束与价值惩罚（Deep Offline RL: Policy Constraints and Value Penalties）"}
[表格式计数之外]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 策略约束（TD3+BC、隐式 Q 学习（implicit Q-learning, IQL）、DPO）：** 用 KL 或 $L_2$ 动作惩罚，让 $\pi(\cdot \mid s)$ 靠近行为策略 $\pi_e(\cdot \mid s)$。
- **2. 保守 Q 学习（CQL；Kumar 等，2020）：** 加上 $\alpha_{\textrm{c}}\mathbb{E}_s[\log\sum_{a'} e^{Q_w(s,a')} - Q_w(s, a_{\textrm{log}})]$，把所有动作价值往下推（压住分布外（out-of-distribution, OOD）的峰），同时按 $\hat{\pi}_e(a \mid s)$ 成比例地把记录动作往上拉。
:::

::: {.col .fig .big}
@fig:ch15-drl-cql-push-pull
:::
:::
:::

::: {.slide title="以回报为条件的序列建模及其陷阱（Return-Conditioned Sequence Modeling and Its Traps）"}
[以回报为条件]{.kicker}

**Decision Transformer**（Chen 等，2021）完全绕开 Bellman 备份和 $\max_{a'}$，在 $(g_0, s_0, a_0, g_1, s_1, a_1, \dots)$ 上训练一个自回归序列模型，在给定期望的待实现回报 $g_t$ 时预测 $a_t$：

::: {.cols}
::: {.col}
- **优点（没有致命三元组（deadly triad））：** 在记录序列上的纯监督交叉熵 / 均方误差（mean squared error）损失——没有自举，也没有分布外的价值发散。
- **局限 1（拼接弱）：** 以高回报 $g$ 为条件时，模型模仿达到了 $g$ 的整条轨迹，而不是跨失败回合拼接子轨迹。
:::

::: {.col}
- **局限 2（随机运气的陷阱）：** 在一个一步赌博机里，**动作 A** 以概率 $0.5$ 付出 $1$（否则为 $0$，均值 $0.5$），**动作 B** 确定地付出 $0.6$：
  - 每一个回报 $g = 1.0$ 的记录回合都采取了动作 A。
  - 因此以最大回报 $g = 1.0$ 为条件会选出动作 A（$0.50$），而不是最优的动作 B（$0.60$）。
:::
:::
:::

::: {.slide title="概念检查：拼接、下置信界阈值与 CQL（Concept Check: Stitching, LCB Thresholds, and CQL）"}
[检查你的理解]{.kicker}

检验你对离线强化学习基本要点的掌握：

1. **校准与回报：** 在均匀随机的 FrozenLake 日志上，为什么行为克隆完美校准（$\text{pred } 0.01 \approx \text{earned } 0.01$），却比朴素离线 Q 学习（$\text{earned } 0.14$）差十倍以上？
2. **下置信界的最小支持：** 在我们的两臂赌博机里（$b(a) = \sqrt{\log 40 / (2n(a))}$，臂 1 的下置信界 $= 0.364$），若臂 2 的经验均值 $\hat{r}(2) = 0.70$，为什么下置信界在 $n(2) = 10$ 次拉动时拒绝臂 2，在 $n(2) = 17$ 次拉动时接受它？
3. **表格式 CQL 的不动点：** 在表格式 CQL 里，一步令 $\hat{Q}(s, a) = \hat{\mathcal{T}}\hat{Q}(s, a) - \alpha_{\textrm{c}}\big(\frac{\mu(a \mid s)}{\hat{\pi}_e(a \mid s)} - 1\big)$。哪些状态–动作对的价值被降低，哪些被提高？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 行为克隆估计随机收集者的平均回报，没有任何 $\max_a$ 偏差；离线 Q 学习把一个到达了中间格子的随机回合，与*另一个*从该格子到达目标的回合**拼接**起来。
2. 在 $n(2) = 10$ 时，$0.70 - \sqrt{\log 40 / 20} = 0.70 - 0.430 = \mathbf{0.270 < 0.364}$；在 $n(2) = 17$ 时，$0.70 - \sqrt{\log 40 / 34} = 0.70 - 0.329 = \mathbf{0.371 > 0.364}$。
3. 被 $\mu$ 选得*比*行为日志*更频繁*的动作（$\mu(a \mid s) > \hat{\pi}_e(a \mid s)$）被**往下推**，而日志里常见的动作（$\mu(a \mid s) < \hat{\pi}_e(a \mid s)$）被**往上推**。
:::
:::

::: {.slide title="小结：离线强化学习方法（Summary: Offline Reinforcement Learning Methods）"}
[要点]{.kicker}

| 方法 | 它优化什么 | 拼接能力 | 对分布外动作的保护 | 在窄日志与均匀日志上的行为 |
| :--- | :--- | :---: | :--- | :--- |
| **行为克隆（BC）** | 监督的 $\max_\pi \mathbb{E}_{\mathcal{D}}[\log \pi(a \mid s)]$ | **无** | 完全（停在 $\hat{\pi}_e$ 上） | 在窄的专家日志上强（$0.09$），在均匀日志上失败（$0.01$） |
| **离线 SARSA** | 同策略时序差分 $r + \gamma Q(s', a'_{\textrm{log}})$ | **无** | 只评估 $Q^{\pi_e}$ | 收敛到收集者的价值，不做改进 |
| **朴素离线 Q** | 经验 Bellman $\max_{a'} \hat{Q}(s', a')$ | **高** | **无**（挑选薄的走运对） | 在均匀日志上出色（$0.14$），在窄日志上高估（$0.25$ 对 $0.11$） |
| **悲观 Q / CQL** | 用 $-\kappa/\sqrt{n}$ 或对数求和指数（log-sum-exp）惩罚备份 | **高** | **强**（压住薄的对） | 在窄日志上赢（$0.14$，在 $39/40$ 上打败 BC）；用过了就有害 |
| **以回报为条件（DT）** | 自回归 $\pi(a_t \mid s_{\le t}, g_{\le t})$ | **有限** | 避开 $\max_{a'}$ 算子 | 易受随机的「走运轨迹」偏差影响 |
:::