# 探索（Exploration）
:label:`sec_exploration`

回到常去的餐馆，能吃到一顿好的；一家新的可能更好，也可能更差，而永远守着那家常去的，就意味着永远不会知道。只要我们在若干选项之间反复选择，而它们的价值只有选了才知道，就会出现同一个问题：该多久试一次新的，又到什么时候可以停下来？

William Thompson 在 1933 年针对医学提出这个问题：给定先前病人的结果，下一个病人该接受两种治疗中的哪一种 :cite:`Thompson.1933`？Herbert Robbins 在 1952 年把它重述为从两个总体里反复抽样的问题，每次选择抽哪一个 :cite:`Robbins.1952`。它很快得到了两臂赌博机（two-armed bandit）这个名字，来自老虎机，也就是单臂赌博机（one-armed bandit）；选项多于两个时，它就是多臂赌博机（multi-armed bandit）。1985 年，Tze Leung Lai 与 Robbins 证明，学习的代价必须随试验次数增长，但可以小到只是该次数的对数 :cite:`Lai.Robbins.1985`。

:numref:`sec_qlearning` 里的 Q 学习（Q-learning）面对同一个问题，答得却很粗糙。它只学习自己尝试过的那些表条目，而为了继续尝试表上评得很差的指令，它以概率 $\epsilon$ 随机行动。这条规则有一笔看得见的代价：被迫每二十步随机行动一次时，湿滑的湖上的最优策略大约有 54% 的时候成功，而不是 73%。这样的尝试量对不对？另一条规则能否学到同样多，同时损失更少？

对用验证器（verifier）训练的语言模型（language model）来说，这个问题再次变得重要。模型对一条提示（prompt）抽出若干答案，一个检查器给它们打分，模型就朝得分更好的答案移动。如果每个答案得分都一样，就没有可朝之移动的东西，而模型自己的随机性是它能找到更好答案的唯一途径。

我们先在一个只有单个状态（state）的问题里研究这个权衡（trade-off），也就是赌博机，它的代价可以精确度量。然后回到马尔可夫决策过程（Markov decision process, MDP），在那里尝试一个未试过的对可能需要一长串动作（action），最后以 :numref:`sec_mdp` 的验证器任务结束。

```{.python .input #exploration}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #exploration}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #exploration-1}
%%tab pytorch, jax
import gymnasium as gym
```

## 多臂赌博机（The Multi-Armed Bandit）

赌博机是只有一个状态的 MDP。每一轮，智能体（agent）拉动若干臂（arm）中的一条，并收到一个随机奖励（reward）。它做的任何事都不改变接下来发生什么，也没有奖励被延迟，所以只剩下一个问题：哪一条臂最好？智能体只能靠拉动臂来回答，而每一次拉动较差的臂，都是一次没有花在最好那条上的拉动。

### 臂与遗憾（Arms and Regret）

我们用十条带 Bernoulli 奖励的臂：臂 $a$ 返回 $1$ 的概率是 $\mu_a$，否则返回 $0$。最好的臂是第三条，$\mu^* = \max_a \mu_a = 0.90$；次好的是 $0.60$。智能体不知道这些 $\mu_a$。共拉动 $n(a)$ 次之后，对臂 $a$，它知道经验均值 $\hat\mu(a)$，也就是这些拉动中返回 $1$ 的比例。一条赌博机规则（bandit rule）把这些计数映射到下一条臂。函数 `bandit_run` 把一条规则玩 `num_pulls` 轮，全部随机性都从生成器 `rng` 抽取；它为每一条臂保留计数 `wins` 和 `count`，并把它们传给规则：

```{.python .input #qlearning-a-bandit-is-an-mdp-with-one-state}
%%tab pytorch, jax
arms = np.array([0.50, 0.42, 0.90, 0.25, 0.55, 0.38, 0.60, 0.32, 0.50, 0.45])

def bandit_run(arms, rule, num_pulls, rng):
    """One state, one step: pull an arm, log the shortfall, update tallies.
    Returns the cumulative regret after each pull."""
    wins, count = np.zeros(len(arms)), np.zeros(len(arms))
    gap = np.empty(num_pulls)
    for t in range(num_pulls):
        a = rule(wins, count, t, rng)
        count[a] += 1
        wins[a] += float(rng.random() < arms[a])
        gap[t] = arms.max() - arms[a]
    return np.cumsum(gap)
```

这个函数记录的是每次拉动的缺口（shortfall），而不是它的奖励。成功率说明一条策略（policy）有多好；对一个学习器，我们想知道学习花了多少代价。拉动臂 $a_u$ 发生在第 $u$ 轮，在期望（expectation）上比最好的臂少 $\mu^* - \mu_{a_u}$，而 $t$ 次拉动之后的遗憾（regret）把这些间隙加起来：

$$
\textrm{Regret}(t) = \sum_{u=1}^{t} \big(\mu^* - \mu_{a_u}\big)
= \sum_a \Delta_a\, n_t(a), \qquad \Delta_a = \mu^* - \mu_a.
$$
:eqlabel:`eq_regret`

第二种形式按臂把拉动分组：每条臂的间隙 $\Delta_a$ 乘以它的拉动次数 $n_t(a)$。遗憾是智能体相对一个从一开始就知道最好那条臂的智能体所损失的。一条始终拉动均值为 $0.50$ 的臂的规则，每次拉动损失 $0.40$，是 $800$，在 $2000$ 次拉动之后，它的遗憾随 $t$ 线性增长。若一条规则的遗憾增长得比 $t$ 慢，这条规则拉动较差臂的次数就会越来越稀，它每次拉动的平均遗憾趋于零。

### 贪心与 ε-贪心规则（Greedy and Epsilon-Greedy Rules）

:numref:`sec_qlearning` 的规则在这里原样适用。`d2l.epsilon_greedy(q, epsilon, rng)` 接收一行价值估计，这里是十个经验均值。它以概率 $\epsilon$ 均匀随机地挑一条臂；否则挑估计最大的那条臂，并列则随机打破。从未拉动过的臂，经验均值是 $0$。$\epsilon = 0$ 时，这条规则是贪心（greedy）的。固定的 $\epsilon$ 永远以同一比率探索（exploration），而一条退火（annealed）的规则让 $\epsilon$ 随时间下降。我们用 $\epsilon_t = \min(1, 20/t)$，在第 $t$ 轮，它在前二十轮随机拉动，然后越来越稀。这个调度（schedule）只依赖于轮次，不依赖于智能体已经学到的任何东西。

这些规则中的每一条，都把一行价值估计变成动作上的一个分布，:numref:`fig_rl_exploration` 对一行四个动作价值画出了这一点，湖上的每一步一个。贪心把全部概率放在最大的估计上，$\epsilon$-贪心把其中一份 $\epsilon$ 均匀铺到全部动作上。第三条规则，Boltzmann 探索（Boltzmann exploration），使每个动作的概率正比于 $\exp(\hat Q(s, a)/\beta)$。这就是 :numref:`sec_softmax` 的 softmax，温度（temperature）为 $\beta$：大的 $\beta$ 接近均匀分布，小的则接近贪心规则。与 $\epsilon$-贪心不同，它尝试一条接近最好的动作，要比尝试一条明显很差的更频繁。

![三条探索规则作用在一行动作价值上，湖的四步为 $\hat Q(s, \cdot) = (0.20, 0.90, 0.55, 0.10)$。贪心把全部概率放在最大的价值上。$\epsilon$-贪心在 $\epsilon = 0.3$ 时给每个动作 $0.075$，其余给最大的价值。温度 $0.3$ 的 softmax 按价值给动作排序。](../img/mdl-rl-exploration.svg)
:label:`fig_rl_exploration`

函数 `eps_rule` 把调度 $t \mapsto \epsilon_t$ 变成一条赌博机规则，它对经验均值施加 `d2l.epsilon_greedy`。函数 `regret_runs` 把一条规则在二十次独立运行里玩一遍，并返回它们的遗憾曲线；每次运行用流编号和运行序号给自己的生成器播种，于是不同的规则得到独立的运行。函数 `report` 打印这些运行上最终遗憾的中位数（median）和四分位数（quartile）。我们报告中位数，因为少数几次运行就能主导一个均值：

```{.python .input #qlearning-regret-and-the-linear-tax}
%%tab pytorch, jax
def eps_rule(schedule):
    """Epsilon-greedy on the empirical means, with epsilon = schedule(t)."""
    return lambda wins, count, t, rng: d2l.epsilon_greedy(
        wins / np.maximum(count, 1), schedule(t), rng)

def regret_runs(arms, rule, stream, num_runs=20, num_pulls=2000):
    """Regret curves of `num_runs` independent runs, shape [run, pull]."""
    return np.array([bandit_run(arms, rule, num_pulls,
                                np.random.default_rng([2026, stream, s]))
                     for s in range(num_runs)])

def report(name, r):
    q25, q50, q75 = np.percentile(r[:, -1], [25, 50, 75])
    print(f'{name:>16}: regret after {r.shape[1]} pulls: median {q50:3.0f}'
          f' (quartiles {q25:.0f} to {q75:.0f})')

rules = {'greedy': eps_rule(lambda t: 0.0),
         'epsilon = 0.1': eps_rule(lambda t: 0.1),
         'epsilon = 20/t': eps_rule(lambda t: min(1.0, 20 / (t + 1)))}
regret = {name: regret_runs(arms, rule, i)
          for i, (name, rule) in enumerate(rules.items())}
for name, r in regret.items():
    report(name, r)
```

贪心规则最差，而原因可以精确算出来。所有经验均值都从 $0$ 开始，所以第一次拉动落到一条随机的臂上。若它返回 $0$，这条臂的均值保持为 $0$，十条臂仍然并列。若它返回 $1$，它的均值变成正的，并且永远保持为正：一次成功让获胜比例停在零之上，而每一条其他的臂仍然读作 $0$。因此贪心随机拉动各臂，直到有一条返回奖励，然后就再也不拉动别的。在这些随机拉动的每一次里，臂 $a$ 以概率 $1/10$ 被选中，并返回 $1$，概率为 $\mu_a$，所以它安定在 $a$ 上的概率是 $\mu_a / \sum_b \mu_b$。最好的臂以概率 $0.90/4.87$ 赢得这次抽签，大约五次运行里有一次。一次安定在臂 $a$ 上的运行，几乎每一次拉动都损失 $\Delta_a$，一共大约 $2000\,\Delta_a$，所以期望遗憾是

$$\mathbb{E}\big[\textrm{Regret}(2000)\big] \approx 2000 \sum_a \frac{\mu_a}{\sum_b \mu_b}\, \Delta_a \approx 707.$$

单次运行损失的是 $2000\,\Delta_a$ 中的一个值，从 $0$（大约五次运行里有一次）到 $1300$；中位数大约 $800$，属于那些安定在均值为 $0.50$ 的臂上的运行。

$\epsilon = 0.1$ 的固定规则几乎在每一次运行里都找到最好的臂，但永远不停下探索。一次随机拉动比最好的臂少平均间隙那么多，$0.90 - 0.487 = 0.41$，其中 $0.487$ 是十个 $\mu_a$ 的均值。因此单是探索每次拉动就花费 $0.1 \times 0.41 \approx 0.04$，大约是 $83$，在它中位遗憾 $106$ 里，而且这笔代价并不缩小：固定 $\epsilon$ 的遗憾随 $t$ 线性增长。

退火规则大约做 $112$ 次随机拉动，在 $2000$ 轮里：开头二十次，之后大约 $20 \ln(2000/20) \approx 92$ 次。每次 $0.41$，它们花费 $46$，与它的中位遗憾 $46$ 相符。它的遗憾几乎全部花在探索上，其间的贪心拉动都走向最好的臂。由于到第 $t$ 轮为止的随机拉动次数像 $20 \ln t$ 那样增长，遗憾也是如此：$\epsilon_t$ 正比于 $1/t$，给出对数遗憾。常数是要紧的。若它太小，规则会在分清最好的臂和次好的臂之前就停止探索。:citet:`Auer.CesaBianchi.Fischer.2002` 的分析保证，在每一台有 $m$ 条臂、最小间隙为 $\Delta_{\min}$ 的赌博机上，遗憾都是对数的，只要 $\epsilon_t = \min(1, c\,m/(\Delta_{\min}^2 t))$ 且任意 $c > 5$。对这些臂，$\Delta_{\min} = 0.30$，那几乎是我们的 $20/t$ 的三十倍。我们的常数是为这些臂选的，而那个保证并不覆盖它。

## 乐观与后验抽样（Optimism and Posterior Sampling）

$\epsilon$-贪心规则是盲目探索的。一次随机拉动走到最差的臂和走到次好的臂一样可能，而一条已经拉动一百次的臂，和一条只拉动过两次的臂，再被尝试的可能性也一样。更好的规则把探索引向那些均值仍然不确定、又可能是最好的臂，因为只有那些拉动能改变决定。

### 置信上界（Upper Confidence Bounds）

一种做法是乐观（optimism）：把每一条臂当成数据仍然允许它有那么好。一条未试过的臂可能是任何东西，所以它会被尝试。一条经常被拉动的臂有一个精确的估计，只有在那个估计很高时才会再被拉动。置信上界（upper confidence bound, UCB）规则给每个经验均值加上一份度量其不确定性的加成（bonus），并拉动和最大的那条臂 :cite:`Auer.CesaBianchi.Fischer.2002`：

$$a_t = \underset{a}{\mathrm{argmax}} \Big[ \hat{\mu}(a) + \kappa \sqrt{\log t \,/\, n(a)} \Big].$$
:eqlabel:`eq_ucb`

加成像 $1/\sqrt{n(a)}$ 那样缩小，这是 $n(a)$ 个奖励的平均的误差缩小的速率，并且在不被拉动时随 $t$ 缓慢增长，所以臂 $a$ 不会被永久放弃。一条臂被拉动，要么因为它的均值高，要么因为它的均值不确定。每一条臂在规则开始之前都被拉动一次，因为加成在 $n(a) = 0$ 处没有定义。:numref:`fig_rl_ucb` 画出一次运行的加成和指标（index）。

![不确定性下的乐观，取 $\kappa = 0.5$。（a）加成 $\kappa\sqrt{\log t/n(a)}$ 随臂的计数 $n(a)$ 缩小，并随时间 $t$ 缓慢增长。（b）UCB 规则在十条臂上的一次运行，2000 次拉动之后：每一条是一条臂的估计 $\hat\mu(a)$，上面叠着它的加成，标着该臂的拉动次数，黑点是真实均值。几乎全部拉动都走向最好的臂，它的指标最大；很少被尝试的臂把指标保持在它附近，所以随着 $\log t$ 增长，每一条都会再被尝试。](../img/mdl-rl-ucb.svg)
:label:`fig_rl_ucb`

加成的大小来自 Hoeffding 不等式（Hoeffding's inequality） :cite:`Hoeffding.1963`：均值 $\hat\mu_n$，来自 $n$ 个位于 $[0, 1]$ 的独立奖励，超出真实均值 $\mu$ 达 $h$ 以上的概率至多是 $e^{-2 n h^2}$，低于真实均值时同样如此。取 $h = \kappa \sqrt{\log t / n}$，真实均值落在指标之上的概率至多是 $t^{-2\kappa^2}$，对固定的计数 $n$。更大的 $\kappa$ 使这种失败更稀，并把更多拉动花在差的臂上。$\kappa = \sqrt{2}$ 时，这条规则是 :citet:`Auer.CesaBianchi.Fischer.2002` 的 UCB1，它的遗憾随 $t$ 对数增长，在每一台奖励位于 $[0, 1]$ 的赌博机上；对每一个 $\kappa > 1$ 同样成立 :cite:`Bubeck.CesaBianchi.2012`，习题 :exref:`ex_qlearning-ucb-logarithmic-regret` 推导这个界。

### Thompson 抽样（Thompson Sampling）

Thompson 1933 年的规则用一个信念替换加成。它对每一条臂保留该臂均值上的一个后验分布（posterior distribution），从每个后验里抽一个样本，并拉动抽到最大的那条臂。对 $\{0, 1\}$ 中的奖励以及 $[0, 1]$ 上的均匀先验（prior），有 $w$ 次获胜、在 $n$ 次拉动之后的后验是 Beta 分布（Beta distribution）$\mathrm{Beta}(1 + w, 1 + n - w)$。一条获胜 $3$ 次、在 $4$ 次拉动中的臂，后验是 $\mathrm{Beta}(4, 2)$，均值为 $2/3$，但很宽。一条未试过的臂是均匀的 $\mathrm{Beta}(1, 1)$，它的抽取打败一次从 $\mathrm{Beta}(4, 2)$ 来的抽取，概率为 $1/3$。:numref:`fig_rl_thompson` 画出这样的一轮，其中未试过的臂甚至打败一条获胜 $18$ 次、在 $20$ 次拉动中的臂。随着拉动积累，后验变窄，每条臂被拉动的概率等于它是最好那条的后验概率。Thompson 抽样的遗憾也是对数的 :cite:`Agrawal.Goyal.2012`，而且它没有需要选择的常数。

![Thompson 抽样的一轮，三条臂：一条未试过的臂，一条获胜 $3$ 次、在 $4$ 次拉动中的臂，以及一条获胜 $18$ 次、在 $20$ 次中的臂。曲线是各臂均值的 Beta 后验，一条臂被拉动得越频繁，曲线越窄。规则从每个后验抽一个值（三角形），并拉动抽到最大的那条臂，这一轮是未试过的臂。](../img/mdl-rl-thompson.svg)
:label:`fig_rl_thompson`

### UCB 与 Thompson 抽样的比较（UCB and Thompson Sampling Compared）

函数 `ucb(kappa)` 返回系数为 $\kappa$ 的 UCB 规则，`thompson` 从 Beta 后验里抽取。我们以 $\kappa = 0.5$ 运行 UCB，这个值是为这些臂选的，下面再考察它，同时运行 Thompson 抽样，然后把全部五条规则画出来。`d2l.plot_curves` 画出各次运行上的中位数，色带在四分位数之间，这里在对数轴上均匀取 100 次拉动：

```{.python .input #qlearning-optimism-ucb-and-thompson-sampling}
%%tab pytorch, jax
def ucb(kappa):
    """The UCB rule with coefficient kappa: each arm once, then the largest
    index mean + kappa * sqrt(log t / n)."""
    def rule(wins, count, t, rng):
        if (count == 0).any():          # play each arm once before pricing any
            return int(np.argmax(count == 0))
        bonus = kappa * np.sqrt(np.log(t + 1) / count)  # t + 1: round number
        return int(np.argmax(wins / count + bonus))
    return rule

def thompson(wins, count, t, rng):
    """Draw each arm's mean from its Beta posterior; play the largest draw."""
    return int(rng.beta(1 + wins, 1 + count - wins).argmax())

for i, (name, rule) in enumerate([('UCB, kappa = 0.5', ucb(0.5)),
                                  ('Thompson', thompson)], 3):
    regret[name] = regret_runs(arms, rule, i)
    report(name, regret[name])
pulls = np.unique(np.geomspace(1, 2000, 100).astype(int))  # even on a log axis
d2l.plot_curves({name: r[:, pulls - 1] for name, r in regret.items()},
                xlabel='pulls', ylabel='cumulative regret', x=pulls,
                xscale='log', yscale='log', band='iqr')
```

两条规则都以大约 $30$ 到 $40$ 的中位遗憾结束，大约是固定 $\epsilon$ 的三分之一，并低于退火规则。它们彼此接近：它们之间的差别小于各次运行上的散布。在对数轴上，线性增长的遗憾是斜率为一的直线。贪心和固定 $\epsilon$ 趋近那条斜率，而 UCB、Thompson 抽样和退火规则则弯离开它。$2000$ 次拉动确立不了一条渐近速率，但这个弯曲就是对数增长看起来的样子。

### UCB 系数（The UCB Coefficient）

值 $\kappa = 0.5$ 位于理论所覆盖的范围 $\kappa > 1$ 之下。系数要紧到什么程度？这个单元格对三个系数各玩四十次运行，并打印遗憾的中位数和两端：

```{.python .input #exploration-optimism-ucb-and-thompson-sampling-1}
%%tab pytorch, jax
for j, kappa in enumerate([0.15, 0.5, np.sqrt(2)]):
    r = regret_runs(arms, ucb(kappa), 10 + j, num_runs=40)[:, -1]
    print(f'kappa = {kappa:.2f}: regret after 2000 pulls over 40 runs: median '
          f'{np.median(r):3.0f}, min {r.min():3.0f}, max {r.max():3.0f}')
```

在 $2000$ 次拉动时，系数决定结果。UCB1，$\kappa = \sqrt{2}$，结束时靠近 $200$，是 $\kappa = 0.5$ 的遗憾的五到六倍。$\kappa = 0.15$ 时中位数最小，大约是十，但最大值很大。加成这么小，一次最好的臂开头几次拉动不走运的运行，可能安定在一条更差的臂上，并持续每次拉动损失 $0.3$ 或更多。这大约在十次运行里发生一次；中位数藏起这些运行，均值则不会。

人们也许会期望，视界（horizon）一旦足够长，理论的 $\kappa$ 就会胜出。在这些臂上它并不：在 $10^5$ 次拉动及更长的运行里，习题 :exref:`ex_exploration-long-horizons` 复现了这一点，$\kappa = \sqrt{2}$ 保持着 $\kappa = 0.5$ 的六到八倍遗憾，而且两者都像 $\log t$ 那样增长。加成解释了这个因子。UCB 会一直拉动一条更差的臂 $a$，直到它的加成 $\kappa\sqrt{\log t / n(a)}$ 缩小到大约 $\Delta_a$，也就是大约 $\kappa^2 \log t / \Delta_a^2$ 次拉动，所以在长运行里两种遗憾之比趋近 $(\sqrt{2}/0.5)^2 = 8$。理论所保证的是另一件事：$\kappa = \sqrt{2}$ 在每一台奖励位于 $[0, 1]$ 的赌博机上都有对数遗憾，而 $\kappa = 0.5$ 没有这样的保证。Hoeffding 不等式必须对最坏情形成立，也就是方差（variance）为 $1/4$ 的一条臂。这里最好的臂方差是 $0.9 \times 0.1 = 0.09$，所以它的经验均值比不等式所假设的更准确，在这个问题上较小的加成就够了。Thompson 抽样比得上调好的 UCB 规则，却没有需要调节的常数。

### 遗憾的一个下界（A Lower Bound on Regret）

遗憾能低到哪里？Lai 与 Robbins 证明，任何在一族赌博机的每一台上都表现好的规则，在 $t$ 次拉动里，必须把每条更差的臂 $a$ 至少拉动大约 $\ln t / D(\mu_a \,\|\, \mu^*)$ 次 :cite:`Lai.Robbins.1985`。这里

$$D(p \,\|\, q) = p \ln \frac{p}{q} + (1 - p) \ln \frac{1 - p}{1 - q}$$

是均值分别为 $p$ 和 $q$ 的 Bernoulli 分布之间的相对熵（relative entropy）。两个均值接近时它很小，所以一条几乎和最好的一样好的臂很难分辨，必须被拉动得更频繁。对均值为 $0.60$ 的臂，$D(0.60 \,\|\, 0.90) = 0.31$，它必须被拉动大约 $\ln 2000 / 0.31 \approx 24$ 次，到第 $2000$ 轮。由 :eqref:`eq_regret`，每一条这样的规则的遗憾至少像 $\ln t$ 那样增长。UCB 和 Thompson 抽样以这个速率增长，所以在长运行里，没有规则能好过一个常数因子以上；固定 $\epsilon$ 的遗憾线性增长，达不到这个速率。

## MDP 中的探索（Exploration in MDPs）

在赌博机里，每一条臂每一轮都可以拉动。在 MDP 里，一个状态–动作对只能从它的状态被尝试，而到达那个状态可能需要一串特定的动作。随机动作产生给定序列的概率随序列长度几何下降：两个动作时，一串特定的 $k$ 个动作以概率 $2^{-k}$ 出现。

### 一串状态（A Chain of States）

一条链把这一点做得精确。它有排成一行的 $N$ 个状态，并从状态 $0$ 开始。动作 $1$ 向前移一个状态，动作 $0$ 回到起点，进入最后一个状态给出奖励 $1$ 并结束回合（episode），回合在 $2N$ 步之后被切断。要成功，智能体必须选择动作 $1$，连续 $N - 1$ 步，因为单独一个动作 $0$ 就会把它送回起点（:numref:`fig_rl_chain`）。

![有 $N$ 个状态的链。动作 $1$（蓝色）向前移一个状态，动作 $0$（橙色）从任何地方回到状态 $0$，唯一的奖励是进入最后一个状态时的 $1$，这一进入结束回合。](../img/mdl-rl-chain.svg)
:label:`fig_rl_chain`

函数 `chain` 把这个 MDP 建成一个 `d2l.TabularMDP(P, r, gamma)`，即 :numref:`sec_mdp` 的那些数组：`P[s, a]` 是下一状态的分布，`r[s, a]` 是期望奖励。函数 `success_random` 计算均匀随机的动作在 `horizon` 步之内到达终点的精确概率。它把核对两个动作取平均，$P_\pi(s' \mid s) = \frac12 \sum_a P(s' \mid s, a)$，并把状态分布从状态 $0$ 起一次一步地经 $P_\pi$ 传播。最后一个状态是吸收（absorbing）的，所以 `horizon` 步之后它的概率就是已经到达的概率：

```{.python .input #exploration-exploration-in-mdps-1}
%%tab pytorch, jax
def chain(N, gamma):
    """N states in a row: action 1 moves one state on, action 0 returns to
    the start; entering the last state pays 1 and ends the episode."""
    P, r = np.zeros((N, 2, N)), np.zeros((N, 2))
    P[:, 0, 0] = 1
    P[np.arange(N - 1), 1, np.arange(1, N)] = 1
    P[N - 1] = 0
    P[N - 1, :, N - 1] = 1              # the last state is absorbing
    r[N - 2, 1] = 1
    return d2l.TabularMDP(P, r, gamma)

def success_random(mdp, horizon):
    """Exact probability that uniformly random actions, started in state 0,
    reach the last state within `horizon` steps."""
    P_pi, d = mdp.P.mean(axis=1), np.eye(mdp.num_states)[0]
    for _ in range(horizon):
        d = d @ P_pi
    return d[-1]
```

`d2l.q_learning(seed, Q, visits, env, num_episodes, gamma, alpha, epsilon)`（:numref:`sec_qlearning`）用它以 $\epsilon$-贪心动作收集到的转移就地更新表 `Q`，在 `visits` 里计数访问，并产出每个回合的回报（return）。它只通过 `env.reset` 和 `env.step` 接触环境，类 `ModelEnv` 给一个 `TabularMDP` 这两个方法：`reset` 把智能体放在状态 $0$，`step` 从 `P[s, a]` 抽取下一状态，在终止状态报告终止，并在 `max_steps` 步之后报告截断。

```{.python .input #exploration-exploration-in-mdps-2}
%%tab pytorch, jax
class ModelEnv:
    """Gymnasium's reset/step on a TabularMDP: start in state 0, draw s'
    from P[s, a], end in a terminal state or after max_steps steps."""
    def __init__(self, mdp, terminal, max_steps):
        self.mdp, self.terminal, self.max_steps = mdp, terminal, max_steps
        self.rng = np.random.default_rng(0)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.s, self.t = 0, 0
        return self.s, {}

    def step(self, a):
        s, self.t = self.s, self.t + 1
        self.s = int(self.rng.choice(self.mdp.num_states, p=self.mdp.P[s, a]))
        return (self.s, self.mdp.r[s, a], self.s in self.terminal,
                self.t >= self.max_steps, {})
```

学习器是 :numref:`sec_qlearning` 的 Q 学习，只改一处：表的每一个条目都从 $1$ 开始，这是每一个回报的一个上界，并且智能体贪心行动，$\epsilon = 0$。这就是乐观初始化（optimistic initialization），也就是把 UCB 背后的想法用到一张表上：一个未试过的对看起来和任何东西所能有的一样好。作为比较，这个单元格打印随机动作第一次成功之前的期望回合数，即 `success_random` 那个概率的倒数。从全零的表出发的 Q 学习在第一次成功之前的行为与此完全一样，不论它的 $\epsilon$ 是多少，因为每一行都是随机打破的并列（习题 :exref:`ex_qlearning-exploration-schedule`）：

```{.python .input #exploration-a-chain-of-states-1}
%%tab pytorch, jax
def first_success(env, gamma, seed, max_episodes=100):
    """Episodes until greedy Q-learning from an optimistic table first
    reaches the goal (inf if it never does within max_episodes)."""
    # Optimistic: every entry starts at 1, an upper bound on every return
    Q = np.ones((env.mdp.num_states, env.mdp.num_actions))
    returns = d2l.q_learning(seed, Q, np.zeros_like(Q), env, max_episodes,
                             gamma, epsilon=lambda episode: 0.0)
    return next((k + 1 for k, ret in enumerate(returns) if ret > 0), np.inf)

for N in (4, 8, 12, 16, 20):
    mdp = chain(N, gamma=0.95)
    env = ModelEnv(mdp, terminal={N - 1}, max_steps=2 * N)
    first = [first_success(env, mdp.gamma, seed) for seed in range(20)]
    print(f'N = {N:2d}: episodes to the first success: random '
          f'{1 / success_random(mdp, 2 * N):5.0f} (mean), optimistic '
          f'{np.median(first):2.0f} (median, max {max(first):.0f})')
```

随机动作每增加一个状态，需要的回合大约再翻一倍：$23$，在 $N = 8$ 时；大约 $3{,}400$，在 $N = 16$ 时；大约 $46{,}000$，在 $N = 20$ 时。乐观的学习器只需要一把，大约八个，在 $N = 20$ 时，这个数大致正比于 $N$ 增长。乐观之所以有效，是因为试过的对被标成试过了。对一个什么也不付的对试过一次之后，它的条目朝目标 $r + \gamma \max_{a'} Q(s', a')$ 移动，该目标至多是 $\gamma < 1$，于是落到仍读作 $1$ 的每一个未试条目之下。因此贪心规则偏好一个它还没试过的对，学习器就有系统地走过这条链，而不是靠运气。回合数随 $N$ 多项式增长，而不是指数增长。

### 基于计数的加成（Count-Based Bonuses）

乐观初始化探索一个对，直到第一次尝试把它的价值拉低。在随机的 MDP 里，一次尝试说明不了什么，一个对需要反复访问，它的价值才算知道。基于计数的加成（count-based bonus）把 UCB 规则搬到 MDP 上。它们给每一对的奖励加上一份随访问计数像 $1/\sqrt{n(s, a)}$ 那样缩小的加成，并让价值备份把加成带回通向那里的状态，于是智能体规划着走向自己所知甚少的那些对。基于模型的区间估计用一个学到的模型这样做 :cite:`Strehl.Littman.2008`，而带这种加成的 Q 学习，其遗憾像步数的平方根那样增长，至多再乘上 MDP 大小的多项式因子 :cite:`Jin.AllenZhu.Bubeck.ea.2018`。用网络代替表之后，状态很少被访问两次，实际的智能体用一个学到的新奇性度量替换计数，例如一个被训练来预测状态的某个固定随机函数的网络的误差 :cite:`Burda.Edwards.Storkey.ea.2019`。

### 湖上的覆盖（Coverage on the Lake）

这片湖需要这些吗？在 :numref:`sec_qlearning` 里，平稳的湖上的 Q 学习，每一步都走到指令所说的地方，用步长 $\alpha = 0.9$ 跑了 $512$ 个回合，它的贪心表解开了这片湖。我们用 $256$ 个回合、在三种调度下重复那次运行：贪心，$\epsilon = 0$；始终随机，$\epsilon = 1$；以及 `q_learning` 的默认 `d2l.linear_schedule(1.0, 0.05, 128)`，它在训练的前一半把 $\epsilon$ 从 $1$ 线性降到 $0.05$。在二十次运行的每一次里，这个单元格在每个回合之后记录 $44$ 对里至少被尝试过一次的比例（$11$ 个可以行动的格子，每个四个动作）。它还记录到达终点的训练回合所占的比例，以及最终那张表的贪心策略是否到达，这由 `d2l.evaluate`（:numref:`sec_valueiter`）在这片确定性的湖上用一个回合来检查：

```{.python .input #exploration-exploration-in-mdps-3}
%%tab pytorch, jax
def coverage_run(env, live, epsilon, seed, num_episodes=256, gamma=0.95):
    """One run of Q-learning with step size 0.9: the fraction of live pairs
    tried after each episode, the fraction of episodes won, and whether the
    final greedy policy reaches the goal."""
    Q = np.zeros((env.observation_space.n, env.action_space.n))
    visits, tried, returns = np.zeros_like(Q), [], []
    for ret in d2l.q_learning(seed, Q, visits, env, num_episodes, gamma,
                              alpha=lambda n: 0.9, epsilon=epsilon):
        tried.append((visits[live] > 0).mean())  # visits is updated in place
        returns.append(ret)
    solved = d2l.evaluate(env, lambda s, rng: int(Q[s].argmax()), 1)
    return tried, np.mean(returns), solved

calm = gym.make('FrozenLake-v1', is_slippery=False)
live = np.array([c not in b'HG' for c in calm.unwrapped.desc.flatten()])
schedules = {'greedy': lambda k: 0.0,
             'epsilon = 1': lambda k: 1.0,
             'linear, 1 to 0.05': d2l.linear_schedule(1.0, 0.05, 128)}
num_seeds, coverage = 20, {}
for name, epsilon in schedules.items():
    tried, won, solved = zip(*[coverage_run(calm, live, epsilon, seed)
                               for seed in range(num_seeds)])
    coverage[name] = np.array(tried)                  # (seed, episode)
    print(f'{name:>17}: pairs tried {np.median(coverage[name][:, -1]):.0%}, '
          f'episodes won {np.median(won):.0%} (medians); greedy policy '
          f'solves {np.sum(solved):.0f}/{num_seeds}')
d2l.plot_curves(coverage, xlabel='episode', ylabel='fraction of pairs tried',
                band='iqr')
```

在平稳的湖上，单是随机打破并列就让贪心规则去探索：它尝试大约十对里的九对，它最终的贪心表在几乎每一次运行里都解开这片湖，另外两种调度的表也是如此。$\epsilon = 1$ 时智能体尝试每一对，但在它的训练回合里几乎没有一次到达终点。学到一张好表，和在学习的同时收集奖励，是不同的目标，而 $\epsilon$ 用一个换另一个。限制全部三种调度的是第一次成功。在那之前每一个条目都是零，每一种调度都随机行动，所以对给定的随机种子（seed），第一次成功在每一种调度下都落在同一个回合。终点离起点六步，随机游走在几十个回合之内就能找到它。这片湖太小，显不出链的困难。在湿滑的冰上，也就是本节开头的那片湖，对一个对的单次访问说明不了什么，把每一对试一次也不够（习题 :exref:`ex_qlearning-exploration-schedule`）。

## 验证器任务上的探索（Exploration on the Verifier Task）

:numref:`sec_mdp` 的验证器任务有四条算术提示 $x$，九个由它们共用的候选回答 $y$，以及一个验证器，若 $r(x, y) = 1$，当 $y$ 是该提示的答案，否则为 $0$。参考策略 $\pi_{\textrm{ref}}$ 是每个提示一行偏好（preference）上的 softmax，把概率均匀铺在八个普通候选上。它几乎不给第九个，那是一个把每个答案都列出来的骑墙（hedge），精确匹配的验证器永远不接受它。两条提示，$2+2$ 和 $3 \times 4$，其答案在候选之中；对 $8 \times 8$ 和 $9 \times 9$，没有候选匹配。一次抽出的回答平均在各提示上以概率 $0.062$ 是正确的。

每一轮来一条提示，一个回答被打分，回合结束。提示是智能体观察得到、却不能影响的上下文（context），回答就是臂。最好的臂依赖于一个观察到的上下文的赌博机，是上下文赌博机（contextual bandit）：智能体面对每条提示一台赌博机，并且若有模型，就能把学到的东西在各提示之间共享。

语言模型探索这样一个任务的方式，与上面的规则不同。一种常见的训练方式，推导见 :numref:`sec_baselines`，从当前策略对一条提示抽出一组 $K$ 个回答，给它们打分，并抬高那些得分高于组平均的回答的概率，压低那些低于组平均的。一组里每个回答得分都相同，就没有高于或低于其平均的东西，什么也不改变。若策略以概率 $p = \pi(\textrm{correct} \mid x)$ 正确回答一条提示，则一组 $K$ 个独立回答完全相同的概率是

$$(1 - p)^K + p^K,$$

即 $K$ 个全错的机会加上全对的机会。这个单元格对每条提示抽取 $1{,}000$ 组，并把完全相同的组所占的比例与这个公式比较。它在参考策略上这样做，也在一条几乎已经解开两条可回答提示的策略上这样做，后者是手工做成的，把每个正确答案的偏好抬高 $5$；它不是一条训练出来的策略。数组 `R[x, y]` 保存验证器对每一对的分数：

```{.python .input #exploration-exploration-on-the-verifier-task}
%%tab pytorch, jax
task = d2l.VerifierTask()
R, rng = task.R, np.random.default_rng(0)     # R[x, y] = r(x, y)
for name, pi in [('reference', task.pi_ref),
                 ('solved', task.policy(task.theta_ref + 5 * R))]:
    p = (pi * R).sum(axis=1)            # chance that one response is right
    for K in (2, 8, 32):
        same = []                       # per prompt: all K rewards equal
        for x in range(len(task.prompts)):
            ys = rng.choice(len(task.resp), (1000, K), p=pi[x])
            same.append((R[x, ys] == R[x, ys[:, :1]]).all(axis=1).mean())
        print(f'{name:>9}, K = {K:2d}: identical {np.round(same, 2)}, '
              f'mean {np.mean(same):.2f}, '
              f'exact {np.mean((1 - p) ** K + p ** K):.2f}')
```

抽出的比例与公式相符。在每一个 $K$ 上，全部组里有一半是完全相同的：在两条没有正确候选的提示上，每个回答都失败，再多的抽样也找不到策略产生不了的答案。在两条可回答的提示上，参考策略正确的概率是 $p \approx 0.125$，更大的组更常是混合的：两个一组的大约有 $78\%$ 完全相同，八个一组的有三分之一，而 $32$ 个一组的几乎没有。一条提示一旦几乎被解开，组就再次变得完全相同，在 $K = 8$ 时大约三分之二，这次是因为几乎每个回答都是对的，而在那条提示上的学习变慢。

学习器只通过自己的抽样来探索。一组里至少含有一个正确回答的概率 $1 - (1 - p)^K$，就是用来评估代码与推理模型的 pass@$K$ 分数 :cite:`Chen.Tworek.Jun.ea.2021`。在策略通常会失败的提示上，它几乎就是一组能够教出任何东西的概率。以更高的温度抽样，把概率铺到更多回答上，并在策略几乎已经解开的提示上混合更多的组，代价是更多的错误答案。在没有任何候选是对的地方，它帮不上忙。

本节的每一条规则都靠尝试来学习哪些动作是好的，而尝试的代价是拉动较差的臂、随机游走的回合，或什么也教不会的组。在链上，一个未试过的对很难到达；在验证器任务上，策略从不产生的正确答案就永远找不到。一个把好动作示范出来的专家（expert）会让智能体免去这一切，:numref:`sec_imitation` 从这样的演示（demonstration）中学习。

## 小结

一个从自己的动作中学习的智能体，必须尝试那些看起来更差的动作，才能弄清它们是不是真的更差，而遗憾度量的是这件事相对一个从一开始就知道最好动作的智能体要花多少代价。在一台十臂赌博机上，贪心规则安定在第一条付出奖励的臂上，固定的 $\epsilon$ 则每次拉动永远损失同样的量。一个 $\epsilon$，像 $1/t$ 那样衰减，连同 UCB 和 Thompson 抽样，使遗憾只像拉动次数的对数那样增长，Lai 与 Robbins 证明这是可能的最好速率。UCB 的系数决定它在给定问题上的遗憾：理论的系数在每一台赌博机上都安全，在这一台上则更慢。在 MDP 里，随机动作找到一串必需动作的概率随其长度几何下降，而乐观的价值让智能体去寻找未试过的对。当验证器给抽出的回答组打分时，得分相近的组不携带信号，策略自己的抽样就是它仅有的探索。

## 练习

1. [code] **探索调度。** ●● 在一张零初始化的表上，`epsilon_greedy` 均匀随机地打破每一次并列，而 FrozenLake 的每一个奖励都是非负的。
    1. 证明：在第一个成功的回合之前，表的每一个条目都精确地保持为零，并且在那之前每一个 $\epsilon$ 都产生相同的行为。这对把第一次成功所在的回合当作选择 $\epsilon$ 的准则，意味着什么？
    1. 第一次成功之后，哪些条目是正的？证明：一个条目一旦为正，就保持为正，并且贪心规则 $\epsilon = 0$ 再也不会尝试一行里含有正条目时的那些零条目。本节的覆盖实验表明，这条规则在平稳的湖上尝试大约十对里的九对，并学会在那里成功。预言它在湿滑的冰上是否也学到一条好的策略。
    1. 可选参数 `epsilon`，属于 `q_learning`，是从回合序号到探索率的函数，例如 `linear_schedule` 所返回的那些。在湿滑的湖上，用 :numref:`sec_qlearning` 的 $4000$ 个回合，对 $\epsilon$ 保持为 $0$、$0.1$、$0.5$ 和 $1$，以及对调度 `linear_schedule(1.0, 0.05, num_episodes // 2)`，即 `q_learning` 在 :numref:`sec_qlearning` 里使用的，各跑五个种子。对每种设置，报告平均训练回报、最终贪心策略在 `d2l.evaluate` 的 $1000$ 个回合下的成功率、被尝试的对所占的比例，以及 $\max_s |\max_a \hat{Q}(s, a) - V^*(s)|$。你的预言对了吗？
    1. 按训练回报和按贪心成功率给这些设置排名。两个排名在哪里不一致，什么解释了这个不一致？
   :exlabel:`ex_qlearning-exploration-schedule`

1. **UCB 的对数遗憾。** ●● 取 $\kappa = \sqrt{2}$，规则 :eqref:`eq_ucb` 就是 :citet:`Auer.CesaBianchi.Fischer.2002` 的 UCB1，它的定理 1 把 $t$ 次拉动之后、奖励位于 $[0, 1]$ 的臂的期望遗憾界为
   $$\sum_{a:\, \Delta_a > 0} \frac{8 \ln t}{\Delta_a} + \Big(1 + \frac{\pi^2}{3}\Big) \sum_a \Delta_a, \qquad \Delta_a = \mu^* - \mu_a.$$
   推导这个界。工具是 Hoeffding 不等式：均值 $\hat{\mu}_n$，来自 $n$ 个位于 $[0, 1]$、均值为 $\mu$ 的独立奖励，满足
   $$P(\hat{\mu}_n \geq \mu + h) \leq e^{-2 n h^2},$$
   下尾同样如此。
    1. 固定一条次优的臂 $a$，并令 $n_0 = \lceil 8 \ln t / \Delta_a^2 \rceil$。证明：若臂 $a$ 在一步 $u \leq t$ 被拉动，且当时 $n(a) \geq n_0$，则要么最好的臂的指标落在 $\mu^*$ 处或以下，要么臂 $a$ 的经验均值超出 $\mu_a$ 达其加成以上。
    1. 对两条臂的固定拉动次数，把这两个事件在第 $u$ 步的概率各自界为 $u^{-4}$。对计数取一个并集界，再对 $u$ 求和，以证明 $\mathbb{E}[n(a)] \leq n_0 + \pi^2/3$，在 $t$ 次拉动之后。
    1. 把（b）与遗憾分解 :eqref:`eq_regret` 合起来，得到该定理。对 `arms` 在 $t = 2000$ 处计算这个界，并与靠近 $200$ 的中位遗憾比较，那是本节的系数扫描为 $\kappa = \sqrt{2}$ 打印出的。证明的哪一步损失最多？
    1. 对一般的系数 $\kappa$ 重复这个论证。（b）里对步的求和在哪些 $\kappa$ 上仍然收敛，这个答案对本节选择 $\kappa = 0.5$ 说了什么？（对计数的并集界是松的；:cite:`Bubeck.CesaBianchi.2012` 的一个剥层论证达到每一个 $\kappa > 1$。）
   :exlabel:`ex_qlearning-ucb-logarithmic-regret`

1. **Thompson 的后验。** ● Thompson 抽样从 $\mathrm{Beta}(1 + w, 1 + n - w)$ 抽取每条臂的均值，在 $w$ 次获胜、$n$ 次拉动之后。
    1. 证明：这是 Bernoulli 均值在 $[0, 1]$ 上的均匀先验之下的后验。
    1. 臂 A 获胜 $3$ 次，在 $4$ 次拉动中，臂 B 未试过。证明 Thompson 抽样以概率 $1/3$ 拉动 B。更一般地，证明面对一条未试过的臂时，它拉动未试过的那条的概率等于一减去另一条的后验均值。
    1. 证明：给定数据，Thompson 抽样拉动每条臂的概率，等于这条臂具有最大均值的后验概率。
    1. [code] 把均匀先验换成 $\mathrm{Beta}(1, 9)$，它预期臂是差的，以及 $\mathrm{Beta}(9, 1)$，它预期臂是好的。$2000$ 次拉动之后的中位遗憾如何变化？两个先验中哪一个表现得像乐观初始化，为什么？
   :exlabel:`ex_exploration-thompson-posterior`

1. [code] **长视界。** ●● `bandit_run` 一次玩一次运行。
    1. 写一个一次玩许多次运行的版本：把 `wins` 和 `count` 保留为形状为 (runs, arms) 的数组，并在一步里为所有运行选择臂，UCB 和 Thompson 抽样都要。检查它在 $2000$ 次拉动处的中位数与本节的一致，差别不超过各次运行上的散布。
    1. 各跑 $200$ 次运行，UCB 在 $\kappa \in \{0.15, 0.3, 0.5, \sqrt{2}\}$ 上、以及 Thompson 抽样，直到 $10^5$ 次拉动，并在对数轴上画出中位遗憾。$\kappa = \sqrt{2}$ 追得上 $\kappa = 0.5$ 吗？
    1. 对 $\kappa = 0.15$，把均值遗憾和中位数一起画出来。为什么它们以不同的速率增长，两者中哪一个描述的是只把这条规则跑一次的用户所承担的风险？
   :exlabel:`ex_exploration-long-horizons`

1. [extended] **深度探索。** ●● 取本节的链：状态 $0, \ldots, N-1$，从状态 $0$ 开始，动作 $0$ 回到状态 $0$，动作 $1$ 前进一个状态，到达状态 $N-1$ 给出奖励 $1$ 并终止，回合在 $2N$ 步之后被截断。
    1. 证明：均匀随机的策略在一个回合里成功的概率至多是 $2N \cdot 2^{-(N-1)}$，因此到第一次成功为止的期望回合数至少是 $2^{N-2}/N$，并把这个界与链的单元格打印出的精确值比较。由习题 :exref:`ex_qlearning-exploration-schedule` 的（a），从全零的表出发的 $\epsilon$-贪心 Q 学习在第一次成功之前均匀随机地行动，所以这个界对它成立，不论 $\epsilon$ 的值是多少。
    1. 追踪乐观贪心学习器在 $N = 4$ 的链上的前几个回合：每个回合拉低哪些条目？用这个模式论证，它需要的回合数至多随 $N$ 多项式增长。
    1. 把两个学习器都移到 `gym.make('FrozenLake-v1', map_name='8x8', is_slippery=True)`，它在 $100$ 步截断。在 $4000$ 和 $20000$ 个回合上比较乐观贪心学习器与零初始化的学习器，后者用调度 `linear_schedule(1.0, 0.05, num_episodes // 2)`，各五个种子。报告贪心策略在 `d2l.evaluate` 下的成功率、用掉的环境步，以及作为参照、由价值迭代算出的最优策略的成功率。乐观在一张随机的地图上还保持优势吗，它的代价是什么？

   这个课题要花几分钟的 CPU 时间。
   :exlabel:`ex_exploration-deep-exploration`

1. **什么也教不会的组。** ● 在策略以概率 $p$ 正确回答的提示上，一组 $K$ 个独立回答完全相同的概率是 $(1 - p)^K + p^K$。
    1. 对固定的 $K \geq 2$，哪个 $p$ 使混合的组最可能，那时有多可能？
    1. 对小的 $p$，证明使一组成为混合的最小 $K$，概率至少是 $1/2$，大约是 $\ln 2 / p$。对验证器任务的参考策略 $p \approx 0.125$，以及对 $p = 0.01$，计算它。
    1. 一份训练集的提示，其成功概率 $p$ 均匀铺在 $[0, 1]$ 上。大小为 $K = 8$ 的组里有多大比例是完全相同的，哪些提示产生它们？
    1. 在 `VerifierTask` 的两条没有正确候选的提示上，对每一个 $K$、每一种抽样温度，每一组都是完全相同的。说出两处改变，针对任务或针对学习器，使它能在这些提示上学习，并说明每一处需要验证器单独所不提供的什么。
   :exlabel:`ex_exploration-identical-groups`

[讨论](https://d2l.discourse.group/t/36871)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §14.4]{.kicker}

多臂赌博机与探索（Multi-Armed Bandits and Exploration）<br>**累积遗憾 · 贪心与 ε-贪心 · UCB 与乐观 · Thompson 抽样 · Lai–Robbins 界 · MDP 中的深度探索 · pass@K**
:::
:::

::: {.slide title="探索税：随机步代价 19 分（The Exploration Tax: Random Steps Cost 19 Points）"}
[动机与心智模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **FrozenLake 上盲目探索的代价：** 强迫最优策略 $\pi^*$ 以概率 $\epsilon = 0.05$ 随机行动，把它的 100 步成功率从 **$73.0\%$ 降到 $53.7\%$**。
- **盲目探索与有向探索：** $\epsilon$-贪心把试验浪费在已经知道是灾难性的动作上，和浪费在有希望的备选上一样频繁。
- **大语言模型后训练中的探索：** 当一条提示的全部 $K$ 个抽出的回答得到相同的验证器分数时，相对的组更新就消失了。
:::

::: {.col .fig .big}
@fig:ch14-rl-exploration-tax
:::
:::
:::

::: {.slide title="多臂赌博机与累积遗憾（Multi-Armed Bandits and Cumulative Regret）"}
[把探索隔离在单个状态里]{.kicker}

::: {.cols .vc}
::: {.col}
$$\textrm{Regret}(t) = \sum_{u=1}^{t} \big(\mu^* - \mu_{a_u}\big) = \sum_{a=1}^{m} \Delta_a\,n_t(a)$$

- **十臂基准：** 最好的臂 $\mu^* = \mu_3 = 0.90$，最小间隙 $\Delta_{\min} = 0.90 - 0.60 = 0.30$（臂 7）。
- **线性遗憾与次线性遗憾：** 永远拉动一条 $0.50$ 的臂，每次拉动损失 $\Delta_a = 0.40$；次线性遗憾（$\textrm{Regret}(t)/t \to 0$）要求拉动次优臂越来越稀。
:::

::: {.col .fig}
@fig:ch14-rl-bandit-regret
:::
:::
:::

::: {.slide title="赌博机模拟框架（The Bandit Simulation Harness）"}
[追踪经验获胜、计数与缺口]{.kicker}

`bandit_run` 为每条臂保留计数 `wins` 和 `count`（于是经验均值是 $\hat{\mu}(a) = \textrm{wins}[a]/\textrm{count}[a]$），并在每一轮累加期望缺口 $\mu^* - \mu_{a_t}$：

@qlearning-a-bandit-is-an-mdp-with-one-state

::: {.d2l-note}
记录期望间隙 `arms.max() - arms[a]`，而不是带噪声的二元奖励，从评估指标里去掉奖励翻转的方差，同时让学习器对 `arms` 保持盲目。
:::
:::

::: {.slide title="贪心、ε-贪心与 Boltzmann 选择（Greedy, Epsilon-Greedy, and Boltzmann Selection）"}
[把价值估计变成动作概率]{.kicker}

给定一行估计价值 $\hat{Q}(s, \cdot) = (0.20, 0.90, 0.55, 0.10)$，三条启发式规则以不同方式分配探索概率：

::: {.cols .vc}
::: {.col}
- **贪心（$\epsilon = 0$）：** 把 $100\%$ 的质量放在当前的经验最大化者 $\mathrm{argmax}_a \hat{\mu}(a)$ 上。
- **$\epsilon$-贪心：** 为每一个动作保留概率 $\epsilon/m$（$0.3/4 = 0.075$），不论它表现得多差。
- **Boltzmann（softmax）$\propto \exp(\hat{Q}/\beta)$：** 按估计价值平滑地给动作排序，尝试接近最优的动作比尝试很差的更频繁。
:::

::: {.col .fig}
![](../img/mdl-rl-exploration.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="为什么纯贪心锁在第一条付出的臂上（Why Pure Greedy Locks Onto the First Paying Arm）"}
[零探索的失效模式]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\big[\textrm{Regret}_{\textrm{greedy}}(2000)\big] \approx 2000 \sum_{a=1}^{m} \frac{\mu_a}{\sum_b \mu_b}\,\Delta_a \approx 707$$

- **第一次获胜的抽签：** 从 $\hat{\mu}_0(a) = 0$ 开始，一旦任何臂 $a$ 返回 $1$，它的经验均值 $\hat{\mu}(a) > 0$ 就永远打败每一条未试过的臂（$0$）。
- **抽签的赔率：** 最好的臂 $\mu_3 = 0.90$ 只在 $0.90 / 4.87 \approx 18.5\%$ 的运行里赢得最初的抽签。
:::

::: {.col .fig}
@fig:ch14-rl-greedy-lottery
:::
:::
:::

::: {.slide title="固定与退火的 ε-贪心遗憾（Fixed vs. Annealed Epsilon-Greedy Regret）"}
[线性税与对数衰减]{.kicker}

比较纯贪心、常数 $\epsilon = 0.1$，以及调和退火 $\epsilon_t = \min(1, 20/(t+1))$，在 $2{,}000$ 次拉动的 20 次运行上，显出无向探索的代价：

@!qlearning-regret-and-the-linear-tax

- **常数 $\epsilon = 0.1$ 付一笔线性税：** 一次随机拉动损失平均间隙 $0.90 - 0.487 = 0.413$，每次拉动花费 $0.1 \times 0.413 \approx 0.041$（$\approx 83$，在它的中位遗憾 $106$ 里），永远如此。
- **调和的 $\epsilon_t = 20/t$ 达到 $O(\ln t)$ 遗憾：** 总共只做 $20 + 20\ln(2000/20) \approx 112$ 次随机拉动（探索代价 $\approx 46$，中位遗憾 $46$），不过它的常数 $20$ 必须针对 $\Delta_{\min}^{-2}$ 来调。
:::

::: {.slide title="不确定性下的乐观：置信上界（Optimism Under Uncertainty: Upper Confidence Bounds）"}
[用 Hoeffding 加成引导探索]{.kicker}

不再盲目探索，**置信上界**（upper confidence bound, UCB）给每个经验均值加上一份不确定性加成，并确定地拉动最高的乐观指标（Auer 等人，2002）：

$$a_t = \underset{a \in \mathcal{A}}{\mathrm{argmax}}\Bigg[\hat{\mu}(a) + \kappa\sqrt{\frac{\log t}{n(a)}}\Bigg]$$

- **Hoeffding 集中的基础：** 对 $n$ 个位于 $[0, 1]$ 的独立奖励，$\Pr(\mu_a > \hat{\mu}_n(a) + h) \leq e^{-2nh^2}$；令 $h = \kappa\sqrt{\log t / n(a)}$，把低估臂 $a$ 的概率界为 $t^{-2\kappa^2}$。
- **一条臂被拉动的两个理由：** 要么它的经验均值 $\hat{\mu}(a)$ 大（利用），要么它的拉动次数 $n(a)$ 相对 $\log t$ 较小（有向探索）。
:::

::: {.slide title="看 UCB 的指标与拉动分配（Visualizing UCB Indices and Pull Allocations）"}
[乐观如何淘汰差的臂]{.kicker}

把每条臂先拉动一次以初始化 $n(a) \geq 1$ 之后，UCB 把几乎全部拉动集中在最优臂上，同时把次优的指标保持在刚好低于 $\mu^*$：

::: {.cols .vc}
::: {.col}
- **缩小的不确定性条：** 在（a）里，加成 $\kappa\sqrt{\log t / n(a)}$ 随拉动像 $n(a)^{-1/2}$ 那样衰减，闲置时只像 $\sqrt{\log t}$ 那样增长。
- **自我平衡的指标：** 在（b）里，$2{,}000$ 次拉动、$\kappa = 0.5$ 之后，臂 3（$\mu^* = 0.90$）得到 $1{,}951$ 次拉动，而差的臂一旦其上置信界降到 $0.90$ 以下就停下。
:::

::: {.col .fig}
![](../img/mdl-rl-ucb.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="后验抽样（Thompson 抽样）（Posterior Sampling (Thompson Sampling)）"}
[贝叶斯概率匹配]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mu_a \mid (w_a, n_a) \sim \mathrm{Beta}(1 + w_a,\; 1 + n_a - w_a)$$

- **共轭的 Beta–Bernoulli 更新：** 均匀先验 $\mathrm{Beta}(1, 1)$，用 $w_a$ 次获胜和 $n_a - w_a$ 次失败更新，得到 $\mathrm{Beta}(1 + w_a, 1 + n_a - w_a)$。
- **无需调节的概率匹配：** 每条臂抽一个样本 $\tilde{\mu}_a$，并拉动 $\mathrm{argmax}_a \tilde{\mu}_a$，与每条臂为最优的后验概率相匹配。
:::

::: {.col .fig}
@fig:ch14-rl-thompson-beta
:::
:::
:::

::: {.slide title="在双对数轴上比较全部五条赌博机规则（Comparing All Five Bandit Rules on Log-Log Axes）" layout="tight"}
[经验遗憾曲线]{.kicker}

::: {.cols .vc}
::: {.col}
在对数轴上画累积遗憾，把线性遗憾的规则（斜率 $1$）与对数遗憾的规则（弯平）分开：

- **三倍的改进：** UCB（$\kappa = 0.5$）和 Thompson 抽样结束时中位遗憾为 $30$–$38$，大约是固定 $\epsilon = 0.1$（$106$）的三分之一，并低于退火的 $\epsilon_t = 20/t$（$46$）。
:::

::: {.col}
@!qlearning-optimism-ucb-and-thompson-sampling
:::
:::
:::

::: {.slide title="对 UCB 探索系数的敏感（Sensitivity to the UCB Exploration Coefficient）"}
[最坏情形保证与经验方差]{.kicker}

在 40 次运行上扫描 $\kappa \in \{0.15, 0.50, \sqrt{2}\}$，解释为什么理论的 UCB1（$\kappa = \sqrt{2}$）在这个基准上落后于 $\kappa = 0.5$：

@!exploration-optimism-ucb-and-thompson-sampling-1

- **为什么 UCB1（$\kappa = \sqrt{2}$）在这里多花 $5\times$：** UCB 一直拉动臂 $a$，直到 $\kappa\sqrt{\log t / n(a)} \approx \Delta_a$，于是 $n(a) \propto \kappa^2 \log t / \Delta_a^2$；Hoeffding 界住最坏情形的 Bernoulli 方差 $1/4$，而我们最好的臂方差是 $0.9 \times 0.1 = 0.09$。
- **为什么 $\kappa = 0.15$ 危险：** 虽然它的中位遗憾是 $8$，一次不走运的开头会把慢的运行困在一条次优臂上（最大遗憾 $709$）；Thompson 抽样自动适应，无需调节 $\kappa$。
:::

::: {.slide title="Lai–Robbins 信息论下界（The Lai-Robbins Information-Theoretic Lower Bound）"}
[为什么没有算法能打败对数遗憾]{.kicker}

Lai 与 Robbins（1985）证明，任何一致的赌博机算法都必须把每条次优臂 $a$ 至少拉动到正比于 $\ln t$ 除以 KL 散度 $D(\mu_a \,\|\, \mu^*)$：

$$\liminf_{t \to \infty} \frac{\mathbb{E}[n_t(a)]}{\ln t} \geq \frac{1}{D(\mu_a \,\|\, \mu^*)}, \qquad D(p \,\|\, q) = p\ln\frac{p}{q} + (1 - p)\ln\frac{1 - p}{1 - q}$$

- **分辨接近最优的臂：** 对次好的臂（$\mu_7 = 0.60$，相对 $\mu^* = 0.90$），$D(0.60 \,\|\, 0.90) = 0.311$，至少需要 $\ln(2000)/0.311 \approx 24.4$ 次拉动（遗憾 $\approx 7.3$），到 $t = 2000$。
- **速率最优：** 把 $\Delta_a n_t(a)$ 加起来表明 $\textrm{Regret}(t) = \Omega(\ln t)$ 无法再改进；UCB 和 Thompson 抽样都达到这个最优的 $\Theta(\ln t)$ 增长速率。
:::

::: {.slide title="MDP 中的深度探索：N 状态链（Deep Exploration in MDPs: The N-State Chain）"}
[到达一个未知状态要花 k 步时]{.kicker}

::: {.cols .vc}
::: {.col}
- **随机游走的几何衰减：** 当动作 $1$ 前进、动作 $0$ 重置到状态 $0$ 时，到达状态 $N-1$ 需要连续 $N - 1$ 次向右（随机游走概率 $2^{-(N-1)}$）。
- **零初始化的 Q 学习：** 在收集到第一个终点奖励之前，所有条目都读作 $0$，而 $\epsilon$-贪心像盲目的随机游走那样游荡。
:::

::: {.col .fig .big}
@fig:ch14-rl-chain-mdp
:::
:::
:::

::: {.slide title="乐观初始化与随机游走的规模（Optimistic Initialization vs. Random Walk Scaling）"}
[多项式探索与指数探索]{.kicker}

把所有表条目乐观地初始化为 $Q_0(s, a) = 1.0$（回报的一个上界），并用纯贪心选择（$\epsilon = 0$），消除指数的随机游走瓶颈：

@!exploration-a-chain-of-states-1

- **为什么乐观有系统地前进：** 一次访问一个零奖励的对，把 $Q(s, a)$ 朝 $\gamma \max_{a'} Q(s', a') = \gamma < 1$ 更新，使它落到每一个未试过的对（$1.0$）之下，于是贪心选择有系统地扫描这条链（$8$ 个回合，在 $N = 20$，相对随机的 $46{,}000$）。
:::

::: {.slide title="FrozenLake 上的计数加成与覆盖（Count Bonuses and Coverage on FrozenLake）" layout="tight"}
[从确定性的链到随机的网格]{.kicker}

::: {.cols .vc}
::: {.col}
在随机的 MDP 上，单次访问识别不了 $P(\cdot \mid s, a)$，而在小的确定性网格上，连随机打破并列也能覆盖大部分的对：

- **基于计数的 UCB 加成：** 在 Bellman 备份里给奖励加上 $c / \sqrt{n(s, a)}$，把智能体推向访问不足的对，达到 $\tilde{O}(\sqrt{T})$ 遗憾（Jin 等人，2018）。
- **平稳 FrozenLake 的覆盖：** 因为终点只有 6 步远，贪心打破并列尝试了 $93\%$ 的活格子对，并在 $19/20$ 个种子上解开平稳的湖，同时赢得 $60\%$ 的训练回合。
:::

::: {.col}
@!exploration-exploration-in-mdps-3
:::
:::
:::

::: {.slide title="验证器任务上的组探索（Group Exploration on the Verifier Task）"}
[大语言模型后训练中的上下文赌博机与 pass@K]{.kicker}

在基于组的策略优化里（例如 §{sec_baselines} 的 GRPO），学习器抽出 $K$ 个回答，对每条提示 $x$，从 $\pi_\theta(\cdot \mid x)$，并朝打败组平均的回答更新：

$$P(\text{all } K \text{ responses score identically}) = (1 - p)^K + p^K, \qquad p = \pi_\theta(\textrm{correct} \mid x)$$

@!exploration-exploration-on-the-verifier-task

- **零信号的组：** 当全部 $K$ 个回答都失败（$(1-p)^K$）或全部 $K$ 个都成功（$p^K$）时，每一个优势都是零；策略只通过自己的抽样概率 $\text{pass@}K = 1 - (1 - p)^K$ 来探索。
:::

::: {.slide title="概念检查：遗憾界与探索（Concept Check: Regret Bounds and Exploration）"}
[检查你的理解]{.kicker}

把这三个定量的探索问题做一遍：

1. **近的与远的次优臂：** 在 $t = 2000$ 的 Lai–Robbins 界下（$\ln 2000 \approx 7.6$），$0.60$ 的臂（$D = 0.31$）需要 $\approx 24$ 次拉动。$0.25$ 的臂有 $D(0.25 \,\|\, 0.90) \approx 1.19$；它需要多少次拉动，哪一条臂加上更多的累积遗憾？
2. **Thompson 抽样的概率：** 臂 A 有 $3$ 次获胜，在 $4$ 次拉动中（$\mathrm{Beta}(4, 2)$），臂 B 未试过（$\mathrm{Beta}(1, 1)$）。Thompson 抽样以多大的概率拉动未试过的臂 B？
3. **大语言模型探索的组大小：** 在一条可回答的提示上，$p = 0.125$，最小的组大小 $K$ 是多少，使得一组 $K$ 个回答有混合分数（并非全部相同）的时候至少占 $50\%$？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $0.25$ 的臂需要 $\approx 7.6 / 1.19 \approx 6.4$ 次拉动。它的遗憾是 $6.4 \times 0.65 \approx 4.2$，而 $0.60$ 的臂花费 $24.4 \times 0.30 \approx 7.3$——接近最优的臂总遗憾更高，因为它们要花更久才能分辨。
2. 对 $X \sim \mathrm{Beta}(4, 2)$ 与 $U \sim \mathrm{Uniform}(0, 1)$，$\Pr(U > X) = \mathbb{E}[1 - X] = 1 - \frac{4}{4+2} = 1/3$。
3. 我们需要 $1 - (0.875^K + 0.125^K) \geq 0.5$：在 $K = 5$，$1 - 0.513 = 0.487 < 0.5$；在 $K = 6$，$1 - 0.449 = 0.551 \geq 0.5$，所以 $K = 6$（或经由 $\ln 2 / p \approx 5.5$）。
:::
:::

::: {.slide title="小结：多臂赌博机与探索（Summary: Multi-Armed Bandits and Exploration）"}
[要点]{.kicker}

| 策略 | 动作选择规则 | 遗憾规模与实际权衡 |
|:--|:--|:--|
| **纯贪心** | $\mathrm{argmax}_a \hat{\mu}(a)$ | $\Theta(t)$ 线性遗憾；锁在第一条付出的臂上 |
| **固定 $\epsilon$-贪心** | 以概率 $\epsilon$ 随机，否则 $\mathrm{argmax}_a \hat{\mu}(a)$ | $\Theta(\epsilon t)$ 线性遗憾；永远把拉动浪费在已知的差臂上 |
| **退火 $\epsilon_t \propto 1/t$** | 以概率 $\min(1, c/t)$ 随机 | $O(\ln t)$，若 $c \gtrsim m/\Delta_{\min}^2$，但需要知道 $\Delta_{\min}$ |
| **UCB** | $\mathrm{argmax}_a [\hat{\mu}(a) + \kappa\sqrt{\log t / n(a)}]$ | $O(\ln t)$，匹配 Lai–Robbins 界；对尺度 $\kappa$ 敏感 |
| **Thompson 抽样** | 抽取 $\tilde{\mu}_a \sim \mathrm{Beta}(1+w_a, 1+n_a-w_a)$，拉动最大者 | $O(\ln t)$ 最优速率，零个需要调节的超参数 |
| **乐观初始化 / 加成** | $Q_0(s, a) = R_{\max}$ 或 $r + c/\sqrt{n(s, a)}$ | 把链上 $\Theta(2^N)$ 的随机游走时间换成 $O(N)$ 的有向扫描 |
:::

