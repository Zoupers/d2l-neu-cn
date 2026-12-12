# 从演示中学习（Learning from Demonstrations）
:label:`sec_imitation`

基础部分的每一个模型都从带标签的例子中学习：一幅图像和它的类别，一个句子和它的下一个词。上一节表明，当没有人提供标签、智能体必须靠尝试坏的动作来找到好的动作时，它损失多少。常常有人可以改为做给我们看。假设我们记录一位熟练的驾驶员看见什么、做了什么，每一时刻的相机图像，以及作为回应而选择的转向角。我们能否从这些对里训练一条驾驶策略，就像在 Fashion-MNIST 上训练一个分类器那样，以图像为输入、以转向角为标签？

Dean Pomerleau 在 1980 年代末于卡内基梅隆建造了这样一个网络。他的网络 ALVINN 只有单个隐藏层，把道路图像映射到一个转向方向，并驾驶一辆面包车沿路行驶 :cite:`Pomerleau.1989`；后来的一个版本看着一个人做，几分钟就学会了驾驶 :cite:`Pomerleau.1991`。这个方法现在叫做行为克隆（behavior cloning）。它既不需要环境的模型，也不需要奖励，只需要一位其选择可以被记录的专家，而它是今天从专家学习的最常见方式：在精选的回答上微调（fine-tuning）一个语言模型（language model）就是行为克隆，已有的文本是状态（state），下一个词元（token）是动作（action）。

Pomerleau 也看见了它的弱点。驾驶员把面包车保持在车道中央，所以记录里没有路肩的景象，也没有转回去的例子。一旦网络偏离，它看见的是从未被展示过的图像，于是他不得不合成道路的平移视图，并标上能把面包车转回去的转向。分类器（classifier）是在与训练时相似的输入上被检验的，但一条策略选择它接下来看见的输入。本节在湖上度量这件事的代价，表明这个代价如何随任务的长度增长，并改变数据，使专家给学习器自己到达的状态打标签。

```{.python .input #imitation-setup}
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

```{.python .input #imitation-learning-from-demonstrations}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #imitation-learning-from-demonstrations}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #imitation-learning-from-demonstrations-1}
%%tab pytorch, jax
import gymnasium as gym
```

## 行为克隆（Behavior Cloning）

一次演示（demonstration）是从一位专家记录下来的轨迹（trajectory）。行为克隆只保留专家访问过的状态和它在那里采取的动作；它不用奖励，也不用转移模型。在湖上，专家是最优策略 $\pi^*$，由价值迭代在 :numref:`sec_valueiter` 算出，所以在本节里 $\pi^*$ 既指最优策略，也指专家。我们用平稳的冰，每一条指令都把智能体移向意图的方向。于是专家在每个回合里都走同一条从起点到终点的六步路径，它的状态在湖上形成一根窄管，就像 Pomerleau 的记录里车道的中央。因为湖的模型是已知的，我们可以精确计算每一个成功率，并在没有抽样噪声的情况下把学习器与专家比较。

### 归约为分类（The Reduction to Classification）

下面的单元格把平稳的湖建成一个 `TabularMDP`，即数组 $P$ 和 $r$，以及折扣 $\gamma$，属于 :numref:`sec_mdp`，用 `d2l.value_iteration` 求解，并从 `mdp.backup` 读出专家，也就是施加于 $V^*$ 的 Bellman 算子，方法是在每个状态取最好的动作。`demonstrations` 让专家在环境里滚动，并只记录它看见的和它做的：

```{.python .input #imitation-the-reduction-to-classification-1}
%%tab pytorch, jax
gamma = 0.95
env = gym.make('FrozenLake-v1', is_slippery=False)
mdp = d2l.TabularMDP.from_gym(env, gamma)
V_star = d2l.value_iteration(mdp, num_iters=1000)[-1]
pi_star = mdp.backup(V_star).argmax(axis=1)

def demonstrations(env, expert, num_episodes):
    """Roll the expert; record only what it saw and what it did."""
    states, actions = [], []
    for _ in range(num_episodes):
        s, done = env.reset()[0], False
        while not done:
            states.append(s)
            actions.append(int(expert[s]))
            s, _, terminated, truncated, _ = env.step(actions[-1])
            done = terminated or truncated
    return np.array(states), np.array(actions)

demo_s, demo_a = demonstrations(env, pi_star, 3)
print(f'{demo_s.size} state-action pairs from 3 expert episodes, '
      f'covering states {np.unique(demo_s)}')
```

三个回合给出 18 个带标签的对，同样的六个对重复三次，因为在平稳的冰上每一个专家回合都相同：*下*、*下*、*右*、*下*、*右*、*右*。在状态 0 和 9，*下*和*右*一样短，并列归于*下*。专家从不访问冰冻的格子 1、2、3、6 和 10。

行为克隆对待这些对，如同 :numref:`sec_softmax` 对待图像和标签：状态是输入，专家的动作是类别，我们拟合一个条件分布 $\pi_\theta(a \mid s)$，参数为 $\theta$，方法是最大化对数似然 $\sum_i \log \pi_\theta(a_i \mid s_i)$，也就是最小化交叉熵（cross-entropy）。我们需要的只是一条带参数的策略，以及在它上面走梯度步的办法。

### 策略容器（The Policy Container）

`Policy` 持有一个网络 `policy`，把一个状态映射到每个动作一个分数，于是 $\pi_\theta(\cdot \mid s)$ 是这些分数在 $s$ 处的 softmax，并带有一个针对其参数的 Adam 优化器 `opt_pi`。`log_prob` 对一批状态和在那里采取的动作返回 $\log \pi_\theta(a \mid s)$，这正是行为克隆所最大化的量：

```{.python .input #imitation-the-reduction-to-classification-2}
%%tab pytorch
class seeded:  #@save
    """In a `with seeded(seed):` block, PyTorch's CPU generator starts from
    seed; on exit it resumes its previous state, so the seed affects only
    the draws inside the block. seed=None draws from the global stream."""
    def __init__(self, seed):
        self.seed = seed

    def __enter__(self):
        if self.seed is not None:
            self.state = torch.get_rng_state()
            torch.default_generator.manual_seed(self.seed)

    def __exit__(self, *exc):
        if self.seed is not None:
            torch.set_rng_state(self.state)

class Policy(nn.Module):  #@save
    """A policy network and its optimizer; pi(.|s) is the softmax of the
    network's outputs at s."""
    def __init__(self, policy, lr=1e-2):
        super().__init__()
        self.policy = policy
        self.opt_pi = torch.optim.Adam(policy.parameters(), lr=lr)

    def log_prob(self, obs, act):
        """log pi(a|s) for a batch of states and the actions taken there."""
        return torch.log_softmax(self.policy(obs), dim=-1) \
                    .gather(-1, act[:, None]).squeeze(-1)

    @classmethod
    def tabular(cls, num_states, num_actions, lr=0.1, seed=None):
        """One preference theta_{s,a} per state-action pair: an embedding."""
        with seeded(seed):
            policy = nn.Embedding(num_states, num_actions)
        nn.init.zeros_(policy.weight)
        return cls(policy, lr)
```

```{.python .input #imitation-the-reduction-to-classification-2}
%%tab jax
class Policy(nnx.Module):  #@save
    """A policy network and its optimizer; pi(.|s) is the softmax of the
    network's outputs at s."""
    def __init__(self, policy, lr=1e-2):
        self.policy = policy
        self.opt_pi = nnx.Optimizer(policy, d2l.shared_adam(lr),
                                    wrt=nnx.Param)

    def log_prob(self, obs, act, policy=None):
        """log pi(a|s). Gradients flow w.r.t. the module you differentiate;
        the update functions pass that module back in as `policy`."""
        policy = self.policy if policy is None else policy
        logp = jax.nn.log_softmax(policy(obs), axis=-1)
        return jnp.take_along_axis(logp, act[:, None], axis=-1).squeeze(-1)

    @classmethod
    def tabular(cls, num_states, num_actions, lr=0.1, seed=None):
        """One preference theta_{s,a} per state-action pair: an embedding."""
        rngs = nnx.Rngs(d2l.get_key() if seed is None else seed)
        return cls(d2l.Embed(num_states, num_actions, rngs=rngs,
                             embedding_init=nnx.initializers.zeros_init()),
                   lr)
```

构造器 `tabular` 是一个 softmax 回归（softmax regression）模型：一张嵌入（embedding）表为每个状态–动作对保存一个偏好 $\theta_{s,a}$，一个整数状态索引它的行，一次 softmax 产生 $\pi_\theta(\cdot\mid s)$。零初始化使初始策略是均匀的。

:begin_tab:`pytorch`
参数 `seed` 固定这个以及后面的构造器所建网络的随机初始化。`seeded` 从 `seed` 启动 PyTorch 的 CPU 生成器，在一个 `with` 块里，并在之后恢复生成器的状态，于是这个种子不影响构造器之外的任何随机抽取。
:end_tab:

:begin_tab:`jax`
这张表是一个 `d2l.Embed`（:numref:`subsec_utils_embed`），即一个 `nnx.Embed`，它的梯度是一次矩阵乘积，而不是加速器上的原子加法。对同一行的原子加法以变化的次序到达，所以一步的最后几位，以及在大步长下许多步之后的整次训练运行，都会从一次执行变到下一次。
:end_tab:

环境交换的是 NumPy 整数和数组，所以三个方法在边界上做转换。`act` 用调用者传入的一个 NumPy 生成器从 $\pi_\theta(\cdot \mid s)$ 抽取一个动作，于是到达环境的全部随机性都来自一个看得见的来源。它遵循 `d2l.evaluate`（:numref:`sec_valueiter`）的行动协议，后者对抽出的回合的回报取平均。`act_greedy` 返回最可能的动作，`log_prob_np` 把对数概率作为 NumPy 数组返回：

```{.python .input #imitation-the-reduction-to-classification-3}
%%tab pytorch
@d2l.add_to_class(Policy)  #@save
def act(self, obs, rng):
    """Sample an action; numpy in, int out, the acting protocol of evaluate."""
    with torch.inference_mode():
        probs = torch.softmax(self.policy(torch.as_tensor(obs)), -1).numpy()
    return int(rng.choice(len(probs), p=probs))

@d2l.add_to_class(Policy)  #@save
def act_greedy(self, obs, rng=None):
    """The most probable action; the same protocol as act."""
    with torch.inference_mode():
        return int(self.policy(torch.as_tensor(obs)).argmax())

@d2l.add_to_class(Policy)  #@save
def log_prob_np(self, obs, act):
    """log pi(a|s) for numpy batches of states and actions, as numpy."""
    with torch.inference_mode():
        return self.log_prob(torch.as_tensor(obs),
                             torch.as_tensor(act)).numpy()
```

```{.python .input #imitation-the-reduction-to-classification-3}
%%tab jax
@d2l.add_to_class(Policy)  #@save
def act(self, obs, rng):
    """Sample an action; numpy in, int out, the acting protocol of evaluate."""
    logits = d2l.forward_np(self.policy, obs)
    probs = np.exp(logits - logits.max())
    return int(rng.choice(len(probs), p=probs / probs.sum()))

@d2l.add_to_class(Policy)  #@save
def act_greedy(self, obs, rng=None):
    """The most probable action; the same protocol as act."""
    return int(d2l.forward_np(self.policy, obs).argmax())

@d2l.add_to_class(Policy)  #@save
def log_prob_np(self, obs, act):
    """log pi(a|s) for numpy batches of states and actions, as numpy. The
    batch is padded to a bucket length, so that each operation compiles
    once per bucket rather than once per batch length."""
    obs_p, act_p, _ = d2l.padded(obs, act)
    return np.asarray(self.log_prob(jnp.asarray(obs_p),
                                    jnp.asarray(act_p)))[:len(act)]
```

:begin_tab:`pytorch`
这三个方法在 `torch.inference_mode` 下运行，因为它们计算的任何东西都不被微分。
:end_tab:

:begin_tab:`jax`
`act` 和 `act_greedy` 通过 `d2l.forward_np` 运行网络；`log_prob_np`，以及下面的 `policy_step`，用 `d2l.padded` 把它们的批量填充到一个桶长度，使编译好的代码在不同批量大小上被复用；`d2l.shared_adam` 给每一个学习率相同的智能体一个优化器，使编译好的更新被共享。这些辅助函数在 :numref:`sec_utils`。`log_prob` 接受一个可选的 `policy` 参数，因为 `nnx.value_and_grad` 对它被给定的那个模块微分，而更新把那个模块传回去。JAX 只在这样一次变换的内部计算梯度。
:end_tab:

对一条定义在一小组状态上的策略，`probs` 把整张表 $\pi_\theta(a \mid s)$ 作为数组从学习器上读出，供本章的精确计算使用：

```{.python .input #imitation-the-policy-container-1}
%%tab pytorch, jax
@d2l.add_to_class(Policy)  #@save
def probs(self, num_states, num_actions):
    """pi(a|s) for every pair, as a (num_states, num_actions) numpy array."""
    s, a = np.divmod(np.arange(num_states * num_actions), num_actions)
    return np.exp(self.log_prob_np(s, a)).reshape(num_states, num_actions)
```

### 拟合克隆（Fitting the Clone）

拟合克隆，是在 $\frac{1}{n}\sum_i w_i \log \pi_\theta(a_i \mid s_i)$ 上做梯度上升，每一个权重 $w_i$ 都等于一。`policy_step` 对一批状态、动作和权重，在这个目标上走一步优化器：

```{.python .input #imitation-the-reduction-to-classification-5}
%%tab pytorch
def policy_step(ac, obs, act, weight):  #@save
    """One ascent step on (1/n) sum_t w_t log pi(a_t|s_t) over a batch of
    n states and actions; the weights w arrive as numpy, that is, as data."""
    w = torch.as_tensor(weight)
    loss = -(w * ac.log_prob(torch.as_tensor(obs),
                             torch.as_tensor(act))).mean()
    ac.opt_pi.zero_grad()
    loss.backward()
    ac.opt_pi.step()
    return loss.item()
```

```{.python .input #imitation-the-reduction-to-classification-5}
%%tab jax
@nnx.jit  #@save
def _policy_pass(ac, obs, act, w, mask):
    """One step on -(1/n) sum_t w_t log pi(a_t|s_t) over the n real rows."""
    loss, grads = nnx.value_and_grad(lambda policy: -(
        mask * w * ac.log_prob(obs, act, policy)).sum() / mask.sum())(ac.policy)
    ac.opt_pi.update(ac.policy, grads)
    return loss

def policy_step(ac, obs, act, weight):  #@save
    """One ascent step on (1/n) sum_t w_t log pi(a_t|s_t) over a batch of
    n states and actions; the weights w arrive as numpy, that is, as data.
    The batch is padded to a bucket length, so the compiled pass is reused."""
    return float(_policy_pass(ac, *d2l.padded(obs, act, np.float32(weight))))
```

权重作为 NumPy 数组到达，也就是作为数据，没有梯度流入它们。对行为克隆，它们全都是一。

拟合该跑多久？训练到收敛时，每个状态一行的表会精确复制那六个被演示的动作，于是在平稳的冰上克隆就会每次都走专家的路径。真实的分类器并不精确：看起来相像的输入、有限的容量和带噪声的标签，在训练分布上留下一些误差。为了给克隆这样一个误差，`clone` 以单位权重调用 `policy_step`，直到 $\pi_\theta$ 与被演示的动作不一致的概率至多为 $\varepsilon = 0.2$，在这些对上取平均。停止规则固定 $\varepsilon$，所以本节的每一次比较都把拟合误差保持为常数：

```{.python .input #imitation-the-reduction-to-classification-4}
%%tab pytorch, jax
def clone(mdp, states, actions, eps=0.2):
    """Behavior cloning: cross-entropy fit of pi(a|s) to the expert's
    choices (policy_step with every weight equal to one), stopped once pi
    disagrees with the demonstrated actions with probability at most eps."""
    learner = Policy.tabular(mdp.num_states, mdp.num_actions)
    weight = np.ones(len(states), np.float32)
    while 1 - np.exp(learner.log_prob_np(states, actions)).mean() > eps:
        policy_step(learner, states, actions, weight)
    return learner

bc = clone(mdp, demo_s, demo_a)
pi_bc = bc.probs(mdp.num_states, mdp.num_actions)
for s in (9, 10):
    print(f'clone pi(.|s={s}): {np.round(pi_bc[s], 3)}')
```

十四步 Adam 把不一致带到 0.182。每一个被演示的状态出现得同样频繁，并收到相同的梯度，所以六行中的每一行结束时在专家的动作上概率为 0.818，在另外三个上各为 0.061，状态 9 的那一行所示即是。状态 10 从未被演示。它的行收不到梯度，保持均匀，所以在那里克隆与专家不一致的时候是四次里的三次。重复数据并不改变拟合：六对的三份副本上的平均损失，就是一份副本上的平均，所以一个专家回合的克隆和一百个的克隆是同一张表。

## 分布偏移（Distribution Shift）
:label:`subsec_il_distribution_shift`

### 训练与部署（Training and Deployment）

分类器的保证所指的，是它的训练数据所来自的分布。行为克隆在专家访问的状态上训练，并被部署在它自己的动作所产生的状态上。我们以两种方式部署克隆：贪心地，取最可能的动作；以及从 $\pi_\theta$ 抽样，用 `act`，如同语言模型抽取它的下一个词元。

因为湖是已知的，一条策略的状态分布可以算出来，而不必抽样。令 $d^\pi_t(s)$ 为策略 $\pi$ 处于状态 $s$ 的概率，在 $t$ 步之后。它开始时全部质量在起始状态上，一步把质量经策略和核移走：

$$d^\pi_{t+1}(s') = \sum_{s} d^\pi_t(s) \sum_a \pi(a \mid s)\, P(s' \mid s, a).$$

下一步在 $s'$ 的质量，是每个状态在策略所选择的动作下送到那里的质量。`visitation` 对湖的 100 步时限执行这个递推；终点和冰洞结束一个回合并保住它们的质量，所以 100 步之后终点处的质量就是成功的概率。`d2l.evaluate` 的一次蒙特卡洛运行为抽样的克隆核验这个精确的数：

```{.python .input #imitation-what-the-reduction-quietly-assumes-1}
%%tab pytorch, jax
def visitation(mdp, pi, absorbing=None, T=100):
    """d_0, ..., d_T: the state distributions of the policy pi[s, a] from the
    start state, propagated exactly through P for FrozenLake's 100-step
    limit. Mass that enters an `absorbing` state stays there."""
    P_pi = np.einsum('sa,sat->st', pi, mdp.P)
    if absorbing is not None:
        P_pi[absorbing] = np.eye(mdp.num_states)[absorbing]
    d = [np.eye(mdp.num_states)[0]]
    for _ in range(T):
        d.append(d[-1] @ P_pi)
    return np.array(d)

desc = env.unwrapped.desc.ravel()
goal, holes = desc == b'G', desc == b'H'
expert = np.eye(mdp.num_actions)[pi_star]                # one-hot rows
greedy = np.eye(mdp.num_actions)[pi_bc.argmax(axis=1)]
for name, pi in [('expert', expert), ('greedy clone', greedy),
                 ('sampling clone', pi_bc)]:
    d_T = visitation(mdp, pi)[-1]
    print(f'{name:>14}: reaches the goal {d_T[goal].sum():.3f}, '
          f'falls into a hole {d_T[holes].sum():.3f}')
rate = d2l.evaluate(env, bc.act, num_episodes=1000,
                    rng=np.random.default_rng(0))
print(f'sampling clone, 1000 episodes of bc.act: reaches the goal {rate:.3f}')
```

专家每次都到达终点，贪心的克隆也是：每一个被演示的行里最可能的动作就是专家的，所以贪心的克隆走专家的路径。抽样的克隆在 66% 的回合里到达终点，其余落入冰洞；抽出的 1,000 个回合在它们的噪声之内相符。在平稳的冰上，除了克隆自己的选择，没有什么是随机的，所以它离开路径的每一步都是它自己的一个错误动作。

该怪分类器吗？下一个单元格度量克隆在三组状态上与专家不一致的频率：它的训练对，100 个新的专家回合的状态，以及克隆自己访问的状态，按它访问它们的频率加权。然后它克隆 1、10 和 100 个专家回合：

```{.python .input #imitation-what-the-reduction-quietly-assumes-2}
%%tab pytorch, jax
disagree = 1 - pi_bc[np.arange(mdp.num_states), pi_star]   # per state
fresh_s, _ = demonstrations(env, pi_star, 100)
occupancy = (visitation(mdp, pi_bc)[:-1] * ~(goal | holes)).sum(axis=0)
print('disagreement with the expert')
print(f'  on the training pairs:        {disagree[demo_s].mean():.3f}')
print(f'  on 100 fresh expert episodes: {disagree[fresh_s].mean():.3f}')
print(f"  on the clone's own states:    "
      f'{occupancy @ disagree / occupancy.sum():.3f}')
for n in [1, 10, 100]:
    pi_n = clone(mdp, *demonstrations(env, pi_star, n)).probs(
        mdp.num_states, mdp.num_actions)
    print(f'clone of {n:>3} expert episodes: reaches the goal '
          f'{visitation(mdp, pi_n)[-1][goal].sum():.3f}')
```

在新的专家回合上，克隆出错的频率与在它的训练对上一样，18% 的时候，所以没有泛化间隙：演示覆盖了专家的分布。这里更多的专家数据帮不上忙：它不增加新的状态，而重复的六对的每一个克隆都是同一张表，66% 的时候成功。在它自己的状态上，克隆出错更频繁，22% 的时候，因为其中一些是它没有数据、并以概率 $3/4$ 与专家不一致的格子。策略被检验的那些状态移动了，而移动它们的是它自己的动作。这就是分布偏移（distribution shift）。在一个六步的任务上，偏移是小的，:numref:`subsec_il_state_divergence` 度量它造成了多少损失。

### 缺失的覆盖（Missing Coverage）

缺失的覆盖是另一种失效。在湿滑的冰上，专家自己会滑动，所以它访问的状态集合是随机的，少数几个回合就可能错过一个正确动作要紧的状态。下一个单元格建造湿滑的湖和它的最优策略，抽取 200 份各含 $n$ 个专家回合的数据集，对每个 $n$，并精确评估每份数据集的贪心克隆。那个克隆在每一个被演示的状态上采取专家的动作；在每一个其他状态上，它的行是均匀的，并列归于动作 0。这个单元格直接把这张表写下来，而不是去拟合 600 个克隆：

```{.python .input #imitation-distribution-shift-between-training-and-deployment-1}
%%tab pytorch, jax
ice = gym.make('FrozenLake-v1', is_slippery=True)
mdp_ice = d2l.TabularMDP.from_gym(ice, gamma)
V_ice = d2l.value_iteration(mdp_ice, num_iters=1000)[-1]
pi_ice = mdp_ice.backup(V_ice).argmax(axis=1)
one_hot = np.eye(mdp_ice.num_actions)
expert_ice = visitation(mdp_ice, one_hot[pi_ice])[-1][goal].sum()
ice.reset(seed=5)
print(f'share of 200 datasets whose greedy clone is below half the expert '
      f'({expert_ice:.3f}):')
for n in [1, 3, 10]:
    rates = []
    for _ in range(200):
        seen = np.isin(np.arange(mdp_ice.num_states),
                       demonstrations(ice, pi_ice, n)[0])
        # the greedy clone: the expert's action where it has data; elsewhere
        # its row is untouched and uniform, and the tie goes to action 0
        tab = np.where(seen, pi_ice, 0)
        rates.append(visitation(mdp_ice, one_hot[tab])[-1][goal].sum())
    failed = np.mean(np.array(rates) < expert_ice / 2)
    print(f'  expert episodes per dataset {n:>2}: {failed:.1%}')
```

一个回合时，大约三份数据集里有一份给出的克隆低于专家成功率的一半；三个回合时，一百份里有一两份；十个时，200 份里没有。缺失的覆盖随着专家数据的积累而消失。分布偏移并不消失，因为克隆经由自己的错误所到达的状态，是专家从不访问的状态。

## 复合误差（Compounding Error）

### 二次与线性的误差增长（Quadratic and Linear Error Growth）
:label:`subsec_il_error_bounds`

专家在湖上的路径有六步长。当任务更长时，每一步误差的代价如何增长？监督学习界住一次决策上出错的概率。在一个序贯任务里，一次早期的误差改变后面所有的状态，并可能代价是后面所有的奖励。演示从专家的分布 $d^{\pi^*}_t$ 抽取状态，所以行为克隆在那里控制克隆的错误率，在别处则不。

**命题（复合误差）。** *考虑一个 $T$ 步的回合式任务，每一步的奖励位于 $[0, 1]$，以及一条策略 $\hat\pi$，它在每一步 $t$ 与专家不一致的概率至多为 $\varepsilon$，当状态从专家的分布 $d^{\pi^*}_t$ 抽出时。（i）$\hat\pi$ 的期望回报落后于专家至多 $\varepsilon T(T+1)/2 \leq \varepsilon T^2$，并且存在一些任务，只要 $\varepsilon T \leq 1$，其缺口就是这个量级。（ii）若改为 $\hat\pi$ 以至多 $\varepsilon$ 的概率不一致，当状态从它自己的分布 $d^{\hat\pi}_t$ 抽出时，并且一个错误动作之后跟着专家的行为至多代价 $u$，则缺口至多是 $u \varepsilon T$* :cite:`Ross.Bagnell.2010`。

**证明。** （i）让 $\hat\pi$ 和专家从同一个起点、以同样的环境随机性出发，使它们的轨迹一直重合，直到 $\hat\pi$ 第一次采取专家不会采取的动作。专家在第 $t$ 步的状态从 $d^{\pi^*}_t$ 抽出，而第一次不一致只能落在第 $t$ 步，若 $\hat\pi$ 在该状态不一致，其概率至多为 $\varepsilon$。从那时起，$\hat\pi$ 至多能损失第 $t, \ldots, T$ 步的奖励，其数目为 $T-t+1$。对 $t$ 求和，缺口至多是 $\sum_{t=1}^{T} \varepsilon (T-t+1) = \varepsilon T(T+1)/2$。（ii）令 $\pi_k$ 跟随 $\hat\pi$，在前 $k$ 步，之后跟随专家，于是 $\pi_0$ 是专家，$\pi_T$ 是 $\hat\pi$。两个相继的混合 $\pi_{k-1}$ 与 $\pi_k$ 只在第 $k$ 步的动作上不同，该动作取自一个从 $d^{\hat\pi}_k$ 抽出的状态。那个动作与专家不一致的概率至多为 $\varepsilon$，而一次不一致之后跟着专家的行为，代价至多为 $u$。专家的回报减去 $\hat\pi$ 的回报，是相继混合之间 $T$ 个差的和，因此至多是 $u \varepsilon T$。$\blacksquare$

第二部分是 :citet:`Kakade.Langford.2002` 的伸缩论证。若 $\varepsilon$ 是各步错误率在 $T$ 步上的平均而不是它们的最大，则（i）里的和仍然至多是 $\varepsilon T^2$。（i）把一次最初的错误连同其后的一切一起计入，因为此后策略处于没有任何东西控制其误差的状态。（ii）把对 $\varepsilon$ 的度量移到策略自己的状态上，并且只有当 $u$ 小的时候它才有用，也就是任务允许从单独一个错误动作恢复的时候。若一次错误是致命的，$u$ 就和剩余的视界一样大，（ii）再次给出 $\varepsilon T^2$ 量级。

湖的视界是固定的，所以我们改为在一条 $T$ 步的链上看随 $T$ 的增长。专家每一步都向右，每一步赚得一。两个模仿者以概率 $\varepsilon$ 在每一步独立地与它不一致。对*被克隆的*模仿者，一次错误是永久的：它离开这条链，进入从未被展示过的状态，此后什么也不赚，所以它赚得第 $t$ 步的奖励，概率为 $(1-\varepsilon)^t$。*恢复的*模仿者一步之后回到链上，所以一次错误恰好代价一个奖励，即 $u = 1$ 的（ii），它赚得第 $t$ 步的奖励，概率为 $1-\varepsilon$。这个单元格对 $\varepsilon = 0.01$、$T$ 直到 64，精确计算损失的回报：

```{.python .input #imitation-the-proposition}
%%tab pytorch, jax
eps, T_max = 0.01, 64
T = np.arange(1, T_max + 1)
# probability of earning the reward of step t: the cloned imitator only if
# it has agreed at every step up to t, the recovering one if it agrees at t
earn_bc = np.cumprod(np.full(T_max, 1 - eps))
earn_rec = np.full(T_max, 1 - eps)
gap_bc, gap_rec = T - earn_bc.cumsum(), T - earn_rec.cumsum()
d2l.plot([T] * 3, [gap_bc, eps * T * (T + 1) / 2, gap_rec],
         xlabel='horizon T', ylabel='return lost to the expert',
         legend=['cloned', '$\\varepsilon T(T+1)/2$',
                 'recovering ($=\\varepsilon T$)'],
         xscale='log', yscale='log', figsize=(5, 3.5))
print(f'lost return at T={T_max}: cloned {gap_bc[-1]:.2f} '
      f'(eps T(T+1)/2 = {eps * T_max * (T_max + 1) / 2:.2f}), '
      f'recovering {gap_rec[-1]:.2f} (eps T = {eps * T_max:.2f})')
```

在对数轴上，被克隆的模仿者停留在二次参照 $\varepsilon T(T+1)/2$ 附近，在 $T = 10$ 时相差 3% 以内，在 $T = 30$ 时相差 10% 以内，并随着 $\varepsilon T$ 增长而逐渐落到它之下，因为第一次错误只能发生一次：第一次不一致落在第 $t$ 步，概率为 $\varepsilon(1-\varepsilon)^{t-1}$，小于这个界所计入的 $\varepsilon$。它从不升到参照之上，正如（i）所要求的。恢复的模仿者恰好损失 $\varepsilon T$。在 $T = 64$，被克隆的模仿者损失大约 17 个奖励，恢复的损失 0.64，大约少 27 倍。习题 :exref:`ex_imitation-chain-closed-form` 以闭式导出两条曲线。

### 克隆损失的分解（Decomposition of the Clone's Loss）
:label:`subsec_il_state_divergence`

回到湖上，克隆那 34 分的损失里有多少来自分布偏移？克隆可以以两种方式失败。它可以经由在它所训练的六个状态之一上的一个错误动作，直接从专家的路径落入冰洞；那是专家分布上的误差 $\varepsilon$，只有更好的拟合才能去掉。或者它可以离开路径，到一个没有数据的格子，并从那里失败；那就是偏移。下一个单元格使路径之外的格子成为吸收的，于是 `visitation` 度量克隆离开路径的频率，并比较留在路径上的回合与离开路径的回合到达终点的频率。它的最后一行评估一个在每一个格子上都有克隆那 18% 误差的学习器，在路径上和路径外都是：

```{.python .input #imitation-why-this-is-not-a-defect-of-the-fit}
%%tab pytorch, jax
path = np.isin(np.arange(mdp.num_states), demo_s)    # the expert's cells
off_path = ~path & ~(goal | holes)
d_T = visitation(mdp, pi_bc, absorbing=off_path)[-1]
left = d_T[off_path].sum()
stay_goal = d_T[goal].sum()
clone_goal = visitation(mdp, pi_bc)[-1][goal].sum()
print(f'the clone leaves the expert path in {left:.3f} of its episodes, '
      f'entering cells {np.flatnonzero(d_T * off_path)}')
print(f'it reaches the goal in {stay_goal / (1 - left):.3f} of the episodes '
      f'that stay on the path, {(clone_goal - stay_goal) / left:.3f} of '
      f'those that leave it')
# the clone's demonstrated rows, with their error, at every cell
p_agree = pi_bc[demo_s[0], demo_a[0]]
labeled = np.where(expert == 1, p_agree, (1 - p_agree) / 3)
print(f'a learner with the same error at every cell reaches the goal '
      f'{visitation(mdp, labeled)[-1][goal].sum():.3f}')
```

克隆在 17% 的回合里离开路径，总是经由状态 0 上一个进入格子 1 的错误动作，或在状态 9 或 14 进入格子 10（:numref:`fig_rl_compounding_error`）。留在路径上的回合有 72% 的时候到达终点，离开路径的有 39%。损失据此分开。34 分里，24 分是从路径本身的跌落（$0.828 \times 0.285$），10 分是离开之后的失败（$0.172 \times 0.606$）。一个在每个格子上都有克隆的误差的学习器会有 73.5% 的时候到达终点，所以路径外的标签能收回 34 分里的大约 7.5，少于那 10，因为一个被标过的格子仍然有 18% 的时候出错。在这片湖上，分布偏移约占克隆损失的五分之一。其余是那 18% 的误差本身，在路径上和路径外，任何数据的改变都去不掉。在更长的路径上，克隆离开它的时候频繁得多；习题 :exref:`ex_imitation-dagger-s-budget` 求出这件事对 $8 \times 8$ 的湖上损失的两部分做了什么。

![本节的克隆在平稳的湖上走到哪里。蓝色箭头标出专家的六步路径。每个格子显示被部署的克隆在 100 步时限内进入该格子的概率，它抽样自己的动作，并在专家的状态上以概率 $\varepsilon = 0.18$ 与专家不一致；更深的格子被进入得更频繁。虚线箭头是克隆离开路径、进入它没有数据并均匀行动的格子：从 0 进入 1，从 9 或 14 进入 10。克隆以概率 $0.66$ 到达终点；路径旁边的冰洞 5 和 12 占去其余的大部分。](../img/mdl-rl-compounding-error.svg)
:label:`fig_rl_compounding_error`

## 交互式的数据收集（Interactive Data Collection）

### 数据集聚合（Dataset Aggregation）
:label:`subsec_il_dagger`

更多的演示修不好偏移，因为专家从不访问克隆走错的那些格子。必须由学习器去访问它们，并由专家给它们打标签。DAgger，即数据集聚合（dataset aggregation）的缩写，做的就是这件事 :cite:`Ross.Gordon.Bagnell.2011`：它运行当前的学习器，询问专家在学习器访问过的每个状态会采取哪个动作，把这些对加入数据集，并重新拟合（:numref:`fig_rl_dagger_loop`）。模型、损失、优化器和停止规则保持原样；变的只有数据。

![DAgger 的一轮。学习器选择状态，专家提供标签：运行学习器，专家说出它在学习器访问过的每个状态会采取的动作，这些对加入学习器在其上被重新拟合的数据集。第一份数据集是专家自己的演示。](../img/mdl-rl-dagger-loop.svg)
:label:`fig_rl_dagger_loop`

`relabel` 用 `act` 滚动学习器，像部署时那样抽样，并用专家的动作给它的状态打标签：

```{.python .input #imitation-dagger-collect-from-the-learner-relabel-with-the-expert}
%%tab pytorch, jax
def relabel(env, expert, learner, num_episodes, rng):
    """Roll the learner, sampling its actions; label its states with the
    expert's actions."""
    visited = []
    for _ in range(num_episodes):
        s, done = env.reset()[0], False
        while not done:
            visited.append(s)
            s, _, terminated, truncated, _ = env.step(learner.act(s, rng))
            done = terminated or truncated
    visited = np.array(visited)
    return visited, expert[visited]
```

`dagger` 从那三份演示出发，跑四轮、每轮十个学习器回合，每轮之后用 `clone` 重新拟合，并精确评估每个学习器。`d2l.run_seeds`（:numref:`sec_utils`）对十个种子运行它，并把结果堆起来：

```{.python .input #imitation-dataset-aggregation-1}
%%tab pytorch, jax
def dagger(seed, env, mdp, expert, demo_s, demo_a, num_rounds=4,
           num_episodes=10):
    """Yield (labels, distinct states, success) for behavior cloning and
    each DAgger round after it."""
    rng = np.random.default_rng(seed)
    goal = env.unwrapped.desc.ravel() == b'G'
    S, A = demo_s, demo_a                      # the aggregated dataset
    for k in range(num_rounds + 1):
        learner = clone(mdp, S, A)
        pi = learner.probs(mdp.num_states, mdp.num_actions)
        yield S.size, np.unique(S).size, visitation(mdp, pi)[-1][goal].sum()
        if k < num_rounds:            # the learner visits, the expert labels
            new_s, new_a = relabel(env, expert, learner, num_episodes, rng)
            S, A = np.concatenate([S, new_s]), np.concatenate([A, new_a])

runs = d2l.run_seeds(dagger, num_seeds=10, env=env, mdp=mdp, expert=pi_star,
                     demo_s=demo_s, demo_a=demo_a)   # (seed, round, quantity)
for k, (n, m, rate) in enumerate(np.median(runs, axis=0)):
    print(f'round {k}: {n:>3.0f} labels at {m:>2.0f} states, success '
          f'{rate:.3f} (seeds: {runs[:, k, 2].min():.3f} to '
          f'{runs[:, k, 2].max():.3f}; medians over 10 seeds)')
```

第 0 轮是 0.66 的行为克隆。每一轮增加大约 65 个标签，其中大多数在路径的六个状态上，偶尔有一个路径外的格子。四轮之内、几百个标签，十个种子上的中位数达到 0.70 到 0.735，取决于是哪十个，位于或接近一个在每个格子上都有克隆误差的学习器的 0.735；在每一个种子上，第四轮的学习器都高于行为克隆。任何数量的专家标签下的行为克隆都停在 0.66。DAgger 收回了来自路径外状态的那部分损失。与专家之间剩余的间隙是拟合本身的 18% 误差，DAgger 并不触及它。一个学习器恰好落在 0.735 上，而不是近似地：Adam 把每个参数的步长除以该参数自己的梯度的大小，而一个被标过的行的梯度是它的标签计数乘上一个对所有被标过的行都共同的因子，所以每一个被标过的行都结束在同一个 0.818，不论它被标了多少次。因此学习器由哪些格子带有标签所固定，而一旦它到达的每一个格子都有一个标签，它就是那个 0.735 的学习器。

各轮不必单调改进。在某些种子上，一轮把成功略微降低，最坏到 0.649，习题 :exref:`ex_imitation-dagger-guarantee` 找出原因。:citet:`Ross.Gordon.Bagnell.2011` 的保证涉及序列中最好的学习器，或从中随机抽出的一个，而不是最后一个。它假设许多轮数据收集、一个在累积数据集上训练的无遗憾学习器，并且在原始分析里，收集期间是专家动作与学习器动作的一个混合。它还需要专家随时待命，给学习器到达的任何状态打标签。保留所有较早轮次的数据，防止拟合出的策略只依赖于它最近的轨迹。

### 作为行为克隆的监督微调（Supervised Fine-Tuning as Behavior Cloning）
:label:`subsec_il_sft`

:numref:`sec_mdp` 的词元 MDP 使语言模型的监督微调（supervised fine-tuning）成为行为克隆的一个实例。状态是上下文，即提示加上迄今写下的词元；动作是下一个词元；转移以概率一把词元接上；精选的回答是专家的演示。微调的交叉熵就是行为克隆的负对数似然，在每个回答的词元上求和。视界 $T$ 是回答的长度，$u$ 是一个错误词元的代价，若模型此后继续得很好：对一个不寻常但无害的词很小，对计算里早早出现的一个错误数字则很大，后面每一步都建立在它上面。部署时模型抽取自己的词元并以其为条件，所以随着回答变长，它的上下文从精选回答的上下文漂离开去。

语言模型的 DAgger 需要一位给模型自己的前缀打标签的专家：对学生生成的每一个上下文，下一个该来哪个词元。人无法为成百万的前缀做这件事，但一个更大的模型可以。同策略蒸馏（on-policy distillation）在学生自己的样本上训练学生，以一个教师模型的下一词元分布作为标签 :cite:`Agarwal.Vieillard.Zhou.ea.2024`；它就是以教师为随时待命的专家的 DAgger。行为克隆也是离线强化学习（offline reinforcement learning）里标准的第一个基线，那里只有一份固定的数据集可用，:numref:`sec_offline` 把离线方法与它比较。

行为克隆只用一个分类器，就把专家记录下来的选择变成一条策略，而 DAgger 只靠改变数据，去掉它的损失里来自学习器自己的状态的那部分。两者都需要一位专家：一位做演示的，以及对 DAgger 而言一位随时待命、给学习器所做的任何事打标签的。当没有专家可用时，还剩两条路。若环境的规则已知并且可以微分，好的动作可以从它们算出来，:numref:`sec_optimal_control` 对连续的状态和动作这样做。若规则同样未知，一旦把权重 $w_i = 1$ 替换成一个说明该动作结果有多好的数，克隆的更新仍然适用。:numref:`sec_policygradient` 从奖励导出那个权重。

## 小结

行为克隆用交叉熵把一条策略 $\pi_\theta(a \mid s)$ 拟合到专家的状态–动作对上，如同 softmax 回归，并且既不需要转移模型，也不需要奖励；每一次拟合步都是在单位权重下对对数概率走的一步梯度。拟合控制策略在专家的状态分布上的误差，但被部署的策略访问的是它自己的动作所产生的状态。专家状态上的每步误差 $\varepsilon$ 可以代价高达 $\varepsilon T(T+1)/2$ 的回报，在 $T$ 步上，而策略自己的状态上同样的误差至多代价 $u \varepsilon T$，当一次错误至多代价 $u$ 时。在平稳的湖的六步路径上，更多的专家数据改变不了克隆，而移向专家从不访问的状态约占它损失的五分之一。DAgger 用专家的动作给学习器自己的状态打标签，并只靠改变数据收回那一部分。

## 练习

1. **闭式的链。** 在 :numref:`subsec_il_error_bounds` 的链实验里，一个模仿者以概率 $\varepsilon$ 在每一步 $t = 1, \ldots, T$ 独立地与专家不一致。被克隆的模仿者只有在直到 $t$ 的每一步都同意时，才赚得第 $t$ 步的奖励。恢复的模仿者只要在第 $t$ 步同意就赚得它。
    1. 以闭式导出被克隆的模仿者输给专家的期望回报 $G(T)$，并证明恢复的模仿者损失 $\varepsilon T$。把两者与为 $\varepsilon = 0.01$ 和 $T = 64$ 打印出的值比较。
    1. 把 $G(T)$ 对 $\varepsilon$ 展开到二阶。证明一阶项是命题的界 $\varepsilon T(T+1)/2$，并求出二阶项。它的符号关于被克隆的曲线相对参照的位置说了什么？对 $\varepsilon = 0.01$，一阶项在哪个视界之内位于 $G(T)$ 的 10% 以内？
    1. $G(T)$ 一旦 $\varepsilon T \gg 1$ 如何增长，因此二次区制对 $\varepsilon T$ 要求什么条件？在 $\varepsilon = 0.01$ 和 $T = 64$，即图的右端，计算两种损失之比，并与两个参照之比 $(T+1)/2$ 比较。
   :exlabel:`ex_imitation-chain-closed-form`

1. **作为行为克隆的微调。** :numref:`subsec_il_sft` 把语言模型的监督微调等同于行为克隆：上下文是状态，下一个词元是动作，精选的回答是演示。
    1. :numref:`subsec_il_error_bounds` 的命题假设每一步有相同的错误率 $\varepsilon$。一个微调过的模型沿着精选的回答可能以一个小的常数速率出错，而沿着它自己的回答，速率随位置增长。解释为什么，并说明命题的哪一部分随后描述这个模型。
    1. 除了数量之外，为什么人对语言模型来说是 DAgger 标签的一个差的来源？同策略蒸馏用教师的整个下一词元分布、而不是一个词元，给学生的每一个前缀打标签。写下由此得到的损失，并证明当教师把全部概率放在一个词元上时，它化为行为克隆的损失。

1. [code] **覆盖所需的演示。** ● :numref:`subsec_il_distribution_shift` 的覆盖单元格建造湿滑的湖 `mdp_ice` 和它的最优策略 `pi_ice`。一条确定性策略 `pi` 到达终点的概率，是 `visitation(mdp_ice, one_hot[pi])` 之后终点处的质量。
    1. 对每个非终止状态 $s$，计算除了在 $s$ 处采取动作 0 之外都跟随 `pi_ice` 的策略的成功概率。若这一偏离把成功概率降到 `pi_ice` 的一半以下，则称 $s$ 为关键的。哪些状态是关键的？
    1. 令 $q_s$ 为一个专家回合访问 $s$ 的概率。用参数 `absorbing`，属于 `visitation`，精确计算 $q_s$：使 $s$ 成为吸收的，并读出 100 步之后 $s$ 处的质量。哪个非终止状态有 $q_s = 0$，这对任何数量的专家数据意味着什么？一份从不访问状态 13 的三个回合的数据集有多可能？
    1. 把关键状态当作独立的，从它们的 $q_s$ 预言 $n \in \{1, 3, 10\}$ 个专家回合留下某个关键状态未被演示的概率，并与单元格打印出的比率比较。预言是过高还是过低，这关于对不同关键状态的访问说了什么？
   :exlabel:`ex_imitation-demonstrations-coverage`

1. [code] **更长路径上的 DAgger。** ● 在 $4 \times 4$ 的平稳的湖上，分布偏移约占克隆损失的五分之一。在 $8 \times 8$ 的平稳的湖上重复这个实验，`gym.make('FrozenLake-v1', map_name='8x8', is_slippery=False)`，它的最优路径要 14 步：重建 `env`、`mdp`、`pi_star`、`demo_s` 和 `demo_a`，并重跑本节的单元格。
    1. 计算抽样克隆的成功概率、它离开专家路径的概率，以及一个在每个格子上都有克隆误差的学习器的成功概率。克隆的损失里，哪一份是在它离开路径之后招致的，哪一份是路径外的标签能够收回的？为什么第一份随路径的长度增长，而第二份不？
    1. 对十个种子运行 DAgger，并把成功率对专家查询的次数画出来，旁边是至少同样多专家标签上的行为克隆。
    1. 一张表格式的策略每个状态至多需要一个标签。数出每一轮之后 DAgger 已经打过标签的不同状态，并估计若它只在没有标签的状态上询问专家，需要多少次查询。
   :exlabel:`ex_imitation-dagger-s-budget`

1. **DAgger 的保证。** ● 在 :citet:`Ross.Gordon.Bagnell.2011` 的分析里，数据收集策略 $\pi_i$，属于第 $i$ 次迭代，在每一步以概率 $\beta_i$ 采取专家的动作，否则采取当前学习器 $\hat\pi_i$ 的动作。下一个学习器 $\hat\pi_{i+1}$ 在第 $1, \ldots, i$ 次迭代的聚合数据上最小化损失，如同用 `clone` 重新拟合所做的。记 $d_\pi = \frac{1}{T}\sum_{t=1}^T d^\pi_t$ 为 $\pi$ 的平均状态分布，令 $c(s, \pi) \in [0, c_{\max}]$ 为 $\pi$ 在 $s$ 处的一个分类损失，例如 $\mathbf{1}(\pi(s) \neq \pi^*(s))$，并令 $c_i(\pi) = \mathbb{E}_{s \sim d_{\pi_i}}[c(s, \pi)]$。
    1. 证明 $\|d_{\pi_i} - d_{\hat\pi_i}\|_1 \leq 2\min(1, T\beta_i)$。
    1. 令 $\varepsilon_N = \min_\pi \frac{1}{N}\sum_{i=1}^N c_i(\pi)$ 为事后最好的策略的损失，并假设学习器的平均遗憾至多为 $\delta_N$：
       $$\frac{1}{N}\sum_{i=1}^N c_i(\hat\pi_i) - \varepsilon_N \leq \delta_N.$$
       证明序列中某个学习器 $\hat\pi_j$ 满足
       $$\mathbb{E}_{s \sim d_{\hat\pi_j}}[c(s, \hat\pi_j)] \leq \varepsilon_N + \delta_N + \frac{2c_{\max}}{N}\sum_{i=1}^N \min(1, T\beta_i).$$
       论文定理 4.1 的证明在简化最后那个和之前导出这个界。
    1. :numref:`subsec_il_dagger` 的循环使用 $\beta_1 = 1$，且 $\beta_i = 0$，当 $i \geq 2$。把这个界特殊化到这个调度和 0-1 损失，并把它与 :numref:`subsec_il_error_bounds` 中命题的（ii）合起来。$N$ 必须如何随 $T$ 增长，才能使那个不涉及 $\varepsilon_N$ 或 $\delta_N$ 的项保持有界？
    1. 在打印出的运行的某些种子上，第一轮的学习器比行为克隆更差。证明只给状态 1 打标签会降低平稳的湖上克隆的精确成功率，并从专家在状态 1 的动作、以及学习器在状态 1 和 2 的行在标签前后的情况，解释这个下降。识别一个序列中最好的学习器需要什么？
   :exlabel:`ex_imitation-dagger-guarantee`

1. **演示背后的奖励。** ● 正文从专家的动作学习。*逆强化学习*（inverse reinforcement learning）则推断一个使演示为最优的奖励，然后用那个奖励做规划。
    1. 由 :numref:`subsec_vi_shaping` 的伸缩论证，对 $r$ 的每一个基于势的塑造 $\tilde r(s, a, s') = r(s, a) + \gamma \Phi(s') - \Phi(s)$，只要终止状态上 $\Phi = 0$，都保持专家最优。证明零奖励同样使专家最优。这两个事实关于从演示恢复 $r$ 意味着什么？
    1. 最大熵逆强化学习 :cite:`Ziebart.Maas.Bagnell.ea.2008` 把一个确定性回合式任务、固定起始状态下的轨迹建模为在可行轨迹上的 $P_\theta(\tau) \propto \exp\big(\sum_t r_\theta(s_t, a_t)\big)$，并通过最大化演示的似然来拟合 $\theta$。为什么这个准则对一个到达终点的专家拒绝零奖励？假设每一条可行轨迹都结束在一个终止状态。为什么这个准则那时不能把 $r$ 与它在 $\gamma = 1$ 下的塑造区分开，而你的论证的哪一步对受时限切断的轨迹失效？

[讨论](https://d2l.discourse.group/t/36796)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §14.5]{.kicker}

从演示中学习（Learning from Demonstrations）<br>**行为克隆 · 协变量偏移与分布偏移 · 二次复合误差 · DAgger · 监督微调与蒸馏**
:::
:::

::: {.slide title="为什么 82% 准确的克隆只有 66% 的运行成功（Why an 82%-Accurate Clone Succeeds Only 66% of Runs）"}
[动机与心智模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **Pomerleau 的 ALVINN（1989）：** 因为人类驾驶员保持在中央，道路相机的演示里没有从路肩恢复的例子。
- **平稳 FrozenLake 基准：** 一个在被演示的状态上匹配 $\pi^*$、概率为 $0.818$ 的克隆，只在 **$66.0\%$** 的回合里成功——无论训练用的是 $3$ 个专家回合还是 $1{,}000$ 个。
:::

::: {.col .fig .big}
@fig:ch14-rl-alvinn-shift
:::
:::
:::

::: {.slide title="在平稳的冰上记录专家演示（Recording Expert Demonstrations on Calm Ice）"}
[归约为监督分类]{.kicker}

一次**演示**是一条专家轨迹 $(s_0, a_0^*, s_1, a_1^*, \ldots)$；**行为克隆**丢掉奖励和动态，只保留 $(s_i, a_i^*)$ 对：

@!imitation-the-reduction-to-classification-1

- **状态空间里的窄管：** 在平稳的冰上，每一个专家回合都走完全相同的 6 格轨迹 $[0, 4, 8, 9, 13, 14]$（*下、下、右、下、右、右*），把冰冻的格子 $1, 2, 3, 6, 10$ 完全留在未访问。
:::

::: {.slide title="可微的策略容器（The Differentiable Policy Container）" only="pytorch"}
[状态–动作偏好上的 softmax 回归]{.kicker}

`Policy` 用一个 Adam 优化器包住一个神经或表格式的分数模型，并经由 `log_softmax` 计算 $\log \pi_\theta(a \mid s)$：

```{.python #imitation-exercises}
class Policy(nn.Module):
    def __init__(self, policy, lr=1e-2):
        super().__init__()
        self.policy = policy
        self.opt_pi = torch.optim.Adam(policy.parameters(), lr=lr)

    def log_prob(self, obs, act):
        return torch.log_softmax(self.policy(obs), dim=-1) \
                    .gather(-1, act[:, None]).squeeze(-1)
```

- **表格式特化（`Policy.tabular`）：** 用一张零初始化的 $16 \times 4$ 偏好嵌入表 $\theta_{s,a}$，于是 $\pi_\theta(a \mid s) = \exp(\theta_{s,a}) / \sum_{a'} \exp(\theta_{s,a'})$ 从均匀的 $1/4$ 开始。
:::

::: {.slide title="可微的策略容器（The Differentiable Policy Container）" only="jax"}
[状态–动作偏好上的 softmax 回归]{.kicker}

`Policy` 用一个 Adam 优化器包住一个神经或表格式的分数模型，并经由 `log_softmax` 计算 $\log \pi_\theta(a \mid s)$：

```py
class Policy(nnx.Module):
    def __init__(self, policy, lr=1e-2):
        self.policy = policy
        self.opt_pi = nnx.Optimizer(policy, d2l.shared_adam(lr),
                                    wrt=nnx.Param)

    def log_prob(self, obs, act, policy=None):
        policy = self.policy if policy is None else policy
        logp = jax.nn.log_softmax(policy(obs), axis=-1)
        return jnp.take_along_axis(logp, act[:, None], axis=-1).squeeze(-1)
```

- **表格式特化（`Policy.tabular`）：** 用一张零初始化的 $16 \times 4$ 偏好嵌入表 $\theta_{s,a}$，于是 $\pi_\theta(a \mid s) = \exp(\theta_{s,a}) / \sum_{a'} \exp(\theta_{s,a'})$ 从均匀的 $1/4$ 开始。
:::

::: {.slide title="加权对数似然的上升步（Weighted Log-Likelihood Ascent Step）"}
[共享的策略优化原语]{.kicker}

行为克隆和策略梯度方法（§{sec_policygradient}–§{sec_deeprl}）都调用 `policy_step`，在 $\frac{1}{n}\sum_{i=1}^n w_i \log \pi_\theta(a_i \mid s_i)$ 上走一步上升：

@imitation-the-reduction-to-classification-5

- **克隆用的单位权重：** 行为克隆对每一个被演示的对传入 $w_i = 1$，最小化标准的多类交叉熵损失。
:::

::: {.slide title="把克隆拟合到固定的不一致率（Fitting the Clone to a Fixed Disagreement Rate）"}
[控制训练集上的分类误差]{.kicker}

为了给不完美的真实分类器建模（容量有限、特征混淆，或带噪声的人类标签），`clone` 一旦平均训练不一致降到 $\varepsilon = 0.20$ 以下就停下：

@!imitation-the-reduction-to-classification-4

- **被演示的行与未被演示的行：** 十四步 Adam 把每一个被演示的格子（例如 $s = 9$）推到 $\pi_{\textrm{bc}}(a^* \mid s) = 0.818$（$\varepsilon = 0.182$），而未被演示的格子 $s = 10$ 收到零梯度并保持均匀（$0.250$，与 $\pi^*$ 不一致的时候占 $3/4$）。
:::

::: {.slide title="精确的状态访问传播（Exact State-Visitation Propagation）"}
[没有抽样噪声地评估策略]{.kicker}

::: {.cols .vc}
::: {.col}
$$d_{t+1}^\pi(s') = \sum_{s \in \mathcal{S}} d_t^\pi(s)\,P_\pi(s' \mid s) = \big(d_t^\pi P_\pi\big)(s')$$

- **精确的 100 步成功概率：** 使终止的冰洞和终点在 $P_\pi$ 中成为吸收的，保证 $d_{100}^\pi(\textrm{goal})$ 等于精确的 100 步成功率。
:::

::: {.col .fig}
@fig:ch14-rl-visitation-markov
:::
:::
:::

::: {.slide title="克隆的贪心部署与抽样部署（Greedy vs. Sampling Deployment of the Clone）"}
[度量部署时的成功]{.kicker}

部署拟合好的克隆，或者贪心（$\mathrm{argmax}_a \pi_{\textrm{bc}}(a \mid s)$），或者抽样（$a_t \sim \pi_{\textrm{bc}}(\cdot \mid s)$，如同语言模型抽取词元），显出一个 $34$ 个百分点的下降：

@!imitation-what-the-reduction-quietly-assumes-1

- **为什么贪心部署成功 $100\%$：** 在 6 步路径的每一个格子上，专家动作的概率最高（$0.818 > 0.061$），所以 `argmax` 永远留在这根管上。
- **为什么抽样部署降到 $66.0\%$：** 一个错误动作（每步 $\varepsilon = 0.182$）只有在冰洞 5 和 12 旁边才是致命的；别处它撞上墙、退回路径，或离开到格子 1 和 10，它们的行是均匀的 $1/4$。
:::

::: {.slide title="诊断策略引起的分布偏移（Diagnosing Policy-Induced Distribution Shift）"}
[为什么更多的专家数据帮不上忙]{.kicker}

把克隆的不一致率 $1 - \pi_{\textrm{bc}}(\pi^*(s) \mid s)$ 在三个状态分布上比较，证明失效是**分布偏移**，而不是过拟合：

@!imitation-what-the-reduction-quietly-assumes-2

- **在 $d^{\pi^*}$ 上泛化间隙为零：** 克隆在它的 18 个训练对上出错 $18.2\%$，在 100 个新的专家回合上出错 $18.2\%$，所以克隆 1、10 或 100 个专家回合产生完全相同的 $66.0\%$ 的表。
- **在 $d^{\pi_{\textrm{bc}}}$ 上误差更高：** 按它自己的状态占据加权，克隆的误差跳到 **$21.6\%$**，因为它自己的错误把它带进未访问的格子，那里它的错误率是 $75\%$。
:::

::: {.slide title="分布偏移与缺失的专家覆盖（Distribution Shift vs. Missing Expert Coverage）"}
[两种不同的数据缺陷]{.kicker}

在*湿滑的*冰上，专家自己在各回合滑进不同的格子，使我们能够把有限样本的缺失覆盖与分布偏移对照：

@!imitation-distribution-shift-between-training-and-deployment-1

- **缺失的覆盖随 $n$ 消失：** 在湿滑的冰上，$1$ 个专家回合有 $32.0\%$ 的时候错过关键格子，$3$ 个回合有 $1.5\%$ 的时候失败，$10$ 个回合完全覆盖专家可达的状态（$0.0\%$ 的失败）。
- **分布偏移对所有 $n$ 都持续：** 即使有无限的专家数据（$n \to \infty$），专家支撑之外的状态（$d^{\pi^*}(s) = 0$）也永远收不到标签。
:::

::: {.slide title="复合误差定理（The Compounding Error Theorem）"}
[视界的二次与线性规模]{.kicker}

::: {.cols .vc}
::: {.col}
$$J(\pi^*) - J(\hat{\pi}) \leq \begin{cases} \varepsilon\,T(T + 1)/2 & \text{error } \varepsilon \text{ on } d_t^{\pi^*} \\ u\,\varepsilon\,T & \text{error } \varepsilon \text{ on } d_t^{\hat{\pi}} \end{cases}$$

- **行为克隆下的 $O(\varepsilon T^2)$：** 第 $t$ 步的第一次错误至多丧失全部剩余的 $T - t + 1$ 步。
- **经由混合伸缩的 $O(u\varepsilon T)$：** 相继的混合 $\pi_{k-1}, \pi_k$ 只在第 $k$ 步、在 $d_k^{\hat{\pi}}$ 上不同，每步至多损失 $u\varepsilon$。
:::

::: {.col .fig}
@fig:ch14-rl-hybrid-telescoping
:::
:::
:::

::: {.slide title="64 步链上二次与线性的误差增长（Quadratic vs. Linear Error Growth on a 64-Step Chain）"}
[看视界惩罚]{.kicker}

在一条 $T$ 步的链上（专家每步赚得 $1$，模仿者以 $\varepsilon = 0.01$ 出错），克隆与恢复（$u = 1$）分道扬镳：

::: {.cols .vc}
::: {.col}
- **被克隆的模仿者：** 赚得第 $t$ 步的奖励，概率为 $(1-\varepsilon)^t$，损失 **$17.03$** 个奖励，在 $T = 64$（跟踪 $\varepsilon T(T+1)/2 = 20.80$）。
- **恢复的模仿者：** 一步惩罚之后回到路径（$u = 1$），恰好损失 $\varepsilon T = \mathbf{0.64}$ 个奖励——减少 **$27\times$**。
:::

::: {.col .fig}
@!imitation-the-proposition
:::
:::
:::

::: {.slide title="克隆在平稳的 FrozenLake 上偏离到哪里（Where the Clone Strays on Calm FrozenLake）"}
[状态访问图]{.kicker}

追踪被部署的克隆在 16 个格子上的状态访问概率，精确显示它在哪里离开专家的 6 步管：

::: {.cols .vc}
::: {.col}
- **三处路径外的出口（虚线箭头）：** 克隆在 **$17.2\%$** 的回合里离开蓝色的专家路径——从格子 0 向右踏进格子 1，或从格子 9 和 14 向上或向右踏进格子 10。
- **无标签的漂移：** 一旦到了格子 1 或 10，克隆均匀随机地行动（每个方向 $1/4$），常常游荡进冰洞 5、7 和 11。
:::

::: {.col .fig}
![](../img/mdl-rl-compounding-error.svg){.nostretch width=80%}
:::
:::
:::

::: {.slide title="分解克隆 34 分的性能下降（Decomposing the Clone's 34-Point Performance Drop）"}
[路径上的拟合误差与路径外的分布偏移]{.kicker}

使路径外的格子成为吸收的，把克隆 $34.0$ 分的损失（$1.000 \to 0.660$）分成路径上的误差与路径外的分布偏移：

@!imitation-why-this-is-not-a-defect-of-the-fit

- **路径上的冰洞跌落（$23.6$ 分）：** 在从不离开路径的 $82.8\%$ 的回合里，克隆有 $71.5\%$ 的时候到达终点（$0.828 \times 0.285 = 0.236$ 损失给相邻的冰洞 5 和 12）。
- **路径外的失败（$10.4$ 分）：** 在离开路径的 $17.2\%$ 的回合里，只有 $39.4\%$ 恢复（$0.172 \times 0.606 = 0.104$ 损失）；用同样的 $18.2\%$ 误差给所有路径外的格子打标签，把总成功从 **$0.660$ 抬到 $0.735$**。
:::

::: {.slide title="DAgger：数据集聚合（DAgger: Dataset Aggregation）"}
[状态来自学习器，标签来自专家]{.kicker}

::: {.cols .vc}
::: {.col}
- **交互式重标注（Ross 等人，2011）：** 把当前学习器 $\hat{\pi}_k$ 滚动出去，并在学习器实际访问的状态上询问专家 $\pi^*$。
- **聚合所有轮次：** 把重标注的对追加到 $\mathcal{D}_k = \mathcal{D}_{k-1} \cup \mathcal{D}_{\textrm{new}}$，并重新拟合 $\hat{\pi}_{k+1}$，使较早的状态永不被忘记。

@imitation-dagger-collect-from-the-learner-relabel-with-the-expert
:::

::: {.col .fig}
@fig:ch14-rl-dagger-loop
:::
:::
:::

::: {.slide title="四轮 DAgger 收回路径外的损失（Four DAgger Rounds Recover the Off-Path Loss）"}
[经验上收敛到全覆盖的天花板]{.kicker}

跑 4 轮 DAgger（每轮 10 个学习器回合，共 10 个种子），把分布偏移的间隙从 $0.660$ 收到 $0.735$ 的全覆盖天花板：

@!imitation-dataset-aggregation-1

- **为什么 DAgger 到达 $0.735$ 并停在那里：** 一旦学习器访问格子 1、2、3、6 和 10 并收到专家标签，每一个可达状态都有 $\varepsilon = 0.182$；剩余的间隙（$0.735$ 相对 $1.000$）是分类器的每步误差 $\varepsilon$。
:::

::: {.slide title="监督微调与同策略蒸馏（Supervised Fine-Tuning and On-Policy Distillation）"}
[大语言模型中的模仿学习]{.kicker}

在 §{sec_mdp} 的词元级 MDP 里，大语言模型标准的后训练阶段直接对应行为克隆和 DAgger：

| 模仿学习的概念 | 语言模型后训练中的对应物 |
|:--|:--|
| **状态 $s_t$ 与动作 $a_t$** | 提示加上已生成的前缀 $(x, y_{<t})$，以及下一个词元 $y_t$ |
| **在 $\mathcal{D}^*$ 上的行为克隆** | **监督微调（SFT）：** 在精选的专家回答上的交叉熵 |
| **部署时的分布偏移** | 自回归的暴露偏差（exposure bias），因为模型以自己抽出的词元为条件 |
| **恢复代价 $u$ 与视界 $T$** | 对一个风格上的同义词 $u$ 很小，但对计算里早早的一个符号错误 $u \approx T - t$ |
| **带交互式专家的 DAgger** | **同策略蒸馏：** 学生滚动前缀 $y_{<t} \sim \pi_\theta$，教师标注 $\pi^*(\cdot \mid x, y_{<t})$ |
:::

::: {.slide title="概念检查：模仿学习与 DAgger（Concept Check: Imitation Learning and DAgger）"}
[检查你的理解]{.kicker}

检验你对分布偏移、复合误差和 DAgger 的理解：

1. **数据规模：** 在平稳的 FrozenLake 上，为什么把行为克隆的数据集从 $3$ 个专家回合增加到 $1{,}000$ 个专家回合，抽样克隆的成功率完全不变，停在 $0.660$？
2. **二次界与线性界：** 在什么任务条件下，复合误差命题的（ii）（$u\,\varepsilon\,T$）会退回二次的 $O(\varepsilon\,T^2)$ 速率，即使 $\varepsilon$ 在 $d_t^{\hat{\pi}}$ 上很小？
3. **合上剩余的间隙：** 在平稳的 FrozenLake 上跑 4 轮 DAgger 之后，学习器的成功率饱和在 $0.735$。要把成功率从 $0.735$ 推向 $1.000$，必须改变什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 在确定性的平稳的冰上，专家在每个回合里都走完全相同的 6 格路径；再加 $1{,}000$ 个回合只是重复那 6 对，从不给路径外的格子 $1, 2, 3, 6, 10$ 打标签。
2. 当单独一次错误是致命的或不可恢复的（例如落入冰洞），一步恢复代价 $u$ 等于剩余的视界 $\approx T - t$，使 $u\,\varepsilon\,T = \Theta(\varepsilon\,T^2)$。
3. 我们必须把分类器的每步拟合误差 $\varepsilon$ 降到 $0.182$ 以下（例如训练更多步，或贪心部署）；DAgger 只去掉分布偏移，不去掉基础的分类误差 $\varepsilon$。
:::
:::

::: {.slide title="小结：模仿学习方法（Summary: Imitation Learning Methods）"}
[要点]{.kicker}

| 方法 / 区制 | 训练分布 | 期望回报的缺口与关键性质 |
|:--|:--|:--|
| **行为克隆（BC）** | 专家状态 $s \sim d_t^{\pi^*}$ | $\leq \varepsilon T(T+1)/2 = O(\varepsilon T^2)$；不需要与环境交互，也不需要奖励 |
| **贪心的 BC 部署** | 专家状态 $s \sim d_t^{\pi^*}$ | 若路径上 $\mathrm{argmax}_a \hat{\pi}(a \mid s) = \pi^*(s)$，则在确定性任务上成功 |
| **DAgger** | 聚合的学习器状态 $s \sim d_t^{\hat{\pi}_k}$ | 对可恢复的任务 $\leq u\,\varepsilon\,T = O(u\varepsilon T)$；需要一位随时待命的交互式专家 |
| **语言模型 SFT** | 精选的人类或教师前缀 | 随着误差移动上下文，在长的推理链上遭受暴露偏差 |
| **同策略蒸馏** | 由教师重标注的学生前缀 | 用教师的对数几率 $\pi^*(\cdot \mid x, y_{<t})$ 为语言模型实现 DAgger |

::: {.d2l-note}
**接下来（§{sec_optimal_control} 最优控制与 §{sec_policygradient} 策略梯度）：** 当没有专家可供模仿时，我们或者经由 LQR、iLQR 和 MPC（§{sec_optimal_control}）直接对已知的连续物理 $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$ 微分，或者经由得分函数的策略梯度（§{sec_policygradient}），从抽出的标量奖励优化一条参数化的策略 $\pi_\theta(a \mid s)$。
:::
:::

