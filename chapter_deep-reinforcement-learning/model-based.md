# 学到的模型与规划（Learned Models and Planning）
:label:`sec_model_based`

软演员–评论家（soft actor-critic）在几千次转移（transition）之后把摆荡了起来，而且它以同一种方式使用每一次转移：作为评论家（critic）一次回归（regression）的目标（target），即一份奖励（reward）加上下一状态（state）的折扣（discount）价值（value）。一次转移记录的不止这些。它表明摆在某个力矩（torque）下如何运动，而这运动背后的物理在每一次访问时都相同。一个被推过几次秋千的孩子，能说出秋千片刻之后会在哪里，以及要多用力推才能把它送得更高。智能体（agent）能否从几百步里学到摆的物理，并规划（plan）出荡上去的办法，既没有评论家，也没有策略（policy）？

:numref:`sec_qlearning` 在湖上做过这件事。它把见过的转移计进一个估计的模型（model），并在这份估计上跑价值迭代（value iteration），把它当作精确的来对待。:numref:`sec_optimal_control` 在摆的连续状态上规划，办法是在 iLQR 里对已知的物理求导，并用滚动时域（receding-horizon）的模型预测控制（model predictive control, MPC）在每一步重新规划。物理未知时，摆的连续状态无法计数，于是回归取代计数：一个网络（network）学习从当前状态和力矩预测下一状态和奖励。滚动时域搜索取代价值迭代或 iLQR：智能体在学到的模型里试许多力矩序列，并执行最好的那一条的第一个力矩。Sutton 的 Dyna 架构在 1990 年把学到的模型与规划结合在一起 :cite:`Sutton.1990`，用这种方式搜索的神经网络（neural network）模型，能从几分钟的经验控制模拟的机器人 :cite:`Nagabandi.Kahn.Fearing.ea.2018`。

模型让智能体用计算代替经验：每一个真实步之后可以跟上几千个想象的步。搜索也可以从策略所提议的出发，并把结果教回给策略。AlphaZero 和 MuZero 以这种方式学会了下得超过人类的棋 :cite:`Silver.Hubert.Schrittwieser.ea.2018,Schrittwieser.Antonoglou.Hubert.ea.2020`，由学到的策略引导的搜索，也是语言模型在测试时花费额外计算的一种方式。本节我们用一个随机回合（episode）拟合摆的模型，度量它的误差如何沿一条计划增长，用它来规划，并把搜索变成一条更好的策略。一个问题贯穿始终：模型在离它的数据多远的地方还可以被信任？

```{.python .input #model-based-setup}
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

```{.python .input #model-based-learned-models-and-planning}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #model-based-learned-models-and-planning}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #model-based-learned-models-and-planning-1}
%%tab pytorch, jax
import gymnasium as gym
```

```{.python .input #model-based-learned-models-and-planning-2}
%%tab pytorch
torch.set_num_threads(1)
```

## 从数据得到的动力学模型（A Dynamics Model from Data）

### 用回归代替计数（Regression in Place of Counting）

摆（`Pendulum-v1`）是 :numref:`sec_optimal_control` 里以已知物理引入、又在 :numref:`sec_deeprl` 和 :numref:`sec_sac` 里用无模型（model-free）方法处理的连续控制基准（benchmark）。一根摆挂在电动转轴上；状态是 $s = (\cos\vartheta, \sin\vartheta, \dot\vartheta)$，其中 $\vartheta$ 是相对竖直向上的角度，动作（action）是力矩 $a \in [-2, 2]$。每一步给出奖励 $-(\vartheta^2 + 0.1\,\dot\vartheta^2 + 0.001\,a^2)$，$\vartheta$ 被卷到 $[-\pi, \pi]$，一个回合持续 200 步。静止地挂在底部的摆每步损失 $\pi^2 \approx 9.9$，一个回合大约 $2{,}000$；随机力矩损失大约 $900$ 到 $1{,}700$；一个把摆荡起并平衡住的控制器越过 :numref:`sec_optimal_control` 和 :numref:`sec_deeprl` 的 $-200$ 线，损失在零到几百之间，取决于它从哪里出发。

环境的一个*模型*预测环境做什么。我们用 $\hat f_\phi$ 记一个参数（parameter）为 $\phi$ 的网络，它把状态和动作映射到预测的下一状态和奖励，

$$(\hat s', \hat r) = \hat f_\phi(s, a).$$

在湖上，模型是一张频率表，每一项只从它自己的状态–动作对（state-action pair）的访问来估计。网络在状态之间共享参数，因此一个角度上的转移也教给模型附近的角度。我们在存储的转移 $(s_i, a_i, r_i, s'_i)$ 上用最小二乘（least squares）拟合它，

$$
\min_\phi \sum_i \big\| \hat f_\phi(s_i, a_i) - (s'_i, r_i) \big\|^2.
$$
:eqlabel:`eq_model_least_squares`

拟合要求模型复现每一次存储转移所记录的下一状态和奖励。若用表代替网络，每一对上的最小化器就是在那里观测到的结果的平均：:numref:`sec_qlearning` 的计数模型，退化为它的均值。摆是确定性的，因此均值结果就是那个结果。随机环境则需要下一状态整个分布的模型，正如湖上的计数所提供的。

两个选择让回归变容易。网络预测状态的改变 $s' - s$，而不是 $s'$ 本身，因为在 0.05 秒的一步里摆只动一点点，改变才是值得学的部分。而且每一个输入和目标坐标都按存储数据标准化（standardize）到均值零、方差一，因为坐标处在不同的尺度上：余弦和正弦在 $[-1, 1]$ 里，角速度在 $[-8, 8]$ 里，奖励大约在 $[-16, 0]$ 里。没有标准化，最小二乘大体上只会去拟合奖励。

整节的设定先放在这里：力矩界 $c = 2$，一条计划的深度 $n = 25$，搜索所试的候选计划数，模型每次拟合的 Adam 步数，种子数，以及固定我们测试起始状态的那个种子。

```{.python .input #model-based-regression-in-place-of-counting-1}
%%tab pytorch, jax
c, horizon, num_cand = 2.0, 25, 500   # torque bound, depth n, candidates
fit_steps, num_seeds, test_seed = 1_000, 5, 1_000
```

数据来自完整的回合。`run_episode` 在一个*向量环境*（vector environment）里行动，这是 gymnasium 的容器，它让摆的若干副本锁步地走，因此一次调用可以从十个起始状态同时跑一个控制器（controller）。控制器是任何一个从一批观测到一批动作的函数，`random_controller` 返回一个抽取均匀随机力矩的控制器。`score` 从一个控制器、从十个固定起点跑一个回合，那些起点是环境种子 1000 到 1009，并返回平均回报（return）；它是本节每一个控制器的测试。转移进入一个 `d2l.ReplayBufferC`，即 :numref:`sec_sac` 里带浮点动作列的回放缓冲区（replay buffer）。这里它只当作数组的存储；我们从不从它抽样批量（batch）。

```{.python .input #model-based-regression-in-place-of-counting-2}
%%tab pytorch, jax
def run_episode(envs, controller, buffer=None, seed=None, num_steps=200):
    """One episode in every environment of a vector env, acting by
    controller(obs) -> actions. Returns the returns; records transitions."""
    obs, total = envs.reset(seed=seed)[0], 0.0
    for _ in range(num_steps):
        act = controller(obs)
        next_obs, rew, term, _, _ = envs.step(act)
        for i in range(envs.num_envs if buffer is not None else 0):
            buffer.add(obs[i], act[i], rew[i], next_obs[i], float(term[i]))
        obs, total = next_obs, total + rew
    return total

def random_controller(rng, scale=c):
    """Uniformly random torques: the data of the first episode."""
    return lambda obs: rng.uniform(-scale, scale, (len(obs), 1)).astype(
        np.float32)

def score(controller, num_starts=10, seed=test_seed):
    """Mean return of a controller over ten fixed Pendulum starts."""
    envs = gym.make_vec('Pendulum-v1', num_envs=num_starts,
                        vectorization_mode='sync')
    return run_episode(envs, controller, seed=seed).mean()
```

`model_data` 把存储的转移变成回归的输入 $(s, a)$ 和目标 $(s' - s, r)$，连同它们的均值和标准差。

```{.python .input #model-based-regression-in-place-of-counting-5}
%%tab pytorch, jax
def model_data(buffer):
    """Inputs (s, a) and targets (s' - s, r) of the stored transitions,
    with their means and standard deviations."""
    n = buffer.size
    x = np.concatenate([buffer.obs[:n], buffer.act[:n]], -1)
    y = np.concatenate([buffer.next_obs[:n] - buffer.obs[:n],
                        buffer.rew[:n, None]], -1)
    return x, y, (x.mean(0), x.std(0) + 1e-6, y.mean(0), y.std(0) + 1e-6)
```

`DynamicsModel` 是一个多层感知机（multilayer perceptron），两个隐藏层各 64 个单元，用光滑的 SiLU 激活（:numref:`sec_mlp`）。它把标准化统计量作为状态的一部分，放在参数旁边；前向传播把输入标准化，撤销输出的标准化，并把预测的改变加到状态上。`fit_model` 从全部存储数据重算统计量，然后在 256 个转移的小批量（minibatch）上走 Adam 步。它的优化器（optimizer）在 `make_model` 里与模型一起创建一次，因此后来的每次拟合都从先前的参数继续，而不是从头开始。

```{.python .input #model-based-regression-in-place-of-counting-3}
%%tab pytorch
class DynamicsModel(nn.Module):
    """(s', r) from (s, a): an MLP that maps standardized inputs to the
    standardized change of state and reward."""
    def __init__(self, obs_dim=3, act_dim=1, hidden=64):
        super().__init__()
        d_in, d_out = obs_dim + act_dim, obs_dim + 1
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, d_out))
        self.register_buffer('mu_x', torch.zeros(d_in))   # standardization
        self.register_buffer('sd_x', torch.ones(d_in))
        self.register_buffer('mu_y', torch.zeros(d_out))
        self.register_buffer('sd_y', torch.ones(d_out))

    def forward(self, obs, act):
        x = (torch.cat([obs, act], -1) - self.mu_x) / self.sd_x
        y = self.net(x) * self.sd_y + self.mu_y   # (s' - s, r) in data units
        return obs + y[..., :-1], y[..., -1]

def make_model(seed, lr=1e-3):
    torch.manual_seed(seed)
    model = DynamicsModel()
    return model, torch.optim.Adam(model.parameters(), lr=lr)

def fit_model(model, opt, buffer, rng, num_steps=fit_steps, batch_size=256):
    """Least squares on all stored transitions, in standardized units."""
    x, y, stats = model_data(buffer)
    model.mu_x, model.sd_x, model.mu_y, model.sd_y = map(torch.as_tensor,
                                                         stats)
    mu_x, sd_x, mu_y, sd_y = stats
    x = torch.as_tensor((x - mu_x) / sd_x)
    y = torch.as_tensor((y - mu_y) / sd_y)
    for _ in range(num_steps):
        i = torch.as_tensor(rng.integers(len(x), size=batch_size))
        loss = ((model.net(x[i]) - y[i]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(loss.detach())
```

```{.python .input #model-based-regression-in-place-of-counting-3}
%%tab jax
class DynamicsModel(nnx.Module):
    """(s', r) from (s, a): an MLP that maps standardized inputs to the
    standardized change of state and reward."""
    def __init__(self, obs_dim=3, act_dim=1, hidden=64, rngs=None):
        d_in, d_out = obs_dim + act_dim, obs_dim + 1
        self.net = nnx.Sequential(
            d2l.Linear(d_in, hidden, rngs=rngs), jax.nn.silu,
            d2l.Linear(hidden, hidden, rngs=rngs), jax.nn.silu,
            d2l.Linear(hidden, d_out, rngs=rngs))
        self.stats = nnx.Variable((jnp.zeros(d_in), jnp.ones(d_in),
                                   jnp.zeros(d_out), jnp.ones(d_out)))

    def __call__(self, obs, act):
        mu_x, sd_x, mu_y, sd_y = self.stats.get_value()
        x = (jnp.concatenate([obs, act], -1) - mu_x) / sd_x
        y = self.net(x) * sd_y + mu_y          # (s' - s, r) in data units
        return obs + y[..., :-1], y[..., -1]

def make_model(seed, lr=1e-3):
    model = DynamicsModel(rngs=nnx.Rngs(seed))
    return model, nnx.Optimizer(model, optax.adam(lr), wrt=nnx.Param)

@nnx.jit
def model_step(model, opt, x, y):
    loss = lambda m: ((m.net(x) - y) ** 2).mean()
    value, grads = nnx.value_and_grad(loss)(model)
    opt.update(model, grads)
    return value

def fit_model(model, opt, buffer, rng, num_steps=fit_steps, batch_size=256):
    """Least squares on all stored transitions, in standardized units."""
    x, y, stats = model_data(buffer)
    model.stats.set_value(tuple(jnp.asarray(v) for v in stats))
    mu_x, sd_x, mu_y, sd_y = stats
    x, y = (x - mu_x) / sd_x, (y - mu_y) / sd_y
    step = nnx.cached_partial(model_step, model, opt)
    for _ in range(num_steps):
        i = rng.integers(len(x), size=batch_size)
        loss = step(x[i], y[i])
    return float(loss)
```

:begin_tab:`jax`
层是 `d2l.Linear`，这两章里每一个 JAX 网络所用的初始化（:numref:`sec_deeprl`）。统计量住在一个 `nnx.Variable` 里，因此下面编译好的函数在每一次重新拟合之后读它们的当前值。`model_step` 是一步编译好的 Adam，`nnx.cached_partial` 在每次拟合时把模型和优化器绑定到它上面一次。
:end_tab:

我们从种子 0 收集一个随机力矩的回合，并把模型拟合到它的 200 次转移：

```{.python .input #model-based-regression-in-place-of-counting-4}
%%tab pytorch, jax
env = gym.make_vec('Pendulum-v1', num_envs=1, vectorization_mode='sync')
rng = np.random.default_rng(0)
buffer = d2l.ReplayBufferC(200, 3, 1)
print(f'return of the random episode: '
      f'{run_episode(env, random_controller(rng), buffer, seed=0)[0]:.0f}')
model, opt = make_model(0)
print(f'final minibatch loss (standardized units): '
      f'{fit_model(model, opt, buffer, rng):.4f}')
```

随机回合损失大约一千，拟合结束时的损失是目标方差的一小部分，而在标准化单位里这个方差是一。

### 手算一步（One Step by Hand）

小的训练损失并不告诉我们模型预测什么。我们用问题的单位看这个回合的一次转移。`rollout_model` 把一个状态和一串动作送过模型，每一个预测的状态成为下一步的输入；只有一个动作时，它就是一次预测。

```{.python .input #model-based-one-step-by-hand-1}
%%tab pytorch
@torch.inference_mode()
def rollout_model(model, obs, actions):
    """Open-loop rollout in the model: obs (..., 3) and actions (..., n, 1)
    give the predicted states (..., n, 3) and rewards (..., n), numpy in
    and out."""
    s, actions = torch.as_tensor(obs), torch.as_tensor(actions)
    states, rewards = [], []
    for t in range(actions.shape[-2]):
        s, r = model(s, actions[..., t, :])
        states.append(s)
        rewards.append(r)
    return torch.stack(states, -2).numpy(), torch.stack(rewards, -1).numpy()
```

```{.python .input #model-based-one-step-by-hand-1}
%%tab jax
@nnx.jit
def _rollout_model(model, obs, actions):
    def step(s, a):
        s, r = model(s, a)
        return s, (s, r)
    _, (states, rewards) = jax.lax.scan(step, obs,
                                        jnp.moveaxis(actions, -2, 0))
    return jnp.moveaxis(states, 0, -2), jnp.moveaxis(rewards, 0, -1)

def rollout_model(model, obs, actions):
    """Open-loop rollout in the model: obs (..., 3) and actions (..., n, 1)
    give the predicted states (..., n, 3) and rewards (..., n), numpy in
    and out."""
    return jax.tree.map(np.asarray, _rollout_model(model, obs, actions))
```

:begin_tab:`jax`
`rollout_model` 用编译好的 `_rollout_model` 里的 `jax.lax.scan` 跑这些步，它对输入的每一种形状编译一次，而本节只用少数几种形状调用它；结果作为 NumPy 数组返回，和另一个标签页一样。
:end_tab:

```{.python .input #model-based-one-step-by-hand-2}
%%tab pytorch, jax
def angle(s):
    """Angle from upright in degrees, from states (cos, sin, velocity)."""
    return np.degrees(np.arctan2(s[..., 1], s[..., 0]))

i = 100
pred, r_hat = rollout_model(model, buffer.obs[i], buffer.act[i][None])
print('s       ', buffer.obs[i].round(4), f'a = {buffer.act[i, 0]:.4f}')
print("true s' ", buffer.next_obs[i].round(4), f'r = {buffer.rew[i]:.4f}')
print("model s'", pred[0].round(4), f'r = {r_hat[0]:.4f}')
print(f'angle error {abs(angle(pred[0]) - angle(buffer.next_obs[i])):.3f} '
      f'degrees')
```

在第 100 步，摆位于 $\vartheta = \operatorname{atan2}(-0.3394, -0.9407) = -2.795$ 弧度，大约离竖直向上 $160$ 度，并以每秒 $5.69$ 弧度摆动，力矩几乎为零。奖励是 $-(2.795^2 + 0.1 \cdot 5.690^2 + 0.001 \cdot 0.08^2) = -11.05$，与打印的一致。在一步的 0.05 秒里，角度移到 $\operatorname{atan2}(-0.5789, -0.8154) = -144.6$ 度，大约 $5.6 \times 0.05 = 0.28$ 弧度或 16 度，模型把这次移动预测到一度的一个分数以内。它的奖励偏差不到十分之三。一步很容易：它是对模型刚刚见过的状态的一个小修正。

### 复合误差（Compounding Error）

一条计划需要的不止一步。要给一串力矩打分，模型必须向前预测 25 步，而从第二步起它的输入是它自己先前的预测。模型只在真实状态上训练，从未在它自己略有偏差的状态上训练，因此一步的误差改变下一步的输入：角度上的小误差改变重力所施加的力矩，这改变速度，这又进一步改变角度。我们用*开环*（open-loop）展开来度量这一点：展开跟随一个回合里记录的动作，而模型预测状态，并把 $k$ 步之后的预测角度与记录的相比较。

`kstep_error` 在一个回合的每一步上开始一次展开，只要该步在结束前还留有 25 步，并报告 $k = 1, 5, 10, 25$ 步之后角度的均方根误差，卷过之后使 $+179$ 度与 $-179$ 度相距两度。

```{.python .input #model-based-compounding-error-1}
%%tab pytorch, jax
def kstep_error(model, buffer, first=0, ks=(1, 5, 10, 25), T=200):
    """RMS angle error (degrees) of open-loop model rollouts along the
    recorded actions, from every step of the stored T-step episodes (rows
    first onward) that leaves max(ks) steps before the episode ends."""
    n = max(ks)
    ep = lambda x: x[first:buffer.size].reshape(-1, T, *x.shape[1:])
    obs, act, nxt = ep(buffer.obs), ep(buffer.act), ep(buffer.next_obs)
    windows = lambda x: np.stack([x[:, t:t + n]
                                  for t in range(T - n + 1)], 1)
    pred = rollout_model(model, obs[:, :T - n + 1], windows(act))[0]
    d = np.radians(angle(pred) - angle(windows(nxt)))
    d = np.arctan2(np.sin(d), np.cos(d))         # wrapped to (-pi, pi]
    return [np.degrees(np.sqrt(np.mean(d[..., k - 1] ** 2))) for k in ks]
```

对五个种子中的每一个，我们把模型拟合到一个随机回合，并在同一种子的第二个随机回合上测试它：

```{.python .input #model-based-compounding-error-2}
%%tab pytorch, jax
models = []
print('seed   k=1    k=5   k=10   k=25   (degrees, held-out random episode)')
for seed in range(num_seeds):
    rng = np.random.default_rng(seed)
    train, test = d2l.ReplayBufferC(200, 3, 1), d2l.ReplayBufferC(200, 3, 1)
    run_episode(env, random_controller(rng), train, seed=seed)
    run_episode(env, random_controller(rng), test)
    m, o = make_model(seed)
    fit_model(m, o, train, rng)
    models.append((m, test))
    errors = kstep_error(m, test)
    print(f'{seed:4d} ' + ' '.join(f'{e:6.2f}' for e in errors))
```

在每一个种子上，十步之后的误差是一步之后的好几倍，而一步之后在大多数种子上是一度的一个分数。25 步之后误差依赖于种子，但在这些留出（held-out）的回合上它停留在大约 20 度以下：在随机力矩下，摆一直在底部附近摆动，训练回合也去过那里。规划器把摆带到别处之后，我们再回到这个但书。

一条计划的深度是一个旋钮，就像 :numref:`sec_actorcritic` 里 $n$ 步回报的那个 $n$。更深的计划看见一个力矩更远的后果；一次摆起（swing-up）要几十步，而在摆升起之前就结束的计划，分不清好的泵送序列和坏的。但每再走一步，就把模型的误差加进预测。我们用 $n = 25$ 步，即 1.25 秒，习题 :exref:`ex_model-based-horizon` 转动这个旋钮。

## 在模型里规划（Planning in the Model）

### 随机打靶（Random Shooting）

在模型内部，试一串力矩只花费几次矩阵乘法，没有真实的步。最简单的搜索直接利用这一点。假设摆静止地挂在底部。我们抽五串 25 个力矩的随机序列，在上面拟合的模型里把每一串展开，并把它预测的奖励加起来：

```{.python .input #model-based-random-shooting-1}
%%tab pytorch, jax
rng = np.random.default_rng(0)
s = np.array([[-1.0, 0.0, 0.0]], np.float32)      # hanging down, at rest
A = rng.uniform(-c, c, (1, 5, horizon, 1)).astype(np.float32)
_, r_hat = rollout_model(model, np.repeat(s[:, None], 5, axis=1), A)
real = gym.make('Pendulum-v1').unwrapped         # the same sequences, for real
for a, ret in zip(A[0], r_hat[0].sum(-1)):
    real.reset()
    real.state = np.array([np.pi, 0.0])          # angle, velocity
    true = sum(real.step(a_t)[1] for a_t in a)
    print(f'first actions {a[:3, 0].round(2)}  predicted {ret:7.1f}  '
          f'true {true:7.1f}')
```

静止悬挂 25 步大约损失 $25 \times 9.9 \approx 247$，五个预测都远高于此，彼此只差几点。最后一列在真实环境里、从同一状态重放同样的五串。它们损失在 223 到 242 之间：把摆从底部轻轻摇开一点，相对于静止悬挂省下 5 到 24 点，而不是模型预测的 60 到 80 点。模型在每一串上都乐观了 40 到 70 点。可能的原因是覆盖（coverage）。在随机回合里摆快速扫过底部，因此模型从未见过它几乎静止地挂在那里，而它对那个状态的奖励过高。即便如此，预测回报最高的那一串，在真实环境里也是五串中最好的，而在候选之间选择只需要它们的排序，不需要它们的值。五串之中我们会挑那一串，并施加它的第一个力矩。模型可以被信任到多远，在这个最小的情形里已经是那个问题：这里它的值是错的，它的选择是对的。

这就是*随机打靶*（random shooting）：抽取许多候选序列 $(a_0^{(j)}, \ldots, a_{n-1}^{(j)})$，预测它们的回报

$$\hat G^{(j)} = \sum_{t=0}^{n-1} \hat r_t^{(j)},$$

其中 $\hat r_t^{(j)}$ 是模型对候选 $j$ 的第 $t$ 步的奖励，并保留最好的。这个和是无折扣的，因为在 25 步、$\gamma = 0.99$ 时，折扣至多把权重改变大约五分之一。只执行最好序列的第一个力矩。下一步智能体观测真实状态，并从那里再规划。这就是 :numref:`sec_optimal_control` 的滚动时域模型预测控制，那里用摆的已知运动方程来规划；这里搜索在学到的模型 $\hat f_\phi$ 内部运行。每一步重新规划，使模型的误差不会沿被执行的轨迹（trajectory）累积，因为下一次真实观测在误差能够复合之前替换了预测；一条计划后面几步上的误差，仍然塑造哪一个第一力矩获胜。

`plan` 对一批 $B$ 个状态同时做这件事。它用高斯（Gaussian）噪声把每个状态的给定计划扰动成 500 个候选，把给定计划本身留作其中之一，把力矩裁剪（clip）到 $[-c, c]$，用 `rollout_model` 把全部候选展开，并返回每个状态的最好序列及其预测回报。因为给定计划是候选之一，返回的计划的预测回报永远不低于它出发的那条计划。一个动作花费 $500 \times 25 = 12{,}500$ 次模型评估。

```{.python .input #model-based-random-shooting-2}
%%tab pytorch, jax
def plan(model, obs, init, rng, noise=c, num_cand=num_cand, scale=c):
    """Random shooting around a plan for each of B states: obs (B, 3), init
    (B, n, 1). Each plan is perturbed into num_cand candidates (the plan
    itself is one), all are rolled out in the model, and the candidate with
    the highest predicted return is returned with that return."""
    B = len(obs)
    A = init[:, None] + noise * rng.standard_normal(
        (B, num_cand) + init.shape[1:], dtype=np.float32)
    A[:, 0] = init
    A = np.clip(A, -scale, scale)
    s = np.repeat(obs[:, None], num_cand, axis=1)          # (B, num_cand, 3)
    ret = rollout_model(model, s, A)[1].sum(-1)            # (B, num_cand)
    best = ret.argmax(1)
    return A[np.arange(B), best], ret[np.arange(B), best]
```

### 热启动（Warm Starts）

搜索该从哪条计划出发？没有任何知识时，它会在每一步抽取全新的随机序列。这丢掉了一步之前找到的计划，那条计划想必是好的，并迫使搜索在每一步重新在 500 条随机序列里找一次摆起。相继的力矩于是来自互不相关的计划。*热启动*（warm start）复用前一条计划：它的第一个力矩刚刚被执行，因此剩下的 24 个向前移一步，补上一个零力矩，搜索再扰动这条移位后的计划。一条好计划于是被找到一次，并逐步被细化。:numref:`fig_rl_model_planning` 展示这种搜索的一步。

![在学到的模型里用热启动的随机打靶来规划。（a）在状态 $s_t$，围绕前一条计划移位一步之后（虚线）抽取的候选动作序列，经 $\hat f_\phi$ 展开 25 步，并用预测奖励之和打分（右边的数字）；只执行最好序列（蓝色）的第一个动作。（b）真实的下一状态与预测的略有不同（空心圆），规划器从它重新开始，围绕（a）的最好计划移位一步之后。（c）模型的开环误差随视界（horizon）增长，这是每一步都重新规划的一个理由。纵轴和分数来自一个示意的一维模型，不是来自摆；一个分数把每一步的奖励加起来，包括速度和力矩的代价，因此结束时最接近竖直向上的序列不必得分最高。](../img/mdl-rl-model-planning.svg)
:label:`fig_rl_model_planning`

`mpc` 从模型搭这样一个控制器。计划住在控制器的闭包里，每个环境一条，在它第一次被调用时创建；扰动的标准差等于力矩界 $c = 2$。在五个种子的分开运行里，在另一组十个起点上打分，我们把它与一个每一步抽取 500 条全新的、均匀随机序列的规划器比较。600 个真实步之后，热启动的规划器在每一次运行上得分大约在 $-115$ 到 $-155$ 之间，全新的规划器大约在 $-165$ 到 $-555$ 之间；1,000 个真实步之后，全新的规划器在每一个种子上仍差 40 到 110 点。

```{.python .input #model-based-warm-starts}
%%tab pytorch, jax
def mpc(model, rng, horizon=horizon, noise=c):
    """Model-predictive control: at every step plan in the model, starting
    from the previous plan shifted by one step, and execute its first
    action."""
    plans = None
    def controller(obs):
        nonlocal plans
        if plans is None:
            plans = np.zeros((len(obs), horizon, 1), np.float32)
        shifted = np.concatenate([plans[:, 1:], np.zeros_like(plans[:, :1])],
                                 1)
        plans = plan(model, obs, shifted, rng, noise)[0]
        return plans[:, 0]
    return controller
```

### 从几个回合摆起（Swing-Up from a Few Episodes）

规划器需要多少真实步？`mpc_run` 从一个随机回合开始。然后三次：在到目前为止的全部数据上重新拟合模型，在十个测试起点上给规划器打分，并用规划器跑一个回合以收集更多数据；最后再来一次重新拟合和打分。因此这些分数度量由 200、400、600 和 800 个真实步搭成的规划器。

```{.python .input #model-based-swing-up-from-a-few-episodes-1}
%%tab pytorch, jax
def mpc_run(seed, num_rounds=3):
    """One random episode, then rounds of: refit the model on all data,
    score the planner on the ten test starts, collect one MPC episode."""
    env = gym.make_vec('Pendulum-v1', num_envs=1, vectorization_mode='sync')
    rng, (model, opt) = np.random.default_rng(seed), make_model(seed)
    buffer = d2l.ReplayBufferC(200 * (num_rounds + 1), 3, 1)
    run_episode(env, random_controller(rng), buffer, seed=seed)
    scores = []
    for r in range(num_rounds + 1):
        fit_model(model, opt, buffer, rng)
        scores.append(score(mpc(model, rng)))
        if r < num_rounds:
            run_episode(env, mpc(model, rng), buffer)
    return scores, buffer
```

打印输出给出四个收集到的回合的回报和四个分数，共五个种子：

```{.python .input #model-based-swing-up-from-a-few-episodes-2}
%%tab pytorch, jax
runs = [mpc_run(seed) for seed in range(num_seeds)]
print('seed  episode returns: random, MPC x 3 |'
      '  test score at 200/400/600/800 steps')
for seed, (scores, buf) in enumerate(runs):
    rets = buf.rew[:buf.size].reshape(-1, 200).sum(1)
    print(f'{seed:4d} ' + ''.join(f'{r:7.0f}' for r in rets) + '  | '
          + ''.join(f'{s:7.0f}' for s in scores))
```

什么是好的分数？从十个测试起点出发，一个荡起并平衡的控制器，从最靠近顶部的起点几乎不损失什么，从靠近底部的五个起点每一个损失大约 250 到 320，平均大约 170。:numref:`sec_sac` 的软演员–评论家，它的贪心（greedy）演员（actor）在每个回合之后以同样的方式打分，稳定在 $-170$ 附近，并在大约 5,000 到 7,500 步之后第一次到达 $-200$，每步一次更新。

600 个真实步、三个回合之后，规划器在每一次运行上得分大约在 $-165$ 到 $-215$ 之间，接近那个水平，800 步之后大约在 $-170$ 到 $-195$ 之间。它在 200 到 800 个真实步之后第一次到达 $-200$，在大多数运行上到 600 步就到了。在五个种子中的三个上，仅随机回合的模型已经给出一个规划器，得分大约在 $-175$ 到 $-340$ 之间，远离随机策略的 $-1{,}000$，并且更低。在另外两个上，种子 3 和 4，第一个规划器失败，分数靠近 $-1{,}500$；它的前一两个回合也失败，而 600 个真实步之后同一个规划器成功。

### 覆盖（Coverage）

两个慢的种子正是随机回合损失最多的两个，大约 $1{,}500$ 和 $1{,}700$：随机力矩从未把摆抬过水平线。我们对每个种子取拟合到那一个随机回合的模型，如上误差表，并沿规划器自己的回合而不是第二个随机回合来测试它：

```{.python .input #model-based-coverage}
%%tab pytorch, jax
print('seed   k=1    k=5   k=10   k=25   (degrees, the planner\'s episodes)')
for seed, ((m, _), (_, buf)) in enumerate(zip(models, runs)):
    errors = kstep_error(m, buf, first=200)      # skip the random episode
    print(f'{seed:4d} ' + ' '.join(f'{e:6.1f}' for e in errors))
```

在种子 0 到 2 上，沿规划器回合的误差开始时和随机数据上一样小，一步之后是一度的一个分数，25 步之后增长到几十度。这些回合的大部分时间靠近竖直向上的位置，那里摆是不稳定的，预测角度的小误差决定它往哪一侧倒。在种子 3 和 4 上，误差在单步之后就是好几度，五步之后是几十度。模型在它的数据去过的地方准确，在别处是错的。在湖上，一对从未被试过的，对计数模型看来一文不值；这里网络外推进它从未见过的上半圆，而它的外推是错的。规划器失败的尝试正是修补它的东西：一次摆起的尝试，哪怕失败，也把摆带到比随机力矩更高的地方，并记录那里发生了什么。下一次重新拟合时，模型有了来自那些状态的数据，建立在它上面的计划就奏效。规划器没有任何显式的探索（exploration）规则就在探索，因为它走向模型许诺奖励的地方，而模型在它错了的地方被纠正。

### 一个真实步的代价（The Cost of a Real Step）

规划器在 200 到 800 个真实步之后第一次到达 $-200$。在同样的分数上，即十个测试起点上的平均，软演员–评论家在每个环境步一次梯度步时，大约 5,000 到 7,500 个真实步之后第一次到达 $-200$，在每个环境步十次梯度步时大约 1,600 到 4,000。这些是 :numref:`sec_sac` 的代码的运行，用它学到的温度（temperature），每种设定五个种子，计数包括它最初一千步的随机热身。在环境步这条轴上，规划器需要的大约是第一种的十分之一，比第二种少几倍。

另一条轴是计算。规划器的每一个动作都是一次搜索：12,500 次模型评估，对这个小网络在一个 CPU 核上是几毫秒，而每个回合还加上一次一千 Adam 步的重新拟合。软演员–评论家每个真实步对三个小网络做一或十次梯度步，而行动只需要它的演员的一次前向传播（forward pass）。一个真实的机器人还必须在它的控制周期内完成搜索，这里是 0.05 秒。模型并不使学习免费。它把代价从经验——在机器人上稀缺——搬到计算——在机器人的控制器上稀缺。

## 作为策略改进的搜索（Search as Policy Improvement）

### 由演员播种的搜索（Search Seeded by the Actor）

规划器没有策略。每一个动作都需要一次完整的搜索，而它找到的东西，除了经由模型和上一步移位后的计划，什么也不被记住。一个策略网络用一次前向传播就能行动，并跨状态泛化（generalize），但它必须被训练，而 :numref:`sec_sac` 需要几千步才能经由一个评论家训练出一个。搜索能否反而训练策略？

从策略自己的计划开始搜索。令演员是一个把状态映射到力矩的网络，$\bar a_\theta(s)$。在模型里，演员从状态 $s$ 出发的计划，是它沿自己预测的轨迹所选择的力矩序列：$a_0 = \bar a_\theta(s)$，$\hat s_1$ 来自 $\hat f_\phi(s, a_0)$，$a_1 = \bar a_\theta(\hat s_1)$，如此 $n$ 步。`actor_plan` 为一批状态计算它。`improve` 把这条计划交给 `plan`，代替移位后的前一条计划，用同样的 500 个候选和同样的扰动，并返回最好候选的第一个力矩。

```{.python .input #model-based-search-seeded-by-the-actor}
%%tab pytorch, jax
def actor_plan(model, actor, obs, horizon=horizon):
    """The actor's own deterministic plan for each state, imagined in the
    model: (B, n, 1)."""
    acts = []
    for _ in range(horizon):
        acts.append(actor.act_greedy(obs))
        obs = rollout_model(model, obs, acts[-1][:, None])[0][:, 0]
    return np.stack(acts, 1)

def improve(model, actor, obs, rng, noise=c):
    """Search seeded by the actor: the best first action for each state."""
    return plan(model, obs, actor_plan(model, actor, obs), rng, noise)[0][:, 0]
```

既然演员自己的计划是候选之一，搜索返回的动作，其计划的预测回报至少和演员的计划一样高。在模型之内、在 $n$ 步之上，由一条策略播种的搜索永远不比该策略差。这是 :numref:`subsec_vi_policy_iteration` 里策略迭代（policy iteration）的贪心步，它在每个状态选择一个至少和当前策略一样好的动作，由策略自己的价值来评判；这里的评判者是模型对接下来 25 步的预测。保证只在模型之内、只在视界之上成立。一个错误的模型可以认证一个更差的动作，而在 25 步之后结束的计划无法给后来发生的事计价。

### 蒸馏进演员（Distillation into the Actor）

若搜索改进了演员，我们就可以训练演员去模仿搜索。这是 :numref:`sec_imitation` 的行为克隆（behavior cloning），以搜索为专家：用 `improve` 给状态打标签，并用平方误差把演员的力矩回归到标签上，因为力矩是连续的。演员是 :numref:`sec_sac` 的 `d2l.SquashedGaussianPolicy`，一个两层网络，其高斯均值被 $c \tanh$ 压缩进力矩范围；我们只训练它被压缩的均值 $\bar a_\theta(s) = c \tanh \mu_\theta(s)$，$\mu_\theta$ 是那里的高斯均值，也就是它的 `act_greedy` 所返回的。`make_actor` 连同 Adam 优化器搭起演员，`distill` 对这个回归走 1,000 步 Adam。

```{.python .input #model-based-distillation-into-the-actor-1}
%%tab pytorch
def make_actor(seed, lr=1e-3):
    actor = d2l.SquashedGaussianPolicy(3, 1, scale=c, seed=seed)
    return actor, torch.optim.Adam(actor.parameters(), lr=lr)

def distill(actor, opt, obs, labels, rng, num_steps=1_000, batch_size=256):
    """Regress the actor's mean action, scale * tanh(mean), onto labels."""
    obs, labels = torch.as_tensor(obs), torch.as_tensor(labels)
    for _ in range(num_steps):
        i = torch.as_tensor(rng.integers(len(obs), size=batch_size))
        a = actor.scale * torch.tanh(actor.policy(obs[i])[0])
        loss = ((a - labels[i]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(loss.detach())
```

```{.python .input #model-based-distillation-into-the-actor-1}
%%tab jax
def make_actor(seed, lr=1e-3):
    actor = d2l.SquashedGaussianPolicy(3, 1, scale=c, seed=seed)
    return actor, nnx.Optimizer(actor, optax.adam(lr), wrt=nnx.Param)

@nnx.jit
def distill_step(actor, opt, obs, labels):
    loss = lambda m: ((m.scale * jnp.tanh(m.policy(obs)[0]) - labels)
                      ** 2).mean()
    value, grads = nnx.value_and_grad(loss)(actor)
    opt.update(actor, grads)
    return value

def distill(actor, opt, obs, labels, rng, num_steps=1_000, batch_size=256):
    """Regress the actor's mean action, scale * tanh(mean), onto labels."""
    step = nnx.cached_partial(distill_step, actor, opt)
    for _ in range(num_steps):
        i = rng.integers(len(obs), size=batch_size)
        loss = step(obs[i], labels[i])
    return float(loss)
```

:begin_tab:`jax`
`distill_step` 是这个回归的一步编译好的 Adam，由 `nnx.cached_partial` 在每次调用 `distill` 时绑定到演员和它的优化器上一次，正如 `model_step` 被绑定到模型上。
:end_tab:

`search_and_distill` 的每一轮（:numref:`fig_rl_search_distill`）重新拟合模型，用搜索给随机抽取的 200 个存储状态打标签，把这些标签蒸馏（distill）进演员，并用搜索行动收集一个真实回合。只有当前这一轮的标签训练演员；更早轮的标签不保留。用搜索行动使每个回合达到当前模型和演员所允许的那么好，因此数据到达一个好控制器所访问的状态。若再有一个也预测每个状态价值的网络、一次在离散着法上的树搜索，以及一个把搜索的目标保留过许多局的缓冲区，这个用搜索行动、打标签、蒸馏的循环就是 AlphaZero 的循环。

![一轮搜索与蒸馏。模型在全部存储转移上重新拟合；由演员播种的搜索给 200 个存储状态打标签；演员被回归到这些标签上；用搜索行动收集的一个真实回合，为下一轮提供新的转移。](../img/mdl-rl-search-distill.svg)
:label:`fig_rl_search_distill`

循环按轮记录用搜索收集的回合的回报，以及演员单独行动、完全不用搜索时的分数；结束时它在十个起点上给用搜索行动打分。两条曲线度量不同的东西。第一条是每轮一个训练回合，从那个回合碰巧出发的地方开始，因此它随起始状态移动的程度不亚于随智能体；一个单独的困难起点表现为一次下跌。第二条是十个测试起点上的平均，也就是本节别处所用的分数。

```{.python .input #model-based-distillation-into-the-actor-2}
%%tab pytorch, jax
def search_and_distill(seed, num_rounds=8, num_labels=200):
    """One random episode, then rounds of: refit the model, label stored
    states with the search, regress the actor onto the labels, collect one
    episode acting with search. Returns per round the collected return and
    the actor's score alone, and the final score acting with search."""
    env = gym.make_vec('Pendulum-v1', num_envs=1, vectorization_mode='sync')
    rng, (model, opt) = np.random.default_rng(seed), make_model(seed)
    actor, actor_opt = make_actor(seed)
    buffer = d2l.ReplayBufferC(200 * (num_rounds + 1), 3, 1)
    run_episode(env, random_controller(rng), buffer, seed=seed)
    search = lambda obs: improve(model, actor, obs, rng)
    rounds = []
    for _ in range(num_rounds):
        fit_model(model, opt, buffer, rng)
        obs = buffer.obs[rng.choice(buffer.size, num_labels, replace=False)]
        distill(actor, actor_opt, obs, search(obs), rng)
        rounds.append([run_episode(env, search, buffer)[0],
                       score(actor.act_greedy)])
    return np.array(rounds), score(search)
```

八轮从一个随机回合开始，因此第 $r$ 轮的演员见过 $200 r$ 个真实步。我们跑三个种子，并画出中位数以及种子上的范围：

```{.python .input #model-based-distillation-into-the-actor-3}
%%tab pytorch, jax
results = [search_and_distill(seed) for seed in range(3)]
rounds = np.array([r for r, _ in results])
d2l.plot_curves({'episode acting with search': rounds[:, :, 0],
                 'actor alone, ten starts': rounds[:, :, 1]},
                'real environment steps', 'return',
                x=200 * np.arange(1, 9), reference=-200)
print('final score on the ten starts, acting with search:',
      ' '.join(f'{s:.0f}' for _, s in results))
```

### 搜索与蒸馏的轮次（Rounds of Search and Distillation）

用搜索行动时，智能体在所示的三次运行的每一次上，都在两到三轮之内把摆荡起来，八轮之后它在十个起点上得分大约在 $-185$ 到 $-245$ 之间，在大多数运行上接近上面热启动的规划器。演员单独在每一次运行上都有改进，从第一轮之后大约 $-900$ 到 $-1{,}600$，到第八轮大约 $-190$ 到 $-1{,}100$，而它的分数可以从一轮到下一轮下跌几百。网络学到了搜索所知道的一部分；靠自己行动时，它还差一截。

这些运行并不表明它为什么差一截，有三个原因是候选。第一个是 :numref:`sec_imitation` 在湖上度量过的分布偏移（distribution shift）。标签从存储的状态抽取，除了随机回合，这些都是搜索访问过的状态。一个不完美地模仿搜索的演员，在单独行动时漂进标签很少的状态，误差在那里复合。数据集聚合（dataset aggregation, DAgger；:numref:`subsec_il_dagger`）在湖上修补了这一点，办法是给学习器自己的状态打标签。第二个是训练集的大小：每一轮在 200 个新标签上训练演员并丢掉更早的，而 DAgger 把标签在所有轮上聚合，AlphaZero 把搜索目标留在缓冲区里。第三个是标签本身：每一个都是 500 个随机候选中最好的那个的第一个力矩，一个有噪声的目标。习题 :exref:`ex_model-based-dagger` 把前两个原因分开。AlphaZero 在测试时也搜索，因此它的网络只需要把搜索的起点弄好。搜索和网络于是互相改进：更好的演员播种更好的搜索，更好的搜索教给演员。

### 把想象的转移当作数据（Imagined Transitions as Data）

模型也可以喂给一个没有规划器的学习器。Dyna :cite:`Sutton.1990` 把真实步与在从模型抽样的转移上的更新交错进行，基于模型的策略优化（model-based policy optimization, MBPO） :cite:`Janner.Fu.Zhang.ea.2019` 对软演员–评论家做这件事：每几百步它重新拟合模型，从回放缓冲区里的状态出发、在模型里把当前演员展开几步，并用这些想象的（imagined）转移填满每个训练批量的大部分（:numref:`fig_rl_branched_rollouts`）。想象的数据有计算所允许的那么多。然而模型的误差进入评论家的目标，短的展开是 MBPO 限制上面所测的复合误差的办法。

![分支展开，示意画出。短的想象展开（橙色，虚线），这里每一个是三个模型步，从回放缓冲区里的真实状态（蓝色）出发，因此模型的误差，即阴影带，只在几步上复合。从第一个状态出发的一次长的想象展开（灰色，点线）漂离数据。](../img/mdl-rl-branched-rollouts.svg)
:label:`fig_rl_branched_rollouts`

这减少摆上的真实步吗？我们跑软演员–评论家，温度固定在 0.2，每个环境步十次梯度步，批量由 5% 的真实转移和 95% 的、来自三步展开的想象转移组成，每 250 步重新拟合模型。在五个种子上，它的贪心演员在 1,500 到 3,000 步之后第一次得分 $-200$ 或更好；没有模型时，在同样的每步十次更新下，用了 1,500 到 2,500。这些运行用了另一组十个固定起点，一个好控制器从那里损失得比从我们的起点少，因此它们比上面引用的运行更早到达 $-200$。在匹配的更新比下，想象的转移并没有减少真实步。MBPO 相对于每步一次更新的软演员–评论家所获得的，很大一部分可以来自每个真实步上额外的更新，回放不用模型就能提供这些更新；一个无模型的学习器，若有高的更新比，并有一个评论家的集成（ensemble）来控制这种比所引起的高估，就达到了与 MBPO 相当的样本效率 :cite:`Chen.Wang.Zhou.ea.2021`。习题 :exref:`ex_model-based-dyna` 重复这个比较。模型帮助最大的地方，正是本节使用它的地方：行动之前向前看，并把搜索变成一条策略。知道自己在哪里不确定的模型集成、学到的潜在（latent）状态的模型，以及结束于一个学到的价值的搜索，把这些想法带得更远；:numref:`sec_deep_rl-further-reading` 描述它们。

我们现在可以从几百步拟合一个动力学模型，穿过它来规划，并教给一条策略搜索所找到的。每一步只在它自己的回合去过的地方、并且只信任 25 步，而它可以靠行动和重新拟合来检验那种信任。:numref:`sec_offline` 拿走行动：数据是一份固定日志，模型或价值函数在那份日志之外所许诺的，都无法被检查。

## 小结

一次转移记录环境如何运动，而一个用最小二乘拟合到转移上的网络，$\hat f_\phi(s, a) \to (\hat s', \hat r)$，把湖的计数模型推广到连续状态。它的一步误差很小，但它们沿一次展开复合，并且在数据从未去过的地方很大。模型预测控制在模型里搜索力矩序列，执行第一个力矩，并在下一步再规划；有了热启动，由一到三个回合搭成的规划器在几百个真实步之后把摆荡起来，而软演员–评论家需要几千步，并且它的每一个动作需要几千次模型评估。由一条策略播种的搜索，预测的回报永远不低于该策略，因此它改进策略，而把演员回归到搜索的动作上，转移了这种改进的一部分；单独行动时，演员落在后面。它的标签大多落在搜索的状态上，每轮很少，而且有噪声，这些运行并不说明三者中哪一个最要紧。把想象的转移当作训练数据，在每步更新次数匹配时，并没有减少软演员–评论家的真实步。

## 练习

1. [code] **计划的深度。** 规划器向前看 $n = 25$ 步。
    1. 在跑任何东西之前，用本节的两张误差表预测 $n = 10$ 和 $n = 50$ 时测试分数会怎样，候选仍保持 500 个。
    1. 对两种深度、三个种子跑 `mpc_run`，并把 600 个真实步之后的分数与 $n = 25$ 的比较。
    1. 从底部摆起要几十步泵送。用它的预测回报能区分什么、不能区分什么来解释 $n = 10$ 的结果，并用误差表解释 $n = 50$ 的结果。一个动作的代价如何随 $n$ 改变？
   :exlabel:`ex_model-based-horizon`

1. [code] **要多少随机数据。** 种子 3 和 4 需要规划器自己失败的回合，模型才盖住上半圆。
    1. 对两个种子，把模型拟合到一、两和五个随机回合。报告摆在数据里到达的最高点（最大的 $\cos\vartheta$），以及每个模型沿规划器回合的 25 步误差，如覆盖表那样。
    1. 仅由随机数据搭成的规划器需要多少个随机回合，才能从大多数测试起点摆起？与规划器自己的回合所需要的 600 步比较，并解释差别。
   :exlabel:`ex_model-based-data`

1. [code] **交叉熵方法。** *交叉熵方法*（cross-entropy method） :cite:`Rubinstein.Kroese.2004` 对每个动作把随机打靶重复若干次，并把抽样分布重新拟合到最好的候选上。
    1. 改 `plan`，使它跑五轮：每一轮之后，把计划的每一个力矩的均值和标准差设为 500 个候选中最好的 50 个的那些，并从这一个高斯抽取下一批 500 个。
    1. 把 600 个真实步之后的测试分数、以及每个动作的模型评估次数，与本节热启动的随机打靶比较。
    1. 不用热启动来跑这个方法，每一步从均值零力矩、标准差 $c$ 出发。一步之内的细化能否代替跨步的细化？
   :exlabel:`ex_model-based-cem`

1. [code] **把分歧当作信任信号。** ● 模型的一个集成可以说出它在哪里不知道 :cite:`Chua.Calandra.McAllister.ea.2018`。
    1. 对种子 3 和 4，用不同的种子把三个模型拟合到随机回合上。沿规划器的回合，把三个模型的分歧（它们预测角度的标准差）与它们平均预测在 1、5 和 25 步之后的误差比较。大的分歧是否预示大的误差？
    1. 在 `plan` 里用三个模型的平均预测回报减去 $\kappa$ 乘以沿其各步加总的分歧来给每个候选打分，$\kappa \in \{0, 1, 10\}$。种子 3 和 4 的第一个 MPC 回合如何改变？
    1. 用 $-\kappa$ 重复（b），即对分歧的奖金。哪一种符号适合仍能收集数据的智能体，哪一种适合不能的？
   :exlabel:`ex_model-based-ensemble`

1. [code] **打在演员自己状态上的标签。** ● 本节的循环用搜索行动来收集回合，并且每一轮只在那一轮的 200 个标签上训练演员。
    1. 继续用搜索收集，但把标签聚合起来：把每一轮打了标签的状态和力矩追加到一个增长的集合上，并在整个集合上蒸馏演员。跑五个种子，并把演员每轮的分数与本节的比较。
    1. 现在用演员单独、`actor.act_greedy` 收集每一轮的回合，用 `improve` 给演员回合的状态打标签，并如（a）那样聚合标签。这是 :numref:`sec_imitation` 的 DAgger，以搜索为专家。三个版本中哪一个给出更稳的演员，比较对正文所说的原因说明了什么？
    1. 在某些种子上，DAgger 版本可能永远不把摆荡起来。检查这样一次运行的数据，并用本节的覆盖表解释失败。两种收集数据的方式可以怎样结合起来？
   :exlabel:`ex_model-based-dagger`

1. [extended] **给软演员–评论家的想象转移。** ●● 基于模型的策略优化 :cite:`Janner.Fu.Zhang.ea.2019` 在模型所想象的转移上训练软演员–评论家。
    1. 把 :numref:`sec_sac` 的 `train_sac` 抄进你的笔记本。热身之后，每 250 个环境步，在回放缓冲区上重新拟合一个 `DynamicsModel`，并从缓冲区抽取的 2,000 个状态出发，在模型里把当前演员展开三步。把最近四次重新拟合的想象转移留在第二个 `d2l.ReplayBufferC` 里，并从它抽取每个批量的 95%。
    1. 每个环境步十次更新，跑五个种子、4,000 步，并每 250 步在十个测试起点上给贪心演员打分。跑对照臂（control arm），即同一个没有模型的循环，用同样的种子。报告每一次运行第一次得分 $-200$ 或更好的那一步。
    1. 为什么对照臂必须使用同样的每个环境步更新次数？用每步一次更新把两臂都重复一遍，并解释差别。
    1. 把展开长度改成一步和十步。本节的误差表预测哪一种结果，你观察到什么？
   :exlabel:`ex_model-based-dyna`

1. [code] **带价值的前瞻。** 本节的规划器在一个固定视界上把奖励加起来，并忽略它之后的事。有了价值函数（value function），视界可以是一步。
    1. 在 CartPole 上，把一个状态为四维的 `DynamicsModel` 拟合到随机动作的 5,000 次转移上；让杆的角度和车的位置按 CartPole 的已知规则决定终结。
    1. 把 :numref:`sec_dqn` 的深度 Q 网络（Deep Q-Network, DQN）训练 10,000 步，并以两种方式贪心地行动：用 $\operatorname{argmax}_a Q(s, a)$，以及用一步前瞻（lookahead） $\operatorname{argmax}_a \big[\hat r(s, a) + \gamma \max_{a'} Q(\hat s'(s, a), a')\big]$。对五个种子比较 20 个回合上的回报。
    1. 在训练 40,000 步之后重复。前瞻在什么时候有帮助，模型的误差在什么时候盖过它所增加的？
   :exlabel:`ex_model-based-cartpole`

[讨论](https://d2l.discourse.group/t/36872)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §15.6]{.kicker}

基于模型的深度强化学习：学到的世界模型与规划<br>**动力学回归 · 复合的展开误差 · 随机打靶 MPC · 热启动 · 策略蒸馏 · Dyna 与 MBPO**
:::
:::

::: {.slide title="为什么每一次转移教的不止一个标量价值（Why Each Transition Teaches More Than a Scalar Value）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **更丰富的监督信号：** 无模型的 SAC 从每一步只抽出一个一维标量评论家目标 $y_t \in \mathbb{R}$，而世界模型（world model）回归到完整的四维物理向量 $(s_{t+1} - s_t, r_t) \in \mathbb{R}^4$。
- **从几千步到几百步：** 在学到的动力学模型 $\hat{f}_\phi$ 里规划，只用 **1 到 3 个回合（$200$–$600$ 个真实步）** 就把摆荡起来。
:::

::: {.col .fig .big}
@fig:ch15-drl-scalar-vs-physics
:::
:::
:::

::: {.slide title="用最小二乘拟合一个神经动力学模型（Fitting a Neural Dynamics Model by Least Squares）"}
[世界模型回归]{.kicker}

::: {.cols .vc}
::: {.col}
$$\min_{\phi} \sum_{i=1}^{N} \big\|\hat{f}_\phi(s_i, a_i) - (s'_i, r_i)\big\|^2$$

- **1. 预测状态增量（$s' - s$）：** 在 $\Delta t = 0.05\text{ s}$ 上，$s' \approx s$；用跳跃连接（skip connection） $\hat{s}' = s + \Delta\hat{s}$ 预测残差（residual） $\Delta s = s' - s$，把容量集中在改变上。
- **2. 坐标标准化：** 对每一个输入和目标维度做 Z 评分（Z-scoring），防止高方差的奖励 $r \in [-16.2, 0]$ 主导 $L_2$ 损失。
:::

::: {.col .fig}
@fig:ch15-drl-delta-residual-net
:::
:::
:::

::: {.slide title="DynamicsModel 的架构与标准化（DynamicsModel Architecture and Standardization）" only="pytorch"}
[模型实现]{.kicker}

`DynamicsModel` 用一个两层 MLP，$64$ 个光滑的 `SiLU` 单元，并把数据集的标准化统计量 $(\mu_x, \sigma_x, \mu_y, \sigma_y)$ 直接存在模块里：

@-model-based-regression-in-place-of-counting-3[1-13]
:::

::: {.slide title="DynamicsModel 的架构与标准化（续）（DynamicsModel Architecture and Standardization (cont.)）" only="pytorch"}
[模型实现]{.kicker}

`forward` 把网络输出映射回数据单位，`make_model` 把模型与它的 Adam 优化器配在一起：

@-model-based-regression-in-place-of-counting-3[14-23]
:::

::: {.slide title="DynamicsModel 的架构与标准化（拟合）（DynamicsModel Architecture and Standardization (fitting)）" only="pytorch"}
[模型实现]{.kicker}

`fit_model` 把数据统计量抄进模块，然后在标准化的输入和目标上回归网络：

@model-based-regression-in-place-of-counting-3[24-]
:::

::: {.slide title="DynamicsModel 的架构与标准化（DynamicsModel Architecture and Standardization）" only="jax"}
[模型实现]{.kicker}

`DynamicsModel` 用一个两层 MLP，$64$ 个光滑的 `SiLU` 单元，并把数据集的标准化统计量 $(\mu_x, \sigma_x, \mu_y, \sigma_y)$ 直接存在模块里：

@-model-based-regression-in-place-of-counting-3[1-12]
:::

::: {.slide title="DynamicsModel 的架构与标准化（续）（DynamicsModel Architecture and Standardization (cont.)）" only="jax"}
[模型实现]{.kicker}

`__call__` 把网络输出映射回数据单位；`make_model` 和编译好的 `model_step` 搭起训练：

@-model-based-regression-in-place-of-counting-3[13-28]
:::

::: {.slide title="DynamicsModel 的架构与标准化（拟合）（DynamicsModel Architecture and Standardization (fitting)）" only="jax"}
[模型实现]{.kicker}

`fit_model` 把数据统计量抄进模块，然后在标准化的输入和目标上回归网络：

@model-based-regression-in-place-of-counting-3[29-]
:::

::: {.slide title="单个随机回合上的一步精度（One-Step Accuracy on a Single Random Episode）"}
[单步核验]{.kicker}

在仅仅 **一个随机回合（$200$ 次转移）** 上把 `DynamicsModel` 拟合 $1{,}000$ 步 Adam，并在物理单位里检查转移 $i = 100$：

@!model-based-regression-in-place-of-counting-4

@!model-based-one-step-by-hand-2

::: {.d2l-note}
在第 100 步（$\vartheta = -160.2^\circ$，$\dot\vartheta = 5.69\text{ rad/s}$），摆在 $0.05\text{ s}$ 里转过 $15.6^\circ$；学到的模型把下一角度预测到 **$0.4^\circ$** 以内（$0.30^\circ$–$0.39^\circ$），并把奖励（$-11.05$）预测到 $0.25$ 以内。
:::
:::

::: {.slide title="自回归展开与复合的模型误差（Autoregressive Rollouts and Compounding Model Error）" layout="tight"}
[视界瓶颈]{.kicker}

要评估一串 $n = 25$ 个力矩的候选序列，模型必须**自回归地**展开（开环），把每一个预测状态 $\hat{s}_{t+1}$ 送回去作为第 $t+1$ 步的输入：

@model-based-one-step-by-hand-1

:::

::: {.slide title="自回归展开与复合的模型误差（续）（Autoregressive Rollouts and Compounding Model Error (cont.)）" layout="tight"}
[视界瓶颈]{.kicker}

@!model-based-compounding-error-2

- **误差为什么复合：** 模型只在真实状态上训练，从未在它自己略受扰动的预测上训练；一个小的角度误差改变预测的重力力矩，这扰动速度，并在 $k = 10 \to 25$ 步上滚雪球。

:::

::: {.slide title="随机打靶：在想象中给候选排序（Random Shooting: Ranking Candidates in Imagination）"}
[用搜索规划]{.kicker}

在状态 $s$，**随机打靶**抽取 $J$ 条候选动作序列 $A^{(j)} = (a_0^{(j)}, \dots, a_{n-1}^{(j)})$，把全部 $J$ 条序列经 $\hat{f}_\phi$ 并行展开，并用预测的 $n$ 步回报 $\hat{G}^{(j)} = \sum_{t=0}^{n-1} \hat{r}_t^{(j)}$ 给每一条打分：

@!model-based-random-shooting-1

::: {.d2l-note}
**排序与校准：** 从静止的底部状态出发（$\vartheta = \pi$，静止悬挂 25 步损失 $-247$），模型把每一条序列高估 $40$–$70$ 点，因为随机训练回合快速扫过底部——然而模型仍然**把真实最好的序列排在第一**。
:::
:::

::: {.slide title="带移位热启动的滚动时域 MPC（Receding-Horizon MPC with Shifted Warm Starts）"}
[模型预测控制]{.kicker}

::: {.cols .vc}
::: {.col}
- **滚动时域执行（MPC，§{sec_optimal_control}）：** 正如 §{sec_optimal_control} 的解析 MPC，只执行获胜的 25 步计划的*第一个力矩* $a_0^\star$，观测真实的下一状态 $s_{t+1}$，并从头重新规划——防止开环模型误差沿真实轨迹累积。
- **热启动的搜索：** 不在第 $t+1$ 步抽取 500 条全新的随机序列，而是把第 $t$ 步的获胜计划向前移 1 步，补上 $0$，并用高斯噪声扰动它（$\sigma = c = 2$，把未扰动的移位计划留作候选 $0$）。
:::

::: {.col .fig}
![](../img/mdl-rl-model-planning.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="实现向量化的随机打靶搜索（Implementing Vectorized Random-Shooting Search）"}
[搜索实现]{.kicker}

对一批 $B$ 个状态，`plan` 把一条初始的 $n$ 步动作序列扰动成 `num_cand = 500` 个候选（把未扰动的序列留在下标 $0$），把力矩裁剪到 $[-c, c]$，并在一次成批的 `rollout_model` 调用里评估全部 $B \times 500 \times 25$ 步：

@model-based-random-shooting-2
:::

::: {.slide title="实现热启动的滚动时域 MPC（Implementing Warm-Started Receding-Horizon MPC）"}
[MPC 控制器]{.kicker}

`mpc` 在闭包里保持上一步的获胜计划，把它向前移一步（`plans[:, 1:]` 后面跟一个零力矩），并只执行新细化的计划的第一个力矩 `plans[:, 0]`：

@model-based-warm-starts

::: {.d2l-note}
在 600 个真实步的 5 个种子上，热启动把 10 个起点的测试回报从 $[-555, -165]$（每一步全新的随机打靶）改进到 **$[-155, -115]$**。
:::
:::

::: {.slide title="在 200 到 600 个环境步里把摆荡起来（Swinging Up Pendulum in 200 to 600 Environment Steps）"}
[少回合摆起]{.kicker}

从 1 个随机回合（200 步）出发，`mpc_run` 交替地在全部收集到的转移上重新拟合模型，在 10 个固定测试起点上给 MPC 规划器打分，并用 MPC 收集 1 个新回合：

@!model-based-swing-up-from-a-few-episodes-2

- **10 个起点的基准（上限 $\approx -170$）：** 到 **600 个真实步（3 个回合）** 时，每一个种子的得分都在 $-165$ 到 $-215$ 之间——而且 5 个种子中的 3 个在**单独一个随机回合（200 步）**之后就已经摆起。
:::

::: {.slide title="支持之外的外推与自我纠正（Out-of-Support Extrapolation and Self-Correction）"}
[覆盖分析]{.kicker}

为什么种子 3 和 4 在第一个随机回合（200 步）之后得分 $\sim -1{,}500$，到 600 步却成功？沿规划器*后来*的摆起轨迹评估这个 200 步的模型，原因就露出来：

@!model-based-coverage

::: {.d2l-note}
**经由模型乐观的隐式探索：** 在种子 3 和 4 上，最初的随机回合从未把摆抬过水平线，因此 200 步的模型在上半平面 **5 步之内就有 $40^\circ$–$72^\circ$ 的误差**。然而即便一次失败的 MPC 摆起，也把摆推进那些未访问的上方角度，把那里的真实物理记录下来，于是下一次重新拟合成功。
:::
:::

::: {.slide title="经验与计算：MPC 规划器与 SAC（Experience vs. Computation: MPC Planner vs. SAC）"}
[系统上的权衡]{.kicker}

::: {.cols .vc}
::: {.col}
- **热启动的 MPC 规划器：** 用 **$200$–$800$ 个真实步**解决摆，但在每一个测试时的控制步上评估 $500 \times 25 = 12{,}500$ 次模型调用（$\sim\text{ms}$）。
- **无模型 SAC（更新数据比（update-to-data, UTD）从 `1` 到 `10`）：** 需要 **$1{,}600$–$7{,}500$ 个真实步**，但在测试时只执行演员的一次前向传播（$\sim\mu\text{s}$），办法是把规划摊进策略权重 $\theta$。
:::

::: {.col .fig .big}
@fig:ch15-drl-experience-vs-compute
:::
:::
:::

::: {.slide title="作为策略改进算子的搜索（Search as a Policy Improvement Operator）"}
[由演员播种的搜索]{.kicker}

::: {.cols .vc}
::: {.col}
- **在 $\hat{f}_\phi$ 内部的单调改进：** 用演员自己未扰动的展开给 `plan` 的候选 $0$ 播种，保证获胜候选的预测回报至少和演员的计划一样高。

@model-based-search-seeded-by-the-actor
:::

::: {.col .fig}
@fig:ch15-drl-actor-seeded-search
:::
:::
:::

::: {.slide title="把搜索标签蒸馏进一个演员网络（Distilling Search Labels into an Actor Network）" layout="tight"}
[策略蒸馏]{.kicker}

::: {.cols .vc}
::: {.col}
- **把搜索摊进 $\pi_\theta$：** 用 $L_2$ 损失（`distill`）把演员的确定性均值 $c\tanh\mu_\theta(s)$ 回归到 500 个候选的搜索动作 `improve(model, actor, obs)` 上。

:::

::: {.col .fig}
@fig:ch15-drl-search-distillation
:::
:::
:::

::: {.slide title="把搜索标签蒸馏进一个演员网络（代码）（Distilling Search Labels into an Actor Network (Code)）" layout="tight"}
[策略蒸馏]{.kicker}

@model-based-distillation-into-the-actor-1

:::

::: {.slide title="迭代的搜索与蒸馏（AlphaZero 循环）（Iterated Search and Distillation (AlphaZero Loop)）"}
[搜索与蒸馏]{.kicker}

::: {.cols .vc}
::: {.col}
- `search_and_distill` 的每一轮重新拟合 $\hat{f}_\phi$，用由演员播种的搜索 `improve` 给 200 个缓冲区状态打标签，把 $\bar{a}_\theta(s)$ 回归到那些标签上（`distill`），并用搜索行动收集 1 个回合。
- **用搜索行动（蓝色）：** 在 $2$–$3$ 轮（$400$–$600$ 步）之内可靠地摆起。
- **演员单独（橙色）：** 从 $-1{,}400$ 改进到 $-200$ 附近，但因协变量偏移（covariate shift）（没有 DAgger 聚合的模仿）和有噪声的 500 样本射击标签，落在现场搜索后面。
:::

::: {.col .fig}
@!model-based-distillation-into-the-actor-3
:::
:::
:::

::: {.slide title="Dyna 与 MBPO：想象的转移与高 UTD（Dyna and MBPO: Imagined Transitions vs. High UTD）"}
[模型生成的数据]{.kicker}

::: {.cols .vc}
::: {.col}
- **短的分支展开（Janner 等，2019）：** 从 $\hat{f}_\phi$ 内部的真实缓冲区状态分支出 $k = 3$ 步的展开，使合成数据锚定在真实状态分布附近，而没有长视界的漂移。
- **匹配 UTD 的消融（ablation；我们的运行）：** 在匹配的 `UTD = 10` 下，$95\%$ 的想象批量用 $1{,}500$–$3{,}000$ 个真实步到达 $-200$，仅真实回放用 $1{,}500$–$2{,}500$：模型并没有减少真实步。一个无模型的高 UTD 评论家集成（REDQ，Chen 等，2021）同样达到了与 MBPO 相当的结果。
:::

::: {.col .fig .big}
@fig:ch15-drl-mbpo-branched-rollout
:::
:::
:::

::: {.slide title="概念检查：视界、增量与集成（Concept Check: Horizons, Deltas, and Ensembles）"}
[检查你的理解]{.kicker}

把这三个基于模型的设计问题想清楚：

1. **规划视界的权衡：** 在摆上（$\Delta t = 0.05\text{ s}$），若把随机打靶的视界从 $n = 25$ 缩短到 $n = 5$，会出什么问题，若把它加长到 $n = 100$，又会出什么问题？
2. **为什么预测状态增量？** 为什么我们训练 MLP 去预测标准化残差 $(s' - s)/\sigma_{\Delta s}$，而不是在原始坐标里直接预测 $s'$？
3. **模型集成：** 若你在种子 4 的单独一个随机回合上，从不同的随机初始化训练 $M = 5$ 个动力学网络 $\hat{f}_{\phi_1}, \dots, \hat{f}_{\phi_5}$ 的集成，它们的预测在哪里分歧最大？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 在 **$n = 5$（$0.25\text{ s}$）** 时，规划器太短视，看不见在底部泵入能量要到 $20$ 步之后、靠近竖直向上时才有回报；在 **$n = 100$（$5.0\text{ s}$）** 时，复合的开环误差使后期预测的奖励变成纯噪声。
2. 当 $\Delta t = 0.05\text{ s}$ 时，$s' \approx s$，因此直接预测把大部分容量花在学习恒等映射 $s' = s$ 上，而未标准化的均方误差被奖励 $r \in [-16, 0]$（$\text{var} \sim 20$）压过 $\Delta\cos\vartheta$（$\text{var} \sim 0.01$）。
3. 这 5 个网络在下半圆（训练数据所在之处）密切一致，并在**未访问的上半圆强烈分歧**——使集成的方差成为一个有效的认知不确定性（epistemic uncertainty）信号（PETS；Chua 等，2018）。
:::
:::

::: {.slide title="小结：基于模型的深度强化学习（Summary: Model-Based Deep Reinforcement Learning）"}
[要点]{.kicker}

| 方法 / 组件 | 数学机制 | 主要优点 | 主要局限 |
| :--- | :--- | :--- | :--- |
| **状态增量 MLP（$\hat{f}_\phi$）** | $\hat{s}' = s + \sigma_{\Delta s} f_\phi((s,a-\mu_x)/\sigma_x) + \mu_{\Delta s}$ | 从 $200$ 步学到全局物理 | $k$ 步展开上的复合误差 |
| **随机打靶 MPC** | $\operatorname{argmax}_{A^{(j)}} \sum_{t=0}^{n-1} \hat{r}_t^{(j)}$，只执行 $a_0^\star$ | 重新规划防止误差累积 | 测试时计算高（$J \times n$ 次模型调用） |
| **移位热启动** | 把候选集中在第 $t-1$ 步的 $A^\star_{1:n}$ 上 | 把好的多步计划带过时间 | 可能卡在局部的轨迹模式里 |
| **搜索蒸馏** | 把演员 $\bar{a}_\theta(s)$ 回归到由演员播种的 `improve(s)` 上 | 测试时 $O(1)$ 的策略推理 | 除非标签被聚合（DAgger），否则有协变量偏移 |
| **Dyna / MBPO 展开** | 在短的 $k$ 步模型展开上训练评论家 | 为评论家更新成倍增加数据 | 真实回放上匹配的 `UTD` 往往表现同样好 |
:::