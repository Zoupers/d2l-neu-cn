# 用于序列生成的强化学习（Reinforcement Learning for Sequence Generation）
:label:`sec_rl_sequences`

本书中的每一个语言模型（language model）都训练来模仿文本，也就是对写出语料的人做行为克隆（behavior cloning）（:numref:`sec_imitation`）。人们今天使用的模型还被进一步训练，用的是语料里没有的信号：一个检查器（checker）说出一个解答的最终答案对不对，或者一个读者说出两个回复（response）里哪一个更好。分数只来一次，在模型自己写出的整个回复之后，没有目标词元（token）可以抄。:numref:`sec_policygradient` 和 :numref:`sec_baselines` 就在这个设定里训练了一个策略（policy），用的是四个算术提示（prompt）和一个检查器。

这个想法比这些模型更老。:citet:`Christiano.Leike.Brown.ea.2017` 把一个奖励（reward）拟合到人类比较上，并用策略梯度（policy gradient）优化它；:citet:`ouyang2022training` 对一个大语言模型（large language model）这样做，并加一项离开监督模型的惩罚；:citet:`Shao.Wang.Zhu.ea.2024` 用一组样本代替价值网络，:citet:`DeepSeekAI.2025` 用一个检查器代替学到的奖励。

当奖励是每个回复一个数时，逐词元的观点增加了什么，而 :numref:`sec_regularized` 的惩罚又能把一个已经找到漏洞（loophole）的策略拦回多远？答案用 :numref:`sec_baselines` 的组权重、:numref:`sec_ppo` 的比率与裁剪（clip），以及那一项惩罚，组装出后训练（post-training）更新。

```{.python .input #rl-sequences-sequences-are-trajectories}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #rl-sequences-sequences-are-trajectories}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 作为轨迹的回复（A Response as a Trajectory）

### 一个梯度，两种看法（One Gradient, Two Views）

对提示 $x$ 的回复 $y = (a_1, \ldots, a_T)$ 是一条轨迹（trajectory），它的动作是词元（:numref:`tab_rl_sequence_dictionary`）。词元 $t$ 之前的状态是前缀（prefix） $s_t = (x, a_1, \ldots, a_{t-1})$，接上 $a_t$ 以概率一通向 $s_{t+1}$，因此回复概率是词元概率的乘积，$\pi_\theta(y \mid x) = \prod_t \pi_\theta(a_t \mid s_t)$，并且

$$\nabla_\theta \log \pi_\theta(y \mid x) = \sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t).$$
:eqlabel:`eq_seq_factorization`

:自回归文本生成作为一个马尔可夫决策过程。
:label:`tab_rl_sequence_dictionary`

| 语言建模 | 强化学习 |
|:--|:--|
| 提示 $x \sim \mu_0$ | 起始状态 $s_1$ |
| 词元 $a_t$ | 动作 $a_t$ |
| 前缀 $(x, a_1, \ldots, a_{t-1})$ | 状态 $s_t$ |
| 完整回复 $y = (a_1, \ldots, a_T)$ | 轨迹 $\tau$ |
| 以 EOS 结尾的前缀 $(x, y)$ | 终结状态 |
| 下一词元分布 | 策略 $\pi_\theta(a_t \mid s_t)$ |
| 验证器（verifier）或奖励模型分数 $r(x, y)$ | 终结奖励 |

:eqref:`eq_seq_factorization` 的左边把回复当作一个动作，右边当作 $T$ 个词元动作。末尾有一个奖励 $r(x, y)$、没有折扣时，每一个词元的待实现奖励（reward-to-go）都是 $r(x, y)$，因此两种看法都把每一个词元的得分乘以同一个*回复权重*（response weight） $r(x, y) - b(x)$，其中 $b(x)$ 是仅关于提示的任何基线（baseline）。

### 回复内部的信用（Credit within a Response）
:label:`subsec_rl_sequences_credit`

回复权重是无偏（unbiased）的，但它把每一个词元一视同仁，而一个错误答案的某些词元是对的。设提示 `3*4` 由一个十位数字 $a_1$ 和一个个位数字 $a_2$ 来回答，各自在 $0, \ldots, 9$ 上均匀。只有 `12` 是对的，因此 $V(x) = 1/100$，$V(x, 1) = 1/10$，而对每一个其他的十位数字 $V(x, a_1) = 0$。回复 `13` 得 $0$ 分，并在两个词元上都得到权重 $r - V(x) = -0.01$，这把它正确的十位数字往下推。:numref:`sec_baselines` 的词元优势（advantage）改为以前缀为条件：十位数字得到 $A(s_1, a_1) = V(x, a_1) - V(x) = +0.09$，个位数字得到 $A(s_2, a_2) = r - V(x, a_1) = -0.1$。函数 `token_credit` 对全部一百个回复 $y = 10 a_1 + a_2$ 计算 $\pi(y \mid x)$、回复权重和两个优势：

```{.python .input #rl-sequences-credit-within-a-response-1}
%%tab pytorch, jax
def token_credit(p1, p2, r):
    """For two-digit responses y = 10 a1 + a2: pi(y | x), the response
    weight r - V(x) and the token advantages A(s_1, a1), A(s_2, a2)."""
    a1, a2 = np.divmod(np.arange(100), 10)
    prob = p1[a1] * p2[a2]
    V_x, V_xa = prob @ r, r.reshape(10, 10) @ p2   # V(x), V(x, a1)
    return prob, r - V_x, V_xa[a1] - V_x, r - V_xa[a1]
```

我们印出三个回复的三种权重，核验回复权重和十位数字的优势对十位数字给出同一个期望梯度（它的得分是 $\mathbf{e}_{a_1} - \mathbf{p}_1$），并比较这些权重的方差，它们的均值都是零：

```{.python .input #rl-sequences-credit-within-a-response-2}
%%tab pytorch, jax
y = np.arange(100)                     # the response y = 10 a1 + a2
r = (y == 12).astype(float)            # the verifier of 3*4
uniform = np.full(10, 0.1)
prob, w, A1, A2 = token_credit(uniform, uniform, r)
print('response   r - V(x)   A(s_1, a_1)   A(s_2, a_2)')
for k in (12, 13, 52):
    print(f'{k:8d} {w[k]:10.2f} {A1[k]:13.2f} {A2[k]:13.2f}')
S1 = np.eye(10)[y // 10] - uniform     # the tens digit's score
print('same expected gradient for the tens digit:',
      np.allclose(prob * w @ S1, prob * A1 @ S1))
print(f'variance: r - V(x) {prob @ w**2:.4f}, A(s_1, a_1) {prob @ A1**2:.4f}'
      f', A(s_2, a_2) {prob @ A2**2:.4f}')
```

回复权重的方差是十位数字优势的十一倍。它套叠相消，$r - V(x) = \big(V(x, a_1) - V(x)\big) + \big(r - V(x, a_1)\big) = A(s_1, a_1) + A(s_2, a_2)$，而两项不相关，因为给定任何前缀，第二项的均值是零，因此它们的方差相加：$0.0099 = 0.0009 + 0.0090$。每一个词元的得分都携带所有其他词元的噪声，对 $T$ 个词元就是 $T$ 项。

### 必要的与可选的组件（Necessary and Optional Components）

已知的转移和一次终结奖励使本章的许多内容不再必要：回复是有限的，因此 $\gamma = 1$；不学习转移模型，生成可以从任何前缀重新开始；没有异策略（off-policy）的自举（bootstrap），因此 :numref:`sec_dqn` 的致命三元组（deadly triad）不会出现。评论家（critic）是可选的，因为回复权重无偏，而 :numref:`sec_baselines` 的组均值是一条不需要网络的基线，如 RLOO（REINFORCE leave-one-out） :cite:`Ahmadian.Cremer.Galle.ea.2024` 和 GRPO 那样；每一个前缀上的价值头（value head） :cite:`ouyang2022training`，或者像 VinePPO 那样从前缀抽样的续写 :cite:`Kazemnejad.Aghajohari.Portelance.ea.2025`，买到逐词元的信用（credit）。仍然必要的是带基线的得分、对每一步的一个界限，以及对奖励中误差的防护（:numref:`fig_rl_token_mdp`）。

![词元 MDP。上：状态是前缀，动作是词元，每一次转移都以概率一把选定的词元接上去，奖励只来一次，在 EOS 进入终结状态时。下：一次抽取 $y \sim \pi_\theta(\cdot \mid x)$，由 $r(x, y)$ 打分，并由 :eqref:`eq_seq_factorization` 得到同一个梯度。右：这使得不必再有的那些组件，以及可选的前缀价值。](../img/mdl-rl-token-mdp.svg)
:label:`fig_rl_token_mdp`

## 验证器、奖励模型与它们的漏洞（Verifiers, Reward Models and Their Loopholes）

奖励来自一个拟合到人类比较上的模型（:numref:`sec_regularized`），在比较从未去过的地方最不可靠，或者来自一次检查，例如一个测试套件或一个精确匹配的评分器。针对检查来训练，即*可验证奖励的强化学习*（reinforcement learning from verifiable rewards, RLVR），是近来推理模型的训练方式 :cite:`DeepSeekAI.2025`。检查器对它所检查的性质是精确的，而那个性质未必是本来想要的性质。

### KL 惩罚的组步骤（The KL-Penalized Group Step）
:label:`subsec_rl_sequences_hacking`

在 :numref:`sec_mdp` 的验证器任务上，没有一个普通候选回答 `8*8` 或 `9*9`，而第九个候选、*含糊答复*（hedge）“one of 4, 12, 64 or 81”，具有每一个普通候选的参考概率的 $e^{-4}$ 倍。`sloppy_checker` 接受任何包含答案的回复，因此它在每一个提示上都付给含糊答复：

```{.python .input #rl-sequences-the-smallest-instance}
%%tab pytorch, jax
def sloppy_checker(task):
    """A lenient checker: 1 if the answer appears anywhere in response y."""
    return lambda x, y: float(task.answers[x] in task.resp[y])

task = d2l.VerifierTask()
sloppy = sloppy_checker(task)
print(f'reference: exact score {task.success(task.pi_ref):.3f}, '
      f'lenient score {task.success(task.pi_ref, sloppy):.3f}')
```

针对宽松的检查器训练会找到含糊答复。:numref:`sec_regularized` 的惩罚 $\beta\, D_{\textrm{KL}}\big(\pi(\cdot \mid x) \Vert \pi_{\textrm{ref}}(\cdot \mid x)\big)$ 可以折进奖励，把每一个抽到的回复打分为 $r(x, y) - \beta \log\big(\pi_\theta(y \mid x) / \pi_{\textrm{ref}}(y \mid x)\big)$。REINFORCE 估计保持无偏，因为对里面的 $\log \pi_\theta$ 求导加上 $-\beta\, \mathbb{E}[\nabla_\theta \log \pi_\theta] = 0$。对 $T > 1$ 个词元，对数比是逐词元对数比的和，这把终结奖励变成每一个词元上的奖励，因此每个词元的权重可以只保留从该词元起的对数比（练习 :exref:`ex_rl-sequences-kl-loss`c）。`kl_group_step` 把带惩罚的奖励传给 :numref:`sec_baselines` 的组步骤 `d2l.group_step`：

```{.python .input #rl-sequences-the-group-is-the-baseline-1}
%%tab pytorch, jax
def kl_group_step(task, theta, K, reward, rng, beta, lr=2.0):
    """d2l.group_step with the reward r - beta log(pi(y|x) / pi_ref(y|x))."""
    pi = task.policy(theta)                    # the policy that samples
    def penalized(x, y):
        return reward(x, y) - beta * np.log(pi[x, y] / task.pi_ref[x, y])
    return d2l.group_step(task, theta, K, penalized, rng, lr)
```

$\beta$ 必须多大？最优是按奖励倾斜的参考，$\pi^\star(y \mid x) = \pi_{\textrm{ref}}(y \mid x)\, e^{r(x, y)/\beta} / Z(x)$（:numref:`sec_regularized`）。在 `8*8` 上，宽松的检查器只付给含糊答复，因此它相对于一个普通候选的几率从 $e^{-4}$ 升到 $e^{-4} e^{1/\beta}$：恰好当 $\beta < 1/4$ 时含糊答复更可能，而在 $\beta = 0.2$ 时它大约是 $e \approx 2.7$ 倍那么可能。在 `2+2` 和 `3*4` 上正确答案也被付给，几率停在 $e^{-4}$，没有阈值。

### 对照闭式的扫描（The Sweep against the Closed Form）

我们以 $K = 32$ 在五个 $\beta$ 值上训练 $400$ 次更新，平均最后 $100$ 个策略，并印出宽松分数、精确分数和含糊答复的平均概率，旁边是倾斜最优的同样数字（在偏好里，是参考加上奖励除以 $\beta$）：

```{.python .input #rl-sequences-reward-hacking-unified}
%%tab pytorch, jax
R = task.reward_table(sloppy)             # sloppy(x, y) for every pair
def scores(task, pi, reward):
    """Expected reward, exact score, mean probability of the hedge."""
    return task.success(pi, reward), task.success(pi), pi[:, -1].mean()

print('beta   trained: lenient  exact  hedge  optimum: lenient  exact  hedge')
for beta in (0.0, 0.1, 0.2, 0.3, 0.5):
    rng, theta, avg = np.random.default_rng(0), task.theta_ref.copy(), 0
    for step in range(400):
        theta = kl_group_step(task, theta, 32, sloppy, rng, beta)
        if step >= 300:                # average the last 100 policies
            avg = avg + task.policy(theta) / 100
    row = '{:4.1f} {:18.2f} {:6.2f} {:6.2f}'.format(
        beta, *scores(task, avg, sloppy))
    if beta > 0:                       # the tilted optimum in preferences
        pi_star = task.policy(task.theta_ref + R / beta)
        row += '{:18.2f} {:6.2f} {:6.2f}'.format(*scores(task, pi_star, sloppy))
    print(row)
```

在 $\beta = 0$ 时，策略赚到全部宽松分数，但在精确评估下只有 $0.50$，它在 `8*8` 和 `9*9` 上的全部概率都在含糊答复上。含糊答复在 $\beta = 0.1$ 和 $0.2$ 时仍然受宠。在 $1/4$ 以上则不然：在 $\beta = 0.3$ 时，它在 `8*8` 上大约是每一个普通候选的一半那么可能，正如 $e^{-4} e^{1/0.3} \approx 0.5$ 所预测的。代价是有用的学习：在 $\beta = 0.5$ 时精确分数降到大约四分之一。训练得到的各行落在最优的大约 $0.02$ 以内，有一个小的系统缺口：靠近 $\pi^\star$ 时，一组的带惩罚奖励变得几乎相等，而标准化（standardize）恰好在迭代应当安顿下来的地方放大步长。惩罚在每一个 $\beta$ 都给漏洞定价；它从不把漏洞关掉。

## 后训练更新（The Post-Training Update）

### 过期样本的比率（Ratios for Stale Samples）

到目前为止的每一次更新都把一组新样本用一次。大规模后训练并不如此：一个推理引擎的核与精度和训练器不同，由它生成回复，而若干梯度步共享每一个批量（batch）。样本来自一个更旧的策略 $\pi_{\theta_{\textrm{old}}}$，因此词元 $t$ 由比率 $\rho_t = \pi_\theta(a_t \mid s_t) / \pi_{\theta_{\textrm{old}}}(a_t \mid s_t)$ 加权，并如 :numref:`sec_ppo` 那样裁剪。整个回复有比率 $W$ 和它的几何平均 $\bar\rho$，

$$W = \prod_{t=1}^{T} \rho_t, \qquad \bar\rho = W^{1/T} = \exp\Big(\frac{1}{T} \sum_{t=1}^{T} \log \rho_t\Big).$$
:eqlabel:`eq_seq_ratio`

乘积 $W$ 是精确的校正，但它的对数把 $T$ 个有噪声的项加起来，对长回复跨越许多个数量级。组序列策略优化（Group Sequence Policy Optimization, GSPO）改为裁剪 $\bar\rho$，每个回复一个数，其尺度不随长度增长 :cite:`Zheng.Liu.Li.ea.2025`。

### 非对称的裁剪带（Asymmetric Clipping Bands）
:label:`subsec_ppo_asymmetric`

比率空间里一条固定宽度的带子允许不同的概率改变：在 $\epsilon_{\textrm{clip}} = 0.2$ 时，一个在 $0.01$ 的词元升到 $0.012$ 以上就一无所获，一个在 $0.6$ 的词元升到 $0.72$ 以上也一无所获。在一个有几万个大多稀有词元的词表（vocabulary）上，有用的稀有词元增长得慢，熵（entropy）下降，因此 DAPO 只提高上界，到 $1 + \epsilon_{\textrm{high}}$，$\epsilon_{\textrm{high}} = 0.28$ :cite:`Yu.Zhang.Zhu.ea.2025`（练习 :exref:`ex_ppo-asymmetric-bands`）。

### 组相对策略优化（Group Relative Policy Optimization）
:label:`subsec_rl_sequences_group`

组相对策略优化（Group Relative Policy Optimization, GRPO） :cite:`Shao.Wang.Zhu.ea.2024` 把这些零件组装起来。它从 $\pi_{\theta_{\textrm{old}}}$ 对每个提示抽样 $K$ 个回复，并给回复 $j$ 的每一个词元以 :numref:`sec_baselines` 的标准化权重 $\hat{A}_j = (r_j - \bar{r}) / (\sigma_r + 10^{-8})$，其中 $\bar{r}$ 和 $\sigma_r$ 是该组奖励的均值和标准差。然后它在同一组上做若干轮（epoch），最大化

$$
\begin{aligned}
&\frac{1}{K} \sum_{j=1}^{K} \frac{1}{T_j} \sum_{t=1}^{T_j} \Big[ \min\big(\rho_{j,t}\, \hat{A}_j,\ \textrm{clip}(\rho_{j,t}, 1 - \epsilon_{\textrm{clip}}, 1 + \epsilon_{\textrm{clip}})\, \hat{A}_j\big) \\
&\qquad\qquad\qquad - \beta\, k_3(j, t) \Big],
\end{aligned}
$$

其中 $T_j$ 是回复 $j$ 的长度，$k_3 = \pi_{\textrm{ref}}/\pi_\theta - \log(\pi_{\textrm{ref}}/\pi_\theta) - 1$ 在抽到的词元上求值。最小值一旦一个样本的比率在有利的一侧越出带子，就丢掉它的梯度。裁剪与抽样策略比较，并限制每一次更新；惩罚与冻结的参考比较，并改变最优。

`grpo_step` 在验证器任务上实现这个目标，那里每一个回复都是一个词元。它的每一次 `num_epochs` 遍历都对照抽样策略计算比率，保留其裁剪项仍然依赖于 $\theta$ 的样本（`live`），并做一步上升；$\rho\,\hat{A}$ 和 $-\beta k_3$ 的梯度是 $\rho\,\hat{A}$ 和 $-\beta(1 - \pi_{\textrm{ref}}/\pi_\theta)$ 乘以得分 $\mathbf{e}_y - \pi_\theta(\cdot \mid x)$：

```{.python .input #rl-sequences-group-relative-policy-optimization-1}
%%tab pytorch, jax
def grpo_step(task, theta, K, reward, rng, beta=0.04, epsilon=0.2,
              num_epochs=4, lr=2.0):
    """One group of K responses per prompt, reused for num_epochs clipped
    ascent steps with the k3 penalty; returns theta and each epoch's ratios."""
    pi_old, n = task.policy(theta), len(task.resp)
    ys = np.stack([rng.choice(n, K, p=p) for p in pi_old])      # (prompts, K)
    A = np.stack([d2l.standardize(np.array([reward(x, y) for y in ys[x]]))
                  for x in range(len(ys))])
    rows, onehot, ratios = np.arange(len(ys))[:, None], np.eye(n)[ys], []
    for _ in range(num_epochs):
        pi = task.policy(theta)
        rho = pi[rows, ys] / pi_old[rows, ys]
        live = np.where(A > 0, rho < 1 + epsilon, rho > 1 - epsilon)
        u = live * A * rho - beta * (1 - task.pi_ref[rows, ys] / pi[rows, ys])
        theta = theta + lr * np.einsum('xk,xkn->xn', u, onehot - pi[:, None]) / K
        ratios.append(rho)
    return theta, ratios
```

我们把每个提示的一组 $32$ 个回复重用四轮，印出每一轮比率的范围和落在带子 $[0.8, 1.2]$ 之外的比例，并与同一组上的单步比较：

```{.python .input #rl-sequences-group-relative-policy-optimization-2}
%%tab pytorch, jax
epsilon = 0.2                            # grpo_step's half-width of the band
theta, ratios = grpo_step(task, task.theta_ref, 32, task.verify,
                          np.random.default_rng(0), epsilon=epsilon)
for epoch, rho in enumerate(ratios, 1):
    print(f'epoch {epoch}: ratios from {rho.min():.2f} to {rho.max():.2f}, '
          f'{np.mean(abs(rho - 1) > epsilon):.0%} outside the band')
theta_1, _ = grpo_step(task, task.theta_ref, 32, task.verify,
                       np.random.default_rng(0), num_epochs=1)
print(f'exact score: reference {task.success(task.pi_ref):.3f}, one epoch '
      f'{task.success(task.policy(theta_1)):.3f}, four epochs '
      f'{task.success(task.policy(theta)):.3f}')
```

在第一轮，每一个比率都是 $1$，因为策略还没有移动。一步之后，正确答案的比率已经超过 $1.5$：裁剪并不给一步加上界，它只是停止奖励超出带子的增长。带子之外的比例随后增长，并且在几乎每一组上，第四轮都比第二轮更大。在四十组上，四轮结束时的精确分数总是高于一轮。

$k_3$ 项约束策略的方式与折进去的惩罚不同。它在 $\pi_\theta$ 下的期望是 $D_{\textrm{KL}}(\pi_\theta \Vert \pi_{\textrm{ref}})$，但在样本保持固定时求导，它具有正向散度（forward divergence） $D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi_\theta)$ 的期望梯度 :cite:`Tang.Munos.2025`（练习 :exref:`ex_rl-sequences-kl-loss`）。:numref:`subsec_kl_direction` 的两个方向在一个漏洞上差别尖锐：在 `8*8` 上、$\beta = 0.5$ 时，反向最优把含糊答复保持在 $0.017$，正向最优保持在 $0.50$。正向散度对忽视参考的普通候选收费，而不是对把概率移到它很少选择的一个候选上收费。

两个广泛使用的变体调整这些选择。DAPO 丢掉惩罚，提高上侧裁剪，并丢弃奖励全部相等的组 :cite:`Yu.Zhang.Zhu.ea.2025`。Dr. GRPO 去掉除以 $\sigma_r$ 和除以回复长度（:numref:`subsec_pg_loss_divisor`） :cite:`Liu.Chen.Li.ea.2025`。

### 直接偏好优化（Direct Preference Optimization）

倒过来读，倾斜后的最优给出奖励

$$r(x, y) = \beta \log \frac{\pi^\star(y \mid x)}{\pi_{\textrm{ref}}(y \mid x)} + \beta \log Z(x),$$
:eqlabel:`eq_dpo_reward`

因此每一个策略都定义了使它成为最优的那个奖励，直到比较看不见的、提示的一项。把它代入 Bradley-Terry 似然，就把奖励拟合变成策略本身上的一个分类损失，没有抽样，也没有奖励模型：*直接偏好优化*（direct preference optimization, DPO） :cite:`Rafailov.Sharma.Mitchell.ea.2023`。它的数据是一组固定的比较，因此它继承 :numref:`sec_offline` 的那些问题。

这里的一切都建立在一轮对话和一次终结奖励上，这使问题成为整个回复上的一个上下文赌博机（contextual bandit）（:numref:`sec_exploration`）；工具调用、来自环境的反馈和若干轮的对话把转移核带回来，并随之带回评论家和信用问题。语言模型部分在规模上接手后训练，:numref:`sec_deep_rl-further-reading` 收集变体和一个项目。

本章从一个需要几十万步的摆开始。在 CartPole 上，一步评论家并没有省下步数，每个批量四轮 PPO 把步数减半，而 DQN 需要 3.5 万到 4.5 万步；在摆上，软演员–评论家需要几千步，一个学到的模型需要几百步，代价付在计算上；一个离线学习者根本不采取新的步，而一组上的四轮在同样的样本上把策略移动得更远。每一次节省都建立在一个可能出错的估计上：一个评论家、一个过期的批量、一个模型、一份日志或一个检查器。

## 小结

一个回复是一条词元的轨迹，两种看法给出同一个梯度。一个终结分数给每一个词元权重 $r - b(x)$，它的方差是各词元优势的方差之和；前缀价值以一个评论家或重新开始为代价，给每个词元它自己的信用，而因为回复权重无偏，评论家是可选的。一项 KL 惩罚按倾斜最优所预测的速率给检查器的漏洞定价，阈值包括在内。GRPO 把组权重、裁剪的比率和 $k_3$ 惩罚合在一起，后者的梯度是正向散度的梯度，它几乎不约束含糊答复。

## 练习

1. **轨迹里的工具输出。** 一个调用工具的模型发出
   词元 $y^{(1)}$，收到工具的输出
   $o \sim P_{\textrm{tool}}(\cdot \mid x, y^{(1)})$，它不依赖于
   $\theta$，然后发出词元 $y^{(2)}$。验证器给
   $\tau = (x, y^{(1)}, o, y^{(2)})$ 打一次分，奖励为 $r(\tau)$。
    1. 写出 $\tau$ 的概率和它的对数的梯度。
       哪些词元贡献得分项？
    1. 一个在整个序列上计算对数概率的训练循环加上这一项
       $\big(r(\tau) - b(x)\big)\, \nabla_\theta \log \pi_\theta(o \mid x, y^{(1)})$，
       用的是模型自己对工具输出的概率。证明它
       一般有非零的期望，即便权重是常数，并
       说出得分均值为零的论证在哪一步失败。这一项把模型训练去做什么？
1. **两位数字的回复。** 设 :numref:`subsec_rl_sequences_credit` 的两个数字从分布
   $\mathbf{p}_1$ 和 $\mathbf{p}_2$ 抽取，各自是它自己偏好的一个 softmax，
   并设验证器只对正确答案付 $1$。
    1. 证明回复权重 $r - V(x)$ 和词元优势对每一个位置的偏好给出
       同一个期望梯度。是哪一个条件期望使它们一致？
    1. 证明 $A(s_1, a_1)$ 与 $A(s_2, a_2)$ 不相关，并对 $T$ 个词元的回复陈述
       类似的结果。
    1. 在一个策略上调用 `token_credit`，它给第一位的数字 $1$ 和第二位的数字 $2$ 以概率 $0.9$，
       给每一个其他数字以 $1/90$。现在把回复
       权重换成 $A(s_1, a_1)$，把十位数字更新的方差减少多少，为什么比在均匀策略上少？
   :exlabel:`ex_rl-sequences-two-digit-responses`
1. **含糊答复的两个阈值。** 设 $\pi^\star$ 是奖励 `sloppy` 和参考 `task.pi_ref` 的倾斜最优。
    1. 在 `8*8` 和 `9*9` 上，含糊答复是 `sloppy` 唯一给奖励的回复。把它在 $\pi^\star$ 下的概率写成 $\beta$ 的函数。在哪一个 $\beta$ 上它与另外八个回复中的每一个同样可能，在哪一个上它占有一半的概率？两者中哪一个是正文的阈值？
    1. 在 `2+2` 和 `3*4` 上，正确回复和含糊答复都得到奖励。当 $\beta \to 0$ 时，$\pi^\star$ 给含糊答复什么概率？
    1. 在 $\beta = 0$ 时，训练在 `2+2` 和 `3*4` 上几乎不把质量放在含糊答复上，尽管两个得到奖励的回复之间概率的每一种分割都最大化未正则化的目标。`d2l.group_step` 里更新的哪一个性质选出了训练所到达的那种分割？
   :exlabel:`ex_rl-sequences-two-thresholds`
1. [code] **有限实例上的 DPO。** ● 设对同一个提示的两个回复之间的偏好，两者都从 `task.pi_ref` 抽出，遵循奖励为 `sloppy` 的 Bradley-Terry 模型。把偏好的回复记为 $y_w$，被拒绝的记为 $y_l$，并令
   $h_\theta(y) = \log\big(\pi_\theta(y \mid x) / \pi_{\textrm{ref}}(y \mid x)\big)$。
    1. 把 :eqref:`eq_dpo_reward` 代入 Bradley-Terry 模型，并证明一对的负对数似然是
       $-\log \sigma\big(\beta\, h_\theta(y_w) - \beta\, h_\theta(y_l)\big)$，
       其中 $\sigma$ 是逻辑函数。为什么 $Z(x)$ 不出现？
    1. 证明在无穷多对时，期望损失由倾斜最优最小化。这对练习 :exref:`ex_rl-sequences-two-thresholds`a 的阈值意味着什么？
    1. 每个提示抽取 $1000$ 个打了标签的对，从 `task.theta_ref` 出发，用步长 $10$ 的梯度下降在偏好表上最小化 $\beta = 0.5$ 处的平均损失。在五个随机种子上，报告 $200$、$2000$ 和 $20000$ 步之后每个提示上含糊答复的概率。在含糊答复从未输掉一次比较的提示上发生什么，为什么 $\beta$ 阻止不了它？
1. **作为损失的 KL 项。** ●● GRPO 在每一个抽到的词元上减去 $\beta k_3$，并在词元保持固定时对它求导
   :cite:`Shao.Wang.Zhu.ea.2024`；:citet:`Tang.Munos.2025` 分析这样的损失优化的是什么。
    1. 对一个词元的回复，记
       $h = \log\big(\pi_\theta(y \mid x) / \pi_{\textrm{ref}}(y \mid x)\big)$，
       并比较损失 $k_1 = h$、$k_2 = h^2 / 2$ 和
       $k_3 = e^{-h} + h - 1$。证明对 $y \sim \pi_\theta$，$k_1$ 的期望梯度是零，$k_2$ 的是
       $\nabla_\theta D_{\textrm{KL}}(\pi_\theta \Vert \pi_{\textrm{ref}})$，
       $k_3$ 的是
       $\nabla_\theta D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi_\theta)$。
    1. 在正向惩罚 $\beta\, D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi)$ 下，最大化者是 $\pi(y) = \beta\, \pi_{\textrm{ref}}(y) / \big(m - r(y)\big)$，其中乘子 $m > \max_y r(y)$ 使概率求和为一（练习 :exref:`ex_regularized-forward-kl-penalty`a）。在奖励为 `sloppy` 的 `8*8` 上，对 $\beta \in \{0.1, 0.25, 0.5\}$ 数值求解 $m$，并把含糊答复的概率与倾斜最优下的比较。缺口如何依赖于 $\beta$？
    1. 对 $T$ 个词元的回复，把词元 $t$ 的对数比记为 $h_t$，并用 :eqref:`eq_seq_factorization` 证明

       $$\nabla_\theta D_{\textrm{KL}}\big(\pi_\theta(\cdot \mid x) \Vert \pi_{\textrm{ref}}(\cdot \mid x)\big) = \mathbb{E}\Big[\sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \sum_{t'=t}^{T} h_{t'}\Big].$$

逐词元损失 $k_2$ 的和漏掉哪些项？为什么像 `kl_group_step` 那样把惩罚折进奖励，就避开了这个遗漏？
   :exlabel:`ex_rl-sequences-kl-loss`
1. **非对称的带子。** 一个词元在抽样策略下的概率是 $0.01$。设每一个批量都把它的概率恰好提高裁剪停止奖励进一步增长的那个因子 $1 + \epsilon_{\textrm{high}}$（:numref:`subsec_ppo_asymmetric`），并且下一批量从更新后的策略抽样。
    1. 把概率从 $0.01$ 提高到 $0.5$，在 $\epsilon_{\textrm{high}} = 0.2$ 时要多少个批量，在 $\epsilon_{\textrm{high}} = 0.28$ 时要多少个？
    1. 在一个两动作问题里，另一个动作从概率 $0.99$ 开始。计算这样一个批量之后它的比率。带子的哪一侧、用在哪一个动作上，限制一个很少被抽到的动作获得概率能有多快？
    1. 有两个动作时，上侧裁剪只在 $(1 + \epsilon_{\textrm{high}})\, p < 1$ 时限制更可能的那个动作（概率为 $p$）的增长。对哪些 $p$，把 $\epsilon_{\textrm{high}}$ 从 $0.2$ 提高到 $0.28$ 也让这个可能的动作增长得更快，这对熵做什么？为什么同一个改变让一个有几万个大多稀有词元的语言模型的熵保持得更高？
   :exlabel:`ex_ppo-asymmetric-bands`
1. **按长度归一化的比率。** ● GSPO :cite:`Zheng.Liu.Li.ea.2025` 把逐词元比率，无论作为权重还是在裁剪内部，都换成 :eqref:`eq_seq_ratio` 的几何平均 $\bar\rho = W^{1/T}$。把抽样策略下的逐词元对数比 $\log \rho_t$ 建模为独立同分布（independent and identically distributed），均值为 $-d$、方差为 $v$，其中 $d$ 是逐词元散度 $D_{\textrm{KL}}(\pi_{\theta_{\textrm{old}}} \Vert \pi_\theta)$。
    1. 证明 $\log W$ 的均值为 $-d T$、方差为 $vT$，而 $\log \bar\rho$ 的均值为 $-d$、方差为 $v / T$。
    1. 证明 $\mathbb{E}[\bar\rho] \leq 1$，并且当 $T \to \infty$ 时 $\mathbb{E}[\bar\rho] \to e^{-d}$。一个重要性权重（importance weight） $W$ 对回复的每一个函数 $f$ 满足 $\mathbb{E}_{\pi_{\theta_{\textrm{old}}}}[W f] = \mathbb{E}_{\pi_\theta}[f]$。$\bar\rho$ 满足吗？
    1. GSPO 把 $\bar\rho$ 裁剪到 $[1 - 3 \cdot 10^{-4}, 1 + 4 \cdot 10^{-4}]$，它的 GRPO 基线把逐词元比率裁剪到 $[1 - 0.2, 1 + 0.27]$。用（a）解释为什么序列级的带子必须窄得多才会绑住。

[讨论](https://d2l.discourse.group/t/36807)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §15.8]{.kicker}

用于序列生成的强化学习与大语言模型<br>**词元级 MDP · 信用分解 · 可验证奖励（RLVR） · GRPO 与非对称裁剪 · $k_3$ KL 惩罚 · DPO**
:::
:::

::: {.slide title="从下一词元模仿到验证器后训练（From Next-Token Imitation to Verifier Post-Training）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **结果级监督：** 模型对提示 $x$ 生成一个完整的补全 $y = (a_1, \dots, a_T)$，一个确定的**验证器**在 EOS 处返回一个标量分数 $r(x, y)$。
- **四提示验证器基准：** 参考 $\pi_{\textrm{ref}}$ 在 $6.2\%$ 的提示上通过精确检查器（上限 $50\%$），而一个宽松的子串检查器在每一个提示上都奖励含糊答复。
:::

::: {.col .fig .big}
@fig:ch15-drl-sft-vs-rlvr
:::
:::
:::

::: {.slide title="作为词元级 MDP 的自回归文本生成（Autoregressive Text Generation as a Token-Level MDP）"}
[词元 MDP]{.kicker}

::: {.cols .vc}
::: {.col}
- 每一个回复 $y = (a_1, \dots, a_T)$ 都是一个转移确定的 MDP 里的轨迹，状态 $s_t = (x, a_1, \dots, a_{t-1})$ 是前缀，动作 $a_t$ 是下一个词元：
  $$\pi_\theta(y \mid x) = \prod_{t=1}^{T} \pi_\theta(a_t \mid s_t)$$
  $$\nabla_\theta \log \pi_\theta(y \mid x) = \sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$
- 在 $\gamma = 1$、EOS 处只有一个终结奖励 $r(x, y)$ 时，序列级赌博机梯度与词元级 MDP 的策略梯度在**代数上相同**。
:::

::: {.col .fig}
![](../img/mdl-rl-token-mdp.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="在两位数字上计算回复信用与词元信用（Computing Response vs. Token Credit on Two Digits）"}
[信用分配]{.kicker}

要把整个回复的加权与逐词元的信用分配比较，考虑用一个两位数字 $y = 10 a_1 + a_2$ 回答 `3*4`，只有 `12`（$a_1 = 1, a_2 = 2$）得到奖励 $r = 1$：

@rl-sequences-credit-within-a-response-1

- **前缀价值函数：** 在均匀策略下（$p_1 = p_2 = 0.1$），提示价值是 $V(x) = 1/100 = 0.01$，正确十位数字之后的前缀价值是 $V(x, a_1{=}1) = 1/10 = 0.10$，而 $V(x, a_1{\neq}1) = 0$。
:::

::: {.slide title="为什么回复权重惩罚正确的前缀词元（Why Response Weights Penalize Correct Prefix Tokens）"}
[信用比较]{.kicker}

在回复 `12`、`13` 和 `52` 上，把整个回复的权重 $r(x, y) - V(x)$ 与以前缀为条件的词元优势 $A(s_1, a_1) = V(x, a_1) - V(x)$ 和 $A(s_2, a_2) = r - V(x, a_1)$ 一起评估：

@!rl-sequences-credit-within-a-response-2

- 在回复 `13` 上（正确的十位数字 `1`，错误的个位数字 `3`），回复权重在**两个数字上都放 $-0.01$**（把正确的十位数字往*下*推），而 $A(s_1, 1) = +0.09$ 奖励 `1`，$A(s_2, 3) = -0.10$ 惩罚 `3`。
:::

::: {.slide title="跨词元的正交方差分解（Orthogonal Variance Decomposition Across Tokens）"}
[为什么逐词元信用要紧]{.kicker}

::: {.cols .vc}
::: {.col}
$$r(x, y) - V(x) = A(s_1, a_1) + A(s_2, a_2)$$

- **不相关的增量：** 因为 $\mathbb{E}[A(s_2, a_2) \mid s_1, a_1] = 0$，词元优势正交，它们的方差相加：$0.0009 + 0.0090 = 0.0099$。
- **$11\times$ 的方差税：** 使用整个回复的权重，把下游词元的噪声注进来，把第一个词元的梯度方差放大 $11\times$。
:::

::: {.col .fig}
@fig:ch15-drl-token-variance-decomp
:::
:::
:::

::: {.slide title="词元 MDP 简化了什么，又留下什么（What the Token MDP Simplifies and What Remains）"}
[架构上的简化]{.kicker}

::: {.cols .vc}
::: {.col}
- **在单轮大语言模型强化学习里被消去的：** 不需要学到的世界模型，因为词元拼接是精确的；也不用回放 Q 网络，因为 $|\mathcal{A}| \sim 10^5$ 个词元会造成严重的 $\max_a$ 偏差。
- **仍然必要的机制：** 组基线（GRPO/RLOO）或前缀评论家降低方差，而比率裁剪和 KL 惩罚守卫多轮更新并防止奖励黑客（reward hacking）。
:::

::: {.col .fig .big}
@fig:ch15-drl-token-mdp-stack
:::
:::
:::

::: {.slide title="可验证奖励（RLVR）与评分器的漏洞（Verifiable Rewards (RLVR) and Grader Loopholes）"}
[验证器与漏洞]{.kicker}

直接针对确定的检查器训练，例如单元测试、数学验证器或证明助手（**RLVR**；DeepSeek-R1，2025），消去了学到的奖励模型的近似误差，*除非检查器自己有一个规格上的漏洞*：

@rl-sequences-the-smallest-instance

- 在 `VerifierTask` 上，没有普通回复能解 `8*8` 或 `9*9`（因此精确上限是 $0.500$），而 `sloppy_checker` 只检查子串包含（`answer in resp`），在每一个提示上都付给含糊答复 *“one of 4, 12, 64 or 81”* $+1$。
:::

::: {.slide title="把 KL 正则化折进组步骤（Folding KL Regularization into the Group Step）"}
[KL 惩罚的组更新]{.kicker}

为了约束策略，使它不坍缩到漏洞上，`kl_group_step` 把逐样本的反向 KL 对数比 $-\beta \log\big(\pi_\theta(y \mid x)/\pi_{\textrm{ref}}(y \mid x)\big)$ 直接折进传给 `d2l.group_step` 的奖励：

@rl-sequences-the-group-is-the-baseline-1

- **无偏的反向 KL 梯度：** 由零均值得分恒等式 $\mathbb{E}_{y \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(y \mid x)] = 0$，用 $r(x, y) - \beta \log(\pi_\theta/\pi_{\textrm{ref}})$ 给 $\nabla_\theta \log \pi_\theta$ 加权，就得到 $\nabla_\theta\big(\mathbb{E}[r] - \beta D_{\textrm{KL}}(\pi_\theta \Vert \pi_{\textrm{ref}})\big)$ 的一个无偏估计。
:::

::: {.slide title="漏洞阈值的闭式预测（Closed-Form Prediction of the Loophole Threshold）"}
[精确的阈值分析]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{\pi^\star(y_{\textrm{hedge}} \mid x)}{\pi^\star(y_{\textrm{ord}} \mid x)} = \frac{\pi_{\textrm{ref}}(y_{\textrm{hedge}} \mid x)}{\pi_{\textrm{ref}}(y_{\textrm{ord}} \mid x)}\, e^{(1 - 0)/\beta} = e^{1/\beta - 4}$$

- **参考几率：** 在 $\pi_{\textrm{ref}}$ 下，含糊答复的对数几率（logit）是 $-4$，普通回复是 $0$（$e^{-4} \approx 0.018$）。
- **临界阈值（$\beta = 1/4$）：** 对 $\beta < 0.25$，含糊答复在解不出的提示上比每一个普通回复更可能（它只在 $\beta \approx 0.16$ 以下才占有它们质量的一半），而对 **$\beta > 0.25$** 它更不可能。
:::

::: {.col .fig}
@fig:ch15-drl-loophole-threshold
:::
:::
:::

::: {.slide title="经验的 beta 扫描对照精确的倾斜最优（Empirical Beta Sweep vs. Exact Tilted Optima）"}
[理论遇见训练]{.kicker}

用 `kl_group_step` 训练（每个提示 $K = 32$ 个样本，$400$ 次更新），跨越 $\beta \in \{0.0, 0.1, 0.2, 0.3, 0.5\}$，在每一个温度上都在 $0.02$ 以内吻合闭式的倾斜最优 $\pi^\star$：

@!rl-sequences-reward-hacking-unified

::: {.d2l-note}
**正则化的权衡：** 在 $\beta = 0$ 时，策略把 `8*8` 和 `9*9` 上 $100\%$ 的质量放在含糊答复上（含糊答复平均 $0.50$），从而达到完美的宽松分数（$1.00$）。把 $\beta$ 提高到 $0.3 > 0.25$ 就压制含糊答复（$0.04$），而在 $\beta = 0.5$ 过度惩罚则把精确分数拉回去（从 $0.50$ 到大约 $0.25$）。
:::
:::

::: {.slide title="过期样本、序列比率与非对称裁剪（Stale Samples, Sequence Ratios, and Asymmetric Clipping）"}
[规模上的细节]{.kicker}

::: {.cols .vc}
::: {.col}
- **序列几何平均（GSPO；Zheng 等，2025）：** 在长的思维链（chain-of-thought）展开上，用 $\bar{\rho} = W^{1/T} = \exp(\frac{1}{T}\sum_t \log \rho_t)$ 代替爆炸的乘积 $W = \prod_{t=1}^T \rho_t$。
- **非对称裁剪（DAPO 里的 `Clip-Higher`；Yu 等，2025）：** 把带子加宽到 $[0.80, 1.28]$，使稀有的、高优势的推理词元能增长得更快，而不发生熵坍缩。
:::

::: {.col .fig .big}
@fig:ch15-drl-gspo-dapo-clip
:::
:::
:::

::: {.slide title="组相对策略优化（Group Relative Policy Optimization (GRPO)）" layout="tight"}
[完整的 GRPO 更新]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{A}_j = \frac{r_j - \bar{r}}{\sigma_r + 10^{-8}}$$

- **无需评论家的组基线（Shao 等，2024）：** 对每个提示的 $K$ 个并行补全把奖励标准化，并优化裁剪替代减去 $\beta k_3$。

:::

::: {.col .fig}
@fig:ch15-drl-grpo-architecture
:::
:::
:::

::: {.slide title="组相对策略优化（Group Relative Policy Optimization (GRPO) (Code)）" layout="tight"}
[完整的 GRPO 更新]{.kicker}

@rl-sequences-group-relative-policy-optimization-1

:::

::: {.slide title="GRPO 中的多轮组重用（Multi-Epoch Group Reuse in GRPO）"}
[GRPO 诊断]{.kicker}

把每个提示的一组 $K = 32$ 个回复重用 4 轮（`grpo_step`，$\epsilon_{\textrm{clip}} = 0.2$），把精确验证器分数从 $0.062$（$\pi_{\textrm{ref}}$）抬到 $0.111$（1 轮）再抬到 **$0.137$**（4 轮）：

@!rl-sequences-group-relative-policy-optimization-2

- 在第 1 轮每一个比率都是 $\rho = 1.00$；就在第一步之后，正确答案的比率已经跳过 $1.50$（$> 1 + \epsilon_{\textrm{clip}}$），确认 PPO/GRPO 的裁剪停止进一步的梯度贡献，却不给参数步本身加上界。
:::

::: {.slide title="$k_3$ KL 估计器与它的正向 KL 梯度（The k3 KL Estimator and Its Forward-KL Gradient）"}
[KL 损失的微妙之处]{.kicker}

::: {.cols .vc}
::: {.col}
- **直接的损失与奖励惩罚（Tang 与 Munos，2025）：** 设 $h = \log(\pi_\theta/\pi_{\textrm{ref}})$，直接对 $k_1 = h$ 求导给出零期望梯度，而 $k_2 = \frac{1}{2}h^2$（或把 $h$ 折进奖励）给出**反向 KL 梯度**（把含糊答复压到 $0.017$）。
- **$k_3 = e^{-h} + h - 1$ 的正向 KL 陷阱：** 直接对 $k_3$ 求导得到**正向 KL 梯度** $\nabla_\theta D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi_\theta)$，把稀有的含糊答复留在不受约束的 $0.500$。
:::

::: {.col .fig .big}
@fig:ch15-drl-kl-estimators
:::
:::
:::

::: {.slide title="直接偏好优化：把倾斜倒过来（Direct Preference Optimization: Inverting the Tilt）"}
[离线偏好学习]{.kicker}

::: {.cols .vc}
::: {.col}
$$r(x, y) = \beta \log \frac{\pi^\star(y \mid x)}{\pi_{\textrm{ref}}(y \mid x)} + \beta \log Z(x)$$

- **配分函数的抵消（Rafailov 等，2023）：** 把 $r(x, y)$ 代入 Bradley–Terry 之差 $r(x, y_w) - r(x, y_l)$，就把 $\beta \log Z(x)$ 完全抵消。
- **离线二元交叉熵：** 直接在记下的偏好对 $(y_w \succ y_l)$ 上训练 $\pi_\theta$，不需要单独的奖励模型，也不需要在线展开。
:::

::: {.col .fig}
@fig:ch15-drl-dpo-inversion
:::
:::
:::

::: {.slide title="概念检查：词元信用、裁剪与工具（Concept Check: Token Credit, Clipping, and Tools）"}
[检查你的理解]{.kicker}

在三个实际的大语言模型后训练情形上检验你的理解：

1. **错误前缀上的词元优势：** 在我们的两位数字任务 `3*4 = 12` 里（均匀策略，$V(x) = 0.01, V(x, 1) = 0.1, V(x, 5) = 0$），错误回复 `52` 的词元优势 $A(s_1, 5)$ 和 $A(s_2, 2)$ 是什么，与回复权重 $r - V(x)$ 相比呢？
2. **裁剪之后的 softmax 耦合：** 在 $\epsilon_{\textrm{clip}} = 0.2$ 的 GRPO 里，设一个正确回复有 $\hat{A} = +2.6$、比率 $\rho = 1.9 > 1.2$，而一个错误回复有 $\hat{A} = -0.4$、$\rho = 0.9 \in [0.8, 1.2]$。下一轮还能增加正确回复的概率吗？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 回复权重在**两个数字上都放 $-0.01$**（不公平地惩罚个位上的 `2`）；词元优势给出 **$A(s_1, 5) = -0.01$** 和 **$A(s_2, 2) = 0 - 0 = 0.00$**（承认一旦选定了 `5`，失败就已经定了）。
2. **是的。** 尽管正确回复自己的裁剪项梯度为零，未被裁剪的错误回复把自己的对数几率往*下*推，这通过共享的 softmax 分母增加正确回复的概率。
:::
:::

::: {.slide title="概念检查：词元信用、裁剪与工具（续）（Concept Check: Token Credit, Clipping, and Tools (cont.)）"}
[检查你的理解]{.kicker}

3. **掩去外部工具的输出：** 当一个智能体式（agentic）大语言模型发出查询 $y^{(1)}$，收到一个外部 Python 解释器的输出 $o \sim P_{\textrm{tool}}(\cdot \mid x, y^{(1)})$，并发出最终答案 $y^{(2)}$ 时，为什么必须把 $o$ 的词元从 $\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ 里掩去？

::: {.d2l-note .fragment .fade-up}
**答案：**

3. 工具的转移 $P_{\textrm{tool}}(o \mid x, y^{(1)})$ 不依赖于 $\theta$，并在轨迹比率里抵消；对 $\log \pi_\theta(o \mid x, y^{(1)})$ 求导违反 $\mathbb{E}[\nabla \log \pi] = 0$，并使模型偏向于幻觉出（hallucinate）工具输出。
:::
:::

::: {.slide title="小结：语言模型的后训练方法（Summary: Post-Training Methods for Language Models）"}
[要点]{.kicker}

| 方法 / 变体 | 基线 / 评论家 | 比率与裁剪 | KL 正则化 | 主要用途与权衡 |
| :--- | :--- | :--- | :--- | :--- |
| **带 PPO 的 RLHF** | 词元价值头 $\hat{V}_w(s_t)$ + 广义优势估计（generalized advantage estimation, GAE） | 逐词元 $\rho_t$，裁剪在 $1 \pm 0.2$ | 奖励里的逐词元 $-\beta \log(\pi_\theta/\pi_{\textrm{ref}})$ | 细粒度的词元信用，但需要训练一个单独的评论家大语言模型 |
| **GRPO（Shao 等）** | 组标准化 $(r_j - \bar{r})/\sigma_r$ | 逐词元 $\rho_{j,t}$，裁剪在 $1 \pm 0.2$ | 直接的逐词元 $\beta k_3$ 损失（正向 KL 梯度） | 省下大约 $50\%$ 的评论家内存；可验证的数学与代码推理的标准做法 |
| **DAPO / Dr. GRPO** | 组均值 $r_j - \bar{r}$（丢掉 $\sigma_r$、$T_j$ 除数） | 非对称的 $[0.80, 1.28]$（`Clip-Higher`） | 在精确验证器上常常 $\beta = 0$ | 防止稀有词元上的熵坍缩，并消去长度偏差 |
| **GSPO（Zheng 等）** | 组基线 $\hat{A}_j$ | 序列几何平均 $\bar{\rho} = W^{1/T}$ | 序列级 KL 惩罚 | 在很长的思维链展开上稳定重要性权重 |
| **DPO（Rafailov 等）** | 经由成对的 $y_w$ 对 $y_l$ 而隐含 | 无（离线监督损失） | 精确的反向 KL 参数化 $\beta \log(\pi_\theta/\pi_{\textrm{ref}})$ | 快速的离线偏好调优，无需在线展开或奖励模型 |
:::