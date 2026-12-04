# 随机梯度下降与小批量梯度下降（Stochastic and Minibatch Gradient Descent）
:label:`sec_sgd`

在 :numref:`sec_gd` 中，每一次参数（parameter）更新（update）用的都是目标函数（objective）的精确梯度（gradient），因此每一步都要在整个训练集（training set）上计算损失（loss）。到了深度学习（deep learning），全批量梯度下降（full-batch gradient descent）在计算上就贵得无法承受：在 ImageNet 的 $1.28$ 百万张图像上，用大小为 $256$ 张图像的小批量（minibatch）把 ResNet-50 训练 $90$ 轮（epoch），需要 $450{,}000$ 次更新 :cite:`Goyal.Dollar.Girshick.ea.2017`；若这 $450{,}000$ 步都改成全批量，就要把数据集（dataset）完整地过 $450{,}000$ 遍——计算量是前者的 $5{,}000$ 倍。

取而代之，**随机梯度下降**（stochastic gradient descent, SGD）用一个随机抽取的样例（example），或由 $b$ 个样例组成的一个**小批量**，来估计梯度（:numref:`subsec_linear-regression-minibatch-sgd`）。这个估计是无偏（unbiased）的，方差（variance）按 $1/b$ 下降，但抽样噪声（sampling noise）从根本上改变了优化（optimization）的后期行为：学习率（learning rate）$\eta$ 一旦取成常数，迭代点（iterate）就不会收敛（convergence）到单独一个极小值（minimum），而是在一个平稳的**噪声球**（noise ball）里波动。

本节把梯度噪声（gradient noise）和不均匀的曲率（curvature）放在一起。利用 :numref:`sec_optimization-intro` 的二维山谷（valley），我们推导常数步长（step size）随机梯度下降沿每个曲率方向的平稳方差（stationary variance），在一个真实的回归（regression）数据集上检验由此得到的超额损失（excess loss）预测，考察无放回抽样（sampling without replacement）与硬件并行（hardware parallelism）如何影响小批量的选取，并由此引出学习率衰减（learning-rate decay）（:numref:`sec_scheduler`）和动量（momentum）（:numref:`sec_momentum`）。

```{.python .input #sgd-stochastic-gradient-descent}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #sgd-stochastic-gradient-descent}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 随机梯度下降（Stochastic Gradient Descent）

### 抽样梯度与山谷（Sampled Gradients and the Valley）

对 $n$ 个训练样例上的经验风险（empirical risk）$f(\mathbf{x}) = \frac{1}{n} \sum_{i=1}^n f_i(\mathbf{x})$，精确梯度是逐样例梯度的平均：

$$\nabla f(\mathbf{x}) = \frac{1}{n} \sum_{i = 1}^n \nabla f_i(\mathbf{x}).$$

单样例随机梯度下降在每一步均匀随机抽取下标 $i \in \{1, \ldots, n\}$，并更新

$$\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f_i(\mathbf{x}).$$

由于 $\mathbb{E}_i[\nabla f_i(\mathbf{x})] = \nabla f(\mathbf{x})$，随机梯度可以分解为 $\nabla f_i(\mathbf{x}) = \nabla f(\mathbf{x}) + \boldsymbol{\xi}$，其中梯度噪声 $\boldsymbol{\xi}$ 的均值为零。

要看清 $\boldsymbol{\xi}$ 如何与曲率相互作用，我们先定义 `sgd_2d`，给两个梯度坐标都加上相互独立、均值为零、单位方差（unit-variance）的高斯噪声（Gaussian noise）：

```{.python .input #sgd-stochastic-gradient-updates-2}
%%tab pytorch, jax
def sgd_2d(x1, x2, s1, s2, f_grad, eta, rng):
    g1, g2 = f_grad(x1, x2)
    n1, n2 = rng.normal(size=2)  # Unit-variance gradient noise
    return x1 - eta * (g1 + n1), x2 - eta * (g2 + n2), 0, 0
```

然后在山谷 $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$（:numref:`sec_optimization-intro`）上，从 $(-5, -2)$ 出发，以 $\eta = 0.1$ 把 `sgd_2d` 跑 $300$ 步：

```{.python .input #sgd-stochastic-gradient-updates-3}
%%tab pytorch, jax
rng = np.random.default_rng()
trace = d2l.train_2d(sgd_2d, d2l.valley_grad, steps=300, eta=0.1, rng=rng)
d2l.show_trace_2d(d2l.f_valley, trace)
```

前 $\sim 100$ 步里，确定性梯度占主导，迭代点向原点靠近。一旦靠近原点，$\|\nabla f(\mathbf{x})\|$ 变小，而噪声幅度保持不变，迭代点就被困在沿平坦轴 $x_1$ 拉长的一团云里。

### 噪声球（The Noise Ball）

这团云的尺寸可以解析地算出来。沿一条曲率为 $\lambda > 0$ 的特征向量（eigenvector），梯度噪声 $\xi_t$ 相互独立、均值为零、方差为 $\sigma^2$，一步随机梯度下降按

$$x_{t+1} = x_t - \eta\, (\lambda x_t + \xi_t) = (1 - \eta\lambda)\, x_t - \eta\, \xi_t.$$

演化。两边平方并取期望（expectation）（用到 $\mathbb{E}[x_t \xi_t] = 0$），得到二阶矩（second moment）递推

$$\mathbb{E}\big[x_{t+1}^2\big] = (1 - \eta\lambda)^2\, \mathbb{E}\big[x_t^2\big] + \eta^2 \sigma^2.$$

对任意稳定步长 $0 < \eta < 2/\lambda$，均值 $\mathbb{E}[x_t]$ 衰减到零，二阶矩收敛到平稳方差：确定性收缩（contraction）与噪声注入（noise injection）在那里相互平衡，$\mathbb{E}[x_\infty^2] = (1 - \eta\lambda)^2 \mathbb{E}[x_\infty^2] + \eta^2 \sigma^2$：

$$\mathbb{E}\big[x_\infty^2\big] = \frac{\eta\, \sigma^2}{\lambda\, (2 - \eta\lambda)} \approx \frac{\eta\, \sigma^2}{2\lambda} \quad \textrm{for } \eta\lambda \ll 1.$$
:eqlabel:`eq_sgd-noise-ball`

式 :eqref:`eq_sgd-noise-ball` 刻画了这个**噪声球**（:numref:`subsec_mdl-stochastic-gradients` 推导了完整的有限时间轨迹）：

1. **稳定性上限（stability ceiling）仍然成立：** 当 $\eta \to 2/\lambda$ 时，分母 $(2 - \eta\lambda) \to 0$，方差发散（diverge）。
2. **与曲率成反比：** 平稳方差与曲率 $\lambda$ 成反比。在 $\eta = 0.1$、$\sigma^2 = 1$ 的山谷上，平坦坐标 $x_1$ 的平稳方差为 $0.1 / (0.2 \times 1.98) \approx 0.2525$（$\text{std} \approx 0.50$），陡峭坐标 $x_2$ 的为 $0.1 / (4 \times 1.6) \approx 0.0156$（$\text{std} \approx 0.125$）。平坦方向吃亏两次：暂态（transient）阶段收敛得慢，稳态（steady state）时又波动得很宽。
3. **与步长成正比：** 当 $\eta\lambda \ll 1$ 时，把学习率 $\eta$ 减半，每个方向上的平稳方差都减半。模拟 $10{,}000$ 条独立轨迹可以证实这一点：

```{.python .input #sgd-the-noise-ball}
%%tab pytorch, jax
def noise_ball(eta, lam, num_runs=10000, num_steps=2000):
    """Variance of SGD iterates on sum(lam * x**2 / 2) with unit noise."""
    rng = np.random.default_rng()
    x = np.zeros((num_runs, len(lam)))
    for _ in range(num_steps):
        x = x - eta * (lam * x + rng.normal(size=x.shape))
    return x.var(axis=0)

lam = np.array(d2l.VALLEY_CURVATURES)  # Curvatures of the valley
for eta in (0.1, 0.05):
    print(f'eta={eta}: measured {noise_ball(eta, lam).round(4)}, '
          f'predicted {(eta / (lam * (2 - eta * lam))).round(4)}')
```

### 递减的学习率（Decreasing Learning Rates）

常数步长的随机梯度下降面对一个根本的权衡（trade-off）：较小的学习率 $\eta$ 把噪声球按 $\propto \eta$ 缩小，却因降低每一步的收缩率 $\eta\lambda$ 而拖慢初始收敛。要去掉这块噪声下限（noise floor），必须让学习率 $\eta_t$ 随时间衰减。:citet:`Robbins.Monro.1951` 证明，对于光滑（smooth）、强凸（strongly convex）、梯度方差（gradient variance）有界的目标，只要步长满足下面的条件，随机梯度下降就收敛到精确的极小值：

$$\sum_{t=1}^{\infty} \eta_t = \infty \qquad \textrm{and} \qquad \sum_{t=1}^{\infty} \eta_t^2 < \infty.$$
:eqlabel:`eq_sgd-robbins-monro`

第一个条件保证累积的步长预算为无穷，因此迭代点能从任意初始化（initialization）到达最优点；第二个条件保证累积注入的噪声方差 $\propto \sum_t \eta_t^2$ 保持有限。多项式调度（polynomial schedule），例如 $\eta_t = c / (t + t_0)$ 且 $c > 1/(2\lambda_{\min})$，同时满足两个条件，并把期望平方误差按 $\mathbb{E}[\|\mathbf{x}_t - \mathbf{x}^\star\|^2] = O(1/t)$ 的速率降下来（:numref:`subsec_mdl-step-size-decay`；习题 :exref:`ex_sgd-one-over-t`）。在固定为 $T$ 步的训练预算上，实际的深度学习用余弦（cosine）、线性（linear）或预热–平稳–衰减（warmup–stable–decay）调度（:numref:`sec_scheduler`），取代渐近的 $1/t$ 调度。

## 小批量（Minibatches）
:label:`sec_minibatch_sgd`

### 梯度方差与批量大小（Gradient Variance and Batch Size）
:label:`subsec_sgd-variance`

小批量随机梯度下降不再只用一个样例，而是在 $b$ 个样例的随机子集 $\mathcal{B}_t$ 上对梯度取平均：

$$\mathbf{g}_t = \frac{1}{b} \sum_{i \in \mathcal{B}_t} \nabla f_i(\mathbf{x}_t).$$

记 $\boldsymbol{\Sigma}(\mathbf{x}) = \mathbb{E}_i\big[(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))^\top\big]$ 为逐样例梯度的协方差（covariance）矩阵，它的迹（trace）$\operatorname{tr}\boldsymbol{\Sigma} = \mathbb{E}_i\|\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2$ 是逐样例梯度方差的总和。若 $b$ 个样例是独立地按有放回抽样（sampling with replacement）得到的，取平均就把协方差除以 $b$：

$$\mathbb{E} \big\|\mathbf{g}_t - \nabla f(\mathbf{x}_t)\big\|^2 = \frac{\operatorname{tr} \boldsymbol{\Sigma}}{b}.$$
:eqlabel:`eq_sgd-variance`

把 $\sigma^2 \leftarrow \sigma^2 / b$ 代入 :eqref:`eq_sgd-noise-ball`，得到沿曲率 $\lambda$ 的小批量平稳方差：

$$\mathbb{E}\big[x_\infty^2\big] = \frac{\eta\, \sigma^2}{b\,\lambda\, (2 - \eta\lambda)} \approx \frac{\eta}{b} \cdot \frac{\sigma^2}{2\lambda} \quad \textrm{for } \eta\lambda \ll 1.$$

在小步长区间（small-step regime）$\eta\lambda \ll 1$ 内，学习率与批量大小（batch size）只通过比值 **$\eta / b$** 支配平稳噪声球：把批量大小 $b$ 加倍，对噪声下限的作用与把学习率 $\eta$ 减半相同。

### 数据上的超额损失（The Excess Loss on Data）
:label:`subsec_sgd-where-stops`

在噪声球里波动，会把训练损失抬到最小值 $f(\mathbf{x}^\star)$ 之上多少？沿海森矩阵（Hessian）$\mathbf{H}$ 的第 $k$ 个特征向量，特征值（eigenvalue）为 $\lambda_k$，逐样例梯度方差为 $\sigma_k^2$。方差为 $v_k \approx \frac{\eta \sigma_k^2}{2 \lambda_k b}$ 的平稳位移，对期望二次（quadratic）损失的贡献是 $\frac{1}{2}\lambda_k v_k$：

$$\frac{1}{2} \lambda_k \left(\frac{\eta\, \sigma_k^2}{2 \lambda_k b}\right) = \frac{\eta\, \sigma_k^2}{4b}.$$

注意曲率 $\lambda_k$ 正好抵消：平坦方向在更宽的半径上波动（$\propto 1/\lambda_k$），但沿平坦方向的单位位移把损失抬得更少（$\propto \lambda_k$）。把全部 $d$ 个正交（orthogonal）特征向量上的贡献加起来（$\sum_{k=1}^d \sigma_k^2 = \operatorname{tr}\boldsymbol{\Sigma}$），就得到平稳**超额损失**：

$$\mathbb{E}\big[f(\mathbf{x}_\infty)\big] - f(\mathbf{x}^\star) \approx \frac{\eta \operatorname{tr} \boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}.$$
:eqlabel:`eq_sgd-excess-loss`

我们在 NASA 机翼自噪声（airfoil self-noise）回归数据集上检验 :eqref:`eq_sgd-excess-loss`。该数据集有 $n = 1{,}500$ 次风洞（wind-tunnel）测量，$5$ 个标准化（standardized）特征（feature），以及 $1$ 个标准化的声压目标（target）：

```{.python .input #minibatch-sgd-reading-the-dataset}
%%tab pytorch
#@save
d2l.DATA_HUB['airfoil'] = (d2l.DATA_URL + 'airfoil_self_noise.dat',
                           '76e5be1548fd8222e5074cf0faae75edff8cf93f')

#@save
def get_airfoil(batch_size=10, n=1500):
    """Load the standardized airfoil self-noise data as minibatches."""
    data = np.genfromtxt(d2l.download('airfoil'),
                         dtype=np.float32, delimiter='\t')
    data = torch.from_numpy((data - data.mean(axis=0)) / data.std(axis=0))
    dataset = torch.utils.data.TensorDataset(
        *(t.to(d2l.try_gpu()) for t in (data[:n, :-1], data[:n, -1])))
    sampler = torch.utils.data.BatchSampler(  # Whole minibatches of indices
        torch.utils.data.RandomSampler(dataset), batch_size, drop_last=False)
    data_iter = torch.utils.data.DataLoader(dataset, sampler=sampler,
                                            batch_size=None)
    return data_iter, data.shape[1]-1
```

```{.python .input #minibatch-sgd-reading-the-dataset}
%%tab jax
#@save
d2l.DATA_HUB['airfoil'] = (d2l.DATA_URL + 'airfoil_self_noise.dat',
                           '76e5be1548fd8222e5074cf0faae75edff8cf93f')

#@save
def get_airfoil(batch_size=10, n=1500):
    """Load the standardized airfoil self-noise data as minibatches."""
    data = np.genfromtxt(d2l.download('airfoil'),
                         dtype=np.float32, delimiter='\t')
    data = (data - data.mean(axis=0)) / data.std(axis=0)
    data_iter = d2l.load_array(
        (jnp.array(data[:n, :-1]), jnp.array(data[:n, -1])),
        batch_size, is_train=True)
    return data_iter, data.shape[1]-1
```

对于平方损失（squared loss）下的线性回归（linear regression），把偏置（bias）表示成常数特征上的第 $6$ 个权重（weight）。我们计算精确的海森矩阵 $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$、闭式（closed-form）极小值 $\mathbf{w}^\star$、最大曲率 $L = \lambda_{\max}(\mathbf{H}) \approx 2.10$，以及逐样例梯度方差 $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) \approx 3.24$：

```{.python .input #sgd-where-the-model-stops-1}
%%tab pytorch, jax
data_iter, num_features = get_airfoil(batch_size=1500)
X, y = map(d2l.numpy, next(iter(data_iter)))  # All 1,500 examples
X = np.hstack([X, np.ones((len(X), 1), np.float32)])  # Bias as a 6th weight
H = X.T @ X / len(X)  # Hessian of the loss
w_star = np.linalg.lstsq(X, y)[0]  # The minimizer, in closed form
G = X * (X @ w_star - y)[:, None]  # Per-example gradients at w_star
tr_Sigma = (G ** 2).sum(axis=1).mean()
print(f'L = {np.linalg.eigvalsh(H).max():.2f}, tr Sigma = {tr_Sigma:.2f}')
```

为了拿经验超额损失对照这一预测，`sgd_runs` 模拟 `num_runs=400` 条向量化（vectorized）的、有放回抽样的小批量随机梯度下降轨迹，`excess_loss` 则计算 $\frac{1}{2}(\mathbf{w} - \mathbf{w}^\star)^\top \mathbf{H} (\mathbf{w} - \mathbf{w}^\star)$：

```{.python .input #sgd-where-the-model-stops-2}
%%tab pytorch, jax
def sgd_runs(X, y, w, eta, b, num_steps, rng, num_runs=400):
    """Run minibatch SGD on the squared loss num_runs times from w, drawing
    examples with replacement; return every iterate, (steps, runs, d)."""
    W, trace = np.tile(w, (num_runs, 1)), []
    for idx in rng.integers(0, len(X), (num_steps, num_runs, b)):
        r = np.einsum('rbd,rd->rb', X[idx], W) - y[idx]  # Residuals
        W = W - eta / b * np.einsum('rbd,rb->rd', X[idx], r)
        trace.append(W)
    return np.array(trace)

def excess_loss(W, w_star, H):
    """f(w) - f(w_star) of the quadratic loss, for every w in the last axis."""
    D = W - w_star
    return 0.5 * np.einsum('...d,de,...e->...', D, H, D)
```

从 $\mathbf{w}^\star$ 出发，批量大小 $b = 10$，在 $\eta \in \{0.05, 0.025\}$ 下对第三轮（$150$ 步）的 `excess_loss` 取平均，并与 $\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$ 比较：

```{.python .input #sgd-where-the-model-stops-3}
%%tab pytorch, jax
rng = np.random.default_rng()
for eta in (0.05, 0.025):  # b = 10, three epochs of 150 steps from w_star
    trace = sgd_runs(X, y, w_star, eta, 10, 450, rng)
    measured = excess_loss(trace[-150:], w_star, H).mean()  # The last epoch
    print(f'eta={eta}: excess loss {measured:.4f}, '
          f'predicted {eta * tr_Sigma / (4 * 10):.4f}')
```

在 $b = 10$ 时，测得的超额损失（$\eta = 0.05$ 时大约 $0.004$，$\eta = 0.025$ 时大约 $0.002$）与预测 $\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$ 吻合得很紧。再看**插值区间**（interpolating regime）：模型的容量（capacity）足够把每一个训练样例都精确拟合，从而对所有 $i$ 都有 $\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$。在这个极限下，$\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$，噪声球随着迭代点接近 $\mathbf{x}^\star$ 而消失，常数步长的随机梯度下降以几何速率收敛到精确的极小值。训练许多轮的过参数化（overparameterized）分类器（classifier）会接近这个插值区间，而在海量语料上只过一遍的大语言模型（large language model）则停留在 $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) > 0$ 的噪声受限区间（noise-limited regime）。

### 无放回抽样（Sampling without Replacement）

实践中，数据加载器（data loader）并不有放回地独立抽取小批量；它们在每一轮开始时随机置换（permutation）数据集，再把它划分成大小为 $b$、彼此不相交的小批量。从大小为 $n$ 的有限总体（finite population）中无放回地抽取 $b$ 个不同样例，会在逐样例梯度误差之间引入负相关（negative correlation），因为 $\sum_{i=1}^n (\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})) = \mathbf{0}$，从而把小批量梯度方差 :eqref:`eq_sgd-variance` 乘上有限总体校正（finite-population correction）因子（习题 :exref:`ex_sgd-finite-population`）：

$$\mathbb{E} \big\|\mathbf{g}_t - \nabla f(\mathbf{x}_t)\big\|^2 = \frac{\operatorname{tr} \boldsymbol{\Sigma}}{b} \cdot \frac{n - b}{n - 1}.$$
:eqlabel:`eq_sgd-finite-population`

当 $b \ll n$（$1{,}500$ 里的 $10$ 个）时，这个因子接近 1（$0.994$）；当 $b = n$ 时，方差变为零，这正是全批量梯度下降所要求的。在完整的一轮里，随机重排（reshuffling）还迫使这一轮 $n/b$ 步上的小批量梯度误差一阶相消，因此在小学习率下，得到的平稳误差小于有放回抽样 :cite:`Mishchenko.Khaled.Richtarik.2020`。

### 批量大小与硬件吞吐量（Batch Size and Hardware Throughput）

当 $\eta\lambda \ll 1$ 且 $\eta / b$ 保持不变时，学习率为 $\eta$、大小为 $b$ 的小批量上走一步，把期望误差收缩一个因子 $(1 - \eta\lambda)$，并落进与 $b$ 步、学习率为 $\eta / b$ 的单样例更新相同的噪声球，因为 $(1 - \eta\lambda / b)^b \approx 1 - \eta\lambda$。若只按逐样例梯度的求值次数来计，在这个线性区间里增大 $b$，既不会加快学习，也不会减慢学习。

使小批量不可缺少的，是**硬件摊销**（hardware amortization）。每一次参数更新都要付出与 $b$ 无关的固定开销，即 Python 派发（dispatch）和计算核（kernel）启动；向量处理器（vector processor）（CPU 与 GPU）并行计算 $b$ 个样例，模型权重从内存中只读取一次（:numref:`chap_performance`）。为了在机翼数据集上同时基准测试（benchmark）每轮的墙钟时间（wall-clock time），以及损失随已处理样例数的变化，`train_sgd` 从 $\mathbf{w} = \mathbf{0}$ 出发，对线性回归做小批量随机梯度下降，在每次更新之后返回全数据集上的损失，并一并给出每轮所用的秒数：

```{.python .input #sgd-the-training-function}
%%tab pytorch
def train_sgd(lr, batch_size, num_epochs=2):
    """Minibatch SGD on linear regression from w = 0; return the loss after
    every update and the seconds per epoch."""
    data_iter, num_features = get_airfoil(batch_size)
    X, y = (torch.cat(t) for t in zip(*data_iter))  # The whole dataset
    w = torch.zeros(num_features + 1, device=X.device, requires_grad=True)
    loss = lambda X, y: ((X @ w[:-1] + w[-1] - y) ** 2).mean() / 2
    loss(X, y).backward()  # Warm-up; the first update clears the gradient
    ws = []

    def epoch():
        for X_b, y_b in data_iter:
            w.grad = None
            loss(X_b, y_b).backward()
            with torch.no_grad():
                w.sub_(lr * w.grad)
            ws.append(w.detach().clone())

    seconds = d2l.Benchmark(epoch, warmup=0, repeats=num_epochs).time
    W = torch.stack(ws)  # The weights after every update, (updates, 6)
    losses = ((X @ W[:, :-1].T + W[:, -1] - y[:, None]) ** 2).mean(0) / 2
    return losses, seconds
```

```{.python .input #sgd-the-training-function}
%%tab jax
@jax.jit
def sgd_step(w, X, y, lr):
    """One minibatch SGD step on the squared loss of linear regression."""
    loss = lambda w: jnp.mean((X @ w[:-1] + w[-1] - y) ** 2) / 2
    return w - lr * jax.grad(loss)(w)

def train_sgd(lr, batch_size, num_epochs=2):
    """Minibatch SGD on linear regression from w = 0; return the loss after
    every update and the seconds per epoch."""
    data_iter, num_features = get_airfoil(batch_size)
    X, y = (jnp.concatenate(t) for t in zip(*data_iter))  # The whole dataset
    ws = [jnp.zeros(num_features + 1)]
    sgd_step(ws[0], X[:batch_size], y[:batch_size], lr)  # Compile first

    def epoch():
        for X_b, y_b in data_iter:
            ws.append(sgd_step(ws[-1], X_b, y_b, lr))
        return ws[-1]  # Benchmark waits for it

    seconds = d2l.Benchmark(epoch, warmup=0, repeats=num_epochs).time
    W = jnp.stack(ws[1:])  # The weights after every update, (updates, 6)
    losses = ((X @ W[:, :-1].T + W[:, -1] - y[:, None]) ** 2).mean(0) / 2
    return losses, seconds
```

现在以固定比值 $\eta / b = 0.005$，在 $b \in \{1, 10, 100\}$ 上运行 `train_sgd`，并加上全批量梯度下降（$b = 1{,}500$，$\eta = 0.9 < 2/L \approx 0.95$）：

```{.python .input #minibatch-sgd-implementation-from-scratch-3}
%%tab pytorch, jax
runs = {}
for b, lr, num_epochs in ((1500, 0.9, 10), (1, 0.005, 2), (10, 0.05, 2),
                          (100, 0.5, 2)):  # lr / b = 0.005 for SGD
    runs[b], seconds = train_sgd(lr, b, num_epochs)
    updates = 1500 // b
    print(f'b={b:4d}: {updates:4d} updates/epoch, {seconds:.3f} s/epoch '
          f'({1000 * seconds / updates:.1f} ms/update), '
          f'last-epoch loss {float(runs[b][-updates:].mean()):.3f}')
```

把训练损失对已处理的样例总数（$b \times \text{updates}$）作图，四种批量大小的样本效率（sample efficiency）就叠合在一起：

```{.python .input #minibatch-sgd-implementation-from-scratch-7}
%%tab pytorch, jax
d2l.plot([b * np.arange(1, len(losses) + 1) for b, losses in runs.items()],
         [d2l.numpy(losses) for losses in runs.values()],
         'examples processed', 'loss', legend=[f'b = {b}' for b in runs],
         xscale='log')
```

在 $b = 100$ 个样例上做一次更新，墙钟时间与 $b = 1$ 上的一次更新大致相同，因此 $b = 100$ 这一轮的吞吐量（throughput）将近高出 $50\text{--}100\times$；按已处理的样例来看，损失曲线则完全相同。还要注意线性缩放（linear scaling）$\eta \propto b$ 在何处失效：保持 $\eta / b = 0.005$，会把 $b = 100$ 处的学习率推到 $\eta = 0.5$，此时 $\eta L = 0.5 \times 2.10 = 1.05$，与 $2$ 相比已经不算小（:eqref:`eq_sgd-noise-ball` 中的 $(2 - \eta\lambda)^{-1}$ 被抬高），而任何超过 $b \approx 190$ 的批量大小都会违反稳定性上限 $\eta < 2/L \approx 0.95$。这一临界批量大小（critical batch size）的转折，我们在 :numref:`sec_batch_size` 中作系统分析。

## 小结

小批量随机梯度下降用 $b$ 个样例估计梯度，把抽样方差降到 $\operatorname{tr}(\boldsymbol{\Sigma})/b$（无放回抽样时再乘以 $(n-b)/(n-1)$），同时把每一步的派发开销和内存带宽（memory bandwidth）开销摊到整个小批量上。在常数学习率 $\eta$ 下，迭代点收敛到一个平稳的**噪声球**，沿曲率 $\lambda$ 的坐标方差为 $\frac{\eta\sigma^2}{b\lambda(2 - \eta\lambda)} \approx \frac{\eta\sigma^2}{2\lambda b}$，在最平坦的方向上最宽。把所有模态（mode）上的二次损失贡献加起来，$\lambda$ 被抵消，留下期望的平稳**超额损失** $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$，只有当模型在最优点把每一个训练样例都插值到时，它才会消失。只要 $\eta L \ll 1$，每个样例上的暂态进展和稳态噪声下限都只通过比值 $\eta/b$ 依赖于 $\eta$ 与 $b$，直到按 $\eta \propto b$ 增大 $b$、接近确定性的曲率上限 $\eta < 2/L$ 为止。

## 练习

1. **噪声作为一份随机数据集。** 证明：在 $f(\mathbf{x}) = 0.1 x_1^2 + 2x_2^2$ 上，`sgd_2d` 所加的单位方差高斯梯度噪声，等价于在 $f(\mathbf{x}, \mathbf{w}) = 0.1 (x_1 - w_1)^2 + 2 (x_2 - w_2)^2$ 上、$\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \mathbf{C})$ 的单样例随机梯度下降，并求出协方差 $\mathbf{C}$。
   :exlabel:`ex_sgd-noise-dataset`

1. [code] **$1/t$ 调度的常数。** ● 对于曲率为 $\lambda$、梯度噪声方差为 $\sigma^2$、学习率为 $\eta_t = c / (t + t_0)$ 的一维二次函数：
   :exlabel:`ex_sgd-one-over-t`
    1. 写出 $e_t = \mathbb{E}[x_t^2]$ 的精确递推，代入渐近拟设（ansatz）$e_t \approx A/t$，证明只要 $c > 1/(2\lambda)$，就有 $A = c^2 \sigma^2 / (2 c \lambda - 1)$。哪个 $c$ 使 $A$ 最小？
    1. 对 $\lambda = 0.2, \sigma = 1$，从 $e_0 = 25$ 出发，取 $t_0 = 20$、$c \in \{1, 2.5, 5, 10\}$，把 $e_t$ 的确定性递推（deterministic recursion）一直迭代到 $t = 10^6$。在双对数（log–log）坐标上画出 $t\,e_t$ 对 $t$ 的图，并解释为什么没有单独一个 $c$ 能同时对 $\lambda_1 = 0.2$ 和 $\lambda_2 = 4$ 都最优。

1. [code] **有限总体因子与重排。**
    1. 令 $\mathbf{e}_i = \nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})$。利用 $\sum_{i=1}^n \mathbf{e}_i = \mathbf{0}$，证明 $\mathbb{E}_{i \neq j}[\mathbf{e}_i^\top \mathbf{e}_j] = -\operatorname{tr}\boldsymbol{\Sigma}/(n - 1)$，并推导 :eqref:`eq_sgd-finite-population`。在机翼数据集的逐样例梯度 `G` 上，对有放回与无放回抽取的 $b \in \{10, 100, 500, 1000\}$，用实验验证这个公式。
       :exlabel:`ex_sgd-finite-population`
    1. 从习题 :exref:`ex_sgd-noise-dataset` 的分布中抽取 $n = 100$ 个向量（vector）$\mathbf{w}_i$，在 $\eta \in \{0.1, 0.01\}$ 下比较有放回抽样与每轮重排的 20 轮随机梯度下降轨迹。
       :exlabel:`ex_sgd-reshuffling`

1. [code] **训练过程中的梯度方差。** ●
   :exlabel:`ex_sgd-variance-training`
    1. 在机翼的线性模型上，比较 $\mathbf{w} = \mathbf{0}$ 与 $\mathbf{w} = \mathbf{w}^\star$ 处的 $\operatorname{tr}\boldsymbol{\Sigma}$。
    1. 在机翼数据上，把一个两层 ReLU 多层感知机（multilayer perceptron, MLP）训练 $10$ 轮，隐藏单元（hidden unit）取 $64$ 个（$b = 10, \eta = 0.05$），并比较初始化时与训练之后的 $\operatorname{tr}\boldsymbol{\Sigma}$（按 `W1`、`b1`、`W2`、`b2` 拆开）。

1. [code] **批量大小与学习率的缩放。** ● 在机翼线性回归上，于 $b = 10$ 处固定 $\eta = 0.05$，并在线性缩放（$\eta \propto b$）与平方根缩放（square-root scaling）（$\eta \propto \sqrt{b}$）两种规则下检验 $b \in \{1, 10, 100, 1500\}$。用 $L = 2.10$ 解释哪些配置会发散，并用 :eqref:`eq_sgd-noise-ball` 在 `H` 的全部 $6$ 个特征向量上计算精确的平稳超额损失，解释为什么 $b = 100, \eta = 0.5$ 的下限比 $b = 10, \eta = 0.05$ 略高。
   :exlabel:`ex_sgd-batch-lr`

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/497)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1067)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §9.2]{.kicker}

随机梯度下降与小批量梯度下降<br>**抽样梯度 · 平稳噪声球 · Robbins–Monro 衰减 · 小批量方差 · 超额损失 · 硬件吞吐量**
:::
:::

::: {.slide title="为什么全批量梯度下降贵得用不起（Why Full-Batch Gradient Descent Is Prohibitive）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **全批量的代价爆炸：** 若对 ImageNet（$n = 1.28\text{M}$）上的 $450{,}000$ 次更新逐次计算 $\nabla f(\mathbf{x}) = \frac{1}{n}\sum_{i=1}^n \nabla f_i(\mathbf{x})$，就要把整个数据集过 $450{,}000$ 遍（计算量是 $b = 256$ 的 $90$ 轮的 $5{,}000\times$）。
- **小批量的效率（$b = 256$）：** 每一步只用 $1/5{,}000$ 的代价估计下坡方向。
- **根本的权衡：** 抽取 $b \ll n$ 个样例会注入**梯度噪声**，把常数学习率下的迭代点困在一个平稳噪声球里。
:::

::: {.col .fig .big}
@fig:ch09-opt-sgd-cost-vs-noise
:::
:::
:::

::: {.slide title="无偏的抽样梯度与噪声分解（Unbiased Sampled Gradients and the Noise Decomposition）"}
[随机梯度]{.kicker}

::: {.cols .vc}
::: {.col}
- **无偏估计量：** 抽取 $i \sim \text{Uniform}\{1, \ldots, n\}$，得到 $\mathbb{E}_i[\nabla f_i(\mathbf{x})] = \nabla f(\mathbf{x})$。
- **信号加噪声（signal-plus-noise）分解：**
  $$\nabla f_i(\mathbf{x}_t) = \nabla f(\mathbf{x}_t) + \boldsymbol{\xi}_t, \qquad \mathbb{E}[\boldsymbol{\xi}_t \mid \mathbf{x}_t] = \mathbf{0}$$
- **噪声在 $\mathbf{x}^\star$ 处并不消失：** 即便 $\nabla f(\mathbf{x}^\star) = \mathbf{0}$，只要各个样例彼此不一致，单个梯度就有 $\nabla f_i(\mathbf{x}^\star) \neq \mathbf{0}$，不断把常数学习率下的迭代点从 $\mathbf{x}^\star$ 上踢开。
:::

::: {.col .fig}
@fig:ch09-opt-sgd-signal-plus-noise
:::
:::
:::

::: {.slide title="山谷上的随机梯度下降：暂态下降进入噪声云（SGD on the Valley: Transient Descent into a Noise Cloud）"}
[山谷模拟]{.kicker}

::: {.cols .vc}
::: {.col}
- 给山谷 $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$（$\lambda_1 = 0.2, \lambda_2 = 4.0$）加上相互独立的单位方差高斯噪声 $\xi_1, \xi_2 \sim \mathcal{N}(0, 1)$，在 $\eta = 0.1$ 下跑 $300$ 步，可以看到两个阶段：
  1. **暂态阶段（第 1–100 步）：** 确定性梯度 $\|\nabla f(\mathbf{x})\|$ 压过 $\boldsymbol{\xi}$，把迭代点从 $(-5, -2)$ 推向 $(0, 0)$。
  2. **平稳阶段（第 100 步之后）：** 靠近原点时，$\|\nabla f(\mathbf{x})\|$ 缩到噪声的量级，迭代点被困在沿平坦轴 $x_1$ 拉长的一团云里。

@-sgd-stochastic-gradient-updates-2
:::

::: {.col .fig}
@!sgd-stochastic-gradient-updates-3
:::
:::
:::

::: {.slide title="推导噪声球的平稳方差（Deriving the Stationary Variance of the Noise Ball）"}
[二阶矩递推]{.kicker}

::: {.cols .vc}
::: {.col}
- **一维的带噪声演化（$x_{t+1} = (1 - \eta\lambda)x_t - \eta\xi_t$）：** 平方再取期望（$\mathbb{E}[x_t\xi_t] = 0$），就把确定性收缩和噪声注入分开：
  $$\mathbb{E}\big[x_{t+1}^2\big] = (1 - \eta\lambda)^2\,\mathbb{E}\big[x_t^2\big] + \eta^2 \sigma^2$$
- **平稳时的平衡（$0 < \eta < 2/\lambda$）：** 令 $\mathbb{E}[x_{t+1}^2] = \mathbb{E}[x_t^2] = \mathbb{E}[x_\infty^2]$，得到**噪声球**：
  $$\mathbb{E}\big[x_\infty^2\big] = \frac{\eta\,\sigma^2}{\lambda\,(2 - \eta\lambda)} \approx \frac{\eta\,\sigma^2}{2\lambda}$$
:::

::: {.col .fig}
@fig:ch09-opt-sgd-noise-equilibrium
:::
:::
:::

::: {.slide title="支配平稳噪声球的三条规律（Three Laws Governing the Stationary Noise Ball）"}
[几何解释]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 稳定性上限仍然成立：** $\eta \to 2/\lambda$ 时 $(2 - \eta\lambda) \to 0$；方差在确定性极限处爆炸（山谷上即 $\eta < 0.5$）。
- **2. 与曲率成反比（$\propto 1/\lambda$）：** 平坦方向两边都吃亏，暂态衰减更慢（$\eta\lambda$），平稳波动也更宽（沿 $\lambda_1 = 0.2$ 的方差比 $\lambda_2 = 4.0$ 高 $16\times$）。
- **3. $\eta/b$ 的线性缩放：** 当 $\eta\lambda \ll 1$ 时，平稳方差按 $\frac{\eta\sigma^2}{2\lambda b}$ 缩放；把 $\eta$ 减半或把 $b$ 加倍，噪声球就减半。
:::

::: {.col .fig .big}
@fig:ch09-opt-sgd-three-laws
:::
:::
:::

::: {.slide title="一万次模拟印证噪声球公式（Simulating 10,000 Runs Confirms the Noise-Ball Formula）"}
[经验验证]{.kicker}

::: {.cols .vc}
::: {.col}
- 我们在山谷上模拟 $10{,}000$ 条独立的随机梯度下降轨迹（$\lambda_1 = 0.2, \lambda_2 = 4.0, \sigma^2 = 1$），$\eta = 0.1$ 与 $\eta = 0.05$ 各跑 $2{,}000$ 步：
  - $\eta = 0.1$ 时：测得的方差与 $\frac{\eta}{\lambda(2-\eta\lambda)} = (0.2525, 0.0156)$ 相符，差别在 $1\%$ 以内。
  - $\eta = 0.05$ 时：平坦方向的方差减半，趋向 $0.1256$；陡峭方向的方差降幅略多于一半（$0.0156 \to 0.0069$），因为 $2 - \eta\lambda_2$ 从 $1.6 \to 1.8$。
:::

::: {.col .fig}
@!sgd-the-noise-ball
:::
:::
:::

::: {.slide title="消除噪声下限：Robbins–Monro 条件（Eliminating the Noise Floor: Robbins–Monro Conditions）"}
[衰减的步长]{.kicker}

::: {.cols .vc}
::: {.col}
- **Robbins–Monro 条件（1951）**，要在噪声下精确收敛到 $\mathbf{x}_t \to \mathbf{x}^\star$：
  $$\sum_{t=1}^{\infty} \eta_t = \infty \qquad \text{and} \qquad \sum_{t=1}^{\infty} \eta_t^2 < \infty$$
- **无限的行程预算（$\sum \eta_t = \infty$）：** 从任意初始化都能到达 $\mathbf{x}^\star$。几何衰减（geometric decay）$\eta_0\gamma^t$ 违反这一点，会过早冻住。
- **有限的累积噪声（$\sum \eta_t^2 < \infty$）：** 把尾部方差收到零。取 $\eta_t = \frac{c}{t+t_0}$ 即可做到，均方误差（mean squared error, MSE）以 $O(1/t)$ 衰减。
:::

::: {.col .fig}
@fig:ch09-opt-sgd-robbins-monro
:::
:::
:::

::: {.slide title="小批量平均与 1/b 方差缩减律（Minibatch Averaging and the 1/b Variance Reduction Law）"}
[小批量随机梯度下降]{.kicker}

小批量随机梯度下降把第 $t$ 步抽到的 $b$ 个样例 $\mathcal{B}_t$ 上的梯度取平均：

$$\mathbf{g}_t = \frac{1}{b}\sum_{i \in \mathcal{B}_t} \nabla f_i(\mathbf{x}_t)$$

- **逐样例梯度协方差：** 设 $\boldsymbol{\Sigma}(\mathbf{x}) = \mathbb{E}_i\big[(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))^\top\big]$，总方差为 $\operatorname{tr}\boldsymbol{\Sigma} = \mathbb{E}_i\|\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2$。
- **方差按 $1/b$ 缩放：** 若 $b$ 次抽取独立且有放回，协方差就除以 $b$：
  $$\mathbb{E}\big\|\mathbf{g}_t - \nabla f(\mathbf{x}_t)\big\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}_t)}{b}$$
- **噪声球对 $\eta / b$ 不变：** 把 $\sigma^2 \leftarrow \sigma^2 / b$ 代入噪声球，当 $\eta\lambda \ll 1$ 时得到 $\mathbb{E}[x_\infty^2] \approx \frac{\eta}{b}\cdot\frac{\sigma^2}{2\lambda}$：**把 $b$ 加倍与把 $\eta$ 减半，得到完全相同的平稳噪声球**。
:::

::: {.slide title="平稳超额损失：曲率为什么抵消（Stationary Excess Loss: Why Curvature Cancels Out）"}
[训练停在哪里]{.kicker}

::: {.cols .vc}
::: {.col}
- **坐标方差与损失曲率：** 沿特征向量 $k$（曲率 $\lambda_k$，噪声方差 $\sigma_k^2$），平稳的参数方差是 $v_k \approx \frac{\eta\sigma_k^2}{2\lambda_k b}$。
- **$\lambda_k$ 精确抵消：** 二次损失里乘上 $\frac{1}{2}\lambda_k$，每一个模态上的 $\lambda_k$ 都被消掉：$\frac{1}{2}\lambda_k v_k = \frac{\eta\sigma_k^2}{4b}$。
- **与曲率无关的总超额损失：** 对全部 $d$ 个模态求和（$\sum_k \sigma_k^2 = \operatorname{tr}\boldsymbol{\Sigma}$），得到
  $$\mathbb{E}\big[f(\mathbf{x}_\infty)\big] - f(\mathbf{x}^\star) \approx \frac{\eta\,\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$$
:::

::: {.col .fig}
@fig:ch09-opt-sgd-curvature-cancel
:::
:::
:::

::: {.slide title="在 NASA 机翼自噪声数据集上检验超额损失（Testing Excess Loss on the NASA Airfoil Dataset）"}
[数据上的精确测量]{.kicker}

::: {.cols .vc}
::: {.col}
- 在标准化的 NASA 机翼自噪声数据集上（$n = 1{,}500$ 个风洞样例，$5$ 个特征 $+ 1$ 个偏置 $= 6$ 个权重），平方损失下的线性回归有精确的闭式海森矩阵和极小值 $\mathbf{w}^\star$：
  $$\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$$
- 最大特征值是 $L = \lambda_{\max}(\mathbf{H}) \approx 2.10$；在 $\mathbf{w}^\star$ 处计算全部 $1{,}500$ 个逐样例梯度 $\mathbf{g}_i = (\mathbf{x}_i^\top\mathbf{w}^\star - y_i)\mathbf{x}_i$，得到 $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) \approx 3.24$。
:::

::: {.col .fig}
@!sgd-where-the-model-stops-1
:::
:::
:::

::: {.slide title="测得的超额损失与数据上的 η tr Σ / (4b) 相符（Measured Excess Loss Matches η tr Σ / (4b) on Data）"}
[理论与实验]{.kicker}

::: {.cols .vc}
::: {.col}
- 批量大小 $b = 10$，$\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) = 3.24$，公式给出：
  - $\eta = 0.05$ 时：$\frac{0.05 \times 3.24}{4 \times 10} \approx 0.0041$，高出 $f(\mathbf{w}^\star) \approx 0.242$。
  - $\eta = 0.025$ 时：$\frac{0.025 \times 3.24}{4 \times 10} \approx 0.0020$。
- 对 $400$ 次独立的小批量随机梯度下降、在第三轮上取平均，两者之差在 $2 \times 10^{-4}$ 以内。
:::

::: {.col .fig}
@!sgd-where-the-model-stops-3
:::
:::
:::

::: {.slide title="插值区间与噪声受限区间（The Interpolating Regime vs. the Noise-Limited Regime）"}
[噪声球何时消失？]{.kicker}

超额损失公式 $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ 表明，训练落在两种根本不同的区间里，取决于各个样例在 $\mathbf{x}^\star$ 处是否一致：

| 训练区间 | 在 $\mathbf{x}^\star$ 处的逐样例梯度 | 噪声迹 $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ | 常数学习率随机梯度下降的行为 | 深度学习中的例子 |
| :--- | :--- | :---: | :--- | :--- |
| **欠参数化（underparameterized）/ 噪声标签（noisy-label）区间** | 样例彼此不一致（$\nabla f_i(\mathbf{x}^\star) \neq \mathbf{0}$，只有 $\frac{1}{n}\sum_i \nabla f_i(\mathbf{x}^\star) = \mathbf{0}$） | $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) > 0$ | 停在超额损失 $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$；**需要学习率衰减 $\eta_t \to 0$** | 机翼回归；海量语料上的单遍大语言模型预训练（pretraining） |
| **插值区间** | 模型把每一个训练样例都精确拟合（对所有 $i$，$\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$） | $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$ | 噪声球随着 $\mathbf{x}_t \to \mathbf{x}^\star$ 自动缩小；**以几何速率收敛** | 训练许多轮、直到损失为零的过参数化分类器 |
:::

::: {.slide title="无放回抽样与随机重排（Sampling Without Replacement and Random Reshuffling）"}
[实际的数据加载器]{.kicker}

真正的数据加载器并不有放回地抽取小批量；它们在每一轮把 $n$ 个样例随机置换，再切成大小为 $b$、彼此不相交的小批量：

- **有限总体的方差校正：** 因为 $n$ 个逐样例梯度误差之和为零（$\sum_{i=1}^n (\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})) = \mathbf{0}$），同一个小批量里的不同样例略呈负相关（$\mathbb{E}_{i \neq j}[\mathbf{e}_i^\top \mathbf{e}_j] = -\frac{\operatorname{tr}\boldsymbol{\Sigma}}{n-1}$），方差因此乘上
  $$\mathbb{E}\big\|\mathbf{g}_t - \nabla f(\mathbf{x}_t)\big\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}\cdot\frac{n - b}{n - 1}$$
- **两端的检验：** $b = 10, n = 1{,}500$ 时，这个因子是 $0.994 \approx 1$；$b = n$ 时方差变为 $0$，这正是全批量梯度下降所要求的。
- **一轮之内的相消：** 在完整走过的 $n/b$ 步里，随机重排迫使一阶梯度误差在这一轮上加总为零，于是在小的 $\eta$ 下把平稳噪声球进一步缩小（Mishchenko 等人，2020）。
:::

::: {.slide title="硬件摊销：100 个样例的代价与 1 个相同（Hardware Amortization: 100 Examples Cost the Same as 1）"}
[吞吐量基准]{.kicker}

::: {.cols .vc}
::: {.col}
- 每一次优化器（optimizer）更新都要支付与 $b$ 无关的固定开销：Python 派发、自动微分（autograd）计算图和计算核启动，再加上读取权重的内存访问。
- 在 $1{,}500$ 个样例的机翼数据集上，固定 $\eta / b = 0.005$：
  - $b = 1$（每轮 $1{,}500$ 次更新）和 $b = 100$（每轮 $15$ 次更新）的*每次更新*都大约要一毫秒，因此 $b = 100$ **每轮快 $50\text{--}100\times$**。
:::

::: {.col .fig}
@!minibatch-sgd-implementation-from-scratch-3
:::
:::
:::

::: {.slide title="样本效率，以及线性缩放 η ∝ b 在何处失效（Sample Efficiency and Where Linear Scaling η ∝ b Breaks）"}
[每个样例的进展]{.kicker}

::: {.cols .vc}
::: {.col}
- **小批量曲线为什么重叠：** 在固定 $\eta / b = 0.005$ 且 $\eta\lambda \ll 1$ 时，学习率为 $\eta/b$ 的 $b$ 步把误差收缩 $(1 - \eta\lambda/b)^b \approx 1 - \eta\lambda$，与按已处理样例来计、步长为 $\eta$ 的一步相同。
- **靠近曲率上限 $2/L$ 时失效：**
  - $b = 100$、$\eta = 0.5$ 时，$\eta L = 0.5 \times 2.10 = 1.05$，噪声球分母 $(2 - \eta L)^{-1}$ 被抬高，最后一轮的损失略有上升（$0.248$ 对 $0.246$）。
  - 超过 $b_{\max} = \frac{2/L}{0.005} \approx 190$ 之后，线性缩放违反 $\eta < 2/L \approx 0.95$，于是发散。
:::

::: {.col .fig}
@!minibatch-sgd-implementation-from-scratch-7
:::
:::
:::

::: {.slide title="概念检查：噪声球、超额损失与批量大小（Concept Check: Noise Ball, Excess Loss, and Batch Size）"}
[检验理解]{.kicker}

计算每一种小批量随机梯度下降情形的结果：

1. **把批量大小变成四倍：** 在小步长区间（$\eta\lambda \ll 1$）里，若把批量大小从 $b = 16$ 增到 $b = 64$ 而 $\eta$ 保持不变，平稳超额损失变成原来的多少倍？若同时把 $\eta$ 也放大 $4\times$ 呢？
2. **各向异性（anisotropic）的噪声球与各向同性（isotropic）的超额损失：** 在山谷上（$\lambda_1 = 0.2, \lambda_2 = 4.0$），梯度噪声方差相等，$\sigma_1^2 = \sigma_2^2 = 1$。对小的 $\eta$，平稳坐标方差之比 $\mathbb{E}[x_{\infty,1}^2] / \mathbb{E}[x_{\infty,2}^2]$ 是多少？它们对超额损失的贡献之比又是多少？
3. **线性缩放的上限：** 若损失曲面的最大曲率是 $L = 5.0$，并且在 $b = 8$ 处调到 $\eta = 0.02$（$\eta/b = 0.0025$），线性缩放 $\eta = 0.0025\,b$ 在哪个批量大小 $b$ 上碰到确定性的稳定性极限 $2/L$？
:::

::: {.slide title="概念检查：噪声球、超额损失与批量大小（答案）（Concept Check: Noise Ball, Excess Loss, and Batch Size (answers)）"}
[检验理解]{.kicker}

::: {.d2l-note}
**答案：**

1. 保持 $\eta$ 不变，超额损失 $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$ **缩小 $4\times$**；把 $\eta$ 放大 $4\times$ 则 $\eta / b$ 不变，超额损失**不变**（到达这个下限所需的更新次数少 $4\times$）。
2. 坐标方差按 $1/\lambda$ 缩放，因此 $\mathbb{E}[x_{\infty,1}^2]/\mathbb{E}[x_{\infty,2}^2] \approx 4.0 / 0.2 =$ 沿 $x_1$ **宽 $20\times$**；在超额损失 $\frac{1}{2}\lambda_k \mathbb{E}[x_{\infty,k}^2] \approx \frac{\eta\sigma_k^2}{4b}$ 里，$\lambda_k$ 抵消，两条轴的贡献**相等（$1:1$）**。
3. 稳定性极限是 $2/L = 2/5.0 = 0.4$，线性缩放在 **$b = 0.4 / 0.0025 = 160$ 个样例**处到达它。
:::
:::

::: {.slide title="小结：随机梯度下降与小批量梯度下降（Summary: Stochastic and Minibatch Gradient Descent）"}
[要点]{.kicker}

| 量 / 规律 | 数学公式 | 缩放依赖 | 实践含义 |
| :--- | :--- | :--- | :--- |
| **小批量梯度方差** | $\mathbb{E}\|\mathbf{g}_t - \nabla f\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}\frac{n-b}{n-1}$ | 方差 $\propto 1/b$；标准差（standard deviation）$\propto 1/\sqrt{b}$ | 批量增大 $100\times$，梯度误差的标准差减小 $10\times$ |
| **平稳噪声球** | $\mathbb{E}[x_\infty^2] = \frac{\eta\sigma^2}{b\lambda(2 - \eta\lambda)} \approx \frac{\eta\sigma^2}{2\lambda b}$ | 随比值 $\eta/b$ 缩放，并与曲率 $\lambda$ 成反比 | 平坦方向在最宽的参数半径上波动 |
| **平稳超额损失** | $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ | 曲率 $\lambda_k$ 抵消；正比于 $\eta/b$ 和 $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ | 在插值模型中消失（$\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)=0$）；否则需要学习率衰减 |
| **Robbins–Monro 条件** | $\sum_t \eta_t = \infty,\; \sum_t \eta_t^2 < \infty$ | $\eta_t = c/(t+t_0)$ 给出 $\mathbb{E}\|\mathbf{x}_t - \mathbf{x}^\star\|^2 = O(1/t)$ | 无限的行程预算，加上有限的累积噪声方差 |
| **线性缩放区间** | $\eta(b) \propto b$（当 $\eta L \ll 2$） | 在固定的 $\eta/b$ 下，每个样例的进展相同，噪声下限也相同 | 把每一步的开销摊到并行硬件上，直到 $b_{\text{crit}}$（§{sec_batch_size}） |
:::
