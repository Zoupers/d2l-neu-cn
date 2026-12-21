# 贝叶斯计算（Bayesian Computation）
:label:`sec_mdl-bayesian-computation`

贯穿本书的基础部分，我们把每个模型训练到单一的参数向量，或者用最大似然（maximum likelihood），或者在加上正则项（regularizer）之后，用后验（posterior）峰值处的最大后验（maximum a posteriori, MAP）估计。在 :numref:`sec_mdl-maximum_likelihood` 里，我们又往前走了一步，给那个估计加上了误差条（error bar）。即便如此，我们的预测仍然来自那一个向量，尽管还有许多其他参数向量几乎同样好地解释训练数据。那些说得通的模型彼此分歧有多大，而当它们分歧时我们应当预测什么？

考虑一个具体例子：带截距（intercept）与斜率（slope）的逻辑回归（logistic regression），拟合到二十个带标签的点，其输入落在 $0$ 与 $4$ 之间。在测试输入 $-3$ 处，远低于训练数据，拟合出的最大后验直线给标签 $1$ 分配的概率大约是千分之四。然而其他几乎同样好地拟合这二十个点的参数向量，在那里的分歧达到数量级。如果我们把它们的预测平均起来，并按每个向量在给定数据下有多说得通来加权，得到的概率几乎大五倍。在输入 $2$ 处，正好落在训练数据内部，单向量预测与平均预测相差不到 $0.01$。对稀有事件，例如一次欺诈警报或一次医学诊断，预测概率上五倍的因子可以改变我们做出的决定。

那个加权平均就是贝叶斯预测（Bayesian prediction），而计算它是一个与贝叶斯法则（Bayes' rule）本身一样古老的问题。后验分布要除以证据（evidence），那是对所有参数向量的一个积分，很少有闭式（closed form）。1774 年，拉普拉斯绕开了这个积分，用与峰值相匹配的高斯（Gaussian）替换了一个比例的后验。1953 年，Metropolis 与同事表明，如何让一次随机游走（random walk）按一个归一化常数（normalizing constant）未知的分布成比例地访问状态 :cite:`Metropolis.Rosenbluth.Rosenbluth.ea.1953`。到 1990 年代，研究者还把积分问题变成了优化问题。贯穿所有这些方法的一个统一技巧是：我们可以对一个只知道到归一化常数为止的分布做平均，因为每种方法都只依赖密度（density）之比，未知常数在那里抵消。

在本节中，我们依次提出四个问题，从而展开四种途径。第一，我们能否用与后验峰值相匹配的高斯来近似后验？第二，我们能否从一个更简单的分布抽取，再修正每一次抽取？第三，一次随机游走能否按各区域的后验质量成比例地在那里停留？第四，我们能否优化一个简单分布，使它尽可能接近后验？前三种方法各自补救前一种的一个局限，而第四种用优化替换采样。低维后验是只知道到常数为止的分布最干净的设定，尽管同样的想法会在全书再次出现；:numref:`sec_mdl-bayes-decision-map` 标出每一种在何处返回。四种方法都旨在计算新输入 $\mathbf x_\star$ 处标签 $y_\star$ 的**后验预测**（posterior predictive）分布，

$$
p(y_\star\mid\mathbf x_\star,\mathcal D)
=\int p(y_\star\mid\mathbf x_\star,\boldsymbol\theta)\,
       p(\boldsymbol\theta\mid\mathcal D)\,d\boldsymbol\theta,
$$
:eqlabel:`eq_mdl-bayes-predictive`

它把每一个参数向量的预测平均起来，权重是该向量在给定数据 $\mathcal D$ 下的后验密度。

```{.python .input #bayesian-computation-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #bayesian-computation-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #bayesian-computation-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #bayesian-computation-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 贝叶斯逻辑回归的后验（The Posterior of Bayesian Logistic Regression）
:label:`sec_mdl-bayes-target`

要公平地比较近似方法，我们需要一个没有闭式、却仍能对照精确答案来核对的后验。回想一下，当后验与先验（prior）留在同一族里时，先验对似然（likelihood）是*共轭*（conjugate）的，正如硬币上的 Beta 先验在任意多次投掷之后仍是 Beta（:numref:`sec_mdl-exponential-family`）。高斯先验对逻辑似然并不共轭：我们可以在任意参数向量处求未归一化后验的值，却不能解析地积分它。不过，因为我们的贯穿例子只有两个参数，一张精细的二维网格仍给出精确参照，每一种近似都可以据此评判。

### 模型及其未归一化后验（The Model and Its Unnormalized Posterior）

在一维逻辑回归里，每个二元标签 $y_i\in\{0,1\}$ 的概率由输入 $x_i$ 的一个线性函数决定，

$$
P(y_i=1\mid x_i,\boldsymbol\theta)
=\operatorname{sigmoid}(\theta_0+\theta_1x_i)
=\operatorname{sigmoid}(\mathbf z_i^\top\boldsymbol\theta),
\qquad
\operatorname{sigmoid}(z)=\frac{1}{1+e^{-z}},
$$

其中 $\mathbf z_i=(1,x_i)^\top$。预测概率在线性函数穿过零处越过 $\tfrac12$，即在 $x=-\theta_0/\theta_1$，而斜率 $\theta_1$ 控制曲线在那里上升得多陡。我们对截距与斜率放置独立的高斯先验 $\theta_j\sim\mathcal N(0,\tau^2)$，先验标准差（standard deviation）为 $\tau$。由贝叶斯法则，后验正比于 $n$ 个标签的似然乘以先验：

$$
p(\boldsymbol\theta\mid\mathcal D)
\propto
\left[\prod_{i=1}^n
 \operatorname{sigmoid}(\mathbf z_i^\top\boldsymbol\theta)^{y_i}
 \big(1-\operatorname{sigmoid}(\mathbf z_i^\top\boldsymbol\theta)\big)^{1-y_i}\right]
\exp\!\left(-\frac{\|\boldsymbol\theta\|^2}{2\tau^2}\right).
$$
:eqlabel:`eq_mdl-bayes-logistic-posterior`

括号里的乘积是似然，指数因子是先验。缺失的归一化常数是**证据**
$p(\mathcal D)=\int p(\mathcal D,\boldsymbol\theta)\,d\boldsymbol\theta$，一个对所有参数向量、没有闭式的积分。我们把右端记作 $\widetilde p(\boldsymbol\theta)=p(\mathcal D,\boldsymbol\theta)$，即*未归一化后验*（unnormalized posterior），于是归一化后验就是
$\widetilde p/p(\mathcal D)$。

对我们的贯穿数据集，我们取从 $[0,4]$ 均匀抽取的 $n=20$ 个输入，并从真实参数向量 $\boldsymbol\theta^\star=(-3,1.5)$ 生成标签；它的概率曲线在 $x=2$ 处越过 $\tfrac12$，并从 $x=0$ 处的
$\operatorname{sigmoid}(-3)\approx0.05$ 上升到 $x=4$ 处的
$\operatorname{sigmoid}(3)\approx0.95$。我们把先验方差（variance）设为
$\tau^2=4$。有二十个数据点时，后验仍足够宽，使本节里每一种近似效应都能清楚地显出来。我们不在每次运行时抽取一份新数据集，而是固定二十个点的一次有代表性的抽取（在下面测量的后验摘要上，从 1,500 份模拟数据集里选作最典型的一份），以便引用具体的参照数字。我们运行的每一个采样器仍使用新的随机数，因此采样器结果报告为典型范围。在代码里，`log_joint` 求
$\log\widetilde p$，并用 `logaddexp(0, z)` 计算 $\log(1+e^z)$，以防在大的 logit 处溢出。

```{.python .input #bayesian-computation-model}
rng = np.random.default_rng()
n, prior_var = 20, 4.0                        # prior_var is tau^2
theta_star = np.array([-3.0, 1.5])

def sigmoid(z):
    return np.exp(-np.logaddexp(0.0, -z))

x = np.array([0.1, 0.3, 0.3, 0.4, 0.8, 1.4, 1.5, 1.6, 1.8, 2.1,
              2.2, 2.3, 2.6, 2.7, 3.0, 3.1, 3.4, 3.5, 3.6, 3.7])
y = np.array([0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1])
Z = np.column_stack([np.ones(n), x])          # rows z_i = (1, x_i)

def log_joint(theta, Z=Z, y=y, prior_var=prior_var):
    """log p(D, theta) up to a constant; theta has final dimension 2."""
    logits = np.einsum('...d,nd->...n', theta, Z)
    log_lik = (y * logits - np.logaddexp(0.0, logits)).sum(axis=-1)
    return log_lik - 0.5 * (theta**2).sum(axis=-1) / prior_var

print(f'{n} points, {y.sum()} of them labeled 1')
```

### 梯度与海森矩阵（The Gradient and the Hessian）

下面几种方法依赖 $\log\widetilde p$ 的斜率与曲率（curvature），因此值得事先把它们推导一次。对每一项对数似然（log-likelihood）
$y_i\,\mathbf z_i^\top\boldsymbol\theta-\log(1+e^{\mathbf z_i^\top\boldsymbol\theta})$
求导，得到 $(y_i-p_i)\,\mathbf z_i$，其中
$p_i=\operatorname{sigmoid}(\mathbf z_i^\top\boldsymbol\theta)$，而高斯先验贡献 $-\boldsymbol\theta/\tau^2$。把输入行
$\mathbf z_i^\top$ 堆成 $n\times2$ 矩阵 $\mathbf Z$，我们得到梯度（gradient）
$\nabla\log\widetilde p(\boldsymbol\theta)=\mathbf Z^\top(\mathbf y-\mathbf p)-\boldsymbol\theta/\tau^2$。
它的几何是透明的：每个训练点沿 $\mathbf z_i$ 推动 $\boldsymbol\theta$，幅度正比于它的预测残差 $y_i-p_i$，而先验轻轻把参数拉回原点。再求一次导得到负海森矩阵（Hessian）

$$
\mathbf H(\boldsymbol\theta)
=-\nabla^2\log\widetilde p(\boldsymbol\theta)
=\mathbf Z^\top\operatorname{diag}\!\big(p_i(1-p_i)\big)\mathbf Z
+\tau^{-2}\mathbf I.
$$
:eqlabel:`eq_mdl-bayes-hessian`

这里数据项是输入的加权 Gram 矩阵。因为每个权重
$p_i(1-p_i)\le\tfrac14$ 在 $p_i=\tfrac12$ 处达到峰值，模型最不确定的那些点贡献最多的曲率。加上先验项
$\tau^{-2}\mathbf I$ 把每一个特征值至少抬高 $\tau^{-2}$，因此
$\mathbf H(\boldsymbol\theta)$ 处处严格正定（positive definite）。于是对数后验严格凹，并有唯一的极大值。即便训练数据线性可分（linearly separable），那个极大值仍保持有限，因为对数似然从不取正，而二次先验惩罚在每个方向上都无界地下降。

```{.python .input #mdl-bayesian-computation-the-gradient-and-the-hessian-1}
def grad_log_joint(theta, Z=Z, y=y, prior_var=prior_var):
    """Gradient of log p(D, theta); one row per row of theta."""
    theta = np.atleast_2d(theta)
    return (y - sigmoid(theta @ Z.T)) @ Z - theta / prior_var

def neg_hessian(theta, Z=Z, y=y, prior_var=prior_var):
    """H(theta) = Z^T diag(p (1 - p)) Z + I / tau^2."""
    p = sigmoid(Z @ theta)
    return Z.T @ (Z * (p * (1 - p))[:, None]) + np.eye(2) / prior_var
```

只有两个参数时，手写这些导数并不费事。对更大的模型，我们只会实现 $\log\widetilde p$，并让自动微分（automatic differentiation）提供梯度与海森矩阵。

注意，本节每一种方法都只通过
$\widetilde p$ 访问后验，无论是经由它的值、它的梯度，还是它的海森矩阵。

### 后验众数与拉普拉斯近似（The Posterior Mode and the Laplace Approximation）
:label:`subsec_mdl-bayes-laplace`

我们的第一种、也是最便宜的近似，直接建立在我们已经会跑的一次优化上。后验的峰值是最大后验估计，即 :numref:`sec_mdl-maximum_likelihood` 里的带惩罚拟合，而牛顿法（Newton's method），
$\boldsymbol\theta\leftarrow\boldsymbol\theta+\mathbf H(\boldsymbol\theta)^{-1}\nabla\log\widetilde p(\boldsymbol\theta)$，
只需几次迭代就能到达它。再多一次海森矩阵求值，就把那个点估计变成一个高斯分布。

具体地，我们拟合一个以众数（mode）
$\boldsymbol\theta_{\mathrm{MAP}}$ 为中心的高斯。把 $\log\widetilde p$ 在
$\boldsymbol\theta_{\mathrm{MAP}}$ 附近展开到二阶，并记
$\mathbf H=\mathbf H(\boldsymbol\theta_{\mathrm{MAP}})$，得到

$$
\log\widetilde p(\boldsymbol\theta)
\approx\log\widetilde p(\boldsymbol\theta_{\mathrm{MAP}})
-\tfrac12(\boldsymbol\theta-\boldsymbol\theta_{\mathrm{MAP}})^\top
\mathbf H(\boldsymbol\theta-\boldsymbol\theta_{\mathrm{MAP}}).
$$
:eqlabel:`eq_mdl-bayes-laplace-taylor`

没有线性项，因为梯度在众数处为零。直到一个加性常数，右端就是均值为 $\boldsymbol\theta_{\mathrm{MAP}}$、协方差（covariance）为 $\mathbf H^{-1}$ 的高斯的对数密度。因此取指数给出**拉普拉斯近似**（Laplace approximation），

$$
p(\boldsymbol\theta\mid\mathcal D)
\approx\mathcal N(\boldsymbol\theta_{\mathrm{MAP}},\mathbf H^{-1}).
$$
:eqlabel:`eq_mdl-bayes-laplace`

要使这一近似有定义，$\log\widetilde p$ 必须在一个内点众数处二次可微，并且负海森矩阵
$\mathbf H$ 正定，这两条在这里都成立。直观上，尖锐的峰值有大的曲率，因此产生方差小的窄高斯。高斯匹配后验峰值的位置与局部曲率，此外别无其他。

一个一维例子让这种行为立刻可见。考虑偏斜的后验 $\mathrm{Gamma}(4,1)$，其未归一化密度在 $\theta>0$ 时为
$\theta^3e^{-\theta}$。它的对数密度 $3\log\theta-\theta$
有导数 $3/\theta-1$，在众数 $\theta=3$ 处为零，并且那里的负二阶导数为 $3/\theta^2=\tfrac13$。因此拉普拉斯近似是 $\mathcal N(3,3)$，标准差为
$\sqrt{3}\approx1.73$。因为精确后验的均值（mean）是 $4$、方差是
$4$，高斯坐得太靠左，太窄，甚至把
$\Phi(-\sqrt3)\approx4.2\%$ 的质量放在 $\theta=0$ 以下，而那里真实密度为零（:numref:`fig_mdl-prob-bayes-laplace`）。

把同一计算用到一枚在均匀先验下出现 9 次正面、4 次反面的硬币，就恢复出 :numref:`subsec_mdl-coin-error-bar` 里的最大似然估计 $9/13$ 及其标准误（standard error） $0.128$。事实上，在平坦先验下，拉普拉斯近似就是最大似然估计配上它的渐近误差条（练习
:exref:`ex_mdl-bayesian-computation-laplace-parameterization`）。

![一个偏斜的一维后验的拉普拉斯近似，即众数为 3 的 Gamma(4,1) 密度。左：对对数密度的二次拟合匹配它在众数处的值、斜率与曲率，此外别无其他。右：取指数之后，拉普拉斯高斯 $\mathcal{N}(3,3)$ 匹配峰值却错过偏度，把 $4.2\%$ 的质量（橙色阴影）放到支撑边界 $\theta=0$ 以下，那里后验为零，同时低估右尾；真实均值是 4。](../img/mdl-prob-bayes-laplace.svg)
:label:`fig_mdl-prob-bayes-laplace`

注意，未知的证据从不进入计算：
$\log p(\mathcal D)$ 在
$\log p(\boldsymbol\theta\mid\mathcal D)$ 里是一个加性常数，因此求导后消失。更好的是，对
:eqref:`eq_mdl-bayes-laplace-taylor` 右端的指数做积分，甚至给出证据本身的一个估计，
$p(\mathcal D)\approx\widetilde p(\boldsymbol\theta_{\mathrm{MAP}})(2\pi)^{d/2}\det(\mathbf H)^{-1/2}$
在 $d$ 维里（练习 :exref:`ex_mdl-bayesian-computation-evidence`）。

因为拉普拉斯近似只用单个峰值处的局部导数，它对偏度（skewness）、重尾（heavy-tailed）、参数边界以及其他众数视而不见，并且把分布的中心放在众数而不是均值。缩放也是问题：对一个有 $d$ 个参数的神经网络，$\mathbf H$
有 $d^2$ 个元素，因此实际应用通常只保留它的对角，或把近似限制在最后一层。

在代码里，从原点出发的十步牛顿法定位众数，一次矩阵求逆给出拉普拉斯协方差。

```{.python .input #bayesian-computation-map-predictive}
theta_map = np.zeros(2)
for _ in range(10):                                   # Newton's method
    theta_map += np.linalg.solve(neg_hessian(theta_map),
                                 grad_log_joint(theta_map)[0])
laplace_cov = np.linalg.inv(neg_hessian(theta_map))
laplace_sd = np.sqrt(np.diag(laplace_cov))
laplace_rho = laplace_cov[0, 1] / (laplace_sd[0] * laplace_sd[1])
print('MAP                :', theta_map.round(3))
print('Laplace sd         :', laplace_sd.round(3))
print('Laplace correlation:', round(laplace_rho, 3))
```

后验众数位于 $(-2.14,\,1.12)$，是一条比生成参数 $(-3,1.5)$ 更浅的直线。拉普拉斯标准差对截距是 $1.00$、对斜率是 $0.46$，使真实值在每个坐标上都离开不到一个标准差。也请注意强烈的负相关，$-0.86$：更陡的直线必须从更低处出发，才能穿过同一团点云。

### 网格参照（A Grid Reference）

要看拉普拉斯近似究竟有多准，我们需要精确后验作为基准（benchmark）。只有两个参数时，我们可以在一张精细的 $m\times m$ 网格上求
$\log\widetilde p$，为数值稳定性减去最大值，取指数，并把权重归一化到和为 1。在
$d$ 维里，这样的格点需要 $m^d$ 次求值，因此网格积分纯粹是低维参照。即便在二维，我们也必须知道盒子放在哪里：我们把网格中心放在 $\boldsymbol\theta_{\mathrm{MAP}}$，并在每个方向上跨越七个拉普拉斯标准差，只在外面留下可忽略的尾巴。

```{.python .input #bayesian-computation-grid}
k, m = 7, 241                    # half-width in Laplace sds, points per axis
grid_axes = [np.linspace(c - k * s, c + k * s, m)
             for c, s in zip(theta_map, laplace_sd)]
B0, B1 = np.meshgrid(*grid_axes, indexing='ij')
grid_theta = np.stack([B0.ravel(), B1.ravel()], axis=1)
grid_logp = log_joint(grid_theta)
grid_weight = np.exp(grid_logp - grid_logp.max())
grid_weight /= grid_weight.sum()
post_mean = grid_weight @ grid_theta
centered = grid_theta - post_mean
post_cov = (centered * grid_weight[:, None]).T @ centered
post_sd = np.sqrt(np.diag(post_cov))
post_rho = post_cov[0, 1] / (post_sd[0] * post_sd[1])
print('grid mean       :', post_mean.round(3), '  MAP:', theta_map.round(3))
print('grid sd         :', post_sd.round(3), '  Laplace:', laplace_sd.round(3))
print('grid correlation:', round(post_rho, 3))
print('(mean - MAP)/sd :', ((post_mean - theta_map) / post_sd).round(2))
```

网格暴露了拉普拉斯错过的偏度。斜率的后验均值 $1.24$，坐在最大后验估计 $1.12$ 之上四分之一个后验标准差，而截距的均值 $-2.35$，坐在它的最大后验之下五分之一个标准差。拉普拉斯标准差窄了 $4$ 到
$5\%$，相关系数（correlation）则吻合到两位数字。那些宽度误差是温和的；更有后果的差异是后验偏向更陡的直线，因此它的均值与众数并不重合。

### 插入与后验预测（The Plug-in and the Posterior Predictive）

我们现在可以直接回答开篇的问题。*插入*（plug-in）预测
$\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}})$
只依赖众数，而后验预测
:eqref:`eq_mdl-bayes-predictive` 用后验权重在网格上平均
$\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta)$。让我们在三个测试输入
$x_\star\in\{-3,2,7\}$ 处比较两种预测，它们分别落在训练数据之下、之内与之上，并同时给出包含说得通的参数向量上中间 90% 预测的区间。

```{.python .input #mdl-bayesian-computation-the-plug-in-and-the-posterior-predictive-1}
x_new = np.array([-3.0, 2.0, 7.0])
Z_new = np.column_stack([np.ones(len(x_new)), x_new])
grid_probs = sigmoid(grid_theta @ Z_new.T)     # each grid vector's answer
plug_in = sigmoid(Z_new @ theta_map)
predictive = grid_weight @ grid_probs
for j, x0 in enumerate(x_new):
    order = np.argsort(grid_probs[:, j])
    cdf = np.cumsum(grid_weight[order])
    lo, hi = grid_probs[order[np.searchsorted(cdf, [0.05, 0.95])], j]
    print(f'x={x0:+.0f}: plug-in {plug_in[j]:.4f}, predictive '
          f'{predictive[j]:.4f}, middle 90%: [{lo:.2g}, {hi:.4f}]')
a = grid_theta @ Z_new[0]                      # logits at x = -3
mu = grid_weight @ a
s2 = grid_weight @ (a - mu)**2
print(f'x=-3, log scale: plug-in {np.log(plug_in[0]):.2f}, '
      f'mean logit {mu:.2f}, plus s^2/2 {mu + s2 / 2:.2f},')
print(f'                 log E[e^a] {np.log(grid_weight @ np.exp(a)):.2f}, '
      f'predictive {np.log(predictive[0]):.2f}')
```

在训练范围内的 $x_\star=2$ 处，两种预测（$0.524$ 与
$0.529$）相差不到 $0.01$，而说得通的参数向量跨越从 $0.32$ 到 $0.74$ 的中等范围。在数据之外很远的 $x_\star=-3$ 处，说得通的预测的中间 90% 跨越三个数量级以上，从 $4\times10^{-5}$ 到 $0.09$，而后验预测
（$0.019$）是插入值（$0.0041$）的 $4.6$ 倍。在 $x_\star=7$ 处，同样的放大发生在标签 $0$ 的概率上（$0.017$ 对 $0.003$）。
因为如此接近 $0$ 或 $1$ 的概率最容易在对数几率（log-odds）尺度 $\log\frac{P}{1-P}$ 上比较，我们在更宽的范围上画出两条曲线，并把训练输入标在底部。

```{.python .input #mdl-bayesian-computation-the-plug-in-and-the-posterior-predictive-2}
def log_odds(p):
    return np.log(p) - np.log1p(-p)

xs = np.linspace(-4, 8, 121)
Z_xs = np.column_stack([np.ones_like(xs), xs])
plug_xs = Z_xs @ theta_map                       # log-odds of the plug-in
pred_xs = log_odds(grid_weight @ sigmoid(grid_theta @ Z_xs.T))
rug = np.full(n, min(plug_xs.min(), pred_xs.min()) - 1)
d2l.plot([xs, xs, x], [plug_xs, pred_xs, rug],
         xlabel='x', ylabel='log-odds of y = 1', fmts=('-', 'm--', 'k|'),
         legend=['plug-in (MAP)', 'posterior predictive', 'training inputs'],
         figsize=(5, 3))
```

在对数几率尺度上，插入预测就是直线
$\theta_0+\theta_1x$。在 $[0,4]$ 内部，后验预测紧贴那条直线；在训练数据之外，它弯回零。两种竞争效应造成这一缺口。第一，后验均值的斜率比最大后验估计更陡，这把极端预测推*离*
$\tfrac12$。第二，在一摊 logit 上对 sigmoid 做平均，把预测拉*向*
$\tfrac12$：远离数据时，斜率更浅的说得通参数向量产生比典型向量大得多的概率，而那些更大的概率主导平均。

哪种效应胜出，胜出多少？一次快速的粗略估算给出平均效应的大小。在概率很小的地方，
$\operatorname{sigmoid}(a)\approx e^a$，因此预测概率大致是 logit
$a=\mathbf z_\star^\top\boldsymbol\theta$ 的 $e^a$ 的后验平均。若 $a$ 是均值为 $\mu$、方差为 $s^2$ 的高斯，它的矩母函数（moment-generating function）会给出
$\mathbb{E}[e^a]=e^{\mu+s^2/2}$，把对数概率抬到均值 logit 处的值之上 $s^2/2$。在 $x_\star=-3$ 处，网格给出 $s^2/2=2.87$，
这将预测因子 $e^{2.87}\approx18$。然而实际因子是
$4.6$，在对数尺度上只上升了 $1.51$。缺失的 $1.36$
奈特（nats）去了哪里？上面代码的最后两行一步一步从插入走到后验预测：

| $x_\star=-3$ 处的步骤 | 对数概率 | 变化 |
|:--|:--:|--:|
| 插入：众数处的 logit | $-5.49$ | |
| logit 的后验均值 | $-6.06$ | $-0.57$ |
| 加上 $s^2/2$，如同高斯 logit | $-3.19$ | $+2.87$ |
| 在 logit 的实际分布上平均 $e^a$ | $-3.66$ | $-0.47$ |
| 平均 $\operatorname{sigmoid}(a)$ 而不是 $e^a$：预测 | $-3.98$ | $-0.32$ |

三次向下修正解释了 $2.87$ 与
$1.51$ 之间的全部差额。第一，$s^2/2$ 的抬升从均值 logit 而不是插入 logit 出发，而更陡的后验均值低了 $0.57$。第二，logit 是偏斜的而不是高斯的：它有一条朝向非常负的值的长尾，以及一条朝向零的较短尾巴，而 $e^a$ 的平均几乎从那里取得全部质量，又削去 $0.47$。第三，主导平均的那些向量在 $x_\star=-3$ 处的概率已经不再微小，因此 sigmoid 弯到 $e^a$ 之下，减去最后的 $0.32$。合在一起，
$2.87-0.57-0.47-0.32=1.51$。

因此高斯计算是有用的向导，而不是精确的定律：
它把方向、大致尺度以及对
$x_\star$ 的渐近依赖都说对了。具体地，logit 方差
$\textrm{Var}(\theta_0)+2x_\star\textrm{Cov}(\theta_0,\theta_1)+x_\star^2\textrm{Var}(\theta_1)$
随离开数据的距离二次增长，而均值移动只线性增长。远离训练输入时，方差项不可避免地胜出，而在数据内部两种效应都保持可忽略（练习
:exref:`ex_mdl-bayesian-computation-moderated-predictions`）。

注意，更大的预测概率并不必然更接近数据生成的真相。真实直线在 $x_\star=-3$ 处给出
$\operatorname{sigmoid}(-3-1.5\cdot3)=\operatorname{sigmoid}(-7.5)\approx0.0006$，
它落在插入与后验预测之下，因为二十个点无法钉死斜率，而先验把它向零收缩。那个真实概率确实舒适地落在 90% 后验区间之内，正如对一份典型数据集所预期的。后验预测并不声称知道真实参数；它给出的是在与先验以及二十次观测相容的所有参数向量上平均之后，$y_\star=1$ 的精确概率。本节其余部分问的是：当参数空间大到网格放不下时，如何计算这样的平均。

## 拒绝采样与重要性采样（Rejection and Importance Sampling）
:label:`sec_mdl-bayes-importance`

拉普拉斯近似很快，但它以众数为中心并忽略偏度。如果我们能直接从精确后验抽取样本，它们的经验平均就会干净地估计任何后验期望（expectation），自动捕捉偏度与尾巴。本节的两种方法把来自一个可处理的*提议*（proposal）分布 $q$ 的抽取，变成来自后验的精确或加权抽取，只依赖比值 $\widetilde p/q$。

### 拒绝采样（Rejection Sampling）
:label:`subsec_mdl-bayes-rejection`

最简单的精确采样器从 $q$ 抽取候选，保留一些，丢弃其余。选择一个容易抽样并求值的提议 $q$，连同一个常数 $M$，使得对每一个 $\boldsymbol\theta$ 都有 $Mq(\boldsymbol\theta)\ge\widetilde p(\boldsymbol\theta)$，从而在未归一化后验之上形成一个包络（envelope）。对每一次抽取 $\boldsymbol\theta\sim q$，我们以概率

$$
a(\boldsymbol\theta)=\frac{\widetilde p(\boldsymbol\theta)}{M\,q(\boldsymbol\theta)}.
$$
:eqlabel:`eq_mdl-bayes-rejection`

保留它。几何上，接受概率是提议点处目标高度与包络高度之比。每一次被接受的抽取都是来自 $p(\boldsymbol\theta\mid\mathcal D)$ 的精确样本，而总体接受率是 $p(\mathcal D)/M$。验证只需两行：一次提议以概率 $q(\boldsymbol\theta)\,d\boldsymbol\theta$ 落在 $\boldsymbol\theta$ 周围的无穷小区域 $d\boldsymbol\theta$ 里，并以概率 $a(\boldsymbol\theta)$ 被接受，因此落在那里并被保留的联合概率（joint probability）是 $\widetilde p(\boldsymbol\theta)\,d\boldsymbol\theta/M$。
对所有 $\boldsymbol\theta$ 积分得到边缘接受概率 $\int\widetilde p/M=p(\mathcal D)/M$，再用这一边缘去除联合密度，得到一次被保留抽取的条件密度（conditional density），
$\widetilde p(\boldsymbol\theta)/p(\mathcal D)=p(\boldsymbol\theta\mid\mathcal D)$。

关键在于，未知的证据只出现在接受率里，从不出现在接受或拒绝规则本身。如果我们把先验选作提议 $q$，那么 $\widetilde p/q$ 就是似然，$M$ 是它的最大值：我们从先验抽取参数向量，并以等于其似然除以最大似然的概率保留每一个。

要看拒绝采样（rejection sampling）如何随数据积累而迅速退化，考虑均匀先验下出现 9 次正面、4 次反面的硬币。似然
$\theta^9(1-\theta)^4$ 在 $\theta=9/13$ 处达到峰值，高度为
$M=(9/13)^9(4/13)^4\approx3.3\times10^{-4}$，而证据是
$p(\mathcal D)=\int_0^1\theta^9(1-\theta)^4\,d\theta=9!\,4!/14!\approx1.0\times10^{-4}$，
给出接受率 $0.305$。把数据乘以十（90 次正面、40 次反面），接受率降到 $0.10$；乘以一百，它降到 $0.03$。因为后验宽度按 $1/\sqrt n$ 收缩而先验保持固定，接受率在一维按 $1/\sqrt n$ 衰减，在 $d$ 维按 $n^{-d/2}$ 衰减。用均匀先验的 100,000 次抽取做一次快速模拟，确认了这一计算。

```{.python .input #mdl-bayesian-computation-rejection-sampling}
N = 100_000
theta_coin = rng.random(N)                    # draws from the uniform prior
lik = theta_coin**9 * (1 - theta_coin)**4     # likelihood of 9 heads, 4 tails
M = (9 / 13)**9 * (4 / 13)**4                 # its maximum, at theta = 9/13
kept = theta_coin[rng.random(N) < lik / M]
print(f'acceptance {len(kept) / N:.3f}, mean {kept.mean():.3f}, '
      f'sd {kept.std():.3f}')
```

两个严重障碍限制了拒绝采样在实践中的使用。第一，我们必须知道一个有效的上界 $M$，而在简单模型之外这很少可得。第二，即便每个参数的观测数目固定，接受率也至少随维数 $d$ 指数衰减。

### 重要性权重（Importance Weights）

拒绝采样扔掉它生成的大部分抽取。与其用比值 $w=\widetilde p/q$ 去抛硬币并丢弃候选，我们可以保留每一次抽取，并用 $w$ 给它加权。要看这为何成立，把任何后验期望写成两个积分之比，并在两者内部乘以并除以 $q$：

$$
\begin{aligned}
\mathbb{E}_{p(\cdot\mid\mathcal D)}[h(\boldsymbol\theta)]
&=\frac{\int h\,\widetilde p\,d\boldsymbol\theta}{\int\widetilde p\,d\boldsymbol\theta}
=\frac{\int h\,\frac{\widetilde p}{q}\,q\,d\boldsymbol\theta}
      {\int\frac{\widetilde p}{q}\,q\,d\boldsymbol\theta} \\
&=\frac{\mathbb{E}_q[w(\boldsymbol\theta)h(\boldsymbol\theta)]}
     {\mathbb{E}_q[w(\boldsymbol\theta)]},
\qquad
w(\boldsymbol\theta)=\frac{\widetilde p(\boldsymbol\theta)}
                           {q(\boldsymbol\theta)}.
\end{aligned}
$$
:eqlabel:`eq_mdl-bayes-importance`

分母 $\mathbb{E}_q[w]$ 等于未知的证据
$p(\mathcal D)=\int\widetilde p$，而我们从不需要显式计算它，因为同一个归一化常数同时缩放分子与分母。
用抽取
$\boldsymbol\theta_1,\ldots,\boldsymbol\theta_N\sim q$ 上的样本平均替换这两个期望，得到
**自归一化重要性采样**（self-normalized importance sampling），
$\sum_sw_sh(\boldsymbol\theta_s)/\sum_sw_s$。由大数定律（law of large numbers），当 $N\to\infty$ 时这一比值收敛到精确的后验期望，尽管在有限的 $N$ 处它带有小的偏差（bias），因为它是两个随机平均之比。因为许多似然项的乘积在浮点里很快下溢，我们总是计算对数权重，并在取指数之前减去最大的对数权重，正如 log-sum-exp 技巧里那样。当 $q$ 是先验时，重要性权重（importance weight）退化为似然：每一次先验抽取按其解释观测数据的好坏加权。

### 有效样本量（The Effective Sample Size）

保留每一次抽取并不意味着每一次抽取同等有帮助。一份加权样本里若单次抽取几乎携带全部权重，无论 $N$ 多大，实际上只值一次抽取。为了量化这一点，我们从归一化权重
$\bar w_s=w_s/\sum_rw_r$ 定义**有效样本量**（effective sample size, ESS）：

$$
N_{\mathrm{eff}}=\frac{1}{\sum_{s=1}^N\bar w_s^2}.
$$
:eqlabel:`eq_mdl-bayes-is-ess`

当所有权重相等（$\bar w_s=1/N$）时，$N_{\mathrm{eff}}=N$；当一次抽取拿走全部权重时，$N_{\mathrm{eff}}=1$。粗略地说，有效样本量估计加权样本值多少次来自精确后验的独立抽取。不过正如我们很快会看到的，它仍可能以两种重要方式误导。

**命题。** *当 $N\to\infty$ 时，*

$$
\frac{N_{\mathrm{eff}}}{N}\to\frac{(\mathbb{E}_q[w])^2}{\mathbb{E}_q[w^2]}
=\frac{1}{1+\chi^2(p\,\|\,q)},
\qquad
\chi^2(p\,\|\,q)=\int\frac{p^2}{q}\,d\boldsymbol\theta-1,
$$
:eqlabel:`eq_mdl-bayes-ess-limit`

*其中 $p$ 是归一化后验。对同一个提议 $q$，这一极限有效性（efficiency）总是至少等于拒绝采样的接受率 $p(\mathcal D)/M$。*

**证明。** 把 :eqref:`eq_mdl-bayes-is-ess` 的分子与分母除以 $N^2$，得到
$N_{\mathrm{eff}}/N=(\frac1N\sum_sw_s)^2/(\frac1N\sum_sw_s^2)$，而大数定律适用于两个平均。代入 $w=p(\mathcal D)\,p/q$，
得到 $\mathbb{E}_q[w^2]=p(\mathcal D)^2\int p^2/q$ 以及
$\mathbb{E}_q[w]=p(\mathcal D)$，给出 $\chi^2$ 散度表达式。
最后，因为 $w\le M$，我们有 $\mathbb{E}_q[w^2]\le M\,\mathbb{E}_q[w]$，因此极限至少是 $\mathbb{E}_q[w]/M=p(\mathcal D)/M$。$\blacksquare$

因此有效样本量是 $q$ 与 $p$ 匹配得多近的一个经验度量。在大 $N$ 极限里，重要性采样（importance sampling）保留的有效抽取至少与拒绝采样接受的一样多，并且从不需要包络界 $M$。
回到以均匀先验为提议的硬币，
$\mathbb{E}_q[w^2]=\int_0^1\theta^{18}(1-\theta)^8\,d\theta$，这给出极限有效样本量比例 $0.42$，相比拒绝接受率 $0.305$。我们可以复用拒绝采样单元里完全相同的抽取，只是重新加权它们，而不是丢掉其中三分之二。

```{.python .input #mdl-bayesian-computation-the-effective-sample-size}
w = lik / lik.sum()                           # normalized weights
post_coin = w @ theta_coin
print(f'ESS fraction {1 / (w @ w) / N:.3f}, mean {post_coin:.3f}, '
      f'sd {np.sqrt(w @ (theta_coin - post_coin)**2):.3f}')
```

极限公式也暴露了一个尺度不当的提议可以失败得多尖锐。对标准差为 $s_p$ 的一维高斯目标，以及标准差为 $s_q=rs_p$ 的中心高斯提议，极限有效样本量比例是 $\sqrt{2r^2-1}/r^2$（练习
:exref:`ex_mdl-bayesian-computation-weight-ess`）。那条曲线在
$r=0.8$ 处等于 $0.83$，在 $r=1$ 时达到峰值 $1$，并温和下降到 $r=2$ 时的 $0.66$ 以及
$r=3$ 时的 $0.46$。然而对 $r\le1/\sqrt2$，它突然坍缩到零，因为 $\mathbb{E}_q[w^2]=\infty$。太窄的提议比太宽的提议失败得远为灾难性。

两个条件保证重要性恒等式
:eqref:`eq_mdl-bayes-importance` 成立：在
$\widetilde p(\boldsymbol\theta)>0$ 的每一处都有 $q(\boldsymbol\theta)>0$，并且 $\mathbb{E}_q|wh|<\infty$。要得到中心极限定理（central limit theorem），从而得到 $O(1/\sqrt N)$ 的误差条，我们还需要
$\mathbb{E}_q[w^2]$ 与 $\mathbb{E}_q[w^2h^2]$ 有限。即便那些条件成立，有限样本的有效样本量仍可能危险地乐观，如
:numref:`fig_mdl-prob-bayes-importance` 所示。

![用两种不同提议对一个双峰（bimodal）目标做重要性采样；茎线显示 24 次抽取的归一化权重。左：窄提议从不访问右侧众数，因此它的权重看起来几乎均匀（有效样本量 24 中的 23），尽管它的估计严重错误。右：更宽的提议覆盖两个众数；它的权重不那么均匀（有效样本量 24 中的 17），然而它的估计准确得多。有效样本量度量权重的不平等，而不是提议是否找到了全部后验质量。](../img/mdl-prob-bayes-importance.svg)
:label:`fig_mdl-prob-bayes-importance`

### 逻辑后验的提议（Proposals for the Logistic Posterior）

我们应当如何为我们的逻辑回归后验选择提议？让我们比较两个高斯：用 20,000 次抽取的先验，以及用 5,000 次抽取的拉普拉斯近似，记录有效样本量占抽取的比例、最大的归一化权重，以及估计的后验均值相对网格参照的误差，以后验标准差为单位测量。

```{.python .input #bayesian-computation-importance}
def gaussian_logpdf(samples, mean, cov):
    diff = samples - mean
    _, logdet = np.linalg.slogdet(cov)
    maha = np.einsum('ni,ij,nj->n', diff, np.linalg.inv(cov), diff)
    return -0.5 * (len(mean) * np.log(2 * np.pi) + logdet + maha)

def importance(log_target, mean, cov, N):
    """Self-normalized importance sampling from a Gaussian proposal."""
    samples = rng.multivariate_normal(mean, cov, N)
    log_w = log_target(samples) - gaussian_logpdf(samples, mean, cov)
    w = np.exp(log_w - log_w.max())
    w /= w.sum()
    return w @ samples, 1 / (w @ w), w.max()

for name, mean, cov, N in [('prior', np.zeros(2), prior_var * np.eye(2), 20000),
                           ('Laplace', theta_map, laplace_cov, 5000)]:
    estimate, ess, w_max = importance(log_joint, mean, cov, N)
    error = np.abs(estimate - post_mean) / post_sd
    print(f'{name:8s}: ESS {ess / N:.1%} of {N}, largest weight '
          f'{w_max:.4f}, error in sds {error.round(3)}')
```

用先验作为提议只给出抽取的大约 4% 的有效样本量，因为大多数先验样本落在似然可忽略的地方。用拉普拉斯高斯把提议对准后验，有效样本量急剧上升：通常抽取的 80% 到 90% 是有效的，尽管偶尔一次运行会低得多。
两种提议通常把后验均值估计到网格参照的百分之几个后验标准差之内，并且很少误差超过
$0.15$。

然而拉普拉斯提议藏着一个典型的有效样本量打印从不揭示的微妙缺陷。远离原点时，后验的尾巴由先验支配：沿任何射线 $\boldsymbol\theta=t\mathbf v$，对数似然至多在 $t$ 上线性衰减（练习
:exref:`ex_mdl-bayesian-computation-posterior-tails`），而对数先验按 $-t^2/(2\tau^2)$ 二次衰减。因此，对高斯提议
$\mathcal N(\mathbf m,\mathbf S)$，积分
$\mathbb{E}_q[w^2]=\int\widetilde p^2/q$ 在 $\mathbf S$ 的任一特征值落到 $\tau^2/2=2$ 以下时发散。这里拉普拉斯协方差的两个特征值（大约 $1.17$ 与 $0.05$）都远低于 $2$，因此重要性权重在*每一个*方向上都有无穷方差，而不只是沿一条细轴。

为什么我们 5,000 次抽取的运行看起来如此健康？因为权重爆炸的区域坐在许多个拉普拉斯标准差之外，因此大多数 5,000 次抽取的运行从不误入那里。然而在一百次运行里的少数几次，一次遥远的抽取会抓住总权重的巨大份额，有效样本量骤降。单次运行无法暴露这种不稳定性；只有重复运行或尾部分析才能。两种简单修复恢复有限的权重方差：用更重尾的 Student-$t$ 提议替换高斯（练习
:exref:`ex_mdl-bayesian-computation-posterior-tails`），或使用*防御混合*（defensive mixture），例如
$q=0.9\,\mathcal N(\boldsymbol\theta_{\mathrm{MAP}},\mathbf H^{-1})+0.1\,\text{prior}$。
因为混合密度总是至少是先验密度的十分之一，每个权重都被十倍似然从上界住，而似然从不超过
$1$。

重要性采样自动抵消未知的证据，但它仍要求一个覆盖整个后验的单一全局提议 $q$。在高维里，没有简单的全局分布能做到这一点。

## 马尔可夫链蒙特卡洛（Markov Chain Monte Carlo, MCMC）
:label:`sec_mdl-bayes-mcmc`

与其寻找一个覆盖整个后验的全局提议，我们可以通过局部移动探索参数空间，设计一次随机游走，使它按各区域的后验质量成比例地在那里停留。这样的游走是一条*马尔可夫链*（Markov chain）：它的下一状态只通过一条*转移规则*（transition rule）
$T(\boldsymbol\theta'\mid\boldsymbol\theta)$ 依赖当前状态，即从
$\boldsymbol\theta$ 走到 $\boldsymbol\theta'$ 的概率。若从 $\pi$ 抽取当前状态后下一状态仍按 $\pi$ 分布，则分布 $\pi$ 对该链是*平稳*（stationary）的：

$$
\sum_{\boldsymbol\theta}\pi(\boldsymbol\theta)\,
T(\boldsymbol\theta'\mid\boldsymbol\theta)=\pi(\boldsymbol\theta')
\quad\text{for every }\boldsymbol\theta',
$$
:eqlabel:`eq_mdl-bayes-stationary`

对连续参数，求和变成积分。我们的目标是构造一条简单的转移规则，使其平稳分布就是后验。

### Metropolis 规则（The Metropolis Rule）

Metropolis 算法从任何对称提议
$g(\boldsymbol\theta'\mid\boldsymbol\theta)=g(\boldsymbol\theta\mid\boldsymbol\theta')$
构造这样一条链，例如局部高斯步
$\boldsymbol\theta'=\boldsymbol\theta+\mathbf L\boldsymbol\epsilon$。从当前状态 $\boldsymbol\theta$，我们提议一个候选
$\boldsymbol\theta'\sim g(\cdot\mid\boldsymbol\theta)$。若候选有更高或相等的后验密度，
$\widetilde p(\boldsymbol\theta')\ge\widetilde p(\boldsymbol\theta)$，我们总是移到 $\boldsymbol\theta'$。若它走下坡，我们以概率 $\widetilde p(\boldsymbol\theta')/\widetilde p(\boldsymbol\theta)$ 接受它，否则留在 $\boldsymbol\theta$。关键在于，一次被拒绝的提议重复当前状态，而那次重复算作链的下一状态（:numref:`fig_mdl-prob-bayes-metropolis`）。

![后验等高线上的一次 Metropolis 随机游走。从起始方块出发，每一步提议一次局部移动：上坡移动总是被接受（路径），下坡移动按概率被接受，而被拒绝的提议（叉号）让链再停留一步。长期来看，在任何区域停留的时间比例匹配它的后验质量。](../img/mdl-prob-bayes-metropolis.svg)
:label:`fig_mdl-prob-bayes-metropolis`

Hastings :cite:`Hastings.1970` 通过把密度比乘上一个修正因子，
$g(\boldsymbol\theta\mid\boldsymbol\theta')/g(\boldsymbol\theta'\mid\boldsymbol\theta)$，
把规则推广到非对称提议，该因子补偿提议中的任何方向偏差。候选随后以概率

$$
\alpha(\boldsymbol\theta,\boldsymbol\theta')
=\min\!\left(1,
\frac{\widetilde p(\boldsymbol\theta')\,
      g(\boldsymbol\theta\mid\boldsymbol\theta')}
     {\widetilde p(\boldsymbol\theta)\,
      g(\boldsymbol\theta'\mid\boldsymbol\theta)}\right).
$$
:eqlabel:`eq_mdl-bayes-mh`

被接受。朝向提议很少访问的状态的移动更容易被接受，而当 $g$ 对称时修正因子等于 $1$。再一次，未知的证据在 $\widetilde p$ 值之比里抵消。

最小可能的链说明为什么计数拒绝是必不可少的。
考虑两个状态，目标分布 $\pi=(\tfrac14,\tfrac34)$，以及一个总是建议*另一个*状态的对称提议。从状态 $1$ 出发，目标比是 $3$，因此链总是跳到状态 $2$。从状态 $2$ 出发，比是 $\tfrac13$，因此它以概率 $\tfrac13$ 跳到状态 $1$，并以概率 $\tfrac23$ 留在状态 $2$。把转移矩阵写成以当前状态为行，我们可以直接核对平稳性（stationarity）：

$$
\mathbf T=\begin{pmatrix}0&1\\\tfrac13&\tfrac23\end{pmatrix},
\qquad
\left(\tfrac14,\,\tfrac34\right)\mathbf T
=\left(\tfrac34\cdot\tfrac13,\;\tfrac14+\tfrac34\cdot\tfrac23\right)
=\left(\tfrac14,\,\tfrac34\right).
$$

如果我们丢掉拒绝、只记录被接受的移动，序列就会简单地交替 $2, 1, 2, 1$，得到 $(\tfrac12,\tfrac12)$ 而不是
$(\tfrac14,\tfrac34)$。正是拒绝之后对状态 $2$ 的重复访问，给了状态 $2$ 它应有的权重
（:numref:`fig_mdl-prob-bayes-two-state`）。

![目标为 $\pi=(1/4,3/4)$ 的两状态 Metropolis 链。从状态 1 到状态 2 的概率流是 $\frac14\cdot1$，回流是 $\frac34\cdot\frac13$；两者都等于 $1/4$，因此占用 $(1/4,3/4)$ 在每一步都被保持。自环表示从状态 2 出发的被拒绝移动；只记录被接受的移动会得到 $(1/2,1/2)$。](../img/mdl-prob-bayes-two-state.svg)
:label:`fig_mdl-prob-bayes-two-state`

### 细致平衡与平稳性（Detailed Balance and Stationarity）

:numref:`fig_mdl-prob-bayes-two-state` 捕捉了 Metropolis–Hastings 背后的核心机制：在一步里，从状态 $1$ 流向状态 $2$ 的概率质量（probability mass）等于流回来的概率质量，因此两个状态都不获得也不失去概率。当这种成对平衡对每一对状态都成立时，目标分布保证是平稳的。如果你从本节只记住一条理论结果，就记住这一条。

**命题。** *若一条转移规则满足*细致平衡*（detailed balance），*

$$
\pi(\boldsymbol\theta)\,T(\boldsymbol\theta'\mid\boldsymbol\theta)
=\pi(\boldsymbol\theta')\,T(\boldsymbol\theta\mid\boldsymbol\theta')
\quad\text{for all }\boldsymbol\theta,\boldsymbol\theta',
$$
:eqlabel:`eq_mdl-bayes-detailed-balance`

*则 $\pi$ 对该链是平稳的。此外，Metropolis–Hastings 链在 $\pi\propto\widetilde p$ 下满足细致平衡。*

**证明。** 把 :eqref:`eq_mdl-bayes-detailed-balance` 的两边对
$\boldsymbol\theta$ 求和，得到
:eqref:`eq_mdl-bayes-stationary` 的左端，而右端简化为
$\pi(\boldsymbol\theta')\sum_{\boldsymbol\theta}T(\boldsymbol\theta\mid\boldsymbol\theta')=\pi(\boldsymbol\theta')$，
因为从 $\boldsymbol\theta'$ 出发的转移概率之和为 $1$。对第二条断言，当
$\boldsymbol\theta'=\boldsymbol\theta$ 时细致平衡自动成立。当
$\boldsymbol\theta'\ne\boldsymbol\theta$ 时，一次移动发生当且仅当
$\boldsymbol\theta'$ 被提议并被接受，因此

$$
\begin{aligned}
\pi(\boldsymbol\theta)\,T(\boldsymbol\theta'\mid\boldsymbol\theta)
&=\pi(\boldsymbol\theta)\,g(\boldsymbol\theta'\mid\boldsymbol\theta)\,
\alpha(\boldsymbol\theta,\boldsymbol\theta') \\
&=\min\big\{\pi(\boldsymbol\theta)\,g(\boldsymbol\theta'\mid\boldsymbol\theta),\;
\pi(\boldsymbol\theta')\,g(\boldsymbol\theta\mid\boldsymbol\theta')\big\},
\end{aligned}
$$

它在 $\boldsymbol\theta$ 与 $\boldsymbol\theta'$ 上显然对称。
因为 $\pi$ 的归一化常数在 $\alpha$ 内部抵消，我们可以用 $\widetilde p$ 替换 $\pi$。$\blacksquare$

关键的代数步骤是把 $\pi g$ 拉进最小值，这使对称性一目了然。在连续状态空间上，被拒绝移动的点质量需要稍加小心（练习
:exref:`ex_mdl-bayesian-computation-mh-acceptance`）。

仅有平稳性并不保证链从任意起点收敛到 $\pi$。链还必须能够到达每一个具有正后验质量的区域，并且不得在区域之间确定性地循环。在这两条温和条件下，链在任何区域停留的长期时间比例收敛到它的后验概率。

实现 Metropolis 只需几行。下面我们用拉普拉斯协方差的 Cholesky 因子（Cholesky factor）
$\mathbf L\mathbf L^\top=\mathbf H^{-1}$ 来塑造高斯提议。

```{.python .input #bayesian-computation-metropolis}
def metropolis(log_target, start, proposal_chol, n_steps):
    current = np.array(start, dtype=float)
    current_logp = log_target(current)
    states, accepted = np.empty((n_steps, len(current))), 0
    for t in range(n_steps):
        proposal = current + proposal_chol @ rng.standard_normal(len(current))
        proposal_logp = log_target(proposal)
        if np.log(rng.random()) < proposal_logp - current_logp:   # accept
            current, current_logp = proposal, proposal_logp
            accepted += 1
        states[t] = current            # a rejection repeats the state
    return states, accepted / n_steps
```

我们从过度分散（over-dispersed）的起点启动四条各 12,000 步的独立链，这些起点散布得比拉普拉斯高斯宽一倍，
$\boldsymbol\theta_{\mathrm{MAP}}+2\mathbf L\boldsymbol\epsilon$，提议步长为 $1.1\,\mathbf L\boldsymbol\epsilon$。因为早期状态仍记得每条链从何处开始，我们在计算平均之前丢掉每条链的前 2,000 次迭代，即*预热*（warm-up）期。

```{.python .input #mdl-bayesian-computation-detailed-balance-and-stationarity-1}
def run_chains(scale, n_chains=4, n_steps=12000, warmup=2000):
    L = np.linalg.cholesky(laplace_cov)
    chains, rates = [], []
    for _ in range(n_chains):
        start = theta_map + 2 * L @ rng.standard_normal(2)  # over-dispersed
        states, rate = metropolis(log_joint, start, scale * L, n_steps)
        chains.append(states[warmup:])
        rates.append(rate)
    return np.array(chains), np.array(rates)

chains, rates = run_chains(1.1)
print('acceptance rates:', rates.round(3))
```

每条链上大约一半的提议被接受。记住，决定平稳分布的是 Metropolis 接受规则，而不是高斯提议，因此形状不当的提议只会拖慢链，而不会引入偏差。

### 马尔可夫链混合的诊断（Diagnostics for Markov Chain Mixing）
:label:`subsec_mdl-bayes-mcmc-diagnostics`

与独立样本不同，马尔可夫链里连续的状态是相关的，并且每条链从我们初始化它的地方开始。在信任从一条链算出的任何平均之前，我们提出三个诊断问题，并用一个具体度量回答每一个。

*链是否已经忘记起点，并收敛到同一分布？* 视觉上，每条链的轨迹图（trace plot）暴露卡住或漂移，而 $\widehat R$ 量化链之间的分歧。给定多条各有 $N$ 个状态的链，令 $W$ 表示平均链内方差，$B$ 表示链均值方差的 $N$ 倍。则

$$
\widehat R^2=\frac{\frac{N-1}{N}W+\frac1NB}{W}.
$$
:eqlabel:`eq_mdl-bayes-split-rhat`

分子估计总的后验方差，并在链仍然分开时倾向于高估它，而 $W$ 在每条链只探索了后验的一块时低估它。因此 $\widehat R$ 比较两个方差估计，并在链混合（mixing）到一起时趋近 $1$。实践中，我们先把每条链分成两半来计算**分裂 $\widehat R$**（split $\widehat R$），这样即便单条漂移的链也会登记为两条彼此分歧的链。在信任输出之前，停留在离 $1$ 不超过 $0.01$ 是必要的，尽管单靠它从不够：全都错过同一个遥远众数的链会愉快地彼此同意。

*这些相关状态实际上值多少次独立抽取？* 令
$\rho_k$ 为相隔 $k$ 步的状态之间的自相关（autocorrelation）。积分自相关时间（integrated autocorrelation time） $\kappa=1+2\sum_{k\ge1}\rho_k$ 计数多少步链携带与一次独立抽取相同的信息。因此，
$c$ 条各有 $N$ 个状态的链给出有效样本量
$N_{\mathrm{eff}}=cN/\kappa$，其含义与符号与重要性采样里相同。

序列相关最简单的模型是一阶自回归过程（first-order autoregressive process, AR(1)），由 $x_t=\phi x_{t-1}+\varepsilon_t$ 给出，噪声 $\varepsilon_t$ 独立且 $|\phi|<1$：每一步链保留其先前值的一个比例
$\phi$。它的滞后 $k$ 自相关是 $\rho_k=\phi^k$，
这给出

$$
\kappa=1+2\sum_{k\ge1}\phi^k=\frac{1+\phi}{1-\phi}.
$$

在 $\phi=0.9$ 时，我们得到 $\kappa=19$，意味着 10,000 个状态只值大约
530 次独立抽取；在 $\phi=0.99$ 时，$\kappa=199$，只留下勉强 50
次独立抽取。

因为在非常大的滞后处估计的自相关被噪声支配，我们的实现把它们分成连续对 $\rho_{2k}+\rho_{2k+1}$，并在第一对负值处截断求和。生产级推断软件包进一步细化这两项诊断，使用秩归一化的 $\widehat R$，以及分布主体与尾巴各自的有效样本量。

*我们估计的后验均值有多准？* 由马尔可夫链中心极限定理，估计的后验均值的**蒙特卡洛标准误**（Monte Carlo standard error, MCSE）是后验标准差除以
$\sqrt{N_{\mathrm{eff}}}$。

```{.python .input #bayesian-computation-mcmc-diagnostics}
def split_rhat(chains):
    """Split R-hat per coordinate; chains has shape (c, N, d)."""
    half = chains.shape[1] // 2
    halves = np.concatenate([chains[:, :half], chains[:, half:2 * half]])
    W = halves.var(axis=1, ddof=1).mean(axis=0)
    B = half * halves.mean(axis=1).var(axis=0, ddof=1)
    return np.sqrt(((half - 1) / half * W + B / half) / W)

def autocorrelation(x):
    """rho_k of one sequence for k = 0, ..., N - 1, by FFT."""
    x = x - x.mean()
    f = np.fft.rfft(x, n=2 * len(x))
    acov = np.fft.irfft(f * np.conj(f))[:len(x)]
    return acov / acov[0]

def chain_ess(chains):
    """c N / kappa per coordinate, summing rho in pairs (Geyer)."""
    c, N, d = chains.shape
    ess = np.empty(d)
    for j in range(d):
        rho = np.mean([autocorrelation(chain[:, j]) for chain in chains],
                      axis=0)
        pairs = rho[:N - 1:2] + rho[1:N:2]        # rho_2k + rho_2k+1
        negative = np.flatnonzero(pairs < 0)
        n_pairs = negative[0] if len(negative) else len(pairs)
        ess[j] = c * N / (-1 + 2 * pairs[:n_pairs].sum())
    return ess
```

让我们把这些诊断付诸检验。如果我们的误差条是校准的（calibrated），四条链的 MCMC 均值应当落在精确网格均值的大约一个蒙特卡洛标准误之内。我们也核对斜率的测得自相关时间 $\kappa$ 与在滞后 1 自相关
$\rho_1$ 处求值的 AR(1) 公式有多接近。

```{.python .input #mdl-bayesian-computation-diagnostics-for-markov-chain-mixing-1}
flat = chains.reshape(-1, 2)
ess = chain_ess(chains)
mcmc_mean, mcmc_sd = flat.mean(axis=0), flat.std(axis=0, ddof=1)
mcse = mcmc_sd / np.sqrt(ess)
rho1 = np.mean([autocorrelation(chain[:, 1])[1] for chain in chains])
print('split R-hat       :', split_rhat(chains).round(3))
print('ESS               :', ess.round().astype(int), 'of', len(flat))
print('(MCMC - grid)/MCSE:', ((mcmc_mean - post_mean) / mcse).round(1))
print(f'slope: rho_1 {rho1:.2f}, AR(1) kappa {(1 + rho1) / (1 - rho1):.1f},'
      f' measured kappa {len(flat) / ess[1]:.1f}')
```

斜率在预热之后前 600 次迭代的轨迹图补全我们的诊断核对。

```{.python .input #mdl-bayesian-computation-diagnostics-for-markov-chain-mixing-2}
d2l.plot(np.arange(600), [chain[:600, 1] for chain in chains],
         xlabel='iteration', ylabel='slope', figsize=(6, 2.5))
```

诊断看起来干净：分裂 $\widehat R$ 落在离 $1$ 不超过 $0.01$，四条轨迹图紧密交错。有效样本量大约是保留的 40,000 个状态的十分之一，给出 $\kappa\approx10$，正好与由滞后 1 自相关 $\rho_1\approx0.8$ 得到的 AR(1) 预测一致。最令人放心的是，MCMC 均值与精确网格均值相差大约一个蒙特卡洛标准误，验证我们的不确定性估计确实匹配真实的估计误差。

### 提议尺度与混合失败（Proposal Scale and Mixing Failures）

接受率是 Metropolis 运行里最容易打印的数字，然而单靠它告诉我们的很少。让我们用提议尺度 $0.05$ 与 $10$ 而不是 $1.1$ 重跑四条链。在看数字之前，先停下来猜两个极端中哪一个产生更少的有效抽取。

```{.python .input #mdl-bayesian-computation-proposal-scale-and-mixing-failures}
for scale in [0.05, 10]:
    bad_chains, bad_rates = run_chains(scale)
    print(f'scale {scale:5}: acceptance {bad_rates.mean():.3f}, max R-hat '
          f'{split_rhat(bad_chains).max():.2f}, '
          f'min ESS {chain_ess(bad_chains).min():.0f}')
```

用微小步长（尺度 $0.05$）时，大约 97% 的提议被接受，然而
$\widehat R$ 升到远高于 $1.01$，并且 40,000 次迭代只产生几十次有效抽取，因为每一步几乎不动。用巨大步长（尺度
$10$）时，只有大约 2% 的提议被接受，链长时间卡住重复状态，尽管它仍达到几百次有效抽取。最优步长舒适地落在这两个极端之间（练习 :exref:`ex_mdl-bayesian-computation-proposal-scale`）。更根本地，盲目的随机游走上坡只靠运气，而由 $\log\widetilde p$ 的梯度引导的提议按设计向上漂移。
这样的梯度知情移动来自 Langevin 动力学（Langevin dynamics）
（:numref:`sec_mdl-langevin-sampling`），它们的 Metropolis 调整版本在练习 :exref:`ex_mdl-bayesian-computation-mala` 中展开。

## 变分推断（Variational Inference）
:label:`sec_mdl-bayes-approximations`

采样方法每次重新估计每一个后验期望，并且总是携带蒙特卡洛（Monte Carlo）噪声。*变分推断*（variational inference）走一条根本不同的路，把积分变成优化。我们选择一族由变分参数 $\psi$ 索引的可处理分布 $q_\psi$，优化
$\psi$ 使 $q_\psi$ 尽可能接近地近似后验，然后在 $q_\psi$ 下用闭式或快速独立采样计算期望。

### 证据下界（The Evidence Lower Bound）

要优化 $q_\psi$，我们需要一个度量与后验接近程度、却不要求未知归一化常数 $p(\mathcal D)$ 的目标。幸运的是，我们已经在
:numref:`sec_mdl-latent-em-elbo` 里推导过这样一个目标，那里潜变量（latent variable）上的近似分布 $q$ 给出对数证据的一个下界，其间隙是一个 KL 散度（KL divergence）。把参数向量
$\boldsymbol\theta$ 当作潜变量、把数据集 $\mathcal D$ 当作观测，得到完全相同的恒等式：

$$
\log p(\mathcal D)
=\underbrace{\mathbb{E}_{q_\psi}\big[\log p(\mathcal D,\boldsymbol\theta)
-\log q_\psi(\boldsymbol\theta)\big]}_{\mathcal L(\psi)}
+D_{\textrm{KL}}\big(q_\psi\,\|\,p(\cdot\mid\mathcal D)\big).
$$
:eqlabel:`eq_mdl-bayes-elbo-gap`

因为 KL 散度总是非负的，$\mathcal L(\psi)$ 是 $q_\psi$ 的**证据下界**（evidence lower bound, ELBO），

$$
\mathcal L(\psi)
=\mathbb{E}_{q_\psi}
 [\log p(\mathcal D,\boldsymbol\theta)-\log q_\psi(\boldsymbol\theta)]
\le\log p(\mathcal D).
$$
:eqlabel:`eq_mdl-bayes-vi-elbo`

因为 :eqref:`eq_mdl-bayes-elbo-gap` 右端的两项之和是固定常数 $\log p(\mathcal D)$，
$\mathcal L(\psi)$ 每增加一个单位，
$D_{\textrm{KL}}(q_\psi\,\|\,p(\cdot\mid\mathcal D))$ 就恰好减少一个单位。
因此在 $\psi$ 上最大化 ELBO 等价于最小化 KL 散度，未知的证据作为加性常数掉出。期望内部的每一项都可以逐点求值，而期望本身可以用 $q_\psi$ 的抽取容易地估计。

### KL 散度的方向（The Direction of the KL Divergence）

注意 :eqref:`eq_mdl-bayes-elbo-gap` 里自变量的次序：变分推断最小化 $D_{\textrm{KL}}(q\|p)=\int q\log(q/p)$，即*反向* KL 散度，$q$ 在第一个位置。因为它的被积函数在
$q>0$ 而 $p\approx0$ 的每一处都爆炸，反向 KL 严厉惩罚 $q$ 把质量放在后验没有质量的地方。结果，$q$ 从低密度区域收缩，并倾向于锁在单个众数上：反向 KL 是*寻峰*（mode-seeking）的。相比之下，*正向*散度 $D_{\textrm{KL}}(p\|q)=\int p\log(p/q)$
惩罚 $p>0$ 而 $q\approx0$ 的区域，迫使 $q$ 伸展覆盖后验的全部质量：正向 KL 是*覆盖质量*（mass-covering）的。对高斯族，最小化正向 KL 只是匹配后验的精确均值与协方差，但计算它需要在难以处理的后验 $p$ 下的期望，而反向 KL 只需要 $q$ 下的期望。
:numref:`fig_mdl-prob-bayes-kl-modes` 在一个双峰目标上对照这两种行为。

![KL 散度的方向决定一个过于简单的近似如何失败。在双峰目标上，变分推断找到的反向 KL 高斯锁在单个众数上并低估不确定性，而正向 KL 高斯覆盖两个众数，并把峰值放在它们之间的低密度谷里。](../img/mdl-prob-bayes-kl-modes.svg)
:label:`fig_mdl-prob-bayes-kl-modes`

### 平均场高斯拟合（A Mean-Field Gaussian Fit）

最简单的变分族是*平均场*（mean-field）高斯
$q=\mathcal N(\mathbf m,\operatorname{diag}(\mathbf s^2))$，它把参数建模为独立的。要计算 ELBO 关于
$\mathbf m$ 与 $\log\mathbf s$ 的梯度，我们把一次抽取重参数化（reparameterization）为
$\boldsymbol\theta=\mathbf m+\mathbf s\odot\boldsymbol\epsilon$，其中
$\boldsymbol\epsilon\sim\mathcal N(\mathbf 0,\mathbf I)$。因为噪声分布不依赖变分参数，我们可以把梯度移进期望
（:numref:`subsec_mdl-stochastic-gradient-estimators`）。熵（entropy）
$-\mathbb{E}_q[\log q]$ 直到一个加性常数等于 $\sum_j\log s_j$，
给出无偏（unbiased）的梯度公式

$$
\nabla_{\mathbf m}\mathcal L
=\mathbb{E}[\nabla_{\boldsymbol\theta}\log p(\mathcal D,\boldsymbol\theta)],
\qquad
\nabla_{\log\mathbf s}\mathcal L
=\mathbb{E}[\nabla_{\boldsymbol\theta}\log p(\mathcal D,\boldsymbol\theta)
 \odot\mathbf s\odot\boldsymbol\epsilon]+\mathbf1,
$$
:eqlabel:`eq_mdl-bayes-vi-gradients`

其中 $\mathbf 1$ 来自对熵 $\sum_j\log s_j$ 关于 $\log\mathbf s$ 求导。第一个梯度平均把均值向上坡移动；第二个把 $q$ 扩张，直到熵的向外推力与后验的向下曲率平衡。在对我们的逻辑后验运行优化器（optimizer）之前，我们可以通过精确求解高斯目标情形来预测会发生什么。

**命题。** *对精度矩阵（precision matrix）为
$\boldsymbol\Lambda$ 的高斯目标
$p=\mathcal N(\boldsymbol\mu,\boldsymbol\Lambda^{-1})$，最小化
$D_{\textrm{KL}}(q\|p)$ 的平均场高斯具有均值 $\boldsymbol\mu$ 与方差
$s_j^2=1/\Lambda_{jj}$，即目标的*条件*方差。在相关系数为 $\rho$ 的二维里，每个 $s_j$ 是真实边缘标准差的 $\sqrt{1-\rho^2}$ 倍。*

**证明。** 丢掉与 $q$ 无关的常数，
$D_{\textrm{KL}}(q\|p)=-\sum_j\log s_j+\tfrac12\mathbb{E}_q[(\boldsymbol\theta-\boldsymbol\mu)^\top\boldsymbol\Lambda(\boldsymbol\theta-\boldsymbol\mu)]$。
因为在 $q$ 下坐标独立，均值为 $m_j$、方差为 $s_j^2$，涨落里的所有交叉项在期望中消失，留下
$\sum_j\Lambda_{jj}s_j^2+(\mathbf m-\boldsymbol\mu)^\top\boldsymbol\Lambda(\mathbf m-\boldsymbol\mu)$。
因为 $\boldsymbol\Lambda$ 正定，$\mathbf m$ 的二次型在 $\mathbf m=\boldsymbol\mu$ 处被最小化。把关于
$s_j$ 的导数设为零，$-1/s_j+\Lambda_{jj}s_j=0$，给出 $s_j^2=1/\Lambda_{jj}$。
对 $d=2$，求 $2\times2$ 协方差矩阵的逆得到
$1/\Lambda_{jj}=\sigma_j^2(1-\rho^2)$，其中 $\sigma_j$ 是边缘标准差。$\blacksquare$

对角高斯不能旋转它的轴去对齐一个相关的后验，并且在反向 KL 下，它为溢进低密度角落付出陡峭的代价。因此它收缩到穿过后验的一条条件切片的宽度，而不是完整的边缘宽度
（:numref:`fig_mdl-prob-bayes-mean-field`）。注意，这种收缩特别是把因子分解族与反向 KL 结合起来的后果：用完全相同的 ELBO 目标拟合到高斯目标的满协方差高斯，会无误差地恢复它。在我们的逻辑回归例子里，
$\rho=-0.86$，因此命题预测平均场标准差将大约是真实边缘标准差的 $\sqrt{1-0.86^2}=0.51$ 倍，大约一半宽。

![拟合到标准差为 $(1,0.5)$、相关系数 $\rho=-0.85$ 的相关高斯后验的对角高斯，显示为 2 倍标准差椭圆。因为因子分解族不能倾斜，反向 KL（橙色）收缩到条件宽度，即边缘标准差的 $\sqrt{1-\rho^2}\approx0.53$ 倍，而正向 KL（绿色）保持边缘宽度，同时溢进低密度区域。](../img/mdl-prob-bayes-mean-field.svg)
:label:`fig_mdl-prob-bayes-mean-field`

让我们数值地核对这一预测。我们在拉普拉斯近似处初始化，并用
:eqref:`eq_mdl-bayes-vi-gradients` 运行 3,000 次随机梯度上升，每步 256 次重参数化抽取，学习率（learning rate）按 $1/\sqrt t$ 衰减。对最后 1,000 次迭代取平均平滑掉优化噪声，让我们用网格相关系数 $\rho$，把拟合的标准差直接与命题的预测比较。

```{.python .input #bayesian-computation-variational}
m_vi, log_s_vi = theta_map.copy(), np.log(laplace_sd)
m_avg, log_s_avg = np.zeros(2), np.zeros(2)
n_steps, n_avg = 3000, 1000
for t in range(1, n_steps + 1):
    eps = rng.standard_normal((256, 2))
    s_vi = np.exp(log_s_vi)
    g = grad_log_joint(m_vi + s_vi * eps)        # at theta = m + s * eps
    lr = 0.05 / np.sqrt(t)
    m_vi += lr * g.mean(axis=0)
    log_s_vi += lr * ((g * eps * s_vi).mean(axis=0) + 1)
    if t > n_steps - n_avg:                      # average the last iterates
        m_avg += m_vi / n_avg
        log_s_avg += log_s_vi / n_avg
s_avg = np.exp(log_s_avg)
print('             mean             sd')
print('grid      ', post_mean.round(3), post_sd.round(3))
print('Laplace   ', theta_map.round(3), laplace_sd.round(3))
print('mean-field', m_avg.round(3), s_avg.round(3))
print('predicted sd, grid sd * sqrt(1 - rho^2):',
      (post_sd * np.sqrt(1 - post_rho**2)).round(3))
```

平均场均值落在网格均值的大约十分之一个后验标准差之内，而它的标准差收缩到真实宽度的大约一半，与我们的解析预测（$0.54$ 与 $0.25$）吻合到
$2\%$ 以内。优化器已经干净地收敛，因此剩下的差异完全来自限制性的变分族。更丰富的族，例如满协方差高斯、混合或归一化流（normalizing flows），以更高的计算代价填上那个缺口。记住，收敛的 ELBO 只确认优化已经*在所选族内部*结束；单靠它从不证明该族确实拟合后验。

## 方法比较（Comparison of the Methods）
:label:`sec_mdl-bayes-decision-map`

我们现在有对同一个精确后验的四种不同近似。一张图把它们并排放在斜率 $\theta_1$ 的边缘密度上：精确网格曲线、拉普拉斯与平均场高斯，以及 Metropolis 样本的直方图（histogram）。

```{.python .input #bayesian-computation-comparison-plot}
def gauss_pdf(t, mean, sd):
    return np.exp(-0.5 * ((t - mean) / sd)**2) / (sd * np.sqrt(2 * np.pi))

b1 = grid_axes[1]
exact = grid_weight.reshape(m, m).sum(axis=0) / (b1[1] - b1[0])
hist, edges = np.histogram(flat[:, 1], bins=60, density=True)
d2l.plot([b1, b1, b1, (edges[:-1] + edges[1:]) / 2],
         [exact, gauss_pdf(b1, theta_map[1], laplace_sd[1]),
          gauss_pdf(b1, m_avg[1], s_avg[1]), hist],
         xlabel='slope', ylabel='density', figsize=(5, 3),
         xlim=(post_mean[1] - 4 * post_sd[1], post_mean[1] + 4 * post_sd[1]),
         legend=['grid (exact)', 'Laplace', 'mean-field', 'Metropolis'])
```

Metropolis 直方图忠实地跟踪精确后验，包括偏度在内。拉普拉斯曲线以众数为中心，坐在真实均值左侧，并且略窄。平均场高斯大约是精确边缘的一半宽，并且按构造报告相关系数为零，对照真实的 $\rho=-0.86$。

| 方法 | 表示 | 主要诊断 | 特征性失败 |
|----|----|----|----|
| 网格 | 格点上的加权点 | 网格边缘处的质量 | 维数 $d$ 里代价 $m^d$ |
| 拉普拉斯 | 众数处的一个高斯 | 与样本比较 | 偏度、尾巴、边界、其他众数 |
| 拒绝采样 | 独立的精确抽取 | 接受率 | 接受率按 $n^{-d/2}$ 下降；需要界 $M$ |
| 重要性采样 | 独立的加权抽取 | 权重有效样本量、最大权重、重跑 | 轻尾或放错位置的提议 |
| MCMC | 相关的后验抽取 | 轨迹、分裂 $\widehat R$、有效样本量、蒙特卡洛标准误 | 混合慢、未访问的众数 |
| 变分推断 | 一族中优化出的成员 | 与样本比较 | 族太窄；因子分解的 $q$ 太自信 |

实践中你应当伸手去拿哪一种方法？只有少数几个参数时，用网格。对光滑、单峰（unimodal）的后验，拉普拉斯近似给出快速的第一答案和一个强的起始提议。当一个期望需要可信的误差条时，转向 MCMC 并配上它的三项诊断。变分推断在后验近似必须坐在更大的优化循环内部时发光，只要你记住因子分解族低估不确定性。因为两种高斯近似都不提供自足的精度核对，只要可行，两者都应当对照采样器验证。

关于尺度，值得坦白：这四种方法没有一种能干净地扩展到大型神经网络的完整参数后验。重要性权重随维数增长而坍缩，随机游走 MCMC 每次独立抽取需要越来越多的步数，完整海森矩阵有 $d^2$ 个元素，而平均场 $q$ 按我们刚刚推导的相关因子低估不确定性。更糟的是，神经网络的架构对称性为隐藏单元的每一次置换与符号翻转复制每一个后验众数（练习 :exref:`ex_mdl-bayesian-computation-two-modes`）。

对大型网络，对本节开篇那个问题最广泛使用的答案，比四种方法中的任何一种都更简单。我们从不同的随机初始化把同一网络训练若干次，并平均预测概率。这样一个*深度集成*（deep ensemble）
:cite:`Lakshminarayanan.Pritzel.Blundell.2017` 是后验预测 :eqref:`eq_mdl-bayes-predictive` 的一个粗糙蒙特卡洛估计，其中少数几个独立训练的网络充当后验抽取。每次运行落在不同的众数，因此平均跨越若干众数，这是单个拉普拉斯或平均场拟合做不到的。在成员彼此分歧的地方，通常远离训练数据，平均预测变得不那么自信。然而这些成员并不是后验样本，也没有任何东西保证它们应当被同等加权。它们的误差也是相关的，因此增加成员只在某一点之前有帮助：当成对相关系数为 $\rho$ 时，平均的方差从不落到单个成员方差的比例 $\rho$ 以下（:numref:`sec_mdl-joint-distributions` 中的练习
:exref:`ex_mdl-random-variables-using-textrmvar-x-y`）。

本节的核心想法仍然在深度学习里凡是分布只知道到归一化常数为止的地方再次出现。证据下界训练变分自编码器（variational autoencoders） :cite:`Kingma.Welling.2014`
（:numref:`sec_diffusion-latent`），那里编码器网络输出 $q$，也训练离散扩散模型（:numref:`sec_diffusion-discrete`）。重要性权重与有效样本量让策略梯度方法复用过去的轨迹（:numref:`sec_ppo`）。而梯度引导的提议，剥去它们的接受–拒绝步骤，变成驱动基于得分的生成模型的 Langevin 采样器（:numref:`sec_diffusion-denoising`）。最后，每一种采样方法都返回对有限多次抽取的经验平均；下一节问的是，当抽取独立时，这样的有限样本平均围绕它们的期望集中得多紧。

## 小结

把模型训练到单一参数向量，把那个点估计当作已知且确定的。远离训练数据时，说得通的参数向量可以按数量级分歧，而在后验预测里对它们做平均，可以把稀有事件概率移动若干倍。计算那个平均需要对一个只知道到归一化常数为止的后验做积分。本节四种方法都通过只使用常数在其中抵消的比值或差，来绕开未知常数：众数处的局部曲率（拉普拉斯）、密度比 $\widetilde p/q$（拒绝采样与重要性采样）、接受比
$\widetilde p(\boldsymbol\theta')/\widetilde p(\boldsymbol\theta)$
（Metropolis–Hastings），以及一个与反向 KL 散度相差一个常数的优化目标（变分推断）。采样器带来内置诊断（重要性采样的权重有效样本量，以及 MCMC 的分裂 $\widehat R$、自相关时间 $\kappa$ 与蒙特卡洛标准误），而高斯近似必须对照样本核对。尽管完整的贝叶斯推断对大型神经网络仍然难以处理，证据下界、重要性权重与 Langevin 动力学会在全书凡是我们处理未归一化分布时返回。

## 练习

1. **Metropolis–Hastings 接受。** 接受概率
   :eqref:`eq_mdl-bayes-mh` 把任何提议变成一条以该后验为目标的链。
    1. 在连续状态空间上，转移核（transition kernel）有密度部分
       $g(\boldsymbol\theta'\mid\boldsymbol\theta)\alpha(\boldsymbol\theta,\boldsymbol\theta')$
       以及当前状态 $\boldsymbol\theta$ 处质量为
       $r(\boldsymbol\theta)=1-\int g(\boldsymbol\theta'\mid\boldsymbol\theta)\alpha(\boldsymbol\theta,\boldsymbol\theta')\,d\boldsymbol\theta'$
       的原子（atom），即一次拒绝的概率。证明后验是平稳的，并把原子计入。*提示：* 一步之后，原子对 $\boldsymbol\theta'$ 处的密度贡献
       $\pi(\boldsymbol\theta')r(\boldsymbol\theta')$。
    1. 独立采样器提议 $\boldsymbol\theta'\sim q$，
       与当前状态无关。证明它的接受概率是
       $\min(1,w(\boldsymbol\theta')/w(\boldsymbol\theta))$，其中
       $w$ 是 :eqref:`eq_mdl-bayes-importance` 的重要性权重。链在到达一个权重远大于典型提议权重的状态之后会做什么？
    1. Barker 规则以概率
       $\widetilde p(\boldsymbol\theta')/(\widetilde
       p(\boldsymbol\theta)+\widetilde p(\boldsymbol\theta'))$ 接受对称提议。证明它满足细致平衡。写出它对正文两状态链的转移矩阵，并证明 Metropolis 链从两个状态都移动得更频繁。对两状态链，状态的任何函数的自相关是 $\rho_k=\lambda^k$，其中 $\lambda$ 是转移矩阵的第二特征值。对两条规则计算 $\lambda$ 与
       $\kappa=(1+\lambda)/(1-\lambda)$。在相同步数下哪一条给出更小的蒙特卡洛误差？*提示：* Barker 给出非对角元素 $3/4$ 与 $1/4$，对照 Metropolis 的 $1$ 与
       $1/3$。
   :exlabel:`ex_mdl-bayesian-computation-mh-acceptance`

1. [code] **提议尺度。** 函数 `run_chains` 把 `laplace_cov` 的 Cholesky 因子乘上一个尺度，正文里是 $1.1$。
    1. 在 $\{0.05,0.2,0.5,1.1,1.7,2.4,3,10\}$ 上扫过尺度，保持每条链 12,000 步以及预热。对每个值，记录接受率、分裂 $\widehat R$，以及 `chain_ess` 的最小有效样本量除以四条链的 $48{,}000$ 次对数联合求值。画出每次求值的有效样本量对接受率。在接受率的哪个范围上，每次求值的有效样本量保持在其最大值的两倍因子之内？
    1. 对 $d$ 维标准高斯目标以及提议
       $\mathcal N(\boldsymbol\theta,(\ell^2/d)\mathbf I)$，
       :citet:`Roberts.Gelman.Gilks.1997` 表明当 $d\to\infty$ 时有效性在 $\ell\approx2.38$ 处最大，那里接受率大约是 $0.234$。逻辑后验接近它的拉普拉斯近似，因此 Cholesky 因子使它大致标准化。对 $d=2$，这一结果建议什么尺度？你扫描的最好尺度及其接受率与之相比如何？
    1. 正文的哪些诊断标出尺度 $0.05$ 的那次运行？接受率是其中之一吗？那次运行的后验均值离网格均值有多远，以它自己的蒙特卡洛标准误为单位？
   :exlabel:`ex_mdl-bayesian-computation-proposal-scale`

1. **拉普拉斯与参数化。** 一枚硬币出现 9 次正面、4 次反面。在均匀先验下，其正面概率 $\theta$ 的后验是
   $\mathrm{Beta}(10,5)$，均值为 $2/3$，标准差为 $0.118$，中心 $95\%$ 区间为 $[0.419,0.872]$。
    1. 参数 $\theta$ 上的拉普拉斯近似 :eqref:`eq_mdl-bayes-laplace` 均值为 $9/13$、标准差为 $0.128$，如正文所计算。给出它的中心 $95\%$ 区间，以及它放在 $[0,1]$ 之外的概率。
    1. 在对数几率 $\eta=\log(\theta/(1-\theta))$ 里，后验密度正比于
       $\operatorname{sigmoid}(\eta)^{10}(1-\operatorname{sigmoid}(\eta))^5$，
       因为雅可比矩阵（Jacobian） $d\theta/d\eta=\theta(1-\theta)$ 给每一侧加上一个计数。证明它的众数是 $\eta=\log2$，计算那里对数密度的曲率，并把拉普拉斯近似的中心 $95\%$ 区间映射回 $\theta$。
    1. 两种近似中哪一种更接近精确后验？为什么拉普拉斯近似依赖参数化，而诸如 $\theta>1/2$ 这样的事件的精确后验概率并不依赖？
   :exlabel:`ex_mdl-bayesian-computation-laplace-parameterization`

1. [code] **调节后的预测。** ● 在拉普拉斯近似
   :eqref:`eq_mdl-bayes-laplace` 下，测试输入
   $\mathbf z_\star=(1,x_\star)^\top$ 处的 logit
   $a=\mathbf z_\star^\top\boldsymbol\theta$ 是高斯，均值为
   $\mu_a=\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}}$，方差为
   $s_a^2=\mathbf z_\star^\top\mathbf H^{-1}\mathbf z_\star$。probit 近似（probit approximation） $\operatorname{sigmoid}(a)\approx\Phi(\lambda a)$，其中
   $\lambda^2=\pi/8$，$\Phi$ 是标准正态的累积分布函数（c.d.f.），把预测积分 :eqref:`eq_mdl-bayes-predictive` 变成闭式
   :cite:`MacKay.1992`。
    1. 证明对 $a\sim\mathcal N(\mu_a,s_a^2)$，
       $\mathbb{E}[\Phi(\lambda a)]=\Phi\bigl(\lambda\mu_a/\sqrt{1+\lambda^2s_a^2}\bigr)$。
       *提示：* 对独立的标准正态 $U$，把 $\Phi(\lambda a)$ 写成
       $P(U\le\lambda a)$。由此得出调节后的预测
       $\operatorname{sigmoid}\bigl(\mu_a/\sqrt{1+\pi s_a^2/8}\bigr)$ 落在
       $\operatorname{sigmoid}(\mu_a)$ 与 $1/2$ 之间。
    1. 从 `theta_map` 与 `laplace_cov` 计算 $x_\star\in\{-3,2,7\}$ 处的调节后预测，并把它们与你的运行打印出的插入值与后验预测值比较。
    1. 在相同输入处计算三个量：插入
       $\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}})$、
       后验均值处的预测
       $\operatorname{sigmoid}(\mathbf z_\star^\top\mathbb{E}[\boldsymbol\theta\mid\mathcal D])$，
       以及后验预测
       $\mathbb{E}[\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta)\mid\mathcal D]$。
       从众数到均值、以及从均值到平均，这两步中哪一步把预测推离 $1/2$，哪一步推向它？为什么两步在 $x_\star=2$ 处都小，而在 $x_\star=-3$ 或
       $x_\star=7$ 处并不小？
       这对用拉普拉斯近似来调节过度自信的预测意味着什么？
   :exlabel:`ex_mdl-bayesian-computation-moderated-predictions`

1. [code] **预测权重有效样本量。** ● 由正文的命题，当抽取数目 $N$ 增长时，$N_{\mathrm{eff}}/N$ 趋近 $(\mathbb{E}_q[w])^2/\mathbb{E}_q[w^2]$。
    1. 设一维里归一化目标为 $\mathcal N(\mu,s_p^2)$、提议为
       $\mathcal N(\nu,s_q^2)$，并令 $r=s_q/s_p$。证明对 $s_q^2>s_p^2/2$，

       $$\frac{\mathbb{E}_q[w^2]}{(\mathbb{E}_q[w])^2}=\frac{r^2}{\sqrt{2r^2-1}}\exp\!\left(\frac{(\mu-\nu)^2}{2s_q^2-s_p^2}\right),$$

       并且对 $s_q^2\le s_p^2/2$ 该比值无穷。当 $\mu=\nu$ 时哪个 $r$ 最小化该比值？
    1. 用网格均值与标准差把后验近似为独立高斯，忽略相关，使比值在坐标上分解。预测 20,000 次先验提议抽取的有效样本量，并与打印值比较。对 $\tau=0.5$ 与 $\tau=10$ 的先验提议重复：在模型单元里设 `prior_var`
       $=\tau^2$，重跑直到重要性单元的那些单元，并比较预测与测量。公式的哪一个因子使窄先验成为差的提议，哪一个使宽先验成为差的提议？
    1. 在同一近似下，对你的运行的哪些坐标，提议 $\mathcal N(\boldsymbol\theta_{\mathrm{MAP}},0.3\,\mathbf I)$
       有无穷权重方差？用 5,000 次抽取运行它十次，并记录有效样本量、最大归一化权重以及估计的后验均值。为什么一次估计看起来说得通的运行并不表明提议是足够的？
    1. 从先验出发的拒绝采样以概率
       $L(\boldsymbol\theta)/\max L$ 保留一次抽取，其中 $L$ 是似然，$\max L$ 是它在最大似然估计处的值（对可分数据，是它的上确界 1）。在你的数据上以及点数多十倍的数据上测量接受率。从后验的体积解释随 $n$ 的衰减，并把接受率与从同一先验出发的重要性采样的有效样本量比例比较。
   :exlabel:`ex_mdl-bayesian-computation-weight-ess`

1. [code] **估计证据。** ● 设 $q$ 是归一化提议，
   设 $w=p(\mathcal D,\boldsymbol\theta)/q(\boldsymbol\theta)$，并设
   $\hat Z_N=\frac1N\sum_{s=1}^Nw(\boldsymbol\theta_s)$，对独立抽取
   $\boldsymbol\theta_s\sim q$。
    1. 证明 $\hat Z_N$ 是 $p(\mathcal D)$ 的无偏估计，并且
       $\mathbb{E}[\log\hat Z_N]\le\log p(\mathcal D)$。证明
       $\mathbb{E}[\log\hat Z_1]$ 是 $q$ 的 ELBO :eqref:`eq_mdl-bayes-vi-elbo`，并且 $\mathbb{E}[\log\hat Z_N]$ 不随 $N$ 减小
       :cite:`Burda.Grosse.Salakhutdinov.2016`。
    1. 函数 `log_joint` 省略了二维先验的归一化常数
       $-\log(2\pi\tau^2)$。把它加上，并用三种方式计算
       $\log p(\mathcal D)$：把密度在网格上求和并乘以一个网格单元的面积；用 5,000 次拉普拉斯提议抽取的 $\hat Z_N$；以及拉普拉斯证据
       $\log\widetilde p(\boldsymbol\theta_{\mathrm{MAP}})+\log2\pi-\tfrac12\log\det\mathbf H$。
       拉普拉斯对 $p(\mathcal D)$ 的估计偏低百分之几，在 $\log p(\mathcal D)$ 里大约 $0.04$。网格单元里看到的后验的哪一个特征解释了这个符号？
    1. 用各 $10^5$ 次抽取估计拉普拉斯近似与平均场拟合的 ELBO，并报告每个估计的蒙特卡洛标准误。由
       :eqref:`eq_mdl-bayes-elbo-gap`，$\log p(\mathcal D)$ 与 $q$ 的 ELBO 之间的间隙是 $D_{\textrm{KL}}(q\|p(\cdot\mid\mathcal D))$。
       用这一散度比较两个高斯。
   :exlabel:`ex_mdl-bayesian-computation-evidence`

1. [code] **有两个众数的后验。** ● 五十次观测按
   $y_i\sim\mathcal N(\theta^2,1)$ 抽取，真实值 $\theta=1$，并且
   $\theta$ 有先验 $\mathcal N(0,4)$。似然只通过 $\theta^2$ 依赖
   $\theta$，正如神经网络的损失在一个 $\tanh$ 隐藏单元的传入权重、偏置（bias）与传出权重一起翻转符号时不变。因此后验在
   $\theta\mapsto-\theta$ 下对称。
    1. 在一维网格上计算后验。报告
       $\mathbb{E}[\theta\mid\mathcal D]$、
       $\mathbb{E}[\theta^2\mid\mathcal D]$，以及 $\theta=0$ 处后验密度与众数处其值之比。
    1. 证明最小化正向散度
       $D_{\textrm{KL}}(p\|q)$ 的高斯匹配 $p$ 的均值与方差。对当前后验，这个高斯把众数放在哪里，那个点在 $p$ 下有多说得通？
    1. 拟合三种局部近似：正众数处的拉普拉斯近似、从 $m=0.5$ 出发、用变分单元的 ELBO 上升拟合的一维高斯，以及四条提议标准差为 $0.2$、从
       $\theta\in\{0.5,1,1.5,2\}$ 出发的 Metropolis 链。然后从
       $\theta\in\{-2,-0.5,0.5,2\}$ 重跑这些链。哪些方法报告单个众数？对每次运行，它的哪些诊断（链的分裂 $\widehat R$ 与有效样本量，变分拟合的 ELBO）揭示问题？
    1. 单众数近似仍能正确估计哪些后验期望？有 $h$ 个隐藏 $\tanh$ 单元的网络对每个单元都有本题的符号翻转，此外还有其隐藏单元的 $h!$ 种置换（练习
       :exref:`ex_mdl-maximum-likelihood-relu-symmetries`）。在各向同性高斯先验下，它的后验有多少个众数的等价副本？这对用本节方法之一近似神经网络的后验意味着什么？
   :exlabel:`ex_mdl-bayesian-computation-two-modes`

1. [code] **逻辑后验的尾巴。** ●● 重要性采样的中心极限定理需要权重的有限二阶矩（moment）。重要性单元的拉普拉斯提议通常达到高的有效样本量。
   贯穿始终，$\tau^2=$ `prior_var` $=4$ 是后验 :eqref:`eq_mdl-bayes-logistic-posterior` 里的先验方差。
    1. 固定单位向量 $\mathbf v$，并令 $\boldsymbol\theta=t\mathbf v$。
       证明当 $t\to\infty$ 时，:eqref:`eq_mdl-bayes-logistic-posterior` 里的对数似然等于 $-c(\mathbf v)t+O(1)$，其中 $c(\mathbf v)$ 是对满足 $y_i=1$ 且
       $\mathbf z_i^\top\mathbf v<0$，或满足 $y_i=0$ 且
       $\mathbf z_i^\top\mathbf v>0$ 的观测，把
       $|\mathbf z_i^\top\mathbf v|$ 加起来。对哪些数据集，对每一个 $\mathbf v$ 都有
       $c(\mathbf v)>0$？
    1. 由此得出：当 $\mathbf S$ 的某个特征值小于 $\tau^2/2$ 时，高斯提议 $\mathcal N(\mathbf m,\mathbf S)$
       有 $\mathbb{E}_q[w^2]=\infty$；而当 $\mathbf S$ 的每一个特征值都超过 $\tau^2/2$ 时，有 $\mathbb{E}_q[w^2]<\infty$。重要性单元的两个提议中哪一个有有限方差的权重？把这一答案与练习
       :exref:`ex_mdl-bayesian-computation-weight-ess`a 的公式在后验被高斯近似时对拉普拉斯提议给出的答案比较。
    1. 沿 `laplace_cov` 的每个特征向量、在两个方向上，找出从 $\boldsymbol\theta_{\mathrm{MAP}}$ 出发、超过它之后
       $\widetilde p^2/q$ 超过它在
       $\boldsymbol\theta_{\mathrm{MAP}}$ 处的值的 Mahalanobis 距离。单次拉普拉斯提议抽取落到那么远的可能性有多大？把你的答案与你的运行打印的有效样本量调和。
    1. :citet:`Geweke.1989` 从后验众数处的多元 Student-$t$ 近似构造重要性密度。使用自由度为 $3$、位置为
       $\boldsymbol\theta_{\mathrm{MAP}}$、尺度矩阵为 `laplace_cov` 的 Student-$t$ 提议，并证明它的权重有有限方差。在 20 次运行上，把它与拉普拉斯提议在有效样本量以及尾概率
       $P(\theta_1>\bar\theta_1+3s_1\mid\mathcal D)$ 的估计上比较，其中
       $\bar\theta_1$ 与 $s_1$ 是斜率的网格均值与标准差；作为参照值，在宽一倍的网格上求后验。也尝试正文的防御混合，并解释为什么它的权重有界。
   :exlabel:`ex_mdl-bayesian-computation-posterior-tails`

1. [code] **Langevin 提议。** ●● Metropolis 调整的 Langevin 算法提议
   $\boldsymbol\theta'=\boldsymbol\theta+\tfrac{\epsilon^2}{2}\mathbf
   C\nabla\log\widetilde p(\boldsymbol\theta)+\epsilon\,\mathbf
   C^{1/2}\boldsymbol\xi$，其中 $\boldsymbol\xi\sim\mathcal N(\mathbf
   0,\mathbf I)$，预条件子（preconditioner）为 $\mathbf C$；取 $\mathbf C$ 为拉普拉斯协方差 $\mathbf H^{-1}$，并取 $\mathbf C^{1/2}$ 为它的 Cholesky 因子。
    1. 写出提议密度
       $g(\boldsymbol\theta'\mid\boldsymbol\theta)$ 以及接受规则 :eqref:`eq_mdl-bayes-mh` 的 Hastings 因子。为什么提议不是对称的？
    1. 用 `grad_log_joint` 实现采样器，并对
       $\epsilon\in\{0.5,1,1.5\}$ 运行四条链。报告接受率、分裂
       $\widehat R$，以及每次梯度求值的有效样本量，并与随机游走每次对数联合求值的有效样本量比较。
    1. 没有接受步骤时，链是未调整的 Langevin 算法。在 $\epsilon=1$ 处运行它，并把它的均值与标准差与网格比较。Metropolis 步骤去掉两种误差中的哪一种：离散化的偏差，还是蒙特卡洛误差？
   :exlabel:`ex_mdl-bayesian-computation-mala`

[讨论](https://d2l.discourse.group/t/36833)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §36.8]{.kicker}

贝叶斯计算：拉普拉斯、重要性采样、MCMC 与变分推断（Bayesian Computation: Laplace, Importance Sampling, MCMC, and VI）<br>**后验预测 · 拉普拉斯近似 · 重要性采样与有效样本量 · Metropolis–Hastings · 混合诊断 · 变分推断**
:::
:::

::: {.slide title="点估计为何在远离训练数据处失败（Why Point Estimates Fail Far from Training Data）"}
[动机与核心问题]{.kicker}

::: {.cols .vc}
::: {.col}
- **$n = 20$ 个点上的一维逻辑回归（$x_i \in [0, 4]$）：** 在训练范围内的 $x_\star = 2$ 处，最大后验插入（$0.524$）与后验平均（$0.529$）相差不到 $0.01$。
- **数据之外数量级的分歧：** 在 $x_\star = -3$ 处，说得通的参数向量预测从 $4 \times 10^{-5}$ 到 $0.09$ 不等。
- **稀有事件的五倍移动：** 后验预测平均是 $0.019$——大约是最大后验插入（$0.0041$）的 **$4.6\times$**，在数据之外把对数几率曲线弯回零。
:::

::: {.col .fig}
@!mdl-bayesian-computation-the-plug-in-and-the-posterior-predictive-2
:::
:::
:::

::: {.slide title="后验预测与未归一化目标（The Posterior Predictive and Unnormalized Target）"}
[积分问题]{.kicker}

::: {.cols .vc}
::: {.col}
$$p(y_\star \mid \mathbf{x}_\star, \mathcal{D}) = \int p(y_\star \mid \mathbf{x}_\star, \boldsymbol{\theta})\,p(\boldsymbol{\theta} \mid \mathcal{D})\,d\boldsymbol{\theta}$$

- **未归一化联合密度：** 在贝叶斯逻辑回归里，$\widetilde{p}(\boldsymbol{\theta}) = p(\mathcal{D} \mid \boldsymbol{\theta})p(\boldsymbol{\theta})$ 及其导数 $\nabla \log \widetilde{p}, \mathbf{H}(\boldsymbol{\theta})$ 在 $O(n)$ 时间内求值。
- **$p(\mathcal{D})$ 如何抵消：** 因为证据 $p(\mathcal{D}) = \int \widetilde{p}(\boldsymbol{\theta})\,d\boldsymbol{\theta}$ 难以处理，拉普拉斯、重要性采样、MCMC 与变分推断都使用 $p(\mathcal{D})$ 掉出的比值或差。
:::

::: {.col .fig}
@fig:ch36-prob-predictive-integral
:::
:::
:::

::: {.slide title="对数后验的斜率与曲率（Slope and Curvature of the Log-Posterior）"}
[梯度与负海森矩阵]{.kicker}

对 $\boldsymbol{\theta}$ 求 $\log \widetilde{p}(\boldsymbol{\theta})$ 的导数，给出优化、拉普拉斯与梯度引导采样器所用的梯度与负海森矩阵：

$$\nabla \log \widetilde{p}(\boldsymbol{\theta}) = \mathbf{Z}^\top(\mathbf{y} - \mathbf{p}) - \tau^{-2}\boldsymbol{\theta}, \qquad \mathbf{H}(\boldsymbol{\theta}) = -\nabla^2 \log \widetilde{p}(\boldsymbol{\theta}) = \mathbf{Z}^\top \operatorname{diag}\bigl(p_i(1-p_i)\bigr)\mathbf{Z} + \tau^{-2}\mathbf{I}$$

- **残差驱动的梯度：** 每个观测 $i$ 沿 $\mathbf{z}_i$ 拉动 $\boldsymbol{\theta}$，幅度正比于它的预测误差 $y_i - p_i$，而先验把 $\boldsymbol{\theta}$ 径向拉向原点。
- **不确定性加权的曲率：** 因为 $p_i(1-p_i) \le 1/4$ 在 $p_i = 1/2$ 处达到峰值，决策边界附近的例子对 $\mathbf{H}(\boldsymbol{\theta})$ 贡献最多的曲率。
- **严格对数凹：** 先验加上 $\tau^{-2}\mathbf{I}$，把 $\mathbf{H}(\boldsymbol{\theta})$ 的每一个特征值抬到至少 $\tau^{-2} > 0$，因此即便在线性可分数据上，后验也有唯一、有限的全局众数 $\boldsymbol{\theta}_{\mathrm{MAP}}$。
:::

::: {.slide title="拉普拉斯近似：众数处的高斯（The Laplace Approximation: A Gaussian at the Mode）"}
[方法 1：局部二次拟合]{.kicker}

::: {.cols .vc}
::: {.col}
- **在 $\boldsymbol{\theta}_{\mathrm{MAP}}$ 处的二阶泰勒展开：** 因为 $\nabla \log \widetilde{p}(\boldsymbol{\theta}_{\mathrm{MAP}}) = \mathbf{0}$，以 $\mathbf{H} = \mathbf{H}(\boldsymbol{\theta}_{\mathrm{MAP}})$ 在众数附近展开给出：
  $$\log \widetilde{p}(\boldsymbol{\theta}) \approx \log \widetilde{p}(\boldsymbol{\theta}_{\mathrm{MAP}}) - \frac{1}{2}(\boldsymbol{\theta} - \boldsymbol{\theta}_{\mathrm{MAP}})^\top \mathbf{H}(\boldsymbol{\theta} - \boldsymbol{\theta}_{\mathrm{MAP}})$$
- **取指数得到高斯：** $p(\boldsymbol{\theta} \mid \mathcal{D}) \approx \mathcal{N}\bigl(\boldsymbol{\theta}_{\mathrm{MAP}},\, \mathbf{H}^{-1}\bigr)$。
- **对偏度与边界视而不见：** 在 $\mathrm{Gamma}(4,1) \propto \theta^3 e^{-\theta}$（$\theta > 0$）上，拉普拉斯在众数 $\theta = 3$ 处拟合 $\mathcal{N}(3, 3)$，错过真实均值 $4$，并漏出 $4.2\%$ 的质量到 $\theta = 0$ 以下。
:::

::: {.col .fig}
@fig:mdl-prob-bayes-laplace
:::
:::
:::

::: {.slide title="用牛顿法计算拉普拉斯近似（Computing the Laplace Approximation by Newton's Method）"}
[代码中的众数与曲率]{.kicker}

从原点出发的十步牛顿法 $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} + \mathbf{H}(\boldsymbol{\theta})^{-1}\nabla \log \widetilde{p}(\boldsymbol{\theta})$ 定位 $\boldsymbol{\theta}_{\mathrm{MAP}}$，一次矩阵求逆 $\mathbf{H}(\boldsymbol{\theta}_{\mathrm{MAP}})^{-1}$ 提供协方差：

@!bayesian-computation-map-predictive

- **向原点收缩：** 先验把拟合众数 $\boldsymbol{\theta}_{\mathrm{MAP}} = (-2.14, 1.12)$ 相对真实生成参数 $\boldsymbol{\theta}^\star = (-3.0, 1.5)$ 拉向零。
- **强烈的负相关（$\rho = -0.86$）：** 因为所有训练输入 $x_i \in [0, 4]$ 为正，增大斜率 $\theta_1$ 需要减小截距 $\theta_0$，使决策边界 $-\theta_0/\theta_1 \approx 2$ 留在数据云内部。
:::

::: {.slide title="精确网格基准：偏度移动均值（Exact Grid Benchmark: Skewness Shifts the Mean）"}
[低维真实]{.kicker}

有 $d = 2$ 个参数时，在跨越 $\boldsymbol{\theta}_{\mathrm{MAP}} \pm 7$ 个拉普拉斯标准差的 $241 \times 241$ 格点上求 $\widetilde{p}(\boldsymbol{\theta})$，提供精确基准：

@!bayesian-computation-grid

- **偏度把均值与众数分开：** 因为一旦远离边界的所有点都以接近 $0$ 或 $1$ 的概率被分类，更陡的斜率仍说得通，后验偏向更大的斜率：真实均值斜率（$1.24$）坐在最大后验斜率（$1.12$）之上 $+0.25$ 个标准差。
- **维数灾难（curse of dimensionality）：** 每轴 $m$ 个点的格点需要 $m^d$ 次求值（$2\text{D}$ 里 $241^2 \approx 5.8 \times 10^4$，但 $100\text{D}$ 里 $241^{100} \approx 10^{238}$），使网格积分纯粹成为低维参照。
:::

::: {.slide title="插入对后验预测的外推（Plug-In vs. Posterior Predictive Extrapolation）"}
[预测调节]{.kicker}

把最大后验插入 $\operatorname{sigmoid}(\mathbf{z}_\star^\top \boldsymbol{\theta}_{\mathrm{MAP}})$ 与 $x_\star \in \{-3, 2, 7\}$ 处的精确网格后验预测比较，揭示参数不确定性如何调节极端预测：

@!mdl-bayesian-computation-the-plug-in-and-the-posterior-predictive-1

- **不确定性为何把预测拉向 $1/2$：** 对负的 logit $a = \mathbf{z}_\star^\top \boldsymbol{\theta} \ll 0$，$\operatorname{sigmoid}(a) \approx e^a$ 严格凸。由 Jensen 不等式（Jensen's inequality），$\mathbb{E}[e^a] > e^{\mathbb{E}[a]}$：斜率更浅的模型在 $x_\star = -3$ 处产生大得多的概率，并主导后验平均。
:::

::: {.slide title="核算 x = -3 处 1.51 奈特的预测移动（Accounting for the 1.51-Nat Predictive Shift at x = -3）"}
[解剖对数概率]{.kicker}

::: {.cols .vc}
::: {.col}
- **二次方差抬升（$+2.87$ 奈特）：** 高斯 logit $a \sim \mathcal{N}(\mu, s^2)$ 有 $\log \mathbb{E}[e^a] = \mu + s^2/2$，把对数概率从 $-6.06$ 抬到 $-3.19$。
- **三次反向移动（合计 $-1.36$ 奈特）：** 从众数到均值的偏度（$-0.57$）、短的上侧 logit 尾巴（$-0.47$），以及 sigmoid 饱和 $\operatorname{sigmoid}(a) < e^a$（$-0.32$），给出净 $+1.51$ 奈特（$4.6\times$）的抬升。
:::

::: {.col .fig .big}
@fig:ch36-prob-predictive-shift
:::
:::
:::

::: {.slide title="拒绝采样与维数坍缩（Rejection Sampling and Dimensional Collapse）"}
[方法 2A：包络接受]{.kicker}

给定可处理的提议 $q(\boldsymbol{\theta})$ 以及上包络常数 $M$，使得处处 $M q(\boldsymbol{\theta}) \ge \widetilde{p}(\boldsymbol{\theta})$，**拒绝采样**以概率 $a(\boldsymbol{\theta}) = \frac{\widetilde{p}(\boldsymbol{\theta})}{M q(\boldsymbol{\theta})}$ 接受每一次抽取 $\boldsymbol{\theta} \sim q$：

@!mdl-bayesian-computation-rejection-sampling

- **不知道 $p(\mathcal{D})$ 仍精确：** 被接受的抽取精确服从 $\widetilde{p}(\boldsymbol{\theta})/p(\mathcal{D}) = p(\boldsymbol{\theta} \mid \mathcal{D})$，而未知的证据只决定边缘接受率 $\int \frac{\widetilde{p}(\boldsymbol{\theta})}{M}\,d\boldsymbol{\theta} = \frac{p(\mathcal{D})}{M}$。
- **在 $d$ 上指数坍缩：** 因为后验沿 $d$ 个坐标中的每一个以速率 $n^{-1/2}$ 向 $\boldsymbol{\theta}^\star$ 收缩，它相对先验的体积按 $n^{-d/2}$ 缩小（$9\text{H}, 4\text{T}$ 为 $30.5\%$ $\to$ $90\text{H}, 40\text{T}$ 为 $10\%$ $\to$ $900\text{H}, 400\text{T}$ 为 $3\%$）。
:::

::: {.slide title="自归一化重要性采样（Self-Normalized Importance Sampling）"}
[方法 2B：对全部抽取重新加权]{.kicker}

重要性采样不丢弃提议，而是保留每一次抽取 $\boldsymbol{\theta}_1, \dots, \boldsymbol{\theta}_N \sim q$，并用未归一化比值 $w(\boldsymbol{\theta}) = \frac{\widetilde{p}(\boldsymbol{\theta})}{q(\boldsymbol{\theta})}$ 给它加权：

$$\mathbb{E}_{p(\cdot \mid \mathcal{D})}\bigl[h(\boldsymbol{\theta})\bigr] = \frac{\int h(\boldsymbol{\theta})\,\frac{\widetilde{p}(\boldsymbol{\theta})}{q(\boldsymbol{\theta})}\,q(\boldsymbol{\theta})\,d\boldsymbol{\theta}}{\int \frac{\widetilde{p}(\boldsymbol{\theta})}{q(\boldsymbol{\theta})}\,q(\boldsymbol{\theta})\,d\boldsymbol{\theta}} = \frac{\mathbb{E}_q\bigl[w(\boldsymbol{\theta})\,h(\boldsymbol{\theta})\bigr]}{\mathbb{E}_q\bigl[w(\boldsymbol{\theta})\bigr]} \approx \sum_{s=1}^N \bar{w}_s\,h(\boldsymbol{\theta}_s)$$

其中 $\bar{w}_s = \frac{w_s}{\sum_{r=1}^N w_r}$ 是自归一化权重（经 log-sum-exp 稳定计算），并且 $\mathbb{E}_q[w] = p(\mathcal{D})$ 在比值里抵消：

@!mdl-bayesian-computation-the-effective-sample-size
:::

::: {.slide title="有效样本量与卡方散度（Effective Sample Size and Chi-Squared Divergence）"}
[诊断权重退化]{.kicker}

::: {.cols .vc}
::: {.col}
- **有效样本量（ESS）：** 当一次抽取几乎携带全部权重时，$N$ 个加权样本只值一次抽取。有效样本量通过归一化权重 $\bar{w}_s$ 量化这一点：
  $$N_{\mathrm{eff}} = \frac{1}{\sum_{s=1}^N \bar{w}_s^2}$$
- **大样本极限：** 当 $N \to \infty$ 时，$\frac{N_{\mathrm{eff}}}{N} \to \frac{(\mathbb{E}_q[w])^2}{\mathbb{E}_q[w^2]} = \frac{1}{1 + \chi^2(p \,\|\, q)} \ge \frac{p(\mathcal{D})}{M}$，总是胜过拒绝采样（硬币上 $42.0\%$ 对 $30.5\%$）。
- **未见质量的危险：** 经验有效样本量度量已观测抽取之间的权重不平等，而不是 $q$ 是否覆盖了 $p$ 的全部众数。
:::

::: {.col .fig}
@fig:mdl-prob-bayes-importance
:::
:::
:::

::: {.slide title="陷阱：轻尾与无穷权重方差（Pitfall: Light Tails and Infinite Weight Variance）"}
[逻辑回归上的提议尾巴]{.kicker}

在我们的逻辑后验上，把宽的高斯先验（$N = 20{,}000$）与对准的拉普拉斯高斯（$N = 5{,}000$）比较，揭示一个关键的尾部危险：

@!bayesian-computation-importance

- **拉普拉斯提议为何有无穷权重方差（$\mathbb{E}_q[w^2] = \infty$）：** 沿任何射线 $\boldsymbol{\theta} = t\mathbf{v}$，逻辑对数似然只在 $t$ 上线性衰减，因此后验的尾巴是方差为*先验*方差 $\tau^2 = 4$ 的高斯。因此，每当提议协方差 $\mathbf{S}$ 的任一特征值满足 $\lambda_{\min}(\mathbf{S}) \le \tau^2/2 = 2$ 时，$\int (\widetilde{p}^2 / q)\,d\boldsymbol{\theta} = \infty$。
- **防御性修复：** 两个拉普拉斯特征值（$1.17$ 与 $0.05$）都低于 $2$，在重复运行中造成罕见的灾难性有效样本量坍缩。使用更重尾的 **Student-$t$ 提议**或**防御混合** $q = 0.9\,\mathcal{N}(\boldsymbol{\theta}_{\mathrm{MAP}}, \mathbf{H}^{-1}) + 0.1\,\text{prior}$，保证有界权重 $w \le 10$。
:::

::: {.slide title="马尔可夫链蒙特卡洛与 Metropolis 规则（Markov Chain Monte Carlo and the Metropolis Rule）"}
[方法 3：局部随机游走]{.kicker}

::: {.cols .vc}
::: {.col}
- **平稳马尔可夫链：** MCMC 不使用一个全局提议 $q$，而是构造转移核 $T(\boldsymbol{\theta}' \mid \boldsymbol{\theta})$，使后验保持不变：$\int \pi(\boldsymbol{\theta})T(\boldsymbol{\theta}' \mid \boldsymbol{\theta})\,d\boldsymbol{\theta} = \pi(\boldsymbol{\theta}')$。
- **Metropolis–Hastings 接受概率：** 从状态 $\boldsymbol{\theta}$ 出发，提议 $\boldsymbol{\theta}' \sim g(\cdot \mid \boldsymbol{\theta})$，并以概率接受：
  $$\alpha(\boldsymbol{\theta}, \boldsymbol{\theta}') = \min\!\left(1,\, \frac{\widetilde{p}(\boldsymbol{\theta}')\,g(\boldsymbol{\theta} \mid \boldsymbol{\theta}')}{\widetilde{p}(\boldsymbol{\theta})\,g(\boldsymbol{\theta}' \mid \boldsymbol{\theta})}\right)$$
- **证据在比值里抵消：** 对对称提议 $g(\boldsymbol{\theta}'\mid\boldsymbol{\theta}) = g(\boldsymbol{\theta}\mid\boldsymbol{\theta}')$，上坡移动（$\widetilde{p}' \ge \widetilde{p}$）总是接受，下坡移动以概率 $\widetilde{p}'/\widetilde{p}$ 接受。
:::

::: {.col .fig}
@fig:mdl-prob-bayes-metropolis
:::
:::
:::

::: {.slide title="被拒绝的提议为何必须重复当前状态（Why Rejected Proposals Must Repeat the Current State）"}
[两状态 Metropolis 演算例子]{.kicker}

::: {.cols .vc}
::: {.col}
- **目标 $\pi = (1/4, 3/4)$ 与交换提议：** 当提议总是建议*另一个*状态时，移动 $1 \to 2$ 是上坡（$\widetilde{p}_2/\widetilde{p}_1 = 3 \implies \alpha = 1$），而移动 $2 \to 1$ 是下坡（$\alpha = 1/3$）。
- **平稳性核对：** 转移矩阵 $\mathbf{T} = \begin{pmatrix}0 & 1 \\ 1/3 & 2/3\end{pmatrix}$ 保持 $\pi$：
  $$\bigl(\tfrac{1}{4},\, \tfrac{3}{4}\bigr)\begin{pmatrix}0 & 1 \\ 1/3 & 2/3\end{pmatrix} = \bigl(\tfrac{1}{4},\, \tfrac{3}{4}\bigr)$$
- **重复为何重要：** 自环 $T_{22} = 2/3$ 记录从状态 $2$ 出发的被拒绝移动。丢掉拒绝会交替 $2, 1, 2, 1$，并收敛到 $(1/2, 1/2)$。
:::

::: {.col .fig}
@fig:mdl-prob-bayes-two-state
:::
:::
:::

::: {.slide title="细致平衡保证后验平稳性（Detailed Balance Guarantees Posterior Stationarity）"}
[基本的 MCMC 定理]{.kicker}

::: {.cols .vc}
::: {.col}
$$\pi(\boldsymbol{\theta})\,T(\boldsymbol{\theta}' \mid \boldsymbol{\theta}) = \pi(\boldsymbol{\theta}')\,T(\boldsymbol{\theta} \mid \boldsymbol{\theta}')$$

- **Metropolis–Hastings 下的对称通量：** 对 $\boldsymbol{\theta}' \ne \boldsymbol{\theta}$，$\pi(\boldsymbol{\theta})g(\boldsymbol{\theta}'\mid\boldsymbol{\theta})\alpha(\boldsymbol{\theta}, \boldsymbol{\theta}') = \min\bigl\{\pi(\boldsymbol{\theta})g(\boldsymbol{\theta}'\mid\boldsymbol{\theta}),\, \pi(\boldsymbol{\theta}')g(\boldsymbol{\theta}\mid\boldsymbol{\theta}')\bigr\}$。
- **细致平衡 $\implies$ 平稳性：** 把两边对 $\boldsymbol{\theta}$ 积分给出 $\int \pi(\boldsymbol{\theta})T(\boldsymbol{\theta}'\mid\boldsymbol{\theta})\,d\boldsymbol{\theta} = \pi(\boldsymbol{\theta}')$。
:::

::: {.col .fig}
@fig:ch36-prob-detailed-balance
:::
:::
:::

::: {.slide title="在 NumPy 里实现预条件的 Metropolis（Implementing Preconditioned Metropolis in NumPy）"}
[Cholesky 缩放的随机游走]{.kicker}

用拉普拉斯协方差的 Cholesky 因子 $\mathbf{L}\mathbf{L}^\top = \mathbf{H}^{-1}$ 塑造局部高斯提议 $\boldsymbol{\theta}' = \boldsymbol{\theta} + s\mathbf{L}\boldsymbol{\epsilon}$，使随机游走与后验的 $-0.86$ 相关对齐：

@bayesian-computation-metropolis

从过度分散的起点 $\boldsymbol{\theta}_{\mathrm{MAP}} + 2\mathbf{L}\boldsymbol{\epsilon}$ 以尺度 $s = 1.1$ 启动 $4$ 条链，并丢掉 $2{,}000$ 步预热，得到大约 $50\%$ 的接受率：

@!mdl-bayesian-computation-detailed-balance-and-stationarity-1
:::

::: {.slide title="MCMC 混合与精度的三项诊断（Three Diagnostics for MCMC Mixing and Accuracy）"}
[分裂 R-hat、自相关时间与蒙特卡洛标准误]{.kicker}

因为马尔可夫链状态序列相关，并且从远离平衡处开始，每一次 MCMC 运行都需要三项定量核对：

- **1. 分裂 $\widehat{R}$（潜在尺度缩减因子）：** 把 $c$ 条长度为 $N$ 的链分成 $2c$ 条长度为 $N/2$ 的半链，并比较链间方差 $B$ 与平均链内方差 $W$：
  $$\widehat{R} = \sqrt{\frac{\frac{N-1}{N}W + \frac{1}{N}B}{W}} \qquad (\text{require } \widehat{R} < 1.01)$$
- **2. 积分自相关时间 $\kappa$ 与 $N_{\mathrm{eff}}$：** 滞后 $k$ 自相关为 $\rho_k$ 时，$\kappa = 1 + 2\sum_{k \ge 1} \rho_k$ 计数多少相关步等于一次独立抽取，给出 $N_{\mathrm{eff}} = \frac{cN}{\kappa}$。对 AR(1) 链 $x_t = \phi x_{t-1} + \varepsilon_t$，$\rho_k = \phi^k \implies \kappa = \frac{1+\phi}{1-\phi}$（$\phi = 0.9 \implies \kappa = 19$；$\phi = 0.99 \implies \kappa = 199$）。
- **3. 蒙特卡洛标准误（MCSE）：** 由马尔可夫链中心极限定理，链均值的标准误是 $\mathrm{MCSE} = \frac{\hat{\sigma}_{\mathrm{post}}}{\sqrt{N_{\mathrm{eff}}}}$。
:::

::: {.slide title="在逻辑后验上验证 MCMC 收敛（Verifying MCMC Convergence on the Logistic Posterior）"}
[诊断与轨迹图实战]{.kicker}

::: {.cols .vc}
::: {.col}
@!mdl-bayesian-computation-diagnostics-for-markov-chain-mixing-1

- **健康的混合：** 分裂 $\widehat{R} \le 1.002$，并且 $4$ 条链在轨迹图里紧密交错。
- **校准的不确定性：** 有 $\rho_1 \approx 0.80$，$\kappa \approx 10$（$40{,}000$ 步中 $N_{\mathrm{eff}} \approx 4{,}000$），并且 MCMC 均值落在精确网格均值的 $\sim 1\ \mathrm{MCSE}$ 之内。
:::

::: {.col .fig}
@!mdl-bayesian-computation-diagnostics-for-markov-chain-mixing-2
:::
:::
:::

::: {.slide title="恰到好处的提议尺度与梯度引导（The Goldilocks Proposal Scale and Gradient Guidance）"}
[步长权衡]{.kicker}

接受率单靠自身为何从不证明收敛？在极端提议尺度 $s = 0.05$ 与 $s = 10$ 处重跑我们的 $4$ 条链，暴露两种失败模式：

@!mdl-bayesian-computation-proposal-scale-and-mixing-failures

- **微小步长（$s = 0.05$，接受率 $97\%$）：** 几乎每一步都被接受，但随机游走扩散得如此之慢，以至于 $\widehat{R} > 1.04$，并且 $40{,}000$ 步只产生 $\sim 40$ 次有效抽取。
- **巨大步长（$s = 10$，接受率 $2\%$）：** 提议几乎总是跳进低密度尾巴并被拒绝，使链在同一状态停留几十步。
- **高维缩放与 Langevin 动力学：** 随机游走 Metropolis 需要提议方差 $O(1/d)$（目标接受率 $23.4\%$），而 **Langevin 提议** $\boldsymbol{\theta}' = \boldsymbol{\theta} + \frac{\epsilon^2}{2}\mathbf{C}\nabla\log\widetilde{p}(\boldsymbol{\theta}) + \epsilon\mathbf{C}^{1/2}\boldsymbol{\xi}$ 用梯度漂移有目的地上坡。
:::

::: {.slide title="变分推断：经由优化的积分（Variational Inference: Integration via Optimization）"}
[方法 4：参数化 ELBO 最大化]{.kicker}

变分推断（VI）不抽取相关样本，而是假定一族可处理的密度 $q_{\boldsymbol{\psi}}(\boldsymbol{\theta})$，并优化 $\boldsymbol{\psi}$ 以最小化到后验的 KL 散度。把 $\boldsymbol{\theta}$ 当作我们 §{sec_mdl-latent-em-elbo} ELBO 恒等式里的潜变量，得到：

$$\log p(\mathcal{D}) = \underbrace{\mathbb{E}_{q_{\boldsymbol{\psi}}}\bigl[\log \widetilde{p}(\boldsymbol{\theta}) - \log q_{\boldsymbol{\psi}}(\boldsymbol{\theta})\bigr]}_{\mathcal{L}(\boldsymbol{\psi})\ (\mathrm{ELBO})} + D_{\mathrm{KL}}\bigl(q_{\boldsymbol{\psi}}(\boldsymbol{\theta}) \,\|\, p(\boldsymbol{\theta} \mid \mathcal{D})\bigr)$$

- **未知证据掉出：** 因为 $\log p(\mathcal{D})$ 不依赖 $\boldsymbol{\psi}$，可计算的 ELBO $\mathcal{L}(\boldsymbol{\psi})$ 每增加 $1$ 奈特，就把 $D_{\mathrm{KL}}(q_{\boldsymbol{\psi}} \,\|\, p(\cdot \mid \mathcal{D}))$ 减少 $1$ 奈特。
- **重参数化梯度：** 写下 $\boldsymbol{\theta} = \mathbf{m} + \mathbf{s} \odot \boldsymbol{\epsilon}$，其中 $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，把 $\boldsymbol{\psi} = (\mathbf{m}, \log\mathbf{s})$ 移进 $\log \widetilde{p}$，给出低方差的无偏随机梯度 $\nabla_{\mathbf{m}}\mathcal{L} = \mathbb{E}[\nabla_{\boldsymbol{\theta}}\log \widetilde{p}]$ 与 $\nabla_{\log\mathbf{s}}\mathcal{L} = \mathbb{E}[\nabla_{\boldsymbol{\theta}}\log \widetilde{p} \odot \mathbf{s} \odot \boldsymbol{\epsilon}] + \mathbf{1}$。
:::

::: {.slide title="反向 KL（寻峰）对正向 KL（Reverse KL (Mode-Seeking) vs. Forward KL）"}
[KL 散度的不对称]{.kicker}

::: {.cols .vc}
::: {.col}
- **反向 KL（$D_{\mathrm{KL}}(q \,\|\, p) = \int q \log\frac{q}{p}$，变分推断所用）：** 在 $p(\boldsymbol{\theta} \mid \mathcal{D}) \approx 0$ 且 $q(\boldsymbol{\theta}) > 0$ 的每一处爆炸到 $+\infty$。这一**零强制**（寻峰）惩罚迫使 $q$ 锁在单个众数上并低估支撑宽度。
- **正向 KL（$D_{\mathrm{KL}}(p \,\|\, q) = \int p \log\frac{p}{q}$）：** 在 $p > 0$ 且 $q \approx 0$ 的每一处爆炸。这一**覆盖质量**惩罚迫使 $q$ 桥接全部众数（把峰值放在空谷里），并且需要难以处理的 $p$ 下的期望。
:::

::: {.col .fig}
![](../img/mdl-prob-bayes-kl-modes.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="平均场变分推断为何低估后验不确定性（Why Mean-Field VI Underestimates Posterior Uncertainty）"}
[条件方差对边缘方差]{.kicker}

::: {.cols .vc}
::: {.col}
- **相关高斯上的平均场定理：** 当 $p = \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Lambda}^{-1})$ 有精度矩阵 $\boldsymbol{\Lambda}$ 与相关系数 $\rho$ 时，在因子分解高斯 $q = \mathcal{N}(\mathbf{m}, \operatorname{diag}(\mathbf{s}^2))$ 上最小化 $D_{\mathrm{KL}}(q \,\|\, p)$ 给出 $\mathbf{m} = \boldsymbol{\mu}$ 以及：
  $$s_j^2 = \frac{1}{\Lambda_{jj}} = \sigma_j^2(1 - \rho^2)$$
- **切片宽度对投影宽度：** 因为轴对齐的椭圆不能倾斜，反向 KL 把每个 $s_j$ 收缩 $\sqrt{1 - \rho^2}$（对 $\rho = -0.86$ 为 $0.51\times$），以避免低密度角落：

@!bayesian-computation-variational
:::

::: {.col .fig}
@fig:mdl-prob-bayes-mean-field
:::
:::
:::

::: {.slide title="在斜率边缘上比较近似（Comparing Approximations on the Slope Marginal）"}
[并排综合]{.kicker}

::: {.cols .vc}
::: {.col}
- **Metropolis（直方图）：** 忠实地恢复精确网格边缘，包括它向右的偏度与真实宽度。
- **拉普拉斯（橙色）：** 以最大后验众数（$1.12$）为中心，坐在后验均值（$1.24$）左侧，并且窄了 $4\%$。
- **平均场变分推断（绿色）：** 准确捕捉后验均值（$1.22$），但收缩到真实边缘宽度的一半（$s_1 = 0.25$ 对 $0.48$），并假定 $\rho = 0$。
:::

::: {.col .fig}
@!bayesian-computation-comparison-plot
:::
:::
:::

::: {.slide title="概念核对：贝叶斯计算（Concept Check: Bayesian Computation）"}
[检查你的理解]{.kicker}

1. **自相关与有效样本量：** 一条预热后 $N = 19{,}000$ 步的 MCMC 链表现得像滞后 1 自相关 $\phi = 0.90$ 的 AR(1) 过程。它的积分自相关时间 $\kappa$ 是多少，这条链值多少次独立抽取？
2. **诊断 $97\%$ 的接受率：** 接受率为 $97\%$ 的 Metropolis 随机游走为何几乎肯定未能探索后验，哪一项诊断揭示这一失败？
3. **平均场方差收缩：** 一个 $2\text{D}$ 高斯后验有边缘标准差 $(\sigma_1, \sigma_2) = (2.0, 1.0)$ 与相关系数 $\rho = -0.80$。平均场变分推断会收敛到什么标准差 $(s_1, s_2)$？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $\kappa = \frac{1 + \phi}{1 - \phi} = \frac{1.90}{0.10} = 19$，因此 $N_{\mathrm{eff}} = \frac{19{,}000}{19} = 1{,}000$ 次独立抽取（把蒙特卡洛标准误缩小 $\sqrt{1000} \approx 31.6$，而不是 $\sqrt{19000} \approx 137.8$）。
2. $97\%$ 的接受率意味着提议步长微小（$s \ll 1$），因此链扩散式地爬行；**分裂 $\widehat{R} \gg 1.01$** 与微小的 **$N_{\mathrm{eff}}$** 立刻暴露缓慢的混合。
3. 由 $s_j = \sigma_j\sqrt{1 - \rho^2}$，且 $\sqrt{1 - (-0.80)^2} = \sqrt{0.36} = 0.60$，平均场变分推断收敛到 $(s_1, s_2) = (1.20, 0.60)$——把边缘不确定性低估 $40\%$。
:::
:::

::: {.slide title="小结：贝叶斯计算方法（Summary: Bayesian Computation Methods）"}
[要点]{.kicker}

| 方法 | 后验表示 | 归一化常数 $p(\mathcal{D})$ 如何抵消 | 主要诊断 | 特征性失败模式 |
| :--- | :--- | :--- | :--- | :--- |
| **拉普拉斯近似** | 众数处的 $\mathcal{N}(\boldsymbol{\theta}_{\mathrm{MAP}}, \mathbf{H}^{-1})$ | 加性常数 $\log p(\mathcal{D})$ 在 $\nabla, \nabla^2$ 里消失 | 对照 MCMC 样本比较 | 错过偏度、重尾、边界、多峰 |
| **拒绝采样** | 独立的精确抽取 | 只出现在接受率 $p(\mathcal{D})/M$ 里 | 经验接受率 | 接受率按 $n^{-d/2}$ 坍缩；需要全局界 $M$ |
| **重要性采样** | 加权抽取 $(\boldsymbol{\theta}_s, \bar{w}_s)$ | 在自归一化比值 $\frac{\sum w_s h_s}{\sum w_s}$ 里抵消 | 权重有效样本量 $1/\sum \bar{w}_s^2$ 与最大权重 | 若 $q$ 的尾巴比 $p$ 更轻，权重方差无穷 |
| **Metropolis–Hastings** | 相关的马尔可夫链状态 | 在接受比 $\frac{\widetilde{p}(\boldsymbol{\theta}')}{\widetilde{p}(\boldsymbol{\theta})}$ 里抵消 | 分裂 $\widehat{R} < 1.01$、有效样本量 $cN/\kappa$、蒙特卡洛标准误 | 高维里随机游走混合慢；困在单个众数 |
| **变分推断** | 优化出的参数化 $q_{\boldsymbol{\psi}}(\boldsymbol{\theta})$ | 把 ELBO $\mathcal{L}(\boldsymbol{\psi})$ 移动一个固定常数 | 对照 MCMC / 留出负对数似然比较 | 寻峰的反向 KL；平均场把标准差收缩 $\sqrt{1-\rho^2}$ |
:::

