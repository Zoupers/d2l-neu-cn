```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 线性回归（Linear Regression）
:label:`sec_linear_regression`

假设你想根据房屋的建筑面积和房龄估计其售价。与分类（classification）把输入指派到一个离散类别不同，*回归*（regression）预测的是一个连续的数值量。寻找一条把定量输入映射到数值输出的规则，有着两百年的显赫渊源。1805 年，Adrien-Marie Legendre 发表了*最小二乘法*（method of least squares），用以根据带噪声的天文观测确定彗星轨道 :cite:`Legendre.1805`；四年后，Carl Friedrich Gauss 把最小二乘奠基于概率论（probability theory）之上，他追问测量误差的何种分布（distribution）会使最小二乘拟合成为最可能的那一个，从而得到高斯分布（Gaussian distribution） :cite:`Gauss.1809`（他其实早在 1801 年就已经用过这一方法，在新发现的矮行星谷神星消失在太阳眩光之后重新定位它）。

今天，回归支撑着从临床风险评分和需求预测，一直到目标检测器中边界框预测头的一切。更好的是，*线性回归*（linear regression）——其预测是输入的仿射（affine）组合——在一个简单到可以完全手算的设定里，引入了深度学习（deep learning）的几乎每一个核心概念。从计算图（computational graph）来看，线性回归是单个的人工神经元（artificial neuron）：一个只有一个输出单元的*全连接层*（fully connected layer）。在本节中，我们建立模型（model）与平方损失（squared loss），既经由正规方程（normal equations）解析地求解，也经由*小批量随机梯度下降*（minibatch stochastic gradient descent）——深度学习的主力优化器（optimizer）——迭代地求解，把向量化（vectorized）的数组运算与 Python 循环作基准比较，并把损失函数（loss function）与不同噪声（noise）分布下的最大似然（maximum likelihood）估计联系起来。

```{.python .input #linear-regression}
%%tab mxnet
import time
import numpy as np
from mxnet import np as mnp, npx
npx.set_np()
```

```{.python .input #linear-regression}
%%tab pytorch
import time
import numpy as np
import torch
```

```{.python .input #linear-regression}
%%tab tensorflow
import time
import numpy as np
import tensorflow as tf
```

```{.python .input #linear-regression}
%%tab jax
import time
import jax
from jax import numpy as jnp
import numpy as np
```

## 模型与损失（The Model and the Loss）

### 特征与标签（Features and Labels）

为了根据房屋的面积（以平方米计）和房龄（以年计）估计其售价，我们收集一份历史成交的*训练数据集*（training dataset）。记录中的每一栋房屋都是一个*样例*（example）（或称*数据点*（data point）、*样本*（sample）或*实例*（instance））。我们要预测的量，这里是价格，是*标签*（label）（或称*目标*（target）），而我们据以预测的可测属性（面积和房龄）是*特征*（feature）（或称*协变量*（covariate））。

假设我们的数据集含有 $n$ 个样例。我们用 $i \in \{1, \ldots, n\}$ 为它们编号，把第 $i^{\textrm{th}}$ 栋房屋的特征向量（vector）写成 $\mathbf{x}^{(i)} = (x_1^{(i)}, x_2^{(i)})^\top \in \mathbb{R}^2$，把它观测到的售价写成 $y^{(i)} \in \mathbb{R}$。更一般地，当每个样例由 $d$ 个特征描述时，$\mathbf{x}^{(i)} \in \mathbb{R}^d$，而完整的数据集是配对的集合 $\{(\mathbf{x}^{(1)}, y^{(1)}), \ldots, (\mathbf{x}^{(n)}, y^{(n)})\}$。

### 线性模型（The Linear Model）
:label:`subsec_linear_model`

每一种监督学习（supervised learning）方法都从一个*模型类*（model class）开始：一族把特征映射到预测的参数化函数。线性假设认为，目标可以由特征的加权和再加上一个偏移来近似：

$$\textrm{price} = w_{\textrm{area}} \cdot \textrm{area} + w_{\textrm{age}} \cdot \textrm{age} + b.$$
:eqlabel:`eq_price-area`

这里 $w_{\textrm{area}}$ 与 $w_{\textrm{age}}$ 是*权重*（weight），$b$ 是*偏置*（bias）（也称*偏移*（offset）或*截距*（intercept））。每个权重设定其对应特征的边际影响——在房龄固定时，每多一平方米建筑面积，预测价格改变多少——而偏置 $b$ 则在所有特征为零时锚定预测。即便没有哪栋真实房屋的面积为零，保留 $b$ 仍然必不可少：否则拟合平面就被强制穿过原点，严重限制模型所能表达的函数。严格地说，:eqref:`eq_price-area` 是特征的*仿射*函数（线性映射再加上一次常数平移），尽管机器学习（machine learning）一律称之为线性模型。

有 $d$ 个特征时，模型的预测 $\hat{y}$（帽子把估计与观测到的标签 $y$ 区分开）取如下形式

$$\hat{y} = w_1 x_1 + \cdots + w_d x_d + b = \mathbf{w}^\top \mathbf{x} + b,$$
:eqlabel:`eq_linreg-y`

其中 $\mathbf{w} = (w_1, \ldots, w_d)^\top \in \mathbb{R}^d$ 把权重收成单个列向量。每当我们一次对全部 $n$ 个样例求值模型时，就把特征向量 $\mathbf{x}^{(i)}$ 按行叠成*设计矩阵*（design matrix） $\mathbf{X} \in \mathbb{R}^{n \times d}$，并把预测 $\hat{y}^{(i)}$ 收成列向量 $\hat{\mathbf{y}} \in \mathbb{R}^n$：

$$\hat{\mathbf{y}} = \mathbf{X} \mathbf{w} + b,$$
:eqlabel:`eq_linreg-y-vec`

其中标量（scalar）偏置 $b$ 经由广播（broadcasting）加到 $\mathbf{X}\mathbf{w}$ 的每一个分量上（:numref:`subsec_broadcasting`）。:numref:`fig_linreg_design_matrix` 画出了所涉及的形状。寻找最好的线性预测器，现在归结为找到参数（parameter） $(\mathbf{w}, b) \in \mathbb{R}^d \times \mathbb{R}$，使 $\hat{\mathbf{y}}$ 尽可能贴近观测标签 $\mathbf{y} = (y^{(1)}, \ldots, y^{(n)})^\top$。即便特征与标签之间的真实关系只是近似线性的，并且受到未测因素和测量噪声的污染，线性模型也常常提供一个快速、可解释、而且出人意料地有竞争力的基线（baseline）。

![$\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$ 中的形状，按 $n = 6$ 个样例、$d = 3$ 个特征画出。$\mathbf{X}$ 的每一行是一个样例，并产生 $\hat{\mathbf{y}}$ 的一个分量（阴影）；$\mathbf{w}$ 为每一列存放一个权重，标量 $b$ 被广播到全部 $n$ 个分量。](../img/mdl-linreg-design-matrix.svg)
:label:`fig_linreg_design_matrix`

### 平方损失（The Squared Loss）
:label:`subsec_linear-regression-loss-function`

在能够搜索最好的参数之前，我们需要一个定量尺度，衡量任一候选 $(\mathbf{w}, b)$ 偏离观测标签有多远。*损失函数*给预测 $\hat{y}$ 与真实值 $y$ 之间的差距指定一个非负的惩罚，二者一致时惩罚为零。对于回归，标准选择是*平方误差*（squared error）：

$$l^{(i)}(\mathbf{w}, b) = \frac{1}{2} \left(\hat{y}^{(i)} - y^{(i)}\right)^2.$$
:eqlabel:`eq_mse`

$\frac{1}{2}$ 这个因子纯粹是书写上的方便：它消掉对平方求导时掉下来的那个 $2$，而最小值的位置保持不变。因为差值 $\hat{y}^{(i)} - y^{(i)}$ 被平方，同等幅度的高估和低估受到对称的惩罚，而大的偏差比小的偏差受罚重得多：偏离 $3$ 的预测，其损失是偏离 $1$ 的预测的九倍。从几何上看（:numref:`fig_fit_linreg`），每个残差（residual） $\hat{y}^{(i)} - y^{(i)}$ 是数据点到回归直线的垂直距离，而 $2\,l^{(i)}$ 是立在该垂直线段上的正方形的面积。

![通过最小化垂直残差的平方和，把一条直线拟合到数据上。](../img/fit-linreg.svg)
:label:`fig_fit_linreg`

为了在全部 $n$ 个样例的训练集（training set）上为 $(\mathbf{w}, b)$ 计分，我们把逐样例的损失取平均，构成经验*损失*（或称*代价*（cost） / *目标*（objective））：

$$
\begin{aligned}
L(\mathbf{w}, b) &= \frac{1}{n} \sum_{i=1}^n l^{(i)}(\mathbf{w}, b) = \frac{1}{n} \sum_{i=1}^n \frac{1}{2}\left(\mathbf{w}^\top \mathbf{x}^{(i)} + b - y^{(i)}\right)^2 \\
&= \frac{1}{2n} \|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2.
\end{aligned}
$$

除以 $n$ 把目标放到逐样例的尺度上，因此数据集规模加倍并不会使损失或其梯度（gradient）的数值大小加倍。训练模型意味着求解优化问题

$$\mathbf{w}^*, b^* = \operatorname*{argmin}_{\mathbf{w},\, b}\  L(\mathbf{w}, b).$$

因为误差被平方，偏离 $10$ 的预测所受的惩罚是偏离 $1$ 的一百倍，所以单个被污染的标签就能主导拟合。为了看出有多严重，我们在直线 $y = 2x$ 上放置二十个点，把单个标签污染成 $y^{(6)} = 10{,}000$（就像数据录入时的笔误），并以两种方式拟合过原点的直线 $\hat{y} = wx$：第一种用闭式（closed form）的平方损失极小点 $w = \sum_i x^{(i)} y^{(i)} / \sum_i (x^{(i)})^2$，第二种在候选斜率的细网格上最小化*平均绝对误差*（mean absolute error） $\frac{1}{n}\sum_i |w x^{(i)} - y^{(i)}|$：

```{.python .input #linear-regression-loss-function}
x = np.arange(1.0, 21.0)
y = 2 * x
y[5] = 10000                            # corrupt a single label
w_sq = (x * y).sum() / (x * x).sum()    # squared-loss minimizer
w_grid = np.linspace(0, 30, 3001)       # slopes 0, 0.01, ..., 30
mae = np.abs(w_grid[:, None] * x - y).mean(axis=1)
w_mae = w_grid[mae.argmin()]            # MAE minimizer on the grid
print(f'true w: 2.00, squared loss: {w_sq:.2f}, MAE: {w_mae:.2f}')
```

二十个点里只要有一个被污染，就把平方损失的斜率从 $2.00$ 一路拽到 $22.88$，而绝对误差的斜率则纹丝不动，仍是 $2.00$。在平方损失下，将近 $10{,}000$ 的一个误差压过了全部十九个干净点合在一起的拉力；在绝对误差下，它的拉力只按线性增长，因此十九个干净点轻易就把它否决了。哪一种行为可取，取决于我们预期标签中是哪一类噪声，这个问题我们将在 :numref:`subsec_normal_distribution_and_squared_loss` 里从第一性原理回答。

## 最小化损失（Minimizing the Loss）

当有 $d$ 个特征和 $n$ 个样例时，我们如何找到 $(\mathbf{w}^*, b^*)$？线性回归是机器学习中极少数既有精确闭式公式、又有可扩展迭代优化器的模型之一。把二者加以比较，就能看出深度学习为什么压倒性地偏好迭代的梯度方法。

### 正规方程（The Normal Equations）
:label:`subsec_linear-regression-analytic-solution`

首先，我们可以把标量偏置 $b$ 吸收进权重向量：在设计矩阵上追加一列常数 $1$，于是每个输入变成 $(\mathbf{x}^{(i)}, 1)^\top \in \mathbb{R}^{d+1}$，参数向量变成 $(\mathbf{w}, b)^\top \in \mathbb{R}^{d+1}$（或者等价地，我们可以用样本均值把 $\mathbf{X}$ 和 $\mathbf{y}$ 都中心化；见练习 :exref:`ex_linear-regression-centering`）。用这种增广记法写下 $\mathbf{X}$ 和 $\mathbf{w}$，损失就只是

$$L(\mathbf{w}) = \frac{1}{2n} \|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2.$$

只要 $\mathbf{X}^\top\mathbf{X}$ 可逆（这成立当且仅当 $\mathbf{X}$ 的各列线性无关（linearly independent），因而要求 $n \geq d$），我们就可以纯靠代数、配方法而不求导，找到它的全局最小值。定义 $\hat{\mathbf{w}} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$，从而 $\mathbf{X}^\top\mathbf{X}\hat{\mathbf{w}} = \mathbf{X}^\top\mathbf{y}$。在范数（norm）内部加上再减去 $\mathbf{X}\hat{\mathbf{w}}$，并把平方展开，得到

$$
\begin{aligned}
\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2
&= \|(\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}) + \mathbf{X}(\hat{\mathbf{w}} - \mathbf{w})\|_2^2 \\
&= \|\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}\|_2^2 + \|\mathbf{X}(\hat{\mathbf{w}} - \mathbf{w})\|_2^2 + 2(\mathbf{y} - \mathbf{X}\hat{\mathbf{w}})^\top\mathbf{X}(\hat{\mathbf{w}} - \mathbf{w}).
\end{aligned}
$$
:eqlabel:`eq_linreg-pythagoras`

看末尾的交叉项：

$$(\mathbf{y} - \mathbf{X}\hat{\mathbf{w}})^\top\mathbf{X} = (\mathbf{X}^\top\mathbf{y} - \mathbf{X}^\top\mathbf{X}\hat{\mathbf{w}})^\top = \mathbf{0}^\top.$$

它对*每一个* $\mathbf{w}$ 都恒等于零。剩下的是两个非负平方范数之和。第一项 $\|\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}\|_2^2$ 完全不依赖于 $\mathbf{w}$；第二项 $\|\mathbf{X}(\hat{\mathbf{w}} - \mathbf{w})\|_2^2$ 为零当且仅当 $\mathbf{w} = \hat{\mathbf{w}}$（因为 $\mathbf{X}$ 具有满列秩（full column rank））。因此 $\hat{\mathbf{w}}$ 是唯一的全局极小点。我们也可以经由微积分到达同一个方程：令梯度 $\nabla_{\mathbf{w}} L(\mathbf{w}) = -\frac{1}{n}\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\mathbf{w})$ 为零，便得到经典的*正规方程*：

$$\mathbf{X}^\top \mathbf{X}\, \mathbf{w}^* = \mathbf{X}^\top \mathbf{y}, \qquad \textrm{or} \qquad \mathbf{w}^* = (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{y}.$$

当 $\mathbf{X}$ 的各列线性相关（linearly dependent）时（例如两个特征冗余，或者 $d > n$），$\mathbf{X}^\top\mathbf{X}$ 是奇异（singular）的：最小二乘极小点仍然存在，但有无穷多个权重向量达到同一个最小损失（练习 :exref:`ex_linear-regression-singular-design-matrix`）。

在代码里，你几乎永远不该显式构造 $(\mathbf{X}^\top\mathbf{X})^{-1}$；专用的最小二乘求解器（`lstsq`）使用 QR 或 SVD 分解，数值稳定性好得多，代价却相近。让我们在 :numref:`sec_calculus` 的三点直线模型上验证正规方程，输入为 $0, 1, 2$，标签为 $1, 1, 0$，增广行为 $(1, \textrm{input})$，从而 $\hat{\mathbf{w}} = (w_1, w_2)^\top = (7/6, -1/2)^\top$ 先放截距、再放斜率。我们也检验残差向量 $\mathbf{r} = \mathbf{X}\hat{\mathbf{w}} - \mathbf{y} = (1/6, -1/3, 1/6)^\top$ 在 `float32` 精度下满足 $\mathbf{X}^\top\mathbf{r} = \mathbf{0}$：

```{.python .input #linear-regression-the-normal-equations}
%%tab pytorch
X = torch.tensor([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])  # rows (1, input)
y = torch.tensor([[1.0], [1.0], [0.0]])
w_hat = torch.linalg.lstsq(X, y).solution
r = X @ w_hat - y                                       # errors
print('w_hat:', tuple(round(float(v), 4) for v in w_hat[:, 0]))
print('r:', tuple(round(float(v), 4) for v in r[:, 0]))
print(f'max |X^T r|: {float((X.T @ r).abs().max()):.0e}')
```

```{.python .input #linear-regression-the-normal-equations}
%%tab tensorflow
X = tf.constant([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])  # rows (1, input)
y = tf.constant([[1.0], [1.0], [0.0]])
w_hat = tf.linalg.lstsq(X, y, fast=False)      # do not form X^T X
r = X @ w_hat - y                                      # errors
print('w_hat:', tuple(round(float(v), 4) for v in w_hat[:, 0]))
print('r:', tuple(round(float(v), 4) for v in r[:, 0]))
XTr = tf.transpose(X) @ r
print(f'max |X^T r|: {float(tf.reduce_max(tf.abs(XTr))):.0e}')
```

```{.python .input #linear-regression-the-normal-equations}
%%tab jax
X = jnp.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])  # rows (1, input)
y = jnp.array([[1.0], [1.0], [0.0]])
w_hat = jnp.linalg.lstsq(X, y)[0]
r = X @ w_hat - y                                    # errors
print('w_hat:', tuple(round(float(v), 4) for v in w_hat[:, 0]))
print('r:', tuple(round(float(v), 4) for v in r[:, 0]))
print(f'max |X^T r|: {float(jnp.abs(X.T @ r).max()):.0e}')
```

```{.python .input #linear-regression-the-normal-equations}
%%tab mxnet
X = mnp.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])  # rows (1, input)
y = mnp.array([[1.0], [1.0], [0.0]])
w_hat = mnp.linalg.lstsq(X, y, rcond=None)[0]
r = X @ w_hat - y                                    # errors
print('w_hat:', tuple(round(float(v), 4) for v in w_hat[:, 0]))
print('r:', tuple(round(float(v), 4) for v in r[:, 0]))
print(f'max |X^T r|: {float(mnp.abs(X.T @ r).max()):.0e}')
```

### 作为投影的最小二乘（Least Squares as Projection）

这些方程为什么叫*正规*方程？带有消失交叉项的恒等式 :eqref:`eq_linreg-pythagoras` 正是 $\mathbb{R}^n$ 中的勾股定理（:numref:`fig_linreg_projection`）。当 $\mathbf{w}$ 遍历 $\mathbb{R}^d$ 时，可能的预测向量 $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$ 扫出 $\mathbb{R}^n$ 的一个 $d$ 维子空间（subspace）：$\mathbf{X}$ 的列空间（column space）（或称张成（span））。观测到的标签向量 $\mathbf{y} \in \mathbb{R}^n$ 通常并不落在该子空间里，因为 $d$ 个特征列的任何线性组合都无法复现全部 $n$ 个带噪声的观测。

![最小二乘是 $\mathbb{R}^n$ 中的正交投影（orthogonal projection）。$\mathbf{X}$ 的列空间包含每一个预测向量 $\mathbf{X}\mathbf{w}$；离 $\mathbf{y}$ 最近的点是正交投影 $\hat{\mathbf{y}} = \mathbf{X}\hat{\mathbf{w}}$，其残差 $\mathbf{y} - \hat{\mathbf{y}}$ 垂直（法向）于 $\mathbf{X}$ 的每一列。](../img/mdl-linreg-projection.svg)
:label:`fig_linreg_projection`

最小化 $\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2$ 意味着在 $\mathbf{X}$ 的列空间中找到欧氏距离（Euclidean distance）意义下离 $\mathbf{y}$ 最近的点 $\hat{\mathbf{y}} = \mathbf{X}\hat{\mathbf{w}}$。按照初等几何，平坦子空间中的最近点是 $\mathbf{y}$ 到该子空间的*正交投影*：那个唯一的点，其差向量 $\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}$ 垂直（*法向*）于 $\mathbf{X}$ 的每一列。要求 $\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}$ 与 $\mathbf{X}$ 的所有列正交（orthogonal），写成 $\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}) = \mathbf{0}$，这正是正规方程。

### 小批量随机梯度下降（Minibatch Stochastic Gradient Descent）
:label:`subsec_linear-regression-minibatch-sgd`

既然线性回归有一行就能写下的解析解，为什么不就此停下？有两个障碍，使闭式解在现代深度学习中行不通：

1. **计算规模：**构造 $\mathbf{X}^\top\mathbf{X} \in \mathbb{R}^{d \times d}$ 花费 $O(nd^2)$ 次运算，求解这个 $d \times d$ 的方程组花费 $O(d^3)$。当数据集有数百万个样例、模型有数百万乃至数十亿个参数时，存储或求逆一个 $d \times d$ 的矩阵（matrix）完全不在考虑之内。
2. **非线性：**一旦我们用另一个目标替换平方损失（例如 :numref:`chap_classification` 中的交叉熵（cross-entropy）），或者堆叠非线性的隐藏层（hidden layer）（:numref:`chap_perceptrons`），闭式解就根本不存在了。

我们转而用*梯度下降*（gradient descent）及其随机变体，迭代地训练几乎每一个深度学习模型。回忆 :numref:`sec_calculus`，梯度 $\nabla L(\mathbf{w}, b)$ 指向损失最速上升的方向。朝*相反*方向迈步会降低损失，然而计算完整梯度 $\nabla L(\mathbf{w}, b) = \frac{1}{n}\sum_{i=1}^n \nabla l^{(i)}(\mathbf{w}, b)$ 需要把全部 $n$ 个训练样例过一遍，才能走出一步参数更新。当 $n = 10^7$ 时，全批量（batch）梯度下降慢如冰川，而且在统计上很浪费，因为在随机抽取的 100 个样例上取平均的梯度，已经是对一千万个样例之平均的一个可用估计。这个估计有多准，取决于样本的大小，而不取决于它所来自的数据集的大小。

*小批量随机梯度下降*（小批量 SGD）利用的正是这种统计冗余。在每一步 $t$，我们抽取一个由 $|\mathcal{B}|$ 个样例组成的小随机*小批量* $\mathcal{B}_t \subset \{1, \ldots, n\}$，只在 $\mathcal{B}_t$ 上对损失梯度取平均，并用一个正的*学习率*（learning rate）（步长） $\eta > 0$ 更新参数：

$$(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \frac{\eta}{|\mathcal{B}|} \sum_{i \in \mathcal{B}_t} \partial_{(\mathbf{w}, b)}\, l^{(i)}(\mathbf{w}, b).$$

因为 $\mathcal{B}_t$ 是从训练集中均匀抽取的，小批量梯度是真实全批量梯度的一个*无偏估计量*（unbiased estimator），其标准误差（standard error）按 $1/\sqrt{|\mathcal{B}|}$ 衰减。对于平方损失 :eqref:`eq_mse` 下的线性回归，把 $l^{(i)} = \frac{1}{2}(\mathbf{w}^\top\mathbf{x}^{(i)} + b - y^{(i)})^2$ 显式求导，便得到更新规则

$$
\begin{aligned}
\mathbf{w} &\leftarrow \mathbf{w} - \frac{\eta}{|\mathcal{B}|} \sum_{i \in \mathcal{B}_t} \mathbf{x}^{(i)} \left(\mathbf{w}^\top \mathbf{x}^{(i)} + b - y^{(i)}\right),\\
b &\leftarrow b - \frac{\eta}{|\mathcal{B}|} \sum_{i \in \mathcal{B}_t} \left(\mathbf{w}^\top \mathbf{x}^{(i)} + b - y^{(i)}\right).
\end{aligned}
$$
:eqlabel:`eq_linreg_batch_update`

看每一项在做什么：标量 $\mathbf{w}^\top\mathbf{x}^{(i)} + b - y^{(i)}$ 是样例 $i$ 上带符号的预测误差。如果模型预测偏高（$\hat{y}^{(i)} > y^{(i)}$），更新就从 $\mathbf{w}$ 中减去 $\mathbf{x}^{(i)}$ 的一个倍数，并把 $b$ 往下推一推，使下一次预测更靠近 $y^{(i)}$。还要注意概念上的区分：$\mathbf{w}$ 和 $b$ 是由优化学到的*模型参数*，而小批量大小 $|\mathcal{B}|$ 和学习率 $\eta$ 是训练开始之前选定的*超参数*（hyperparameter）（并在留出的验证（validation）数据上调节，如我们在 :numref:`sec_generalization_basics` 中所讨论的）。

### 梯度噪声与学习率（Gradient Noise and the Learning Rate）

小批量 SGD 的轨迹与全批量梯度下降相比如何？考虑经验损失 $L(\mathbf{w})$ 在最小二乘解 $\hat{\mathbf{w}}$ 周围的等高线（:numref:`fig_linreg_gd_sgd`）。全批量梯度下降在每一步计算 $L$ 在全部 $n$ 个样例上的梯度，平滑地穿过椭圆等高线，走进最小值 $\hat{\mathbf{w}}$（只要 $\eta$ 不至于大到越过它并发散）。

小批量 SGD 走的是另一条路。即便在全局最小值 $\hat{\mathbf{w}}$ 处，全部 $n$ 个样例上的平均梯度为零，单个带噪声的样例仍然有非零残差 $\hat{y}^{(i)} - y^{(i)} \neq 0$。一个随机小批量 $\mathcal{B}_t$ 的逐样例梯度几乎从不会恰好抵消为零。因此，在常数学习率 $\eta$ 下，小批量 SGD 迅速下降到 $\hat{\mathbf{w}}$ 的一个小邻域，然后在 $\hat{\mathbf{w}}$ 周围的一个*噪声球*（noise ball）里永不停歇地波动，该球半径的平方按 $\eta / |\mathcal{B}|$ 缩放。

![全批量梯度下降（黑色）沿着 $L$ 的梯度平滑前进，到达最小值 $\hat{\mathbf{w}}$，每一步要把全部 $n$ 个样例过一遍。小批量 SGD（彩色）用带噪声的梯度估计，每一遍走出 $n/|\mathcal{B}|$ 步廉价的更新，迅速下降到 $\hat{\mathbf{w}}$ 周围的一个小噪声球；把学习率降到四分之一（右图）会缩小这个球。](../img/mdl-linreg-gd-sgd.svg)
:label:`fig_linreg_gd_sgd`

把 $\eta$ 减半或把 $|\mathcal{B}|$ 加倍，都会缩小那个终态噪声球，而在训练过程中让 $\eta \to 0$ 衰减，则使迭代点落到 $\hat{\mathbf{w}}$ 上（:numref:`chap_optimization`）。然而在实践中，把训练损失压到小数点后十位很少是可取的：我们的最终目标是在*未见*数据上的低误差，而且因为 $\hat{\mathbf{w}}$ 本身就以 $1/\sqrt{n}$ 量级的统计估计误差偏离真实的总体参数，落在该统计不确定性之内的一点优化抖动，对泛化（generalization）毫无代价。

### 为速度而向量化（Vectorization for Speed）

实现小批量更新 :eqref:`eq_linreg_batch_update` 时，你绝不该在 Python 里把样例 $i \in \mathcal{B}_t$ 逐个循环。我们改为把计算*向量化*，把整个小批量的前向传播（forward pass）和梯度步表达成数组与矩阵运算，派发给在 SIMD 向量单元或 GPU 核心上并行运行的 C++/CUDA 库。

为了亲眼看到差别，让我们给预测 $n = 1{,}000$ 个样例的标签做基准测试，权重为 $\mathbf{w} = (2, -3.4)^\top$，偏置为 $b = 4.2$：先在 Python 的 `for` 循环里一次一个样例，再用单个矩阵乘积 `X @ w + b` 一次处理全部 $1{,}000$ 个样例：

```{.python .input #linear-regression-vectorization-for-speed-1}
%%tab pytorch
n = 1000
X = torch.ones(n, 2)                # the values do not affect the timing
w = torch.tensor([[2.0], [-3.4]])
b = 4.2
# Wait until the device has finished (CUDA runs asynchronously)
wait = lambda x: torch.cuda.synchronize() if torch.cuda.is_available() else None
```

```{.python .input #linear-regression-vectorization-for-speed-1}
%%tab tensorflow
n = 1000
X = tf.ones((n, 2))                 # the values do not affect the timing
w = tf.constant([[2.0], [-3.4]])
b = 4.2
# Wait until all devices have finished (a GPU runs asynchronously)
wait = lambda x: tf.test.experimental.sync_devices()
```

```{.python .input #linear-regression-vectorization-for-speed-1}
%%tab jax
n = 1000
X = jnp.ones((n, 2))                # the values do not affect the timing
w = jnp.array([[2.0], [-3.4]])
b = 4.2
wait = jax.block_until_ready        # JAX returns before it has finished
```

```{.python .input #linear-regression-vectorization-for-speed-1}
%%tab mxnet
n = 1000
X = mnp.ones((n, 2))                # the values do not affect the timing
w = mnp.array([[2.0], [-3.4]])
b = 4.2
wait = lambda x: npx.waitall()      # MXNet returns before it has finished
```

我们的计时辅助函数 `seconds` 先跑一次热身调用（以吸收一次性的启动和 JIT 编译代价），并在停表之前调用 `wait`，因为 GPU 和加速器框架（framework）会异步派发运算，并且可能在硬件仍在计算时就返回 Python。

```{.python .input #linear-regression-vectorization-for-speed-2}
def seconds(f):
    """Time one call of f, after a warm-up call."""
    wait(f())
    start = time.perf_counter()
    wait(f())
    return time.perf_counter() - start
```

```{.python .input #linear-regression-vectorization-for-speed-3}
loop = seconds(lambda: [X[i:i + 1] @ w + b for i in range(n)])
vectorized = seconds(lambda: X @ w + b)
print(f'one example at a time: {loop * 1e3:8.3f} ms')
print(f'all examples at once:  {vectorized * 1e3:8.3f} ms')
print(f'speedup: {loop / vectorized:.0f}x')
```

即便两条路径做的是同样的算术，在单次向量化调用中算出全部 $1{,}000$ 个预测也要快上数百倍。循环在每一个样例上都要付出 Python 解释器开销和计算核（kernel）启动延迟，而矩阵乘法只付一次这种开销，再把整个批量交给一个编译好的线性代数例程。贯穿本书，在小批量上向量化——把 $n$ 个内积（inner product） $\mathbf{w}^\top\mathbf{x}^{(i)}$ 变成一个矩阵–向量乘积 $\mathbf{X}\mathbf{w}$——是写出快速深度学习代码最重要的一个习惯。

## 平方损失与高斯噪声（Squared Loss and Gaussian Noise）
:label:`subsec_normal_distribution_and_squared_loss`

到目前为止，我们用几何上的方便和干净的导数来引出平方误差损失 $\frac{1}{2}(\hat{y} - y)^2$。现在让我们问 Gauss 那个更深层的问题：*关于数据的何种概率假设，使最小化平方误差成为统计上最优的做法？*

### 正态分布（The Normal Distribution）

回忆均值 $\mu$、方差（variance） $\sigma^2$（标准差（standard deviation） $\sigma$）的正态（normal）分布，其概率密度（probability density）为

$$p(x) = \frac{1}{\sqrt{2 \pi \sigma^2}} \exp\left(-\frac{1}{2 \sigma^2} (x - \mu)^2\right).$$

这一密度构成一条以 $\mu$ 为中心的对称钟形曲线，宽度由标准差 $\sigma$ 设定（大约 68% 的概率（probability）落在均值的 $\sigma$ 之内，大约 95% 落在 $2\sigma$ 之内）。因为*平方*偏差 $(x - \mu)^2$ 出现在负指数里面，极端偏差几乎不可能：离均值 $5\sigma$ 的值，其密度是峰值处的 $e^{-12.5} \approx 4 \times 10^{-6}$ 倍。我们写 $\epsilon \sim \mathcal{N}(\mu, \sigma^2)$ 来表示一个正态分布的随机变量（random variable）。因为许多微小的独立（independent）扰动之和会趋向正态分布（:numref:`subsec_mdl-gaussian-clt`），高斯分布是表现良好的测量噪声的自然默认模型。

形式上，带加性高斯噪声的线性回归假设每一个观测标签都是线性信号加上一个独立的正态噪声项：

$$y = \mathbf{w}^\top \mathbf{x} + b + \epsilon, \quad \epsilon \sim \mathcal{N}(0, \sigma^2).$$

在这个模型下，条件均值（conditional mean） $\mathbb{E}[y \mid \mathbf{x}]$ 确实是 $\mathbf{w}^\top \mathbf{x} + b$（与 :numref:`subsec_linear_model` 一致），而且标签在每一个输入 $\mathbf{x}$ 处都以同一个噪声尺度 $\sigma$ 对称地散布在直线周围（:numref:`fig_linreg_gaussian_noise`）。

![高斯噪声模型。对每一个输入 $x$，标签 $y$ 从以直线 $wx + b$ 为中心的正态密度 $p(y \mid x)$ 中抽取，各处宽度相同。](../img/mdl-linreg-gaussian-noise.svg)
:label:`fig_linreg_gaussian_noise`


### 最大似然（Maximum Likelihood）

在这个加性高斯噪声模型下，给定特征 $\mathbf{x}$，观测标签 $y$ 的条件分布（conditional distribution）是正态的，均值为 $\mathbf{w}^\top\mathbf{x} + b$，方差为 $\sigma^2$：

$$P(y \mid \mathbf{x}) = \frac{1}{\sqrt{2 \pi \sigma^2}} \exp\left(-\frac{1}{2 \sigma^2} (y - \mathbf{w}^\top \mathbf{x} - b)^2\right).$$

按照*最大似然*原理，我们应当选择 $(\mathbf{w}, b)$，以最大化在给定 $\{\mathbf{x}^{(1)}, \ldots, \mathbf{x}^{(n)}\}$ 时观测到整个数据集 $\{y^{(1)}, \ldots, y^{(n)}\}$ 的条件概率密度。假设样例是独立抽取的，数据集的似然（likelihood）就分解成乘积 $\prod_{i=1}^n P(y^{(i)} \mid \mathbf{x}^{(i)})$。最大化一个正的乘积，等价于最小化它的负对数，即*负对数似然*（negative log-likelihood）：

$$-\log P(\mathbf{y} \mid \mathbf{X}) = \sum_{i=1}^n \frac{1}{2} \log(2 \pi \sigma^2) + \frac{1}{2 \sigma^2} \sum_{i=1}^n \left(y^{(i)} - \mathbf{w}^\top \mathbf{x}^{(i)} - b\right)^2.$$

仔细看右边的两项。第一项 $\frac{n}{2}\log(2\pi\sigma^2)$ 完全不依赖于 $\mathbf{w}$ 或 $b$。第二项正是 $\frac{n}{\sigma^2} L(\mathbf{w}, b)$，也就是我们的均方误差（mean squared error）损失乘上正常数 $n/\sigma^2$。因此，最小化平方误差损失，就给出独立同方差（homoscedastic）高斯噪声下 $(\mathbf{w}, b)$ 的*最大似然估计量*（maximum-likelihood estimator），无论 $\sigma^2$ 取何值。

### 从噪声模型选择损失（Choosing a Loss from a Noise Model）
:label:`subsec_linreg-loss-menu`

当噪声*不是*高斯时，平方损失在做什么？答案完全不需要似然。固定一个输入 $\mathbf{x}$，问哪一个数 $c$ 最小化期望（expectation）平方误差 $\mathbb{E}[(y - c)^2 \mid \mathbf{x}]$。令导数 $2(c - \mathbb{E}[y \mid \mathbf{x}])$ 为零，得到条件均值 $c = \mathbb{E}[y \mid \mathbf{x}]$，对任何方差有限的噪声分布都成立。期望绝对误差 $\mathbb{E}[|y - c| \mid \mathbf{x}]$ 则改由条件*中位数*（median）最小化。把它倾斜，使低估一个单位的代价为 $q$、高估一个单位的代价为 $1 - q$，极小点就变成 $q$-分位数（quantile）；那些更常需要 90% 需求水平而不是均值的预测者，称之为*弹球损失*（pinball loss）。:numref:`subsec_linear-regression-loss-function` 里那个被污染的标签已经显示了这一差别：均值会跟着一个巨大的值走，中位数则置之不理。因此，选择一种损失，就是在选择模型所预测的是 $y$ 的哪一个统计量，无论噪声最终是什么。

最大似然这一联系，还为高斯噪声*并不是*现实的正确模型时设计损失函数，添上了一份有原则的配方（:numref:`fig_linreg-loss-menu`）：

| 输出类型 | 噪声模型 | 损失（负对数似然） | 所预测的统计量 |
|:--|:--|:--|:--|
| 实值，表现良好的噪声 | 高斯 | 平方误差（本节） | $y$ 的均值 |
| 实值，离群点（outlier）或重尾（heavy tail） | 拉普拉斯（Laplace） | 绝对误差（练习 :exref:`ex_linear-regression-laplace-noise`） | $y$ 的中位数 |
| 正值，乘性（multiplicative）波动（价格） | $\log y$ 上的高斯 | $\log y$ 上的平方误差（练习 :exref:`ex_linear-regression-beyond-gaussian-noise`） | $\log y$ 的均值 |
| 计数（销量、到达） | 泊松（Poisson） | $\nu(\mathbf{x}) - y \log \nu(\mathbf{x})$（练习 :exref:`ex_linear-regression-counting-apples`） | $y$ 的均值 |

- **重尾离群点（拉普拉斯噪声 $\rightarrow$ $\ell_1$ 损失）：**如果偶尔被污染的测量产生狂野的离群点，$(\hat{y} - y)^2$ 的二次增长会让单个坏数据点把拟合直线拽向自己。用拉普拉斯分布 $p(\epsilon) = \frac{1}{2\tau}\exp(-|\epsilon|/\tau)$ 以更重的指数尾来为噪声建模，就把负对数似然变成*绝对误差*（$\ell_1$）损失 $|\hat{y} - y|$（练习 :exref:`ex_linear-regression-laplace-noise`），无论离群点坐得有多远，其梯度的幅度都是常数 $\pm 1$。
- **把光滑的最优与离群稳健性结合起来（Huber 损失（Huber loss））：**因为 $|\hat{y} - y|$ 在零处有一个尖角，导数在 $-1$ 与 $+1$ 之间跳动，实践者常常使用 *Huber 损失*，它把小残差（$|\hat{y} - y| \leq \delta$）上的二次碗接到大残差（$|\hat{y} - y| > \delta$）上的线性斜坡。
- **计数数据（泊松噪声）：**当目标 $y \in \{0, 1, 2, \ldots\}$ 是离散计数（例如每天的顾客到达数）时，泊松似然导出它自己的凸（convex）负对数似然（练习 :exref:`ex_linear-regression-counting-apples`）。

![三种回归损失函数（右），以及前两种在最大似然下所对应的噪声密度 $p(\epsilon) \propto \exp(-l(\epsilon))$（左）：平方误差（高斯）与绝对误差（拉普拉斯），Huber 损失介于二者之间。对数尺度的插图显示更重的拉普拉斯尾。](../img/mdl-linreg-loss-menu.svg)
:label:`fig_linreg-loss-menu`

## 作为神经网络的线性回归（Linear Regression as a Neural Network）

为了把线性回归接到后面各章的深度架构上，我们可以把它画成单层神经网络（neural network）（:numref:`fig_single_neuron`）。图中把输入特征 $x_1, \ldots, x_d$ 画成*输入层*（input layer）里的节点，每一个都以自己的突触权重（synaptic weight） $w_1, \ldots, w_d$ 连到*输出层*（output layer）里的单个计算单元 $o_1$，该单元把加权输入求和，加上偏置 $b$，并发出 $\hat{y} = o_1$。

![线性回归是一个单层神经网络（单个的人工神经元）。](../img/singleneuron.svg)
:label:`fig_single_neuron`

按照惯例，我们只计数那些持有可调参数的层，因此线性回归是一个*单层*网络。因为每一个输入特征都连到输出节点，这一层称为*全连接层*（或称*稠密层*（dense layer））。皮层中的单个神经元同样在其树突上整合来自成千上万个突触的加权信号，这一类比启发了 McCulloch 和 Pitts 这样的早期先驱 :cite:`McCulloch.Pitts.1943`，不过本书始终关注的是把这样的层复合成深度网络的数学与工程。

## 小结

线性回归经由特征的仿射组合 $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$ 预测一个连续目标，并用均方误差 $L(\mathbf{w}, b) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2$ 为失配计分。从几何上看，闭式正规方程 $\mathbf{X}^\top\mathbf{X}\mathbf{w}^* = \mathbf{X}^\top\mathbf{y}$ 把 $\mathbf{y}$ 正交地投影到 $\mathbf{X}$ 的列空间上，但构造并求解那个 $d \times d$ 的方程组要花费 $O(nd^2 + d^3)$ 次运算，而且不能推广到非线性网络。小批量随机梯度下降则在小的随机批量 $\mathcal{B}_t$ 上用向量化的矩阵运算更新参数，每步以 $O(|\mathcal{B}|d)$ 的工作量迅速下降到最优点周围的一个小噪声球。从统计上看，最小化平方误差就是加性高斯噪声下的最大似然估计；用更重尾或离散的分布替换高斯模型，会得到绝对误差和泊松负对数似然之类的替代损失。

## 练习

1. **截距与中心化。**给每一个输入追加一个常数特征 $1$，就把仿射模型 $\mathbf{w}^\top \mathbf{x} + b$ 变成 $(\mathbf{x}, 1)$ 上的线性模型。中心化数据则以另一种方式去掉偏置。设 $\bar{\mathbf{x}}$ 和 $\bar{y}$ 是特征与标签在训练集上的平均。
    1. 证明平方损失的每一个极小点 $(\hat{\mathbf{w}}, \hat{b})$ 都满足 $\hat{b} = \bar{y} - \hat{\mathbf{w}}^\top \bar{\mathbf{x}}$，并由此得出：带偏置的最小二乘拟合，其误差 $\hat{y}^{(i)} - y^{(i)}$ 之和为零。
    1. 证明 $\hat{\mathbf{w}}$ 是对中心化数据 $(\mathbf{x}^{(i)} - \bar{\mathbf{x}},\, y^{(i)} - \bar{y})$ 的一个不带偏置的最小二乘拟合。
   :exlabel:`ex_linear-regression-centering`

1. **拉普拉斯噪声。**假设加性噪声 $\epsilon$ 服从尺度为 $1$ 的拉普拉斯分布（见 :numref:`sec_mdl-distributions`），也就是 $p(\epsilon) = \frac{1}{2} \exp(-|\epsilon|)$。
    1. 写出该模型下数据的负对数似然 $-\log p(\mathbf y \mid \mathbf X)$。
    1. 判断是否存在闭式解。
    1. 按 :eqref:`eq_linreg_batch_update` 的形式，写出该损失下 $(\mathbf{w}, b)$ 的小批量随机梯度下降更新；在 $|\cdot|$ 没有导数的零点处用 $0$，其余地方用它的斜率 $\operatorname{sign}(\cdot) = \pm 1$。这种替代称为*次梯度*（subgradient）。比较在该损失下与在平方损失下，每个样例的贡献大小如何依赖于它的误差。
    1. [code] 把这一更新用于 :numref:`subsec_linear-regression-loss-function` 中被污染标签的数据，拟合过原点的直线，每一步都使用全部数据集，学习率为 0.002，从 $w = 0$ 出发走 2,000 步。绝对误差的极小点恰好是 $w = 2$。迭代点停在哪里？解释它们为什么不停在极小点上，并提出一个修正。
   :exlabel:`ex_linear-regression-laplace-noise`

1. **高斯噪声之外。**假设你用回归来估计房屋或股票的价格。
    1. 把价格直接建模为 $y = \mathbf{w}^\top \mathbf{x} + b + \epsilon$，其中 $\epsilon \sim \mathcal{N}(0, \sigma^2)$，并取 $\sigma = 100{,}000$ 美元。计算模型赋给一栋预测价格为 $50{,}000$ 美元的房屋以负价格的概率。解释为什么没有哪一个 $\sigma$ 能同时适合这栋房屋和一栋预测价格为 $5{,}000{,}000$ 美元的房屋。
    1. 现在对价格的对数做回归，$\log \textrm{price} = \mathbf{w}^\top \mathbf{x} + b + \epsilon$，其中 $\epsilon \sim \mathcal{N}(0, \sigma^2)$ 现在作用在对数尺度上。计算价格的条件均值和标准差，并证明它们的比值不依赖于 $\mathbf{x}$。判断 $\exp(\mathbf{w}^\top \mathbf{x} + b)$ 是否为价格的无偏预测。同一种建模选择构成期权定价的 Black--Scholes 模型 :cite:`Black.Scholes.1973`。
   :exlabel:`ex_linear-regression-beyond-gaussian-noise`

1. **数苹果。**假设我们想用回归来估计一家杂货店售出的苹果*数量*。
    1. 指出高斯加性噪声模型用于这样一个目标时的问题。
    1. [泊松分布](https://en.wikipedia.org/wiki/Poisson_distribution)为计数建模。它由 $p(k \mid \nu) = \nu^k e^{-\nu}/k!$ 给出，其中 $\nu > 0$ 是速率（rate），$k \in \{0, 1, 2, \ldots\}$ 是观测到的计数。证明 $\mathbb{E}[k] = \nu$。
    1. 推导计数 $k$ 在依赖于特征的速率 $\nu(\mathbf{x})$ 下的负对数似然，丢掉不依赖于参数的项，并对照 :numref:`subsec_linreg-loss-menu` 中的表来检验。
    1. 比较参数化 $\nu(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$ 与 $\log \nu(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$。对每一种，判断是否对所有输入和参数都有 $\nu(\mathbf{x}) > 0$，并陈述这对（c）中损失的后果。对第二种参数化，把该损失用 $(\mathbf{w}, b)$ 写出来。
   :exlabel:`ex_linear-regression-counting-apples`

1. [code] **噪声球的大小。**生成 $n = 1{,}000$ 个样例，两个特征取自 $\mathcal{N}(0, 1)$，标签为 $y = \mathbf{x}^\top \mathbf{w}^* + \epsilon$，其中 $\mathbf{w}^* = (2, -3.4)$，$\epsilon \sim \mathcal{N}(0, 1)$，并用 `lstsq` 计算最小二乘解 $\hat{\mathbf{w}}$。
    1. 从 $\hat{\mathbf{w}}$ 出发、不带偏置地运行小批量 SGD，小批量为 10，$\eta = 0.1$，共 20,000 步。估计迭代点到 $\hat{\mathbf{w}}$ 的均方距离 $\mathbb{E}\|\mathbf{w} - \hat{\mathbf{w}}\|^2$。
    1. 对 $\eta \in \{0.05, 0.025\}$ 以及小批量大小 20 和 40 重复。检验均方距离大致正比于 $\eta / |\mathcal{B}|$。
    1. 为什么这个距离不依赖于 $\hat{\mathbf{w}}$ 离 $\mathbf{w}^*$ 有多远？如果标签完全没有噪声，会有什么改变？


1. **奇异的设计矩阵。** ● 满列秩使最小二乘极小点唯一。现在反过来假设 $\mathbf{X}^\top \mathbf{X}$ 是奇异的。
    1. 证明 $\|\mathbf{y} - \mathbf{X}\mathbf{w}\|^2$ 的极小点仍然存在，并刻画全部极小点的集合。
    1. 把奇异值分解（singular value decomposition）写成 $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$，其中 $\mathbf{U}$ 与 $\mathbf{V}$ 正交，$\boldsymbol{\Sigma}$ 是由非负奇异值构成的矩形对角阵。Moore--Penrose 伪逆（Moore--Penrose pseudoinverse）为

       $$\mathbf{X}^{\dagger} = \mathbf{V}\boldsymbol{\Sigma}^{\dagger}\mathbf{U}^\top,$$

       其中 $\boldsymbol{\Sigma}^{\dagger}$ 把 $\boldsymbol{\Sigma}$ 转置，并对其非零元取倒数。证明 $\mathbf{X}^{\dagger}\mathbf{y}$ 是（a）那个集合里范数最小的极小点。
    1. 从 $\mathbf{w} = \mathbf{0}$ 出发，梯度下降收敛到哪一个极小点？说明答案对小批量随机梯度下降是否改变。
   :exlabel:`ex_linear-regression-singular-design-matrix`

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/40)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/258)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/259)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17973)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §2.1]{.kicker}

线性回归：理论、几何与随机优化<br>
**仿射模型 · 平方损失 · 正规方程 · 正交投影 · 小批量 SGD · 高斯最大似然估计（MLE）**
:::
:::

::: {.slide title="从特征预测连续的量"}
[动机与问题表述]{.kicker}

回归从观测到的协变量预测一个连续的数值目标：

::: {.cols .vc}
::: {.col}
- **具体任务：**根据 $n$ 笔历史成交的训练记录 $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$，估计一栋房屋（$150\text{ m}^2$，建于 $20\text{ years}$ 之前）的售价 $y \in \mathbb{R}$。
- **特征与标签：**每个样例 $i$ 由特征向量 $\mathbf{x}^{(i)} = (x_1^{(i)}, \ldots, x_d^{(i)})^\top \in \mathbb{R}^d$ 和一个观测到的标量目标 $y^{(i)} \in \mathbb{R}$ 描述。
- **核心假设：**平均而言，目标随特征的仿射组合而变化，再加上未被建模的测量噪声。

::: {.d2l-note}
把一张平面拟合到历史成交上，就得到一条闭式的定价规则，它立刻就能推广到任何一栋未见的房屋 $\mathbf{x}$。
:::
:::

::: {.col .fig .big}
![](../img/mdl-linreg-house-prices.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="仿射模型：权重与偏置"}
[模型类]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{y} = w_1 x_1 + \cdots + w_d x_d + b = \mathbf{w}^\top \mathbf{x} + b$$

- **边际斜率（$\mathbf{w} \in \mathbb{R}^d$）：**取 $w_{\textrm{area}} = 3{,}000\text{ \$/m}^2$、$w_{\textrm{age}} = -1{,}000\text{ \$/yr}$，每多一平方米加上 $\$3{,}000$，每增加一年房龄减去 $\$1{,}000$。
- **截距 / 偏置（$b \in \mathbb{R}$）：**取 $b = \$50{,}000$，我们那栋 $150\text{ m}^2$、房龄 $20$ 年的房屋定价为 $\$480{,}000$；保留 $b$ 使拟合超平面（hyperplane）不必经过原点 $\mathbf{x} = \mathbf{0}$。
:::

::: {.col .fig}
@fig:ch02-lr-affine-plane
:::
:::
:::

::: {.slide title="用设计矩阵在数据集上向量化"}
[矩阵表述]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b = \tilde{\mathbf{X}}\tilde{\mathbf{w}}$$

- **形状对齐：**设计矩阵 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 乘以列向量 $\mathbf{w} \in \mathbb{R}^{d \times 1}$ 得到形状为 $(n, 1)$ 的 $\mathbf{X}\mathbf{w}$，广播再把 $b$ 加到全部 $n$ 行上。
- **吸收偏置：**追加一个全 1 列 $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}] \in \mathbb{R}^{n \times (d+1)}$，就把仿射映射归约成单个矩阵乘积 $\tilde{\mathbf{X}}\tilde{\mathbf{w}}$。
:::

::: {.col .fig}
@fig:ch02-lr-design-matrix
:::
:::
:::

::: {.slide title="平方误差损失函数"}
[度量失配]{.kicker}

我们通过在训练集上对垂直残差的平方取一半再平均，来量化预测 $\hat{y}^{(i)}$ 与观测目标 $y^{(i)}$ 有多接近：

::: {.cols .vc}
::: {.col}
$$L(\mathbf{w}, b) = \frac{1}{2n} \sum_{i=1}^{n} \bigl(\hat{y}^{(i)} - y^{(i)}\bigr)^2$$

- **残差（$r^{(i)} = \hat{y}^{(i)} - y^{(i)}$）：**直线上的预测点与观测数据点之间带符号的垂直间隙。
- **为什么要 $1/2$ 这个因子：**纯粹是代数上的方便——它消掉求导时掉下来的那个 $2$，使 $\operatorname{argmin}_{\mathbf{w}, b} L(\mathbf{w}, b)$ 保持不变。
- **为什么要除以 $n$：**按样本量归一化，使损失及其梯度的数值大小在数据集规模改变时保持不变。
:::

::: {.col .fig}
![](../img/fit-linreg.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="陷阱：平方损失对离群点敏感"}
[统计失效模式]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-loss-function

- **二次拉力对单位投票：**把单个标签污染成 $10{,}000$，就把最小二乘斜率从 $2.00$ 拽到 $22.88$，而平均绝对误差（$\frac{1}{n}\sum_i |\hat{y}^{(i)} - y^{(i)}|$）把每个离群点的次梯度限制在 $\pm 1$，并保住 $w = 2.00$。
:::

::: {.col .fig}
@fig:ch02-lr-outlier-pull
:::
:::
:::

::: {.slide title="闭式解：正规方程"}
[解析优化]{.kicker}

在增广记法 $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}] \in \mathbb{R}^{n \times (d+1)}$ 下，经验损失是一个凸的二次碗 $L(\tilde{\mathbf{w}}) = \frac{1}{2n}\|\tilde{\mathbf{X}}\tilde{\mathbf{w}} - \mathbf{y}\|_2^2$：

$$\nabla_{\tilde{\mathbf{w}}} L(\tilde{\mathbf{w}}) = \frac{1}{n}\tilde{\mathbf{X}}^\top\bigl(\tilde{\mathbf{X}}\tilde{\mathbf{w}} - \mathbf{y}\bigr) = \mathbf{0} \quad\Longleftrightarrow\quad \tilde{\mathbf{X}}^\top \tilde{\mathbf{X}}\, \hat{\tilde{\mathbf{w}}} = \tilde{\mathbf{X}}^\top \mathbf{y}$$

- **勾股分解：**对任一候选 $\tilde{\mathbf{w}}$，把 $\|\mathbf{y} - \tilde{\mathbf{X}}\tilde{\mathbf{w}}\|_2^2$ 在某个解 $\hat{\tilde{\mathbf{w}}}$ 附近展开，得到 $\|\mathbf{y} - \tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}}\|_2^2 + \|\tilde{\mathbf{X}}(\hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}})\|_2^2$，因为交叉项 $(\mathbf{y} - \tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}})^\top\tilde{\mathbf{X}}$ 恒为零。
- **唯一性条件：**当 $\tilde{\mathbf{X}}$ 的 $d + 1$ 列线性无关（要求 $n \geq d + 1$）时，Gram 矩阵（Gram matrix） $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$ 严格正定（positive definite），且 $\hat{\tilde{\mathbf{w}}} = (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\mathbf{y}$ 是唯一的。
- **共线性（collinearity）（$d > n$ 或重复特征）：**当 $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$ 奇异时，无穷多个权重向量达到完全相同的最小损失；`lstsq` 经由 QR 或 SVD 返回最小范数解 $\tilde{\mathbf{X}}^\dagger \mathbf{y}$。
:::

::: {.slide title="算例与矩阵求逆的数值陷阱"}
[代码中的正规方程]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-the-normal-equations

- **为什么永不构造 `inv(X.T @ X)`：**乘出 $\mathbf{X}^\top\mathbf{X}$ 会使条件数（condition number）平方，$\kappa(\mathbf{X}^\top\mathbf{X}) = \kappa(\mathbf{X})^2$；专用求解器（`lstsq`）直接对 $\mathbf{X}$ 做 QR 或 SVD 分解，花费 $O(nd^2)$ 次浮点运算（FLOPs）。
:::

::: {.col .fig}
@fig:ch02-lr-qr-vs-gram
:::
:::
:::

::: {.slide title="几何观点：最小二乘作为正交投影"}
[它们为什么叫“正规”方程]{.kicker}

在观测空间 $\mathbb{R}^n$ 中，让 $\tilde{\mathbf{w}} \in \mathbb{R}^{d+1}$ 变化，会扫出一个 $(d+1)$ 维的平坦子空间——列空间 $\operatorname{col}(\tilde{\mathbf{X}})$：

::: {.cols .vc}
::: {.col}
- **子空间中的最近点：**带噪声的 $\mathbf{y} \in \mathbb{R}^n$ 几乎从不落在 $\operatorname{col}(\tilde{\mathbf{X}})$ 里；最小化 $\|\mathbf{y} - \tilde{\mathbf{X}}\tilde{\mathbf{w}}\|_2^2$ 找到最近点 $\hat{\mathbf{y}} = \tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}}$。
- **残差的正交性：**从 $\mathbf{y}$ 到该子空间的最短线段与之垂直（*法向*），因此 $\mathbf{r} = \hat{\mathbf{y}} - \mathbf{y}$ 满足：
  $$\tilde{\mathbf{X}}^\top \mathbf{r} = \mathbf{0}$$
- **残差之和为零：**因为偏置列 $\mathbf{1}$ 落在 $\operatorname{col}(\tilde{\mathbf{X}})$ 中，对每一个带截距的最小二乘拟合都有 $\mathbf{1}^\top\mathbf{r} = \sum_{i=1}^n r^{(i)} = 0$。
:::

::: {.col .fig .big}
![](../img/mdl-linreg-projection.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="深度学习为什么改用小批量 SGD"}
[从闭式到迭代优化]{.kicker}

::: {.cols .vc}
::: {.col}
- **参数的三次缩放（$O(nd^2 + d^3)$）：**在 $d = 10^8$ 个参数时，存储一个 $d \times d$ 的 Gram 矩阵需要 $40\text{ petabytes}$ 的内存。
- **数据集冗余（$n \gg |\mathcal{B}|$）：**全批量梯度下降在移动一次之前要读取全部 $n = 10^7$ 个样例，而 $|\mathcal{B}| = 64$ 个随机样例已经指向几乎相同的下降方向。
- **没有解析解的深度模型：**交叉熵和非线性隐藏层不存在闭式正规方程。
:::

::: {.col .fig .big}
@fig:ch02-lr-scaling-cost
:::
:::
:::

::: {.slide title="小批量随机梯度下降的机制"}
[主力更新规则]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{w} \leftarrow \mathbf{w} - \frac{\eta}{|\mathcal{B}|} \sum_{i \in \mathcal{B}_t} \mathbf{x}^{(i)} \bigl(\mathbf{w}^\top \mathbf{x}^{(i)} + b - y^{(i)}\bigr)$$

- **由误差驱动的修正：**每个样例 $i \in \mathcal{B}_t$ 都沿着 $-\mathbf{x}^{(i)}$ 拉动 $\mathbf{w}$，比例是它的残差 $r^{(i)} = \hat{y}^{(i)} - y^{(i)}$。
- **无偏估计量：**均匀抽样给出 $\mathbb{E}[\nabla L_{\mathcal{B}_t}] = \nabla L$，标准误差 $\propto 1/\sqrt{|\mathcal{B}|}$；$(\mathbf{w}, b)$ 是学到的*参数*，而 $(\eta, |\mathcal{B}|)$ 是*超参数*。
:::

::: {.col .fig}
@fig:ch02-lr-minibatch-step
:::
:::
:::

::: {.slide title="梯度噪声球与学习率缩放"}
[随机动力学]{.kicker}

即便在精确的经验极小点 $\hat{\mathbf{w}}$ 处，全批量梯度 $\nabla L(\hat{\mathbf{w}}) = \mathbf{0}$，单个带噪声的样例仍有非零残差 $r^{(i)} \neq 0$：

::: {.cols .vc}
::: {.col}
- **全批量梯度下降（黑色）：**每一步在全部 $n$ 个样例上计算精确梯度，平滑地穿过椭圆等高线进入 $\hat{\mathbf{w}}$。
- **小批量 SGD（彩色）：**每一轮（epoch）以 $n / |\mathcal{B}|$ 步廉价更新迅速下降，然后在 $\hat{\mathbf{w}}$ 周围的终态**噪声球**里永不停歇地波动：
  $$\mathbb{E}\bigl[\|\mathbf{w}_t - \hat{\mathbf{w}}\|_2^2\bigr] \propto \frac{\eta\,\sigma^2}{|\mathcal{B}|}$$
- **控制半径：**把 $\eta$ 降到四分之一（右图）或把 $|\mathcal{B}|$ 增到四倍，都会把噪声球半径减半；让 $\eta_t \to 0$ 衰减则收敛到 $\hat{\mathbf{w}}$。
:::

::: {.col .fig .big}
![](../img/mdl-linreg-gd-sgd.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="向量化：Python 循环与矩阵计算核"}
[系统性能]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-vectorization-for-speed-3

- **消除派发开销：**在 Python 里循环要付 1,000 次解释器和计算核启动延迟，而 `X @ w + b` 只启动一个编译好的 BLAS/GPU 计算核（计时的时候记得同步异步的 GPU 流）。
:::

::: {.col .fig}
@fig:ch02-lr-loop-vs-gemm
:::
:::
:::

::: {.slide title="概率基础：高斯噪声模型"}
[为什么是平方误差？]{.kicker}

1809 年，Gauss 追问测量误差 $\epsilon$ 的何种概率分布会使最小二乘成为最可能的参数估计：

::: {.cols .vc}
::: {.col}
- **加性高斯噪声（$y = \mathbf{w}^\top \mathbf{x} + b + \epsilon$，其中 $\epsilon \sim \mathcal{N}(0, \sigma^2)$）：**
  $$p(y \mid \mathbf{x}; \mathbf{w}, b) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\Bigl(-\frac{(y - \mathbf{w}^\top \mathbf{x} - b)^2}{2\sigma^2}\Bigr)$$

- **同方差的正态散布：**每一个条件密度 $p(y \mid \mathbf{x})$ 都是以回归直线 $\mathbf{w}^\top\mathbf{x} + b$ 为中心、标准差 $\sigma$ 为常数的高斯钟形曲线。
- **轻的二次尾：**因为 $(y - \hat{y})^2$ 坐在 $\exp(-\cdot / 2\sigma^2)$ 里面，$5\sigma$ 的残差，其密度是峰值的 $e^{-12.5} \approx 4 \times 10^{-6}$。
:::

::: {.col .fig}
![](../img/mdl-linreg-gaussian-noise.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="高斯最大似然导出最小二乘"}
[统计推导]{.kicker}

对于 $n$ 个独立观测 $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$，数据集的条件似然分解为 $\prod_{i=1}^n p(y^{(i)} \mid \mathbf{x}^{(i)}; \mathbf{w}, b)$。最大化似然等价于最小化负对数似然（NLL）：

$$-\log p(\mathbf{y} \mid \mathbf{X}; \mathbf{w}, b) = \frac{n}{2}\log(2\pi\sigma^2) + \frac{1}{2\sigma^2}\sum_{i=1}^n \bigl(y^{(i)} - \mathbf{w}^\top \mathbf{x}^{(i)} - b\bigr)^2$$

- **对 $\sigma^2$ 的不变性：**第一项 $\frac{n}{2}\log(2\pi\sigma^2)$ 是不依赖于 $(\mathbf{w}, b)$ 的常数。
- **精确等价：**第二项是 $\frac{n}{\sigma^2} L(\mathbf{w}, b)$，即我们的经验平方误差损失乘上正常数 $n / \sigma^2$。

::: {.d2l-note .rule}
**最大似然估计的损失配方：**最小化平方误差损失，就在加性同方差高斯噪声下给出精确的最大似然估计量 $(\hat{\mathbf{w}}_{\textrm{MLE}}, \hat{b}_{\textrm{MLE}})$，无论噪声方差 $\sigma^2$ 是多少。
:::
:::

::: {.slide title="从其他噪声分布设计损失"}
[高斯噪声之外]{.kicker}

把高斯噪声密度 $p(\epsilon) \propto \exp(-l(\epsilon))$ 替换掉，就经由 $-\log p(y \mid \mathbf{x})$ 系统地导出稳健的、特定于领域的回归损失：

::: {.cols .vc}
::: {.col}
- **拉普拉斯噪声 $\to$ $\ell_1$ 绝对误差：**重的指数尾 $p(\epsilon) = \frac{1}{2\tau}e^{-|\epsilon|/\tau}$ 给出 $l(\hat{y}, y) = |\hat{y} - y|$，其次梯度 $\operatorname{sign}(\hat{y} - y) \in \{\pm 1\}$ 限制了任何离群点的拉力。
- **Huber 损失（光滑 + 稳健）：**把小残差（$|r| \leq \delta$）上的二次碗 $\frac{1}{2}r^2$ 接到大残差（$|r| > \delta$）上的线性斜坡 $\delta(|r| - \delta/2)$。
- **泊松计数（$y \in \{0, 1, \ldots\}$）：**把速率建模为 $\log \nu(\mathbf{x}) = \mathbf{w}^\top\mathbf{x} + b$，得到凸的负对数似然 $l = \nu(\mathbf{x}) - y\log\nu(\mathbf{x})$。
:::

::: {.col .fig .big}
![](../img/mdl-linreg-loss-menu.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="作为单层神经网络的线性回归"}
[通往深度学习的桥]{.kicker}

用神经网络的语言来说，线性回归是单个的人工神经元——一个具有 $d$ 个输入和 $1$ 个线性输出单元的**全连接（稠密）层**：

::: {.cols .vc}
::: {.col}
- **输入层（$x_1, \ldots, x_d$）：**存放 $d$ 个原始特征坐标（不计入层的深度，因为它不持有可调参数）。
- **突触权重与输出（$o_1$）：**每一个输入节点 $x_j$ 都以权重 $w_j$ 连到输出节点 $o_1$，计算 $o_1 = \sum_{j=1}^d w_j x_j + b$。
- **为什么稍后要堆叠层：**把多个仿射层复合起来而不加非线性，会塌缩成单个仿射映射；在多层感知机（multilayer perceptron）那一章插入逐元素激活（activation），才打开通用逼近。
:::

::: {.col .fig}
![](../img/singleneuron.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="概念检查：正交性、噪声球与似然"}
[检查你的理解]{.kicker}

在揭开解答之前，请先从第一性原理解答下面三个问题：

1. **残差之和为零：**为什么*每一个*带偏置 $b$ 的最小二乘拟合，其残差 $r^{(i)} = \hat{y}^{(i)} - y^{(i)}$ 都满足 $\sum_{i=1}^n r^{(i)} = 0$？
2. **批量大小与噪声球：**如果在固定学习率 $\eta$ 下把小批量大小从 $|\mathcal{B}| = 32$ 增到 $|\mathcal{B}| = 128$，稳态均方距离 $\mathbb{E}[\|\mathbf{w}_t - \hat{\mathbf{w}}\|_2^2]$ 如何变化，什么样的学习率能恢复原来的噪声球？
3. **离群点的似然比：**在单位尺度的噪声下，残差 $\epsilon = 10$ 相对于 $\epsilon = 1$，在 $\mathcal{N}(0, 1)$ 下比在拉普拉斯 $p(\epsilon) = \frac{1}{2}e^{-|\epsilon|}$ 下更不可能多少？

::: {.d2l-note .fragment .fade-up}
**解答：**

1. 增广设计矩阵 $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}]$ 含有全 1 列 $\mathbf{1}$，因此正规方程 $\tilde{\mathbf{X}}^\top\mathbf{r} = \mathbf{0}$ 强制 $\mathbf{1}^\top\mathbf{r} = \sum_{i=1}^n r^{(i)} = 0$。
2. 因为 $\mathbb{E}[\|\mathbf{w}_t - \hat{\mathbf{w}}\|_2^2] \propto \eta / |\mathcal{B}|$，把 $|\mathcal{B}|$ 增到四倍就把均方距离削减 $4\times$（把球的半径减半）；把学习率线性地放大到 $4\eta$，就恢复原来的比值 $\eta / |\mathcal{B}|$。
3. 高斯比值：$e^{-(10^2 - 1^2)/2} = e^{-49.5} \approx 3 \times 10^{-22}$（几乎不可能，迫使直线倾斜）。拉普拉斯比值：$e^{-(10 - 1)} = e^{-9} \approx 1.2 \times 10^{-4}$（稀有但说得通，因此斜率忽略该离群点）。
:::
:::

::: {.slide title="小结与要点"}
[小结]{.kicker}

| 概念 | 数学形式 | 计算代价 / 缩放 | 作用与实践要点 |
|---|---|---|---|
| **仿射模型** | $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b = \tilde{\mathbf{X}}\tilde{\mathbf{w}}$ | 每次完整数据集遍历 $O(nd)$ 次浮点运算 | 单个全连接层；偏置 $b$ 使超平面不必经过原点 |
| **平方误差损失** | $L(\mathbf{w}, b) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2$ | 在残差上做 $O(n)$ 的归约 | $\mathcal{N}(0, \sigma^2)$ 噪声下的精确最大似然估计；对重尾离群点敏感 |
| **正规方程** | $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}} = \tilde{\mathbf{X}}^\top\mathbf{y}$ | 经由 QR/SVD（`lstsq`）为 $O(nd^2 + d^3)$ | 把 $\mathbf{y}$ 正交投影到 $\operatorname{col}(\tilde{\mathbf{X}})$；对大的 $d$ 不可行 |
| **小批量 SGD** | $\tilde{\mathbf{w}} \leftarrow \tilde{\mathbf{w}} - \frac{\eta}{|\mathcal{B}|}\tilde{\mathbf{X}}_{\mathcal{B}}^\top(\tilde{\mathbf{X}}_{\mathcal{B}}\tilde{\mathbf{w}} - \mathbf{y}_{\mathcal{B}})$ | 每步 $O(|\mathcal{B}|d)$ 次浮点运算，与 $n$ 无关 | 方差 $\propto 1/|\mathcal{B}|$ 的无偏梯度；落在噪声球 $\propto \eta/|\mathcal{B}|$ 里 |
| **稳健的替代** | $\ell_1$：$\|\hat{\mathbf{y}} - \mathbf{y}\|_1 / n$；Huber $l_\delta$ | 每次次梯度步 $O(|\mathcal{B}|d)$ | 由拉普拉斯最大似然导出；把每个离群点的梯度贡献限制在 $\pm 1$ |
:::
