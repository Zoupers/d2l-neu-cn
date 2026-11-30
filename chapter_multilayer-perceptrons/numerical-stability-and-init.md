```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 数值稳定性与初始化（Numerical Stability and Initialization）
:label:`sec_numerical_stability`

在 :numref:`sec_mlp-implementation` 中，我们把只有一个隐藏层（hidden layer）的多层感知机（multilayer perceptron, MLP）的权重（weight）初始化为 $\mathcal{N}(0, 0.01^2)$，第一轮（epoch）因此十分迟缓，但网络随后恢复，并达到 $87\%$ 的准确率（accuracy）。如果仍用这个 $\mathcal{N}(0, 0.01^2)$ 初始化，把*十*个宽度（width）为 $256$ 的隐藏层叠起来，会发生什么？十轮之后，损失（loss）丝毫没有离开 $\log 10 \approx 2.30$，准确率停在 $10\%$ 的随机猜测。反过来，若把权重初始化为 $\mathcal{N}(0, 1)$，激活（activation）和梯度（gradient）会变得极大，仅仅一次随机梯度下降（stochastic gradient descent, SGD）更新就把权重甩出很远，下一次前向传播（forward pass）便溢出为 `inf` 和 `NaN`。

正如 :numref:`sec_backprop` 所见，在一个 $K$ 层的网络里，前向激活和反向梯度都要穿过 $K$ 个权重矩阵（matrix）与斜率（slope）矩阵的乘积。除非每一层都保持信号（signal）的方差（variance），把乘性因子（multiplicative factor）维持在 $1$ 附近，否则信号要么指数式地*消失*到零，也就是梯度消失（vanishing gradient），要么指数式地*爆炸*到无穷，也就是梯度爆炸（exploding gradient）。本节量化逐层的方差传播，推导 *Xavier* 初始化（Xavier initialization）与 *He* 初始化（He initialization），在 Fashion-MNIST 上的 10 层 MLP 中加以验证，并证明初始权重必须是*随机*的，才能打破隐藏单元（hidden unit）之间的对称性（symmetry）：同一层里的单元本可以相互置换。

```{.python .input #numerical-stability-and-init-numerical-stability-and-initialization}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #numerical-stability-and-init-numerical-stability-and-initialization}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #numerical-stability-and-init-numerical-stability-and-initialization}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #numerical-stability-and-init-numerical-stability-and-initialization}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```


## 梯度消失与梯度爆炸（Vanishing and Exploding Gradients）

### 层上的乘积（A Product over Layers）

在宽度为 $h$ 的 $K$ 层 MLP 中，隐藏层写成 $\mathbf{Z}^{(k)} = \mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{b}^{(k)}$ 与 $\mathbf{H}^{(k)} = \phi(\mathbf{Z}^{(k)})$。来自 :numref:`sec_backprop` 的反向传播（backpropagation）递推，把激活梯度向下一层传播：

$$
\frac{\partial L}{\partial \mathbf{H}^{(k-1)}} = \Bigl(\frac{\partial L}{\partial \mathbf{H}^{(k)}} \odot \phi'\bigl(\mathbf{Z}^{(k)}\bigr)\Bigr)\, \mathbf{W}^{(k)\top}.
$$
:eqlabel:`eq_grad-step`

把 :eqref:`eq_grad-step` 从最上面的隐藏层 $K - 1$ 展开到第 $k$ 层，第 $k$ 层的梯度就表示为 $K - 1 - k$ 个矩阵–斜率因子的乘积：

$$
\begin{aligned}
\frac{\partial L}{\partial \mathbf{H}^{(k)}} &= \frac{\partial L}{\partial \mathbf{H}^{(K-1)}}\;
\underbrace{\odot\, \phi'\bigl(\mathbf{Z}^{(K-1)}\bigr)\, \mathbf{W}^{(K-1)\top}}_{\textrm{layer } K-1} \\
&\quad \cdots\;
\underbrace{\odot\, \phi'\bigl(\mathbf{Z}^{(k+1)}\bigr)\, \mathbf{W}^{(k+1)\top}}_{\textrm{layer } k+1}.
\end{aligned}
$$
:eqlabel:`eq_grad-product`

对单个样本，考虑宽度为 $h$ 的一层：上游梯度（upstream gradient）行是 $\mathbf{g}'$，下游梯度（downstream gradient）行是 $\mathbf{g}$，权重 $w_{ij}$ 按独立同分布（independent and identically distributed, i.i.d.）抽取，均值（mean）为 $0$、方差为 $\tau^2$。每个坐标（coordinate）$g_i = \sum_{j=1}^h w_{ij}\,\phi'(z_j)\,g'_j$ 的期望（expectation）平方如下（在初始化时，把权重、斜率与上游梯度近似看成相互独立）：

$$
\begin{aligned}
\mathbb{E}[g_i^2] &= \sum_{j=1}^h \mathbb{E}[w_{ij}^2]\,\mathbb{E}[\phi'(z_j)^2]\,\mathbb{E}[(g'_j)^2] \\
&= \underbrace{h\, \tau^2\, \mathbb{E}\bigl[\phi'(z)^2\bigr]}_{\textrm{per-layer factor}}\, \mathbb{E}[(g'_j)^2].
\end{aligned}
$$
:eqlabel:`eq_grad-factor`

跨过 $t$ 层，梯度的均方（mean square）被乘以 $\big(h\,\tau^2\,\mathbb{E}[\phi'(z)^2]\big)^t$。对于对称的预激活（pre-activation）与修正线性单元（rectified linear unit, ReLU），$\phi'(z) \in \{0, 1\}$ 有一半时间为 $1$，因此 $\mathbb{E}[\phi'(z)^2] = 1/2$，逐层乘数为 $\frac{1}{2}h\tau^2$。当宽度 $h = 256$ 时：

- 取 $\tau = 0.01$：乘数为 $256 \times 10^{-4} / 2 = 0.0128$，经过 $9$ 次层间传递后，梯度均方缩小为原来的 $0.0128^9 \approx 10^{-17}$（**梯度消失**）。
- 取 $\tau = 1$：乘数为 $256 \times 1 / 2 = 128$，经过 $9$ 次层间传递后，梯度均方放大为原来的 $128^9 \approx 10^{19}$（**梯度爆炸**）。
- 若用 sigmoid 激活（$\sigma'(z) \leq 1/4$，故 $\mathbb{E}[\sigma'(z)^2] \leq 1/16$）：即便 $h\tau^2 = 1$，每一层也至少把梯度均方缩小 $16$ 倍（:cite:`bengio1994learning`）。

我们用 `moments`，直接在初始化时的 10 层、宽度为 256 的网络上验证这三个预测：

```{.python .input #numerical-stability-and-init-vanishing-gradients}
%%tab mxnet
def moments(phi, dphi, scale, depth=10, width=256, n=256):
    """Mean squares of the activations and of their gradients, per layer."""
    Ws = [scale * mnp.random.normal(size=(width, width))
          for _ in range(depth)]
    H, Zs, acts = mnp.random.normal(size=(n, width)), [], []
    for W in Ws:  # forward pass, keeping the pre-activations
        Zs.append(H @ W)
        H = phi(Zs[-1])
        acts.append(float((H ** 2).mean()))
    G, grads = mnp.random.normal(size=(n, width)), []  # dL/dH at the top
    for W, Z in zip(reversed(Ws), reversed(Zs)):  # backward pass
        grads.insert(0, float((G ** 2).mean()))
        G = (G * dphi(Z)) @ W.T  # dL/dH one layer down
    return acts, grads

relu = (npx.relu, lambda Z: (Z > 0).astype('float32'))
sigmoid = (npx.sigmoid, lambda Z: npx.sigmoid(Z) * (1 - npx.sigmoid(Z)))
```

```{.python .input #numerical-stability-and-init-vanishing-gradients}
%%tab pytorch
def moments(phi, dphi, scale, depth=10, width=256, n=256):
    """Mean squares of the activations and of their gradients, per layer."""
    Ws = [scale * torch.randn(width, width) for _ in range(depth)]
    H, Zs, acts = torch.randn(n, width), [], []
    for W in Ws:  # forward pass, keeping the pre-activations
        Zs.append(H @ W)
        H = phi(Zs[-1])
        acts.append(float((H ** 2).mean()))
    G, grads = torch.randn(n, width), []  # dL/dH at the top layer
    for W, Z in zip(reversed(Ws), reversed(Zs)):  # backward pass
        grads.insert(0, float((G ** 2).mean()))
        G = (G * dphi(Z)) @ W.T  # dL/dH one layer down
    return acts, grads

relu = (torch.relu, lambda Z: (Z > 0).float())
sigmoid = (torch.sigmoid, lambda Z: torch.sigmoid(Z) * (1 - torch.sigmoid(Z)))
```

```{.python .input #numerical-stability-and-init-vanishing-gradients}
%%tab tensorflow
def moments(phi, dphi, scale, depth=10, width=256, n=256):
    """Mean squares of the activations and of their gradients, per layer."""
    Ws = [scale * tf.random.normal((width, width)) for _ in range(depth)]
    H, Zs, acts = tf.random.normal((n, width)), [], []
    for W in Ws:  # forward pass, keeping the pre-activations
        Zs.append(H @ W)
        H = phi(Zs[-1])
        acts.append(float(tf.reduce_mean(H ** 2)))
    G, grads = tf.random.normal((n, width)), []  # dL/dH at the top layer
    for W, Z in zip(reversed(Ws), reversed(Zs)):  # backward pass
        grads.insert(0, float(tf.reduce_mean(G ** 2)))
        G = (G * dphi(Z)) @ tf.transpose(W)  # dL/dH one layer down
    return acts, grads

relu = (tf.nn.relu, lambda Z: tf.cast(Z > 0, tf.float32))
sigmoid = (tf.sigmoid, lambda Z: tf.sigmoid(Z) * (1 - tf.sigmoid(Z)))
```

```{.python .input #numerical-stability-and-init-vanishing-gradients}
%%tab jax
def moments(phi, dphi, scale, depth=10, width=256, n=256):
    """Mean squares of the activations and of their gradients, per layer."""
    Ws = [scale * jax.random.normal(d2l.get_key(), (width, width))
          for _ in range(depth)]
    H, Zs, acts = jax.random.normal(d2l.get_key(), (n, width)), [], []
    for W in Ws:  # forward pass, keeping the pre-activations
        Zs.append(H @ W)
        H = phi(Zs[-1])
        acts.append(float((H ** 2).mean()))
    G, grads = jax.random.normal(d2l.get_key(), (n, width)), []  # dL/dH
    for W, Z in zip(reversed(Ws), reversed(Zs)):  # backward pass
        grads.insert(0, float((G ** 2).mean()))
        G = (G * dphi(Z)) @ W.T  # dL/dH one layer down
    return acts, grads

relu = (jax.nn.relu, lambda Z: (Z > 0).astype(jnp.float32))
sigmoid = (jax.nn.sigmoid,
           lambda Z: jax.nn.sigmoid(Z) * (1 - jax.nn.sigmoid(Z)))
```

比较三种设置：$\tau = 0.01$ 的 ReLU（如 :numref:`sec_mlp-implementation`）、$\tau = 1$ 的 ReLU，以及 $\tau^2 = 1/256$ 的 sigmoid（于是 $h\tau^2 = 1$，从而单独看激活本身造成的衰减）。

```{.python .input #numerical-stability-and-init-exploding-gradients}
runs = {'ReLU, N(0, 0.01²)': moments(*relu, 0.01),
        'ReLU, N(0, 1)': moments(*relu, 1.0),
        'sigmoid, N(0, 1/256)': moments(*sigmoid, 1 / 16)}
for name, (acts, grads) in runs.items():
    print(f'{name}: gradient mean square at layer 1: {grads[0]:.1e}')
d2l.plot(list(range(1, 11)), [grads for acts, grads in runs.values()],
         'layer', 'mean square of gradient', legend=list(runs),
         yscale='log', figsize=(4.5, 3))
```


在对数纵轴上，三条曲线都是直线，其斜率与解析乘数 :eqref:`eq_grad-factor` 一致（在第 1 层分别为 $10^{-17}$、$10^{19}$ 与 $5 \times 10^{-12}$）。

## 参数初始化（Parameter Initialization）

### Xavier 初始化（Xavier Initialization）
:label:`subsec_xavier`

怎样选取初始权重方差 $\tau^2$，才能使每一层的乘数都等于 $1$？考虑线性层（linear layer）$o_j = \sum_{i=1}^{n_{\textrm{in}}} x_i w_{ij}$，它有 $n_{\textrm{in}}$ 个输入（该层的*扇入*（fan-in））和 $n_{\textrm{out}}$ 个输出（它的*扇出*（fan-out）），权重 $w_{ij}$ 独立同分布，均值为 $0$、方差为 $\tau^2$，输入 $x_i$ 互不相关，均值为 $0$、方差为 $\gamma^2$。在前向传播中，$\mathbb{E}[o_j] = 0$，并且

$$\mathrm{Var}[o_j] = \mathbb{E}[o_j^2] = \sum_{i=1}^{n_{\textrm{in}}} \mathbb{E}[x_i^2]\,\mathbb{E}[w_{ij}^2] = n_{\textrm{in}}\, \tau^2 \gamma^2.$$

要跨过这一层保持前向方差，需要 $n_{\textrm{in}}\tau^2 = 1$。按单位斜率下的 :eqref:`eq_grad-factor`，要保持反向梯度的方差，需要 $n_{\textrm{out}}\tau^2 = 1$。当 $n_{\textrm{in}} \neq n_{\textrm{out}}$ 时，*Xavier 初始化*（又称 *Glorot 初始化*（Glorot initialization），:cite:`Glorot.Bengio.2010`）对两个扇数取平均：

$$\frac{1}{2}(n_{\textrm{in}} + n_{\textrm{out}})\,\tau^2 = 1 \quad \Longleftrightarrow \quad \tau^2 = \frac{2}{n_{\textrm{in}} + n_{\textrm{out}}},$$

权重既可以抽自 $\mathcal{N}\!\left(0, \frac{2}{n_{\textrm{in}} + n_{\textrm{out}}}\right)$，也可以抽自方差与之匹配的均匀区间 $U\!\left(-\sqrt{\frac{6}{n_{\textrm{in}} + n_{\textrm{out}}}},\, \sqrt{\frac{6}{n_{\textrm{in}} + n_{\textrm{out}}}}\right)$。Xavier 初始化是线性激活，以及 $\tanh$ 这类零中心、单位斜率激活的标准选择。

### He 初始化（He Initialization）
:label:`subsec_he_init`

对 ReLU 层而言，把对称、零均值的预激活 $z$ 的负半轴置零，会把它的均方削减一半：$\mathbb{E}[\mathrm{ReLU}(z)^2] = \frac{1}{2}\mathbb{E}[z^2]$。只要权重独立且均值为零，即便输入 $x_i = \mathrm{ReLU}(z_i)$ 的均值为正，$\mathbb{E}[o_j^2] = n_{\textrm{in}}\tau^2\,\mathbb{E}[x_i^2]$ 仍然成立，因此激活均方 $v^{(k)} = \mathbb{E}[(h_i^{(k)})^2]$ 经过一个 ReLU 层时按

$$v^{(k)} = \frac{1}{2}\, n_{\textrm{in}}\, \tau^2\, v^{(k-1)}.$$

演化。于是，要让 $v^{(k)} = v^{(k-1)}$ 沿深度（depth）保持不变，就必须把方差加倍：

$$\tau^2 = \frac{2}{n_{\textrm{in}}}.$$

这就是 *He 初始化*（又称 *Kaiming 初始化*（Kaiming initialization），:cite:`He.Zhang.Ren.ea.2015`），也是 ReLU 网络的默认选择（请注意，标准框架（framework）的层除非显式要求 He 初始化，否则常常默认取 $1/(3n_{\textrm{in}})$、$1/n_{\textrm{in}}$ 或 Xavier）。

### 沿深度的激活、梯度与训练（Activations, Gradients, and Training across Depth）
:label:`subsec_variance_propagation`

先在 10 层的合成 ReLU 探针 `moments(*relu, ...)` 上比较 $\mathcal{N}(0, 0.01^2)$、Xavier（$\tau^2 = 1/256$）与 He（$\tau^2 = 2/256$）：

```{.python .input #numerical-stability-and-init-depth-sweep}
runs = {'N(0, 0.01²)': moments(*relu, 0.01),
        'Xavier': moments(*relu, (1 / 256) ** 0.5),
        'He': moments(*relu, (2 / 256) ** 0.5)}
for name, (acts, grads) in runs.items():
    print(f'{name}: activations at layer 10: {acts[-1]:.1e}, '
          f'gradient at layer 1: {grads[0]:.1e}')
d2l.plot(list(range(1, 11)), [acts for acts, grads in runs.values()],
         'layer', 'mean square of activations', legend=list(runs),
         yscale='log', figsize=(4.5, 3))
```

注意，$\mathcal{N}(0, 0.01^2)$ 把第 10 层的激活压到 $\sim 10^{-19}$，Xavier 在每一个 ReLU 层都把激活均方减半（到第 10 层约为 $\sim 2^{-10} \approx 10^{-3}$），而 He 初始化让激活和梯度都保持在 $O(1)$ 附近。为了看清这种方差传播如何支配真实的训练，现在定义一个有 10 个隐藏层的 ReLU 分类器（classifier）`DeepMLP`，它由逐层的标准差（standard deviation）规则 `std(n_in, n_out)` 来参数化：

```{.python .input #numerical-stability-and-init-training-a-deep-network-1}
%%tab mxnet
class DeepMLP(d2l.Classifier):
    """A deep MLP whose weights have the standard deviation std(n_in, n_out)."""
    def __init__(self, std, lr, depth=10, width=256):
        super().__init__()
        self.save_hyperparameters(ignore=['std'])
        sizes = [784] + [width] * depth + [10]
        self.net = nn.Sequential()
        for k, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            self.net.add(nn.Dense(
                n_out, activation='relu' if k < depth else None,
                weight_initializer=init.Normal(std(n_in, n_out))))
        self.net.initialize()
```

```{.python .input #numerical-stability-and-init-training-a-deep-network-1}
%%tab pytorch
class DeepMLP(d2l.Classifier):
    """A deep MLP whose weights have the standard deviation std(n_in, n_out)."""
    def __init__(self, std, lr, depth=10, width=256):
        super().__init__()
        self.save_hyperparameters(ignore=['std'])
        sizes = [784] + [width] * depth + [10]
        layers = [nn.Flatten()]
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            layer = nn.Linear(n_in, n_out)
            nn.init.normal_(layer.weight, std=std(n_in, n_out))
            nn.init.zeros_(layer.bias)
            layers += [layer, nn.ReLU()]
        self.net = nn.Sequential(*layers[:-1])  # No ReLU after the logits
```

```{.python .input #numerical-stability-and-init-training-a-deep-network-1}
%%tab tensorflow
class DeepMLP(d2l.Classifier):
    """A deep MLP whose weights have the standard deviation std(n_in, n_out)."""
    def __init__(self, std, lr, depth=10, width=256):
        super().__init__()
        self.save_hyperparameters(ignore=['std'])
        sizes = [784] + [width] * depth + [10]
        self.net = tf.keras.models.Sequential([tf.keras.layers.Flatten()])
        for k, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            normal = tf.keras.initializers.RandomNormal(stddev=std(n_in, n_out))
            self.net.add(tf.keras.layers.Dense(
                n_out, activation='relu' if k < depth else None,
                kernel_initializer=normal))
```

```{.python .input #numerical-stability-and-init-training-a-deep-network-1}
%%tab jax
class DeepMLP(d2l.Classifier):
    """A deep MLP whose weights have the standard deviation std(n_in, n_out)."""
    def __init__(self, std, lr, depth=10, width=256, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['std', 'rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        sizes = [784] + [width] * depth + [10]
        layers = []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            normal = nnx.initializers.normal(std(n_in, n_out))
            layers += [nnx.Linear(n_in, n_out, kernel_init=normal, rngs=rngs),
                       nnx.relu]
        self.net = nnx.Sequential(*layers[:-1])  # No ReLU after the logits

    def forward(self, X):
        return self.net(X.reshape((X.shape[0], -1)))  # Flatten each image
```

三次运行共用完全相同的架构（architecture）和超参数（hyperparameter），只改变 `std(n_in, n_out)`。下面比较它们的训练曲线和最终的验证（validation）准确率。

```{.python .input #numerical-stability-and-init-training-a-deep-network-2}
inits = {'N(0, 0.01²)': lambda n_in, n_out: 0.01,
         'Xavier': lambda n_in, n_out: (2 / (n_in + n_out)) ** 0.5,
         'He': lambda n_in, n_out: (2 / n_in) ** 0.5}
data = d2l.FashionMNIST(batch_size=256)
losses = {}
for name, std in inits.items():
    trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
    trainer.board.display = False
    trainer.fit(DeepMLP(std, lr=0.05), data)
    losses[name] = trainer.history['train_loss']
    print(f'{name}: validation accuracy {trainer.history["val_acc"][-1]:.2f}')
d2l.plot(list(range(1, 11)), list(losses.values()), 'epoch', 'training loss',
         legend=list(losses), figsize=(4.5, 3))
```


看 10 轮的训练曲线与方差分析吻合得多么紧密：

- 在 $\mathcal{N}(0, 0.01^2)$ 下，第 10 层的激活（$\sim 10^{-19}$）和第 1 层的梯度（$\sim 10^{-17}$）完全消失，训练损失冻结在 $\log 10 \approx 2.30$，验证准确率停在 $10\%$。
- 在 Xavier 下，每个 ReLU 层损失一个因子 $2$，信号缩小为 $2^{-10} \approx 10^{-3}$，于是第一轮较慢，随后训练恢复到 $80\%$ 以上的准确率。
- 在 He 初始化下，全部 10 层的激活和梯度都保持在 $1$ 的量级附近，训练从第一轮起就平滑下降。

不过，初始化并不是深度问题的全部答案。方差论证只描述第 $0$ 步时的网络：一旦 SGD 移动了权重，就没有任何东西再把 :eqref:`eq_grad-factor` 的逐层因子维持在 $1$ 附近。因此，几十层乃至几百层的网络要依靠在整个训练过程中持续起作用的机制。归一化（normalization）层（:numref:`sec_batch_norm`）在每一步重新缩放激活，残差连接（residual connection）（:numref:`sec_resnet`）为信号和梯度提供绕过每一层的通路，梯度裁剪（gradient clipping）（:numref:`sec_rnn`）则截住偶尔出现的梯度爆炸。好的初始化让训练得以起步。这些机制在此后把信号保持在合适的尺度上。

## 隐藏单元之间的对称性（Symmetry among Hidden Units）

初始权重为什么必须*随机*？为什么不能把 $\mathbf{W}^{(1)}$ 的每个元素都设成确定性（deterministic）常数 $c = \sqrt{2 / n_{\textrm{in}}}$？因为同一层里的隐藏单元是置换对称的：若 $\mathbf{W}^{(1)}$ 的所有列一开始相同（并且 $\mathbf{W}^{(2)}$ 的所有行一开始相同），那么每个隐藏单元都算出相同的前向激活、收到相同的反向梯度，并永远走出相同的 SGD 更新步，于是一个 256 单元的层塌缩成单个有效神经元（neuron）。我们在一个 16 单元的层上验证：按 He 缩放的常数权重给出完全相同的梯度列（单元之间的差异为 `0.00`），而按 He 缩放的随机权重让每个单元得到不同的梯度方向：

```{.python .input #numerical-stability-and-init-symmetry-among-hidden-units}
%%tab mxnet
def hidden_grad(W1, W2, X, y):
    """Gradient of the squared loss with respect to the hidden weights."""
    W1 = W1.copy()
    W1.attach_grad()
    with autograd.record():
        L = ((npx.relu(X @ W1) @ W2 - y) ** 2).mean() / 2
    L.backward()
    return W1.grad

d, h = 20, 16
X, y = mnp.random.normal(size=(64, d)), mnp.random.normal(size=(64, 1))
c, c_out = (2 / d) ** 0.5, (1 / h) ** 0.5
inits = {'constant': (mnp.full((d, h), c), mnp.full((h, 1), c_out)),
         'random': (c * mnp.random.normal(size=(d, h)),
                    c_out * mnp.random.normal(size=(h, 1)))}
for name, (W1, W2) in inits.items():
    G = hidden_grad(W1, W2, X, y)
    print(f'{name}: largest difference between two hidden units '
          f'{float(mnp.abs(G - G[:, :1]).max()):.2f}')
```

```{.python .input #numerical-stability-and-init-symmetry-among-hidden-units}
%%tab pytorch
def hidden_grad(W1, W2, X, y):
    """Gradient of the squared loss with respect to the hidden weights."""
    W1 = W1.clone().requires_grad_(True)
    L = ((torch.relu(X @ W1) @ W2 - y) ** 2).mean() / 2
    L.backward()
    return W1.grad

d, h = 20, 16
X, y = torch.randn(64, d), torch.randn(64, 1)
c, c_out = (2 / d) ** 0.5, (1 / h) ** 0.5
inits = {'constant': (torch.full((d, h), c), torch.full((h, 1), c_out)),
         'random': (c * torch.randn(d, h), c_out * torch.randn(h, 1))}
for name, (W1, W2) in inits.items():
    G = hidden_grad(W1, W2, X, y)
    print(f'{name}: largest difference between two hidden units '
          f'{float((G - G[:, :1]).abs().max()):.2f}')
```

```{.python .input #numerical-stability-and-init-symmetry-among-hidden-units}
%%tab tensorflow
def hidden_grad(W1, W2, X, y):
    """Gradient of the squared loss with respect to the hidden weights."""
    W1 = tf.Variable(W1)
    with tf.GradientTape() as tape:
        L = tf.reduce_mean((tf.nn.relu(X @ W1) @ W2 - y) ** 2) / 2
    return tape.gradient(L, W1)

d, h = 20, 16
X, y = tf.random.normal((64, d)), tf.random.normal((64, 1))
c, c_out = (2 / d) ** 0.5, (1 / h) ** 0.5
inits = {'constant': (tf.fill((d, h), c), tf.fill((h, 1), c_out)),
         'random': (c * tf.random.normal((d, h)),
                    c_out * tf.random.normal((h, 1)))}
for name, (W1, W2) in inits.items():
    G = hidden_grad(W1, W2, X, y)
    print(f'{name}: largest difference between two hidden units '
          f'{float(tf.reduce_max(tf.abs(G - G[:, :1]))):.2f}')
```

```{.python .input #numerical-stability-and-init-symmetry-among-hidden-units}
%%tab jax
def hidden_grad(W1, W2, X, y):
    """Gradient of the squared loss with respect to the hidden weights."""
    L = lambda W1: ((jax.nn.relu(X @ W1) @ W2 - y) ** 2).mean() / 2
    return jax.grad(L)(W1)

d, h = 20, 16
X = jax.random.normal(d2l.get_key(), (64, d))
y = jax.random.normal(d2l.get_key(), (64, 1))
c, c_out = (2 / d) ** 0.5, (1 / h) ** 0.5
inits = {'constant': (jnp.full((d, h), c), jnp.full((h, 1), c_out)),
         'random': (c * jax.random.normal(d2l.get_key(), (d, h)),
                    c_out * jax.random.normal(d2l.get_key(), (h, 1)))}
for name, (W1, W2) in inits.items():
    G = hidden_grad(W1, W2, X, y)
    print(f'{name}: largest difference between two hidden units '
          f'{float(jnp.abs(G - G[:, :1]).max()):.2f}')
```


## 小结

在宽度为 $h$、初始权重方差为 $\tau^2$ 的 $K$ 层 MLP 中，每一层大约把激活与梯度的均方乘以 $h\tau^2\,\mathbb{E}[\phi'(z)^2]$；除非这个因子保持在接近 $1$，信号就会随深度指数式地消失或爆炸。Xavier 初始化取 $\tau^2 = 2/(n_{\textrm{in}} + n_{\textrm{out}})$，以平衡线性层与 $\tanh$ 层中的前向方差和反向方差；He 初始化把方差加倍为 $\tau^2 = 2/n_{\textrm{in}}$，用来抵消 ReLU 把负半轴置零的效果，使深层的 ReLU 堆叠从第一轮起就能干净地训练。因为同一层内的隐藏单元是置换对称的，权重还必须独立地随机抽取，而不能设成常数；否则每个单元在整个训练中都会收到相同的梯度，并做出相同的更新。在第 $0$ 步之后，更深的架构把保持方差的初始化与归一化层、残差连接搭配起来，以便在权重演化时仍让信号处在良好的尺度上。

## 练习

1. **谱范数界。** 对写成列向量（column vector）的单个样本，步骤 :eqref:`eq_grad-step` 把第 $k$ 层之上的梯度 $\mathbf{g}'$ 乘以矩阵 $\mathbf{M}^{(k)} = \mathbf{W}^{(k)} \operatorname{diag}\bigl(\phi'(\mathbf{z}^{(k)})\bigr)$，其中 $\operatorname{diag}(\cdot)$ 把一个向量（vector）的各个分量放到一个其余位置为零的矩阵的对角线上，因此 :eqref:`eq_grad-product` 中的梯度是 $K - 1 - k$ 个这样的矩阵与最上层梯度的乘积。谱范数（spectral norm）（最大奇异值（singular value））具有次乘性（submultiplicative）：
   $\|\mathbf{A}\mathbf{B}\|_2 \le \|\mathbf{A}\|_2 \|\mathbf{B}\|_2$。
    1. 由定义 $\|\mathbf{A}\|_2 = \max_{\mathbf{x} \neq 0} \|\mathbf{A}\mathbf{x}\| / \|\mathbf{x}\|$ 证明次乘性。
    1. 用它把梯度的范数用各因子的范数 $\|\mathbf{M}^{(k)}\|_2$ 来给出上界。对这些范数的什么条件，能使这个界不随深度几何增长？
    1. 这个界只是上界。解释为什么上一部分的条件排除了梯度爆炸，却没有排除梯度消失，并给出两个 $2 \times 2$ 矩阵，它们使该条件的等号成立，但乘积的谱范数严格小于 1。
1. **其他对称性。** 置换隐藏单元，并不是使 MLP 所表示的函数保持不变的唯一一种参数改变。考虑一个单隐藏层 MLP，其中隐藏单元 $j$ 的传入权重为 $\mathbf{w}_j$，偏置（bias）为 $b_j$，传出权重为 $\mathbf{v}_j$。
    1. 证明当 $\alpha > 0$ 时 $\textrm{ReLU}(\alpha z) = \alpha\, \textrm{ReLU}(z)$。利用这一恒等式说明：把 $(\mathbf{w}_j, b_j, \mathbf{v}_j)$ 换成 $(\alpha \mathbf{w}_j, \alpha b_j, \mathbf{v}_j / \alpha)$，ReLU 网络的函数不变。
    1. 找出单个隐藏单元的一种参数变换，使得 $\tanh$ 网络的函数保持不变。
    1. 彼此相同的隐藏单元是该置换的不动点（fixed point），从该不动点出发的梯度下降（gradient descent）会留在那里。找出上一小问的变换所不改变的单元参数。然后证明：若一个 $\tanh$ 网络的全部权重和偏置都初始化为零，则梯度下降在每一步只改变输出偏置。

    *改编自 Simon Prince，
    [Understanding Deep Learning](https://udlbook.github.io/udlbook/)，
    习题 3.5、4.3 与 7.15。*
1. **扇入与平均扇数。** 遵循
   :citet:`He.Zhang.Ren.ea.2015`，考虑一个有 $K$ 层的线性网络，其中第 $k$ 层把 $n_{k-1}$ 个输入映射到 $n_k$ 个输出，并以方差 $\tau_k^2$ 抽取权重。按照
   :numref:`subsec_xavier` 的计算，第 $k$ 层把前向信号的方差乘以 $n_{k-1}\tau_k^2$，把反向信号的方差乘以
   $n_k\tau_k^2$。
    1. 在每一层取 $\tau_k^2 = 1/n_{k-1}$。证明前向方差得以保持，并且在任何深度上，反向方差改变的总因子都是 $n_K / n_0$。
    1. 设宽度交替为 $100, 400, 100, 400, \ldots$，每一层都用 Xavier 初始化。计算一对 $100 \to 400 \to 100$ 的层把前向方差乘上的因子，以及 50 对这样的层之后的因子。
    1. 两种规则中，哪一种对每一种宽度序列，都能把两种方差保持在其初始值的、与深度无关的某个因子之内？

1. **ReLU 下的方差。** ● :numref:`subsec_he_init` 中的推导追踪的是均方 $\mathbb{E}[\textrm{ReLU}(z)^2]$，而不是方差，因为下一层的预激活 $o = \sum_i x_i w_i$ 在输入为 $x_i = \textrm{ReLU}(z_i)$、权重独立且均值为零时，对 $x_i$ 的任意均值都有
   $\textrm{Var}[o] = n_\textrm{in}\tau^2 \mathbb{E}[x_i^2]$。
    1. 对 $z \sim \mathcal{N}(0, \nu^2)$，计算 $\mathbb{E}[\textrm{ReLU}(z)]$ 与
       $\textrm{Var}[\textrm{ReLU}(z)]$，并证明方差等于
       $\left(\tfrac{1}{2} - \tfrac{1}{2\pi}\right)\nu^2$，而不是
       $\tfrac{1}{2}\nu^2$。
    1. 一条诱人的捷径，是在 Xavier 的计算里用 $\textrm{Var}[x_i]$ 代替 $\mathbb{E}[x_i^2]$。证明这条捷径给出的是
       $\tau^2 = 2 / \bigl(n_\textrm{in}(1 - 1/\pi)\bigr)$，而不是
       $2/n_\textrm{in}$。计算按这种方式初始化的每个 ReLU 层实际把均方乘上的因子，以及五十层上的总因子。
1. [code] **tanh 网络。** ● 用 $\tanh$ 代替 ReLU，重复
   :numref:`subsec_variance_propagation` 的测量，采用 Xavier 初始化，并取五十层。此时一层把输入的均方
   $m$ 映射为 $m' = \mathbb{E}[\tanh(z)^2]$，其中 $z$ 近似为
   $\mathcal{N}(0, m)$。
    1. 对较小的 $z$ 用 $\tanh(z)^2 \approx z^2 - \tfrac{2}{3}z^4$，证明
       $m' \approx m - 2m^2$。经过许多层之后，均方是保持不变、按几何速率衰减，还是衰减得更慢？证明当 $k$ 很大时，第 $k$ 层的均方大约是 $1/(2k)$。
    1. 在对数坐标轴上画出测得的均方对层号的关系，以检验这一预测。梯度会怎样？

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/103)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/104)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/235)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17986)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §4.4]{.kicker}

数值稳定性与保方差初始化<br>**消失与爆炸的乘积 · 逐层方差缩放 · Xavier 与 He 初始化 · 破除对称性**
:::
:::

::: {.slide title="为何 10 层 MLP 在 N(0, 0.01²) 或 N(0, 1) 下失败"}
[深度瓶颈]{.kicker}

::: {.cols .vc}
::: {.col}
- **过小（$\mathcal{N}(0, 0.01^2)$）：** 在宽度 $h = 256$ 的 $9$ 次隐藏层传递中，梯度均方缩小为原来的 $10^{-17}$，损失冻结在 $\log 10 \approx 2.30$（$10\%$ 的随机猜测）。
- **过大（$\mathcal{N}(0, 1)$）：** 经过 $9$ 次传递，梯度均方放大为原来的 $10^{19}$；更深的堆叠会在第 $1$ 步让 `float32` 越过 $3.4 \times 10^{38}$，溢出为 `inf`/`NaN`。
- **保方差原则：** 从第 $0$ 步起，前向激活和反向梯度都必须在每一层保持 $O(1)$ 的方差。
:::

::: {.col .fig .big}
@fig:ch04-mlp-depth-regimes
:::
:::
:::

::: {.slide title="反向梯度是层矩阵的乘积"}
[消失与爆炸的乘积]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{\partial L}{\partial \mathbf{H}^{(k-1)}} = \Bigl(\frac{\partial L}{\partial \mathbf{H}^{(k)}} \odot \phi'\bigl(\mathbf{Z}^{(k)}\bigr)\Bigr)\, \mathbf{W}^{(k)\top}$$

- **沿深度的矩阵乘积：** 从第 $K-1$ 层展开到第 $k$ 层，要乘上 $t = K - 1 - k$ 个矩阵–斜率算子 $\odot\,\phi'(\mathbf{Z}^{(l)})\mathbf{W}^{(l)\top}$。
- **指数式敏感：** 即便每层只有 $10\%$ 的漂移，跨过 $50$ 层也会复合为 $0.9^{50} \approx 0.005$（消失）或 $1.1^{50} \approx 117$（爆炸）。
:::

::: {.col .fig}
@fig:ch04-mlp-product-chain
:::
:::
:::

::: {.slide title="逐层梯度方差乘数：hτ²𝔼[φ′(z)²]"}
[解析的方差缩放]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}[g_i^2] = \underbrace{h\, \tau^2\, \mathbb{E}\bigl[\phi'(z)^2\bigr]}_{\textrm{per-layer multiplier}}\, \mathbb{E}[(g'_j)^2]$$

- **ReLU（$\mathbb{E}[\phi'(z)^2] = 1/2$）：** 当 $h = 256$ 时，$\tau = 0.01$ 每层把方差乘以 $0.0128\times$（$9$ 次传递后为 $10^{-17}$），而 $\tau = 1$ 每层乘以 $128\times$（$9$ 次传递后为 $10^{19}$）。
- **sigmoid（$\mathbb{E}[\sigma'(z)^2] \le 1/16$）：** 即便 $h\tau^2 = 1$，方差每层至少缩小 $16\times$（$9$ 次传递后 $\le 1.5 \times 10^{-11}$）。
:::

::: {.col .fig}
@fig:ch04-mlp-variance-multiplier
:::
:::
:::

::: {.slide title="跨 10 层的实验核验"}
[测量梯度消失与梯度爆炸]{.kicker}

::: {.cols .vc}
::: {.col}
- **设置：** 初始化时，一个 10 层、宽度为 256 的网络在三种情形下的激活均方与梯度均方。
- **对数轴上精确的指数直线：** 每一层都把均方乘以一个常数因子，于是在半对数图上得到直线。
- **第 1 层的预测与实测：**
  - ReLU，$\tau = 0.01$：$\sim 10^{-17}$（已消失）
  - ReLU，$\tau = 1$：$\sim 10^{19}$（已爆炸）
  - sigmoid，$\tau = 1/16$：$\sim 5 \times 10^{-12}$
:::

::: {.col .fig}
@!numerical-stability-and-init-exploding-gradients
:::
:::
:::

::: {.slide title="为何缩放权重之后 sigmoid 仍然消失"}
[消失与爆炸的机制]{.kicker}

::: {.cols .vc}
::: {.col}
- **sigmoid 的两难：** 由于 $\sigma'(z) \le 1/4$，令 $h\tau^2 = 1$ 会使梯度方差每层除以 $\ge 16$；而加大权重（$h\tau^2 \ge 16$）又把预激活 $z$ 推进饱和的尾部（$|z| \gg 3$），那里 $\sigma'(z) \to 0$ 甚至更快。
- **梯度爆炸破坏步长的条件：** 当第 1 层的梯度比第 10 层的梯度大 $10^9\times$ 时，没有任何单一学习率（learning rate）$\eta$ 能同时训练这两层。
:::

::: {.col .fig .big}
@fig:ch04-mlp-sigmoid-dilemma
:::
:::
:::

::: {.slide title="前向与反向的方差平衡：Xavier 初始化"}
[Xavier（Glorot）初始化]{.kicker}

::: {.cols .vc}
::: {.col}
$$\begin{aligned}\mathrm{Var}[o_j] &= \bigl(n_{\textrm{in}}\,\tau^2\bigr)\,\gamma^2, \\ \mathrm{Var}[g_i] &= \bigl(n_{\textrm{out}}\,\tau^2\bigr)\,\mathrm{Var}[g'_j]\end{aligned}$$

- **两条保持准则：** 保持前向方差要求 $n_{\textrm{in}}\tau^2 = 1$；保持反向梯度要求 $n_{\textrm{out}}\tau^2 = 1$。
- **Xavier 的折中（Glorot 与 Bengio，2010）：** 对两个扇数取平均，$\frac{1}{2}(n_{\textrm{in}} + n_{\textrm{out}})\tau^2 = 1 \implies \tau^2 = \frac{2}{n_{\textrm{in}} + n_{\textrm{out}}}$。
:::

::: {.col .fig}
@fig:ch04-mlp-xavier-balance
:::
:::
:::

::: {.slide title="面向 ReLU 网络的 He（Kaiming）初始化"}
[He 初始化]{.kicker}

::: {.cols .vc}
::: {.col}
$$v^{(k)} = \frac{1}{2}\, n_{\textrm{in}}\, \tau^2\, v^{(k-1)} \quad \Longrightarrow \quad \tau^2 = \frac{2}{n_{\textrm{in}}}$$

- **ReLU 把二阶矩（second moment）减半：** 把对称、零均值的预激活 $z$ 的负半轴置零，得到 $\mathbb{E}[\mathrm{ReLU}(z)^2] = \frac{1}{2}\mathbb{E}[z^2]$。
- **He / Kaiming 规则（He 等人，2015）：** 把权重方差加倍为 $\tau^2 = 2 / n_{\textrm{in}}$，使得 $\frac{1}{2}n_{\textrm{in}}\tau^2 = 1$ 在任意深度的 ReLU 堆叠上都成立。
:::

::: {.col .fig}
@fig:ch04-mlp-he-relu-halving
:::
:::
:::

::: {.slide title="10 个 ReLU 层上测得的激活方差"}
[深度上的 Xavier 与 He]{.kicker}

::: {.cols .vc}
::: {.col}
- **设置：** 宽度 $h = 256$ 的 10 个 ReLU 层，三种初始化；Xavier 与 He 每层相差一个因子 2。
- **$\mathcal{N}(0, 0.01^2)$：** 到第 10 层塌缩到 $\sim 10^{-19}$。
- **Xavier（$\tau^2 = 1/h$）：** 每个 ReLU 层损失因子 $1/2$，10 层上衰减 $2^{-10} \approx 10^{-3}$。
- **He（$\tau^2 = 2/h$）：** 在全部 10 层上，激活均方和反向梯度均方都保持在 $1$ 附近，大约在因子 $2$ 之内。
:::

::: {.col .fig}
@!numerical-stability-and-init-depth-sweep
:::
:::
:::

::: {.slide title="构造参数化的 10 层 DeepMLP"}
[深层网络的构造]{.kicker}

为检验初始权重的尺度如何决定可训练性，`DeepMLP(std, lr, depth=10, width=256)` 堆叠 $10$ 个隐藏 ReLU 层（$784 \to 256 \times 10 \to 10$），并用标准差 `std(n_in, n_out)` 初始化每一层的权重：

@-numerical-stability-and-init-training-a-deep-network-1
:::

::: {.slide title="在 Fashion-MNIST 上训练 10 层 MLP"}
[对真实训练的影响]{.kicker}

::: {.cols .vc}
::: {.col}
- **设置：** 一个有 10 个隐藏层的 ReLU `DeepMLP`（$784 \to 256 \times 10 \to 10$），在 Fashion-MNIST 上以 $\eta = 0.05$ 训练 10 轮。
- **$\mathcal{N}(0, 0.01^2)$：** 完全无法训练——损失平停在 $\log 10 \approx 2.30$（准确率 $10\%$）。
- **Xavier：** 第 1 轮起步很慢（因为信号衰减了 $2^{-10}$），随后恢复到 $80\%$ 以上的准确率。
- **He 初始化：** 从第 1 轮起训练损失就陡峭下降，并干净地达到 $85$–$87\%$ 的验证准确率。
:::

::: {.col .fig}
@!numerical-stability-and-init-training-a-deep-network-2
:::
:::
:::

::: {.slide title="注意：框架的默认初始化很少是 He" only="pytorch"}
[框架默认值的陷阱]{.kicker}

标准框架的线性层*并不*默认使用 He 初始化——在很深的普通 ReLU 堆叠里若原样保留默认值，信号会逐步衰减：

| 框架层 | 内置默认分布 | 权重方差 $\tau^2$ | ReLU 乘数 $\frac{1}{2}h\tau^2$（$h = 256$） |
|:--|:--|--:|--:|
| **PyTorch** `nn.Linear` | $U(-1/\sqrt{n_{\textrm{in}}}, 1/\sqrt{n_{\textrm{in}}})$ | $\frac{1}{3 n_{\textrm{in}}}$ | $\frac{1}{6} \approx 0.167$（每层） |
| **显式 He 正态** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **$1.000$（每层）** |
:::

::: {.slide title="注意：框架的默认初始化很少是 He" only="tensorflow"}
[框架默认值的陷阱]{.kicker}

标准框架的线性层*并不*默认使用 He 初始化——在很深的普通 ReLU 堆叠里若原样保留默认值，信号会逐步衰减：

| 框架层 | 内置默认分布 | 权重方差 $\tau^2$ | ReLU 乘数 $\frac{1}{2}h\tau^2$（$h = 256$） |
|:--|:--|--:|--:|
| **TensorFlow** `Dense` | Glorot 均匀（$n_{\textrm{in}} = n_{\textrm{out}} = h$） | $\frac{1}{n_{\textrm{in}}}$ | $\frac{1}{2} = 0.500$（每层） |
| **显式 He 正态** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **$1.000$（每层）** |
:::

::: {.slide title="注意：框架的默认初始化很少是 He" only="jax"}
[框架默认值的陷阱]{.kicker}

标准框架的线性层*并不*默认使用 He 初始化——在很深的普通 ReLU 堆叠里若原样保留默认值，信号会逐步衰减：

| 框架层 | 内置默认分布 | 权重方差 $\tau^2$ | ReLU 乘数 $\frac{1}{2}h\tau^2$（$h = 256$） |
|:--|:--|--:|--:|
| **JAX / Flax** `nnx.Linear` | LeCun 正态 $\mathcal{N}(0, 1/n_{\textrm{in}})$ | $\frac{1}{n_{\textrm{in}}}$ | $\frac{1}{2} = 0.500$（每层） |
| **显式 He 正态** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **$1.000$（每层）** |
:::

::: {.slide title="注意：框架的默认初始化很少是 He" only="mxnet"}
[框架默认值的陷阱]{.kicker}

标准框架的线性层*并不*默认使用 He 初始化——在很深的普通 ReLU 堆叠里若原样保留默认值，信号会逐步衰减：

| 框架层 | 内置默认分布 | 权重方差 $\tau^2$ | ReLU 乘数 $\frac{1}{2}h\tau^2$（$h = 256$） |
|:--|:--|--:|--:|
| **MXNet** `nn.Dense` | 均匀 $U(-0.07, 0.07)$ | $\frac{0.07^2}{3} \approx 0.00163$ | $\approx 0.209$（每层） |
| **显式 He 正态** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **$1.000$（每层）** |
:::

::: {.slide title="破除对称性：权重为什么不能是常数"}
[置换对称性]{.kicker}

为什么不把 $\mathbf{W}^{(1)}$ 的每个元素确定性地初始化为常数 $c = \sqrt{2/n_{\textrm{in}}}$？它的均方恰好是 He 所要求的 $c^2 = 2/n_{\textrm{in}}$。

@!numerical-stability-and-init-symmetry-among-hidden-units

- **置换不变性（permutation invariance）：** 若置换 $\mathbf{W}^{(1)}$ 的列以及 $\mathbf{W}^{(2)}$ 中对应的行，MLP 的输出不变。
- **SGD 的确定性不动点：** 若 $\mathbf{W}^{(1)}$ 的所有列一开始相同（$c$），并且 $\mathbf{W}^{(2)}$ 的所有行一开始相同（$c_{\textrm{out}}$），则每个隐藏单元收到相同的梯度（上面的差异为 `0.00`），并永远保持相同，于是宽度 $h$ 变成 $1$ 个有效单元。
:::

::: {.slide title="仅靠初始化在训练中无法修好的事情"}
[初始化的限度]{.kicker}

::: {.cols .vc}
::: {.col}
- **第 1 步之后的相关漂移：** $\mathrm{Var}[o_j] = n_{\textrm{in}}\tau^2\gamma^2$ 假定第 $0$ 步的权重与输入相互独立；一旦 SGD 更新了 $\mathbf{W}^{(k)}$，层的增益（gain）就可能漂离 $1$。
- **ReLU 的重缩放对称性：** 因为当 $\alpha > 0$ 时 $\mathrm{ReLU}(\alpha z) = \alpha\,\mathrm{ReLU}(z)$，把传入权重乘以 $\alpha$、传出权重乘以 $1/\alpha$ 会保持函数不变，同时扭曲梯度范数。
- **深层架构的稳定手段（$K \ge 50$）：** 把 He/Xavier 初始化与 **批量归一化（batch normalization, BatchNorm）/ 层归一化（layer normalization, LayerNorm）** 以及**残差跳跃连接**结合起来。
:::

::: {.col .fig .big}
@fig:ch04-mlp-init-limits
:::
:::
:::

::: {.slide title="概念检查：初始化尺度与对称性"}
[检查]{.kicker}

检验你对方差传播和破除对称性的理解：

1. **He 尺度的计算：** 对我们这个 Fashion-MNIST ReLU MLP 的第一层（$n_{\textrm{in}} = 784 \to n_{\textrm{out}} = 256$），Xavier 和 He 分别规定的权重标准差 $\tau$ 是多少？
2. **带泄漏 ReLU 的初始化：** 设某一隐藏层使用带泄漏的 ReLU（Leaky ReLU）$\phi(z) = \max(z, \alpha z)$，其中 $\alpha = 0.1$。对对称、零均值的 $z$，$\mathbb{E}[\phi'(z)^2]$ 是多少？什么样的权重方差 $\tau^2$ 能保持均方？
3. **用偏置破除对称性：** 若全部权重从零开始（$\mathbf{W}^{(1)} = \mathbf{0}, \mathbf{W}^{(2)} = \mathbf{0}$），把 $\mathbf{b}^{(1)}$ 初始化为彼此不同的随机数，能否在第 1 步打破隐藏单元的对称性？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **第一层的 $\tau$：** Xavier 给出 $\tau = \sqrt{2/(784 + 256)} = \sqrt{2/1040} \approx 0.0439$；He 给出 $\tau = \sqrt{2/784} = 1/19.8 \approx 0.0505$（比 $0.01$ 大 $5\times$）。
2. **带泄漏的 ReLU：** $z > 0$ 时 $\phi'(z)^2 = 1$（概率 $1/2$），$z < 0$ 时为 $\alpha^2$（概率 $1/2$），因此 $\mathbb{E}[\phi'(z)^2] = \frac{1 + \alpha^2}{2}$，并且 $\tau^2 = \frac{2}{(1 + \alpha^2)n_{\textrm{in}}}$。
3. **零权重：** 若 $\mathbf{W}^{(2)} = \mathbf{0}$，则 $\partial L / \partial \mathbf{H} = (\partial L / \partial \mathbf{O})\mathbf{W}^{(2)\top} = \mathbf{0}$，因此无论 $\mathbf{b}^{(1)}$ 取何值，第 1 步上*所有*隐藏单元都有 $\partial L / \partial \mathbf{W}^{(1)} = \mathbf{0}$。随机权重必不可少。
:::
:::

::: {.slide title="小结：数值稳定性与初始化"}
[要点]{.kicker}

| 初始化 / 情形 | 权重方差 $\tau^2$ | 逐层乘数（$\text{ReLU}$） | 10 层信号缩放 | 深度学习中的角色与行为 |
|:--|:--|--:|--:|:--|
| **小的固定 $\mathcal{N}(0, 0.01^2)$** | $10^{-4}$ | $\frac{1}{2}h(10^{-4}) = 0.0128$ | $\sim 10^{-17}$（消失） | 冻住靠前的层；10 层 MLP 一直卡在 $\log 10$ |
| **大的固定 $\mathcal{N}(0, 1)$** | $1$ | $\frac{1}{2}h(1) = 128$ | $\sim 10^{19}$（爆炸） | 使 `float32` 溢出为 `inf`/`NaN`，或让 SGD 失去稳定 |
| **sigmoid（$\sigma(z)$）** | $1/n_{\textrm{in}}$ | $\mathbb{E}[\sigma'(z)^2] \le 1/16$ | $\le 16^{-9} \approx 10^{-11}$ | 斜率 $\le 1/4$，再加上尾部饱和，造成梯度消失 |
| **Xavier / Glorot** | $\frac{2}{n_{\textrm{in}} + n_{\textrm{out}}}$ | $\frac{1}{2}$（在 ReLU 上）；$1$（在 $\tanh$ 上） | $2^{-10} \approx 10^{-3}$（在 ReLU 上） | 线性层、$\tanh$ 以及注意力（attention）投影层的标准选择 |
| **He / Kaiming** | $\frac{2}{n_{\textrm{in}}}$ | $\frac{1}{2}n_{\textrm{in}}\bigl(\frac{2}{n_{\textrm{in}}}\bigr) = 1$ | $\approx 1.0$（所有层） | ReLU/GELU 网络的标准选择；在深处也能立刻开始训练 |
| **常数权重（$w_{ij} = c$）** | $c^2 = 2/n_{\textrm{in}}$ | 保持范数，秩（rank）为 $1$ | 所有列都相同 | 未能打破置换对称性；$h$ 个单元表现得如同 $1$ 个 |
:::
