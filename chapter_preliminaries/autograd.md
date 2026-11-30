```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 自动微分（Automatic Differentiation）
:label:`sec_autograd`

在 :numref:`sec_calculus` 中，手算我们这个含两个参数（parameter）的直线模型（model）的梯度（gradient）$\nabla_{\mathbf{w}} L = \mathbf{X}^\top (2\mathbf{r}) = (2, 4)$ 十分直接，而要在几十个层（layer）和数十亿个参数上这样做就毫无希望。现代深度学习（deep learning）框架（framework）借助*自动微分*（automatic differentiation, *autograd*）把这件事自动化：程序在对一个标量（scalar）损失（loss）求值时，框架把基本运算（elementary operation）追踪进一张*计算图*（computational graph），再反向遍历这张图，也就是做*反向传播*（backpropagation），从而机械地套用链式法则（chain rule）。值得注意的是，无论模型有两个参数还是十亿个参数，一次反向扫描（backward sweep）就能算出关于*全部*参数的精确梯度，代价只是前向传播（forward pass）开销的一个不大的常数倍。

```{.python .input #autograd-automatic-differentiation}
%%tab mxnet
from mxnet import autograd, np as mnp, npx
npx.set_np()
```

```{.python .input #autograd-automatic-differentiation}
%%tab pytorch
import torch
```

```{.python .input #autograd-automatic-differentiation}
%%tab tensorflow
import tensorflow as tf
```

```{.python .input #autograd-automatic-differentiation}
%%tab jax
import jax
from jax import numpy as jnp
```

## 计算梯度（Computing Gradients）

### 前向传播（The Forward Pass）

我们先用框架里的张量（tensor），搭起 :numref:`sec_calculus` 中的直线模型 $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$，取 $\mathbf{w} = (1, 0)$，并且只写下前向传播：

```{.python .input #autograd-a-simple-function-1}
%%tab mxnet
X = mnp.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])  # [1, input]
y = mnp.array([1.0, 1.0, 0.0])
w = mnp.array([1.0, 0.0])

def loss(w):
    return ((X @ w - y) ** 2).sum()
```

```{.python .input #autograd-a-simple-function-1}
%%tab pytorch
X = torch.tensor([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])  # [1, input]
y = torch.tensor([1.0, 1.0, 0.0])
w = torch.tensor([1.0, 0.0])

def loss(w):
    return ((X @ w - y) ** 2).sum()
```

```{.python .input #autograd-a-simple-function-1}
%%tab tensorflow
X = tf.constant([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])  # [1, input]
y = tf.constant([1.0, 1.0, 0.0])
w = tf.constant([1.0, 0.0])

def loss(w):
    return tf.reduce_sum((tf.linalg.matvec(X, w) - y) ** 2)
```

```{.python .input #autograd-a-simple-function-1}
%%tab jax
X = jnp.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])  # [1, input]
y = jnp.array([1.0, 1.0, 0.0])
w = jnp.array([1.0, 0.0])

def loss(w):
    return ((X @ w - y) ** 2).sum()
```

:begin_tab:`mxnet, pytorch, tensorflow`
因为记录运算并保存中间激活值（activation）会占用内存，框架只追踪那些依赖于被显式标成需要梯度的参数的运算。
:end_tab:

:begin_tab:`mxnet`
调用 `w.attach_grad()` 将 `w` 标记为做梯度追踪（gradient tracking），并分配它的梯度缓冲区（gradient buffer）`w.grad`（初始化为零）：
:end_tab:

:begin_tab:`pytorch`
调用 `w.requires_grad_(True)` 会原地（in place）标记 `w`，于是 PyTorch 追踪涉及 `w` 的运算，并把得到的梯度存入 `w.grad`：
:end_tab:

:begin_tab:`tensorflow`
把 `w` 包进 `tf.Variable`，就把它标成可训练参数，梯度带（gradient tape）会自动监视它：
:end_tab:

```{.python .input #autograd-a-simple-function-2}
%%tab mxnet
w.attach_grad()
w.grad
```

```{.python .input #autograd-a-simple-function-2}
%%tab pytorch
w.requires_grad_(True)
```

```{.python .input #autograd-a-simple-function-2}
%%tab tensorflow
w = tf.Variable(w)
```

:begin_tab:`mxnet`
现在我们在 `with autograd.record():` 代码块里计算 `L = loss(w)`，这样 MXNet 就会记录连接 `w` 与 `L` 的那些运算：
:end_tab:

:begin_tab:`pytorch`
现在我们计算 `L = loss(w)`，PyTorch 会自动记录连接 `w` 与 `L` 的那一串运算：
:end_tab:

:begin_tab:`tensorflow`
现在我们在 `with tf.GradientTape() as t:` 代码块里计算 `L = loss(w)`，这样 TensorFlow 就会把连接 `w` 与 `L` 的运算记到梯度带 `t` 上：
:end_tab:

:begin_tab:`jax`
JAX 采用纯粹的函数式（functional）做法：数组（array）不携带可变（mutable）的梯度缓冲区，因此单独计算 `loss(w)` 只是做普通的数组运算，并返回 `1.0`。求导留到下面再做，那时 `jax.grad(loss)` 才会去追踪 `loss`：
:end_tab:

```{.python .input #autograd-a-simple-function-3}
%%tab mxnet
with autograd.record():  # record the operations that compute the loss
    L = loss(w)
L
```

```{.python .input #autograd-a-simple-function-3}
%%tab pytorch
L = loss(w)
L
```

```{.python .input #autograd-a-simple-function-3}
%%tab tensorflow
with tf.GradientTape() as t:  # record the operations on the tape t
    L = loss(w)
L
```

```{.python .input #autograd-a-simple-function-3}
%%tab jax
loss(w)
```

:begin_tab:`pytorch`
注意 `L` 上的 `grad_fn=<SumBackward0>`，它记录的是计算图中的最后一步运算。
:end_tab:

记录下来的轨迹（trace）构成 :numref:`fig_autograd_graph` 所示的*计算图*，并把损失拆成四个基本运算：$\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$、$\mathbf{r} = \hat{\mathbf{y}} - \mathbf{y}$、$\mathbf{s} = \mathbf{r} \odot \mathbf{r}$，以及 $L = \sum_i s_i$。

![下图是 $L = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ 在 $\mathbf{w} = (1, 0)$ 处的计算图：$\mathbf{w}$ 以及由它算出的每个值各有一个节点（node）；常数 $\mathbf{X}$ 与 $\mathbf{y}$ 没有画出，$\mathbf{r} \odot \mathbf{r}$ 是逐元素（elementwise）平方。每个节点标出它的值（黑色）以及 $L$ 关于它的梯度（红色）。前向传播（蓝色）从左到右；反向传播（backward pass）（红色）从 $1$ 出发，它位于 $L$，并自右向左套用每个运算的局部法则（local rule）。](../img/autograd-comp-graph.svg)
:label:`fig_autograd_graph`

### 反向传播（The Backward Pass）

触发反向传播之后，灵敏度（sensitivity）从输出处的 $\partial L/\partial L = 1$ 出发，经每个节点的局部导数（derivative）法则传回 $\mathbf{w}$，

$$\nabla_{\mathbf{s}} L = \mathbf{1} \to \nabla_{\mathbf{r}} L = 2\mathbf{r} \to \nabla_{\hat{\mathbf{y}}} L = 2\mathbf{r} \to \nabla_{\mathbf{w}} L = \mathbf{X}^\top(2\mathbf{r}),$$

再次得到 $(2, 4)$：

:begin_tab:`mxnet, pytorch`
`L.backward()` 执行反向传播，并把梯度存入 `w.grad`。
:end_tab:

:begin_tab:`tensorflow`
`t.gradient(L, w)` 依据梯度带 `t` 计算 `L` 关于 `w` 的梯度。
:end_tab:

:begin_tab:`jax`
`jax.grad(loss)(w)` 在 `w` 处对梯度函数求值。
:end_tab:

```{.python .input #autograd-a-simple-function-4}
%%tab mxnet
L.backward()
w.grad
```

```{.python .input #autograd-a-simple-function-4}
%%tab pytorch
L.backward()
w.grad
```

```{.python .input #autograd-a-simple-function-4}
%%tab tensorflow
t.gradient(L, w)
```

```{.python .input #autograd-a-simple-function-4}
%%tab jax
jax.grad(loss)(w)
```

局部的反向法则要用到前向传播留下的中间激活值（例如 $\mathbf{r}$ 与 $\mathbf{X}$），因此训练（training）消耗的内存比推理（inference）多得多（:numref:`fig_autograd_memory`）。

![穿过四个层做前向传播时的内存，各层输出为 $\mathbf{h}_1, \ldots, \mathbf{h}_4$。（a）追踪梯度时，每个输出都被保留，因为反向传播（红色）还会用到它。（b）不追踪时，例如在推理中，下一层一旦用完某个输出，就可以立刻把它释放。](../img/autograd-activation-memory.svg)
:label:`fig_autograd_memory`

### 重复的反向传播（Repeated Backward Passes）

在同一个参数向量（vector）$\mathbf{w}$ 上第二次求梯度时，会发生什么？

:begin_tab:`jax`
因为 `jax.grad(loss)(w)` 是纯函数（pure function），每次调用都返回一个新数组，并且不在 `w` 上保存状态，所以反复调用总是返回 `(2, 4)`，没有副作用（side effect）；要跨微批量（micro-batch）累加梯度，只需把返回的数组显式相加。
:end_tab:

```{.python .input #autograd-a-simple-function-6}
%%tab mxnet
with autograd.record():
    L = loss(w)
L.backward()
w.grad  # overwritten by the new gradient
```

```{.python .input #autograd-a-simple-function-6}
%%tab pytorch
L = loss(w)
L.backward()
w.grad  # the new gradient was added to the old one
```

```{.python .input #autograd-a-simple-function-6}
%%tab tensorflow
with tf.GradientTape() as t:
    L = loss(w)
t.gradient(L, w)  # a new tensor; nothing is stored in w
```

:begin_tab:`mxnet`
MXNet 默认在每一次新的反向传播时覆盖 `w.grad`，于是再次返回 `(2, 4)`。
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 里，`w.grad` 会变成 `(4, 8)`，因为 PyTorch 默认把每个新梯度*加进* `w.grad`，这样跨微批量或多项损失来求和就很方便。在标准的训练循环（training loop）里，下一步之前始终要用 `w.grad.zero_()` 把这块缓冲区清零。
:end_tab:

:begin_tab:`tensorflow`
`t.gradient(L, w)` 返回一个新张量，并不在 `w` 上保存状态，于是再次给出 `(2, 4)`；要跨微批量累加梯度，就把返回的张量显式相加。
:end_tab:

### 向量值函数（Vector-Valued Functions）

当某个运算产生由 $m$ 个输出组成的向量 $\mathbf{u} \in \mathbb{R}^m$，这些输出来自 $n$ 个输入 $\mathbf{x} \in \mathbb{R}^n$，并带有 $m \times n$ 的雅可比矩阵（Jacobian）$\mathbf{J}$ 时，以权重（weight）向量 $\mathbf{v} \in \mathbb{R}^m$ 为种子（seed）的反向传播，计算的是转置（transpose）后的*向量–雅可比积*（vector–Jacobian product, VJP）$\mathbf{J}^\top \mathbf{v} = \nabla_{\mathbf{x}}(\mathbf{v}^\top \mathbf{u})$，而无须把 $\mathbf{J}$ 具体构造出来。传入 $\mathbf{v} = \mathbf{1}$，作用在逐样本（per-example）平方误差（squared error）$(r_1^2, r_2^2, r_3^2)$ 上，求导的就是它们的和：

:begin_tab:`mxnet`
`losses.backward(v)` 接受 $\mathbf{v}$（省略时默认为 $\mathbf{1}$）。
:end_tab:

:begin_tab:`pytorch`
对非标量张量调用 `backward()` 时，必须通过 `gradient=torch.ones(3)` 显式传入 $\mathbf{v}$（等价于 `losses.sum().backward()`）。
:end_tab:

:begin_tab:`tensorflow`
`t.gradient` 通过 `output_gradients` 接受 $\mathbf{v}$（省略时默认为 $\mathbf{1}$）。
:end_tab:

:begin_tab:`jax`
`jax.vjp(losses, w)` 返回前向的值，以及一个把 $\mathbf{v}$ 映到 $(\mathbf{J}^\top\mathbf{v},)$ 的函数。
:end_tab:

```{.python .input #autograd-backward-for-non-scalar-variables}
%%tab mxnet
with autograd.record():
    losses = (X @ w - y) ** 2  # one loss per example
losses.backward(mnp.ones(3))  # v = 1: differentiates losses.sum()
w.grad
```

```{.python .input #autograd-backward-for-non-scalar-variables}
%%tab pytorch
w.grad.zero_()
losses = (X @ w - y) ** 2  # one loss per example
losses.backward(gradient=torch.ones(3))  # = losses.sum().backward()
w.grad
```

```{.python .input #autograd-backward-for-non-scalar-variables}
%%tab tensorflow
with tf.GradientTape() as t:
    losses = (tf.linalg.matvec(X, w) - y) ** 2  # per-example losses
t.gradient(losses, w, output_gradients=tf.ones(3))  # v = 1
```

```{.python .input #autograd-backward-for-non-scalar-variables}
%%tab jax
def losses(w):
    return (X @ w - y) ** 2  # one loss per example

_, vjp = jax.vjp(losses, w)  # vjp maps v to J^T v
vjp(jnp.ones(3))[0]  # v = 1
```

## 控制计算图（Controlling the Graph）

### 分离值（Detaching Values）

*分离*（detach）一个张量，会得到一个数值相同、但在计算图中不再连向其祖先（ancestor）的视图（view）或副本，于是反向传播把它当作常数。考虑 $u = x^2$ 与 $z = u x$，取 $\mathbf{x} = (0, 1, 2, 3)$（:numref:`fig_autograd_detach`）：当 $u$ 仍附着（attached）时，梯度沿两条路径流动，得到 $\partial z/\partial x = 3x^2$；当把 $u$ 分离成 $c$ 时，对 $z = c x$ 求导会把 $c$ 当作常数，得到 $\partial z/\partial x = c = x^2$（每当网络要计算它自己的自举目标（bootstrap target）时，这一点就必不可少，深度 Q 学习（deep Q-learning）即是如此，:numref:`sec_dqn`）。

![乘积 $z = ux$，其中 $u = x^2$：（a）附着，（b）分离。蓝色箭头是前向传播的运算；红色箭头表示反向传播，旁边标着它所乘上的局部导数。分离 $u$ 会造出常数 $c$，数值相同，却不再连接到 $x$。](../img/autograd-detach.svg)
:label:`fig_autograd_detach`

:begin_tab:`mxnet, pytorch`
`u.detach()` 返回一个与 `u` 共用数值、但去掉了历史的张量。
:end_tab:

:begin_tab:`tensorflow`
`tf.stop_gradient(u)` 让 `u` 照常向前传递，同时阻断反向的梯度。
:end_tab:

:begin_tab:`jax`
`jax.lax.stop_gradient(u)` 在被求导的函数内部阻断梯度。
:end_tab:

```{.python .input #autograd-detaching-computation-1}
%%tab mxnet
x = mnp.arange(4.0)
x.attach_grad()
with autograd.record():
    u = x * x
    c = u.detach()  # values of u, no history
    z = c * x
z.backward()
x.grad
```

```{.python .input #autograd-detaching-computation-1}
%%tab pytorch
x = torch.arange(4.0, requires_grad=True)
u = x * x
c = u.detach()  # values of u, no history
z = c * x
z.sum().backward()
x.grad
```

```{.python .input #autograd-detaching-computation-1}
%%tab tensorflow
x = tf.Variable(tf.range(4.0))
with tf.GradientTape() as t:
    u = x * x
    c = tf.stop_gradient(u)  # values of u, no history
    z = c * x
t.gradient(z, x)
```

```{.python .input #autograd-detaching-computation-1}
%%tab jax
x = jnp.arange(4.0)

def z(x):
    u = x * x
    c = jax.lax.stop_gradient(u)  # values of u, no history
    return c * x

jax.grad(lambda x: z(x).sum())(x)
```

反过来，如果不分离 `u` 就直接计算 `z = u * x`，反向传播会流过 $z = x^3$ 的两个因子，并返回 $\partial z / \partial x = 3x^2 = (0, 3, 12, 27)$：

```{.python .input #autograd-detaching-computation-2}
%%tab mxnet
with autograd.record():
    u = x * x
    z = u * x
z.backward()
x.grad
```

```{.python .input #autograd-detaching-computation-2}
%%tab pytorch
x.grad.zero_()
z = u * x
z.sum().backward()
x.grad
```

```{.python .input #autograd-detaching-computation-2}
%%tab tensorflow
with tf.GradientTape() as t:
    u = x * x
    z = u * x
t.gradient(z, x)
```

```{.python .input #autograd-detaching-computation-2}
%%tab jax
jax.grad(lambda x: (x * x * x).sum())(x)
```

### 关闭梯度追踪（Disabling Gradient Tracking）

在验证（validation）、推理，或做参数更新 $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$ 时，我们关闭梯度追踪，使这些运算不被记到损失的图上：

:begin_tab:`mxnet`
`autograd.record()` 之外的代码不会被记录；`w[:] = ...` 原地更新 `w`，同时保留 `w.grad`。
:end_tab:

:begin_tab:`pytorch`
`with torch.no_grad():` 关闭追踪（原地修改一个 `requires_grad=True` 的叶张量（leaf tensor）时必须如此）。
:end_tab:

:begin_tab:`tensorflow`
`tf.GradientTape` 之外的代码不会被记录；`w.assign_sub(...)` 原地更新 `w`。
:end_tab:

:begin_tab:`jax`
在 `jax.grad` 之外，数组运算不会被追踪。
:end_tab:

```{.python .input #autograd-turning-off-gradient-tracking-1}
%%tab mxnet
w[:] = w - 0.1 * w.grad  # outside autograd.record(): not recorded
w, loss(w)
```

```{.python .input #autograd-turning-off-gradient-tracking-1}
%%tab pytorch
with torch.no_grad():  # nothing in this block is recorded
    w -= 0.1 * w.grad
    L = loss(w)
w, L
```

```{.python .input #autograd-turning-off-gradient-tracking-1}
%%tab tensorflow
with tf.GradientTape() as t:
    L = loss(w)
w.assign_sub(0.1 * t.gradient(L, w))  # outside the tape
w.numpy(), round(float(loss(w)), 4)
```

```{.python .input #autograd-turning-off-gradient-tracking-1}
%%tab jax
w = w - 0.1 * jax.grad(loss)(w)
w, loss(w)
```

正如 :numref:`sec_calculus` 中那样，以 $\eta = 0.1$ 走一步，会把 $\mathbf{w}$ 从 $(1, 0)$ 移到 $(0.8, -0.4)$，并把损失从 $1$ 降到 $0.4$。

## 对程序求导（Differentiating Programs）

### 控制流（Control Flow）
:label:`subsec_autograd_control_flow`

因为自动微分记录的是给定输入上*实际执行了*的基本运算序列，它可以直接对含有依赖于数据（data-dependent）的 `while` 循环以及 `if`/`else` 分支（branch）的 Python 函数求导：

```{.python .input #autograd-gradients-and-python-control-flow-1}
%%tab mxnet
def f(a):
    b = a * 2
    while mnp.linalg.norm(b) < 1000:
        b = b * 2
    if b.sum() > 0:
        c = b
    else:
        c = 100 * b
    return c
```

```{.python .input #autograd-gradients-and-python-control-flow-1}
%%tab pytorch
def f(a):
    b = a * 2
    while torch.linalg.vector_norm(b) < 1000:
        b = b * 2
    if b.sum() > 0:
        c = b
    else:
        c = 100 * b
    return c
```

```{.python .input #autograd-gradients-and-python-control-flow-1}
%%tab tensorflow
def f(a):
    b = a * 2
    while tf.norm(b) < 1000:
        b = b * 2
    if tf.reduce_sum(b) > 0:
        c = b
    else:
        c = 100 * b
    return c
```

```{.python .input #autograd-gradients-and-python-control-flow-1}
%%tab jax
def f(a):
    b = a * 2
    while jnp.linalg.norm(b) < 1000:
        b = b * 2
    if b.sum() > 0:
        c = b
    else:
        c = 100 * b
    return c
```

对任意非零标量 $a$（在 $a = 0$ 处 `while` 循环永远不会结束），`f(a)` 做一串固定的、乘以 $2$（以及可能乘以 $100$）的乘法，因此 `f(a) = k * a` 是分段线性（piecewise linear）的，局部斜率（slope）为 $k = f(a)/a$（:numref:`fig_autograd_dynamic`）。具体而言，$a = 0.3$ 加倍 $12$ 次后达到 $0.3 \times 2^{12} = 1228.8 \ge 1000$，并走正分支（$k = 2^{12} = 4096$）；而 $a = -0.75$ 加倍 $11$ 次后到达 $-1536$，并走 `else` 分支（$k = 100 \times 2^{11} = 204{,}800$）。自动微分把这两个斜率都恢复了出来：

```{.python .input #autograd-gradients-and-python-control-flow-2}
%%tab mxnet
for value in (0.3, -0.75):
    a = mnp.array(value)
    a.attach_grad()
    with autograd.record():
        fa = f(a)
    fa.backward()
    print(f'a = {value:5.2f}   f(a) / a = {float(fa) / value:6.0f}   '
          f'gradient = {float(a.grad):6.0f}')
```

```{.python .input #autograd-gradients-and-python-control-flow-2}
%%tab pytorch
for value in (0.3, -0.75):
    a = torch.tensor(value, requires_grad=True)
    fa = f(a)
    fa.backward()
    print(f'a = {value:5.2f}   f(a) / a = {fa.item() / value:6.0f}   '
          f'gradient = {a.grad.item():6.0f}')
```

```{.python .input #autograd-gradients-and-python-control-flow-2}
%%tab tensorflow
for value in (0.3, -0.75):
    a = tf.Variable(value)
    with tf.GradientTape() as t:
        fa = f(a)
    print(f'a = {value:5.2f}   f(a) / a = {float(fa) / value:6.0f}   '
          f'gradient = {float(t.gradient(fa, a)):6.0f}')
```

```{.python .input #autograd-gradients-and-python-control-flow-2}
%%tab jax
for value in (0.3, -0.75):
    a = jnp.array(value)
    print(f'a = {value:5.2f}   f(a) / a = {f(a) / a:6.0f}   '
          f'gradient = {jax.grad(f)(a):6.0f}')
```

![`f` 对两个输入所记录的图。对 $a = 0.3$，`f` 把 $a$ 加倍 $12$ 次并走第一条分支；对 $a = -0.75$，它把 $a$ 加倍 $11$ 次并走第二条分支。每张图关于 $a$ 都是线性的，而且各有自己的斜率。](../img/autograd-dynamic.svg)
:label:`fig_autograd_dynamic`

请记住，自动微分求导的是*已执行的轨迹*，而不是那个抽象的数学函数：在循环次数发生跳跃的阈值（threshold）处，$f(a)$ 是不连续的（discontinuous），但自动微分返回的仍是实际所走那条分支的斜率。

## 前向模式与反向模式（Forward and Reverse Mode）
:label:`subsec_autograd_fwd_rev`

对于映射 $\mathbf{f} : \mathbb{R}^n \to \mathbb{R}^m$，其 $m \times n$ 的雅可比矩阵为 $\mathbf{J}$，链式法则可以沿任一方向遍历（:numref:`fig_autograd_fwd_rev`；参见 :citet:`Wengert.1964,Linnainmaa.1970` 与 :numref:`sec_mdl-matrix-calculus-autodiff`）：

* **反向模式（reverse mode）（向量–雅可比积，VJP）：** 在输出处以 $\mathbf{v} \in \mathbb{R}^m$ 为种子做一次反向扫描，算出 $\mathbf{J}^\top \mathbf{v}$；若改以 $j^\textrm{th}$ 标准基向量（standard basis vector）$\mathbf{v} = \mathbf{e}_j$ 为种子，就抽出第 $j$ 行，这一行属于 $\mathbf{J}$（完整的雅可比矩阵要 $m$ 次扫描）。
* **前向模式（forward mode）（雅可比–向量积（Jacobian–vector product, JVP））：** 在输入处以切向量（tangent）$\mathbf{d} \in \mathbb{R}^n$ 为种子做一次前向扫描（forward sweep），让导数与数值一起向前传播，从而算出 $\mathbf{J}\mathbf{d}$；若以 $\mathbf{d} = \mathbf{e}_i$ 为种子，就抽出第 $i$ 列，这一列属于 $\mathbf{J}$（完整的雅可比矩阵要 $n$ 次扫描，内存开销（memory overhead）恒为 $2\times$）。

![填充函数的 $m \times n$ 雅可比矩阵 $\mathbf{J}$ 的两种方式，该函数有 $n$ 个输入和 $m$ 个输出：（a）前向模式，一共 $n$ 次扫描；（b）反向模式，一共 $m$ 次扫描。](../img/autograd-fwd-vs-rev.svg)
:label:`fig_autograd_fwd_rev`

:begin_tab:`mxnet`
MXNet 只实现反向模式的自动微分。
:end_tab:

:begin_tab:`pytorch`
PyTorch 提供 `torch.func.vjp`、`torch.func.jvp`、`torch.func.jacrev` 与 `torch.func.jacfwd`。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 提供 `GradientTape.jacobian`（反向模式）与 `tf.autodiff.ForwardAccumulator`（前向模式）。
:end_tab:

:begin_tab:`jax`
JAX 提供 `jax.vjp`、`jax.jvp`、`jax.jacrev` 与 `jax.jacfwd`。
:end_tab:

标量损失函数（loss function）有 $m = 1$ 个输出和 $n$ 个参数，因此它的雅可比矩阵是单独的一行 $\nabla_{\mathbf{w}} L^\top$。反向模式（*反向传播*）用*一次扫描*算出梯度的全部 $n$ 个分量，而前向模式则需要 $n$ 次扫描，这也说明了为什么训练深度网络（deep network）时普遍使用反向模式。

## 小结

自动微分把前向传播的基本运算追踪成一张计算图，再反向套用局部的导数法则来计算精确梯度，在我们的直线模型上复现出 $\nabla_{\mathbf{w}} L = (2, 4)$，无须手写导数代码。分离一个中间值会切断它的历史，于是反向传播把它当作常数；关闭梯度追踪则让参数更新和推理时的求值留在图外，并避免缓存前向的激活值。因为这张图记录的是给定输入上实际执行了的运算，自动微分能无缝地穿过 Python 的循环与条件语句求导。最后，一次前向模式的扫描算出雅可比–向量积 $\mathbf{J}\mathbf{d}$（每个基向量种子（basis seed）对应一列），而一次反向模式的扫描算出向量–雅可比积 $\mathbf{J}^\top\mathbf{v}$（每个基向量种子对应一行），因此对标量损失（$m = 1$）而言，一次反向扫描就给出全部 $n$ 个参数的梯度。

## 练习

:begin_tab:`mxnet`
1. [code] **分离的中间量。** 设 `u = x * x`、`c = u.detach()`，并考虑 `z = c * c`、`z = u * c` 与 `z = u * u`。对每一个 `z`，在 `autograd.record()` 的作用域（scope）内重新计算 `u`、`c` 与 `z`，并调用 `z.backward()`。在运行任何代码之前，预测每次调用的结果，包括得到的 `x.grad`。检验你的预测，并解释 `z = u * c` 与 `z = u * u` 的梯度之比。

2. [code] **手动更新参数。** 把本节的梯度步骤写成 `w = w - 0.1 * w.grad`，而不是 `w[:] = w - 0.1 * w.grad`，并查看 `w.grad`。解释这一重新绑定（rebinding）对 `attach_grad` 所分配的缓冲区做了什么，预测再做一次被记录的前向传播并接上 `backward` 会怎样，然后检验。
:end_tab:

:begin_tab:`pytorch`
1. [code] **分离的中间量。** 设 `u = x * x`、`c = u.detach()`，并考虑 `z = c * c`、`z = u * c` 与 `z = u * u`。对每一个 `z`，重新计算 `u` 与 `c`，重置 `x.grad`，并对 `z` 各分量之和调用 `backward`。在运行任何代码之前，预测每次调用的结果，包括得到的 `x.grad`。检验你的预测，并解释 `z = u * c` 与 `z = u * u` 的梯度之比。

2. [code] **手动更新参数。** 在 `torch.no_grad()` 之外，把本节的梯度步骤写成 `w = w - 0.1 * w.grad`，并查看 `w.requires_grad`、`w.grad_fn`、`w.is_leaf` 与 `w.grad`。解释这次更新对图做了什么，预测再做一次前向传播与反向传播之后 `w.grad` 里会留下什么，然后检验。
:end_tab:

:begin_tab:`tensorflow`
1. [code] **分离的中间量。** 在一条持久（persistent）的 `tf.GradientTape` `t` 内设 `u = x * x`、`c = tf.stop_gradient(u)`。在运行任何代码之前，对全部在 `t` 内算出的 `z = c * c`、`z = u * c` 与 `z = u * u`，预测 `t.gradient(z, x)`。检验你的预测，并解释 `z = u * c` 与 `z = u * u` 的结果之比。

2. [code] **手动更新参数。** 把本节的梯度步骤写成 `w = w - 0.1 * g`，其中 `g` 是梯度带返回的梯度，而不使用 `assign_sub`，并查看 `type(w)`。预测在一条新梯度带下，对第二次前向传播调用 `gradient` 会返回什么，加以检验，并解释为什么训练循环要用 `assign_sub` 来更新变量。
:end_tab:

:begin_tab:`jax`
1. [code] **分离的中间量。** 写三个关于 `x` 的函数，它们计算 `u = x * x` 与 `c = jax.lax.stop_gradient(u)`，并分别返回 `c * c`、`u * c` 与 `u * u`。在运行任何代码之前，预测每个结果的各分量之和关于 `x` 的梯度。用 `jax.grad` 检验你的预测，并解释 `u * c` 与 `u * u` 的结果之比。

2. [code] **手动更新参数。** 设 `w = jnp.arange(4.0)`，以及 `g = lambda x: (w * x).sum()`，后者从外围作用域读到 `w`。预测 `jax.grad(g)(x)`，加以检验，并说明 `jax.grad` 是对哪个数组求导。然后改写 `g`，使 `jax.grad` 返回 `(w * x).sum()` 关于 `w` 的梯度，用它以学习率（learning rate）0.1 对 `w` 更新一次，并解释这说明 JAX 的训练循环必须如何把参数传给损失函数。
:end_tab:

3. [code] **从标量输入到向量输入。** 把 :numref:`subsec_autograd_control_flow` 中所定义函数 `f` 的标量输入 `a` 换成一个长度为 5 的随机向量，并对 `fa = f(a)` 的各分量之和关于 `a` 求导。
    1. 用 `a` 表示出 `f(a)`，给出 `f` 在 `a` 处的雅可比矩阵，以及 `fa` 各分量之和的梯度。
    1. 用自动微分计算这个梯度，并检验它是否仍然逐元素等于 `fa / a`。
    1. 描述使 `f` 发生跳跃的输入 `a` 所组成的集合。这个集合的哪一部分，在输入为标量时并没有对应物？

1. [code] **程序与函数。** 自动微分求导的是程序所执行的运算，而不是程序所计算的那个函数。
    1. 函数 $|x|$ 与 $\sqrt{x^2}$ 相等。用框架的绝对值与平方根，以自动微分分别计算它们在 $x = 0$ 处的导数。用所涉及运算的局部导数解释这两个结果。这两个函数在 $0$ 处都没有导数；其中哪一个结果对训练危害更大，为什么？
    1. 写一个程序，使它返回 $x^2$，而且对每一个输入 $x$ 都如此，但它在 $x = 0$ 处的自动导数是 $1$ 而不是 $0$。解释为什么自动微分发现不了这个差别。

1. **二阶导数的代价。** ● :numref:`subsec_autograd_fwd_rev` 中的计数论证（counting argument）把含 $n$ 个参数的标量损失的梯度代价定为一遍反向扫描。用同一论证，以函数求值（function evaluation）为单位，估计完整黑塞矩阵（Hessian）（也就是二阶导数（second derivative）组成的 $n \times n$ 矩阵（matrix））的代价，以及一次黑塞–向量积（Hessian–vector product）的代价。解释这两种代价之间的差别。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/34)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/35)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/200)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17970)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §1.5]{.kicker}

自动微分：计算图、反向模式自动微分，以及动态程序<br>**前向与反向模式 · 计算图 · VJP · 分离与内存控制 · 动态控制流**
:::
:::

::: {.slide title="对代码求导的三种方式：为什么深度学习需要自动微分"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **符号代数（symbolic algebra）：** 表达式会指数级膨胀；无法处理 Python 的循环与分支。
- **数值有限差分（numerical finite differences）：** 代价是 $O(n)$ 次前向求值（每步 $10^9$ 次），并且会因减法相消（subtraction cancellation）丢掉 `float32` 一半的精度。
- **反向模式自动微分：** 沿执行轨迹套用精确的局部向量–雅可比积法则，用**一次反向扫描**算出 $\nabla_{\mathbf{w}} L \in \mathbb{R}^n$。
:::

::: {.col .fig .big}
@fig:autograd-three-methods
:::
:::
:::

::: {.slide title="前向模式与反向模式自动微分：n ≫ m 的不对称"}
[雅可比矩阵与扫描]{.kicker}

::: {.cols .vc}
::: {.col}
对于 $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$，其 $m \times n$ 的雅可比矩阵为 $\mathbf{J}$（$J_{ji} = \partial f_j / \partial x_i$）：

- **前向模式（JVP，$\mathbf{d} \mapsto \mathbf{J}\mathbf{d}$）：** 以输入切向量 $\dot{\mathbf{x}} = \mathbf{e}_i$ 为种子并向前传播，每次扫描算出 **$\mathbf{J}$ 的一列**（共 $n$ 次扫描）。
- **反向模式（VJP，$\mathbf{v} \mapsto \mathbf{J}^\top \mathbf{v}$）：** 以输出伴随量（adjoint）$\bar{\mathbf{y}} = \mathbf{e}_j$ 为种子并向后传播，每次扫描算出 **$\mathbf{J}$ 的一行**（共 $m$ 次扫描）。
- **反向传播为何能够扩展：** 标量损失满足 $m = 1 \ll n$，因此反向模式用**一次反向传播**就算完全部 $n$ 个分量，即 $\nabla_{\mathbf{w}} L$。
:::

::: {.col .fig}
@fig:autograd-fwd-vs-rev
:::
:::
:::

::: {.slide title="定义前向传播：从数学上的损失到代码"}
[前向轨迹]{.kicker}

::: {.cols .vc}
::: {.col}
- 在深度学习框架中，我们**只写前向传播**；模型代码里从不出现手写的导数公式。
- **沿用的例子（§{sec_calculus}）：** 我们的线性模型（linear model）$L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$，设计矩阵（design matrix）为 $\mathbf{X} \in \mathbb{R}^{3 \times 2}$，目标为 $\mathbf{y} = [1, 1, 0]^\top$，在 $\mathbf{w} = [1, 0]^\top$ 处求值。
- `loss(w)` 中的每个基本算子（矩阵–向量积（matrix–vector product）、减法、逐元素平方与求和）都自带一条局部的反向向量–雅可比积法则。
:::

::: {.col}
@autograd-a-simple-function-1
:::
:::
:::

::: {.slide title="选择加入梯度追踪，并记录前向轨迹" except="jax"}
[图的构建]{.kicker}

::: {.cols .vc}
::: {.col}
- **显式选择加入（opt-in）以节省显存（VRAM）：** 框架只为那些被显式标记、要做梯度追踪的参数记录有向无环图（directed acyclic graph, DAG）的节点。

@autograd-a-simple-function-2

@autograd-a-simple-function-3
:::

::: {.col .fig}
@fig:autograd-imperative-vs-functional
:::
:::
:::

::: {.slide title="用 jax.grad 做函数式求导：纯函数，没有可变状态" only="jax"}
[图的构建]{.kicker}

::: {.cols .vc}
::: {.col}
- **纯函数式变换：** JAX 的数组不带 `.grad` 状态；`jax.grad(loss)` 把 `loss(w)` 变成一个纯函数，返回 $\nabla_{\mathbf{w}} L(\mathbf{w}) = [2, 4]^\top$。

@autograd-a-simple-function-3

@autograd-a-simple-function-4
:::

::: {.col .fig}
@fig:autograd-imperative-vs-functional@jax
:::
:::
:::

::: {.slide title="计算图内部：前向的值与反向的伴随量"}
[反向传播如何工作]{.kicker}

@fig:autograd-comp-graph

::: {.cols}
::: {.col}
- **前向传播（蓝色，从左 $\to$ 右）：** 在 $\mathbf{w} = (1, 0)$ 处求值并缓存中间激活值：
  - $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} = (1,1,1)$ $\to$ $\mathbf{r} = \hat{\mathbf{y}} - \mathbf{y} = (0,0,1)$
  - $\mathbf{s} = \mathbf{r}^{\odot 2} = (0,0,1)$ $\to$ $L = \sum_i s_i = 1$
:::

::: {.col}
- **反向传播（红色，从右 $\to$ 左）：** 以 $\bar{L} = 1$ 为种子，并套用每个节点的局部向量–雅可比积法则：
  - $\bar{L}=1$ $\to$ $\bar{\mathbf{s}}=(1,1,1)$ $\to$ $\bar{\mathbf{r}} = 2\mathbf{r} \odot \bar{\mathbf{s}} = (0,0,2)$
  - $\bar{\hat{\mathbf{y}}} = \bar{\mathbf{r}} = (0,0,2)$ $\to$ $\bar{\mathbf{w}} = \mathbf{X}^\top \bar{\hat{\mathbf{y}}} = (2,4)$
:::
:::
:::

::: {.slide title="执行反向传播，并核对解析梯度"}
[反向传播]{.kicker}

::: {.cols .vc}
::: {.col}
- 触发反向传播会按逆拓扑序（reverse topological order）遍历该图，并恢复精确的解析梯度（analytical gradient）$\nabla_{\mathbf{w}} L = \mathbf{X}^\top(2\mathbf{r}) = [2, 4]^\top$。
- **在 $\mathbf{w} = [1, 0]^\top$ 处的手算核对：**
  - **残差（residual）：** $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y} = [1, 1, 1]^\top - [1, 1, 0]^\top = [0, 0, 1]^\top$。
  - **反向向量–雅可比积：** $\mathbf{X}^\top(2\mathbf{r}) = \begin{bmatrix} 1 & 1 & 1 \\ 0 & 1 & 2 \end{bmatrix} \begin{bmatrix} 0 \\ 0 \\ 2 \end{bmatrix} = \begin{bmatrix} 2 \\ 4 \end{bmatrix}$。
:::

::: {.col}
@autograd-a-simple-function-4
:::
:::
:::

::: {.slide title="梯度累加：为什么 PyTorch 默认加进 .grad" only="pytorch"}
[有状态的缓冲区]{.kicker}

::: {.cols .vc}
::: {.col}
- **默认就累加（`w.grad += g`）：** 当一整批（batch）放不进 GPU 内存时，就可以把各个微批量的梯度加起来。
- **典型的错误：** 下一步之前忘了 `w.grad.zero_()`，就会加到过期梯度（stale gradient）上（`(2, 4) + (2, 4) = (4, 8)`）。

@autograd-a-simple-function-6
:::

::: {.col .fig}
@fig:autograd-grad-accumulation
:::
:::
:::

::: {.slide title="第二次反向传播返回一份新的梯度" only="tensorflow,mxnet"}
[无状态的梯度]{.kicker}

- **默认不累加：** 每次反向传播只给出当前这份损失自己的梯度，因此第二次得到的仍是 $(2, 4)$，而不是 $(4, 8)$。
- **跨微批量累加**，因此就要自己把返回的梯度相加。

@autograd-a-simple-function-6
:::

::: {.slide title="梯度累加与 JAX 中的纯函数式梯度" only="jax"}
[无状态的梯度]{.kicker}

::: {.cols .vc}
::: {.col}
- **不保存梯度状态：** `jax.grad(loss)(w)` 每次调用都返回一个新数组，因此没有缓冲区要清零，也没有过期梯度会污染下一步。

@autograd-a-simple-function-4
:::
:::
:::

::: {.slide title="非标量输出的反向传播：向量–雅可比积（VJP）"}
[向量输出]{.kicker}

::: {.cols .vc}
::: {.col}
- 对 $\mathbf{u}(\mathbf{w}) \in \mathbb{R}^m$ 求导时从不构造一个 $m \times n$ 的雅可比矩阵；以 $\mathbf{v} \in \mathbb{R}^m$ 为种子的反向传播计算 $\mathbf{J}^\top \mathbf{v} = \nabla_{\mathbf{w}}(\mathbf{v}^\top \mathbf{u})$（$\mathbf{v} = \mathbf{1}$ 就是把逐样本的梯度加起来）。

@autograd-backward-for-non-scalar-variables
:::

::: {.col .fig}
@fig:autograd-vjp-seed
:::
:::
:::

::: {.slide title="用 detach 与 stop_gradient 分离子图"}
[图的手术]{.kicker}

::: {.cols .vc}
::: {.col}
- 对于 $u = x^2$ 与 $z = u \cdot x = x^3$：
  - **附着（a）：** 梯度沿两条路径流动 $\implies \frac{\partial z}{\partial x} = 2x^2 + x^2 = 3x^2$。
  - **分离（b）：** `c = u.detach()`（`stop_gradient(u)`）把 $u$ 冻结为常数 $x^2 \implies \frac{\partial z}{\partial x}\big|_c = c = x^2$。
- **机器学习（machine learning, ML）中的用途：** 深度 Q 网络（deep Q-network, DQN）的目标网络（target network）、BYOL/SimSiam 的教师分支（teacher branch），以及生成对抗网络（generative adversarial network, GAN）判别器（discriminator）的更新。
:::

::: {.col .fig .big}
@fig:autograd-detach
:::
:::
:::

::: {.slide title="代码中的分离：比较附着（3x²）与分离（x²）时的梯度"}
[分离的实践]{.kicker}

::: {.cols}
::: {.col}
- **使用 `detach()` / `stop_gradient()` 时（`z = c * x`）：** 在 $\mathbf{x} = [0, 1, 2, 3]^\top$ 处，$c = \mathbf{x}^2 = [0, 1, 4, 9]^\top$ 充当常数，于是得到 $\nabla_{\mathbf{x}} \sum_i z_i = \mathbf{x}^2 = [0, 1, 4, 9]^\top$：

@autograd-detaching-computation-1
:::

::: {.col}
- **不用 `detach()` 时（`z = u * x`）：** 从 $\mathbf{x}$ 到 $\mathbf{z}$ 的两条路径都携带梯度，于是得到这个三次函数的完整导数 $\nabla_{\mathbf{x}} \sum_i z_i = 3\mathbf{x}^2 = [0, 3, 12, 27]^\top$：

@autograd-detaching-computation-2
:::
:::
:::

::: {.slide title="激活值的内存，以及关闭梯度追踪"}
[内存与推理]{.kicker}

::: {.cols .vc}
::: {.col}
- **训练会缓存 $O(L)$ 份激活值：** 反向的向量–雅可比积需要前向的中间结果（用 $\mathbf{r}$ 来算 $2\mathbf{r}$，用 $\mathbf{X}$ 来算 $\mathbf{X}^\top$），因此在反向传播结束之前，每一层的激活值都被钉在高带宽显存（high-bandwidth memory, HBM）里。
- **关闭追踪之后的推理：** 立刻释放每一层的缓冲区（沿深度的内存为 $O(1)$），并让随机梯度下降（stochastic gradient descent, SGD）的步骤留在梯度带之外。

@autograd-turning-off-gradient-tracking-1
:::

::: {.col .fig}
@fig:autograd-activation-memory
:::
:::
:::

::: {.slide title="动态控制流：穿过 Python 的循环与分支求导"}
[可微程序]{.kicker}

::: {.cols .vc}
::: {.col}
- **运行即定义（define-by-run）的追踪：** 每一次前向求值，都记录在那个具体输入上*实际运行了*的基本张量运算的精确序列。
- 考虑 `f(a)`：
  1. 在依赖于数据的 `while` 循环里把 `b` 反复加倍，直到 $\|\mathbf{b}\|_2 \ge 1000$（一共加倍 $k$ 次）。
  2. 按 `b.sum() > 0` 分支，返回 `b` 或 `100 * b`。
- 对任意标量输入 $a \neq 0$，已执行的轨迹是一串乘法 $f(a) = m \cdot 2^k \cdot a$，其中 $m \in \{1, 100\}$。
:::

::: {.col}
@autograd-gradients-and-python-control-flow-1
:::
:::
:::

::: {.slide title="每条执行轨迹都构建自己的图，并恢复精确的斜率"}
[轨迹与函数]{.kicker}

::: {.cols .vc}
::: {.col}
- 由于沿每条执行路径 $f(a) = k \cdot a$ 都是分段线性的，它的导数等于精确斜率 $k = f(a) / a$：
  - $a = 0.3 > 0$：加倍 $12$ 次（`if` 分支）$\implies k = 2^{12} = 4096$。
  - $a = -0.75 < 0$：加倍 $11$ 次（`else` 分支）$\implies k = 100 \cdot 2^{11} = 204{,}800$。
- **要注意：** 自动微分求导的是*已执行的轨迹*——在循环次数发生跳跃的阈值处，它返回的是实际所走分支的斜率。
:::

::: {.col .fig .big}
@fig:autograd-dynamic

@autograd-gradients-and-python-control-flow-2
:::
:::
:::

::: {.slide title="概念检查：激活值内存、分离与累加中的错误" only="pytorch"}
[检查你的理解]{.kicker}

预测每种情形下的行为与梯度结果：

1. **忘记清零：** 你对 3 个微批量分别求值，并对每一个调用 `L.backward()`，却不调用 `w.grad.zero_()`。`w.grad` 里放着什么？
2. **被分离的分支：** 设 `u = x * x`，`c = u.detach()`（或 `stop_gradient(u)`）。对（a）`z = u * u`、（b）`z = u * c` 与（c）`z = c * c`，$\nabla_{\mathbf{x}} \sum_i z_i$ 各是什么？
3. **前向扫描与反向扫描：** 一个物理仿真器（physics simulator）把 $n = 3$ 个翼型（wing shape）参数映射成 $m = 10^6$ 个网格压力（mesh pressure）。哪一种自动微分模式能更快算出完整的 $10^6 \times 3$ 雅可比矩阵，需要多少次扫描？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **全部 3 个微批量的梯度之和**（$\sum_{b=1}^3 \nabla_{\mathbf{w}} L_b$）。若是为了做微批量梯度累加，这是有意的；如果你在第 1 个和第 2 个微批量之后已经让优化器（optimizer）更新过，那就是错误。
2. （a）`z = u * u = x^4` $\implies$ **$4\mathbf{x}^3$**；（b）`z = u * c = c * x^2` $\implies$ **$2c\mathbf{x} = 2\mathbf{x}^3$**（这是 $4\mathbf{x}^3$ 的一半，因为有一个因子被冻结了）；（c）`z = c * c` 没有通向 `x` 的活动路径 $\implies$ **$0$**（或者没有 `grad_fn`）。
3. **前向模式（JVP）**只需要 **$n = 3$ 次扫描**（每列一次），而反向模式需要 $m = 10^6$ 次扫描（每行一次）。
:::
:::

::: {.slide title="概念检查：激活值内存、分离与累加中的错误" except="pytorch"}
[检查你的理解]{.kicker}

预测每种情形下的行为与梯度结果：

1. **微批量：** 你接连对 3 个微批量做反向传播。最后一次的梯度里是什么，又该如何把三个都累加起来？
2. **被分离的分支：** 设 `u = x * x`，`c = u.detach()`（或 `stop_gradient(u)`）。对（a）`z = u * u`、（b）`z = u * c` 与（c）`z = c * c`，$\nabla_{\mathbf{x}} \sum_i z_i$ 各是什么？
3. **前向扫描与反向扫描：** 一个物理仿真器把 $n = 3$ 个翼型参数映射成 $m = 10^6$ 个网格压力。哪一种自动微分模式能更快算出完整的 $10^6 \times 3$ 雅可比矩阵，需要多少次扫描？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **只有第三个微批量的梯度** $\nabla_{\mathbf{w}} L_3$：它不会加到更早的结果上，所以你要自己把返回的三个梯度相加。
2. （a）`z = u * u = x^4` $\implies$ **$4\mathbf{x}^3$**；（b）`z = u * c = c * x^2` $\implies$ **$2c\mathbf{x} = 2\mathbf{x}^3$**（这是 $4\mathbf{x}^3$ 的一半，因为有一个因子被冻结了）；（c）`z = c * c` 没有通向 `x` 的活动路径 $\implies$ **$0$**（或者没有 `grad_fn`）。
3. **前向模式（JVP）**只需要 **$n = 3$ 次扫描**（每列一次），而反向模式需要 $m = 10^6$ 次扫描（每行一次）。
:::
:::

::: {.slide title="小结：自动微分的基本操作、内存效应与机器学习中的用途" only="pytorch"}
[要点]{.kicker}

| 操作 / 概念 | API | 图与内存上的行为 | 在深度学习中的主要作用 |
| :--- | :--- | :--- | :--- |
| **选择加入 / 追踪** | `w.requires_grad_(True)` | 为反向的向量–雅可比积把前向激活值缓存在显存中 | 标准的神经网络（neural network）训练（$O(1)$ 次反向扫描） |
| **反向扫描（VJP）** | `L.backward()` 或 `u.backward(v)` | 算出 $\mathbf{J}^\top \mathbf{v}$ 之后释放激活值缓冲区 | 对标量损失（$m = 1$）或上游向量 $\mathbf{v}$ 做反向传播 |
| **清零 / 累加** | `w.grad.zero_()`（默认以 `+=` 累加） | 决定新梯度是加到上一次之上，还是替换上一次 | 微批量梯度累加，与一次全新的优化器步骤相对 |
| **分离子图（subgraph）** | `u.detach()` | 零拷贝（zero-copy）的常数视图；切断反向边 | 强化学习（reinforcement learning, RL）的目标网络、BYOL/SimSiam 的教师分支、GAN 的更新步骤 |
| **推理 / 无梯度** | `with torch.no_grad():` | 跳过建图与激活值缓存（显存少用 $3\text{--}10\times$） | 验证循环、生产环境中的推理、参数更新 |
:::

::: {.slide title="小结：自动微分的基本操作、内存效应与机器学习中的用途" only="tensorflow"}
[要点]{.kicker}

| 操作 / 概念 | API | 图与内存上的行为 | 在深度学习中的主要作用 |
| :--- | :--- | :--- | :--- |
| **选择加入 / 追踪** | `tf.Variable` + `tf.GradientTape()` | 为反向的向量–雅可比积把前向激活值缓存在显存中 | 标准的神经网络训练（$O(1)$ 次反向扫描） |
| **反向扫描（VJP）** | `t.gradient(L, w)` 或 `t.gradient(u, w, output_gradients=v)` | 算出 $\mathbf{J}^\top \mathbf{v}$ 之后释放激活值缓冲区 | 对标量损失（$m = 1$）或上游向量 $\mathbf{v}$ 做反向传播 |
| **清零 / 累加** | 无：每次调用返回一个新张量 | 决定新梯度是加到上一次之上，还是替换上一次 | 微批量梯度累加，与一次全新的优化器步骤相对 |
| **分离子图** | `tf.stop_gradient(u)` | 零拷贝的常数视图；切断反向边 | 强化学习的目标网络、BYOL/SimSiam 的教师分支、GAN 的更新步骤 |
| **推理 / 无梯度** | 在 `GradientTape` 之外 | 跳过建图与激活值缓存（显存少用 $3\text{--}10\times$） | 验证循环、生产环境中的推理、参数更新 |
:::

::: {.slide title="小结：自动微分的基本操作、内存效应与机器学习中的用途" only="jax"}
[要点]{.kicker}

| 操作 / 概念 | API | 图与内存上的行为 | 在深度学习中的主要作用 |
| :--- | :--- | :--- | :--- |
| **选择加入 / 追踪** | `jax.grad(f)` | 为反向的向量–雅可比积把前向激活值缓存在显存中 | 标准的神经网络训练（$O(1)$ 次反向扫描） |
| **反向扫描（VJP）** | `jax.grad(loss)(w)` 或 `jax.vjp(f, w)` | 算出 $\mathbf{J}^\top \mathbf{v}$ 之后释放激活值缓冲区 | 对标量损失（$m = 1$）或上游向量 $\mathbf{v}$ 做反向传播 |
| **清零 / 累加** | 无：每次调用返回一个新数组 | 决定新梯度是加到上一次之上，还是替换上一次 | 微批量梯度累加，与一次全新的优化器步骤相对 |
| **分离子图** | `jax.lax.stop_gradient(u)` | 零拷贝的常数视图；切断反向边 | 强化学习的目标网络、BYOL/SimSiam 的教师分支、GAN 的更新步骤 |
| **推理 / 无梯度** | 在 `jax.grad` 之外 | 跳过建图与激活值缓存（显存少用 $3\text{--}10\times$） | 验证循环、生产环境中的推理、参数更新 |
:::

::: {.slide title="小结：自动微分的基本操作、内存效应与机器学习中的用途" only="mxnet"}
[要点]{.kicker}

| 操作 / 概念 | API | 图与内存上的行为 | 在深度学习中的主要作用 |
| :--- | :--- | :--- | :--- |
| **选择加入 / 追踪** | `w.attach_grad()` + `autograd.record()` | 为反向的向量–雅可比积把前向激活值缓存在显存中 | 标准的神经网络训练（$O(1)$ 次反向扫描） |
| **反向扫描（VJP）** | `L.backward()` 或 `u.backward(v)` | 算出 $\mathbf{J}^\top \mathbf{v}$ 之后释放激活值缓冲区 | 对标量损失（$m = 1$）或上游向量 $\mathbf{v}$ 做反向传播 |
| **清零 / 累加** | 无：默认覆盖 `w.grad` | 决定新梯度是加到上一次之上，还是替换上一次 | 微批量梯度累加，与一次全新的优化器步骤相对 |
| **分离子图** | `u.detach()` | 零拷贝的常数视图；切断反向边 | 强化学习的目标网络、BYOL/SimSiam 的教师分支、GAN 的更新步骤 |
| **推理 / 无梯度** | 在 `autograd.record()` 之外 | 跳过建图与激活值缓存（显存少用 $3\text{--}10\times$） | 验证循环、生产环境中的推理、参数更新 |
:::
