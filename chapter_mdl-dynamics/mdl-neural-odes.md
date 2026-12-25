# 神经常微分方程、伴随与连续流（Neural ODEs, Adjoints, and Continuous Flows）
:label:`sec_mdl-neural-odes-cnf`

残差块（residual block）给输入加上一项校正，Euler 法的一步也是如此（:numref:`sec_mdl-euler-runge-kutta`）。若残差网络（residual network）（:numref:`sec_resnet`）是常微分方程（ordinary differential equation, ODE）的数值解，把方程本身当作模型能得到什么，又要付出什么？

生成建模给出一个答案。最大似然（maximum likelihood）需要模型所产生之物的密度（density）。归一化流（normalizing flow）是可以反演的网络，因此这一密度由换元公式（change-of-variables formula）得出。该公式要求网络在每一个样本处的雅可比矩阵（Jacobian）的行列式（determinant），对 $32\times32$ 像素的彩色图像，这是一个有 $3072$ 行的矩阵。在连续时间里，行列式变成迹（trace），而迹可以用一次反向传播（backward pass）估计。

*神经常微分方程*（Neural ODE）:cite:`Chen.Rubanova.Bettencourt.ea.2018` 把方程本身当作模型：常微分方程 $\dot{\mathbf{x}}=\mathbf{f}_{\boldsymbol\theta}(\mathbf{x},t)$，其向量场（vector field）是网络，其在终点时刻的解是输出。训练它以及计算它的密度，各自归结为在状态旁边再积分一个方程。对训练，那是*伴随*（adjoint）方程，最优控制在 20 世纪 50 年代发展它，用来询问轨迹的代价如何随其控制而变 :cite:`Pontryagin.Boltyanskii.Gamkrelidze.ea.1962`。对密度，那是雅可比矩阵之迹的积分。

与残差堆叠相比，模型获得一个可逆映射、一个不再属于模型的步数、一个无需存储激活的梯度，以及一个可计算的密度。每一项收获都有代价，本节测量全部四项：直线上的流不能交换两点，训练出的场绑在它的求解器上，不存储状态算出的梯度会漂移，便宜的迹是有噪声的。

我们通过求解器训练这样一个模型，导出伴随，并沿流跟随密度。应当带走的结果是伴随方程与迹法则 :eqref:`eq_mdl-ode-instant-cov`，扩散模型的似然建立在它们之上；只想要第二项的读者可以从 :numref:`sec_mdl-continuous-normalizing-flows` 开始。后面没有任何内容建立在关于内存与漂移的小节上。

```{.python .input #mdl-neural-odes-neural-odes-adjoints-and-continuous-flows-2}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-neural-odes-neural-odes-adjoints-and-continuous-flows-2}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-neural-odes-neural-odes-adjoints-and-continuous-flows-2}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-neural-odes-neural-odes-adjoints-and-continuous-flows-2}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

下面的单元格通过 :numref:`sec_mdl-euler-runge-kutta` 的 Euler 步与 Runge–Kutta（Runge–Kutta）四阶步（RK4）训练：循环 `solve` 走 $N$ 步，大小为 $T/N$，负的 $T$ 把场倒着跑。后面的伴随核对使用螺旋 $\mathbf A$、它的起点 $\mathbf{x}_0$，以及 :numref:`sec_mdl-odes-solvers` 的矩阵指数 $e^{\mathbf Cs}=\mathbf Ve^{\boldsymbol\Lambda s}\mathbf V^{-1}$。

```{.python .input #mdl-neural-odes-neural-odes-adjoints-and-continuous-flows-1}
rng = np.random.default_rng()
A = np.array([[-0.5, -1.0], [1.0, -0.5]])      # spiral sink: eigenvalues -0.5 +- i
x0 = np.array([2.0, 0.0])

def expm_eig(C, s):
    """e^{Cs} via the eigendecomposition C = V diag(mu) V^{-1}."""
    mu, V = np.linalg.eig(C)
    return (V @ np.diag(np.exp(mu * s)) @ np.linalg.inv(V)).real

def euler_step(f, x, h):
    """One forward-Euler step of size h for dx/dt = f(x)."""
    return x + h * f(x)

def rk4_step(f, x, h):
    """One classical Runge-Kutta step of size h for dx/dt = f(x)."""
    k1 = f(x)
    k2 = f(x + h / 2 * k1)
    k3 = f(x + h / 2 * k2)
    k4 = f(x + h * k3)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

def solve(step, f, x, T, N):
    """N steps of size T/N from time 0 to time T; T < 0 runs the field backward."""
    for _ in range(N):
        x = step(f, x, T / N)
    return x
```

## 神经常微分方程（Neural ODEs）
:label:`sec_mdl-neural-odes`

神经常微分方程是残差网络在深度变成时间时变成的东西。

### 从残差块到连续模型（From Residual Blocks to a Continuous Model）

把残差块 :cite:`He.Zhang.Ren.ea.2016` 放在常微分方程 $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},t)$ 的一步前向 Euler 旁边：

$$
\mathbf{x}_{l+1}=\mathbf{x}_l+\mathbf{f}_{\boldsymbol\theta_l}(\mathbf{x}_l)
\qquad\textrm{and}\qquad
\mathbf{x}_{n+1}=\mathbf{x}_n+h\,\mathbf{f}(\mathbf{x}_n,t_n).
$$
:eqlabel:`eq_mdl-ode-resnet-euler`

取 $h=1$ 与 $\mathbf{f}(\cdot,t_l)=\mathbf{f}_{\boldsymbol\theta_l}$，两个更新是同一个公式。因此，各块权重不同的 ResNet，是在层时刻采样、并用单位步的 Euler 法积分的时变场（:numref:`fig_mdl-dyn-resnet-as-euler` 画出所有块共享一个场的情形）。它的时域就是它的深度：十个块把场积分到时刻 $10$。

![左：共享一个场的残差块堆叠，每一块把学到的分支加到恒等捷径上。右：同样的更新读作大小为 $h=1$ 的前向 Euler 步，旁边是同一场的精确流，它们从精确流漂移开去。](../img/mdl-dyn-resnet-as-euler.svg)
:label:`fig_mdl-dyn-resnet-as-euler`

要取极限，固定时域 $T$，对所有时刻保留一个参数向量 $\boldsymbol\theta$，并让步长收缩。用层的语言说，网络变得更深，而每一层校正得更少。（场仍可以依赖于 $t$：网络把 $t$ 当作输入，这就是一个参数向量如何服务于彼此不同的块。）取 $N$ 个大小为 $h=T/N$ 的步，在时刻 $t_n=nh$，

$$
\mathbf{x}_{n+1}=\mathbf{x}_n+h\,\mathbf{f}_{\boldsymbol\theta}(\mathbf{x}_n,t_n),
\qquad
\mathbf{x}_N\;\xrightarrow{\;N\to\infty\;}\;
\mathbf{x}(T)=\mathbf{x}_0+\int_0^T\mathbf{f}_{\boldsymbol\theta}(\mathbf{x}(t),t)\,dt .
$$
:eqlabel:`eq_mdl-ode-neural-ode`

收敛来自 :numref:`sec_mdl-euler-runge-kutta` 的 Euler 误差界：对关于 $\mathbf{x}$ 为 Lipschitz 的光滑场（Lipschitz 常数（Lipschitz constant）为 $L$），$N$ 步之后的 Euler 迭代点与精确解相差 $O(h)$。**神经常微分方程**是极限对象：输出为 $\dot{\mathbf{x}}=\mathbf{f}_{\boldsymbol\theta}(\mathbf{x},t)$、$\mathbf{x}(0)=\mathbf{x}_0$ 的解 $\mathbf{x}(T)$ 的模型。参数定义场。求解器（Euler、RK4、自适应方法）是事后的选择，它改变计算出的映射、代价与误差，但不改变模型。

精确映射与计算出的映射可以在种类上不同，而不只是精度。场 $\dot{x}=-x$ 有精确流映射（flow map）$\Phi_t(x)=e^{-t}x$，对每一个 $t$ 都是 $\mathbb{R}$ 的双射。取 $h=1$ 的一步 Euler 算出 $x+1\cdot(-x)=0$，并把每一个输入映到零。相比之下，只要场关于 $t$ 连续、关于 $\mathbf{x}$ 全局 Lipschitz，精确映射就是双射：从 $\mathbf{x}(T)$ 把场倒着跑，再次是恰好有一个解的问题，而那个解带回起点（:numref:`sec_mdl-ode-existence-uniqueness`）。

### 直线上的次序保持（Order Preservation on the Line）
:label:`subsec_mdl-flow-order`

可逆性是收获，但它也是约束。神经常微分方程至少和它所来自的残差堆叠一样有表达力吗？在实直线上不是，一幅图说明原因。在 $(t,x)$ 平面里，Lipschitz 场的轨迹从不相交。交换 $-1$ 与 $1$ 的两条轨迹必须在途中相遇（:numref:`fig_mdl-dyn-flow-order` 的面板 (a)）。

![(a) 在直线上，Lipschitz 场的轨迹从不相交（这里是 $\dot x=-x$），因此时间 $T$ 的映射保持次序；交换 $-1$ 与 $1$ 的虚线对需要过一点的两个解。(b) 取 $f(x)=-2x$ 的残差步 $x+f(x)$ 一步交换两点：它是 $hL=2$ 的 Euler 步，不是流。(c) 多一个维度去掉障碍：转过 $\pi$ 的旋转沿互不相遇的半圆把 $(x,0)$ 带到 $(-x,0)$（颜色与 (b) 相同）。](../img/mdl-dyn-flow-order.svg)
:label:`fig_mdl-dyn-flow-order`

**命题（$\mathbb{R}$ 上的流保持次序）。** *设 $f(x,t)$ 关于 $t$ 连续、关于 $x$ 全局 Lipschitz，并记 $\Phi_t(x)$ 为时刻 $0$ 从 $x$ 出发、在时刻 $t$ 的解。则对每一个 $T>0$，映射 $\Phi_T$ 严格递增。*

**证明。** 设 $x<y$，并假定 $\Phi_T(x)\ge\Phi_T(y)$。函数 $g(t)=\Phi_t(y)-\Phi_t(x)$ 连续，且 $g(0)>0$、$g(T)\le0$，因此由介值定理，对某个 $s\in(0,T]$ 有 $g(s)=0$：两条轨迹在时刻 $s$ 于点 $z$ 相遇。现在从 $s$ 把时间倒着跑。两条反转轨迹 $\tau\mapsto\Phi_{s-\tau}(x)$ 与 $\tau\mapsto\Phi_{s-\tau}(y)$ 求解同一个初值问题 $\dot{w}=-f(w,s-\tau)$，$w(0)=z$，其场再次是 Lipschitz 的。由 Picard–Lindelöf，该问题只有一个解，因此两条反转轨迹重合，而在 $\tau=s$ 这说 $x=y$，矛盾。$\blacksquare$

证明只有一个想法：从相遇时刻向后应用唯一性。作为推论，$\mathbb{R}$ 上没有任何神经常微分方程实现 $x\mapsto-x$：该映射把 $-1$ 送到 $1$、把 $1$ 送到 $-1$，颠倒了它们的次序。

取 $f(x)=-2x$ 的残差块 $x+f(x)$ 确实一步实现它（:numref:`fig_mdl-dyn-flow-order` 的面板 (b)）。那个块是 $\dot{x}=-2x$ 取 $h=1$ 的 Euler 步，其精确流 $e^{-2t}x$ 从不颠倒次序。两句话一致，因为 Lipschitz 常数为 $L$ 的场的一步 Euler $x+hf(x)$，当 $hL<1$ 时保证递增：对 $x>y$，

$$
\big(x+hf(x)\big)-\big(y+hf(y)\big)\;\ge\;(x-y)-hL\,(x-y)\;=\;(1-hL)(x-y),
$$

当 $hL<1$ 时为正。这里 $hL=2$，因此这一步可以颠倒次序。有限步不是流，命题并不约束它。

再多一个维度去掉障碍。:numref:`sec_mdl-odes-solvers` 的旋转场 $\dot{\mathbf{x}}=\mathbf K\mathbf{x}$，其中 $\mathbf K=\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$，有流 $e^{s\mathbf K}=\cos s\,\mathbf{I}+\sin s\,\mathbf K$，它把平面转过角度 $s$。以 $\pi$ 倍速度跑，即 $\dot{\mathbf{x}}=\pi \mathbf K\mathbf{x}$，它的时间一映射是

$$
\Phi_1=e^{\pi \mathbf K}=\cos\pi\,\mathbf{I}+\sin\pi\,\mathbf K=-\mathbf{I}.
$$

它沿半圆把 $(x,0)$ 带到 $(-x,0)$，轨迹在平面里彼此经过而不相遇（:numref:`fig_mdl-dyn-flow-order` 的面板 (c)）。这样增加维度叫做*增广*（augmentation）:cite:`Dupont.Doucet.Teh.2019`：输入 $x$ 嵌入为 $(x,0)$，流在平面里跑，再读出第一个坐标。流是空间的连续重排，而在直线上没有余地让两点彼此经过。

### 通过求解器训练（Training Through the Solver）

神经常微分方程的前向传播是 $N$ 步求解器的循环。训练它的直接办法是*先离散，再求导*：把求解器写进计算图（computation graph），在 $\mathbf{x}_N$ 上计算损失，并穿过展开的步反向传播。以 Euler 为求解器时，程序是共享一组权重的 $N$ 块 ResNet，因此普通的自动微分（automatic differentiation）就能训练它。

让我们在一个故意容易的任务上试一试：把单位圆上的 $64$ 个点带到中心在 $(1.5,0)$、半轴为 $1.2$ 与 $0.4$ 的椭圆的对应点，即一次拉伸与一次平移。仿射场 $\dot{\mathbf{x}}=\mathrm{diag}(\ln1.2,\ln0.4)\,\mathbf{x}+\mathbf{c}$ 的精确流，对合适的 $\mathbf{c}$ 无误差地做到这一点，因此我们发现的任何误差都不会是因为没有解。训练出的场在被精确积分时仍能到达目标，还是只在它训练所用的十步下到达？第一种情形下，训练找到了一条流；第二种情形下，只找到一个十步程序。

场有一层 $32$ 个 tanh 单元的隐藏层，损失是终点的均方误差（mean squared error），Adam（:numref:`sec_mdl-adaptive-stochastic-methods`）以学习率 $0.05$ 跑全批量迭代 $0$ 到 $400$，最后一百次降到 $0.005$。我们从同一组初始权重训练两次：一次通过 $N=10$ 个大小为 $h=0.1$ 的 Euler 步，一次通过十步 RK4，后者每一步评估场四次。

```{.python .input #mdl-neural-odes-training-through-the-solver-2}
angle = np.linspace(0, 2 * np.pi, 64, endpoint=False)
X0_ring = np.stack([np.cos(angle), np.sin(angle)], axis=1)            # circle
X1_ring = np.stack([1.5 + 1.2 * np.cos(angle), 0.4 * np.sin(angle)], axis=1)
solvers = {'Euler': euler_step, 'RK4': rk4_step}
seed = int(rng.integers(2**31))                # one initialization for both solvers
```

源圆 `X0_ring`、目标椭圆 `X1_ring` 与共享初始化 `seed` 固定之后，`train` 通过对 `solvers` 中每一个求解器的 10 步 `solve(step, net, X, 1.0, 10)` 反向传播，拟合两层 `tanh` 向量场 `net`：

```{.python .input #odes-solvers-neural-ode-train}
#@tab pytorch
X, Y = torch.tensor(X0_ring).float(), torch.tensor(X1_ring).float()

def train(name, step, seed):
    """Fit the field through 10 steps of one solver, from the given seed."""
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 2))
    for layer in net[::2]:                     # Glorot-uniform weights, zero biases
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
    opt = torch.optim.Adam(net.parameters(), lr=0.05)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [300], 0.1)  # 0.005 from 300
    losses = []
    for it in range(401):
        loss = ((solve(step, net, X, 1.0, 10) - Y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it % 200 == 0:
            losses.append(loss.item())
    print(f'{name}-trained: loss', ', '.join(f'{l:.1e}' for l in losses),
          'at iterations 0, 200, 400')
    return net

trained = {name: train(name, step, seed) for name, step in solvers.items()}
```

```{.python .input #odes-solvers-neural-ode-train}
#@tab mxnet
X, Y = mnp.array(X0_ring, dtype='float32'), mnp.array(X1_ring, dtype='float32')

def train(name, step, seed):
    """Fit the field through 10 steps of one solver, from the given seed."""
    npx.random.seed(seed)
    net = nn.HybridSequential()
    net.add(nn.Dense(32, activation='tanh'), nn.Dense(2))
    net.initialize(init.Xavier())              # Glorot-uniform weights, zero biases
    net.hybridize()
    trainer = gluon.Trainer(net.collect_params(), 'adam', {'learning_rate': 0.05})
    losses = []
    for it in range(401):
        if it == 300:
            trainer.set_learning_rate(0.005)   # tenfold smaller for the last 100
        with autograd.record():
            loss = ((solve(step, net, X, 1.0, 10) - Y) ** 2).mean()
        loss.backward()
        trainer.step(1)
        if it % 200 == 0:
            losses.append(float(loss))
    print(f'{name}-trained: loss', ', '.join(f'{l:.1e}' for l in losses),
          'at iterations 0, 200, 400')
    return net

trained = {name: train(name, step, seed) for name, step in solvers.items()}
```

```{.python .input #odes-solvers-neural-ode-train}
#@tab tensorflow
X, Y = tf.constant(X0_ring, tf.float32), tf.constant(X1_ring, tf.float32)

def train(name, step, seed):
    """Fit the field through 10 steps of one solver, from the given seed."""
    tf.keras.utils.set_random_seed(seed)
    net = tf.keras.Sequential([tf.keras.layers.Dense(32, activation='tanh'),
                               tf.keras.layers.Dense(2)])  # Glorot-uniform, zero biases
    lr = tf.keras.optimizers.schedules.PiecewiseConstantDecay([299], [0.05, 0.005])
    opt = tf.keras.optimizers.Adam(learning_rate=lr)  # 0.005 from iteration 300

    @tf.function
    def train_step():
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean((solve(step, net, X, 1.0, 10) - Y) ** 2)
        opt.apply_gradients(zip(tape.gradient(loss, net.trainable_variables),
                                net.trainable_variables))
        return loss

    losses = []
    for it in range(401):
        loss = train_step()
        if it % 200 == 0:
            losses.append(float(loss))
    print(f'{name}-trained: loss', ', '.join(f'{l:.1e}' for l in losses),
          'at iterations 0, 200, 400')
    return tf.function(net)                    # a compiled field evaluates faster

trained = {name: train(name, step, seed) for name, step in solvers.items()}
```

```{.python .input #odes-solvers-neural-ode-train}
#@tab jax
X, Y = jnp.array(X0_ring), jnp.array(X1_ring)
k1, k2 = jax.random.split(jax.random.key(seed))
glorot = jax.nn.initializers.glorot_uniform()  # Glorot-uniform weights, zero biases
params0 = {'W1': glorot(k1, (2, 32)), 'b1': jnp.zeros(32),
           'W2': glorot(k2, (32, 2)), 'b2': jnp.zeros(2)}
opt = optax.adam(optax.piecewise_constant_schedule(0.05, {300: 0.1}))

def net(params, X):
    return jnp.tanh(X @ params['W1'] + params['b1']) @ params['W2'] + params['b2']

def flow(params, step, X, T, N):
    """solve() as a fori_loop: N steps of size T/N along the field net(params)."""
    f = lambda x: net(params, x)
    return jax.lax.fori_loop(0, N, lambda n, X: step(f, X, T / N), X)

@jax.jit(static_argnames='step')
def train_step(params, opt_state, step):
    loss, grads = jax.value_and_grad(
        lambda p: ((flow(p, step, X, 1.0, 10) - Y) ** 2).mean())(params)
    updates, opt_state = opt.update(grads, opt_state)
    return optax.apply_updates(params, updates), opt_state, loss

def train(name, step):
    """Fit the field through 10 steps of one solver, from the shared params0."""
    params, opt_state, losses = params0, opt.init(params0), []
    for it in range(401):
        params, opt_state, loss = train_step(params, opt_state, step)
        if it % 200 == 0:
            losses.append(float(loss))
    print(f'{name}-trained: loss', ', '.join(f'{l:.1e}' for l in losses),
          'at iterations 0, 200, 400')
    return params

trained = {name: train(name, step) for name, step in solvers.items()}
```

两个损失都从一的量级降到 $10^{-5}$ 以下。按它们训练所用的损失评判，两个场一样好。

随后有两项检验。第一项直接提出我们的问题：用各自的求解器，以 $N=100$ 与 $N=1000$ 步（全程 $Nh=1$）积分每一个训练出的场。$N$ 越大，计算出的映射越接近场的精确时间一流动。在跑单元格之前，先猜这对两个终点误差做什么。第二项检验关于可逆性，即我们清单上的第一项收获。把 Euler 训练的场向前走 $N$ 步，再向后走 $N$ 步，测量往返落点离起点有多远。精确流会把每一点送回起点。

```{.python .input #mdl-neural-odes-training-through-the-solver-1}
#@tab pytorch
dist = lambda P, Q: torch.linalg.vector_norm(P - Q, dim=1).mean().item()
print('   N   Euler-trained   RK4-trained   Euler round trip')
with torch.inference_mode():
    for N in (10, 100, 1000):
        err = [dist(solve(solvers[k], trained[k], X, 1.0, N), Y) for k in solvers]
        fwd = solve(euler_step, trained['Euler'], X, 1.0, N)
        back = solve(euler_step, trained['Euler'], fwd, -1.0, N)
        print(f'{N:4d}   {err[0]:13.1e}   {err[1]:11.1e}   {dist(back, X):16.1e}')
```

```{.python .input #mdl-neural-odes-training-through-the-solver-1}
#@tab mxnet
dist = lambda P, Q: float(mnp.sqrt(((P - Q) ** 2).sum(axis=1)).mean())
print('   N   Euler-trained   RK4-trained   Euler round trip')
for N in (10, 100, 1000):
    err = [dist(solve(solvers[k], trained[k], X, 1.0, N), Y) for k in solvers]
    fwd = solve(euler_step, trained['Euler'], X, 1.0, N)
    back = solve(euler_step, trained['Euler'], fwd, -1.0, N)
    print(f'{N:4d}   {err[0]:13.1e}   {err[1]:11.1e}   {dist(back, X):16.1e}')
```

```{.python .input #mdl-neural-odes-training-through-the-solver-1}
#@tab tensorflow
dist = lambda P, Q: float(tf.reduce_mean(tf.norm(P - Q, axis=1)))
print('   N   Euler-trained   RK4-trained   Euler round trip')
for N in (10, 100, 1000):
    err = [dist(solve(solvers[k], trained[k], X, 1.0, N), Y) for k in solvers]
    fwd = solve(euler_step, trained['Euler'], X, 1.0, N)
    back = solve(euler_step, trained['Euler'], fwd, -1.0, N)
    print(f'{N:4d}   {err[0]:13.1e}   {err[1]:11.1e}   {dist(back, X):16.1e}')
```

```{.python .input #mdl-neural-odes-training-through-the-solver-1}
#@tab jax
dist = lambda P, Q: float(jnp.linalg.norm(P - Q, axis=1).mean())
print('   N   Euler-trained   RK4-trained   Euler round trip')
for N in (10, 100, 1000):
    err = [dist(flow(trained[k], solvers[k], X, 1.0, N), Y) for k in solvers]
    fwd = flow(trained['Euler'], euler_step, X, 1.0, N)
    back = flow(trained['Euler'], euler_step, fwd, -1.0, N)
    print(f'{N:4d}   {err[0]:13.1e}   {err[1]:11.1e}   {dist(back, X):16.1e}')
```

先看往返，即最后一列。它在 $N=10$ 时错过起点约 $0.055$，在 $N=100$ 时 $0.0055$，在 $N=1000$ 时 $0.00055$，步数每增加十倍，误差缩小十倍。每一对前向与后向 Euler 步留下 $h^2$ 阶的残差，$N$ 个加起来是 $O(h)$，即 Euler 的阶。把场倒着跑撤销精确流。它只在极限 $h\to0$ 时撤销 Euler 程序。满足 $hL<1$ 的 Euler 程序确实有逆，因为那时它的每一步都是双射（练习 :exref:`ex_mdl-odes-solvers-residual-logdet`）。但那个逆由隐式步构成，而不是由取 $-h$ 的 Euler 步构成。

现在看终点误差。在训练步数下，两个场都落在目标的千分之几以内。令人惊讶的是，更细的步使 Euler 训练的场变差：它的误差*上升*到约 $0.02$，然后不再变化。训练拟合的是十步程序。那个场的精确时间一流动——$N=1000$ 所逼近的——落在离目标 $0.02$ 处，不到椭圆长半轴的 $2\%$：场定义了一条接近其十步程序、却不等于它的流。

RK4 训练的场在十步、一百步与一千步打印相同的误差。十步 RK4 已经把如此光滑的场的流算到所示位数，因此拟合程序就是拟合流，训练之后步数是自由的。通过粗糙求解器训练的场是程序；通过精确求解器训练的场是流。

不过精度必须在每一次迭代中提供。通过 RK4 训练，每次迭代评估场四十次，并穿过全部四十次评估反向传播；通过 Euler 训练，十次。一百步 Euler 或二阶求解器只会改变计数，别无其他。另一种办法是把求解器完全拿出训练：通过对闭式已知的目标做回归来拟合场，每个例子一次场评估，从而使被拟合的从一开始就是流。:numref:`sec_mdl-score-matching-diffusion-flow` 与 :numref:`sec_mdl-flow-matching-transport` 就是这样学习它们的场的。

## 伴随方法（The Adjoint Method）
:label:`sec_mdl-adjoint-method`

训练给了我们十步程序的梯度，而程序与流原来是不同的映射。它们的梯度也不同吗？当没有任何有限程序计算流时，流的梯度究竟能不能算？

可以，靠反向模式微分已经包含的一个想法。反向模式把损失关于一层激活的导数从一层带到上一层；:numref:`subsec_mdl-backpropagation` 把它叫做节点的伴随。伴随方法把同一个量沿时间向后携带，每一时刻一个节点 $\mathbf{x}(t)$。它的中心对象是*伴随状态*（adjoint state）$\mathbf{a}(t)=\partial\mathcal{L}/\partial\mathbf{x}(t)$，即损失关于时刻 $t$ 状态的梯度，而它原来服从自己的线性微分方程。

### 标量情形（The Scalar Case）

在一般陈述之前，我们把一个例子做到底，一个每一个量都有闭式的例子。取 $\dot{x}=\theta x$，其中 $x(0)=x_0$，以及终点上的损失 $\mathcal{L}=\tfrac12x(T)^2$。直接地，$x(T)=e^{\theta T}x_0$，因此 $\partial x(T)/\partial\theta=T\,x(T)$，并且

$$
\frac{\partial\mathcal{L}}{\partial\theta}=x(T)\,\frac{\partial x(T)}{\partial\theta}=T\,x(T)^2 .
$$

取 $\theta=T=x_0=1$，这是 $e^2=7.389$。

伴随沿另一条路到达同一个数。时刻 $t$ 状态的一次轻推 $\delta$，到时刻 $T$ 增长为 $e^{\theta(T-t)}\delta$，并使损失改变 $x(T)\,e^{\theta(T-t)}\delta$，因此 $a(t)=e^{\theta(T-t)}x(T)$。这个伴随从终值 $a(T)=x(T)$ 向后求解常微分方程 $\dot{a}=-\theta a$，而 $a(T)$ 是损失 $\ell(x)=\tfrac12x^2$ 在 $x(T)$ 处的导数。参数的改变 $\delta\theta$ 在每一时刻把速度改变 $x(t)\,\delta\theta$，因为 $\partial f/\partial\theta=x$，而伴随把每一次这样的轻推转换成损失的改变。对时间求和，

$$
\int_0^T a(t)\,\frac{\partial f}{\partial\theta}\,dt
=\int_0^T e^{\theta(T-t)}x(T)\;e^{\theta t}x_0\,dt
=\int_0^T x(T)^2\,dt
=T\,x(T)^2 .
$$
:eqlabel:`eq_mdl-ode-scalar-adjoint`

被积函数是常数：$x$ 向前增长，$a$ 正向读时以同一因子收缩，它们的乘积停在 $x(T)^2$（:numref:`fig_mdl-dyn-adjoint-timeline`）。梯度是它下面的面积。

![$\dot x=\theta x$ 在 $\theta=1$、$x_0=1$、$T=1$ 时的标量伴随：状态向前增长，伴随从损失梯度 $a(1)=x(1)$ 向后积分，它们的乘积为常数；参数梯度是阴影面积，$Tx(T)^2=e^2$。](../img/mdl-dyn-adjoint-timeline.svg)
:label:`fig_mdl-dyn-adjoint-timeline`

### 伴随方程（The Adjoint Equations）

一般情形保持标量情形的形状：从损失梯度向后跑的伴随，以及把伴随对 $\partial\mathbf{f}/\partial\boldsymbol\theta$ 积分的参数梯度。

**命题（伴随方程）。** *设 $\mathbf{f}$ 关于 $\mathbf{x}$ 与 $\boldsymbol\theta$ 连续可微，设 $\mathbf{x}(t)$ 在 $[0,T]$ 上从固定的 $\mathbf{x}(0)$ 求解 $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},\boldsymbol\theta,t)$（场 $\mathbf{f}_{\boldsymbol\theta}$，参数写成一个自变量），并设 $\mathcal{L}=\ell(\mathbf{x}(T))$，其中 $\ell$ 可微。则伴随状态满足线性常微分方程*

$$
\dot{\mathbf{a}}(t) = -\left(\frac{\partial \mathbf{f}}{\partial \mathbf{x}}\right)^{\!\top}\! \mathbf{a}(t),
\qquad
\mathbf{a}(T) = \nabla \ell(\mathbf{x}(T)),
$$
:eqlabel:`eq_mdl-ode-adjoint`

*从 $T$ 向后积分，并且参数梯度是积分*

$$
\frac{\partial \mathcal{L}}{\partial \boldsymbol\theta}
= \int_0^T \left(\frac{\partial \mathbf{f}}{\partial \boldsymbol\theta}\right)^{\!\top}\! \mathbf{a}(t)\, dt,
$$
:eqlabel:`eq_mdl-ode-adjoint-grad`

*两个偏导数都沿轨迹 $(\mathbf{x}(t),\boldsymbol\theta,t)$ 求值* :cite:`Chen.Rubanova.Bettencourt.ea.2018`。

**证明（变分）。** 用无穷小 $\delta\boldsymbol\theta$ 扰动参数。因为 $\mathbf{f}$ 是 $C^1$ 的，解关于 $\boldsymbol\theta$ 可微，轨迹的一阶扰动 $\delta\mathbf{x}(t)$ 服从动力学的*线性化*（对常微分方程关于 $\boldsymbol\theta$ 求导并用链式法则）：

$$
\delta\dot{\mathbf{x}}
= \frac{\partial \mathbf{f}}{\partial \mathbf{x}}\,\delta\mathbf{x}
+ \frac{\partial \mathbf{f}}{\partial \boldsymbol\theta}\,\delta\boldsymbol\theta,
\qquad
\delta\mathbf{x}(0) = \mathbf{0}.
$$

由向后常微分方程 :eqref:`eq_mdl-ode-adjoint` 定义 $\mathbf{a}(t)$，并对配对 $\mathbf{a}^\top\delta\mathbf{x}$ 求导：

$$
\begin{aligned}
\frac{d}{dt}\left(\mathbf{a}^\top \delta\mathbf{x}\right)
&= \dot{\mathbf{a}}^\top \delta\mathbf{x} + \mathbf{a}^\top \delta\dot{\mathbf{x}} \\
&= -\mathbf{a}^\top \frac{\partial \mathbf{f}}{\partial \mathbf{x}}\,\delta\mathbf{x}
+ \mathbf{a}^\top \frac{\partial \mathbf{f}}{\partial \mathbf{x}}\,\delta\mathbf{x}
+ \mathbf{a}^\top \frac{\partial \mathbf{f}}{\partial \boldsymbol\theta}\,\delta\boldsymbol\theta
= \mathbf{a}^\top \frac{\partial \mathbf{f}}{\partial \boldsymbol\theta}\,\delta\boldsymbol\theta .
\end{aligned}
$$

状态耦合项相消，而伴随常微分方程正是为此定义的。从 $0$ 积到 $T$，在左端点用 $\delta\mathbf{x}(0)=\mathbf{0}$：

$$
\mathbf{a}(T)^\top \delta\mathbf{x}(T)
= \int_0^T \mathbf{a}(t)^\top \frac{\partial \mathbf{f}}{\partial \boldsymbol\theta}\, dt \;\delta\boldsymbol\theta .
$$

左边是 $\nabla\ell(\mathbf{x}(T))^\top\delta\mathbf{x}(T)=\delta\mathcal{L}$，即损失的一阶改变；右边关于 $\delta\boldsymbol\theta$ 线性，系数为 :eqref:`eq_mdl-ode-adjoint-grad`。剩下的是把 $\mathbf{a}$ 与伴随状态等同。用 $\delta\boldsymbol\theta=\mathbf{0}$ 以及在时刻 $s$ 注入的轻推 $\delta\mathbf{x}(s)$ 跑同样的论证：配对 $\mathbf{a}^\top\delta\mathbf{x}$ 于是在 $[s,T]$ 上为常数，因此 $\delta\mathcal{L}=\mathbf{a}(T)^\top\delta\mathbf{x}(T)=\mathbf{a}(s)^\top\delta\mathbf{x}(s)$，而 :eqref:`eq_mdl-ode-adjoint` 的解是 $\partial\mathcal{L}/\partial\mathbf{x}(s)$。$\blacksquare$

向后常微分方程关于 $\mathbf{a}$ 线性，矩阵是转置雅可比矩阵。它的每一步计算 $\mathbf{a}^\top\partial\mathbf{f}/\partial\mathbf{x}$，一次向量–雅可比积（vector–Jacobian product, VJP），代价是穿过 $\mathbf{f}$ 的一次反向模式（:numref:`sec_mdl-matrix-calculus-autodiff`）。同一次传播返回 $(\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a}$，即参数梯度的被积函数，无论有多少参数。（ReLU 场只是分段 $C^1$，因此命题并不覆盖它，尽管自动微分仍逐段对展开的求解器求导。像 tanh 或 GELU 这样的光滑激活满足假设。）

### 作为离散伴随的反向传播（Backpropagation as the Discrete Adjoint）

穿过 Euler 程序的反向传播现在可以与伴随常微分方程逐行对照。为使公式简短，设场是自治的，并记 $\mathbf J=\partial\mathbf{f}/\partial\mathbf{x}$ 为它的雅可比矩阵。用链式法则对程序 $\mathbf{x}_{n+1}=\mathbf{x}_n+h\,\mathbf{f}(\mathbf{x}_n,\boldsymbol\theta)$ 求导，其中 $\mathbf{a}_n=\partial\mathcal{L}/\partial\mathbf{x}_n$。一步的雅可比矩阵是 $\mathbf{I}+h\mathbf J(\mathbf{x}_n)$，因此

$$
\begin{aligned}
\mathbf{a}_n &= \big(\mathbf{I}+h\mathbf J(\mathbf{x}_n)\big)^{\!\top}\mathbf{a}_{n+1},
\qquad
\mathbf{a}_N = \nabla\ell(\mathbf{x}_N), \\
\frac{\partial\mathcal{L}}{\partial\boldsymbol\theta}
&= \sum_{n=0}^{N-1}h\left(\frac{\partial\mathbf{f}}{\partial\boldsymbol\theta}(\mathbf{x}_n)\right)^{\!\top}\mathbf{a}_{n+1}.
\end{aligned}
$$
:eqlabel:`eq_mdl-ode-discrete-adjoint`

把这与伴随常微分方程 :eqref:`eq_mdl-ode-adjoint` 从 $t_{n+1}$ 回到 $t_n$ 的一步显式 Euler 比较：

$$
\mathbf{a}_n=\mathbf{a}_{n+1}+h\,\mathbf J(\mathbf{x}_{n+1})^\top\mathbf{a}_{n+1}.
$$

两个更新只在雅可比矩阵于何处求值上不同：前向步的起点 $\mathbf{x}_n$，或它的终点 $\mathbf{x}_{n+1}$。:eqref:`eq_mdl-ode-discrete-adjoint` 里的和是积分 :eqref:`eq_mdl-ode-adjoint-grad` 的矩形法则。因此穿过求解器的反向传播是*离散伴随*，而对伴随常微分方程应用求解器是离散化后的*连续伴随*。文献把这两条路叫做先离散再优化，即我们训练运行的“先离散，再求导”，以及先优化再离散 :cite:`Kidger.2022`。前者是程序的精确梯度，后者逼近流的梯度，而对 Euler，两个梯度在 $h$ 的一阶上不同。本小节的一切之中，这是应当留下的陈述。

标量例子一次显示两个梯度。对 $\dot{x}=\theta x$，Euler 程序是 $x_N=(1+h\theta)^Nx_0$，因此 $\partial x_N/\partial\theta=Nh(1+h\theta)^{N-1}x_0=T\,x_N/(1+h\theta)$，离散伴随给出 $\partial\mathcal{L}/\partial\theta=T\,x_N^2/(1+h\theta)$。取 $\theta=T=x_0=1$，这在 $N=10$ 时是 $6.116$，在 $N=100$ 时是 $7.244$，在 $N=1000$ 时是 $7.374$，对照精确值 $e^2=7.389$。间隙 $1.27$、$0.145$ 与 $0.0148$ 随 $N$ 每增加十倍缩小十倍。

:numref:`sec_mdl-odes-solvers` 的螺旋场 $\dot{\mathbf{x}}=\mathbf A\mathbf{x}$，其中 $\mathbf A=\left(\begin{smallmatrix}-0.5&-1\\1&-0.5\end{smallmatrix}\right)$，在二维里给出同样的核对，每一个成分都有闭式。对线性场，雅可比矩阵在每一点都是 $\mathbf A$，因此上面显示的两个递归是同一个。剩下要测量的是二者对流的误差，那里状态、伴随与和都是 Euler 的。

取 $\boldsymbol\theta$ 为 $\mathbf A$ 的元素，以及 $\mathcal{L}=\tfrac12\|\mathbf{x}(T)\|^2$。轨迹是 $e^{\mathbf At}\mathbf{x}_0$，伴随是 $\mathbf{a}(t)=e^{\mathbf A^\top(T-t)}\mathbf{x}(T)$（$\dot{\mathbf{a}}=-\mathbf A^\top\mathbf{a}$ 的解），又因为 $\partial\mathbf{f}/\partial A_{ij}=x_j\mathbf{e}_i$，梯度 :eqref:`eq_mdl-ode-adjoint-grad` 变成 $\partial\mathcal{L}/\partial \mathbf A=\int_0^T\mathbf{a}(t)\,\mathbf{x}(t)^\top dt$。

单元格手写向后扫描 :eqref:`eq_mdl-ode-discrete-adjoint`，取 $T=2$。它的第一行输出用同一程序在 $N=1000$ 步上的中心有限差分检验扫描，这只告诉我们扫描编码正确。要紧的距离是到精确流梯度的距离。为此，单元格用梯形法则在 $2000$ 个区间上求连续伴随积分，其中 $\mathbf{a}$ 与 $\mathbf{x}$ 来自矩阵指数，并在三个步数上与离散伴随比较。

```{.python .input #mdl-neural-odes-backpropagation-as-the-discrete-adjoint-1}
def loss_and_grad_unrolled(A, x0, T, N):
    """L = ||x_N||^2 / 2 through N unrolled Euler steps; dL/dA by hand-written
    reverse mode, the discrete adjoint."""
    h, xs = T / N, [x0]
    for _ in range(N):
        xs.append(xs[-1] + h * (A @ xs[-1]))   # forward sweep, tape the states
    a, gA = xs[-1].copy(), np.zeros_like(A)    # a_N = dL/dx_N = x_N
    for n in range(N - 1, -1, -1):             # backward sweep: one VJP per step
        gA += h * np.outer(a, xs[n])           # dL/dA += h a_{n+1} x_n^T
        a = a + h * (A.T @ a)                  # a_n = (I + hA)^T a_{n+1}
    return 0.5 * xs[-1] @ xs[-1], gA

T = 2.0
loss = lambda A: loss_and_grad_unrolled(A, x0, T, 1000)[0]
g_fd = np.array([(loss(A + 1e-5 * E) - loss(A - 1e-5 * E)) / 2e-5
                 for E in np.eye(4).reshape(4, 2, 2)]).reshape(2, 2)
gap_fd = np.abs(loss_and_grad_unrolled(A, x0, T, 1000)[1] - g_fd).max()
print(f'N =  1000: |backward sweep - central differences| = {gap_fd:.1e}')
n_quad = 2000                                  # continuous adjoint, trapezoid rule
ts = np.linspace(0.0, T, n_quad + 1)
xT = expm_eig(A, T) @ x0
AX = np.stack([np.outer(expm_eig(A.T, T - s) @ xT, expm_eig(A, s) @ x0)
               for s in ts])                   # a(s) x(s)^T
g_cont = (T / n_quad) * (AX[1:-1].sum(axis=0) + 0.5 * (AX[0] + AX[-1]))
for N in (100, 1000, 10000):
    gap = np.abs(loss_and_grad_unrolled(A, x0, T, N)[1] - g_cont).max()
    print(f'N = {N:5d}: |discrete - continuous adjoint|     = {gap:.1e}')
```

扫描与有限差分吻合到约 $10^{-10}$，即差分本身的精度。它对流梯度的间隙从 $2.9\times10^{-2}$ 降到 $2.8\times10^{-3}$ 再到 $2.8\times10^{-4}$，随 $N$ 每增加十倍缩小十倍，与标量情形相同。

### 内存与漂移（Memory and Drift）

伴随常微分方程在每一个向后步都需要 $\mathbf{x}(t)$，因为雅可比矩阵在那里求值。有两种办法提供它。像反向传播那样存储前向状态，代价是与 $N$ 成正比的内存。或者从 $\mathbf{x}(T)$ 与 $\mathbf{a}$ 一起把 $\dot{\mathbf{x}}=\mathbf{f}$ 向后重新积分，这使内存对 $N$ 保持常数，代价是每一步多一次场评估。第二种选择听起来好得过分，最小的情形说明原因：它放大误差。

对 $\lambda>0$ 的 $\dot{x}=-\lambda x$，向后积分求解 $\dot{x}=+\lambda x$。存储的 $x(T)$ 中的绝对误差 $\delta$，因此在到达 $t=0$ 时变成 $e^{\lambda T}\delta$。

$\delta$ 有多大？想象一个有两个模态的状态。一个以速率 $\lambda=50$ 衰减，即 :numref:`sec_mdl-stiffness-implicit` 刚性例子的快速率，另一个几乎不动。让快模态沿对角线，使每一个坐标都含有它的一部分。到时刻 $T$，快模态已经消亡，被存储的坐标大小为一，双精度把它们每一个舍入到约 $10^{-16}$。舍入对模态一无所知：误差的一部分沿快方向，因此 $\delta\approx10^{-16}$。重建的起点于是在 $T=0.25$ 时偏了 $2.7\times10^{-11}$，在 $T=0.5$ 时偏了 $7\times10^{-6}$，在 $T=1$ 时偏了 $5\times10^{5}$，比状态本身还大。双精度携带约十六位数字，而因子 $e^{50}\approx5\times10^{21}$ 比它多五位。练习 :exref:`ex_mdl-odes-solvers-backward-reconstruction` 测量这一增长。

对螺旋，其特征值实部为 $-0.5$，在 $T=2$ 上的因子只有 $e$。强烈收缩的前向流是强烈扩张的后向流，因此重新积分以漂移为代价节省内存。对刚性场，*检查点*（checkpointing）（:numref:`subsec_mdl-checkpointing`）是更稳的选择。它只在少数检查点存储状态，并从它们之前的检查点向前重算中间状态，因此从不逆着流积分。每隔 $\sqrt N$ 步一个检查点时，向后扫描大约持有 $2\sqrt N$ 个状态，对 $N=1000$ 是 $63$ 而不是 $1000$，代价是多一次前向传播。

这就有了通向梯度的三条路。我们会用哪一条？穿过求解器的反向传播，内存紧时加检查点：它返回实际跑过的程序的精确梯度。连续伴随是那个梯度收敛到的东西，以及用来推理的公式。重新积分状态是最后手段，用于不刚性的场。

## 连续正规化流（Continuous Normalizing Flows）
:label:`sec_mdl-continuous-normalizing-flows`

神经常微分方程移动点。用最大似然训练的生成模型还必须说出它的每一个输出有多可能，因此我们现在沿流跟随密度。

### 沿流的密度（Density Along a Flow）

把样本推过一条流，就把它变成生成器：从简单密度 $p_0$ 抽取 $\mathbf{x}(0)$ 并积分。用最大似然训练这样一个生成器，需要出来之物的密度。*归一化流*是按这种方式训练的可逆网络，它的密度由 :numref:`sec_mdl-joint-distributions` 的换元公式得出：对雅可比矩阵为 $\mathbf J_{\mathbf{g}}$ 的可逆可微映射 $\mathbf{g}$，

$$
\log p_{\textrm{out}}(\mathbf{g}(\mathbf{x}))
= \log p_{\textrm{in}}(\mathbf{x}) - \log \left|\det \mathbf J_{\mathbf{g}}(\mathbf{x})\right| .
$$
:eqlabel:`eq_mdl-ode-discrete-cov`

对数密度下降的量，是 $\mathbf{g}$ 在 $\mathbf{x}$ 附近拉伸体积的因子的对数。由许多层建成的归一化流，每层每个样本需要一个对数行列式。一般行列式花费 $O(d^3)$ 次运算，对 $32\times32$ 彩色图像的 $d=3072$ 约为 $2\times10^{10}$。因此离散流把它们的层限制为三角雅可比矩阵——其行列式是对角元之积——或单位加低秩雅可比矩阵，例如 $\det(\mathbf{I}+\mathbf{u}\mathbf{v}^\top)=1+\mathbf{v}^\top\mathbf{u}$。两种行列式都花费 $O(d)$。

在连续时间里公式简化。先从一维开始。$\mathbb{R}$ 上的场 $\dot{x}=\theta x$ 有流 $\Phi_t(x)=e^{\theta t}x$，它把每一个区间拉伸 $e^{\theta t}$。被携带的密度除以拉伸，因此 $\log p_t(x(t))=\log p_0(x_0)-\theta t$，并且 $\tfrac{d}{dt}\log p_t(x(t))=-\theta$。数 $\theta$ 是场的 $1\times1$ 雅可比矩阵，因此也是它的迹。

螺旋是二维的运行例子。它的流 $e^{\mathbf At}=e^{-t/2}e^{t\mathbf K}$ 是旋转之后再按 $e^{-t/2}$ 收缩（:numref:`sec_mdl-odes-solvers`）。圆盘被带到半径为其 $e^{-t/2}$ 倍的圆盘，因此面积乘以 $e^{-t}$，沿每一条轨迹的密度上升 $e^{t}$。这里 $\operatorname{tr}\mathbf A=-1$，因此对数密度的变化率再次是迹的负。:numref:`fig_mdl-dyn-divergence-volume` 把它画在一个保持面积的场和一个扩张面积的场旁边：螺旋最暗的圆盘，在 $t=1.2$，面积是最亮圆盘的 $e^{-1.2}\approx0.30$。

![三个线性场的精确流携带的样本圆盘，画在 $t=0$、$0.6$ 与 $1.2$（越暗越晚）；虚线是中心的路径。沿轨迹的密度按因子 $e^{-t\operatorname{tr}\mathbf A}$ 改变：在流收缩处上升（左，螺旋），在保持面积的鞍点下保持常数尽管形状改变（中），在流扩张处下降（右）。](../img/mdl-dyn-divergence-volume.svg)
:label:`fig_mdl-dyn-divergence-volume`

### 瞬时换元（The Instantaneous Change of Variables）

两个例子都是线性的，并且在二者中对数密度都以迹的负为速率改变。一般情形需要关于行列式的一个事实：在短步上，流映射接近单位，而接近单位的矩阵的行列式由它的迹支配。

**引理。** *对任意方阵 $\mathbf J$，$\det(\mathbf{I}+h\mathbf J)=1+h\operatorname{tr}\mathbf J+O(h^2)$。*

**证明。** 置换公式（:numref:`subsec_mdl-determinant-general`）把行列式写成对所有置换的带符号和，每一项是从每一行每一列取一个元素的乘积。除单位置换以外的任何置换至少取两个非对角元，每一个大小为 $O(h)$，因此贡献 $O(h^2)$。单位置换贡献 $\prod_i(1+hJ_{ii})=1+h\sum_iJ_{ii}+O(h^2)$。$\blacksquare$

**命题（瞬时换元）。** *设 $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},t)$，其中 $\mathbf{f}$ 关于 $(\mathbf{x},t)$ 连续可微、关于 $\mathbf{x}$ 全局 Lipschitz，因此每一个流映射 $\Phi_t$ 是 $C^1$ 双射，并有 $C^1$ 逆（$C^1$ 场的解关于其初值是 $C^1$ 的 :cite:`Hairer.Norsett.Wanner.1993`，而逆把场倒着跑）。设 $\mathbf{x}(0)\sim p_0$，其中 $p_0$ 是正的可微密度。则 $\mathbf{x}(t)$ 的密度 $p_t$ 存在且为正，并且沿每一条轨迹* :cite:`Chen.Rubanova.Bettencourt.ea.2018`

$$
\frac{d}{dt} \log p_t(\mathbf{x}(t))
= -\operatorname{tr}\!\left(\frac{\partial \mathbf{f}}{\partial \mathbf{x}}\right)\!(\mathbf{x}(t), t).
$$
:eqlabel:`eq_mdl-ode-instant-cov`

**证明。** 密度由把 :eqref:`eq_mdl-ode-discrete-cov` 用到双射 $\Phi_t$ 上而存在，并且它为正，因为 $p_0$ 为正，而有可微逆的映射的雅可比矩阵非奇异。在短区间上，流按映射 $\Phi_{t\to t+h}(\mathbf{x})=\mathbf{x}+\int_t^{t+h}\mathbf{f}(\mathbf{x}(s),s)\,ds$ 前进。对 $\mathbf{x}$ 求导并用 $\mathbf J$ 的连续性，它的雅可比矩阵是 $\mathbf{I}+h\mathbf J+o(h)$，其中 $\mathbf J=\partial\mathbf{f}/\partial\mathbf{x}$ 在 $(\mathbf{x}(t),t)$ 求值，$o(h)$ 表示比 $h$ 消失得更快的项。把 :eqref:`eq_mdl-ode-discrete-cov` 用到这一个映射上，并用引理展开，引理容忍扰动：把 $h\mathbf J$ 换成 $h\mathbf J+o(h)$ 只把行列式改变 $o(h)$。对小的 $h$，行列式接近 $1$，因此为正，绝对值可以去掉：

$$
\begin{aligned}
\log p_{t+h}(\mathbf{x}(t+h))
&= \log p_t(\mathbf{x}(t)) - \log\det\!\big(\mathbf{I} + h\mathbf J + o(h)\big) \\
&= \log p_t(\mathbf{x}(t)) - h \operatorname{tr} \mathbf J + o(h),
\end{aligned}
$$

用到 $\log(1+u)=u+O(u^2)$。减去 $\log p_t(\mathbf{x}(t))$，除以 $h$，并令 $h\to0$。$\blacksquare$

假设看起来比它们实际更重。它们只要求每一个流映射是光滑双射，而带有像 tanh 这样光滑 Lipschitz 激活的场就提供这一点。命题的内容是带迹的那一行。

雅可比矩阵的迹是场的*散度*（divergence）$\nabla\cdot\mathbf{f}$，即流扩张体积的局部速率。在场把样本拉开处（$\operatorname{tr}\mathbf J>0$），沿每一条轨迹的对数密度下降；在它压缩它们处，对数密度上升。沿轨迹积分 :eqref:`eq_mdl-ode-instant-cov` 给出

$$
\log p_T(\mathbf{x}(T))
= \log p_0(\mathbf{x}(0)) - \int_0^T \operatorname{tr}\!\left(\frac{\partial \mathbf{f}}{\partial \mathbf{x}}\right) dt .
$$
:eqlabel:`eq_mdl-ode-cnf-likelihood`

离散流的逐层对数行列式之和，变成迹的积分。计算它的模型——用任何常微分方程求解器积分对 $(\mathbf{x},\log p)$——是**连续正规化流**（continuous normalizing flow, CNF）:cite:`Chen.Rubanova.Bettencourt.ea.2018`。它不需要对 $\mathbf{f}$ 的架构加限制。要评估给定点 $\mathbf{x}(T)$ 的密度，从它把场向后积分到 $\mathbf{x}(0)$，途中累积迹，并在那里读出 $p_0$。扩散模型的似然就是这样计算的（:numref:`sec_diffusion-design-space`）。公式里没有任何东西偏好时间方向：:numref:`sec_mdl-score-matching-diffusion-flow` 与 :numref:`sec_mdl-flow-matching-transport` 的生成器把噪声放在终点时刻、把数据放在 $t=0$，同一公式服务于它们。

对线性场，迹积分是 $t\operatorname{tr}\mathbf A$，而把 :eqref:`eq_mdl-ode-cnf-likelihood` 与映射 $e^{\mathbf At}$ 的 :eqref:`eq_mdl-ode-discrete-cov` 比较，说 $\log\det e^{\mathbf At}=t\operatorname{tr}\mathbf A$。对可对角化的 $\mathbf A=\mathbf V\boldsymbol\Lambda \mathbf V^{-1}$，该恒等式也从特征值一行得出，

$$
\det e^{\mathbf At}=\det\big(\mathbf Ve^{\boldsymbol\Lambda t}\mathbf V^{-1}\big)=\prod_je^{\Lambda_{jj}t}=e^{t\operatorname{tr}\mathbf A},
$$
:eqlabel:`eq_mdl-ode-jacobi`

而两个公式的比较对每一个 $\mathbf A$ 给出它。

命题一次跟随一条轨迹。对整个密度同时陈述，同一条法则就是流体力学的连续性方程（continuity equation），:numref:`sec_mdl-fokker-planck-probability-flow` 把它与噪声加上的项一起导出。

### 核对迹积分（Checking the Trace Integral）

线性场是对命题的弱检验：它的迹是常数，积分只是 $t\operatorname{tr}\mathbf A$。非线性场是真正的检验，因为它的迹沿路径改变。取平面场 $\mathbf{f}(\mathbf{x})=\mathbf W_2\tanh(\mathbf W_1\mathbf{x}+\mathbf{b}_1)$，有 $8$ 个隐藏单元与随机权重。它的雅可比矩阵与迹是显式的：

$$
\mathbf J=\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1,
\qquad
\mathbf{s}=1-\tanh^2(\mathbf W_1\mathbf{x}+\mathbf{b}_1),
\qquad
\operatorname{tr}\mathbf J=\sum_is_i\,(\mathbf W_1\mathbf W_2)_{ii},
$$

用到循环性质 $\operatorname{tr}\big(\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1\big)=\operatorname{tr}\big(\mathrm{diag}(\mathbf{s})\,\mathbf W_1\mathbf W_2\big)$。单元格用 RK4 把对 $(\mathbf{x},\int\operatorname{tr}\mathbf J\,dt)$ 积分到 $T=1$，并保留路径。它打印途中遇见的最小与最大迹，然后把积分与 $\log|\det D\Phi_T|$ 比较，其中流映射的雅可比矩阵 $D\Phi_T$ 由流映射本身的中心有限差分算出。

```{.python .input #mdl-neural-odes-checking-the-trace-integral-1}
n_hidden = 8
W1, b1 = rng.standard_normal((n_hidden, 2)), rng.standard_normal(n_hidden)
W2 = rng.standard_normal((2, n_hidden)) / np.sqrt(n_hidden)
field = lambda x: W2 @ np.tanh(W1 @ x + b1)
trJ = lambda x: np.sum((1 - np.tanh(W1 @ x + b1) ** 2)
                       * np.einsum('ij,ji->i', W1, W2))
aug = lambda z: np.append(field(z[:2]), trJ(z[:2]))  # d/dt (x, int tr J)
xa, N = rng.standard_normal(2), 200
zs = [np.append(xa, 0.0)]                      # RK4 path of (x, int tr J)
for _ in range(N):
    zs.append(rk4_step(aug, zs[-1], 1.0 / N))
zT, tr_path = zs[-1], [trJ(z[:2]) for z in zs]
D = np.zeros((2, 2))                           # D Phi_1 by central differences
for j in range(2):
    e = np.zeros(2); e[j] = 1e-5
    D[:, j] = (solve(rk4_step, field, xa + e, 1.0, N)
               - solve(rk4_step, field, xa - e, 1.0, N)) / 2e-5
logdet = np.log(abs(np.linalg.det(D)))
print(f'tr J along the path: from {min(tr_path):+.3f} to {max(tr_path):+.3f}')
print(f'trace integral {zT[2]:+.6f}  log|det D Phi| {logdet:+.6f}  '
      f'gap {abs(zT[2] - logdet):.1e}')
```

迹确实在动：第一行给出它沿路径覆盖的区间。区间有多宽取决于权重的抽取。十分之一或更多是典型的，而在某些抽取里区间包含零，因此流在路径的一段扩张面积、在另一段压缩面积。然而积分与对数行列式吻合到八位或更好，即求解器与有限差分的精度。命题里没有任何东西用到线性。

### Hutchinson 迹估计器（The Hutchinson Trace Estimator）

上面 $\operatorname{tr}\mathbf J$ 的公式用到单层场的结构。对一般网络，迹需要 $\mathbf J$ 的 $d$ 个对角元，花费 $d$ 次反向模式，每个坐标一次。迹已经把 $O(d^3)$ 的行列式换成 $d$ 次传播。随机投影把 $d$ 次传播换成一次，并返回无偏但有噪声的估计 :cite:`Hutchinson.1989`。

**命题（Hutchinson 估计器）。** *对任意矩阵 $\mathbf M\in\mathbb{R}^{d\times d}$ 以及任意满足 $\mathbb{E}[\boldsymbol\epsilon\boldsymbol\epsilon^\top]=\mathbf{I}$ 的随机向量 $\boldsymbol\epsilon\in\mathbb{R}^d$，例如标准高斯，或元素为等概率 $\pm1$ 的独立 Rademacher 向量，*

$$
\operatorname{tr}(\mathbf M) = \mathbb{E}\!\left[\boldsymbol{\epsilon}^\top \mathbf M \boldsymbol{\epsilon}\right].
$$
:eqlabel:`eq_mdl-ode-hutchinson`

**证明。** $\mathbb{E}[\boldsymbol\epsilon^\top \mathbf M\boldsymbol\epsilon]
=\mathbb{E}[\operatorname{tr}(\mathbf M\boldsymbol\epsilon\boldsymbol\epsilon^\top)]
=\operatorname{tr}(\mathbf M\,\mathbb{E}[\boldsymbol\epsilon\boldsymbol\epsilon^\top])
=\operatorname{tr}(\mathbf M)$，由迹的循环性质及其线性，后者使它能与期望交换。$\blacksquare$

估计器只通过 $\boldsymbol\epsilon^\top \mathbf J$ 触及 $\mathbf J$，一次向量–雅可比积，即以 $\boldsymbol\epsilon$ 为种子穿过 $\mathbf{f}$ 的一次反向模式；不形成雅可比矩阵。对单隐藏层场，乘积是显式的，

$$
\boldsymbol\epsilon^\top \mathbf J=\big((\boldsymbol\epsilon^\top \mathbf W_2)\odot\mathbf{s}\big)\,\mathbf W_1,
$$

并且它的代价大约与评估 $\mathbf{f}$ 相同。连续正规化流在每一次场评估时评估这样一个乘积，因此似然每次场评估多一次反向传播。这就是 :citet:`Grathwohl.Chen.Bettencourt.ea.2018` 命名为 FFJORD 的方法。

命题说对探针的平均收敛到迹。它没有说有多快，而对单个探针，这就是全部问题。取 $\mathbf S=(\mathbf J+\mathbf J^\top)/2$，一个 Rademacher 探针有方差 $2\sum_{i\ne j}S_{ij}^2$，一个高斯探针有 $2\sum_{i,j}S_{ij}^2$，即包含对角的同一个和（练习 :exref:`ex_mdl-odes-solvers-hutchinson-variance`）。迹只看见 $\mathbf J$ 的对角，而 Rademacher 探针的噪声只看见对角之外的东西。

让我们在 $d=50$、迹可以预测的场上试试估计器：带 $64$ 个 tanh 单元的随机单隐藏层部分，加上朝原点的拉力，$\mathbf{f}(\mathbf{x})=\mathbf W_2\tanh(\mathbf W_1\mathbf{x}+\mathbf{b}_1)-\mathbf{x}$。它的雅可比矩阵是 $\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1-\mathbf{I}$，因此拉力给迹贡献 $-50$，随机部分贡献一的量级的数。拉力还给每一个估计加上 $-\boldsymbol\epsilon^\top\boldsymbol\epsilon$。对 Rademacher 探针这恰好是 $-50$，全部噪声来自随机部分。对高斯探针，$\boldsymbol\epsilon^\top\boldsymbol\epsilon$ 本身是随机的，两个方差公式说明那要付出什么。它们相差对角项 $2\sum_iS_{ii}^2$，而这里每一个 $S_{ii}=J_{ii}$ 接近 $-1$，因此高斯探针的方差应当比 Rademacher 探针大约 $2\cdot50=100$。单元格抽取每种 $m=1000$ 个探针，并用反向模式计算每一个 $\boldsymbol\epsilon^\top\mathbf J$。

```{.python .input #mdl-neural-odes-the-hutchinson-trace-estimator-1}
d, n_hidden, m = 50, 64, 1000
W1 = rng.standard_normal((n_hidden, d)) / np.sqrt(d)
b1 = 0.1 * rng.standard_normal(n_hidden)
W2 = rng.standard_normal((d, n_hidden)) / np.sqrt(n_hidden)
x = rng.standard_normal(d)
s = 1 - np.tanh(W1 @ x + b1) ** 2
tr_tanh = np.sum(s * np.einsum('ij,ji->i', W1, W2))  # trace of W2 diag(s) W1
E = rng.choice([-1.0, 1.0], size=(m, d))         # Rademacher probes, one per row
E_gauss = rng.standard_normal((m, d))            # Gaussian probes, one per row
```

我们现在对全部 $m = 1000$ 个 Rademacher（`E`）与高斯（`E_gauss`）探针，在 `x` 处评估反向模式向量–雅可比积 $\boldsymbol\epsilon_k^\top \mathbf{J}$，并把所得迹估计 $\boldsymbol\epsilon_k^\top \mathbf{J}\boldsymbol\epsilon_k$ 及其单探针标准差，与精确迹 `tr_tanh - d` 比较：

```{.python .input #mdl-neural-odes-the-hutchinson-trace-estimator-2}
#@tab pytorch
W1t, b1t, W2t = (torch.tensor(w) for w in (W1, b1, W2))
field = lambda x: W2t @ torch.tanh(W1t @ x + b1t) - x
_, vjp = torch.func.vjp(field, torch.tensor(x))      # reverse mode at x
for name, P in (('Rademacher', E), ('Gaussian', E_gauss)):
    P = torch.tensor(P)
    rows = torch.func.vmap(vjp)(P)[0]                # row k: eps_k^T J
    est = (rows * P).sum(dim=1)                      # eps_k^T J eps_k
    sd = est.std(correction=0)
    print(f'{name:10s}: exact {tr_tanh - d:+6.2f}, mean of {m} probes '
          f'{est.mean():+6.2f} +- {sd / m ** 0.5:.2f}, one probe sd {sd:.2f}')
```

```{.python .input #mdl-neural-odes-the-hutchinson-trace-estimator-2}
#@tab mxnet
xs = mnp.array(np.tile(x, (m, 1)))             # m copies of x, one per probe
W1m, b1m, W2m = (mnp.array(w) for w in (W1, b1, W2))
field = lambda xs: mnp.tanh(xs @ W1m.T + b1m) @ W2m.T - xs
for name, P in (('Rademacher', E), ('Gaussian', E_gauss)):
    P = mnp.array(P)
    xs.attach_grad()
    with autograd.record():
        ys = field(xs)
    ys.backward(P)                             # seed the backward pass with the probes
    est = (xs.grad * P).sum(axis=1)            # row k of xs.grad: eps_k^T J
    mean, sd = float(est.mean()), float(est.std())
    print(f'{name:10s}: exact {tr_tanh - d:+6.2f}, mean of {m} probes '
          f'{mean:+6.2f} +- {sd / m ** 0.5:.2f}, one probe sd {sd:.2f}')
```

```{.python .input #mdl-neural-odes-the-hutchinson-trace-estimator-2}
#@tab tensorflow
xs = tf.constant(np.tile(x, (m, 1)))           # m copies of x, one per probe
field = lambda xs: tf.tanh(xs @ W1.T + b1) @ W2.T - xs
for name, P in (('Rademacher', E), ('Gaussian', E_gauss)):
    with tf.GradientTape() as tape:
        tape.watch(xs)
        ys = field(xs)
    rows = tape.gradient(ys, xs, output_gradients=tf.constant(P))  # eps_k^T J
    est = tf.reduce_sum(rows * P, axis=1)      # eps_k^T J eps_k
    mean, sd = float(tf.reduce_mean(est)), float(tf.math.reduce_std(est))
    print(f'{name:10s}: exact {tr_tanh - d:+6.2f}, mean of {m} probes '
          f'{mean:+6.2f} +- {sd / m ** 0.5:.2f}, one probe sd {sd:.2f}')
```

```{.python .input #mdl-neural-odes-the-hutchinson-trace-estimator-2}
#@tab jax
W1j, b1j, W2j = (jnp.array(w) for w in (W1, b1, W2))
field = lambda x: W2j @ jnp.tanh(W1j @ x + b1j) - x
_, vjp = jax.vjp(field, jnp.array(x))          # reverse mode at x
for name, P in (('Rademacher', E), ('Gaussian', E_gauss)):
    rows = jax.vmap(vjp)(jnp.array(P))[0]      # row k: eps_k^T J
    est = (rows * P).sum(axis=1)               # eps_k^T J eps_k
    mean, sd = float(est.mean()), float(est.std())
    print(f'{name:10s}: exact {tr_tanh - d:+6.2f}, mean of {m} probes '
          f'{mean:+6.2f} +- {sd / m ** 0.5:.2f}, one probe sd {sd:.2f}')
```

两个平均都落在精确迹的几个标准误差以内，正如无偏估计应当的那样。一个 Rademacher 探针的标准差约 $5$，是迹的十分之一：一次反向传播把迹定位到百分之十，而精确值要 $50$ 次传播。一个高斯探针的标准差约 $11$，而 $11^2-5^2=96$，接近预测的 $100$。Rademacher 探针从来不是更吵的那一种，而在这里它们安静得多。

百分之十属于这个场，而不属于估计器。没有拉力时，每一个 Rademacher 估计都会恰好平移 $+50$：标准差仍是 $5$，迹会是一的量级，单个探针几乎说不出什么。高维模型更像这两种情形中的哪一种，是练习 :exref:`ex_mdl-odes-solvers-hutchinson-variance` 的主题。

似然需要的不止一个迹。它需要沿轨迹的积分 $\int_0^T\operatorname{tr}\mathbf J\,dt$，每个求解器步一个估计，而探针可以按两种方式提供：整次求解保持一个探针，或每一步抽一个新的。我们应当期望什么？保持的探针把和 $\sum_nh\,\mathbf J(\mathbf x_n)$ 看成一个矩阵并估计一次它的迹，因此无论 $N$ 是多少，它的噪声都是单次估计的噪声。新探针产生独立误差，每一个被 $h=1/N$ 加权，因此它们之和的噪声像 $1/\sqrt N$ 那样下降。下一个单元格跟随同一场的一条 Euler 轨迹到 $T=1$，取 $N=10$、$100$ 与 $1000$ 步，并用 Rademacher 探针把每种策略重复 $200$ 次，从上面的显式乘积取 $\boldsymbol\epsilon^\top\mathbf J$。

```{.python .input #mdl-neural-odes-the-hutchinson-trace-estimator-3}
field = lambda x: W2 @ np.tanh(W1 @ x + b1) - x
diag_W1W2 = np.einsum('ij,ji->i', W1, W2)
for N in (10, 100, 1000):
    h, xs = 1 / N, [x]
    for _ in range(N - 1):                     # Euler trajectory x_0, ..., x_{N-1}
        xs.append(xs[-1] + h * field(xs[-1]))
    S = 1 - np.tanh(np.array(xs) @ W1.T + b1) ** 2  # s at every step, (N, n_hidden)
    exact = h * (S @ diag_W1W2).sum() - d      # h * sum_n tr J(x_n)
    held = np.broadcast_to(rng.choice([-1.0, 1.0], (200, 1, d)), (200, N, d))
    fresh = rng.choice([-1.0, 1.0], (200, N, d))
    row = f'N = {N:4d}: exact {exact:+.2f}'
    for name, P in (('held probe', held), ('fresh probes', fresh)):
        est = h * np.einsum('rnh,nh,rnh->r', P @ W2, S, P @ W1.T) - d  # eps^T eps = d
        row += f' | {name} {est.mean():+.2f}, sd {est.std():.2f}'
    print(row)
```

精确积分再次接近 $-50$，两种策略的均值都在抽样误差以内与它一致：无论哪种方式，估计都是无偏的。散布如预测。保持的探针在每一个 $N$ 都有约 $5$ 到 $6$ 的标准差。新探针在 $N=10$ 时落到 $1.5$ 与 $1.8$ 之间，在 $N=100$ 时约 $0.5$ 到 $0.6$，在 $N=1000$ 时略低于 $0.2$：每一行都是保持值除以 $\sqrt N$。

新探针在 $N=1000$ 时安静约三十倍，代价相同。为什么会有人保持探针？因为保持的探针给求解器留下一个常微分方程。$\boldsymbol\epsilon$ 固定时，估计 $\boldsymbol\epsilon^\top\mathbf J(\mathbf{x})\boldsymbol\epsilon$ 是状态的确定性函数，因此任何求解器都适用，自适应求解器可以控制它的误差，伴随方程给出梯度。每一次评估抽新探针时，右边是噪声，而通过比较两次评估来判断步长的求解器，会在比较两次随机抽取。我们的单元格能用新探针，因为它的 Euler 步事先固定。FFJORD 保持探针，并保留噪声。

训练可以忍受那种噪声，因为训练从不需要精确的似然，只需要无偏的似然。估计线性地进入对数似然，因此估计的对数似然及其梯度也是无偏的，而随机梯度不再要求更多（:numref:`sec_mdl-stochastic-gradient-methods`）。探针的噪声在小批量与迭代上被平均，正如小批量本身的噪声那样。一个保持的探针不能给出的，是单个点的似然。对数似然里 $5$ 的误差，是密度里 $e^5\approx150$ 的因子，因此为此要对许多探针取平均，沿固定步网格抽新探针，或计算精确迹。

本节唯一的噪声坐在我们的探针里。轨迹本身是确定性的。扩散模型每一步给状态加上新噪声，而像 $\sqrt{h}$ 那样缩放的增量破坏本节所依赖的泰勒展开。积分这样的方程需要它自己的微积分（:numref:`sec_mdl-sdes`）。

## 小结（Summary）

残差块是一步 Euler，一个步长收缩的场给出神经常微分方程，其精确流可逆，其步数留给求解器。两项收获都有极限：在 $\mathbb{R}$ 上流保持次序，因此 $x\mapsto-x$ 需要第二个维度；通过十步 Euler 训练的场拟合十步程序，而通过 RK4 训练的场以四倍场评估拟合流。$\mathbf{x}(T)$ 上损失的梯度，是沿轨迹的 $(\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a}$ 的积分，其中伴随 $\mathbf{a}$ 从 $\nabla\ell(\mathbf{x}(T))$ 向后求解线性常微分方程；穿过 Euler 的反向传播对程序是精确的，并与这个梯度相差 $O(h)$。向后重新积分状态节省内存，但对以速率 $\lambda$ 衰减的模态，把存储误差放大 $e^{\lambda T}$。沿轨迹 $\tfrac{d}{dt}\log p_t=-\operatorname{tr}\mathbf J$，离散流需要行列式的地方，这里是迹。Hutchinson 估计器从每个探针一次向量–雅可比积得到迹，没有偏差，但带有训练能平均掉、单个似然不能平均掉的噪声。

## 练习

1. [code] **流不能表示什么。** ● Lipschitz 常数为 $L$ 的场的两条轨迹满足 $e^{-Lt}\|\mathbf{x}-\mathbf{y}\|\le\|\Phi_t(\mathbf{x})-\Phi_t(\mathbf{y})\|\le e^{Lt}\|\mathbf{x}-\mathbf{y}\|$（:numref:`sec_mdl-odes-solvers` 的练习 :exref:`ex_mdl-odes-solvers-trajectory-separation`），而 :numref:`subsec_mdl-flow-order` 表明 $\mathbb{R}$ 上没有流颠倒次序 :cite:`Dupont.Doucet.Teh.2019`。
    1. 设 $d=1$。用下界给出 $\Phi_T$ 严格递增的第二个证明，并证明 $\Phi_T(1)-\Phi_T(-1)\ge2e^{-LT}$。正文的命题给出两个陈述——次序或距离——中的哪一个，哪一个需要这个界？
    1. 训练例子把相距 $2$ 的圆点 $(0,\pm1)$ 带到相距 $0.8$ 的 $(1.5,\pm0.4)$。证明 Lipschitz 常数为 $L$ 的场的精确时间 $T$ 流，只有当 $LT\ge\ln2.5\approx0.92$ 时才能做到这一点，而从 $2$ 拉伸到 $2.4$ 的长轴只给出 $LT\ge\ln1.2$。单隐藏层 tanh 场有 $L\le\|\mathbf W_2\|_2\|\mathbf W_1\|_2$，因为 $\tanh$ 是 $1$-Lipschitz 的。对 RK4 训练的场计算这个界，并核对不等式。
    1. 把 $\mathbb{R}$ 嵌入 $\mathbb{R}^2$，即 $x\mapsto(x,0)$。证明每一个时间一映射把 $(x,0)$ 送到 $(-x,0)$（对每一个 $x$）的线性场 $\dot{\mathbf{x}}=\mathbf C\mathbf{x}$ 都有 $e^{\mathbf C}=-\mathbf{I}$。*提示：$e^{\mathbf C}$ 的特征值 $-1$ 来自 $\mathbf C$ 的满足 $e^{\mu}=-1$ 的特征值 $\mu$，它不是实的。* 找出这样一个场，其轨迹是椭圆而不是圆。
    1. 改变训练单元格，用输入与输出维数为 $1$ 的场以及 $N=10$ 步 Euler，在 $[-1,1]$ 的 $64$ 个等距点上拟合映射 $x\mapsto-x$。训练出的模型输出什么，为什么损失安定在一个你能在训练前预测的值？用维数为 $2$ 的场、输入 $(x,0)$、以及第一个坐标上的损失重复。
    1. 再用 $N=1$ 与 $h=1$ 训练一维模型一次，并用 $N=1$ 以及 $N=100$ 个大小为 $h=0.01$ 的步评估它。把两个结果与命题以及条件 $hL<1$ 联系起来。
   :exlabel:`ex_mdl-odes-solvers-flow-expressivity`

1. **带运行损失的伴随。** ● 伴随方程 :eqref:`eq_mdl-ode-adjoint` 与 :eqref:`eq_mdl-ode-adjoint-grad` 处理终点上的损失。像 :citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` 的动能 $\int_0^T\|\mathbf{f}(\mathbf{x}(t),\boldsymbol\theta,t)\|^2\,dt$ 这样的正则化子，沿轨迹累积代价。令

   $$
   \mathcal{L} = \ell_T(\mathbf{x}(T)) + \int_0^T \ell(\mathbf{x}(t), \boldsymbol\theta, t)\,dt .
   $$

    1. 扩展 :eqref:`eq_mdl-ode-adjoint` 的变分证明，表明伴随获得一个源项，$\dot{\mathbf{a}} = -(\partial\mathbf{f}/\partial\mathbf{x})^\top\mathbf{a} - \nabla_{\mathbf{x}}\ell$，其中 $\mathbf{a}(T) = \nabla\ell_T(\mathbf{x}(T))$，并且 $\partial\mathcal{L}/\partial\boldsymbol\theta = \int_0^T \big((\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a} + \nabla_{\boldsymbol\theta}\ell\big)\,dt$。
    1. :citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` 改为给状态附加一个坐标 $E$，满足 $\dot{E} = \ell$ 与 $E(0) = 0$，并把 $E(T)$ 加到终点损失上。把 :eqref:`eq_mdl-ode-adjoint` 用到扩展状态 $(\mathbf{x},E)$，并证明它再现 (a)。
    1. 对动能，$\ell = \|\mathbf{f}\|^2$。把 $\nabla_{\mathbf{x}}\ell$ 写成向量–雅可比积。伴随常微分方程的一步那时需要穿过 $\mathbf{f}$ 的多少次反向模式？
   :exlabel:`ex_mdl-odes-solvers-running-loss-adjoint`

1. [code] **向后重建轨迹。** ● 连续伴随可以通过从 $\mathbf{x}(T)$ 与 $\mathbf{a}(t)$ 一起向后积分 $\mathbf{x}(t)$，避免存储前向状态。:numref:`sec_mdl-adjoint-method` 发现，以速率 $\lambda$ 衰减的模态，于是把存储的 $\mathbf{x}(T)$ 中的误差 $\delta$ 放大到 $e^{\lambda T}\delta$。
    1. 设 $\mathbf R$ 是转过 $0.6$ 弧度的旋转，以及 $\mathbf C=\mathbf R\,\mathrm{diag}(-50,-1)\,\mathbf R^\top$。用 $2000$ 步 RK4（带 `rk4_step` 的 `solve`）把 $\dot{\mathbf{x}}=\mathbf C\mathbf{x}$ 从 $(1,1)$ 积分到时刻 $T$，然后从结果向后积分同样的时间，取负的时域。报告 $T=0.25$、$0.5$、$1$ 与 $2$ 的重建误差，并把它的增长与 $e^{50T}\delta$ 比较。哪个 $\delta$ 吻合？为什么它更接近 $10^{-17}$，而不是正文的 $10^{-16}$？*提示：$\mathbf{x}(T)$ 的坐标有多大？*
    1. 用 $\mathrm{diag}(-50,-1)$ 本身重复。从 $T=0.5$ 起，它重建起点远比 $\mathbf C$ 准确。为什么？
    1. 激活检查点（activation checkpointing）（:numref:`subsec_activation_checkpointing`）在轨迹每一段的起点存储状态。混合方案通过从段末的检查点向后积分，重建段内的状态。对 (a) 的矩阵 $\mathbf C$，使漂移 $e^{50T}\delta$（$\delta=10^{-16}$）保持在 $10^{-8}$ 以下的最长段时长是多少？
   :exlabel:`ex_mdl-odes-solvers-backward-reconstruction`

1. **残差步的对数行列式。** ●● 瞬时换元 :eqref:`eq_mdl-ode-instant-cov` 是无穷小步的极限。有限残差步 $F(\mathbf{x})=\mathbf{x}+\mathbf{g}(\mathbf{x})$ 需要它的精确对数行列式，正如 :citet:`Behrmann.Grathwohl.Chen.ea.2019` 的可逆残差网络。
    1. 设 $\mathbf{g}$ 以常数 $c<1$ 为 Lipschitz。对 $d=1$，:numref:`subsec_mdl-flow-order` 的一行论证（当 $hL<1$ 时 Euler 步递增）表明 $F$ 严格递增，因此单射。对一般的 $d$，把 $F(\mathbf{x})=\mathbf{y}$ 写成关于 $\mathbf{x}$ 的不动点方程，并像 Picard–Lindelöf 的证明那样用 Banach 不动点定理，证明 $F$ 是 $\mathbb{R}^d$ 的双射。不动点迭代收敛有多快？
    1. 证明 $\|\mathbf J_{\mathbf{g}}\|\le c$，其中 $\mathbf J_{\mathbf{g}}$ 是 $\mathbf{g}$ 的雅可比矩阵，并用 $\mathbf J_{\mathbf{g}}$ 的特征值证明

       $$
       \log\det(\mathbf{I} + \mathbf J_{\mathbf{g}})
       = \sum_{k=1}^\infty \frac{(-1)^{k+1}}{k}\operatorname{tr}\big(\mathbf J_{\mathbf{g}}^k\big).
       $$

    1. Euler 步有 $\mathbf{g}=h\mathbf{f}$ 与 $\mathbf J_{\mathbf{g}}=h\mathbf J$。把 $\log\det(\mathbf{I}+h\mathbf J)$ 与 :eqref:`eq_mdl-ode-cnf-likelihood` 每一步累积的项 $h\operatorname{tr}\mathbf J$ 比较。每一步的差有多大，在 $T/h$ 步上总共有多大？
    1. Hutchinson 估计器 :eqref:`eq_mdl-ode-hutchinson` 用 $\boldsymbol{\epsilon}^\top \mathbf J_{\mathbf{g}}^k\boldsymbol{\epsilon}$ 估计 $\operatorname{tr}(\mathbf J_{\mathbf{g}}^k)$。在 $K$ 项之后截断的级数，每个探针花费多少次向量–雅可比积？
   :exlabel:`ex_mdl-odes-solvers-residual-logdet`

1. [code] **Hutchinson 估计器的方差。** ● 估计器 :eqref:`eq_mdl-ode-hutchinson` 用单个探针 $\boldsymbol{\epsilon}$ 的 $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}$ 估计 $\operatorname{tr}\mathbf M$。设 $\mathbf S=(\mathbf M+\mathbf M^\top)/2$，因此 $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}=\boldsymbol{\epsilon}^\top \mathbf S\boldsymbol{\epsilon}$。
    1. 证明 $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}$ 的方差对高斯探针是 $2\|\mathbf S\|_F^2$，对 Rademacher 探针是 $2\sum_{i\neq j}S_{ij}^2$。对哪些矩阵，单个 Rademacher 探针是精确的？
    1. 从 Hutchinson 实验的权重与点，显式形成带拉力的场的雅可比矩阵 $\mathbf J=\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1-\mathbf{I}$（它是 $50\times50$）。评估两个方差，并把它们的平方根与实验打印的两个单探针标准差比较。每一种分布需要多少个探针，才能使标准误差为 $0.01$？
    1. 在连续正规化流里，$\mathbf M$ 是维数 $d$ 中的雅可比矩阵 $\partial\mathbf{f}/\partial\mathbf{x}$。假定所有元素大小可比。当对角元共享一个符号时，以及当它们的符号随机时，一个探针的相对标准误差 $\sqrt{\textrm{Var}}/|\operatorname{tr}\mathbf M|$ 如何随 $d$ 缩放？
    1. 训练中，小批量的 $B$ 个点每一个有自己的轨迹和自己的保持探针。平均对数似然的噪声如何依赖于 $B$？对哪些 $B$，它匹配一个点在 $N=100$ 步、新探针下的噪声？
   :exlabel:`ex_mdl-odes-solvers-hutchinson-variance`

1. [code] **离散伴随与连续伴随。** ●● 穿过求解器的反向传播对执行的程序求导，而对伴随常微分方程 :eqref:`eq_mdl-ode-adjoint` 应用求解器逼近精确流的梯度 :cite:`Kidger.2022`。对雅可比矩阵为 $\mathbf J(\mathbf{x})=\partial\mathbf{f}/\partial\mathbf{x}$、前向状态为 $\mathbf{x}_n$ 的自治场，逐步比较两个递归。
    1. 对前向 Euler，离散伴随 :eqref:`eq_mdl-ode-discrete-adjoint` 计算 $\mathbf{a}_n=(\mathbf{I}+h\mathbf J(\mathbf{x}_n))^\top\mathbf{a}_{n+1}$，而伴随常微分方程从 $t_{n+1}$ 回到 $t_n$ 的一步显式 Euler 计算 $\mathbf{a}_n=\mathbf{a}_{n+1}+h\mathbf J(\mathbf{x}_{n+1})^\top\mathbf{a}_{n+1}$。对光滑的 $\mathbf{f}$，给两个更新之差定界。对线性场二者重合，正文说那时对流梯度的间隙就是 Euler 自己的误差。对标量程序 $x_N=(1+h\theta)^Nx_0$ 把这一点说精确：证明递归算出正文找到的梯度 $T\,x_N^2/(1+h\theta)$，并且这等于 $T\,x(T)^2\big(1-h\theta(1+\theta T)\big)+O(h^2)$。
    1. 对一步 Heun $\mathbf{x}_{n+1}=\mathbf{x}_n+\tfrac{h}{2}\big[\mathbf{f}(\mathbf{x}_n)+\mathbf{f}(\mathbf{u}_n)\big]$，其中 $\mathbf{u}_n=\mathbf{x}_n+h\mathbf{f}(\mathbf{x}_n)$，求导以得到它的离散伴随递归。证明这个递归是伴随常微分方程从 $t_{n+1}$ 到 $t_n$ 的一步 Heun，其中 $\mathbf J(\mathbf{x}_{n+1})$ 被换成 $\mathbf J(\mathbf{u}_n)$。两个更新在 $h$ 的哪一阶上不同？
    1. 对线性场 $\mathbf{f}(\mathbf{x})=\mathbf A\mathbf{x}$，一步 RK4 把状态乘以 $R(h\mathbf A)$，其中 $R(z)=1+z+z^2/2+z^3/6+z^4/24$ 是 RK4 的稳定性函数（:numref:`sec_mdl-euler-runge-kutta`；那里的练习 :exref:`ex_mdl-odes-solvers-rotating-modes` 在虚轴上研究它）。证明 RK4 的离散伴随是伴随常微分方程的一步 RK4。
    1. 把 `loss_and_grad_unrolled` 的 Euler 步换成 RK4 步，并用中心有限差分而不是手写向后扫描，计算展开损失的梯度。对 $N=5$、$10$、$20$、$40$ 与 $80$ 步，测量它与连续伴随梯度 `g_cont` 的间隙。计算 `g_cont` 的梯形法则用 `n_quad = 2000` 个区间，只精确到约 $10^{-7}$，因此先把它细化。你测到哪个斜率？穿过阶为 $p$ 的求解器算出的梯度继承哪一阶？
   :exlabel:`ex_mdl-odes-solvers-re-derive-adjoint-equations`

1. [code] **Liouville 公式。** ●● 瞬时换元沿轨迹跟随密度。本练习通过流映射本身的雅可比矩阵 $\mathbf M(t)=D\Phi_t(\mathbf{x}_0)$，第二次证明它。
    1. 对 $\tfrac{d}{dt}\Phi_t(\mathbf{x}_0)=\mathbf{f}(\Phi_t(\mathbf{x}_0),t)$ 关于 $\mathbf{x}_0$ 求导，得到变分方程 $\dot{\mathbf M}=\mathbf J(\mathbf{x}(t),t)\,\mathbf M$，其中 $\mathbf M(0)=\mathbf{I}$。
    1. 对可逆的 $\mathbf M(t)$ 证明 Jacobi 公式 $\tfrac{d}{dt}\det \mathbf M=\operatorname{tr}(\mathbf M^{-1}\dot{\mathbf M})\det \mathbf M$。*提示：写 $\det \mathbf M(t+h)=\det \mathbf M(t)\,\det\big(\mathbf{I}+h\mathbf M^{-1}\dot{\mathbf M}+O(h^2)\big)$ 并用引理。*
    1. 得出结论 $\log|\det D\Phi_T(\mathbf{x}_0)|=\int_0^T\operatorname{tr}\mathbf J(\mathbf{x}(t),t)\,dt$，并从把离散换元 :eqref:`eq_mdl-ode-discrete-cov` 用到双射 $\Phi_T$ 上导出 :eqref:`eq_mdl-ode-cnf-likelihood`。对线性场，结果是公式 :eqref:`eq_mdl-ode-jacobi`。
    1. 在核对迹积分的单元格里（在 Hutchinson 实验重用其权重名字之前），与 :numref:`sec_mdl-continuous-normalizing-flows` 的 $8$ 单元 tanh 场一起，用 RK4 积分 $\dot{\mathbf M}=\mathbf J\mathbf M$，并把 $\log|\det \mathbf M(1)|$ 与该单元格打印的迹积分与对数行列式比较。
   :exlabel:`ex_mdl-neural-odes-liouville`

[Discussions](https://d2l.discourse.group/t/36868)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §38.3]{.kicker}

神经常微分方程、伴随灵敏度与连续流（Neural ODEs, Adjoint Sensitivity, and Continuous Flows）<br>**连续深度 ResNet · Pontryagin 伴随常微分方程 · Liouville 迹法则 · Hutchinson FFJORD**
:::
:::

::: {.slide title="离散归一化流为什么撞上 O(d³) 墙（Why Discrete Normalizing Flows Hit an O(d³) Wall）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
用最大似然训练可逆离散层 $\mathbf{g} : \mathbb{R}^d \to \mathbb{R}^d$，需要雅可比行列式：

$$\log p_{\text{out}}(\mathbf{g}(\mathbf{x})) = \log p_{\text{in}}(\mathbf{x}) - \log\left|\det \mathbf{J}_{\mathbf{g}}(\mathbf{x})\right|$$

- **$O(d^3)$ 行列式墙：** 对 $32 \times 32$ RGB 图像（$d = 3072$），$\det\mathbf{J}_{\mathbf{g}}$ 花费 $\approx 2 \times 10^{10}$ 次浮点运算/层，迫使采用三角/耦合限制。
- **连续时间出路：** 用 $\dot{\mathbf{x}} = \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ 替换离散层，把 $\log|\det\mathbf{J}|$ 变成**迹**积分 $-\int_0^T \operatorname{tr}(\mathbf{J})\,dt$，用 1 次向量–雅可比积无偏估计。
:::

::: {.col .fig}
@fig:ch38-dyn-cubic-det-vs-trace
:::
:::
:::

::: {.slide title="作为前向 Euler 离散化的残差网络（Residual Networks as Forward Euler Discretizations）"}
[从 ResNet 到常微分方程]{.kicker}

把残差块放在常微分方程的一步前向 Euler 旁边，揭示 ResNet 是步长为 $h = 1$ 的离散化动力系统：

::: {.cols .vc}
::: {.col}
- **离散残差块（$l = 0, \ldots, L-1$）：**
  $$\mathbf{x}_{l+1} = \mathbf{x}_l + \mathbf{f}_{\boldsymbol{\theta}_l}(\mathbf{x}_l)$$
- **前向 Euler 步（$t_n = nh$）：**
  $$\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}(\mathbf{x}_n, t_n)$$
- **步与流之间的定性缝：** 在 $\dot{x} = -x$ 上，精确流 $\Phi_t(x) = e^{-t}x$ 对每一个 $t \in \mathbb{R}$ 都是光滑双射，而取 $h = 1$ 的单步 Euler 把 $x \mapsto x - x = 0$，把整个 $\mathbb{R}$ 塌缩到原点。
:::

::: {.col .fig}
![](../img/mdl-dyn-resnet-as-euler.svg)
:::
:::
:::

::: {.slide title="神经常微分方程极限：四项收获与四项代价（The Neural ODE Limit: Four Gains and Four Catches）"}
[连续模型]{.kicker}

::: {.cols .vc}
::: {.col}
取连续极限 $\mathbf{x}(T) = \mathbf{x}_0 + \int_0^T \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}(t), t)\,dt$，用四项理论收获交换四项实际代价：

- **1. 双射流 $\Phi_T$** $\leftrightarrow$ 不相交路径保持一维次序。
- **2. 自适应测试时求解器** $\leftrightarrow$ 粗糙 Euler 训练拟合离散程序。
- **3. $O(1)$ 内存伴随常微分方程** $\leftrightarrow$ 向后状态积分把舍入放大 $e^{\lambda T}$。
- **4. 迹似然 $-\operatorname{tr}(\mathbf{J})$** $\leftrightarrow$ Hutchinson 探针加上蒙特卡洛方差。
:::

::: {.col .fig .big}
@fig:ch38-dyn-neural-ode-gains-catches
:::
:::
:::

::: {.slide title="代价 1：直线上的连续流保持次序（Catch 1: Continuous Flows on the Line Preserve Order）"}
[拓扑表达力]{.kicker}

因为 Lipschitz 常微分方程的轨迹不能在时空中相交，一维神经常微分方程严格弱于一步残差块：

::: {.cols .vc}
::: {.col}
- **$\mathbb{R}$ 上的严格单调：** 若 $x < y$，它们在 $\dot{z} = f(z, t)$ 下的轨迹永远不能相遇（从任何交叉向后应用 Picard–Lindelöf 唯一性），因此对所有 $T > 0$ 有 $\Phi_T(x) < \Phi_T(y)$。
- **反射 $x \mapsto -x$ 为何在一维失败：** 交换 $-1$ 与 $+1$ 颠倒次序。取 $f(x) = -2x$ 的离散残差步 $x + f(x)$ 实现 $x \mapsto -x$，因为 $hL = 2 > 1$ 跳过交叉。
- **二维增广修复：** 把 $x \mapsto (x, 0) \in \mathbb{R}^2$ 嵌入，并用 $\dot{\mathbf{x}} = \pi\mathbf{K}\mathbf{x}$ 旋转，得到 $\Phi_1 = e^{\pi\mathbf{K}} = -\mathbf{I}$，沿不相交半圆把 $(x, 0) \to (-x, 0)$。
:::

::: {.col .fig}
![](../img/mdl-dyn-flow-order.svg)
:::
:::
:::

::: {.slide title="先离散再优化：通过求解器训练（Discretize-Then-Optimize: Training Through a Solver）"}
[训练设置]{.kicker}

要把单位圆上的 $64$ 个点映到中心在 $(1.5, 0)$、半轴为 $(1.2, 0.4)$ 的椭圆，我们通过对 **Euler** 或 **RK4** 的 $N = 10$ 个展开步（$h = 0.1$）直接反向传播，训练一个 32 单元的 `tanh` 网络：

@!odes-solvers-neural-ode-train

::: {.d2l-note}
按它们训练所用的 10 步目标评判，两次运行都把终点均方误差从 $O(1)$ 降到 $10^{-5}$ 以下。
:::
:::

::: {.slide title="代价 2：我们学到的是连续流还是程序？（Catch 2: Did We Learn a Continuous Flow or a Program?）"}
[测试时细化]{.kicker}

若我们在更细的步数（$N = 100$ 与 $N = 1000$，保持 $Nh = 1$）评估训练出的向量场，以接近它们真正的连续时间一流动，或检验前向–后向往返可逆性，会发生什么？

@!mdl-neural-odes-training-through-the-solver-1

- **Euler 训练了一个 10 步程序：** 细化步长使 Euler 训练的网络*变差*（误差从 $9 \times 10^{-4}$ 跳到 $2 \times 10^{-2}$），因为它的权重补偿了粗糙的 $h = 0.1$ 截断误差。
- **RK4 训练了一条真正的流：** 因为十步 RK4 已经精确到工作精度，它的终点误差在所有步数 $N \in \{10, 100, 1000\}$ 上保持同一值（约 $10^{-3}$）。
- **离散往返误差：** 先走 $N$ 步前向 Euler、再走 $N$ 步后向 Euler，以 $O(h) = O(1/N)$ 错过 $\mathbf{x}_0$（$5.5 \times 10^{-2} \to 5.5 \times 10^{-4}$）。
:::

::: {.slide title="训练连续向量场的三种范式（Three Paradigms for Training Continuous Vector Fields）"}
[计算权衡]{.kicker}

::: {.cols .vc}
::: {.col}
- **展开的前向 Euler（$N = 10$）：** 花费 $10$ 次前向 $+ 10$ 次反向评估与 $O(N)$ 内存，但拟合粗糙的 10 步离散化（测试时细化 $N$ 会增大误差）。
- **展开的经典 RK4（$N = 10$）：** 花费 $40$ 次前向 $+ 40$ 次反向评估，在所有测试时求解器上以 $O(h^4)$ 匹配真正的连续流。
- **得分匹配与流匹配（§§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}）：** 直接对闭式目标回归，**1 次前向 + 1 次反向评估**与 $O(1)$ 内存，训练循环里没有常微分方程求解器。
:::

::: {.col .fig .big}
@fig:ch38-dyn-three-training-paradigms
:::
:::
:::

::: {.slide title="连续反向传播：伴随状态 a(t)（Continuous Backpropagation: The Adjoint State a(t)）"}
[伴随方法]{.kicker}

在离散网络里，反向模式自动微分把灵敏度 $\mathbf{a}_l = \frac{\partial\mathcal{L}}{\partial\mathbf{x}_l}$ 从层 $l+1$ 传到层 $l$。在连续时间里，我们在每一时刻 $t \in [0, T]$ 跟踪**伴随状态**：

$$\mathbf{a}(t) = \frac{\partial\mathcal{L}}{\partial\mathbf{x}(t)} \in \mathbb{R}^d, \qquad \text{with terminal condition } \mathbf{a}(T) = \nabla_{\mathbf{x}}\ell(\mathbf{x}(T))$$

- **算出的标量情形（$\dot{x} = \theta x$，$x(0) = x_0$，$\mathcal{L} = \frac{1}{2}x(T)^2$）：**
  - **直接求导：** 由于 $x(T) = e^{\theta T}x_0$，$\frac{\partial\mathcal{L}}{\partial\theta} = x(T)\frac{\partial x(T)}{\partial\theta} = T\,x(T)^2$（在 $\theta = T = x_0 = 1$ 时 $= e^2 \approx 7.389$）。
  - **伴随视角：** 时刻 $t$ 的状态扰动 $\delta x(t)$ 被剩余的流 $e^{\theta(T-t)}$ 在时刻 $T$ 放大，因此 $a(t) = e^{\theta(T-t)}x(T)$，它满足向后常微分方程 $\dot{a}(t) = -\theta a(t)$。
:::

::: {.slide title="标量伴随几何：常数乘积 a(t)x(t)（Scalar Adjoint Geometry: Constant Product a(t)x(t)）"}
[伴随几何]{.kicker}

参数扰动 $\delta\theta$ 在时刻 $t$ 把速度轻推 $\frac{\partial f}{\partial\theta}\delta\theta = x(t)\delta\theta$，而伴随 $a(t)$ 把那次轻推转换成它对 $\mathcal{L}$ 的最终影响：

::: {.cols .vc}
::: {.col}
- **前向状态增长：** $x(t) = e^{\theta t}x_0$ 从 $t = 0$ 到 $T$ 指数增长。
- **后向伴随衰减：** $a(t) = e^{\theta(T-t)}x(T)$ 从 $T$ 到 $0$ 向后增长（从左到右读时收缩）。
- **乘积中的精确相消：**
  $$\frac{\partial\mathcal{L}}{\partial\theta} = \int_0^T a(t)\,\frac{\partial f}{\partial\theta}(x(t), \theta)\,dt = \int_0^T x(T)^2\,dt = T\,x(T)^2$$
:::

::: {.col .fig}
![](../img/mdl-dyn-adjoint-timeline.svg)
:::
:::
:::

::: {.slide title="Pontryagin 连续伴随方程（Pontryagin's Continuous Adjoint Equations）"}
[一般定理]{.kicker}

::: {.cols .vc}
::: {.col}
对 $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)$ 与终点损失 $\mathcal{L} = \ell(\mathbf{x}(T))$，伴随 $\mathbf{a}(t) = \frac{\partial\mathcal{L}}{\partial\mathbf{x}(t)}$ 与参数梯度从 $\mathbf{a}(T) = \nabla\ell(\mathbf{x}(T))$ 沿时间向后求解：

$$\dot{\mathbf{a}}(t) = -\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right)^{\!\top}\mathbf{a}(t), \qquad \frac{\partial\mathcal{L}}{\partial\boldsymbol{\theta}} = \int_0^T \left(\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\right)^{\!\top}\mathbf{a}(t)\,dt$$

- **每步一次向量–雅可比积：** 两个乘积都是以 $\mathbf{a}(t)$ 为种子的标准反向模式向量–雅可比积，从不形成 $d \times d$ 雅可比矩阵。
:::

::: {.col .fig}
@fig:ch38-dyn-pontryagin-adjoint-vjp
:::
:::
:::

::: {.slide title="连续伴随方程的变分证明（Variational Proof of the Continuous Adjoint Equations）"}
[推导]{.kicker}

为什么向后伴随常微分方程里出现负号与转置雅可比矩阵 $-(\frac{\partial\mathbf{f}}{\partial\mathbf{x}})^\top$？

1. **线性化参数扰动（$\delta\boldsymbol{\theta}$）：** 对 $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)$ 求导，表明轨迹扰动 $\delta\mathbf{x}(t)$ 如何从 $\delta\mathbf{x}(0) = \mathbf{0}$ 演化：
   $$\delta\dot{\mathbf{x}}(t) = \frac{\partial\mathbf{f}}{\partial\mathbf{x}}\,\delta\mathbf{x}(t) + \frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\,\delta\boldsymbol{\theta}$$
2. **对配对 $\mathbf{a}(t)^\top\delta\mathbf{x}(t)$ 求导：** 由乘积法则，选择 $\dot{\mathbf{a}} = -(\frac{\partial\mathbf{f}}{\partial\mathbf{x}})^\top\mathbf{a}$ 使状态耦合项恒等相消：
   $$\frac{d}{dt}\left(\mathbf{a}^\top\delta\mathbf{x}\right) = \dot{\mathbf{a}}^\top\delta\mathbf{x} + \mathbf{a}^\top\delta\dot{\mathbf{x}} = -\mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\delta\mathbf{x} + \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\delta\mathbf{x} + \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\delta\boldsymbol{\theta} = \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\delta\boldsymbol{\theta}$$
3. **从 $0$ 积到 $T$：** 用 $\delta\mathbf{x}(0) = \mathbf{0}$ 与 $\mathbf{a}(T)^\top\delta\mathbf{x}(T) = \delta\mathcal{L}$，得到 $\delta\mathcal{L} = \left(\int_0^T \mathbf{a}(t)^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\,dt\right)\delta\boldsymbol{\theta}$。
:::

::: {.slide title="先离散再优化对先优化再离散（Discretize-Then-Optimize vs. Optimize-Then-Discretize）"}
[离散伴随对连续伴随]{.kicker}

::: {.cols .vc}
::: {.col}
- **先离散再优化（反向传播）：** 通过 $\mathbf{a}_n = (\mathbf{I} + h\mathbf{J}(\mathbf{x}_n))^\top\mathbf{a}_{n+1}$ 精确对 $N$ 步 Euler 程序求导（每隔 $\sqrt{N}$ 步一个检查点，大约持有 $2\sqrt{N}$ 个状态）。
- **先优化再离散（连续伴随）：** 向后积分 $\dot{\mathbf{a}} = -\mathbf{J}^\top\mathbf{a}$；若在没有检查点的情况下向后重新积分 $\mathbf{x}(t)$，收缩模态 $\lambda = 50$ 把 `fp64` 舍入放大 $e^{50T} \approx 5 \times 10^{21}$。
:::

::: {.col .fig .big}
@fig:ch38-dyn-discrete-vs-cont-adjoint
:::
:::
:::

::: {.slide title="在二维测量离散伴随与连续伴随（Measuring Discrete vs. Continuous Adjoints in 2D）"}
[数值核对]{.kicker}

在平面螺旋 $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$、损失 $\mathcal{L} = \frac{1}{2}\|\mathbf{x}(T)\|^2$、$T = 2$ 上，连续伴随积分是 $\frac{\partial\mathcal{L}}{\partial\mathbf{A}} = \int_0^T \mathbf{a}(t)\mathbf{x}(t)^\top\,dt$：

@!mdl-neural-odes-backpropagation-as-the-discrete-adjoint-1
:::

::: {.slide title="代价 3：向后积分把漂移放大 e^(λT)（Catch 3: Backward Integration Amplifies Drift by e^(λT)）"}
[内存对数值漂移]{.kicker}

在向后伴随传播中评估雅可比矩阵 $\mathbf{J}(\mathbf{x}(t))$ 需要前向状态 $\mathbf{x}(t)$。若我们丢掉前向带，并在 $O(1)$ 内存里从 $\mathbf{x}(T)$ 向后重新积分 $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, t)$，会出什么问题？

- **前向收缩 = 后向爆炸：** 稳定的前向模态 $\dot{x} = -\lambda x$（$\lambda > 0$）在从 $T$ 积到 $0$ 时变成不稳定的后向模态 $\dot{x} = +\lambda x$。
- **Float64 舍入的灾难性放大：** 在刚性模态 $\lambda = 50$ 上，存储的终点状态 $\mathbf{x}(T)$ 中大小为 $\delta \approx 10^{-16}$ 的 `float64` 舍入增长到 $e^{50T}\delta$：
  - 在 $T = 0.25$：漂移是 $e^{12.5} \cdot 10^{-16} \approx 2.7 \times 10^{-11}$。
  - 在 $T = 1.00$：漂移是 $e^{50} \cdot 10^{-16} \approx 5 \times 10^{5}$（完全毁掉轨迹与梯度）。

::: {.d2l-note .rule}
**系统最佳实践：** 使用**先离散再优化**（穿过求解器的反向传播），每隔 $\sqrt{N}$ 步做**激活检查点**——对 $N = 1000$ 只存储 $2\sqrt{N} \approx 63$ 个状态，并沿时间*向前*重算各段，使任何模态都从不逆着它的稳定方向被积分。
:::
:::

::: {.slide title="Liouville 方程：瞬时换元（Liouville's Equation: Instantaneous Change of Variables）"}
[连续正规化流]{.kicker}

::: {.cols .vc}
::: {.col}
在短步 $h$ 上，流雅可比矩阵 $\mathbf{I} + h\mathbf{J} + o(h)$ 满足 $\det(\mathbf{I} + h\mathbf{J}) = 1 + h\operatorname{tr}(\mathbf{J}) + O(h^2)$。取 $h \to 0$ 得到 **Liouville 迹法则**：

$$\frac{d}{dt}\log p_t(\mathbf{x}(t)) = -\operatorname{tr}\!\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}(\mathbf{x}(t), t)\right) = -\nabla \cdot \mathbf{f}(\mathbf{x}(t), t)$$

- **零个 $O(d^3)$ 行列式：** 只用一阶迹沿轨迹积分对数密度。
:::

::: {.col .fig}
@fig:ch38-dyn-liouville-near-identity
:::
:::
:::

::: {.slide title="作为体积收缩与密度改变的散度（Divergence as Volume Contraction and Density Change）"}
[几何直观]{.kicker}

从 $0$ 到 $T$ 积分 $-\operatorname{tr}(\mathbf{J})$，用单个路径积分替换 $O(d^3)$ 层对数行列式之和：

$$\log p_T(\mathbf{x}(T)) = \log p_0(\mathbf{x}(0)) - \int_0^T \operatorname{tr}\!\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}(\mathbf{x}(t), t)\right)dt$$

![](../img/mdl-dyn-divergence-volume.svg)

- **线性特例（Jacobi 公式）：** 对 $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$，$\det(e^{\mathbf{A}t}) = e^{t\operatorname{tr}\mathbf{A}}$。在收缩螺旋上（$\operatorname{tr}\mathbf{A} = -0.5 - 0.5 = -1$），圆盘面积在 $t = 1.2$ 收缩 $e^{-1.2} \approx 0.30$，而沿每一条轨迹的密度上升 $e^{+1.2} \approx 3.32$。
:::

::: {.slide title="沿非线性流核对迹积分（Verifying the Trace Integral Along a Nonlinear Flow）"}
[数值核对]{.kicker}

在非线性 8 单元 `tanh` 向量场 $\mathbf{f}(\mathbf{x}) = \mathbf{W}_2\tanh(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1)$ 上，散度 $\operatorname{tr}\mathbf{J}(\mathbf{x})$ 沿轨迹连续变化，然而它的 RK4 时间积分与有限差分对数行列式 $\log|\det D\Phi_1(\mathbf{x}_0)|$ 吻合到 8 位：

@!mdl-neural-odes-checking-the-trace-integral-1
:::

::: {.slide title="Hutchinson 迹估计器与 FFJORD（Hutchinson's Trace Estimator and FFJORD）"}
[随机迹估计]{.kicker}

::: {.cols .vc}
::: {.col}
对任何满足 $\mathbb{E}[\boldsymbol{\epsilon}\boldsymbol{\epsilon}^\top] = \mathbf{I}$ 的各向同性探针 $\boldsymbol{\epsilon}$，**Hutchinson 估计器**用**一次**反向模式向量–雅可比积计算 $\operatorname{tr}(\mathbf{J})$：

$$\mathbb{E}\!\left[\boldsymbol{\epsilon}^\top \mathbf{J} \boldsymbol{\epsilon}\right] = \operatorname{tr}\!\left(\mathbf{J}\,\mathbb{E}[\boldsymbol{\epsilon}\boldsymbol{\epsilon}^\top]\right) = \operatorname{tr}(\mathbf{J})$$

- **Rademacher（$\epsilon_i \in \{\pm 1\}$）胜过高斯：** 因为 $\epsilon_i^2 \equiv 1$ 是确定性的，Rademacher 探针有**零对角方差**（$2\sum_{i \neq j} S_{ij}^2$ 对高斯的 $2\sum_{i,j} S_{ij}^2$）。
:::

::: {.col .fig}
@fig:ch38-dyn-hutchinson-rademacher
:::
:::
:::

::: {.slide title="在 d = 50 上对 Rademacher 与高斯探针做基准（Benchmarking Rademacher vs. Gaussian Probes in d = 50）"}
[估计器方差]{.kicker}

在 $d = 50$ 维的 $\mathbf{f}(\mathbf{x}) = \mathbf{W}_2\tanh(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1) - \mathbf{x}$ 上，$-\mathbf{x}$ 拉力给每一个对角元 $J_{ii}$ 贡献 $-1$（$\operatorname{tr}\mathbf{J} \approx -50$）。因为对 Rademacher 探针 $\boldsymbol{\epsilon}^\top\boldsymbol{\epsilon} = d = 50$ 是确定性的，它们避开高斯探针 $2\sum_i J_{ii}^2 \approx 100$ 的对角方差惩罚：

@!mdl-neural-odes-the-hutchinson-trace-estimator-2
:::

::: {.slide title="代价 4：路径上的保持探针对新探针（Catch 4: Held Probes vs. Fresh Probes on a Path）"}
[FFJORD 设计权衡]{.kicker}

在 $N$ 个求解器步上积分 $\int_0^T \boldsymbol{\epsilon}^\top\mathbf{J}(\mathbf{x}(t))\boldsymbol{\epsilon}\,dt$ 时，我们应当对整条轨迹保持一个探针 $\boldsymbol{\epsilon}$ 固定，还是每一步抽一个新的 $\boldsymbol{\epsilon}_n$？

@!mdl-neural-odes-the-hutchinson-trace-estimator-3

- **新探针（$\text{SD} \propto 1/\sqrt{N}$）：** 独立的步误差被平均掉（标准差从 $N=10$ 的 $1.7$ 降到 $N=1000$ 的 $0.17$），但把白噪声注入常微分方程右边，破坏自适应步长控制器。
- **保持探针（FFJORD 标准）：** 保持 $\boldsymbol{\epsilon}$ 固定，使增广常微分方程对 RK45 与伴随反向传播保持确定性与光滑，而小批量随机梯度下降在例子与训练迭代上平均掉 $O(1)$ 的探针方差。
:::

::: {.slide title="可逆残差块对连续流（Invertible Residual Blocks vs. Continuous Flows）"}
[离散收缩级数]{.kicker}

若我们保留离散残差步 $F(\mathbf{x}) = \mathbf{x} + \mathbf{g}(\mathbf{x})$，而不取 $h \to 0$ 的连续极限，会怎样？

- **Banach 收缩可逆性（$c < 1$）：** 若 $\mathbf{g}$ 有 Lipschitz 常数 $c = \|\mathbf{J}_{\mathbf{g}}\|_2 < 1$（谱归一化），则 $\mathbf{x} = \mathbf{y} - \mathbf{g}(\mathbf{x})$ 是压缩映射，使 $F$ 成为全局双射，其逆由不动点迭代以几何速率 $c^k$ 算出。
- **幂级数对数行列式（i-ResNet）：** 当 $\|\mathbf{J}_{\mathbf{g}}\|_2 \le c < 1$ 时，在 $\mathbf{J}_{\mathbf{g}}$ 的特征值里展开 $\log(1 + \lambda_i)$，把离散对数行列式表示为无穷迹级数：
  $$\log\det(\mathbf{I} + \mathbf{J}_{\mathbf{g}}) = \sum_{k=1}^\infty \frac{(-1)^{k+1}}{k}\operatorname{tr}\!\left(\mathbf{J}_{\mathbf{g}}^k\right)$$
- **连续流为何胜出：** 离散可逆 ResNet 必须限制 $\|\mathbf{J}_{\mathbf{g}}\|_2 < 1$，并为截断幂级数每层支付 $K$ 次顺序向量–雅可比积，而连续正规化流**只需要 $k = 1$ 的线性迹项** $h\operatorname{tr}(\mathbf{J})$，没有 Lipschitz 上限。
:::

::: {.slide title="运行代价伴随与动能正则化（Running-Cost Adjoints and Kinetic Energy Regularization）"}
[扩展伴随常微分方程]{.kicker}

实践中，连续正规化流常常用运行积分惩罚 $\mathcal{L} = \ell_T(\mathbf{x}(T)) + \int_0^T \ell(\mathbf{x}(t), \boldsymbol{\theta}, t)\,dt$ 增广终点损失 $\ell_T(\mathbf{x}(T))$，以鼓励直的、不刚性的轨迹：

- **带运行源项的伴随常微分方程：** 扩展变分证明，把 $-\nabla_{\mathbf{x}}\ell(\mathbf{x}(t), \boldsymbol{\theta}, t)$ 作为沿向后传播注入灵敏度的连续源：
  $$\dot{\mathbf{a}}(t) = -\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right)^{\!\top}\mathbf{a}(t) - \nabla_{\mathbf{x}}\ell(\mathbf{x}(t), \boldsymbol{\theta}, t), \qquad \mathbf{a}(T) = \nabla\ell_T(\mathbf{x}(T))$$
- **动能与雅可比 Frobenius 正则化（RNODE）：** 惩罚 $\ell(\mathbf{x}, \boldsymbol{\theta}, t) = \|\mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)\|^2 + \lambda\|\mathbf{J}(\mathbf{x}, t)\|_F^2$，防止弯曲、刚性的轨迹，并把自适应求解器评估削减若干数量级。
:::

::: {.slide title="概念检查：表达力、伴随与密度（Concept Check: Expressivity, Adjoints, and Densities）"}
[概念检查]{.kicker}

检验你对神经常微分方程与连续正规化流的掌握：

1. **一维流障碍：** 为什么一层残差块 $x \mapsto x - 3x = -2x$ 能翻转实直线的定向，而 $\mathbb{R}$ 上没有任何 Lipschitz 神经常微分方程 $\dot{x} = f(x, t)$ 能把 $(-1, 1) \mapsto (2, -2)$？
2. **检查点对向后积分：** 在 $T = 1$、有快速衰减模态 $\lambda = 50$ 的系统上，为什么激活检查点保持稳定，而向后状态重新积分丢失 `float64` 精度的全部 16 位？
3. **迹估计器选择：** 对对角雅可比矩阵 $\mathbf{J} = \mathrm{diag}(c_1, \ldots, c_d)$，单个 **Rademacher** Hutchinson 探针 $\boldsymbol{\epsilon}^\top\mathbf{J}\boldsymbol{\epsilon}$ 的方差是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 在一维里，$-1$ 与 $+1$ 的连续轨迹必须在某个中间时刻 $s \in (0, T)$ 相交才能颠倒次序，违反 Picard–Lindelöf 唯一性。满足 $hL = 3 > 1$ 的离散步一步跳过原点。
2. 检查点沿前向传播保存状态，并且只沿时间**向前**重算短段（$e^{-50\Delta t}$ 收缩误差），从不向后积分，那里 $e^{+50T} \approx 5 \times 10^{21}$ 会炸掉舍入误差。
3. **零。** 对对角矩阵，对所有 $i \ne j$ 有 $S_{ij} = 0$，并且 $\sum_i \epsilon_i^2 c_i = \sum_i (\pm 1)^2 c_i = \sum_i c_i = \operatorname{tr}(\mathbf{J})$ 在单个 Rademacher 探针下精确。
:::
:::

::: {.slide title="小结：神经常微分方程、伴随与连续流（Summary: Neural ODEs, Adjoints, and Continuous Flows）"}
[要点]{.kicker}

| 成分 | 连续方程 | 计算代价与实际权衡 |
| :--- | :--- | :--- |
| **神经常微分方程前向映射** | $\mathbf{x}(T) = \mathbf{x}_0 + \int_0^T \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}(t), t)\,dt$ | 双射映射 $\Phi_T$；需要精确求解器（RK4）或直接回归才能学到真正的流 |
| **连续伴随常微分方程** | $\dot{\mathbf{a}}(t) = -\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right)^\top\mathbf{a}(t)$, $\mathbf{a}(T) = \nabla\ell(\mathbf{x}(T))$ | 每步 1 次向量–雅可比积向后传播灵敏度；用前向检查点避免 $e^{\lambda T}$ 漂移 |
| **参数梯度** | $\frac{\partial\mathcal{L}}{\partial\boldsymbol{\theta}} = \int_0^T \left(\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\right)^\top\mathbf{a}(t)\,dt$ | 穿过 Euler 的反向传播对离散程序精确，并与流梯度相差 $O(h)$ |
| **瞬时对数密度** | $\frac{d}{dt}\log p_t(\mathbf{x}(t)) = -\operatorname{tr}\!\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right) = -\nabla\cdot\mathbf{f}$ | 用迹的一维路径积分替换 $O(d^3)$ 离散雅可比行列式 |
| **Hutchinson 迹（FFJORD）** | $\operatorname{tr}(\mathbf{J}) = \mathbb{E}\!\left[\boldsymbol{\epsilon}^\top\mathbf{J}\boldsymbol{\epsilon}\right]$（$\epsilon_i \in \{\pm 1\}$） | 每步 1 次向量–雅可比积的无偏迹；Rademacher 探针消去对角方差 |
:::
