```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 可复现性与检查（Reproducibility and Inspection）
:label:`sec_repro`

假设你在一段训练（training）脚本里改了一行，Fashion-MNIST 上的验证准确率（accuracy）就上升了 0.3 个百分点。在庆祝之前，你需要知道*没有改动*的脚本自己跑两次，会有多大起伏。在 :numref:`subsec_seed_spread` 里，我们把 softmax 回归（softmax regression）跑五次，彼此只差随机种子（seed），就看到最终准确率仅仅因为不同的初始权重（weight）和批量（batch）打乱，就跨过一到四个百分点，把 0.3 个点的收益完全淹没。

调试一次崩溃的训练，是镜像的另一面：如果损失（loss）在训练数小时之后爆成 NaN，我们希望复现通向崩溃的那一串确切步骤，再探进正在运行的网络，定位是哪一层（layer）发出了第一个非有限值。

本节把两半合在一起处理。首先，我们通过控制伪随机数生成器（pseudorandom number generator, PRNG）来让运行可重复：全局随机种子、私有的生成器对象（generator object），以及多工作进程（worker）的数据加载器（data loader）。然后处理更棘手的图形处理器（graphics processing unit, GPU）上的皱褶：并行原子归约（atomic reduction）之下，浮点（floating point）加法的非结合性（non-associativity）。其次，我们用*钩子*（hook）（以及各框架的等价物）检查活着的模型（model），而不改它们的代码，用来记录激活（activation）的尺度、抓住第一个 NaN 层，并监视梯度（gradient）的范数（norm）。两半互相加强：只有当两次运行之间没有别的东西改变时，内部诊断才能在两个代码版本之间比较。第一遍可以略读生成器对象和数据加载器工作进程那两小节，等你的数据流水线开始做随机的数据增广（data augmentation）时再回来。

```{.python .input #reproducibility-inspection-reproducibility-and-inspection}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #reproducibility-inspection-reproducibility-and-inspection}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #reproducibility-inspection-reproducibility-and-inspection}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #reproducibility-inspection-reproducibility-and-inspection}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #reproducibility-inspection-reproducibility-and-inspection-1}
%%tab mxnet, tensorflow
import random
```

```{.python .input #reproducibility-inspection-reproducibility-and-inspection-1}
%%tab pytorch
from torch.utils.data import DataLoader, Dataset
```

## 随机种子与随机数生成器（Seeds and Random Number Generators）
:label:`subsec_seeds_randomness`

随机性渗进训练流水线的地方，比大多数实践者意识到的要多得多：权重初始化（initialization）（:numref:`sec_init_param`）、每一步的暂退法（dropout）掩码（mask）、一轮（epoch）又一轮的小批量（minibatch）打乱、随机的数据增广（裁剪、翻转、颜色抖动），以及并行的数据加载器工作进程。每一个随机数都来自一个*伪随机数生成器*，这是一种确定性（deterministic）算法，它的整条序列由初始*随机种子*决定。因此，把流水线碰到的每一个生成器都种上种子，就锁死了每一次随机抽取。

### 全局随机种子（Global Seeds）

深度学习（deep learning）框架要么从一个共享的全局生成器里取随机数，要么要求把生成器状态作为参数显式传入。下面我们在一个五步的小训练循环上演示播种：权重和合成输入都来自同一个播过种的源。

:begin_tab:`mxnet`
`mnp.random.seed(k)` 为框架的全局 CPU 与图形处理器生成器播种（注意：若用到 Python 的 `random` 和 NumPy 的 `np.random`，必须另行播种）。
:end_tab:

:begin_tab:`pytorch`
`torch.manual_seed(k)` 为框架的全局 CPU 与图形处理器生成器播种（注意：若用到 Python 的 `random` 和 NumPy 的 `np.random`，必须另行播种）。
:end_tab:

:begin_tab:`tensorflow`
`tf.keras.utils.set_random_seed(k)` 一次调用就为 Python 的 `random`、NumPy 的全局随机数生成器，以及 TensorFlow 的全局随机数生成器播种。
:end_tab:

:begin_tab:`jax`
JAX 没有全局随机数生成器：每个随机函数都接受一个显式的*键*（key）（`jax.random.key(seed)`），再经由 `jax.random.split` 派生出相互独立的流。
:end_tab:
```{.python .input #reproducibility-inspection-seeds-and-randomness}
%%tab mxnet
def train_once(seed):
    mnp.random.seed(seed)  # seeds the generator on every device
    net = nn.Sequential()
    net.add(nn.Dense(32, activation='relu'), nn.Dense(1))
    net.initialize()
    trainer = gluon.Trainer(net.collect_params(),
                            'sgd', {'learning_rate': 0.1})
    X = mnp.random.normal(0, 1, (128, 20))
    y = mnp.random.normal(0, 1, (128, 1))
    for _ in range(5):
        with autograd.record():
            loss = ((net(X) - y) ** 2).mean()
        loss.backward()
        trainer.step(1)  # the loss is already a mean
    return loss.item(), net[0].weight.data().copy()

loss_a, w_a = train_once(seed=0)
loss_b, w_b = train_once(seed=0)
loss_c, _ = train_once(seed=1)
print('same seed, identical loss and weights:',
      loss_a == loss_b, bool((w_a == w_b).all()))
print('different seed:', loss_a, 'vs', loss_c)
```

```{.python .input #reproducibility-inspection-seeds-and-randomness}
%%tab pytorch
def train_once(seed):
    torch.manual_seed(seed)  # seeds the CPU and every GPU
    net = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 1))
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    X, y = torch.randn(128, 20), torch.randn(128, 1)
    for _ in range(5):
        opt.zero_grad()
        loss = ((net(X) - y) ** 2).mean()
        loss.backward()
        opt.step()
    return loss.item(), net[0].weight.detach().clone()

loss_a, w_a = train_once(seed=0)
loss_b, w_b = train_once(seed=0)
loss_c, _ = train_once(seed=1)
print('same seed, identical loss and weights:',
      loss_a == loss_b, torch.equal(w_a, w_b))
print('different seed:', loss_a, 'vs', loss_c)
```

```{.python .input #reproducibility-inspection-seeds-and-randomness}
%%tab tensorflow
def train_once(seed):
    tf.keras.utils.set_random_seed(seed)  # seeds Python, NumPy, and TF
    with tf.device('/CPU:0'):  # see Deterministic Arithmetic below
        net = tf.keras.Sequential([
            tf.keras.layers.Dense(32, activation='relu'),
            tf.keras.layers.Dense(1)])
        opt = tf.keras.optimizers.SGD(learning_rate=0.1)
        X, y = tf.random.normal((128, 20)), tf.random.normal((128, 1))
        for _ in range(5):
            with tf.GradientTape() as tape:
                loss = tf.reduce_mean((net(X) - y) ** 2)
            grads = tape.gradient(loss, net.trainable_variables)
            opt.apply_gradients(zip(grads, net.trainable_variables))
        return float(loss), tf.identity(net.layers[0].kernel)

loss_a, w_a = train_once(seed=0)
loss_b, w_b = train_once(seed=0)
loss_c, _ = train_once(seed=1)
print('same seed, identical loss and weights:',
      loss_a == loss_b, bool(tf.reduce_all(w_a == w_b)))
print('different seed:', loss_a, 'vs', loss_c)
```

```{.python .input #reproducibility-inspection-seeds-and-randomness}
%%tab jax
def train_once(seed):
    key_init, key_X, key_y = jax.random.split(jax.random.key(seed), 3)
    rngs = nnx.Rngs(key_init)
    net = nnx.Sequential(nnx.Linear(20, 32, rngs=rngs),
                         nnx.relu,
                         nnx.Linear(32, 1, rngs=rngs))
    X = jax.random.normal(key_X, (128, 20))
    y = jax.random.normal(key_y, (128, 1))
    optimizer = nnx.Optimizer(net, optax.sgd(0.1), wrt=nnx.Param)
    loss_fn = lambda model: ((model(X) - y) ** 2).mean()
    for _ in range(5):
        loss, grads = nnx.value_and_grad(loss_fn)(net)
        optimizer.update(net, grads)
    return loss, net.layers[0].kernel[...]

loss_a, w_a = train_once(seed=0)
loss_b, w_b = train_once(seed=0)
loss_c, _ = train_once(seed=1)
print('same seed, identical loss and weights:',
      bool(loss_a == loss_b), bool(jnp.array_equal(w_a, w_b)))
print('different seed:', loss_a, 'vs', loss_c)
```

两次 `seed=0` 的运行*逐位*一致（每一个权重和最终损失都相同），因为相同的初始权重、相同的数据和确定性的算术会产生相同的梯度（运算顺序我们在 :numref:`subsec_deterministic_arithmetic` 里考察）。把随机种子改成 `1`，轨迹和损失就不同了。

:begin_tab:`tensorflow`
我们把 TensorFlow 的这次运行放在 CPU 上。在图形处理器上，同样播过种的代码会给出相等的损失，但在某些运行里，权重的最低几位并不相同。
:end_tab:

### 生成器对象（Generator Objects）

依赖单一的全局伪随机数生成器，会把每一个从它抽取的代码片段耦在一起：调试时多加一层，或者临时打印一个随机数，都会挪动下游的整条流，一下子悄悄改掉训练与验证的划分、权重初始化，以及暂退法掩码。一个私有的*生成器对象*把一条流隔离在它自己的随机种子后面，于是别处无关的抽取永远扰动不了它。

:begin_tab:`mxnet`
因为 MXNet 没有私有的生成器对象，我们在必须保持固定的抽取之前重新播种：
:end_tab:

:begin_tab:`pytorch`
`torch.Generator().manual_seed(42)` 创建一条孤立的伪随机数流，不受全局抽取的影响：
:end_tab:

:begin_tab:`tensorflow`
`tf.random.Generator.from_seed(42)` 创建一条孤立的伪随机数流，不受全局抽取的影响：
:end_tab:

:begin_tab:`jax`
每一个 JAX 键本来就是一个无状态、相互孤立的值——用 `key_other` 做的抽取永远不影响 `key_split`：
:end_tab:
```{.python .input #reproducibility-inspection-generator-objects}
%%tab mxnet
mnp.random.seed(42)
split = mnp.arange(10)
mnp.random.shuffle(split)  # mnp has no permutation; shuffle in place
_ = mnp.random.normal(0, 1, (1000,))  # unrelated draws from the same stream
mnp.random.seed(42)  # seed again where the draws must stay fixed
split_again = mnp.arange(10)
mnp.random.shuffle(split_again)
print(bool((split == split_again).all()), split)
```

```{.python .input #reproducibility-inspection-generator-objects}
%%tab pytorch
g = torch.Generator().manual_seed(42)
split = torch.randperm(10, generator=g)
_ = torch.randn(1000)  # unrelated draws from the global generator
split_again = torch.randperm(10, generator=g.manual_seed(42))
print(torch.equal(split, split_again), split)
```

```{.python .input #reproducibility-inspection-generator-objects}
%%tab tensorflow
g = tf.random.Generator.from_seed(42)
split = tf.argsort(g.uniform((10,)))  # a random permutation from g's stream
_ = tf.random.normal((1000,))  # unrelated draws from the global generator
split_again = tf.argsort(tf.random.Generator.from_seed(42).uniform((10,)))
print(bool(tf.reduce_all(split == split_again)), split.numpy())
```

```{.python .input #reproducibility-inspection-generator-objects}
%%tab jax
key_split, key_other = jax.random.split(jax.random.key(42))
split = jax.random.permutation(key_split, 10)
_ = jax.random.normal(key_other, (1000,))  # unrelated draws, their own key
split_again = jax.random.permutation(key_split, 10)
print(bool(jnp.array_equal(split, split_again)), split)
```

### 数据加载器的工作进程（Data Loader Workers）

当数据加载器在并行的*工作进程*里准备小批量时，随机的数据增广会引入两种静默的失败。如果工作进程经由操作系统的 `fork` 生成，是主进程的克隆，又没有重新播种，那么每个工作进程都继承完全相同的生成器状态，并生成一模一样的“随机”增广。反过来，如果每个工作进程都从操作系统的熵（entropy）初始化，那么任何两次运行都永远对不上。

:begin_tab:`mxnet`
Gluon 的 `DataLoader` 用 NumPy 全局随机数生成器状态的相同副本去派生工作进程，并且不接受 `worker_init_fn`。为了避免各工作进程抽出相同的数，在 `__getitem__` 里用 `np.random.default_rng([seed, i])` 为每个样例（example）播种（并用 `np.random.seed` 为加载器的打乱顺序播种）：
:end_tab:

:begin_tab:`pytorch`
`DataLoader` 用 `base_seed + worker_id` 为每个工作进程的 PyTorch、`random` 和全局 NumPy 随机数生成器播种，但是 `Dataset` 上一个私有的 `np.random.default_rng()` 属性会在派生出的工作进程之间被原样克隆，除非经由 `worker_init_fn`、用 `torch.utils.data.get_worker_info().seed` 重新播种：
:end_tab:

:begin_tab:`tensorflow`
`tf.data` 在一个进程里跑并行线程，并接受显式的随机种子（`Dataset.shuffle(buffer_size, seed=0)`），从设计上就避免了派生随机数生成器的重复：
:end_tab:

:begin_tab:`jax`
在 JAX 里，工作进程收到经由 `jax.random.split(key, num_workers)` 和 `jax.random.fold_in(key, epoch)` 派生的显式键，除非把同一个键交给两个工作进程，否则不可能意外共享状态。
:end_tab:
```{.python .input #reproducibility-inspection-dataloader-workers-2}
%%tab mxnet
class NoisyData(gluon.data.Dataset):
    """Eight examples whose values are random draws, as in augmentation."""
    def __init__(self, draw):
        self.draw = draw  # draw(i) returns the value of example i

    def __len__(self):
        return 8

    def __getitem__(self, i):
        return self.draw(i)

def load(draw):  # the workers exit when the loader is deleted
    loader = gluon.data.DataLoader(NoisyData(draw), batch_size=4,
                                   num_workers=2)
    return [[round(x, 3) for x in batch.tolist()] for batch in loader]

print(load(lambda i: np.random.random()))  # NumPy's global generator
print(load(lambda i: np.random.default_rng([0, i]).random()))  # per example
```

```{.python .input #reproducibility-inspection-dataloader-workers-2}
%%tab pytorch
class NoisyData(Dataset):
    """Eight examples whose values are random draws, as in augmentation."""
    def __init__(self):
        self.rng = np.random.default_rng()  # the dataset's own generator

    def __len__(self):
        return 8

    def __getitem__(self, i):
        return self.rng.random()

def seed_worker(worker_id):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(info.seed)  # this worker's seed

for init_fn in (None, seed_worker):
    loader = DataLoader(NoisyData(), batch_size=4, num_workers=2,
                        worker_init_fn=init_fn,
                        multiprocessing_context='fork',  # copies of this one
                        generator=torch.Generator().manual_seed(0))
    print([[round(x, 3) for x in batch.tolist()] for batch in loader])
```

```{.python .input #reproducibility-inspection-dataloader-workers-3}
%%tab tensorflow
ds = tf.data.Dataset.range(8).shuffle(8, seed=0).batch(4)
print([b.numpy().tolist() for b in ds])  # epoch 1
print([b.numpy().tolist() for b in ds])  # epoch 2: reshuffled, still seeded
ds = tf.data.Dataset.range(8).shuffle(8, seed=0).batch(4)
print([b.numpy().tolist() for b in ds])  # rebuilt pipeline: epoch 1 again
```

:begin_tab:`mxnet, pytorch`
如果没有按工作进程或按样例重新播种，两个工作进程在第一行输出相同的“随机”数；正确播种之后，第二行给出各不相同、又可重复的抽取。
:end_tab:
### 作为值的随机性（Randomness as a Value）

上面每一个工作进程的缺陷，都源于隐藏的、可变的生成器状态在幕后被复制或共享。函数式的随机 API 把随机性当成一个显式的值，从而消掉隐藏状态：每一次随机调用都接受一个键，用同一个键调用两次就返回相同的数，而独立的流来自显式地拆分键。你仍然可能不小心复用一个键，但那次复用就写在代码里。代价是要把键穿过每一个随机函数。全局随机种子不过是这份契约的隐式简写，而私有的生成器对象则在需要的地方恢复显式的隔离。

:begin_tab:`jax`
JAX 的 `jax.random` 就是这样工作的。
:end_tab:

### 随机种子之间的散布（The Spread across Seeds）
:label:`subsec_seed_spread`

现在我们测量本节开头提到的、随机种子与随机种子之间的方差（variance）。下面我们在图形处理器上，用五个随机种子（0 到 4）把 softmax 回归（:numref:`sec_softmax_concise`）在 Fashion-MNIST 上训练三轮，为涉及到的每一个生成器播种，并返回每次运行最终的验证准确率和权重。

```{.python .input #reproducibility-inspection-seed-spread-1}
%%tab mxnet
def train_classifier(seed, data):
    mnp.random.seed(seed)  # initialization, on every device
    np.random.seed(seed)  # the loader's shuffle order
    model = d2l.SoftmaxRegression(num_outputs=10, lr=0.1)
    trainer = d2l.Trainer(max_epochs=3, num_gpus=1)
    trainer.board.display = False
    trainer.fit(model, data)
    return trainer.history['val_acc'][-1], model.net.weight.data().copy()

data = d2l.FashionMNIST(batch_size=256)
runs = [train_classifier(seed, data) for seed in range(5)]
accs = 100 * np.array([acc for acc, _ in runs])
print('validation accuracy (%):', ' '.join(f'{a:.1f}' for a in accs))
print(f'mean {accs.mean():.1f}, max - min {np.ptp(accs):.1f} points')
```

```{.python .input #reproducibility-inspection-seed-spread-1}
%%tab pytorch
def train_classifier(seed, data):
    torch.manual_seed(seed)  # initialization and shuffle order
    model = d2l.SoftmaxRegression(num_outputs=10, lr=0.1)
    trainer = d2l.Trainer(max_epochs=3, num_gpus=1)
    trainer.board.display = False
    trainer.fit(model, data)
    return trainer.history['val_acc'][-1], model.net[1].weight.detach().cpu()

data = d2l.FashionMNIST(batch_size=256)
runs = [train_classifier(seed, data) for seed in range(5)]
accs = 100 * np.array([acc for acc, _ in runs])
print('validation accuracy (%):', ' '.join(f'{a:.1f}' for a in accs))
print(f'mean {accs.mean():.1f}, max - min {np.ptp(accs):.1f} points')
```

```{.python .input #reproducibility-inspection-seed-spread-1}
%%tab tensorflow
def train_classifier(seed, data):
    tf.keras.utils.set_random_seed(seed)  # initialization and shuffle order
    model = d2l.SoftmaxRegression(num_outputs=10, lr=0.1)
    trainer = d2l.Trainer(max_epochs=3, num_gpus=1)
    trainer.board.display = False
    trainer.fit(model, data)
    return (trainer.history['val_acc'][-1],
            tf.identity(model.net.layers[1].kernel))

data = d2l.FashionMNIST(batch_size=256)
runs = [train_classifier(seed, data) for seed in range(5)]
accs = 100 * np.array([acc for acc, _ in runs])
print('validation accuracy (%):', ' '.join(f'{a:.1f}' for a in accs))
print(f'mean {accs.mean():.1f}, max - min {np.ptp(accs):.1f} points')
```

```{.python .input #reproducibility-inspection-seed-spread-1}
%%tab jax
class KeyedFashionMNIST(d2l.FashionMNIST):
    """Fashion-MNIST whose shuffle order is drawn from a key."""
    def __init__(self, key, batch_size=256):
        super().__init__(batch_size)
        self.key = key

    def get_dataloader(self, train):
        X, y = self.train if train else self.val
        X = (X[..., None] / 255).astype(np.float32)  # channel axis last
        return d2l.ArrayLoader((X, y.astype(np.int32)), self.batch_size,
                               shuffle=train, key=self.key)

def train_classifier(seed):
    key_init, key_order = jax.random.split(jax.random.key(seed))
    model = d2l.SoftmaxRegression(num_outputs=10, lr=0.1,
                                  rngs=nnx.Rngs(key_init))
    trainer = d2l.Trainer(max_epochs=3, num_gpus=1)
    trainer.board.display = False
    trainer.fit(model, KeyedFashionMNIST(key_order))
    return trainer.history['val_acc'][-1], model.net.kernel[...]

runs = [train_classifier(seed) for seed in range(5)]
accs = 100 * np.array([acc for acc, _ in runs])
print('validation accuracy (%):', ' '.join(f'{a:.1f}' for a in accs))
print(f'mean {accs.mean():.1f}, max - min {np.ptp(accs):.1f} points')
```

尽管五次运行执行的是相同的代码和超参数（hyperparameter），它们的最终准确率却在 81% 附近散开一到四个百分点，这确认了单次运行里 0.3 个点的跳动纯属噪声。扎实的经验比较，总是报告多个随机种子上的均值和散布。

为了验证造成这些差异的只是随机种子的选择，我们重跑 `seed=0`，并把准确率和每一个权重都与第一次运行比较：

```{.python .input #reproducibility-inspection-seed-spread-2}
%%tab mxnet
acc, w = train_classifier(0, data)
print('same accuracy:', acc == runs[0][0],
      '| same weights:', bool((w == runs[0][1]).all()),
      f'| largest difference {float(mnp.abs(w - runs[0][1]).max()):.2g}')
```

```{.python .input #reproducibility-inspection-seed-spread-2}
%%tab pytorch
acc, w = train_classifier(0, data)
print('same accuracy:', acc == runs[0][0],
      '| same weights:', torch.equal(w, runs[0][1]),
      f'| largest difference {(w - runs[0][1]).abs().max().item():.2g}')
```

```{.python .input #reproducibility-inspection-seed-spread-2}
%%tab tensorflow
acc, w = train_classifier(0, data)
diff = float(tf.reduce_max(tf.abs(w - runs[0][1])))
print('same accuracy:', acc == runs[0][0],
      '| same weights:', bool(tf.reduce_all(w == runs[0][1])),
      f'| largest difference {diff:.2g}')
```

```{.python .input #reproducibility-inspection-seed-spread-2}
%%tab jax
acc, w = train_classifier(0)
print('same accuracy:', acc == runs[0][0],
      '| same weights:', bool(jnp.array_equal(w, runs[0][1])),
      f'| largest difference {float(jnp.abs(w - runs[0][1]).max()):.2g}')
```

重跑与第一次运行的验证准确率完全相同。每一个权重是否直到最后一位都相同，取决于图形处理器是否按固定顺序对浮点数求和，而这是随机种子单独控制不了的（:numref:`subsec_deterministic_arithmetic`）。

:begin_tab:`tensorflow`
在图形处理器上，TensorFlow 对偏置（bias）梯度的归约（reduction）按不确定的线程顺序求和，因此两次同样播种的图形处理器运行，最低几位可以相差 $\sim 10^{-6}$。
:end_tab:
## 确定性算术（Deterministic Arithmetic）
:label:`subsec_deterministic_arithmetic`

播种固定的是一次运行抽到*哪些*随机数，而不是浮点算术*如何*把它们合起来。因为每一次浮点加法都舍入到最近的可表示值，浮点加法*不是*结合的：改变求和顺序就可以改变结果。

三个 float32 的数就把这个效应变得一目了然。在 $10^8$ 附近，相邻的 float32 数相距 8（:numref:`sec_numerics`），因此 $-10^8 + 1$ 直接舍入回 $-10^8$：

```{.python .input #reproducibility-inspection-determinism-and-its-price-1}
%%tab mxnet
a, b, c = [mnp.array(v, dtype='float32') for v in (1e8, -1e8, 1.0)]
print(float((a + b) + c), float(a + (b + c)))  # same numbers, regrouped
```

```{.python .input #reproducibility-inspection-determinism-and-its-price-1}
%%tab pytorch
a, b, c = [torch.tensor(v, dtype=torch.float32) for v in (1e8, -1e8, 1.0)]
print(float((a + b) + c), float(a + (b + c)))  # same numbers, regrouped
```

```{.python .input #reproducibility-inspection-determinism-and-its-price-1}
%%tab tensorflow
a, b, c = [tf.constant(v, dtype=tf.float32) for v in (1e8, -1e8, 1.0)]
print(float((a + b) + c), float(a + (b + c)))  # same numbers, regrouped
```

```{.python .input #reproducibility-inspection-determinism-and-its-price-1}
%%tab jax
a, b, c = [jnp.array(v, dtype=jnp.float32) for v in (1e8, -1e8, 1.0)]
print(float((a + b) + c), float(a + (b + c)))  # same numbers, regrouped
```

仅仅挪动括号，答案就从 `1.0` 变成 `0.0`。在很长的归约里，差异更细，却无处不在：把一百万个浮点数从前向后加，对照从后向前加，最低几位照例不同。

在线程数固定的 CPU 上，归约顺序通常保持不变，因此播过种的运行会干净地重复。在图形处理器上，成千上万个线程并行竞速，若干快速的计算核（kernel）（包括嵌入（embedding）的梯度、散点加法（scatter-add）、某些卷积（convolution）的反向传播（backward pass），以及归约）经由*原子加法*（atomic addition）累积部分结果，这些加法按线程结束的任意顺序落地。因此，同一块图形处理器上两次同样播种的运行，最低几位可能分叉，而混沌的梯度步最终会把这放大成明显不同的损失曲线。每个框架都提供一个确定性模式（或另一套计算核），强迫固定的求和顺序，通常要付出一些速度。下面我们在图形处理器上直接观察这一点：一次*散点加法*把一百万个随机数两次加进十个箱子。

:begin_tab:`mxnet`
`MXNET_ENFORCE_DETERMINISM=1` 限制 cuDNN 的卷积算法，但把 `npx.index_add` 留成图形处理器上非确定性的；把散点加法改写成独热（one-hot）矩阵乘法，用的是顺序固定的 cuBLAS 归约：
:end_tab:

:begin_tab:`pytorch`
`torch.use_deterministic_algorithms(True)` 把 `index_add_` 这类运算切换到确定性计算核（如果没有这样的核，就抛出 `RuntimeError`）：
:end_tab:

:begin_tab:`tensorflow`
`tf.config.experimental.enable_op_determinism()` 在进程的剩余时间里强迫确定性的图形处理器计算核（例如 `tf.math.unsorted_segment_sum`）：
:end_tab:

:begin_tab:`jax`
向 `jax.jit` 传入 `compiler_options={'xla_gpu_deterministic_ops': True}`（或设置 `XLA_FLAGS=--xla_gpu_deterministic_ops=true`），会强迫确定性的 XLA 图形处理器归约：
:end_tab:
```{.python .input #reproducibility-inspection-determinism-and-its-price-2}
%%tab mxnet
if npx.num_gpus() > 0:
    src = mnp.random.normal(0, 1, (2**20,), device=npx.gpu())  # the numbers
    idx = mnp.random.randint(0, 10, (2**20,), device=npx.gpu())  # their bins
    sums = {'index_add': lambda: npx.index_add(
                mnp.zeros(10, device=npx.gpu()), idx.reshape(1, -1), src),
            'one-hot matmul': lambda: npx.one_hot(idx, 10).T @ src}
    for name, scatter_add in sums.items():
        a, b = scatter_add(), scatter_add()
        print(f'{name:15s} bitwise equal: {bool((a == b).all())}, '
              f'largest difference {float(mnp.abs(a - b).max()):.2g}')
else:
    print('no GPU: on a CPU these sums add in a fixed order')
```

```{.python .input #reproducibility-inspection-determinism-and-its-price-2}
%%tab pytorch
if torch.cuda.is_available():
    src = torch.randn(2**20, device='cuda')  # a million numbers
    idx = torch.randint(0, 10, (2**20,), device='cuda')  # their bins
    for deterministic in (False, True):
        torch.use_deterministic_algorithms(deterministic)
        a, b = [torch.zeros(10, device='cuda').index_add_(0, idx, src)
                for _ in range(2)]
        print(f'deterministic {deterministic!s:5}: bitwise equal '
              f'{torch.equal(a, b)}, largest difference '
              f'{(a - b).abs().max().item():.2g}')
    torch.use_deterministic_algorithms(False)
else:
    print('no GPU: on a CPU this sum adds in a fixed order')
```

```{.python .input #reproducibility-inspection-determinism-and-its-price-2}
%%tab tensorflow
if tf.config.list_physical_devices('GPU'):
    src = tf.random.normal((2**20,))  # a million numbers
    idx = tf.random.uniform((2**20,), maxval=10, dtype=tf.int32)  # their bins
    for deterministic in (False, True):
        if deterministic:
            tf.config.experimental.enable_op_determinism()
        a, b = [tf.math.unsorted_segment_sum(src, idx, 10) for _ in range(2)]
        print(f'deterministic {deterministic!s:5}: bitwise equal '
              f'{bool(tf.reduce_all(a == b))}, largest difference '
              f'{float(tf.reduce_max(tf.abs(a - b))):.2g}')
else:
    print('no GPU: on a CPU this sum adds in a fixed order')
```

```{.python .input #reproducibility-inspection-determinism-and-its-price-2}
%%tab jax
def scatter_add(idx, src):
    return jnp.zeros(10).at[idx].add(src)

if jax.default_backend() == 'gpu':
    src = jax.random.normal(d2l.get_key(), (2**20,))  # a million numbers
    idx = jax.random.randint(d2l.get_key(), (2**20,), 0, 10)  # their bins
    for deterministic in (False, True):
        f = jax.jit(scatter_add, compiler_options={
            'xla_gpu_deterministic_ops': deterministic})
        a, b = f(idx, src), f(idx, src)
        print(f'deterministic {deterministic!s:5}: bitwise equal '
              f'{bool(jnp.array_equal(a, b))}, largest difference '
              f'{float(jnp.abs(a - b).max()):.2g}')
else:
    print('no GPU: on a CPU this sum adds in a fixed order')
```

没有打开确定性时，对完全相同的图形处理器数据连续做两次散点加法，在几百的和上会相差千分之几；换上确定性计算核，两次调用就逐位一致。

:begin_tab:`tensorflow`
开关打开之后，随机运算必须带有随机种子，因为一个从操作系统给自己播种的运算同样是非确定性的。我们可以清掉全局随机种子来演示这条规则：
:end_tab:

```{.python .input #reproducibility-inspection-determinism-and-its-price-3}
%%tab tensorflow
tf.config.experimental.enable_op_determinism()  # no-op if already on
tf.random.set_seed(None)  # forget the global seed for a moment
try:
    tf.random.normal((2,))
except RuntimeError as e:
    print(str(e).split('.')[0])
# determinism stays on and needs a seed, though not a particular one
tf.keras.utils.set_random_seed(random.SystemRandom().getrandbits(31))
```

记住逐位可复现性的正当范围：它只在单台机器、一套软件栈和一种硬件配置上成立；没有哪个框架承诺库升级之后、不同的图形处理器架构之间，或 CPU 与图形处理器之间，位是相同的。逐位的确定性是无价的*调试*工具，用来二分出两次运行分叉的确切那一步。科学上的可复现性既更松、也更强：任何真正的改进（“这个架构改动提高了准确率”）都必须在多个随机种子上稳健地成立，并像 :numref:`subsec_seed_spread` 那样报告均值和散布（约 81%，跨度 1 到 4 个点）。和 16 位格式一样（:numref:`sec_numerics`），任何在换一个随机种子或最低位舍入时就会翻转的说法，都需要更强的证据。

## 用钩子检查模型（Model Inspection with Hooks）

把一个缺陷可靠地重复出来，证明它是真的，却并不说明它起源于网络*内部的哪里*。在每一层的 `forward` 方法里插入打印语句既笨拙，对第三方库的模型也不现实，因为你并不想派生它们的源码。*钩子*干净地解决这件事：它是从模型外部注册的回调（callback），框架在某一层执行之前或之后自动调用它。

:begin_tab:`mxnet`
`block.register_forward_hook(f)` 在 `__call__` 里、`forward` 之后运行 `f(block, inputs, output)`（`register_forward_pre_hook` 则在它之前运行）。
:end_tab:

:begin_tab:`pytorch`
`module.register_forward_hook(f)` 在 `__call__` 里、`forward` 之后运行 `f(module, inputs, output)`（返回一个新张量就会替换输出）。
:end_tab:

:begin_tab:`tensorflow`
Keras 没有外部的钩子 API；我们要么建立一个次级的 `tf.keras.Model`，暴露函数式图的中间符号张量（tensor），要么在自定义的 `call` 里记录张量。
:end_tab:

:begin_tab:`jax`
`nnx.capture(net, nnx.Intermediate, method_outputs=nnx.Intermediate)(X)` 在一次函数式调用里捕获每个子模块的返回值，而不修改模型代码。
:end_tab:
![`__call__` 包装器是一条流水线（pipeline）：输入流过前置钩子，然后是前向传播（forward pass），然后是钩子，再到输出；两个钩子阶段用虚线和橙色画出，对照前向传播的实线蓝色，并从钩子阶段伸出一支侧向箭头，指向一个可以捕获、检查或修改的观察者。](../img/bg-hooks.svg)
:label:`fig_bg_hooks`

为了这些检查的例子，我们搭一个宽度 64 的八块残差（residual）栈，夹在一个 20 输入的层和一个 10 输出的头之间（:numref:`sec_model_construction`），每个块计算 $\mathbf{h} = \mathbf{x} + \textrm{body}(\mathbf{x})$，权重用 Xavier 初始化（Xavier initialization）（:numref:`subsec_xavier`），偏置为零。我们故意不给这个网络播种，于是每次运行都抽到新的随机权重，下面引用的诊断测量因此是典型的范围。

:begin_tab:`mxnet`
上面那些播过种的运行把 MXNet 的全局生成器留在一个固定状态，这也会把这个模型的权重固定住，因此这个单元先用操作系统的熵给生成器重新播种。
:end_tab:

:begin_tab:`pytorch`
上面那些播过种的运行把 PyTorch 的全局生成器留在一个固定状态，这也会把这个模型的权重固定住，因此这个单元先用 `torch.seed()`、从操作系统的熵给生成器重新播种。
:end_tab:

```{.python .input #reproducibility-inspection-hooks-looking-inside}
%%tab mxnet
mnp.random.seed(random.SystemRandom().getrandbits(31))  # from the OS

class ResidualBlock(nn.Block):
    def __init__(self, num_hiddens):
        super().__init__()
        self.body = nn.Sequential()
        self.body.add(nn.Dense(num_hiddens, activation='relu'),
                      nn.Dense(num_hiddens))

    def forward(self, X):
        return X + self.body(X)

net = nn.Sequential()
net.add(nn.Dense(64), *[ResidualBlock(64) for _ in range(8)], nn.Dense(10))
net.initialize(init.Xavier())  # Xavier weights, zero biases
```

```{.python .input #reproducibility-inspection-hooks-looking-inside}
%%tab pytorch
torch.seed()  # a fresh seed from the operating system

class ResidualBlock(nn.Module):
    def __init__(self, num_hiddens):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(num_hiddens, num_hiddens),
                                  nn.ReLU(),
                                  nn.Linear(num_hiddens, num_hiddens))

    def forward(self, X):
        return X + self.body(X)

net = nn.Sequential(nn.Linear(20, 64),
                    *[ResidualBlock(64) for _ in range(8)],
                    nn.Linear(64, 10))
for m in net.modules():
    if isinstance(m, nn.Linear):  # Xavier weights, zero biases
        nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(m.bias)
```

```{.python .input #reproducibility-inspection-hooks-looking-inside}
%%tab tensorflow
def dense(num_outputs, **kwargs):  # Xavier weights, zero biases
    return tf.keras.layers.Dense(
        num_outputs, kernel_initializer='glorot_uniform', **kwargs)

class ResidualBlock(tf.keras.layers.Layer):
    def __init__(self, num_hiddens, **kwargs):
        super().__init__(**kwargs)
        self.body = tf.keras.Sequential([
            dense(num_hiddens, activation='relu'), dense(num_hiddens)])

    def call(self, X):
        return X + self.body(X)

inputs = tf.keras.Input(shape=(20,))
taps = [dense(64)(inputs)]  # keep every intermediate tensor
for _ in range(8):
    taps.append(ResidualBlock(64)(taps[-1]))
outputs = dense(10)(taps[-1])
net = tf.keras.Model(inputs, outputs)
```

```{.python .input #reproducibility-inspection-hooks-looking-inside}
%%tab jax
xavier = nnx.initializers.xavier_uniform()  # biases start at zero

class ResidualBlock(nnx.Module):
    def __init__(self, num_hiddens, *, rngs):
        self.body = nnx.Sequential(
            nnx.Linear(num_hiddens, num_hiddens, kernel_init=xavier,
                       rngs=rngs),
            nnx.relu,
            nnx.Linear(num_hiddens, num_hiddens, kernel_init=xavier,
                       rngs=rngs))

    def __call__(self, X):
        return X + self.body(X)

rngs = nnx.Rngs(d2l.get_key())
net = nnx.Sequential(nnx.Linear(20, 64, kernel_init=xavier, rngs=rngs),
                     *[ResidualBlock(64, rngs=rngs) for _ in range(8)],
                     nnx.Linear(64, 10, kernel_init=xavier, rngs=rngs))
X = jax.random.normal(d2l.get_key(), (256, 20))
```

### 激活的统计量（Activation Statistics）
:label:`subsec_activation_stats`

在 :numref:`sec_init_param` 里，我们手工遍历各个块，测量激活标准差（standard deviation）随深度的变化。有了钩子，只要几行，就能从一个未经修改的模型上、在 256 个标准正态（standard normal）输入的小批量上，收集到完全相同的剖面：

```{.python .input #reproducibility-inspection-capturing-activation-statistics}
%%tab mxnet
stats, handles = [], []

def record(block, inputs, output):
    stats.append((type(block).__name__, output.std().item()))

for m in net:
    handles.append(m.register_forward_hook(record))
net(mnp.random.normal(0, 1, (256, 20)))
for h in handles:
    h.detach()
for name, std in stats:
    print(f'{name:15s} std {std:.2f}')
```

```{.python .input #reproducibility-inspection-capturing-activation-statistics}
%%tab pytorch
stats, handles = [], []

def record(module, inputs, output):
    stats.append((type(module).__name__, output.detach().std().item()))

for m in net:
    handles.append(m.register_forward_hook(record))
net(torch.randn(256, 20))
for h in handles:
    h.remove()
for name, std in stats:
    print(f'{name:15s} std {std:.2f}')
```

```{.python .input #reproducibility-inspection-capturing-activation-statistics}
%%tab tensorflow
probe = tf.keras.Model(inputs, taps + [outputs])  # same layers, same weights
X = tf.random.normal((256, 20))
names = ['Dense'] + ['ResidualBlock'] * 8 + ['Dense']
for name, out in zip(names, probe(X)):
    print(f'{name:15s} std {float(tf.math.reduce_std(out)):.2f}')
```

```{.python .input #reproducibility-inspection-capturing-activation-statistics}
%%tab jax
_, inter = nnx.capture(
    net, nnx.Intermediate, method_outputs=nnx.Intermediate)(X)
for k, layer in enumerate(net.layers):
    out = inter['layers'][k]['__call__'][0]
    print(f'{type(layer).__name__:15s} std {out.std():.2f}')
```

激活的标准差随深度稳步爬升，从输入层之后大约 0.7，到第八块之后大约 3–4.5，与理论吻合得很紧。Xavier 初始化给 $20 \to 64$ 输入层的权重方差 $2/84$，于是输出方差为 $20 \cdot 2/84 \approx 0.48$（标准差 0.69）。然后每个残差块加上一个近似不相关的主体输出，其方差是输入方差的一半（第一个线性层保持方差，ReLU 把均方（mean square）减半，第二个线性层再把它保持住），于是每一块都把总方差乘以 $1.5$（标准差乘以 $\sqrt{1.5} \approx 1.22$）。八块下来，$0.69 \times 1.5^4 \approx 3.5$，正好落在我们测量的中部。这正是 :numref:`sec_init_param` 的方差增长分析（这里的因子是 $1.5$，而 He 初始化（He initialization）下是 $2$），也说明了为什么深层的残差分支受益于缩小的输出投影。

:begin_tab:`mxnet`
两条规则让钩子不泄漏：钩子里存下的任何张量都要 `.detach()`（否则整张自动微分（autograd）图会跨步活在内存里），并且检查一结束就要卸掉钩子句柄（`h.detach()`）。
:end_tab:

:begin_tab:`pytorch`
两条规则让钩子不泄漏：钩子里存下的任何张量都要 `.detach()`（否则整张自动微分图会跨步活在内存里），并且检查一结束就要卸掉钩子句柄（`h.remove()`）。
:end_tab:

:begin_tab:`tensorflow`
`probe(X)` 不给模型附加持久状态，因此事后不必断开，也不必移除。
:end_tab:

:begin_tab:`jax`
`nnx.capture` 不给模型附加持久状态，因此事后不必断开，也不必移除。
:end_tab:
### NaN 查找器（A NaN Finder）
:label:`subsec_nan_finder`

当训练损失在第 40,000 步突然变成 NaN 时，你的第一个诊断问题是：*哪一层发出了第一个非有限值？* 给每一个叶层挂上一个有限性钩子，一次前向传播就能定位罪魁，因为钩子按前向执行的顺序运行。为了测试我们的检测器，我们故意把一个 NaN 注入第三个残差块（下标 3）的一个权重：

```{.python .input #reproducibility-inspection-a-nan-finder}
%%tab mxnet
def make_finite_check(name):
    def check(block, inputs, output):
        if not mnp.isfinite(output).all():
            raise RuntimeError(f'first non-finite output in {name}')
    return check

leaves = ([('0', net[0])]
          + [(f'{k}.body.{j}', net[k].body[j])
             for k in range(1, 9) for j in (0, 1)]
          + [('9', net[9])])
handles = [blk.register_forward_hook(make_finite_check(name))
           for name, blk in leaves]
saved = net[3].body[1].weight.data()[0, 0].item()
net[3].body[1].weight.data()[0, 0] = float('nan')  # break one layer
try:
    net(mnp.random.normal(0, 1, (2, 20)))
except RuntimeError as e:
    print(e)
for h in handles:
    h.detach()
net[3].body[1].weight.data()[0, 0] = saved  # restore the weight
```

```{.python .input #reproducibility-inspection-a-nan-finder}
%%tab pytorch
def make_finite_check(name):
    def check(module, inputs, output):
        if not torch.isfinite(output).all():
            raise RuntimeError(f'first non-finite output in {name}')
    return check

handles = [m.register_forward_hook(make_finite_check(name))
           for name, m in net.named_modules()
           if len(list(m.children())) == 0]  # leaf modules only
saved = net[3].body[0].weight[0, 0].item()
with torch.no_grad():
    net[3].body[0].weight[0, 0] = float('nan')  # break one layer
try:
    net(torch.randn(2, 20))
except RuntimeError as e:
    print(e)
for h in handles:
    h.remove()
with torch.no_grad():
    net[3].body[0].weight[0, 0] = saved  # restore the weight
```

```{.python .input #reproducibility-inspection-a-nan-finder}
%%tab tensorflow
class Checked(tf.keras.Model):
    def __init__(self, layers):
        super().__init__()
        self.seq, self.first_bad = layers, None  # a plain list is tracked

    def call(self, X):
        for layer in self.seq:
            X = layer(X)
            if self.first_bad is None and not bool(
                    tf.reduce_all(tf.math.is_finite(X))):
                self.first_bad = layer.name
        return X

checked = Checked([dense(64)]
                  + [ResidualBlock(64, name=f'block{k}') for k in range(1, 9)]
                  + [dense(10)])
_ = checked(tf.random.normal((2, 20)))  # build the weights
checked.seq[3].body.layers[0].kernel[0, 0].assign(float('nan'))  # break one
_ = checked(tf.random.normal((2, 20)))
print('first non-finite output in', checked.first_bad)
```

```{.python .input #reproducibility-inspection-a-nan-finder}
%%tab jax
saved = net.layers[3].body.layers[0].kernel[0, 0]
net.layers[3].body.layers[0].kernel[0, 0] = float('nan')  # break one layer
_, inter = nnx.capture(
    net, nnx.Intermediate, method_outputs=nnx.Intermediate)(X)

def get_path(tree, path):
    for key in path:
        tree = tree[key]
    return tree

for path, module in nnx.iter_modules(net):
    if isinstance(module, nnx.Linear):
        out = get_path(inter, path)['__call__'][0]
        if not jnp.isfinite(out).all():
            print('first non-finite output in', path)
            break

net.layers[3].body.layers[0].kernel[0, 0] = saved  # restore the weight
```

钩子立刻指出第 3 块里被破坏的那一层，而不必在层的类里面加任何一句打印。
当然，抓住一个种进去的 NaN 是干净的演示；在真实的训练崩溃里，查找器指向的是第一个*症状*，而底层原因（例如激活失控增长、最终溢出（overflow））可能早好几层就开始了。

### 梯度检查（Gradient Inspection）

反向这一趟也可以用同样的精度来监视。既然前向激活在我们这八个残差块上增长了，梯度会不会反向增长？我们用 256 个标准正态输入上的输出均方作为损失，记录每个残差块输出处的梯度范数，以及第 3 块里第一个线性层的权重梯度范数和偏置梯度范数。

:begin_tab:`mxnet, jax`
为了在没有反向钩子的情况下检查中间输出的梯度，我们给每个块的输出加上一个零张量 `Z`，再对 `Z` 求导：
:end_tab:

:begin_tab:`pytorch`
`module.register_full_backward_hook(f)` 在 `backward()` 期间调用 `f(module, grad_input, grad_output)`（按相反的拓扑顺序触发，从最后一块到第一块）：
:end_tab:

:begin_tab:`tensorflow`
`tape.gradient(loss, [acts[1:], net.trainable_variables])` 一次调用就同时算出关于中间函数式输出和可训练变量的梯度：
:end_tab:
```{.python .input #reproducibility-inspection-backward-hooks-and-beyond}
%%tab mxnet
X = mnp.random.normal(0, 1, (256, 20))
zeros = [mnp.zeros((256, 64)) for _ in range(8)]  # one per block output
for Z in zeros:
    Z.attach_grad()
with autograd.record():
    H = net[0](X)
    for k, Z in enumerate(zeros, start=1):
        H = net[k](H) + Z
    loss = (net[9](H) ** 2).mean()
loss.backward()
print('block output gradients:',
      ' '.join(f'{float(mnp.linalg.norm(Z.grad)):.3g}' for Z in zeros))
layer = net[3].body[0]  # block 3, first layer
print(f'weight {float(mnp.linalg.norm(layer.weight.grad())):.3g}, '
      f'bias {float(mnp.linalg.norm(layer.bias.grad())):.3g}')
```

```{.python .input #reproducibility-inspection-backward-hooks-and-beyond}
%%tab pytorch
X = torch.randn(256, 20)
grad_norms, handles = [], []
def record(module, grad_input, grad_output):
    grad_norms.append(grad_output[0].norm().item())  # store a number
for block in net[1:-1]:
    handles.append(block.register_full_backward_hook(record))
net.zero_grad()
(net(X) ** 2).mean().backward()
for h in handles:
    h.remove()
# The hooks fire in backward order, last block first
print('block output gradients:',
      ' '.join(f'{g:.3g}' for g in reversed(grad_norms)))
layer = net[3].body[0]  # block 3, first layer
print(f'weight {layer.weight.grad.norm().item():.3g}, '
      f'bias {layer.bias.grad.norm().item():.3g}')
```

```{.python .input #reproducibility-inspection-backward-hooks-and-beyond}
%%tab tensorflow
with tf.GradientTape() as tape:
    *acts, out = probe(X)  # every layer's output, then the stack's
    loss = tf.reduce_mean(out ** 2)
block_grads, grads = tape.gradient(
    loss, [acts[1:], net.trainable_variables])
print('block output gradients:',
      ' '.join(f'{float(tf.norm(g)):.3g}' for g in block_grads))
kernel, bias = grads[10:12]  # block 3, first layer
print(f'kernel {float(tf.norm(kernel)):.3g}, bias {float(tf.norm(bias)):.3g}')
```

```{.python .input #reproducibility-inspection-backward-hooks-and-beyond}
%%tab jax
def loss_fn(model, zeros):  # zeros: added to each block's output
    H = model.layers[0](X)
    for block, Z in zip(model.layers[1:-1], zeros):
        H = block(H) + Z
    return (model.layers[-1](H) ** 2).mean()

zeros = [jnp.zeros((256, 64)) for _ in range(8)]
grads, block_grads = nnx.grad(loss_fn, argnums=(0, 1))(net, zeros)
print('block output gradients:',
      ' '.join(f'{float(jnp.linalg.norm(g)):.3g}' for g in block_grads))
layer = grads['layers'][3]['body']['layers'][0]  # block 3, first layer
print(f"kernel {float(jnp.linalg.norm(layer['kernel'][...])):.3g}, "
      f"bias {float(jnp.linalg.norm(layer['bias'][...])):.3g}")
```

从第八块往回读到第一块，输出梯度的范数每块大约增长 $1.2\times$ 到 $1.4\times$（整叠下来是五到六倍），与前向的 $1.22\times$ 增长出于完全相同的原因：在反向这一趟里，每个残差块把分支的梯度加回到跳跃连接（skip connection）的梯度上。孤立地看，参数梯度的范数说明不了什么，但把它们沿深度比较，或沿训练步跟踪，梯度消失（vanishing gradient）或梯度爆炸（exploding gradient）会立刻显出来（见练习）。

记住这些调试工具做得到什么、做不到什么：它们不能强迫两台不同的机器逐位一致，单次运行也不能裁定一次实验收益是不是真的（为此，要在多个随机种子上比较分布）。可是再加上可以续跑的检查点（checkpoint）（:numref:`sec_read_write`），你就有了重放一个失败任务、一直放到崩溃为止、再挂上诊断钩子、隔离出有过错的那一层所需的每一件东西。

打开本章的那个 80 亿参数的语言模型（language model）并没有缩小（fp32 下它仍然重 32 GB），但框架如何对待它，不再是黑箱。从配置构造架构、审计参数和缓冲（buffer）、初始化深层栈、构造自定义的层和梯度、用混合精度（mixed precision）训练、保存能扛住崩溃的检查点、管理图形处理器内存，以及检查活着的运行，全都作用在同一棵模块树上。有了这套工程工具，我们就准备好转向围绕真实世界数据的结构来建造的架构，从 :numref:`chap_cnn` 里的卷积神经网络（convolutional neural network）开始。

## 小结

训练里的每一次随机选择（初始化、打乱、暂退法，以及数据增广）都追溯到由随机种子控制的伪随机数生成器；私有的生成器对象或显式的键，防止无关的代码扰动一条流。因为浮点加法不可结合，而并行的图形处理器原子运算按任意的线程顺序求和，逐位的可重复性还要求确定性的计算核，并且只在一台机器和一套软件栈上成立。于是逐位的确定性是调试工具，而科学结论必须在多个随机种子上成立。最后，前向与反向的钩子（以及各框架的等价物）让我们在未经修改的模型内部检查激活的尺度、梯度的范数，以及第一次出现的 NaN。

## 练习

:begin_tab:`mxnet`
1. [code] **残差方差的预算。** 令 $\mathbf{x}_k$、$\mathbf{b}_k$ 与 $\mathbf{h}_k$ 表示 `net` 第 $k$ 块的输入、主体输出和输出，每个方差都在全部元素上取。在一个批量上，对每一个 `ResidualBlock`，用 `register_forward_pre_hook` 记录 $\mathbf{x}_k$ 的方差（前置钩子收到的是参数元组，所以要把它拆开），用 `register_forward_hook` 记录 $\mathbf{h}_k$ 的方差，并用它的 `body` 上的一个前向钩子记录 $\mathbf{b}_k$ 的方差。:numref:`subsec_activation_stats` 表里的标准差之所以增长，是因为每一块都把自己主体的输出加进这条流。测量

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   对每一块吻合得有多紧，并说出这个方程漏掉的那一项。
2. [code] **随机种子与数据加载。** ● 扩展 `train_once`，让它经由 Gluon 的 `DataLoader` 加载数据，`shuffle=True` 且 `num_workers=4`，并在顶部保留唯一一次 `mnp.random.seed(seed)`。MXNet 没有生成器对象，因此数据集使用 NumPy：它在 `__getitem__` 里给每个样例加噪声，噪声抽自在数据集构造函数里创建的 `np.random.default_rng()` 对象。
    1. 预测两次相同随机种子的运行是否在打乱顺序上一致、在噪声上一致，以及四个工作进程是否抽出相同的噪声。从那份随机性是在哪里抽取的，为每一项预测给出理由，然后把三项都验证一遍。
    1. 像本节这样，用样例的下标给噪声播种，固定打乱顺序，并验证两次运行现在一致。于是一个样例在每一轮都收到相同的噪声，这就违背了增广的目的。改播种方式，使噪声一轮与一轮不同，却仍然一次运行与一次运行重复。
3. [code] **发散监视器。** ● 把 :numref:`subsec_nan_finder` 的有限性检查变成按步的训练监视。重建 `net`，用学习率（learning rate）为 1 的 SGD，在它的输出与标准正态目标之间的均方误差（mean squared error）上训练，使用一批固定的 256 个标准正态输入。报告某一层的输出第一次非有限的那一步，以及按深度算的第一个这样的层。每一步也检查损失，并报告它是否在任何层的输出之前就变成非有限。
4. [code] **梯度范数。** ● 重建 `net`，把它残差块内部每一个 `Dense` 层的权重乘以 3，并用一个固定批量上的输出均方作为损失。
    1. 像本节这样计算每一块输出梯度的范数，并从 `net.collect_params()` 计算每一块的参数梯度范数。把两族范数对深度作图。
    1. 用线性层的输入和它的输出梯度，写出该层权重的梯度。用这个式子解释为什么两条深度剖面不同，并说明要监视爆炸的反向信号，该看哪一族。
   :exlabel:`ex_reproducibility-inspection-gradient-norms`
:end_tab:

:begin_tab:`pytorch`
1. [code] **残差方差的预算。** 令 $\mathbf{x}_k$、$\mathbf{b}_k$ 与 $\mathbf{h}_k$ 表示第 $k$ 块的输入、主体输出和输出，每个方差都在全部元素上取。在一个批量上，对每一个 `ResidualBlock`，用 `register_forward_pre_hook` 记录 $\mathbf{x}_k$ 的方差（前置钩子收到的是参数元组，所以要把它拆开），用块上的一个前向钩子记录 $\mathbf{h}_k$ 的方差，并用它的 `body` 上的一个前向钩子记录 $\mathbf{b}_k$ 的方差。:numref:`subsec_activation_stats` 表里的标准差之所以增长，是因为每一块都把自己主体的输出加进这条流。测量

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   对每一块吻合得有多紧，并说出这个方程漏掉的那一项。
2. [code] **随机种子与数据加载。** ● 扩展 `train_once`，让它经由 `DataLoader` 加载数据，`shuffle=True` 且 `num_workers=4`，并在顶部保留唯一一次 `torch.manual_seed(seed)`。数据集在 `__getitem__` 里给每个样例加噪声，噪声抽自在数据集构造函数里创建的 `np.random.default_rng()` 对象。请把代码作为独立脚本运行，因为用 `spawn` 启动的工作进程（macOS 和 Windows 上的默认方式）不能导入在笔记本里定义的数据集类。
    1. 预测两次相同随机种子的运行是否在打乱顺序上一致、在噪声上一致，以及四个工作进程是否抽出相同的噪声。从那份随机性是在哪里抽取的，为每一项预测给出理由，然后把三项都验证一遍。
    1. 给加载器加上本节的 `seed_worker` 和一个播过种的 `generator`，并验证两次运行现在一致，而且各工作进程抽出不同的噪声。一个样例在第二轮收到的噪声，和第一轮相同吗？从加载器何时抽取它的基随机种子、何时调用初始化器，来解释这个答案。

    *改编自 PyTorch 文档
    [多进程数据加载](https://docs.pytorch.org/docs/stable/data.html#randomness-in-multi-process-data-loading)。*
3. [code] **发散监视器。** ● 把 :numref:`subsec_nan_finder` 的有限性检查变成按步的训练监视。重建 `net`，用学习率为 1 的 SGD，在它的输出与标准正态目标之间的均方误差上训练，使用一批固定的 256 个标准正态输入。报告某一层的输出第一次非有限的那一步，以及按深度算的第一个这样的层。每一步也检查损失，并报告它是否在任何层的输出之前就变成非有限。
4. [code] **梯度范数。** ● 重建 `net`，把它残差块内部每一个线性层的权重乘以 3，并用一个固定批量上的输出均方作为损失。
    1. 像本节这样记录每一块输出梯度的范数。反向传播之后，计算每一块的参数梯度范数，并把两族对深度作图。
    1. 用线性层的输入和它的输出梯度，写出该层权重的梯度。用这个式子解释为什么两条深度剖面不同，并说明要监视爆炸的反向信号，该看哪一族。
   :exlabel:`ex_reproducibility-inspection-gradient-norms`
:end_tab:

:begin_tab:`tensorflow`
1. [code] **残差方差的预算。** 在 `ResidualBlock` 里覆盖 `call`，让它藏起自己输入的方差、主体输出的方差，以及自己输出的方差，并在一个批量上运行一个新建的 `Checked` 模型。令 $\mathbf{x}_k$、$\mathbf{b}_k$ 与 $\mathbf{h}_k$ 表示第 $k$ 块的这三个张量，每个方差都在全部元素上取。:numref:`subsec_activation_stats` 表里的标准差之所以增长，是因为每一块都把自己主体的输出加进这条流。测量

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   对每一块吻合得有多紧，并说出这个方程漏掉的那一项。
2. [code] **随机种子与数据加载。** ● 在一个全新的进程里做，因为本节已经调用了 `enable_op_determinism`，而它不能撤销。在 `Dataset.range(64)` 上建一条 `tf.data` 流水线，用 `shuffle(64, seed=0)` 打乱，并在 `map` 里用 `num_parallel_calls=4` 给每个元素加噪声，每次运行都以 `tf.keras.utils.set_random_seed(0)` 开始。
    1. 经由 `tf.numpy_function` 从 NumPy 的全局生成器抽取噪声。预测在默认的 `deterministic=True` 下，两次运行是否给同一个元素附上相同的噪声，并从随机性是在哪里抽取的来给出理由。在五次运行上验证。
    1. 把这五次运行再重复两回：一回在程序开始时调用 `tf.config.experimental.enable_op_determinism()`，一回不调用它，但噪声改由 `tf.random.stateless_normal` 抽取，并由元素的值播种。解释每一种结果。
3. [code] **发散监视器。** ● 把 :numref:`subsec_nan_finder` 的有限性检查变成按步的训练监视。重建 `Checked` 模型，用学习率为 1 的 SGD，在它的输出与标准正态目标之间的均方误差上训练，使用一批固定的 256 个标准正态输入。报告某一层的输出第一次非有限的那一步，以及按深度算的第一个这样的层。每一步也检查损失，并报告它是否在任何层的输出之前就变成非有限。
4. [code] **梯度范数。** ● 重建 `net`，把它残差块内部每一个 `Dense` 层的核乘以 3，并用一个固定批量上的输出均方作为损失。
    1. 像本节这样计算每一块输出梯度的范数，并从可训练变量的梯度计算每一块的参数梯度范数。把两族范数对深度作图。
    1. 用线性层的输入和它的输出梯度，写出该层核的梯度。用这个式子解释为什么两条深度剖面不同，并说明要监视爆炸的反向信号，该看哪一族。
   :exlabel:`ex_reproducibility-inspection-gradient-norms`
:end_tab:

:begin_tab:`jax`
1. [code] **残差方差的预算。** 令 $\mathbf{x}_k$、$\mathbf{b}_k$ 与 $\mathbf{h}_k$ 表示第 $k$ 块的输入、主体输出和输出，每个方差都在全部元素上取。用一次 `nnx.capture`、`method_outputs=nnx.Intermediate`，收集每一层的输出和每一个主体的输出。第 $k$ 块的输入就是它前一层的输出。:numref:`subsec_activation_stats` 表里的标准差之所以增长，是因为每一块都把自己主体的输出加进这条流。测量

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   对每一块吻合得有多紧，并说出这个方程漏掉的那一项。
2. [code] **随机种子与数据加载。** ● 用普通 Python 模拟一条四工作进程的输入流水线：把一个有 64 个样例、20 个特征的数据集分成四片，每个工作进程一片，并让每个工作进程用 `jax.random.normal` 给自己的样例加上高斯（Gaussian）噪声。
    1. 用 `jax.random.split(key, 4)` 把一个基键拆成按工作进程的键，再用 `jax.random.fold_in` 把轮号折进去，由此得到噪声的键。验证从同一个基键出发的两次运行产生相同的噪声。然后把工作进程数减到两个，检查每个样例是否仍然收到相同的噪声。
    1. 改为把轮号折进基键，再折进样例的下标，来得到每个样例的键。把两项检查都重做一遍，并解释哪一种派生使一个样例的噪声与样例如何分配给工作进程无关。
3. [code] **发散监视器。** ● 把 :numref:`subsec_nan_finder` 的有限性检查变成按步的训练监视。重建 `net`，用学习率为 1 的 SGD，在它的输出与标准正态目标之间的均方误差上训练，使用一批固定的 256 个标准正态输入。报告某一层的输出第一次非有限的那一步，以及按深度算的第一个这样的层。每一步也检查损失，并报告它是否在任何层的输出之前就变成非有限。
4. [code] **梯度范数。** ● 重建 `net`，把它残差块内部每一个线性层的核乘以 3，并用一个固定批量上的输出均方作为损失。
    1. 像本节这样计算每一块输出梯度的范数，并从 `nnx.grad` 返回的那棵树计算每一块的参数梯度范数。把两族范数对深度作图。
    1. 用线性层的输入和它的输出梯度，写出该层核的梯度。用这个式子解释为什么两条深度剖面不同，并说明要监视爆炸的反向信号，该看哪一族。
   :exlabel:`ex_reproducibility-inspection-gradient-norms`
:end_tab:

[讨论](https://d2l.discourse.group/t/36759)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §5.8]{.kicker}

可复现性、调试与模型检查<br>**伪随机数生成器的随机种子与键 · 数据加载器的工作进程 · 不可结合的图形处理器原子运算 · 前向与反向钩子**
:::
:::

::: {.slide title="为何可复现性与模型检查属于一起（Why Reproducibility and Model Inspection Belong Together）"}
[科学有效性对照捉缺陷]{.kicker}

::: {.cols .vc}
::: {.col}
- **0.3 个点的准确率收益是真的，还是随机噪声？** 把*完全相同*的 Fashion-MNIST 训练脚本跑五次，彼此只差随机种子，准确率就跨过 $1\text{--}4$ 个百分点。
- **为什么损失在第 40,000 步变成 `NaN`？** 调试后期的崩溃，需要复现那条确切的轨迹，并用非侵入的钩子检查各层的激活和梯度。
:::

::: {.col .fig .big}
@fig:ch05-bg-repro-vs-debug
:::
:::
:::

::: {.slide title="随机性从哪里进入深度学习流水线（Where Randomness Enters a Deep Learning Pipeline）"}
[五个随机的入口]{.kicker}

::: {.cols .vc}
::: {.col}
- **模型与层的随机性：** 权重初始化（$\mathbf{W}_0$）和随机的前向掩码（暂退法的 $\boldsymbol{\xi}_j$）。
- **数据与工作进程的随机性：** 每一轮的小批量打乱、随机的数据增广，以及派生出的多进程数据加载器工作进程（除非按工作进程重新播种，它们会克隆相同的 NumPy 随机数生成器状态）。
:::

::: {.col .fig .big}
@fig:ch05-bg-five-rng-sources
:::
:::
:::

::: {.slide title="播种让训练轨迹逐位重复（Seeding Repeats a Training Trajectory Bit for Bit）" except="tensorflow"}
[全局随机种子对照显式的键]{.kicker}

当我们给循环碰到的每一个伪随机数生成器都播种时，两次 `seed=0` 的运行会给出直到最后一位都相同的损失和权重：

@!reproducibility-inspection-seeds-and-randomness

- **覆盖范围的提醒：** 框架的随机种子**并不会**给 Python 的 `random` 或 NumPy 的 `np.random` 播种——如果数据集用了 NumPy，也要显式给它播种。
:::

::: {.slide title="播种让训练轨迹逐位重复（Seeding Repeats a Training Trajectory Bit for Bit）" only="tensorflow"}
[全局随机种子对照显式的键]{.kicker}

当我们给循环碰到的每一个伪随机数生成器都播种时，两次 `seed=0` 的运行会给出直到最后一位都相同的损失和权重：

@!reproducibility-inspection-seeds-and-randomness

- **覆盖范围的提醒：** `tf.keras.utils.set_random_seed` 一起给 Python 的 `random`、NumPy 的 `np.random` 和 TensorFlow 播种；单独的 `tf.random.set_seed` 只覆盖 TensorFlow。
:::

::: {.slide title="私有的生成器对象防止流被耦在一起（Private Generator Objects Prevent Stream Coupling）"}
[隔离随机流]{.kicker}

::: {.cols .vc}
::: {.col}
- 一个私有的**生成器对象**（或一个拆出来的键）把一条随机流隔离开，于是多加一次调试调用，永远不会挪动下游的权重或批量：

@reproducibility-inspection-generator-objects
:::

::: {.col .fig}
@fig:ch05-bg-private-generators
:::
:::
:::

::: {.slide title="多工作进程 DataLoader 的派生缺陷（The Multi-Worker DataLoader Fork Bug）" only="pytorch,mxnet"}
[为何派生出的工作进程会重复随机抽取]{.kicker}

当 `DataLoader` 经由操作系统的 `fork` 派生出 `num_workers=2` 个进程时，每个工作进程都继承数据集上任何 `np.random.default_rng()` 属性的一个相同克隆：

@!reproducibility-inspection-dataloader-workers-2

- **各工作进程的批量相同（第 1 行）：** 如果没有按工作进程重新播种，工作进程 0 和工作进程 1 会生成完全相同的“随机”数，因此第一行里的两个批量是相同的。
- **补救（第 2 行）：** 在 `worker_init_fn` 里用 `get_worker_info().seed` 给每个工作进程的生成器重新播种（或按样例下标 `[base_seed, i]` 播种）。
:::

::: {.slide title="多线程数据流水线里的确定性打乱（Deterministic Shuffling in Multi-Threaded Data Pipelines）" only="tensorflow"}
[给 tf.data 流水线播种]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 TensorFlow 里，`tf.data` 在单个进程内跑并行的工作线程，并在 `.shuffle(buffer_size, seed=0)` 上接受显式的 `seed=`：

@reproducibility-inspection-dataloader-workers-3
:::

::: {.col .fig}
@fig:ch05-bg-private-generators
:::
:::
:::

::: {.slide title="显式的伪随机数键消掉隐藏的工作进程状态（Explicit PRNG Keys Eliminate Hidden Worker State）" only="jax"}
[作为纯值的随机性]{.kicker}

::: {.cols .vc}
::: {.col}
- **无状态的函数式键：** 在 JAX 里，`jax.random.normal(key, shape)` 是 `key` 的一个纯的确定性函数。
- **相互独立的工作进程流：** 经由 `jax.random.split(base_key, num_workers)` 或 `jax.random.fold_in(base_key, idx)` 拆分一个基键，使意外的流重复成为不可能。
:::

::: {.col .fig .big}
@fig:ch05-bg-private-generators
:::
:::
:::

::: {.slide title="在五次运行上测量随机种子之间的方差（Measuring Seed-to-Seed Variance Across Five Runs）"}
[统计上的可复现性]{.kicker}

用五个随机种子（`0..4`）、相同的代码和超参数，把 softmax 回归在 Fashion-MNIST 上训练 3 轮，就会露出随机优化天生的方差：

@!reproducibility-inspection-seed-spread-1

@!reproducibility-inspection-seed-spread-2

- **绝不要相信单个随机种子上的差值：** 最终验证准确率在各随机种子上跨过 $1\text{--}4$ 个百分点；始终报告多个随机种子上的**均值 $\pm$ 标准差**。
:::

::: {.slide title="为何浮点加法不可结合（Why Floating-Point Addition Is Not Associative）"}
[算术上的皱褶]{.kicker}

::: {.cols .vc}
::: {.col}
- 因为每一次浮点加法都舍入到最近的可表示值，$(a + b) + c \neq a + (b + c)$：

@reproducibility-inspection-determinism-and-its-price-1

- **在 $10^8$ 处被淹没：** 在 $10^8$ 附近，相邻的 `float32` 数相距 $8.0$，因此 $10^8 + (-10^8 + 1.0) = 0.0$，而 $(10^8 - 10^8) + 1.0 = 1.0$。
:::

::: {.col .fig}
@fig:ch05-bg-float-nonassociative
:::
:::
:::

::: {.slide title="图形处理器的原子归约与确定性计算核开关（GPU Atomic Reductions and Deterministic Kernel Switches）"}
[为何播过种的图形处理器运行会分叉]{.kicker}

在图形处理器上，成千上万个线程把部分和累进共享的箱子（在 `scatter_add`、`index_add_`、嵌入的反向传播和卷积里），经由**原子加法**，这些加法按线程结束的任意顺序落地：

@!reproducibility-inspection-determinism-and-its-price-2

- **打开逐位的图形处理器确定性：** 打开确定性计算核，会强制一棵固定的归约树，于是连续的图形处理器运行逐位一致。
:::

::: {.slide title="逐位确定性对照科学上的可复现性（Bitwise Determinism vs. Scientific Reproducibility）"}
[逐位可重复性的范围]{.kicker}

::: {.cols .vc}
::: {.col}
- **逐位确定性是本地的调试工具：** 它保证在**一台机器、一种图形处理器架构、一个库版本**上各位相同，以便二分出缺陷或 `NaN` 出现的确切那一步。
- **科学上的可复现性是统计的：** 真正的建模改进必须在多个随机种子上成立（$N \ge 5$），并经得起硬件之间轻微的浮点重新结合。
:::

::: {.col .fig .big}
@fig:ch05-bg-determinism-tiers
:::
:::
:::

::: {.slide title="用执行钩子做非侵入的模型检查（Non-Invasive Model Inspection with Execution Hooks）"}
[从外部观察各层]{.kicker}

调试一个深层网络或一个上了锁的第三方库模型时，去改每一层的 `forward` 方法来插入 `print` 语句是笨拙的。**钩子**从外部把 `__call__` 包在每个子模块的执行周围：

![](../img/bg-hooks.svg){.nostretch width=85%}

- **`forward` 周围的流水线：** 调用 `net(X)` 会运行已注册的前置钩子，执行 `forward(X)`，并把 `(module, inputs, output)` 传给已注册的前向钩子。
:::

::: {.slide title="为检查搭建一个 8 块的残差栈（Building an 8-Block Residual Stack for Inspection）"}
[未缩放的 Xavier 残差栈]{.kicker}

::: {.cols .vc}
::: {.col}
- 我们构造一个 8 块的残差多层感知机（$20 \to 64 \to 8\text{ blocks of width } 64 \to 10$），用 Xavier 均匀权重和零偏置初始化。
:::

::: {.col .fig}
@fig:ch05-bg-xavier-res-15x
:::
:::
:::

::: {.slide title="代码中的 8 块残差栈（The 8-Block Residual Stack in Code）"}
[未缩放的 Xavier 残差栈]{.kicker}

@-reproducibility-inspection-hooks-looking-inside
:::

::: {.slide title="沿深度刻画激活的标准差（Profiling Activation Standard Deviations Across Depth）"}
[前向钩子诊断]{.kicker}

给每一个顶层模块挂上一个前向钩子，就能在 256 个标准正态输入的一次前向传播里，捕获全部 10 层上激活增长的剖面：

::: {.cols .vc}
::: {.col}
@!reproducibility-inspection-capturing-activation-statistics
:::

::: {.col}
- **各块稳步增长：** 输出标准差在 $20 \to 64$ 输入层之后从 $\approx 0.7$ 开始，并稳步爬到第八个残差块之后的 $\approx 3.2\text{--}4.5$。
- **模型零修改：** 从外部捕获中间输出，干净地记下每一块的输出尺度，而不修改层的定义。
:::
:::
:::

::: {.slide title="为何 Xavier 残差块每块增长 √1.5 ≈ 1.22（Why Xavier Residual Blocks Grow by √1.5 ≈ 1.22 per Block）"}
[对钩子测量的解析核对]{.kicker}

::: {.cols .vc}
::: {.col}
$$\text{Var}[\mathbf{h}_k] \approx \text{Var}[\mathbf{x}_k] + \frac{1}{2}\text{Var}[\mathbf{x}_k] = 1.5\,\text{Var}[\mathbf{x}_k]$$

- **为何主体贡献 $\frac{1}{2}\text{Var}[\mathbf{x}_k]$：** 第一个 $64 \to 64$ 的 Xavier 层保持方差（$1\times$），ReLU 把均方减半（$\frac{1}{2}\times$），第二个 Xavier 层再把这一半保持住（$\frac{1}{2}\times$）。
- **与钩子精确吻合：** 从 $\approx 0.69$ 出发，八块上每次乘以 $\sqrt{1.5} \approx 1.225$，预言 $0.69 \times 1.5^4 \approx 3.5$。
:::

::: {.col .fig}
@fig:ch05-bg-xavier-res-15x
:::
:::
:::

::: {.slide title="不泄漏钩子的两条金科（Two Golden Rules for Leak-Free Hooks）" only="pytorch,mxnet"}
[防止自动微分的内存泄漏]{.kicker}

::: {.cols .vc}
::: {.col}
1. **存下的张量始终 `.detach()`（或经由 `.item()` 取出标量）：** 把活的激活张量 `output` 直接追加进一个 Python 列表，会把整张反向计算图跨步留在图形处理器内存里。
2. **结束时始终卸掉钩子句柄（`h.remove()` / `h.detach()`）：** 在 `finally` 块里注销回调，使它们不会在以后的前向传播里继续存在。
:::

::: {.col .fig .big}
@fig:ch05-bg-hook-memory-leak
:::
:::
:::

::: {.slide title="一次前向传播定位第一个 NaN 层（Pinpointing the First NaN Layer in One Forward Pass）"}
[自动的 NaN 陷阱]{.kicker}

因为前向钩子严格按执行顺序触发，给每一个叶层挂上有限性检查（`isfinite(output).all()`），就会立刻停下，并说出第一个发出 `inf` 或 `NaN` 的层：

@!reproducibility-inspection-a-nan-finder
:::

::: {.slide title="沿深度监视反向梯度的范数（Monitoring Backward Gradient Norms Across Depth）"}
[反向钩子与梯度流]{.kicker}

在反向传播期间检查每个残差块输出处的梯度范数，露出的正是前向激活增长的镜像：

@!reproducibility-inspection-backward-hooks-and-beyond

- **反向放大（每块 $\times 1.2\text{--}1.4$）：** 因为每个残差块的反向这一趟把分支的雅可比（Jacobian）加回跳跃连接，输出梯度的范数从第 8 块向第 1 块走时增长 $5\text{--}6\times$。
:::

::: {.slide title="概念检查：确定性、方差增长与钩子（Concept Check: Determinism, Variance Growth & Hooks）"}
[概念检查]{.kicker}

用下面三个问题检验你的诊断功夫：

1. 一段训练脚本在顶部用 `0` 给框架的伪随机数生成器播种。在数据集的 `__getitem__` 里，它用 `__init__` 里创建的 `self.rng = np.random.default_rng()` 加上高斯噪声。两次单进程运行会对上吗？`fork` 之下 4 个数据加载器工作进程又会怎样？
2. 在我们这个 Xavier 初始化的残差栈里，激活标准差每块增长 $\sqrt{1.5} \approx 1.225$。经过多少块 $k$ 之后，激活标准差会超过输入之后那个值的 $100\times$？
3. 如果一个前向钩子每一步都执行 `history.append(output)` 而不调用 `.detach()`，训练期间图形处理器内存会怎样？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **单进程运行会对不上**，因为 `np.random.default_rng()` 抽取新的操作系统熵，无视框架的随机种子。**4 个派生出的工作进程都会继承 `self.rng` 的相同克隆**，并施加相同的噪声。
2. **$1.5^{k/2} \ge 100 \implies k \ge \frac{2 \ln 100}{\ln 1.5} \approx 22.7$（23 块）。**
3. **内存不足（out-of-memory, OOM）崩溃：** 每一个 `output` 都把自己的整张自动微分图和中间激活永远留在 `history` 里。
:::
:::

::: {.slide title="小结：可复现性、调试与检查（Summary: Reproducibility, Debugging, and Inspection）"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **伪随机数生成器的播种与统计：** 给框架、NumPy、Python 的 `random` 和数据加载器的工作进程播种；在 $N \ge 5$ 个随机种子上报告均值 $\pm$ 标准差。
- **逐位确定性：** 打开确定性的图形处理器计算核，在二分缺陷时，用顺序固定的归约替换不可结合的并行原子加法。
- **执行钩子：** 从外部捕获前向激活和反向梯度（存下的张量要断开，结束时卸掉句柄），以刻画尺度，并套住第一个发出 `NaN` 的层。
:::

::: {.col .fig .big}
@fig:ch05-bg-repro-summary
:::
:::
:::
