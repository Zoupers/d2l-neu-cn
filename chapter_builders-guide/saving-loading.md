```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 保存、加载与预训练权重（Saving, Loading, and Pretrained Weights）
:label:`sec_read_write`

一个已经训练（training）好的神经网络（neural network）脆弱得令人意外：它只存在于训练它的那个进程的内存（memory）里。那个进程一旦终止——无论是脚本跑完、撞上错误、踢掉了服务器的电源线，还是跑在可抢占的云实例上——每一个学到的权重（weight）都会消失，除非已经写到磁盘。对前面几章的玩具模型，丢掉进度不过是几分钟。到了现在的规模，它可能抹掉数周的计算量；硬件故障也不是罕见的例外，而是常态。在最多 16,384 块图形处理器（graphics processing unit, GPU）上预训练（pretraining）Llama 3 405B 的 54 天里，Meta 记录了 419 次意外中断，大约每三小时一次 :cite:`Grattafiori.Dubey.Jauhri.ea.2024`。没有可靠的检查点（checkpoint）和从检查点恢复的能力，那种规模的一次运行根本无法跑完。

保存权重还有第二个、同样无处不在的用途：把训练好的模型（model）分享出去，让别人做推理（inference）或微调（fine-tuning），而不必从头再训一遍（:numref:`sec_fine_tuning`）。两条工作流提出同样的实际问题：究竟该把什么写上磁盘，哪些文件格式加载起来是安全的，以及该如何核验权重与架构（architecture）相符。

*该*保存什么，答案直接来自 :numref:`sec_parameters`。模型由代码加上状态（state）组成：代码定义架构和前向传播（forward pass），*状态*则是训练产生的具名张量（tensor）的集合，参数（parameter）和缓冲（buffer）都在其中。我们只序列化（serialization）状态，把名字映射到张量，再在代码里实例化架构、把这些张量加载回去，从而重建模型。要恢复一次被打断的训练，还需要更多：除了模型权重，还得保存优化器（optimizer）状态（例如 Adam 的运行矩（moment））、随机数生成器（random-number generator, RNG）的状态、步数计数器，以及架构配置（configuration）。因此一份训练检查点要比一份推理用的权重文件大上好几倍。

在这一节的动手部分里，我们先检视并序列化模型状态，再把不安全的 pickle 文件与安全的 `safetensors` 格式对照，构造一份能够逐位恢复的原子（atomic）训练检查点，最后把预训练的 ResNet-50 权重加载进改过的架构，并核验缺失键（missing key）与意外键（unexpected key）。

```{.python .input #saving-loading-saving-loading-and-pretrained-weights}
%%tab mxnet
import json
import os
import struct
from collections import Counter
from dataclasses import asdict, dataclass
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from safetensors.numpy import load_file, save_file
npx.set_np()
```

```{.python .input #saving-loading-saving-loading-and-pretrained-weights}
%%tab pytorch
import json
import os
import struct
from collections import Counter
from dataclasses import asdict, dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50, ResNet50_Weights
from safetensors.torch import load_file, save_file
```

```{.python .input #saving-loading-saving-loading-and-pretrained-weights}
%%tab tensorflow
import json
import struct
from collections import Counter
from dataclasses import asdict, dataclass
import numpy as np
import tensorflow as tf
from safetensors.tensorflow import load_file, save_file
```

```{.python .input #saving-loading-saving-loading-and-pretrained-weights}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #saving-loading-saving-loading-and-pretrained-weights-1}
%%tab jax
import json
import orbax.checkpoint as ocp
import os
import struct
from collections import Counter
from d2l.nnx_resnet import ResNet50
from dataclasses import asdict, dataclass
from flax import traverse_util
from safetensors.flax import load_file, save_file
```

## 模型状态（Model State）

模型里有几十乃至几百个张量，保存它就要存下一份从名字到张量的映射。每个框架（framework）都靠遍历模块（module）树自动生成这份映射（:numref:`sec_model_construction`），用从根出发的路径给每个张量做键。下面我们检视一个简单的、带 256 个隐藏单元（hidden unit）的单隐藏层（hidden layer）多层感知机（multilayer perceptron, MLP）的状态。

:begin_tab:`mxnet, pytorch`
`collect_params()` 和 `state_dict()` 把点分路径（`hidden.weight`、`output.bias`）映射到参数和缓冲：
:end_tab:

:begin_tab:`tensorflow`
`net.weights` 列出各自携带层树 `path`（`mlp/hidden/kernel`）的变量，并用显式的 `name=` 让路径保持确定：
:end_tab:

:begin_tab:`jax`
`nnx.state` 返回一棵嵌套的状态树，键是模块属性路径（`hidden.kernel`、`output.bias`）：
:end_tab:
```{.python .input #saving-loading-state-not-code-2}
%%tab mxnet
class MLP(nn.Block):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Dense(256, activation='relu', in_units=20)
        self.output = nn.Dense(10, in_units=256)

    def forward(self, x):
        return self.output(self.hidden(x))

net = MLP()
net.initialize()
X = mnp.random.uniform(size=(2, 20))
Y = net(X)
{name: p.shape for name, p in net.collect_params().items()}
```

```{.python .input #saving-loading-state-not-code-2}
%%tab pytorch
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(20, 256)
        self.output = nn.Linear(256, 10)

    def forward(self, x):
        return self.output(F.relu(self.hidden(x)))

net = MLP()
X = torch.randn(2, 20)
Y = net(X)
{name: tuple(t.shape) for name, t in net.state_dict().items()}
```

```{.python .input #saving-loading-state-not-code-2}
%%tab tensorflow
class MLP(tf.keras.Model):
    def __init__(self):
        super().__init__(name='mlp')
        self.hidden = tf.keras.layers.Dense(256, name='hidden')
        self.out = tf.keras.layers.Dense(10, name='output')

    def call(self, x):
        return self.out(tf.nn.relu(self.hidden(x)))

net = MLP()
X = tf.random.normal((2, 20))
Y = net(X)
{v.path: tuple(v.shape) for v in net.weights}
```

```{.python .input #saving-loading-state-not-code-2}
%%tab jax
class MLP(nnx.Module):
    def __init__(self, rngs):
        self.hidden = nnx.Linear(20, 256, rngs=rngs)
        self.output = nnx.Linear(256, 10, rngs=rngs)

    def __call__(self, x):
        return self.output(nnx.relu(self.hidden(x)))

net = MLP(nnx.Rngs(d2l.get_key()))
X = jax.random.normal(d2l.get_key(), (2, 20))
Y = net(X)
params = nnx.state(net, nnx.Param)
[(path, tuple(value.shape)) for path, value in params.flat_state()]
```

注意，这份状态字典记下的是名字、形状（shape）和数值，此外什么都没有。它完全不包含 `MLP` 这个类、前向逻辑，或激活函数（activation function）。因此恢复模型需要一段 Python 代码，把完全匹配的名字和形状重新造出来：哪怕只是把属性从 `output` 改名为 `head`，映射也会断开，尽管算出来的函数一模一样。本节后面会说明怎样抓住并诊断这种对不上。

## Pickle 与 safetensors（Pickle and safetensors）

检查点文件如果从不离开你自己的磁盘，几乎任何序列化格式都够用。可是一旦你从公共仓库下载预训练权重，或者接受别人给的检查点，就出现一个安全问题：加载那个文件，会不会在你的机器上执行任意代码？不幸的是，用 Python 默认的序列化格式，答案是会。

### 加载时执行代码（Code Execution on Load）

Python 内置的 `pickle` 模块存的不是被动数据：它存的是一段重建 Python 对象的字节码程序，反序列化时会*执行*这段程序，于是它可以调用任何能够导入的函数。任何一个类都可以通过 `__reduce__` 定制 pickle 所执行的内容，返回一个可调用对象及其参数。下面的 `Tripwire` 例子只是无害地调用 `print`；一份恶意的检查点同样可以轻易调用 `os.system`。

```{.python .input #saving-loading-code-execution-on-load-1}
class Tripwire:
    def __reduce__(self):  # pickle calls print(...) to rebuild the object
        return (print, ('*** payload executed while loading ***',))
```

:begin_tab:`mxnet, tensorflow, jax`
只要保存的不是基本的 Python 对象，NumPy 就会用到 `pickle`；以 `allow_pickle=True` 加载时，载荷会立刻执行：
:end_tab:

:begin_tab:`pytorch`
`torch.save` 写出的是一份 pickle 归档；以 `weights_only=False` 加载（PyTorch 2.6 之前的默认值）时，载荷会立刻执行：
:end_tab:
```{.python .input #saving-loading-safetensors-the-interchange-format-1}
%%tab mxnet, tensorflow, jax
np.save('tripwire.npy', np.array(Tripwire(), dtype=object))  # pickled
_ = np.load('tripwire.npy', allow_pickle=True)  # the payload runs here
```

```{.python .input #saving-loading-safetensors-the-interchange-format-1}
%%tab pytorch
torch.save(Tripwire(), 'tripwire.pt')
_ = torch.load('tripwire.pt', weights_only=False)  # the payload runs here
```

默认情况下，这些加载器会拒绝任意的 Python 对象：

:begin_tab:`mxnet, tensorflow, jax`
除非 `allow_pickle=True`，否则 `np.load` 拒绝 pickle。
:end_tab:

:begin_tab:`pytorch`
从 PyTorch 2.6 起，`torch.load` 默认 `weights_only=True`。
:end_tab:

```{.python .input #saving-loading-safetensors-the-interchange-format-2}
%%tab mxnet, tensorflow, jax
try:
    np.load('tripwire.npy')  # allow_pickle=False, the default
except ValueError as e:
    print(type(e).__name__, e)
```

```{.python .input #saving-loading-safetensors-the-interchange-format-2}
%%tab pytorch
try:
    torch.load('tripwire.pt')  # weights_only=True, the default
except Exception as e:
    print(type(e).__name__, str(e).split('.')[0])
```

受限的反序列化器能保护你，前提只是它们的允许列表里没有漏洞；历史上的漏洞甚至绕过了加固过的受限加载器。一种根本*不能*编码可执行指令的文件格式，从设计上就消掉了整块攻击面。

:begin_tab:`pytorch`
PyTorch 的 `weights_only` 模式就是这样一种受限加载器。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 自己的检查点和 Keras 的 `.weights.h5` 文件里没有 pickle。整个模型的 `.keras` 归档却可以携带代码，也就是 `Lambda` 层的函数；除非传入 `safe_mode=False`，否则 Keras 拒绝运行它。
:end_tab:

### safetensors 格式（The safetensors Format）

*safetensors* 格式只存原始张量数据和元数据（metadata），绝不存代码。它的二进制布局只有三段紧挨着的内容（:numref:`fig_bg_safetensors_layout`）：一个给出头长度的 8 字节小端（little-endian）整数，一段 UTF-8 的 JSON 头，把每个张量的名字映射到数据类型（dtype）、形状和字节偏移，以及首尾相接打包的原始张量缓冲。加载时执行的代码为零；读取器只是校验 JSON 头，并检查每一段字节区间都落在文件之内。还有一个系统上的额外好处：事先知道精确的字节偏移，就能做内存映射（memory mapping, mmap），并随机访问单个张量，而不必读完整份文件。它与框架无关，而且很快，已经成为 Hugging Face Hub 上分发权重的标准格式。

![下方多层感知机的 safetensors 文件，画成一条字节带：8 字节的长度，带有每个张量的数据类型、形状与字节区间的 JSON 头，以及按名字顺序首尾相接的四个张量的原始字节。数据下方的偏移，就是头里记录的区间。](../img/bg-safetensors-layout.svg)
:label:`fig_bg_safetensors_layout`

我们把多层感知机的状态存进 `mlp.safetensors`，再加载到一个全新的副本里，并核验两个实例的输出完全相同。

```{.python .input #saving-loading-safetensors-the-interchange-format-3}
%%tab mxnet
state = {name: p.data().asnumpy() for name, p in net.collect_params().items()}
save_file(state, 'mlp.safetensors')
clone = MLP()
clone.load_dict({name: mnp.array(v)
                 for name, v in load_file('mlp.safetensors').items()})
(clone(X) == Y).all()
```

```{.python .input #saving-loading-safetensors-the-interchange-format-3}
%%tab pytorch
save_file(net.state_dict(), 'mlp.safetensors')
clone = MLP()
clone.load_state_dict(load_file('mlp.safetensors'))
torch.equal(clone(X), Y)
```

```{.python .input #saving-loading-safetensors-the-interchange-format-3}
%%tab tensorflow
save_file({v.path: v for v in net.weights}, 'mlp.safetensors')
clone = MLP()
clone(X)                                   # build the variables first
restored = load_file('mlp.safetensors')
for v in clone.weights:
    v.assign(restored[v.path])
bool(tf.reduce_all(clone(X) == Y))
```

```{.python .input #saving-loading-safetensors-the-interchange-format-3}
%%tab jax
def to_flat(tree):
    return {'.'.join(path): value
            for path, value in traverse_util.flatten_dict(tree).items()}

def from_flat(flat):
    return traverse_util.unflatten_dict(
        {tuple(name.split('.')): value for name, value in flat.items()})

save_file(to_flat(nnx.to_pure_dict(params)), 'mlp.safetensors')
clone = MLP(nnx.Rngs(d2l.get_key()))
clone_params = nnx.state(clone, nnx.Param)
nnx.replace_by_pure_dict(clone_params, from_flat(load_file('mlp.safetensors')))
nnx.update(clone, clone_params)
bool(jnp.array_equal(clone(X), Y))
```

这一来一回是逐位精确的。更好的是，因为头就是放在固定偏移处的普通 JSON，我们只用 Python 标准库就能查看文件内容：

```{.python .input #saving-loading-safetensors-the-interchange-format-4}
with open('mlp.safetensors', 'rb') as f:
    n = struct.unpack('<Q', f.read(8))[0]  # header length, little-endian
    header = json.loads(f.read(n))
print('header length:', n, 'bytes')
for name, entry in sorted(header.items(), key=lambda e: e[1]['data_offsets']):
    print(f"{name:18s} {entry['dtype']} {str(entry['shape']):10s} "
          f"bytes {entry['data_offsets']}")
```

每一段字节区间都等于张量的元素个数乘以 4 字节（`F32` 即 float32）：256 个元素的隐藏层偏置（bias）占据开头的 1,024 字节，$256 \times 20 = 5{,}120$ 个元素的隐藏层权重占据接下来的 20,480 字节，每一块都紧挨着上一块的结尾开始——纯粹的张量数据，里面没有任何藏着的代码。

在你自己机器上的私人草稿检查点，用框架原生格式完全没问题。一旦权重跨过信任边界——发布给用户，或从网上下载——就用 safetensors 这种不含代码的格式，并配上密码学校验和（checksum），好让接收方能核验完整性。

## 训练检查点（Training Checkpoints）

一份光秃秃的权重文件够推理用，但*不够*用来恢复训练。原因在于有状态的优化。现代的深度学习（deep learning）运行大多使用 *Adam*（:numref:`sec_adam`），它为每个参数跟踪两份运行平均（:numref:`sec_parameters`）：梯度（gradient）$\mathbf{g}$ 的 $\mathbf{m}$，以及其逐元平方 $\mathbf{g} \odot \mathbf{g}$ 的 $\mathbf{v}$。更新时，每个参数都沿着平滑后的梯度的反方向走，而近期梯度一直很大的地方，这一步会被缩小：

$$
\mathbf{w} \leftarrow \mathbf{w} - \eta\,
\frac{\hat{\mathbf{m}}}{\sqrt{\hat{\mathbf{v}}} + \epsilon}.
$$
:eqlabel:`eq_saving_adam`

这里 $\eta$ 是学习率（learning rate），$\epsilon$ 是一个小常数（通常为 $10^{-8}$），除法和平方根都逐元进行，帽子表示补偿零初始化（initialization）的偏置校正因子（推导见 :numref:`sec_adam`）。关键在于，$\mathbf{m}$ 和 $\mathbf{v}$ 编码了优化的历史：丢掉它们，Adam 的表现就好像训练刚刚从头开始。

因此，一份真正能恢复的训练检查点要装下五个不同的部分（:numref:`fig_bg_checkpoint_contents`）：（1）模型状态（参数和缓冲）；（2）优化器状态（$\mathbf{m}$ 和 $\mathbf{v}$）；（3）随机数生成器的状态，好让小批量（minibatch）的打乱和暂退法（dropout）无缝继续；（4）支配 Adam 偏置校正以及任何学习率调度的步数计数器；（5）重建架构所需的模型配置。梯度被省掉，因为下一步会立刻重算它们。于是 fp32 的 Adam 训练期间每个参数所持有的 16 字节里，留下 12 字节（:numref:`sec_parameters`），也就是权重加上两个矩。所以一个 80 亿参数模型的可恢复检查点重达 96 GB：是它 32 GB 的 fp32 权重的三倍，也是它 16 GB 的 bf16 推理文件的六倍（:numref:`sec_numerics`）。

![检查点文件的五个隔间，每个都用箭头配上恢复时它所还原的内容：模型状态对应权重，优化器状态对应 Adam 的两份运行平均，RNG 状态对应数据顺序与暂退法，步数对应调度中的位置，配置对应架构。](../img/bg-checkpoint-contents.svg)
:label:`fig_bg_checkpoint_contents`

做检查点还必须*崩溃安全*（crash-safe）：就地覆盖一份已有的检查点，一旦作业写到一半死掉，新旧两版都可能丢掉。我们改为先写到临时文件，写完再用原子的重命名盖到目标上，从而保证任何读取者看到的要么是完整的上一份检查点，要么是完整的新一份。重命名防的是进程崩溃。要扛过断电，还得对文件及其目录做 `os.fsync`，练习里会把它补上。

:begin_tab:`mxnet`
我们把 `.params`（模型）、`.states`（Trainer 的 pickle，只从可信磁盘加载）和 `.json`（步数、配置，以及 NumPy 的 RNG 状态）写到 `.tmp` 文件，再用 `os.replace` 原子地逐个替换。每个文件的替换是原子的，但这三个文件作为一组并不是：两次重命名之间若崩溃，就会把新参数配上旧的优化器状态。练习里会造一份清单来补上这个缺口。
:end_tab:

:begin_tab:`pytorch`
我们把模型状态、优化器状态、步数、`asdict(cfg)`，以及 CPU、CUDA 和 `torch.Generator` 的 RNG 状态，装进一个只含纯张量和基本类型、因而与 `weights_only=True` 兼容的字典，经由 `.tmp` 文件和 `os.replace` 保存：
:end_tab:
```{.python .input #saving-loading-checkpointing-a-training-run-1}
%%tab mxnet
def save_checkpoint(prefix, model, trainer, step, cfg=None, rng=None):  #@save
    """Replace each component of a resumable MXNet checkpoint."""
    meta = {'step': step}
    if cfg is not None:
        meta['cfg'] = asdict(cfg)
    if rng is not None:                        # a NumPy random generator
        meta['rng'] = rng.bit_generator.state
    model.save_parameters(prefix + '.params.tmp')
    trainer.save_states(prefix + '.states.tmp')
    with open(prefix + '.json.tmp', 'w') as f:
        json.dump(meta, f)
    for ext in ('.params', '.states', '.json'):
        os.replace(prefix + ext + '.tmp', prefix + ext)

def load_checkpoint(prefix, model, trainer=None, rng=None):  #@save
    """Restore the state written by save_checkpoint; return the metadata."""
    model.load_parameters(prefix + '.params')
    if trainer is not None:
        trainer.load_states(prefix + '.states')
    with open(prefix + '.json') as f:
        meta = json.load(f)
    if rng is not None:
        rng.bit_generator.state = meta['rng']
    return meta
```

```{.python .input #saving-loading-checkpointing-a-training-run-1}
%%tab pytorch
def save_checkpoint(path, model, optimizer, step, cfg=None, rng=None):  #@save
    """Atomically write a resumable training checkpoint."""
    ckpt = {'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'step': step,
            'cpu_rng': torch.get_rng_state()}
    if cfg is not None:
        ckpt['cfg'] = asdict(cfg)
    if rng is not None:                        # a torch.Generator
        ckpt['rng'] = rng.get_state()
    if torch.cuda.is_available():
        ckpt['cuda_rng'] = torch.cuda.get_rng_state_all()
    tmp = path + '.tmp'
    torch.save(ckpt, tmp)
    os.replace(tmp, path)

def load_checkpoint(path, model, optimizer=None, rng=None):  #@save
    """Restore the state written by save_checkpoint; return the raw dict."""
    ckpt = torch.load(path, weights_only=True)
    model.load_state_dict(ckpt['model'])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt['optimizer'])
    if rng is not None:
        rng.set_state(ckpt['rng'])
    torch.set_rng_state(ckpt['cpu_rng'])
    if torch.cuda.is_available() and 'cuda_rng' in ckpt:
        torch.cuda.set_rng_state_all(ckpt['cuda_rng'])
    return ckpt
```

为了测试从检查点恢复，我们用 Adam（$\eta = 0.05$）训练一个有 64 个隐藏单元的小型多层感知机回归器（regressor），数据是 256 个 20 维的带噪声线性样本，并用一个播种为 0 的专用随机数生成器抽取 64 个样本的小批量，使小批量的顺序成为检查点状态的一部分。和 :numref:`sec_model_construction` 里一样，一个 `Config` 数据类收下全部架构和训练超参数（hyperparameter），让它们直接待在检查点里面。

```{.python .input #saving-loading-training-checkpoints-1}
@dataclass
class Config:
    num_inputs: int = 20
    num_hiddens: int = 64
    num_outputs: int = 1
    batch_size: int = 64
    lr: float = 0.05
```

我们训练 200 步，写下一份检查点，并立刻把同一次运行再继续 5 步，得到不被打断的 205 步基准。每次调用 `train` 都会在每一步更新之前记下小批量损失（loss）。

:begin_tab:`tensorflow`
`tf.train.Checkpoint` 把模型、优化器、步数变量和 `tf.random.Generator` 捆进带编号的检查点文件（`run-tf-1` 等），并配上一份 `.cfg.json` 配置文件。有可见的 GPU 时，TensorFlow 会在 GPU 上跑这些运算；而在 GPU 上，它并不按固定顺序累加一个偏置的梯度各项，于是两次运行可能在最后几位上不同，所以 `train` 跑在 CPU 上：
:end_tab:

:begin_tab:`jax`
我们把模型状态树、优化器状态树、伪随机数生成器（pseudorandom number generator, PRNG）的键数组、步数和配置字典装进一个字典，并通过 Orbax（`ocp.StandardCheckpointer`）原子地保存：
:end_tab:

```{.python .input #saving-loading-checkpointing-a-training-run-2}
%%tab mxnet
def build(cfg):
    net = nn.Sequential()
    net.add(nn.Dense(cfg.num_hiddens, activation='relu',
                     in_units=cfg.num_inputs),
            nn.Dense(cfg.num_outputs, in_units=cfg.num_hiddens))
    net.initialize(init.Xavier())           # biases start at zero
    return net

cfg = Config()
data = mnp.random.normal(size=(256, cfg.num_inputs))
target = (data @ mnp.random.normal(size=(cfg.num_inputs, 1))
          + 0.1 * mnp.random.normal(size=(256, 1)))

def train(model, trainer, rng, num_steps):
    losses = []
    for _ in range(num_steps):
        idx = mnp.array(rng.integers(len(data), size=cfg.batch_size),
                        dtype='int32')
        with autograd.record():
            l = ((model(data[idx]) - target[idx]) ** 2).mean()
        l.backward()
        trainer.step(batch_size=1)           # the loss is already a mean
        losses.append(l)
    return [float(l) for l in losses]

net = build(cfg)
trainer = gluon.Trainer(net.collect_params(), 'adam',
                        {'learning_rate': cfg.lr})
rng = np.random.default_rng(0)              # draws the minibatches
train(net, trainer, rng, 200)
path = 'run-mx'
save_checkpoint(path, net, trainer, step=200, cfg=cfg, rng=rng)
uninterrupted = train(net, trainer, rng, 5)
```

```{.python .input #saving-loading-checkpointing-a-training-run-2}
%%tab pytorch
def build(cfg):
    net = nn.Sequential(nn.Linear(cfg.num_inputs, cfg.num_hiddens),
                        nn.ReLU(),
                        nn.Linear(cfg.num_hiddens, cfg.num_outputs))
    for layer in (net[0], net[2]):
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
    return net

cfg = Config()
data = torch.randn(256, cfg.num_inputs)
target = data @ torch.randn(cfg.num_inputs, 1) + 0.1 * torch.randn(256, 1)
loss = nn.MSELoss()

def train(model, opt, rng, num_steps):
    losses = []
    for _ in range(num_steps):
        idx = torch.randint(len(data), (cfg.batch_size,), generator=rng)
        opt.zero_grad()
        l = loss(model(data[idx]), target[idx])
        l.backward()
        opt.step()
        losses.append(l.detach())
    return [l.item() for l in losses]

net = build(cfg)
opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
rng = torch.Generator().manual_seed(0)      # draws the minibatches
train(net, opt, rng, 200)
path = 'run.pt'
save_checkpoint(path, net, opt, step=200, cfg=cfg, rng=rng)
uninterrupted = train(net, opt, rng, 5)
```

```{.python .input #saving-loading-checkpointing-a-training-run-2}
%%tab tensorflow
def build(cfg):
    net = tf.keras.Sequential([             # biases start at zero
        tf.keras.layers.Dense(cfg.num_hiddens, activation='relu',
                              kernel_initializer='glorot_uniform'),
        tf.keras.layers.Dense(cfg.num_outputs,
                              kernel_initializer='glorot_uniform')])
    net(tf.zeros((1, cfg.num_inputs)))          # build the variables
    return net

cfg = Config()
data = tf.random.normal((256, cfg.num_inputs))
target = (data @ tf.random.normal((cfg.num_inputs, 1))
          + 0.1 * tf.random.normal((256, 1)))
loss = tf.keras.losses.MeanSquaredError()

def train(model, opt, rng, num_steps):
    losses = []
    with tf.device('/CPU:0'):                   # bitwise repeatable
        for _ in range(num_steps):
            idx = rng.uniform((cfg.batch_size,), maxval=len(data),
                              dtype=tf.int32)
            with tf.GradientTape() as tape:
                l = loss(tf.gather(target, idx), model(tf.gather(data, idx)))
            opt.apply_gradients(zip(tape.gradient(l, model.trainable_variables),
                                    model.trainable_variables))
            losses.append(l)
    return [float(l) for l in losses]

net = build(cfg)
opt = tf.keras.optimizers.Adam(cfg.lr)
rng = tf.random.Generator.from_seed(0)      # draws the minibatches
train(net, opt, rng, 200)
ckpt = tf.train.Checkpoint(model=net, optimizer=opt, step=tf.Variable(200),
                           rng=rng)
path = ckpt.save('run-tf')                  # a numbered save: 'run-tf-1'
with open(path + '.cfg.json', 'w') as f:
    json.dump(asdict(cfg), f)
uninterrupted = train(net, opt, rng, 5)
```

```{.python .input #saving-loading-checkpointing-a-training-run-2}
%%tab jax
def build(cfg, rngs):
    xavier = nnx.initializers.xavier_uniform()  # biases start at zero
    return nnx.Sequential(
        nnx.Linear(cfg.num_inputs, cfg.num_hiddens, kernel_init=xavier,
                   rngs=rngs),
        nnx.relu,
        nnx.Linear(cfg.num_hiddens, cfg.num_outputs, kernel_init=xavier,
                   rngs=rngs))

def fresh_state(cfg):
    model = build(cfg, nnx.Rngs(d2l.get_key()))
    return model, nnx.Optimizer(model, optax.adam(cfg.lr), wrt=nnx.Param)

def checkpoint_tree(model, optimizer, key, step, cfg):
    return {'model': nnx.to_pure_dict(nnx.state(model)),
            'optimizer': nnx.to_pure_dict(nnx.state(optimizer)),
            'rng': key, 'step': step, 'cfg': asdict(cfg)}

cfg = Config()
data = jax.random.normal(d2l.get_key(), (256, cfg.num_inputs))
target = (data @ jax.random.normal(d2l.get_key(), (cfg.num_inputs, 1))
          + 0.1 * jax.random.normal(d2l.get_key(), (256, 1)))

def loss(model, X, y):
    return jnp.mean((model(X) - y) ** 2)

@nnx.jit
def step(model, optimizer, idx):
    l, grads = nnx.value_and_grad(loss)(model, data[idx], target[idx])
    optimizer.update(model, grads)
    return l

def train(model, optimizer, key, num_steps):
    losses = []
    for _ in range(num_steps):
        key, subkey = jax.random.split(key)
        idx = jax.random.randint(subkey, (cfg.batch_size,), 0, len(data))
        losses.append(step(model, optimizer, idx))
    return key, [float(l) for l in losses]

net, opt = fresh_state(cfg)
key = jax.random.key(0)                     # draws the minibatches
key, _ = train(net, opt, key, 200)
path = os.path.abspath('run-jax')           # orbax wants an absolute path
ckptr = ocp.StandardCheckpointer()
ckptr.save(path, checkpoint_tree(net, opt, key, 200, cfg), force=True)
ckptr.wait_until_finished()
key, uninterrupted = train(net, opt, key, 5)
```

现在模拟在一个全新进程里重新开始：`resume` 按保存的配置重建模型和优化器，可选地连同权重一起恢复优化器和 RNG 的状态，并一直跑到 `num_steps` 所剩的那些步；`max_diff` 则报告两个模型之间最大的逐元权重差：

:begin_tab:`tensorflow`
因为 Keras 的 `Adam` 在第一次更新时才惰性地创建矩变量，`resume` 会在往优化器里恢复之前先调用 `opt.build(model.trainable_variables)`。
:end_tab:
```{.python .input #saving-loading-checkpointing-a-training-run-3}
%%tab mxnet
def resume(path, num_steps, restore_optimizer=True, restore_rng=True):
    with open(path + '.json') as f:
        cfg = Config(**json.load(f)['cfg'])  # the config travels with the run
    model = build(cfg)
    trainer = gluon.Trainer(model.collect_params(), 'adam',
                            {'learning_rate': cfg.lr})
    rng = np.random.default_rng(0)           # seeded as at the start
    meta = load_checkpoint(path, model,
                           trainer if restore_optimizer else None,
                           rng=rng if restore_rng else None)
    return model, train(model, trainer, rng, num_steps - meta['step'])

def max_diff(a, b):
    return max(float(mnp.abs(p.data() - q.data()).max()) for p, q in
               zip(a.collect_params().values(), b.collect_params().values()))
```

```{.python .input #saving-loading-checkpointing-a-training-run-3}
%%tab pytorch
def resume(path, num_steps, restore_optimizer=True, restore_rng=True):
    cfg = Config(**torch.load(path, weights_only=True)['cfg'])  # saved config
    model = build(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    rng = torch.Generator().manual_seed(0)  # seeded as at the start
    ckpt = load_checkpoint(path, model, opt if restore_optimizer else None,
                           rng=rng if restore_rng else None)
    return model, train(model, opt, rng, num_steps - ckpt['step'])

def max_diff(a, b):
    return max((p - q).abs().max().item()
               for p, q in zip(a.parameters(), b.parameters()))
```

```{.python .input #saving-loading-checkpointing-a-training-run-3}
%%tab tensorflow
def resume(path, num_steps, restore_optimizer=True, restore_rng=True):
    with open(path + '.cfg.json') as f:
        cfg = Config(**json.load(f))
    model, opt = build(cfg), tf.keras.optimizers.Adam(cfg.lr)
    rng = tf.random.Generator.from_seed(0)  # seeded as at the start
    step = tf.Variable(0)
    parts = {'model': model, 'step': step}
    if restore_optimizer:
        opt.build(model.trainable_variables)  # create Adam's variables first
        parts['optimizer'] = opt
    if restore_rng:
        parts['rng'] = rng
    status = tf.train.Checkpoint(**parts).restore(path)
    status.assert_existing_objects_matched().expect_partial()
    return model, train(model, opt, rng, num_steps - int(step))

def max_diff(a, b):
    return max(float(tf.reduce_max(tf.abs(p - q)))
               for p, q in zip(a.weights, b.weights))
```

```{.python .input #saving-loading-checkpointing-a-training-run-3}
%%tab jax
def load_into(obj, saved):
    state = nnx.state(obj)
    nnx.replace_by_pure_dict(state, saved)
    nnx.update(obj, state)

def resume(path, num_steps, restore_optimizer=True, restore_rng=True):
    ckpt = ckptr.restore(path)              # the saved tree, as it is
    model, opt = fresh_state(Config(**ckpt['cfg']))
    load_into(model, ckpt['model'])
    if restore_optimizer:
        load_into(opt, ckpt['optimizer'])
    key = jax.random.key(0)                 # seeded as at the start
    if restore_rng:
        key = ckpt['rng']
    _, losses = train(model, opt, key, num_steps - ckpt['step'])
    return model, losses

def max_diff(a, b):
    return max(float(jnp.abs(p - q).max()) for p, q in
               zip(jax.tree.leaves(nnx.state(a)), jax.tree.leaves(nnx.state(b))))
```

我们把恢复完整检查点，与只省略随机数生成器（`restore_rng=False`，就好像脚本简单地从 `0` 重新播种）相比较，并对照不被打断的 205 步 `net` 测量最大的权重差：

```{.python .input #saving-loading-checkpointing-a-training-run-5}
for name, kwargs in (('full checkpoint', {}),
                     ('without the generator', {'restore_rng': False})):
    resumed, _ = resume(path, 205, **kwargs)
    print(f'{name:22s} max |difference| {max_diff(resumed, net):.3g}')
```

恢复完整检查点会以零误差（逐位）重现不被打断的那些权重。省掉 RNG 状态，会让恢复后的循环重放最开头的小批量，而不是抽取接下来的那些，从而引入大约 0.004 到 0.02 的权重差（请注意，逐位相等还假定运算是确定的，这一点我们在 :numref:`sec_repro` 里考察）。

丢掉*优化器*状态破坏性要大得多。下面我们在保存的权重和 RNG 状态都完好的情况下恢复，但用一个新构造的 Adam 优化器，并把恢复之后的五个小批量损失并排比较：

```{.python .input #saving-loading-checkpointing-a-training-run-4}
_, full = resume(path, 205)
_, fresh = resume(path, 205, restore_optimizer=False)
print('saved optimizer:', [round(l, 4) for l in full])
print('fresh optimizer:', [round(l, 4) for l in fresh])
```

带着保存下来的优化器状态，训练会平滑地接上，损失徘徊在 0.01 附近或更低。换一个全新的 Adam 优化器，*一步*就会把损失放大大约一千倍，即便再过四步，它仍然比原先高出一百倍以上。

为什么全新 Adam 的一步会毁掉一个将近收敛的模型？:eqref:`eq_saving_adam` 把整个故事说完了。从 $\mathbf{m} = \mathbf{0}$ 和 $\mathbf{v} = \mathbf{0}$ 出发，Adam 在第 1 步的偏置校正好把初始化因子除掉，留下 $\hat{\mathbf{m}} = \mathbf{g}$ 与 $\hat{\mathbf{v}} = \mathbf{g} \odot \mathbf{g}$。于是任何一个梯度非零的参数，步长都是 $\eta\, |g_i| / (|g_i| + \epsilon) \approx \eta = 0.05$：完整的学习率，无论它的梯度多么小。相比之下，保存下来的 $\mathbf{v}$ 记得训练早期大得多的梯度平方，使 $\sqrt{\hat{\mathbf{v}}}$ 相对于后期那些微小的梯度仍然很大，更新因而保持温和。模型越接近收敛，一次未初始化的 Adam 重启就越猛烈。光有权重，永远不够用来恢复训练。

## 预训练权重（Pretrained Weights）

现在转到保存状态的第二大用途：用别人训练好的权重来初始化。在 ImageNet（120 万张图像，1,000 个类别（class））上训练的骨干（backbone）学到丰富的视觉表示，可以干净地迁移到新任务。把它改成一个 10 类问题很简单：除了最后的分类器（classifier）*头*，每一层都加载，再换上一个全新的、输出为 10 的线性层。下面用 ResNet-50 演示（约 2500 万个参数，去掉它那 1,000 类的头则是 2350 万）。卷积神经网络（convolutional neural network）留到 :numref:`chap_cnn` 和 :numref:`chap_modern_cnn`；就加载权重而言，ResNet-50 不过是一份有几百个具名张量的状态字典。

```{.python .input #saving-loading-loading-weights-you-did-not-train-1}
%%tab mxnet
net = gluon.model_zoo.vision.resnet50_v1(pretrained=True)  # ~100 MB once
net.output = nn.Dense(10, in_units=2048)          # new 10-class head
net.output.initialize()
net.output
```

```{.python .input #saving-loading-loading-weights-you-did-not-train-1}
%%tab pytorch
net = resnet50(weights=ResNet50_Weights.DEFAULT)  # ~100 MB once
net.fc = nn.Linear(net.fc.in_features, 10)        # new 10-class head
net.fc
```

```{.python .input #saving-loading-loading-weights-you-did-not-train-1}
%%tab tensorflow
backbone = tf.keras.applications.ResNet50(        # ~95 MB once
    weights='imagenet', include_top=False, pooling='avg')
net = tf.keras.Sequential([backbone, tf.keras.layers.Dense(10, name='head')])
net(tf.zeros((1, 224, 224, 3)))                   # create the new head
net.layers[-1].kernel.shape
```

```{.python .input #saving-loading-loading-weights-you-did-not-train-1}
%%tab jax
net = ResNet50.from_pretrained()                  # ~100 MB once
net.fc = nnx.Linear(2048, 10, rngs=nnx.Rngs(d2l.get_key()))  # new head
net.fc.kernel.shape
```

外部的权重文件很少与自定义的目标模型一一对应，静默地忽略对不上的地方是出了名的漏洞来源。为了看清一个谨慎的加载器如何审计部分迁移，我们从预训练的 ResNet-50 状态里剥掉两组张量：分类头（我们*有意*替换的那一个），以及骨干的整个最后阶段（用来模拟一份损坏或对不上的检查点）。把剩下的张量加载进一个全新的 10 类 ResNet-50，就能检视两个诊断集合：*缺失*键（文件里没有、因而保持随机初始化的模型参数）和*意外*键（文件里有、但模型用不上的条目）。

:begin_tab:`pytorch`
`load_state_dict(..., strict=False)` 加载对得上的键，并直接返回 `(missing_keys, unexpected_keys)`：
:end_tab:

:begin_tab:`mxnet, tensorflow, jax`
我们把缺失键和意外键算成模型参数路径与检查点键之间的集合差：
:end_tab:
```{.python .input #saving-loading-loading-weights-you-did-not-train-2}
%%tab mxnet
damaged = {name: p.data() for name, p in net.collect_params().items()
           if not name.startswith(('output', 'features.7'))}
target = gluon.model_zoo.vision.resnet50_v1(classes=10)
target.initialize()
target.load_dict(damaged, allow_missing=True, ignore_extra=True)  # silent
names = set(target.collect_params())
print('missing by block:', dict(Counter(
    '.'.join(k.split('.')[:2]) if k.startswith('features') else k.split('.')[0]
    for k in sorted(names - set(damaged)))))
print('unexpected:', sorted(set(damaged) - names))
```

```{.python .input #saving-loading-loading-weights-you-did-not-train-2}
%%tab pytorch
damaged = {k: v for k, v in net.state_dict().items()
           if not k.startswith(('fc.', 'layer4.'))}
target = resnet50(weights=None)
target.fc = nn.Linear(target.fc.in_features, 10)
report = target.load_state_dict(damaged, strict=False)
print('missing by block:', dict(Counter(
    k.split('.')[0] for k in report.missing_keys)))
print('unexpected:', report.unexpected_keys)
```

```{.python .input #saving-loading-loading-weights-you-did-not-train-2}
%%tab tensorflow
damaged = {v.path: v for v in backbone.weights
           if not v.path.startswith('conv5_')}
target = tf.keras.Sequential([
    tf.keras.applications.ResNet50(weights=None, include_top=False,
                                   pooling='avg'),
    tf.keras.layers.Dense(10, name='head')])
target(tf.zeros((1, 224, 224, 3)))
for v in target.weights:
    if v.path in damaged:
        v.assign(damaged[v.path])         # raises if the shapes differ
paths = {v.path for v in target.weights}
print('missing by block:', dict(Counter(
    p.split('/')[-2].split('_')[0] for p in sorted(paths - set(damaged)))))
print('unexpected:', sorted(set(damaged) - paths))
```

```{.python .input #saving-loading-loading-weights-you-did-not-train-2}
%%tab jax
def flat_state(model):
    return traverse_util.flatten_dict(nnx.to_pure_dict(nnx.state(model)))

damaged = {path: v for path, v in flat_state(net).items()
           if path[0] != 'fc' and path[:2] != ('stages', 3)}
target = ResNet50(num_classes=10, rngs=nnx.Rngs(d2l.get_key()))
fresh = flat_state(target)
state = nnx.state(target)
nnx.replace_by_pure_dict(state, traverse_util.unflatten_dict(
    {**fresh, **{p: v for p, v in damaged.items() if p in fresh}}))
nnx.update(target, state)
print('missing by block:', dict(Counter(
    f'stages.{p[1]}' if p[0] == 'stages' else p[0]
    for p in sorted(set(fresh) - set(damaged)))))
print('unexpected:', sorted(set(damaged) - set(fresh)))
```

新的 10 类头的权重和偏置出现在缺失键里是预期之中的，因为那个头从随机初始化开始。骨干最后阶段的缺失键则是危险信号：假如我们用部分匹配盲目加载，我们这只“预训练”的 ResNet-50 就会有很大一块静默地保持为随机噪声。这里意外集合是空的；非空的意外集合通常表示某个模块改了名，它的权重根本没被加载。在生产代码里，始终要显式断言：缺失集合与意外集合*只*包含你有意替换或丢掉的那些层，其他任何东西都要报错。

核验之后，迁移学习（transfer learning）通常从*冻结*（freeze）预训练骨干开始（:numref:`subsec_freezing`），让最初的更新只训练新的头，然后再有选择地解冻更深层（:numref:`sec_fine_tuning`）。

这一章到目前为止的一切都待在主机的 CPU 内存里。在 :numref:`sec_use_gpu` 中，我们把状态和计算一起搬到 GPU 上。

## 小结

持久化一个模型，保存的是它的*状态*（一份把模块树路径映射到参数张量和缓冲张量的字典），架构本身则住在代码里。因为 Python 的 `pickle` 在加载时会执行任意代码，跨过信任边界分享的权重应当使用不含代码的格式，例如 `safetensors`（8 字节的长度前缀、一段 JSON 头，以及打包的张量字节）。崩溃安全的训练检查点经由临时文件原子地写入，并捕获五个部分：模型状态、优化器状态、RNG 状态、步数计数器，以及配置。五个全部恢复，训练就逐位接上；丢掉 RNG 状态会让数据流漂移，丢掉 Adam 的矩则使恢复后的第一步把每个参数移动整整一个学习率，损失跃升若干个数量级。把预训练权重加载进改过的架构时，始终要按你的预期审计缺失键集合和意外键集合，而不是静默地忽略对不上的地方。

## 练习

1. [code] **safetensors 的头（Safetensors Header）。** 多层感知机那份 safetensors 文件的头长度，是文件开头的 8 字节小端整数（:numref:`fig_bg_safetensors_layout`）。
    1. 先预测、再测量：隐藏宽度加倍时，以及再加第三层时，这个长度如何变化。说明头的哪些部分根本依赖于张量的大小。
    1. 只用这份头和文件内的定位，不借助 safetensors 库，从文件里读出隐藏层的偏置。按头所记录的数据类型和形状解码这些字节，并检查结果等于 `load_file` 返回的那个张量。
    1. 解释为什么基于 pickle 的检查点做不到同样的单张量读取，而必须反序列化整个对象图。

:begin_tab:`mxnet`
2. [code] **部分加载（Partial Loading）。** 定义 `MLP2`，它是 `MLP` 的一个副本，在输出层之前插入宽度为 256 的第二隐藏层 `hidden2`，并把属性 `output` 改名为 `head`。
    1. 用 `load_dict(..., allow_missing=True, ignore_extra=True)` 把 `mlp.safetensors` 加载进 `MLP2`。算出缺失键集合和意外键集合，并解释每一项。
    1. 加载之前，把文件里的键改成 `MLP2` 所用的名字。确认只有 `hidden2` 保持它全新的初始化，并让加载在任何意外键上、以及在 `hidden2` 之外的任何缺失键上报错。

    *改编自 Matthew Inkawhich，[保存与加载模型](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)，“用另一个模型的参数热启动模型”。*
:end_tab:

:begin_tab:`pytorch`
2. [code] **部分加载（Partial Loading）。** 定义 `MLP2`，它是 `MLP` 的一个副本，在输出层之前插入宽度为 256 的第二隐藏层 `hidden2`，并把属性 `output` 改名为 `head`。
    1. 用 `load_state_dict(..., strict=False)` 把 `mlp.safetensors` 加载进 `MLP2`。读返回的报告，并解释每一个缺失键和每一个意外键。
    1. 加载之前，把文件里的键改成 `MLP2` 所用的名字。确认只有 `hidden2` 保持它全新的初始化，并让加载在任何意外键上、以及在 `hidden2` 之外的任何缺失键上报错。

    *改编自 Matthew Inkawhich，[保存与加载模型](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)，“用另一个模型的参数热启动模型”。*
:end_tab:

:begin_tab:`tensorflow`
2. [code] **部分加载（Partial Loading）。** 定义 `MLP2`，它是 `MLP` 的一个副本，在输出层之前插入一个名为 `hidden2`、宽度为 256 的第二隐藏层，并把输出层命名为 `head` 而不是 `output`。
    1. 把 `mlp.safetensors` 加载进 `MLP2`：对每个 `path` 出现在文件里的变量做赋值。列出仍保持全新初始化的变量，以及找不到变量的文件条目，并逐一解释。
    1. 赋值之前，把文件里的键改成 `MLP2` 所用的路径。确认只有 `hidden2` 保持它全新的初始化，并让加载在任何意外键上、以及在 `hidden2` 之外的任何缺失路径上报错。

    *改编自 Matthew Inkawhich，[保存与加载模型](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)，“用另一个模型的参数热启动模型”。*
:end_tab:

:begin_tab:`jax`
2. [code] **部分加载（Partial Loading）。** 定义 `MLP2`，它是 `MLP` 的一个副本，在输出层之前插入宽度为 256 的第二隐藏层 `hidden2`，并把属性 `output` 改名为 `head`。
    1. 用与加载损坏的 ResNet-50 状态时相同的键集合合并，把 `mlp.safetensors` 加载进 `MLP2`。报告缺失键集合和意外键集合，并解释每一项。
    1. 合并之前，把文件里的键改成 `MLP2` 所用的名字。确认只有 `hidden2` 保持它全新的初始化，并让合并在任何意外键上、以及在 `hidden2` 之外的任何缺失键上报错。

    *改编自 Matthew Inkawhich，[保存与加载模型](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)，“用另一个模型的参数热启动模型”。*
:end_tab:

3. [code] **数据类型的往返（Dtype Round Trip）。** ● 一个 `float16` 数存 5 个指数（exponent）位和 10 个尾数（mantissa）位，而 `float32` 是 8 位和 23 位（:numref:`sec_numerics`）。把一个 `MLP` 的参数转换成 `float16`，保存，再加载回一个 `float32` 的 `MLP`。
    1. 由尾数宽度预测一个恢复后参数的最大相对误差。测量最大绝对差，并在非零参数上测量恢复值与原值之间的最大相对差。解释任何一个相对误差超过预测的参数。
    1. 在 `X` 上比较原来的 `MLP` 和恢复后的 `MLP` 的输出，并判断这一往返对推理是否可以接受。
    1. Adam 保存梯度平方的运行平均。计算 `float16` 对一个大小为 $10^{-4}$ 的梯度条目的平方会存下什么，并解释为什么可恢复的检查点把优化器状态保持为 `float32`。
4. [extended] **崩溃安全的清单（Crash-Safe Manifest）。** ●
    1. 写一个工具：在一个全新的、以步数编号的前缀下写出模型状态、优化器状态和一份 JSON 元数据文件，再通过把一份清单重命名到位来发布这三份文件；清单记录每个文件的名字、大小和校验和。
    1. 模拟两种失败：三份文件已经写完、但清单尚未重命名时崩溃，以及一份已发布检查点中的某个文件被截断。说明重新加载时，第一种情况会从上一份完整检查点恢复，第二种情况会拒绝损坏的检查点。
    1. 重命名是原子的，所以读取者看到的要么是旧清单，要么是新清单。POSIX 并不要求被重命名文件的数据先于重命名到达磁盘。`os.fsync` 把一个文件的缓冲写，或一个目录的各项，强制落到磁盘。说明这个工具必须在哪些地方调用 `os.fsync`，才能使断电之后留下的要么是上一份检查点、要么是新的一份，并解释每一次调用。

[讨论](https://d2l.discourse.group/t/36757)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §5.6]{.kicker}

文件输入输出、检查点与序列化<br>**状态字典 · pickle 的远程代码执行（remote code execution, RCE）与 safetensors · 五部分原子检查点 · 预训练键的审计**
:::
:::

::: {.slide title="为何检查点与安全的文件至关重要（Why Checkpointing and Safe Files Are Mission-Critical）"}
[容错与安全]{.kicker}

::: {.cols .vc}
::: {.col}
- **硬件故障是常态：** 在 $16{,}384$ 块 GPU 上预训练 Llama 3 405B 的 54 天里，Meta 记录了 **419 次意外中断**（大约每 3 小时崩溃一次）。
- **恢复所需要的不止是权重：** 只用保存的权重重启 Adam，会让第一步更新就把损失放大 $>100\times$。
- **加载时的任意代码执行：** 下载第三方的 `pickle` 检查点，可能在调用 `load` 的那一刻执行恶意的 shell 命令。
:::

::: {.col .fig .big}
@fig:ch05-bg-io-three-stakes
:::
:::
:::

::: {.slide title="我们序列化的是状态树，绝不是 Python 类的代码（We Serialize the State Tree, Never the Python Class Code）"}
[状态与架构]{.kicker}

::: {.cols .vc}
::: {.col}
- 状态字典只存 `(path, shape, dtype, raw_bytes)`，完全没有 `MLP` 这个类的痕迹：

@saving-loading-state-not-code-2
:::

::: {.col .fig}
@fig:ch05-bg-state-not-code
:::
:::
:::

::: {.slide title="安全隐患：Python 的 pickle 在加载时执行代码（Security Hazard: Python Pickle Executes Code on Load）"}
[为何 pickle 不宜用来分享]{.kicker}

::: {.cols .vc}
::: {.col}
- Python 的 `pickle` 格式是一台基于栈的虚拟机，它会执行 `__reduce__` 返回的任意可调用对象：

@saving-loading-code-execution-on-load-1

@saving-loading-safetensors-the-interchange-format-1
:::

::: {.col .fig}
@fig:ch05-bg-pickle-rce-vs-safe
:::
:::
:::

::: {.slide title="加固的加载器默认拒绝任意对象（Hardened Loaders Refuse Arbitrary Objects by Default）"}
[允许列表上的反序列化器]{.kicker}

::: {.cols .vc}
::: {.col}
- 加固的加载器拒绝任意的 pickle 对象，而 `safetensors` 则把操作码解析器这块攻击面整个消掉：

@saving-loading-safetensors-the-interchange-format-2
:::

::: {.col .fig}
@fig:ch05-bg-pickle-rce-vs-safe
:::
:::
:::

::: {.slide title="safetensors 格式：零代码、零拷贝的 mmap（The safetensors Format: Zero Code, Zero-Copy mmap）"}
[安全的权重交换]{.kicker}

一份 `safetensors` 文件把被动的元数据和原始张量字节放在三段平坦的内容里：

![](../img/bg-safetensors-layout.svg){.nostretch width=85%}

1. **8 字节无符号小端整数（`<Q`）：** JSON 头的精确字节长度 $n$。
2. **UTF-8 的 JSON 头（$n$ 字节）：** 把每个张量的路径名映射到它的 `dtype`、`shape`，以及相对数据段的 `[begin, end]` 字节偏移。
3. **打包的原始张量字节：** 首尾相接对齐的连续数组缓冲，从而可以立刻做**零拷贝的内存映射（`mmap`）**，并随机访问单个张量，而不必读完整份文件。
:::

::: {.slide title="逐字节地保存并审计一份 safetensors 文件（Saving and Auditing a safetensors File Byte by Byte）"}
[safetensors 的往返与头的检查]{.kicker}

::: {.cols .vc}
::: {.col}
- 我们把多层感知机存进 `mlp.safetensors`，核验逐位恢复，并用标准库的 `struct` 和 `json` 解析它的头。
:::

::: {.col .fig}
@fig:ch05-bg-safetensors-audit
:::
:::
:::

::: {.slide title="保存并恢复一份 safetensors 文件（Saving and Restoring a safetensors File）"}
[safetensors 的往返与头的检查]{.kicker}

@-saving-loading-safetensors-the-interchange-format-3
:::

::: {.slide title="手工解析 safetensors 的头（Parsing the safetensors Header by Hand）"}
[safetensors 的往返与头的检查]{.kicker}

@saving-loading-safetensors-the-interchange-format-4
:::

::: {.slide title="为何恢复训练需要优化器状态（Why Resuming Training Requires Optimizer State）"}
[Adam 的有状态优化]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{w} \leftarrow \mathbf{w} - \eta \, \frac{\hat{\mathbf{m}}}{\sqrt{\hat{\mathbf{v}}} + \epsilon}$$

- **为何全新的 Adam 会让损失尖峰：** 恢复时丢掉 $\mathbf{m}$ 和 $\mathbf{v}$（$\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$），会迫使第 1 步的偏置校正把 $\hat{\mathbf{m}}_1 = \mathbf{g}$、$\hat{\mathbf{v}}_1 = \mathbf{g} \odot \mathbf{g}$ 设出来。
- **整步的冲击：** 每个参数的步长都是 $\Delta w_i = -\eta \, \frac{g_i}{|g_i| + \epsilon} \approx \pm \eta$，从而跳出已经收敛的盆地。
:::

::: {.col .fig}
@fig:ch05-bg-fresh-adam-shock
:::
:::
:::

::: {.slide title="可恢复训练检查点的五个隔间（The Five Compartments of a Resumable Training Checkpoint）"}
[完整检查点的解剖]{.kicker}

::: {.cols .vc}
::: {.col}
- **五个必需的状态：** 模型状态（参数 + 缓冲）、优化器状态（$\mathbf{m}, \mathbf{v}$）、PRNG 状态（CPU、GPU、数据加载器）、步数计数器 $t$，以及架构配置。
- **崩溃安全的原子写入：** 始终先写到临时文件（`path + '.tmp'`），再调用 `os.replace(tmp, path)`，这样写到一半崩溃也绝不会损坏上一份检查点。
:::

::: {.col .fig .big}
![](../img/bg-checkpoint-contents.svg){.nostretch width=90%}
:::
:::
:::

::: {.slide title="给 80 亿参数的检查点量尺寸：磁盘上 96 GB（Sizing an 8B-Parameter Checkpoint: 96 GB on Disk）"}
[检查点的存储算术]{.kicker}

::: {.cols .vc}
::: {.col}
- **推理文件（`bf16` 下 `16 GB`）：** 只存每个参数 $2\text{ B/param}$ 的模型权重 $\mathbf{w}$。
- **可恢复的训练检查点（`fp32` 下 `96 GB`）：** 存权重 $\mathbf{w}$（`32 GB`）$+$ Adam 的 $\mathbf{m}$（`32 GB`）$+$ Adam 的 $\mathbf{v}$（`32 GB`）$= 12\text{ B/param}$（是推理文件的 $6\times$；梯度 $\mathbf{g}$ 不写入磁盘）。
:::

::: {.col .fig .big}
@fig:ch05-bg-checkpoint-96gb-budget
:::
:::
:::

::: {.slide title="实现原子的保存与加载辅助函数（Implementing Atomic Save and Load Helpers）" only="pytorch,mxnet"}
[代码中的崩溃安全检查点]{.kicker}

::: {.cols .vc}
::: {.col}
- 我们的 `save_checkpoint` 辅助函数把五个隔间捆在一起，并通过 `os.replace` 原子地提交。
:::

::: {.col .fig}
@fig:ch05-bg-atomic-write-replace
:::
:::
:::

::: {.slide title="代码里的原子保存与加载辅助函数（Atomic Save and Load Helpers in Code）" only="pytorch,mxnet"}
[代码中的崩溃安全检查点]{.kicker}

@-saving-loading-checkpointing-a-training-run-1
:::

::: {.slide title="检验 200 步之后的逐位恢复（Testing Bit-for-Bit Resumption After 200 Steps）"}
[实验核验]{.kicker}

::: {.cols .vc}
::: {.col}
- 恢复全部五个隔间，可以把第 201–205 步再现到最后一位（差为 `0.0`），而省掉 RNG 状态则会重放早期的小批量：

@saving-loading-checkpointing-a-training-run-5
:::

::: {.col .fig}
@fig:ch05-bg-bitwise-resume-test
:::
:::
:::

::: {.slide title="丢掉优化器状态会毁掉将近收敛的模型（Dropping Optimizer State Wrecks Near-Converged Models）"}
[全新 Adam 的损失尖峰]{.kicker}

::: {.cols .vc}
::: {.col}
- 从第 200 步恢复时，若保存了权重和 RNG 状态，但用的是一个**全新初始化的 Adam 优化器**，损失会在第一次更新之后跃升大约三个数量级：

@saving-loading-checkpointing-a-training-run-4
:::

::: {.col .fig}
@fig:ch05-bg-fresh-adam-shock
:::
:::
:::

::: {.slide title="在新的头下载入预训练的骨干权重（Loading Pretrained Backbone Weights Under a New Head）"}
[迁移学习的设置]{.kicker}

把在 ImageNet 上预训练的 ResNet-50（$\sim 25\text{M}$ 个参数，$1{,}000$ 个类别）改到一个 10 类数据集（dataset）上时，我们保留预训练骨干，并替换最后的线性头（`2048 -> 10`）：

@saving-loading-loading-weights-you-did-not-train-1
:::

::: {.slide title="在部分加载上审计缺失键与意外键（Auditing Missing and Unexpected Keys on Partial Loads）"}
[抓住静默的检查点错配]{.kicker}

::: {.cols .vc}
::: {.col}
- 以非严格方式把外部权重加载进改过的架构时，始终要检查缺失键和意外键。
:::

::: {.col .fig}
@fig:ch05-bg-transfer-key-audit
:::
:::
:::

::: {.slide title="读一份部分加载的键审计（Reading the Key Audit of a Partial Load）"}
[抓住静默的检查点错配]{.kicker}

@saving-loading-loading-weights-you-did-not-train-2
:::

::: {.slide title="概念检查：序列化与检查点恢复（Concept Check: Serialization & Checkpoint Resumption）"}
[概念检查]{.kicker}

算一算下面三个关于检查点的问题：

1. 假设一个多层感知机（$20 \to 256 \to 10$，`float32`）存进 `mlp.safetensors`，JSON 头为 $n = 296$ 字节（精确长度取决于框架写下的张量名字）。文件的总字节数恰好是多少？
2. 我们这个 $20 \to 64 \to 1$ 的回归器有 $20 \times 64 + 64 + 64 \times 1 + 1 = 1{,}409$ 个参数。若以 $\eta = 0.05$、一个全新的 Adam 优化器（$\mathbf{m}=\mathbf{v}=\mathbf{0}$）恢复，且每个梯度条目都非零，第一步参数更新的欧氏范数 $\|\Delta \mathbf{w}\|_2$ 是多少？
3. 你把 ResNet-50 里的 `self.fc` 改名为 `self.classifier`，并用 `strict=False` 加载一份原来的预训练检查点。`missing_keys` 和 `unexpected_keys` 里会出现什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **$8 + 296 + 4 \times 7{,}946 = 32{,}088$ 字节：** 8 字节的长度前缀 $+$ 296 字节的 JSON 头 $+$ 那 $7{,}946$ 个 `float32` 参数的 $31{,}784$ 字节。
2. **$\|\Delta \mathbf{w}\|_2 \approx 0.05 \sqrt{1{,}409} \approx 1.88$：** 每一个坐标都走 $\pm \eta = \pm 0.05$，无论 $\|\mathbf{g}\|_2$ 多么小。
3. **`missing_keys` 列出 `classifier.weight, classifier.bias`（保持随机）；`unexpected_keys` 列出 `fc.weight, fc.bias`（文件里的被忽略）。**
:::
:::

::: {.slide title="小结：保存、加载与预训练权重（Summary: Saving, Loading, and Pretrained Weights）"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **状态字典与 `safetensors`：** 按树路径保存张量数据；用 `safetensors`（8 字节长度 + JSON + 原始字节）做零远程代码执行、零拷贝的 `mmap` 分享。
- **五部分的原子检查点：** 保存模型状态、优化器的 $\mathbf{m}, \mathbf{v}$、PRNG 状态、步数 $t$ 和配置（$12\text{ B/param} = 96\text{ GB}$，对 8B），经由 `.tmp` 与 `os.replace`。
- **预训练键的审计：** 断言 `missing_keys` 和 `unexpected_keys` *只*对应有意替换的层。
:::

::: {.col .fig .big}
@fig:ch05-bg-io-summary
:::
:::
:::
