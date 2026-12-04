# 两个测试模型（Two Test Models）
:label:`sec_test_models`

解析模型（analytical model），例如二维二次谷（quadratic valley），说明曲率（curvature）与梯度噪声（gradient noise）如何支配简单的更新规则（update rule），但要评估现代优化器（optimizer），就必须在真实的神经网络（neural network）上做实验测量。为什么 AdamW 在 Transformer 上大幅优于随机梯度下降（stochastic gradient descent, SGD），在卷积网络（convolutional network）上的优势却小得多？要回答这类问题，就得在受控的实验协议（experimental protocol）下训练真实的模型（model）。

由于随机训练（stochastic training）的各次运行会随随机初始化（random initialization）和小批量（minibatch）的抽取而变化，两种优化器配置之间的差别，只有超过同一配置逐次运行的波动，才有意义。本节定义本章其余部分使用的两种基准（benchmark）架构（architecture）：字节级（byte-level）Transformer 语言模型（language model）`TinyLM`（$470{,}784$ 个参数（parameter）），以及卷积分类器（convolutional classifier）`FashionCNN`（$421{,}642$ 个参数），连同共用的训练循环（training loop）、用来做学习率（learning rate）扫描的训练套件（training harness）、基线（baseline）随机梯度下降的测量，以及显著性（significance）阈值。

```{.python .input #test-models-two-test-models-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #test-models-two-test-models-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #test-models-two-test-models-2}
%%tab pytorch
import os
import pandas as pd
import random
import textwrap
```

```{.python .input #test-models-two-test-models-2}
%%tab jax
import os
import pandas as pd
import textwrap
```

## 语言模型 TinyLM（The Language Model TinyLM）
:label:`subsec_tinylm`

`TinyLM` 是一个自回归（autoregressive）的字节级语言模型：给定连续 $64$ 个字节的上下文窗口（context window），它预测下一个 UTF-8 字节（$V = 256$，:numref:`sec_text-sequence`）。一次标准的 $2{,}000$ 步运行使用含 $64$ 个窗口的小批量，处理 $2{,}000 \times 64 \times 64 \approx 8.2 \times 10^6$ 个目标字节。为避免重复使用训练样本（否则会把优化速度和记忆（memorization）混在一起），我们在 WikiText-103 :cite:`Merity.Xiong.Bradbury.ea.2016` 的第一个分片（shard）上训练（维基百科文章的 $\sim 2.7 \times 10^8$ 个 UTF-8 字节）。每个训练小批量都在随机的字节偏移（offset）处抽取 $64$ 个窗口，因此一次 $2{,}000$ 步的运行只看到语料库（corpus）的 $\sim 3\%$，而且训练的每一步评估的都是新文本。验证困惑度（perplexity）在 $1.1 \times 10^6$ 字节的验证划分（validation split）上测量，用的是连续、互不重叠的窗口。

```{.python .input #adam-the-language-model-1}
%%tab pytorch
class WikiText103(d2l.DataModule):  #@save
    """WikiText-103 as UTF-8 bytes, cut into windows of num_steps bytes."""
    def __init__(self, batch_size, num_steps, num_train=None, num_val=None):
        super().__init__()
        self.save_hyperparameters()
        self.vocab = d2l.BPETokenizer(vocab_size=256, specials=())  # Bytes
        self.train = self._read('train-00000-of-00002',
                                '3cbc792dfc0eeedf8d7333acdc15a9f536032d9a')
        self.val = self._read('validation-00000-of-00001',
                              '49d15019b0476afc752bd5f010b5a2aab2de89ca')
        self.train, self.val = self.train[:num_train], self.val[:num_val]

    def _read(self, split, sha1):
        url = ('https://huggingface.co/datasets/Salesforce/wikitext/resolve/'
               f'main/wikitext-103-raw-v1/{split}.parquet')
        fname = d2l.download(url, os.path.join(self.root, 'wikitext-103'),
                             sha1)
        lines = pd.read_parquet(fname)['text']  # Each line ends with '\n'
        return np.frombuffer(b''.join(s.encode() for s in lines), np.uint8)

    def windows(self, corpus, starts):
        """Inputs and next-byte targets of the windows at `starts`."""
        idx = np.asarray(starts)[:, None] + np.arange(self.num_steps + 1)
        array = torch.from_numpy(corpus[idx].astype(np.int64))
        return array[:, :-1], array[:, 1:]

    def train_dataloader(self):  # A pass of minibatches at random offsets
        n = len(self.train) - self.num_steps
        for _ in range(n // (self.batch_size * self.num_steps)):
            yield self.windows(self.train,
                               torch.randint(n, (self.batch_size,)).numpy())

    def val_dataloader(self):  # Consecutive, non-overlapping windows
        starts = np.arange(0, len(self.val) - self.num_steps, self.num_steps)
        for i in range(0, len(starts), self.batch_size):
            yield self.windows(self.val, starts[i:i + self.batch_size])
```

```{.python .input #adam-the-language-model-1}
%%tab jax
class WikiText103(d2l.DataModule):  #@save
    """WikiText-103 as UTF-8 bytes, cut into windows of num_steps bytes."""
    def __init__(self, batch_size, num_steps, num_train=None, num_val=None):
        super().__init__()
        self.save_hyperparameters()
        self.vocab = d2l.BPETokenizer(vocab_size=256, specials=())  # Bytes
        self.train = self._read('train-00000-of-00002',
                                '3cbc792dfc0eeedf8d7333acdc15a9f536032d9a')
        self.val = self._read('validation-00000-of-00001',
                              '49d15019b0476afc752bd5f010b5a2aab2de89ca')
        self.train, self.val = self.train[:num_train], self.val[:num_val]

    def _read(self, split, sha1):
        url = ('https://huggingface.co/datasets/Salesforce/wikitext/resolve/'
               f'main/wikitext-103-raw-v1/{split}.parquet')
        fname = d2l.download(url, os.path.join(self.root, 'wikitext-103'),
                             sha1)
        lines = pd.read_parquet(fname)['text']  # Each line ends with '\n'
        return np.frombuffer(b''.join(s.encode() for s in lines), np.uint8)

    def windows(self, corpus, starts):
        """Inputs and next-byte targets of the windows at `starts`."""
        idx = np.asarray(starts)[:, None] + np.arange(self.num_steps + 1)
        array = corpus[idx].astype(np.int32)
        return array[:, :-1], array[:, 1:]

    def train_dataloader(self):  # A pass of minibatches at random offsets
        n = len(self.train) - self.num_steps
        rng = np.random.default_rng(d2l.get_seed())
        for _ in range(n // (self.batch_size * self.num_steps)):
            yield self.windows(self.train,
                               rng.integers(n, size=self.batch_size))

    def val_dataloader(self):  # Consecutive, non-overlapping windows
        starts = np.arange(0, len(self.val) - self.num_steps, self.num_steps)
        for i in range(0, len(starts), self.batch_size):
            yield self.windows(self.val, starts[i:i + self.batch_size])
```

实例化 `WikiText103(batch_size=64, num_steps=64)` 会下载训练分片和验证分片，并解码语料库开头的 $300$ 个字节：

```{.python .input #adam-a-tiny-language-model-1}
%%tab pytorch, jax
data = WikiText103(batch_size=64, num_steps=64)
print(f'{len(data.train):,} training bytes, '
      f'{len(data.val):,} validation bytes')
text = data.vocab.decode(data.train[:300])
print('\n'.join(textwrap.fill(line, 72) for line in text.splitlines()))
```

### 架构与参数组（Architecture and Parameter Groups）

`TinyLM` 是由两个块（block）组成的仅解码器（decoder-only）Transformer（:numref:`chap_transformers`），嵌入（embedding）宽度 $d_{\text{model}} = 128$，有 $2$ 个因果注意力头（causal attention head）。每个块里是两层 GELU 多层感知机（multilayer perceptron, MLP），隐藏宽度（hidden width）为 $4 d_{\text{model}} = 512$。每个子层（sublayer）都先做层归一化（layer normalization, LayerNorm）（:numref:`subsec_layer-normalization-in-bn`），再经残差连接（residual connection）加回去；全部块之后再做一次层归一化，并接一个线性输出头（linear output head），投影到 $256$ 个字节 logit。嵌入的各行从 $\mathcal{N}(0, 1)$ 初始化，所有线性层的权重（weight）和偏置（bias）都从 $[-1/\sqrt{\text{fan-in}}, 1/\sqrt{\text{fan-in}}]$ 均匀抽取。

```{.python .input #adam-a-tiny-language-model-2}
%%tab pytorch
class TinyLM(nn.Module):  #@save
    """A small decoder-only transformer language model."""
    def __init__(self, vocab_size, d_model=128, num_heads=2, num_blks=2,
                 max_len=64):
        super().__init__()
        self.num_heads = num_heads
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blks = nn.ModuleList([nn.ModuleDict(dict(
            norm1=nn.LayerNorm(d_model),
            qkv=nn.Linear(d_model, 3 * d_model),
            proj=nn.Linear(d_model, d_model),
            norm2=nn.LayerNorm(d_model),
            mlp=nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(),
                              nn.Linear(4 * d_model, d_model))))
            for _ in range(num_blks)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def attention(self, blk, X):
        B, T, D = X.shape
        q, k, v = blk['qkv'](X).chunk(3, dim=-1)
        q, k, v = (u.reshape(B, T, self.num_heads, -1).transpose(1, 2)
                   for u in (q, k, v))
        Y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return blk['proj'](Y.transpose(1, 2).reshape(B, T, D))

    def forward(self, X):
        H = self.token_emb(X) + self.pos_emb(torch.arange(X.shape[1],
                                                          device=X.device))
        for blk in self.blks:
            H = H + self.attention(blk, blk['norm1'](H))
            H = H + blk['mlp'](blk['norm2'](H))
        return self.head(self.norm(H))
```

```{.python .input #adam-a-tiny-language-model-2}
%%tab jax
class TinyLM(nnx.Module):  #@save
    """A small decoder-only transformer language model."""
    def __init__(self, vocab_size, d_model=128, num_heads=2, num_blks=2,
                 max_len=64, *, rngs):
        self.num_heads = num_heads
        def linear(d_in, d_out):
            a = 1 / math.sqrt(d_in)  # Weights and biases ~ U(-a, a)
            init = lambda key, shape, dtype: jax.random.uniform(
                key, shape, dtype, -a, a)
            return nnx.Linear(d_in, d_out, kernel_init=init, bias_init=init,
                              rngs=rngs)
        def embed(n):  # Embedding rows ~ N(0, I)
            return d2l.Embed(n, d_model, rngs=rngs,
                             embedding_init=nnx.initializers.normal(1.0))
        def norm():
            return nnx.LayerNorm(d_model, epsilon=1e-5, rngs=rngs)
        self.token_emb, self.pos_emb = embed(vocab_size), embed(max_len)
        self.blks = nnx.List([nnx.Dict(
            norm1=norm(), qkv=linear(d_model, 3 * d_model),
            proj=linear(d_model, d_model), norm2=norm(),
            mlp1=linear(d_model, 4 * d_model),
            mlp2=linear(4 * d_model, d_model))
            for _ in range(num_blks)])
        self.norm = norm()
        self.head = linear(d_model, vocab_size)

    def attention(self, blk, X):
        B, T, D = X.shape
        q, k, v = jnp.split(blk['qkv'](X), 3, axis=-1)
        q, k, v = (u.reshape(B, T, self.num_heads, -1) for u in (q, k, v))
        Y = jax.nn.dot_product_attention(q, k, v, is_causal=True)
        return blk['proj'](Y.reshape(B, T, D))

    def __call__(self, X):
        H = self.token_emb(X) + self.pos_emb(jnp.arange(X.shape[1]))
        for blk in self.blks:
            H = H + self.attention(blk, blk['norm1'](H))
            H = H + blk['mlp2'](jax.nn.gelu(blk['mlp1'](blk['norm2'](H)),
                                            approximate=False))
        return self.head(self.norm(H))
```

对优化器而言，`TinyLM` 的 $470{,}784$ 个参数分成三个结构不同的参数组（parameter group），后面几节会区别对待（例如 :numref:`sec_adamw` 里的解耦权重衰减（decoupled weight decay），以及 :numref:`sec_muon` 里的矩阵正交化（matrix orthogonalization））：

* **嵌入（$9\%$）：** 查找表（lookup table）`token_emb` 与 `pos_emb`，每一行收到的稀疏（sparse）梯度与词元（token）频率成正比。
* **权重矩阵（$90\%$）：** 稠密（dense）的二维矩阵（matrix）（`qkv`、`proj`、每个块里多层感知机的两层，以及 `head`）。
* **一维向量（vector）（$<1\%$）：** 线性偏置，以及层归一化的缩放向量与移位向量。

```{.python .input #adam-a-tiny-language-model-3}
%%tab pytorch
# nn.Linear and nn.Embedding initialize as described above by default;
# nn.GELU is the exact GELU
model = TinyLM(vocab_size=len(data.vocab))
kinds = {'embeddings': 0, 'matrices': 0, 'vectors': 0}
print(f'{"parameter":<22} {"shape":<14} {"count":>7}')
for name, p in model.named_parameters():
    kind = ('embeddings' if 'emb' in name else
            'matrices' if p.ndim == 2 else 'vectors')
    kinds[kind] += p.numel()
    print(f'{name:<22} {str(tuple(p.shape)):<14} {p.numel():>7}')
for kind, count in kinds.items():
    print(f'{kind:>37} {count:>7}')
print(f'{"total":>37} {sum(kinds.values()):>7}')
```

```{.python .input #adam-a-tiny-language-model-3}
%%tab jax
# Flax's default initializers differ, so TinyLM passes the ones described
# above (and approximate=False for the exact GELU); d2l.Embed computes
# the embedding gradient as one matrix product, far faster than XLA's
# default on frequent bytes such as the space
model = TinyLM(vocab_size=len(data.vocab), rngs=nnx.Rngs(d2l.get_key()))
kinds = {'embeddings': 0, 'matrices': 0, 'vectors': 0}
print(f'{"parameter":<22} {"shape":<14} {"count":>7}')
for path, p in nnx.to_flat_state(nnx.state(model, nnx.Param)):
    name = '.'.join(str(k) for k in path)
    kind = ('embeddings' if 'emb' in name else
            'matrices' if p.ndim == 2 else 'vectors')
    kinds[kind] += p.size
    print(f'{name:<22} {str(tuple(p.shape)):<14} {p.size:>7}')
for kind, count in kinds.items():
    print(f'{kind:>37} {count:>7}')
print(f'{"total":>37} {sum(kinds.values()):>7}')
```

## 图像分类器 FashionCNN（The Image Classifier FashionCNN）
:label:`subsec_fashioncnn`

优化器在 Transformer 上的排名与在卷积网络上明显不同，因此第二个基准是 `FashionCNN`，一个面向 $28 \times 28$ Fashion-MNIST 图像的图像分类器（image classifier）（:numref:`sec_fashion_mnist`）。它有两个阶段（stage）：每个阶段做 $3 \times 3$ 卷积、修正线性单元（rectified linear unit, ReLU）和 $2 \times 2$ 最大池化（max-pooling），通道（channel）数分别是 $32$ 和 $64$。空间分辨率（spatial resolution）由此降到 $64 \times 7 \times 7$，后面再接两个线性层（linear layer）（$3{,}136 \to 128 \to 10$）。所有层都用均匀的 $\pm 1/\sqrt{\text{fan-in}}$ 初始化，参数合计 $421{,}642$ 个。

```{.python .input #adam-the-same-race-on-a-cnn-1}
%%tab pytorch
class FashionCNN(nn.Module):  #@save
    """A compact CNN for Fashion-MNIST: two conv-pool stages, two linear."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, X):
        X = F.max_pool2d(F.relu(self.conv1(X)), 2)
        X = F.max_pool2d(F.relu(self.conv2(X)), 2)
        return self.fc2(F.relu(self.fc1(X.flatten(1))))
```

```{.python .input #adam-the-same-race-on-a-cnn-1}
%%tab jax
class FashionCNN(nnx.Module):  #@save
    """A compact CNN for Fashion-MNIST: two conv-pool stages, two linear."""
    def __init__(self, *, rngs):
        def init(fan_in):  # Weights and biases ~ U(-a, a), a = 1/sqrt(fan_in)
            a = 1 / math.sqrt(fan_in)
            f = lambda key, shape, dtype: jax.random.uniform(
                key, shape, dtype, -a, a)
            return dict(kernel_init=f, bias_init=f, rngs=rngs)
        self.conv1 = nnx.Conv(1, 32, kernel_size=(3, 3), **init(9))
        self.conv2 = nnx.Conv(32, 64, kernel_size=(3, 3), **init(9 * 32))
        self.fc1 = nnx.Linear(64 * 7 * 7, 128, **init(64 * 7 * 7))
        self.fc2 = nnx.Linear(128, 10, **init(128))

    def __call__(self, X):
        X = nnx.max_pool(nnx.relu(self.conv1(X)), window_shape=(2, 2),
                         strides=(2, 2))
        X = nnx.max_pool(nnx.relu(self.conv2(X)), window_shape=(2, 2),
                         strides=(2, 2))
        return self.fc2(nnx.relu(self.fc1(X.reshape(X.shape[0], -1))))
```

我们用 `d2l.num_params` 确认 `FashionCNN` 有 $421{,}642$ 个可训练参数：

```{.python .input #test-models-the-image-classifier-1}
%%tab pytorch
# nn.Conv2d and nn.Linear draw from U(-a, a), a = 1/sqrt(fan-in), by default;
# images arrive as (batch, channel, height, width)
print(f'{d2l.num_params(FashionCNN()):,} parameters')
```

```{.python .input #test-models-the-image-classifier-1}
%%tab jax
# Flax's default initializers differ, so FashionCNN passes U(-a, a)
# explicitly; images arrive as (batch, height, width, channel)
print(f'{d2l.num_params(FashionCNN(rngs=nnx.Rngs(d2l.get_key()))):,} '
      'parameters')
```

批量（batch）大小为 $256$ 时，一次 $2{,}000$ 步的运行会把 $60{,}000$ 张 Fashion-MNIST 训练图像过 $\sim 8.5$ 遍，因此除了训练损失（loss），我们还用 `evaluate_accuracy` 报告留出（held-out）测试准确率（accuracy）：

```{.python .input #adam-the-image-classifier-1}
%%tab pytorch
fashion = d2l.FashionMNIST(batch_size=256)

def evaluate_accuracy(model, batches):  #@save
    """Fraction of the examples in batches that model classifies correctly."""
    device = next(model.parameters()).device
    training, correct, total = model.training, 0, 0
    model.eval()  # Dropout off, batch norm on running statistics
    with torch.inference_mode():
        for X, y in batches:
            y_hat = model(X.to(device)).argmax(dim=1)
            correct += (y_hat == y.to(device)).sum()
            total += len(y)
    model.train(training)
    return float(correct) / total
```

```{.python .input #adam-the-image-classifier-1}
%%tab jax
fashion = d2l.FashionMNIST(batch_size=256)

@nnx.jit  #@save
def num_correct(model, X, y):
    """Number of examples in (X, y) that model classifies correctly."""
    return (model(X).argmax(axis=1) == y).sum()

def evaluate_accuracy(model, batches):  #@save
    """Fraction of the examples in batches that model classifies correctly."""
    # A view with dropout off and batch norm on running statistics
    model = nnx.view(model, deterministic=True, use_running_average=True,
                     raise_if_not_found=False)
    correct, total = 0, 0
    for X, y in batches:
        correct += num_correct(model, jnp.asarray(X), jnp.asarray(y))
        total += len(y)
    return float(correct) / total
```

## 训练套件与评估辅助函数（Training Harness and Evaluation Helpers）

两个模型都把小批量映射成 logit，并在固定的步数预算上最小化平均交叉熵损失（cross-entropy loss）。:numref:`tab_test-models-helpers` 汇总了保存在 `d2l` 里的训练循环和评估工具。

:保存在 `d2l` 里的共用训练与评估函数。
:label:`tab_test-models-helpers`

| 函数 | 用途 |
|:--|:--|
| `train_steps` | 训练 `num_steps` 步（或直到 `stop(step)` 成立），并返回每一步的交叉熵损失 |
| `lm_perplexity` | 在各批数据构成的迭代器（iterator）上计算词元困惑度 $\exp(\text{mean cross-entropy})$（:numref:`sec_language-model`） |
| `evaluate_accuracy` | 在各批数据构成的迭代器上计算分类（classification）准确率 |
| `final_loss` | 最后 $k=100$ 步损失的均值（若发散（diverge）则为 `inf`） |
| `smooth` | 对连续的、每段 $k=25$ 个损失做分块平均，供绘图 |
| `steps_to_reach` | $25$ 步平滑损失首次降到 `target` 的那一步（否则为 `None`） |
| `lr_sweep` | 从相同的初始权重出发，对一组学习率分别训练，返回损失曲线和评估分数 |

我们先实现 `train_steps`。它在 `num_steps` 个小批量上最小化平均交叉熵（忽略填充（padding）标签 `-100`），或直到可选的 `stop(step)` 成立：

```{.python .input #adam-a-tiny-language-model-4}
%%tab pytorch
def train_steps(model, data, optimizer, num_steps, *, stop=None):  #@save
    """Minimize the mean cross-entropy of the logits model(X) for the labels
    Y over the minibatches (X, Y) of data, leaving out the labels -100, for
    num_steps steps or until stop(step) is true; return every step's loss."""
    device = d2l.try_gpu()
    model.to(device)
    losses, step = [], 0
    while step < num_steps:
        for X, Y in data.train_dataloader():
            X, Y = X.to(device), Y.to(device)
            logits = model(X)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                   Y.reshape(-1), ignore_index=-100)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
            step += 1
            if step >= num_steps or (stop is not None and stop(step)):
                return torch.stack(losses).tolist()
```

```{.python .input #adam-a-tiny-language-model-4}
%%tab jax
@nnx.jit  #@save
def _cross_entropy_step(model, optimizer, X, Y):
    """One optimizer step on the mean cross-entropy of the logits model(X)
    for the labels Y; negative labels, such as -100, add no loss."""
    def loss_fn(model):
        logits = model(X)
        logits, y = logits.reshape(-1, logits.shape[-1]), Y.reshape(-1)
        valid = y >= 0
        losses = optax.softmax_cross_entropy_with_integer_labels(
            logits, jnp.where(valid, y, 0))
        return (losses * valid).sum() / valid.sum()
    loss, grads = nnx.value_and_grad(loss_fn)(model)
    optimizer.update(model, grads)
    return loss

def train_steps(model, data, optimizer, num_steps, *, stop=None):  #@save
    """Minimize the mean cross-entropy of the logits model(X) for the labels
    Y over the minibatches (X, Y) of data, leaving out the labels -100, for
    num_steps steps or until stop(step) is true; return every step's loss."""
    losses, pending, step = [], [], 0
    while step < num_steps:
        for X, Y in data.train_dataloader():
            pending.append(_cross_entropy_step(
                model, optimizer, jnp.asarray(X), jnp.asarray(Y)))
            step += 1
            done = step >= num_steps or (stop is not None and stop(step))
            if len(pending) == 50 or done:  # Sync now and then
                losses.extend(float(l) for l in jax.device_get(pending))
                pending = []
            if done:
                return losses
```

接下来，`lm_perplexity` 在推理（inference）模式下，于小批量的迭代器上评估语言模型，并返回每个词元的 $\exp(\text{mean cross-entropy})$：

```{.python .input #adam-training-for-a-fixed-number-of-steps-1}
%%tab pytorch
def lm_perplexity(model, batches):  #@save
    """Perplexity of a language model on the minibatches (X, Y) of batches."""
    device = next(model.parameters()).device
    modes = {m: m.training for m in model.modules()}  # Restored at the end
    model.eval()  # Dropout off while we measure
    total, count = 0, 0
    with torch.inference_mode():
        for X, Y in batches:
            logits = model(X.to(device))
            total += F.cross_entropy(logits.flatten(0, 1),
                                     Y.to(device).flatten(), reduction='sum')
            count += Y.numel()
    for m, training in modes.items():
        m.training = training
    return math.exp(float(total) / count)
```

```{.python .input #adam-training-for-a-fixed-number-of-steps-1}
%%tab jax
@jax.jit(static_argnums=0)  #@save
def lm_loss_sum(graphdef, state, X, Y):
    """Summed next-token cross-entropy of a batch, and the model's state."""
    model = nnx.merge(graphdef, state)
    loss = optax.softmax_cross_entropy_with_integer_labels(model(X), Y).sum()
    return loss, nnx.state(model)

def lm_perplexity(model, batches):  #@save
    """Perplexity of a language model on the minibatches (X, Y) of batches."""
    # A view with dropout off, sharing the weights; one walk through it
    graphdef, state = nnx.split(nnx.view(model, deterministic=True,
                                         raise_if_not_found=False))
    total, count = 0, 0
    for X, Y in batches:
        loss, state = lm_loss_sum(graphdef, state, X, Y)
        total, count = total + loss, count + Y.size
    nnx.update(model, state)  # Keep statistics the model records, if any
    return math.exp(float(total) / count)
```

为了汇总并绘制带噪声的逐步损失，`final_loss` 对最后 $k = 100$ 步的损失取平均，`smooth` 计算 $25$ 步的分块平均，`steps_to_reach` 则找出平滑损失达到 `target` 的第一步：

```{.python .input #adam-a-tiny-language-model-5}
%%tab pytorch, jax
def final_loss(losses, k=100):  #@save
    """Mean of the last k losses; infinity if the run diverged."""
    v = sum(losses[-k:]) / k
    return v if math.isfinite(v) else float('inf')

def smooth(losses, k=25):  #@save
    """Means over consecutive blocks of k losses, for plotting."""
    return [sum(losses[i:i + k]) / k
            for i in range(0, len(losses) - k + 1, k)]

def steps_to_reach(losses, target, k=25):  #@save
    """First step at which the smoothed losses reach target; None if they
    never do."""
    for i, v in enumerate(smooth(losses, k)):
        if v <= target:
            return k * (i + 1)
    return None
```

最后，`lr_sweep` 对 `lrs` 里的每一个学习率，都从同一个随机种子（seed）训练一个新模型，并可每隔 `every` 步运行一次 `evaluate(model)`：

```{.python .input #adam-the-race-on-the-language-model-1}
%%tab pytorch
def lr_sweep(make_model, make_optimizer, data, lrs, seed,  #@save
             num_steps=2000, *, evaluate=None, metric='score', every=None,
             verbose=True):
    """Train make_model() with make_optimizer(model, lr) for each lr, from
    one initialization; return the loss curves and the evaluations."""
    every = every or num_steps
    curves, scores = {}, {}
    for lr in lrs:
        torch.manual_seed(seed)  # The same initialization for every lr
        model = make_model()
        optimizer = make_optimizer(model, lr)
        curves[lr], scores[lr] = [], []
        for _ in range(num_steps // every):
            curves[lr] += train_steps(model, data, optimizer, every)
            if evaluate is not None:
                scores[lr].append(evaluate(model))
        line = f'lr {lr:g}: final loss {final_loss(curves[lr]):.3f}'
        if scores[lr]:
            line += f', {metric} {scores[lr][-1]:.3f}'
        if verbose:
            print(line)
    return curves, scores
```

```{.python .input #adam-the-race-on-the-language-model-1}
%%tab jax
def lr_sweep(make_model, make_tx, data, lrs, seed,  #@save
             num_steps=2000, *, evaluate=None, metric='score', every=None,
             verbose=True):
    """Train make_model(rngs=...) with the optax transformation make_tx(lr)
    for each lr, from one initialization; return the loss curves and the
    evaluations."""
    every = every or num_steps
    curves, scores = {}, {}
    for lr in lrs:  # The same initialization for every lr
        model = make_model(rngs=nnx.Rngs(seed))
        optimizer = nnx.Optimizer(model, make_tx(lr), wrt=nnx.Param)
        curves[lr], scores[lr] = [], []
        for _ in range(num_steps // every):
            curves[lr] += train_steps(model, data, optimizer, every)
            if evaluate is not None:
                scores[lr].append(evaluate(model))
        line = f'lr {lr:g}: final loss {final_loss(curves[lr]):.3f}'
        if scores[lr]:
            line += f', {metric} {scores[lr][-1]:.3f}'
        if verbose:
            print(line)
    return curves, scores
```

## 基线小批量随机梯度下降与实验协议（Baseline Minibatch SGD Runs and Experimental Protocol）

现在用恒定学习率的小批量随机梯度下降建立基线（$2{,}000$ 步，不用动量（momentum），也不用权重衰减）。在 `TinyLM` 上，未训练的模型起步时略高于均匀分布的交叉熵 $\ln 256 \approx 5.55$ 奈特/字节（nats/byte）（初始 logit 的方差（variance）使它约为 $\sim 5.71$ 奈特/字节；练习 :exref:`ex_test-models-initial-loss`）。作为 WikiText-103 上的参照地标（landmark），一元（unigram）字节频率表约为 $\sim 3.2$ 奈特/字节，二元（bigram）字节对表约为 $\sim 2.5$ 奈特/字节（练习 :exref:`ex_test-models-landmarks`）。:numref:`fig_opt_loss_landmarks` 把这些地标放在同一把标尺上；本章的每一个损失都可以对照它来读。

![WikiText-103 上字节级语言建模的损失地标。灰色：未训练的 `TinyLM`，以及均匀猜测。蓝色：一元与二元字节表。橙色：下面测得的、随机梯度下降 $2{,}000$ 步之后的 `TinyLM`，以及本章后面调到最好的那些运行。](../img/mdl-opt-loss-landmarks.svg)
:label:`fig_opt_loss_landmarks`

我们先定义模型和普通随机梯度下降的工厂闭包（factory closure）`make_lm`、`sgd` 与 `new_seed`：

```{.python .input #test-models-a-first-run-with-minibatch-sgd-1}
%%tab pytorch
make_lm = lambda: TinyLM(len(data.vocab))
sgd = lambda model, lr: torch.optim.SGD(model.parameters(), lr)
new_seed = lambda: random.getrandbits(31)
```

```{.python .input #test-models-a-first-run-with-minibatch-sgd-1}
%%tab jax
make_lm = lambda rngs: TinyLM(len(data.vocab), rngs=rngs)
sgd = optax.sgd
new_seed = d2l.get_seed
```

在 `TinyLM` 上对 $\eta \in \{0.1, 0.5, 2.5\}$ 运行 `lr_sweep`，并把逐步损失相对均匀猜测的基线 $\ln 256$ 画出来，就会看到三种典型的学习率情形（regime）：

```{.python .input #test-models-a-first-run-with-minibatch-sgd-2}
%%tab pytorch, jax
lm_sgd, _ = lr_sweep(make_lm, sgd, data, lrs=[0.1, 0.5, 2.5], seed=new_seed())
d2l.plot(list(range(1, 2001)),
         list(lm_sgd.values()) + [[math.log(256)] * 2000],
         'step', 'training loss', xscale='log', ylim=[1.5, 6],
         legend=[f'lr {lr:g}' for lr in lm_sgd] + ['uniform guess'],
         legend_loc='outside', figsize=(5, 2.5))
```

* **过高（$\eta = 2.5$）：** 第一步之后就越过局部稳定性（stability）阈值 $2/L$，并在十步之内发散到 `inf`。
* **过低（$\eta = 0.1$）：** 下降平滑但缓慢，到第 $2{,}000$ 步只达到 $\sim 2.5$ 奈特/字节（二元表的水平）。
* **调得合适（$\eta = 0.5$）：** 网络穿过最初的高曲率区域时，早期会出现短暂的瞬态（transient）尖峰，随后恢复，达到大约 $2.1$ 奈特/字节。

在 `FashionCNN` 上，普通随机梯度下降取 $\eta = 0.3$ 时，训练损失约为 $\sim 0.22$，留出测试准确率约为 $\sim 90\%$：

```{.python .input #test-models-a-first-run-with-minibatch-sgd-3}
%%tab pytorch, jax
test_acc = lambda model: evaluate_accuracy(model, fashion.val_dataloader())
cnn_sgd, _ = lr_sweep(FashionCNN, sgd, fashion, lrs=[0.3], seed=new_seed(),
                      evaluate=test_acc, metric='test accuracy')
```

### 比较协议与显著性阈值（Comparison Protocol and Significance Thresholds）

按照《深度学习调参手册》（Deep Learning Tuning Playbook） :cite:`Godbole.Dahl.Gilmer.ea.2023`，公平地比较两种优化器，就要把学习率 $\eta$ 当作**讨厌超参数（nuisance hyperparameter）**：每种方法都必须单独扫描。扫描从共用的初始权重出发，用 `lr_sweep` 扫过一个对数间隔（log-spaced）的网格，而不是在任意取定的同一个学习率上比较两种优化器 :cite:`Schmidt.Schneider.Hennig.2021`。除了每个优化器在其最佳学习率上达到的最低损失，我们还跟踪它的**可用学习率范围**，也就是网格上最终与最优值相差不超过 $0.15$ 奈特的那些点。

在调好的学习率下，$5$ 个独立随机种子之间，`TinyLM` 最后 $100$ 步的训练损失（`final_loss`）和验证损失的波动范围约为 $\sim 0.01\text{--}0.015$ 奈特；`FashionCNN` 的训练损失大约波动 $\sim 0.02$，测试准确率大约波动 $\sim 1\%$。采用保守的 $3\times$ 范围裕量，单次运行的差别只有超过 `TinyLM` 上的 **$0.05$ 奈特**，或 `FashionCNN` 上的 **$0.06$ 的训练损失（$3\%$ 的测试准确率）**，才算统计上有意义；更小的差别算作平局，除非在多个种子上得到确认。

## 小结

经验比较把两个互补的神经网络基准配在一起。`TinyLM`（$470{,}784$ 个参数：其中 $90\%$ 是二维投影矩阵，$9\%$ 是嵌入，$<1\%$ 是一维向量）在 WikiText-103 随机 $64$ 字节窗口的单遍流式情形下训练，因此一次 $2{,}000$ 步的运行，每一步评估的都是新文本。`FashionCNN`（$421{,}642$ 个参数）在 Fashion-MNIST 上以每批 $256$ 张图像的小批量训练 $\sim 8.5$ 轮（epoch），同时用训练损失和留出测试准确率来评估。闭式（closed form）的均匀、一元和二元字节熵（entropy），在任何训练开始之前就为 `TinyLM` 的损失标尺定了锚。要把真正的算法改进与超参数、种子的敏感性分开，每一次比较都从相同的初始权重出发，为每个优化器单独扫描学习率 $\eta$，同时报告最优损失和可用学习率范围，并对照多种子的显著性阈值：`TinyLM` 上是 $0.05$ 奈特（`FashionCNN` 上是 $0.06$ 的损失或 $3\%$ 的准确率）。

## 练习

1. **训练前的初始损失。**
   :exlabel:`ex_test-models-initial-loss`
    1. 若 logit $z_1, \ldots, z_V$ 独立同分布（independent and identically distributed, i.i.d.）地抽自 $\mathcal{N}(0, s^2)$，并且与目标独立，利用 $\sum_{i=1}^V e^{z_i} \approx V \mathbb{E}[e^{z_i}] = V e^{s^2/2}$ 说明，期望（expectation）的初始交叉熵大约是 $\ln V + s^2 / 2$。
    1. 层归一化的输出均值为 $0$、方差为 $1$，头的权重与偏置抽自 $\mathcal{U}(-1/\sqrt{128}, 1/\sqrt{128})$。说明 $s^2 = 129/384 \approx 1/3$，并且 $\ln 256 + 1/6 \approx 5.71$ 奈特，与 `TinyLM` 第 $1$ 步的损失一致。若把头的权重和偏置初始化为零，初始损失是多少？

1. [code] **诊断 `FashionCNN` 上的损失曲线。** 用普通随机梯度下降，在 $\eta \in \{0.003, 0.03, 0.3, 1.0\}$ 上训练 `FashionCNN`，并在对数的步数轴上，把逐步损失相对均匀基线 $\ln 10 \approx 2.3026$ 画出来。对停在 $\ln 10$ 附近的那一次运行，查看一个小批量里死亡 ReLU 激活（activation）所占的比例，解释为什么梯度会消失（vanishing gradient）。
   :exlabel:`ex_test-models-diagnosis`

1. [code] **`TinyLM` 上发散的边缘。** 用 $5$ 个种子，在 $\eta \in \{0.7, 1.0, 1.4, 2.0\}$ 上扫描 `TinyLM` 的普通随机梯度下降（`lr_sweep(..., verbose=False)`）。记录存活率、发散的运行在哪一步失败，以及存活运行里最低的损失。
   :exlabel:`ex_test-models-edge`

1. [code] **多种子散布与标准误差（standard error）。** ● 用 $20$ 个种子，以 AdamW（:numref:`sec_adam`）在 $\eta = 3 \times 10^{-3}$（`weight_decay=0`）下训练 `TinyLM`，把 `final_loss` 的样本标准差（standard deviation）$\sigma$ 与正态极差估计 $\text{range}/3.7$ 比较，并计算要在两个标准误差（$\sigma\sqrt{2/k}$）的水平上检出 $0.005$ 奈特的差别，需要多少个种子 $k$。
   :exlabel:`ex_test-models-range`

1. [code] **训练损失与验证损失，以及小语料上的过拟合（overfitting）。**
   :exlabel:`ex_test-models-held-out`
    1. 解释为什么 `final_loss`（对最后 $100$ 个训练步取平均）会比 `TinyLM` 上第 $2000$ 步之后的验证损失略高（$0.02\text{--}0.03$ 奈特），并在留出的训练窗口上评估最终的检查点（checkpoint）来核对。
    1. 用 `WikiText103(batch_size=64, num_steps=64, num_train=100000)` 把语料限制到 $100{,}000$ 字节（$2{,}000$ 步里 $\sim 80$ 轮），并每 $250$ 步画出训练损失与验证损失（`every=250`）。

1. [code] **基于计数的 $n$ 元语法（n-gram）地标。** 用 `WikiText103` 的前 $10^7$ 个训练字节，在验证划分上计算经验的字节一元熵（$\sim 3.2$ 奈特），以及加一平滑（add-one smoothing）的二元交叉熵（$\sim 2.5$ 奈特）和三元（trigram）交叉熵，并与 `TinyLM` 的 $2{,}000$ 步随机梯度下降损失（大约 $2.1$ 奈特）和 AdamW 损失（$1.59$ 奈特，:numref:`sec_adam`）比较。
   :exlabel:`ex_test-models-landmarks`

[讨论](https://d2l.discourse.group/t/36884)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §9.3]{.kicker}

两个测试模型：TinyLM 与 FashionCNN<br>**字节级 Transformer · 卷积分类器 · 基于计数的地标 · 学习率扫描协议 · 多种子显著性**
:::
:::

::: {.slide title="从可解的二次型到神经网络基准（From Solvable Quadratics to Neural Network Benchmarks）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **二次型为什么不够：** 神经网络的锐度（sharpness）$\lambda_{\max}(\mathbf{x}_t)$ 会随训练变化，层与层之间的梯度可以相差 $40\times$，随机种子也会带来方差。
- **三条实验支柱：**
  1. **两个互补的模型：** `TinyLM` 是单遍的字节 Transformer，`FashionCNN` 是多轮的图像卷积神经网络（convolutional neural network, CNN）。
  2. **未训练时的损失地标：** 均匀、一元、二元字节熵的闭式。
  3. **公平的调参协议：** 从共用的种子出发，为每一支单独扫描学习率，显著性阈值取多种子波动的 $3\times$。
:::

::: {.col .fig .big}
@fig:ch09-opt-test-quad-vs-net
:::
:::
:::

::: {.slide title="基准一：单遍 WikiText-103 字节上的 TinyLM（Benchmark 1: TinyLM on Single-Pass WikiText-103 Bytes）"}
[语言建模基准]{.kicker}

::: {.cols .vc}
::: {.col}
- **自回归的字节预测（$V = 256$）：** 给定连续 $64$ 个字节的上下文窗口，预测下一个 UTF-8 字节。
- **单遍的流式情形：**
  - 语料：WikiText-103 的第一个分片（维基百科文章的 $\sim 2.7 \times 10^8$ 个 UTF-8 字节）。
  - 小批量：$b = 64$ 个长度为 $64$ 字节的窗口（每步 $4{,}096$ 个目标字节），在随机的字节偏移处抽取。
  - 一次 $2{,}000$ 步的运行处理 $8.2 \times 10^6$ 个字节（语料的 $\sim 3\%$），因此每一步训练评估的都是没见过的新文本，不会靠记忆。
:::

::: {.col .fig}
@!adam-a-tiny-language-model-1
:::
:::
:::

::: {.slide title="TinyLM 的内部：仅解码器 Transformer 的架构（Inside TinyLM: Decoder-Only Transformer Architecture）"}
[模型结构]{.kicker}

::: {.cols .vc}
::: {.col}
- **嵌入：** $\mathbf{H}_0 = \mathbf{E}_{\text{tok}}(\mathbf{X}) + \mathbf{E}_{\text{pos}}(0..63) \in \mathbb{R}^{B \times 64 \times 128}$，从 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 初始化。
- **两个前置归一化（pre-norm）残差块（$d_{\text{model}} = 128, 2\text{ heads}$）：**
  $$\mathbf{H} \leftarrow \mathbf{H} + \text{CausalMHA}(\text{LN}_1(\mathbf{H}))$$
  $$\mathbf{H} \leftarrow \mathbf{H} + \text{MLP}_{\text{GELU}}(\text{LN}_2(\mathbf{H}))$$
- **读出头：** $\text{Linear}_{128 \to 256}(\text{LN}(\mathbf{H}))$，从 $\mathcal{U}(-1/\sqrt{\text{fan-in}}, 1/\sqrt{\text{fan-in}})$ 初始化。
:::

::: {.col .fig}
@fig:ch09-opt-test-tinylm-arch
:::
:::
:::

::: {.slide title="TinyLM 的参数普查：三个结构组（Parameter Census of TinyLM: Three Structural Groups）"}
[参数在哪里]{.kicker}

对优化器来说，`TinyLM` 的 $470{,}784$ 个参数分成三个不同的结构组：

- **1. 稠密的二维权重矩阵（$425{,}984$ 个参数，$90.5\%$）：** 每一层四个矩阵（`qkv` 为 $128 \to 384$，`proj` 为 $128 \to 128$，`mlp` 为 $128 \to 512 \to 128$），再加上输出 `head`（$128 \to 256$）。这些矩阵在 AdamW 里做权重衰减（§{sec_adam}）；内部矩阵在 Muon 里正交化（§{sec_muon}）。
- **2. 嵌入查找表（$40{,}960$ 个参数，$8.7\%$）：** `token_emb`（$256 \times 128$）和 `pos_emb`（$64 \times 128$）；收到与字节频率成正比的稀疏行梯度。
- **3. 一维向量（$3{,}840$ 个参数，$0.8\%$）：** 线性偏置，以及层归一化的缩放与移位。
:::

::: {.slide title="TinyLM 的参数普查：三个结构组（续）（Parameter Census of TinyLM: Three Structural Groups (cont.)）" layout="tall-output"}
[参数在哪里]{.kicker}

普查列出每一个参数张量（tensor）的形状（shape）和大小，然后是三个组的合计：

@!adam-a-tiny-language-model-3
:::

::: {.slide title="基准二：Fashion-MNIST 图像上的 FashionCNN（Benchmark 2: FashionCNN on Fashion-MNIST Images）"}
[卷积分类器]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么要第二种架构？** 在 Transformer 上很大的优化器差距，到了卷积网络上往往会缩小。
- **架构（$421{,}642$ 个参数）：**
  - `conv1`（$1 \to 32$，$3 \times 3$，ReLU，$2 \times 2$ 最大池化 $\to 32 \times 14 \times 14$）：$320$ 个参数。
  - `conv2`（$32 \to 64$，$3 \times 3$，ReLU，$2 \times 2$ 最大池化 $\to 64 \times 7 \times 7$）：$18{,}496$ 个参数。
  - `fc1`（$3{,}136 \to 128$，ReLU）：$401{,}536$ 个参数（**占总量的 $95\%$**）。
  - `fc2`（$128 \to 10$ 个 logit）：$1{,}290$ 个参数。
:::

::: {.col .fig}
@-adam-the-same-race-on-a-cnn-1
:::
:::
:::

::: {.slide title="并排比较两个神经基准（Comparing Our Two Neural Benchmarks Side by Side）"}
[互补的情形]{.kicker}

::: {.cols .vc}
::: {.col}
- **单遍与多轮所见的数据（$2{,}000$ 步）：**
  - `TinyLM` 见到 $0.03$ 轮（$270\text{M}$ 字节的 $3\%$）——每一步都是没见过的新文本，不会去记忆。
  - `FashionCNN` 见到 $8.5$ 轮（在 $60\text{K}$ 张图像上做 $512\text{K}$ 次评估），需要留出测试准确率来跟踪过拟合。
- **互补的参数几何：**
  - `TinyLM` 把 $90.5\%$ 的权重分布在 $9$ 个 Transformer 矩阵上，外加稀疏嵌入；`FashionCNN` 把 $95\%$ 的权重集中在 `fc1`。
:::

::: {.col .fig .big}
@fig:ch09-opt-test-regime-comparison
:::
:::
:::

::: {.slide title="共用的训练套件与评估工具（Shared Training Harness and Evaluation Utilities）"}
[实验的基础设施]{.kicker}

::: {.cols .vc}
::: {.col}
- **受控的扫描与循环（`lr_sweep`、`train_steps`）：** 把同一份随机初始化复制到对数间隔的 $\eta$ 网格上，并跑 $T = 2{,}000$ 个小批量。
- **平滑后的轨迹指标（`final_loss`、`steps_to_reach`）：** 对最后 $k = 100$ 步的损失取平均，并找出第一个达到目标阈值的 $25$ 步块。
- **留出评估（`lm_perplexity`、`evaluate_accuracy`）：** 在评估模式下，为 $1.1\text{M}$ 个验证字节或 $10{,}000$ 张测试图像打分。
:::

::: {.col .fig .big}
@fig:ch09-opt-test-harness-flow
:::
:::
:::

::: {.slide title="任何训练之前的信息论地标（Information-Theoretic Landmarks Before Any Training）"}
[给损失标尺做校准]{.kicker}

::: {.cols .vc}
::: {.col}
- **未训练的第 1 步（$\approx 5.71$ 奈特）：** 随机的头 logit 满足 $z_i \sim \mathcal{N}(0, s^2)$，$s^2 \approx 1/3$，在均匀值之上加上方差惩罚 $s^2/2 \approx 0.17$。
- **均匀随机猜测（$5.55$ 奈特）：** $\ln 256$（在 `FashionCNN` 上是 $\ln 10 \approx 2.30$）。
- **一元字节频率（$\approx 3.18$ 奈特）：** 不看上下文的 UTF-8 边际计数。
- **二元表（$\approx 2.50$ 奈特）：** 条件分布 $p(b_t \mid b_{t-1})$；把损失做到 $2.50$ 奈特以下，就说明学到了跨多个字节的上下文。
:::

::: {.col .fig .big}
@fig:ch09-opt-test-loss-landmarks
:::
:::
:::

::: {.slide title="TinyLM 上三种学习率的基线小批量随机梯度下降（Baseline Minibatch SGD on TinyLM Across Three Rates）"}
[三种典型情形]{.kicker}

::: {.cols .vc}
::: {.col}
- 从相同的初始权重出发，把普通的小批量随机梯度下降（无动量、无权重衰减，$2{,}000$ 步）在 $\eta \in \{0.1, 0.5, 2.5\}$ 上扫一遍，会看到三条不同的轨迹：
  - **$\eta = 0.1$（蓝）：** 平滑、单调地下降，结束时**大约 $2.5$ 奈特**——刚够到二元表这个地标（$2.5$）。
  - **$\eta = 0.5$（橙）：** 前 $30$ 步向上冲高 $>1$ 奈特，随后恢复，达到**大约 $2.1$ 奈特**。
  - **$\eta = 2.5$（绿）：** 第 1 步下降，第 2 步冲过 $6$ 奈特，并在 $10$ 步之内发散到 **`inf`**。
:::

::: {.col .fig}
@!test-models-a-first-run-with-minibatch-sgd-2
:::
:::
:::

::: {.slide title="从损失曲线诊断学习率的失效模式（Diagnosing Learning-Rate Failure Modes from Loss Curves）"}
[读训练日志]{.kicker}

::: {.cols .vc}
::: {.col}
- **$\eta = 0.1$（行程预算不足）：** 到第 $2{,}000$ 步仍在平滑下降；累计行程 $B_T = \eta T = 200$ 太小 $\to$ **提高 $\eta$**。
- **$\eta = 0.5$（靠近初始锐度的边缘 $2/L$）：** 第 $1\text{--}30$ 步出现 $>1$ 奈特的早期尖峰，随后快速下降到大约 $2.1$ 奈特 $\to$ **加上预热（warmup，§{sec_scheduler}）或裁剪（clipping，§{sec_practice}）**。
- **$\eta = 2.5$（超过 $2/\lambda_{\max}$）：** 第 1 步冲过了头，掉进更陡的盆地，并发散到 `inf` $\to$ **降低 $\eta$**。
:::

::: {.col .fig .big}
@fig:ch09-opt-test-lr-diagnosis
:::
:::
:::

::: {.slide title="FashionCNN 上的基线小批量随机梯度下降（Baseline Minibatch SGD on FashionCNN）"}
[分类基线]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 `FashionCNN`（$b = 256$ 张图像）上，用 $\eta = 0.3$ 的普通随机梯度下降，跑完全相同的 $2{,}000$ 步 `train_steps` 循环，就得到我们的图像分类基线：
  - **最终训练损失：** $\approx 0.22\text{--}0.23$ 奈特（从均匀分布的 $\ln 10 \approx 2.30$ 降下来）。
  - **留出测试准确率：** $\approx 89.5\%\text{--}90.5\%$。
- 合在一起，**普通随机梯度下降下的 `TinyLM`（大约 $2.1$ 奈特）**和 **`FashionCNN`（损失 $0.22$ / 测试准确率 $90\%$）**，就是 §{sec_momentum}–§{sec_practice} 的参照基线。
:::

::: {.col .fig}
@!test-models-a-first-run-with-minibatch-sgd-3
:::
:::
:::

::: {.slide title="公平比较：讨厌参数协议（Fair Comparisons: The Nuisance Parameter Protocol）"}
[实验设计]{.kicker}

::: {.cols .vc}
::: {.col}
- **固定 $\eta$ 的比较为什么会失败：** 普通随机梯度下降乘的是原始梯度（$\eta^\star \approx 0.5$），AdamW 则把步长归一化（$\eta^\star \approx 3 \times 10^{-3}$）。
- **讨厌超参数的调参（Godbole 等人，2023）：** 从共用的初始权重出发，在对数间隔的网格上为每一种优化器单独扫描 $\eta$。
- **峰值和宽度都要报告：** 取出 $\eta^\star$ 处调好的分数，*以及*最终落在 $\eta^\star$ 的 $+0.15$ 奈特以内的可用学习率范围。
:::

::: {.col .fig .big}
@fig:ch09-opt-test-nuisance-protocol
:::
:::
:::

::: {.slide title="峰值表现和可用学习率范围都要报告（Reporting Both Peak Performance and Usable LR Range）"}
[稳健性与峰值分数]{.kicker}

在对数间隔的网格上读一次学习率扫描 `lr_sweep`（例如相邻学习率相差 $\sim 3\times$）时，每种优化器取出两个不同的指标：

- **1. 网格最优 $\eta^\star$ 处调好的分数：** 在测过的网格点里达到的最低 `final_loss`（或验证损失），各点从相同的初始权重出发。
- **2. 可用学习率范围：** 最终落在最优值 **$+0.15$ 奈特** 以内的那些网格学习率所覆盖的区间（$>10\times$ 多种子的散布）。
  - *`TinyLM` 上的例子：* 普通随机梯度下降在 $\{0.1, 0.5, 2.5\}$ 上，只有一个网格点可用（$\eta = 0.5$，大约 $2.1$ 奈特）（$\eta = 0.1$ 大约差 $0.35$ 奈特；$\eta = 2.5$ 发散到 `inf`）。
  - 到 §{sec_adam}–§{sec_muon} 会看到，自适应（adaptive）优化器和正交化之后的优化器，把这个可用窗口拉宽一个数量级（$10^{-3}$ 到 $10^{-2}$，或 $3 \times 10^{-2}$）。
:::

::: {.slide title="多种子散布与 3× 显著性阈值（Multi-Seed Spread and the 3× Significance Threshold）"}
[统计上的严格]{.kicker}

::: {.cols .vc}
::: {.col}
- **逐次运行的种子波动：** 不同的初始权重和小批量抽取，使 5 个种子的范围在 `TinyLM` 上相差 $0.010\text{--}0.015$ 奈特，在 `FashionCNN` 上相差 $0.8\%\text{--}1.0\%$ 的准确率。
- **单次运行的 $3\times$ 判定阈值：**
  - **`TinyLM`：** 改进至少要有 **$\ge 0.05$ 奈特/字节**。
  - **`FashionCNN`：** 改进至少要有 **$\ge 0.06$ 的损失**，或 **$\ge 3.0\%$ 的准确率**。
- 更小的单次运行差距视为**统计上的平局**，除非在多个种子上取过平均。
:::

::: {.col .fig .big}
@fig:ch09-opt-test-seed-threshold
:::
:::
:::

::: {.slide title="概念检查：地标、曲线诊断与种子（Concept Check: Landmarks, Curve Diagnosis, and Seeds）"}
[检查你的理解]{.kicker}

把本节的实验协议用到三个具体问题上：

1. **零初始化的头：** 练习 1 里，未训练的 `TinyLM` 使用默认的随机头权重（$s^2 \approx 1/3$），从 $\ln 256 + s^2/2 \approx 5.71$ 奈特起步。若输出头的权重和偏置都初始化成精确的零，它第 1 步的损失是多少？
2. **结果，还是统计平局？** 从共用的初始权重出发，做一次 $2{,}000$ 步的运行。优化器 A 在 `TinyLM` 上得到 $1.57$ 奈特，在 `FashionCNN` 上准确率为 $90.4\%$；优化器 B 得到 $1.59$ 奈特，准确率为 $89.6\%$。哪一个获胜？
3. **`TinyLM` 上的训练损失与验证损失：** 为什么 `TinyLM` 在第 $2{,}000$ 步之后的验证损失，通常比 `final_loss` *低* $0.02\text{--}0.03$ 奈特？
:::

::: {.slide title="概念检查：地标、曲线诊断与种子（答案）（Concept Check: Landmarks, Curve Diagnosis, and Seeds (answers)）"}
[检查你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. 头的权重和偏置为零时，logit 为零（$\mathbf{z} = \mathbf{0}$），得到精确的均匀分布 $p_i = 1/256$，初始损失是 **$\ln 256 \approx 5.545$ 奈特**（从第 1 步起就低 $0.17$ 奈特）。
2. **两者都是平局。** 在 `TinyLM` 上，$|1.57 - 1.59| = 0.02 < 0.05$ 奈特；在 `FashionCNN` 上，$|90.4\% - 89.6\%| = 0.8\% < 3.0\%$。要分辨 $0.02$ 奈特的差距，需要在多个种子上取平均。
3. 因为 `TinyLM` 每一步看到的都是新文本（没有过拟合），而且在第 $1{,}900$ 步和第 $2{,}000$ 步之间仍在变好，`final_loss` 平均的是第 $1{,}901\text{--}2{,}000$ 步，验证评估的则是第 $2{,}000$ 步结束时的权重。
:::
:::

::: {.slide title="小结：测试模型、地标与调参协议（Summary: Test Models, Landmarks, and Tuning Protocol）"}
[要点]{.kicker}

| 组件 | 规格 | 要记住的关键数字 | 教学作用 |
| :--- | :--- | :--- | :--- |
| **WikiText-103 上的 `TinyLM`** | 两块 Transformer，$d=128$，$2$ 个头，$64 \times 64$ 的字节批量 | $470{,}784$ 个参数（$90\%$ 矩阵，$9\%$ 嵌入，$1\%$ 向量）；$2{,}000$ 步覆盖语料的 $3\%$ | 不靠记忆的单遍预训练（pretraining）基准 |
| **Fashion-MNIST 上的 `FashionCNN`** | 2 个卷积–ReLU–池化阶段 + 2 个全连接层（fully connected layer），$b = 256$ 张图像 | $421{,}642$ 个参数（$95\%$ 在 `fc1`）；$2{,}000$ 步里 $8.5$ 轮 | 带留出准确率的多轮分类基准 |
| **未训练时的损失地标** | 闭式的，或基于计数的字节预测 | 未训练 $5.71 \to$ 均匀 $5.55 \to$ 一元 $3.2 \to$ 二元 $2.5$ 奈特 | 说明给定的奈特/字节在语义上是什么意思 |
| **普通随机梯度下降的基线** | $2{,}000$ 步，恒定的 $\eta$，在网格上调过 | `TinyLM` 在 $\eta=0.5$：**$\approx 2.1$ 奈特**；`FashionCNN` 在 $\eta=0.3$：**损失 $0.22$ / 准确率 $90\%$** | 动量、AdamW 和 Muon 必须越过的参照线 |
| **比较与显著性** | 从共用种子出发，每一支单独扫描学习率 | 单次运行的阈值：**$0.05$ 奈特**（`TinyLM`），**$0.06$ 损失 / $3\%$ 准确率**（`FashionCNN`） | 把算法上的收益，与讨厌参数的调参和种子噪声分开 |
:::

