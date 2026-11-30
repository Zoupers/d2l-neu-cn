# 视觉 Transformer（Vision Transformer, ViT）
:label:`sec_vision-transformer`

卷积神经网络（convolutional neural network, CNN）（:numref:`chap_cnn`、:numref:`chap_modern_cnn`）把关于图像的两条几何先验直接写进架构：**空间局部性（spatial locality）**（$k \times k$ 的卷积核（kernel）只耦合相邻像素）和**平移等变性（translation equivariance）**（同一组核的权重（weight）滑过每一个 $(r, c)$ 位置）。标准的双向（bidirectional）Transformer 编码器（encoder）（:numref:`sec_transformer`）*并没有*内建的二维网格邻居概念，也没有平移等变性，它能否有竞争力地对图像分类？

直接对单个像素施加自注意力（self-attention），代价关于像素数是二次的：即便一张 $96 \times 96$ 的图像也有 $9{,}216$ 个像素（每个注意力头（attention head）有 $9216^2 \approx 8.5 \times 10^7$ 对）。:citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` 提出**视觉 Transformer**（:numref:`fig_vit`），把图像词元化（token）为网格上互不重叠的 $p \times p$ **图像块（patch）**：一张 $96 \times 96$ 的图像在图像块大小 $p = 16$ 时，变成一条短序列（sequence），只有 $m = (96 / 16)^2 = 36$ 个图像块词元。每个图像块被投影到宽度 $d$，前面拼上一个可学习的 `<cls>` 词元，再加上学到的一维位置嵌入（positional embedding），这 37 个词元经过 $L$ 个双向的前置归一化（pre-norm）Transformer 块（Transformer block）。

```{.python .input #vision-transformer}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #vision-transformer}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 图像块即词元（Patches as Tokens）（`PatchEmbedding`）

把形状为 $(B, C, H, W)$ 的图像张量（tensor）划分成互不重叠的 $p \times p$ 图像块，再对每个图像块施加共享的线性投影 $\mathbb{R}^{C p^2} \to \mathbb{R}^d$，这等价于**核大小为 $p \times p$、步幅（stride）为 $p$、输出通道（channel）数为 $d$ 的二维卷积**，随后把高度 $H/p$、宽度 $W/p$ 的二维空间网格展平成一条由 $m = (H/p)(W/p)$ 个词元向量组成的序列：

```{.python .input #vision-transformer-patches-as-tokens-1}
%%tab pytorch
class PatchEmbedding(nn.Module):  #@save
    """Image-to-sequence stem of the vision transformer."""
    def __init__(self, img_size=96, patch_size=16, num_hiddens=512,
                 num_channels=3):
        super().__init__()
        # A partial trailing patch would silently shrink the token grid
        assert img_size % patch_size == 0, 'patches must tile the image'
        self.num_patches = (img_size // patch_size) ** 2
        self.conv = nn.Conv2d(num_channels, num_hiddens,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, X):  # (batch, c, h, w) -> (batch, patches, d)
        return self.conv(X).flatten(2).transpose(1, 2)
```

```{.python .input #vision-transformer-patches-as-tokens-1}
%%tab jax
class PatchEmbedding(nnx.Module):  #@save
    """Image-to-sequence stem of the vision transformer."""
    def __init__(self, img_size=96, patch_size=16, num_hiddens=512,
                 num_channels=3, *, rngs):
        # A partial trailing patch would silently shrink the token grid
        assert img_size % patch_size == 0, 'patches must tile the image'
        self.num_patches = (img_size // patch_size) ** 2
        # PyTorch's default initialization: U(-a, a), a = 1/sqrt(fan_in)
        a = (num_channels * patch_size ** 2) ** -0.5
        init = lambda key, shape, dtype=jnp.float32: jax.random.uniform(
            key, shape, dtype, -a, a)
        self.conv = nnx.Conv(num_channels, num_hiddens,
                             kernel_size=(patch_size, patch_size),
                             strides=patch_size, padding='VALID',
                             kernel_init=init, bias_init=init, rngs=rngs)

    def __call__(self, X):  # (batch, h, w, c) -> (batch, patches, d)
        X = self.conv(X)
        return X.reshape(X.shape[0], -1, X.shape[-1])
```

在四张 $96 \times 96$ 单通道图像、图像块大小 $p = 16$ 的小批量（minibatch）上，`PatchEmbedding` 输出 $(96 / 16)^2 = 36$ 个宽度为 $d = 512$ 的图像块词元：

```{.python .input #vision-transformer-patches-as-tokens-2}
%%tab pytorch
img_size, patch_size, num_hiddens, batch_size = 96, 16, 512, 4
patch_emb = PatchEmbedding(img_size, patch_size, num_hiddens, num_channels=1)
X = torch.zeros(batch_size, 1, img_size, img_size)
d2l.check_shape(patch_emb(X),
                (batch_size, (img_size//patch_size)**2, num_hiddens))
```

```{.python .input #vision-transformer-patches-as-tokens-2}
%%tab jax
img_size, patch_size, num_hiddens, batch_size = 96, 16, 512, 4
patch_emb = PatchEmbedding(img_size, patch_size, num_hiddens, num_channels=1,
                           rngs=nnx.Rngs(d2l.get_key()))
X = jnp.zeros((batch_size, img_size, img_size, 1))
d2l.check_shape(patch_emb(X),
                (batch_size, (img_size//patch_size)**2, num_hiddens))
```

## 视觉 Transformer 的架构（The Vision Transformer Architecture）

![在一张 $96 \times 96$ 的图像上的视觉 Transformer。一次步幅卷积把 $6 \times 6$ 网格上的 $16 \times 16$ 图像块变成 36 个词元。前面拼上一个学到的“&lt;cls&gt;”词元，并加上学到的位置嵌入；$L$ 个前置归一化 Transformer 块处理全部 37 个词元，线性头对“&lt;cls&gt;”词元的最终表示做分类。](../img/mdl-transformers-vit.svg)
:label:`fig_vit`

### 编码器块（The Encoder Block）（`ViTBlock`）

沿用 :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021`，`ViTBlock` 把可配置的 `d2l.TransformerBlock`（:numref:`sec_transformer-block`）子类化，使用前置归一化的层归一化（layer normalization, LayerNorm），以及隐藏宽度由 `mlp_num_hiddens` 指定的两层 `GELU` 多层感知机（multilayer perceptron, MLP）。注意力投影默认不带偏置（bias）（`use_bias=False`），而多层感知机的两个线性层和 `LayerNorm` 保留各自的偏置：

```{.python .input #vision-transformer-the-vision-transformer-block-1}
%%tab pytorch
class ViTBlock(d2l.TransformerBlock):  #@save
    """Pre-norm block with LayerNorm and an exact-GELU MLP."""
    def __init__(self, num_hiddens, mlp_num_hiddens, num_heads, dropout,
                 use_bias=False):
        super().__init__(
            num_hiddens, num_heads, dropout=dropout, norm='layer',
            bias=use_bias, ffn_factory=lambda: nn.Sequential(
                nn.Linear(num_hiddens, mlp_num_hiddens),
                nn.GELU(),  # Exact GELU
                nn.Dropout(dropout),
                nn.Linear(mlp_num_hiddens, num_hiddens)))
```

```{.python .input #vision-transformer-the-vision-transformer-block-1}
%%tab jax
class ViTBlock(d2l.TransformerBlock):  #@save
    """Pre-norm block with LayerNorm and an exact-GELU MLP."""
    def __init__(self, num_hiddens, mlp_num_hiddens, num_heads, dropout,
                 use_bias=False, *, rngs):
        super().__init__(
            num_hiddens, num_heads, dropout=dropout, norm='layer',
            bias=use_bias, rngs=rngs, ffn_factory=lambda rngs: nnx.Sequential(
                d2l.Linear(num_hiddens, mlp_num_hiddens, rngs=rngs),
                lambda X: jax.nn.gelu(X, approximate=False),  # Exact GELU
                nnx.Dropout(dropout, rngs=rngs),
                d2l.Linear(mlp_num_hiddens, num_hiddens, rngs=rngs)))
```

### `<cls>` 词元、位置嵌入与 `ViT`（The `<cls>` Token, Position Embeddings, and ViT）

为了把 $m$ 个图像块表示聚合成单一的图像级向量，且不偏向任何一个空间位置，`ViT` 在索引 $0$ 处前置一个形状为 $(1, 1, d)$ 的可学习参数（parameter）向量 `cls_token`，在全部 $m + 1$ 个位置上加上形状为 $(1, m + 1, d)$ 的可学习位置嵌入表 `pos_embedding`，运行 $L$ 个 `ViTBlock` 层（layer），用 `LayerNorm` 做归一化（normalization），再把索引 $0$（`X[:, 0]`）送入线性分类头：

```{.python .input #vision-transformer-the-full-model}
%%tab pytorch
class ViT(d2l.Classifier):  #@save
    """Vision transformer."""
    def __init__(self, *, img_size, patch_size, num_hiddens, mlp_num_hiddens,
                 num_heads, num_blks, num_steps, emb_dropout=0.0,
                 blk_dropout=0.0, lr=1e-3, use_bias=False, num_classes=10,
                 num_channels=1):
        super().__init__()
        self.save_hyperparameters()
        self.patch_embedding = PatchEmbedding(
            img_size, patch_size, num_hiddens, num_channels)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, num_hiddens))
        num_tokens = self.patch_embedding.num_patches + 1  # Add the cls token
        # Positional embeddings are learnable, initialized to small noise
        self.pos_embedding = nn.Parameter(
            torch.randn(1, num_tokens, num_hiddens) * 0.02)
        self.dropout = nn.Dropout(emb_dropout)
        self.blks = nn.ModuleList([
            ViTBlock(num_hiddens, mlp_num_hiddens, num_heads, blk_dropout,
                     use_bias=use_bias) for _ in range(num_blks)])
        self.head = nn.Sequential(nn.LayerNorm(num_hiddens, eps=1e-5),
                                  nn.Linear(num_hiddens, num_classes))

    def forward(self, X):
        X = self.patch_embedding(X)  # (batch, patches, d)
        cls = self.cls_token.expand(X.shape[0], -1, -1)
        X = self.dropout(torch.cat((cls, X), 1) + self.pos_embedding)
        for blk in self.blks:
            X = blk(X)
        return self.head(X[:, 0])

    def configure_optimizers(self):
        # AdamW decays weight matrices and kernels; it exempts biases, norm
        # parameters, the class token, and the position embeddings
        named = list(self.named_parameters())
        decay = lambda n, p: p.ndim >= 2 and n not in ('cls_token',
                                                        'pos_embedding')
        optim = torch.optim.AdamW(
            [{'params': [p for n, p in named if decay(n, p)]},
             {'params': [p for n, p in named if not decay(n, p)],
              'weight_decay': 0.0}], lr=self.lr, weight_decay=0.05)
        # Linear warmup over the first tenth of the steps, then cosine
        return optim, torch.optim.lr_scheduler.LambdaLR(optim, lambda t: (
            d2l.cosine_warmup(t, self.num_steps, self.num_steps // 10)))
```

```{.python .input #vision-transformer-the-full-model}
%%tab jax
class ViT(d2l.Classifier):  #@save
    """Vision transformer."""
    def __init__(self, *, img_size, patch_size, num_hiddens, mlp_num_hiddens,
                 num_heads, num_blks, num_steps, emb_dropout=0.0,
                 blk_dropout=0.0, lr=1e-3, use_bias=False, num_classes=10,
                 num_channels=1, rngs):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        self.patch_embedding = PatchEmbedding(
            img_size, patch_size, num_hiddens, num_channels, rngs=rngs)
        self.cls_token = nnx.Param(jnp.zeros((1, 1, num_hiddens)))
        num_tokens = self.patch_embedding.num_patches + 1  # Add the cls token
        # Positional embeddings are learnable, initialized to small noise
        self.pos_embedding = nnx.Param(
            rngs.params.normal((1, num_tokens, num_hiddens)) * 0.02)
        self.dropout = nnx.Dropout(emb_dropout, rngs=rngs)
        self.blks = nnx.List([
            ViTBlock(num_hiddens, mlp_num_hiddens, num_heads, blk_dropout,
                     use_bias=use_bias, rngs=rngs) for _ in range(num_blks)])
        self.head = nnx.Sequential(
            nnx.LayerNorm(num_hiddens, epsilon=1e-5, rngs=rngs),
            d2l.Linear(num_hiddens, num_classes, rngs=rngs))

    def forward(self, X):
        X = self.patch_embedding(X)  # (batch, patches, d)
        cls = jnp.broadcast_to(self.cls_token[...], (len(X), 1, X.shape[2]))
        X = self.dropout(jnp.concatenate((cls, X), 1) + self.pos_embedding)
        for blk in self.blks:
            X = blk(X)
        return self.head(X[:, 0])

    def configure_optimizers(self):
        # AdamW decays weight matrices and kernels; it exempts biases, norm
        # parameters, the class token, and the position embeddings
        decay = lambda params: jax.tree_util.tree_map_with_path(
            lambda path, p: p.ndim >= 2 and path[0].key not in (
                'cls_token', 'pos_embedding'), params)
        # Linear warmup over the first tenth of the steps, then cosine
        return optax.adamw(lambda t: self.lr * d2l.cosine_warmup(
            t, self.num_steps, self.num_steps // 10), weight_decay=0.05,
            mask=decay)
```

## 在 Fashion-MNIST 上训练（Training on Fashion-MNIST）

### 第一次运行（A First Run）
:label:`subsec_vit-first-run`

我们用 AdamW（$\lambda = 0.05$）、线性预热（warmup）和余弦学习率（learning rate）衰减，在 $96 \times 96$ 的 Fashion-MNIST 上把一个 2 块的 `ViT`（$d = 512, d_{\textrm{mlp}} = 2048, H = 8, L = 2, p = 16$，参数量 $\approx 6.5\textrm{M}$）训练 10 轮（epoch）：

```{.python .input #vision-transformer-a-first-run-1}
%%tab pytorch, jax
data = d2l.FashionMNIST(batch_size=128, resize=(96, 96))
num_steps = 10 * len(data.train_dataloader())  # Ten epochs of minibatches
hparams = dict(img_size=96, patch_size=16, num_hiddens=512,
               mlp_num_hiddens=2048, num_heads=8, num_blks=2,
               emb_dropout=0.1, blk_dropout=0.1, num_steps=num_steps)
```

训练之前，我们实例化 `model = vit()`，并保存一份初始的随机图像块位置嵌入 `pos_init`，以便之后测量训练在初始化之外额外带来了多少空间结构：

```{.python .input #vision-transformer-a-first-run-3}
%%tab pytorch
vit = lambda: ViT(**hparams, lr=3e-4)  # A fresh model at the tuned rate
model = vit()
pos_init = model.pos_embedding[0, 1:].detach().clone()  # The initial noise
```

```{.python .input #vision-transformer-a-first-run-3}
%%tab jax
vit = lambda: ViT(**hparams, lr=3e-4, rngs=nnx.Rngs(d2l.get_key()))
model = vit()  # A fresh model at the tuned rate
pos_init = model.pos_embedding[0, 1:]  # The initial noise, a new array
```

用 `d2l.Trainer` 把 `model` 拟合 10 轮，在上采样到 $96 \times 96$ 的 Fashion-MNIST 图像上，验证准确率（accuracy）大约达到 $89\%$：

```{.python .input #vision-transformer-a-first-run-2}
%%tab pytorch, jax
trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(model, data)
vit_history = trainer.history
vit_params, vit_acc = d2l.num_params(model), vit_history['val_acc'][-1]
print(f'ViT: {vit_params/1e6:.1f}M parameters, '
      f'validation accuracy {vit_acc:.2f}')
```

### 空间位置的作用与学到的二维网格拓扑（The Role of Spatial Position and Learned 2D Grid Topology）
:label:`subsec_vit-pos-grid`

没有 `pos_embedding` 时，`ViT` 对 $m = 36$ 个图像块是**置换不变（permutation-invariant）**的：36 个图像块的任意置换，只是把每个注意力矩阵的第 $1 \dots 36$ 行做同样的置换，而第 $0$ 行（`<cls>`）严格保持不变。有了学到的 `pos_embedding`，图像块 $k$ 会按其落入的槽位 $k$ 得到位置向量 $\mathbf{p}_k$。我们可以在测试时，对每张验证图像的 36 个图像块做 5 次随机置换（`shuffled_accuracy`），以此来检验训练好的 `ViT` 在多大程度上依赖空间布局：

```{.python .input #vision-transformer-does-the-vit-use-position-1}
%%tab pytorch
def shuffle_patches(X, perm, p=16):
    """Move the p x p blocks of images X: block perm[k] goes to grid cell k."""
    n, c, h, w = X.shape
    B = X.reshape(n, c, h // p, p, w // p, p).transpose(3, 4)  # Grid of blocks
    B = B.reshape(n, c, -1, p, p)[:, :, perm]  # Blocks in raster order, moved
    B = B.reshape(n, c, h // p, w // p, p, p).transpose(3, 4)
    return B.reshape(X.shape)

def shuffled_accuracy(model, data, perm):
    """Validation accuracy on images whose blocks are moved by perm."""
    return d2l.evaluate_accuracy(model, ((shuffle_patches(X, perm), y)
                                         for X, y in data.val_dataloader()))
```

```{.python .input #vision-transformer-does-the-vit-use-position-1}
%%tab jax
def shuffle_patches(X, perm, p=16):
    """Move the p x p blocks of images X: block perm[k] goes to grid cell k."""
    n, h, w, c = X.shape
    B = X.reshape(n, h // p, p, w // p, p, c).swapaxes(2, 3)  # Grid of blocks
    B = B.reshape(n, -1, p, p, c)[:, perm]  # Blocks in raster order, moved
    B = B.reshape(n, h // p, w // p, p, p, c).swapaxes(2, 3)
    return B.reshape(X.shape)

def shuffled_accuracy(model, data, perm):
    """Validation accuracy on images whose blocks are moved by perm."""
    return d2l.evaluate_accuracy(model, ((shuffle_patches(X, perm), y)
                                         for X, y in data.val_dataloader()))
```

在 $36$ 个图像块的五个固定随机置换上评估 `shuffled_accuracy`，可以度量测试时打乱空间布局后准确率下降得有多厉害：

```{.python .input #vision-transformer-does-the-vit-use-position-2}
%%tab pytorch, jax
rng = np.random.default_rng(0)
perms = [rng.permutation(36) for _ in range(5)]  # Five fixed shuffles
accs = [shuffled_accuracy(model, data, perm) for perm in perms]
print(f'trained ViT: {vit_acc:.3f} as is, '
      f'{min(accs):.2f} to {max(accs):.2f} with its patches shuffled')
```

打乱 $6 \times 6$ 的图像块排列后，验证准确率从大约 0.89 降到大约 0.25–0.45，具体取决于那一次置换，因此训练好的 `ViT` 强烈依赖每个图像块所在的位置。它仍然远高于随机猜测的 0.1，因为局部的 $16 \times 16$ 图像块纹理，例如鞋跟或领口形状，已经能以“一袋图像块”（bag of patches）的方式认出许多粗粒度的服装类别。

这条无结构的一维位置表 `pos_embedding`（$36 \times d$）是否真的发现了 $6 \times 6$ 图像网格的二维几何？把图像块位置向量之间的平均余弦相似度，写成它们在 $6 \times 6$ 网格上的二维网格距离 $\max(|r - r'|, |c - c'|)$ 的函数（`grid_similarity`），就能回答这个问题；作为参照，我们对二维正弦位置编码（sinusoidal encoding）计算同一条曲线，它按构造就编码了网格，也对随机向量计算同一条曲线，而随机向量并不编码网格：

```{.python .input #vision-transformer-do-the-position-embeddings-discover-the-grid}
%%tab pytorch
def grid_similarity(P):
    """Mean cosine similarity of 36 position embeddings, by grid distance."""
    P = P - P.mean(0)                    # Drop the part shared by all
    P = P / torch.linalg.vector_norm(P, dim=1, keepdim=True)
    sim = P @ P.T                        # (36, 36) cosine similarities
    rows, cols = torch.meshgrid(torch.arange(6), torch.arange(6),
                                indexing='ij')
    ij = torch.stack((rows.flatten(), cols.flatten()), 1)  # Grid cells
    dist = (ij[:, None] - ij[None]).abs().amax(-1)  # Max of the two offsets
    return [float(sim[dist == k].mean()) for k in range(1, 6)]

S = d2l.sinusoidal_encoding(6, 256)      # 1-D codes of the 6 rows/columns
rows, cols = torch.meshgrid(torch.arange(6), torch.arange(6), indexing='ij')
fixed = torch.cat((S[rows.flatten()], S[cols.flatten()]), 1)  # (36, 512)
learned = model.pos_embedding[0, 1:].detach().cpu()  # Drop the cls slot
noise = torch.randn(36, 512)
curves = {'learned': grid_similarity(learned),
          'learned - initial': grid_similarity(learned - pos_init),
          '2-D sinusoidal': grid_similarity(fixed),
          'random': grid_similarity(noise)}
for name, curve in curves.items():
    print(f'{name:>17}:', '  '.join(f'{c:+.2f}' for c in curve))
d2l.plot(list(range(1, 6)), list(curves.values())[:3], 'grid distance',
         'mean cosine similarity', legend=list(curves)[:3])
```

```{.python .input #vision-transformer-do-the-position-embeddings-discover-the-grid}
%%tab jax
def grid_similarity(P):
    """Mean cosine similarity of 36 position embeddings, by grid distance."""
    P = P - P.mean(0)                    # Drop the part shared by all
    P = P / jnp.linalg.norm(P, axis=1, keepdims=True)
    sim = P @ P.T                        # (36, 36) cosine similarities
    rows, cols = jnp.meshgrid(jnp.arange(6), jnp.arange(6), indexing='ij')
    ij = jnp.stack((rows.flatten(), cols.flatten()), 1)  # Grid cells
    dist = jnp.abs(ij[:, None] - ij[None]).max(-1)  # Max of the two offsets
    return [float(sim[dist == k].mean()) for k in range(1, 6)]

S = d2l.sinusoidal_encoding(6, 256)      # 1-D codes of the 6 rows/columns
rows, cols = jnp.meshgrid(jnp.arange(6), jnp.arange(6), indexing='ij')
fixed = jnp.concatenate((S[rows.flatten()], S[cols.flatten()]), 1)  # (36, 512)
learned = model.pos_embedding[0, 1:]     # Drop the cls slot
noise = jax.random.normal(d2l.get_key(), (36, 512))
curves = {'learned': grid_similarity(learned),
          'learned - initial': grid_similarity(learned - pos_init),
          '2-D sinusoidal': grid_similarity(fixed),
          'random': grid_similarity(noise)}
for name, curve in curves.items():
    print(f'{name:>17}:', '  '.join(f'{c:+.2f}' for c in curve))
d2l.plot(list(range(1, 6)), list(curves.values())[:3], 'grid distance',
         'mean cosine similarity', legend=list(curves)[:3])
```

十轮之后的答案是：几乎没有。相邻图像块（距离 1）和位于对边的图像块（距离 5）只比随机向量略微更相似（大约 $+0.05$，对照为 $-0.03$）；在这之间，学到的曲线略低于零，而训练在初始噪声之上新增的部分在距离 5 处最大。作为对照，二维正弦位置编码从距离 1 处的大约 $0.75$ 一直降到远低于零。 :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` 在视觉 Transformer 的位置嵌入里发现的清晰二维结构，来自长得多的训练和规模大得多的数据集（dataset）。

## 与参数量匹配的卷积神经网络比较（Comparison with a Parameter-Matched Convolutional Network）
:label:`subsec_vit-cnn-baseline`

在这个 60,000 张图像的数据集上，我们这个 6.5M 参数的 `ViT`，与一个参数量匹配的 ResNet 式卷积基线（baseline）（`CompactResNet`，参数量 $\approx 6.5\textrm{M}$）相比如何？该基线用完全相同的余弦 AdamW 调度（schedule）训练 10 轮。

```{.python .input #vision-transformer-a-convolutional-baseline-at-the-same-budget-1}
%%tab pytorch
class CompactResNet(d2l.Classifier):
    """A ResNet-style CNN parameter-matched to the ViT above."""
    configure_optimizers = ViT.configure_optimizers  # The same recipe

    def __init__(self, num_steps, lr=1e-3, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(
            nn.LazyConv2d(64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.LazyBatchNorm2d(), nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            d2l.Residual(64), d2l.Residual(64),
            d2l.Residual(128, strides=2), d2l.Residual(128),
            d2l.Residual(256, strides=2), d2l.Residual(256),
            d2l.Residual(512, strides=2),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
            nn.LazyLinear(num_classes))

    def forward(self, X):
        return self.net(X)

    def weight_init(self, module):
        # The Trainer calls this after the first minibatch fixed the shapes
        if type(module) in (nn.Linear, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')  # He
            if module.bias is not None:
                nn.init.zeros_(module.bias)
```

```{.python .input #vision-transformer-a-convolutional-baseline-at-the-same-budget-1}
%%tab jax
class CompactResNet(d2l.Classifier):
    """A ResNet-style CNN parameter-matched to the ViT above."""
    configure_optimizers = ViT.configure_optimizers  # The same recipe

    def __init__(self, num_steps, lr=1e-3, num_classes=10, *, rngs):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        self.net = nnx.Sequential(
            # Pad 3 on every side: with stride 2 on even sizes, 'same' pads
            # one more row and column at the bottom and right
            nnx.Conv(1, 64, kernel_size=(7, 7), strides=(2, 2), padding=3,
                     use_bias=False, kernel_init=he, rngs=rngs),
            nnx.BatchNorm(64, momentum=0.9, use_fast_variance=False,
                          rngs=rngs), nnx.relu,
            lambda x: nnx.max_pool(x, window_shape=(3, 3), strides=(2, 2),
                                   padding=((1, 1), (1, 1))),
            d2l.Residual(64, in_channels=64, rngs=rngs),
            d2l.Residual(64, in_channels=64, rngs=rngs),
            d2l.Residual(128, strides=(2, 2), in_channels=64, rngs=rngs),
            d2l.Residual(128, in_channels=128, rngs=rngs),
            d2l.Residual(256, strides=(2, 2), in_channels=128, rngs=rngs),
            d2l.Residual(256, in_channels=256, rngs=rngs),
            d2l.Residual(512, strides=(2, 2), in_channels=256, rngs=rngs),
            lambda x: x.mean(axis=(1, 2)),
            nnx.Linear(512, num_classes, kernel_init=he, rngs=rngs))

    def forward(self, X):
        return self.net(X)
```

我们创建一个工厂函数 `compact_cnn`，并以峰值学习率 $10^{-3}$ 实例化 `cnn`：

```{.python .input #vision-transformer-a-convolutional-baseline-at-the-same-budget-4}
%%tab pytorch
compact_cnn = lambda: CompactResNet(num_steps, lr=1e-3)  # A fresh CNN
cnn = compact_cnn()
```

```{.python .input #vision-transformer-a-convolutional-baseline-at-the-same-budget-4}
%%tab jax
compact_cnn = lambda: CompactResNet(num_steps, lr=1e-3,
                                    rngs=nnx.Rngs(d2l.get_key()))
cnn = compact_cnn()  # A fresh CNN
```

把 `CompactResNet` 训练 10 轮（并为 `CompactResNet` 和 `ViT` 各加第二个随机种子（seed），以检查各次运行之间的稳定性），就可以在完全相同的 $6.5\textrm{M}$ 参数预算下比较两种架构：

```{.python .input #vision-transformer-a-convolutional-baseline-at-the-same-budget-2}
%%tab pytorch, jax
def final_accuracy(model, data):
    """Validation accuracy after the ten epochs of the first run."""
    trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
    trainer.board.display = False  # No progress plot for the repeats
    trainer.fit(model, data)
    return trainer.history['val_acc'][-1]

trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(cnn, data)
cnn_history = trainer.history
cnn_params, cnn_acc = d2l.num_params(cnn), cnn_history['val_acc'][-1]
cnn_runs = [cnn_acc, final_accuracy(compact_cnn(), data)]  # Run-to-run range
learned_runs = [vit_acc, final_accuracy(vit(), data)]  # A second ViT run
print(f'CNN: {cnn_params/1e6:.1f}M parameters, validation accuracy',
      ', '.join(f'{a:.3f}' for a in cnn_runs))
print(f'ViT: {vit_params/1e6:.1f}M parameters, validation accuracy',
      ', '.join(f'{a:.3f}' for a in learned_runs))
```

把 `ViT` 和 `CompactResNet` 的 10 轮验证准确率轨迹叠在一起，可以看出整段训练中的样本效率（sample efficiency）差距：

```{.python .input #vision-transformer-a-convolutional-baseline-at-the-same-budget-3}
%%tab pytorch, jax
d2l.plot(list(range(1, 11)), [vit_history['val_acc'], cnn_history['val_acc']],
         'epoch', 'validation accuracy', legend=['ViT', 'CNN'])
```

在没有数据增广（data augmentation）、也没有大规模预训练（pretraining）的 60,000 张图像的小数据集上，`CompactResNet` 收敛更快，结束时大约领先 `ViT` 5 个百分点。这说明了 :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` 指出的根本权衡：卷积神经网络硬编码的二维局部性与平移等变性，在小数据区间提供了很强的**归纳偏置（inductive bias）**；而视觉 Transformer 从数据中灵活地学习空间关系——在未经增广的小数据集上落后于卷积神经网络，但在数千万张图像上预训练时（或者辅以强增广、蒸馏（distillation） :cite:`touvron2021training`，或掩码（mask）图像块重建 :cite:`he2022masked`）便能与之持平或超过它们。

## 小结

**视觉 Transformer**把形状为 $(C, H, W)$ 的图像，经由步幅为 $p$ 的卷积（`PatchEmbedding`），变成一条 $m = (H/p)(W/p)$ 个词元的序列，前面拼上一个 `<cls>` 词元，加上学到的一维位置嵌入，再接一个双向的前置归一化 Transformer 编码器（:numref:`fig_vit`）。没有位置嵌入时，视觉 Transformer 对其图像块严格置换不变；有了学到的一维位置嵌入，训练好的模型强烈依赖图像块布局，尽管在 Fashion-MNIST 上训练十轮，也只把二维网格微弱地印进位置表。因为视觉 Transformer 缺少卷积内建的二维局部性与平移等变性，参数量匹配的 ResNet 在小型、未做增广的数据集上从零训练时会超过它，而视觉 Transformer 在大规模预训练下会超过卷积神经网络，并为多模态（multimodal）模型提供统一的词元接口。

## 练习

1. **图像块大小 $p$、参数量与注意力浮点运算次数（FLOPs）。** 在我们这个 $96 \times 96$ 的 `ViT` 里，图像块大小为 $p = 16$（$m = 36$ 个图像块）。
   1. 把图像块大小减半到 $p = 8$（$m = 144$），或减到四分之一 $p = 4$（$m = 576$）时，`PatchEmbedding` 的参数量、`pos_embedding` 的参数量，以及 $L$ 个 `ViTBlock` 层的参数量，分别如何变化？
   2. 每层注意力得分（score）矩阵的大小 $(m + 1)^2$，从 $p = 16$ 到 $p = 8$、再到 $p = 4$，增大了多少倍？把 $p = 8$ 的 `ViT` 训练 10 轮，并将其墙钟时间、验证准确率与 $p = 16$ 比较。
   :exlabel:`ex_vision-transformer-parameters-compute`

2. **`<cls>` 读出与全局平均池化。** 把 `ViT` 中的 `<cls>` 词元读出替换为对 $m = 36$ 个图像块词元做全局平均池化（pooling）（`self.head(X[:, 1:].mean(1))`，或者干脆去掉 `cls_token`，对全部 36 个词元取平均）。在 Fashion-MNIST 上训练 10 轮，并把验证准确率与 `<cls>` 读出比较。

3. **没有位置嵌入时的精确置换不变性。** 把 `model.pos_embedding` 全部置零，并把 `model` 切换到评估模式（从而关闭暂退法（dropout））。请从代数上证明，并在一个验证批量（batch）上数值验证到 $10^{-6}$ 以内：对 $\{0, \dots, 35\}$ 的任意置换 `perm`，施加 `shuffle_patches(X, perm)` 之后，输出 logit `model(X)` 完全不变。
   :exlabel:`ex_vision-transformer-position-information`

4. **二维网格发现的统计置换检验。** 令 $\Delta$ 为训练好的 `model.pos_embedding` 上，相邻图像块（网格距离 1）与网格距离 $\ge 4$ 的图像块之间 `grid_similarity` 的差。在 `pos_embedding` 的 36 行的 1,000 次随机置换上计算 $\Delta$ 的零分布（null distribution），并报告经验 $p$ 值。学到的位置嵌入中那一点微弱的网格结构，能否与偶然区分开？
   :exlabel:`ex_vision-transformer-grid-test`

5. **亚图像块与整图像块的平移敏感性。** 在卷积神经网络中，把输入图像平移 $s$ 个像素，内部特征（feature）图也平移 $s$ 个像素（平移量还要按池化步幅折算）。在 `ViT`（$p = 16$）中，把图像平移 $s = 16$ 个像素（整整一个图像块的宽度）只是把每个图像块移到相邻的图像块槽，而平移 $s = 8$ 个像素（半个图像块）会切过每一个 $16 \times 16$ 图像块的边界。请在向右平移 $s \in \{0, 2, 4, 8, 12, 16\}$ 个像素（左侧边界做零填充（padding））的验证图像上，评估我们训练好的 `ViT` 和 `CompactResNet` 的验证准确率。为什么相对于 $s = 16$，`ViT` 在 $s = 8$ 处出现非单调的下凹？

6. **随深度变化的平均注意力距离。** :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` 把一个头的**平均注意力距离（mean attention distance）**定义为按注意力加权的平均二维欧氏像素距离 $\sum_{i,j=1}^{36} \alpha_{ij} \, d_{\textrm{pixel}}(i, j) / 36$，即查询（query）图像块 $i$ 与键（key）图像块 $j$ 之间的距离。请计算我们训练好的 `ViT` 中第 1 块与第 2 块里 8 个头各自的平均注意力距离。较浅层的头是否比较深层的头更局部，类似于卷积神经网络逐渐增大的感受野（receptive field）？

[讨论](https://d2l.discourse.group/t/36778)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §11.5]{.kicker}

视觉 Transformer<br>**图像块即词元 · 步幅卷积词干（stem） · `<cls>` 与位置嵌入 · 二维网格探测 · 与匹配的卷积神经网络比较**
:::
:::

::: {.slide title="为什么像素级自注意力会按二次方爆炸"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **像素词元（$96 \times 96$）：** $m = 9{,}216$ 个词元 $\to$ 每个注意力头、每一层有 $m^2 = 84.9\text{M}$ 对注意力（$224 \times 224$ 的 ImageNet 上有 $2.52\text{B}$ 对）。
- **$16 \times 16$ 的图像块词元（`ViT`）：** 把图像划分成互不重叠的 $p \times p$ 图像块，序列长度缩小 $p^2$ 倍（$256\times$），注意力得分缩小 $p^4$ 倍（**少了 $65{,}536\times$ 对**）。
:::

::: {.col .fig .big}
@fig:ch11-tf-vit-pixel-vs-patch
:::
:::
:::

::: {.slide title="归纳偏置：卷积神经网络的局部性与全局图像块混合"}
[架构上的权衡]{.kicker}

::: {.cols .vc}
::: {.col}
- **卷积神经网络：** 内建二维空间局部性（$k \times k$ 的滑动滤波器）和平移等变性；感受野随深度逐渐增大。
- **视觉 Transformer：** 从第 1 层起就是全局的全对感受野（$m \times m$ 的注意力），但若没有位置嵌入，就没有任何内建的二维网格先验。
:::

::: {.col .fig .big}
@fig:ch11-tf-vit-cnn-vs-vit-bias
:::
:::
:::

::: {.slide title="视觉 Transformer 的解剖"}
[架构概览]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 图像块化词干（`PatchEmbedding`）：** 把一张 $96 \times 96$ 的图像按图像块大小 $p = 16$ 映射成 $6 \times 6$ 网格上的 $m = 36$ 个图像块向量，每个向量属于 $\mathbb{R}^d$。
- **2. `<cls>` 词元与位置表：** 前置 1 个可学习的 `<cls>` 向量，并在全部 $m + 1 = 37$ 个槽位上加上学到的一维位置嵌入。
- **3. 双向编码器与分类头：** 让这 37 个词元通过 $L$ 个无掩码的前置归一化 `ViTBlock` 层，并对最终的 `<cls>` 向量 `X[:, 0]` 做分类。
:::

::: {.col .fig}
@fig:mdl-transformers-vit
:::
:::
:::

::: {.slide title="用一次步幅卷积完成切块与投影"}
[图像块嵌入词干]{.kicker}

::: {.cols .vc}
::: {.col}
- 把一张 $(H, W, C)$ 图像切成 $m = (H/p)(W/p)$ 个互不重叠的 $p \times p$ 图像块，再让每个图像块乘以 $\mathbf{W}_E \in \mathbb{R}^{C p^2 \times d}$，这等价于一次 **`kernel_size=p, stride=p` 的二维卷积**。
- 把卷积输出 $(B, d, H/p, W/p)$ 重排成 $(B, m, d)$，就在一个融合的 GPU 计算核（kernel）里得到词元序列。
:::

::: {.col .fig .big}
@fig:ch11-tf-vit-strided-conv-stem
:::
:::
:::

::: {.slide title="实现并检验 PatchEmbedding"}
[词干实现]{.kicker}

`PatchEmbedding` 检查 `96 % 16 == 0`，并把四张 $96 \times 96$ 的图像映射到 `(4, 36, 512)`：

@vision-transformer-patches-as-tokens-1
:::

::: {.slide title="在四张图像上检验 PatchEmbedding"}
[词干实现]{.kicker}

@vision-transformer-patches-as-tokens-2
:::

::: {.slide title="视觉 Transformer 的编码器块（ViTBlock）"}
[编码器块]{.kicker}

沿用 Dosovitskiy 等人（2021），`ViTBlock` 把我们的 `d2l.TransformerBlock`（§{sec_transformer-block}）配置为前置归一化的 `LayerNorm`、无掩码的多头自注意力（multi-head attention），以及一个两层、精确使用 `GELU` 的多层感知机：

$$\mathbf{H} = \mathbf{X} + \mathrm{MHA}\bigl(\mathrm{LN}_1(\mathbf{X})\bigr), \qquad \mathbf{Y} = \mathbf{H} + \mathrm{MLP}\bigl(\mathrm{LN}_2(\mathbf{H})\bigr)$$

@vision-transformer-the-vision-transformer-block-1

::: {.d2l-note}
视觉 Transformer 为什么使用 `LayerNorm` 和 `GELU`，而不是 `RMSNorm` 和 `SwiGLU`？只是为了在历史上忠实于 2020 年的视觉 Transformer 论文——现代视觉骨干（backbone）采用语言模型（language model, LLM）的组件：AIMv2 使用 `RMSNorm`（均方根归一化（root mean square normalization, RMSNorm））和 `SwiGLU`，DINOv3 使用二维 `RoPE`（旋转位置编码（rotary position embedding, RoPE））。
:::
:::

::: {.slide title="`<cls>` 读出词元与视觉 Transformer 的前向计算" only="pytorch"}
[读出与前向计算]{.kicker}

为了把 $m = 36$ 个图像块词元池化成单一的图像表示，且不偏向任何一个具体的图像块位置，`ViT` 在索引 $0$ 处前置 `self.cls_token`，并在 $L$ 个块之后读取 `X[:, 0]`：

```{.python #vision-transformer-exercises-1}
def forward(self, X):                  # X: (batch, 1, 96, 96) images
    X = self.patch_embedding(X)        # (batch, 36, 512) patch tokens
    cls = self.cls_token.expand(X.shape[0], -1, -1)
    X = self.dropout(torch.cat((cls, X), 1) + self.pos_embedding)
    for blk in self.blks:              # L blocks over (batch, 37, 512)
        X = blk(X)
    return self.head(X[:, 0])          # LayerNorm + Linear on <cls> slot 0
```

::: {.d2l-note}
对 $m$ 个图像块输出做全局平均池化（`X[:, 1:].mean(dim=1)`）在实践中效果相当；`<cls>` 是从 BERT 继承来的一个干净约定。
:::
:::

::: {.slide title="`<cls>` 读出词元与视觉 Transformer 的前向计算" only="jax"}
[读出与前向计算]{.kicker}

为了把 $m = 36$ 个图像块词元池化成单一的图像表示，且不偏向任何一个具体的图像块位置，`ViT` 在索引 $0$ 处前置 `self.cls_token`，并在 $L$ 个块之后读取 `X[:, 0]`：

```{.python #vision-transformer-exercises-2}
def forward(self, X):                  # X: (batch, 96, 96, 1) images
    X = self.patch_embedding(X)        # (batch, 36, 512) patch tokens
    cls = jnp.broadcast_to(self.cls_token[...], (len(X), 1, X.shape[2]))
    X = self.dropout(jnp.concatenate((cls, X), 1) + self.pos_embedding)
    for blk in self.blks:              # L blocks over (batch, 37, 512)
        X = blk(X)
    return self.head(X[:, 0])          # LayerNorm + Linear on <cls> slot 0
```

::: {.d2l-note}
对 $m$ 个图像块输出做全局平均池化（`X[:, 1:].mean(axis=1)`）在实践中效果相当；`<cls>` 是从 BERT 继承来的一个干净约定。
:::
:::

::: {.slide title="在一维序列中编码二维空间位置"}
[网格上的位置编码（positional encoding）]{.kicker}

::: {.cols .vc}
::: {.col}
- **学到的一维表（最初的视觉 Transformer）：** 每个光栅索引（raster）$k \in \{0, \dots, m\}$ 有一个自由向量 $\mathbf{p}_k \in \mathbb{R}^d$；必须从数据中发现二维网格的拓扑。
- **二维正弦编码：** 把 $d/2$ 维的行编码 $\mathbf{s}_r$ 与 $d/2$ 维的列编码 $\mathbf{s}_c$ 拼接起来。
- **二维轴向（axial）旋转位置编码：** 把查询与键的通道的一半按行 $r$ 旋转，另一半按列 $c$ 旋转（用于 DINOv3）。
:::

::: {.col .fig .big}
@fig:ch11-tf-vit-2d-pos-schemes
:::
:::
:::

::: {.slide title="优化器（optimizer）的敏感性：为什么视觉 Transformer 需要 AdamW"}
[优化配方]{.kicker}

::: {.cols .vc}
::: {.col}
- 与 ResNet 不同（ResNet 在随机梯度下降（stochastic gradient descent, SGD）加动量（momentum）下就能稳定训练），视觉 Transformer 在 SGD 下明显更差，因为注意力投影（$\mathbf{W}_q, \mathbf{W}_k$）和多层感知机的梯度（gradient）尺度相差极大。
- **视觉 Transformer 的配方：** AdamW（$\eta_{\max} = 3 \times 10^{-4}$），选择性的权重衰减（weight decay）（$\lambda = 0.05$，只作用于二维与四维的权重），以及 1 轮线性预热加余弦衰减。
:::

::: {.col .fig .big}
@fig:ch11-tf-vit-adamw-recipe
:::
:::
:::

::: {.slide title="在 Fashion-MNIST 上训练我们这个 6.5M 参数的视觉 Transformer"}
[第一次训练]{.kicker}

::: {.cols .vc}
::: {.col}
- **模型配置：** $96 \times 96$ 的图像，图像块大小 $p = 16$（$m = 36$ 个图像块），宽度 $d = 512$，多层感知机宽度 $d_{\text{mlp}} = 2{,}048$，$H = 8$ 个头，$L = 2$ 个块（$\mathbf{6.46\text{M}}$ 个参数）。
- **10 轮的轨迹：** 验证准确率在 $10$ 轮、每批 $128$ 张图像的小批量中平滑升到 **$\approx 89\%$**（不同种子之间为 $0.888\text{--}0.892$）。
:::

::: {.col .fig}
@!vision-transformer-a-first-run-2
:::
:::
:::

::: {.slide title="训练好的视觉 Transformer 依赖图像块布局吗？"}
[空间置换探测]{.kicker}

我们检验训练好的 `ViT` 对二维空间布局的依赖有多强：在测试时，把每张验证图像的 $36$ 个图像块做五次随机置换（`shuffle_patches`）：

@!vision-transformer-does-the-vit-use-position-2

- **强烈的空间依赖（$89\% \to 25\%\text{--}45\%$）：** 打乱图像块的落点大约削去 **45–65 个百分点**，证明分类器严重依赖图像块位置。
- **一袋图像块的下限（$\gg 10\%$ 的随机猜测）：** 即便打乱后的图像仍比 $10\%$ 的偶然下限高出 $2.5\text{--}4.5\times$，因为局部的 $16 \times 16$ 纹理（靴底、领口切口）无需全局几何就能认出若干服装类别。
:::

::: {.slide title="学到的位置嵌入发现了二维网格吗？"}
[探测位置几何]{.kicker}

- **按切比雪夫（Chebyshev）网格距离 $k = \max(|r - r'|, |c - c'|)$ 的余弦相似度：** 我们把训练好的 $36 \times 512$ 位置表，与硬编码的二维正弦网格以及随机向量作比较。
- **10 轮之后微弱的局部结构：** 只有 $k = 1$ 和 $k = 5$（对边）表现出正的超额相似度（$\approx +0.05$，随机噪声为 $-0.03$），而二维正弦编码从 $+0.76$ 急剧降到 $-0.46$。
- **为什么？** 从一维光栅编号中发现完整的二维网格拓扑，需要大数据集和数百轮训练（Dosovitskiy 等人，2021）。
:::

::: {.slide title="按网格距离的位置相似度"}
[探测位置几何]{.kicker}

@!vision-transformer-do-the-position-embeddings-discover-the-grid
:::

::: {.slide title="对照实验：视觉 Transformer 与匹配的 ResNet"}
[实验设计]{.kicker}

::: {.cols .vc}
::: {.col}
- 为了公平地分离出卷积的归纳偏置，`CompactResNet`（7 个残差块（residual block））在全部四个实验轴上与 `ViT`（$L = 2, d = 512, p = 16$）对齐：
- **相同的预算：** 参数量 $6.46\text{M}$ 对 $6.45\text{M}$，每张图像 $0.48$ 对 $0.55\text{ GFLOPs/image}$，在 $96 \times 96$ 的 Fashion-MNIST 上训练 10 轮，以及带预热与余弦衰减的 AdamW（$\lambda = 0.05$）。
:::

::: {.col .fig .big}
@fig:ch11-tf-vit-matched-budget
:::
:::
:::

::: {.slide title="在小数据区间，卷积神经网络领先 5 个百分点"}
[视觉 Transformer 与卷积神经网络的结果]{.kicker}

::: {.cols .vc}
::: {.col}
- **稳定领先 5 个百分点：** 每种架构各跑两次（种子之间的差距至多大约半个百分点），`CompactResNet` 的验证准确率达到 **$\approx 94\%$**，`ViT` 为 **$\approx 89\%$**。
- **更快的早期收敛：** 内建的二维局部性与平移等变性，使卷积神经网络在第 1 轮就领先数个百分点，并一直保持到第 10 轮。
:::

::: {.col .fig}
@!vision-transformer-a-convolutional-baseline-at-the-same-budget-3
:::
:::
:::

::: {.slide title="视觉 Transformer 何时超过卷积神经网络？规模与预训练"}
[视觉的缩放定律（scaling law）]{.kicker}

::: {.cols .vc}
::: {.col}
- **数据集规模的交叉点（Dosovitskiy 等人，2021）：** 图像少于 $10\text{M}$ 张时 ResNet 领先，但在 $30\text{M}\text{--}300\text{M}$ 张图像上视觉 Transformer 超过 ResNet，此时全局注意力的增长超过了固定的局部滤波器。
- **统一的多模态接口：** 因为视觉 Transformer 把图像变成标准词元向量，把图像块送进语言模型或 Perceiver 重采样器（resampler）**不需要任何架构改动**。
:::

::: {.col .fig .big}
@fig:ch11-tf-vit-scale-crossover
:::
:::
:::

::: {.slide title="概念检查：图像块大小、浮点运算与不变性"}
[检查你的理解]{.kicker}

请完成下面三个定量问题：

1. **把图像块大小减半：** 在我们这个 $96 \times 96$ 的 `ViT`（$d = 512, L = 2$）中，假设把图像块大小从 $p = 16$ 减半到 $p = 8$。（a）图像块词元数 $m$、（b）$L$ 个 `ViTBlock` 层的参数量、（c）每张图像的前向浮点运算，分别会怎样？
2. **ImageNet 的词元数：** 一张 $224 \times 224$ 的 ImageNet 图像在 $p = 16$ 与 $p = 8$ 时，分别产生多少个图像块词元 $m$，以及每个头多少个注意力得分 $m^2$？
3. **置零的位置嵌入：** 如果在测试时调用 `model.pos_embedding.zero_()`，并在 5 个不同的随机置换 `perm` 上评估 `shuffled_accuracy(model, data, perm)`，这 5 个准确率彼此会相差多少？
:::

::: {.slide title="概念检查：图像块大小、浮点运算与不变性（答案）"}
[检查你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. （a）图像块词元变为四倍：**$m = 36 \to 144$**（$12 \times 12$ 网格）。（b）`ViTBlock` 的参数量（$12 L d^2$）**完全不变**（而且总参数量下降 $<1\%$，因为 $16 \times 16$ 的卷积词干缩小为 $8 \times 8$）。（c）前向浮点运算**变为四倍**（$0.48 \to 1.92\text{ GFLOPs}$）。
2. $p = 16$ 时：**$m = 14^2 = 196$ tokens**（每个头 $38{,}416$ 个得分）。$p = 8$ 时：**$m = 28^2 = 784$ tokens**（每个头 $614{,}656$ 个得分，**注意力得分多了 $16\times$**）。
3. **差别为零（在浮点舍入范围内完全相同）：** 没有位置嵌入时，自注意力严格置换等变（permutation equivariance），`<cls>` 读出严格置换不变。
:::
:::

::: {.slide title="小结：视觉 Transformer 与卷积神经网络"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **步幅为 $p$ 的图像块词干：** 用一个卷积层完成 $(C, H, W) \to m = HW / p^2$ 的词元映射，同时块参数（$12 L d^2$）与 $m$ 无关。
- **空间归纳偏置：** 没有位置嵌入时，视觉 Transformer 对图像块置换不变；测试时打乱图像块，准确率从 $89\%$ 降到 $25\%\text{--}45\%$。
- **小数据与规模：** 匹配的 ResNet 在小数据上从零训练时领先 $5\%$，而预训练的视觉 Transformer 在基础模型规模上占优。
:::

::: {.col .fig .big}
@fig:ch11-tf-vit-summary
:::
:::
:::
