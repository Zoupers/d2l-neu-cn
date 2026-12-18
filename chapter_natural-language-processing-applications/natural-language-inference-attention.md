# 自然语言推断：使用注意力（Natural Language Inference: Using Attention）
:label:`sec_natural-language-inference-attention`

我们在 :numref:`sec_natural-language-inference-and-dataset` 引入了自然语言推断（natural language inference）任务，以及斯坦福自然语言推断（Stanford Natural Language Inference, SNLI）数据集。面对诸多基于复杂深层架构的模型，:citet:`Parikh.Tackstrom.Das.ea.2016` 提出用注意力机制（attention mechanism）来处理自然语言推断，并称之为可分解注意力模型（decomposable attention model）。这样得到的模型没有循环层（recurrent layer），也没有卷积层（convolutional layer），参数（parameter）少得多，却在当时的 SNLI 数据集上取得了最好的结果。本节描述并实现这一基于注意力、并配合多层感知机（multilayer perceptron, MLP）的方法，如 :numref:`fig_nlp-map-nli-attention` 所示。

![本节把预训练的全局向量（global vectors for word representation, GloVe）送进基于注意力与多层感知机的架构，用于自然语言推断。](../img/nlp-map-nli-attention.svg)
:label:`fig_nlp-map-nli-attention`


## 模型（The Model）

与其保留前提（premise）和假设（hypothesis）中词元（token）的顺序，我们可以把一条文本序列（text sequence）里的词元与另一条中的每个词元对齐，反之亦然，再比较并聚合这些信息，从而预测前提与假设之间的逻辑关系。这与机器翻译（machine translation）中源句和目标句的词元对齐类似，前提与假设之间的词元对齐，用注意力机制就能利落地完成。

![用注意力机制做自然语言推断。](../img/nli-attention.svg)
:label:`fig_nli_attention`

:numref:`fig_nli_attention` 画出了使用注意力机制的自然语言推断方法。从较高的层次看，它由三个联合训练（jointly trained）的步骤组成：注意（attending）、比较（comparing）和聚合（aggregating）。下面逐步说明。

```{.python .input #natural-language-inference-attention-the-model}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #natural-language-inference-attention-the-model}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #natural-language-inference-attention-the-model}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #natural-language-inference-attention-the-model}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #natural-language-inference-attention-the-model-1}
#@tab tensorflow
import keras
```

### 注意（Attending）

第一步，把一条文本序列中的词元与另一条序列中的每个词元对齐。设前提是 “i do need sleep”，假设是 “i am tired”。由于语义相近，我们希望把假设中的 “i” 与前提中的 “i” 对齐，并把假设中的 “tired” 与前提中的 “sleep” 对齐。同样，我们希望把前提中的 “i” 与假设中的 “i” 对齐，并把前提中的 “need” 和 “sleep” 与假设中的 “tired” 对齐。这种对齐是*软对齐*（soft alignment），用的是加权平均（weighted average）：理想情况下，要对齐的词元得到较大的权重。为了便于展示，:numref:`fig_nli_attention` 把这种对齐画成了*硬对齐*（hard alignment）。

下面更具体地描述用注意力机制做的软对齐。把前提和假设分别记为 $\mathbf{A} = (\mathbf{a}_1, \ldots, \mathbf{a}_m)$ 和 $\mathbf{B} = (\mathbf{b}_1, \ldots, \mathbf{b}_n)$，词元个数分别为 $m$ 和 $n$，其中 $\mathbf{a}_i, \mathbf{b}_j \in \mathbb{R}^{d}$（$i = 1, \ldots, m$，$j = 1, \ldots, n$）是 $d$ 维词向量（word vector）。做软对齐时，注意力权重（attention weight）$e_{ij} \in \mathbb{R}$ 按下面的式子计算

$$e_{ij} = f(\mathbf{a}_i)^\top f(\mathbf{b}_j),$$
:eqlabel:`eq_nli_e`

其中函数 $f$ 是下面 `mlp` 函数定义的多层感知机。$f$ 的输出维度由 `mlp` 的参数 `num_hiddens` 指定。

```{.python .input #natural-language-inference-attention-attending-1}
#@tab mxnet
def mlp(num_hiddens, flatten):
    net = nn.Sequential()
    net.add(nn.Dropout(0.2))
    net.add(nn.Dense(num_hiddens, activation='relu', flatten=flatten))
    net.add(nn.Dropout(0.2))
    net.add(nn.Dense(num_hiddens, activation='relu', flatten=flatten))
    return net
```

```{.python .input #natural-language-inference-attention-attending-1}
#@tab pytorch
def mlp(num_inputs, num_hiddens, flatten):
    net = []
    net.append(nn.Dropout(0.2))
    net.append(nn.Linear(num_inputs, num_hiddens))
    net.append(nn.ReLU())
    if flatten:
        net.append(nn.Flatten(start_dim=1))
    net.append(nn.Dropout(0.2))
    net.append(nn.Linear(num_hiddens, num_hiddens))
    net.append(nn.ReLU())
    if flatten:
        net.append(nn.Flatten(start_dim=1))
    return nn.Sequential(*net)
```

```{.python .input #natural-language-inference-attention-attending-1}
#@tab jax
class MLP(nnx.Module):
    def __init__(self, num_inputs, num_hiddens, flatten, rngs=None):
        rngs = nnx.Rngs(params=0, dropout=1) if rngs is None else rngs
        self.dropout1 = nnx.Dropout(0.2, rngs=rngs)
        self.dense1 = nnx.Linear(num_inputs, num_hiddens, rngs=rngs)
        self.dropout2 = nnx.Dropout(0.2, rngs=rngs)
        self.dense2 = nnx.Linear(num_hiddens, num_hiddens, rngs=rngs)
        self.flatten = flatten

    def __call__(self, x):
        x = nnx.relu(self.dense1(self.dropout1(x)))
        if self.flatten:
            x = x.reshape((x.shape[0], -1))
        x = nnx.relu(self.dense2(self.dropout2(x)))
        if self.flatten:
            x = x.reshape((x.shape[0], -1))
        return x
```

```{.python .input #natural-language-inference-attention-attending-1}
#@tab tensorflow
def mlp(num_hiddens, flatten):
    net = keras.Sequential()
    net.add(keras.layers.Dropout(0.2))
    net.add(keras.layers.Dense(num_hiddens, activation='relu'))
    if flatten:
        net.add(keras.layers.Flatten())
    net.add(keras.layers.Dropout(0.2))
    net.add(keras.layers.Dense(num_hiddens, activation='relu'))
    if flatten:
        net.add(keras.layers.Flatten())
    return net
```

需要强调的是，在 :eqref:`eq_nli_e` 中，$f$ 分别接收 $\mathbf{a}_i$ 和 $\mathbf{b}_j$，而不是把它们成对地一起作为输入。这种*分解*（decomposition）使 $f$ 只被调用 $m + n$ 次（线性复杂度（linear complexity）），而不是 $mn$ 次（二次复杂度（quadratic complexity））。

对 :eqref:`eq_nli_e` 中的注意力权重做归一化（normalization）之后，我们计算假设中全部词元向量的加权平均，得到与前提下标为 $i$ 的词元软对齐的假设表示：

$$
\boldsymbol{\beta}_i = \sum_{j=1}^{n}\frac{\exp(e_{ij})}{ \sum_{k=1}^{n} \exp(e_{ik})} \mathbf{b}_j.
$$

同样，对假设中下标为 $j$ 的每个词元，计算前提词元的软对齐：

$$
\boldsymbol{\alpha}_j = \sum_{i=1}^{m}\frac{\exp(e_{ij})}{ \sum_{k=1}^{m} \exp(e_{kj})} \mathbf{a}_i.
$$

下面定义 `Attend` 类。它计算假设向输入前提 `A` 的软对齐（`beta`），以及前提向输入假设 `B` 的软对齐（`alpha`）。

```{.python .input #natural-language-inference-attention-attending-2}
#@tab mxnet
class Attend(nn.Block):
    def __init__(self, num_hiddens):
        super().__init__()
        self.f = mlp(num_hiddens=num_hiddens, flatten=False)

    def forward(self, A, B):
        # Shape of `A`/`B`: (`batch_size`, no. of tokens in sequence A/B,
        # `embed_size`)
        # Shape of `f_A`/`f_B`: (`batch_size`, no. of tokens in sequence A/B,
        # `num_hiddens`)
        f_A = self.f(A)
        f_B = self.f(B)
        # Shape of `e`: (`batch_size`, no. of tokens in sequence A,
        # no. of tokens in sequence B)
        e = npx.batch_dot(f_A, f_B, transpose_b=True)
        # Shape of `beta`: (`batch_size`, no. of tokens in sequence A,
        # `embed_size`), where sequence B is softly aligned with each token
        # (axis 1 of `beta`) in sequence A
        beta = npx.batch_dot(npx.softmax(e), B)
        # Shape of `alpha`: (`batch_size`, no. of tokens in sequence B,
        # `embed_size`), where sequence A is softly aligned with each token
        # (axis 1 of `alpha`) in sequence B
        alpha = npx.batch_dot(npx.softmax(e.transpose(0, 2, 1)), A)
        return beta, alpha
```

```{.python .input #natural-language-inference-attention-attending-2}
#@tab pytorch
class Attend(nn.Module):
    def __init__(self, num_inputs, num_hiddens, **kwargs):
        super(Attend, self).__init__(**kwargs)
        self.f = mlp(num_inputs, num_hiddens, flatten=False)

    def forward(self, A, B):
        # Shape of `A`/`B`: (`batch_size`, no. of tokens in sequence A/B,
        # `embed_size`)
        # Shape of `f_A`/`f_B`: (`batch_size`, no. of tokens in sequence A/B,
        # `num_hiddens`)
        f_A = self.f(A)
        f_B = self.f(B)
        # Shape of `e`: (`batch_size`, no. of tokens in sequence A,
        # no. of tokens in sequence B)
        e = torch.bmm(f_A, f_B.permute(0, 2, 1))
        # Shape of `beta`: (`batch_size`, no. of tokens in sequence A,
        # `embed_size`), where sequence B is softly aligned with each token
        # (axis 1 of `beta`) in sequence A
        beta = torch.bmm(F.softmax(e, dim=-1), B)
        # Shape of `alpha`: (`batch_size`, no. of tokens in sequence B,
        # `embed_size`), where sequence A is softly aligned with each token
        # (axis 1 of `alpha`) in sequence B
        alpha = torch.bmm(F.softmax(e.permute(0, 2, 1), dim=-1), A)
        return beta, alpha
```

```{.python .input #natural-language-inference-attention-attending-2}
#@tab jax
class Attend(nnx.Module):
    def __init__(self, embed_size, num_hiddens, rngs=None):
        self.f = MLP(embed_size, num_hiddens, flatten=False, rngs=rngs)

    def __call__(self, A, B):
        # Shape of `A`/`B`: (`batch_size`, no. of tokens in sequence A/B,
        # `embed_size`)
        # Shape of `f_A`/`f_B`: (`batch_size`, no. of tokens in sequence A/B,
        # `num_hiddens`)
        f_A = self.f(A)
        f_B = self.f(B)
        # Shape of `e`: (`batch_size`, no. of tokens in sequence A,
        # no. of tokens in sequence B)
        e = jnp.matmul(f_A, f_B.transpose(0, 2, 1))
        # Shape of `beta`: (`batch_size`, no. of tokens in sequence A,
        # `embed_size`), where sequence B is softly aligned with each token
        # (axis 1 of `beta`) in sequence A
        beta = jnp.matmul(jax.nn.softmax(e, axis=-1), B)
        # Shape of `alpha`: (`batch_size`, no. of tokens in sequence B,
        # `embed_size`), where sequence A is softly aligned with each token
        # (axis 1 of `alpha`) in sequence B
        alpha = jnp.matmul(jax.nn.softmax(e.transpose(0, 2, 1), axis=-1), A)
        return beta, alpha
```

```{.python .input #natural-language-inference-attention-attending-2}
#@tab tensorflow
class Attend(keras.layers.Layer):
    def __init__(self, num_hiddens, **kwargs):
        super(Attend, self).__init__(**kwargs)
        self.f = mlp(num_hiddens=num_hiddens, flatten=False)

    def call(self, A, B):
        # Shape of `A`/`B`: (`batch_size`, no. of tokens in sequence A/B,
        # `embed_size`)
        # Shape of `f_A`/`f_B`: (`batch_size`, no. of tokens in sequence A/B,
        # `num_hiddens`)
        f_A = self.f(A)
        f_B = self.f(B)
        # Shape of `e`: (`batch_size`, no. of tokens in sequence A,
        # no. of tokens in sequence B)
        e = tf.matmul(f_A, tf.transpose(f_B, perm=[0, 2, 1]))
        # Shape of `beta`: (`batch_size`, no. of tokens in sequence A,
        # `embed_size`), where sequence B is softly aligned with each token
        # (axis 1 of `beta`) in sequence A
        beta = tf.matmul(tf.nn.softmax(e, axis=-1), B)
        # Shape of `alpha`: (`batch_size`, no. of tokens in sequence B,
        # `embed_size`), where sequence A is softly aligned with each token
        # (axis 1 of `alpha`) in sequence B
        alpha = tf.matmul(
            tf.nn.softmax(tf.transpose(e, perm=[0, 2, 1]), axis=-1), A)
        return beta, alpha
```

### 比较（Comparing）

下一步，把一条序列中的一个词元，与软对齐到该词元的另一条序列相比较。在软对齐里，一条序列的全部词元都会拿去和另一条序列中的某个词元比较，只是注意力权重往往不同。为了便于展示，:numref:`fig_nli_attention` 以硬对齐的方式把词元与对齐后的词元配对。例如，若注意这一步判定前提中的 “need” 和 “sleep” 都与假设中的 “tired” 对齐，就会去比较 “tired--need sleep” 这一对。

在比较这一步，我们把一条序列的词元与另一条序列中对齐后的词元拼接（concatenation，算子 $[\cdot, \cdot]$）起来，送入函数 $g$（一个多层感知机）：

$$
\begin{aligned}
\mathbf{v}_{A,i} &= g([\mathbf{a}_i, \boldsymbol{\beta}_i]), i = 1, \ldots, m\\
\mathbf{v}_{B,j} &= g([\mathbf{b}_j, \boldsymbol{\alpha}_j]), j = 1, \ldots, n.
\end{aligned}
$$
:eqlabel:`eq_nli_v_ab`


在 :eqref:`eq_nli_v_ab` 中，$\mathbf{v}_{A,i}$ 是前提里第 $i$ 个词元与所有软对齐到该词元的假设词元之间的比较；$\mathbf{v}_{B,j}$ 则是假设里第 $j$ 个词元与所有软对齐到该词元的前提词元之间的比较。下面的 `Compare` 类定义了这个比较步骤。

```{.python .input #natural-language-inference-attention-comparing}
#@tab mxnet
class Compare(nn.Block):
    def __init__(self, num_hiddens):
        super().__init__()
        self.g = mlp(num_hiddens=num_hiddens, flatten=False)

    def forward(self, A, B, beta, alpha):
        V_A = self.g(mnp.concatenate([A, beta], axis=2))
        V_B = self.g(mnp.concatenate([B, alpha], axis=2))
        return V_A, V_B
```

```{.python .input #natural-language-inference-attention-comparing}
#@tab pytorch
class Compare(nn.Module):
    def __init__(self, num_inputs, num_hiddens, **kwargs):
        super(Compare, self).__init__(**kwargs)
        self.g = mlp(num_inputs, num_hiddens, flatten=False)

    def forward(self, A, B, beta, alpha):
        V_A = self.g(torch.cat([A, beta], dim=2))
        V_B = self.g(torch.cat([B, alpha], dim=2))
        return V_A, V_B
```

```{.python .input #natural-language-inference-attention-comparing}
#@tab jax
class Compare(nnx.Module):
    def __init__(self, embed_size, num_hiddens, rngs=None):
        self.g = MLP(2 * embed_size, num_hiddens, flatten=False, rngs=rngs)

    def __call__(self, A, B, beta, alpha):
        V_A = self.g(jnp.concatenate([A, beta], axis=2))
        V_B = self.g(jnp.concatenate([B, alpha], axis=2))
        return V_A, V_B
```

```{.python .input #natural-language-inference-attention-comparing}
#@tab tensorflow
class Compare(keras.layers.Layer):
    def __init__(self, num_hiddens, **kwargs):
        super(Compare, self).__init__(**kwargs)
        self.g = mlp(num_hiddens=num_hiddens, flatten=False)

    def call(self, A, B, beta, alpha):
        V_A = self.g(tf.concat([A, beta], axis=2))
        V_B = self.g(tf.concat([B, alpha], axis=2))
        return V_A, V_B
```

### 聚合（Aggregating）

现在有了两组比较向量（comparison vector）$\mathbf{v}_{A,i}$（$i = 1, \ldots, m$）和 $\mathbf{v}_{B,j}$（$j = 1, \ldots, n$），最后一步把这些信息聚合起来，以推断逻辑关系。先把两组分别求和：

$$
\mathbf{v}_A = \sum_{i=1}^{m} \mathbf{v}_{A,i}, \quad \mathbf{v}_B = \sum_{j=1}^{n}\mathbf{v}_{B,j}.
$$

然后把两个汇总结果拼接起来，送入函数 $h$（一个多层感知机），得到逻辑关系的分类结果：

$$
\hat{\mathbf{y}} = h([\mathbf{v}_A, \mathbf{v}_B]).
$$

聚合步骤由下面的 `Aggregate` 类定义。

```{.python .input #natural-language-inference-attention-aggregating}
#@tab mxnet
class Aggregate(nn.Block):
    def __init__(self, num_hiddens, num_outputs):
        super().__init__()
        self.h = mlp(num_hiddens=num_hiddens, flatten=True)
        self.h.add(nn.Dense(num_outputs))

    def forward(self, V_A, V_B):
        # Sum up both sets of comparison vectors
        V_A = V_A.sum(axis=1)
        V_B = V_B.sum(axis=1)
        # Feed the concatenation of both summarization results into an MLP
        Y_hat = self.h(mnp.concatenate([V_A, V_B], axis=1))
        return Y_hat
```

```{.python .input #natural-language-inference-attention-aggregating}
#@tab pytorch
class Aggregate(nn.Module):
    def __init__(self, num_inputs, num_hiddens, num_outputs, **kwargs):
        super(Aggregate, self).__init__(**kwargs)
        self.h = mlp(num_inputs, num_hiddens, flatten=True)
        self.linear = nn.Linear(num_hiddens, num_outputs)

    def forward(self, V_A, V_B):
        # Sum up both sets of comparison vectors
        V_A = V_A.sum(dim=1)
        V_B = V_B.sum(dim=1)
        # Feed the concatenation of both summarization results into an MLP
        Y_hat = self.linear(self.h(torch.cat([V_A, V_B], dim=1)))
        return Y_hat
```

```{.python .input #natural-language-inference-attention-aggregating}
#@tab jax
class Aggregate(nnx.Module):
    def __init__(self, num_hiddens, num_outputs, rngs=None):
        rngs = nnx.Rngs(params=0, dropout=1) if rngs is None else rngs
        self.h = MLP(2 * num_hiddens, num_hiddens, flatten=True, rngs=rngs)
        self.output = nnx.Linear(num_hiddens, num_outputs, rngs=rngs)

    def __call__(self, V_A, V_B):
        # Sum up both sets of comparison vectors
        V_A = V_A.sum(axis=1)
        V_B = V_B.sum(axis=1)
        # Feed the concatenation of both summarization results into an MLP
        Y_hat = self.output(self.h(jnp.concatenate([V_A, V_B], axis=1)))
        return Y_hat
```

```{.python .input #natural-language-inference-attention-aggregating}
#@tab tensorflow
class Aggregate(keras.layers.Layer):
    def __init__(self, num_hiddens, num_outputs, **kwargs):
        super(Aggregate, self).__init__(**kwargs)
        self.h = mlp(num_hiddens=num_hiddens, flatten=True)
        self.linear = keras.layers.Dense(num_outputs)

    def call(self, V_A, V_B):
        # Sum up both sets of comparison vectors
        V_A = tf.reduce_sum(V_A, axis=1)
        V_B = tf.reduce_sum(V_B, axis=1)
        # Feed the concatenation of both summarization results into an MLP
        Y_hat = self.linear(self.h(tf.concat([V_A, V_B], axis=1)))
        return Y_hat
```

### 整合（Putting It All Together）

把注意、比较和聚合三步合在一起，就定义了可分解注意力模型，三个步骤因此可以联合训练。

```{.python .input #natural-language-inference-attention-putting-it-all-together}
#@tab mxnet
class DecomposableAttention(nn.Block):
    def __init__(self, vocab, embed_size, num_hiddens):
        super().__init__()
        self.embedding = nn.Embedding(len(vocab), embed_size)
        self.attend = Attend(num_hiddens)
        self.compare = Compare(num_hiddens)
        # There are 3 possible outputs: entailment, contradiction, and neutral
        self.aggregate = Aggregate(num_hiddens, 3)

    def forward(self, X):
        premises, hypotheses = X
        A = self.embedding(premises)
        B = self.embedding(hypotheses)
        beta, alpha = self.attend(A, B)
        V_A, V_B = self.compare(A, B, beta, alpha)
        Y_hat = self.aggregate(V_A, V_B)
        return Y_hat
```

```{.python .input #natural-language-inference-attention-putting-it-all-together}
#@tab pytorch
class DecomposableAttention(nn.Module):
    def __init__(self, vocab, embed_size, num_hiddens, num_inputs_attend=100,
                 num_inputs_compare=200, num_inputs_agg=400, **kwargs):
        super(DecomposableAttention, self).__init__(**kwargs)
        self.embedding = nn.Embedding(len(vocab), embed_size)
        self.attend = Attend(num_inputs_attend, num_hiddens)
        self.compare = Compare(num_inputs_compare, num_hiddens)
        # There are 3 possible outputs: entailment, contradiction, and neutral
        self.aggregate = Aggregate(num_inputs_agg, num_hiddens, num_outputs=3)

    def forward(self, X):
        premises, hypotheses = X
        A = self.embedding(premises)
        B = self.embedding(hypotheses)
        beta, alpha = self.attend(A, B)
        V_A, V_B = self.compare(A, B, beta, alpha)
        Y_hat = self.aggregate(V_A, V_B)
        return Y_hat
```

```{.python .input #natural-language-inference-attention-putting-it-all-together}
#@tab jax
class DecomposableAttention(nnx.Module):
    def __init__(self, vocab_size, embed_size, num_hiddens, rngs=None):
        rngs = nnx.Rngs(params=0, dropout=1) if rngs is None else rngs
        self.embedding = nnx.Embed(vocab_size, embed_size, rngs=rngs)
        self.attend = Attend(embed_size, num_hiddens, rngs=rngs)
        self.compare = Compare(embed_size, num_hiddens, rngs=rngs)
        self.aggregate = Aggregate(num_hiddens, 3, rngs=rngs)

    def __call__(self, premises, hypotheses):
        A = self.embedding(premises)
        B = self.embedding(hypotheses)
        beta, alpha = self.attend(A, B)
        V_A, V_B = self.compare(A, B, beta, alpha)
        # There are 3 possible outputs: entailment, contradiction, and neutral
        Y_hat = self.aggregate(V_A, V_B)
        return Y_hat
```

```{.python .input #natural-language-inference-attention-putting-it-all-together}
#@tab tensorflow
class DecomposableAttention(keras.Model):
    def __init__(self, vocab, embed_size, num_hiddens, **kwargs):
        super(DecomposableAttention, self).__init__(**kwargs)
        self.embedding = keras.layers.Embedding(len(vocab), embed_size)
        self.attend = Attend(num_hiddens)
        self.compare = Compare(num_hiddens)
        # There are 3 possible outputs: entailment, contradiction, and neutral
        self.aggregate = Aggregate(num_hiddens, 3)

    def call(self, inputs, training=False, **kwargs):
        premises, hypotheses = inputs
        A = self.embedding(premises)
        B = self.embedding(hypotheses)
        beta, alpha = self.attend(A, B)
        V_A, V_B = self.compare(A, B, beta, alpha)
        Y_hat = self.aggregate(V_A, V_B)
        return Y_hat
```

## 训练与评估模型（Training and Evaluating the Model）

现在我们在 SNLI 数据集上训练并评估所定义的可分解注意力模型。先读取数据集。


### 读取数据集（Reading the Dataset）

我们用 :numref:`sec_natural-language-inference-and-dataset` 中定义的函数下载并读取 SNLI 数据集。多数实现使用含 $256$ 个样本的小批量（minibatch），并把序列填充（padding）或截断（truncation）到 $50$ 个词元。JAX 实现使用大小为 $512$ 的小批量，长度则为 $32$，以免把大部分时间花在填充上。按 `read_snli` 所做的分词（tokenization），已标注的训练前提里约有 1.2% 超过 32 个词元，假设里约有 0.02% 超过 32 个词元。这样计算量明显下降，额外的截断却很少。

```{.python .input #natural-language-inference-attention-reading-the-dataset}
#@tab mxnet,pytorch,tensorflow
batch_size, num_steps = 256, 50
train_iter, test_iter, vocab = d2l.load_data_snli(batch_size, num_steps)
```

```{.python .input #natural-language-inference-attention-reading-the-dataset}
#@tab jax
batch_size, num_steps = 512, 32
train_iter, test_iter, vocab = d2l.load_data_snli(batch_size, num_steps)
```

### 创建模型（Creating the Model）

我们用预训练（pretrained）的 100 维 GloVe 嵌入（embedding）来表示输入词元。因此，:eqref:`eq_nli_e` 中向量 $\mathbf{a}_i$ 和 $\mathbf{b}_j$ 的维度预先定为 100。:eqref:`eq_nli_e` 中的函数 $f$ 与 :eqref:`eq_nli_v_ab` 中的函数 $g$，输出维度都设为 200。然后创建模型实例，初始化参数，并载入 GloVe 嵌入，用来初始化输入词元的向量。

```{.python .input #natural-language-inference-attention-creating-the-model}
#@tab mxnet
embed_size, num_hiddens, devices = 100, 200, d2l.try_all_gpus()
net = DecomposableAttention(vocab, embed_size, num_hiddens)
net.initialize(init.Xavier(), device=devices)
glove_embedding = d2l.TokenEmbedding('glove.6b.100d')
embeds = glove_embedding[vocab.idx_to_token]
net.embedding.weight.set_data(embeds)
```

```{.python .input #natural-language-inference-attention-creating-the-model}
#@tab pytorch
embed_size, num_hiddens, devices = 100, 200, d2l.try_all_gpus()
net = DecomposableAttention(vocab, embed_size, num_hiddens)
glove_embedding = d2l.TokenEmbedding('glove.6b.100d')
embeds = glove_embedding[vocab.idx_to_token]
net.embedding.weight.data.copy_(embeds);
```

```{.python .input #natural-language-inference-attention-creating-the-model}
#@tab jax
embed_size, num_hiddens, devices = 100, 200, d2l.try_all_gpus()
net = DecomposableAttention(len(vocab), embed_size, num_hiddens)
glove_embedding = d2l.TokenEmbedding('glove.6b.100d')
embeds = glove_embedding[vocab.idx_to_token]
```

```{.python .input #natural-language-inference-attention-creating-the-model}
#@tab tensorflow
embed_size, num_hiddens, devices = 100, 200, d2l.try_all_gpus()
net = DecomposableAttention(vocab, embed_size, num_hiddens)
glove_embedding = d2l.TokenEmbedding('glove.6b.100d')
embeds = glove_embedding[vocab.idx_to_token]
# Build the embedding layer before assigning pretrained weights.
net.embedding.build((None,))
net.embedding.set_weights([embeds])
```

### 训练与评估模型（Training and Evaluating the Model）

:begin_tab:`mxnet`
`d2l.train_ch13` 用 `d2l.split_batch` 把每个小批量拆到各块 GPU 上。`d2l.split_batch` 只接受单个输入，例如一批文本序列或图像。我们的模型有前提和假设两个输入，因此定义 `split_batch_multi_inputs`，把两个输入都拆开。
:end_tab:

```{.python .input #natural-language-inference-attention-training-and-evaluating-the-model-2-1}
#@tab mxnet
#@save
def split_batch_multi_inputs(X, y, devices):
    """Split multi-input `X` and `y` into multiple devices."""
    X = list(zip(*[gluon.utils.split_and_load(
        feature, devices, even_split=False) for feature in X]))
    return (X, gluon.utils.split_and_load(y, devices, even_split=False))
```

现在就可以在 SNLI 数据集上训练并评估这个模型。

```{.python .input #natural-language-inference-attention-training-and-evaluating-the-model-2-2}
#@tab mxnet
lr, num_epochs = 0.001, 4
trainer = gluon.Trainer(net.collect_params(), 'adam', {'learning_rate': lr})
loss = gluon.loss.SoftmaxCrossEntropyLoss()
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices,
               split_batch_multi_inputs)
```

```{.python .input #natural-language-inference-attention-training-and-evaluating-the-model-2-2}
#@tab pytorch
lr, num_epochs = 0.001, 4
trainer = torch.optim.Adam(net.parameters(), lr=lr)
loss = nn.CrossEntropyLoss(reduction="none")
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices)
```

```{.python .input #natural-language-inference-attention-training-and-evaluating-the-model-2-2}
#@tab jax
lr, num_epochs = 0.001, 4
net.embedding.embedding[...] = jnp.array(embeds)
optimizer = nnx.Optimizer(net, optax.adam(lr), wrt=nnx.Param)
train_net = nnx.view(net, deterministic=False)
eval_net = nnx.view(net, deterministic=True)

@nnx.jit
def train_step(net, optimizer, premises, hypotheses, labels):
    def loss_fn(model):
        logits = model(premises, hypotheses)
        return optax.softmax_cross_entropy_with_integer_labels(
            logits, labels).mean()
    loss, grads = nnx.value_and_grad(loss_fn)(net)
    optimizer.update(net, grads)
    return loss

@nnx.jit
def eval_step(net, premises, hypotheses, labels):
    logits = net(premises, hypotheses)
    return (logits.argmax(axis=-1) == labels).sum()

timer = d2l.Timer()
for epoch in range(num_epochs):
    batch_losses, n_train = [], 0
    for batch in train_iter:
        premises, hypotheses, labels = batch[0], batch[1], batch[2]
        batch_losses.append(train_step(
            train_net, optimizer, premises, hypotheses, labels))
        n_train += len(labels)
    # Synchronize once per epoch, rather than once per minibatch.
    train_loss = float(jnp.stack(batch_losses).mean())
    # Evaluate on test set
    batch_correct, n_test = [], 0
    for batch in test_iter:
        premises, hypotheses, labels = batch[0], batch[1], batch[2]
        batch_correct.append(eval_step(
            eval_net, premises, hypotheses, labels))
        n_test += len(labels)
    n_correct = int(jnp.stack(batch_correct).sum())
    print(f'epoch {epoch + 1}, loss {train_loss:.4f}, '
          f'test acc {n_correct / n_test:.4f}')
print(f'{num_epochs * n_train / timer.stop():.1f} examples/sec')
```

```{.python .input #natural-language-inference-attention-training-and-evaluating-the-model-2-2}
#@tab tensorflow
lr, num_epochs = 0.001, 4
# Wrap tf.data batches: each yields (premises, hypotheses, labels);
# Keras model expects (X, y) where X = (premises, hypotheses)
def reformat(premises, hypotheses, labels):
    return (premises, hypotheses), labels

train_iter_tf = train_iter.map(reformat)
test_iter_tf = test_iter.map(reformat)
net.compile(optimizer=keras.optimizers.Adam(lr),
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=['accuracy'])
net.fit(train_iter_tf, validation_data=test_iter_tf, epochs=num_epochs,
        verbose=2)
```

### 使用模型（Using the Model）

最后定义预测函数，用来输出一对前提和假设之间的逻辑关系。

```{.python .input #natural-language-inference-attention-using-the-model-1}
#@tab mxnet
#@save
def predict_snli(net, vocab, premise, hypothesis):
    """Predict the logical relationship between the premise and hypothesis."""
    premise = mnp.array(vocab[premise], device=d2l.try_gpu())
    hypothesis = mnp.array(vocab[hypothesis], device=d2l.try_gpu())
    label = mnp.argmax(net([premise.reshape((1, -1)),
                            hypothesis.reshape((1, -1))]), axis=1)
    return 'entailment' if label == 0 else 'contradiction' if label == 1 \
            else 'neutral'
```

```{.python .input #natural-language-inference-attention-using-the-model-1}
#@tab pytorch
#@save
def predict_snli(net, vocab, premise, hypothesis):
    """Predict the logical relationship between the premise and hypothesis."""
    net.eval()
    premise = torch.tensor(vocab[premise], device=d2l.try_gpu())
    hypothesis = torch.tensor(vocab[hypothesis], device=d2l.try_gpu())
    label = torch.argmax(net([premise.reshape((1, -1)),
                           hypothesis.reshape((1, -1))]), dim=1)
    return 'entailment' if label == 0 else 'contradiction' if label == 1 \
            else 'neutral'
```

```{.python .input #natural-language-inference-attention-using-the-model-1}
#@tab jax
#@save
def predict_snli(net, vocab, premise, hypothesis):
    """Predict the logical relationship between the premise and hypothesis."""
    premise = jnp.array(vocab[premise]).reshape((1, -1))
    hypothesis = jnp.array(vocab[hypothesis]).reshape((1, -1))
    label = jnp.argmax(nnx.view(net, deterministic=True)(premise, hypothesis),
                       axis=1)
    return 'entailment' if label == 0 else 'contradiction' if label == 1 \
            else 'neutral'
```

```{.python .input #natural-language-inference-attention-using-the-model-1}
#@tab tensorflow
#@save
def predict_snli(net, vocab, premise, hypothesis):
    """Predict the logical relationship between the premise and hypothesis."""
    premise = tf.constant([vocab[premise]], dtype=tf.int32)
    hypothesis = tf.constant([vocab[hypothesis]], dtype=tf.int32)
    label = tf.argmax(net((premise, hypothesis), training=False), axis=1)
    return 'entailment' if label == 0 else 'contradiction' if label == 1 \
            else 'neutral'
```

可以用训练好的模型，得到一对例句的自然语言推断结果。

```{.python .input #natural-language-inference-attention-using-the-model-2}
#@tab mxnet, pytorch
predict_snli(net, vocab, ['he', 'is', 'good', '.'], ['he', 'is', 'bad', '.'])
```

```{.python .input #natural-language-inference-attention-using-the-model-2}
#@tab jax
predict_snli(net, vocab, ['he', 'is', 'good', '.'],
             ['he', 'is', 'bad', '.'])
```

```{.python .input #natural-language-inference-attention-using-the-model-2}
#@tab tensorflow
predict_snli(net, vocab, ['he', 'is', 'good', '.'], ['he', 'is', 'bad', '.'])
```

## 小结

* 可分解注意力模型分三步预测前提与假设之间的逻辑关系：注意、比较和聚合。
* 借助注意力机制，可以把一条文本序列中的词元与另一条中的每个词元对齐，反之亦然。这种对齐是软的，用的是加权平均，理想情况下要对齐的词元得到较大的权重。
* 计算注意力权重时，分解这一技巧给出线性复杂度，而不是二次复杂度，前者更可取。
* 可以把预训练的词向量当作下游（downstream）自然语言处理（natural language processing）任务的输入表示，例如自然语言推断。

## 练习

1. 换用其他超参数（hyperparameter）组合来训练模型。测试集上的准确率（accuracy）能更高吗？
1. 可分解注意力模型做自然语言推断时，主要缺点是什么？
1. 说明在关掉暂退法（dropout）之后，无论置换（permutation）前提的词元，还是置换假设的词元，`DecomposableAttention` 的输出都不变。用数值确认这一点：比较训练好的 `net` 对一条前提与对它的倒序的输出。然后写一条前提和两条假设，它们由相同的词按不同顺序组成，但应当得到不同的标签，并说明对模型做哪一处改动，才能把它们区分开。
1. `Attend` 在全部 `num_steps` 个位置上归一化注意力权重，填充也算在内；`Aggregate` 求和时同样加进了填充位置上的比较向量，因此一对句子的预测取决于它带了多少填充。取 1000 个测试对，报告当它们像 `predict_snli` 那样不带填充地送入、而不是填充到 `num_steps` 时，预测标签发生变化的比例。然后掩掉填充：数出与 `vocab['<pad>']` 不同的位置，得到前提和假设的有效长度；把 `Attend` 里的 softmax 换成掩码 softmax（masked softmax），使填充的权重为 0（:numref:`sec_attention-scoring-functions`）；并在 `Aggregate` 求和之前把填充位置的比较向量置为 0。重新训练模型，报告同一个比例，以及两个模型的测试准确率。
1. 假设我们想得到任意两句之间的语义相似度（semantic similarity），例如 0 到 1 之间的连续值。应当怎样收集并标注这个数据集？能否设计一个使用注意力机制的模型？

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/395)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1530)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1530)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1530)
:end_tab:

<!-- slides -->

::: {.slide title="可分解注意力（Decomposable Attention）"}
**可分解注意力**（Parikh 等人，2016）是一个小而快的自然语言推断模型，2016 年在 SNLI 上胜过了复杂得多的基于循环的架构。没有循环，也没有卷积，只有注意力加上多层感知机。

三步：**注意** → **比较** → **聚合**。
:::

::: {.slide title="流程（Pipeline）"}
![GloVe → 注意 → 比较 → 聚合 → 三分类器。](../img/nlp-map-nli-attention.svg){width=82%}
:::

::: {.slide title="可分解注意力模型（The decomposable attention model）"}
![对齐前提与假设的词元，再比较并聚合。](../img/nli-attention.svg){width=82%}
:::

::: {.slide title="准备代码（Setup）"}
@natural-language-inference-attention-the-model
:::

::: {.slide title="第一步：注意（Step 1: Attend）"}
用共享的多层感知机 $f$，给每个前提词 $a_i$ 对每个假设词 $b_j$ 打分，再把每一边软对齐到另一边：

~~~python
e = f(A) @ f(B).transpose(1, 2)        # (batch, m, n) scores
beta = softmax(e, -1) @ B              # hypothesis context per premise word
alpha = softmax(e.transpose(1, 2), -1) @ A
~~~

$f$ 是两层修正线性单元（rectified linear unit, ReLU），暂退概率为 0.2。
:::

::: {.slide title="第二步：比较（Step 2: Compare）"}
对每个前提词 $a_i$，把 $[a_i, \beta_i]$ 送进一个多层感知机，其中 $\beta_i$ 是软对齐得到的假设上下文。假设中的词也同样处理：

@natural-language-inference-attention-comparing
:::

::: {.slide title="第三步：聚合（Step 3: Aggregate）"}
把逐词元的比较向量求和 → 拼接两句的摘要 → 最后的多层感知机 → 三路 logit：

@natural-language-inference-attention-aggregating
:::

::: {.slide title="合在一起（Putting It Together）"}
一个分类器：输入前提和假设的编号，输出 3 个 logit（蕴涵、矛盾、中性）。

~~~python
A, B = embed(premises), embed(hypotheses)
beta, alpha = attend(A, B)
V_A, V_B = compare(A, B, beta, alpha)
logits = aggregate(V_A, V_B)
~~~
:::

::: {.slide title="加载数据与模型（Loading Data and the Model）"}
SNLI 的样本是填充后的前提与假设对。用 GloVe 嵌入初始化模型，再把多层感知机的各个阶段端到端（end-to-end）地训练：

@natural-language-inference-attention-reading-the-dataset

. . .

@natural-language-inference-attention-creating-the-model
:::

::: {.slide title="训练（Training）" only="mxnet"}
损失应当下降得很快：这里没有循环，因此每一次词元对的对齐、每一次多层感知机的比较都可以完全并行。

@!natural-language-inference-attention-training-and-evaluating-the-model-2-2
:::

::: {.slide title="训练（Training）" except="mxnet"}
损失应当下降得很快：这里没有循环，因此每一次词元对的对齐、每一次多层感知机的比较都可以完全并行。

~~~python
trainer = Adam(net.parameters(), lr=0.001)   # 4 epochs, cross-entropy
~~~

@!natural-language-inference-attention-training-and-evaluating-the-model-2-2
:::

::: {.slide title="预测（Predict）"}
按语义来读这些例子：“he is good” 可以由 “he is great” 推断出来，而 “he is bad” 与之矛盾。模型的标签映射应当反映出这个顺序。

@natural-language-inference-attention-using-the-model-1

. . .

@natural-language-inference-attention-using-the-model-2
:::

::: {.slide title="回顾（Recap）"}
- 可分解注意力用三个小型多层感知机阶段完成自然语言推断：注意、比较、聚合。
- 没有循环，因此完全可并行；即便在 GPU 加速还不充裕的时候，训练也很快。
- 它是交叉注意力（cross-attention）那套机制的前身。BERT（下一组幻灯片）把这套机制端到端地放进一个 Transformer 编码器里完成。
:::
