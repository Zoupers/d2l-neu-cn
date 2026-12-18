# 预训练 word2vec（Pretraining word2vec）
:label:`sec_word2vec_pretraining`

接下来实现 :numref:`sec_word2vec` 中定义的跳元模型（skip-gram），再用负采样（negative sampling）在 PTB 数据集上预训练 word2vec。首先调用 :numref:`sec_word2vec_data` 里讲过的 `d2l.load_data_ptb`，取得这个数据集的数据迭代器（data iterator）和词表（vocabulary）。

```{.python .input #word2vec-pretraining-pretraining-word2vec}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #word2vec-pretraining-pretraining-word2vec}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #word2vec-pretraining-pretraining-word2vec}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #word2vec-pretraining-pretraining-word2vec}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #word2vec-pretraining-pretraining-word2vec-1}
#@tab tensorflow
import keras
```

```{.python .input #word2vec-pretraining-pretraining-word2vec-2}
batch_size, max_window_size, num_noise_words = 512, 5, 5
data_iter, vocab = d2l.load_data_ptb(batch_size, max_window_size,
                                     num_noise_words)
```

## 跳元模型（The Skip-Gram Model）

跳元模型用嵌入层（embedding layer）和批量矩阵乘法（batch matrix multiplication）来实现。先复习嵌入层怎样工作。

### 嵌入层（Embedding Layer）

如 :numref:`sec_seq2seq` 所述，嵌入层把词元（token）的索引映射到它的特征向量（feature vector）。这一层的权重（weight）是一个矩阵，行数等于词表大小（`input_dim`），列数等于每个词元的向量维数（`output_dim`）。词嵌入（word embedding）模型训练完成之后，要留下的就是这份权重。

```{.python .input #word2vec-pretraining-embedding-layer-1}
#@tab mxnet
embed = nn.Embedding(input_dim=20, output_dim=4)
embed.initialize()
embed.weight
```

```{.python .input #word2vec-pretraining-embedding-layer-1}
#@tab pytorch
embed = nn.Embedding(num_embeddings=20, embedding_dim=4)
print(f'Parameter embedding_weight ({embed.weight.shape}, '
      f'dtype={embed.weight.dtype})')
```

```{.python .input #word2vec-pretraining-embedding-layer-1}
#@tab jax
embed = nnx.Embed(num_embeddings=20, features=4, rngs=nnx.Rngs(0))
print(f'Parameter embedding ({embed.embedding.shape}, '
      f'dtype={embed.embedding.dtype})')
```

```{.python .input #word2vec-pretraining-embedding-layer-1}
#@tab tensorflow
embed = keras.layers.Embedding(input_dim=20, output_dim=4)
# Build the layer so weights are allocated
embed.build((None,))
print(f'Parameter embeddings ({embed.embeddings.shape}, '
      f'dtype={embed.embeddings.dtype})')
```

嵌入层的输入是一个词元（也就是一个词）的索引。对任意词元索引 $i$，它的向量表示就是嵌入层权重矩阵的第 $i^\textrm{th}$ 行。向量维数 `output_dim` 设成了 4，因此给一个形状为 (2, 3) 的词元索引小批量（minibatch），嵌入层返回的向量形状是 (2, 3, 4)。

```{.python .input #word2vec-pretraining-embedding-layer-2}
#@tab mxnet, pytorch
x = d2l.tensor([[1, 2, 3], [4, 5, 6]])
embed(x)
```

```{.python .input #word2vec-pretraining-embedding-layer-2}
#@tab jax
x = jnp.array([[1, 2, 3], [4, 5, 6]])
embed(x)
```

```{.python .input #word2vec-pretraining-embedding-layer-2}
#@tab tensorflow
x = tf.constant([[1, 2, 3], [4, 5, 6]])
embed(x)
```

### 定义前向传播（Defining the Forward Propagation）

在前向传播（forward propagation）里，跳元模型的输入包括中心词（center word）索引 `center`，形状为 (batch size, 1)，以及拼在一起的上下文词（context word）索引和噪声词（noise word）索引 `contexts_and_negatives`，形状为 (batch size, `max_len`)。这里的 batch size 是批量大小（batch size）。`max_len` 的定义见 :numref:`subsec_word2vec-minibatch-loading`。这两个变量先经嵌入层，从词元索引变成向量，再做批量矩阵乘法，得到形状为 (batch size, 1, `max_len`) 的输出。输出里的每个元素，是一个中心词向量（word vector）与一个上下文词向量或噪声词向量的点积（dot product）。

```{.python .input #word2vec-pretraining-defining-the-forward-propagation-1}
#@tab mxnet
def skip_gram(center, contexts_and_negatives, embed_v, embed_u):
    v = embed_v(center)
    u = embed_u(contexts_and_negatives)
    pred = npx.batch_dot(v, u.swapaxes(1, 2))
    return pred
```

```{.python .input #word2vec-pretraining-defining-the-forward-propagation-1}
#@tab pytorch
def skip_gram(center, contexts_and_negatives, embed_v, embed_u):
    v = embed_v(center)
    u = embed_u(contexts_and_negatives)
    pred = torch.bmm(v, u.permute(0, 2, 1))
    return pred
```

```{.python .input #word2vec-pretraining-defining-the-forward-propagation-1}
#@tab jax
def skip_gram(center, contexts_and_negatives, embed_v, embed_u):
    v = embed_v(center)
    u = embed_u(contexts_and_negatives)
    pred = jnp.matmul(v, jnp.transpose(u, (0, 2, 1)))
    return pred
```

```{.python .input #word2vec-pretraining-defining-the-forward-propagation-1}
#@tab tensorflow
def skip_gram(center, contexts_and_negatives, embed_v, embed_u):
    v = embed_v(center)
    u = embed_u(contexts_and_negatives)
    pred = tf.linalg.matmul(v, tf.transpose(u, perm=[0, 2, 1]))
    return pred
```

打印 `skip_gram` 在若干示例输入上的输出形状。

```{.python .input #word2vec-pretraining-defining-the-forward-propagation-2}
#@tab mxnet
skip_gram(mnp.ones((2, 1)), mnp.ones((2, 4)), embed, embed).shape
```

```{.python .input #word2vec-pretraining-defining-the-forward-propagation-2}
#@tab pytorch
skip_gram(torch.ones((2, 1), dtype=torch.long),
          torch.ones((2, 4), dtype=torch.long), embed, embed).shape
```

```{.python .input #word2vec-pretraining-defining-the-forward-propagation-2}
#@tab jax
skip_gram(jnp.ones((2, 1), dtype=jnp.int32),
          jnp.ones((2, 4), dtype=jnp.int32), embed, embed).shape
```

```{.python .input #word2vec-pretraining-defining-the-forward-propagation-2}
#@tab tensorflow
skip_gram(tf.ones((2, 1), dtype=tf.int32),
          tf.ones((2, 4), dtype=tf.int32), embed, embed).shape
```

## 训练（Training）

用负采样训练跳元模型之前，先定义它的损失函数（loss function）。

### 二元交叉熵损失（Binary Cross-Entropy Loss）

按照 :numref:`subsec_negative-sampling` 中负采样的损失定义，这里使用二元交叉熵损失（binary cross-entropy loss）。

```{.python .input #word2vec-pretraining-binary-cross-entropy-loss-1}
#@tab mxnet
loss = gluon.loss.SigmoidBCELoss()
```

```{.python .input #word2vec-pretraining-binary-cross-entropy-loss-1}
#@tab pytorch
class SigmoidBCELoss(nn.Module):
    # Binary cross-entropy loss with masking
    def __init__(self):
        super().__init__()

    def forward(self, inputs, target, mask=None):
        out = nn.functional.binary_cross_entropy_with_logits(
            inputs, target, weight=mask, reduction="none")
        return out.mean(dim=1)

loss = SigmoidBCELoss()
```

```{.python .input #word2vec-pretraining-binary-cross-entropy-loss-1}
#@tab jax
def loss(inputs, target, mask=None):
    """Binary cross-entropy loss with masking."""
    out = optax.sigmoid_binary_cross_entropy(inputs, target)
    if mask is not None:
        out = out * mask
    return out.mean(axis=1)
```

```{.python .input #word2vec-pretraining-binary-cross-entropy-loss-1}
#@tab tensorflow
def loss(inputs, target, mask=None):
    """Binary cross-entropy loss with masking."""
    # Use raw per-element sigmoid BCE so we can apply the mask before reducing
    out = tf.nn.sigmoid_cross_entropy_with_logits(
        labels=tf.cast(target, tf.float32),
        logits=tf.cast(inputs, tf.float32))
    if mask is not None:
        out = out * tf.cast(mask, tf.float32)
    return tf.reduce_mean(out, axis=1)
```

回忆 :numref:`subsec_word2vec-minibatch-loading` 里对掩码（mask）变量和标签（label）变量的说明。下面就这些给定的变量计算二元交叉熵损失。

```{.python .input #word2vec-pretraining-binary-cross-entropy-loss-2}
#@tab pytorch, mxnet, jax
pred = d2l.tensor([[1.1, -2.2, 3.3, -4.4]] * 2)
label = d2l.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
mask = d2l.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
loss(pred, label, mask) * mask.shape[1] / mask.sum(axis=1)
```

```{.python .input #word2vec-pretraining-binary-cross-entropy-loss-2}
#@tab tensorflow
pred = d2l.tensor([[1.1, -2.2, 3.3, -4.4]] * 2)
label = d2l.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
mask = d2l.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=tf.float32)
loss(pred, label, mask) * mask.shape[1] / tf.reduce_sum(mask, axis=1)
```

下面用二元交叉熵损失中的 sigmoid 激活函数（activation function），把上面的结果以一种较慢的方式算出来。可以把这两个输出看成两份归一化之后的损失（loss）：它们是在没有被掩码挡住的预测上取的平均。

```{.python .input #word2vec-pretraining-binary-cross-entropy-loss-3}
def sigmd(x):
    return -math.log(1 / (1 + math.exp(-x)))

print(f'{(sigmd(1.1) + sigmd(2.2) + sigmd(-3.3) + sigmd(4.4)) / 4:.4f}')
print(f'{(sigmd(-1.1) + sigmd(-2.2)) / 2:.4f}')
```

### 初始化模型参数（Initializing Model Parameters）

词表中的每个词都有两个嵌入层，分别用于它作为中心词和作为上下文词的情形。词向量维数 `embed_size` 设为 100。

```{.python .input #word2vec-pretraining-initializing-model-parameters}
#@tab mxnet
embed_size = 100
net = nn.Sequential()
net.add(nn.Embedding(input_dim=len(vocab), output_dim=embed_size),
        nn.Embedding(input_dim=len(vocab), output_dim=embed_size))
```

```{.python .input #word2vec-pretraining-initializing-model-parameters}
#@tab pytorch
embed_size = 100
net = nn.Sequential(nn.Embedding(num_embeddings=len(vocab),
                                 embedding_dim=embed_size),
                    nn.Embedding(num_embeddings=len(vocab),
                                 embedding_dim=embed_size))
```

```{.python .input #word2vec-pretraining-initializing-model-parameters}
#@tab jax
embed_size = 100
net = nnx.List([
    nnx.Embed(len(vocab), embed_size, rngs=nnx.Rngs(0)),
    nnx.Embed(len(vocab), embed_size, rngs=nnx.Rngs(1))])
```

```{.python .input #word2vec-pretraining-initializing-model-parameters}
#@tab tensorflow
embed_size = 100
embed_v = keras.layers.Embedding(input_dim=len(vocab),
                                 output_dim=embed_size)
embed_u = keras.layers.Embedding(input_dim=len(vocab),
                                 output_dim=embed_size)
```

### 定义训练循环（Defining the Training Loop）

训练（training）循环定义如下。因为存在填充（padding），损失的计算与此前的训练函数略有不同。

```{.python .input #word2vec-pretraining-defining-the-training-loop-1}
#@tab mxnet
def train(net, data_iter, lr, num_epochs, device=d2l.try_gpu()):
    net.initialize(device=device, force_reinit=True)
    trainer = gluon.Trainer(net.collect_params(), 'adam',
                            {'learning_rate': lr})
    animator = d2l.Animator(xlabel='epoch', ylabel='loss',
                            xlim=[1, num_epochs])
    # Sum of normalized losses, no. of normalized losses
    metric = d2l.Accumulator(2)
    for epoch in range(num_epochs):
        timer, num_batches = d2l.Timer(), len(data_iter)
        for i, batch in enumerate(data_iter):
            center, context_negative, mask, label = [
                data.to_device(device) for data in batch]
            with autograd.record():
                pred = skip_gram(center, context_negative, net[0], net[1])
                l = (loss(pred.reshape(label.shape), label, mask) *
                     mask.shape[1] / mask.sum(axis=1))
            l.backward()
            trainer.step(batch_size)
            metric.add(l.sum(), l.size)
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[1],))
    print(f'loss {metric[0] / metric[1]:.3f}, '
          f'{metric[1] / timer.stop():.1f} tokens/sec on {str(device)}')
```

```{.python .input #word2vec-pretraining-defining-the-training-loop-1}
#@tab pytorch
def train(net, data_iter, lr, num_epochs, device=d2l.try_gpu()):
    def init_weights(module):
        if type(module) == nn.Embedding:
            nn.init.xavier_uniform_(module.weight)
    net.apply(init_weights)
    net = net.to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    animator = d2l.Animator(xlabel='epoch', ylabel='loss',
                            xlim=[1, num_epochs])
    # Sum of normalized losses, no. of normalized losses
    metric = d2l.Accumulator(2)
    for epoch in range(num_epochs):
        timer, num_batches = d2l.Timer(), len(data_iter)
        for i, batch in enumerate(data_iter):
            optimizer.zero_grad()
            center, context_negative, mask, label = [
                data.to(device) for data in batch]

            pred = skip_gram(center, context_negative, net[0], net[1])
            l = (loss(pred.reshape(label.shape).float(), label.float(), mask)
                     / mask.sum(axis=1) * mask.shape[1])
            l.sum().backward()
            optimizer.step()
            metric.add(l.sum(), l.numel())
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[1],))
    print(f'loss {metric[0] / metric[1]:.3f}, '
          f'{metric[1] / timer.stop():.1f} tokens/sec on {str(device)}')
```

```{.python .input #word2vec-pretraining-defining-the-training-loop-1}
#@tab jax
def train(net, data_iter, lr, num_epochs):
    optimizer = nnx.Optimizer(net, optax.adam(lr), wrt=nnx.Param)
    animator = d2l.Animator(xlabel='epoch', ylabel='loss',
                            xlim=[1, num_epochs])

    @nnx.jit
    def train_step(net, optimizer, center, context_negative, mask, label):
        def compute_loss(model):
            pred = skip_gram(center, context_negative, model[0], model[1])
            l = (loss(pred.reshape(label.shape), label, mask)
                 / mask.sum(axis=1) * mask.shape[1])
            return l.sum(), l.size
        (loss_val, l_size), grads = nnx.value_and_grad(
            compute_loss, has_aux=True)(net)
        optimizer.update(net, grads)
        return loss_val, l_size

    for epoch in range(num_epochs):
        timer, num_batches = d2l.Timer(), len(data_iter)
        # Accumulate on device to avoid per-batch host syncs
        loss_sum, count = jnp.array(0.0), jnp.array(0, dtype=jnp.int32)
        for i, batch in enumerate(data_iter):
            center, context_negative, mask, label = batch
            loss_val, l_size = train_step(
                net, optimizer, center, context_negative, mask, label)
            loss_sum = loss_sum + loss_val
            count = count + l_size
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (float(loss_sum / count),))
    total_loss = float(loss_sum)
    total_count = int(count)
    print(f'loss {total_loss / total_count:.3f}, '
          f'{total_count / timer.stop():.1f} tokens/sec')
    return net
```

```{.python .input #word2vec-pretraining-defining-the-training-loop-1}
#@tab tensorflow
def train(embed_v, embed_u, data_iter, lr, num_epochs):
    optimizer = keras.optimizers.Adam(learning_rate=lr)
    animator = d2l.Animator(xlabel='epoch', ylabel='loss',
                            xlim=[1, num_epochs])
    # Sum of normalized losses, no. of normalized losses
    metric = d2l.Accumulator(2)
    # Count batches once, before training, to avoid re-iterating the dataset
    # every epoch just to size the animator.
    num_batches = int(tf.data.experimental.cardinality(data_iter).numpy())
    for epoch in range(num_epochs):
        timer = d2l.Timer()
        for i, batch in enumerate(data_iter):
            center, context_negative, mask, label = batch
            with tf.GradientTape() as tape:
                pred = skip_gram(center, context_negative, embed_v, embed_u)
                l = (loss(tf.reshape(pred, tf.shape(label)), label, mask)
                     / tf.reduce_sum(mask, axis=1) * tf.cast(
                         tf.shape(mask)[1], tf.float32))
                l_sum = tf.reduce_sum(l)
            params = embed_v.trainable_variables + embed_u.trainable_variables
            grads = tape.gradient(l_sum, params)
            optimizer.apply_gradients(zip(grads, params))
            metric.add(float(l_sum), int(tf.size(l)))
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[1],))
    print(f'loss {metric[0] / metric[1]:.3f}, '
          f'{metric[1] / timer.stop():.1f} tokens/sec')
```

现在可以用负采样来训练跳元模型了。

```{.python .input #word2vec-pretraining-defining-the-training-loop-2}
#@tab mxnet, pytorch
lr, num_epochs = 0.002, 5
train(net, data_iter, lr, num_epochs)
```

```{.python .input #word2vec-pretraining-defining-the-training-loop-2}
#@tab jax
lr, num_epochs = 0.002, 5
net = train(net, data_iter, lr, num_epochs)
```

```{.python .input #word2vec-pretraining-defining-the-training-loop-2}
#@tab tensorflow
lr, num_epochs = 0.002, 5
train(embed_v, embed_u, data_iter, lr, num_epochs)
```

## 应用词嵌入（Applying Word Embeddings）
:label:`subsec_apply-word-embed`

word2vec 模型训练完成之后，可以用训练得到的词向量之间的余弦相似度（cosine similarity），从词表中找出与输入词在语义上最接近的那些词。

```{.python .input #word2vec-pretraining-applying-word-embeddings}
#@tab mxnet
def get_similar_tokens(query_token, k, embed):
    W = embed.weight.data()
    x = W[vocab[query_token]]
    # Compute the cosine similarity. Add 1e-9 for numerical stability
    cos = mnp.dot(W, x) / mnp.sqrt(mnp.sum(W * W, axis=1) * mnp.sum(x * x) + 1e-9)
    topk = npx.topk(cos, k=k+1, ret_typ='indices').asnumpy().astype('int32')
    for i in topk[1:]:  # Remove the input words
        print(f'cosine sim={float(cos[i]):.3f}: {vocab.to_tokens(i)}')

get_similar_tokens('chip', 3, net[0])
```

```{.python .input #word2vec-pretraining-applying-word-embeddings}
#@tab pytorch
def get_similar_tokens(query_token, k, embed):
    W = embed.weight.data
    x = W[vocab[query_token]]
    # Compute the cosine similarity. Add 1e-9 for numerical stability
    cos = torch.mv(W, x) / torch.sqrt(torch.sum(W * W, dim=1) *
                                      torch.sum(x * x) + 1e-9)
    topk = torch.topk(cos, k=k+1)[1].cpu().numpy().astype('int32')
    for i in topk[1:]:  # Remove the input words
        print(f'cosine sim={float(cos[i]):.3f}: {vocab.to_tokens(i)}')

get_similar_tokens('chip', 3, net[0])
```

```{.python .input #word2vec-pretraining-applying-word-embeddings}
#@tab jax
def get_similar_tokens(query_token, k, embed):
    W = embed.embedding[...]
    x = W[vocab[query_token]]
    # Compute the cosine similarity. Add 1e-9 for numerical stability
    cos = jnp.dot(W, x) / jnp.sqrt(jnp.sum(W * W, axis=1) *
                                    jnp.sum(x * x) + 1e-9)
    topk = jnp.argsort(-cos)[:k + 1]
    for i in topk[1:]:  # Remove the input words
        print(f'cosine sim={float(cos[i]):.3f}: {vocab.to_tokens(int(i))}')

get_similar_tokens('chip', 3, net[0])
```

```{.python .input #word2vec-pretraining-applying-word-embeddings}
#@tab tensorflow
def get_similar_tokens(query_token, k, embed):
    W = embed.embeddings
    x = W[vocab[query_token]]
    # Compute the cosine similarity. Add 1e-9 for numerical stability
    cos = tf.linalg.matvec(W, x) / tf.sqrt(
        tf.reduce_sum(W * W, axis=1) * tf.reduce_sum(x * x) + 1e-9)
    topk = tf.argsort(-cos)[:k + 1]
    for i in topk[1:]:  # Remove the input words
        print(f'cosine sim={float(cos[i]):.3f}: {vocab.to_tokens(int(i))}')

get_similar_tokens('chip', 3, embed_v)
```

## 小结

* 可以用嵌入层和二元交叉熵损失，配合负采样来训练跳元模型。
* 词嵌入的一种应用，是按词向量的余弦相似度，为一个给定的词找出语义相近的词。

## 练习

1. 用训练好的模型，为别的输入词寻找语义相近的词。调节超参数（hyperparameter），能把结果变得更好吗？
1. `train` 报告的损失，是每个样本在非填充位置上取平均之后的二元交叉熵。样本 $i$ 有 $n_i$ 个上下文词和 $K n_i$ 个噪声词，其中 $K$ 是 `num_noise_words`。
    1. 初始化时，所有点积都接近零。证明此时损失接近 $\log 2 \approx 0.693$。
    1. 考虑这样一个预测器：对每一对中心词与上下文词或噪声词，它都输出同一个 logit $b$。求出使损失最小的那个 $b$，并证明这个最小值是 $1/(K + 1)$ 的二元熵（binary entropy），$K = 5$ 时大约是 0.451。证明跳元模型能够表示这个预测器，尽管它没有偏置（bias）项。
    1. 把这两个值与训练曲线里的损失比较。从 $\log 2$ 往下的那段下降中，这个常数预测器已经占了多大比例？
1. 训练循环把每个样本的带掩码损失乘以 `mask.shape[1] / mask.sum(axis=1)`，因此每个中心词贡献的，是它那 $(K + 1) n_i$ 个非填充位置上损失的平均值。这里 $n_i$ 是它的上下文词个数，$K$ 是每个上下文词配上的噪声词个数。
    1. 证明：:numref:`sec_approx_train` 的负采样目标是对所有（中心词，上下文词）对求和，所以每个非填充位置的权重相同。
    1. 相对于那个目标，训练循环给一个（中心词，上下文词）对的损失乘上的因子是多少？把它写成 $n_i$ 的函数。它加重的是哪些对：句子两端附近、或者采样窗口较小的那些中心词的对，还是其余的对？
1. `get_similar_tokens` 比较的是中心词向量，也就是 `net[0]` 的各行（在 TensorFlow 里是 `embed_v`）。
    1. 改为传入上下文词的嵌入表 `net[1]`（在 TensorFlow 里是 `embed_u`）。把 “chip” 以及你另选的两个查询词的近邻，与中心词表给出的近邻比较。
    1. 写一个变体：对每个词 $w$，用查询词 $q$ 的中心词向量 $\mathbf{v}_q$ 与词 $w$ 的上下文词向量 $\mathbf{u}_w$ 之间的余弦相似度来排序，并报告它对 “bank”、“stock” 和 “president” 而言最近的五个词。
    1. 训练会把出现在 $q$ 附近的那些词 $w$ 的 $\mathbf{u}_w^\top \mathbf{v}_q$ 增大。解释为什么上一步的变体倾向于返回紧挨着查询词出现的词，而中心词表倾向于返回出现在与查询词相似的上下文里的词。
1. 训练语料很大时，常常是在*更新模型参数*的那一刻，才为当前小批量里的中心词采样上下文词和噪声词。于是同一个中心词在不同的训练轮（epoch）里，上下文词或噪声词可以不同。这种做法有什么好处？试着把这种训练方法实现出来。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/384)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1335)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1335)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1335)
:end_tab:

<!-- slides -->

::: {.slide title="预训练 word2vec（word2vec Pretraining）"}
带负采样的跳元模型（Mikolov 等人，2013）。每个词有*两个*嵌入向量：

- $\mathbf{v}_w$：它*作为中心词*时的嵌入。
- $\mathbf{u}_w$：它*作为上下文词*时的嵌入。

每个小批量中，对每一个（中心词，正上下文）对，再加上采样得到的 $K$ 个负例：

$$\mathcal{L} = -\log \sigma(\mathbf{u}_{c+}^\top \mathbf{v}_w) - \sum_{c-} \log \sigma(-\mathbf{u}_{c-}^\top \mathbf{v}_w).$$

这是二分类（binary classification），用来把真实的（中心词，上下文）对和负例分开。代价低，极易并行（embarrassingly parallel），在 CPU 上训练得很快。收敛之后，$\mathbf{v}_w$（或者 $\mathbf{u}_w$，或者二者之和）就是词嵌入。
:::

::: {.slide title="准备（Setup）"}
@word2vec-pretraining-pretraining-word2vec
@word2vec-pretraining-pretraining-word2vec-2
:::

::: {.slide title="嵌入层（Embedding Layers）"}
两个 `nn.Embedding`，一个给中心词，一个给上下文。词表相同，维数相同，权重彼此分开：

@word2vec-pretraining-embedding-layer-1

. . .

@word2vec-pretraining-embedding-layer-2
:::

::: {.slide title="前向传播（Forward Pass）"}
查出中心词的嵌入和上下文的嵌入，批量矩阵乘法给出送进二元交叉熵损失的那些点积：

@word2vec-pretraining-defining-the-forward-propagation-1

. . .

@word2vec-pretraining-defining-the-forward-propagation-2
:::

::: {.slide title="带掩码的二元交叉熵（Masked Binary Cross-Entropy）"}
填充掩码把无效位置上的损失清成零，于是长度不一的上下文列表也可以放进同一个批量：

@word2vec-pretraining-binary-cross-entropy-loss-1

. . .

@word2vec-pretraining-binary-cross-entropy-loss-2

. . .

@word2vec-pretraining-binary-cross-entropy-loss-3
:::

::: {.slide title="初始化（Init）"}
初始化两张嵌入表。最后做最近邻查询时通常用中心词那一张；上下文那一张是一起训练出来的，里面有相似的信息。

@word2vec-pretraining-initializing-model-parameters
:::

::: {.slide title="训练循环（Training Loop）"}
标准的随机梯度下降（stochastic gradient descent, SGD）；CPU 就够用，因为模型很小，时间主要花在加载数据上。报告出来的损失，是真实上下文对和负样本上下文对上的二分类损失：

@word2vec-pretraining-defining-the-training-loop-1

. . .

@word2vec-pretraining-defining-the-training-loop-2
:::

::: {.slide title="使用这些嵌入（Using the Embeddings）"}
按余弦相似度查找相近的词。训练好的嵌入会把语义相关的词聚到一起；不成功的时候，多半是罕见词，或者这个语料库里特有的含义：

@word2vec-pretraining-applying-word-embeddings
:::

::: {.slide title="回顾（Recap）"}
- 跳元模型加上负采样，就是用二元交叉熵，在（中心词，上下文）对上为每个词训练两个嵌入。
- 代价低，可以并行，不必在整个词表上做 softmax。
- 得到的是带有语义结构的稠密（dense）词向量（$\mathbf{v}_\text{king} - \mathbf{v}_\text{man} + \mathbf{v}_\text{woman} \approx \mathbf{v}_\text{queen}$）。
- 若论当时的最优结果（state of the art），它已经过时了：BERT 和上下文嵌入（contextual embedding）占主导。作为小型分类器的输入，以及作为教学例子，它仍然有用。
:::
