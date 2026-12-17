# 情感分析：使用卷积神经网络（Sentiment Analysis: Using Convolutional Neural Networks）
:label:`sec_sentiment_cnn`

在 :numref:`chap_cnn` 中，我们研究了用二维卷积神经网络处理二维图像数据的机制，它们被用在相邻像素（pixel）这类局部特征（feature）上。卷积神经网络原本为计算机视觉（computer vision）而设计，但也广泛用于自然语言处理（natural language processing）。简单地说，不妨把任意文本序列（sequence）看成一幅一维图像。这样一来，一维卷积神经网络（one-dimensional convolutional neural network）就能处理文本中的局部特征，例如 $n$ 元语法（n-gram）。

本节将使用 *textCNN* 模型（model），说明如何设计一种卷积神经网络架构（architecture）来表示单条文本（single text） :cite:`Kim.2014`。与 :numref:`fig_nlp-map-sa-rnn` 相比，那里用带全局向量（global vectors for word representation, GloVe）预训练（pretraining）的循环神经网络（recurrent neural network, RNN）架构做情感分析，:numref:`fig_nlp-map-sa-cnn` 的唯一差别在于架构的选择。

![本节把预训练的 GloVe 送进一个基于卷积神经网络的架构，做情感分析。](../img/nlp-map-sa-cnn.svg)
:label:`fig_nlp-map-sa-cnn`

```{.python .input #sentiment-analysis-cnn-sentiment-analysis-using-convolutional-neural-networks}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #sentiment-analysis-cnn-sentiment-analysis-using-convolutional-neural-networks}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #sentiment-analysis-cnn-sentiment-analysis-using-convolutional-neural-networks}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #sentiment-analysis-cnn-sentiment-analysis-using-convolutional-neural-networks}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #sentiment-analysis-cnn-sentiment-analysis-using-convolutional-neural-networks-1}
#@tab tensorflow
import keras
```

```{.python .input #sentiment-analysis-cnn-sentiment-analysis-using-convolutional-neural-networks-2}
#@tab mxnet, pytorch
batch_size = 64
train_iter, test_iter, vocab = d2l.load_data_imdb(batch_size)
```

```{.python .input #sentiment-analysis-cnn-sentiment-analysis-using-convolutional-neural-networks-2}
#@tab jax
batch_size = 256
train_iter, test_iter, vocab = d2l.load_data_imdb(batch_size)
```

```{.python .input #sentiment-analysis-cnn-sentiment-analysis-using-convolutional-neural-networks-2}
#@tab tensorflow
batch_size = 64
train_iter, test_iter, vocab = d2l.load_data_imdb(batch_size)
# d2l.load_array uses shuffle(buffer_size=1000), which is too small for
# the IMDb training set (25000 examples ordered as 12500 positives then
# 12500 negatives). Reshuffle the full dataset so each epoch sees a
# properly mixed class distribution, matching the PyTorch/JAX behavior.
train_iter = (train_iter.unbatch()
              .shuffle(25000, reshuffle_each_iteration=True)
              .batch(batch_size))
```

## 一维卷积（One-Dimensional Convolutions）

在介绍模型之前，先看一维卷积如何工作。要记住，它不过是基于互相关（cross-correlation）运算的二维卷积（two-dimensional convolution）的一个特例。

![一维互相关运算。阴影部分是第一个输出元素，以及计算该输出时用到的输入张量（tensor）元素和卷积核（kernel）张量元素：$0\times1+1\times2=2$。](../img/conv1d.svg)
:label:`fig_conv1d`

如 :numref:`fig_conv1d` 所示，在一维情形下，卷积窗口（convolution window）从左向右滑过输入张量。滑动时，某一位置上卷积窗口所覆盖的输入子张量（subtensor）（例如 :numref:`fig_conv1d` 中的 $0$ 和 $1$）与卷积核张量（例如 :numref:`fig_conv1d` 中的 $1$ 和 $2$）逐元素（elementwise）相乘。这些乘积之和，就是输出张量对应位置上的那个标量（scalar）值（例如 :numref:`fig_conv1d` 中的 $0\times1+1\times2=2$）。

我们在下面的 `corr1d` 函数里实现一维互相关。给定输入张量 `X` 和卷积核张量 `K`，它返回输出张量 `Y`。

```{.python .input #sentiment-analysis-cnn-one-dimensional-convolutions-1}
#@tab mxnet, pytorch
def corr1d(X, K):
    w = K.shape[0]
    Y = d2l.zeros((X.shape[0] - w + 1))
    for i in range(Y.shape[0]):
        Y[i] = (X[i: i + w] * K).sum()
    return Y
```

```{.python .input #sentiment-analysis-cnn-one-dimensional-convolutions-1}
#@tab jax
def corr1d(X, K):
    w = K.shape[0]
    Y = d2l.zeros((X.shape[0] - w + 1))
    for i in range(Y.shape[0]):
        Y = Y.at[i].set((X[i: i + w] * K).sum())
    return Y
```

```{.python .input #sentiment-analysis-cnn-one-dimensional-convolutions-1}
#@tab tensorflow
def corr1d(X, K):
    w = K.shape[0]
    Y = [tf.reduce_sum(X[i: i + w] * K) for i in range(X.shape[0] - w + 1)]
    return tf.stack(Y)
```

可以用 :numref:`fig_conv1d` 里的输入张量 `X` 和卷积核张量 `K`，来核验上面这个一维互相关实现的输出。

```{.python .input #sentiment-analysis-cnn-one-dimensional-convolutions-2}
X, K = d2l.tensor([0, 1, 2, 3, 4, 5, 6]), d2l.tensor([1, 2])
corr1d(X, K)
```

对任意带多个通道（channel）的一维输入，卷积核的输入通道（input channel）数必须与之相同。然后对每个通道，把输入的一维张量与卷积核的一维张量做互相关，再对全部通道求和，得到一维输出张量。:numref:`fig_conv1d_channel` 展示了有 3 个输入通道的一维互相关运算。

![有 3 个输入通道的一维互相关运算。阴影部分是第一个输出元素，以及计算该输出时用到的输入张量元素和卷积核张量元素：$0\times1+1\times2+1\times3+2\times4+2\times(-1)+3\times(-3)=2$。](../img/conv1d-channel.svg)
:label:`fig_conv1d_channel`

我们可以实现多个输入通道上的一维互相关运算，并核验 :numref:`fig_conv1d_channel` 中的结果。

```{.python .input #sentiment-analysis-cnn-one-dimensional-convolutions-3}
def corr1d_multi_in(X, K):
    # First, iterate through the 0th dimension (channel dimension) of `X` and
    # `K`. Then, add them together
    return sum(corr1d(x, k) for x, k in zip(X, K))

X = d2l.tensor([[0, 1, 2, 3, 4, 5, 6],
              [1, 2, 3, 4, 5, 6, 7],
              [2, 3, 4, 5, 6, 7, 8]])
K = d2l.tensor([[1, 2], [3, 4], [-1, -3]])
corr1d_multi_in(X, K)
```

注意，多输入通道（multi-input-channel）的一维互相关等价于单输入通道（single-input-channel）的二维互相关。具体来说，:numref:`fig_conv1d_channel` 中多输入通道的一维互相关，其等价形式是 :numref:`fig_conv1d_2d` 中单输入通道的二维互相关，其中卷积核的高度必须与输入张量的高度相同。

![单输入通道的二维互相关运算。阴影部分是第一个输出元素，以及计算该输出时用到的输入张量元素和卷积核张量元素：$2\times(-1)+3\times(-3)+1\times3+2\times4+0\times1+1\times2=2$。](../img/conv1d-2d.svg)
:label:`fig_conv1d_2d`

:numref:`fig_conv1d` 和 :numref:`fig_conv1d_channel` 的输出都只有一个通道。和 :numref:`subsec_multi-output-channels` 所讲的、带多个输出通道（output channel）的二维卷积一样，一维卷积也可以指定多个输出通道。

## 时序最大池化（Max-Over-Time Pooling）

类似地，可以用池化（pooling）从序列表征（representation）中取出最高值，作为跨时间步（time step）最重要的特征。textCNN 使用的*时序最大池化*，作用方式与一维全局最大池化（global max-pooling）相同 :cite:`Collobert.Weston.Bottou.ea.2011`。对多通道输入，每个通道存放不同时间步上的值，该通道的输出就是这个通道上的最大值。注意，时序最大池化允许不同通道有不同个数的时间步。

## textCNN 模型（The textCNN Model）

textCNN 模型利用一维卷积和时序最大池化，以各个预训练的词元（token）表征为输入，再得到并变换序列表征，供下游（downstream）应用使用。

对一条含 $n$ 个词元的单文本序列，每个词元由 $d$ 维向量（vector）表示，输入张量的宽度、高度和通道数分别是 $n$、$1$ 和 $d$。textCNN 模型把输入变换成输出的步骤如下：

1. 定义多个一维卷积核，并分别对输入做卷积。宽度不同的卷积核可以捕捉不同个数的相邻词元之间的局部特征。
1. 对全部输出通道做时序最大池化，再把所有的标量池化输出拼接（concatenation）成一个向量。
1. 用全连接层（fully connected layer）把拼接后的向量变换成输出类别（category）。可以用暂退法（dropout）减轻过拟合（overfitting）。

![textCNN 的模型架构。](../img/textcnn.svg)
:label:`fig_conv1d_textcnn`

:numref:`fig_conv1d_textcnn` 用一个具体例子说明 textCNN 的模型架构。输入是一句有 11 个词元的句子，每个词元由一个 6 维向量表示。因此输入有 6 个通道、宽度为 11。定义两个一维卷积核，宽度分别为 2 和 4，输出通道数分别为 4 和 5。它们产生 4 个宽度为 $11-2+1=10$ 的输出通道，以及 5 个宽度为 $11-4+1=8$ 的输出通道。尽管这 9 个通道宽度不同，时序最大池化仍给出一个拼接起来的 9 维向量，最终被变换成一个 2 维输出向量，用于二分类（binary classification）的情感预测。

### 定义模型（Defining the Model）

我们在下面这个类里实现 textCNN 模型。与 :numref:`sec_sentiment_rnn` 里的双向（bidirectional）循环神经网络模型相比，除了用卷积层（convolutional layer）替换循环层（recurrent layer），我们还使用两个嵌入（embedding）层：一个权重（weight）可训练（trainable），另一个权重固定。

```{.python .input #sentiment-analysis-cnn-defining-the-model-1}
#@tab mxnet
class TextCNN(nn.Block):
    def __init__(self, vocab_size, embed_size, kernel_sizes, num_channels):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        # The embedding layer not to be trained
        self.constant_embedding = nn.Embedding(vocab_size, embed_size)
        self.dropout = nn.Dropout(0.5)
        self.decoder = nn.Dense(2)
        # The max-over-time pooling layer has no parameters, so this instance
        # can be shared
        self.pool = nn.GlobalMaxPool1D()
        # Create multiple one-dimensional convolutional layers
        self.convs = nn.Sequential()
        for c, k in zip(num_channels, kernel_sizes):
            self.convs.add(nn.Conv1D(c, k, activation='relu'))

    def forward(self, inputs):
        # Concatenate two embedding layer outputs with shape (batch size, no.
        # of tokens, token vector dimension) along vectors
        embeddings = mnp.concatenate((
            self.embedding(inputs), self.constant_embedding(inputs)), axis=2)
        # Per the input format of one-dimensional convolutional layers,
        # rearrange the tensor so that the second dimension stores channels
        embeddings = embeddings.transpose(0, 2, 1)
        # For each one-dimensional convolutional layer, after max-over-time
        # pooling, a tensor of shape (batch size, no. of channels, 1) is
        # obtained. Remove the last dimension and concatenate along channels
        encoding = mnp.concatenate([
            mnp.squeeze(self.pool(conv(embeddings)), axis=-1)
            for conv in self.convs], axis=1)
        outputs = self.decoder(self.dropout(encoding))
        return outputs
```

```{.python .input #sentiment-analysis-cnn-defining-the-model-1}
#@tab pytorch
class TextCNN(nn.Module):
    def __init__(self, vocab_size, embed_size, kernel_sizes, num_channels,
                 **kwargs):
        super(TextCNN, self).__init__(**kwargs)
        self.embedding = nn.Embedding(vocab_size, embed_size)
        # The embedding layer not to be trained
        self.constant_embedding = nn.Embedding(vocab_size, embed_size)
        self.dropout = nn.Dropout(0.5)
        self.decoder = nn.Linear(sum(num_channels), 2)
        # The max-over-time pooling layer has no parameters, so this instance
        # can be shared
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.relu = nn.ReLU()
        # Create multiple one-dimensional convolutional layers
        self.convs = nn.ModuleList()
        for c, k in zip(num_channels, kernel_sizes):
            self.convs.append(nn.Conv1d(2 * embed_size, c, k))

    def forward(self, inputs):
        # Concatenate two embedding layer outputs with shape (batch size, no.
        # of tokens, token vector dimension) along vectors
        embeddings = torch.cat((
            self.embedding(inputs), self.constant_embedding(inputs)), dim=2)
        # Per the input format of one-dimensional convolutional layers,
        # rearrange the tensor so that the second dimension stores channels
        embeddings = embeddings.permute(0, 2, 1)
        # For each one-dimensional convolutional layer, after max-over-time
        # pooling, a tensor of shape (batch size, no. of channels, 1) is
        # obtained. Remove the last dimension and concatenate along channels
        encoding = torch.cat([
            torch.squeeze(self.relu(self.pool(conv(embeddings))), dim=-1)
            for conv in self.convs], dim=1)
        outputs = self.decoder(self.dropout(encoding))
        return outputs
```

```{.python .input #sentiment-analysis-cnn-defining-the-model-1}
#@tab jax
class TextCNN(nnx.Module):
    def __init__(self, vocab_size, embed_size, kernel_sizes, num_channels,
                 rngs=None):
        rngs = nnx.Rngs(params=0, dropout=1) if rngs is None else rngs
        self.embedding = nnx.Embed(vocab_size, embed_size, rngs=rngs)
        # The embedding layer not to be trained
        self.constant_embedding = nnx.Embed(vocab_size, embed_size, rngs=rngs)
        self.dropout = nnx.Dropout(0.5, rngs=rngs)
        self.decoder = nnx.Linear(sum(num_channels), 2, rngs=rngs)
        # Create multiple one-dimensional convolutional layers
        self.convs = nnx.List([
            nnx.Conv(2 * embed_size, c, kernel_size=(k,), rngs=rngs)
            for c, k in zip(num_channels, kernel_sizes)])

    def __call__(self, inputs):
        # Concatenate two embedding layer outputs with shape (batch size, no.
        # of tokens, token vector dimension) along vectors
        embeddings = jnp.concatenate((
            self.embedding(inputs), self.constant_embedding(inputs)), axis=2)
        # For Flax Conv, input shape is (batch, length, channels) which is
        # already the shape of embeddings
        # For each one-dimensional convolutional layer, after max-over-time
        # pooling, a tensor of shape (batch size, no. of channels) is obtained.
        # Concatenate along channels
        encoding = jnp.concatenate([
            jnp.max(nnx.relu(conv(embeddings)), axis=1)
            for conv in self.convs], axis=1)
        outputs = self.decoder(self.dropout(encoding))
        return outputs
```

```{.python .input #sentiment-analysis-cnn-defining-the-model-1}
#@tab tensorflow
class TextCNN(d2l.Classifier):
    def __init__(self, vocab_size, embed_size, kernel_sizes, num_channels,
                 **kwargs):
        super().__init__(**kwargs)
        self.embedding = keras.layers.Embedding(vocab_size, embed_size)
        # The embedding layer not to be trained
        self.constant_embedding = keras.layers.Embedding(vocab_size, embed_size)
        self.dropout = keras.layers.Dropout(0.5)
        self.decoder = keras.layers.Dense(2)
        # Create multiple one-dimensional convolutional layers
        self.convs = [keras.layers.Conv1D(c, k, activation='relu')
                      for c, k in zip(num_channels, kernel_sizes)]
        self.pool = keras.layers.GlobalMaxPooling1D()

    def call(self, inputs, training=False):
        # Concatenate two embedding layer outputs with shape
        # (batch_size, num_steps, 2 * embed_size) along the last axis
        embeddings = tf.concat(
            [self.embedding(inputs), self.constant_embedding(inputs)], axis=2)
        # For each convolutional layer, apply conv → global max pooling
        # and collect a (batch_size, num_channels) vector per kernel
        encoding = tf.concat(
            [self.pool(conv(embeddings)) for conv in self.convs], axis=1)
        outputs = self.decoder(self.dropout(encoding, training=training))
        return outputs
```

我们来创建一个 textCNN 实例。它有 3 个卷积层，卷积核宽度（kernel width）分别为 3、4 和 5，输出通道数都是 100。

```{.python .input #sentiment-analysis-cnn-defining-the-model-2}
#@tab mxnet
embed_size, kernel_sizes, nums_channels = 100, [3, 4, 5], [100, 100, 100]
devices = d2l.try_all_gpus()
net = TextCNN(len(vocab), embed_size, kernel_sizes, nums_channels)
net.initialize(init.Xavier(), device=devices)
```

```{.python .input #sentiment-analysis-cnn-defining-the-model-2}
#@tab pytorch
embed_size, kernel_sizes, nums_channels = 100, [3, 4, 5], [100, 100, 100]
devices = d2l.try_all_gpus()
net = TextCNN(len(vocab), embed_size, kernel_sizes, nums_channels)

def init_weights(module):
    if type(module) in (nn.Linear, nn.Conv1d):
        nn.init.xavier_uniform_(module.weight)

net.apply(init_weights);
```

```{.python .input #sentiment-analysis-cnn-defining-the-model-2}
#@tab jax
embed_size, kernel_sizes, nums_channels = 100, [3, 4, 5], [100, 100, 100]
devices = d2l.try_all_gpus()
net = TextCNN(len(vocab), embed_size, kernel_sizes, nums_channels)
d2l.check_shape(nnx.view(net, deterministic=True)(
    jnp.ones((1, 500), dtype=jnp.int32)), (1, 2))
```

```{.python .input #sentiment-analysis-cnn-defining-the-model-2}
#@tab tensorflow
embed_size, kernel_sizes, nums_channels = 100, [3, 4, 5], [100, 100, 100]
devices = d2l.try_all_gpus()
net = TextCNN(len(vocab), embed_size, kernel_sizes, nums_channels)
# Build the model by calling it once on a dummy input
dummy_input = tf.zeros((1, 500), dtype=tf.int32)
net(dummy_input)
```

### 加载预训练词向量（Loading Pretrained Word Vectors）

和 :numref:`sec_sentiment_rnn` 一样，我们加载预训练的 100 维 GloVe 嵌入，作为词元表征的初始值。这些词元表征（嵌入权重）在 `embedding` 里会继续训练（training），在 `constant_embedding` 里则保持固定。

```{.python .input #sentiment-analysis-cnn-loading-pretrained-word-vectors}
#@tab mxnet
glove_embedding = d2l.TokenEmbedding('glove.6b.100d')
embeds = glove_embedding[vocab.idx_to_token]
net.embedding.weight.set_data(embeds)
net.constant_embedding.weight.set_data(embeds)
for p in net.constant_embedding.collect_params().values():
    p.grad_req = 'null'
```

```{.python .input #sentiment-analysis-cnn-loading-pretrained-word-vectors}
#@tab pytorch
glove_embedding = d2l.TokenEmbedding('glove.6b.100d')
embeds = glove_embedding[vocab.idx_to_token]
net.embedding.weight.data.copy_(embeds)
net.constant_embedding.weight.data.copy_(embeds)
net.constant_embedding.weight.requires_grad = False
```

```{.python .input #sentiment-analysis-cnn-loading-pretrained-word-vectors}
#@tab jax
glove_embedding = d2l.TokenEmbedding('glove.6b.100d')
embeds = glove_embedding[vocab.idx_to_token]
# Set pretrained embedding weights in the parameters
net.embedding.embedding[...] = jnp.array(embeds)
net.constant_embedding.embedding = nnx.data(jnp.array(embeds))
```

```{.python .input #sentiment-analysis-cnn-loading-pretrained-word-vectors}
#@tab tensorflow
glove_embedding = d2l.TokenEmbedding('glove.6b.100d')
embeds = glove_embedding[vocab.idx_to_token]
net.embedding.set_weights([np.array(embeds)])
net.constant_embedding.set_weights([np.array(embeds)])
net.constant_embedding.trainable = False
```

### 训练并评价模型（Training and Evaluating the Model）

现在可以训练这个用于情感分析的 textCNN 模型。

```{.python .input #sentiment-analysis-cnn-training-and-evaluating-the-model-1}
#@tab mxnet
lr, num_epochs = 0.001, 5
trainer = gluon.Trainer(net.collect_params(), 'adam', {'learning_rate': lr})
loss = gluon.loss.SoftmaxCrossEntropyLoss()
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices)
```

```{.python .input #sentiment-analysis-cnn-training-and-evaluating-the-model-1}
#@tab pytorch
lr, num_epochs = 0.001, 5
trainer = torch.optim.Adam(net.parameters(), lr=lr)
loss = nn.CrossEntropyLoss(reduction="none")
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices)
```

```{.python .input #sentiment-analysis-cnn-training-and-evaluating-the-model-1}
#@tab jax
lr, num_epochs = 0.001, 5
optimizer = nnx.Optimizer(net, optax.adam(lr), wrt=nnx.Param)
loss_fn = optax.softmax_cross_entropy_with_integer_labels

@nnx.jit
def train_step(net, optimizer, X, y):
    def compute_loss(model):
        logits = model(X)
        return loss_fn(logits, y).mean(), logits
    (loss, logits), grads = nnx.value_and_grad(
        compute_loss, has_aux=True)(net)
    optimizer.update(net, grads)
    return loss, logits

for epoch in range(num_epochs):
    loss_sum, train_correct, num_train = (
        jnp.array(0.0), jnp.array(0), 0)
    for X, y in train_iter:
        l, logits = train_step(net, optimizer, X, y)
        loss_sum += l * len(y)
        train_correct += (logits.argmax(axis=-1) == y).sum()
        num_train += len(y)
    # Evaluate
    correct, total = jnp.array(0), 0
    for X, y in test_iter:
        logits = nnx.view(net, deterministic=True)(X)
        correct += (logits.argmax(axis=-1) == y).sum()
        total += len(y)
    loss_sum, train_correct, correct = (
        float(loss_sum), int(train_correct), int(correct))
    print(f'epoch {epoch + 1}, loss {loss_sum / num_train:.3f}, '
          f'train acc {train_correct / num_train:.3f}, '
          f'test acc {correct / total:.3f}')
```

```{.python .input #sentiment-analysis-cnn-training-and-evaluating-the-model-1}
#@tab tensorflow
lr, num_epochs = 0.001, 5
net.compile(optimizer=keras.optimizers.Adam(lr),
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=['accuracy'])
net.fit(train_iter, validation_data=test_iter, epochs=num_epochs,
        verbose=2)
```

下面用训练好的模型预测两个简单句子的情感。

```{.python .input #sentiment-analysis-cnn-training-and-evaluating-the-model-2}
#@tab mxnet, pytorch
d2l.predict_sentiment(net, vocab, 'this movie is so great')
```

```{.python .input #sentiment-analysis-cnn-training-and-evaluating-the-model-2}
#@tab jax
tokens = jnp.array(vocab['this movie is so great'.split()])
logits = nnx.view(net, deterministic=True)(tokens.reshape(1, -1))
'positive' if int(jnp.argmax(logits, axis=1)[0]) == 1 else 'negative'
```

```{.python .input #sentiment-analysis-cnn-training-and-evaluating-the-model-2}
#@tab tensorflow
d2l.predict_sentiment(net, vocab, 'this movie is so great')
```

```{.python .input #sentiment-analysis-cnn-training-and-evaluating-the-model-3}
#@tab mxnet, pytorch
d2l.predict_sentiment(net, vocab, 'this movie is so bad')
```

```{.python .input #sentiment-analysis-cnn-training-and-evaluating-the-model-3}
#@tab jax
tokens = jnp.array(vocab['this movie is so bad'.split()])
logits = nnx.view(net, deterministic=True)(tokens.reshape(1, -1))
'positive' if int(jnp.argmax(logits, axis=1)[0]) == 1 else 'negative'
```

```{.python .input #sentiment-analysis-cnn-training-and-evaluating-the-model-3}
#@tab tensorflow
d2l.predict_sentiment(net, vocab, 'this movie is so bad')
```

## 小结

* 一维卷积神经网络可以处理文本中的局部特征，例如 $n$ 元语法。
* 多输入通道的一维互相关等价于单输入通道的二维互相关。
* 时序最大池化允许不同通道有不同个数的时间步。
* textCNN 模型用一维卷积层和时序最大池化层，把各个词元表征变换成下游应用的输出。


## 练习

1. PyTorch 的 `TextCNN` 在时序最大池化之后才施加 ReLU，其他实现则在池化之前对每一个卷积输出施加 ReLU。证明对每一个非递减（nondecreasing）函数 $\sigma$，都有 $\max_t \sigma(x_t) = \sigma(\max_t x_t)$，因此两种顺序得到的 `encoding` 相同。分别统计两种顺序下，一条 500 个词元的评论要计算多少次 ReLU。再给出一个序列 $x_1, x_2$，使得把时序最大池化换成平均池化（average pooling）时，两种顺序的结果不再相同。
1. 统计本节 `TextCNN` 的卷积层对一条 $n = 500$ 个词元的评论要做多少次乘加运算（multiply-accumulate）（200 个输入通道，卷积核宽度 3、4 和 5，每个宽度 100 个输出通道），以及 :numref:`sec_sentiment_rnn` 里 `BiRNN` 的两个双向 LSTM 层要做多少次（100 维嵌入，100 个隐藏单元（hidden unit））。忽略偏置（bias）和逐元素运算。对每个模型，给出必须依次执行的最长运算链的长度。在你的硬件上测量两个模型每一轮（epoch）训练的时间，把这两个时间之比和这两次运算次数之比作比较，并解释是什么限制了每个模型的速度。
1. 调节超参数（hyperparameter），并比较 :numref:`sec_sentiment_rnn` 和本节这两种情感分析架构，例如分类准确率（accuracy）和计算效率（computational efficiency）。
1. 用 :numref:`sec_sentiment_rnn` 的练习里介绍的方法，能进一步提高该模型的分类准确率吗？
1. 在输入表征里加入位置编码（positional encoding）。分类准确率会提高吗？
1. 时序最大池化对每个通道、每条评论选出一个由 $k$ 个连续词元组成的窗口，$k$ 是该通道的卷积核宽度。对训练好的 `net`，记录每条测试评论、300 个通道中每一个通道的池化值，以及取得该值的窗口位置。取出解码器（decoder）权重最偏向正面（positive）类别的 5 个通道（它们连向正面输出与连向负面（negative）输出的权重之差最大），以及最偏向负面类别的 5 个通道。对每个这样的通道，打印池化值最大的 10 条测试评论中的 $k$ 元语法。报告这些通道是不是在响应情感短语（sentiment phrase），以及有没有哪个通道的最大值落在一个完全由填充（padding）构成的窗口上。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/393)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1425)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1425)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1425)
:end_tab:

<!-- slides -->

::: {.slide title="textCNN"}
**textCNN**（Kim，2014）：做情感分析的一维卷积网络。任务与循环神经网络那一套相同，架构不同。

为什么在文本上用卷积神经网络？每个滤波器（filter）都是一个学到的 $n$ 元语法检测器。几种滤波器宽度并行运行（3、4、5 个词），以得到多尺度（multi-scale）的覆盖。时序最大池化丢掉位置；然后是拼接 → 线性层 → softmax。它又快、又强，而且可以并行。
:::

::: {.slide title="流水线（Pipeline）"}
![GloVe → 不同宽度的一维卷积滤波器 → 最大池化 → 分类器。](../img/nlp-map-sa-cnn.svg){width=82%}
:::

::: {.slide title="准备（Setup）"}
@sentiment-analysis-cnn-sentiment-analysis-using-convolutional-neural-networks
@sentiment-analysis-cnn-sentiment-analysis-using-convolutional-neural-networks-2
:::

::: {.slide title="一维卷积（1D Convolution）"}
卷积核在一维序列上滑动。一个输出元素，等于在 $n$ 个词元的窗口上做逐元素相乘再求和：

![一维卷积：卷积核 $(1, 2)$ 滑过输入；第一个输出是 $0 \cdot 1 + 1 \cdot 2 = 2$。](../img/conv1d.svg){width=58%}

@sentiment-analysis-cnn-one-dimensional-convolutions-1
:::

::: {.slide title="多通道一维卷积（Multi-Channel 1D Conv）"}
嵌入维度等于输入通道数。卷积核的通道数与之相同；输出是单通道的（如果有多个卷积核，就是多通道）。

![三通道的一维卷积。](../img/conv1d-channel.svg){width=72%}

@sentiment-analysis-cnn-one-dimensional-convolutions-2
:::

::: {.slide title="等价的二维卷积视角（Equivalent 2D-Conv View）"}
它等价于一个二维卷积，卷积核的高度等于输入的高度：

![](../img/conv1d-2d.svg){width=72%}

@sentiment-analysis-cnn-one-dimensional-convolutions-3
:::

::: {.slide title="时序最大池化（Max-over-Time Pooling）"}
对每个滤波器，沿*时间*轴取最大。得到的特征与这个 $n$ 元语法出现在序列的哪个位置无关。无论句子多长，每个滤波器都对应一个标量：

![时序最大池化就是沿序列轴取最大。](../img/textcnn.svg){width=72%}
:::

::: {.slide title="textCNN 模型（textCNN Model）"}
嵌入（冻结的 GloVe，外加一份可以微调的副本）→ 宽度为 3、4、5 的并行一维卷积 → 时序最大池化 → 拼接 → 暂退法 → 线性层：

@sentiment-analysis-cnn-defining-the-model-1
:::

::: {.slide title="textCNN 实例（textCNN Instance）"}
这个具体模型在每个卷积核宽度上使用 100 个通道。时序最大池化之后，分类器看到的特征数是 `sum(num_channels)`，与评论长度无关。

@sentiment-analysis-cnn-defining-the-model-2
:::

::: {.slide title="加载预训练的 GloVe（Loading Pretrained GloVe）"}
两张嵌入表都从同一套 GloVe 向量出发：一张保持固定，作为语义锚点（semantic anchor），另一张则针对与情感有关的线索做微调（fine-tuning）。

@sentiment-analysis-cnn-loading-pretrained-word-vectors
:::

::: {.slide title="训练（Training）"}
卷积神经网络训练得快，是因为所有窗口都并行处理。用打印出来的指标和 BiLSTM 那一套比较：准确率相近，顺序计算更少。

@sentiment-analysis-cnn-training-and-evaluating-the-model-1

. . .

@sentiment-analysis-cnn-training-and-evaluating-the-model-2

. . .

@sentiment-analysis-cnn-training-and-evaluating-the-model-3
:::

::: {.slide title="回顾（Recap）"}
- textCNN 就是词嵌入（word embedding）上的并行一维卷积，加上最大池化和线性头（linear head）。
- 每个滤波器学一个 $n$ 元语法检测器；不同的宽度给出多尺度的覆盖。
- 在 IMDb 上，准确率与 BiLSTM 相当，训练时间只是后者的一个零头，而且完全没有循环（recurrence）。
- 这种形状（并行的多种滤波器宽度，再加上池化后的特征）是此后许多文本分类卷积神经网络的模板。
:::
