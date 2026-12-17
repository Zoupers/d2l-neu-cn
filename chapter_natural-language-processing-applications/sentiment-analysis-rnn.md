# 情感分析：使用循环神经网络（Sentiment Analysis: Using Recurrent Neural Networks）
:label:`sec_sentiment_rnn`

和词相似度（word similarity）与类比（analogy）任务一样，预训练词向量（word vector）也可以用到情感分析上。:numref:`sec_sentiment` 里的 IMDb 评论数据集并不大，用在大规模语料库（corpus）上预训练（pretraining）的文本表征（representation），可以减轻模型（model）的过拟合（overfitting）。作为一个具体例子，如 :numref:`fig_nlp-map-sa-rnn` 所示，我们将用预训练的全局向量（global vectors for word representation, GloVe）模型表示每个词元（token），再把这些词元表征送进一个多层的双向（bidirectional）循环神经网络，得到文本序列（sequence）的表征，并把它变换成情感分析的输出 :cite:`Maas.Daly.Pham.ea.2011`。对同一个下游（downstream）应用，我们稍后会考虑另一种架构（architecture）选择。

![本节把预训练的 GloVe 送进一个基于循环神经网络的架构，做情感分析。](../img/nlp-map-sa-rnn.svg)
:label:`fig_nlp-map-sa-rnn`

```{.python .input #sentiment-analysis-rnn-sentiment-analysis-using-recurrent-neural-networks}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #sentiment-analysis-rnn-sentiment-analysis-using-recurrent-neural-networks}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #sentiment-analysis-rnn-sentiment-analysis-using-recurrent-neural-networks}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #sentiment-analysis-rnn-sentiment-analysis-using-recurrent-neural-networks}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #sentiment-analysis-rnn-sentiment-analysis-using-recurrent-neural-networks-1}
#@tab mxnet
from mxnet.gluon import rnn
```

```{.python .input #sentiment-analysis-rnn-sentiment-analysis-using-recurrent-neural-networks-1}
#@tab tensorflow
import keras
```

```{.python .input #sentiment-analysis-rnn-sentiment-analysis-using-recurrent-neural-networks-2}
#@tab mxnet, pytorch
batch_size = 64
train_iter, test_iter, vocab = d2l.load_data_imdb(batch_size)
```

```{.python .input #sentiment-analysis-rnn-sentiment-analysis-using-recurrent-neural-networks-2}
#@tab jax
batch_size = 128
train_iter, test_iter, vocab = d2l.load_data_imdb(batch_size)
```

```{.python .input #sentiment-analysis-rnn-sentiment-analysis-using-recurrent-neural-networks-2}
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

## 用循环神经网络表示单条文本（Representing Single Text with RNNs）

在文本分类（text classification）任务里，例如情感分析，一条变长的文本序列会被变换成定长的类别（category）。在下面的 `BiRNN` 类中，文本序列的每个词元都经由嵌入（embedding）层（`self.embedding`）得到各自的预训练 GloVe 表征，整条序列则由一个双向循环神经网络（`self.encoder`）编码。更具体地说，把双向长短期记忆（bidirectional long short-term memory, BiLSTM）最后一层在初始时间步（time step）和最终时间步的隐藏状态（hidden state）拼接（concatenation）起来，作为这条文本序列的表征。这个单条文本表征再由一个有两个输出（"positive" 与 "negative"）的全连接层（fully connected layer）（`self.decoder`）变换成输出类别。

```{.python .input #sentiment-analysis-rnn-representing-single-text-with-rnns-1}
#@tab mxnet
class BiRNN(nn.Block):
    def __init__(self, vocab_size, embed_size, num_hiddens,
                 num_layers):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        # Set `bidirectional` to True to get a bidirectional RNN
        self.encoder = rnn.LSTM(num_hiddens, num_layers=num_layers,
                                bidirectional=True, input_size=embed_size)
        self.decoder = nn.Dense(2)

    def forward(self, inputs):
        # The shape of `inputs` is (batch size, no. of time steps). Because
        # LSTM requires its input's first dimension to be the temporal
        # dimension, the input is transposed before obtaining token
        # representations. The output shape is (no. of time steps, batch size,
        # word vector dimension)
        embeddings = self.embedding(inputs.T)
        # Returns hidden states of the last hidden layer at different time
        # steps. The shape of `outputs` is (no. of time steps, batch size,
        # 2 * no. of hidden units)
        outputs = self.encoder(embeddings)
        # Concatenate the hidden states at the initial and final time steps as
        # the input of the fully connected layer. Its shape is (batch size,
        # 4 * no. of hidden units)
        encoding = mnp.concatenate((outputs[0], outputs[-1]), axis=1)
        outs = self.decoder(encoding)
        return outs
```

```{.python .input #sentiment-analysis-rnn-representing-single-text-with-rnns-1}
#@tab pytorch
class BiRNN(nn.Module):
    def __init__(self, vocab_size, embed_size, num_hiddens,
                 num_layers, **kwargs):
        super(BiRNN, self).__init__(**kwargs)
        self.embedding = nn.Embedding(vocab_size, embed_size)
        # Set `bidirectional` to True to get a bidirectional RNN
        self.encoder = nn.LSTM(embed_size, num_hiddens, num_layers=num_layers,
                                bidirectional=True)
        self.decoder = nn.Linear(4 * num_hiddens, 2)

    def forward(self, inputs):
        # The shape of `inputs` is (batch size, no. of time steps). Because
        # LSTM requires its input's first dimension to be the temporal
        # dimension, the input is transposed before obtaining token
        # representations. The output shape is (no. of time steps, batch size,
        # word vector dimension)
        embeddings = self.embedding(inputs.T)
        self.encoder.flatten_parameters()
        # Returns hidden states of the last hidden layer at different time
        # steps. The shape of `outputs` is (no. of time steps, batch size,
        # 2 * no. of hidden units)
        outputs, _ = self.encoder(embeddings)
        # Concatenate the hidden states at the initial and final time steps as
        # the input of the fully connected layer. Its shape is (batch size,
        # 4 * no. of hidden units)
        encoding = torch.cat((outputs[0], outputs[-1]), dim=1)
        outs = self.decoder(encoding)
        return outs
```

```{.python .input #sentiment-analysis-rnn-representing-single-text-with-rnns-1}
#@tab jax
class BiRNN(nnx.Module):
    def __init__(self, vocab_size, embed_size, num_hiddens, num_layers,
                 rngs=None):
        rngs = nnx.Rngs(params=0, carry=1) if rngs is None else rngs
        self.embedding = nnx.Embed(vocab_size, embed_size, rngs=rngs)
        self.forward_rnns = nnx.List([])
        self.backward_rnns = nnx.List([])
        for i in range(num_layers):
            num_inputs = embed_size if i == 0 else 2 * num_hiddens
            self.forward_rnns.append(nnx.RNN(
                nnx.LSTMCell(num_inputs, num_hiddens, rngs=rngs), rngs=rngs))
            self.backward_rnns.append(nnx.RNN(
                nnx.LSTMCell(num_inputs, num_hiddens, rngs=rngs),
                reverse=True, keep_order=True, rngs=rngs))
        self.decoder = nnx.Linear(4 * num_hiddens, 2, rngs=rngs)

    def __call__(self, inputs):
        # The shape of `inputs` is (batch size, no. of time steps)
        embeddings = self.embedding(inputs)
        outputs = embeddings
        for forward_rnn, backward_rnn in zip(
                self.forward_rnns, self.backward_rnns):
            outputs = jnp.concatenate(
                [forward_rnn(outputs), backward_rnn(outputs)], axis=-1)
        # Each endpoint contains both directions, so concatenating the first
        # and last time steps produces 4 * num_hiddens features.
        encoding = jnp.concatenate([outputs[:, 0, :], outputs[:, -1, :]],
                                   axis=1)
        outs = self.decoder(encoding)
        return outs
```

```{.python .input #sentiment-analysis-rnn-representing-single-text-with-rnns-1}
#@tab tensorflow
class BiRNN(d2l.Classifier):
    def __init__(self, vocab_size, embed_size, num_hiddens, num_layers,
                 **kwargs):
        super().__init__(**kwargs)
        self.embedding = keras.layers.Embedding(vocab_size, embed_size)
        # Stack bidirectional LSTM layers; all layers return the full
        # sequence so we can concatenate the initial- and final-step
        # hidden states downstream.
        self.encoder = keras.Sequential([
            keras.layers.Bidirectional(
                keras.layers.LSTM(num_hiddens, return_sequences=True))
            for _ in range(num_layers - 1)
        ] + [
            keras.layers.Bidirectional(
                keras.layers.LSTM(num_hiddens, return_sequences=True))
        ])
        self.decoder = keras.layers.Dense(2)

    def call(self, inputs, training=False):
        # inputs shape: (batch_size, num_steps)
        embeddings = self.embedding(inputs)
        # outputs shape: (batch_size, num_steps, 2 * num_hiddens)
        outputs = self.encoder(embeddings, training=training)
        # Concatenate hidden states at initial and final time steps
        # Shape: (batch_size, 4 * num_hiddens)
        encoding = tf.concat([outputs[:, 0, :], outputs[:, -1, :]], axis=1)
        outs = self.decoder(encoding)
        return outs
```

我们来构建一个有两个隐藏层（hidden layer）的双向循环神经网络，用它表示单条文本，做情感分析。

```{.python .input #sentiment-analysis-rnn-representing-single-text-with-rnns-2}
embed_size, num_hiddens, num_layers, devices = 100, 100, 2, d2l.try_all_gpus()
net = BiRNN(len(vocab), embed_size, num_hiddens, num_layers)
```

```{.python .input #sentiment-analysis-rnn-representing-single-text-with-rnns-3}
#@tab mxnet
# Per-block init: Gluon 2.0's Xavier rejects 1D weights, and the fused LSTM
# has 1D internal weights. Initialize Xavier on the 2D blocks; let the LSTM
# use its default initializer.
net.embedding.initialize(init.Xavier(), device=devices)
net.encoder.initialize(device=devices)
net.decoder.initialize(init.Xavier(), device=devices)
```

```{.python .input #sentiment-analysis-rnn-representing-single-text-with-rnns-3}
#@tab pytorch
def init_weights(module):
    if type(module) == nn.Linear:
        nn.init.xavier_uniform_(module.weight)
    if type(module) == nn.LSTM:
        for param in module._flat_weights_names:
            if "weight" in param:
                nn.init.xavier_uniform_(module._parameters[param])
net.apply(init_weights);
```

```{.python .input #sentiment-analysis-rnn-representing-single-text-with-rnns-3}
#@tab jax
# NNX modules create their parameters in the constructor.
d2l.check_shape(net(jnp.ones((1, 500), dtype=jnp.int32)), (1, 2))
```

```{.python .input #sentiment-analysis-rnn-representing-single-text-with-rnns-3}
#@tab tensorflow
# Build the model by calling it once on a dummy input
dummy_input = tf.zeros((1, 500), dtype=tf.int32)
net(dummy_input)
```

## 加载预训练词向量（Loading Pretrained Word Vectors）

下面加载词表（vocabulary）中各词元的、预训练的 100 维 GloVe 嵌入（须与 `embed_size` 一致）。

```{.python .input #sentiment-analysis-rnn-loading-pretrained-word-vectors-1}
glove_embedding = d2l.TokenEmbedding('glove.6b.100d')
```

打印词表中全部词元的向量形状。

```{.python .input #sentiment-analysis-rnn-loading-pretrained-word-vectors-2}
embeds = glove_embedding[vocab.idx_to_token]
embeds.shape
```

我们用这些预训练词向量表示评论中的词元，训练（training）过程中不更新这些向量。

```{.python .input #sentiment-analysis-rnn-loading-pretrained-word-vectors-3}
#@tab mxnet
net.embedding.weight.set_data(embeds)
for p in net.embedding.collect_params().values():
    p.grad_req = 'null'
```

```{.python .input #sentiment-analysis-rnn-loading-pretrained-word-vectors-3}
#@tab pytorch
net.embedding.weight.data.copy_(embeds)
net.embedding.weight.requires_grad = False
```

```{.python .input #sentiment-analysis-rnn-loading-pretrained-word-vectors-3}
#@tab jax
# Store the pretrained table as non-trainable NNX data.
net.embedding.embedding = nnx.data(jnp.array(embeds))
```

```{.python .input #sentiment-analysis-rnn-loading-pretrained-word-vectors-3}
#@tab tensorflow
net.embedding.set_weights([np.array(embeds)])
net.embedding.trainable = False
```

## 训练并评价模型（Training and Evaluating the Model）

现在可以训练这个用于情感分析的双向循环神经网络。

```{.python .input #sentiment-analysis-rnn-training-and-evaluating-the-model-1}
#@tab mxnet
# Adam's per-step update is ~lr * normalized_step, so unlike SGD it
# doesn't need a 1/batch_size rescale to match PyTorch's lr=0.01
# under d2l.train_batch_ch13's trainer.step(1).
lr, num_epochs = 0.01, 5
trainer = gluon.Trainer(net.collect_params(), 'adam', {'learning_rate': lr})
loss = gluon.loss.SoftmaxCrossEntropyLoss()
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices)
```

```{.python .input #sentiment-analysis-rnn-training-and-evaluating-the-model-1}
#@tab pytorch
lr, num_epochs = 0.01, 5
trainer = torch.optim.Adam(net.parameters(), lr=lr)
loss = nn.CrossEntropyLoss(reduction="none")
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices)
```

```{.python .input #sentiment-analysis-rnn-training-and-evaluating-the-model-1}
#@tab jax
lr, num_epochs = 0.01, 4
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

@nnx.jit
def eval_step(net, X):
    return net(X)

for epoch in range(num_epochs):
    loss_terms, train_correct_terms, num_train = [], [], 0
    for X, y in train_iter:
        l, logits = train_step(net, optimizer, X, y)
        loss_terms.append(l * len(y))
        train_correct_terms.append((logits.argmax(axis=-1) == y).sum())
        num_train += len(y)
    # Evaluate
    correct_terms, total = [], 0
    for X, y in test_iter:
        logits = eval_step(net, X)
        correct_terms.append((logits.argmax(axis=-1) == y).sum())
        total += len(y)
    loss_sum = float(jnp.stack(loss_terms).sum())
    train_correct = int(jnp.stack(train_correct_terms).sum())
    correct = int(jnp.stack(correct_terms).sum())
    print(f'epoch {epoch + 1}, loss {loss_sum / num_train:.3f}, '
          f'train acc {train_correct / num_train:.3f}, '
          f'test acc {correct / total:.3f}')
```

```{.python .input #sentiment-analysis-rnn-training-and-evaluating-the-model-1}
#@tab tensorflow
lr, num_epochs = 0.01, 5
net.compile(optimizer=keras.optimizers.Adam(lr),
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=['accuracy'])
net.fit(train_iter, validation_data=test_iter, epochs=num_epochs,
        verbose=2)
```

我们定义下面的函数，用训练好的模型 `net` 预测一条文本序列的情感。

```{.python .input #sentiment-analysis-rnn-training-and-evaluating-the-model-2}
#@tab mxnet
#@save
def predict_sentiment(net, vocab, sequence):
    """Predict the sentiment of a text sequence."""
    sequence = mnp.array(vocab[sequence.split()], device=d2l.try_gpu())
    label = mnp.argmax(net(sequence.reshape(1, -1)), axis=1)
    return 'positive' if label == 1 else 'negative'
```

```{.python .input #sentiment-analysis-rnn-training-and-evaluating-the-model-2}
#@tab pytorch
#@save
def predict_sentiment(net, vocab, sequence):
    """Predict the sentiment of a text sequence."""
    sequence = torch.tensor(vocab[sequence.split()], device=d2l.try_gpu())
    label = torch.argmax(net(sequence.reshape(1, -1)), dim=1)
    return 'positive' if label == 1 else 'negative'
```

```{.python .input #sentiment-analysis-rnn-training-and-evaluating-the-model-2}
#@tab jax
#@save
def predict_sentiment(net, vocab, sequence):
    """Predict the sentiment of a text sequence."""
    sequence = jnp.array(vocab[sequence.split()])
    label = jnp.argmax(net(sequence.reshape(1, -1)), axis=1)
    return 'positive' if label == 1 else 'negative'
```

```{.python .input #sentiment-analysis-rnn-training-and-evaluating-the-model-2}
#@tab tensorflow
#@save
def predict_sentiment(net, vocab, sequence):
    """Predict the sentiment of a text sequence."""
    sequence = tf.constant(vocab[sequence.split()], dtype=tf.int32)
    sequence = tf.reshape(sequence, (1, -1))
    label = tf.argmax(net(sequence, training=False), axis=1)
    return 'positive' if int(label[0]) == 1 else 'negative'
```

最后，用训练好的模型预测两个简单句子的情感。

```{.python .input #sentiment-analysis-rnn-training-and-evaluating-the-model-3}
#@tab mxnet, pytorch
predict_sentiment(net, vocab, 'this movie is so great')
```

```{.python .input #sentiment-analysis-rnn-training-and-evaluating-the-model-3}
#@tab jax
predict_sentiment(net, vocab, 'this movie is so great')
```

```{.python .input #sentiment-analysis-rnn-training-and-evaluating-the-model-3}
#@tab tensorflow
predict_sentiment(net, vocab, 'this movie is so great')
```

```{.python .input #sentiment-analysis-rnn-training-and-evaluating-the-model-4}
#@tab mxnet, pytorch
predict_sentiment(net, vocab, 'this movie is so bad')
```

```{.python .input #sentiment-analysis-rnn-training-and-evaluating-the-model-4}
#@tab jax
predict_sentiment(net, vocab, 'this movie is so bad')
```

```{.python .input #sentiment-analysis-rnn-training-and-evaluating-the-model-4}
#@tab tensorflow
predict_sentiment(net, vocab, 'this movie is so bad')
```

## 小结

* 预训练词向量可以表示文本序列中的各个词元。
* 双向循环神经网络可以表示一条文本序列，例如把它在初始时间步和最终时间步的隐藏状态拼接起来。这个单条文本表征可以用全连接层变换成类别。


## 练习

1. 增加轮数（epoch）。训练准确率（accuracy）和测试准确率能提高吗？调整其他超参数（hyperparameter）又如何？
1. 换用更大的预训练词向量，例如 300 维的 GloVe 嵌入。分类准确率会提高吗？
1. `glove_embedding` 对 GloVe 未收录的每个词元都返回零向量（zero vector），而嵌入层是冻结（frozen）的，因此这些词元不会向 LSTM 传递任何信息。统计 `embeds` 中为零的行数，以及训练评论里映射到这些行的词元出现次数所占的比例。列出这样的词元里出现最多的 20 个，并解释 GloVe 为什么没有它们。然后在不改动 `vocab` 的前提下，把每个词表词元变成小写并去掉首尾标点，再据此构建 `embeds`，重新报告这两个数和测试准确率。
1. 用 spaCy 的分词（tokenization）能提高分类准确率吗？需要安装 spaCy（`pip install spacy`），并安装英语包（`python -m spacy download en_core_web_sm`）。代码里先导入 spaCy（`import spacy`），再加载 spaCy 的英语包（`spacy_en = spacy.load('en_core_web_sm')`），最后定义函数 `def tokenizer(text): return [tok.text for tok in spacy_en.tokenizer(text)]`，替换原来的 `tokenizer` 函数。注意 GloVe 和 spaCy 里短语词元（phrase token）的形式不同。例如短语词元 "new york" 在 GloVe 里是 "new-york"，经过 spaCy 分词之后是 "new york"。
1. `BiRNN` 用最上层在第一个时间步和最后一个时间步的输出表示一条评论，而 `load_data_imdb` 把每条评论在末尾填充（padding）到 500 个词元。
    1. 对单层双向 LSTM 和一条 $L < 500$ 个词元的评论，说明 `encoding` 的四块（第一个时间步和最后一个时间步上的前向（forward）状态与后向（backward）状态）各自读过哪些输入位置。哪一块对所有短于 500 个词元的评论都相同？
    1. 本节的两层模型里，第二层读的是第一层的两个方向。解释为什么这时没有任何一块对所有短评论都相同。指出哪些块只能经过 $500 - L$ 步填充才接收到评论的内容。
    1. 修改 `forward`，改用评论的第一个词元和最后一个词元处的输出，而不是最后一个时间步。由最后的非填充位置确定每条评论的长度（在 `load_data_imdb` 里，填充和 `<unk>` 共用下标 0，因此数非零项是不够的），用本节的超参数训练，并把测试准确率与原模型的测试准确率并列报告。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/392)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1424)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1424)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1424)
:end_tab:

<!-- slides -->

::: {.slide title="情感分析的循环神经网络（Sentiment RNN）"}
IMDb 上的情感分类：预训练词向量 → 双向 LSTM → 线性头（linear head）。这是 Transformer 出现之前标准的文本分类做法。

编码器（encoder）从左到右、也从右到左读评论；拼在一起的最终隐藏状态送进一个二分类器（binary classifier）。GloVe 给出一个强的初始化（initialization），LSTM 再把它专门化到情感上。
:::

::: {.slide title="流水线（Pipeline）"}
![GloVe 嵌入 → BiLSTM → 输出分类器。](../img/nlp-map-sa-rnn.svg){width=82%}
:::

::: {.slide title="准备（Setup）"}
@sentiment-analysis-rnn-sentiment-analysis-using-recurrent-neural-networks
@sentiment-analysis-rnn-sentiment-analysis-using-recurrent-neural-networks-2
:::

::: {.slide title="BiRNN 分类器（BiRNN Classifier）"}
类的定义：嵌入 → 双向 LSTM → 拼接第一个和最后一个隐藏状态 → 二分类解码器（decoder）。解码器的输入宽度是 $4h$：两个方向乘以两个端点（endpoint）状态。

@sentiment-analysis-rnn-representing-single-text-with-rnns-1
:::

::: {.slide title="BiRNN 实例（BiRNN Instance）"}
实例化一个 2 层的 BiLSTM，嵌入为 100 维，隐藏单元（hidden unit）为 100。各框架（framework）对循环权重（weight）的初始化不同，但模型的约定是一样的：

@sentiment-analysis-rnn-representing-single-text-with-rnns-2

. . .

@sentiment-analysis-rnn-representing-single-text-with-rnns-3
:::

::: {.slide title="加载预训练的 GloVe（Loading Pretrained GloVe）"}
使用在维基百科（Wikipedia）加 Gigaword 上训练的 100 维 GloVe 向量。用它们初始化嵌入层；可以冻结，也可以微调（fine-tuning）（这里我们**冻结**：不更新预训练的 GloVe 向量）：

@sentiment-analysis-rnn-loading-pretrained-word-vectors-1

. . .

@sentiment-analysis-rnn-loading-pretrained-word-vectors-2

. . .

@sentiment-analysis-rnn-loading-pretrained-word-vectors-3
:::

::: {.slide title="训练（Training）"}
标准的交叉熵（cross-entropy）加 Adam。要看验证准确率（validation accuracy），不要只看训练损失（loss）；如果嵌入和分类器太大，情感模型在 IMDb 上会很快过拟合：

@sentiment-analysis-rnn-training-and-evaluating-the-model-1

. . .

@sentiment-analysis-rnn-training-and-evaluating-the-model-2
:::

::: {.slide title="预测新评论（Predict on New Reviews）"}
最后的检查应当把明显正面和明显负面的合成评论分成不同的类。这不是完整的评价（evaluation），但能抓住流水线里标签（label）或顺序上的错误。

@sentiment-analysis-rnn-training-and-evaluating-the-model-3

. . .

@sentiment-analysis-rnn-training-and-evaluating-the-model-4
:::

::: {.slide title="回顾（Recap）"}
- 叠在 GloVe 上的 BiLSTM：Transformer 出现之前，文本分类的一个强基线（baseline）。
- 预训练嵌入带有通用的词语义；LSTM 专门化到情感上。
- 今天它很容易被微调后的 BERT 超过，但对更广泛的序列到标签（sequence-to-label）任务，它仍是一个干净的模板。
:::
