# 预训练 BERT（Pretraining BERT）
:label:`sec_bert-pretraining`

有了 :numref:`sec_bert` 里实现的 BERT 模型，以及 :numref:`sec_bert-dataset` 里由 WikiText-2 数据集生成的预训练样本，本节就在 WikiText-2 数据集上预训练（pretraining）BERT。

```{.python .input #bert-pretraining-setup}
#@tab tensorflow
# Use CUDA's async stream-ordered allocator instead of TF's default BFC pool.
# BFC grows in doubling chunks and never releases, so the spiky backward pass
# over the vocabulary-sized MLM logits leaves ~5 GiB reserved-but-unused; the
# async allocator returns freed blocks, making the footprint track live usage.
# TensorFlow reads the variable when it starts, so this cell runs before the
# imports.
import os
os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'
```

```{.python .input #bert-pretraining-pretraining-bert-1}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #bert-pretraining-pretraining-bert-1}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #bert-pretraining-pretraining-bert-1}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #bert-pretraining-pretraining-bert-1}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #bert-pretraining-pretraining-bert-3}
#@tab tensorflow
from tensorflow import keras
```

首先，把 WikiText-2 数据集加载成小批量（minibatch），其中是掩码语言建模（masked language modeling, MLM）和下一句预测（next sentence prediction, NSP）的预训练样本。批量大小（batch size）是 512，一条 BERT 输入序列（BERT input sequence）的最大长度是 64。注意，在原始的 BERT 模型里，最大长度是 512。

```{.python .input #bert-pretraining-pretraining-bert-2}
#@tab mxnet, pytorch, tensorflow
batch_size, max_len = 512, 64
train_iter, vocab = d2l.load_data_wiki(batch_size, max_len)
```

```{.python .input #bert-pretraining-pretraining-bert-2}
#@tab jax
batch_size, max_len = 512, 64
# In JAX, train_iter is a callable returning a fresh iterator each call.
train_iter, vocab = d2l.load_data_wiki(batch_size, max_len)
```

## 预训练 BERT（Pretraining BERT）

原始的 BERT 有两个不同模型大小的版本 :cite:`Devlin.Chang.Lee.ea.2018`。基础模型（base model）$\textrm{BERT}_{\textrm{BASE}}$ 使用 12 层（Transformer 编码器块），768 个隐藏单元（hidden unit），也就是隐藏层大小（hidden size），以及 12 个自注意力头（self-attention head）。大模型（large model）$\textrm{BERT}_{\textrm{LARGE}}$ 使用 24 层、1024 个隐藏单元和 16 个自注意力头。值得注意的是，前者有 1.1 亿个参数（parameter），后者有 3.4 亿个参数。为了便于演示，我们定义一个小的 BERT，使用 2 层、128 个隐藏单元和 2 个自注意力头。

```{.python .input #bert-pretraining-pretraining-bert-2-1}
#@tab mxnet
net = d2l.BERTModel(len(vocab), num_hiddens=128, ffn_num_hiddens=256,
                    num_heads=2, num_blks=2, dropout=0.2)
devices = d2l.try_all_gpus()
net.initialize(init.Xavier(), device=devices)
loss = gluon.loss.SoftmaxCELoss()
```

```{.python .input #bert-pretraining-pretraining-bert-2-1}
#@tab pytorch
net = d2l.BERTModel(len(vocab), num_hiddens=128, 
                    ffn_num_hiddens=256, num_heads=2, num_blks=2, dropout=0.2)
devices = d2l.try_all_gpus()
# Use reduction='none' so per-token losses can be masked properly below.
loss = nn.CrossEntropyLoss(reduction='none')
```

```{.python .input #bert-pretraining-pretraining-bert-2-1}
#@tab jax
net = d2l.BERTModel(len(vocab), num_hiddens=128,
                    ffn_num_hiddens=256, num_heads=2, num_blks=2, dropout=0.2)
```

```{.python .input #bert-pretraining-pretraining-bert-2-1}
#@tab tensorflow
net = d2l.BERTModel(len(vocab), num_hiddens=128,
                    ffn_num_hiddens=256, num_heads=2, num_blks=2, dropout=0.2)
```

定义训练循环之前，先定义辅助函数 `_get_batch_loss_bert`。给定训练样本的一个分片（shard），这个函数同时计算掩码语言建模和下一句预测这两项任务的损失（loss）。注意，BERT 预训练的最终损失就是掩码语言建模损失与下一句预测损失之和。

```{.python .input #bert-pretraining-pretraining-bert-2-2}
#@tab mxnet
#@save
def _get_batch_loss_bert(net, loss, vocab_size, tokens_X_shards,
                         segments_X_shards, valid_lens_x_shards,
                         pred_positions_X_shards, mlm_weights_X_shards,
                         mlm_Y_shards, nsp_y_shards):
    mlm_ls, nsp_ls, ls = [], [], []
    for (tokens_X_shard, segments_X_shard, valid_lens_x_shard,
         pred_positions_X_shard, mlm_weights_X_shard, mlm_Y_shard,
         nsp_y_shard) in zip(
        tokens_X_shards, segments_X_shards, valid_lens_x_shards,
        pred_positions_X_shards, mlm_weights_X_shards, mlm_Y_shards,
        nsp_y_shards):
        # Forward pass
        _, mlm_Y_hat, nsp_Y_hat = net(
            tokens_X_shard, segments_X_shard, valid_lens_x_shard.reshape(-1),
            pred_positions_X_shard)
        # Compute masked language model loss
        mlm_l = loss(
            mlm_Y_hat.reshape((-1, vocab_size)), mlm_Y_shard.reshape(-1),
            mlm_weights_X_shard.reshape((-1, 1)))
        mlm_l = mlm_l.sum() / (mlm_weights_X_shard.sum() + 1e-8)
        # Compute next sentence prediction loss
        nsp_l = loss(nsp_Y_hat, nsp_y_shard)
        nsp_l = nsp_l.mean()
        mlm_ls.append(mlm_l)
        nsp_ls.append(nsp_l)
        ls.append(mlm_l + nsp_l)
    return mlm_ls, nsp_ls, ls
```

```{.python .input #bert-pretraining-pretraining-bert-2-2}
#@tab pytorch
#@save
def _get_batch_loss_bert(net, loss, vocab_size, tokens_X,
                         segments_X, valid_lens_x,
                         pred_positions_X, mlm_weights_X,
                         mlm_Y, nsp_y):
    # Forward pass
    _, mlm_Y_hat, nsp_Y_hat = net(tokens_X, segments_X,
                                  valid_lens_x.reshape(-1),
                                  pred_positions_X)
    # Compute masked language model loss (mask per-token losses before summing)
    mlm_l = loss(mlm_Y_hat.reshape(-1, vocab_size), mlm_Y.reshape(-1)) *\
    mlm_weights_X.reshape(-1)
    mlm_l = mlm_l.sum() / (mlm_weights_X.sum() + 1e-8)
    # Compute next sentence prediction loss
    nsp_l = loss(nsp_Y_hat, nsp_y).mean()
    l = mlm_l + nsp_l
    return mlm_l, nsp_l, l
```

```{.python .input #bert-pretraining-pretraining-bert-2-2}
#@tab jax
#@save
def _get_batch_loss_bert(net, vocab_size, tokens_X,
                         segments_X, valid_lens_x,
                         pred_positions_X, mlm_weights_X,
                         mlm_Y, nsp_y):
    # Forward pass
    _, mlm_Y_hat, nsp_Y_hat = net(tokens_X, segments_X,
                                  valid_lens_x.reshape(-1),
                                  pred_positions_X)
    # Compute masked language model loss
    mlm_l = optax.softmax_cross_entropy_with_integer_labels(
        mlm_Y_hat.reshape(-1, vocab_size), mlm_Y.reshape(-1))
    mlm_l = (mlm_l * mlm_weights_X.reshape(-1)).sum() / (
        mlm_weights_X.sum() + 1e-8)
    # Compute next sentence prediction loss
    nsp_l = optax.softmax_cross_entropy_with_integer_labels(
        nsp_Y_hat, nsp_y).mean()
    l = mlm_l + nsp_l
    return l, (mlm_l, nsp_l)
```

```{.python .input #bert-pretraining-pretraining-bert-2-2}
#@tab tensorflow
#@save
# Construct loss functions once at module scope; re-instantiating per batch
# is wasteful.
_mlm_loss_fn = keras.losses.SparseCategoricalCrossentropy(
    from_logits=True, reduction='none')
_nsp_loss_fn = keras.losses.SparseCategoricalCrossentropy(
    from_logits=True, reduction='none')

#@save
def _get_batch_loss_bert(net, vocab_size, tokens_X, segments_X,
                         valid_lens_x, pred_positions_X, mlm_weights_X,
                         mlm_Y, nsp_y, training=True):
    # Forward pass
    _, mlm_Y_hat, nsp_Y_hat = net(
        tokens_X, segments_X, tf.cast(tf.reshape(valid_lens_x, [-1]),
                                      dtype=tf.float32),
        pred_positions_X, training=training)
    # Compute masked language model loss (mask per-token losses before summing)
    mlm_l = _mlm_loss_fn(tf.reshape(mlm_Y, [-1]),
                         tf.reshape(mlm_Y_hat, [-1, vocab_size]))
    mlm_l = tf.reduce_sum(mlm_l * tf.reshape(mlm_weights_X, [-1])) / (
        tf.reduce_sum(mlm_weights_X) + 1e-8)
    # Compute next sentence prediction loss
    nsp_l = tf.reduce_mean(_nsp_loss_fn(tf.cast(nsp_y, tf.int32), nsp_Y_hat))
    l = mlm_l + nsp_l
    return mlm_l, nsp_l, l
```

调用上面这两个辅助函数，下面的函数 `train_bert` 规定了在 WikiText-2 数据集（`train_iter`）上预训练 BERT（`net`）的过程。训练 BERT 可能很久。下面这个函数的输入 `num_steps` 指定的是训练的迭代步数，而不是像 `train_ch13` 函数（见 :numref:`sec_image_augmentation`）那样指定训练的轮数（epoch）。

```{.python .input #bert-pretraining-pretraining-bert-2-3}
#@tab mxnet
def train_bert(train_iter, net, loss, vocab_size, devices, num_steps):
    trainer = gluon.Trainer(net.collect_params(), 'adam',
                            {'learning_rate': 1e-4})
    step, timer = 0, d2l.Timer()
    animator = d2l.Animator(xlabel='step', ylabel='loss',
                            xlim=[1, num_steps], legend=['mlm', 'nsp'])
    # Sum of masked language modeling losses, sum of next sentence prediction
    # losses, no. of sentence pairs, count
    metric = d2l.Accumulator(4)
    num_steps_reached = False
    while step < num_steps and not num_steps_reached:
        for batch in train_iter:
            (tokens_X_shards, segments_X_shards, valid_lens_x_shards,
             pred_positions_X_shards, mlm_weights_X_shards,
             mlm_Y_shards, nsp_y_shards) = [gluon.utils.split_and_load(
                elem, devices, even_split=False) for elem in batch]
            timer.start()
            with autograd.record():
                mlm_ls, nsp_ls, ls = _get_batch_loss_bert(
                    net, loss, vocab_size, tokens_X_shards, segments_X_shards,
                    valid_lens_x_shards, pred_positions_X_shards,
                    mlm_weights_X_shards, mlm_Y_shards, nsp_y_shards)
            for l in ls:
                l.backward()
            trainer.step(1)
            # Accumulate without forcing a GPU->CPU sync per step; the
            # animator's metric read below is the only sync point.
            mlm_l_sum = sum(mlm_ls)
            nsp_l_sum = sum(nsp_ls)
            metric.add(mlm_l_sum / len(mlm_ls), nsp_l_sum / len(nsp_ls),
                       batch[0].shape[0], 1)
            timer.stop()
            animator.add(step + 1,
                         (metric[0] / metric[3], metric[1] / metric[3]))
            step += 1
            if step == num_steps:
                num_steps_reached = True
                break

    print(f'MLM loss {metric[0] / metric[3]:.3f}, '
          f'NSP loss {metric[1] / metric[3]:.3f}')
    print(f'{metric[2] / timer.sum():.1f} sentence pairs/sec on '
          f'{str(devices)}')
```

```{.python .input #bert-pretraining-pretraining-bert-2-3}
#@tab pytorch
def train_bert(train_iter, net, loss, vocab_size, devices, num_steps):
    net(*next(iter(train_iter))[:4])
    net = nn.DataParallel(net, device_ids=devices).to(devices[0])
    trainer = torch.optim.Adam(net.parameters(), lr=1e-4)
    step, timer = 0, d2l.Timer()
    animator = d2l.Animator(xlabel='step', ylabel='loss',
                            xlim=[1, num_steps], legend=['mlm', 'nsp'])
    # Sum of masked language modeling losses, sum of next sentence prediction
    # losses, no. of sentence pairs, count
    metric = d2l.Accumulator(4)
    num_steps_reached = False
    while step < num_steps and not num_steps_reached:
        for tokens_X, segments_X, valid_lens_x, pred_positions_X,\
            mlm_weights_X, mlm_Y, nsp_y in train_iter:
            tokens_X = tokens_X.to(devices[0])
            segments_X = segments_X.to(devices[0])
            valid_lens_x = valid_lens_x.to(devices[0])
            pred_positions_X = pred_positions_X.to(devices[0])
            mlm_weights_X = mlm_weights_X.to(devices[0])
            mlm_Y, nsp_y = mlm_Y.to(devices[0]), nsp_y.to(devices[0])
            trainer.zero_grad()
            timer.start()
            mlm_l, nsp_l, l = _get_batch_loss_bert(
                net, loss, vocab_size, tokens_X, segments_X, valid_lens_x,
                pred_positions_X, mlm_weights_X, mlm_Y, nsp_y)
            l.backward()
            trainer.step()
            metric.add(mlm_l, nsp_l, tokens_X.shape[0], 1)
            timer.stop()
            animator.add(step + 1,
                         (metric[0] / metric[3], metric[1] / metric[3]))
            step += 1
            if step == num_steps:
                num_steps_reached = True
                break

    print(f'MLM loss {metric[0] / metric[3]:.3f}, '
          f'NSP loss {metric[1] / metric[3]:.3f}')
    print(f'{metric[2] / timer.sum():.1f} sentence pairs/sec on '
          f'{str(devices)}')
```

```{.python .input #bert-pretraining-pretraining-bert-2-3}
#@tab jax
def train_bert(train_iter, net, vocab_size, num_steps):
    optimizer = nnx.Optimizer(net, optax.adam(learning_rate=1e-4),
                              wrt=nnx.Param)

    @nnx.jit
    def train_step(net, optimizer, batch):
        def loss_fn(model):
            return _get_batch_loss_bert(model, vocab_size, *batch)
        (l, (mlm_l, nsp_l)), grads = nnx.value_and_grad(
            loss_fn, has_aux=True)(net)
        optimizer.update(net, grads)
        return l, mlm_l, nsp_l

    step, timer = 0, d2l.Timer()
    animator = d2l.Animator(xlabel='step', ylabel='loss',
                            xlim=[1, num_steps], legend=['mlm', 'nsp'])
    # Sum of masked language modeling losses, sum of next sentence prediction
    # losses, no. of sentence pairs, count
    metric = d2l.Accumulator(4)
    num_steps_reached = False
    while step < num_steps and not num_steps_reached:
        # train_iter is a callable: invoke it each epoch for a fresh iterator.
        for (tokens_X, segments_X, valid_lens_x, pred_positions_X,
            mlm_weights_X, mlm_Y, nsp_y) in train_iter():
            timer.start()
            batch = (tokens_X, segments_X, valid_lens_x, pred_positions_X,
                     mlm_weights_X, mlm_Y, nsp_y)
            _, mlm_l, nsp_l = train_step(net, optimizer, batch)
            metric.add(float(mlm_l), float(nsp_l), tokens_X.shape[0], 1)
            timer.stop()
            animator.add(step + 1,
                         (metric[0] / metric[3], metric[1] / metric[3]))
            step += 1
            if step == num_steps:
                num_steps_reached = True
                break

    print(f'MLM loss {metric[0] / metric[3]:.3f}, '
          f'NSP loss {metric[1] / metric[3]:.3f}')
    # The first step also compiles `train_step`; time only the later steps
    print(f'{tokens_X.shape[0] * (step - 1) / sum(timer.times[1:]):.1f} '
          f'sentence pairs/sec on {str(jax.devices())}')
    return net
```

```{.python .input #bert-pretraining-pretraining-bert-2-3}
#@tab tensorflow
def train_bert(train_iter, net, vocab_size, devices, num_steps, num_micro=2):
    optimizer = keras.optimizers.Adam(learning_rate=1e-4)
    step, timer = 0, d2l.Timer()
    animator = d2l.Animator(xlabel='step', ylabel='loss',
                            xlim=[1, num_steps], legend=['mlm', 'nsp'])
    # Sum of masked language modeling losses, sum of next sentence prediction
    # losses, no. of sentence pairs, count
    metric = d2l.Accumulator(4)
    num_steps_reached = False
    while step < num_steps and not num_steps_reached:
        for batch in train_iter:
            timer.start()
            # TF's eager autodiff holds the whole batch's vocabulary-sized MLM
            # activations and gradients live at once, which is why this step is
            # ~5x heavier here than in the other frameworks. Split the batch
            # into `num_micro` micro-batches and accumulate their averaged
            # gradients: mathematically the same update, but the peak MLM
            # tensors shrink to 1/num_micro of a full batch's.
            splits = [tf.split(t, num_micro, axis=0) for t in batch]
            accum, mlm_sum, nsp_sum = None, 0., 0.
            for j in range(num_micro):
                (tokens_X, segments_X, valid_lens_x, pred_positions_X,
                 mlm_weights_X, mlm_Y, nsp_y) = [s[j] for s in splits]
                with tf.GradientTape() as tape:
                    mlm_l, nsp_l, l = _get_batch_loss_bert(
                        net, vocab_size, tokens_X, segments_X, valid_lens_x,
                        pred_positions_X, mlm_weights_X, mlm_Y, nsp_y,
                        training=True)
                    l = l / num_micro
                grads = tape.gradient(l, net.trainable_variables)
                # Embedding grads come back as IndexedSlices; densify so they
                # accumulate (dense (vocab_size, num_hiddens) is small).
                grads = [tf.convert_to_tensor(g) for g in grads]
                accum = grads if accum is None else [
                    a + g for a, g in zip(accum, grads)]
                mlm_sum += float(mlm_l) / num_micro
                nsp_sum += float(nsp_l) / num_micro
            optimizer.apply_gradients(zip(accum, net.trainable_variables))
            metric.add(mlm_sum, nsp_sum, batch[0].shape[0], 1)
            timer.stop()
            animator.add(step + 1,
                         (metric[0] / metric[3], metric[1] / metric[3]))
            step += 1
            if step == num_steps:
                num_steps_reached = True
                break

    print(f'MLM loss {metric[0] / metric[3]:.3f}, '
          f'NSP loss {metric[1] / metric[3]:.3f}')
    print(f'{metric[2] / timer.sum():.1f} sentence pairs/sec on '
          f'{len(devices)} devices')
```

可以画出 BERT 预训练期间的掩码语言建模损失和下一句预测损失。下面这 50 步只是一次冒烟测试（smoke test），用来检验训练循环能不能跑通；它故意设得很短，既得不出一个收敛的 BERT 模型，也得不出有意义的下游（downstream）表示。

```{.python .input #bert-pretraining-pretraining-bert-2-4}
#@tab mxnet
train_bert(train_iter, net, loss, len(vocab), devices, 50)
```

```{.python .input #bert-pretraining-pretraining-bert-2-4}
#@tab pytorch
train_bert(train_iter, net, loss, len(vocab), devices, 50)
```

```{.python .input #bert-pretraining-pretraining-bert-2-4}
#@tab jax
net = train_bert(train_iter, net, len(vocab), 50)
```

```{.python .input #bert-pretraining-pretraining-bert-2-4}
#@tab tensorflow
devices = d2l.try_all_gpus()
train_bert(train_iter, net, len(vocab), devices, 50)
```

## 用 BERT 表示文本（Representing Text with BERT）

预训练 BERT 之后，可以用它来表示单段文本、文本对，或其中的任意词元（token）。下面的函数返回 `tokens_a` 和 `tokens_b` 中全部词元的 BERT（`net`）表示。

```{.python .input #bert-pretraining-representing-text-with-bert-1}
#@tab mxnet
def get_bert_encoding(net, tokens_a, tokens_b=None):
    tokens, segments = d2l.get_tokens_and_segments(tokens_a, tokens_b)
    token_ids = mnp.expand_dims(mnp.array(vocab[tokens], device=devices[0]),
                               axis=0)
    segments = mnp.expand_dims(mnp.array(segments, device=devices[0]), axis=0)
    valid_len = mnp.expand_dims(mnp.array(len(tokens), device=devices[0]), axis=0)
    encoded_X, _, _ = net(token_ids, segments, valid_len)
    return encoded_X
```

```{.python .input #bert-pretraining-representing-text-with-bert-1}
#@tab pytorch
def get_bert_encoding(net, tokens_a, tokens_b=None):
    tokens, segments = d2l.get_tokens_and_segments(tokens_a, tokens_b)
    token_ids = torch.tensor(vocab[tokens], device=devices[0]).unsqueeze(0)
    segments = torch.tensor(segments, device=devices[0]).unsqueeze(0)
    valid_len = torch.tensor(len(tokens), device=devices[0]).unsqueeze(0)
    encoded_X, _, _ = net(token_ids, segments, valid_len)
    return encoded_X
```

```{.python .input #bert-pretraining-representing-text-with-bert-1}
#@tab jax
def get_bert_encoding(net, tokens_a, tokens_b=None):
    tokens, segments = d2l.get_tokens_and_segments(tokens_a, tokens_b)
    token_ids = jnp.array(vocab[tokens], dtype=jnp.int32)[None, :]
    segments = jnp.array(segments, dtype=jnp.int32)[None, :]
    valid_len = jnp.array([len(tokens)], dtype=jnp.float32)
    encoded_X, _, _ = nnx.view(net, deterministic=True)(
        token_ids, segments, valid_len)
    return encoded_X
```

```{.python .input #bert-pretraining-representing-text-with-bert-1}
#@tab tensorflow
def get_bert_encoding(net, tokens_a, tokens_b=None):
    tokens, segments = d2l.get_tokens_and_segments(tokens_a, tokens_b)
    token_ids = tf.expand_dims(
        tf.constant(vocab[tokens], dtype=tf.int32), axis=0)
    segments = tf.expand_dims(
        tf.constant(segments, dtype=tf.int32), axis=0)
    valid_len = tf.constant([len(tokens)], dtype=tf.float32)
    encoded_X, _, _ = net(token_ids, segments, valid_len, training=False)
    return encoded_X
```

考虑句子 "a crane is flying"。回想 :numref:`subsec_bert_input_rep` 里讨论的 BERT 输入表示。插入特殊词元 “&lt;cls&gt;”（用于分类）和 “&lt;sep&gt;”（用于分隔）之后，BERT 输入序列的长度是 6。由于 “&lt;cls&gt;” 词元的索引是 0，`encoded_text[:, 0, :]` 就是整个输入句子的 BERT 表示。为了考察一词多义（polysemy）的词元 "crane"，我们也打印出这个词元的 BERT 表示的前三个元素。

```{.python .input #bert-pretraining-representing-text-with-bert-2}
#@tab mxnet, pytorch
tokens_a = ['a', 'crane', 'is', 'flying']
encoded_text = get_bert_encoding(net, tokens_a)
# Tokens: '<cls>', 'a', 'crane', 'is', 'flying', '<sep>'
encoded_text_cls = encoded_text[:, 0, :]
encoded_text_crane = encoded_text[:, 2, :]
encoded_text.shape, encoded_text_cls.shape, encoded_text_crane[0][:3]
```

```{.python .input #bert-pretraining-representing-text-with-bert-2}
#@tab jax
tokens_a = ['a', 'crane', 'is', 'flying']
encoded_text = get_bert_encoding(net, tokens_a)
# Tokens: '<cls>', 'a', 'crane', 'is', 'flying', '<sep>'
encoded_text_cls = encoded_text[:, 0, :]
encoded_text_crane = encoded_text[:, 2, :]
encoded_text.shape, encoded_text_cls.shape, encoded_text_crane[0][:3]
```

```{.python .input #bert-pretraining-representing-text-with-bert-2}
#@tab tensorflow
tokens_a = ['a', 'crane', 'is', 'flying']
encoded_text = get_bert_encoding(net, tokens_a)
# Tokens: '<cls>', 'a', 'crane', 'is', 'flying', '<sep>'
encoded_text_cls = encoded_text[:, 0, :]
encoded_text_crane = encoded_text[:, 2, :]
(encoded_text.shape, encoded_text_cls.shape,
 encoded_text_crane[0][:3].numpy())
```

现在考虑句对（sentence pair）"a crane driver came" 和 "he just left"。类似地，`encoded_pair[:, 0, :]` 是预训练 BERT 对整个句对的编码结果。注意，一词多义的词元 "crane" 的前三个元素，与上下文不同时的那三个元素并不相同。这支持了 BERT 的表示是对上下文敏感（context-sensitive）的。

```{.python .input #bert-pretraining-representing-text-with-bert-3}
#@tab mxnet, pytorch
tokens_a, tokens_b = ['a', 'crane', 'driver', 'came'], ['he', 'just', 'left']
encoded_pair = get_bert_encoding(net, tokens_a, tokens_b)
# Tokens: '<cls>', 'a', 'crane', 'driver', 'came', '<sep>', 'he', 'just',
# 'left', '<sep>'
encoded_pair_cls = encoded_pair[:, 0, :]
encoded_pair_crane = encoded_pair[:, 2, :]
encoded_pair.shape, encoded_pair_cls.shape, encoded_pair_crane[0][:3]
```

```{.python .input #bert-pretraining-representing-text-with-bert-3}
#@tab jax
tokens_a, tokens_b = ['a', 'crane', 'driver', 'came'], ['he', 'just', 'left']
encoded_pair = get_bert_encoding(net, tokens_a, tokens_b)
# Tokens: '<cls>', 'a', 'crane', 'driver', 'came', '<sep>', 'he', 'just',
# 'left', '<sep>'
encoded_pair_cls = encoded_pair[:, 0, :]
encoded_pair_crane = encoded_pair[:, 2, :]
encoded_pair.shape, encoded_pair_cls.shape, encoded_pair_crane[0][:3]
```

```{.python .input #bert-pretraining-representing-text-with-bert-3}
#@tab tensorflow
tokens_a, tokens_b = ['a', 'crane', 'driver', 'came'], ['he', 'just', 'left']
encoded_pair = get_bert_encoding(net, tokens_a, tokens_b)
# Tokens: '<cls>', 'a', 'crane', 'driver', 'came', '<sep>', 'he', 'just',
# 'left', '<sep>'
encoded_pair_cls = encoded_pair[:, 0, :]
encoded_pair_crane = encoded_pair[:, 2, :]
(encoded_pair.shape, encoded_pair_cls.shape,
 encoded_pair_crane[0][:3].numpy())
```

在 :numref:`chap_nlp_app` 里，我们将为下游的自然语言处理（natural language processing）应用微调（fine-tuning）一个预训练的 BERT 模型。

## 小结

原始的 BERT 有两个版本，基础模型有 1.1 亿个参数，大模型有 3.4 亿个参数。预训练 BERT 之后，可以用它来表示单段文本、文本对，或其中的任意词元。在实验里，同一个词元在上下文不同时，BERT 表示也不相同。这支持了 BERT 的表示是对上下文敏感的。

## 练习

1. 在实验里可以看到，掩码语言建模的损失显著高于下一句预测的损失。为什么？
1. 把一条 BERT 输入序列的最大长度设为 512（与原始 BERT 模型相同）。使用原始 BERT 模型的配置，例如 $\textrm{BERT}_{\textrm{LARGE}}$。运行本节时会遇到错误吗？为什么？
1. 正文给出 $\textrm{BERT}_{\textrm{BASE}}$ 有 1.1 亿个参数，$\textrm{BERT}_{\textrm{LARGE}}$ 有 3.4 亿个参数。
    1. 把 `BERTEncoder` 的参数个数写成词表大小 $V$、隐藏层大小 $H$、逐位置前馈网络（positionwise feed-forward network）的隐藏层大小 $F$、块数 $L$ 和 `max_len` 的函数。注意，它的注意力投影（projection）带有偏置（bias）。
    1. 对两个模型都取 $V = 30000$、`max_len` = 512 和 $F = 4H$，计算这个函数，并与正文给出的数字比较。
    1. 用代码数一数本节 `net` 的参数。词元嵌入（embedding）里占多大比例，`MaskLM` 的输出层里又占多大比例？若把 `MaskLM` 的输出权重与词元嵌入做权重绑定（weight tying），能省下多少参数？
1. 本节比较了 "crane" 在两种上下文里的编码的前三个元素，并得出 BERT 的表示对上下文敏感。
    1. 用 `get_bert_encoding` 把 "a crane is flying" 编码两次，并比较 "crane" 的两种编码。若它们不同，找出原因并改掉。
    1. 用与 `net` 相同的超参数（hyperparameter），构造一个重新初始化的 `BERTModel`。对两个模型，分别计算 "crane" 在本节两种上下文里的编码之间的余弦相似度（cosine similarity）。
    1. 本节的比较说明了预训练的哪一点，又没有说明哪一点？为 "crane" 的每个意思各设计几个句子，用来检验预训练是否使编码依赖于意思；在 `net` 上运行，并报告结果。
1. `_WikiTextDataset` 在构建数据集时为每个样本抽一次被掩盖的位置，因此数据每过一遍，掩码都相同。
    1. 本节这 50 步的运行，把数据集过了几遍？每次加载样本时重新抽掩码，会改变它的结果吗？
    1. 实现这种动态掩码（dynamic masking） :cite:`Liu.Ott.Goyal.ea.2019`：在 `__getitem__` 里调用 `_get_mlm_data_from_tokens`。用静态掩码和动态掩码各训练一次，大约把数据过十遍。对每个模型，报告训练结束时的掩码语言建模损失，以及在同样的 5000 个样本上、用新抽的掩码计算的损失。
    1. 解释这四个数之间的差别。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/390)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1497)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1497)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1497)
:end_tab:

<!-- slides -->

::: {.slide title="预训练 BERT（Pretraining BERT）"}
有了模型（上一组幻灯片）和数据（再上一组），终于可以端到端（end-to-end）地预训练一个小的 BERT。这一组幻灯片的规模很小：2 层、128 维的隐藏层、2 个头。只要改配置（config），同一套做法就能放大到 BERT-Base（12 层、768 维、12 个头）和 BERT-Large。
:::

::: {.slide title="加载预训练数据（Load pretraining data）"}
每个批量提供词元、片段编号、有效长度、被掩盖的位置与标签、掩码语言建模的权重，以及 NSP 标签：

@bert-pretraining-pretraining-bert-1
:::

::: {.slide title="小型 BERT 的配置（Tiny BERT config）"}
这个笔记本故意用一个很小的编码器，好让完整的预训练循环在课堂上就能跑：

@bert-pretraining-pretraining-bert-2
:::

::: {.slide title="训练器的设置（Trainer setup）"}
为这个小型 BERT 初始化优化器（optimizer）和训练器（trainer）。放大到 BERT-Base 时，要改的只是数据规模、模型的宽度与深度，以及计算预算（compute budget）：

@bert-pretraining-pretraining-bert-2-1
:::

::: {.slide title="合在一起的损失（Combined loss）"}
两个头，一项合在一起的损失：

$$\mathcal{L} = \mathcal{L}_\text{MLM} + \mathcal{L}_\text{NSP}.$$

掩码语言建模的交叉熵（cross-entropy）在被掩盖的位置上取平均；下一句预测则是 `<cls>` 头上的二元交叉熵（binary cross-entropy）：

@bert-pretraining-pretraining-bert-2-2
:::

::: {.slide title="训练循环（Training loop）"}
Adam 使用固定的学习率（learning rate）。这 50 步是一次冒烟测试：掩码语言建模的损失下降得很慢，下一句预测的损失停在 $\ln 2 \approx 0.69$ 附近，对一个二分类标签来说，这正是碰运气的水平。掩码语言建模的损失高于下一句预测，因为它预测的是一个大词表（vocabulary），而不是一个二分类标签：

@bert-pretraining-pretraining-bert-2-3

. . .

@bert-pretraining-pretraining-bert-2-4
:::

::: {.slide title="使用训练好的编码器（Using the trained encoder）"}
预训练之后，编码器才是*有用*的那一部分：它把词元序列变成随上下文变化的表示。对大多数下游任务，预训练用的那些头可以丢掉：

@bert-pretraining-representing-text-with-bert-1
:::

::: {.slide title="单个句子（Single sentence）"}
"a crane is flying" 得到 6 个隐藏向量（每个词元一个，包括 `<cls>` 和 `<sep>`）。每一个都*随上下文变化*："crane" 的表示依赖于它的邻居：

@bert-pretraining-representing-text-with-bert-2
:::

::: {.slide title="句对（Sentence pair）"}
"a crane driver came" 与 "he just left"。同一个编码器，输入分成两个片段，片段编号在同一条序列里把两半区分开：

@bert-pretraining-representing-text-with-bert-3
:::

::: {.slide title="回顾（Recap）"}
- BERT 的预训练就是两项损失（掩码语言建模与下一句预测），在编码器和各个头上端到端地优化。
- 预训练的产出，是一个*随上下文变化*的词元编码器。
- 下游任务的做法是：加载编码器的权重（weight），接上一个小的头，再微调。下一章对情感分类（sentiment classification）、自然语言推断（natural language inference, NLI）和 SQuAD 式的问答，做的正是这件事。
:::
