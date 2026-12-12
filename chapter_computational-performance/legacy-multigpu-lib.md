# 旧版多 GPU 库（仅构建，不列入目录）（Legacy Multi-GPU Library (build-only, unlisted)）

<!--
本文件没有列入 `_quarto.yml`/`CHAPTER_NUMBERING`，也从不作为笔记本（notebook）来渲染或执行。`make lib`（`tools/build_lib.py`）只扫描它里面的 `#@save` 代码块，`gen_notebooks.py` 则经由 `LIB_ONLY_FILES` 把它排除在外。它收录 `split_batch` 和 `resnet18` 的 tensorflow 与 mxnet 变体（variant）。重建之后的 PyTorch/JAX `resnet18` 放在 `multi-gpu-practice.md` 里；PyTorch 和 JAX 已经不再有 `split_batch`（自 2026-11 起，`multiple-gpus.md` 把训练集（training set）留在每一台设备（device）上，改为切分每个小批量（minibatch）的下标），也没有任何 PyTorch/JAX 笔记本用过它。重建后的进阶（Advanced）部分这一章只带 PyTorch 和 JAX 标签页（tab），可图像模型（Image Models）部分里仍然覆盖四种框架（framework）的那些笔记本还在导入这些符号（symbol）：
  * `d2l.split_batch`（mxnet）：`chapter_computer-vision/{image-augmentation,kaggle-cifar10,kaggle-dog}.md`
  * `d2l.resnet18`（tensorflow、mxnet）：`chapter_computer-vision/image-augmentation.md`、`chapter_computer-vision/kaggle-cifar10.md`
  * `d2l.evaluate_accuracy_gpus`（mxnet）：`chapter_computer-vision/{image-augmentation,kaggle-cifar10}.md`
`split_batch` 和 `evaluate_accuracy_gpus` 与它们在 `multiple-gpus.md` / `multiple-gpus-concise.md` 里重建之前的形式逐字节相同。
`resnet18` 后来改过（2026-10，issue #101：茎（stem）上的卷积没有偏置（bias），BatchNorm 的衰减（decay）为 0.9、epsilon 为 1e-5，tensorflow 的茎和头（head）用 He 初始化（He initialization）），因此它的使用方（consumer）需要重新捕获。等到图像模型部分去掉 TensorFlow 和 MXNet 标签页，就可以删掉本文件和这些符号。
-->

<!-- 这些节标签（label）不会被渲染（本文件仅构建，不在
`_quarto.yml`/`CHAPTER_NUMBERING` 里）。它们存在的唯一目的，是让 `build_lib.py` 的
`find_section_label` 重新生成这些 tf/mxnet 代码块在原处所带的同一个 "Defined in :numref:`…`" 文档字符串（docstring）后缀，使抽取出的 d2l/_blocks 分片（shard）——从而还有图像模型部分 tf/mxnet 使用方的新鲜度指纹（freshness fingerprint）——在搬走之后保持逐字节相同。 -->
:label:`sec_multi_gpu`

**`split_batch`（仅 tensorflow、mxnet；PyTorch 和 JAX 没有）。**

```{.python .input}
%%tab mxnet
def split_batch(X, y, devices):  #@save
    """Split `X` and `y` into multiple devices."""
    assert X.shape[0] == y.shape[0]
    return (gluon.utils.split_and_load(X, devices),
            gluon.utils.split_and_load(y, devices))
```

```{.python .input}
%%tab tensorflow
def split_batch(X, y, devices):  #@save
    """Split `X` and `y` into multiple devices."""
    assert X.shape[0] == y.shape[0]
    return (tf.split(X, len(devices)), tf.split(y, len(devices)))
```

:label:`sec_multi_gpu_concise`

**`resnet18`（仅 tensorflow、mxnet；PyTorch/JAX 版本是
`chapter_computational-performance/multi-gpu-practice.md` 里的 `#@save`）。**

```{.python .input}
%%tab mxnet
def resnet18(num_classes):  #@save
    """A slightly modified ResNet-18 model."""
    def resnet_block(num_channels, num_residuals, first_block=False):
        blk = nn.Sequential()
        for i in range(num_residuals):
            if i == 0 and not first_block:
                blk.add(d2l.Residual(
                    num_channels, use_1x1conv=True, strides=2))
            else:
                blk.add(d2l.Residual(num_channels))
        return blk

    net = nn.Sequential()
    # This model uses a smaller convolution kernel, stride, and padding and
    # removes the max-pooling layer. The stem conv has no bias: the batch
    # normalization after it removes it
    net.add(nn.Conv2D(64, kernel_size=3, strides=1, padding=1,
                      use_bias=False),
            nn.BatchNorm(), nn.Activation('relu'))
    net.add(resnet_block(64, 2, first_block=True),
            resnet_block(128, 2),
            resnet_block(256, 2),
            resnet_block(512, 2))
    net.add(nn.GlobalAvgPool2D(), nn.Dense(num_classes))
    return net
```

```{.python .input}
%%tab tensorflow
def resnet18(num_classes, in_channels=1):  #@save
    """A slightly modified ResNet-18 model built with Keras."""
    def resnet_block(num_channels, num_residuals, first_block=False):
        blk = tf.keras.Sequential()
        for i in range(num_residuals):
            if i == 0 and not first_block:
                blk.add(d2l.Residual(num_channels, use_1x1conv=True,
                                     strides=2))
            else:
                blk.add(d2l.Residual(num_channels))
        return blk

    # He initialization, one initializer instance per layer
    he = lambda: tf.keras.initializers.VarianceScaling(
        2.0, 'fan_in', 'untruncated_normal')
    # Small stem conv without bias (the batch normalization after it removes
    # it) and no max-pooling. Running averages decay 0.9 and epsilon is 1e-5
    # (the Keras defaults are 0.99 and 1e-3)
    net = tf.keras.Sequential([
        tf.keras.layers.Conv2D(64, kernel_size=3, strides=1, padding='same',
                               use_bias=False, kernel_initializer=he()),
        tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5),
        tf.keras.layers.Activation('relu'),
        resnet_block(64, 2, first_block=True),
        resnet_block(128, 2),
        resnet_block(256, 2),
        resnet_block(512, 2),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(num_classes, kernel_initializer=he()),
    ])
    return net
```

**`evaluate_accuracy_gpus`（仅 mxnet；第 19 章的 mxnet 笔记本 `image-augmentation.md` 与 `kaggle-cifar10.md` 经由 `d2l.evaluate_accuracy_gpus` 调用的多 GPU 准确率（accuracy）辅助函数；PyTorch、TF、JAX 在行内计算）。**

```{.python .input}
%%tab mxnet
def evaluate_accuracy_gpus(net, data_iter, split_f=d2l.split_batch):  #@save
    """Compute the accuracy for a model on a dataset using multiple GPUs."""
    # Query the list of devices
    devices = list(net.collect_params().values())[0].list_ctx()
    # No. of correct predictions, no. of predictions
    metric = d2l.Accumulator(2)
    for features, labels in data_iter:
        X_shards, y_shards = split_f(features, labels, devices)
        # Run in parallel
        pred_shards = [net(X_shard) for X_shard in X_shards]
        metric.add(sum(float(d2l.accuracy(pred_shard, y_shard)) for
                       pred_shard, y_shard in zip(
                           pred_shards, y_shards)), labels.size)
    return metric[0] / metric[1]
```
