# 旧版计时库（仅构建，不列入目录）（Legacy Timer Library (build-only, unlisted)）

<!--
本文件没有列入 `_quarto.yml`/`CHAPTER_NUMBERING`，也从不作为笔记本（notebook）来渲染或执行。`make lib`（`tools/build_lib.py`）只扫描它里面的 `#@save` 代码块，`gen_notebooks.py` 则经由 `LIB_ONLY_FILES` 把它排除在外。它收录 `Timer` 的全部四种框架（framework）变体（variant）——文件名早于现在这个 PyTorch/JAX 实现的到来：
  * `%%tab pytorch, jax`（`time.perf_counter`，单元格标识（cell id） `minibatch-sgd-vectorization-and-caches-2`）：在删去该节计时辅助函数的 2026-11 那一轮里，这段代码连同其标识从 `chapter_optimization/sgd.md` 逐字节移到了这里。
  * `%%tab tensorflow, mxnet`（`time.time`，没有单元格标识）：这个类（class）与 `sgd.md` 在 2026-11 之前放在未标注（untagged）单元格里的那个类逐字节相同；只有标签页（tab）那一行是新的。
下面的隐藏节标签（label）保留文档字符串（docstring）中的 "Defined in :numref:`sec_minibatch_sgd`"，使抽取出的 d2l/_blocks 分片（shard）保持不变，每一个使用方（consumer）的新鲜度指纹（freshness fingerprint）也随之保持不变。优化（Optimization）一章没有任何一节提到 `d2l.Timer`（这一章用 `d2l.Benchmark` 计时）；调用它的代码位于图像模型（Image Models）部分、阁楼（Attic）和工具附录（Tools appendix）：
  * `chapter_computer-vision/{image-augmentation,kaggle-cifar10,kaggle-dog,ssd}.md`
  * `chapter_recommender-systems/{mf,autorec,neumf}.md`
  * `chapter_appendix-tools-for-deep-learning/utils.md`（训练（training）辅助函数）

还有两件事要做，都不属于第 9 章这一轮：
  * 文档字符串现在把读者指向一个并不展示这个类的节：`help(d2l.Timer)` 点名 `sec_minibatch_sgd`，却没有任何渲染出来的页面定义 `Timer`。改正这个指向会改变分片，并把上面每一个使用方标成过期（stale），因此要等到全书下一次完整重新执行。到那时，把 pytorch、jax 单元格连同它的标识，搬到一个会渲染出来的位置（`utils.md`，`sec_utils`，训练辅助函数第一次调用它的地方），标成 `pytorch, jax`，且永远不要改成未标注。
  * 上面的使用方去掉各自的 TensorFlow 与 MXNet 标签页之后，就可以删掉 tensorflow/mxnet 单元格。
-->

<!-- 这个节标签不会被渲染（本文件仅构建）。它存在的唯一目的，是让
`build_lib.py` 的 `find_section_label` 写出这些类在原处所带的同一个 "Defined in
:numref:`…`" 文档字符串后缀。 -->
:label:`sec_minibatch_sgd`

```{.python .input}
%%tab tensorflow, mxnet
class Timer:  #@save
    """Record multiple running times."""
    def __init__(self):
        self.times = []
        self.start()

    def start(self):
        """Start the timer."""
        self.tik = time.time()

    def stop(self):
        """Stop the timer and record the time in a list."""
        self.times.append(time.time() - self.tik)
        return self.times[-1]

    def avg(self):
        """Return the average time."""
        return sum(self.times) / len(self.times)

    def sum(self):
        """Return the sum of time."""
        return sum(self.times)

    def cumsum(self):
        """Return the accumulated time."""
        return np.array(self.times).cumsum().tolist()
```

```{.python .input #minibatch-sgd-vectorization-and-caches-2}
%%tab pytorch, jax
class Timer:  #@save
    """Record multiple running times."""
    def __init__(self):
        self.times = []
        self.start()

    def start(self):
        """Start the timer."""
        self.tik = time.perf_counter()

    def stop(self):
        """Stop the timer and record the time in a list."""
        self.times.append(time.perf_counter() - self.tik)
        return self.times[-1]

    def avg(self):
        """Return the average time."""
        return sum(self.times) / len(self.times)

    def sum(self):
        """Return the sum of time."""
        return sum(self.times)

    def cumsum(self):
        """Return the accumulated time."""
        return np.array(self.times).cumsum().tolist()
```
