# 继续预训练与中期训练（Continued Pretraining and Mid-Training）
:label:`sec_lm_continued_pretraining`

我们一直把一次运行的最后一个检查点（checkpoint）当作一个完毕的模型。:numref:`sec_lm_reference_model` 的运行在 6,000 步之后停下，学习率（learning rate）为零，而 :numref:`sec_lm_low_precision` 改动了这样一类运行的算术，没有碰它的形状。一个发布的模型很少是它自己训练的终点。在网络文本上训练了基座模型（base model）的人，希望它更擅长数学，或能读一种网络上很少有的语言，或在回答之前先把问题做一遍。没有人为此从零再训练一个月。人们加载检查点，用同样的损失（loss）和同样的循环，在另一条文本流（stream）上继续训练。这就是*继续预训练*（continued pretraining），一种已经帮助编码器（encoder）应对新领域任务的做法 :cite:`Gururangan.Marasovic.Swayamdipta.ea.2020`。

随之而来的担忧，与用梯度下降（gradient descent）训练网络一样古老。1989 年，McCloskey 和 Cohen 教一个小网络做加一的和，从 1 + 1 到 9 + 1，然后教加二的和。在加二上过几遍之后，网络已经丢掉了加一的大部分 :cite:`McCloskey.Cohen.1989`。一个有六亿个权重（weight）的语言模型（language model）不是那个网络，但它的处境相同：新文本的梯度（gradient）里没有一项记得旧文本。一个新领域在模型所知道的东西上付出什么代价，对此又能做什么？

有两项决定是我们的。第一项是学习率。一个完毕的模型停在速率为零把它留下的地方，它的优化器（optimizer）状态已经不在，因此调度（schedule）必须重新开始。第二项是数据，本节的想法就在这里。一个模型忘掉多少，较少取决于它走了多远，而较多取决于它朝哪些方向走，而新流里一份旧文本的份额，称为*回放*（replay），正是告诉优化器哪些方向代价高的东西。我们对一个有两个权重的模型把这一点算清楚，并在一个发布模型的四次继续运行上检验它。然后我们看同一操作的全规模版本，在一套生产配方的各个阶段里，其中间检查点是公开的。在指令和奖励（reward）上训练，跟在这类阶段之后，是 :numref:`chap_lm_finetuning` 的主题。这里的损失自始至终是整篇文档上的下一词元（token）预测。

```{.python .input #continued-pretraining-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #continued-pretraining-imports-extra}
%%tab pytorch
import pandas as pd
```

让我们在研究它之前先看一次这个效应。基座模型是 Qwen3-0.6B-Base，:numref:`sec_lm_hf_models` 加载过它，:numref:`sec_lm_eval_suites` 评测过它。新领域是*推理轨迹*（reasoning traces）。一条轨迹是一个问题，后面跟着一个更大模型的长篇边想边说的解答，写成聊天标记之间的一段对话，即打开和关闭每一轮的字符串 `<|im_start|>` 和 `<|im_end|>`（:numref:`subsec_lm_templates`）。单元格读取本节某次运行的一次早期评测，距其开始 15 步、390 万个词元。它打印该运行尚未训练过的轨迹上的损失、通用网络文本上的损失，以及一套六个多项选择任务上的平均准确率（accuracy），与 :numref:`sec_lm_reference_model` 的那套类似。输出把这次运行称为实验臂（arm）A。与那一节一样，一个实验臂是一次实验所比较的运行之一。

```{.python .input #continued-pretraining-opening}
%%tab pytorch
runs = d2l.cpt_qwen_runs()
look = runs.logs.set_index(['arm', 'step']).reindex([('base', 0), ('A', 15)])
suite = d2l.suite_mean(runs.items).reindex([('base', 0), ('A', 15)])
trace, web = look['domain_loss'].to_numpy(), look['general_loss'].to_numpy()
print(f'after {look["tokens"].iloc[1] / 1e6:.1f}M trace tokens (arm A): '
      f'held-out trace loss {trace[0]:.2f} → {trace[1]:.2f} nats/token')
print(f'general web text: {web[0]:.2f} → {web[1]:.2f}')
print(f'suite ({len(d2l.CPT_TASKS)} tasks, mean accuracy): '
      f'{100 * suite.iloc[0]:.1f}% → {100 * suite.iloc[1]:.1f}%')
```

十五步就够了。该模型在数十万亿个词元上预训练过 :cite:`Yang.Li.Yang.ea.2025`，而大约那一数量的一千万分之一，就把它在轨迹上的损失降低了每个词元 0.17 奈特（nat），并把它在网络文本上的损失抬高了 0.14。六个任务没有注意到。这就是将贯穿本节的三项观察：新领域学得快，旧文本上的损失立刻上升，而一套多项选择任务是一件太粗的仪器，看不见这份损害。

## 重新预热一个完毕的模型（Re-Warming a Finished Model）

一个完毕的模型以什么状态到达我们？它的权重停在最后一步留下的地方。它的学习率已经衰减到零，或接近零。而 AdamW 的两个运行平均，即每一步都从中算出的矩（:numref:`sec_adamw`），不是一次发布的一部分：Qwen3 的文件持有权重，没有优化器状态。因此一次继续运行开始时，优化器什么都不知道，学习率必须从零升上来。两者各自对旧数据上的损失有一个后果，并且两者都与新领域无关。

第一个是冷的优化器。在它的第一步，Adam 把单个梯度除以它自己的幅度，使得每一个权重都朝一个批量（batch）所建议的方向移动完整的学习率（:numref:`subsec_scheduler-warmup`）。在参考运行的平稳阶段，典型的移动不到速率的四分之一（:numref:`sec_lm_reference_model`）。在训练开始时，这么大的第一步扰动的是一个随机初始化，它没有什么可失去的。这里它扰动的是一个训练过的模型。几步预热（warmup）把最初的移动保持得很小，直到那些平均持有不止一个批量。

第二个是速率本身。在恒定学习率 $\eta$ 下，权重并不在一个极小值里安定下来。它们在它周围涨落，而 :numref:`sec_sgd` 表明，对二次损失上的 SGD，涨落把期望损失抬到极小值 $\ell^*$ 之上，抬高的量与速率成正比，

$$\mathbb{E}[\ell] - \ell^* \approx \frac{\eta\,\textrm{tr}\,\boldsymbol{\Sigma}}{4b},$$

其中 $\boldsymbol{\Sigma}$ 是单个例子的梯度的协方差，$b$ 是批量大小。一次运行末尾的衰减去掉这份超额，而再次抬高速率又把它带回来。公式不会给我们 AdamW 在 Transformer 上的数字，但它做出一项我们可以检验的预言：在一次继续运行的早期，*旧*数据上的损失上升，并且在更高的峰值速率下上升得更多。我们把这次上升称为*重新预热隆起*（re-warm bump）。

抬高速率再把它衰减回去，仍然是人们所做的，已发表的经验支持它。重新预热先把旧数据和新数据上的损失都抬高，并在更长的运行里改善新数据上的结果 :cite:`Gupta.Therien.Ibrahim.ea.2023`。在更大的规模上，重新预热、重新衰减和回放合在一起，与在全部数据上从零再训练一次相当 :cite:`Ibrahim.Therien.Gupta.ea.2024`。我们的运行使用 10 步预热，以及衰减到峰值十分之一的余弦衰减。

有一条绕开这两个后果的路，并且它必须事先计划。一次带有恒定阶段的运行可以在那里保存它的完整状态，权重和矩，而一次衰减可以在任何更晚的时刻从这样一个状态开始（:numref:`subsec_scheduler-branching`）。参考运行在第 5,100 步保存了一份。从它继续不需要重新预热，因为速率从未下降，也不需要冷启动，因为矩在文件里。继续一个发布模型的人没有这个选择。因此我们先取发布的模型，等它的结果出来之后再回到保存的状态。

## 回放与遗忘前沿（Replay and the Forgetting Frontier）

假定调度已经定下。模型仍然离开它所在的地方，朝适合新文本的权重移动，而旧损失上升，是因为它去了哪里。要看是什么支配这次上升，我们每次运行需要两个数。*增益*（gain）是新领域上损失的下降，*遗忘*（forgetting）是通用文本上损失的上升，两者都对照基座模型。一次运行是这两个量的平面上的一个点，问题是哪些点可以到达。

### 一个二次模型（A Quadratic Model）

真实的损失曲面很难推理。因此让我们从同时包含两个损失的最简单情形出发，之后再推广。模型有一个权重 $\theta$。基座模型在 $\theta = 0$，这是通用损失的一个极小值，而领域希望权重在 $\theta = \Delta$：

$$\ell_{\textrm{g}}(\theta) = \tfrac{1}{2}\,h_{\textrm{g}}\,\theta^2, \qquad \ell_{\textrm{d}}(\theta) = \tfrac{1}{2}\,h_{\textrm{d}}\,(\theta - \Delta)^2.$$

曲率 $h_{\textrm{g}}$ 和 $h_{\textrm{d}}$ 说出每个损失离开其极小值时上升得有多陡。无论训练在哪里结束，它都结束在路程的某个分数 $s$，$\theta = s\Delta$。在那里通用损失上升了 $\tfrac12 h_{\textrm{g}}\Delta^2 s^2$，领域损失下降了 $\tfrac12 h_{\textrm{d}}\Delta^2\,(1 - (1 - s)^2)$。我们把两者都写成它们在 $s = 1$ 处的值的分数，那时模型已经走完全程。于是遗忘是 $\phi = s^2$，增益是 $\gamma = 2s - s^2$，消去 $s$ 留下一个关系，其中两个曲率都不出现，距离也不出现：

$$
\gamma = 2\sqrt{\phi} - \phi.
$$
:eqlabel:`eq_lm_cpt_frontier`

对每一个遗忘水平，这条曲线给出模型所允许的最大增益，我们把这样一条曲线称为一条*前沿*（frontier）。它从原点陡峭上升，然后变平。它的斜率是 $1/\sqrt{\phi} - 1$，在 $\phi = 0$ 处无穷，在 $\phi = 1$ 处为零。一个走了十分之一路程的模型，用 1% 的遗忘得到 19% 的增益，一个走了一半路程的模型，用 25% 得到 75%。原因是基座模型坐在旧损失的一个极小值上，那里那个损失是平坦的，并且远离新损失的一个极小值。离开一个极小值的最初几步几乎是免费的。昂贵的是最后几步。

一次运行如何选择它的 $s$？份额为 $r$ 的通用数据的回放，最小化混合 $(1 - r)\,\ell_{\textrm{d}} + r\,\ell_{\textrm{g}}$，其极小值位于

$$s = \frac{(1 - r)\,h_{\textrm{d}}}{(1 - r)\,h_{\textrm{d}} + r\,h_{\textrm{g}}}.$$

回放的份额越大，通用损失相对领域损失越陡，权重就停得越早。提早停止，或在同样步数下以更低的速率训练，也结束在某个 $s < 1$。有一个权重时，从 $0$ 到 $\Delta$ 只有一条路，每一种方法都选取同一条曲线上的一个点。于是回放并不比提早停止更好，这有点令人失望。一个维度太少，显示不出回放是为了什么。

两个就够了。对一个带有海森矩阵（Hessian）$\mathbf{H}_{\textrm{g}}$ 和 $\mathbf{H}_{\textrm{d}}$ 的权重向量 $\boldsymbol{\theta}$，基座在原点，领域的最优点在 $\boldsymbol{\theta}_{\textrm{d}}$，混合的极小值是

$$\boldsymbol{\theta}_r = \bigl((1 - r)\,\mathbf{H}_{\textrm{d}} + r\,\mathbf{H}_{\textrm{g}}\bigr)^{-1} (1 - r)\,\mathbf{H}_{\textrm{d}}\,\boldsymbol{\theta}_{\textrm{d}},$$

两个最优点的一个平均，其中每一个按其份额和其曲率加权。取 $\mathbf{H}_{\textrm{g}} = \textrm{diag}(10, 0.1)$、$\mathbf{H}_{\textrm{d}} = \mathbf{I}$ 以及 $\boldsymbol{\theta}_{\textrm{d}} = (1, 1)$。通用损失沿第一个权重比沿第二个陡一百倍，而领域在两者上要求同样的移动。由于两个矩阵都是对角的，每个权重都遵循带有它自己曲率的单权重公式，在 $r = 0.25$ 时第一个权重走了路程的 23%，第二个走了 97%。没有回放的训练对 $\mathbf{H}_{\textrm{g}}$ 一无所知。它的梯度直指 $\boldsymbol{\theta}_{\textrm{d}}$，因为这里 $\mathbf{H}_{\textrm{d}}$ 是单位矩阵，而一次提早停止的运行把两个权重移动了同样的分数。

下一个单元格对 $h_{\textrm{g}} = 10$ 和 $h_{\textrm{d}} = 1$ 数值地检查 :eqref:`eq_lm_cpt_frontier`，然后在两个权重的例子里跟随两条路。对四个遗忘水平，它打印回放达到的增益和直路的增益。这里遗忘以通用损失的单位计，在 $\boldsymbol{\theta}_{\textrm{d}}$ 处它会上升 5.05，而增益是最大可能增益的一个分数，因为 $\ell_{\textrm{d}}(\mathbf{0}) = 1$。

```{.python .input #continued-pretraining-quadratic}
%%tab pytorch
r = np.linspace(0, 1, 1001)  # 1-D: theta_g = 0, theta_d = 1, h_g = 10, h_d = 1
th = (1 - r) / ((1 - r) + 10 * r)  # the replay solution at share r
F1, G1 = th ** 2, 1 - (1 - th) ** 2  # normalized forgetting and gain
err = np.abs(G1 - (2 * np.sqrt(F1) - F1)).max()
h, th_d = np.array([10.0, 0.1]), np.array([1.0, 1.0])  # diag(H_g), theta_d
r = np.linspace(0, 1, 200_001)[:, None]
paths = {'replay': (1 - r) * th_d / ((1 - r) + r * h),  # argmin of the mix
         'early stopping': (1 - r) * th_d}  # gradient flow on L_d from 0
forget = {k: 0.5 * (h * th ** 2).sum(1) for k, th in paths.items()}
gain = {k: 1 - 0.5 * ((th - th_d) ** 2).sum(1) for k, th in paths.items()}
at = lambda k, f: np.interp(f, forget[k][::-1], gain[k][::-1])
print(f'1-D frontier identity: max error {err:.1e}')
print('forgetting  replay gain  early-stopping gain')
for f in (0.05, 0.1, 0.2, 0.4):
    print(f'{f:>10}  {at("replay", f):11.3f}  {at("early stopping", f):19.3f}')
assert err < 1e-9
assert (round(at('replay', 0.2), 2), round(at('early stopping', 0.2), 2)) == (
    0.66, 0.36)
keep = {k: forget[k] <= 0.5 for k in paths}
d2l.plot([forget[k][keep[k]] for k in paths],
         [gain[k][keep[k]] for k in paths], 'forgetting', 'domain gain',
         legend=list(paths))
```

恒等式成立到舍入。在表里，回放在每一个水平上增益都更多：在遗忘 0.2 处它达到可能增益的 0.66，直路达到 0.36。在那个水平上，两条路都把第一个权重移动了大约五分之一，这是遗忘所允许的全部。回放还把第二个权重几乎走完全程，代价接近于零，而直路也只把它移动了五分之一。回放并不把模型拉住。它告诉优化器旧损失在哪些方向上陡，模型就在其他方向上走得很远。

没有什么能做得更好。一个遗忘与混合的一个极小值一样少、而增益更多的点，会给混合一个小于其极小值的值。因此回放解就是两个权重模型的前沿，直路位于它之下。

对一个 Transformer，这些我们应当相信多少？模型假定两个固定的碗，以及一次到达它们混合底部的运行。我们的运行持续 305 步，到达不了任何极小值，也没有人测量过六亿维里两个损失的曲率。我们从它取出两件事，不取数字。一件是一项预言：带有回放的运行应当位于没有回放的运行在其学习率或其长度变化时所描出的曲线之上。另一件是那条曲线的形状。单元格的直路像单权重的曲线一样是凹的，而一条凹曲线位于它任意两点之间的每一条弦上或之上。这将让我们用两次没有回放的运行来检验那项预言。

### 作为带种子混合的回放（Replay as a Seeded Mixture）

在数据里，回放是两条流的混合（:numref:`sec_lm_data_mixtures`）：份额 $r$ 的窗口来自通用文本。显而易见的实现为每一个窗口抛一枚有偏的硬币，而它毁掉 :numref:`sec_lm_data_path` 费力建立的一条性质，即一步的批量是文件、随机种子（seed）和步号的函数。在一百万次抛掷之后，每条流里的位置依赖于它们全体，一次被打断的运行必须保存生成器和两个位置，否则它读到的数据就与没有打断时会读到的不同。那一节的一道练习问位置应当保存在哪里。下面的类给出一个答案。在第 $t$ 步，它从多项分布抽取每条流贡献的窗口数，生成器由运行的种子和 $t$ 播种。于是一步的计数可以在不需要它之前各步的情况下算出。一条流在第 $t$ 步的位置是它在更早各步上计数的和，该类把这些和保存在一张表里，当被问到更晚的一步时就扩展它。每条流按它自己打乱的次序交出窗口，无论混合的权重如何。

```{.python .input #continued-pretraining-mixstream}
%%tab pytorch
class MixStream:  #@save
    """Batches of global_batch windows from several streams: step s draws
    each stream's count from a multinomial seeded by (seed, s) and takes
    that stream's next windows; the cursors follow from the seed alone."""
    def __init__(self, streams, weights, global_batch, seed=0, rank=0,
                 world=1):
        self.streams, self.global_batch = streams, global_batch
        self.weights = np.asarray(weights, dtype=float) / np.sum(weights)
        self.seq_len = streams[0].seq_len
        self.eos_id = streams[0].shards.eos_id
        self.seed, self.rank, self.world, self.step = seed, rank, world, 0
        self._cum = np.zeros((1, len(streams)), dtype=np.int64)

    def counts(self, step):
        rng = np.random.default_rng([self.seed, step])
        return rng.multinomial(self.global_batch, self.weights)

    def cursors(self, step):
        """Windows each stream has given before step (prefix sums)."""
        while len(self._cum) <= step:  # extend the table, doubling it
            n = len(self._cum)
            c = np.stack([self.counts(s) for s in range(n - 1, 2 * n - 1)])
            self._cum = np.concatenate([self._cum,
                                        self._cum[-1] + c.cumsum(0)])
        return self._cum[step]

    def batch(self, step):
        W = np.concatenate([d2l._stream_windows(s, int(a), int(k)) for s, a, k
                            in zip(self.streams, self.cursors(step),
                                   self.counts(step))])
        W = W[np.random.default_rng([self.seed, step, 1]).permutation(len(W))]
        return d2l._window_batch(W[self.rank::self.world], self.eos_id)
```

一个函数构建这条流。

```{.python .input #continued-pretraining-mix-streams}
%%tab pytorch
def mix_streams(streams, weights, global_batch, seed=0, rank=0,  #@save
                world=1):
    """A MixStream: global_batch windows per step from streams in the
    shares weights (rank's slice of each batch)."""
    return MixStream(streams, weights, global_batch, seed, rank, world)
```

这样一条流的状态是它的种子和它的步号，库加上保存和恢复它们的两个方法。有两条性质需要测试。我们把参考语料（corpus）验证分片（shard）的两份副本混合，在不同种子下读取，比例 3 比 1，每步 128 个窗口。在 10,000 步上，第二条流的份额应当是 0.25，落在二项计数三个标准误之内，这里是 0.0011。而一条在 4,321 步之后停下的流，从其状态恢复之后，应当产生同样的接下来 100 个批量。

```{.python .input #continued-pretraining-mix-check}
%%tab pytorch
val = d2l.reference_shards('val')
streams = lambda: [d2l.PackedStream(val, 256, 128, seed=s) for s in (0, 1)]
mix = d2l.mix_streams(streams(), (0.75, 0.25), 128)
counts = np.stack([mix.counts(s) for s in range(10_000)])
share = counts[:, 1].sum() / counts.sum()
se = math.sqrt(0.25 * 0.75 / counts.sum())
print(f'replay share over 10,000 steps: {share:.5f} (target 0.25, '
      f'3 SE = {3 * se:.4f})')
mix.step = 4_321  # a run that stopped here saved mix.state_dict()
resumed = d2l.mix_streams(streams(), (0.75, 0.25), 128)
resumed.load_state_dict(mix.state_dict())
a, b = iter(mix), iter(resumed)
same = all(torch.equal(next(a)['input_ids'], next(b)['input_ids'])
           for _ in range(100))
print(f'resumed at step 4,321: next 100 batches '
      f'{"identical" if same else "DIFFERENT"}')
assert abs(share - 0.25) < 3 * se and same
```

两者都成立。随机抽取计数实现任意权重而不必舍入，代价是份额从一个批量到另一个批量涨落：128 个窗口的四分之一是 32，上下大约 5。在一次运行上，份额就是我们所要的，一次恢复的运行读到它本会读到的。还有一个后果下面会要紧。因为一条流保持它自己的次序，一个带四分之一回放的实验臂读到与没有回放的实验臂相同的轨迹窗口，次序相同，并且只走完四分之三那么多。

### 增益与遗忘的估计（Estimates of Gain and Forgetting）

一次运行的两个坐标是损失之差。增益是基座在领域的一个留出（held-out）集上的损失减去继续模型的损失，遗忘是继续模型在一个通用集上的损失减去基座的损失。每一个损失都是对词元的求和除以它们的数目，而一篇文档的词元并不独立，因此一个区间必须重抽样整篇文档，正如 :numref:`subsec_lm_eval_clustered` 的聚类自助法所做的。基座和所有实验臂在同样的文档上打分，下面的函数对它们全体施加同样的重抽样，这使得每一个差都是配对的。

```{.python .input #continued-pretraining-forgetting-gain}
%%tab pytorch
def forgetting_gain(base, docs, n_boot=2000, seed=0):  #@save
    """Per arm: domain gain (base minus arm loss on the domain set) and
    forgetting (arm minus base loss on the general set), in nats per token,
    with 95% intervals from resampling documents (the same resamples for
    the base and every arm); fg.attrs['draws'] keeps the replicates."""
    draws = {}
    for i, (s, key, sign) in enumerate((('domain', 'gain', 1),
                                        ('general', 'forget', -1))):
        ids = base.loc[base['set'] == s, 'doc_id'].to_numpy()
        if len(ids) == 0:  # a pending result
            continue
        idx = np.stack([*d2l.cluster_resample(ids, n_boot, seed + i),
                        np.arange(len(ids))])  # the point estimate last
        def loss(df):  # token-weighted: summed NLL over scored tokens
            d = df[df['set'] == s].set_index('doc_id').loc[ids]
            nll, n = d['sum_nll'].to_numpy(), d['n_tokens'].to_numpy()
            return nll[idx].sum(1) / n[idx].sum(1)
        for arm, df in docs.groupby('arm', sort=False):
            draws.setdefault(arm, {})[key] = sign * (loss(base) - loss(df))
    rows = [dict(arm=arm, **{f'{k}{q}': v for k, x in d.items() for q, v in
                             zip(('', '_lo', '_hi'), (x[-1], *np.percentile(
                                 x[:-1], [2.5, 97.5])))})
            for arm, d in draws.items()]
    fg = pd.DataFrame(rows, columns=['arm', 'gain', 'gain_lo', 'gain_hi',
                                     'forget', 'forget_lo', 'forget_hi'])
    fg.attrs['draws'] = draws
    return fg
```

在估计器遇见真实运行之前，我们在答案已知的数据上试它。我们编造每个集 400 篇文档，长度在 100 到 3,000 个词元之间，损失在每个词元 2.5 奈特附近。实验臂在领域集上好 0.05 奈特每词元，带有每篇文档的一些噪声，在通用集上不变。

```{.python .input #continued-pretraining-estimator-check}
%%tab pytorch
rng = np.random.default_rng(0)
n_tok = rng.integers(100, 3000, 800)
per_tok = 2.5 + 0.3 * rng.standard_normal(800)
synth = pd.DataFrame(dict(set=np.repeat(['domain', 'general'], 400),
                          doc_id=np.tile(np.arange(400), 2), n_tokens=n_tok,
                          sum_nll=per_tok * n_tok))
shift = np.where(synth['set'] == 'domain', 0.05, 0.0)
noise = 0.05 * rng.standard_normal(800) * (synth['set'] == 'domain')
arm = synth.assign(arm='X', sum_nll=(per_tok - shift + noise) * n_tok)
est = d2l.forgetting_gain(synth, arm).iloc[0]
print(f'planted 0.050: estimated {est.gain:.3f} '
      f'[{est.gain_lo:.3f}, {est.gain_hi:.3f}]')
assert est.gain_lo < 0.05 < est.gain_hi
```

估计是 0.047，其从 0.042 到 0.053 的区间包含我们植入的 0.05。

## 两个模型的继续运行（Continued Runs of Two Models）

### 基座模型与数据（Base Model and Data）

:numref:`sec_lm_reference_model` 的训练循环期望我们自己类的一个模型，一个随每一个批量接受 :numref:`sec_lm_data_path` 的文档掩码（document mask）的模型。`PackedGPT.adopt` 把发布模型的权重包进那个类，而不复制它们。这类包装是无声错误的一个地方，因此单元格在四条各 512 个词元的验证序列上检查两件事。没有掩码时，被包装的模型必须逐位返回原模型的 logit。带有把每条序列声明为单篇文档的掩码时——这使计算走过带掩码的注意力计算核（kernel）——损失必须相符到 bf16 的舍入以内。

```{.python .input #continued-pretraining-adopt}
%%tab pytorch
qwen = d2l.load_qwen3('Qwen/Qwen3-0.6B-Base', device=d2l.try_gpu())
packed = d2l.PackedGPT.adopt(qwen)
X = d2l.qwen3_val_tokens(n=4, T=512).to(d2l.try_gpu())
one_doc = d2l.PackCtx(torch.zeros_like(X, dtype=torch.int32),
                      torch.arange(512, device=X.device).int().expand_as(X))
with torch.no_grad():
    ref, plain, masked = qwen(X), packed(X), packed(X, one_doc)
nll = lambda z: F.cross_entropy(z[:, :-1].flatten(0, 1).float(),
                                X[:, 1:].flatten())
print(f'adopt, no context: '
      f'{"identical logits" if torch.equal(ref, plain) else "DIFFERENT"}')
print(f'adopt, one-document mask vs causal: loss {nll(masked):.4f} vs '
      f'{nll(plain):.4f} nats/token (bf16)')
assert torch.equal(ref, plain) and abs(nll(masked) - nll(plain)) < 2e-2
del qwen, packed, ref, plain, masked
d2l.lm_free()
```

logit 完全相同，两个损失相差不到千分之一奈特。

现在是数据。一篇文档是一段对话：用户轮标记之间的一个问题，然后一个助手轮，它用 `<think>` 打开一个块，推理数百或数千个词元，用 `</think>` 关闭这个块，并陈述它的答案。这里是我们训练流里最短的文档之一，其大部分演算被省略。

```text
<|im_start|>user
Alex has 4 new shirts. Joe has 3 more new shirts than Alex. If Ben has
eight more new shirts than Joe, how many new shirts does Ben have?<|im_end|>
<|im_start|>assistant
<think> Let's break this down step by step.

1. **Alex has 4 new shirts.**
[...]
</think>

$\boxed{15}$<|im_end|>
```

我们的每一篇文档都关闭它的思考块，因为一个在被截断的轨迹上训练的模型，会学会写出永远想不完的回复。

训练流混合两种轨迹。大约 60% 的词元是来自 OpenThoughts3-1.2M :cite:`Guha.Marten.Keh.ea.2025` 的长轨迹，一个 120 万条长解答的公开集合，大约 75,000 个问题各十六条，全部由推理模型 QwQ-32B 写出。我们保留至多 8,192 个词元的完整轨迹。另外 40% 是我们为本节生成的短演算解答。Qwen3-8B，同一家族的一个有 80 亿个参数的模型，解答了三个集合的训练问题：GSM8K :cite:`Cobbe.Kosaraju.Bavarian.ea.2021`、MATH :cite:`Hendrycks.Burns.Kadavath.ea.2021` 和 AQuA-RAT :cite:`Ling.Yogatama.Dyer.ea.2017`。一份解答只有在其最终答案与参考一致时才被保留，这个过滤器允许同一问题的若干正确解答 :cite:`Yuan.Yuan.Li.ea.2023`。每一份解答都像一条轨迹那样被包装，演算在思考块里，框起来的答案在它之后，如例子所示。为什么要两种？小模型并不一贯从强教师的长推理中受益，长短链的混合对它们更好 :cite:`Li.Yue.Xu.ea.2025`。

任何从生成文本构建训练数据的人都有三个问题要回答。谁写了这些问题？对短解答，是人写的，三个集合都是。OpenThoughts3 的问题两种都有：其作者从人类来源取了一些，从模型写过的集合取了另一些。哪个模型写了解答，在哪种许可之下？QwQ-32B 写了长的，Qwen3-8B 写了短的，下面的表列出许可。而一个测试集有没有溜进来？这个问题需要一个过滤器。一篇与 GSM8K 或 MATH-500 的一道测试题共享连续十三个词的文档被丢掉——这两个集是我们将用来考察模型的——每一条其问题出现在留出集里的轨迹也被丢掉。

那个集由 OpenThoughts3 的 500 段对话组成，其问题没有任何训练文档问过。集合里每个问题有十六条解答，按文档留出不够，因此该集按问题留出。下面的损失读取表中 196 段对话的前两百万个词元，因而几乎读完它们。这些对话很长，平均大约 11,000 个词元，最多大约 15,000，而没有一条训练轨迹超过 8,192。它们在 2,048 个词元的窗口里打分，因此大多数窗口从一份解答的中间开始。本节的轨迹损失在很大程度上是继续一条其开头看不见的推理线的损失。通用集是 FineWeb-Edu :cite:`Penedo.Kydlicek.BenAllal.ea.2024` 的验证文本，来自与回放流同一语料、但不同文件的网页。第三个集既不是旧领域也不是新领域：本书的留出章节（:numref:`subsec_lm_book_corpus`），没有任何实验臂在其上训练的技术散文。单元格打印五条流，以其在 Qwen3 分词器（tokenizer）的词元计的大小。

```{.python .input #continued-pretraining-data}
%%tab pytorch
data = d2l.cpt_data('t2')
print(data.table.rename(columns=dict(documents='docs')).to_string(
    index=False, formatters={'docs': '{:,}'.format,
                             'tokens': '{:,}'.format}))  # Qwen tokens
```

轨迹合计 8,400 万个词元、75,545 篇文档，比一个实验臂所读的略多，因此没有实验臂看见一篇文档两次。在来源列里，CoT 代表思维链（chain of thought），即短解答写出的演算。最后一列的许可是来源的许可：OpenThoughts3、AQuA-RAT 以及写出短解答的模型为 Apache-2.0，GSM8K 和 MATH 为 MIT，FineWeb-Edu 为 ODC-By。

### 实验臂（The Arms）

四个实验臂都从同样的权重出发，训练 305 步，每步 262,144 个词元，即 128 个 2,048 的窗口，合 8,000 万个词元。它们在两项设定上不同（:numref:`tab_lm_cpt_arms`）。实验臂 A 是峰值学习率 $10^{-4}$ 的朴素继续运行。实验臂 B 把它四分之一的窗口换成回放。实验臂 C 保持 A 的数据，并把速率降低十倍，这是少忘一些的最简单办法，并且在二次模型里，是一次在直路上提早停止的运行。实验臂 A′ 用另一种数据次序重复 A。它不测量任何新东西，却是四个里最重要的，因为 A 与 A′ 之间的差别，是任何其他差别要有意义所必须超过的大小。

:Qwen3-0.6B-Base 的四次继续运行。其余一切设定共享。
:label:`tab_lm_cpt_arms`

| 实验臂 | 峰值学习率 | 回放份额 | 数据次序 |
|---|---|---|---|
| A | $10^{-4}$ | 0 | 种子 0 |
| B | $10^{-4}$ | 0.25 | 种子 0 |
| C | $10^{-5}$ | 0 | 种子 0 |
| A′ | $10^{-4}$ | 0 | 种子 1 |

共享的配方跟随参考运行，没有它的 z 损失：AdamW，带 $\beta_1 = 0.9$、$\beta_2 = 0.95$ 和权重衰减（weight decay）0.1，梯度在范数 1 处裁剪，乘积在 bf16 下、权重保存在 fp32，以及文档掩码。调度是上面宣布的那一个，10 步预热以及衰减到峰值十分之一的余弦衰减，矩从零开始。每个评测集上五十万个词元的损失，在最初 30 步每 3 步记录一次——隆起应当在那里——此后每 15 步记录一次。在末尾，每个实验臂在每个集的两百万个词元上打分（书更短，整本读完），在那套任务上，以及在我们马上会说到的一项算术测试上。一个实验臂在我们的一块 GPU 上大约要两小时。单元格加载存储的结果，先检查它们是由它所陈述的配置产生的。

```{.python .input #continued-pretraining-arms}
%%tab pytorch
ARMS = {'A': dict(peak_lr=1e-4, replay=0.0, data_seed=0),
        'B': dict(peak_lr=1e-4, replay=0.25, data_seed=0),
        'C': dict(peak_lr=1e-5, replay=0.0, data_seed=0),
        'A′': dict(peak_lr=1e-4, replay=0.0, data_seed=1)}
runs = d2l.cpt_arms(ARMS, base='Qwen/Qwen3-0.6B-Base', tokens=80_000_000,
                    seq_len=2048, batch_tokens=262_144, warmup=10,
                    final_frac=0.1)
cols = {'arm': 'arm', 'domain_loss': 'trace loss',
        'general_loss': 'general loss', 'book_loss': 'book loss',
        'suite': 'suite mean', 'gsm8k_chat': 'GSM8K chat'}
percent = lambda v: '–' if pd.isna(v) else f'{100 * v:.1f}%'
print(runs.table[list(cols)].rename(columns=cols).to_string(
    index=False, float_format='{:.3f}'.format,
    formatters={'suite mean': percent, 'GSM8K chat': percent}))
d2l.plot_cpt_curves(runs)
```

表给出以每个词元奈特计的最终损失，图显示它们是怎样来的。没有回放时，留出轨迹上的损失从 1.66 降到 1.35，网络文本上的损失从 2.65 升到 2.86。（开篇读的是轨迹的前五十万个词元，基座模型在那里站在 1.63。）在十分之一的速率下，轨迹损失降到 1.40，网络损失升到 2.70。更多的速率给出两者都更多。实验臂 A 和 A′ 在每一个损失上都相符到 0.002 以内，因此这些差别是那把尺子的几十倍。

在曲线里，轨迹损失的大部分下降发生在最初一千万个词元之内。实验臂 A 的网络损失在最初几步跳起，回来一部分，然后在运行的其余部分攀升。有回放时它上升得更慢，在大约四分之一运行之后掉头，并结束在接近实验臂 C 的地方。

书是表里的意外。没有实验臂在它上面训练，它既不是网络文本也不是推理，然而它的损失在每一个实验臂里都上升：没有回放时 0.14 奈特，有回放时 0.08，低速率时 0.04。因此遗忘并不限于我们碰巧测量它的那些文本。而回放保护得最好的，是它所回放的：在网页上，实验臂 B 只剩下实验臂 A 上升的五分之一，在书的 46 个章节上则剩下超过一半。

### 两种格式下的 GSM8K（GSM8K in Two Formats）

在我们检验关于回放的预言之前，有一个关于增益的问题不能等。留出轨迹上更低的损失还不是一项技能。轨迹是问题的解答，因此直接的问题是实验臂是否把问题解得更好，为此我们取一个测试集：GSM8K 的 500 道题，即 :numref:`subsec_lm_generative` 的小学文字题，每个模型同样的 500 道。我们用两种格式来问，因为轨迹的格式不是通常向基座模型提问的格式。

*补全*（completion）格式是向基座模型提问的方式。提示持有八个演算例子，每一个是带问题的一行 `Q:` 和带短解答的一行 `A:`，然后是新问题，模型在最后一个 `A:` 之后继续（:numref:`subsec_lm_protocol_example`）。解码（decoding）是贪心的，最多 256 个新词元。*聊天*（chat）格式是轨迹的格式：一个只有问题、别无其他的用户轮，之后模型可以思考。这里一条回复可以取 16,384 个新词元，并且它是抽样的，因为长推理的贪心解码会落入循环，重复一段直到预算用尽。抽样器（:numref:`sec_decoding`）在温度 0.6、top-p 0.95 和 top-k 20 下运行，这是 Qwen3 模型卡为思考所推荐的设定，并且每个问题一个种子。一条聊天回复的答案是其 `</think>` 之后框起来的数。一条到达预算的回复，或一条结束时没有关闭其思考块的回复，没有答案，算作错误。

在这条规则下，聊天得分既依赖于思考的长度，也依赖于它的质量，因此我们加上第二种读法。对一条没有答案的回复，我们自己关闭思考块，附上词语 “The final answer is” 和一个打开的框，并让模型写一个数。这是*预算强制*（budget forcing）:cite:`Muennighoff.Yang.Shi.ea.2025`。有了它，每一道题都有一个答案，`forced` 列报告准确率。

补全格式有一个陷阱。一个在聊天格式文档上训练过的模型，可能以那些文档结束的方式结束一个朴素答案。我们的短解答以 `</think>`、一个框起来的答案和轮结束标记 `<|im_end|>` 结束，一个读过数万条这样解答的模型，有时会用同样的尾巴结束它对第九个问题的答案，然后继续写。接下来发生什么由评测代码决定。若生成只在下一个 `Q:` 处停止，尾巴就是回复的一部分。一个取回复最后一个数的打分器仍可能找到正确的那个。一个期望短语 “The answer is” 靠近末尾的打分器可能什么都找不到，那时模型在它已经解出的题上得零分。Olmo 3 的作者以全力遇见了这个效应。在一个晚期预训练阶段的数据里带有聊天标记时，他们的基座模型在推理时写出了这些标记，其 GSM8K 得分从 49 掉到 0，主要因为答案再也无法被解析。他们把标记从那份数据里拿掉了 :cite:`OLMo3.2025`。

在评测一侧，补救有三部分，标准评测框架实现了前两部分。

1. 在提示的分隔符处停止生成，这里是会打开第十道题的 `Q:`，在文档结束词元处，以及在模型可能见过的每一个聊天标记处。lm-evaluation-harness 的 GSM8K 任务在分隔符、文档结束词元和 `<|im_end|>` 处停止 :cite:`Biderman.Schoelkopf.Sutawika.ea.2024`，OLMES，即 :numref:`sec_lm_scoring` 的评测标准，加上一个空行 :cite:`Gu.Tafjord.Kuehl.ea.2025`。我们加上轮开始标记 `<|im_start|>` 和两个思考标记。
2. 只对停止之前的文本打分。
3. 报告有多少回复在一个聊天标记处结束。在把得分的一次变化归咎于它们之前，检查那些回复是否比其他回复更不准确。

第三部分在那里，因为显而易见的推断可能是错的。在我们的一些运行里，短解答来自另一个来源，实验臂的补全回复中大约八分之一到四分之一在一个聊天标记处结束，然而实验臂在那些题上并不比在其他题上可测地更不准确。打分器只读第一个标记之前的文本，因此泄漏没有改变任何得分。在另一个打分器下，它本可以付出一切，正如它对 Olmo 3 所做的。因此聊天标记的泄漏是一个要去寻找、并要报告的问题，每当一个见过聊天格式文本的模型被用朴素提示提问时。它付出什么是一个分开的问题，由停止和打分器决定。

单元格打印三张表。第一张按模型给出补全格式（`8-shot`）、聊天格式以及强制答案下的准确率。它最后三列是在预算处被截断的聊天回复份额、从未关闭其思考块的份额，以及在一个聊天标记处结束的补全回复份额。第二张给出每个实验臂相对基座的变化，以百分点计，带有对题目成对重抽样得到的 95% 区间（:numref:`subsec_lm_eval_paired`）。第三张是第 3 部分的检查：每个实验臂在一个聊天标记处结束的回复数，它称之为泄漏的，以及在那些题上和在其他题上相对基座的变化。

```{.python .input #continued-pretraining-gsm8k}
%%tab pytorch
tables = d2l.gsm8k_tables(runs.gsm8k)
if tables is None:  # the T1 stand-in
    print('GSM8K: scored for the Qwen arms only')
else:
    print(tables[0].to_string(index=False))
    print('change against the base, points [95% CI, paired items]')
    print(tables[1].to_string(index=False))
    print(tables[2].to_string(index=False))  # 8-shot: leaked items or not
```

先看聊天列。基座模型在聊天格式下被问一个光秃秃的问题，得到 12%，并且在 72% 的回复里跑到预算。实验臂 A、B 和 A′ 得到 64% 到 68%。它们关闭思考块并停下，1% 的回复被截断。这是从 8,000 万个词元得到的超过 50 个百分点的增益，实验臂 B 的回放没有从中拿走 500 道题所能显示的任何东西，因为 B 位于 A 与 A′ 之间。实验臂 C 得到 35%，它最后几列说出原因。它从不耗尽预算，但 27% 的回复结束在思考块里面。十分之一的速率足以学会推理的许多，却不足以学会它在哪里结束：有强制答案时，实验臂 C 到达 52%。

补全格式给出一个更冷静的答案。基座模型得到 60%，每一个实验臂都低 2 到 4 个百分点，区间包含零，这不是可测的变化。训练仍然在这个格式上留下了印记。在高速率且没有回放时，大约八条 8-shot 回复里有一条现在以长轨迹的方式边想边说，直到它的 256 个词元用尽，而基座模型大约三十条里有一条。一条被截断的回复很少是对的。表没有这一份额的列。这一份额意味着预算也是 8-shot 得分的一部分。

那么，8,000 万个词元教会了这个模型什么？实验臂回答一个聊天问题，比基座模型带着八个演算例子回答时略更经常，64% 到 68% 对 60%，在另一个解码器下，并且预算是 64 倍。带着八个例子，它们自己的准确率没有可测地移动。表里没有证据表明模型学会了更多算术。它们显示它学会的，是一种使用它所知道的东西的格式。

第三张表在这些运行里没有多少可做的。500 条回复里有 1 到 16 条在一个聊天标记处结束，对两个实验臂的任何估计都太少，对另外两个的一个窄估计也太少。在其余题目上，变化就是整个集的变化。检查在位，这一次它没有什么可发现的。

### 重新预热隆起（The Re-Warm Bump）

我们预言旧数据上的损失在一次继续运行的最初几步上升，并且在更高的速率下上升得更多。要从日志读出这一点，我们需要一个把隆起与随之而来的遗忘分开的定义。我们取通用损失相对第一次更新之前其值的最大上升，在最初 40 步之内，并且只有当损失在这 40 步之内再次下降超过 0.01 奈特时，才称之为隆起。一个只是持续上升的损失没有隆起。它的上升是遗忘。

```{.python .input #continued-pretraining-rewarm-bump}
%%tab pytorch
def rewarm_bump(runs, within=40, tol=0.01):  #@save
    """Per arm: the bump, the largest rise of the general loss over the
    arm's own loss at step 0 in the first `within` steps (nats per token);
    the step of that peak; and how much of it the end has healed (peak
    minus final loss; negative if the loss ends above the peak). The peak
    is a transient only if the loss falls more than `tol` below it inside
    the window; otherwise (still rising, or a flat top: forgetting) the
    bump is NaN."""
    rows = []
    logs = runs.logs.dropna(subset=['general_loss'])
    for arm, g in logs[logs['arm'] != 'base'].groupby('arm', sort=False):
        loss = g.set_index('step')['general_loss'].sort_index()
        early = loss.loc[:within]
        if 0 not in loss.index or len(early) < 2:
            continue
        peak = early.iloc[1:].idxmax()
        rise = loss[peak] - early.loc[peak:].min() > tol  # falls again
        rows.append(dict(arm=arm, step=peak,
                         bump=loss[peak] - loss[0] if rise else math.nan,
                         healed=loss[peak] - loss.iloc[-1] if rise
                         else math.nan))
    return pd.DataFrame(rows, columns=['arm', 'bump', 'step', 'healed'])
```

表加上每个实验臂的峰值速率及其隆起达到峰值的步号。列 `healed by the end` 是该峰值处的通用损失减去最终通用损失，对一个结束时高于其隆起的实验臂，它是负的。

```{.python .input #continued-pretraining-bump-table}
%%tab pytorch
bump = d2l.rewarm_bump(runs).merge(runs.table[['arm', 'peak_lr']], on='arm')
nats = lambda v, none: none if np.isnan(v) else f'{v:.3f}'
bump['bump'] = bump['bump'].map(lambda v: nats(v, 'no transient'))
bump['healed'] = bump['healed'].map(lambda v: nats(v, '–'))
cols = {'arm': 'arm', 'peak_lr': 'peak lr', 'bump': 'bump (nats)',
        'step': 'step of the peak', 'healed': 'healed by the end'}
print(bump[list(cols)].rename(columns=cols).to_string(
    index=False, formatters={'peak lr': '{:.0e}'.format}))
```

预言在方向上成立，在比例上失败。在峰值速率 $10^{-4}$ 下，两个实验臂的网络损失上升 0.17 和 0.19 奈特，在 $10^{-5}$ 下上升 0.05。十倍的速率给出三到四倍的隆起，而 SGD 的公式会给出十倍。一次短到噪声来不及建立的预热救不了公式，因为它那时预言一个高于十的比值（练习 :exref:`ex_lm_continued_pretraining-warmup`）。

曲线显示公式漏掉了什么，而且不止一个因子。一份噪声超额持续到速率保持高的时候。实验臂 A 和 A′ 的隆起在第 6 步达到峰值，在预热结束之前，并在第 12 步过去，当时速率在其峰值。上升只有五分之一到四分之一回来。其余留下，损失从那里继续攀升。现在看实验臂 B，它有实验臂 A 的速率、预热和冷优化器。在第 6 步，它的网络损失只上升了四分之一那么多。它的最初几步与实验臂 A 的一样大、一样冷。它们指向别处。因此我们称为隆起的大部分既不是噪声，也不是一个被扰动的优化器。把它读成匆忙中的遗忘更好：朝新文本方向的大的最初几步，批量里四分之一的旧文本就足以把它们转开。

人们仍然会预期，速率所造成的一切会随速率衰减而愈合。最后一列说的不是这样。实验臂 A 和 A′ 结束时*高于*它们的隆起，分别高 0.04 和 0.02 奈特。实验臂 C 结束时低于其峰值几千分之一奈特，但它的损失在第 45 到 60 步之间最低，当时几乎是满速率，此后一直在慢慢爬升。在三个没有回放的实验臂里，没有一个的网络损失在衰减期间下降。实验臂 B 按我们的定义没有隆起。它的网络损失在第 30 步仍在上升，那是窗口内的最后一次评测，因此表把它列为峰值。但回想它的曲线此后去了哪里：它在大约四分之一运行之后掉头，当时速率仍在其峰值的十分之九，并一直下降到结束。若衰减归还了什么，旁边持续的遗忘把它用掉了。数据拿走的，只有数据能归还。

### 前沿上的回放（Replay on the Frontier）

现在看带有区间的两个坐标。单元格打印每个实验臂的增益和遗忘、实验臂 A 两个种子之间的差，以及实验臂 B 的增益和遗忘作为实验臂 A 的分数。图把实验臂放在二次模型的平面上。

```{.python .input #continued-pretraining-frontier}
%%tab pytorch
fg = d2l.forgetting_gain(runs.base_docs, runs.docs)
ci = lambda r, k: f'{r[k]:.3f} [{r[k + "_lo"]:.3f}, {r[k + "_hi"]:.3f}]'
w = max([3, *map(len, fg['arm'])])  # the T1 stand-in has longer names
print(f'{"arm":<{w}} {"gain [95% CI]":<23} forgetting [95% CI]')
for r in fg.to_dict('records'):
    print(f'{r["arm"]:<{w}} {ci(r, "gain"):<23} {ci(r, "forget")}')
seed = fg.set_index('arm').reindex(['A', 'A′'])
print(f'seed spread (A vs A′): gain {abs(seed.gain.diff().iloc[-1]):.3f}, '
      f'forgetting {abs(seed.forget.diff().iloc[-1]):.3f}')
pct = lambda e: f'{e.value:.0%} [{e.lo:.0%}, {e.hi:.0%}]'
kept, forgot = d2l.replay_fractions(fg, 'B', of='A')
print(kept.note or f"B: {pct(kept)} of A's gain, {pct(forgot)} of A's "
      'forgetting')
d2l.plot_tradeoff(fg, chord=('C', 'A'))
```

实验臂 A 在轨迹上增益 0.31 奈特每词元，在网络文本上遗忘 0.21。四分之一的回放保住这一增益的 97%，并留下遗忘的 19%。区间很窄，实验臂 A 的两个种子最多相差 0.002。十倍更低的速率也把遗忘砍到大约四分之一，但实验臂 C 为此放弃了更多增益：0.27 对实验臂 B 的 0.30。在图上 B 位于 C 之上并在其左侧，这在两个轴上都更好，并且两个实验臂的区间在任一坐标上都不重叠。

二次模型预言，带有回放的运行位于没有回放的运行在其速率变化时所描出的曲线之上。我们不知道这一长度的运行的那条曲线。我们知道它的三个点，原点处的基座、C 和 A，图用一条虚线把它们连起来。它们足以从两侧给答案设界。

从下面来的界不需要模型。在没有回放的运行里，更高的速率给出更多增益和更多遗忘。若这一点在实验臂 C 的速率之下也成立，那么一次同样长度、遗忘与 B 一样少的无回放运行，增益少于 C。实验臂 B 比 C 多增益 0.035 奈特，因此它至少高出曲线这么远。

对从上面来的界，二次模型的凹性有用。若曲线是凹的，它位于其弦上或之上，而我们三个点之间的直线段是没有回放的运行至少能达到的：在我们所做的运行之间插值会得到的。B 遗忘少于 C，因此在其遗忘处的线段是从基座到 C 的那一条。曲线穿过这一线段与 B 之间，下一个单元格测量整段距离。

```{.python .input #continued-pretraining-frontier-chord}
%%tab pytorch
ex = d2l.frontier_excess(fg, 'B', chord=('C', 'A'))
print(ex.note or f'B − no-replay reference ({ex.ref}): {ex.value:+.3f} '
      f'[{ex.lo:+.3f}, {ex.hi:+.3f}] nats/token')
alt = d2l.frontier_excess(fg, 'B', chord=('C', 'A′'))
chord = (f'B − {alt.ref}: {alt.value:+.3f}' if 'chord' in alt.ref else
         'C → A′ chord:' if alt.note else
         'C → A′ chord: none, B forgets less than C')
print(f'seed spread (A vs A′): gain {abs(seed.gain.diff().iloc[-1]):.3f}; '
      + chord)
if alt.note:
    print(f'  {alt.note}')
```

实验臂 B 位于线段之上 0.08 奈特，区间从 0.07 到 0.09，增益的种子散布舍入到零。输出的第二行会用 A′ 代替 A 重复这项测试。由于 B 遗忘少于 C，所用的线段无论如何都结束在 C。于是在相等遗忘下，四分之一的回放相对没有它的一次运行，值 0.035 到 0.08 奈特的增益，而全部增益是 0.3。二次模型预言了方向，这就是我们对它所要求的全部。

### 等词元核算（Equal-Token Accounting）

还剩一个异议。实验臂 B 比实验臂 A 少增益 3%，它也少读了 25% 的轨迹词元，6,000 万而不是 8,000 万。增益上的小损失是回放的代价，还是更少词元的代价？回放词元不是领域词元，在相等总词元上的比较把两个问题混在一起。我们能把它们分开，因为流保持它们的次序。在第 229 步，实验臂 A 已经读过几乎正好是实验臂 B 在其整次运行里所读的轨迹窗口。实验臂 A 和 A′ 在那一步得到一次完整评测，单元格把它与实验臂 B 的末尾比较。它最后一行给出每个实验臂在比较点的学习率，作为峰值的份额。

```{.python .input #continued-pretraining-equal-tokens}
%%tab pytorch
eq = runs.equal.set_index('arm').reindex(['A', 'A′'])
B = runs.table.set_index('arm').reindex(['B']).iloc[0]
m = eq['domain_tokens'].iloc[0] / 1e6
d, g = eq['domain_loss'].to_numpy(), eq['general_loss'].to_numpy()
print(f'domain loss at {m:.3g}M domain tokens: A {d[0]:.3f} '
      f'(A′ {d[1]:.3f}), B {B.domain_loss:.3f}')
print(f'general loss at the same point: A {g[0]:.3f} (A′ {g[1]:.3f}), '
      f'B {B.general_loss:.3f}')
lr = runs.logs.set_index(['arm', 'step'])['lr'] / B.peak_lr
print(f'learning rate there, share of the peak: A '
      f'{lr.get(("A", eq["step"].iloc[0]), math.nan):.0%}, '
      f'B {lr.get(("B", B.steps), math.nan):.0%}')
```

在 6,000 万个轨迹词元处，三个轨迹损失都是 1.36，它们相差大约与两个种子相差的一样多。词元解释了那 3%。在网络文本上，实验臂 B 在这一点低 0.17 奈特。

第三行是对第一行的警告。实验臂 A 被抓住时已走完其运行的四分之三，在其峰值速率的 24%，而实验臂 B 已经完成它的衰减，衰减的最后一部分仍会降低损失。因此比较偏袒 B。我们可以给偏袒多少设界。再多两千万个词元以及衰减的其余部分，把实验臂 A 的轨迹损失又降低了 0.01 奈特，因此一个在 6,000 万个词元处完全衰减的实验臂 A，最多会比我们测到的值低 0.01 奈特。无论回放每个领域词元付出什么，它最多大约是百分之一奈特，在 0.3 的增益上。

### 完形填空套件（The Cloze Suite）

开篇的六个任务是按似然打分的多项选择任务。模型从不书写。每个选项依次作为问题的续写被提供，我们取模型给予最高概率的那一个。这是 :numref:`subsec_lm_loglik` 的*完形填空*（cloze）格式，我们把这六个任务称为完形填空套件。它们测试通用知识，其中没有一项关于推理轨迹，因此是两个损失之外遗忘的第三件仪器。单元格给出每个实验臂相对基座的平均准确率变化，每个任务权重相同，带有对题目成对重抽样得到的区间。

```{.python .input #continued-pretraining-suite-deltas}
%%tab pytorch
last = runs.items.groupby('arm')['step'].transform('max')
wide = runs.items[runs.items['step'] == last].pivot_table(
    index=['task', 'item_id'], columns='arm', values='score')
tasks = wide.index.get_level_values('task')
w = 1 / tasks.map(tasks.value_counts()).to_numpy()
w = w / w.mean()  # every task weighs the same in the suite mean
print(f'{"arm":<4} {"Δ suite mean (points)":>22}  95% CI')
for arm in [a for a in ('A', 'B', 'C') if a in wide]:
    r = d2l.paired_bootstrap(wide[arm] * w, wide['base'] * w)
    print(f'{arm:<4} {100 * r.mean:>+22.1f}  [{100 * r.ci[0]:+.1f}, '
          f'{100 * r.ci[1]:+.1f}]')
```

按其区间，实验臂 A *增益*了 1.3 个百分点，区间排除零。在我们寻找解释之前，回想实验臂表。实验臂 A′，同一运行换另一种数据次序，站在 61.7%，对照基座的 61.6%。同一配置的两个种子相差与效应一样多。一个对题目的区间说出我们把一个检查点测量得多好。它不说出那个检查点有多少归功于它的种子，对此除了第二次运行没有替代。实验臂 B 没有显示变化。实验臂 C 显示 0.9 个百分点的增益，我们无法以同样方式检查，因为它没有第二个种子。

于是套件没有朝任何我们能站得住的方向移动，而网络损失上升了五分之一奈特。对这种大小的遗忘，损失是远更精细的仪器。在本节稍后，我们会遇见大到套件能登记的遗忘。

### 冷重启与分支点（Cold Restarts and the Branch Point）

本节开头的两项主张仍未检验：冷启动伤害一个训练过的模型，以及一份带有其矩的保存状态避免这份伤害。一个发布的模型哪一项都检验不了，因为它到来时没有矩，也没有来自其恒定阶段的状态。我们的参考模型两者都有。因此我们在小规模上重复实验，以 1.38 亿参数的参考模型为基座（代码里的 `r2`）。它的轨迹是同一类，来自 OpenThoughts3 的长轨迹，没有短解答，为其分词器写成纯文本。一个窗口有 1,024 个词元，一个实验臂读 1,200 万个。字典 `ARMS_T1` 持有七个实验臂。

- A、A′ 和 A″ 从最终检查点出发，带新鲜的矩、10 步预热到峰值 $3 \times 10^{-4}$ 以及余弦衰减，正如一次发布模型的继续运行必须那样。它们的三种数据次序给出那把尺子。
- B 是带四分之一回放的 A。
- `cold` 从最终检查点出发，速率 $6 \times 10^{-4}$，即参考运行的峰值速率，从第一步起，没有预热，带新鲜的矩。这就是把一个检查点加载进训练脚本并按下开始所得到的。
- `branch` 从第 5,100 步保存的状态出发，包括矩，并以 $6 \times 10^{-4}$ 继续，线性衰减到零。
- `cold-plateau` 取那个状态的权重，带新鲜的矩，在同样的速率和同样的调度下。它与 `branch` 只在矩上不同，此外什么都不差。

第一张表给出每个实验臂的隆起及其最终损失。第二张对两对实验臂给出它们通用损失在最初 40 步期间的最大间隙，并作为比较，给出实验臂 A 任意两个种子之间的最大间隙。

```{.python .input #continued-pretraining-t1-arms}
%%tab pytorch
ARMS_T1 = {'A': dict(peak_lr=3e-4, replay=0.0, data_seed=0),
           'A′': dict(peak_lr=3e-4, replay=0.0, data_seed=1),
           'A″': dict(peak_lr=3e-4, replay=0.0, data_seed=2),
           'B': dict(peak_lr=3e-4, replay=0.25, data_seed=0),
           # peak_lr None: the base run's own peak (6e-4)
           'cold': dict(peak_lr=None, replay=0.0, data_seed=0, warmup=0),
           'cold-plateau': dict(peak_lr=None, replay=0.0, data_seed=0,
                                warmup=0, start='plateau',
                                schedule='linear', moments='fresh'),
           'branch': dict(peak_lr=None, replay=0.0, data_seed=0, warmup=0,
                          start='plateau', schedule='linear')}
t1 = d2l.cpt_arms(ARMS_T1, base='r2', tokens=12_000_000, seq_len=1024,
                  batch_tokens=65_536)
table = t1.table.merge(d2l.rewarm_bump(t1)[['arm', 'bump']], on='arm',
                       how='left')
cols = dict(arm='arm', bump='bump', domain_loss='trace',
            general_loss='general', book_loss='book')
print(table[list(cols)].rename(columns=cols).to_string(
    index=False, na_rep='–', float_format='{:.3f}'.format))
gaps = d2l.early_gaps(t1, [('cold-plateau', 'branch'), ('cold', 'A')],
                      seeds=['A', 'A′', 'A″'])
print('largest general-loss gap over steps 1-40 (nats/token)')
print(gaps.to_string(index=False, float_format='{:.3f}'.format))
```

只在矩上不同的那一对检验第二项主张。带新鲜的矩时，通用损失在第一步就跳起 0.6 奈特，带存储的矩时完全没有隆起。两者之间的最大间隙是种子之间最大间隙的十七倍。使一次分支便宜的，是文件里的矩。单有权重做不到。损害也持续：在运行末尾，带新鲜矩的实验臂在网络文本上仍比其同伴差 0.2 奈特，3.88 对 3.68，并且轨迹学得并不更好。

从最终检查点的冷重启，即第一项主张，更糟：一步之内 0.94 奈特，而带十步预热的实验臂 A 没有隆起。这一比较不那么干净，因为 `cold` 还以 A 峰值速率的两倍运行，但间隙的大小对建议几乎不留疑问。永远不要在一个已衰减检查点的旧峰值速率上重启它。预热，或者若有一份带其矩的保存状态，就从它分支。

一次分支避开冲击，表也显示它没有做什么。第 5,100 步的状态是在参考运行的衰减之前保存的，因此 `branch` 从一个比实验臂 A 更差的模型出发，然后以 A 速率的两倍运行。它结束时在网络文本上高出实验臂 A 0.11 奈特，3.68 对 3.57，在轨迹上低 0.01 奈特。一份保存状态使一次运行免于冷启动。它并不使这次运行少忘一些。

表的其余部分在一个四分之一大小的模型上、用另一个分词器、并且只用长轨迹，重复对 Qwen3 的发现。四分之一的回放留下大约五分之一的遗忘，0.1 奈特而不是 0.5，代价是 0.03 奈特的轨迹损失。有一列表现不同。书上的损失在每一个实验臂里都*下降*，0.3 到 0.5 奈特。一个可能的原因是，充满数学和代码的轨迹，比这个模型语料的页面更像一本深度学习教科书。一段文本算作旧领域还是新领域，取决于模型。

## 中期训练阶段（Mid-Training Stages）

我们对 Qwen3-0.6B-Base 做了两小时的事，训练基座模型的实验室做几个星期，并且连续做若干次。他们的配方把预训练分成在混合和调度上不同的阶段，后来的阶段已经被称为*中期训练*（mid-training）：在预训练的主体之后，在把基座模型变成助手的监督阶段之前。这个词覆盖两种操作，值得分开。

第一种是在一份更丰富、仍含通用文本的混合上的晚期阶段，学习率在衰减。Llama 3 把这样一个阶段当作一件仪器。为了评判一个候选数据集，其作者*退火*（anneal）一个训练到一半的模型：他们在 400 亿个词元上把学习率衰减到零，其中 30% 来自候选、70% 来自默认混合，并评测出来的东西 :cite:`Grattafiori.Dubey.Jauhri.ea.2024`。OLMo 2 把它的第二阶段称为中期训练。该阶段占用整次运行计算的 5% 到 10%。它在 500 亿到 3,000 亿个词元上训练，大约一半是过滤过的网络文本，其余是论文、百科条目、指令数据和数学，同时速率线性衰减到零 :cite:`OLMo.2025`。Olmo 3、Qwen3 和 SmolLM3 的晚期阶段属于同一类 :cite:`OLMo3.2025,Yang.Li.Yang.ea.2025,Bakouch.Patino.Lozhkov.ea.2025`，:numref:`tab_lm_cpt_stages` 列出它们。

第二种操作改变格式和任务。SmolLM3 的*推理阶段*（reasoning stage）取上述一切之后的基座模型，在 350 亿个词元的推理轨迹上训练它，其中包括我们的实验臂所抽取的那个集合。它把它们读四遍，用聊天格式，并且完全没有通用文本。在 :numref:`tab_lm_cpt_stages` 所列的两条性质上，它就是我们的实验臂 A，词元几乎多两千倍。

:已发布模型的晚期预训练阶段以及本节的两个实验臂，按决定一个阶段在通用文本上付出什么的两条性质。
:label:`tab_lm_cpt_stages`

| 阶段 | 词元 | 混合中的通用文本 | 数据中的聊天标记 |
|---|---|---|---|
| Llama 3，退火实验 | 400 亿 | 70% 默认混合 | 未陈述 |
| OLMo 2，阶段 2 | 每次运行 500 亿到 3,000 亿 | 大约一半网络，加上论文和百科 | 未陈述 |
| Qwen3，阶段 2 | 大约 5 万亿 | 未发表 | 未发表 |
| Olmo 3，阶段 2 | 1,000 亿 | 三分之一网页和论文 | 否：测试过并去掉 |
| SmolLM3，阶段 3 | 1.1 万亿 | 63% 网络 | 未陈述 |
| SmolLM3，推理阶段 | 1,400 亿（4 × 350 亿） | 无 | 是 |
| 本节，实验臂 A | 8,000 万 | 无 | 是 |
| 本节，实验臂 B | 8,000 万 | 25% 网络 | 是 |

### SmolLM3 的轨迹（The SmolLM3 Trajectory）

一张配方表说出做了什么。每个阶段对模型做了什么，长期以来只能从最终模型来评判。SmolLM3，一个 30 亿参数的模型，属于少数让我们能看的发布。其作者在每个阶段末尾发布了一个检查点，连同每一阶段的配置和训练日志。我们读其中六个。三个是预训练阶段的末尾。两个是把窗口从 4K 延长到 32K、再延长到 64K 个词元的阶段，输出里的 LC 32K 和 LC 64K。最后一个是推理阶段的末尾，仓库称之为中期训练。随后监督阶段的检查点不再是基座模型，我们把它们放在一边。

每个检查点用实验臂的仪器来读。

- `cloze` 是一套六个任务的完形填空套件上的平均准确率。五个是实验臂的那些，MMLU 取代 SciQ。
- GSM8K 用两种格式来问，带实验臂的那些列。这里聊天预算是 4,096 个新词元，是实验臂的四分之一。
- 每字节比特（bits per byte）（:numref:`subsec_lm_bpb`）是以比特计的损失除以文本的字节，一个不依赖于分词器的单位。它们在网络文本上、在科学论文上、在书的留出章节上，以及在我们 500 条留出轨迹各自的前 2,048 个词元上测量。
- 三个检查点还得到一项更难的测试：MATH-500 :cite:`Lightman.Kosaraju.Burda.ea.2024` 中答案是一个数的 376 道题，补全格式里四个演算例子 :cite:`lewkowycz2022solving`，以及 8,192 个词元的聊天预算。

一条告诫属于输出的最后一列。推理阶段在 OpenThoughts3 上训练，因此留出轨迹——我们的实验臂从未见过——是最后一个检查点的训练文档。因此图把它们标为 “traces (seen)”。对那个检查点，这一列测量的是对它自己训练数据的拟合。它学会了什么，必须在 GSM8K 和 MATH-500 上评判，它们是测试集，并保留两者已经公开多年这一保留（:numref:`subsec_lm_eval_contamination`）。

列 `tokens` 从已发表的配置重建，即步数乘以一步的 236 万个词元，加上推理阶段的 1,400 亿，`ctx` 是训练窗口。输出的第二块是 MATH-500。

```{.python .input #continued-pretraining-smollm3}
%%tab pytorch
SMOLLM3_STAGES = ('stage1', 'stage2', 'stage3', 'lc32k', 'lc64k', 'mid')
traj = d2l.smollm3_trajectory(SMOLLM3_STAGES)
pct = lambda v: f'{100 * v:.0f}'
cols = {'cloze': lambda v: f'{100 * v:.1f}',
        **dict.fromkeys(['8-shot', '4-shot', 'chat', 'forced', 'cut'], pct),
        **dict.fromkeys(['web', 'science', 'book', 'traces'], '{:.3f}'.format)}
if len(traj.table):  # nothing but the label while the result is pending
    print(traj.table.to_string(index=False, formatters=cols))
    math500 = d2l.answer_table(traj, 'math500')  # the gate's harder rung
    if len(math500):
        head = f'MATH-500 (n = {math500["n"].max()})'
        print(math500.drop(columns='n').rename(  # Minerva prompt: 4 shots
            columns={'checkpoint': head, '8-shot': '4-shot'})
              .to_string(index=False, formatters=cols))
    d2l.plot_smollm3(traj)
```

顺着各列往下读，有三件事抓住眼睛。8-shot 得分穿过预训练阶段攀升，聊天得分在第一个长上下文阶段从无到有出现，而在最后一个检查点，几乎一切同时移动。在我们解释行与行之间的差别之前，我们想要它们的区间。下一个单元格给出相邻检查点之间的变化：准确率以百分点计，题目配对，每字节比特以百分比计，文档配对，并在 95% 区间排除零处加星。

```{.python .input #continued-pretraining-stage-deltas}
%%tab pytorch
deltas = d2l.stage_deltas(traj)
ci = lambda r, k, d: (f'{r[k]:+.{d}f} [{r[k + "_lo"]:+.{d}f}, '
                     f'{r[k + "_hi"]:+.{d}f}]')
star = lambda r, k: f'{r[k]:+.1f}' + ('*' if r[k + '_lo'] > 0
                                      or r[k + '_hi'] < 0 else '')
row = lambda name, cells, ws: f'{name:<14}' + ''.join(
    f'{c:<{w}}' for c, w in zip(cells, ws)).rstrip()
gsm = ('gsm8k_completion', 'gsm8k_chat', 'gsm8k_forced')
ws = (21, 15, 15, 15)  # cloze to 0.1 points, GSM8K whole points
print(row('Δ points', ['cloze [95% CI]', 'GSM8K 8-shot', 'GSM8K chat',
                       'chat, forced'], ws))
for r in deltas.to_dict('records'):
    print(row(r['transition'], [ci(r, 'cloze', 1)]
              + [ci(r, k, 0) for k in gsm], ws))
math_deltas = d2l.answer_deltas(traj, 'math500')  # S3 → LC64K, LC64K → mid
if len(math_deltas):
    print(row('Δ points', ['', 'MATH 4-shot', 'MATH chat', 'chat, forced'],
              ws))
    for r in math_deltas.to_dict('records'):
        print(row(r['transition'], [''] + [ci(r, k, 0) for k in (
            'completion', 'chat', 'forced')], ws))
domains = ('web', 'science', 'book', 'traces')
print(row('Δ BPB, %', domains, (10,) * 4) + '  * 95% CI excludes 0')
for r in deltas.to_dict('records'):
    print(row(r['transition'], [star(r, d) for d in domains], (10,) * 4))
```

我们按次序走过各阶段。

*预训练阶段。* 从第一阶段到第二阶段，混合中数学的份额从 3% 升到 10%，在第三阶段升到 13%，现在带有指令和推理数据 :cite:`Bakouch.Patino.Lozhkov.ea.2025`。带八个例子的 GSM8K 跟随：19%、41%、70%。第三阶段，即衰减，是唯一改善一切的阶段。完形填空均值上升 2.5 个百分点，每字节比特在网络文本、论文和书上下降 2% 到 7%。

*长上下文阶段。* 这 1,000 亿个词元把完形填空均值和 GSM8K 的 8-shot 得分留在原处：两者的变化都小于它们的区间。通用文本上的每字节比特上升十分之几个百分点。在 MATH-500 上，补全得分上升 5 个百分点，区间向下到达 1。聊天列从 0 跳到 65%，这不是能力上的跳跃。在阶段 3 末尾，模型回答一个聊天问题会不停地想，99% 的回复被截断。一个阶段之后它关闭那个块并回答。为什么更长的窗口会教会一个模型停止思考？我们从外面说不清，但窗口是一个不太可能的教师。两个长上下文阶段也都提高了其混合中数学、代码和推理数据的份额 :cite:`Bakouch.Patino.Lozhkov.ea.2025`，而推理数据只在一个阶段之前才进入配方。它以什么格式到来，已发表的描述没有说。我们能说的是，格式是在这里学会的，8-shot 列显示算术在此之前就已经在了。

*推理阶段。* 在通用文本上，最后阶段是昂贵的。完形填空均值下降 7 个百分点，六个任务每一个都下降，大约 5 到 10 个百分点（图中的细线）。每字节比特在网络文本和论文上上升大约 30%，在书上大约 70%，正是我们的实验臂 A 把其损失抬高 7% 的那些章节。在轨迹上——该阶段已经给模型看过四次——它们下降 30%。

该阶段作为回报给了什么？在补全格式里，GSM8K 上升 7 个百分点。在聊天格式里它没有上升：之前 72%，之后 68%，一个区间包含零的差别。其他列说出原因。中位回复从大约 800 个词元长到大约 2,500，被截断回复的份额从 7% 到 30%。在确实结束的回复里，大约 96% 是对的，对照之前的 77%。有强制答案时，准确率从 83% 升到 92%，这 9 个百分点的变化被分辨出来：其区间排除零。

模型学会了想三倍那么久。在小学题上、在 4,096 个词元之内，这没有用处，模型需要被告知停下。在 MATH-500 更难的题上，预算加倍，更长的思考算数：聊天得分上升 12 个百分点，强制得分上升 14，而补全得分停在原处。

因此预算是得分的一部分。同样两个检查点是平局，或相差 9 个百分点，或相差 12，取决于任务，以及当一条回复的词元用尽时它仍在思考该怎么处理。解码也属于得分。在一次我们没有展示的运行里，用贪心解码代替抽样，GSM8K 上的同一比较出来是 15 个百分点的损失，区间排除零。一次不陈述预算、解码以及对被截断回复的处理的推理模型比较，没有说出它测量了什么。

放在我们四个实验臂旁边，推理阶段看起来熟悉。它是 SmolLM3 没有通用文本的那一个阶段，也是其通用文本上的损失超过百分之一的一个分数的那一个。第三阶段，带 63% 网络文本，在它加上数学时什么都没有丢掉。实验臂 A 和 B 在小规模上显示了同样的对照，它们是回放做什么的证据，因为它们在此外什么都不差。轨迹不能告诉我们回放本会让 SmolLM3 免于这份损失，因为没有人把该阶段跑两遍。这份损失也不是推理数据本身的价格。Olmo 3 把思考轨迹和指令数据——词元的 8% 和 6%——放进一个带三分之一通用文本的阶段。其作者报告，基座模型随后在他们的每一项度量上都比没有它们时得分更好 :cite:`OLMo3.2025`。

### 校准（Calibration）

网络文本上上升三分之一的损失可以意味着两件事。模型可能丢掉了知识，使得正确词元不再排得很高。或者它可能知道得和以前一样多，却变得对自己太有把握，把那么多概率放在它的第一选择上，使得每一次失误都很昂贵。两者要求不同的修补，并且它们可以在不做任何训练的情况下被区分开。

工具是 :numref:`subsec_lm_hf_generate` 的温度，一个在 softmax 之前去除 logit 的常数。高于一的温度把每一项预测压平，低于一的温度把它削尖。没有温度改变词元的次序，因此它能修补置信，此外什么都不能。是否有置信可修补，显示在一段文本上的两个平均里：损失，即模型遇见的惊讶，以及其预测的熵（entropy），即它预期的惊讶。以 $\lambda$ 表示温度的倒数，两者由一个恒等式拴在一起，

$$\textrm{mean loss} - \textrm{mean entropy} = \lambda\,\frac{\textrm{d}}{\textrm{d}\lambda}\,\textrm{mean loss},$$

练习 :exref:`ex_lm_continued_pretraining-calibration` 用两行把它推导出来。在温度一处读它。一个熵等于其损失的模型，坐在损失的一个驻点上，那是它的极小值，因为损失对 $\lambda$ 是凸的：没有温度能改善它，我们称该模型在那段文本上是*校准的*（calibrated）。一个熵低于其损失的模型，预期的惊讶少于它遇见的。右边是正的，因此更小的 $\lambda$，即更高的温度，降低它的损失。

单元格取推理阶段前后的检查点，以及三种文本：网页、书和轨迹。对每一种，它打印以每个词元奈特计的损失和平均熵，以及最可能预测正确的词元份额（`top-1`）。然后是网格 0.8、1、1.25、1.5 和 2 上损失最低的温度（`best T`）、该温度下的损失，以及在 `recovered` 下，这一温度收回该阶段损失上升的份额。图显示全部六个检查点和全部四种文本的熵对损失。

```{.python .input #continued-pretraining-smollm3-calibration}
%%tab pytorch
calib = d2l.smollm3_calibration(traj)
show = calib[calib['checkpoint'].isin(['LC 64K', 'mid-training'])
             & calib['domain'].isin(['web', 'book', 'traces'])]
three = '{:.3f}'.format
if len(show):  # empty while the trajectory is pending
    print(show.to_string(index=False, na_rep='–', formatters={
        'loss': three, 'entropy': three, 'top-1': three,
        'best T': '{:g}'.format, 'loss at best T': three,
        'recovered': lambda v: f'{100 * v:.0f}%'}))
    d2l.plot_smollm3_calibration(calib)
```

在推理阶段之前，模型在通用文本上是校准的。它的熵和损失相符到 0.01 奈特以内，网络文本上 2.17，书上 1.71，最好温度是 1。在图上，五个更早的检查点对网络文本、论文和书都落在对角线上。

在该阶段之后，模型预期网络文本每个词元 1.66 奈特的惊讶，遇见 2.88。在书上它预期 0.98，遇见 2.94。这是大规模的过度自信，更高的温度确实有帮助：网络文本上 1.25，书上 1.5。但它只收回上升的四分之一到三分之一。其余超出一个温度所能及，其中许多是排序。最可能的词元在网络文本上 46% 的时候是对的，此前是 52%，没有温度改变哪个词元排第一。于是两种读法都是真的，我们可以给出它们的大小。推理阶段在通用文本上付出的损失里，四分之一到三分之一是一个数就能修补的置信。更大的部分不是。

置信从哪里来？最后一行回答。在轨迹上，该阶段之后模型有 0.71 的损失和 0.70 的熵：在它的训练文本上它是校准的。轨迹远比网页可预测。该阶段在 1,400 亿个词元里没有给模型看别的，模型学会了对它们正确的置信，并把它带到它在那里是错的文本上。

这项诊断除了前向传播什么都不需要，并且适用于任何被继续或微调过的模型。在旧文本上比较熵与损失，并找出最好温度，然后再从更高的损失得出忘掉了什么的结论。

### 存储结果与一次现场检查（Stored Results and a Live Check）

这一部分的每一个数都来自存储的结果，因为六个检查点、每个数千条抽样回复要许多小时。存储的结果应当可以检查，因此最后一个单元格把其中一些再生成一遍。它加载推理阶段两侧的两个检查点，并在存储的设定下，用两种格式回答 500 道 GSM8K 题的前 32 道。这 32 道在一个批量里回答，正如存储运行里那样，这一点要紧。在 bf16 下，一条回复的 logit 轻微依赖于与它共享批量的那些回复（:numref:`subsec_lm_nondeterminism`），并且尽管每一道题有它自己的抽样种子，种子固定的是随机数，不是 logit。一个朝另一边落下的几乎平局，会改变一条回复的其余部分。单元格打印带 95% 区间的现场准确率、同样 32 道题上的存储准确率，以及全部 500 道上的存储准确率。

```{.python .input #continued-pretraining-smollm3-live}
%%tab pytorch
# 32 items in one batch, as the committed run batched them (bf16 decoding
# depends on the batch); two batches would take over 15 minutes
live = d2l.smollm3_gsm8k(['lc64k', 'mid'], n=32)
gsm = traj.answers[traj.answers['task'] == 'gsm8k']
mean = lambda d: d.groupby(['checkpoint', 'format'])['score'].mean()
same = mean(gsm[gsm['item_id'].isin(set(live['item_id']))])
committed, n = mean(gsm), live['item_id'].nunique()
pc = lambda v: '–' if math.isnan(v) else f'{100 * v:.0f}%'  # – : pending
print(f'{"checkpoint":<14}{"format":<8}{f"live (n = {n}) [95% CI]":<24}'
      f'{"committed: same items":<23}all items')
for (name, fmt), g in live.groupby(['checkpoint', 'format'], sort=False):
    lo, hi = d2l.wilson_ci(g['score'].sum(), len(g))
    now = f'{100 * g["score"].mean():.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]'
    then = [pc(c.get((name, fmt), math.nan)) for c in (same, committed)]
    label = {'completion': '8-shot'}.get(fmt, fmt)
    print(f'{name:<14}{label:<8}{now:<24}{then[0]:<23}{then[1]}')
```

在同样的题上，现场准确率和存储准确率在全部四行里相符。这在产生存储运行的那类 GPU 上成立；在另一类上，几乎平局可能朝不同方向落下。全部 500 道题上四个准确率里有三个落在这 32 道的区间之内，最后一个检查点的聊天得分高出其区间两个百分点。三十二道题给出大约两侧各 16 个百分点的区间，这 32 道碰巧对那个检查点是难题，四个 95% 区间里有一次几乎未中，不是惊慌的理由。单元格确立的是更窄也更坚实的：存储的回复可以再生成。

推理阶段的一项代价逃过了本节的每一件仪器。SmolLM3 的作者发现模型变得更不擅长使用长输入。他们把这份损失追溯到推理阶段，并发布了两个检查点的加权平均来撤销它 :cite:`Bakouch.Patino.Lozhkov.ea.2025`。所涉能力只有一个阶段那么老。它来自长上下文阶段的 1,000 亿个词元，:numref:`sec_lm_long_context` 在参考模型上运行这样一个阶段。对那些阶段，我们测量了它们留下未动的，以及在它们里面出现的聊天格式。它们是为了什么——使用一个十六倍长的窗口——我们完全没有测试。

## 小结

一个在新文本上被继续的完毕模型，很快学会新领域，并在其最初几步之内开始遗忘通用文本。我们把两者测量为增益和遗忘，即对照基座模型的留出损失之差，带有对文档的区间。忘掉多少取决于模型移动的方向，回放告诉优化器哪些方向代价高：在 Qwen3-0.6B-Base 上，四分之一的回放保住推理轨迹上增益的 97%，遗忘只有五分之一，并且在两项上都比十倍更低的学习率更好。调度在开始时要紧，那里一个冷的优化器需要预热或其存储的矩，但没有一种调度收回数据所造成的。实验臂学会的是一种使用模型所知道的东西的格式，并且需要正确的仪器才能看见这一点：损失，在完形填空套件移动不超过两个种子之差的地方，以及对生成的答案，一个陈述出来的预算、解码和停止清单。SmolLM3 的公开阶段在全规模上显示同样的权衡，那里没有通用文本的那一个阶段把通用文本的每字节比特抬高 30% 到 70%，其中四分之一到三分之一经由一个温度就能修补的过度自信。

## 练习

1. **一个权重的前沿。** 在一个权重的模型里，归一化的增益和遗忘满足 $\gamma = 2\sqrt{\phi} - \phi$。
    1. 证明曲线是凹的。从哪个 $\phi$ 起，再多一个单位的遗忘换回的增益少于一个单位，那时模型已经走了多远？
    1. $\ell_{\textrm{d}}$ 上的梯度流从基座模型出发，并在时刻 $u$ 停止。证明它结束在同一条曲线上，并用 $u$ 表达 $s$。对 $h_{\textrm{g}} = 10\,h_{\textrm{d}}$，哪个回放份额结束在与停在 $s = 1/2$ 的流相同的点？
    1. 两次没有回放的运行给出穿过原点的一条凹曲线上的点 C 和 A，C 遗忘更少。证明从 C 到 A 的弦位于它们之间的曲线上或之下，并且从原点穿过 C 的直线位于 C 之外的曲线上或之上。为什么第二条直线作为对一次带有回放的运行的测试没有用？

1. **同样形状的曲率。** 考虑有若干权重的二次模型。
    1. 通过把混合的梯度设为零，推导 $\boldsymbol{\theta}_r$。
    1. 证明对 $\mathbf{H}_{\textrm{g}} = c\,\mathbf{H}_{\textrm{d}}$，回放解位于从基座到 $\boldsymbol{\theta}_{\textrm{d}}$ 的直线上。由此得出，对 $\mathbf{H}_{\textrm{d}} = \mathbf{I}$，回放相对提早停止什么都不提供。
    1. 在正文的例子里，把领域的最优点换成 $(1, 0)$，然后换成 $(0, 1)$。在每一种情形里回放能做什么？用一句话陈述一个领域的哪条性质决定回放帮助多少。

1. **预热与噪声超额。** SGD 在 $\tfrac12 h\theta^2$ 上运行，梯度噪声方差为 $\sigma^2/b$。它从极小值出发，其学习率在 $w$ 步上从零线性升到 $\eta$。
    1. 推导 $\theta$ 的方差 $v_t$ 的递推 $v_{t+1} = (1 - \eta_t h)^2 v_t + \eta_t^2\sigma^2/b$。
    1. 证明当 $\eta h w \ll 1$ 时，预热结束时的超额损失是 $\eta^2 w$ 阶，而当 $\eta h w \gg 1$ 时，它趋近平稳值 $\eta\sigma^2/4b$，是 $\eta$ 阶。
    1. 两次运行的峰值速率相差十倍。每一种区制预言它们隆起的哪个比值？我们测到 3 到 4。这对我们实验臂的隆起说明什么？
   :exlabel:`ex_lm_continued_pretraining-warmup`

1. **冷重启的第一步。** AdamW 以两个矩都为零并带偏差校正开始。
    1. 证明第一次更新把每一个权重沿与其梯度符号相反的方向移动 $\eta$，只要梯度相对 $\epsilon$ 很大。
    1. 在参考运行的平稳阶段，一次更新的 RMS 略小于学习率的四分之一（:numref:`sec_lm_reference_model`）。实验臂 `cold` 的第一步比那个阶段的一步大多少倍？点名除了大小之外，这一步与带温暖矩的一步不同的第二条性质。
    1. 取 $\beta_2 = 0.95$，多少步之后二阶矩把它第一个梯度的权重降到 $1/e$？10 步的线性预热把第一步乘以 0.1。用这两个数解释，为什么带预热的实验臂在小规模表里没有隆起，而 `cold` 和 `cold-plateau` 有。
   :exlabel:`ex_lm_continued_pretraining-cold`

1. **熵、损失与温度。** 一个模型从 logit $z_v$ 预测 $p_\lambda(v) \propto \exp(\lambda z_v)$，其中 $\lambda$ 是温度的倒数。
    1. 对一个目标为 $y$ 的词元，用 $z$ 和 $\log\sum_v \exp(\lambda z_v)$ 写出 $p_\lambda$ 的损失和熵，并证明它们的差是 $\lambda$ 乘以损失关于 $\lambda$ 的导数。对一段文本取平均给出正文的恒等式。
    1. 证明平均损失对 $\lambda$ 是凸的。由此得出，在最好温度处平均熵等于平均损失。
    1. 在推理阶段之前，SmolLM3 在轨迹上有 1.02 奈特的损失和 0.88 的熵，然而我们网格上的最好温度是 1。这是矛盾吗？从恒等式估计最好温度位于哪个方向，并说出为什么网格显示不出它。
    1. 温度缩放是对一个未校准分类器的标准修补 :cite:`Guo.Pleiss.Sun.Weinberger.2017`。它收回了推理阶段在通用文本上付出的损失的四分之一到三分之一。描述一个它会全部收回的模型，以及一个它什么都收不回的模型。
   :exlabel:`ex_lm_continued_pretraining-calibration`

1. **停止与打分器。** 一个模型用文本 `She has 18 dollars. The answer is 18` 回答一个 8-shot 提示的最后一个问题，后面跟着一个换行、`</think>`、一个框起来的 18、`<|im_end|>`，然后是新的一行 `Q:`，带一个含有数 12 和 5 的问题。
    1. 若生成只在词元预算处停止，一个取回复最后一个数的打分器抽出什么？若它在 `Q:` 处停止呢？
    1. 一个评测框架施加模式 `The answer is (\-?[0-9\.\,]+).` 并取第一组。它从上面的回复抽出什么？若模型在 18 之后写了一个句号，它会抽出什么？解释差别，并修补这个模式。
    1. 为一个在本节聊天格式的文档上被继续的基座模型，写出停止字符串的清单。其中哪些对聊天格式本身会是错的？
    1. 一个实验臂泄漏回复的份额是 20%，其准确率比基座低 5 个百分点。描述决定泄漏是否为原因的那张表，以及它能显示的两种结果。

1. [code] **回放份额。** 二次模型预言增益和遗忘如何随回放份额 $r$ 移动。
    1. 在运行任何东西之前，为两个权重的例子画出遗忘和增益对 $r$ 的草图。回放的第一个十分之一在哪里发挥它的大部分效应？
    1. 在 $r \in \{0, 0.1, 0.25, 0.5\}$ 上运行小规模实验。当环境变量 `D2L_RERUN` 被设为 `cpt-t1` 时，带 `ARMS_T1` 的单元格训练而不是加载存储的结果，并且它那时训练 `ARMS_T1` 的每一个实验臂，因此把字典缩减到实验臂 A 以及带有其份额的三份实验臂 B 的副本。每个实验臂保持一个文件夹 `../data/lm/rerun/ch21/cpt/t1-<arm>`，记录其配置，库拒绝把另一种配置训练进去，因此给新实验臂它们自己的名字，例如 `B10` 和 `B50`。
    1. 用 `d2l.forgetting_gain` 计算增益和遗忘，并把它们连同区间对 $r$ 作图。遗忘是否如模型所说在小份额处下降最快？在 $r = 0.5$ 的实验臂，在相等总词元下、以及在相等领域词元下，是否仍位于其他实验臂的弦之上？对第二种比较，在实验臂 A 的 `domain_tokens` 与回放实验臂末尾相匹配的那一步，从 `t1.logs` 读取实验臂 A 的损失。日志持有每个实验臂在每第五步的三个损失。

1. **一个用于长输入的阶段。** SmolLM3 的长上下文阶段把它的完形填空得分留着未变，它的推理阶段把它们降低。设计一个阶段，用本节的选择，教会参考模型 16K 个词元的窗口。
    1. 流的哪一份份额应当是长文档，哪一份是短回放？每一个极端会付出什么？
    1. 你会从哪个状态出发，用哪种调度？
    1. 点名两项测量，它们会在运行的第一个十分之一之内显示该阶段损害模型此前能做的，以及一项会显示它用上了更长窗口的测量。:numref:`sec_lm_long_context` 实施这样一个阶段。

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §21.4]{.kicker}

一个新领域在模型所知道的东西上付出什么代价<br>**重新预热 · 回放 · 增益对照遗忘 · 中期训练阶段 · 校准**
:::
:::

::: {.slide title="一个被继续训练的完毕模型"}
[问题]{.kicker}

Qwen3-0.6B-Base 在推理轨迹上被继续：一个问题，然后是聊天标记之间一段长的边想边说的解答。15 步之后，大约是其预训练词元的一千万分之一：

@!continued-pretraining-opening

::: {.d2l-note .rule}
新领域学得快，旧文本上的损失立刻上升，六个多项选择任务什么都看不见。两项决定是我们的：学习率，它必须重新开始，以及数据，那里一份旧文本的份额（*回放*）决定忘掉多少。
:::
:::

::: {.slide title="一次继续运行冷启动"}
[调度]{.kicker}

一个发布的模型只有权重。它的学习率已经衰减到零，它的 AdamW 矩不在文件里。

- **冷的优化器：** 在它的第一步，Adam 把一个梯度除以它自己的幅度，因此每一个权重移动完整的学习率。在一次运行的平稳阶段，典型的移动不到速率的四分之一。预热把最初的移动保持得很小。
- **速率本身：** 在恒定速率 $\eta$ 下，权重在一个极小值周围涨落。对二次损失上的 SGD，损失超过其极小值
  $$\mathbb{E}[\ell] - \ell^* \approx \frac{\eta\,\textrm{tr}\,\boldsymbol{\Sigma}}{4b}$$
- **预言：** 在一次继续运行的早期，*旧*数据上的损失上升，并且在更高的峰值速率下上升得更多。这就是*重新预热隆起*。

::: {.d2l-note}
一次在恒定阶段保存了其完整状态、包括矩的运行，可以从它继续，两个问题都没有。一个发布的模型不提供这样的状态。
:::
:::

::: {.slide title="一个权重下的增益与遗忘"}
[二次模型]{.kicker}

基座坐在 $\theta = 0$，通用损失 $\tfrac12 h_{\textrm{g}}\theta^2$ 的一个极小值。领域损失 $\tfrac12 h_{\textrm{d}}(\theta - \Delta)^2$ 想要 $\theta = \Delta$。一次运行结束在路程的一个分数 $s$。

- **遗忘**（通用损失的上升，作为其在 $s = 1$ 处的值的分数）：$\phi = s^2$。**增益**（领域损失的下降，同样归一化）：$\gamma = 2s - s^2$。
- **前沿**，给定遗忘下的最大增益，不含两个曲率，也不含距离：
  $$\gamma = 2\sqrt{\phi} - \phi$$
- **凹**，斜率 $1/\sqrt{\phi} - 1$：十分之一的路程用 1% 的遗忘给出 19% 的增益，一半路程用 25% 给出 75%。

::: {.d2l-note .rule}
基座在旧损失的一个极小值上，那里那个损失是平坦的。离开的最初几步几乎是免费的，最后几步是昂贵的。有一个权重时，回放和提早停止选取同一条曲线上的点。
:::
:::

::: {.slide title="两个权重：回放在平坦处走得很远"}
[二次模型]{.kicker}

份额为 $r$ 的回放最小化 $(1 - r)\,\ell_{\textrm{d}} + r\,\ell_{\textrm{g}}$：两个最优点的一个平均，每一个按其份额和其曲率加权。

::: {.cols .vc}
::: {.col}
- **例子：** 通用损失的曲率是 10 和 0.1，领域损失是 1 和 1，领域最优点是 $(1, 1)$。
- **$r = 0.25$ 的回放：** 陡的权重走路程的 23%，平坦的走 97%。**提早停止**把两者移动同样的分数。
- **在遗忘 0.2 处：** 回放有可能增益的 0.66，提早停止有 0.36。
- **前沿：** 没有哪个点在同样遗忘下比回放有更多增益。
:::

::: {.col .fig}
@!continued-pretraining-quadratic[out=2]
:::
:::

::: {.d2l-note .rule}
回放并不把模型拉住。它告诉优化器旧损失在哪些方向上陡，模型就在其他方向上走得很远。
:::
:::

::: {.slide title="一个作为种子与步号的函数的混合"}
[回放流]{.kicker}

每个窗口抛一次硬币，使每条流里的位置依赖于此前每一次抛掷，一次恢复的运行于是读到别的数据。

- **计数：** 在第 $t$ 步，每条流的窗口数是多项的，来自由运行的种子和 $t$ 播种的生成器。计算它不需要更早的步。
- **位置：** 一条流在第 $t$ 步的游标是其计数的前缀和，每条流保持它自己打乱的次序。

@!continued-pretraining-mix-check

::: {.d2l-note}
128 个窗口的四分之一是 32，每个批量上下大约 5。一个带有回放的实验臂读到与没有回放的实验臂相同的领域窗口，次序相同，并且只走完四分之三那么多。
:::
:::

::: {.slide title="作为配对估计的增益与遗忘"}
[测量]{.kicker}

- **增益：** 基座在留出领域文本上的损失减去继续模型的损失。**遗忘：** 继续模型在通用文本上的损失减去基座的损失。两者都以每个词元奈特计。
- **区间：** 一篇文档的词元并不独立，因此整篇文档被重抽样，基座和每一个实验臂用同样的重抽样。于是每一个差都是配对的。
- **在植入数据上的测试：** 每个集 400 篇编造的文档，以及一个在领域集上好 0.05 奈特每词元的实验臂。

@!continued-pretraining-estimator-check
:::

::: {.slide title="一条推理轨迹是一段对话"}
[四次运行]{.kicker}

每一篇训练文档都是一段聊天对话。最短的之一，其大部分演算被省略：

- **用户轮：** `<|im_start|>user`，问题（Alex 有 4 件新衬衫，Joe 比 Alex 多 3 件，Ben 比 Joe 多八件；Ben 有多少件？），然后 `<|im_end|>`。
- **助手轮：** `<|im_start|>assistant`，然后 `<think>` 和演算，在一条长轨迹里是数百到数千个词元。
- **结束：** `</think>`，框起来的答案 15，以及 `<|im_end|>`。

::: {.d2l-note}
模型连同推理一起学会这条尾巴。每一篇文档都关闭它的思考块，因为一个在被截断的轨迹上训练的模型会写出永远想不完的回复。
:::
:::

::: {.slide title="数据：长轨迹与短解答"}
[四次运行]{.kicker}

@!continued-pretraining-data

- **60% 的词元**是来自 OpenThoughts3-1.2M 的至多 8,192 个词元的完整轨迹，那里 QwQ-32B 为 75,000 个问题各写了 16 份解答。**40%** 是 Qwen3-8B 为 GSM8K、MATH 和 AQuA-RAT 的人类撰写训练问题所写的短解答，只有在答案与参考一致时才保留。
- **过滤器：** 与 GSM8K 或 MATH-500 的一道测试题共享连续 13 个词的文档被丢掉。
- **三个评测集：** 留出轨迹（新领域）、FineWeb-Edu（通用文本），以及本书的留出章节，没有任何实验臂在其上训练。
:::

::: {.slide title="Qwen3-0.6B-Base 上的四个实验臂"}
[四次运行]{.kicker}

所有实验臂从同样的权重出发，在 305 步里读 8,000 万个词元，带 10 步预热、衰减到峰值十分之一的余弦衰减，以及新鲜的矩。

::: {.d2l-note}
实验臂 A′ 不测量任何新东西。它与 A 的距离，是任何其他差别要有意义所必须超过的大小。
:::

| 实验臂 | 峰值学习率 | 回放 | 数据次序 | 角色 |
|---|---|---|---|---|
| A | $10^{-4}$ | 0 | 种子 0 | 朴素继续运行 |
| B | $10^{-4}$ | 25% | 种子 0 | 回放 |
| C | $10^{-5}$ | 0 | 种子 0 | 走得更少因而忘得更少 |
| A′ | $10^{-4}$ | 0 | 种子 1 | 那把尺子 |
:::

::: {.slide title="更多速率，两者都更多"}
[结果]{.kicker}

@!continued-pretraining-arms[out=2]

::: {.d2l-note}
轨迹损失 1.66 → 1.35（A）和 1.40（C）。网络损失 2.65 → 2.86（A）、2.70（C）和 2.69（B，带回放）。A 和 A′ 相符到 0.002。书——没有实验臂在其上训练——也上升，0.14 奈特（A）、0.08（B）和 0.04（C）：网页的回放保护网页最好。
:::
:::

::: {.slide title="向基座模型提问：一条回复在哪里结束"}
[评测]{.kicker}

一个在聊天格式文档上训练过的模型，可能用那些文档的尾巴（一个关闭的思考块、一个框起来的答案、轮结束标记）结束一个朴素的 8-shot 答案，然后继续写。

1. **停止**生成，在提示的分隔符（`Q:`）处、在文档结束词元处，以及在模型可能见过的每一个聊天标记处。
2. **打分**只对停止之前的文本。
3. **报告**在一个聊天标记处结束的回复份额，并在归咎于它们之前检查那些回复是否更不准确。

::: {.d2l-note}
lm-evaluation-harness 的 GSM8K 任务在分隔符、文档结束词元和轮结束标记处停止；OLMES 加上一个空行。本节加上轮开始标记和两个思考标记。
:::
:::

::: {.slide title="一次泄漏，两种结果"}
[评测]{.kicker}

::: {.d2l-note .warn}
同样的泄漏付出一切或什么都不付，取决于停止和打分器。每当一个见过聊天格式文本的模型被用朴素提示提问时，去寻找它。
:::

| | Olmo 3：带聊天标记的一个阶段之后的基座模型 | 本节：四个实验臂 |
|---|---|---|
| 症状 | 推理时写出聊天标记 | 最多 3% 的 8-shot 回复在一个聊天标记处结束 |
| 停止与打分器 | 答案再也无法被解析 | 生成在标记处停止；对其之前的文本打分 |
| GSM8K | 49 → 0 | 8-shot 低 2 到 4 个百分点，区间包含零 |
| 泄漏的回复 | 未报告 | 每个实验臂 500 条里 1 到 16 条，太少而不能单独站开 |
| 补救 | 从数据中去掉标记 | 在每一个聊天标记处停止，并保留检查 |
:::

::: {.slide title="GSM8K：学会了一种格式，没有获得算术"}
[结果]{.kicker}

500 道测试题。8-shot：贪心，256 个新词元。聊天：一个用户轮，16,384 个新词元，抽样（温度 0.6、top-p 0.95、top-k 20）；一条被截断或让其思考块开着的回复没有答案。强制：这样一条回复被关闭并被要求给出一个数。

::: {.d2l-note}
在聊天里，A、B 和 A′ 增益 52 到 56 个百分点，C 增益 23。在 8-shot 格式里，每一个实验臂都低 2 到 4 个百分点，区间包含零。
:::

| 模型 | 8-shot | 聊天 | 聊天，强制 | 在预算处截断 | 思考块开着 |
|---|---|---|---|---|---|
| 基座 | 60% | 12% | 14% | 72% | 0% |
| A | 57% | 64% | 64% | 1% | 1% |
| B | 57% | 65% | 65% | 1% | 1% |
| C | 58% | 35% | 52% | 0% | 27% |
| A′ | 58% | 68% | 68% | 1% | 1% |
:::

::: {.slide title="重新预热隆起随速率增长"}
[结果]{.kicker}

隆起：网络损失相对其起始值在最初 40 步里的最大上升，只有当损失再次下降超过 0.01 奈特时才计入。

@!continued-pretraining-bump-table

::: {.d2l-note .warn}
十倍的速率给出三到四倍的隆起，不是十倍。实验臂 B，带有同样的速率和同样的冷优化器，没有隆起：早期上升的大部分是遗忘。实验臂 A 和 A′ 结束时*高于*它们的隆起，衰减什么都没有归还。数据拿走的，只有数据能归还。
:::
:::

::: {.slide title="前沿上的回放"}
[结果]{.kicker}

::: {.cols .vc}
::: {.col}
- **A：** 增益 0.31，遗忘 0.21 奈特每词元。两个种子最多相差 0.002。
- **B，25% 回放：** A 的增益的 97%，其遗忘的 19%。
- **C，十分之一的速率：** 增益 0.27，遗忘 0.05。B 在两个轴上都更好。
- **从下面：** 一次遗忘与 B 一样少的无回放运行增益少于 C，因此 B 至少高出这类运行的曲线 0.035 奈特。
- **从上面：** 一条凹曲线位于虚线段上或之上，B 位于其线段之上 0.08 奈特（区间 0.07 到 0.09）。
:::

::: {.col .fig}
@!continued-pretraining-frontier[out=2]
:::
:::

::: {.d2l-note}
在相等遗忘下，四分之一的回放相对没有它的一次运行，值 0.035 到 0.08 奈特的增益，而全部增益是 0.3。
:::
:::

::: {.slide title="回放词元不是领域词元"}
[核算]{.kicker}

实验臂 B 读了 6,000 万个轨迹词元，实验臂 A 读了 8,000 万。流保持它们的次序，因此在第 229 步，实验臂 A 已经读过几乎正好是实验臂 B 整次运行的轨迹窗口。

@!continued-pretraining-equal-tokens

::: {.d2l-note}
在相等领域词元下，轨迹损失相符到种子散布以内：B 所缺的 3% 增益是它缺少的词元。实验臂 A 被抓住时已走完其运行的四分之三，在其峰值速率的 24%，这最多偏袒 B 0.01 奈特。
:::
:::

::: {.slide title="一套套件移动得与一个种子一样多"}
[结果]{.kicker}

完形填空套件上平均准确率相对基座的变化，六个按似然打分的多项选择任务；题目成对重抽样：

@!continued-pretraining-suite-deltas

::: {.d2l-note .warn}
实验臂 A 增益 1.3 个百分点，区间排除零。实验臂 A′，同一运行换另一种数据次序，在 61.7%，对照基座的 61.6%。一个对题目的区间说出一个检查点被测量得多好。它不说出那个检查点有多少归功于它的种子。
:::
:::

::: {.slide title="冷重启、预热与分支"}
[小规模]{.kicker}

参考模型（1.38 亿参数）在长轨迹上被继续 1,200 万个词元。保存的状态是其恒定阶段第 5,100 步的状态，在衰减之前，峰值速率 $6 \times 10^{-4}$。

::: {.d2l-note .warn}
新鲜的矩在第一步付出 0.6 奈特，在末尾付出 0.2 奈特；两个种子之间的最大间隙是 0.035 奈特。永远不要在一个已衰减检查点的旧峰值速率上重启它。预热，或者带着矩分支。分支避开冲击，但它并不比实验臂 A 少忘一些。
:::

| 实验臂 | 起点 | 网络损失的隆起 | 末尾的网络损失 |
|---|---|---|---|
| A，三个种子 | 最终检查点，10 步预热到 $3 \times 10^{-4}$ | 无 | 3.57 到 3.58 |
| `cold` | 最终检查点，速率 $6 \times 10^{-4}$，无预热，新鲜的矩 | 0.94 奈特 | 3.91 |
| `cold-plateau` | 保存状态的权重，新鲜的矩 | 0.62 奈特 | 3.88 |
| `branch` | 带其矩的保存状态 | 无 | 3.68 |
:::

::: {.slide title="中期训练：一个名字下的两种操作"}
[阶段]{.kicker}

在一份更好、仍含通用文本的混合上的晚期阶段，或者格式和任务的一次改变。两者都从一个训练过的检查点继续下一词元训练，在一份偏移的混合上，调度重新设定。

| 阶段 | 词元 | 通用文本 | 聊天标记 |
|---|---|---|---|
| Llama 3，退火实验 | 400 亿 | 70% 默认混合 | 未陈述 |
| OLMo 2，阶段 2 | 500 亿到 3,000 亿 | 大约一半网络，加上论文 | 未陈述 |
| Qwen3，阶段 2 | 大约 5 万亿 | 未发表 | 未发表 |
| Olmo 3，阶段 2 | 1,000 亿 | 三分之一网络和论文 | 测试过并去掉 |
| SmolLM3，阶段 3 | 1.1 万亿 | 63% 网络 | 未陈述 |
| SmolLM3，推理阶段 | 1,400 亿 | 无 | 是 |
| 本节，实验臂 A 和 B | 8,000 万 | 无和 25% | 是 |
:::

::: {.slide title="SmolLM3：从外面读六个检查点"}
[轨迹]{.kicker}

三个预训练阶段、两个长上下文阶段（到 32K 和到 64K）以及推理阶段的末尾。左：准确率，六个完形填空任务为细线。右：每字节比特。轨迹是最后一个检查点的训练数据。

@!continued-pretraining-smollm3[out=2]
:::

::: {.slide title="每个阶段移动了什么"}
[轨迹]{.kicker}

相邻检查点之间的变化，以百分点和每字节比特的百分比计；“n.r.” 标记一个包含零的区间。

| 过渡 | 完形填空 | GSM8K 8-shot | GSM8K 聊天 | 每字节比特，通用文本 |
|---|---|---|---|---|
| 阶段 1 → 2（数学 3% → 10%） | +1.3 | +22 | n.r. | 网络和论文上不到 1%，书 −3% |
| 阶段 2 → 3（衰减，数学 13%） | +2.5 | +29 | n.r. | −2 到 −7% |
| 阶段 3 → 32K 窗口 | n.r. | n.r. | +65：格式出现 | 不到 +0.5% |
| 32K → 64K 窗口 | n.r. | n.r. | +7 | 不到 +0.3% |
| 64K → 推理阶段 | −7.0 | +7 | n.r. | 网络和论文上大约 +30%，书上 +70% |
:::

::: {.slide title="预算是得分的一部分"}
[轨迹]{.kicker}

::: {.d2l-note .warn}
陈述预算、解码以及对被截断回复的处理，否则一次推理模型的比较没有说出它测量了什么。变化是配对差，在舍入之前算出。
:::

| | 之前 | 推理阶段之后 | 变化 |
|---|---|---|---|
| GSM8K 聊天，4,096 个词元 | 72% | 68% | −4，区间包含零 |
| 在该预算处截断的回复 | 7% | 30% | 中位回复 800 → 2,500 个词元 |
| GSM8K 聊天，强制答案 | 83% | 92% | +9 |
| MATH-500 聊天，8,192 个词元 | 72% | 83% | +12 |
| MATH-500，4-shot 补全 | 43% | 43% | 没有分辨出来 |
| 完形填空均值 | 68.8% | 61.8% | −7.0 |
:::

::: {.slide title="校准：置信还是知识"}
[轨迹]{.kicker}

损失是模型遇见的惊讶，熵是它预期的惊讶。若熵低于损失，更高的温度降低损失；若它们相等，没有温度有帮助。

::: {.cols .vc}
::: {.col}
- **该阶段之前：** 熵和损失在网络文本上相符（2.17 奈特），在书上相符（1.71）。最好温度 1。
- **之后：** 网络文本上预期 1.66、遇见 2.88；书上 0.98 和 2.94。最好温度 1.25 和 1.5，收回上升的四分之一到三分之一。
- **其余的许多是排序：** 最可能的预测在网络文本上 46% 的时候是对的，从 52% 下降。
- **在它的训练轨迹上**模型是校准的（0.71 和 0.70）。
:::

::: {.col .fig}
@!continued-pretraining-smollm3-calibration[out=2]
:::
:::
:::

::: {.slide title="检查：三个快速问题"}
[检查]{.kicker}

1. 在一个权重的模型里，一次运行走了路程的 30%。它有增益和遗忘的哪些分数？
2. 一个带 20% 回放的实验臂训练 1 亿个词元。在相等领域词元下，你把它与一次无回放运行的哪个点比较，那里还有什么不同？
3. 微调之后，一个模型在网络文本上的损失是 2.9 奈特，从 2.2 上升，它在那里的平均熵是 1.7。在说它忘掉了什么之前，你计算什么？

::: {.d2l-note .fragment .fade-up}
**答案。** (1) $\gamma = 2(0.3) - 0.09 = 0.51$，$\phi = 0.09$。(2) 与它在 8,000 万个词元处的状态比较，那里它仍在衰减中途，速率高于完毕的实验臂。(3) 损失最低的温度以及那里的损失，以及前后的 top-1 准确率：温度收回的是置信，更低的 top-1 准确率是丢掉的排序。
:::
:::

::: {.slide title="小结：一次继续运行的选择"}
[要点]{.kicker}

| 选择 | 它做什么 | 这里测到的 |
|---|---|---|
| 预热 | 软化冷的最初几步 | 小规模：10 步没有隆起，没有时一步 0.94 奈特 |
| 存储的矩 | 去掉冷启动 | 第 1 步 0.6 奈特，末尾 0.2 奈特 |
| 峰值速率 | 更多增益，更多遗忘 | 10 倍速率：增益 0.27 → 0.31，遗忘 0.05 → 0.21 |
| 回放份额 | 放过旧损失陡的那些方向 | 25%：增益的 97%，遗忘的 19% |
| 停止与打分器 | 决定一次聊天标记泄漏付出什么 | 这里什么都没有，别处 49 → 0 |
| 预算与解码 | 决定一个推理得分意味着什么 | 同样两个检查点：平局、+9 或 +12 |
:::
