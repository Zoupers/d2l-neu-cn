# 解码与生成（Decoding and Generation）
:label:`sec_decoding`

到本章目前为止，我们评判语言模型（language model）的标准很严格：只看它给下一词元（token）赋予概率（probability）的好坏。然而，要*生成（generation）*文本，模型还必须在每一步从自己预测的分布（distribution）中选出一个具体的词元——而这一决定的影响远比人们预想的更大，因为不同的选择规则会让完全相同的模型写出截然不同的文字。在 :numref:`sec_rnn-scratch` 中，我们看到最简单的规则并不够用：每一步都贪心地挑出概率最高的那一个词元，很快就会把生成器困进重复循环。那么，应当怎样把下一词元分布变成流畅的文本？

把一列下一词元分布转换成输出词元的算法称为*解码（decoding）* :cite:`Graves.2013,Holtzman.Buys.Du.ea.2020`，解码策略分成两大类。*最大化（maximization）*算法在模型下搜索联合概率（joint probability）较高的输出序列（sequence）；*采样（sampling）*算法则先重塑分布，或剪枝（pruning）掉其中不可靠的尾部（tail），再随机（stochastic）地抽取每一个词元。下面我们依次建立并比较这两类方法。关键在于，每一种解码规则都只通过下一词元分布与语言模型交互，因此这里建立的算法可以原样用于任何自回归（autoregressive）语言模型——无论它是循环神经网络（recurrent neural network, RNN）、状态空间模型（state space model），还是 Transformer。

```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

```{.python .input #decoding-decoding-and-generation}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #decoding-decoding-and-generation}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #decoding-decoding-and-generation}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #decoding-decoding-and-generation}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 解码问题（The Decoding Problem）

训练好的语言模型给出下一词元的条件分布（conditional distribution）：给定任意前缀（prefix）$x_{<t} = x_1, \ldots, x_{t-1}$，它输出 $P(x_t \mid x_{<t})$；依照概率的链式法则（chain rule）（:numref:`sec_sequence`），这些条件分布经由 $P(x_1, \ldots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_{<t})$ 定义任意一条完整序列的联合概率。

解码提出的是逆问题：给定这些条件分布，我们应当输出哪一条序列？乍看之下，找出*概率最高*的序列似乎是理所当然的目标，然而精确的最大化完全不可解。在词表（vocabulary）$\mathcal{V}$ 与时间跨度（horizon）$T$ 上，可能的续写（continuation）有 $|\mathcal{V}|^T$ 条——对我们这个含 1,027 个词元的词表、以及长度为 50 个词元的续写而言，$1027^{50} > 10^{150}$ 个候选，远远超出我们所能枚举的任何范围。因此，每一种实用的解码器（decoder）都只能探索搜索树（search tree）的极小一片，并在每一步决定保留哪些前缀。

即便精确搜索可行，概率最高的那一条序列也常常*并不是*我们想要的。当一项任务只容许范围很窄的正确输出时，例如转写语音，或翻译一个技术性的句子，寻求高概率序列效果很好。相反，当许多续写同样成立时——如对话（dialogue）或创意写作（creative writing）——每一条单独的续写必然只携带很小的概率质量（probability mass），因为一个校准良好（well-calibrated）的模型会把概率铺到许多合理的轨迹（trajectory）上。强迫模型去挑唯一最可能的路径，会毁掉这种天然的多样性（diversity）；采样则通过直接从学到的分布中抽取，把它保留下来。

:numref:`fig_decoding-taskmap` 沿着这条分界整理了解码策略。最大化方法，也就是贪心解码（greedy decoding）与束搜索（beam search），仍是有效输出很少的受约束任务的标准选择，而辅以温度缩放（temperature scaling）或截断（truncation）的采样方法，则是开放式生成（open-ended generation）的默认做法。

![两类解码规则。搜索高概率序列，适合可接受输出很少的任务；采样在开放式生成中保留多样性。](../img/mdl-rnn-decoding-taskmap.svg)
:label:`fig_decoding-taskmap`

### 用来解码的模型（A Model to Decode From）

实验里我们使用 :numref:`sec_rnn-concise` 中那个简洁的循环神经网络语言模型：512 维的嵌入（embedding）、128 个隐藏单元（hidden unit）、在嵌入和隐藏状态（hidden state）上都使用暂退法（dropout），输出层（output layer）则定义在《时间机器》（*The Time Machine*）的 1,027 个字节对编码（byte pair encoding, BPE）词元上。我们先从 `d2l.TimeMachine` 载入长度为 32 个词元的训练（training）窗口与验证（validation）窗口。

```{.python .input #decoding-a-model-to-decode-from-1}
data = d2l.TimeMachine(batch_size=1024, num_steps=32)
```

接下来，我们构造简洁的循环单元（recurrent cell）`d2l.RNN` 和语言模型 `d2l.RNNLM`，取 $d = 512$、$h = 128$，使用暂退法，学习率（learning rate）为 `lr=4`。

```{.python .input #decoding-a-model-to-decode-from-2}
%%tab pytorch, mxnet, jax
rnn = d2l.RNN(num_inputs=512, num_hiddens=128)
model = d2l.RNNLM(rnn, vocab_size=len(data.vocab), lr=4, dropout=0.5,
                  emb_dropout=0.1)
```

```{.python .input #decoding-a-model-to-decode-from-2}
%%tab tensorflow
with d2l.try_gpu():
    rnn = d2l.RNN(num_inputs=512, num_hiddens=128)
    model = d2l.RNNLM(rnn, vocab_size=len(data.vocab), lr=4, dropout=0.5,
                      emb_dropout=0.1)
```

以 `gradient_clip_val=1` 做梯度裁剪（gradient clipping），把 `model` 训练 10 轮（epoch），会在《时间机器》上复现接近 60 的验证困惑度（perplexity）。

```{.python .input #decoding-a-model-to-decode-from-3}
trainer = d2l.Trainer(max_epochs=10, gradient_clip_val=1, num_gpus=1)
trainer.fit(model, data)
print(f'validation perplexity {math.exp(trainer.history["val_loss"][-1]):.1f}')
```

本节的每一种解码算法都通过同一个与模型无关（model-agnostic）的接口（interface）`step_fn(ids)` 访问语言模型：它接收迄今为止的前缀词元 id，并返回下一词元 logit 的一维 NumPy 向量。返回普通的 NumPy 数组，使我们能把每一个解码器只写一次，并通用于全部四个框架（framework）；不显式传出隐藏状态也是有意的：任何自回归模型，无论是循环的还是 Transformer，都符合这同一个签名。

```{.python .input #decoding-a-model-to-decode-from-4}
%%tab mxnet
def seq_logits(ids):  # Token ids in, NumPy logits at every position out
    return d2l.numpy(model(d2l.tensor([ids], ctx=d2l.try_gpu())))[0]

def step_fn(ids):  # Token ids in, NumPy logits for the next token out
    return seq_logits(ids)[-1]
```

```{.python .input #decoding-a-model-to-decode-from-4}
%%tab pytorch
model.eval()  # Dropout off

def seq_logits(ids):  # Token ids in, NumPy logits at every position out
    with torch.inference_mode():
        logits = model(d2l.tensor([ids], device=d2l.try_gpu()))
    return d2l.numpy(logits)[0]

def step_fn(ids):  # Token ids in, NumPy logits for the next token out
    return seq_logits(ids)[-1]
```

```{.python .input #decoding-a-model-to-decode-from-4}
%%tab tensorflow
forward = tf.function(lambda X: model(X, training=False), jit_compile=True)

def seq_logits(ids):  # Token ids in, NumPy logits at every position out
    padded = ids + [0] * (-len(ids) % 32)  # Few distinct lengths to compile
    logits = forward(tf.constant([padded], dtype=tf.int32))
    return d2l.numpy(logits)[0, :len(ids)]

def step_fn(ids):  # Token ids in, NumPy logits for the next token out
    return seq_logits(ids)[-1]
```

```{.python .input #decoding-a-model-to-decode-from-4}
%%tab jax
@nnx.jit
def forward(model, X):
    return model(X)

model_eval = nnx.view(model, deterministic=True, raise_if_not_found=False)

def seq_logits(ids):  # Token ids in, NumPy logits at every position out
    padded = ids + [0] * (-len(ids) % 32)  # Few distinct lengths to compile
    logits = forward(model_eval, d2l.tensor([padded]))  # Dropout off
    return d2l.numpy(logits)[0, :len(ids)]

def step_fn(ids):  # Token ids in, NumPy logits for the next token out
    return seq_logits(ids)[-1]
```

:begin_tab:`tensorflow`
`tf.function` 在 `jit_compile=True` 时，按每种输入形状用 XLA 把前向传播（forward pass）编译一次，因此我们把每个前缀用零填充（padding）到 32 个词元的整数倍，只编译少数几种形状。网络从左到右读取序列，所以填充不会改变最后一个真实位置上的 logit，而那正是我们所读取的位置。
:end_tab:

:begin_tab:`jax`
`nnx.jit` 按每种输入形状把前向传播编译一次，因此我们把每个前缀用零填充到 32 个词元的整数倍，只编译少数几种形状。网络从左到右读取序列，所以填充不会改变最后一个真实位置上的 logit，而那正是我们所读取的位置。
:end_tab:

代价在于效率：每一次调用都在*整个*前缀上重新计算网络，只为取出一个 logit 向量。对循环神经网络而言，这份额外的工作是可以避免的；我们在本节末尾再回到它的计算代价。

## 贪心解码（Greedy Decoding）

最简单的解码器在每一步都认定条件概率（conditional probability）最高的那一个词元：

$$x_t = \operatorname*{argmax}_{x \in \mathcal{V}} P(x \mid x_{<t}).$$

给前缀打分，取出 argmax，把它接上，再重复。贪心解码每生成一个词元只需要一次模型求值，并且完全是确定性的（deterministic）——同一个前缀永远给出完全相同的续写。下面的辅助函数 `show` 把词元 id 解码成带引号的字符串，把换行显示为 `\n`，并把任何不可打印的字节替换为 `U+FFFD`。

```{.python .input #decoding-greedy-decoding}
def show(ids):  # Decoded text as a literal; control characters -> U+FFFD
    text = data.tokenizer.decode(ids)
    return repr(''.join(c if c.isprintable() or c == '\n' else '\ufffd'
                        for c in text))

def decode_greedy(text, num_tokens=50):
    ids = data.tokenizer.encode(text)
    for _ in range(num_tokens):
        ids.append(int(step_fn(ids).argmax()))
    return ids

for text in ('The Time Traveller', 'It seemed to me that'):
    d2l.print_wrapped(show(decode_greedy(text)))
```

正如 :numref:`sec_rnn-scratch` 中那样，两条续写都很快塌缩成重复循环。贪心解码内在地带有两个结构性弱点。第一个是*短视（myopia）*：把局部最优（locally optimal）的选择串起来，并不必然得到全局最优（globally optimal）的序列。假设模型赋给第一个词元的概率是 $P(A) = 0.5$ 与 $P(B) = 0.4$，随后在 $A$ 之后的第二步并不确定（最高续写概率 $0.3$），而在 $B$ 之后的那一步则非常有把握（最高概率 $0.9$）。贪心解码立刻认定 $A$，以联合概率 $0.5 \times 0.3 = 0.15$ 结束，却错过了以 $B$ 开头、概率高得多的序列 $0.4 \times 0.9 = 0.36$（:numref:`fig_greedy-myopia`）。

![贪心解码在一个两步例子上的短视。贪心解码取概率更高的第一个词元 $A$，停在序列 $AC$，联合概率为 $0.5 \times 0.3 = 0.15$。它从未探索的、经由 $B$ 的路径，达到 $0.4 \times 0.9 = 0.36$。](../img/mdl-rnn-greedy-myopia.svg)
:label:`fig_greedy-myopia`

第二个弱点就是重复本身。因为贪心解码在每一步都把自己确定性的 argmax 送回循环，下一隐藏状态是当前状态的确定性函数；一旦轨迹落入吸引环（attracting cycle），就没有任何随机性可以把它撞出去。这也并非仅仅是我们这个小型循环神经网络的怪癖：:citet:`Holtzman.Buys.Du.ea.2020` 在大一千倍的语言模型里展示了完全相同的*神经文本退化（neural text degeneration）*，表明在开放式文本上做似然最大化（likelihood maximization），一贯得到重复、平淡、并且明显不像人写的文字。

## 束搜索（Beam Search）
:label:`sec_beam-search`

贪心解码立刻认定单一路径，穷举搜索（exhaustive search）则保留每一条可能的路径，*束搜索*在二者之间取得由单个超参数（hyperparameter）控制的中间地带——这个超参数就是*束宽（beam width）* $w$。在每一步，束搜索都让得分最高的 $w$ 个前缀继续存活。从概率最高的 $w$ 个首词元出发，其后每一步都把每个尚存前缀在整个词表上展开，按累积对数概率（cumulative log-probability）为全部 $w \cdot |\mathcal{V}|$ 个候选扩展打分，再剪回到最高的 $w$ 条序列。取 $w = 1$ 就恢复贪心解码；让 $w$ 大到从未有候选被剪掉，就恢复穷举搜索。

![束宽为 2、五词元词表上的束搜索。每一步都把每个尚存前缀在整个词表上展开，只保留得分最高的两个前缀；这里存活下来的依次是 $A$ 与 $C$，然后是 $AB$ 与 $CE$，然后是 $ABD$ 与 $CED$。](../img/mdl-rnn-beam-tree.svg)
:label:`fig_beam-search`

:numref:`fig_beam-search` 展示了在五词元词表 $\mathcal{V} = \{A, B, C, D, E\}$ 上、束宽 $w = 2$、共三步的束搜索，记号中略去了共享的提示（prompt）。假设 $A$ 与 $C$ 是概率最高的两个首词元。在第 2 步，我们为全部十个扩展 $x' \in \mathcal{V}$ 打分，

$$
\begin{aligned}
P(A, x') &= P(A)\, P(x' \mid A),\\
P(C, x') &= P(C)\, P(x' \mid C),
\end{aligned}
$$

并保留最高的两个，例如 $AB$ 与 $CE$；在第 3 步重复同样的展开，保留 $ABD$ 与 $CED$。束搜索并不为全部 $5^3 = 125$ 条序列打分，而只求值 $5 + 10 + 10 = 25$ 次。一般而言，生成 $T$ 个词元的代价是 $O(w |\mathcal{V}| T)$——仅为贪心解码的 $w$ 倍，并且比穷举搜索按指数地更少。

若允许序列通过发出序列结束词元（end-of-sequence token）而提前终止，比较不同长度的候选就需要做长度校正。因为每个词元的对数概率都是非正的，原始的累积对数概率会随序列变长而单调下降，不公平地偏向较短的假设（hypothesis）。标准的补救是*长度归一化（length normalization）* :cite:`Wu.Schuster.Chen.ea.2016`：对在长度为 $t_0$ 的前缀之上再添加 $T$ 个词元的候选，按下式打分

$$\frac{1}{T^\beta} \sum_{t=t_0+1}^{t_0+T} \log P(x_t \mid x_{<t}),$$
:eqlabel:`eq_beam-search-score`

其中指数 $\beta$（通常在 $0.75$ 附近）在未归一化的对数概率（$\beta = 0$）与逐词元平均对数概率（$\beta = 1$）之间插值；在下面的代码里，我们依照 :citet:`Wu.Schuster.Chen.ea.2016` 把这个参数命名为 `alpha`。

下面的 `beam_search` 实现把已经完成的假设（那些以 `eos_id` 结尾的）原样带下去，只展开仍然活跃的束。有一处干净的优化值得注意：因为总体最高的 $w$ 个候选之中，任意单个前缀的扩展至多占 $w$ 个，所以每个活跃束只需要取其最高的 $w$ 个下一词元，而不必把全部 $|\mathcal{V}|$ 个扩展都排序。

```{.python .input #decoding-beam-search-1}
def beam_search(step_fn, prefix, num_tokens, beam_size=4,  #@save
                alpha=0.75, eos_id=None):
    """Length-normalized beam search (score = log P / len^alpha).
    Returns candidates sorted best-first; [0][1] is the argmax sequence."""
    def log_softmax(logits):
        logits = [float(l) for l in logits]
        m = max(logits)
        lse = m + math.log(sum(math.exp(l - m) for l in logits))
        return [l - lse for l in logits]
    score = lambda logp, ids: logp / max(1, len(ids) - len(prefix))**alpha
    beams = [(0.0, list(prefix), False)]  # (log-prob, sequence, finished)
    for _ in range(num_tokens):
        if all(done for _, _, done in beams):
            break
        candidates = [b for b in beams if b[2]]  # Finished pass through
        for logp, ids, _ in (b for b in beams if not b[2]):
            logprobs = log_softmax(step_fn(ids))
            best = sorted(range(len(logprobs)),
                          key=lambda i: -logprobs[i])[:beam_size]
            candidates += [(logp + logprobs[i], ids + [i], i == eos_id)
                           for i in best]
        beams = sorted(candidates, key=lambda b: score(b[0], b[1]),
                       reverse=True)[:beam_size]
    return sorted([(score(logp, ids), ids) for logp, ids, _ in beams],
                  reverse=True)
```

让我们用 $w = 1$（复现贪心解码）和 $w = 4$ 来解码同样的两个提示，并打印最佳假设的长度归一化得分 :eqref:`eq_beam-search-score`。由于我们的语料（corpus）没有序列结束词元，所有候选都达到长度 30，常数分母 $30^{0.75} \approx 12.8$ 并不改变它们的相对名次。

```{.python .input #decoding-beam-search-2}
for text in ('The Time Traveller', 'It seemed to me that'):
    prefix = data.tokenizer.encode(text)
    for w in (1, 4):
        score, ids = beam_search(step_fn, prefix, 30, beam_size=w)[0]
        d2l.print_wrapped(f'w={w}, score {score:.2f}: {show(ids)}')
```

加宽束通常能发现比贪心解码概率更高的续写——不过并没有把握，因为近似剪枝仍可能丢掉一个要到后来才见好处的前缀。然而更高的概率并不自动等于*更好*的文字：在开放式生成上，大语言模型（large language model, LLM）里的束搜索写出的文本比人写的明显更重复 :cite:`Holtzman.Buys.Du.ea.2020`，这一对照我们稍后加以量化。相反，在语音识别（speech recognition）和机器翻译（machine translation）这类约束很紧的任务上，束宽不大（通常为 4 到 10）的束搜索仍然是标准解码器 :cite:`Sutskever.Vinyals.Le.2014,Wu.Schuster.Chen.ea.2016`。

## 采样（Sampling）

如果模型已经学到一个还算合理的续写分布，那么最大化之外最自然的替代就是直接的*祖先采样（ancestral sampling）*：抽取 $x_t \sim P(x_t \mid x_{<t})$，把它接上，再重复。采样恢复了最大化所压制的丰富多样性，但未经处理的采样会直接撞上一个尾部问题。因为 softmax 给词表中的每一项都赋予非零概率（这里是一千个词元，现代大语言模型里则超过十万个），成千上万个不合理词元上的微小概率，在每一步都会累加成相当可观的总质量。因此，纯采样经常抽到一个极不合理的词元，而把这个词元作为上下文（context）送回去，可能让后文脱轨——这正是 :numref:`sec_sequence` 里讨论的、会复合起来的展开误差（rollout error）。:citet:`Holtzman.Buys.Du.ea.2020` 称之为*不可靠尾部（unreliable tail）*：语言模型的概率在分布头部附近校准良好，但沿尾部向下很远处则噪声很大。实用的补救是在采样之前重塑或截断分布，有四种广泛使用的控制以各自不同的方式完成这件事。

**温度缩放**在 softmax 之前，把每个 logit $o_x$ 除以一个正的标量 $\tau > 0$：

$$P_\tau(x \mid x_{<t}) = \frac{\exp(o_x / \tau)}{\sum_{x' \in \mathcal{V}} \exp(o_{x'} / \tau)} \propto P(x \mid x_{<t})^{1/\tau}.$$
:eqlabel:`eq_temperature`

把 $\tau$ 降到 1 以下会让分布变尖（当 $\tau \to 0$ 时收敛到贪心解码），而把 $\tau$ 升到 1 以上会把它朝均匀分布展平。然而，由于温度（temperature）把整个分布均匀地重缩放，它是一件钝的工具：把 softmax 冷却到足以压住不可靠尾部，同时也会压垮合理头部词元之间本应有的多样性。

**Top-$k$ 采样**按名次截断，只保留概率最高的 $k$ 个词元（取概率最高的 k 个），重新归一化（renormalize）后再采样 :cite:`Fan.Lewis.Dauphin.2018,Radford.Wu.Child.ea.2019`。**Top-$p$**，即*核采样（nucleus sampling）*，改为按累积概率质量截断，保留概率之和至少达到 $p$ 的、尽可能小的那一组头部词元（常用 $p = 0.9$） :cite:`Holtzman.Buys.Du.ea.2020`。这一区别之所以要紧，是因为模型的熵（entropy）在词元与词元之间剧烈波动：当下一个词几乎确定时，固定的 $k = 20$ 会放进十九个很差的候选；而当几十个词同样自然时，$k = 20$ 又可能裁掉真正的多样性。Top-$p$ 会动态适应，在尖峰分布上缩小候选集，在平坦分布上把它放宽，不过当单个最高词元超过 $p$ 时，它仍可能表现得过于贪心（例如在 $p = 0.9$ 下概率为 $0.95$，从而排除一个相当扎实的第二名）。

**Min-$p$ 采样**把阈值设为相对于模型的最高概率 :cite:`Nguyen.Baker.Neo.ea.2025`，保留每一个概率至少为那个唯一最可能词元的 $p_{\min}$ 倍的词元（例如 $p_{\min} = 0.05$）。当模型有把握时，截止自动升高，只放行有力的竞争者；当模型不确定时，截止降低，以便做更广的探索。:citet:`Nguyen.Baker.Neo.ea.2025` 表明，在偏高的温度下，这一相对阈值比 top-$p$ 退化得平缓得多；在那种温度下，绝对的质量阈值会把变平之后的尾部大量卷进来。

### 统一的采样器（A Unified Sampler）

因为温度、top-$k$、top-$p$ 与 min-$p$ 都作用在完全相同的下一词元分布上，一个紧凑的函数就能处理每一种组合。下面的 `sample_next` 在 `temperature == 0` 时返回贪心的 argmax；否则经由 :eqref:`eq_temperature` 形成 $P_\tau$，把词元按概率降序排列，计算每个生效的截止各自允许多少个排在前面的词元，保留最紧的那个界限，重新归一化，再用 NumPy 随机数生成器 `rng` 抽取一个词元。

```{.python .input #decoding-a-unified-sampler-1}
def sample_next(logits, temperature=1.0, k=None, p=None, min_p=None,
                rng=None):
    """Draw a token id from 1-D NumPy logits; temperature 0 is greedy.
    Top-k, top-p, and min-p truncate the temperature-scaled distribution."""
    logits = np.asarray(logits, dtype=np.float64)
    if temperature == 0:
        return int(logits.argmax())
    probs = np.exp((logits - logits.max()) / temperature)
    order = np.argsort(-probs)               # token ids, most probable first
    probs = probs[order] / probs.sum()
    keep = len(probs)
    if k is not None:                        # top-k: a fixed count
        keep = min(keep, k)
    if p is not None:                        # top-p: smallest head of mass p
        keep = min(keep, int(np.searchsorted(probs.cumsum(), p)) + 1)
    if min_p is not None:                    # min-p: a fraction of the top
        keep = min(keep, int((probs >= min_p * probs[0]).sum()))
    rng = np.random.default_rng() if rng is None else rng
    return int(order[rng.choice(keep, p=probs[:keep] / probs[:keep].sum())])
```

包装函数 `generate` 把自回归解码循环包起来：调用 `step_fn`，用 `sample_next` 抽取下一词元（转发任何策略关键字参数），把它接上，若发出 `eos_id` 则提前终止。因为《时间机器》里的开放式文字没有序列结束词元，我们的例子生成固定个数的词元。

```{.python .input #decoding-a-unified-sampler-2}
def generate(step_fn, prefix, num_tokens, eos_id=None, **strategy):
    """Extend prefix by up to num_tokens ids, each chosen by sample_next
    from step_fn(ids), the next-token logits; stop early at eos_id."""
    ids = list(prefix)
    for _ in range(num_tokens):
        ids.append(sample_next(step_fn(ids), **strategy))
        if eos_id is not None and ids[-1] == eos_id:
            break
    return ids
```

一个五词元的玩具分布，概率为 $0.45, 0.25, 0.15, 0.10$ 与 $0.05$，让我们可以直接核验每一种截止：top-$k$ 在 $k = 2$ 时只保留词元 0 和 1；top-$p$ 在 $p = 0.8$ 时保留词元 0、1 和 2（其累积质量达到 $0.85$）；min-$p$ 在 $p_{\min} = 0.5$ 时保留概率至少为 $0.5 \times 0.45 = 0.225$ 的词元，同样是词元 0 和 1。在每条规则下抽取 1,000 个样本，即可确认确切的支撑集（support）。

```{.python .input #decoding-a-unified-sampler-3}
logits = np.log([0.45, 0.25, 0.15, 0.10, 0.05])
print('greedy:', sample_next(logits, temperature=0))
for cutoff in (dict(k=2), dict(p=0.8), dict(min_p=0.5)):
    drawn = {sample_next(logits, **cutoff) for _ in range(1000)}
    print(cutoff, 'tokens drawn:', sorted(drawn))
```

正如所料，每条规则都严格地从其存活下来的支撑集中采样：top-$k$ 与 min-$p$ 是词元 0 和 1，top-$p$ 是词元 0 到 2。

### 训练好的模型上的截止（Cutoffs on a Trained Model）

为了看出这三条规则在真实语言模型上如何表现，我们把循环神经网络在 `"The Time Traveller"` 之后、按降序排列的下一词元分布画在双对数坐标上。这样看来，每条截断规则都有清楚的几何含义：top-$k$ 不论曲线形状如何，都在名次 $k$ 处画一条固定的竖线；top-$p$ 在累积概率质量达到 $p$ 的那个名次处画一条竖线；min-$p$ 则在最高概率的 $p_{\min}$ 倍处画一条*水平*线，这条线随模型的置信度（confidence）升降。竖向截止右侧的一切，或水平截止下方的一切，都被剪掉。

```{.python .input #decoding-one-distribution-three-cutoffs-1}
def next_probs(text):  # Next-token probabilities after text, sorted
    logits = step_fn(data.tokenizer.encode(text))
    probs = np.exp(logits - logits.max())
    return np.sort(probs / probs.sum())[::-1]

def cutoffs(probs, p=0.9, min_p=0.05):  # Tokens kept by top-p and min-p
    return (int(np.searchsorted(probs.cumsum(), p)) + 1,
            int((probs >= min_p * probs[0]).sum()))

probs = next_probs('The Time Traveller')
n_p, n_m = cutoffs(probs)
lo, hi = probs[-1], probs[0]
d2l.plot([np.arange(1, len(probs) + 1), [20, 20], [n_p, n_p],
          [1, len(probs)]], [probs, [lo, hi], [lo, hi], [0.05 * hi] * 2],
         xlabel='token rank', ylabel='probability', xscale='log',
         yscale='log', figsize=(5.5, 3),
         legend=['model', 'top-k, k=20', f'top-p=0.9: keep {n_p}',
                 f'min-p=0.05: keep {n_m}'])
```

在双对数坐标上，排好序的概率从名次 1 处介于 $0.1$ 与 $0.25$ 之间，平稳下降到名次 100 附近大约 $10^{-3}$，然后在余下的几百个词元上更陡地坠落——那就是截断所去掉的、广大的低概率尾部。为了观察每条规则如何自适应地响应模型置信度，我们把 `"The Time Traveller"` 与更短的前缀 `"The Time"` 相比较：在这本中篇小说里，后者的 13 次出现中有 11 次后面跟着 `" Traveller"`，因此给出一个尖锐的尖峰分布。

```{.python .input #decoding-one-distribution-three-cutoffs-2}
for text in ('The Time Traveller', 'The Time'):
    probs = next_probs(text)
    n_p, n_m = cutoffs(probs)
    print(f'{text!r}: top probability {probs[0]:.2f}; kept: top-k 20, '
          f'top-p {n_p}, min-p {n_m}')
```

top-$k$ 不论上下文，死板地保留 20 个词元；两条自适应规则则在模型有把握时急剧收缩：在 `"The Time"` 之后，最高词元占主导，两者都大力剪枝，其中 min-$p$ 只保留寥寥几个候选。然而，当模型在 `"The Time Traveller"` 之后并不确定时，两者就分道扬镳：top-$p$ 必须深入尾部才能积累质量的 90%——放进远超过一百个词元，其中大多数单个都低于 1%——而 min-$p$ 只锚定在领先的候选上，至多保留几十个词元，其概率与最高概率相差不超过二十倍。

### 同一前缀上的策略比较（Strategies Compared on One Prefix）

让我们查看每种策略实际产生的续写，先从 $\tau = 0.5$、$1.0$ 与 $2.0$ 的纯温度缩放开始。

```{.python .input #decoding-the-same-prefix-under-every-strategy-1}
prefix = data.tokenizer.encode('The Time Traveller')
for tau in (0.5, 1.0, 2.0):
    out = generate(step_fn, prefix, 50, temperature=tau)
    d2l.print_wrapped(f'tau={tau}: {show(out)}')
```

在 $\tau = 0.5$ 时，采样器保守地贴近高概率词元；在 $\tau = 1.0$ 时，输出明显更加多样，偶尔滑进错乱的词语；在 $\tau = 2.0$ 时，把分布展平会让尾部词元淹没整段文字，脱离英语，甚至发出无法构成合法 UTF-8 字符的字节序列。接下来，我们在同一个提示上、以各自的标准设置，把主要的解码策略放在一起正面比较。

```{.python .input #decoding-the-same-prefix-under-every-strategy-2}
strategies = {'greedy': dict(temperature=0), 'tau=1': dict(),
              'top-k=20': dict(k=20), 'top-p=0.9': dict(p=0.9),
              'min-p=0.05': dict(min_p=0.05)}
for name, strategy in strategies.items():
    out = generate(step_fn, prefix, 50, **strategy)
    d2l.print_wrapped(f'{name:>10}: {show(out)}')
```

自然，一个只在单本中篇小说上训练的小型单层循环神经网络，在任何解码器下都写不出无瑕的文字，而每条规则只有一个样本，拿来作证据是有噪声的。即便如此，定性上的对照是明白无误的：贪心解码是确定性的，并且落入重复循环，而每一种采样器在每次调用时都产生新鲜的、不打转的文本。实践中，把适中的温度与 top-$p$ 或 min-$p$ 截断结合起来，能很好地平衡流畅性（fluency）与多样性，并作为开放式生成的默认做法。

## 评估与代价（Evaluation and Cost）

### 生成文本的质量（The Quality of Generated Text）
:label:`subsec_evaluating-generated-text`

除了凭肉眼查看个别段落之外，怎样才能系统地比较解码策略？困惑度回答不了这个问题：困惑度在留出（held-out）的人类文本上评估的是*模型*，而不是某一种特定的解码规则；用模型自身的似然给生成样本打分，会同义反复地把最大化封为优胜者，尽管采样是有意拿峰值似然去交换多样性。

尽管如此，自动诊断仍然可以指出具体的失败模式。为了量化重复，我们使用 *distinct-3*——生成续写中互不相同的 3-gram（三元词组）与全部三元词组之比；当任何连续三个词元都不重复时它等于 1，当文本锁进循环时它趋近 0。下面，我们从 20 个随机的、六个词元长的验证前缀出发，在贪心解码、束搜索（$w = 4$）以及每一种采样器下生成 100 个词元的续写，并同时报告模型下的平均逐词元对数概率与平均 distinct-3。

```{.python .input #decoding-evaluating-generated-text}
def log_prob(ids, start):  # Mean log-probability of ids[start:] in one pass
    logits = seq_logits(ids[:-1])[start - 1:]
    lse = logits.max(1) + np.log(np.exp(logits - logits.max(1, keepdims=True)).sum(1))
    return float(np.mean(logits[np.arange(len(logits)), ids[start:]] - lse))

def distinct(ids, n=3):  # Fraction of distinct n-grams in ids
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return len(set(grams)) / len(grams)

val = d2l.numpy(data.X[data.num_train:data.num_train + data.num_val])
rows = np.random.default_rng().choice(len(val), 20, replace=False)
prefixes = [[int(i) for i in val[r, :6]] for r in rows]
decoders = {
    'greedy': lambda pre: generate(step_fn, pre, 100, temperature=0),
    'beam, w=4': lambda pre: beam_search(step_fn, pre, 100, beam_size=4)[0][1],
    'tau=1': lambda pre: generate(step_fn, pre, 100),
    'top-k=20': lambda pre: generate(step_fn, pre, 100, k=20),
    'top-p=0.9': lambda pre: generate(step_fn, pre, 100, p=0.9),
    'min-p=0.05': lambda pre: generate(step_fn, pre, 100, min_p=0.05)}
for name, decode in decoders.items():
    outs = [decode(pre) for pre in prefixes]
    print(f'{name:>10}: log-prob per token '
          f'{np.mean([log_prob(o, 6) for o in outs]):.2f}, distinct-3 '
          f'{np.mean([distinct(o[6:]) for o in outs]):.2f}')
```

这两个指标干净地拉向相反的方向。两种最大化策略的逐词元对数概率都明显高于任何一种采样器（束搜索通常略胜贪心解码），然而它们的 distinct-3 得分骤降，因为它们重复了自己的大部分三元词组。四种采样器的 distinct-3 都接近 1，在缩小的尺度上复现了 :citet:`Holtzman.Buys.Du.ea.2020` 所记载的、恰好是似然与多样性之间的那一权衡。

在采样这一族内部，四条规则的多样性都接近饱和，而逐词元对数概率把它们清楚地分开。纯祖先采样（$\tau = 1$）的平均对数概率最低，大约每词元 $-4$ 纳特（nats），三种截断采样器则在不牺牲 distinct-3 的情况下实质性地提高了似然。与前面的截止计数一致，top-$p$（$0.9$）因为保留了最宽的支撑集，最接近纯采样；而 top-$k$（$20$）与 min-$p$（$0.05$）剪得更狠，并把逐词元对数概率提高大约整整一纳特——这直接表明尾部截断起到了预期的作用。

distinct-3 这类自动指标对抓住具体的失败模式很有价值，但它们衡量不了连贯性（coherence）、事实性（factuality）或风格（style）。归根结底，开放式文本生成由人类读者评判，也可由校准过的代理评估器（proxy evaluator）评判，而翻译这类带有标准参照（ground-truth reference）的受约束任务，则可以对照参考输出加以衡量。简言之，困惑度指导的是*模型*选择，而人类偏好（human preference）—或特定于任务的基准（benchmark）—指导的是*解码器*选择。

### 生成的代价（The Cost of Generation）
:label:`subsec_cost-of-generation`

因为我们让 `step_fn` 保持无状态（stateless），以便它能包住任何自回归模型，每一个新生成的词元都会在*整个*前缀上把循环神经网络重跑一遍，于是 $T$ 个词元的续写要花费 $O(T^2)$ 次单元更新。自回归生成本质上也是*串行（sequential）*的：与教师强制（teacher forcing）训练不同——那里所有位置事先都已知——词元 $t + 1$ 在词元 $t$ 被选定之前无法打分。这种串行依赖是根本的，但对循环神经网络而言，这种二次的重复计算完全没有必要：因为隐藏状态已经概括了前缀，把该状态从一步带到下一步（正如 :numref:`sec_rnn-scratch` 中的 `predict` 所做的）就把代价降到每个词元恰好一次单元更新，与序列长度无关。没有循环状态的模型，靠缓存每个过去词元已经算出的内容来避免同样的重复计算，其内存代价随前缀长度增长（:numref:`chap_attention`）。

每个生成词元的计算量恒定、内存也恒定，是循环语言模型在效率上的标志性优势。然而这同一个固定大小的状态也是我们这个模型的瓶颈（bottleneck），迫使从前缀中记住的一切都挤进仅仅 128 个浮点数（:numref:`subsec_rnn-constant-memory`）。若下一词元分布捕捉不到长程结构，任何解码技巧都无法从这样的模型里引出细微之处——不过，由于我们的解码器把模型纯粹当作黑盒（black box），这里发展出的每一种算法都可以原样迁移到强得多的模型上。

至此，*基础*（Basics）篇告一段落——而且恰好收在一条尖锐的架构（architecture）分界上。我们的循环神经网络以恒定代价一次预测一个词元，然而它实际上只用到历史中最后的两个或三个词元（:numref:`sec_rnn-scratch`），并且不出寥寥几步就会出现梯度消失（vanishing gradient）（:numref:`sec_bptt`），因此它几乎没有机会学会使用多得多的历史。从这里向前有两条路。第一条保留固定大小的状态，同时重新设计循环，使梯度能够在很长的时间跨度上留存下来（:numref:`chap_modern_rnn`）。第二条彻底放弃固定大小的压缩，保留每一个过去词元的表示，并直接跨它们施加注意，代价随序列长度增长——这就是位于现代大语言模型核心的*注意力机制（attention mechanism）*（:numref:`chap_attention`）。无论底下是哪一种架构，本章的子词分词器（subword tokenizer）、每字节比特（bits-per-byte）评估，以及解码算法，都可以直接沿用。

## 小结

解码把语言模型的下一词元分布转换成具体的词元序列。最大化方法寻求高概率输出：贪心解码在每一步做局部认定，既受短视之苦，也受重复循环之苦；束搜索以 $w$ 倍的代价跟踪最高的 $w$ 个假设（候选可以提前终止时使用长度归一化），并在输出空间狭窄的受约束任务上表现出色。对开放式生成而言，采样保留天然的多样性，而温度缩放（:eqref:`eq_temperature`）以及经由 top-$k$、top-$p$ 或 min-$p$ 做的尾部截断，防止低概率的尾部词元让展开脱轨——产出的文本在 distinct-3 多样性上与纯采样相当，同时概率仍然实质性地更高。最后，困惑度评估的是模型而不是解码器；携带循环隐藏状态，可以避免朴素的无状态解码所做的 $O(T^2)$ 重复计算。

## 练习

1. **束搜索的性质。**
    1. 取束宽 2、:numref:`fig_beam-search` 的五词元词表，以及三步。请指定一组条件概率，使得束搜索返回的不是概率最高的三词元序列，并计算这两条序列的概率。你的构造说明束搜索可能以什么方式错过概率最高的序列？
    1. 无论模型如何，在 $T$ 步上都能保证束搜索返回全部 $|\mathcal{V}|^T$ 条序列中概率最高者的最小束宽是多少？
    1. 设 $w \leq |\mathcal{V}|$，并假设不出现序列结束词元。数一数 `beam_search` 在 $T$ 步中对 `step_fn` 的调用次数。再数一数穷举搜索在每个前缀只求值一次时的调用次数。对 $|\mathcal{V}| = 1{,}027$、$T = 50$、$w = 4$ 计算这两个次数。

1. [code] **长度归一化。** 在 `'The Time Traveller'` 与 `'It seemed to me that'` 之后，以 $w = 4$ 运行 `beam_search`，最多 40 个词元。把换行字符的 id，即 `data.tokenizer.encode('\n')[0]`，作为 `eos_id` 传入，并让 $\beta$（参数 `alpha`）在 $\{0, 0.75, 1.5\}$ 上变化。比较获胜候选的长度与总对数概率，并用 :eqref:`eq_beam-search-score` 解释这一趋势。

1. **温度下的截断。** `sample_next` 把每一种截止都施加于 :eqref:`eq_temperature` 的温度缩放分布 $P_\tau$。把 min-$p$ 条件 $P_\tau(x \mid x_{<t}) \geq p_{\min} \max_{x'} P_\tau(x' \mid x_{<t})$ 写成关于未经温度缩放的概率的条件。对五词元分布 0.45、0.25、0.15、0.10、0.05，计算 top-$k$（$k = 2$）、top-$p$（$p = 0.85$）与 min-$p$（$p_{\min} = 0.5$）在 $\tau = 2$ 时各自保留的集合。这三条规则中，哪一条在每一个温度下都保留同一个集合？

1. [code] **Top-$p$ 与 min-$p$。** ● 在 $\tau = 1.5$ 时，在一组取值上分别扫描 top-$p$ 的 $p$ 与 min-$p$ 的 $p_{\min}$。对每种设置，为你自己选定的五个前缀生成 50 个词元的续写，并在生成的词元上记录两个平均：规则所保留的词元个数，以及被抽中的词元在未经温度缩放的模型下的对数概率。把第二个平均对第一个平均作图，每条规则一条曲线。在平均保留个数相同的情况下，哪一条规则抽到的词元概率更高？把你的发现与 :citet:`Nguyen.Baker.Neo.ea.2025` 的结果相比较。

1. [code] **每个词元的常数代价。** ● `step_fn` 对每一个生成的词元都在整个前缀上重新跑一遍网络，因此 $T$ 个词元的续写花费 $O(T^2)$ 次单元更新（:numref:`subsec_cost-of-generation`）。
    1. 为 `step_fn` 写一个有状态的替代：保留 `model.rnn` 的隐藏状态，并且只消费最新的词元，使每次调用只做一次单元更新。验证 `generate` 用两个版本产生相同的贪心续写。
    1. 用两个版本为 50、200 与 800 个词元的 `generate` 计时。根据这些比值估计每种耗时如何随词元数增长，并解释任何偏离单元更新次数所预言的二次增长与线性增长之处。
    1. 为什么同样的替代不能直接搬到 `beam_search` 上？怎样的簿记才能让它成立？

[讨论](https://d2l.discourse.group/t/338)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §8.6]{.kicker}

解码与生成<br>**贪心搜索 · 束搜索与长度归一化 · 温度缩放 · top-k、核采样（top-p）与 min-p 采样 · distinct-n 与复杂度**
:::
:::

::: {.slide title="解码问题：10¹⁵⁰ 条候选续写（The Decoding Problem: 10¹⁵⁰ Candidate Continuations）"}
[动机与组合搜索空间]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(x_1, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t})$$

- **精确的全局最大化不可解：** 在我们含 1,027 个词元的 BPE 词表与 50 个词元的时间跨度上，存在 $1027^{50} > 10^{150}$ 条续写——没有解码器能够枚举这棵搜索树。
- **最大化与采样的两难：** 贪心 argmax 很快把生成器困进确定性的重复循环，而未加剪枝的采样会抽到低概率的尾部词元，让展开脱轨。
:::

::: {.col .fig}
@fig:ch08-rnn-search-space-explosion
:::
:::
:::

::: {.slide title="两类解码器：最大化与采样（Two Families of Decoders: Maximization vs. Sampling）"}
[由任务驱动的解码器选择]{.kicker}

究竟应当搜索一条高概率序列，还是随机地采样，根本上取决于**目标任务的熵**：

::: {.cols .vc}
::: {.col}
- **最大化解码器（贪心与束搜索）：** 近似 $\operatorname*{argmax}_{x_{1:T}} P(x_{1:T})$。最适合**受约束的、低熵任务**，例如语音识别、机器翻译与光学字符识别（optical character recognition, OCR），其输入只容许范围很窄的正确输出。
- **截断采样解码器（温度、Top-$k$、Top-$p$、Min-$p$）：** 重塑或剪去 $P(x_t \mid x_{<t})$ 里不可靠的低概率尾部，再随机抽取。这是**开放式生成**（对话、创意写作）的标准做法；在那里，校准良好的模型把质量铺到许多有效的续写上。
:::

::: {.col .fig .big}
![](../img/mdl-rnn-decoding-taskmap.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="与模型无关的下一词元 logit 接口（A Model-Agnostic Next-Token Logit Interface）"}
[统一的解码器边界]{.kicker}

本节每一种解码算法与我们训练好的循环神经网络语言模型（`RNNLM`，$d = 512, h = 128$，验证困惑度 $\approx 60$）交互时，都只经过黑盒函数 `step_fn(ids) -> logits`，它返回长度为 $|\mathcal{V}| = 1{,}027$ 的一维 NumPy 向量：

@-decoding-a-model-to-decode-from-4

- **对架构和框架都不变：** 因为 `step_fn` 接收一个整数词元 ID 的列表，并以 NumPy 数组返回下一词元 logit，同一份解码器代码可以在任何框架里驱动循环神经网络、状态空间模型或 Transformer。
:::

::: {.slide title="贪心解码与短视陷阱（Greedy Decoding and the Myopia Trap）"}
[最大化族一：贪心搜索]{.kicker}

::: {.cols .vc}
::: {.col}
$$x_t = \operatorname*{argmax}_{x \in \mathcal{V}} P(x \mid x_{<t})$$

- **每个词元一次模型调用：** 确定而且快，在每一步不可逆地认定最高的那个词元。
- **局部 argmax 为何短视：** 在第 1 步认定 $A$（$0.50 > 0.40$）会通向弥散的第 2 步（$0.50 \times 0.30 = 0.15$），从而剪掉分支 $B$，其有把握的续写给出 $0.40 \times 0.90 = 0.36$（高出 $2.4\times$）。
:::

::: {.col .fig}
@fig:ch08-rnn-greedy-myopia-tree
:::
:::
:::

::: {.slide title="神经文本退化：确定性极限环（Neural Text Degeneration: Deterministic Limit Cycles）"}
[贪心展开为何打转]{.kicker}

在 `'The Time Traveller'` 与 `'It seemed to me that'` 之后做 50 个词元的贪心解码，暴露出它第二个、甚至更严重的失败模式——**重复打转**：

@!decoding-greedy-decoding

- **确定性的状态空间吸引子：** 在贪心解码下的自回归循环神经网络里，$\mathbf{H}_t = g(\mathbf{H}_{t-1}, x_t)$ 与 $x_t = \operatorname*{argmax} \mathbf{O}_{t-1}$ 都是确定性映射。一旦轨迹落在它几个词元之前访问过的某个隐藏状态附近，它在数学上就被永远锁进一个周期极限环（limit cycle）。
- **并非只是小型循环神经网络的产物：** Holtzman et al. (2020) 表明，只要开放式文本用似然最大化来解码，参数（parameter）量为 774M 的 GPT-2 Large 里就会出现同样的**神经文本退化**。
:::

::: {.slide title="束搜索：保留得分最高的 w 条部分假设（Beam Search: Retaining the Top-w Partial Hypotheses）"}
[最大化族二：束搜索]{.kicker}

::: {.cols .vc}
::: {.col}
**束搜索**缓解贪心的短视：在每一步维持一束由 $w$ 个得分最高的部分前缀组成的假设（其中**束宽** $w = 1$ 恢复贪心搜索，而 $w \to \infty$ 则趋近穷举搜索）：

- **展开再剪枝的循环（束宽 $w = 2$，$|\mathcal{V}| = 5$）：**
  1. **第 1 步：** 保留 $w = 2$ 个概率最高的首词元（$A$ 与 $C$）。
  2. **第 2 步：** 把每个活跃束在全部 $|\mathcal{V}|$ 个词元上展开（$w|\mathcal{V}| = 10$ 个候选），按累积对数概率 $\log P(x_1) + \log P(x_2 \mid x_1)$ 打分，再剪回到最高的 $w = 2$ 个（$AB$ 与 $CE$）。
  3. **第 $T$ 步：** 总求值次数按 $O(w|\mathcal{V}|T)$ 线性增长（是 $5 + 10 + 10 = 25$，而不是 $|\mathcal{V}|^3 = 125$）。
:::

::: {.col .fig .narrow}
![](../img/mdl-rnn-beam-tree.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="为提前停止的束做长度归一化（Length Normalization for Early-Stopping Beams）"}
[比较变长假设]{.kicker}

::: {.cols .vc}
::: {.col}
$$\textrm{score}\bigl(x_{t_0+1:t_0+T}\bigr) = \frac{1}{T^\beta}\sum_{t=t_0+1}^{t_0+T} \log P(x_t \mid x_{<t})$$

- **原始对数似然（$\beta = 0$）为何偏向短序列：** 每一项 $\log P \le 0$ 都是非正的，因此增加词元会单调地降低累积对数概率，并偏向过早的 `<eos>`。
- **用来插值的指数 $\beta \in [0, 1]$（Wu et al., 2016）：** $\beta \approx 0.75$ 在累积似然与逐词元平均（$\beta = 1$）之间取得平衡。
:::

::: {.col .fig}
@fig:ch08-rnn-length-norm-curves
:::
:::
:::

::: {.slide title="实现带长度归一化的束搜索（Implementing Length-Normalized Beam Search）"}
[从零实现与评估]{.kicker}

每个束至多有 $w$ 个扩展能够存活，因此每个束只保留自己最高的 $w$ 个词元：

@-decoding-beam-search-1
:::

::: {.slide title="实现带长度归一化的束搜索（续）（Implementing Length-Normalized Beam Search (cont.)）"}
[从零实现与评估]{.kicker}

@!decoding-beam-search-2

- **模型似然更高，重复却仍在：** 把束从 $w = 1 \to 4$ 加宽，会找到对数概率得分更高的续写（长度归一化得分不那么负），然而开放式文字仍会塌缩成重复的分句。
:::

::: {.slide title="祖先采样与不可靠尾部问题（Ancestral Sampling and the Unreliable Tail Problem）"}
[采样族：动机]{.kicker}

::: {.cols .vc}
::: {.col}
$$x_t \sim P(x_t \mid x_{<t})$$

- **纯采样为何脱轨（Holtzman et al., 2020）：** softmax 给全部 $|\mathcal{V}| = 1{,}027$ 个词元都赋予正概率。在 `'The Time Traveller'` 之后，概率最高的 140–174 个词元持有 $90\%$ 的质量；其余 $\sim 850$–890 个不合理的尾部词元在**每一步共享至多 $10\%$**。
- **50 步上的复合失败：** 若每步抽到尾部的比率为 $10\%$，则在 50 个词元的展开里，只有 $(1 - 0.1)^{50} \approx 0.005$ 能够避免抽到一个使后续上下文脱轨的尾部词元。
:::

::: {.col .fig}
@fig:ch08-rnn-unreliable-tail-rollout
:::
:::
:::

::: {.slide title="温度缩放：重塑 softmax 的熵（Temperature Scaling: Reshaping Softmax Entropy）"}
[采样控制一：温度]{.kicker}

**温度缩放**在施加 softmax 之前，把 logit 向量 $\mathbf{o} \in \mathbb{R}^{|\mathcal{V}|}$ 除以 $\tau > 0$：

$$P_\tau(x \mid x_{<t}) = \frac{\exp(o_x / \tau)}{\sum_{x' \in \mathcal{V}} \exp(o_{x'} / \tau)} \propto P(x \mid x_{<t})^{1/\tau}$$

@!decoding-the-same-prefix-under-every-strategy-1

- **三种区间：** $\tau \to 0^+$ 收敛到确定性的贪心 argmax；$\tau = 1$ 恢复未经改动的祖先采样；$\tau > 1$ 把分布朝均匀展平（在 $\tau = 2.0$ 时，尾部字节破坏英语，甚至破坏合法的 UTF-8）。
- **为什么单靠温度是一件钝的工具：** 降低 $\tau$（例如 $\tau = 0.5$）要压住不可靠尾部，唯有同时压垮概率最高的 3–5 个合理头部词元之间的多样性。
:::

::: {.slide title="三条尾部截断规则：Top-k、Top-p 与 Min-p（Three Tail-Truncation Rules: Top-k, Top-p, and Min-p）"}
[采样控制二：尾部截断]{.kicker}

截断采样器并不扭曲分布的头部，而是把词元按降序 $P(x_{(1)}) \ge P(x_{(2)}) \ge \cdots \ge P(x_{(|\mathcal{V}|)})$ 排列，把截止名次 $K$ 之外的一切置零，对存活下来的头部重新归一化，再采样：

| 截断规则 | 存活支撑集 $\mathcal{S}$ | 玩具分布 $(0.45, 0.25, 0.15, 0.10, 0.05)$ | 对模型熵的适应 |
|---|---|---|---|
| **Top-$k$**（Fan et al., 2018） | 固定的名次个数：$\{x_{(1)}, \ldots, x_{(k)}\}$ | $k = 2 \implies \{0, 1\}$（质量 $0.70$） | **没有（死板）：** 无论熵接近 $0$ 还是很高，都保留 $k$ 个词元 |
| **Top-$p$ / 核采样**（Holtzman et al., 2020） | 满足 $\sum_{i=1}^K P(x_{(i)}) \ge p$ 的最小头部 | $p = 0.80 \implies \{0, 1, 2\}$（累积质量 $0.85 \ge 0.80$） | **累积质量：** 尖峰时缩小，平坦时放宽 |
| **Min-$p$**（Nguyen et al., 2025） | 相对下限：$\{x : P(x) \ge p_{\min}\,P(x_{(1)})\}$ | $p_{\min} = 0.50 \implies P(x) \ge 0.225 \implies \{0, 1\}$ | **相对于领先者：** 阈值直接随最高置信度 $P(x_{(1)})$ 缩放 |

@!decoding-a-unified-sampler-3
:::

::: {.slide title="十五行里的统一可组合采样器（A Unified Composable Sampler in Fifteen Lines）"}
[从零实现]{.kicker}

每条规则都归结为：排好序的头部词元里，有多少个 `keep` 在重新归一化之后仍然存活：

@-decoding-a-unified-sampler-1
:::

::: {.slide title="十五行里的统一可组合采样器（续）（A Unified Composable Sampler in Fifteen Lines (cont.)）"}
[从零实现]{.kicker}

@-decoding-a-unified-sampler-2
:::

::: {.slide title="训练好的模型上截止的几何视图（Geometric View of Cutoffs on a Trained Model）"}
[在双对数坐标上观察截断]{.kicker}

把训练好的循环神经网络在 `'The Time Traveller'` 之后、排好序的下一词元概率画到双对数坐标上，每条截断规则都有清楚的几何含义：

::: {.cols .vc}
::: {.col}
- **头部与尾部的结构：** 概率在名次 $1\text{--}100$ 上平缓衰减（$\approx 0.1 \to 10^{-3}$），然后坠入一个 900 个词元的噪声尾部。
- **竖向截止与水平截止：**
  - **Top-$k$（$k = 20$，品红虚线）：** 名次 20 处的一道固定竖墙。
  - **Top-$p$（$p = 0.9$，绿色）：** 竖墙动态放在累积面积达到 $90\%$ 的地方。
  - **Min-$p$（$p_{\min} = 0.05$，红色）：** 名次 1 峰值的 $5\%$ 处的水平地板（$0.05\,P(x_{(1)})$）；横条以下的一切都被剪掉。
:::

::: {.col .fig}
@!decoding-one-distribution-three-cutoffs-1
:::
:::
:::

::: {.slide title="自适应截止如何响应模型置信度（How Adaptive Cutoffs Respond to Model Confidence）"}
[尖峰上下文与不确定上下文]{.kicker}

把不确定的前缀 `'The Time Traveller'` 与高度可预测的前缀 `'The Time'`（在这本中篇小说的 13 次出现里有 11 次后面跟着 `' Traveller'`）相比较，可以看出三种截止在不同的熵区间里如何表现：

@!decoding-one-distribution-three-cutoffs-2

- **当模型有把握时（`'The Time'`，高 $P_{\max}$）：** Top-$k = 20$ 会愚蠢地放进 19 个不太可能的词元，而 top-$p$ 与 min-$p$ 都急剧收缩到仅仅几个候选。
- **当模型不确定时（`'The Time Traveller'`，平坦的头部）：** 要积累概率质量的 $90\%$，**top-$p = 0.9$ 必须保留大约 140–175 个词元，并深入尾部**，而 **min-$p = 0.05$ 只保留落在领先者 $20\times$ 之内的词元**（大约 10 到 30 个合理选择）。
:::

::: {.slide title="各解码策略的正面生成比较（Head-to-Head Generation Across Decoding Strategies）" layout="tall-output"}
[定性的展开比较]{.kicker}

从 `'The Time Traveller'` 出发，在贪心解码、纯采样（$\tau = 1$）以及我们的三种截断采样器下生成 50 个词元的续写，定性上的改进立刻就看得出来：

@!decoding-the-same-prefix-under-every-strategy-2

- **打破循环，又不落入尾部的胡话：** 贪心解码锁进确定性循环，纯 $\tau = 1$ 采样偶尔跌进不合理的子词拼接，而 `top-k=20`、`top-p=0.9` 与 `min-p=0.05` 都生成多样的、不打转的续写。
:::

::: {.slide title="量化似然与多样性（Distinct-3）（Quantifying Likelihood vs. Diversity (Distinct-3)）"}
[20 个提示上的系统基准]{.kicker}

为了量化**模型似然**（每个生成词元的平均对数概率）与**词汇多样性**之间的权衡，我们在 20 次随机的、100 个词元长的展开上测量 **$\textrm{distinct-}3$**（互不相同的三元词组与全部三元词组之比，其中 $1.00$ 表示零重复）：

@!decoding-evaluating-generated-text

- **最大化的塌缩：** 贪心与束搜索（$w = 4$）达到最高的逐词元对数概率（$\approx -1.5$ 到 $-2.2$ 纳特，束搜索高于贪心），然而它们的 `distinct-3` 得分塌缩（$\approx 0.15\text{--}0.30$），因为其输出中超过 $70\%$ 由重复的三元词组组成。
- **截断采样的合适折中：** 纯采样（$\tau = 1$）达到 `distinct-3` $\approx 0.99$，但似然很低（$\approx -4.0$ 纳特）；`top-k=20` 与 `min-p=0.05` 保留几乎相同的多样性（`distinct-3` $\approx 0.97\text{--}0.99$），同时把逐词元对数概率提高整整一纳特（$\approx -2.9$ 纳特）。
:::

::: {.slide title="为什么困惑度评估的是模型，而不是解码器（Why Perplexity Evaluates Models, Not Decoders）"}
[把模型质量与解码器选择分开]{.kicker}

语言建模里一个常见的陷阱，是试图用困惑度（或生成文本的模型对数似然）来给解码算法排名：

- **困惑度在人类文本上为模型打分：** $\textrm{PPL} = \exp(-\frac{1}{T}\sum_t \log P(x_t \mid x_{<t}))$ 评估的是模型的分布把多少概率质量赋给**留出的、有标准答案的段落**——在调用任何解码器之前。
- **生成文本的模型似然为何是同义反复：** 用 $\frac{1}{T}\sum_t \log P(\hat{x}_t \mid \hat{x}_{<t})$ 给生成输出打分，总会把贪心或束搜索封为“优胜者”，即便得到的文本是一段退化的循环（`"and the time traveller and the time traveller..."`）。
- **恰当的解码器评估：** 用表面诊断（`distinct-n`、重复率）抓住退化，在受约束任务上用参照指标 BLEU、COMET 与词错误率（word error rate, WER），在开放式生成上用盲测的人类偏好（或校准过的评判评估）。
:::

::: {.slide title="推理复杂度：无状态的 O(T²) 与缓存的 O(T)（Inference Complexity: Stateless O(T²) vs. Cached O(T)）"}
[自回归生成的系统代价]{.kicker}

::: {.cols .vc}
::: {.col}
- **无状态的前缀重算（`step_fn(ids)`）：** 在第 $t$ 步把网络在 $x_{1:t}$ 上重跑，一共做 $\sum_{t=1}^T t = O(T^2)$ 次单元更新。
- **有状态的循环携带（`predict`）：** 把 $\mathbf{H}_{t-1} \in \mathbb{R}^h$ 向前传递，代价是**每个词元 1 次单元更新**（合计 $O(T)$），并且在任何序列长度上状态都固定为 $512$ 字节。
- **下一视野（第 §{num:chap_attention}–§{num:chap_modern_rnn} 章）：** 用门控（gate）或状态空间模型（SSM）升级 $\mathbf{H}_t$，使梯度在 $O(1)$ 的空间里存活（§{chap_modern_rnn}），或者经由自注意力（self-attention）保留全部过去词元的键/值（key/value, K/V）向量，内存代价为 $O(T)$（§{chap_attention}–§{num:chap_transformers}）。
:::

::: {.col .fig .big}
@fig:ch08-rnn-stateless-vs-stateful-decode
:::
:::
:::

::: {.slide title="概念检查：束搜索、截止与复杂度（Concept Check: Beam Search, Cutoffs & Complexity）"}
[检验你的理解]{.kicker}

用下面几问检验你对解码算法及其计算性质的掌握：

1. **束搜索的函数求值：** 词表大小 $|\mathcal{V}| = 1{,}027$，生成长度 $T = 50$，束宽 $w = 4$（假设没有提前的 `<eos>`），`beam_search` 在这 50 步里调用 `step_fn` 多少次？与在全部 $|\mathcal{V}|^T$ 条序列上的穷举搜索相比又如何？
2. **尖峰分布上的 Top-$p$ 与 Min-$p$：** 假设在第 $t$ 步，最高词元的概率为 $P(x_{(1)}) = 0.95$，第二名的概率为 $P(x_{(2)}) = 0.04$，其余 1,025 个词元共享 $0.01$。在（a）$p = 0.90$ 的 top-$p$ 与（b）$p_{\min} = 0.05$ 的 min-$p$ 之下，究竟哪些词元存活？
3. **截止对温度是否不变：** `sample_next` 在温度缩放 $P_\tau(x) \propto P(x)^{1/\tau}$ *之后*施加 top-$k$、top-$p$ 与 min-$p$。这三条规则中，哪一条在每一个温度 $\tau > 0$ 下都保留**完全相同的词元支撑集**？

:::

::: {.slide title="概念检查：束搜索、截止与复杂度（答案）（Concept Check: Beam Search, Cutoffs & Complexity (Answers)）"}
[检验你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. **`beam_search` 对 `step_fn` 做 $1 + 49 \times 4 = 197$ 次调用**（第 1 步在初始提示上调用 1 次，然后在第 $2, \ldots, 50$ 步每步调用 $w = 4$ 次，并为 $1027 + 49 \times 4 \times 1027 = 202{,}319$ 个候选扩展打分），而穷举搜索中的序列数 $> 10^{150}$。
2. **（a）Top-$p$（$p = 0.90$）只保留 $1$ 个词元（$x_{(1)}$）**，因为 $0.95 \ge 0.90$ 已经超过阈值，表现得纯粹贪心，并排除那个占 $4\%$ 的第二名。**（b）Min-$p$（$p_{\min} = 0.05$）保留 $1$ 个词元（$x_{(1)}$）**，因为截止是 $0.05 \times 0.95 = 0.0475 > 0.04$（或者，只要 $P(x_{(2)}) \ge 0.0475$，就把 $x_{(2)}$ 也一并保留）。
3. **Top-$k$ 对 $\tau > 0$ 不变：** 因为对所有 $\tau > 0$，$p \mapsto p^{1/\tau}$ 都严格递增，它保持全部词元的名次顺序，所以最高的 $k$ 个词元从不改变（而 top-$p$ 与 min-$p$ 的支撑集大小会随着 $\tau$ 把分布展平或变尖而改变）。
:::
:::

::: {.slide title="小结：解码策略比较（Summary: Decoding Strategies Compared）"}
[本节要点]{.kicker}

| 策略 | 选择 / 截断规则 | 关键超参数 | 对分布形状的适应性 | 每步的模型调用 | 主要用途与失败模式 |
|---|---|---|---|---|---|
| **贪心解码** | $x_t = \operatorname*{argmax}_{x} P(x \mid x_{<t})$ | 无（$\tau = 0$） | 确定性的单一峰值 | $1$ | 快速的基线（baseline）；短视，并锁进确定性的重复循环 |
| **束搜索** | 按 $\frac{1}{T^\beta}\sum \log P$ 保留 top-$w$ 个前缀 | 束宽 $w$，长度指数 $\beta \approx 0.75$ | 并行跟踪 $w$ 条路径 | $w$ | 受约束任务的标准做法，例如机器翻译（MT）与自动语音识别（automatic speech recognition, ASR）；在开放式文本上仍然打转 |
| **温度采样** | 从 $P_\tau(x) \propto \exp(o_x / \tau)$ 中采样 | 温度 $\tau > 0$ | 均匀地变尖（$\tau < 1$）或展平（$\tau > 1$） | $1$ | 全局地重塑熵；冷却尾部的同时也会杀掉头部的多样性 |
:::

::: {.slide title="小结：解码策略比较（续）（Summary: Decoding Strategies Compared (cont.)）"}
[本节要点]{.kicker}

| 策略 | 选择 / 截断规则 | 关键超参数 | 对分布形状的适应性 | 每步的模型调用 | 主要用途与失败模式 |
|---|---|---|---|---|---|
| **Top-$k$ 采样** | 从 $P_\tau$ 名次最高的 $k$ 个里采样 | 个数 $k \in \{1, \ldots, \lvert\mathcal{V}\rvert\}$ | **大小固定为 $k$**，与模型置信度无关 | $1$ | 切掉名次 $k$ 以外的尾部；分布呈尖峰时会放进 $k-1$ 个差的词元 |
| **Top-$p$（核采样）** | 满足 $\sum_{i=1}^K P_\tau(x_{(i)}) \ge p$ 的最小头部 | 累积质量 $p \in (0, 1)$（例如 $0.9$） | **随质量适应**（尖峰时缩小，平坦时放宽） | $1$ | 适应熵；在高 $\tau$ 时可能深入平坦尾部，达到数百个词元 |
| **Min-$p$ 采样** | 保留 $\{x : P_\tau(x) \ge p_{\min} P_\tau(x_{(1)})\}$ | 相对下限 $p_{\min}$（例如 $0.05$） | **随置信度适应**（直接随领先者 $P_{\max}$ 缩放） | $1$ | 在各种温度下都稳健；防止平坦分布把噪声尾部卷进来 |
:::

