# 预算：库内部（仅构建，不列入目录）（Budgets: Library Internals (build-only, unlisted)）

<!--
This file is not listed in `_quarto.yml`/`CHAPTER_NUMBERING` and is
never rendered or executed as a notebook: `make lib` only scans it for
`#@save` blocks, and `gen_notebooks.py` excludes it via `LIB_ONLY_FILES`.
It holds the library code of :numref:`sec_lm_budgets`
that the section explains in a sentence but does not show
(docs/code-guide.md 7.1): 21.6's committed result and its regeneration
job, the ladder's points (or the labelled simulated ladder while the
ladder campaign is pending), the training rate read from a run's log, and
the decode-rate harness behind `d2l.decode_rates` (with the anatomy of a
batch-1 step: copy bandwidth, per-kernel fixed cost, kernel census, the
compiled step and a dedicated decoder).
-->

<!-- Not rendered; it sets the "Defined in" suffix of the docstrings. -->
:label:`sec_lm_budgets`

## 登记表（Registries）

托管结果（d2l-data R2），每次上传一条。

```{.python .input #budgets-lib-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['lm-decode-rates-v3'] = (
    d2l.LM_DATA_URL + 'lm-decode-rates-v3.json.gz',
    '3f73ed4d9837d80471fc09e7adf69561e68f0bbd')
```

解码速率在一整块 RTX 4090 上由
`python tools/lm_regen.py decode-rates` 测量（在 GPU 锁辅助程序之下，卡上没有
其他进程，默认时钟；Qwen3
权重被缓存之后大约一小时：编译栈的自动调优和四次 vLLM 引擎
启动占去其中大部分）。版本 3（修复轮）把批量 1 的一步的解剖加到版本 1 的速率上；版本 2 在堆叠缓存上给编译栈计时（`_per_layer_cache` 说明那为什么慢），并且从不
登记。`lm-decode-rates-v1` 在版本 3 被登记之前一直登记着；
修剪工具把两者都列出。

```{.python .input #budgets-lib-artifacts}
%%tab pytorch
#@save
d2l.PRETRAIN_ARTIFACTS['decode-rates'] = (
    'lm-decode-rates-v3', 'json-table')

#@save
DECODE_LIMIT_GIB = 22.5  # a configuration above this is infeasible

#@save
def _decode_call():
    """The page's decode_rates call (budgets.md, 'Measured Decode Rates')."""
    return dict(models=('r2', 'Qwen/Qwen3-0.6B', 'Qwen/Qwen3-1.7B',
                        'Qwen/Qwen3-4B'),
                batches=(1, 8, 32, 128), ctx=1024, new_tokens=128)

#@save
d2l.PRETRAIN_JOBS['decode-rates'] = ('decode_rates', lambda: _decode_call())
```

## 阶梯的点（The Ladder's Points）

本节的拟合读取 21.2 阶梯的十二个完毕点
（四个大小、三个预算），并且为其敏感性检查读取平台点（plateau points）（分支的未衰减起始状态）。在阶梯战役
待定时，一条模拟阶梯作为替身：同样十二个 $(N, D)$ 点，
带 Hoffmann 等人拟合的损失，加上 t1
运行种子散布的高斯噪声，并如此标注；不从它宣称任何指数。

```{.python .input #budgets-lib-ladder}
%%tab pytorch
#@save
LADDER_SIZES = ('ladder-25m', 'ladder-54m', 'ladder-88m', 'r2')

#@save
HOFFMANN_FIT = (1.69, 406.4, 410.7, 0.34, 0.28)  # E, A, B, alpha, beta
# Hoffmann et al. (2022), as in sec_scaling-laws; budgets.md's FITS too

#@save
SIMULATED_LADDER = ('ladder pending (campaign C1); '
                    'simulated at the Hoffmann fit')

#@save
SIM_SEED_SD = 0.01  # nats, while the t1 seeds are not committed

#@save
_LADDER_COLUMNS = ['size', 'N', 'tokens', 'tokens_per_param', 'val_loss',
                   'finished']

#@save
def _preset_params(preset):
    """Exact parameter count of a preset (built on the meta device)."""
    with torch.device('meta'):
        model = d2l.PackedGPT.from_arch(d2l.r2_config(preset).arch)
    return sum(p.numel() for p in model.parameters())

#@save
def _ladder_plan():
    """The planned points of the ladder: per size the main run's budget and
    the two branch budgets (finished), and the branches' starting states
    (plateau), as rows (size, N, tokens, finished)."""
    rows = []
    for size in LADDER_SIZES:
        cfg, N = d2l.r2_config(size), _preset_params(size)
        per_step = cfg.global_batch * cfg.arch.T
        rows.append((size, N, cfg.steps * per_step, True))
        for start, decay in d2l._preset_saves(size)['branches']:
            rows.append((size, N, (start + decay) * per_step, True))
            rows.append((size, N, start * per_step, False))
    return pd.DataFrame(rows, columns=['size', 'N', 'tokens', 'finished'])

#@save
def _seed_sd():
    """The t1 runs' seed standard deviation of the final validation loss
    when they are committed, else SIM_SEED_SD."""
    key = d2l.PRETRAIN_ARTIFACTS['t1-runs'][0]
    if key not in d2l.DATA_HUB:
        return SIM_SEED_SD
    log = d2l.load_artifact('t1-runs').dropna(subset=['val_loss'])
    final = log.groupby('seed')['val_loss'].last()
    return float(final.std(ddof=1)) if len(final) > 1 else SIM_SEED_SD

#@save
def _simulated_ladder(seed=0):
    """The twelve planned finished points with Hoffmann et al.'s losses plus
    Gaussian noise of the seed spread; no plateau points."""
    plan = _ladder_plan()
    pts = plan[plan['finished']].reset_index(drop=True)
    E, A, B, alpha, beta = HOFFMANN_FIT
    N, D = pts['N'].to_numpy(float), pts['tokens'].to_numpy(float)
    noise = np.random.default_rng(seed).normal(0, _seed_sd(), len(pts))
    pts['val_loss'] = E + A / N ** alpha + B / D ** beta + noise
    return pts

#@save
def ladder_points():
    """The ladder's points (21.2): per size the finished points of three
    budgets and the plateau points, with columns size, N (parameters),
    tokens, tokens_per_param, val_loss (nats) and finished; while the
    ladder campaign is pending, the simulated ladder, labelled."""
    key = d2l.PRETRAIN_ARTIFACTS['ladder-evals'][0]
    if key in d2l.DATA_HUB or d2l._regenerates('ladder-evals'):
        evals = d2l.load_artifact('ladder-evals')
        pts = evals.points.rename(columns={'P': 'N'})
        label = d2l._label_of(evals)
    elif ({'ladder', 'ladder-evals', 'reference-run'} & d2l.PRETRAIN_PENDING
          or d2l._regenerating()):
        pts = _simulated_ladder()
        label = SIMULATED_LADDER
    else:
        raise KeyError('ladder-evals is not committed yet')
    if label != SIMULATED_LADDER and pts['finished'].all():
        raise ValueError('the ladder has no plateau points')
    pts = pts.assign(tokens_per_param=pts['tokens'] / pts['N'],
                     rank=pts['size'].map(LADDER_SIZES.index))
    pts = pts.sort_values(['finished', 'rank', 'tokens'], ascending=[
        False, True, True]).reset_index(drop=True)[_LADDER_COLUMNS]
    return d2l._show_label(d2l._with_label(pts, label))

#@save
def show_ladder_label(points):
    """Print the label of a stand-in ladder (the simulated one while the
    ladder campaign is pending, or a smoke run), so that no number fitted
    to it passes for the campaign's; return whether it is simulated."""
    d2l._show_label(points)
    return d2l._label_of(points) == SIMULATED_LADDER
```

## 训练速率（The Training Rate）

每个训练词元（token）的 GPU 秒来自参考运行的日志（或其
带标签的替身，即 t1 运行）：所用 GPU 在各步上的中位数
除以全局每秒词元。把该速率按与 $N$ 成比例缩放到其他大小，保持测得的 MFU 固定。没有已提交日志时，在 $6N$ 计数上假定
MFU 为 0.40，并如此说明。

```{.python .input #budgets-lib-training-rate}
%%tab pytorch
#@save
TrainRate = collections.namedtuple('TrainRate', 'seconds N mfu label')

#@save
ASSUMED_MFU = 0.40  # used only while no training log is committed

#@save
def training_rate(log):
    """GPU-seconds per training token of the run that wrote log (the
    reference run or its labelled stand-in) and that run's N (the matrix
    parameters of 6ND): TrainRate(seconds, N, mfu, label); with an empty
    (pending) log, the reference model at ASSUMED_MFU, labelled."""
    peak = d2l.GPU_PEAK_BF16['NVIDIA GeForce RTX 4090']
    if len(log) and 'tok_s' in log:
        arch = d2l.Arch(**log.attrs['config']['runs'][0]['arch'])
        N = d2l.flops_per_token(arch) / 6
        seconds = float(log['world'].median() / log['tok_s'].median())
        return TrainRate(seconds, N, float(log['mfu'].median()),
                         d2l._label_of(log))
    N = d2l.flops_per_token(d2l.r2_config('r2').arch) / 6
    return d2l._show_label(TrainRate(
        6 * N / (ASSUMED_MFU * peak), N, ASSUMED_MFU,
        f'training log pending; MFU {ASSUMED_MFU:.2f} assumed'))
```

## 解码速率测量装置（The Decode-Rate Harness）

`decode_rates` 在一块 GPU 上测量贪心解码（greedy decode）：对每一个模型和批量（batch），
一份 `ctx + new_tokens` 个位置的键值缓存（key–value cache, KV cache），其前 `ctx` 个持有
随机的键（key）和值（value）（一步的时间不依赖于它们），然后
`new_tokens` 步，每一步写入一个位置并注意到直到该位置的缓存。一步是一个静态形状函数（位置是一个设备（device）
张量（tensor）；注意力（attention）读取整个缓冲区（buffer），未写入的槽被掩码（mask），
作为两次批量乘积，查询（query）头按键值头分组，
因此缓存只读一次），因此它被
记录一次为 CUDA 图（CUDA graph）并重放，这去掉小模型的即时（eager）解码在每一步都要付的每个计算核启动成本。每一次
重复在位置 `ctx` 重新开始并重写同样的缓存槽，这
等价于预填充（prefill）缓存的一份新鲜副本。三次计时重复（一次预热（warmup）之后）上每步毫秒的中位数和四分位数；峰值
内存来自 `torch.cuda.max_memory_reserved`；估计或峰值超过 `DECODE_LIMIT_GIB` 的配置不可行。对 Qwen3
各行，Hugging Face 模型在批量 1 上的 `d2l.hf_decode_ms` 被记录
以供参照（不打印）：Hugging Face 的即时速率，测量装置必须超过它，否则运行停止。页面把速率与
一步所读字节的屋顶线（roofline）比较，即 `ctx + new_tokens`
个槽的整个缓冲区。

同一次运行测量批量 1 的一步的解剖（修复轮，裁定
“讲授差别”），分三部分：

- **这块卡的两个常数**，在任何模型被加载之前（`_decode_box`）：
  - 一个计算核能达到的带宽：一块 2 GiB
    缓冲区的设备到设备复制，用 CUDA 事件计时，20 次。一次复制读缓冲区并
    写下它，因此它搬动缓冲区字节的两倍（`_copy_gbs`）；只除以
    缓冲区会使带宽减半；
  - CUDA 图里一个计算核的固定成本：一张 1,000 次
    单元素加法的图，重放 20 次，按每个计算核。
- **每个模型，在批量 1：**
  - 一步即时步的计算核清点：GPU 运算（计算核、设备
    复制、memset）在一份 `torch.profiler` 轨迹里计数（`_kernel_census`）；
  - 同一步经由 `torch.compile`（模式
    `max-autotune-no-cudagraphs`：融合的逐元素（elementwise）计算核、自动调优的
    GEMM），其清点，以及它被捕获为 CUDA 图时的时间，计时
    方式与即时步相同。
- **一个专用解码器：** vLLM 在它自己的环境里（`D2L_VLLM` 点名
  其 `vllm` 可执行文件；从不安装进框架（framework）环境），
  作为子进程运行，每个模型启动一次引擎，CUDA 图开启并且
  贪心采样。参考模型（随机权重，如上）用 `packed_to_hf` 导出到一个临时文件夹，事后删除；Qwen3 模型从其钉扎修订从本地 Hub 缓存加载。一步的成本是一次 `1 + new_tokens` 个词元的生成的时间，减去从同一段 `ctx` 个词元的随机提示（prompt）做一次单词语生成的时间，再除以 `new_tokens`（三次重复、一次预热之后的中位数和四分位数）。驱动还记录引擎核心所解析的模式（其 CUDA 图模式，异步调度开或关），与该行一起保存，并连同 vLLM 自己关于图和编译的那些行写入运行的日志。一次重新生成在测量任何东西之前检查环境：除非 `D2L_VLLM` 点名 vLLM `VLLM_PIN`，或为 `none`（那时每一行都说 `not measured`），否则它停止。每一个引擎在它自己的进程组里运行，当驱动结束或超时时整组被杀掉（引擎核心是一个子进程，它会保住其 GPU 内存）；导出、引擎或结果失败的模型只损失它自己的那一行，该行说 `not measured` 以及原因。

```{.python .input #budgets-lib-decode}
%%tab pytorch
#@save
def _decode_config(name):
    """(layers, kv heads, head width, a meta-device model) of 'r2' or a
    pinned Qwen3 checkpoint (its config.json only, no weights)."""
    if name == 'r2':
        arch = d2l.r2_config('r2').arch
        with torch.device('meta'):
            model = d2l.PackedGPT.from_arch(arch)
        return arch.L, arch.H_kv, arch.d_h, model
    import huggingface_hub
    def get(**kwargs):
        return huggingface_hub.hf_hub_download(
            name, 'config.json', revision=d2l.HF_REVISIONS[name], **kwargs)

    with d2l._quiet():
        try:  # the cached copy first: a build host may be offline
            path = get(local_files_only=True)
        except Exception:  # noqa: BLE001 (not cached yet)
            path = get()
    with open(path) as f:
        cfg = json.load(f)
    with torch.device('meta'):
        model = d2l.Qwen3GPT(**d2l.qwen3_gpt_kwargs(cfg))
    head = cfg.get('head_dim') or cfg['hidden_size'] // cfg[
        'num_attention_heads']
    return (cfg['num_hidden_layers'], cfg['num_key_value_heads'], head,
            model)

#@save
def decode_shapes(models):
    """Per model: parameters and bf16 key-value bytes per cached token
    (2 L H_kv d_h 2), from the configurations alone."""
    rows = []
    for name in models:
        L, H_kv, d_h, model = _decode_config(name)
        rows.append(dict(model=name, params=sum(
            p.numel() for p in model.parameters()),
            kv_bytes=2 * L * H_kv * d_h * 2))
    return pd.DataFrame(rows)

#@save
def _decode_step(model, max_len):
    """One greedy decode step with static shapes: step(token, ks, vs, pos)
    writes the keys and values of token (batch, 1) at position pos (a
    0-dim device tensor) and attends to positions 0..pos (the slots after
    it masked); then token <- argmax and pos <- pos + 1, in place; returns
    the logits. The attention of the one query is two batched products
    over the cache with the query heads grouped by key-value head, so the
    cache is read once and never repeated per query head."""
    p, att0 = model.token_emb.weight, model.blks[0].attention
    d_h, H, H_kv = att0.head_dim, att0.num_heads, att0.num_kv_heads
    inv = (1.0 / float(model.rope_theta) ** (torch.arange(
        0, d_h, 2, dtype=torch.float32) / d_h)).to(p.device)
    slots = torch.arange(max_len, device=p.device)
    W = model.lm_head.weight if hasattr(model, 'lm_head') else p

    def step(token, ks, vs, pos):
        B = token.shape[0]
        angles = pos.float().view(1, 1) * inv
        tables = torch.cos(angles), torch.sin(angles)
        bias = torch.zeros(max_len, device=p.device).masked_fill(
            slots > pos, -math.inf)  # the slots not written yet
        H_ = model.token_emb(token)
        for i, blk in enumerate(model.blks):
            att = blk.attention
            q, k, v = att.qkv(blk.norm1(H_), tables=tables)
            ks[i].index_copy_(2, pos.view(1), k)
            vs[i].index_copy_(2, pos.view(1), v)
            q = q.reshape(B, H_kv, H // H_kv, d_h)  # heads by kv head
            s = (q @ ks[i].transpose(-1, -2)).float() / math.sqrt(d_h)
            a = torch.softmax(s + bias, -1).to(q.dtype)
            Y = (a @ vs[i]).reshape(B, 1, H * d_h)
            H_ = H_ + att.W_o(Y)
            H_ = H_ + blk.ffn(blk.norm2(H_))
        logits = F.linear(model.norm(H_[:, -1]), W)
        token.copy_(logits.argmax(-1, keepdim=True))
        pos.add_(1)
        return logits
    return step

#@save
def _decode_estimate(params, kv_bytes, batch, max_len, vocab):
    """GiB of the weights, the cache and the logits of a configuration."""
    return (2 * params + batch * max_len * kv_bytes
            + 6 * batch * vocab) / 2**30

#@save
def _graph(step, args):
    """step(*args) captured as a CUDA graph (after three warm-up calls on a
    side stream); returns its replay."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            step(*args)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step(*args)
    return g.replay

#@save
def _decode_state(model, batch, ctx, new_tokens):
    """(token, ks, vs, pos) of a decode run: a cache of ctx + new_tokens
    slots filled with random keys and values, the position at ctx."""
    ks, vs = model.init_cache(batch, ctx + new_tokens)
    ks.normal_(), vs.normal_()  # a step's time does not depend on them
    token = torch.zeros(batch, 1, dtype=torch.long, device=ks.device)
    return token, ks, vs, torch.tensor(ctx, device=ks.device)

#@save
def _time_steps(run, pos, ctx, new_tokens, warmup=1, repeats=3):
    """Milliseconds per call of run() (one decode step; median, first and
    third quartile over the repeats), each repeat new_tokens calls with
    the position reset to ctx."""
    times = []
    for _ in range(warmup + repeats):
        pos.fill_(ctx)
        t = d2l.Benchmark(lambda: [run() for _ in range(new_tokens)],
                          0, 1).time
        times.append(1e3 * t / new_tokens)
    return np.percentile(times[warmup:], [50, 25, 75])

#@save
def _time_decode(model, batch, ctx, new_tokens, warmup=1, repeats=3,
                 graph=True):
    """Milliseconds per decode step (median, first and third quartile over
    the repeats), each repeat new_tokens steps from position ctx."""
    with torch.inference_mode():
        args = _decode_state(model, batch, ctx, new_tokens)
        step = _decode_step(model, ctx + new_tokens)
        run = (_graph(step, args) if graph else lambda: step(*args))
        return _time_steps(run, args[3], ctx, new_tokens, warmup, repeats)

#@save
def _copy_gbs(buffer_bytes, seconds):
    """GB/s of a device-to-device copy of buffer_bytes that took seconds:
    a copy reads the buffer and writes it, so it moves 2 x buffer_bytes."""
    return 2 * buffer_bytes / np.asarray(seconds, dtype=float) / 1e9

#@save
def _event_seconds(fn, repeats):
    """Seconds of each of repeats calls of fn(), timed with CUDA events."""
    times = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / 1e3)
    return np.array(times)

#@save
_BOX_COLUMNS = ['gpu', 'copy_gib', 'copies', 'copy_gbs', 'copy_q1',
                'copy_q3', 'tiny_kernels', 'kernel_us', 'kernel_q1',
                'kernel_q3']

#@save
def _decode_box(copy_gib=2, kernels=1000, repeats=20):
    """The card's two constants of a decode step, as a one-row table: the
    bandwidth of a device-to-device copy of copy_gib GiB (GB/s, counting
    the bytes read and written) and the fixed cost of one kernel in a CUDA
    graph (µs: a graph of `kernels` one-element additions, per kernel);
    median and quartiles of repeats each, after warm-up."""
    n = copy_gib * 2**30
    src = torch.ones(n, dtype=torch.uint8, device='cuda')
    dst = torch.empty_like(src)
    for _ in range(3):
        dst.copy_(src)
    gbs = _copy_gbs(n, _event_seconds(lambda: dst.copy_(src), repeats))
    del src, dst
    d2l.lm_free()
    x = torch.zeros(1, device='cuda')

    def tiny():
        for _ in range(kernels):
            x.add_(1)
    replay = _graph(tiny, ())
    us = 1e6 * _event_seconds(replay, repeats) / kernels
    (g, g1, g3), (u, u1, u3) = (np.percentile(v, [50, 25, 75])
                                for v in (gbs, us))
    return pd.DataFrame([dict(
        gpu=torch.cuda.get_device_name(), copy_gib=copy_gib, copies=repeats,
        copy_gbs=g, copy_q1=g1, copy_q3=g3, tiny_kernels=kernels,
        kernel_us=u, kernel_q1=u1, kernel_q3=u3)])[_BOX_COLUMNS]

#@save
_GPU_OPS = ('kernel', 'gpu_memcpy', 'gpu_memset')  # trace categories

#@save
def _kernel_census(events):
    """{category: count} of the GPU operations in a profiler trace (the
    traceEvents of export_chrome_trace): kernels, device copies and
    memsets, each a node with its own fixed cost in a CUDA graph. Only
    complete events (ph 'X') count; launches, flows and CPU ops do not."""
    counts = dict.fromkeys(_GPU_OPS, 0)
    for e in events:
        if e.get('ph') == 'X' and e.get('cat') in counts:
            counts[e['cat']] += 1
    return counts

#@save
def _profile_ops(run):
    """GPU operations of one call of run(), from a torch.profiler trace."""
    import tempfile
    import warnings
    from torch.profiler import ProfilerActivity, profile
    with warnings.catch_warnings():  # its notes on cycles and storages
        warnings.simplefilter('ignore')
        with profile(activities=[ProfilerActivity.CPU,
                                 ProfilerActivity.CUDA]) as prof:
            run()
            torch.cuda.synchronize()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'trace.json')
            prof.export_chrome_trace(path)
            with open(path) as f:
                trace = json.load(f)
    events = trace['traceEvents'] if isinstance(trace, dict) else trace
    return sum(_kernel_census(events).values())

#@save
def _per_layer_cache(args):
    """(token, ks, vs, pos) with the stacked caches split into one separate
    tensor per layer (copies; same values). The compiled step needs them:
    a write into one layer's view of a stacked graph input makes inductor
    copy the whole cache once per layer (Qwen3-0.6B: 9.9 ms per step
    instead of 2.0 at context 1,024). The eager step is the same either
    way (3.24 / 3.22 ms)."""
    token, ks, vs, pos = args
    return (token, [k.clone() for k in ks.unbind(0)],
            [v.clone() for v in vs.unbind(0)], pos)

#@save
def _decode_stacks(model, ctx, new_tokens, repeats=3):
    """Batch 1: GPU operations per step of the eager step and of the
    compiled one (torch.compile, max-autotune without its own CUDA graphs,
    on a cache of one tensor per layer, _per_layer_cache; then captured as
    a CUDA graph like the eager step), and the compiled step's
    milliseconds (median and quartiles)."""
    import warnings
    row = {}
    with torch.inference_mode(), warnings.catch_warnings():
        warnings.simplefilter('ignore')  # inductor's autotuning notes
        for kind in ('eager', 'compiled'):
            args = _decode_state(model, 1, ctx, new_tokens)
            step = _decode_step(model, ctx + new_tokens)
            if kind == 'compiled':
                args = _per_layer_cache(args)
                step = torch.compile(step, mode='max-autotune-no-cudagraphs')
            for _ in range(3):  # warm-up (and compilation)
                step(*args)
            args[3].fill_(ctx)
            row[f'{kind}_ops'] = _profile_ops(lambda: step(*args))
        args[3].fill_(ctx)
        ms = _time_steps(_graph(step, args), args[3], ctx, new_tokens,
                         repeats=repeats)
    row.update(zip(('compiled_ms', 'compiled_q1', 'compiled_q3'), ms))
    torch._dynamo.reset()
    return row

#@save
def _vllm_decode_script():
    """The driver _dedicated_rows writes out and runs in vLLM's own
    environment (no d2l there): batch-1 greedy decode of one model, CUDA
    graphs on; ms per step as the time of a (1 + new_tokens)-token
    generation less a 1-token one from the same random prompt of ctx
    tokens, over new_tokens; median and quartiles of the repeats after one
    warm-up; and the mode the engine core ran in (its CUDA-graph mode and
    whether async scheduling was on). Usage: python <script> <spec.json>
    <out.json>."""
    import textwrap
    return textwrap.dedent("""\
        import json
        import random
        import sys
        import time

        import numpy as np
        import vllm
        from vllm import LLM, SamplingParams
        from vllm.inputs import TokensPrompt

        with open(sys.argv[1]) as f:
            spec = json.load(f)
        llm = LLM(model=spec['model'], revision=spec['revision'],
                  dtype='bfloat16', seed=0,
                  max_model_len=spec['ctx'] + spec['new_tokens'] + 8,
                  max_num_seqs=1, gpu_memory_utilization=spec['memory'],
                  enable_prefix_caching=False, skip_tokenizer_init=True)
        rng = random.Random(0)
        prompt = TokensPrompt(prompt_token_ids=[
            rng.randrange(spec['vocab']) for _ in range(spec['ctx'])])


        def run(n):
            params = SamplingParams(temperature=0.0, max_tokens=n,
                                    min_tokens=n, ignore_eos=True,
                                    detokenize=False)
            t = time.perf_counter()
            out = llm.generate([prompt], params, use_tqdm=False)
            assert len(out[0].outputs[0].token_ids) == n
            return time.perf_counter() - t


        ms = []
        for k in range(1 + spec['repeats']):
            t1, tn = run(1), run(1 + spec['new_tokens'])
            if k:  # the first pair is the warm-up
                ms.append(1e3 * (tn - t1) / spec['new_tokens'])
        med, q1, q3 = np.percentile(ms, [50, 25, 75])


        def engine_mode(worker):  # as the engine core resolved it
            graphs = worker.model_runner.compilation_config.cudagraph_mode
            on = worker.vllm_config.scheduler_config.async_scheduling
            return graphs.name, bool(on)


        try:  # a callable needs VLLM_ALLOW_INSECURE_SERIALIZATION=1
            graphs, on = llm.collective_rpc(engine_mode)[0]
            mode = f'cudagraph {graphs}, async scheduling ' + (
                'on' if on else 'off')
        except Exception as e:
            mode = f'unknown ({type(e).__name__}: {e})'[:200]
        with open(sys.argv[2], 'w') as f:
            json.dump(dict(ms=med, q1=q1, q3=q3, vllm=vllm.__version__,
                           mode=mode), f)
        """)

#@save
def _vllm_python(vllm=None):
    """The Python of vLLM's own environment (next to its vllm executable:
    vllm, else D2L_VLLM, else `vllm` on the PATH), or None (also for
    D2L_VLLM=none)."""
    import shutil
    if not vllm and os.environ.get('D2L_VLLM') == 'none':
        return None
    exe = vllm or os.environ.get('D2L_VLLM') or shutil.which('vllm')
    python = os.path.join(os.path.dirname(exe), 'python') if exe else None
    return python if python and os.path.exists(python) else None

#@save
VLLM_PIN = '0.33.0'  # the dedicated decoder's version (its own environment)

#@save
def _vllm_preflight():
    """The Python of the vLLM environment a decode-rates regeneration
    measures with, checked before the measurements start: the pinned
    version, or an error. None only with D2L_VLLM=none (the dedicated rows
    then say not measured)."""
    import subprocess
    if os.environ.get('D2L_VLLM') == 'none':
        return None
    python = _vllm_python()
    if python is None:
        raise RuntimeError(
            'decode-rates measures a dedicated decoder: set D2L_VLLM to the '
            f'vllm executable of a vLLM {VLLM_PIN} environment (or '
            'D2L_VLLM=none to record it as not measured)')
    r = subprocess.run([python, '-c', 'import vllm; print(vllm.__version__)'],
                       capture_output=True, text=True, timeout=600)
    version = r.stdout.strip().splitlines()[-1:] or ['(none)']
    if r.returncode or version[0] != VLLM_PIN:
        raise RuntimeError(f'{python}: vLLM {version[0]}, pinned {VLLM_PIN} '
                           f'(exit {r.returncode}) {r.stderr[-500:]}')
    return python

#@save
def _run_group(cmd, env, timeout):
    """subprocess.run(cmd) with its output captured, in a process group of
    its own that is killed whole when it ends or times out (vLLM's engine
    core is a child process, which would outlive the driver and keep its
    GPU memory); raises subprocess.TimeoutExpired after the kill."""
    import signal
    import subprocess
    p = subprocess.Popen(cmd, env=env, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        raise
    finally:  # survivors of a driver that exited
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    return subprocess.CompletedProcess(cmd, p.returncode, out, err)

#@save
_DEDICATED_COLUMNS = ['model', 'dedicated_ms', 'dedicated_q1',
                      'dedicated_q3', 'dedicated', 'dedicated_mode']

#@save
def _dedicated_row(name, python, script, tmp, env, ctx, new_tokens,
                   repeats, timeout):
    """One model's dedicated-decoder fields (see _dedicated_rows)."""
    spec = dict(ctx=ctx, new_tokens=new_tokens, repeats=repeats,
                model=name, revision=d2l.HF_REVISIONS.get(name))
    if name == 'r2':  # random weights, as the harness: the shapes count
        torch.manual_seed(0)
        packed = d2l.PackedGPT.from_arch(d2l.r2_config('r2').arch)
        spec.update(model=os.path.join(tmp, 'r2'), revision=None)
        with d2l._quiet():
            d2l.packed_to_hf(packed.to(torch.bfloat16)
                             ).save_pretrained(spec['model'])
        del packed
    spec['vocab'] = _decode_config(name)[3].token_emb.weight.shape[0]
    free, total = torch.cuda.mem_get_info()
    spec['memory'] = round(min(0.85, (free - 1.5 * 2**30) / total), 3)
    paths = [os.path.join(tmp, f'{x}.json') for x in ('spec', 'out')]
    with open(paths[0], 'w') as f:
        json.dump(spec, f)
    if os.path.exists(paths[1]):
        os.remove(paths[1])  # the previous model's
    r = _run_group([python, script, *paths], env, timeout)
    if r.returncode:  # the reason in the run's log, the row says so
        print(f'vLLM ({name}) exited {r.returncode}:\n'
              f'{(r.stdout + r.stderr)[-3000:]}', file=sys.stderr)
        return dict(dedicated=f'not measured (vLLM exited {r.returncode})')
    with open(paths[1]) as f:
        out = json.load(f)
    notes = [line for line in (r.stdout + r.stderr).splitlines() if any(
        w in line.lower() for w in ('graph', 'async', 'compil'))]
    print(f'vLLM ({name}): {out["mode"]}', *notes[-20:], sep='\n',
          file=sys.stderr)  # vLLM logs to stdout; both go to the run's log
    return dict(dedicated_ms=out['ms'], dedicated_q1=out['q1'],
                dedicated_q3=out['q3'], dedicated=f'vLLM {out["vllm"]}',
                dedicated_mode=out['mode'])

#@save
def _dedicated_rows(models, ctx, new_tokens, repeats=3, timeout=1800,
                    python=None):
    """Batch-1 milliseconds per step of a dedicated decoder (vLLM, one
    engine per model in a subprocess of its own environment, python or
    _vllm_python()), with the stack's name and the mode its engine ran in,
    or NaN and 'not measured (why)': a model that fails, times out or
    raises costs its own row only."""
    import subprocess
    import tempfile
    import traceback
    python, rows = python or _vllm_python(), []
    if python is None:
        why = ('D2L_VLLM=none' if os.environ.get('D2L_VLLM') == 'none' else
               'no vLLM environment; set D2L_VLLM')
        return pd.DataFrame([dict(model=m, dedicated=f'not measured ({why})')
                             for m in models]).reindex(
                                 columns=_DEDICATED_COLUMNS)
    root = os.path.abspath(_rerun_dir())  # not /tmp: Triton's .so files
    os.makedirs(root, exist_ok=True)      # must be executable
    with tempfile.TemporaryDirectory(prefix='decode-rates-', dir=root) as tmp:
        script = os.path.join(tmp, 'vllm_decode.py')
        with open(script, 'w') as f:
            f.write(_vllm_decode_script())
        env = {k: v for k, v in os.environ.items() if k not in (
            'PYTHONPATH', 'TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR')}
        env.update(HF_HUB_OFFLINE='1', TMPDIR=tmp,
                   VLLM_ALLOW_INSECURE_SERIALIZATION='1',  # the mode query
                   VLLM_CACHE_ROOT=os.path.join(tmp, 'vllm-cache'),
                   TRITON_CACHE_DIR=os.path.join(tmp, 'triton'))
        for name in models:
            try:
                row = _dedicated_row(name, python, script, tmp, env, ctx,
                                     new_tokens, repeats, timeout)
            except subprocess.TimeoutExpired:
                print(f'vLLM ({name}) timed out after {timeout} s',
                      file=sys.stderr)
                row = dict(dedicated='not measured (vLLM timed out)')
            except Exception as e:  # the rest of the hour survives
                print(f'vLLM ({name}):', traceback.format_exc(),
                      file=sys.stderr)
                row = dict(dedicated=f'not measured ({type(e).__name__})')
            rows.append(dict(model=name, **row))
    return pd.DataFrame(rows).reindex(columns=_DEDICATED_COLUMNS)

#@save
def _hf_check_ms(name, ctx, new_tokens):
    """d2l.hf_decode_ms at batch 1 on the Hugging Face model (median ms)."""
    with d2l._quiet():
        model, _ = d2l.load_hf(name)
    ids = torch.randint(0, model.config.vocab_size, (1, ctx),
                        device=model.device)
    out = d2l.hf_prefill(model, ids, ctx)[0]
    token = out.logits[:, -1:].argmax(-1)
    ms = d2l.hf_decode_ms(model, out.past_key_values, token,
                          steps=new_tokens, warmup=1, repeats=3)[0]
    del model, out
    d2l.lm_free()
    return float(ms)

#@save
def _decode_model(name):
    """'r2' (its architecture with random weights: decode time depends on
    the shapes only) or a pinned Qwen3 checkpoint, bf16 on the GPU."""
    with d2l._quiet():
        if name == 'r2':
            model = d2l.PackedGPT.from_arch(d2l.r2_config('r2').arch)
            return model.to('cuda', torch.bfloat16).eval()
        return d2l.load_qwen3(name, device='cuda')

#@save
_STACK_COLUMNS = ['model', 'eager_ops', 'compiled_ops', 'compiled_ms',
                  'compiled_q1', 'compiled_q3', 'dedicated_ms',
                  'dedicated_q1', 'dedicated_q3', 'dedicated',
                  'dedicated_mode']

#@save
def _decode_rates(models, batches, ctx, new_tokens):
    """Measure every (model, batch) on the current GPU, and the anatomy
    of the batch-1 step: {'rates', 'stacks', 'box'} (three tables). The
    vLLM environment is checked first, so a missing one fails at once."""
    shapes = decode_shapes(models)
    _check_by_size(shapes)
    python = _vllm_preflight()
    box = _decode_box()  # on the empty card, before any model
    rows, stacks = [], []
    for name, params, kv in shapes.itertuples(index=False):
        model = _decode_model(name)
        vocab = model.token_emb.weight.shape[0]
        first = len(rows)
        for b in batches:
            row = dict(model=name, params=params, kv_bytes=kv, batch=b,
                       ms=math.nan, ms_q1=math.nan, ms_q3=math.nan,
                       peak_gib=math.nan, stack='eager + CUDA graph',
                       feasible=False, hf_ms=math.nan)
            if _decode_estimate(params, kv, b, ctx + new_tokens,
                                vocab) <= DECODE_LIMIT_GIB:
                try:
                    torch.cuda.reset_peak_memory_stats()
                    ms, q1, q3 = _time_decode(model, b, ctx, new_tokens)
                    peak = torch.cuda.max_memory_reserved() / 2**30
                    row.update(ms=ms, ms_q1=q1, ms_q3=q3, peak_gib=peak,
                               feasible=bool(peak <= DECODE_LIMIT_GIB))
                except torch.OutOfMemoryError:
                    pass
            d2l.lm_free()
            rows.append(row)
        stacks.append(dict(model=name, **_decode_stacks(model, ctx,
                                                        new_tokens)))
        del model
        d2l.lm_free()
        if name != 'r2':  # the Hugging Face eager rate at batch 1
            hf_ms = _hf_check_ms(name, ctx, new_tokens)
            rows[first]['hf_ms'] = hf_ms
            ms = rows[first]['ms']
            if not ms < hf_ms:  # NaN (a failed measurement) fails too
                raise RuntimeError(
                    f'{name}: the harness ({ms:.1f} ms/step) is not faster '
                    f'than Hugging Face eager decode ({hf_ms:.1f} ms/step)')
    table = pd.DataFrame(rows)
    table['tok_s'] = np.where(table['feasible'],
                              1e3 * table['batch'] / table['ms'], np.nan)
    stacks = pd.DataFrame(stacks).merge(_dedicated_rows(
        models, ctx, new_tokens, python=python), on='model', how='left')
    return dict(rates=table[_DECODE_COLUMNS],
                stacks=stacks.reindex(columns=_STACK_COLUMNS), box=box)

#@save
_DECODE_COLUMNS = ['model', 'params', 'kv_bytes', 'batch', 'tok_s', 'ms',
                   'ms_q1', 'ms_q3', 'peak_gib', 'stack', 'feasible',
                   'hf_ms']

#@save
def _check_by_size(table):
    """The models of a decode table (one row per model, or per model and
    batch) must come in ascending parameter order: the anatomy cell reads
    its rows by size."""
    params = table.drop_duplicates('model')['params']
    if not params.is_monotonic_increasing:
        raise ValueError('decode_rates: list the models by size, smallest '
                         f'first (parameters {list(params)})')

#@save
DecodeRates = collections.namedtuple('DecodeRates',
                                     ['rates', 'stacks', 'box', 'label'])

#@save
def decode_rates(models, batches, ctx, new_tokens):
    """Greedy decode on one GPU as DecodeRates(rates, stacks, box, label).
    rates: per model and batch the tokens per second (tok_s; NaN where
    infeasible), milliseconds per step with quartiles, peak GiB and the
    stack used, with each model's parameters and key-value bytes per token.
    stacks: per model at batch 1, the GPU operations per eager and
    compiled step, and the compiled and dedicated-decoder (vLLM) ms per
    step. box: the card's copy bandwidth (GB/s, read + write bytes) and
    fixed cost per kernel in a CUDA graph (µs). Measured only when
    D2L_RERUN names 'decode-rates' (one whole card); otherwise the
    committed result, or, while pending, the shapes with every measurement
    missing, labelled."""
    config = dict(models=list(models), batches=list(batches), ctx=ctx,
                  new_tokens=new_tokens)
    res = d2l._pretrain_result('decode-rates', lambda: _decode_rates(
        models, batches, ctx, new_tokens), config)
    if isinstance(res, pd.DataFrame):  # pending: every measurement missing
        rows = [dict(r, batch=b) for r in decode_shapes(models).to_dict(
            'records') for b in batches]
        res = DecodeRates(
            pd.DataFrame(rows).reindex(columns=_DECODE_COLUMNS),
            pd.DataFrame(dict(model=list(models))).reindex(
                columns=_STACK_COLUMNS),
            pd.DataFrame([{}]).reindex(columns=_BOX_COLUMNS),
            d2l._label_of(res))
    else:  # measured in this run (a dict) or committed (a namedtuple)
        parts = res if isinstance(res, dict) else res._asdict()
        for k, text in (('stacks', ['model', 'dedicated', 'dedicated_mode']),
                        ('box', ['gpu'])):
            t = parts[k]  # JSON stores a missing number as null: NaN again
            num = [c for c in t.columns if c not in text]
            t[num] = t[num].astype(float)
        res = DecodeRates(parts['rates'], parts['stacks'].reindex(
            columns=_STACK_COLUMNS), parts['box'], d2l._label_of(res))
    _check_by_size(res.rates)
    return d2l._show_label(res)

#@save
def copy_bandwidth(box, datasheet):
    """Bytes/s a large device-to-device copy reaches (box of
    decode_rates, read + write bytes), or the datasheet bandwidth while the
    rates are pending."""
    g = box['copy_gbs']
    return datasheet if math.isnan(g) else g * 1e9
```

## 显示（Displays）

页面的终身成本图和比值带子图、解码表和图、批量 1 的一步的解剖表和图，以及阶梯拟合图：只做格式化；页面计算它们所显示的每一个数。

```{.python .input #budgets-lib-displays}
%%tab pytorch
#@save
def _short(model):
    return model.split('/')[-1]

#@save
def fmt_power(x, digits=1, tex=False):
    """x as '10^9' or '7×10^11' at digits significant digits (tex=True:
    '10^{9}', '7\\times10^{11}' for math text); 0 as '0'."""
    if x == 0:
        return '0'
    mantissa, exponent = f'{x:.{digits - 1}e}'.split('e')
    power = f'10^{{{int(exponent)}}}' if tex else f'10^{int(exponent)}'
    if float(mantissa) == 1:
        return power
    return mantissa + (r'\times' if tex else '×') + power

#@save
def fmt_sig(x):
    """x (positive) with thousands separated, or at two significant digits
    below 10: '4,368', '28', '0.37'."""
    return f'{x:,.0f}' if x >= 10 else f'{x:.2g}'

#@save
def plot_lifetime_cost(N, costs, dots, crosses):
    """Lifetime FLOPs against N, one curve per demand in costs (demand ->
    costs at N; the last, the break-even demand, dotted black), a dot at
    each demand's optimum (dots: (N, cost) per curve) and a cross at the
    two models of equal cost (crosses: (N, cost) pairs)."""
    demands = list(costs)
    D = r'D_{\mathrm{inf}}'
    legend = [f'${D} = {fmt_power(x, tex=True)}$' for x in demands[:-1]]
    legend.append(f'break-even ${fmt_power(demands[-1], 2, tex=True)}$')
    d2l.plot(N, list(costs.values()), 'parameters N', 'lifetime FLOPs',
             xscale='log', yscale='log', legend=legend,
             fmts=('-',) * len(dots) + ('k:',), figsize=(4.5, 3),
             legend_loc='outside')
    ax = d2l.plt.gca()
    for i, (n, c) in enumerate(dots):
        ax.plot(n, c, 'o', color=f'C{i}')
    ax.plot(*zip(*crosses), 'kx')

#@save
def plot_ratio_band(demand, ratio):
    """The optimal D*/N* against demand under each fit (ratio: fit name ->
    values), with the band between the first two shaded."""
    d2l.plot(demand, list(ratio.values()),
             r'generated tokens $D_{\mathrm{inf}}$', 'optimal D*/N*',
             legend=list(ratio), xscale='log', yscale='log',
             figsize=(4.5, 3))
    d2l.plt.gca().fill_between(demand, *list(ratio.values())[:2],
                               color='gray', alpha=0.2)

#@save
def show_decode_table(rates):
    """Tokens per second per model and batch ('—' where infeasible or not
    measured), and the batch-1 rate over the roofline (column roofline)."""
    table = rates.pivot(index='model', columns='batch', values='tok_s')
    roof = rates[rates['batch'] == 1].set_index('model')['roofline']
    batches = list(table.columns)
    print(f'{"model":>11} ' + ' '.join(f'{f"batch {b}":>9}' for b in batches)
          + '   batch 1 ÷ roofline')
    for model in dict.fromkeys(rates['model']):
        tok = table.loc[model]
        cells = ' '.join(f'{v:9,.0f}' if v == v else f'{"—":>9}'
                         for v in tok)
        ratio = tok[batches[0]] / roof[model]
        print(f'{_short(model):>11} {cells}   ' + (
            f'{ratio:.2f}' if ratio == ratio else '—'))
    stacks = rates['stack'].dropna().unique()
    print('tokens per second; decode stack: '
          + (', '.join(stacks) if len(stacks) else 'not measured yet'))

#@save
def plot_decode(rates):
    """Measured (solid, dots) and roofline (dashed) tokens per second
    against the batch, one colour per model."""
    d2l.set_figsize((4.5, 3))
    ax = d2l.plt.gca()
    for i, (model, g) in enumerate(rates.groupby('model', sort=False)):
        ax.plot(g['batch'], g['roofline'], '--', color=f'C{i}')
        ax.plot(g['batch'], g['tok_s'], 'o-', color=f'C{i}',
                label=_short(model))
    ax.plot([], [], 'k--', label='roofline')
    ax.set_xscale('log', base=2), ax.set_yscale('log')
    batches = sorted(rates['batch'].unique())
    ax.set_xticks(batches, [str(b) for b in batches])
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.set_xlabel('batch'), ax.set_ylabel('tokens per second')
    ax.legend(fontsize=8, loc='center left', bbox_to_anchor=(1, 0.5))
    ax.grid(True)

#@save
def _or_dash(x, width, fmt='.2f'):
    """x formatted to width, or '—' when it is missing (NaN)."""
    return f'{x:{width}{fmt}}' if x == x else f'{"—":>{width}}'

#@save
def show_decode_anatomy(anatomy, box, datasheet):
    """The anatomy of a batch-1 decode step in 12 lines of at most 80
    columns: the copy bandwidth with its interquartile range and its share
    of the datasheet bandwidth datasheet (bytes/s; while pending, the
    datasheet's is used below), and the fixed cost per kernel; per model
    (anatomy, indexed by model) the weights, GPU operations per eager step,
    the two terms, their sum and the measured eager step; per model the
    eager, compiled (with its GPU operations) and dedicated steps. Times in
    ms; '—' where not measured."""
    g, us = box['copy_gbs'], box['kernel_us']
    print('copy bandwidth (read + write): ' + (
        f'{g:,.0f} GB/s, IQR {box["copy_q1"]:,.0f}–{box["copy_q3"]:,.0f} '
        f'({g * 1e9 / datasheet:.0%} of datasheet)' if g == g else
        f'— (pending: datasheet {datasheet / 1e9:,.0f} GB/s used below)'))
    print('fixed cost per kernel in a CUDA graph: ' + (
        f'{us:.2f} µs, IQR {box["kernel_q1"]:.2f}–{box["kernel_q3"]:.2f}'
        if us == us else '—'))
    print(f'{"model":>10} {"weights MB":>10} {"kernels":>7} {"bytes/bw":>8} '
          f'{"n_k·c":>6} {"two-term":>8} {"eager":>6}  (ms)')
    for m, r in anatomy.iterrows():
        print(f'{_short(m):>10} {_or_dash(r["weights_mb"], 10, ",.0f")} '
              f'{_or_dash(r["kernels"], 7, ",.0f")} '
              f'{_or_dash(r["bytes_ms"], 8)} {_or_dash(r["fixed_ms"], 6)} '
              f'{_or_dash(r["model_ms"], 8)} {_or_dash(r["eager"], 6)}')
    names = [n for n in dict.fromkeys(anatomy['stack'].dropna())
             if not n.startswith('not measured')]
    print(f'{"model":>10} {"eager":>6} {"compiled":>8} {"kernels":>7} '
          f'{"dedicated":>9}  ms; dedicated: '
          f'{", ".join(names) or "not measured"}')
    for m, r in anatomy.iterrows():
        print(f'{_short(m):>10} {_or_dash(r["eager"], 6)} '
              f'{_or_dash(r["compiled"], 8)} '
              f'{_or_dash(r["compiled_kernels"], 7, ",.0f")} '
              f'{_or_dash(r["dedicated"], 9)}')

#@save
def plot_decode_anatomy(anatomy):
    """Per model, the two terms of the batch-1 step as stacked bars (the
    bytes over the copy bandwidth, the kernels times the fixed cost) and
    the measured eager, compiled and dedicated steps as markers, every
    time as a share of the eager step."""
    d2l.set_figsize((4.5, 3))
    ax = d2l.plt.gca()
    x, eager = np.arange(len(anatomy)), anatomy['eager'].to_numpy(float)
    b = anatomy['bytes_ms'].to_numpy(float) / eager
    f = anatomy['fixed_ms'].to_numpy(float) / eager
    ax.bar(x, b, 0.6, color='C0', label='bytes ÷ bandwidth')
    ax.bar(x, f, 0.6, bottom=b, color='C1', label='kernels × fixed cost')
    for col, fmt, dx in (('eager', 'k_', 0), ('compiled', 'kv', -0.12),
                         ('dedicated', 'kD', 0.12)):  # side by side
        ax.plot(x + dx, anatomy[col].to_numpy(float) / eager, fmt,
                ms=12 if col == 'eager' else 5, mew=2 if col == 'eager'
                else 1, label=col, linestyle='none')
    ax.set_xticks(x, [_short(m).replace('-', '\n', 1)
                      for m in anatomy.index])
    ax.set_ylabel('time ÷ eager step')
    ax.legend(fontsize=8, loc='center left', bbox_to_anchor=(1, 0.5))
    ax.grid(True, axis='y')

#@save
def plot_ladder_fit(points, law, withheld, interval):
    """Finished ladder points (loss against tokens, one colour per size),
    the fitted law per size, and the withheld point (open circle) with its
    prediction and interval."""
    d2l.set_figsize((4.5, 3))
    ax = d2l.plt.gca()
    D = np.logspace(np.log10(points['tokens'].min() / 1.5),
                    np.log10(points['tokens'].max() * 1.5), 100)
    for i, (size, g) in enumerate(points.groupby('size', sort=False)):
        mask = g.index != withheld
        ax.plot(D, law(g['N'].iloc[0], D), '-', color=f'C{i}', lw=1)
        ax.plot(g['tokens'][mask], g['val_loss'][mask], 'o', color=f'C{i}',
                label=size)
    w = points.loc[withheld]
    pred, lo, hi = interval
    ax.errorbar(w['tokens'] * 1.04, pred, yerr=[[pred - lo], [hi - pred]],
                fmt='s', color='black', capsize=3, markersize=4,
                label='prediction')
    ax.plot(w['tokens'], w['val_loss'], 'o', mfc='none', color='black',
            label='withheld')
    ax.set_xscale('log'), ax.set_xlabel('training tokens D')
    ax.set_ylabel('validation loss (nats)')
    ax.legend(fontsize=8, loc='center left', bbox_to_anchor=(1, 0.5))
    ax.grid(True)
```
