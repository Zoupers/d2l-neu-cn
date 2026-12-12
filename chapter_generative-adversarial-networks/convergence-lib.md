# 梯度惩罚与收敛：启动管线（仅构建，不列入目录）（Gradient Penalties and Convergence: Launch Plumbing (build-only, unlisted)）

<!--
本文件没有列入 `_quarto.yml`/`CHAPTER_NUMBERING`，也从不作为笔记本（notebook）来渲染或执行：`make lib`（`tools/build_lib.py`）只扫描它里面的 `#@save` 代码块，`gen_notebooks.py` 则经由 `LIB_ONLY_FILES` 把它排除在外（接在已编号的各章之后，而不是靠前：导入时没有东西用到它）。它收录 `cuda_graphed`，也就是 :numref:`subsec_gan_25_gaussians` 的 `train_grid` 用来跑训练步的 CUDA 图（CUDA graph）重放。那一节用一句话说明了它：这些小网络的一步会启动几百个短计算核（kernel），从 Python 把它们发出去比跑它们更久（:numref:`subsec_comp-overhead`）。离开 CUDA，这一步就即时（eager）执行，所以这本笔记本在没有 GPU 的机器上也能跑。

这段代码是在 2026-11 的质量修订里，从 PyTorch 单元格 `convergence-mode-coverage-on-25-gaussians-3` 搬过来的（代码指南第 1 节：脚手架要么在库里写一次，要么干脆不写）。代码块标成 `%%tab pytorch`；若在模块顶层导入，它会并进 `_preamble` 分片（shard），从而挪动全书每一本笔记本的新鲜度指纹（freshness fingerprint）。
-->

<!-- 不会被渲染；它设定文档字符串（docstring）里的 "Defined in" 后缀（节标签：`build_lib.py` 只读取 `sec_*` 标签）。 -->
:label:`sec_gan_convergence`

```{.python .input #convergence-lib-cuda-graphed}
%%tab pytorch
#@save
def cuda_graphed(step, device, warmup=3):
    """Return a function that calls step(). On a CUDA device it runs step()
    eagerly for warmup calls on a side stream, then records one call as a
    CUDA graph and replays it for every later call; elsewhere it calls step()
    directly. Replay reuses the recorded memory addresses, so the optimizers
    must keep their state and learning rate on the device (capturable=True,
    learning rate as a tensor)."""
    if torch.device(device).type != 'cuda':
        return step
    graph, calls = torch.cuda.CUDAGraph(), 0
    def run():
        nonlocal calls
        calls += 1
        if calls <= warmup:      # allocates optimizer state and workspaces
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                step()
            torch.cuda.current_stream().wait_stream(side)
            return
        if calls == warmup + 1:  # recording launches nothing
            with torch.cuda.graph(graph):
                step()
        graph.replay()
    return run
```
