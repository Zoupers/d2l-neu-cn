# 内存与存储的层：库内部（仅构建，不列入目录）（Memory and Storage Tiers: Library Internals (build-only, unlisted)）

<!--
This file is not listed in `_quarto.yml`/`CHAPTER_NUMBERING` and is never
rendered or executed as a notebook: `make lib` (`tools/build_lib.py`) only
scans it for `#@save` blocks, and `gen_notebooks.py` excludes it via
`LIB_ONLY_FILES` (appended after the numbered chapters, after
`accelerator-design-lib.md`, whose empty registries these entries fill). It
holds the library code of :numref:`sec_lm_memory_tiers` that the section
explains in a sentence but does not show (docs/code-guide.md 7.1): the
section's registry entries, one statement each (the tier table, the box's
storage sweeps and the campaign log C-T3), its regeneration job and the
campaign configuration; `HW_OFFLOAD_CONFIG` and the other sweep
configurations; the machine facts (host memory, GPU count, PCIe link state,
host bridges); the sweeps behind the page's calls (host links, the four
cards at once, host DRAM, fio, the object store, the CPU optimizer), the
offloaded run, the shard read; scratch-file handling and the disk check;
fits and displays; the driver `regen_storage`. Blocks are tagged
`%%tab pytorch`.
-->

<!-- Not rendered; it sets the "Defined in" suffix of the docstrings. -->
:label:`sec_lm_memory_tiers`

## 登记表（Registries）

```{.python .input #memory-tiers-lib-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['lm-hw-tiers-v1'] = (
    d2l.LM_DATA_URL + 'lm-hw-tiers-v1.csv',
    '039aaa0d909e4d22fe1a6be28dd7cb00f2b2f050')
d2l.DATA_HUB['lm-hw-buildbox-storage-v4'] = (  # host buffers evicted from
    d2l.LM_DATA_URL + 'lm-hw-buildbox-storage-v4.tar',  # L3 before timing
    '33ae190c07c7acda580114a1deb9837244e3013f')
```

```{.python .input #memory-tiers-lib-entries}
%%tab pytorch
#@save
d2l.HW_STATIC['hw-tiers'] = ('lm-hw-tiers-v1', 'csv')
d2l.HW_ARTIFACTS['box-storage'] = ('lm-hw-buildbox-storage-v4', 'tar')
d2l.HW_CAMPAIGNS['node-storage'] = (
    'lm-hw-node-storage-v1', 'tar', 'C-T3', 'one 8 x A100 40 GB node')
```

```{.python .input #memory-tiers-lib-jobs}
%%tab pytorch
#@save
d2l.HW_JOBS['box-storage'] = (
    'regen_storage', lambda: dict(config='box'))
d2l.HW_CONFIG_LOGS[('box-storage', 't3')] = 'node-storage'
d2l._HW_TIERS['t3'] = 'T3'
```

## 配置（Configurations）

卸载运行的模型是一份 Qwen3 风格、8.2 亿参数的配置，它的绑定嵌入并不占主导。它的词元计数，从 1,024 到 131,072、按 2 的因子，把这个玩具自己预言的交叉（只计算的臂以大约 88 TFLOP/s 训练，更新在 8 个线程上大约要 0.35 s：大约 6,000 个词元）夹在大约低 6 倍和高 20 倍之间；低于 4,096 个词元时，一步是那么长的一条序列，高于它时是两条 2,048 的微批量。优化器跑在 8 个线程上（`cpu_threads`；它受主机内存约束，因此更多线程几乎不加快它），在 `offload-32` 臂上跑在 32 个（`contention_threads`）。
fio 扫描是蓝图的（块尺寸 4 KiB 到 4 MiB、顺序和随机读取、队列深度 1 和 64），2 s 爬升之后 10 s 的运行；对象存储探测读本书桶里一份已登记文件的范围。

```{.python .input #memory-tiers-lib-configs}
%%tab pytorch
#@save
HW_OFFLOAD_CONFIG = {
    'box': dict(d_model=2048, n_layers=16, n_heads=16, n_kv_heads=8,
                head_dim=128, d_ff=5632, vocab=32768, seq_len=2048,
                micro_seqs=2, chunk=2048, cpu_threads=8,
                contention_threads=32, warmup=2, steps=5,
                tokens=[2**k for k in range(10, 18)])}

#@save
_HW_FIO = {'box': dict(file_gib=16, bs=[2**12, 2**14, 2**16, 2**18, 2**20,
                                        2**22],
                       rw=['read', 'randread'], qd=[[1, 1], [64, 4]],
                       runtime=10, ramp=2)}

#@save
_HW_OBJECT = {'box': dict(sizes=[2**16, 2**18, 2**20, 2**22, 2**24, 2**26],
                          repeats=3, streams=8, stream_bytes=2**24)}

#@save
_HW_PROBE_KEY = 'lm-fwedu-shards-100m-v1'  # the object-store probe's file

#@save
_HW_SCRATCH = os.path.join('..', 'data', 'hw-scratch')  # fio's files

#@save
_PCIE_GTS = {3: 8, 4: 16, 5: 32}  # GT/s per lane; 128b/130b encoding

#@save
_HW_DIMMS = {'box': dict(channels=8, kind='DDR4', mt_s=3200, read=True)}
```

这台机器的主机内存：EDAC sysfs（不需要 root）显示 8 通道、每通道 2 列的寄存 DDR4，一个控制器上 256 GB，但不显示 DIMM 所跑的速度，`dmidecode` 只有 root 才能读。每通道两列或两根 DIMM 可以跑在处理器的 3200 MT/s 之下，因此 `read=False` 把一个速度标成假定。在这台机器上它已经被读过（`sudo -n dmidecode -t memory`，2026-11-28）：八根 32 GB 双列寄存 DDR4 DIMM（A36ASF4G72PZ-3G2J3UI），每通道一根，各自配置的内存速度 3200 MT/s。因此 `read` 为 True，规格表值 8 × 3200 MT/s × 8 字节 = 204.8 GB/s，从配置速度得出。

## 这台机器（The Machine）

```{.python .input #memory-tiers-lib-machine}
%%tab pytorch
#@save
def host_memory_bytes():
    """Physical memory of this host in bytes."""
    return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')

#@save
def host_gpu_count():
    """GPUs on this host, whichever this process may use (nvidia-smi)."""
    return len(d2l._hw_smi('--query-gpu=index'))

#@save
def pcie_ceiling(gen=4, lanes=16):
    """Bytes per second one direction of a PCIe link carries: lanes x
    GT/s x 128/130 (Gen 3 to 5 encoding) / 8 bits."""
    return lanes * _PCIE_GTS[gen] * 1e9 * 128 / 130 / 8

#@save
def _node_cpus(node):
    """The CPUs of NUMA node `node` (its sysfs cpulist)."""
    with open(f'/sys/devices/system/node/node{node}/cpulist') as f:
        cpus = set()
        for part in f.read().strip().split(','):
            a, _, b = part.partition('-')
            cpus.update(range(int(a), int(b or a) + 1))
    return cpus

#@save
@contextlib.contextmanager
def _numa_bind(node):
    """Run the block on the CPUs of NUMA node `node` that this thread may
    use (None, or none of the node's CPUs allowed: unchanged), so buffers
    it allocates and first touches live on that node."""
    cpus = set() if node is None else _node_cpus(node)
    old = os.sched_getaffinity(0)
    cpus &= old  # narrow a scheduler's pinning, never widen it
    if not cpus:
        yield
        return
    os.sched_setaffinity(0, cpus)
    try:
        yield
    finally:
        os.sched_setaffinity(0, old)

#@save
def _pcie_link():
    """(generation, width) of this process's current GPU's link now
    (nvidia-smi)."""
    uuid = d2l._hw_visible_uuids()[torch.cuda.current_device()]
    row = d2l._hw_smi('--query-gpu=pcie.link.gen.current,'
                      'pcie.link.width.current', '-i', uuid)
    if not row:
        return None, None
    return tuple(int(x) if x.isdigit() else None for x in row[0][:2])

#@save
_PCIE_GEN_OF_GTS = {2.5: 1, 5.0: 2, 8.0: 3, 16.0: 4, 32.0: 5, 64.0: 6}

#@save
def _pcie_link_sysfs():
    """(generation, width) of this process's current GPU's link read from
    sysfs: no CUDA work, so reading it does not wake the link."""
    uuid = d2l._hw_visible_uuids()[torch.cuda.current_device()]
    row = d2l._hw_smi('--query-gpu=pci.bus_id', '-i', uuid)
    if not row:
        return None, None
    bus = row[0][0].lower()[-12:]  # 00000000:81:00.0 -> 0000:81:00.0
    folder = f'/sys/bus/pci/devices/{bus}'
    try:
        with open(f'{folder}/current_link_speed') as f:
            gts = float(f.read().split()[0])
        with open(f'{folder}/current_link_width') as f:
            width = int(f.read().strip())
    except (OSError, ValueError):
        return None, None
    return _PCIE_GEN_OF_GTS.get(gts), width

#@save
def _pcie_at_rest(wait_s=20.0, poll_s=0.5):
    """The link at rest: the lowest generation sysfs shows within wait_s
    of polling (a link that just carried traffic needs a few seconds to
    drop to its idle speed)."""
    best, end = _pcie_link_sysfs(), time.time() + wait_s
    while best[0] is not None and best[0] > 1 and time.time() < end:
        time.sleep(poll_s)
        now = _pcie_link_sysfs()
        if now[0] is not None and now[0] < best[0]:
            best = now
    return best

#@save
def _pcie_under_load(seconds=1.0):
    """The link's generation and width while pinned copies of 256 MiB keep
    it busy (nvidia-smi during the copies)."""
    import threading
    host = torch.ones(2**28, dtype=torch.uint8, pin_memory=True)
    gpu = torch.empty_like(host, device='cuda')
    stop = threading.Event()

    def copy():
        with torch.cuda.stream(torch.cuda.Stream()):
            while not stop.is_set():
                gpu.copy_(host, non_blocking=True)
                torch.cuda.current_stream().synchronize()
    thread = threading.Thread(target=copy)
    thread.start()
    time.sleep(seconds / 2)
    busy = _pcie_link()
    stop.set()
    thread.join()
    return busy

#@save
def _topo_relations(text):
    """{(i, j): relation} between GPUs from `nvidia-smi topo -m` (PHB: the
    two share a host bridge; NODE: different bridges of one NUMA node; SYS:
    different sockets; NV#: NVLink)."""
    rows = {}
    for line in re.sub(r'\x1b\[[0-9;]*m', '', text).splitlines():
        cells = line.split()
        if cells and re.fullmatch(r'GPU\d+', cells[0]):
            i = int(cells[0][3:])
            for j, rel in enumerate(cells[1:]):
                if not re.fullmatch(r'X|PHB|PIX|PXB|NODE|SYS|NV\d+', rel):
                    break
                rows[(i, j)] = rel
    return rows

#@save
def _bridge_groups(n, relations):
    """The groups of the four-card question: one card, a pair behind one
    host bridge, a pair across bridges (when the topology has both), all
    n cards."""
    groups = [('one card', (0,))]
    same = [j for j in range(1, n)
            if relations.get((0, j)) in ('PHB', 'PIX', 'PXB')]
    other = [j for j in range(1, n)
             if relations.get((0, j)) in ('NODE', 'SYS')]
    if same:
        groups.append(('two cards, one host bridge', (0, same[0])))
    if other:
        groups.append(('two cards, two host bridges', (0, other[0])))
    if n > 2:
        groups.append((f'all {n} cards', tuple(range(n))))
    return groups

#@save
def _row(df, **match):
    """Index of the first row of df whose columns equal match."""
    hit = np.ones(len(df), dtype=bool)
    for k, v in match.items():
        hit &= (df[k] == v).to_numpy()
    return int(np.flatnonzero(hit)[0])

#@save
def _spread(df, col, i, default=0.0):
    """Relative spread between a regeneration's processes of row i's col
    (default when the processes agreed or there was one)."""
    s = df.attrs.get('spread', {}).get(col)
    return s[i] if s else default
```

## 层表与工具的解析器（The Tier Table and the Tools' Parsers）

`tier_table` 加载有来源的表（`lm-hw-tiers-v1`）并打印它；有活动日志时它接上测得的列，日志待定时它印出一行状态。三个解析器把每个工具的输出变成数字；`tools/test_lm_hardware.py` 在已提交的样本上检查它们（nvbandwidth 和 fio 来自这台机器，gdsio 来自 NVIDIA 的 GDS 文档）。

```{.python .input #memory-tiers-lib-tier-table}
%%tab pytorch
#@save
def tier_table(log=None):
    """The memory and storage tiers, one row each: datasheet bandwidth
    (GB/s), latency (ns), capacity per node (GB), an ordinal cost rank (1 =
    cheapest per byte), example device, source and date. Given a campaign
    log, its measured columns are joined and shown too; while the log is
    pending, one status line."""
    tiers = d2l._hw_static('hw-tiers')
    if isinstance(log, d2l.CampaignPending):
        print(d2l.hw_status_line(log))
        return tiers
    if log is not None:
        tiers = tiers.join(log['tiers'], on='tier')
    show_tiers(tiers)
    return tiers

#@save
def parse_nvbandwidth(text):
    """{test case: matrix of GB/s (rows: sources, columns: targets; NaN
    where not measured), test case + '_sum': SUM line, test case + '_cv':
    COEFFICIENT_OF_VARIATION line} from nvbandwidth's output."""
    out, lines = {}, text.splitlines()
    for k, line in enumerate(lines):
        m = re.match(r'Running (\S+)\.$', line.strip())
        if m:
            rows = []
            for row in lines[k + 3:]:  # after the title and the column row
                if not row.strip():
                    break
                rows.append([float(v) if v != 'N/A' else np.nan
                             for v in row.split()[1:]])
            out[m.group(1)] = np.array(rows)
        m = re.match(r'(SUM|COEFFICIENT_OF_VARIATION) (\S+) (\S+)', line)
        if m:
            suffix = '_sum' if m.group(1) == 'SUM' else '_cv'
            out[m.group(2) + suffix] = float(m.group(3))
    return out

#@save
def parse_fio(json_text):
    """One fio run (--output-format=json, --group_reporting): read GB/s,
    IOPS, mean and p99 latency (us), block size, pattern, queue depth,
    jobs, and drive_bytes, the bytes each physical drive read."""
    doc = json.loads(json_text[json_text.index('{'):])
    job = doc['jobs'][0]
    opt, r = job['job options'], job['read']
    to_bytes = {'k': 2**10, 'm': 2**20, 'g': 2**30}
    bs = opt['bs'].lower()
    drives = {d['name']: d['read_sectors'] * 512 for d in doc.get(
        'disk_util', []) if re.fullmatch(r'nvme\d+n\d+|sd[a-z]+', d['name'])}
    return dict(rw=opt['rw'], bs=int(bs[:-1]) * to_bytes[bs[-1]]
                if bs[-1] in to_bytes else int(bs),
                qd=int(opt.get('iodepth', 1)), jobs=int(opt.get('numjobs', 1)),
                bw_gbs=r['bw_bytes'] / 1e9, iops=r['iops'],
                lat_mean_us=r['lat_ns']['mean'] / 1e3,
                lat_p99_us=r['clat_ns']['percentile']['99.000000'] / 1e3,
                drive_bytes=drives)

#@save
def parse_gdsio(text):
    """The IoType lines of gdsio's output as a table: I/O type, transfer
    type (GPUD: GPUDirect; CPU_GPU: through a bounce buffer; CPUONLY),
    threads, I/O size (bytes), GiB/s and mean latency (us)."""
    pattern = (r'IoType: (\w+) XferType: (\w+) Threads: (\d+) .*?'
               r'IOSize: (\d+)\(KiB\) Throughput: ([\d.]+) GiB/sec, '
               r'Avg_Latency: ([\d.]+) usecs')
    rows = [dict(io=m[0], xfer=m[1], threads=int(m[2]),
                 io_size=int(m[3]) * 2**10, gib_s=float(m[4]),
                 lat_us=float(m[5]))
            for m in re.findall(pattern, text)]
    return pd.DataFrame(rows)
```

## 主机链路（The Host Link）

`hw_h2d_bench` 在两个 CUDA 事件之间给背靠背的复制计时；缓冲区来自 `_copy_buffers`。来自 `pin_memory` 的锁页缓冲区住在 4 KiB 页里；`pinned-2M` 模式把一块匿名缓冲区映射到 2 MiB 透明大页（`madvise`，不需要 root），并用 `cudaHostRegister` 登记它。这台机器的 IOMMU 翻译每一次 DMA（`DMA-FQ`），因此页尺寸决定一次大复制需要多少次翻译。填一块主机缓冲区，会把它的线在写过它们的核的 L3 缓存里留成脏的，复制引擎对这样的线的读取由那些缓存服务，比从 DRAM 更慢（刚刚填过的 16 MiB 缓冲区以 18 GB/s 复制，同一块被逐出的缓冲区 26）；缓冲区有多少留在缓存里，取决于填充线程跑在哪里，因此 `_copy_buffers` 在计时之前逐出缓存（每个 CPU 一个绑定线程，因此每一个核复合体流过它缓存的两倍），扫描先检查两次独立的逐出给出同样的 256 MiB 速率，到 2% 以内。
扫描在第一次复制之前从 sysfs 读静止时链路的状态（没有 CUDA 工作，因此这次读取不唤醒链路），并在负载下用 nvidia-smi 读。

```{.python .input #memory-tiers-lib-host-link}
%%tab pytorch
#@save
def _copies_per_timing(nbytes, target_s=5e-3, max_copies=50,
                       nominal_bps=25e9):
    """Back-to-back copies per timed round: enough for about target_s at a
    nominal link rate plus 10 us per copy, at least 1, at most
    max_copies."""
    per_copy = 1e-5 + nbytes / nominal_bps
    return int(min(max_copies, max(1, math.ceil(target_s / per_copy))))

#@save
def _huge_pinned(nbytes):
    """A pinned uint8 host tensor of nbytes in 2 MiB transparent huge pages
    (an anonymous mapping, madvise(MADV_HUGEPAGE), first touched, then
    registered with cudaHostRegister; unregistered when it is freed)."""
    import mmap
    import weakref
    huge = 2**21
    mm = mmap.mmap(-1, nbytes + huge,
                   flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    mm.madvise(mmap.MADV_HUGEPAGE)
    whole = torch.frombuffer(mm, dtype=torch.uint8)
    skip = -whole.data_ptr() % huge  # start on a 2 MiB boundary
    host = whole[skip:skip + nbytes]
    host.fill_(1)  # touch every page, so the kernel maps it now
    cudart = torch.cuda.cudart()
    err = cudart.cudaHostRegister(host.data_ptr(), nbytes, 0)
    if int(err) != 0:
        raise RuntimeError(f'cudaHostRegister failed: {err}')
    weakref.finalize(host, cudart.cudaHostUnregister, host.data_ptr())
    return host

#@save
def _huge_fraction(t):
    """Fraction of host tensor t's bytes the kernel maps in huge pages
    (AnonHugePages of its mapping in /proc/self/smaps)."""
    ptr = t.data_ptr()
    with open('/proc/self/smaps') as f:
        blocks = re.split(r'\n(?=[0-9a-f]+-[0-9a-f]+ )', f.read())
    for block in blocks:
        lo, hi = (int(x, 16) for x in block.split()[0].split('-'))
        if lo <= ptr < hi:
            m = re.search(r'AnonHugePages:\s+(\d+) kB', block)
            return min(1.0, int(m.group(1)) * 1024 / t.numel()) if m else 0.0
    return 0.0

#@save
def _allowed_cpus():
    """The CPUs this process may run on (every CPU where the OS cannot
    say)."""
    affinity = getattr(os, 'sched_getaffinity', None)
    return (sorted(affinity(0)) if affinity
            else list(range(os.cpu_count() or 1)))

#@save
def _llc_bytes():
    """Total last-level cache of the CPUs this process may use: the highest
    cache level sysfs lists for them (data or unified), each shared cache
    counted once; 256 MiB if sysfs does not say."""
    units = {'': 1, 'K': 2**10, 'M': 2**20, 'G': 2**30}
    caches = {}
    for cpu in _allowed_cpus():
        base = f'/sys/devices/system/cpu/cpu{cpu}/cache'
        try:
            names = [n for n in os.listdir(base) if n.startswith('index')]
        except OSError:
            continue
        for name in names:
            def read(field):
                with open(os.path.join(base, name, field)) as f:
                    return f.read().strip()
            try:
                level, kind = int(read('level')), read('type')
                key = read('shared_cpu_list')
                m = re.fullmatch(r'(\d+)([KMG]?)', read('size'))
                size = int(m[1]) * units[m[2]]
            except (OSError, ValueError, TypeError):
                continue
            if kind != 'Instruction':
                caches[(level, key)] = size
    if not caches:
        return 2**28
    top = max(level for level, _ in caches)
    return sum(size for (level, _), size in caches.items() if level == top)

#@save
def _evict_cpu_caches():
    """Write a fresh scratch array of twice the last-level cache, one slice
    per CPU this process may use, each by a thread pinned to its CPU
    (os.sched_setaffinity acts on the calling thread), so every core
    complex streams twice its own cache whatever the scheduler would do,
    and a buffer just filled is (very nearly) out of the CPU caches. The
    copy engine's reads of lines still dirty in a cache are served via a
    probe of that cache, slower than from DRAM, and how much of a fresh
    buffer is cached depends on where the filling threads ran (run 4 of
    the live-check record). The scratch is freed on return."""
    import threading
    cpus = _allowed_cpus()
    pin = getattr(os, 'sched_setaffinity', None)
    scratch = torch.empty(2 * _llc_bytes() // 4, dtype=torch.float32)

    def write(cpu, part):
        if pin:
            pin(0, {cpu})
        torch.set_num_threads(1)  # this thread's fill_ runs inline
        part.fill_(0.5)  # regular stores: zero_() may become a memset whose
        # non-temporal stores bypass the cache and evict nothing
    threads = torch.get_num_threads()
    try:
        workers = [threading.Thread(target=write, args=(cpu, part))
                   for cpu, part in zip(cpus, scratch.chunk(len(cpus)))]
        for w in workers:
            w.start()
        for w in workers:
            w.join()
    finally:
        torch.set_num_threads(threads)

#@save
def _h2d_rate(host, gpu, repeats=5):
    """Pinned h2d GB/s of copies from host to gpu as hw_h2d_bench times
    them (one warm-up round, median of the rest), on buffers given."""
    copies = d2l._copies_per_timing(host.numel())
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    ms = []
    for _ in range(repeats + 1):
        start.record()
        for _ in range(copies):
            gpu.copy_(host, non_blocking=True)
        stop.record()
        stop.synchronize()
        ms.append(start.elapsed_time(stop) / copies)
    return host.numel() / float(np.median(ms[1:])) / 1e6

#@save
def _evict_check(nbytes=2**28, tol=0.02):
    """Pinned h2d GB/s of one buffer of nbytes after each of two
    independent rounds of filling it (dirty in the CPU caches) and
    _evict_cpu_caches; raises when the two differ by more than tol (an
    eviction that missed a core complex leaves dirty lines, which copy
    slower). Returns dict(nbytes, gbs, spread)."""
    host, gpu = _copy_buffers(nbytes)
    gbs = []
    for _ in range(2):
        host.fill_(1)
        _evict_cpu_caches()
        gbs.append(_h2d_rate(host, gpu))
    spread = max(gbs) / min(gbs) - 1  # d2l binds abs to torch.abs
    if spread > tol:
        raise RuntimeError(f'two evictions disagree: {gbs[0]:.2f} vs '
                           f'{gbs[1]:.2f} GB/s ({spread:.1%} > {tol:.0%})')
    return dict(nbytes=nbytes, gbs=gbs, spread=spread)

#@save
def _copy_buffers(nbytes, pinned=True, numa=None, device=None,
                  huge_pages=False):
    """(host, gpu) uint8 buffers of nbytes for hw_h2d_bench: the host one
    pinned or pageable, allocated and first touched on NUMA node numa if
    given, in 2 MiB pages if huge_pages (pinned only), and out of the CPU
    caches (_evict_cpu_caches); the GPU one on device."""
    if huge_pages and not pinned:
        raise ValueError('2 MiB pages are measured pinned')
    device = torch.device(device or 'cuda')
    with _numa_bind(numa):
        host = (_huge_pinned(nbytes) if huge_pages else
                torch.ones(nbytes, dtype=torch.uint8, pin_memory=pinned))
    gpu = torch.empty(nbytes, dtype=torch.uint8, device=device)
    _evict_cpu_caches()
    return host, gpu

#@save
_H2D_MODES = {'pinned': dict(pinned=True),
              'pinned-2M': dict(pinned=True, huge_pages=True),
              'pageable': dict(pinned=False)}

#@save
_H2D_PLATEAU_FROM = 2**28  # fit_h2d's plateau: the copies of 256 MiB and more

#@save
def _h2d_plateau(r, direction, plateau_from=_H2D_PLATEAU_FROM):
    """(median GB/s, relative noise) of a committed sweep's pinned copies
    of at least plateau_from bytes in one direction (fit_h2d's beta, the
    number the page quotes) and the largest _hw_noise of those copies;
    None when the sweep has no such copy."""
    rows = np.flatnonzero((r['mode'] == 'pinned').to_numpy()
                          & (r.direction == direction).to_numpy()
                          & (r.bytes >= plateau_from).to_numpy())
    if not len(rows):
        return None
    return (float(np.median(r.gbs.iloc[rows])),
            max(d2l._hw_noise(r, int(i), 'gbs') for i in rows))

#@save
def _h2d_live(r, same):
    """One standalone pinned copy of 256 MiB per direction. h2d is compared
    with the committed plateau (the median of the sweep's copies of 256 MiB
    and more), not with the sweep's own 256 MiB point: a 4 KiB-page pinned
    buffer's rate depends on its allocation (23 to 26 GB/s at the same
    size, set by the allocations before it, run 4 of the live-check record),
    and the plateau pools three of them (author ruling 2026-11-29); with
    the caches evicted the live 256 MiB copy is expected near the top of
    the plateau's range. d2h is compared with its 256 MiB point. A
    committed sweep without attrs['evicted'] timed buffers still in the
    CPU caches: not comparable."""
    if not r.attrs.get('evicted'):
        return 'not comparable: run predates cache eviction'
    plateau = _h2d_plateau(r, 'h2d')
    if plateau is None:
        return 'not comparable: no pinned h2d copies of 256 MiB or more'
    i = _row(r, mode='pinned', direction='d2h', bytes=2**28)
    pts = [('pinned h2d (plateau)', plateau[0],
            d2l.hw_h2d_bench(2**28, True, 'h2d', repeats=5)['gbs'],
            plateau[1]),
           ('pinned d2h 256 MiB', r.gbs.iloc[i],
            d2l.hw_h2d_bench(2**28, True, 'd2h', repeats=5)['gbs'],
            d2l._hw_noise(r, i, 'gbs'))]
    return d2l._hw_agreement(pts, same, 'GB/s')

#@save
def hw_h2d_sweep(sizes, modes=('pinned', 'pinned-2M', 'pageable'),
                 directions=('h2d', 'd2h')):
    """hw_h2d_bench at every size (bytes) for each mode (pinned in 4 KiB
    pages, pinned in 2 MiB pages, pageable) and direction, on this
    process's first GPU; attrs hold the PCIe generation and width at rest
    (sysfs, before the first copy) and under load (nvidia-smi), the
    fraction of the 2 MiB-page buffer the kernel mapped in huge pages,
    evicted=True (host buffers out of the CPU caches before timing) and
    evict_check (_evict_check, run before the sweep)."""
    sizes, modes = [int(s) for s in sizes], list(modes)
    directions = list(directions)

    def compute():
        idle = _pcie_at_rest()
        check = _evict_check()
        rows = [dict(mode=m, direction=d, bytes=s,
                     **d2l.hw_h2d_bench(s, direction=d, **_H2D_MODES[m]))
                for m in modes for d in directions for s in sizes]
        df = d2l._hw_frame(rows)
        busy = _pcie_under_load()
        df.attrs.update(pcie_gen_idle=idle[0], pcie_width_idle=idle[1],
                        pcie_gen=busy[0], pcie_width=busy[1], evicted=True,
                        evict_check=check)
        if 'pinned-2M' in modes:
            probe = _huge_pinned(2**26)
            df.attrs['huge_fraction'] = _huge_fraction(probe)
        return df
    return d2l._hw_result('box-storage', compute,
                          dict(sizes=sizes, modes=modes,
                               directions=directions), entry='h2d',
                          live_check=_h2d_live, live_label='host link')

#@save
def fit_h2d(h2d, alpha_below=2**20, plateau_from=_H2D_PLATEAU_FROM):
    """Per (mode, direction) of a host-link sweep: alpha (s) from
    fit_alpha_beta on the copies of at most alpha_below bytes, beta
    (bytes/s) as the median rate of the copies of at least plateau_from
    bytes with their range (beta_lo, beta_hi), and beta_fit, the slope of
    one alpha-beta fit over every size (for comparison: these data are not
    alpha-beta shaped)."""
    rows = {}
    for (mode, d), g in h2d.groupby(['mode', 'direction'], sort=False):
        s, t = g.bytes.to_numpy(float), g.ms.to_numpy() / 1e3
        small, big = s <= alpha_below, s >= plateau_from
        alpha, _, _ = d2l.fit_alpha_beta(s[small], t[small])
        rate = s[big] / t[big]
        rows[(mode, d)] = dict(alpha=alpha, beta=float(np.median(rate)),
                               beta_lo=rate.min(), beta_hi=rate.max(),
                               beta_fit=d2l.fit_alpha_beta(s, t)[1])
    df = pd.DataFrame.from_dict(rows, orient='index')
    df.attrs.update(alpha_below=int(alpha_below),
                    plateau_from=int(plateau_from))
    return df

#@save
def _h2d_label(mode, d):
    return {'pinned': 'pinned', 'pinned-2M': 'pinned, 2 MiB pages',
            'pageable': 'pageable'}[mode] + f' {d}'

#@save
def plot_h2d(h2d, links, pcie_gen=4, lanes=16):
    """GB/s against bytes per copy for each mode and direction, with the
    PCIe per-direction ceiling dashed; prints alpha and the plateau beta of
    pinned h2d and d2h (the median, and the range over the plateau's
    copies: not an interval), the 2 MiB-page plateaus, pageable h2d and the
    link state at rest and during the sweep."""
    ceiling = pcie_ceiling(pcie_gen, lanes) / 1e9
    colors = {'pinned': 'C0', 'pinned-2M': 'C2', 'pageable': 'C1'}
    X, Y, legend, fmts = [], [], [], []
    for (mode, d), g in h2d.groupby(['mode', 'direction'], sort=False):
        X.append(g.bytes.to_numpy())
        Y.append(g.gbs.to_numpy())
        legend.append(_h2d_label(mode, d))
        fmts.append(colors.get(mode, 'C3') + ('-' if d == 'h2d' else ':'))
    x = np.sort(h2d.bytes.unique())
    X.append(x)
    Y.append(np.full(len(x), ceiling))
    legend.append(f'PCIe {pcie_gen}.0 x{lanes}, one direction')
    d2l.plot(X, Y, 'bytes per copy', 'bandwidth (GB/s)', xscale='log',
             fmts=fmts + ['k--'], figsize=(4.5, 3))
    ax = d2l.plt.gca()
    ax.set_xscale('log', base=2)
    ax.legend(legend, fontsize=7, loc='upper left', bbox_to_anchor=(1, 1))
    big = d2l._hw_bytes(links.attrs.get('plateau_from', int(x[-1])))

    def line(mode, d):
        r = links.loc[(mode, d)]
        lo, hi = r.beta_lo / 1e9, r.beta_hi / 1e9
        k = 1 if round(lo) == round(hi) else 0  # never 'range 15-15'
        print(f'{mode} {d}: alpha {r.alpha * 1e6:.0f} us, beta '
              f'{r.beta / 1e9:.0f} GB/s (range {lo:.{k}f}-{hi:.{k}f}), '
              f'{r.beta / 1e9 / ceiling:.0%} of {ceiling:.1f}')
    print(f'plateau beta: the median of the copies of {big} and more, and '
          'their range')
    line('pinned', 'h2d')
    line('pinned', 'd2h')
    if ('pinned-2M', 'h2d') in links.index:
        h, b = (links.loc[('pinned-2M', d)].beta / 1e9
                for d in ('h2d', 'd2h'))
        print(f'pinned, 2 MiB pages: h2d {h:.0f} GB/s ({h / ceiling:.0%}), '
              f'd2h {b:.0f} GB/s ({b / ceiling:.0%})')
    line('pageable', 'h2d')
    a = h2d.attrs
    print(f"link: Gen {a.get('pcie_gen')} x{a.get('pcie_width')} during the "
          f"sweep, Gen {a.get('pcie_gen_idle')} x{a.get('pcie_width_idle')} "
          f"at rest")
```

## 四张卡同时（The Four Cards at Once）

全部卡在同一时刻从它们自己的锁页缓冲区复制 256 MiB（线程一起释放）；合计是从第一次开始到最后一次结束的墙上时间里所搬的字节，五轮的中位数。`nvbandwidth` 用每张卡的复制引擎单独测量每一张，作为单卡数字的交叉核对。

```{.python .input #memory-tiers-lib-concurrent}
%%tab pytorch
#@save
def _concurrent_once(bufs, devices, direction, copies):
    """Aggregate GB/s of `copies` copies per device, all devices at once."""
    import threading
    barrier, spans = threading.Barrier(len(devices)), {}

    def work(i):
        host, gpu = bufs[i]
        src, dst = (host, gpu) if direction == 'h2d' else (gpu, host)
        with torch.cuda.device(i), torch.cuda.stream(torch.cuda.Stream()):
            dst.copy_(src, non_blocking=True)  # warm
            torch.cuda.current_stream().synchronize()
            barrier.wait()
            t = time.perf_counter()
            for _ in range(copies):
                dst.copy_(src, non_blocking=True)
            torch.cuda.current_stream().synchronize()
            spans[i] = (t, time.perf_counter())
    threads = [threading.Thread(target=work, args=(i,)) for i in devices]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    wall = (max(b for _, b in spans.values())
            - min(a for a, _ in spans.values()))
    return len(devices) * copies * bufs[devices[0]][0].numel() / wall / 1e9

#@save
def _nvbandwidth_cards():
    """Per-card GB/s of nvbandwidth's copy-engine h2d and d2h tests (each
    card alone), or None without the tool."""
    exe = d2l.hw_bin('nvbandwidth')
    if exe is None:
        return None
    run = d2l.hw_run([exe, '-b', '512', '-i', '5', '-t',
                      'host_to_device_memcpy_ce', 'device_to_host_memcpy_ce'],
                     timeout_s=600)
    parsed = d2l.parse_nvbandwidth(run.stdout)
    return {d: [float(x) for x in np.ravel(parsed[f'{d}_memcpy_ce'])]
            for d in ('host_to_device', 'device_to_host')
            if f'{d}_memcpy_ce' in parsed}

#@save
def _concurrent_compute(nbytes=2**28, copies=8, repeats=5):
    n = torch.cuda.device_count()
    if n < 2:
        raise RuntimeError('the four-card measurement needs every card')
    topo = d2l.hw_run(['nvidia-smi', 'topo', '-m'], timeout_s=60).stdout
    relations = _topo_relations(topo)
    groups = _bridge_groups(n, relations)
    bufs = {i: (torch.ones(nbytes, dtype=torch.uint8, pin_memory=True),
                torch.empty(nbytes, dtype=torch.uint8, device=i))
            for i in range(n)}
    _evict_cpu_caches()
    rows = []
    for label, devices in groups:
        for d in ('h2d', 'd2h'):
            gbs = [_concurrent_once(bufs, devices, d, copies)
                   for _ in range(repeats)]
            med, mad = d2l._hw_stats(gbs)
            rows.append(dict(group=label, n_cards=len(devices), direction=d,
                             gbs=med, mad_gbs=mad))
    df = d2l._hw_frame(rows)
    df.attrs.update(nbytes=nbytes, evicted=True,
                    nvbandwidth=_nvbandwidth_cards(),
                    bridge_cards=_bridge_cards(n, relations))
    return df

#@save
def _bridge_cards(n, relations):
    """Cards behind each host bridge, largest first: GPUs i and j share
    one when `nvidia-smi topo -m` relates them by PHB, PIX or PXB."""
    root = list(range(n))

    def find(i):
        while root[i] != i:
            i = root[i]
        return i
    for (i, j), rel in relations.items():
        if i < n and j < n and rel in ('PHB', 'PIX', 'PXB'):
            root[find(i)] = find(j)
    roots = [find(i) for i in range(n)]
    return sorted((roots.count(r) for r in set(roots)), reverse=True)

#@save
def _show_concurrent(agg):
    one = {d: agg.gbs[(agg.n_cards == 1) & (agg.direction == d)].iloc[0]
           for d in ('h2d', 'd2h')}
    for label, g in agg.groupby('group', sort=False):
        h, b = (g[g.direction == d].iloc[0] for d in ('h2d', 'd2h'))
        k = int(h.n_cards)
        ratio = '' if k == 1 else (f' ({h.gbs / (k * one["h2d"]):.0%} of '
                                   f'{k} x one card)')
        print(f'{label}: h2d {h.gbs:.0f}, d2h {b.gbs:.0f} GB/s{ratio}')
    bridge = _per_bridge(agg)
    if bridge:
        print(bridge)
    nvb = agg.attrs.get('nvbandwidth') or {}
    rates = [f'{d} {np.median(nvb[k]):.0f}' for d, k in (
        ('h2d', 'host_to_device'), ('d2h', 'device_to_host')) if nvb.get(k)]
    if rates:
        print(f"nvbandwidth, each card alone (copy engines, 512 MiB): "
              f"{', '.join(rates)} GB/s")

#@save
def _per_bridge(agg):
    """One line: the h2d rate of the pair behind one host bridge as the
    bridge's rate, and every card at once against the bridges times that
    rate; None without both groups or unless every bridge holds two cards
    (only then is the pair the whole bridge)."""
    h2d = agg[agg.direction == 'h2d'].set_index('group').gbs
    all_n = agg[(agg.direction == 'h2d') & (agg.n_cards > 2)]
    if 'two cards, one host bridge' not in h2d.index or all_n.empty:
        return None
    x, n = h2d['two cards, one host bridge'], int(all_n.n_cards.iloc[0])
    # box-storage v1 predates the field; the box has two cards behind each
    # of its two bridges (`nvidia-smi topo -m`, box-p2p's relation matrix)
    cards = agg.attrs.get('bridge_cards') or [2] * (n // 2) + [1] * (n % 2)
    if sum(cards) != n or set(cards) != {2}:
        return None
    total, bridges = float(all_n.gbs.iloc[0]), len(cards)
    return (f'per host bridge: about {x:.0f} GB/s h2d (two cards behind it); '
            f'all {n}: {total / (bridges * x):.0%} of {bridges} x {x:.0f}')

#@save
def _concurrent_live(r, same):
    """One card again, measured as the committed run measured it (eight
    back-to-back copies of the same size, wall clock, median of five, host
    buffer out of the CPU caches); not comparable with a committed run
    that predates the eviction (no attrs['evicted'])."""
    if not r.attrs.get('evicted'):
        return 'not comparable: run predates cache eviction'
    i = _row(r, n_cards=1, direction='h2d')
    nbytes = int(r.attrs.get('nbytes', 2**28))
    bufs = {0: (torch.ones(nbytes, dtype=torch.uint8, pin_memory=True),
                torch.empty(nbytes, dtype=torch.uint8, device=0))}
    _evict_cpu_caches()
    live, _ = d2l._hw_stats([_concurrent_once(bufs, (0,), 'h2d', 8)
                             for _ in range(5)])
    return d2l._hw_agreement([('one card h2d', r.gbs.iloc[i], live,
                               r.mad_gbs.iloc[i] / r.gbs.iloc[i])], same,
                             'GB/s')

#@save
def hw_h2d_concurrent(config='box'):
    """Pinned host-to-device and device-to-host copies on one card, on two
    cards behind one host bridge and behind two, and on every card at
    once: aggregate GB/s (it needs every card of the host; a normal run
    shows the committed result and re-measures one card)."""
    return d2l._hw_result('box-storage', _concurrent_compute,
                          dict(config=config), entry='concurrent',
                          live_check=_concurrent_live,
                          show=_show_concurrent, live_label='one card')
```

## 主机内存（Host Memory）

页面用 torch 基准测量主机内存：STREAM 的运算（一次求和读取、一次复制、三元组）作为张量运算，字节按 STREAM 的方式计数。它的数字标成 “torch bench”：STREAM 的计算核名字（Copy、Triad）只属于编译过的 STREAM 二进制的数字：STREAM 的许可证把它的名字留给符合其代码的运行。二进制（`tools/build_hw_tools.sh ... stream`；`parse_stream` 读它的输出）在这台机器上核对了这个基准：它的 Triad 与基准的三元组相符，因此已提交的数字成立。它的 Copy 更高，因为编译器把复制循环变成 `memcpy`，其非临时存储跳过写分配读取。

两个 CPU 基准（这一个，以及卸载步的 CPU AdamW 更新）都在一个新的 Python 进程里跑，它的 OpenMP 线程每个核绑定一个（`OMP_PROC_BIND=spread`、`OMP_PLACES=cores`；`_bound_call`；AdamW 基准和卸载的运行看见 GPU，三元组基准看不见），在再生成和现场核对里都一样。线程未绑定时，这台机器上各进程之间的速率是双峰的（三元组 77–78 或 88–90 GB/s，AdamW 每个参数 0.34 或 0.45–0.57 ns）：线程落在处理器的哪些核复合体上——它们共享一条到内存的链路和一份 L3 缓存——决定模式；绑定线程每次都给出高模式（修正遍，现场核对记录的第 1 条）。`box-storage` v2（2026-11-28）是第一次这样测量的结果；卸载的运行从 v3 起绑定，它的主线程在更新的线程不用的一个核上（`_offload_bound`）。再生成还在条目 `spread` 里，为现场核对所比较的每一个字典和标量结果（主机 DRAM、CPU AdamW），保留它各进程之间的相对散布 (max - min) / median，正如一张表在 `attrs['spread']` 里保留一个；现场核对取它和进程内噪声里较大的那个（`regen_storage_prepare`、`_storage_spread`）。

```{.python .input #memory-tiers-lib-dram}
%%tab pytorch
#@save
@contextlib.contextmanager
def _cpu_threads(n):
    """Run the block with n intra-op CPU threads."""
    old = torch.get_num_threads()
    torch.set_num_threads(n)
    try:
        yield
    finally:
        torch.set_num_threads(old)

#@save
_HW_BIND = dict(OMP_PROC_BIND='spread', OMP_PLACES='cores')

#@save
def _bound_call(fn, *args, threads=8, gpu=False):
    """d2l.<fn>(*args) (JSON-able arguments and result) in a fresh Python
    process with its OpenMP threads bound one per core (_HW_BIND; threads:
    the team size it starts with), which sees this process's GPUs only if
    gpu (pinned host buffers need the driver). The environment of OpenMP
    is read once, when a process starts, so binding needs a new process."""
    env = dict(os.environ, OMP_NUM_THREADS=str(int(threads)), **_HW_BIND)
    if not gpu:
        env['CUDA_VISIBLE_DEVICES'] = ''
    root = os.path.dirname(os.path.dirname(os.path.abspath(d2l.__file__)))
    env['PYTHONPATH'] = os.pathsep.join(
        [root] + [p for p in env.get('PYTHONPATH', '').split(os.pathsep) if p])
    code = ('import json, os, sys\n'  # the mask before libgomp pins this
            'os.environ["D2L_BOUND_MASK"] = ",".join(map(str, sorted('
            'os.sched_getaffinity(0))))\nfrom d2l import torch as d2l\n'
            f'r = d2l.{fn}(*json.loads(sys.argv[1]))\n'
            'print("\\n" + json.dumps(r))')
    out = subprocess.run([sys.executable, '-c', code, json.dumps(args)],
                         env=env, capture_output=True, text=True,
                         timeout=3600)
    if out.returncode != 0:
        tail = out.stderr.strip().splitlines()[-1:] or ['no message']
        raise RuntimeError(f'bound {fn} failed: {tail[0]}')
    return json.loads(out.stdout.strip().splitlines()[-1])

#@save
def _mask_cores(cpus):
    """The CPUs of `cpus` grouped by physical core (SMT siblings
    together), in order of their first CPU: OpenMP's places for
    OMP_PLACES=cores under that mask."""
    cpus, cores = set(cpus), []
    for c in sorted(cpus):
        try:
            with open(f'/sys/devices/system/cpu/cpu{c}/topology/'
                      'thread_siblings_list') as f:
                text = f.read().strip()
        except OSError:
            text = str(c)
        sib = set()
        for part in text.split(','):
            lo, _, hi = part.partition('-')
            sib.update(range(int(lo), int(hi or lo) + 1))
        core = sorted(sib & cpus) or [c]
        if core not in cores:
            cores.append(core)
    return cores

#@save
def _too_few_cpus(k):
    """None if this process may run k threads one per core, else the
    live line saying why not (a notebook kernel the scheduler pinned to
    fewer cores cannot repeat a committed run of k bound threads)."""
    n = len(_mask_cores(os.sched_getaffinity(0)))
    if n >= k:
        return None
    return (f'not comparable: {n} cores visible here, the committed run '
            f'bound {k} threads one per core')

#@save
def _storage_spread():
    """box-storage's between-process spreads of its dict and scalar
    results (entry 'spread', from v2 on), or {} for a result without it."""
    path = d2l._hw_box_file('box-storage', d2l._hw_entry_file('spread'))
    if path is None or not os.path.exists(path):
        return {}
    return d2l._hw_read(path)[0]

#@save
def _stream_kernels(threads, nbytes, repeats=5):
    """GB/s of the torch bench's kernels on host memory with `threads`
    intra-op threads, three fp32 arrays a, b, c of nbytes each, bytes
    counted as STREAM counts them (read plus written, no write-allocate
    traffic): a summing read of b, the copy a = b and the triad
    a = b + 3 c; with the relative MAD of each."""
    n = nbytes // 4
    a, b, c = (torch.ones(n) for _ in range(3))  # written: every page mapped
    kernels = {'read': (lambda: b.sum(), 4 * n),
               'copy': (lambda: a.copy_(b), 8 * n),
               'triad': (lambda: torch.add(b, c, alpha=3.0, out=a), 12 * n)}
    out = dict(threads=threads, nbytes=nbytes)
    with _cpu_threads(threads):
        for name, (fn, moved) in kernels.items():
            fn()
            t = []
            for _ in range(repeats):
                start = time.perf_counter()
                fn()
                t.append(time.perf_counter() - start)
            med, mad = d2l._hw_stats(t)
            out[name], out[name + '_mad'] = moved / med / 1e9, mad / med
    return out

#@save
def _stream_best(thread_counts, nbytes):
    """Each torch-bench kernel's best rate over the thread counts (the
    achievable rate: memory-bound kernels peak below all cores), with the
    thread count that reached it."""
    runs = [_stream_kernels(k, nbytes) for k in thread_counts]
    out = dict(nbytes=nbytes, by_threads={str(r['threads']): {
        k: r[k] for k in ('read', 'copy', 'triad')} for r in runs})
    for k in ('read', 'copy', 'triad'):
        best = max(runs, key=lambda r: r[k])
        out[k], out[k + '_mad'] = best[k], best[k + '_mad']
        out[k + '_threads'] = best['threads']
    return out

#@save
def _tier_spec(tier, column='bw_gbs'):
    """A column of the tier table's row (the registered table)."""
    t = d2l._hw_static('hw-tiers').set_index('tier')
    return float(t.loc[tier, column])

#@save
def _dram_sheet(machine='box'):
    """Host DRAM's datasheet bandwidth (GB/s: channels x MT/s x 8 bytes),
    the channel count and the DIMM speed with how it is known, as the
    table prints it ('DDR4-3200, read' once the configured speed has been
    read, 'DDR4-3200, assumed' before). An assumed speed must give the tier
    table's figure."""
    d = _HW_DIMMS[machine]
    gbs = d['channels'] * d['mt_s'] * 8 / 1e3
    if not d['read'] and not math.isclose(gbs, _tier_spec('host_dram'),
                                          rel_tol=1e-3):
        raise ValueError(f"{gbs} GB/s is not the tier table's host DRAM")
    how = 'read' if d['read'] else 'assumed'
    return gbs, d['channels'], f"{d['kind']}-{d['mt_s']}, {how}"

#@save
def _show_dram(r):
    # The box's bench: hw_host_mem_bench reads box-storage only.
    spec, channels, speed = _dram_sheet('box')
    moved = r['triad'] * 4 / 3  # with the read that allocates a's line
    print(f"host DRAM, torch bench: read {r['read']:.0f}, copy "
          f"{r['copy']:.0f}, triad {r['triad']:.0f} GB/s "
          f"(triad at {int(r['triad_threads'])} threads)")
    print(f"{channels} x {speed}: {spec:.1f} GB/s; triad "
          f"{r['triad'] / spec:.0%}, with write-allocate {moved:.0f} "
          f"({moved / spec:.0%})")

#@save
def parse_stream(text):
    """The kernel table of a STREAM run (stream.c 5.10): each kernel's best
    rate (copy, scale, add, triad; GB/s, bytes counted as STREAM counts
    them), the array size (elements), the thread count and whether the
    run validated."""
    rates = {m[0].lower(): float(m[1]) / 1e3 for m in re.findall(
        r'^(Copy|Scale|Add|Triad):\s+([\d.]+)', text, re.M)}
    if len(rates) != 4:
        raise ValueError('not a STREAM kernel table')
    size = re.search(r'Array size = (\d+)', text)
    threads = re.search(r'Number of Threads counted = (\d+)', text)
    return dict(rates, elements=int(size[1]) if size else None,
                threads=int(threads[1]) if threads else 1,
                validates='Solution Validates' in text)

#@save
def _dram_live_config(r):
    """(threads, nbytes) the host DRAM live check measures: a configuration
    of the committed bench r, its best triad thread count (one of the
    counts it ran) on its array size."""
    by = r['by_threads']
    threads = max(by, key=lambda k: by[k]['triad'])
    return int(threads), int(r['nbytes'])

#@save
def hw_host_mem_bench(threads=(8, 16, 32), nbytes=2**31):
    """The torch bench on host memory: read, copy and triad (GB/s, bytes
    counted as STREAM counts them), arrays of nbytes (2 GiB, 16 times the
    L3 cache), the best of the thread counts for each kernel, measured in
    a process of its own with bound threads (_bound_call); the live check
    repeats the bench, bound, at the committed triad's thread count on the
    committed array size (_dram_live_config) and compares the triad, its
    noise the larger of the MAD and the spread between processes."""
    threads = [int(k) for k in threads]

    def live(r, same):
        k, n = _dram_live_config(r)
        if _too_few_cpus(k):
            return _too_few_cpus(k)
        x = _bound_call('_stream_kernels', k, n, threads=k)
        spread = _storage_spread().get('dram_by_threads', {}).get(str(k), 0)
        return d2l._hw_agreement([('triad', r['by_threads'][str(k)]['triad'],
                                   x['triad'], max(r['triad_mad'], spread))],
                                 same, 'GB/s')
    return d2l._hw_result('box-storage',
                          lambda: _bound_call('_stream_best', threads, nbytes,
                                              threads=max(threads)),
                          dict(threads=threads, nbytes=nbytes,
                               bind=_HW_BIND), entry='dram',
                          live_check=live, show=_show_dram,
                          live_label='host DRAM')
```

## 驱动器（Drives）

fio 用 `O_DIRECT`（没有页缓存）经 io_uring（这台机器没有 libaio 头文件）读它自己在 `../data/hw-scratch/` 里的一份文件。一次扫描把文件写一次，因此每一次读取都碰到闪存，在每一个块尺寸、模式和队列深度上读它，然后删除它。fio 的 `disk_util` 报告文件系统下每块驱动器所读的扇区，这显示 RAID 1 从两面镜像服务读取。

```{.python .input #memory-tiers-lib-fio}
%%tab pytorch
#@save
def _scratch(nbytes, free_gb):
    """A path in the scratch folder for a file of nbytes, or None when the
    disk has less than free_gb GB free."""
    os.makedirs(_HW_SCRATCH, exist_ok=True)
    if shutil.disk_usage(_HW_SCRATCH).free < free_gb * 1e9:
        return None
    return os.path.join(_HW_SCRATCH,
                        f'fio-{nbytes >> 20}m-{os.getpid()}.dat')

#@save
def _fio_cmd(path, size, rw, bs, qd=1, jobs=1, runtime=10, ramp=2):
    """fio's command for one run on a file of size bytes: each job its own
    slice of the file, O_DIRECT through io_uring, JSON out (runtime None:
    one pass over the slices)."""
    part = size // jobs
    cmd = [d2l.hw_bin('fio'), '--name=bench', f'--filename={path}',
           f'--size={part}', f'--offset_increment={part}', f'--rw={rw}',
           f'--bs={bs}', f'--iodepth={qd}', f'--numjobs={jobs}',
           '--ioengine=io_uring', '--direct=1', '--group_reporting',
           '--output-format=json']
    if runtime:
        cmd += ['--time_based', f'--runtime={runtime}', f'--ramp_time={ramp}']
    return cmd

#@save
def _fio_runs(path, size, points, runtime, ramp):
    """Write the file once, then one fio run per (rw, bs, qd, jobs) point:
    rows of parse_fio plus the number of drives that served the reads and
    the share of the bytes the less busy one read (0.5 when RAID 1 splits
    reads evenly)."""
    run = d2l.hw_run(_fio_cmd(path, size, 'write', 2**20, 32, 1, None, None),
                     timeout_s=900)
    if run.refused:
        raise RuntimeError(f'fio write: {run.refused}: {run.stderr[-500:]}')
    rows = []
    for rw, bs, qd, jobs in points:
        run = d2l.hw_run(_fio_cmd(path, size, rw, bs, qd, jobs, runtime,
                                  ramp), timeout_s=runtime + ramp + 120)
        if run.refused:
            raise RuntimeError(f'fio: {run.refused}: {run.stderr[-500:]}')
        r = d2l.parse_fio(run.stdout)
        drives = r.pop('drive_bytes')
        total = sum(drives.values())
        r['mirror_share'] = (min(drives.values()) / total
                             if len(drives) > 1 and total else math.nan)
        r['n_drives'] = len(drives)
        rows.append(r)
    return pd.DataFrame(rows)

#@save
def _fio_compute(spec):
    size = spec['file_gib'] * 2**30
    if d2l.hw_bin('fio') is None:
        raise RuntimeError('fio is not built: run tools/build_hw_tools.sh')
    path = _scratch(size, free_gb=40)
    if path is None:
        raise RuntimeError('less than 40 GB free for the 16 GiB fio file')
    points = [(rw, bs, qd, jobs) for rw in spec['rw']
              for qd, jobs in spec['qd'] for bs in spec['bs']]
    try:
        return _fio_runs(path, size, points, spec['runtime'], spec['ramp'])
    finally:
        if os.path.exists(path):
            os.remove(path)

#@save
def _fio_best(fio):
    """The drives' bandwidth row: the sequential read at depth with the
    highest rate (every display and tiers.json use this one)."""
    deep = fio[(fio.rw == 'read') & (fio.qd > 1)]
    return deep.loc[deep.bw_gbs.idxmax()]

#@save
def _fio_latency(fio):
    """The drives' latency row: one 4 KiB random read at a time (QD 1, one
    job), the time one request takes, not queueing."""
    one = fio[(fio.rw == 'randread') & (fio.qd == 1) & (fio.jobs == 1)]
    return one.loc[one.bs.idxmin()]

#@save
def _fio_knee(fio):
    """(beta in bytes/s, IOPS, knee block size beta / IOPS): the best
    sequential read at depth, random reads of the smallest block at
    depth."""
    beta = _fio_best(fio).bw_gbs * 1e9
    deep = fio[(fio.rw == 'randread') & (fio.qd > 1)]
    iops = deep[deep.bs == deep.bs.min()].iops.max()
    return beta, iops, beta / iops

#@save
def _show_fio(fio):
    sheet = _tier_spec('nvme')
    beta, iops, knee = _fio_knee(fio)
    _, axes = d2l.plt.subplots(1, 2, figsize=(7, 2.8))
    d2l.plt.subplots_adjust(wspace=0.4)
    for ax, col, label in ((axes[0], 'bw_gbs', 'bandwidth (GB/s)'),
                           (axes[1], 'iops', 'reads per second')):
        X, Y, legend, fmts = [], [], [], []
        for (rw, qd, jobs), g in fio.groupby(['rw', 'qd', 'jobs'],
                                             sort=False):
            X.append(g.bs.to_numpy())
            Y.append(g[col].to_numpy())
            legend.append(f'{rw}, QD {qd}' + (f' x {jobs} jobs' if jobs > 1
                                              else ''))
            fmts.append(('C0' if rw == 'read' else 'C1')
                        + ('-' if qd > 1 else '--'))
        d2l.plot(X, Y, 'block size (bytes)', label, xscale='log',
                 yscale='log', fmts=fmts, axes=ax)
        ax.set_xscale('log', base=2)
        ax.axvline(knee, color='k', ls=':', lw=1)
    best = _fio_best(fio)
    n = int(best['n_drives']) if best.get('n_drives', 0) > 0 else 1
    axes[0].axhline(n * sheet, color='k', ls='--', lw=1)
    axes[1].legend(axes[0].get_lines(), legend + [
        'knee beta / IOPS', f'datasheet, {n} drive' + ('s' if n > 1 else '')],
        fontsize=7, loc='upper left', bbox_to_anchor=(1.02, 1))
    share = best.bw_gbs / (n * sheet)
    print(f'sequential read, {d2l._hw_bytes(int(best.bs))} at QD {best.qd} '
          f'x {best.jobs}: {best.bw_gbs:.1f} GB/s, {share:.0%} of {n} x '
          f'{sheet:.2f} (RAID 1)')
    print(f'RAID 1: the less busy drive read {best.mirror_share:.0%} of the '
          f'bytes')
    print(f'knee: beta / IOPS = {beta / 1e9:.1f} GB/s / {iops / 1e3:.0f}K '
          f'reads/s = {_size(knee)}')

#@save
def _fio_live(r, same):
    if d2l.hw_bin('fio') is None:
        return 'skipped: fio is not built (tools/build_hw_tools.sh)'
    size = 2**31
    path = _scratch(size, free_gb=10)
    if path is None:
        return 'skipped: less than 10 GB of disk free'
    picks = [('read', 2**20, 64, 4), ('randread', 2**12, 64, 4)]
    try:
        live = _fio_runs(path, size, picks, runtime=10, ramp=2)
    finally:
        if os.path.exists(path):
            os.remove(path)
    pts = []
    for (rw, bs, qd, jobs), x in zip(picks, live.bw_gbs):
        i = _row(r, rw=rw, bs=bs, qd=qd, jobs=jobs)
        pts.append((f'{rw} {d2l._hw_bytes(bs)}', r.bw_gbs.iloc[i], x,
                    _spread(r, 'bw_gbs', i)))
    return d2l._hw_agreement(pts, same, 'GB/s')

#@save
def hw_fio_sweep(config='box'):
    """fio on a 16 GiB file of this machine's drives (O_DIRECT, io_uring):
    sequential and random reads at block sizes 4 KiB to 4 MiB and queue
    depths 1 and 64 x 4 jobs, with each drive's share of the bytes; the
    live check reads a 2 GiB file at two points (skipped without fio or
    with less than 10 GB free)."""
    spec = _HW_FIO[config]
    return d2l._hw_result('box-storage', lambda: _fio_compute(spec),
                          dict(config=config, **spec), entry='fio',
                          live_check=_fio_live, show=_show_fio,
                          live_label='fio')
```

## 对象存储（The Object Store）

经公共互联网对本书桶里一份已登记文件的范围 GET。到第一个字节的时间包括连接（DNS、TCP、TLS），正如每次重新打开每一个分片的加载器；计时之前的一次请求预热解析器和 CDN。

```{.python .input #memory-tiers-lib-object}
%%tab pytorch
#@save
def _range_get(url, offset, nbytes, timeout=120):
    """(seconds to the first byte, seconds to the last) of one range GET."""
    import urllib.request
    req = urllib.request.Request(url, headers={
        'Range': f'bytes={offset}-{offset + nbytes - 1}',
        'User-Agent': 'd2l-bench'})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        r.read(1)
        first = time.perf_counter() - t
        n = 1 + len(r.read())
    if n != nbytes:
        raise IOError(f'range GET returned {n} bytes, not {nbytes}')
    return first, time.perf_counter() - t

#@save
def _parallel_gets(url, streams, nbytes, offset=0):
    """Aggregate bytes/s of `streams` concurrent range GETs of nbytes."""
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(streams) as ex:
        t = time.perf_counter()
        list(ex.map(lambda i: _range_get(url, offset + i * nbytes, nbytes),
                    range(streams)))
        return streams * nbytes / (time.perf_counter() - t)

#@save
def _object_size(url):
    """Bytes of the object at url (a HEAD request)."""
    import urllib.request
    req = urllib.request.Request(url, method='HEAD',
                                 headers={'User-Agent': 'd2l-bench'})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers['Content-Length'])

#@save
def _object_compute(spec):
    url = d2l.DATA_HUB[_HW_PROBE_KEY][0]
    size, reps = _object_size(url), spec['repeats']
    _range_get(url, 0, 2**16)  # warm the resolver and the CDN
    rows = []
    for rep in range(reps):  # each repeat reads elsewhere in the object
        for s in spec['sizes']:
            first, total = _range_get(url, rep * (size - s) // reps, s)
            rows.append(dict(stream='single', bytes=s, rep=rep,
                             first_s=first, seconds=total))
        n, b = spec['streams'], spec['stream_bytes']
        bps = _parallel_gets(url, n, b,
                             offset=rep * (size - n * b) // reps)
        rows.append(dict(stream=f'{n} streams', bytes=n * b, rep=rep,
                         first_s=math.nan, seconds=n * b / bps))
    df = pd.DataFrame(rows)
    df.attrs['streams'] = spec['streams']
    return df

#@save
def object_fit(obj):
    """From an object-store table: alpha (s) and beta (bytes/s) fitted to
    the single stream, its median time to the first byte (s) and the
    aggregate bytes/s of the concurrent streams."""
    one, many = obj[obj.stream == 'single'], obj[obj.stream != 'single']
    alpha, beta, _ = d2l.fit_alpha_beta(one.bytes, one.seconds)
    return dict(alpha=alpha, beta=beta, first_s=float(one.first_s.median()),
                beta_streams=float(np.median(many.bytes / many.seconds)),
                streams=obj.attrs['streams'])

#@save
def _show_object(obj):
    a = object_fit(obj)
    print(f"first byte: {a['first_s'] * 1e3:.0f} ms measured, alpha "
          f"{a['alpha'] * 1e3:.0f} ms fitted")
    print(f"bandwidth: {a['beta'] / 1e6:.0f} MB/s one stream, "
          f"{a['beta_streams'] / 1e6:.0f} MB/s over {a['streams']} streams")

#@save
def _object_live(r, same):
    url = d2l.DATA_HUB[_HW_PROBE_KEY][0]
    _range_get(url, 0, 2**16)
    pts = []
    for s in (2**16, 2**24):
        t = r[(r.stream == 'single') & (r.bytes == s)].seconds.median()
        live = _range_get(url, 0, s)[1]
        pts.append((d2l._hw_bytes(s), s / t / 1e6, s / live / 1e6, 0.2))
    return d2l._hw_agreement(pts, same, 'MB/s', floor=0.5)

#@save
def hw_object_store(config='box'):
    """Range GETs of 64 KiB to 64 MiB from the book's object store, one
    stream (three repeats), and eight concurrent 16 MiB streams: the time
    to the first byte of each (object_fit fits alpha and beta)."""
    spec = _HW_OBJECT[config]
    return d2l._hw_result('box-storage', lambda: _object_compute(spec),
                          dict(config=config, **spec), entry='object',
                          live_check=_object_live, show=_show_object,
                          live_label='object store')
```

## 测过的层（Tiers, Measured）

```{.python .input #memory-tiers-lib-tiers}
%%tab pytorch
#@save
def _gpu_tiers(micro):
    """This box's GPU tiers from sec_lm_accelerator_design's committed
    box-microbench result (a dict of its entries): rows (tier, GB/s, ns)
    for shared memory (the L1 read kernel; the latency of a working set
    that fits L1), L2 (the best read that fits it) and GDDR (the median
    read of at least eight times L2)."""
    ladder, lat, smem = micro['ladder'], micro['latency'], micro['smem']
    l2 = ladder.attrs['l2_bytes']
    read = ladder[ladder.kind == 'read']
    l1 = lat.attrs.get('l1_bytes') or 2**17
    return [('smem', smem['tbs'] * 1e3,
             lat[lat.bytes <= l1 // 2].ns_per_load.median()),
            ('l2', read[read.bytes <= l2].gbs.max(),
             lat[(lat.bytes > l1) & (lat.bytes <= l2 // 2)]
             .ns_per_load.median()),
            ('gddr', read[read.bytes >= 8 * l2].gbs.median(),
             lat[lat.bytes >= 2 * l2].ns_per_load.median())]

#@save
def tier_measurements(links, agg, dram, fio, obj, gpu_tiers=True):
    """The measured bandwidth (GB/s) and latency (ns) of each tier of the
    tier table this machine has: the GPU's shared memory, L2 and GDDR
    (sec_lm_accelerator_design's committed result, when it exists), the
    pinned host link (plateau beta and fitted alpha; all cards at once as
    pcie_host_all), host DRAM (the torch bench's read), the drives (best
    sequential read at depth; one 4 KiB random read at a time) and the
    object store (one stream; time to the first byte). attrs: the number
    of cards and of drives. gpu_tiers=False leaves out the GPU rows (the
    regeneration stores this machine's storage measurements only)."""
    rows = []
    if gpu_tiers:
        try:
            with d2l._quiet():
                rows = _gpu_tiers(d2l.hw_box_log('box-microbench'))
        except (KeyError, TypeError):  # not committed (or pending) yet
            rows = []
    pin = links.loc[('pinned', 'h2d')]
    every = agg[agg.direction == 'h2d'].sort_values('n_cards').iloc[-1]
    best, one, o = _fio_best(fio), _fio_latency(fio), object_fit(obj)
    rows += [('pcie_host', pin.beta / 1e9, pin.alpha * 1e9),
             ('pcie_host_all', every.gbs, math.nan),
             ('host_dram', dram['read'], math.nan),
             ('nvme', best.bw_gbs, one.lat_mean_us * 1e3),
             ('object_store', o['beta'] / 1e9, o['first_s'] * 1e9)]
    df = pd.DataFrame(rows, columns=['tier', 'measured_bw_gbs',
                                     'measured_latency_ns']).set_index('tier')
    df.attrs.update(n_cards=int(every.n_cards),
                    n_drives=int(best.get('n_drives', 1) or 1))
    return df

#@save
def plot_tiers(tiers, measured, machine='box'):
    """Datasheet bandwidth and latency of each tier (bars on log axes, as
    in fig_bandwidth_ladder and fig_latency_ladder) with this machine's
    measurements (dots); returns the rows where a datasheet figure states
    what was measured: datasheet, measured, their ratio and a note (the
    host links of all cards are drawn against n x the ceiling, not
    compared; RAID 1's pair against n x one drive; host DRAM's read
    against the channels' peak of `machine`, whose DIMM speed the note
    says is assumed or configured)."""
    t = tiers.set_index('tier')
    k, n = measured.attrs.get('n_cards', 1), measured.attrs.get('n_drives', 1)
    dram, _, dram_note = _dram_sheet(machine)
    spec = dict(t.bw_gbs, pcie_host_all=k * t.bw_gbs['pcie_host'],
                nvme=n * t.bw_gbs['nvme'],  # the drives this machine reads
                host_dram=dram)
    names = dict(t.name, pcie_host_all=f'host links, {k} cards')
    if n > 1:
        names['nvme'] = f"{t.name['nvme']}, {n} in RAID 1"
    rows = dict(names, host_dram=f"{names['host_dram']}, read (torch bench)")
    lat = dict(t.latency_ns, pcie_host_all=math.nan)
    at = list(t.index).index('pcie_host') + 1
    order = list(t.index[:at]) + ['pcie_host_all'] + list(t.index[at:])
    y = np.arange(len(order))[::-1]
    _, axes = d2l.plt.subplots(1, 2, figsize=(7, 3.6), sharey=True)
    for ax, sheet, col, label in (
            (axes[0], spec, 'measured_bw_gbs', 'bandwidth (GB/s)'),
            (axes[1], lat, 'measured_latency_ns', 'latency (ns)')):
        ax.barh(y, [sheet[r] for r in order], color='C0', alpha=0.5,
                label='datasheet or ladder')
        ax.plot([measured[col].get(r, math.nan) for r in order], y, 'o',
                color='C1', label='measured here')
        ax.set_xscale('log')
        ax.set_xlabel(label)
    axes[0].set_yticks(y, [names[r] for r in order], fontsize=8)
    axes[1].legend(fontsize=8, loc='upper left', bbox_to_anchor=(1.02, 1))
    df = pd.DataFrame([(rows[r], spec[r], measured.measured_bw_gbs[r],
                        dram_note if r == 'host_dram' else '')
                       for r in ('gddr', 'host_dram', 'pcie_host', 'nvme')
                       if r in measured.index and np.isfinite(spec[r])],
                      columns=['tier', 'datasheet', 'measured', 'note'])
    df.insert(3, 'fraction', df.measured / df.datasheet)
    return df.set_index('tier')

#@save
def _seconds(t):
    """0.000012 -> '12 us', 0.07 -> '70 ms' (NaN -> '-')."""
    if not np.isfinite(t):
        return '-'
    for unit, scale in (('s', 1), ('ms', 1e-3), ('us', 1e-6), ('ns', 1e-9)):
        if t >= scale:
            return f'{d2l._hw_sig(t / scale)} {unit}'
    return f'{t:.1e} s'

#@save
def _size(n, digits=2):
    """Bytes as the prose quotes them: '230 KB', '38 MB' (NaN -> '-')."""
    if not np.isfinite(n):
        return '-'
    for unit, scale in (('PB', 1e15), ('TB', 1e12), ('GB', 1e9), ('MB', 1e6),
                        ('KB', 1e3)):
        if n >= scale:
            return f'{d2l._hw_sig(n / scale, digits)} {unit}'
    return f'{n:.0f} B'

#@save
def show_tiers(tiers):
    """Print the tier table: bandwidth, latency, capacity per node and cost
    rank per tier (the example devices, sources and dates stay in the
    frame), and the measured columns when the frame has them."""
    cols = {'GB/s': [_tier_num(b) for b in tiers.bw_gbs],
            'latency': [_seconds(x * 1e-9) for x in tiers.latency_ns],
            'per node': [_size(c * 1e9, 3) for c in tiers.capacity_gb_node],
            'cost': [f'{c:.0f}' if np.isfinite(c) else '-'
                     for c in tiers.cost_rank]}
    if 'measured_bw_gbs' in tiers:
        cols['measured GB/s'] = [_tier_num(b) for b in tiers.measured_bw_gbs]
    d2l.show_table(pd.DataFrame(cols, index=list(tiers.name)))

#@save
def _tier_num(x):
    """A table number at three significant digits, '-' when absent."""
    return d2l._hw_sig(x, 3) if np.isfinite(x) else '-'

#@save
def _flops_only_chip(p_eff):
    """A chip_specs-like row whose memory never binds: FLOP/s p_eff."""
    return pd.Series(dict(p16_tflops=p_eff / 1e12, p8_tflops=np.nan,
                          mem_bw_tbs=np.inf, mem_gb=np.inf))

#@save
def prefix_words(n, n_max=None):
    """A crossover prefix length as the table prints it: 'any' (from one
    token), 'never' (inf; 'never within' the n_max-token context when
    given), else the count at two significant digits."""
    if not np.isfinite(n):
        return 'never' + (f' within {n_max:,}' if n_max else '')
    return 'any' if n <= 1 else f'{d2l._hw_sig(n)} tokens'

#@save
def shard_rule(links, fio, obj):
    """alpha, beta and s_90 = 9 alpha beta (the read size that gets 90% of
    the bandwidth) for the pinned host link, the drives (one reader at
    queue depth 1, a request taking 1 / IOPS) and the object store (one
    stream); prints them and returns the table (seconds, bytes/s,
    bytes)."""
    one = fio[(fio.rw == 'read') & (fio.qd == 1) & (fio.jobs == 1)]
    a_nvme, b_nvme, _ = d2l.fit_alpha_beta(one.bs, 1 / one.iops)
    pin, o = links.loc[('pinned', 'h2d')], object_fit(obj)
    df = pd.DataFrame(
        [('host link, pinned', pin.alpha, pin.beta),
         ('NVMe, one reader', a_nvme, b_nvme),
         ('object store, one stream', o['alpha'], o['beta'])],
        columns=['tier', 'alpha', 'beta']).set_index('tier')
    df['s_90'] = 9 * df.alpha * df.beta
    d2l.show_table(pd.DataFrame({
        'alpha': [_seconds(a) for a in df.alpha],
        'beta (GB/s)': [d2l._hw_sig(b / 1e9) for b in df.beta],
        's_90': [_size(s) for s in df.s_90]}, index=df.index))
    return df
```

## CPU 优化器（The CPU Optimizer）

卸载步的 CPU 一侧，独自测量：对每一个张量，bf16 梯度（正如 GPU 送来的）进入一块 fp32 缓冲区，对 fp32 主权重和矩做一步融合的 AdamW，以及更新后的主权重回到 bf16 以便向上走。那是每个参数 40 字节的操作数；卸载的运行正是这样做。更新受主机内存约束：8 个线程以 32 个速度的大约 85% 跑它，卸载的运行用 8 个，因为 32 个优化器线程拖慢喂 GPU 的那个线程（`offload-32` 臂显示这一点）。

```{.python .input #memory-tiers-lib-adam}
%%tab pytorch
#@save
class _CPUAdam:
    """fp32 master weights, gradients and AdamW moments in pinned host
    memory for tensors shaped like `shapes` (initialized from `init`, else
    zero), bf16 gradient and weight buffers in pinned memory, `slots` sets
    of them (an offloaded step writes one set while the update of the step
    before still reads the other), one fused AdamW per tensor, so a tensor
    can be updated as soon as its gradient arrives."""
    def __init__(self, shapes, init=None, lr=1e-5, slots=1):
        self.master = [(init[i].detach().float().cpu() if init is not None
                        else torch.zeros(s)).pin_memory()
                       for i, s in enumerate(shapes)]
        self.g16, self.w16 = ([[torch.zeros(s, dtype=torch.bfloat16,
                                            pin_memory=True) for s in shapes]
                               for _ in range(slots)] for _ in range(2))
        for m in self.master:
            m.grad = torch.zeros_like(m)
        self.opts = [torch.optim.AdamW([m], lr=lr, fused=True)
                     for m in self.master]

    def update(self, i, slot=0):
        """Tensor i: bf16 gradient of `slot` in, AdamW step, bf16 weights
        out into `slot`."""
        self.master[i].grad.copy_(self.g16[slot][i])
        self.opts[i].step()
        self.w16[slot][i].copy_(self.master[i])

#@save
def _adam_seconds(n_params, threads, repeats=5, size=2**22):
    """Seconds per parameter of _CPUAdam.update over n_params parameters
    in tensors of `size` (after one warm-up pass)."""
    n = max(1, n_params // size)
    adam = _CPUAdam([(size,)] * n)
    with _cpu_threads(threads):
        t = []
        for _ in range(repeats + 1):
            start = time.perf_counter()
            for i in range(n):
                adam.update(i)
            t.append(time.perf_counter() - start)
    return float(np.median(t[1:])) / (n * size)

#@save
def hw_cpu_adam_bench(threads=8, n_params=10**8):
    """s_adam: seconds per parameter of the CPU update of an offloaded
    step (bf16 gradient in, fused AdamW in fp32, bf16 weights out) on
    `threads` cores, bound one per core in a process of its own
    (_bound_call); the live check repeats it as the committed run ran it
    (the stored configuration is this call's: _hw_result checks that
    before the live check runs), its noise the larger of 5% and the
    spread between the committed processes."""
    def live(r, same):
        if _too_few_cpus(threads):
            return _too_few_cpus(threads)
        x = _bound_call('_adam_seconds', n_params, threads, threads=threads,
                        gpu=True)
        noise = max(0.05, _storage_spread().get('cpu-adam', 0.0))
        return d2l._hw_agreement([('AdamW', r * 1e9, x * 1e9, noise)], same,
                                 'ns per parameter')
    return d2l._hw_result('box-storage',
                          lambda: _bound_call('_adam_seconds', n_params,
                                              threads, threads=threads,
                                              gpu=True),
                          dict(threads=threads, n_params=n_params,
                               bind=_HW_BIND),
                          entry='cpu-adam', live_check=live,
                          live_label='CPU AdamW')
```

## 卸载的运行（The Offloaded Run）

这个玩具跟随 ZeRO-Offload 的延迟参数更新。bf16 权重和梯度住在 GPU 上，fp32 主权重和 AdamW 矩住在锁页主机内存里（`_CPUAdam`，两槽 bf16 缓冲区）。一步带梯度累积和 `chunked_lm_loss` 跑它的微批量。在最后一个微批量上，一个钩子（`register_post_accumulate_grad_hook`）把每一个完成的 bf16 梯度在一条旁路流上送下去，进入这一步的槽，并把它排给一个 CPU 工作线程；工作线程更新那个张量（`_CPUAdam.update`），并把它的 bf16 权重在第二条旁路流上送上去，进入同一槽的 GPU 暂存副本。与此同时 GPU 用它所拥有的权重跑下一步，因此第 k 步的更新有整个第 k + 1 步可以完成；第 k + 2 步等它并把它复制进来（一步的陈旧）。一个槽的每一块缓冲区在两步之后、那次等待之后被重用，因此没有复制覆盖工作线程或一次上传仍在读的缓冲区。

臂，在每一个词元计数上：`compute`（同样的微批量，没有传输，没有更新）、`offload`（更新在 `cpu_threads` 个线程上）和 `offload-32`（在 `contention_threads` 上）；独自，一次：`transfer`（同时 $2N$ 字节向下和 $2N$ 向上）和 `cpu`（每一个张量在 `cpu_threads` 上的更新）。每一行还持有 GPU 每步的忙碌时间（从这一步第一个计算核到它最后一次反向的 CUDA 事件），以及卸载时工作线程每步的更新时间。

```{.python .input #memory-tiers-lib-offload}
%%tab pytorch
#@save
def _offload_model(c, seed=0):
    """The run's Qwen3-style model: random bf16 weights on the GPU."""
    import transformers
    cfg = transformers.Qwen3Config(
        hidden_size=c['d_model'], num_hidden_layers=c['n_layers'],
        num_attention_heads=c['n_heads'], num_key_value_heads=c['n_kv_heads'],
        head_dim=c['head_dim'], intermediate_size=c['d_ff'],
        vocab_size=c['vocab'], tie_word_embeddings=True,
        max_position_embeddings=2 * c['seq_len'])
    torch.manual_seed(seed)
    with d2l._quiet(), torch.device('cuda'):
        model = transformers.AutoModelForCausalLM.from_config(
            cfg, dtype=torch.bfloat16, attn_implementation='sdpa')
    return model.train()

#@save
class _Offloader:
    """The delayed parameter update of ZeRO-Offload for `model` (see the
    text above): hooks send gradients down into the step's slot on the last
    micro-batch, a CPU thread (`threads` intra-op threads) updates each
    tensor as it lands and sends its weights up into the slot's staging
    copy; apply() at a step's start installs the update of two steps
    back. pin: the CPUs the worker runs on (the update team's first
    place, where OpenMP's spread binding expects its master), or None."""
    def __init__(self, model, threads, pin=None):
        import queue
        import threading
        self.params = list(model.parameters())
        self.adam = _CPUAdam([p.shape for p in self.params], self.params,
                             slots=2)
        self.stage = [[torch.empty_like(p) for p in self.params]
                      for _ in range(2)]
        self.down, self.up = torch.cuda.Stream(), torch.cuda.Stream()
        self.queue, self.pending = queue.Queue(), []
        self.last, self.n, self.threads = False, 0, threads
        self.pin = pin
        self.update_s = []  # the worker's seconds per step's update
        self.index = {id(p): i for i, p in enumerate(self.params)}
        self.hooks = [p.register_post_accumulate_grad_hook(self._hook)
                      for p in self.params]
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()

    def _hook(self, p):
        if not self.last:  # accumulate until the step's last micro-batch
            return
        i, g = self.index[id(p)], p.grad
        self.down.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.down):
            self.adam.g16[self.slot][i].copy_(g, non_blocking=True)
            landed = torch.cuda.Event()
            landed.record()
        g.record_stream(self.down)  # keep it until the copy is done
        self.queue.put(('grad', i, landed))

    def _work(self):
        if self.pin:  # this thread only (Linux: pid 0 is the caller)
            os.sched_setaffinity(0, self.pin)
        slot, start = 0, None
        while True:
            item = self.queue.get()
            if item is None:
                return
            kind = item[0]
            if kind == 'slot':  # a step's update begins: its slot, threads
                slot, start = item[1], None
                torch.set_num_threads(item[2])
            elif kind == 'done':
                if start is not None:
                    self.update_s.append(time.perf_counter() - start)
                item[1].set()
            else:
                _, i, landed = item
                landed.synchronize()
                start = start or time.perf_counter()
                self.adam.update(i, slot)
                with torch.cuda.stream(self.up):
                    self.stage[slot][i].copy_(self.adam.w16[slot][i],
                                              non_blocking=True)

    def begin(self):
        """Before the step's last micro-batch: its gradients go down."""
        import threading
        self.slot, self.last = self.n % 2, True
        self.done, self.n = threading.Event(), self.n + 1
        self.queue.put(('slot', self.slot, self.threads))

    def end(self):
        self.last = False
        self.queue.put(('done', self.done))
        self.pending.append((self.done, self.slot))

    def apply(self):
        """At a step's start: install the update of two steps back."""
        if len(self.pending) < 2:
            return
        done, slot = self.pending.pop(0)
        done.wait()
        torch.cuda.current_stream().wait_stream(self.up)
        with torch.no_grad():
            torch._foreach_copy_(self.params, self.stage[slot])

    def drain(self):
        for done, _ in self.pending:
            done.wait()
        self.pending.clear()
        torch.cuda.synchronize()

    def close(self):
        self.drain()
        self.queue.put(None)
        self.worker.join()
        for h in self.hooks:
            h.remove()
```

```{.python .input #memory-tiers-lib-offload-run}
%%tab pytorch
#@save
def _micro_shape(tokens, c):
    """(sequences, length, micro-batches) of a step of `tokens` tokens:
    micro-batches of micro_seqs sequences of seq_len, or one shorter
    sequence below seq_len tokens."""
    length = min(c['seq_len'], tokens)
    seqs = max(1, min(c['micro_seqs'], tokens // length))
    return seqs, length, max(1, tokens // (seqs * length))

#@save
def _offload_steps(model, off, tokens, c, steps, warmup):
    """Medians over the timed steps of `tokens` tokens: seconds per step,
    the GPU's busy seconds (CUDA events from the first kernel to the last
    backward) and, offloaded (off given), the worker's update seconds."""
    seqs, length, n_micro = _micro_shape(tokens, c)
    ids = torch.randint(c['vocab'], (seqs, length + 1), device='cuda')
    first, last = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    times, busy = [], []
    for _ in range(warmup + steps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        if off:
            off.apply()
        first.record()
        for k in range(n_micro):
            if off and k == n_micro - 1:
                off.begin()
            hidden = model.model(input_ids=ids[:, :-1]).last_hidden_state
            loss, n = d2l.chunked_lm_loss(hidden, model.lm_head.weight,
                                          ids[:, 1:], chunk=c['chunk'])
            (loss / n).backward()
        last.record()
        if off:
            off.end()
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
        busy.append(first.elapsed_time(last) / 1e3)
    update = math.nan
    if off:
        off.drain()
        update = float(np.median(off.update_s[-steps:]))
    return dict(seconds=float(np.median(times[warmup:])),
                gpu_s=float(np.median(busy[warmup:])), update_s=update)

#@save
def _transfer_seconds(off, repeats=5):
    """2N bytes down and 2N bytes up at once (the link alone)."""
    t = []
    for _ in range(repeats + 1):
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.cuda.stream(off.down):
            for i, p in enumerate(off.params):
                off.adam.g16[0][i].copy_(p.detach(), non_blocking=True)
        with torch.cuda.stream(off.up):
            for i, p in enumerate(off.params):
                off.stage[0][i].copy_(off.adam.w16[0][i], non_blocking=True)
        torch.cuda.synchronize()
        t.append(time.perf_counter() - start)
    return float(np.median(t[1:]))

#@save
def _cpu_seconds(off, threads, repeats=3):
    """The CPU update of every tensor, alone (on the worker's CPUs, if it
    is pinned: the team's master where spread binding expects it)."""
    t, old = [], os.sched_getaffinity(0)
    if off.pin:
        os.sched_setaffinity(0, off.pin)
    with _cpu_threads(threads):
        for _ in range(repeats + 1):
            start = time.perf_counter()
            for i in range(len(off.params)):
                off.adam.update(i)
            t.append(time.perf_counter() - start)
    os.sched_setaffinity(0, old)
    return float(np.median(t[1:]))

#@save
def _offload_compute(c, tokens=None, arms=('compute', 'offload',
                                           'offload-32'),
                     alone=True, steps=None, pin=None):
    torch.cuda.reset_peak_memory_stats()
    model = _offload_model(c)
    off = _Offloader(model, c['cpu_threads'], pin)
    threads = {'offload': c['cpu_threads'],
               'offload-32': c['contention_threads']}
    N = sum(p.numel() for p in off.params)
    rows, grid = [], tokens or c['tokens']
    try:
        for arm in [a for a in threads if a in arms]:  # untimed: the
            # optimizer state and first faults of the arms timed below
            off.threads = threads[arm]
            _offload_steps(model, off, grid[0], c, 1, c['warmup'])
        for T in grid:
            for arm in arms:
                off.threads = threads.get(arm, c['cpu_threads'])
                r = _offload_steps(model, off if arm in threads else None,
                                   T, c, steps or c['steps'], c['warmup'])
                rows.append(dict(tokens=T, arm=arm, **r))
        if alone:  # each once, independent of the tokens per step
            rows.append(dict(tokens=0, arm='transfer',
                             seconds=_transfer_seconds(off)))
            rows.append(dict(tokens=0, arm='cpu', seconds=_cpu_seconds(
                off, c['cpu_threads'])))
    finally:
        off.close()
    df = d2l._hw_frame(rows)
    df.attrs.update(N=N, peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                    cpu_threads=c['cpu_threads'],
                    contention_threads=c['contention_threads'])
    del model, off
    torch.cuda.empty_cache()
    return df

#@save
def _gpu_numa_node(index=0):
    """The NUMA node of visible GPU index (sysfs numa_node of its PCI
    function), or None when the kernel does not say (-1, no file)."""
    p = torch.cuda.get_device_properties(index)
    bus = f'{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0'
    try:
        with open(f'/sys/bus/pci/devices/{bus}/numa_node') as f:
            node = int(f.read().strip())
    except (OSError, ValueError):
        return None
    return node if node >= 0 else None

#@save
def _offload_node():
    """Where the offloaded run's child goes: on a host of several NUMA
    nodes, GPU 0's node, so the update's threads and the pinned master,
    moment and staging buffers (first touched by the main thread) share
    it; None on a host of one node (nothing changes there)."""
    if len(_numa_nodes()) < 2:
        return None
    node = _gpu_numa_node(0)
    if node is None or not _node_cpus(node) & os.sched_getaffinity(0):
        return None  # the kernel does not say, or no CPU of it allowed
    return node

#@save
def _offload_records(c, tokens=None, arms=('compute', 'offload',
                                           'offload-32'), alone=True):
    """_offload_compute as JSON (rows, attrs), for _bound_call. In the
    bound child, OpenMP has pinned the main thread to the first place,
    the CPUs where the update team's master (the worker thread) belongs:
    the worker is pinned there, and the main thread, which launches the
    kernels and waits on the GPU, moves to the last core, which a spread
    team of fewer threads than cores leaves free."""
    mask = os.environ.get('D2L_BOUND_MASK')
    cores = _mask_cores(map(int, mask.split(',')) if mask
                        else os.sched_getaffinity(0))
    pin = None
    if len(cores) > c['cpu_threads']:
        pin = cores[0]
        os.sched_setaffinity(0, cores[-1])
    df = _offload_compute(c, tokens, list(arms), alone, pin=pin)
    return dict(rows=df.to_dict('records'), attrs=d2l._jsonable(df.attrs))

#@save
def _offload_bound(c, tokens=None, arms=('compute', 'offload',
                                         'offload-32'), alone=True):
    """The offloaded run in a process of its own with the CPU update's
    OpenMP threads bound one per core and the main thread on a core of its
    own (_bound_call, _offload_records). Left to the OS, the update's
    threads land two to a core in some runs, and the step at 1,024 tokens
    then takes 0.45 s instead of 0.36. On a host of several NUMA nodes the
    child starts on GPU 0's node (_offload_node; recorded as
    attrs['numa_node']): spread binding alone would put the update's
    threads on every node while the main thread, pinned to the first
    place, first touches the pinned buffers on node 0. A node of fewer
    cores than an arm's threads (offload-32 on a node of 16 or 24 cores)
    runs them two to a core; attrs['numa_cores'] records the node's
    cores."""
    import gc
    gc.collect()
    torch.cuda.empty_cache()  # the child needs the card's memory
    node = _offload_node()
    with _numa_bind(node):  # the child inherits the node's CPUs
        r = _bound_call('_offload_records', c, tokens, list(arms), alone,
                        threads=c['cpu_threads'], gpu=True)
    df = pd.DataFrame(r['rows'])
    df.attrs.update(r['attrs'])  # the child's GPU (_hw_frame), N, peak
    if node is not None:  # and how many cores the child had there
        df.attrs['numa_node'] = node
        df.attrs['numa_cores'] = len(_mask_cores(
            _node_cpus(node) & os.sched_getaffinity(0)))
    return df

#@save
def _offload_live(r, same, c):
    """The offloaded run's live check: the offload arm at the smallest and
    the largest token count of the committed configuration c, with its
    steps, warm-up and threads, bound as the committed run was (the
    update's threads and one core for the main thread), on GPU 0's NUMA
    node where the host has several (_offload_node)."""
    with _numa_bind(_offload_node()):  # the CPUs the child would get
        few = _too_few_cpus(c['cpu_threads'] + 1)
    if few:
        return few
    picks = [min(c['tokens']), max(c['tokens'])]
    live = _offload_bound(c, picks, arms=('offload',), alone=False)
    pts = []
    for T, s in zip(live.tokens, live.seconds):
        i = _row(r, tokens=T, arm='offload')
        pts.append((f'{T:,} tokens', r.seconds.iloc[i] * 1e3, s * 1e3,
                    _spread(r, 'seconds', i, 0.05)))
    return d2l._hw_agreement(pts, same, 'ms per step')

#@save
def hw_offload_run(config='box'):
    """The toy offloaded run of HW_OFFLOAD_CONFIG[config]: seconds per step
    (and the GPU's busy seconds, the worker's update seconds) against
    tokens per step for the arms compute, offload and offload-32, the
    transfer-only and CPU-only times (rows with tokens 0), the parameter
    count N and the peak GPU memory (attrs); the live check repeats the
    smallest and largest token counts, offloaded, with the committed
    steps (_offload_live). Both run in a process of their own with bound
    threads (_offload_bound)."""
    c = HW_OFFLOAD_CONFIG[config]
    return d2l._hw_result('box-storage', lambda: _offload_bound(c),
                          dict(config=config, bind=_HW_BIND, **c),
                          entry='offload',
                          live_check=lambda r, same: _offload_live(r, same,
                                                                   c),
                          live_label='offloaded run')

#@save
def offload_prediction(run):
    """The toy's own threshold: the run's training rate (6 N T over the
    compute-only step at the most tokens), its link-alone time, the CPU
    update's time in the run (the worker's median over the offloaded
    steps; t_cpu_alone: measured alone), T_link and T_cpu at that rate and
    the predicted crossover max(t_link, t_cpu) / (compute seconds per
    token)."""
    alone = run[run.tokens == 0].set_index('arm').seconds
    comp = run[run.arm == 'compute'].sort_values('tokens').iloc[-1]
    per_token = comp.seconds / comp.tokens
    t_link = float(alone['transfer'])
    t_cpu = float(run[run.arm == 'offload'].update_s.median())
    return dict(p_train=6 * run.attrs['N'] / per_token, t_link=t_link,
                t_cpu=t_cpu, t_cpu_alone=float(alone['cpu']),
                T_link=t_link / per_token, T_cpu=t_cpu / per_token,
                predicted=max(t_link, t_cpu) / per_token)

#@save
def offload_crossover(run, arm='offload'):
    """The measured crossover (tokens per step) of an offloaded arm: the
    corner T0 of the least-squares fit of log step time by
    log(a max(1, T / T0)), a stalled level a that turns into a line through
    the origin at T0."""
    off = run[run.arm == arm].sort_values('tokens')
    T, y = off.tokens.to_numpy(float), np.log(off.seconds.to_numpy())
    best = (math.inf, math.nan)
    for T0 in np.geomspace(T[0] / 2, T[-1] * 2, 2000):
        shape = np.log(np.maximum(1, T / T0))
        log_a = np.mean(y - shape)
        best = min(best, (float(np.sum((y - shape - log_a)**2)), T0))
    return best[1]

#@save
def plot_offload(run):
    """Step time against tokens per step (log-log): offloaded on the
    optimizer's threads and on 32, compute only, the link alone and the CPU
    update in the run (flat), and the toy's own thresholds; prints its
    training rate and times, the predicted and measured crossover, the
    excess over compute only above it and the GPU's busy time beside the
    optimizer's threads and beside 32."""
    pred = offload_prediction(run)
    comp = run[run.arm == 'compute'].sort_values('tokens')
    T = comp.tokens.to_numpy()
    series = [run[run.arm == a].sort_values('tokens').seconds.to_numpy()
              for a in ('offload', 'offload-32')]
    d2l.plot([T] * 5, series + [comp.seconds.to_numpy(),
                                np.full(len(T), pred['t_link']),
                                np.full(len(T), pred['t_cpu'])],
             'tokens per step', 'seconds per step', xscale='log',
             yscale='log', fmts=('C1-o', 'C3-.', 'C0-', 'k--', 'k:'),
             figsize=(4.5, 3))
    ax = d2l.plt.gca()
    for x, ls in ((pred['T_link'], '-.'), (pred['T_cpu'], '--')):
        ax.axvline(x, color='C2', ls=ls, lw=1)
    k = run.attrs.get('contention_threads', 32)
    ax.legend([f"offloaded, {run.attrs.get('cpu_threads')} CPU threads",
               f'offloaded, {k} CPU threads', 'compute only',
               'link alone (2N each way)', 'CPU update in the run',
               'T_link of the run', 'T_cpu of the run'],
              fontsize=7, loc='upper left', bbox_to_anchor=(1, 1))
    measured = offload_crossover(run)
    over = run[(run.arm == 'offload') & (run.tokens >= 2 * measured)]
    base = comp.set_index('tokens').seconds
    excess = np.median(over.seconds.to_numpy()
                       - base[over.tokens].to_numpy()) if len(over) else 0.0
    print(f"the run trains at {pred['p_train'] / 1e12:.0f} TFLOP/s; the link "
          f"alone takes {pred['t_link']:.2f} s per step")
    print(f"CPU update: {pred['t_cpu_alone']:.2f} s alone, {pred['t_cpu']:.2f}"
          f" s during the offloaded steps")
    ratio = measured / pred['predicted']
    print(f"crossover: predicted {d2l._hw_sig(pred['predicted'])}, measured "
          f"{d2l._hw_sig(measured)} tokens ({ratio:.1f}x)")
    print(f'above 2x the crossover the offloaded step exceeds compute only '
          f'by {excess:.2f} s')
    at = int(T[T >= measured][0]) if (T >= measured).any() else int(T[-1])
    busy = run[run.tokens == at].set_index('arm').gpu_s
    print(f'GPU busy at {at:,} tokens: {busy["compute"]:.2f} s alone, '
          f'{busy["offload"]:.2f} s ({run.attrs.get("cpu_threads")} CPU '
          f'threads), {busy["offload-32"]:.2f} s ({k})')
```

## 分片与加载器（Shards and the Loader）

```{.python .input #memory-tiers-lib-shards}
%%tab pytorch
#@save
def _odirect_read(path, nbytes, chunk=2**23):
    """(seconds, bytes) to read the first nbytes of path with O_DIRECT (the
    page cache neither serves nor keeps it) in chunk-sized requests."""
    import mmap
    buf = mmap.mmap(-1, chunk)  # page aligned, as O_DIRECT requires
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    try:
        t, done = time.perf_counter(), 0
        while done < nbytes:
            n = os.preadv(fd, [buf], done)
            if n <= 0:
                break
            done += n
        return time.perf_counter() - t, done
    finally:
        os.close(fd)
        buf.close()

#@save
def _loader_rate(shards, tokens, seq_len=2048, batch=16):
    """Tokens per second PackedStream delivers on one core."""
    stream = d2l.PackedStream(shards, seq_len, batch)
    n = max(1, tokens // (seq_len * batch))
    with _cpu_threads(1):
        stream.batch(0)
        t = time.perf_counter()
        for s in range(1, n + 1):
            stream.batch(s % stream.steps_per_epoch)
        return n * seq_len * batch / (time.perf_counter() - t)

#@save
def _shard_compute(shards, tokens, repeats=3):
    path = shards._path(0, 'bin')
    want = min(int(tokens) * shards.dtype.itemsize, os.path.getsize(path))
    want -= want % 4096
    reads = [_odirect_read(path, want) for _ in range(repeats)]
    seconds = float(np.median([t for t, _ in reads]))
    return dict(bytes=reads[0][1], drive_bps=reads[0][1] / seconds,
                loader_tps=_loader_rate(shards, tokens),
                itemsize=shards.dtype.itemsize)

#@save
def _show_shard(r):
    print(f"O_DIRECT read of the shard ({r['bytes'] / 1e6:.0f} MB, 8 MiB "
          f"requests): {r['drive_bps'] / 1e9:.1f} GB/s")
    print(f"PackedStream on one core: {r['loader_tps'] / 1e6:.0f}M tokens/s "
          f"(windows of 2,048 tokens, {r['itemsize']} bytes each)")

#@save
def hw_shard_read(shards, tokens=2**26):
    """The read side of data loading: the first tokens of the first shard
    read with O_DIRECT (bytes/s), and the tokens/s PackedStream delivers
    from it on one core; the live check uses 2^24 tokens."""
    def live(r, same):
        x = _shard_compute(shards, 2**24, repeats=1)
        return d2l._hw_agreement(
            [('drive', r['drive_bps'] / 1e9, x['drive_bps'] / 1e9, 0.1),
             ('loader', r['loader_tps'] / 1e9, x['loader_tps'] / 1e9, 0.1)],
            same, 'G per s')
    return d2l._hw_result('box-storage',
                          lambda: _shard_compute(shards, tokens),
                          dict(layout=d2l._layout_hash(shards),
                               tokens=int(tokens)),
                          entry='shard-read', live_check=live,
                          show=_show_shard, live_label='shards')
```

## 再生成驱动（The Regeneration Driver）

`tools/hw_regen.py box-storage` 在安静的这台机器上，用这台机器的每一张卡（四卡测量），在它的三个进程各自里跑这些。它在完整配置上做页面的调用，然后把测得的层写成一个条目（`tiers`）以及蓝图模式的 `tiers.json`（服务各章读取；未测量的层省略），并为每一个测得点写一条 BenchLog 记录。

活动 C-T3（在一台 8 × A100 节点上 `tools/hw_regen.py box-storage --config t3`，经 `tools/hw_campaign/node_t3.sh`）用 `_HW_NODE_STORAGE['t3']` 的表跑同样的调用，驱动只在跑它们时才把这些表加到页面的表上：于是页面的笔记本只依赖于这台机器的表，打包一次活动不改变任何页面。节点在一个进程里加上原始工具输出（tar 里的 `raw/`）：nvbandwidth 的主机复制，CPU 和内存绑到每一个 NUMA 节点；gdsio 经 GPUDirect Storage（`-x 0`）以及经 CPU 弹跳缓冲区（`-x 2`）在节点暂存驱动器上的读取；以及共享文件系统上的一次 fio 读取（`D2L_HW_SHARED_FS`）；缺失的工具或路径记在 `raw/skipped.json`，从不致命。进程合并之后，`regen_storage_finish` 把那些文件解析进条目 `node`（`_node_storage_entry`：按 NUMA 节点的主机复制合计、GPUDirect 对照弹跳缓冲区、共享文件系统、跳过项），`show_node_storage` 从活动日志打印它。

```{.python .input #memory-tiers-lib-node}
%%tab pytorch
#@save
_HW_NODE_STORAGE = {'t3': dict(
    fio=dict(_HW_FIO['box']), object=dict(_HW_OBJECT['box']),
    offload=dict(HW_OFFLOAD_CONFIG['box']),
    raw=dict(nvbandwidth=('host_to_device_memcpy_ce',
                          'device_to_host_memcpy_ce'),
             gdsio=dict(threads=4, size='4g', io='1m', xfer=(0, 2)),
             shared_fio=dict(file_gib=16, bs=2**20, qd=32, jobs=4,
                             runtime=10, ramp=2),
             timeout_s=900))}

#@save
def _storage_config(config):
    """The campaign tables of config (_HW_NODE_STORAGE), added to the
    page's _HW_FIO, _HW_OBJECT and HW_OFFLOAD_CONFIG for this run; None for
    the box."""
    spec = _HW_NODE_STORAGE.get(config)
    if spec is not None:
        _HW_FIO[config], _HW_OBJECT[config] = spec['fio'], spec['object']
        HW_OFFLOAD_CONFIG[config] = spec['offload']
    return spec

#@save
def _numa_nodes():
    """The host's NUMA node numbers (sysfs; [0] without it)."""
    root = '/sys/devices/system/node'
    names = os.listdir(root) if os.path.isdir(root) else []
    return sorted(int(n[4:]) for n in names
                  if re.fullmatch(r'node\d+', n)) or [0]

#@save
def _node_storage_raw(spec, folder):
    """Campaign C-T3's raw tool outputs in folder/raw: nvbandwidth per NUMA
    node (CPU and memory bound to it), gdsio reads through GPUDirect and
    through a bounce buffer, fio on the shared file system; the names of
    the runs that could not run, with the reason, in raw/skipped.json."""
    raw, skipped = os.path.join(folder, 'raw'), {}
    os.makedirs(raw, exist_ok=True)

    def run(name, cmd):
        r = d2l.hw_run(cmd, timeout_s=spec['timeout_s'], record=True)
        if r.refused:
            skipped[name] = r.refused
        with open(os.path.join(raw, f'{name}.txt'), 'w') as f:
            f.write(d2l._hw_scrub(r.stdout))
    nvb, numactl = d2l.hw_bin('nvbandwidth'), shutil.which('numactl')
    for node in _numa_nodes():
        name = f'nvbandwidth-numa{node}'
        if nvb and numactl:
            run(name, [numactl, f'--cpunodebind={node}', f'--membind={node}',
                       nvb, '-t', *spec['nvbandwidth']])
        else:
            skipped[name] = 'no nvbandwidth or numactl'
    gds, g = d2l.hw_bin('gdsio'), spec['gdsio']
    path = os.path.join(_HW_SCRATCH, 'gdsio')
    if gds:
        os.makedirs(path, exist_ok=True)
        base = [gds, '-D', path, '-d', 0, '-w', g['threads'], '-s',
                g['size'], '-i', g['io']]
        try:
            run('gdsio-write', base + ['-x', 0, '-I', 1])  # the files
            for x in g['xfer']:
                run(f'gdsio-read-x{x}', base + ['-x', x, '-I', 0])
        finally:
            shutil.rmtree(path, ignore_errors=True)
    else:
        skipped['gdsio'] = 'no gdsio (GPUDirect Storage tools)'
    shared, f = os.environ.get('D2L_HW_SHARED_FS'), spec['shared_fio']
    if shared and os.path.isdir(shared) and d2l.hw_bin('fio'):
        file = os.path.join(shared, f'd2l-fio-{os.getpid()}.dat')
        try:
            run('fio-shared', _fio_cmd(file, f['file_gib'] << 30, 'read',
                                       f['bs'], f['qd'], f['jobs'],
                                       f['runtime'], f['ramp']))
        finally:
            if os.path.exists(file):
                os.remove(file)
    else:
        skipped['fio-shared'] = ('no fio' if shared and os.path.isdir(shared)
                                 else 'D2L_HW_SHARED_FS is not a folder')
    with open(os.path.join(raw, 'skipped.json'), 'w') as fh:
        json.dump(skipped, fh, indent=1)
    return skipped

#@save
_NVB_CASES = {'host_to_device_memcpy_ce': 'h2d',
              'device_to_host_memcpy_ce': 'd2h'}

#@save
def _node_storage_entry(raw):
    """The entry 'node' from the raw tool outputs in folder raw
    (_node_storage_raw): 'numa' (one row per NUMA node and direction: the
    host-copy SUM over the GPUs and each GPU's GB/s), 'gds' (gdsio's read
    lines through GPUDirect and through the bounce buffer: GiB/s, mean
    latency), 'shared_fs' (fio's read on the shared file system, None when
    it did not run) and 'skipped' ({run: reason})."""
    def text(name):
        path = os.path.join(raw, f'{name}.txt')
        if not os.path.exists(path):
            return ''
        with open(path, errors='replace') as f:
            return f.read()
    with open(os.path.join(raw, 'skipped.json')) as f:
        skipped = json.load(f)
    rows = []
    nodes = sorted(int(m.group(1)) for m in (
        re.fullmatch(r'nvbandwidth-numa(\d+)\.txt', n)
        for n in os.listdir(raw)) if m)
    for node in nodes:
        parsed = parse_nvbandwidth(text(f'nvbandwidth-numa{node}'))
        for case, direction in _NVB_CASES.items():
            if case in parsed and parsed[case].size:
                rows.append(dict(numa=node, direction=direction,
                                 sum_gbs=parsed.get(f'{case}_sum', np.nan),
                                 gpu_gbs=parsed[case][0].tolist()))
    numa = pd.DataFrame(rows, columns=['numa', 'direction', 'sum_gbs',
                                       'gpu_gbs'])
    gds = [parse_gdsio(text(f'gdsio-read-x{x}')).assign(run=f'x{x}')
           for x in (0, 2)]
    gds = pd.concat([g for g in gds if len(g)] or [pd.DataFrame(
        columns=['io', 'xfer', 'threads', 'io_size', 'gib_s', 'lat_us',
                 'run'])], ignore_index=True)
    gds = gds[gds.io == 'READ'].reset_index(drop=True)
    shared = None
    if 'fio-shared' not in skipped and text('fio-shared').strip():
        try:
            shared = parse_fio(text('fio-shared'))
        except (ValueError, KeyError, IndexError) as e:
            skipped['fio-shared'] = f'unparsed fio output ({e!r})'
    return dict(numa=numa, gds=gds, shared_fs=shared, skipped=skipped)

#@save
def show_node_storage(log):
    """The node campaign's raw tools in a few lines: per NUMA node and
    direction the host-copy sum over the GPUs and its slowest and fastest
    GPU (GB/s), gdsio's read through GPUDirect against the bounce buffer
    (GiB/s, mean latency), the shared file system's read, and what did not
    run; one status line while the log is pending."""
    if isinstance(log, d2l.CampaignPending):
        print(d2l.hw_status_line(log))
        return
    node = log.get('node')
    if node is None:
        print('node-storage: no node entry in this log')
        return
    numa = node['numa']
    if len(numa):
        d2l.show_table(pd.DataFrame({
            'NUMA': numa.numa, 'copy': numa.direction,
            'sum GB/s': numa.sum_gbs,
            'GPU min': [min(g) for g in numa.gpu_gbs],
            'GPU max': [max(g) for g in numa.gpu_gbs]}), digits=1,
            width=79)
    for r in node['gds'].itertuples():
        print(f'gdsio read {r.xfer}: {r.gib_s:.2f} GiB/s, '
              f'{r.lat_us:.0f} us mean ({r.threads} threads, '
              f'{r.io_size >> 10} KiB)')
    if node['shared_fs']:
        f = node['shared_fs']
        print(f"shared file system: {f['bw_gbs']:.2f} GB/s read "
              f"(bs {f['bs'] >> 10} KiB, qd {f['qd']} x {f['jobs']})")
    for run, why in node['skipped'].items():
        print(f'not run: {run} ({why})')
```

```{.python .input #memory-tiers-lib-driver}
%%tab pytorch
#@save
def _storage_check(config):
    if not torch.cuda.is_available():
        raise RuntimeError('box-storage needs a CUDA GPU')
    if (os.environ.get('D2L_HW_CONFIG') or 'box') != config:
        raise ValueError(f'config {config!r} needs D2L_HW_CONFIG={config} '
                         '(tools/hw_regen.py --config)')
    d2l._hw_check_hardware('box-storage', config)  # t3: 8 x A100 40 GB

#@save
def _tiers_json(links, fio, obj, repeats=10):
    """tiers.json records (blueprint schema): measured tiers only. Host
    links: the plateau beta with its range over the large copies and
    alpha, `repeats` timings per point; drives: bandwidth of the best
    sequential read at depth, latency of one 4 KiB random read at a time
    (not queueing time); object store: one stream, time to the first
    byte."""
    n_proc = max(1, int(fio.attrs.get('n_proc', 1)))
    recs = []
    for (mode, d), r in links.iterrows():
        recs.append(dict(tier=f'{d}_{mode}', bw_gbs=r.beta / 1e9,
                         bw_ci95=None, bw_range=[r.beta_lo / 1e9,
                                                 r.beta_hi / 1e9],
                         latency_us=r.alpha * 1e6, latency_p99_us=None,
                         n_repeats=repeats * n_proc, tool='torch',
                         note='beta: median of the copies of 256 MiB and '
                              'more; alpha: fit_alpha_beta up to 1 MiB'))
    best, one = _fio_best(fio), _fio_latency(fio)
    recs.append(dict(tier='nvme_seq_read', bw_gbs=float(best.bw_gbs),
                     bw_ci95=None, latency_us=float(one.lat_mean_us),
                     latency_p99_us=float(one.lat_p99_us), n_repeats=n_proc,
                     tool='fio', note=f'bandwidth: bs {int(best.bs)}, qd '
                     f'{best.qd} x {best.jobs}; latency: 4 KiB random reads '
                     f'at qd 1; O_DIRECT, RAID 1 of {int(best.n_drives)}'))
    o = object_fit(obj)
    recs.append(dict(tier='object_store', bw_gbs=o['beta'] / 1e9,
                     bw_ci95=None, latency_us=o['first_s'] * 1e6,
                     latency_p99_us=None,
                     n_repeats=int((obj.stream == 'single').sum()),
                     tool='urllib range GET', note='public internet'))
    return recs

#@save
def regen_storage(config='box'):
    """Driver of box-storage: the memory-tiers page's calls on the full
    configuration, the measured tiers (entry and tiers.json), and a
    BenchLog record per measured point; a campaign configuration adds its
    tables first and its raw tool outputs in the first process."""
    _storage_check(config)
    node = _storage_config(config)
    folder = d2l._hw_regen_dir('box-storage')
    os.makedirs(folder, exist_ok=True)
    with d2l.BenchLog(os.path.join(folder, 'benchlog.jsonl'), 'torch',
                      d2l._HW_TIERS[config]) as log:
        h2d = hw_h2d_sweep(sizes=2**np.arange(12, 31),
                           modes=('pinned', 'pinned-2M', 'pageable'),
                           directions=('h2d', 'd2h'))
        agg = hw_h2d_concurrent(config)
        dram = hw_host_mem_bench(threads=(8, 16, 32))
        fio = hw_fio_sweep(config)
        obj = hw_object_store(config)
        s_adam = hw_cpu_adam_bench(threads=8)
        run = hw_offload_run(config)
        read = hw_shard_read(d2l.fwedu_shards('100m'), tokens=2**26)
        links = fit_h2d(h2d, alpha_below=2**20, plateau_from=2**28)
        measured = tier_measurements(links, agg, dram, fio, obj,
                                     gpu_tiers=False)
        d2l._hw_result('box-storage', lambda: measured, {}, entry='tiers')
        with open(os.path.join(folder, 'tiers.json'), 'w') as f:
            json.dump(_tiers_json(links, fio, obj), f, indent=1)
        for cmd, df in (('hw_h2d_bench', h2d), ('concurrent copies', agg),
                        ('fio', fio), ('range GET', obj),
                        ('offloaded step', run)):
            for rec in df.to_dict('records'):
                log.record(cmd, {k: rec[k] for k in (
                    'mode', 'direction', 'bytes', 'group', 'rw', 'bs', 'qd',
                    'jobs', 'stream', 'tokens', 'arm') if k in rec}, rec)
        for cmd, rec in (('stream kernels', dram), ('cpu adamw',
                                                dict(s_adam=s_adam)),
                         ('shard read', read)):
            log.record(cmd, {}, rec)
    proc = os.environ.get('D2L_HW_PROC')
    if node is not None and proc in (None, '0'):  # the run's top folder
        _node_storage_raw(node['raw'], os.path.dirname(folder) if proc
                          else folder)

#@save
def regen_storage_prepare(folder, n):
    """Before tools/hw_regen.py combines processes proc0..proc{n-1}: the
    entry 'spread' in every process folder (identical, so the combination
    keeps it), the relative spread (max - min) / median between the
    processes of the CPU AdamW time and of host DRAM's read, copy and
    triad (and the triad at each thread count): the noise their live
    checks compare against, which a dict or a number cannot carry."""
    def parts(entry):
        return [d2l._hw_read(os.path.join(folder, f'proc{i}',
                                          d2l._hw_entry_file(entry)))
                for i in range(n)]
    rel = lambda xs: float(np.ptp(xs) / np.abs(np.median(xs)))
    dram, adam = parts('dram'), parts('cpu-adam')
    rs = [r for r, _ in dram]
    spread = dict(
        dram={k: rel([r[k] for r in rs]) for k in ('read', 'copy', 'triad')},
        dram_by_threads={k: rel([r['by_threads'][k]['triad'] for r in rs])
                         for k in rs[0]['by_threads']},
        **{'cpu-adam': rel([r for r, _ in adam])})
    for i, (_, meta) in enumerate(dram):
        d2l._hw_write(os.path.join(folder, f'proc{i}',
                                   d2l._hw_entry_file('spread')),
                      spread, dict(meta, entry='spread', config={}))

#@save
def regen_storage_finish(folder):
    """After tools/hw_regen.py combined the processes: a campaign run's raw
    tool outputs (folder/raw, written by _node_storage_raw) parsed into the
    entry node.json.gz, its meta the tiers entry's; nothing for the box."""
    raw = os.path.join(folder, 'raw')
    if not os.path.exists(os.path.join(raw, 'skipped.json')):
        return None
    _, meta = d2l._hw_read(os.path.join(folder, 'tiers.json.gz'))
    entry = _node_storage_entry(raw)
    d2l._hw_write(os.path.join(folder, 'node.json.gz'), entry,
                  dict(meta, entry='node', config=_HW_NODE_STORAGE[
                      meta['run']]['raw']))
    return entry
```
