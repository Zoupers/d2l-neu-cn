# 能量、功率与成本（Energy, Power and Cost）
:label:`sec_lm_energy_cost`

本章每一节都以一个时间结束：一次解码步的毫秒、一条消息的微秒、一次全归约的秒。没有人按毫秒开账单。一次训练运行以一张发票或一块已经转过的电表结束，服务一个模型的人也必须在决定向词元收多少钱之前，知道一百万个词元要花多少。那么一个词元以焦耳和以美元计要花多少，芯片上的什么决定这两个数字？

换算是一次除法，并且是同一道除法做两遍。一块芯片每秒抽取若干焦耳，每小时花费若干美元，无论它有没有有用的事可做，两者都发生。在同一秒或同一小时里，它产出若干词元。因此一个词元的能量是芯片的功率除以它的词元速率，一个词元的价格是一个芯片小时的价格除以那一小时的词元。芯片按小时付钱，按词元使用。

考虑一张回答单个用户的卡。在 :numref:`sec_lm_workload_hardware` 里，这样一张卡为每一个词元读它的全部权重，并让它的算术单元几乎闲着。十六位用户本可以共享那些读取中的每一次。芯片的任何东西都不会改变，每一个词元都会花费它当时所花的一小部分。因此芯片有多忙，在芯片的选择、它的时钟或它的价格之前，就决定了一个词元的成本。

两个分子也需要研究。:numref:`subsec_hw-energy` 数过每次运算和每字节的皮焦耳。这里我们测量一整张卡的瓦数，发现它们取决于它的时钟，并问功率上限和更低的时钟对训练和解码做什么。然后我们测量一个词元的焦耳，最后计算它的价格，以及高于哪一个利用率时，拥有一块芯片比租用一块更便宜。

```{.python .input #energy-cost-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #energy-cost-extras}
%%tab pytorch
import collections
import pandas as pd
```

## 一块芯片的功率（The Power of a Chip）
:label:`subsec_lm_hw_power`

一块芯片把瓦花在什么上？一部分无论是否计算什么都被抽取：晶体管漏电，内存保持它的内容，风扇转动。这是*静态*功率 $P_s$。我们将把它当作常数，这是一种简化，因为漏电本身随电压下降。另一部分是*动态*的。每当一个门开关，与供电电压 $V$ 成正比的电荷穿过那个电压，这花费与 $V^2$ 成正比的能量，并且门以时钟 $f$ 的速率开关。因此动态功率与 $V^2 f$ 成正比。（一块板的电压调节器损失穿过它们的东西的一份，这加到两部分上。）

电压和时钟并不独立。电路在更高电压下开关得更快，作为一阶近似，它能维持的最高时钟与它的电压成正比。因此降低时钟的芯片也可能降低它的电压，这称为*动态电压与频率缩放*（dynamic voltage and frequency scaling）。若电压跟随时钟，动态功率按时钟的立方增长，芯片的功率是

$$
P(f) \;=\; P_s + k f^3
$$
:eqlabel:`eq_lm_hw_power_model`

常数 $k$ 以每 GHz 立方的瓦计。立方是一块芯片最后几百兆赫兹要花那么多瓦的原因。关于字母的一句话：在本节里 $P$ 是以瓦计的功率，正如物理和我们的输出所写，本章其余部分称为 $P$ 的峰值 FLOP 速率写成 $P_\textrm{peak}$。
<!-- Figure slot: fig_lm_hw_power_model: static plus cubic dynamic power against the clock, the power limit as a horizontal line, and the work per joule with its maximum at f* -->

规格表不写一块芯片抽取什么。它写一个*热设计功耗*（thermal design power, TDP），冷却必须能够带走的热，板用一个功率限制器强制一项极限，当负载会超过它时降低时钟和电压。我们的测量在这台机器上跑，本章这样称呼构建本书的那台带四张 RTX 4090 卡的 PCIe 服务器（:numref:`fig_pcie_topology`）。在它的卡上，极限是一项设置：默认 450 W，可在 150 到 510 W 之间移动（:numref:`subsec_lm_hw_measure`）。一张卡在给定负载下抽取什么，是测量的问题。

卡经 NVML 报告它自己的功率，那是 `nvidia-smi` 背后的库。在这一代卡上，读数 `power.draw` 是过去一秒的平均，因此我们让每一项工作负载在窗口开始之前跑两秒，然后每秒采样十次、持续十秒。连同功率，我们记录流式多处理器（SM）的时钟，即执行计算核的那些单元（:numref:`subsec_hw-gpu`），以及卡降低它的原因，若有的话。正如前面各节，表展示这台机器上的一次记录运行，输出的最后一行是你的 GPU 上的现场核对，我们不从中得出结论。

我们看三种负载。第一种里，一个进程打开了 CUDA 上下文并且什么也不计算。第二种里，Qwen3-0.6B 在 512 个词元的缓存上为一位用户解码。第三种是两个各有 8,192 行和列的 bf16 矩阵的乘积，那是在 :numref:`sec_lm_accelerator_design` 里达到规格表峰值 97% 的那一项大运算。在你读输出之前，先猜一猜：一张卡在服务一位用户时，坐在它的极限之下多远？

```{.python .input #energy-cost-idle-and-peak}
%%tab pytorch
prof = d2l.power_profile(workloads=('idle', 'decode-b1', 'matmul-8192'),
                         seconds=10)
w = prof.set_index('workload')  # mean board power (W), median SM clock
peak, light = w.loc['matmul-8192'], w.loc['decode-b1']
assert peak.power_w > 0.9 * prof.attrs['power_limit_w']  # E1: at the limit
assert peak.thr_SW_power_cap >= 0.5  # E1: the power limiter acted
assert peak.sm_mhz < light.sm_mhz  # E1: clocked below the light load
assert light.power_w < 0.6 * peak.power_w  # E1: decode draws far less
```

上下文打开、无事可做时，卡抽取 64 W。为一位用户解码时它抽取 193 W，不到它极限的一半。只有矩阵乘积到达极限，450 里的 448 W，是空闲抽取的七倍。TDP 是一项极限，对抽取说得很少，从它算出的电费对除最重以外的每一种负载都偏高。

最后两列显示限制器在工作。乘积期间卡报告 “SW power cap”，驱动程序给它降低时钟的原因所起的名字，并且它跑在 2,505 MHz。在轻的解码负载下它保持 2,760 MHz。限制器于是从本可以使用它们的那一种负载拿走 255 MHz。:numref:`sec_lm_accelerator_design` 警告过，没有时钟和功率的速率是半次测量。原因是在重负载下，功率极限选择时钟。

### 能量最优时钟（The Energy-Optimal Clock）
:label:`subsec_lm_hw_dvfs`

限制器降低时钟，好让卡留在一项极限以内。我们可以问一个它不问的问题：在哪一个时钟上，一块芯片每焦耳做最多的工作？

让我们从最简单的情形开始，一个计算受限的计算核，于是它的速率与时钟成正比。它每单位工作所花的能量于是与

$$
\frac{P(f)}{f} \;=\; \frac{P_s}{f} + k f^2 .
$$

成正比。两项朝相反方向拉。静态功率在工作所花的全部时间里被抽取，因此它在每一次运算里的份额随时钟升高而缩小，这是催促的理由。每一次运算的动态能量按时钟的平方增长，这是耐心的理由。令导数 $-P_s / f^2 + 2 k f$ 为零，给出能量最少的时钟，

$$
f^* \;=\; \left(\frac{P_s}{2k}\right)^{1/3},
\qquad P(f^*) \;=\; \tfrac{3}{2}\, P_s .
$$
:eqlabel:`eq_lm_hw_f_star`

在能量最优时钟上，动态功率是静态功率的一半。静态抽取大的芯片应当跑得快，什么也不漏的芯片应当爬行。

一个数值情形显示所涉及的尺寸。它的数字是为此编造的，不属于任何卡。假定一块芯片抽取 80 W 的静态功率，并在它 1.4 GHz 的最高时钟上总共抽取 300 W。那么 $k = 220 / 1.4^3 = 80$ W/GHz$^3$，并且 $f^* = (80 / 160)^{1/3} = 0.79$ GHz，那里芯片抽取 120 W。它以最高速率的 57%、功率的 40% 工作，这是每焦耳工作的 1.4 倍。可以等待的作业节省几乎 30% 的能量。

不是计算受限的一步改变这个论证。若单是内存带宽约束一步，它的持续时间将完全不依赖 SM 的时钟，每一次降低那个时钟都会节省能量而不花费时间，直到时钟本身成为瓶颈。真实的步落在两个极端之间，下面我们将看见我们的两步落在哪里。

要检验 :eqref:`eq_lm_hw_power_model`，我们需要一个计算核在若干时钟上的功率。`dvfs_fit` 取这样一次扫描。模型对它的两个未知量 $P_s$ 和 $k$ 是线性的，回归量是 1 和 $f^3$，因此拟合是普通最小二乘。函数还返回拟合将被对照来评判的东西：每 FLOP 测得能量最少的时钟，以及测得功率曲线变陡的时钟，若有的话。

```{.python .input #energy-cost-dvfs-fit-def}
%%tab pytorch
#@save
DVFSFit = collections.namedtuple('DVFSFit', [
    'P_s', 'k', 'f_star', 'f_min', 'f_knee', 'knee_x', 'step', 'edge',
    'locks', 'clocks', 'power', 'rate', 'left_out', 'spread', 'source',
    'a100'])

def dvfs_fit(log):  #@save
    """Fit P(f) = P_s + k f^3 (f in GHz: the clock each window ran at, one
    point per clock) by least squares to the locked-clock windows of the
    compute-bound workload; f* = (P_s / (2k))^(1/3) maximizes the work
    per joule. Locks whose rate says they ran at another clock than the
    one reported are left out (left_out: lock -> clock as run). f_min is
    the lock of least energy per unit of work, f_knee where the power
    curve steepens (knee_x: by how much), step the sweep's largest step,
    edge whether f_min is the lowest lock, spread the largest relative
    spread of a window's power across processes (NaN: one run)."""
    s = log[(log.kind == 'clock') & log.workload.str.startswith('matmul')]
    s = s.sort_values('setting')
    lock = s.setting.to_numpy() / 1e3
    i = int(np.argmin(s.power_w.to_numpy() / s.rate.to_numpy()))  # J/FLOP
    left_out = d2l._misreported_locks(s)  # {lock: clock its rate implies}
    s = s[~np.isin(s.setting.to_numpy() / 1e3, list(left_out))]
    f, P = d2l._clock_points(s)  # one point per clock as run: GHz, W
    A = np.stack([np.ones_like(f), f**3], axis=1)  # P is linear in 1, f^3
    (P_s, k), *_ = np.linalg.lstsq(A, P, rcond=None)
    spread = (log.attrs.get('spread') or {}).get('power_w')
    spread = (np.nanmax(np.asarray(spread, float)[s.index]) if spread
              else 0.0 if log.attrs.get('n_proc', 1) > 1 else math.nan)
    return DVFSFit(P_s, k, (P_s / (2 * k)) ** (1 / 3), lock[i],
                   *d2l._power_knee(f, P),
                   np.diff(lock).max() if len(lock) > 1 else math.nan,
                   i == 0, s.setting.to_numpy() / 1e3,
                   s.sm_mhz.to_numpy() / 1e3, s.power_w.to_numpy(),
                   s.rate.to_numpy(), left_out, spread,
                   log.attrs.get('source', ''), log.attrs.get('a100'))
```

把时钟固定意味着锁定它：`nvidia-smi -lgc f,f` 把卡可以选择的最低和最高时钟设成同一个值。命令需要管理员权限，被锁定的时钟一直锁定直到有人重置它，因此本书没有单元格锁定一个。下面的单元格读这台机器一张卡的一次记录扫描。它有从 600 到 3,000 MHz、步长 300 MHz 的九次锁定，每一次锁定上矩阵乘积的一个 10 秒窗口，在三个进程里重复。预期每 FLOP 能量有单一的最小值，正如所推，并看它落在卡平常时钟之下多远。

```{.python .input #energy-cost-dvfs}
%%tab pytorch
sweep = d2l.hw_clock_sweep_log()  # committed: a notebook never locks clocks
fit = d2l.dvfs_fit(sweep)
d2l.plot_dvfs(fit)
near = abs(fit.f_star - fit.f_min) <= fit.step  # within one sweep step
knee = abs(fit.f_knee - fit.f_min) < fit.step / 2  # least energy at the knee
assert near or knee or (fit.edge and fit.f_star <= fit.f_min + fit.step)  # E4
```

拟合返回 168 W 的静态功率和 $k = 16.2$ W/GHz$^3$，因此 $f^* = 1.73$ GHz，那里模型抽取 252 W。测量不同意。每 FLOP 最少能量在 2.10 GHz 的锁定上，比 $f^*$ 高出扫描的一步以上。模型错过了，图显示如何错过。到 2.1 GHz，测得功率（圆点）沿一条直线上升。高于那个时钟它上升得陡 1.8 倍，我们把这个弯称为功率曲线的*拐点*（knee）。必须穿过两部分的立方，落在最低点之上、中间那些点之下，并把它的最优（虚线）放在数据仍然是直的地方。

立方律建立在一个大胆的假定上：电压一路向下跟随时钟。没有电路允许这一点。低于某个电压，电路停止工作，电压已经到达这个底的芯片只能降低它的时钟。它的动态功率于是与 $f$ 成正比，它的总功率是带两个常数 $P_0$ 和 $a$ 的 $P_0 + a f$，它每单位工作的能量，与 $P_0 / f + a$ 成正比，随时钟的每一次升高而下降。在电压底上，更快更高效。这一点一直成立到电压必须升高的那个时钟，那里立方开始起作用，每单位工作的能量转向上升。最小值坐在两种体制之间的拐点上。我们的功率曲线有这个形状，它的最少能量在它的拐点上，正如输出的第三行所说。然而我们没有测量电压。电压底是一种与功率曲线一致的读法，仅此而已。

同样的形状解释了一个本应让我们不安的数字。拟合把静态功率放在 168 W，空闲的卡抽取 64 W。这 168 W 是立方在时钟为零处的值，那里什么也没有被测量。立方在低时钟处几乎是平的，因此它到达那里时大约是最低几次锁定的功率，而穿过较低点的一条直线继续下降，结束在远低于那里。拟合的 $P_s$ 是加载的卡的一个参数：它持有卡在乘积下所抽取的、不按时钟立方增长的任何东西。它不是对静止的卡的测量。

输出的两行关乎仪器。2.70 和 3.00 GHz 的锁定都跑在 2.56 GHz，因为乘积在到达任一时钟之前就到达功率极限。锁定是一个上界，功率极限可以压过它。并且在最低锁定上，卡报告 600 MHz，而乘积的速率是大约 0.74 GHz 的速率，因此拟合把这次锁定排除在外。报告的时钟也是一次测量，在它与算术不一致的地方，我们相信算术。

利害有多大？图里的方块给出测得的每焦耳工作。在 2.10 GHz 的锁定上，卡每焦耳做的工作比扫描顶端几乎多五分之一，速率大约是五分之四，并且从 1.5 到 2.4 GHz 曲线几乎是平的。上面编造的芯片赢了 40%。这张卡跑得离它的最优近得多，它的最优很宽。精确的时钟几乎不要紧。要紧的是知道一种负载跑在拐点的哪一侧。

输出的最后一行说这次扫描尚未在数据中心卡上跑过（C-T2 是那次计划运行的代码，在一张 40 GB 的 A100 PCIe 卡上）。我们对曲线的读法说出在那里该找什么，并且它可以失败。若电压底落在 A100 的扫描以内，它的功率曲线将像我们的那样弯曲，它每 FLOP 的最少能量将落在弯处，无论立方拟合把 $f^*$ 放在哪里。若它的电压全程跟随时钟，曲线将没有拐点，$f^*$ 将落在测得最小值的一步以内。最小值在别处的拐点会驳斥这种读法，一条光滑曲线、立方把最小值错过一步以上也会。那张卡上的扫描有从 360 到 1,410 MHz、相隔 150 MHz 的八次锁定。在它被跑过之前，本节没有任何东西是关于 A100 的陈述。
<!-- campaign: lm-hw-a100-clocksweep-v1 -->

扫描本身是一个短函数，我们展示它，因为它各步的次序就是方法：锁定、测量，并在 `finally` 子句里恢复默认时钟，无论中间发生了什么。被崩溃的脚本留下锁定的时钟，是给机器下一位用户的一份糟糕礼物。辅助函数 `hw_smi_card` 为一张卡包装 `nvidia-smi`，并在锁定之前检查那里没有其他用户的进程在跑。`_sweep_rows` 背后取窗口的辅助函数继续监视：若这样一个进程在时钟被锁定时出现，时钟立刻被重置，窗口稍后重新测量。在驱动程序拒绝锁定的地方，函数抛出 `PermissionError` 并且什么也不改。

```{.python .input #energy-cost-clock-sweep-def}
%%tab pytorch
def hw_clock_sweep(clocks, workloads, device=0):  #@save
    """Board power, clocks and work rate of each named workload with the SM
    clock locked at each of clocks (MHz) on visible GPU `device`; needs
    permission to lock clocks (sudo -n inside the regeneration)."""
    smi = d2l.hw_smi_card(device)  # nvidia-smi on that card, guarded
    if smi('-lgc', f'{clocks[0]},{clocks[0]}').refused:
        raise PermissionError('the driver refused to lock the SM clock')
    rows = []
    try:
        for f in clocks:
            smi('-lgc', f'{f},{f}')  # minimum = maximum: the clock is pinned
            rows += d2l._sweep_rows('clock', f, workloads, smi)
    finally:
        smi.restore('-rgc')  # back to the default clocks, or say it failed
    return pd.DataFrame(rows)
```

### 时钟锁定与功率上限（Clock Locks and Power Caps）
:label:`subsec_lm_hw_caps`

有两种办法让一张卡抽取更少。*时钟锁定*（clock lock）固定时钟，正如扫描里那样。*功率上限*（power cap）用 `nvidia-smi -pl` 降低功率极限，并把时钟的选择留给限制器。两者花费相同吗？扫描又跑了两项工作负载来弄清。一项是 :numref:`sec_lm_reference_model` 参考模型上 8,192 个词元的训练步，一个有 1.38 亿参数的解码器。另一项是我们在第一张表里遇见的、Qwen3-0.6B 为单个用户的解码步。

锁定应当对它们做什么？推导说单是内存带宽约束的一步不会注意时钟，解码步是我们的候选。然而它不是对权重的一次纯读取。读取 Qwen3-0.6B 的 1.2 GB 权重，以这张卡的复制速率大约 920 GB/s，要大约 1.3 ms（:numref:`sec_lm_workload_hardware`），并且这么小的模型的步主要由许多小计算核组成。因此我们不应当预期解码步忽略时钟。至多它可能比训练更少在意时钟。

第一张表从上到下列出锁定。对每一项工作负载，它给出一步的时间以及它相对默认时钟时间的比 “x”，连同一个噪声水平。与一相差少于噪声的比什么也不意味。

```{.python .input #energy-cost-clock-effect}
%%tab pytorch
effect = d2l.clock_effect(sweep, caps=False)  # against the default clocks
```

每一次降低的锁定都让两项工作负载变慢，并且几乎以同样的因子：2,700 MHz 上 1.02 和 1.03，2,100 MHz 上 1.17 和 1.19，900 MHz 上 2.1 和 2.0。（表的最后一行，600 MHz 的锁定，是卡误报的那一次。它跑在大约 740 MHz。）

两步都没有一路跟随时钟。在 900 MHz，任一负载默认所跑时钟的三分之一，两者都大约要两倍那么久而不是三倍。每一步的相当一部分在等 SM 以外的东西。

就解码步而言，它变慢得与训练步一样多，而不是更少。它在默认时钟上要 3.4 ms，因此它权重的读取不到它的五分之二，那一份并不把它区分开：两步显然含有大约同样份额的跟随时钟的工作。因此扫描没有单是内存带宽约束的一步，推导的那一半没有被它检验。批量为一的 Qwen3-8B 会是一次公平的检验，因为读取它的权重是它那一步的大部分。我们预期一次适度的锁定让它变慢得远少于让训练变慢，直到 SM 再也无法让内存忙碌的那个时钟以下，一道练习邀请可以锁定时钟的读者去核对。

第二张表在功率上限下重复比较，时钟留给卡。若上限只是一项极限，抽取少于上限的负载不应当注意到它。比相对表自己的第一行来取，即与上限一起测得的 450 W 默认极限，因为在扫描的两个会话之间，一种设置的步时间漂移了千分之几，多于解码步的噪声。

```{.python .input #energy-cost-cap-effect}
%%tab pytorch
caps = d2l.cap_effect(sweep)  # against the 450 W cap, run with the caps
floor = caps.attrs['decode_floor']  # lowest cap: decode within its noise
row = caps.set_index('cap W').loc[floor] if floor else None
assert floor is None or row['train x'] - 1 > row['train noise']  # E5
```

直到 225 W 的上限，解码步都不改变。它抽取大约 190 W，高于抽取的极限没有什么可限制。在 150 W 它变慢 6%。训练步在没有上限时抽取 357 W，在 375 W 不受触动，在 300 W 多花 4% 的时间，在 225 W 多花 21%，在 150 W 要两倍那么久。上限是一项极限，锁定是一项设置。上限只让到达它的工作负载变慢，而锁定让我们的两项都变慢。考虑一台夜里训练、白天服务的机器。2,100 MHz 的锁定和 225 W 的上限让它的训练步花费大约相同，多六分之一到五分之一的时间。锁定还让白天的解码步长五分之一，上限让它保持原样。

表也含有一个训练步的能量，若我们把功率乘以时间。在默认极限上，一步抽取 357 W、持续 160 ms，这是 57 J。在 300 W 它要 49 J，少七分之一，时间多 4%。在 225 W 它抽取 223 W、持续 194 ms，43 J：能量少四分之一，时间多五分之一。限制器在那里把卡保持在接近 1.9 GHz，靠近矩阵乘积所找到的拐点。在 150 W 一步要 48 J，多于 225 W，因为时钟已经落到拐点以下很远，静态功率被抽取两倍那么久。真实训练步的能量最小值在中间，正如矩阵乘积的那样。Zeus :cite:`You.Chung.Chowdhury.2023` 为整次训练作业测量这种能量对时间的权衡，并自动调功率极限，连同批量大小。

那么应当做什么？若约束是功率预算，给卡加上限。上限只触及到达它的负载：我们的卡为单个用户保持速度直到默认极限的一半，它的训练步为最初的 150 W 交出 4% 的速度。不过服务的卡并不总是这么轻的负载。预填充是计算受限的，大批量抽取的多于单个用户，因此两者都可能遇见单个用户从未感到的上限。

对能量，答案不那么整齐。上限在到达它的负载上节省能量，在其他负载上不节省，因为抽取少于上限的负载保持它的全部抽取。锁定降低每一种负载的抽取，包括轻的那些，它是否降低它们的能量，取决于抽取是否下降得比步变慢更快。对训练步它是这样，正如锁定表在功率和时间相乘之后所显示。对解码步表不能说，因为它不印那一步的功率，我们把问题留给可以锁定时钟的读者。

## 每词元的能量（Energy per Token）
:label:`subsec_lm_hw_energy_token`

现在我们做除法。一个词元的能量是一张卡在一个窗口上的平均功率 $\bar P$，除以它的词元速率 $T_\textrm{gpu}$，即卡每秒产出的词元：

$$
E_\textrm{tok} \;=\; \frac{\bar P}{T_\textrm{gpu}} .
$$
:eqlabel:`eq_lm_hw_energy_token`

实践中我们把功率轨迹在窗口上积分，并除以其中产出的词元，这正是下面的函数用梯形法则所做的。

```{.python .input #energy-cost-energy-per-token-def}
%%tab pytorch
def energy_per_token(power_trace, tokens):  #@save
    """Joules per token of a traced window: the trapezoid integral of the
    samples' power (W) over their times (s), divided by the tokens
    produced over the trace's span."""
    t = np.array([s['t'] for s in power_trace])
    P = np.array([s['power_w'] for s in power_trace])
    return float(np.sum((P[1:] + P[:-1]) / 2 * np.diff(t))) / tokens
```

每秒十个样本、每一个都是一秒平均的轨迹，招来一些怀疑。卡提供第二种意见。它保持一个它已经抽取的全部能量的计数器，以毫焦耳计，我们在每一个窗口的两端读这个计数器。下面的单元格断言两次测量一致。

### 一个解码词元的能量（Energy of a Decoded Token）

我们从解码开始，那里除法最有话说。回想 :numref:`sec_lm_workload_hardware` 的步模型。一步服务 $b$ 条序列，每条有 $L$ 个词元的上下文。它读一次权重的 $W$ 字节，并对每一条序列读 $L k_\textrm{KV}$ 字节的缓存，其中 $k_\textrm{KV}$ 是每个词元的缓存大小。当内存带宽 $\beta$ 约束这一步时，它持续 $(W + b L k_\textrm{KV}) / \beta$ 并产出 $b$ 个词元，于是

$$
E_\textrm{tok} \;=\; \frac{\bar P}{\beta}
\left(\frac{W}{b} + L k_\textrm{KV}\right).
$$
:eqlabel:`eq_lm_hw_decode_energy`

一个批量的序列共享对权重的一次读取，第一项按 $1/b$ 下降。每一条序列读它自己的缓存，第二项是没有批量能降低的底。两者在 $b = W / (L k_\textrm{KV})$ 处相等，我们称它为*交叉批量*（crossover batch）。（输出把它印成 knee。我们把那个词留给功率曲线的弯。）对 Qwen3-0.6B，权重 1.19 GB、每个词元缓存 114,688 字节，交叉批量在 512 个词元上下文时靠近 20 条序列，在 2,048 时靠近 5。

单元格测量这条曲线。它用随机权重跑 Qwen3-0.6B，随机权重占用 GPU 的时间与训练过的一样长（:numref:`sec_lm_workload_hardware`），批量从 1 到 128，两种上下文。每一个点是从 CUDA 图重放的五秒步窗口，因此计算核之间没有 Python 在跑。缺一个点：128 条各 2,048 个词元的序列在 24 GB 的卡上需要 30 GB 缓存。曲线在图的对数轴上应当是什么样子？公式是一个和，因此它的斜率处处在 $-1$ 和 0 之间：预期它在每一个交叉批量左边陡、右边浅。也预期功率的变化远小于速率。

```{.python .input #energy-cost-decode-energy}
%%tab pytorch
specs = d2l.chip_specs()
chip = specs.loc['RTX 4090']
cfg_06b = d2l.hw_config('Qwen/Qwen3-0.6B')
e = d2l.decode_energy(cfg_06b, batches=2**np.arange(0, 8), L=(512, 2048))
sm = d2l.ServingModel(cfg_06b, chip)
for L in (512, 2048):
    knee = sm.weight_bytes() / (L * sm.kv_bytes_per_token())  # W = b L k_KV
    s = d2l.decode_slopes(e[e.L == L], knee)
    print(f'L = {L:,}: knee at b = {knee:.0f}; d log(J/token) / d log b '
          f'{s.below:.2f} below, {s.above:.2f} above')
    assert s.below < s.above  # E2: the curve flattens past the knee
g = e[e.L == 512].set_index('b')
assert g.power_w[64] / g.power_w[1] < 2  # E2: power less than doubles
assert g.tokens_per_s[64] / g.tokens_per_s[1] > 10  # E2: tokens/s x10+
assert np.allclose(e.j_per_token_counter, e.j_per_token, rtol=0.05)
```

在 512 个词元的上下文，一个词元对单个用户要 0.67 J，在批量 64 要 0.036 J，十九分之一。词元速率上升 27 倍，功率从 190 升到 270 W，因子 1.4。本节所有结果里这一个最要紧，并且它与芯片的选择毫无关系。同一张卡、同一个模型、同样的设置，仅取决于多少用户共享一步，每词元焦耳相差一个数量级以上。为了尺度感，批量为一的一百万个词元要 0.67 MJ，足以把两升水从 20 °C 烧开。在批量 64，同样的一百万个词元把水加热四度。

斜率接近公式的那些。在交叉批量两侧的测得批量上平均，:eqref:`eq_lm_hw_decode_energy` 给出左边 $-0.7$ 到 $-0.8$、右边大约 $-0.2$ 的指数。我们在 512 个词元测到左边 $-0.84$、在 2,048 测到 $-0.82$，右边 $-0.32$ 和 $-0.22$。图里虚线标出两个交叉批量，点划线是功率。更长的上下文更早、并在更高的水平上变平，因为它的每一条序列读四倍的缓存。

水平是另一回事。在批量为一，公式解释测得的 0.67 J 的大约五分之二，因为这个小模型的步多于对它权重的一次读取，正如我们在锁定下所看见的。每步的固定代价，无论来源如何，像权重那样在批量里被分担，因此形状存活下来。也注意没有发生什么。曲线变平不是因为算术单元填满了。对这个小模型，那只可能在大约 60 个词元上下文以下发生（:numref:`sec_lm_workload_hardware` 的临界上下文），因此在我们的上下文，它的解码在任何批量都不会变成受算术约束。

### 一个训练词元的能量（Energy of a Training Token）

训练没有批量为一的问题。训练步被做成内存所允许的那么大，问题是它使用芯片峰值速率的哪一部分。设一个模型每个词元需要 $F_\textrm{tok}$ 次 FLOP，对 $N$ 个矩阵参数大约 $6N$，加上注意力的一项（:numref:`sec_scaling-laws`）。达到其峰值速率 $P_\textrm{peak}$ 的 MFU 份额的卡，即 :numref:`sec_lm_workload_hardware` 的*模型浮点运算利用率*，每秒训练 $\textrm{MFU} \cdot P_\textrm{peak} / F_\textrm{tok}$ 个词元，并且由 :eqref:`eq_lm_hw_energy_token`

$$
E_\textrm{tok} \;=\; \frac{\bar P\, F_\textrm{tok}}
{\textrm{MFU} \cdot P_\textrm{peak}} .
$$

对给定的模型和芯片，平均功率和 MFU 是一项作业所能改变的全部。

真实的训练步到达功率极限吗，正如矩阵乘积所做的，并且一步的大小改变一个词元的能量吗？单元格在一张卡上训练参考模型，用随机权重。它以 bf16 计算，并即时跑它的步，微批量为两条各 4,096 个词元的序列：一次每步一个微批量，即 8,192 个词元，一次四个，即 32,768。表里的 MFU 把因果注意力按一半计，并参照 165 TFLOP/s 的规格表峰值。上一章用完整的注意力项印出它的 MFU，因此两者不经换算不得比较。

```{.python .input #energy-cost-train-energy}
%%tab pytorch
R = d2l.r2_config('r2').arch
tr = d2l.train_energy(R, tokens_per_step=(8192, 32768), micro_batch=2)
assert np.allclose(tr.j_per_token_counter, tr.power_w / tr.tokens_per_s,
                   rtol=0.05)  # E3: the counter's J/token is W / (tokens/s)
```

两个问题的答案都是否。卡每秒训练大约 51,000 个词元，大约 365 W，这是每词元 7 mJ，无论步如何累加，MFU 为 0.36。这个模型的一百万个训练词元要 7 kJ，大约两瓦时。抽取远低于 450 W 的极限。真实的训练步不是一次大矩阵乘积，这一步从未遇见限制器，这就是为什么 375 W 的上限在上限表里什么也没有改变。能量计数器与轨迹一致到 0.1% 以内，因此读数的一秒平均在平稳窗口上无害。

把这些数字换算成每 FLOP 的焦耳是有教益的。在 365 W 和 165 TFLOP/s 的 0.36，整块板，包括内存和风扇，在每一次有用的 FLOP 上花费大约 6 pJ。极限上的矩阵乘积，448 W 对应 :numref:`sec_lm_accelerator_design` 测得的大约 160 TFLOP/s，大约是 3 pJ。:numref:`fig_energy_ladder` 的能量阶梯为 45 nm 工艺里的一次 fp32 乘法列出 3.7 pJ。一整块板现在在一次 FLOP 上花费的，大约是当时一个裸乘法器所花费的。训练步花费那一倍，因为它抽取五分之四的功率，却只交出略多于三分之一的 FLOP。

### 芯片以外的功率（Power beyond the Chip）

送到芯片的一瓦多于电表上的一瓦。冷却和功率变换拿走它们的一份，设施总功率对它计算设备功率的比称为它的*电能使用效率*（power usage effectiveness, PUE） :cite:`Barroso.Holzle.Ranganathan.2019`。下面我们的价格表假定 1.54，一项行业调查的平均，因此电费是计算设备的能量乘以大约一倍半。

第二种效应只在规模上存在。同步训练让一项作业的每一块芯片在同一时刻做同样的事。全部计算，然后全部等待一次集合通信（:numref:`sec_lm_collectives`），并且不时全部为一次检查点停下。等待的芯片抽取远少于计算的芯片：我们的卡在 64 和 448 W 之间移动。当数万块芯片一起移动时，整个站点的抽取按训练步的节奏摆动。关于 Llama 3 的报告把这一点列在它训练的运行困难之中 :cite:`Grattafiori.Dubey.Jauhri.ea.2024`。电力公司更不喜欢它，因为节奏可能落在电网设备敏感的频率上，并损坏它 :cite:`Choukse.Warrier.Heath.ea.2025`。每一种补救都放弃一些东西。软件可以用填充工作让等待的芯片忙碌，这浪费能量。可以告诉 GPU 在它的抽取下保持一个底，并且只逐渐改变它的抽取，这也浪费能量。机架里的储能可以吸收摆动，这需要硬件。

一种相关的浪费以*能量膨胀*（energy bloat）这个名字出现 :cite:`Chung.Gu.Jang.ea.2024`。一步持续得和它最慢的计算链一样久，那条链称为它的关键路径。流水线里早完成的阶段除了等待什么也不做，一项作业的其他芯片在其中一块拖后腿时也一样。这样的计算本可以在更低的时钟上跑并刚好及时到达，能量更少、时间没有损失。作为整台机器的一项设置表现如此糟糕的时钟锁定，在这里有它的用处，用在有松弛的那些计算上。

最后，排放是能量乘以供给它的电的碳强度。这种强度在地方之间相差五到十倍，即使在一个国家之内 :cite:`Patterson.Gonzalez.Le.ea.2021`，并且它也随小时变化。因此一项作业在哪里、何时运行，对它的排放可能比对它跑得多高效更要紧。

## 每词元的成本（Cost per Token）
:label:`subsec_lm_hw_cost`

一个词元的价格是同样的除法，分子里是美元，分子需要价格。价格是本书里最易腐烂的数字。因此我们把每一个美元数字留在正文之外、放进一张表，其中每一行要么是*报价*（quote），在某一天从一页读来，要么是*假定*（assumption），单元格印出每一行以天计的年龄。到你读到这里时，报价将已经过时。替换它们并再跑本节，因为公式不会变老。租赁市场如何运作在 :numref:`sec_cloud_instances` 描述，按供应商的价格快照在 :numref:`tab_cloud_prices`，购买机器时要考虑什么在 :numref:`sec_hardware_buyers`。

```{.python .input #energy-cost-prices}
%%tab pytorch
prices = d2l.hw_prices()
```

租金是括号里数字所属那些供应商的中位数。RTX 4090 的租金是一个市场的，消费级卡的所有者在上面按小时出租它们。五行是假定：像这台机器这样的四卡服务器的价格、在这样一台机器里和在数据中心里运营一块芯片的成本、PUE，以及一次购买被摊销的寿命，35,040 小时或四年。我们从一项假定得出的任何结论都以它为条件，我们每一次都这样说。

现在是除法。一个 GPU 秒花费 $c_s$ 美元，一个 GPU 小时的价格除以 3,600。在那一秒里，一块芯片训练 $\textrm{MFU} \cdot P_\textrm{peak} / F_\textrm{tok}$ 个词元，只要每一秒都推进模型。在大集群上不是每一秒都推进。检查点、重启以及故障之后被重复的工作拿走它们的一份，付费墙钟时间里推进模型的那一份称为*有效吞吐*（goodput）$g$。因此一百万个词元花费

$$
c_\textrm{train} \;=\; 10^6\, \frac{c_s\, F_\textrm{tok}}
{\textrm{MFU} \cdot g \cdot P_\textrm{peak}} .
$$
:eqlabel:`eq_lm_hw_cost_train`

服务不需要 FLOP 计数，因为 :numref:`sec_lm_workload_hardware` 直接测量了词元速率。设一张 GPU 在它的工作点每秒产出 $T_\textrm{gpu}$ 个词元，并设它在付费小时的 $u$ 份额里服务，它的*利用率*（utilization）。注意含义的改变：在 :numref:`subsec_lm_hw_frontier` 里 $u$ 是一位用户看见词元的速率，从这里起它是利用率，正如本节的代码和输出所写。那么

$$
c_\textrm{serve} \;=\; 10^6\, \frac{c_s}{T_\textrm{gpu}\, u} .
$$
:eqlabel:`eq_lm_hw_cost_serve`

MFU、$g$ 和 $u$ 各自测量所付代价里做了有用工作的一份：算术的、墙钟时间的、小时的。一个词元的价格与它们每一个成反比。

```{.python .input #energy-cost-cost-defs}
%%tab pytorch
#@save
def cost_per_mtok_train(price_gpu_h, flops_per_token, p_peak, mfu,
                        goodput=1.0):
    """Dollars per million training tokens: a GPU-second costs
    price_gpu_h / 3600 and trains mfu * goodput * p_peak / flops_per_token
    tokens."""
    return 1e6 * price_gpu_h / 3600 * flops_per_token / (
        mfu * goodput * p_peak)

def cost_per_mtok_serve(price_gpu_h, tps_per_gpu, utilization=1.0):  #@save
    """Dollars per million served tokens at tps_per_gpu tokens/s while the
    GPU serves a fraction utilization of the hours it is paid for."""
    return 1e6 * price_gpu_h / 3600 / (tps_per_gpu * utilization)
```

### 训练的成本（Cost of Training）

让我们用我们知道的算术核对 :eqref:`eq_lm_hw_cost_train`。:numref:`sec_scaling-laws` 把一次训练运行估计为 $6ND$ 次 FLOP，对有 $N$ 个参数和 $D$ 个词元的模型。取 $F_\textrm{tok} = 6N$、有效吞吐为一、价格为每 GPU 小时一个单位，公式数的是 GPU 小时。

```{.python .input #energy-cost-six-nd}
%%tab pytorch
N, D, P_h100 = 1e9, 1e12, specs.loc['H100 SXM'].p16_tflops * 1e12
gpu_h = d2l.cost_per_mtok_train(1.0, 6 * N, P_h100, 0.4) * D / 1e6  # $1/h
print(f'6 N D at N = 1e9, D = 1e12, MFU 0.4, H100: {gpu_h:,.0f} GPU-hours')
```

有十亿参数的模型，在一万亿个词元上以 0.4 的 MFU 训练，大约要一张 H100 的 4,200 小时，它被引述的 bf16 峰值是 989 TFLOP/s。那是一张卡半年，或一百张卡不到两天。先算 GPU 小时、再算美元是一个好习惯。小时从模型和芯片得出，美元从一个每月都变的价格得出。

下一张表把公式用到两个模型。每一块芯片以它租金的中位数进入，每一个 MFU 带着它的来源，有效吞吐是陈述的 0.9。先读来源列，再读美元列。
<!-- campaign: lm-mfu-table-v1 -->

```{.python .input #energy-cost-train-cost}
%%tab pytorch
g, g_source = d2l.training_goodput(stated=0.9)
mfu = d2l.training_mfu()
cfgs = {'reference': R, 'Qwen3-8B': d2l.hw_config('Qwen/Qwen3-8B')}
mfu['$/M tok'] = [d2l.cost_per_mtok_train(
    d2l.rent_per_hour(prices, r.chip),
    d2l.flops_per_token(cfgs[r.model], T=r.T, causal_half=True),
    specs.loc[r.chip].p16_tflops * 1e12, r.mfu, goodput=g)
    for r in mfu.itertuples()]
d2l.show_table(mfu.drop(columns='T'), digits={'mfu': 2}, width=79)
print(f'goodput g = {g:.2f} ({g_source})')
```

五行属于三类，它们不配得到同样的信任。第一行是测得的：这台机器四张卡上的参考模型，上一章运行的 MFU 换算到本节的约定。它的 0.43 高于上面单卡的 0.36。这并不意味四张卡比一张更高效，因为更多卡加上通信，没有什么让一张卡变快。两次运行在它们的步上不同：单卡即时跑它，微批量为二，而上一章的运行编译它的步，并用微批量为四，一张卡装得下的最大。我们没有把两个效应分开。这一对数所显示的是，一个 MFU 既属于一步的配置，也属于一个模型和一块芯片。

第二行无论什么价格都得不到，因为 Qwen3-8B 的训练状态装不进 24 GB 的卡。它 0.71 的 MFU 来自 :numref:`sec_lm_workload_hardware` 的截断模型，对两条序列的一步延伸到完整深度。（对一条序列的一步，那一节估计大约三分之二。更大的步每个词元花的时间略少。）0.71 是一个上界，因为单张卡在通信上什么也不花。这一行显示，若内存不成问题，消费级卡的算术会花费什么：大约是 H100 那一行所示的四分之一。这一行不是报价，因为那次运行不能发生。它告诉我们用数据中心芯片租到的是什么，即持有训练状态的内存，以及把它分到各芯片上的链路。单是它的算术可以更便宜地得到。

最后三行是有条件的。本书没有测量任何数据中心芯片，这些行的 MFU 是陈述的 0.4，大约是 Llama 3 的报告为它在 H100 上的训练所给的 :cite:`Grattafiori.Dubey.Jauhri.ea.2024`。在这项假定下，这些行里的一切都依赖它，租金最高的芯片每词元成本最低。从 A100 到 B200，租金大约增长三倍，峰值速率七倍，一个词元的成本落到不到一半。芯片应当按它们交出的 FLOP 的价格来比较，而不是按它们每小时的价格。B200 在同一模型上是否达到 A100 的 MFU 是另一回事，:numref:`sec_lm_networks` 给了一个怀疑的理由：更快的芯片让它自己的链路看起来更慢。

### 服务的成本（Cost of Serving）

对服务，我们取 :numref:`subsec_lm_hw_frontier` 为这台机器一张卡上、2,048 个词元上下文的 Qwen3-8B 所测前沿的三个点：批量 1、4 和 16。那里一百万个词元的成本是若干 GPU 秒，租金把它变成美元。卡以它的市场租金进入，利用率为一半，这是我们的假定。预填充另行计费，按提示的词元，从预填充一条 2,048 个词元提示的测得时间。预期批量对价格的作用，正如它对能量的作用。

```{.python .input #energy-cost-serve-cost}
%%tab pytorch
grid = d2l.hw_box_log('box-workloads', 'grid-box')
price, u = d2l.rent_per_hour(prices, 'RTX 4090'), 0.5  # u: busy half the time
points = d2l.frontier_points(grid, 'Qwen/Qwen3-8B', L=2048, batches=(1, 4, 16))
points['$/M tok'] = [d2l.cost_per_mtok_serve(price, T_gpu, u)
                     for T_gpu in points.gpu_tps]
d2l.show_table(points, digits={'user_tps': 0, 'gpu_tps': 0, '$/M tok': 2},
               headers={'user_tps': 'tok/s per user',
                        'gpu_tps': 'tok/s per GPU'}, width=79)
n, h = 2048, 0.5  # prompt tokens, prefix-cache hit rate
t_prefill = d2l.prefill_seconds(grid, 'Qwen/Qwen3-8B', n)
C_prefill = d2l.cost_per_mtok_serve(price, n / t_prefill, u)
print(f'prefill of {n:,}-token prompts: ${C_prefill:.3f} per M tokens, '
      f'${(1 - h) * C_prefill:.3f} at {h:.0%} cache hits')
```

从批量 1 到批量 16，一个生成词元的价格落到大约十二分之一，而每一位用户的流从每秒 52 个词元慢到 38，大约四分之一。（这些是测得点。:numref:`subsec_lm_hw_frontier` 的拟合线，在两端偏离它们几个百分点，把变慢放在五分之一。）这又是能量的结果，现在以美元计，建议也相同：在承诺的延迟所允许的范围内填满批量。在这张卡上，内存在延迟之前结束下降，因为 17 条这样的序列填满它的 24 GB（:numref:`sec_lm_workload_hardware`）。我们开篇的十六位用户几乎是它所能容纳的全部。

利用率进入得和批量一样直白。在付费小时的一半里服务的 GPU，把每一个词元的价格加倍，按白天峰值来定规模的机群在夜里大部分时间闲着。

最后一行给提示定价。一个提示词元的成本，在批量为一时不到一个生成词元的百分之一，在批量 16 时大约十五分之一，因为预填充是计算受限的，并在一次通过里把 2,048 个词元送过权重。这种不对称是供应商为输入词元和输出词元列出分开价格的一个原因。在缓存里找到的前缀根本不必预填充，因此持有每隔一条提示的前缀的缓存，单元格的命中率 `h`，去掉一半的预填充成本。我们在这里把加载缓存前缀算作不花成本。对在主机内存里等待的缓存，这几乎是真的：:numref:`subsec_lm_hw_kv_reuse` 发现它加载得比预填充跑得快十倍以上。

同样的除法给任何设计定价。:numref:`sec_lm_accelerator_design` 描述了把模型权重持有在自己 SRAM 里的芯片，铺在 $N_c$ 块芯片上，一个词元依次穿过它们，并为它们数了每词元 $N_c\, t_\textrm{stage}$ 个芯片秒。乘以一个芯片秒的价格，这就是一个词元的成本，只要 $N_c$ 块芯片每一块总有一个词元可做。一道练习算出空闲流水线要花多少。

### 自有与租用（Owning and Renting）

应当买这块芯片吗？自有的芯片在它寿命的每一个小时都花钱，用或不用：它的购买价格摊在寿命上，电表上的电，以及它的运营。每小时这是

$$
h_\textrm{own} \;=\; \frac{\textrm{purchase price}}{\textrm{life}}
\;+\; \textrm{power} \times \textrm{PUE} \times \textrm{electricity price}
\;+\; \textrm{operations} .
$$

租用的芯片在它被使用的每一个小时花费它的租金 $r$，否则什么也不花。若自有的芯片在它小时的 $u$ 份额里被使用，在它上面一小时工作花费 $h_\textrm{own} / u$。当这小于 $r$ 时，自有是更便宜的选择，那是在*盈亏平衡利用率*（break-even utilization）

$$
u^* \;=\; \frac{h_\textrm{own}}{r} .
$$
:eqlabel:`eq_lm_hw_break_even`

以上。

```{.python .input #energy-cost-owned-def}
%%tab pytorch
#@save
def owned_vs_rented(capex, life_h, power_kw, pue, elec_per_kwh, ops_per_h,
                    rent_per_h):
    """Owning costs h_own per hour, used or not (capex over its life, power
    at the wall, operations); renting costs rent_per_h per used hour. Owning
    is cheaper above the utilization u* = h_own / rent_per_h.
    owned_per_used_h is h_own, the cost of an owned hour of work at full
    use (h_own / u at utilization u)."""
    h_own = capex / life_h + power_kw * pue * elec_per_kwh + ops_per_h
    return dict(owned_per_used_h=h_own, u_star=h_own / rent_per_h)
```

单元格为两块芯片求 $u^*$ 的值。一块是这台机器的一张卡，按四卡服务器假定价格的四分之一，对照它的市场租金。另一块是一张 H100，按被引述的每 GPU 购买价格，那是一个宽范围的中点，对照它按需租金的中位数。计算故意简单，它的三处简化应当被点名。它在每一个小时都按额定功率收费，用或不用，尽管空闲的卡抽取它的一小部分，正如我们的第一张表所显示。它漏掉主机的功率，主机的处理器、内存和风扇抽取一台服务器功率的相当一部分，对 H100 还漏掉主机的价格。并且它既不知道转售价值，也不知道资本成本。

要看答案能被信任到多远，单元格把输入移动至多 30%。区间来自 10,000 次抽取，其中全部七个输入独立且均匀地变化。图因其形状被称为龙卷风图，一次移动一个输入，它的阴影条是假定。

```{.python .input #energy-cost-owned-rented}
%%tab pytorch
inputs = d2l.owned_inputs(prices, specs)  # the seven inputs per chip
for name, x in inputs.items():
    u_star = d2l.owned_vs_rented(**x)['u_star']
    lo, hi = d2l.u_star_interval(x, rel=0.3, draws=10_000, seed=0)
    print(f'{name}: u* = {u_star:.2f}, 90% of draws in {lo:.2f}-{hi:.2f}')
d2l.plot_tornado(inputs, rel=0.3)
```

按表的价格买来的 H100 在利用率 0.24 盈亏平衡，90% 的抽取在 0.17 和 0.37 之间。这台机器的一张卡在 0.69 盈亏平衡，它的区间从 0.48 到 1.05。大于一的值意味无论卡有多忙，自有从不划算。两个结果有一个原因。按我们的行，市场以大约自有一小时成本的一倍半出租 RTX 4090，按需供应商以大约四倍出租 H100。在市场租金上，消费级卡单为它的算术可能不值得自有，而在小时的五分之二以上忙碌的数据中心卡，若假定成立，自有比按需租用更便宜。

在两张图里租金都领先。这是公式的一项性质，对数据什么也不告诉我们：$u^*$ 与 $r$ 成反比，而其他每一个输入只移动 $h_\textrm{own}$ 里它自己的那一份。其余条的次序是数据。对这台机器的卡，电费的三个输入接着来，在购买之前。对 H100，寿命和购买价格接着来，电最后。消费级卡买起来便宜、喂起来贵，对数据中心卡则相反。

若干宽条是阴影的。四年的寿命，以及对这台机器，服务器的价格和在数据中心调查的 PUE，是假定，知道更好数值的读者应当使用它们。有一个输入从图里缺席，因为它是你的：利用率本身。在你买它之前，估计你的芯片一周会工作多少小时，然后不信任这个估计。我们大多数人对自己的利用率是乐观的。

成本计算器可能以两种方式出错。它可能除错了量，比如说每小时美元除以 FLOP，而本意是每秒 FLOP。或者它可能差一个不带单位的因子，这类计算器往往差 3,600 或一百万的因子，在小时或词元的换算里。单位检查抓住第一种错误，抓不住第二种。库在带单位的参数上把三个函数各跑一次，并印出结果。

```{.python .input #energy-cost-units}
%%tab pytorch
d2l.check_cost_units()
```

单位是公式所声称的那些：每词元美元，函数把它乘以一百万，每小时美元，以及 $u^*$ 的一个纯数。对不带单位的因子，更好的检验是一个可以手算核对的数，例如上面的 GPU 小时计数。

本节每一个数据中心芯片的美元数字，都站在我们没有测量的两个数字上：模型的工作被分到许多芯片上时所达到的 MFU，以及推进它的墙钟时间份额。在单张卡上，第一个在一分钟内被测量，第二个接近一。当数千块芯片必须在每一步上一致时，两者变成什么样，是 :numref:`chap_lm_parallelism` 的主题。

## 小结

一个词元的能量是芯片的功率除以它的词元速率，它的价格是一个芯片小时的价格除以那一小时的词元，因此芯片有多忙，在芯片的选择之前就设定两者。一张卡抽取什么取决于它的负载，在重负载下功率极限选择时钟。在我们的卡上，每 FLOP 最少能量落在功率曲线的拐点，而不是立方模型所放的地方。功率上限只让到达它的负载变慢，并且只在那些负载上节省能量，而时钟锁定让我们的两项负载都变慢，包括解码。组成批量最要紧：在批量 1 和 64 之间，一个解码词元的能量落到十九分之一。自有在利用率 $h_\textrm{own} / r$ 以上比租用更便宜，按我们带日期的行，对按需租金的 H100 这很低，对消费级卡这很高且不确定。每一个数据中心芯片的美元数字都建立在假定的 MFU 和假定的有效吞吐上。

## 练习

1. **SRAM 芯片的流水线。** :numref:`sec_lm_accelerator_design` 把一个模型铺在 $N_c$ 块只有 SRAM 的芯片上，一个词元依次穿过它们，并在每一块里花费时间 $t_\textrm{stage}$。设每一块芯片无论是否持有词元都抽取 $p$ 瓦，一个芯片秒花费 $c$ 美元。
    1. 单个用户时，任何时刻流水线里有一个词元。推出一个词元的能量和价格。
    1. 流水线满时每一块芯片持有一个词元。再推出两者。两种情形相差哪一个因子？
    1. Qwen3-8B 占用 90 块这样的芯片。设计需要多少条并发流，才能进入它最好每词元能量的两倍因子以内？把这与在 2,048 个词元上下文填满一张 RTX 4090 的 Qwen3-8B 的 17 条序列相比较。两种设计里哪一种更依赖忙碌？
   :exlabel:`ex_lm_hw_energy-sram`

1. **电对购买。**
    1. 推出电价，使一块芯片在其寿命里以额定功率抽取的能量，花费与芯片本身一样多。按电表计能量，也就是乘以 PUE。
    1. 从 `d2l.owned_inputs(prices, specs)` 返回的输入，为龙卷风图的两块芯片求这个价格。对它们之中的哪一块，价格表的电那一行落在它之上？把你的答案与两张图里条的次序联系起来。
    1. 计算在每一个小时都按额定功率收费。对这台机器一张终生为一位用户解码的卡，用本节第一张表的功率，再算一遍。它的盈亏平衡利用率如何改变？
   :exlabel:`ex_lm_hw_energy-lifetime`

1. **带线性项的幂律。**
    1. 设 $P(f) = P_s + a f + k f^3$。证明每单位计算受限工作能量最少的时钟仍是 :eqref:`eq_lm_hw_f_star` 的那个，并用文字说出为什么线性项不能移动它。
    1. 设电压在时钟 $f_v$ 以下恒定，于是那里 $P(f) = P_0 + a f$，并设功率在 $f_v$ 以上跟随 $P_s + k f^3$。在 $P_s$、$k$ 和 $f_v$ 的什么条件下，每单位工作的最少能量在 $f_v$？
    1. 一步花费不依赖时钟的时间 $t_m$，以及依赖时钟的时间 $w / f$。在 :eqref:`eq_lm_hw_power_model` 下写出它的能量，并证明它的能量最优时钟落在 $f^*$ 以下。当 $w \to 0$ 时最优去哪里，什么阻止真实芯片跟随它到那里？
   :exlabel:`ex_lm_hw_energy-linear-term`

1. [code] **你的卡在静止时和在极限上。** 用 `nvidia-smi --query-gpu=power.draw,clocks.sm,clocks_event_reasons.active --format=csv -lms 100`，每秒十次采样你的 GPU 的功率、SM 时钟和时钟事件原因，先在一个进程持有打开的 CUDA 上下文时，然后在它循环乘两个各有 8,192 行和列的 bf16 矩阵时。
    1. 把两种抽取与 `nvidia-smi -q -d POWER` 所报告的功率极限相比较。乘积到达极限吗，卡给出哪一个原因？
    1. 你的卡报告平均功率还是瞬时功率？在乘积的第一秒里，在 `power.draw` 旁边查询 `power.draw.instant` 来弄清。
    1. 把你的样本变成 `d2l.energy_per_token` 所期望的列表，计算乘积每 FLOP 的能量，并与我们卡的 3 pJ 相比较。
   :exlabel:`ex_lm_hw_energy-own-card`

1. **从两张表得到的能量。** 对锁定表和上限表的每一行，把训练步的功率乘以它的时间。
    1. 在哪一次锁定和哪一个上限上，一步的能量最少？两个最小值在它们的时钟和它们的能量上一致吗？
    1. 一项作业按小时租卡，并另外付电费。把一个训练步的成本写成租金、电价、PUE、功率和时间的函数。用价格表的行，225 W 的上限降低还是升高一步的成本？在每小时电费对租金的哪一个比上，答案改变？
    1. 对卡的所有者回答上一部分，对他来说无论卡工作与否，这一小时都已付过。
   :exlabel:`ex_lm_hw_energy-tables`

1. [code] **同步循环的功率摆动。** 写一个循环，交替 100 ms 的训练步和 100 ms 的睡眠，睡眠代表对集合通信的等待，并用 `-lms 10` 每秒采样功率 100 次。传感器更新可能比你采样它更少；报告你观察到的速率。
    1. `power.draw.instant` 里摆动的幅度是多少，一秒平均 `power.draw` 显示其中多少？
    1. 用一次结果被丢掉的矩阵乘积填满睡眠。填充工作必须占据睡眠的哪一份，才能把摆动保持在 50 W 以下，它把每个训练词元的能量抬高多少？
    1. 一个站点同步跑 10,000 张这样的卡。对你的循环，带和不带填充工作，陈述站点的摆动。机架里的储能要知道关于这项作业的什么，才能改为吸收摆动？
   :exlabel:`ex_lm_hw_energy-swing`

1. **MFU、FLOP 与约定。**
    1. 证明当 MFU 和 $F_\textrm{tok}$ 用同样的 FLOP 计数来算时，$c_\textrm{train}$ 只经它的测得词元速率依赖模型。为什么 :eqref:`eq_lm_hw_cost_train` 到底要经过 MFU？
    1. 用完整注意力项算出的 MFU，与把因果注意力按一半计的 $F_\textrm{tok}$ 一起代入 :eqref:`eq_lm_hw_cost_train`。对本节的参考模型 `R`，计算带和不带 `causal_half=True` 的 `d2l.flops_per_token(R, T=R.T)`，并陈述成本错出的因子。
    1. 用手核对两个成本公式的单位。然后点名成本计算器里一种像 `d2l.check_cost_units()` 这样的单位检查抓不住的错误。
   :exlabel:`ex_lm_hw_energy-conventions`

1. **一次请求的价格。** 一次请求有 $n$ 个提示词元，其中份额 $q$ 在前缀缓存里被找到，并生成 $m$ 个词元。
    1. 从本节的服务表和预填充行，写出它在批量 $b$ 的价格。
    1. 在批量 16 且没有缓存时，在哪一个比 $n / m$ 上提示花费与回答一样多？命中率 0.9 对这个比做什么？
    1. 一个智能体在一次会话里发送 50 次请求，每一次以全部历史作为提示，并给出短回答。两种价格里哪一种主导它的账单，本节的哪一项措施最能降低账单？
   :exlabel:`ex_lm_hw_energy-request`

1. [code] **你自己的扫描。** 这道练习需要在一张没有别人使用的卡上锁定时钟的权利。
    1. 用工作负载 `'matmul-8192'`，在你的卡所支持的时钟上跑 `d2l.hw_clock_sweep`，用 `d2l.dvfs_fit` 拟合结果，并用 `d2l.plot_dvfs` 画它。你的卡的功率曲线有拐点吗，每 FLOP 最少能量在拐点还是在 $f^*$？
    1. 在三次锁定上，为权重装得进你的卡的最大模型，给一位用户的解码步计时，并记录它的功率。与矩阵乘积相比，它变慢多少？结果与我们对主要是读取权重的一步的预期一致吗？锁定降低一个解码词元的能量吗，这是高于这一步抽取的任何上限都做不到的？
    1. 从你的测量，为夜里训练、白天服务单个用户的卡选择一个功率上限，并说明理由。
   :exlabel:`ex_lm_hw_energy-sweep`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §22.8]{.kicker}

能量、功率与成本<br>**静态与动态功率 · 能量最优时钟 · 上限与锁定 · 每词元焦耳 · 每词元美元 · 自有或租用**
:::
:::

::: {.slide title="芯片按小时付钱，按词元使用"}
[问题]{.kicker}

到目前为止每一个结果都是一个时间，没有人按毫秒开账单。芯片无论有没有工作都抽取它的瓦、花费它的美元，因此一次除法给出一个词元的两种成本，利用率设定两者。

| 一个词元的成本 | 分子 | 分母 | 作业能改变什么 |
|---|---|---|---|
| 能量，J | 芯片的功率，W | 每秒词元 | 时钟、功率极限、批量、MFU |
| 价格 | 一个芯片小时的价格 | 每小时词元 | 批量、MFU、有效吞吐、利用率 |
:::

::: {.slide title="静态与动态功率"}
[一块芯片的功率]{.kicker}

- **静态功率 $P_s$：** 漏电、内存和风扇，无论是否计算什么都被抽取。这里当作常数。
- **动态功率：** 开关的门把与电压 $V$ 成正比的电荷穿过那个电压，以时钟 $f$ 的速率，因此它与 $V^2 f$ 成正比。
- **电压与频率缩放：** 更低的时钟允许更低的电压。若电压跟随时钟，功率按立方增长：

$$P(f) = P_s + k f^3$$

::: {.d2l-note .warn}
规格表的 TDP 是冷却预算和一项极限。当负载会超过它时，功率限制器降低时钟和电压。一种负载抽取什么必须被测量。
:::
:::

::: {.slide title="一张卡在静止、工作和极限上"}
[测得：10 s 窗口，功率以 10 Hz 读取]{.kicker}

打开的上下文、Qwen3-0.6B 为一位用户解码，以及两个 8,192 乘 8,192 矩阵的 bf16 乘积，在一张极限 450 W 的 RTX 4090 上。

@!energy-cost-idle-and-peak

::: {.d2l-note}
为一位用户解码抽取不到极限的一半。只有乘积到达它，那里限制器（“SW power cap”）把时钟保持在轻负载时钟之下 255 MHz：在重负载下功率极限选择时钟。
:::
:::

::: {.slide title="能量最优时钟"}
[对计算受限计算核的推导]{.kicker}

- **速率**与时钟成正比，因此每单位工作的能量与 $P(f) / f = P_s / f + k f^2$ 成正比。
- **静态份额** $P_s / f$ 随时钟升高而下降：更早完成的运算携带更少的静态功率。
- **动态份额** $k f^2$ 随时钟增长。

$$f^* = \left(\frac{P_s}{2k}\right)^{1/3}, \qquad P(f^*) = \tfrac{3}{2} P_s$$

::: {.d2l-note .rule}
在 $f^*$ 动态功率是静态功率的一半。编造的例子：静态 80 W、1.4 GHz 上 300 W，给出 $f^* = 0.79$ GHz 和每焦耳工作的 1.4 倍，速率为 57%。
:::
:::

::: {.slide title="一张卡上锁定时钟的扫描"}
[测得：从 600 到 3,000 MHz 的九次锁定，一次 bf16 矩阵乘积]{.kicker}

::: {.cols .vc}
::: {.col}
- **拟合：** $P_s = 168$ W、$k = 16.2$ W/GHz$^3$，因此 $f^* = 1.73$ GHz（虚线）。这个 $P_s$ 属于加载的卡：静止时它抽取 64 W。
- **测得：** 每 FLOP 最少能量（星）在 2.10 GHz 的锁定上，比 $f^*$ 高出一步以上。
- **形状：** 功率到 2.1 GHz 是一条直线，以上陡 1.8 倍。最小值坐在这个拐点上，每焦耳工作的曲线在它周围几乎是平的。
:::

::: {.col .fig}
@!energy-cost-dvfs[out=2]
:::
:::
:::

::: {.slide title="电压底把最小值放在拐点上"}
[对功率曲线的一种读法；电压没有被测量]{.kicker}

立方律假定电压一路向下跟随时钟。低于某个电压，电路停止工作，那时只有时钟可以下降。

| 体制 | 功率 | 每单位工作的能量 | 后果 |
|---|---|---|---|
| 电压在它的底 | $P_0 + a f$ | $P_0 / f + a$，随 $f$ 下降 | 更快更高效 |
| 电压随时钟升高 | $P_s + k f^3$ | $P_s / f + k f^2$，在 $f^*$ 以外上升 | 更慢更高效 |
| 两者之间的拐点 | 向上弯曲 | 最少 | 在这里跑计算受限的负载 |
:::

::: {.slide title="仪器也需要核对"}
[扫描印出了什么]{.kicker}

@!energy-cost-dvfs[out=1]

::: {.d2l-note .warn}
两次最高锁定跑在 2.56 GHz，因为功率极限压过锁定。在最低锁定上，卡报告 600 MHz，并以 0.74 GHz 的速率计算。在 A100 上扫描尚未跑过。我们预期它的最少能量在它功率曲线的拐点，或者，若曲线没有拐点，在 $f^*$ 的一步以内（那里 150 MHz）。
:::
:::

::: {.slide title="时钟锁定让训练和解码同样变慢" layout="code"}
[测得：步时间对照默认时钟]{.kicker}

1.38 亿参数参考模型的一个训练步，以及 Qwen3-0.6B 为一位用户的一个解码步，在每一次锁定上。

@!energy-cost-clock-effect

::: {.d2l-note}
在时钟的三分之一，两者都大约要两倍那么久。这个解码步是 3.4 ms，其中权重的读取大约 1.3 ms：它不是纯粹带宽受限的，扫描也没有这样的负载。对这样的负载，例如一位用户的 Qwen3-8B，我们预期一次适度的锁定花费少得多。
:::
:::

::: {.slide title="功率上限只让到达它的负载变慢"}
[测得：默认时钟上的上限，对照 450 W 那一行]{.kicker}

@!energy-cost-cap-effect

::: {.d2l-note .rule}
上限是一项极限，锁定是一项设置。为一位用户解码抽取大约 190 W，直到 225 W 的上限都不变。训练抽取 357 W，在 300 W 多花 4% 的时间，在 225 W 多花 21%。
:::
:::

::: {.slide title="上限下一个训练步的能量"}
[功率乘时间，来自上限表]{.kicker}

能量的最小值在中间。在 225 W，限制器把卡保持在接近 1.9 GHz，靠近拐点。对功率预算，给卡加上限。上限只在到达它的负载上节省能量。

| 上限 | 功率 | 步 | 每步能量 | 对照 450 W |
|---|---|---|---|---|
| 450 W（默认） | 357 W | 160 ms | 57 J | |
| 300 W | 297 W | 166 ms | 49 J | 少 14%，慢 4% |
| 225 W | 223 W | 194 ms | 43 J | 少 24%，慢 21% |
| 150 W | 151 W | 321 ms | 48 J | 少 15%，慢一倍 |
:::

::: {.slide title="每词元能量：功率除以词元速率"}
[定义与测量]{.kicker}

$$E_\textrm{tok} = \frac{\bar P}{T_\textrm{gpu}}$$

@-energy-cost-energy-per-token-def

::: {.d2l-note}
轨迹在一个窗口上被积分，并除以其中产出的词元。卡自己的能量计数器，在每一个窗口两端读取，是第二种意见：两者在一个训练步上一致到 0.1% 以内。
:::
:::

::: {.slide title="解码：一个批量共享对权重的一次读取"}
[一张 RTX 4090 上的 Qwen3-0.6B，512 和 2,048 个词元的上下文]{.kicker}

::: {.cols .vc}
::: {.col}
$$E_\textrm{tok} = \frac{\bar P}{\beta}\left(\frac{W}{b} + L k_\textrm{KV}\right)$$

- **共享项** $W / b$：权重每步读一次。
- **底** $L k_\textrm{KV}$：每一条序列读它自己的缓存。
- **交叉批量** $b = W / (L k_\textrm{KV})$，两项相等处：512 个词元时大约 20 条序列，2,048 时 5（虚线；输出里的 “knee”）。功率（点划线）上升得远少于速率。
:::

::: {.col .fig}
@!energy-cost-decode-energy[out=2]
:::
:::
:::

::: {.slide title="数字里的解码：焦耳的十九分之一"}
[测得]{.kicker}

@!energy-cost-decode-energy[out=1]

::: {.d2l-note}
从批量 1 到 64，速率上升 27 倍，功率 1.4 倍。批量为一的一百万个词元要 0.67 MJ，这烧开两升水；在批量 64 它们把水加热四度。同一张卡、同一个模型、同样的设置。
:::
:::

::: {.slide title="训练：MFU 0.36 时每词元 7 mJ"}
[参考模型，1.38 亿参数，一张卡上]{.kicker}

$$E_\textrm{tok} = \frac{\bar P\, F_\textrm{tok}}{\textrm{MFU} \cdot P_\textrm{peak}}$$

@!energy-cost-train-energy

::: {.d2l-note}
大约 365 W，远低于极限：真实的一步不是一次大乘积。板在每一次有用 FLOP 上花费大约 6 pJ，对照极限上矩阵乘积的大约 3 pJ。
:::
:::

::: {.slide title="芯片以外的功率"}
[从卡到楼]{.kicker}

| 效应 | 发生什么 | 后果或补救 |
|---|---|---|
| PUE | 冷却和功率变换在计算设备之上抽取 | 账单是它的能量乘以大约 1.5（假定 1.54） |
| 功率摆动 | 全部芯片计算，然后全部等待一次集合通信 | 填充工作、GPU 抽取的底、机架里的储能 |
| 能量膨胀 | 关键路径以外的计算早完成并等待 | 以更低时钟跑它们，时间没有损失 |
| 碳 | 能量乘以电网的碳强度 | 作业在哪里、何时运行要紧 |
:::

::: {.slide title="每百万词元的美元"}
[分子里带价格的同样除法]{.kicker}

- **一个 GPU 秒**花费 $c_s$，一个 GPU 小时的价格除以 3,600。
- **有效吞吐 $g$：** 付费墙钟时间里推进模型的那一份。
- **利用率 $u$：** 付费小时里 GPU 服务的那一份。

$$c_\textrm{train} = 10^6\, \frac{c_s\, F_\textrm{tok}}{\textrm{MFU} \cdot g \cdot P_\textrm{peak}}, \qquad c_\textrm{serve} = 10^6\, \frac{c_s}{T_\textrm{gpu}\, u}$$

::: {.d2l-note .rule}
MFU、$g$ 和 $u$ 各自测量所付代价里做了有用工作的一份：算术的、墙钟时间的、小时的。用 $F_\textrm{tok} = 6N$ 核对：十亿参数和一万亿词元、MFU 0.4，大约要 4,200 个 H100 小时。
:::
:::

::: {.slide title="带日期的价格表" layout="tall-output"}
[报价与假定，各自带以天计的年龄]{.kicker}

这张表以外不引述任何价格。替换各行并再跑。

@!energy-cost-prices
:::

::: {.slide title="训练成本以 MFU 和有效吞吐为条件"}
[从价格表算出]{.kicker}

@!energy-cost-train-cost

::: {.d2l-note .warn}
第 1 行是测得的，带编译的步（一张卡上的即时步达到 0.36）。第 2 行不能跑：Qwen3-8B 的状态装不进 24 GB。第 3 到 5 行假定 MFU 0.4；在它之下，租金最高的芯片每词元成本最低（租金 3 倍，峰值速率 7 倍）。
:::
:::

::: {.slide title="沿前沿的服务成本"}
[一张 RTX 4090 上的 Qwen3-8B，2,048 个词元上下文，利用率 0.5]{.kicker}

@!energy-cost-serve-cost

::: {.d2l-note}
从批量 1 到 16，一个生成词元花费十二分之一，每一条流变慢四分之一。一个提示词元在批量为一时花费不到一个生成词元的百分之一，缓存命中把它整个去掉。
:::
:::

::: {.slide title="自有或租用：盈亏平衡利用率"}
[输入移动 30%，一次一个]{.kicker}

::: {.cols .vc}
::: {.col}
$$u^* = \frac{h_\textrm{own}}{r}$$

- **$h_\textrm{own}$：** 购买除以寿命，加上电表上的电，加上运营，每小时，用或不用。
- **$r$：** 一个使用小时的租金。自有在 $u^*$ 以上更便宜。
- **租金领先**两张图，由构造如此。其他条的次序是数据。阴影条是假定。
:::

::: {.col .fig}
@!energy-cost-owned-rented[out=2]
:::
:::
:::

::: {.slide title="买起来便宜或跑起来便宜"}
[带 10,000 次抽取区间的盈亏平衡利用率]{.kicker}

@!energy-cost-owned-rented[out=1]

| | 这台机器的 RTX 4090 | H100 SXM |
|---|---|---|
| 租金对自有一小时的成本 | 大约 1.5（市场） | 大约 4（按需） |
| 租金之后最宽的条 | PUE、功率、电 | 寿命、购买价格 |
| 读法 | 买起来便宜、跑起来贵：自有可能从不划算 | 买起来贵、跑起来便宜：若五分之二的时间忙碌，自有划算 |
| 建立在 | 假定的服务器价格、PUE、寿命 | 假定的寿命、运营和 PUE |
:::

::: {.slide title="核对：时钟、焦耳与盈亏平衡"}
[核对]{.kicker}

1. 一块芯片在立方模型下抽取 100 W 的静态功率，并在 2 GHz 抽取 500 W。求 $f^*$、那里的功率，以及每焦耳工作的增益。
2. 一张卡在批量里每秒解码 5,000 个词元时抽取 250 W。一百万个词元要多少，以焦耳和以瓦时计？
3. 一个自有小时花费租金的四分之一。高于哪一个利用率自有更便宜，租金减半时它移到哪里？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** (1) $k = 400 / 8 = 50$ W/GHz$^3$，$f^* = 1$ GHz，150 W，以及
$(1/150) / (2/500) \approx 1.7$ 倍的每焦耳工作。
(2) 每词元 0.05 J：50 kJ，大约 14 Wh。
(3) $u^* = 0.25$，租金一半时 0.5。
:::
:::
:::

::: {.slide title="小结：一个词元要花多少"}
[要点]{.kicker}

| 问题 | 回答 | 数字 |
|---|---|---|
| 一张卡抽取什么？ | 在空闲和它的极限之间，按负载 | 64 W、193 W、450 W 里的 448 W |
| 每 FLOP 最少能量在哪里？ | 在我们的卡上，在功率曲线的拐点 | 2.10 GHz；立方说 1.73 GHz |
| 上限还是锁定？ | 上限只让到达它的负载变慢；锁定让我们的两项都变慢 | 解码直到 225 W 不变，训练慢 21% |
| 什么设定每个解码词元的焦耳？ | 批量 | 批量 1 时 0.67 J，批量 64 时 0.036 J |
| 什么设定每个训练词元的焦耳？ | 功率除以 MFU | MFU 0.36 时 7 mJ |
| 什么设定一个词元的价格？ | 芯片小时价格除以每小时词元 | 从批量 1 到 16 十二分之一 |
| 自有何时划算？ | 高于 $u^* = h_\textrm{own} / r$ | H100 为 0.24，RTX 4090 为 0.69 |
:::
