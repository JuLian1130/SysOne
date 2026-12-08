"""ANE + Metal 的零拷贝流水线：一层三段 ANE 计算 + GPU 快核，中间不落 host 内存。

两种宽度，故意分开：

- `bucket`：ANE program 的列数。Apple 的 program 对 S 有实测上限（4096，0.56 GB wired），
  所以编译产物按它铺，一层一层固定下来；
- `width`：GPU 侧缓冲（隐藏态 / `qg` / `kv`）的列数，等于这一轮要算的 token 总数。

`width == bucket` 时就是"一桶跑完"（1k/4k 的路径）；`width > bucket` 时 ANE 按桶分段算，
而 GPU 侧的注意力仍然一次看**整条** kv —— 16k 就是这么跑的（4 × 4096 桶，注意力看 16k 键）。
这不是优化，是能力：桶宽 4096 的 qg/kv 根本装不下第 2 段的尾巴要看的键。
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from ...domain.attention import AttentionRole
from ...errors import ConfigError, NotReadyError
from . import kernels
from .compile import AneLayer, SurfaceSet
from .geometry import Geometry, mude_geometry
from .longpass import LongPass
from .metal import LANE_LONG, LANE_SMALL, MetalBuffer, MetalRuntime
from .residency import Residency
from .runtime import AneRuntime, Surface
from .schedule import (
    NCH,
    Chain,
    Step,
    attention_steps,
    blocks,
    dead_tiles,
    gdn_steps,
    ring_columns,
    ring_slot,
)

EPS = 1e-6

# 一层的瓦片链数（旧引擎 `NCH = 2`，`e8_a3.py:109`）：再多就把每条链排得太短，等 `core` 时
# 没有别的链可喂。
CHAINS = NCH


def pool_slots(roles: Sequence[AttentionRole]) -> int:
    """表面池要几套：每条 `(层, 瓦片奇偶)` 链独占一套，一个 block 里同时最多这么多条。

    一条链独占一套是**必须**的，不是省事的：相邻两层的链现在真的同时在飞 —— 第 i 层还在读
    自己那套的 `proj_in` 时，第 i+1 层的 `norm` 已经在写它的 `proj_in`。旧的手写波前在面上
    是严格串行的（一层一列做完才递下一层），所以一套面够用；步骤图驱动按层交错，就必须分套。
    """
    return CHAINS * max(len(group) for group in blocks(roles))


def has_dedicated_full_slots(roles: Sequence[AttentionRole]) -> bool:
    """槽 `0..CHAINS-1` 能否专供全注意力层、其余槽专供线性层。

    条件：模型同时含全注意力与线性层，且所有不含全注意力层的块都严格短于最大块长
    （Qwen3.5 2B/4B 全系列第 0 块均为 3 层线性、其余含全注意力的块为 4 层）。满足时
    第 0 块在 `_run_block` 中偏移 1 个层位落入线性专用槽，于是全注意力槽的 `proj_out`
    只需 `qg_rows`、且全注意力与线性槽天然隔离、零跨队列 Metal hazard。
    """
    groups = blocks(roles)
    if not groups:
        return False
    has_full = any(role is AttentionRole.FULL for role in roles)
    has_linear = any(role is not AttentionRole.FULL for role in roles)
    if not (has_full and has_linear):
        return False
    max_len = max(len(group) for group in groups)
    return all(
        len(group) < max_len
        for group in groups
        if roles[group[0]] is not AttentionRole.FULL
    )


def layer_slots(roles: Sequence[AttentionRole], role: AttentionRole) -> tuple[int, ...]:
    """该角色层实际会使用的表面池槽位号，供 `AneLayer` 跳过用不到的槽位绑定。"""
    n_slots = pool_slots(roles)
    if not has_dedicated_full_slots(roles):
        return tuple(range(n_slots))
    if role is AttentionRole.FULL:
        return tuple(range(CHAINS))
    return tuple(range(CHAINS, n_slots))


def allocate_pool(
    runtime: AneRuntime,
    geometry: Geometry,
    roles: Sequence[AttentionRole],
    *,
    s: int,
) -> list[SurfaceSet]:
    """按块角色布局分配压缩表面池：

    - 每套 `SurfaceSet` 内 `proj_in` 与 `out_out` 别名共用同一张 `hidden × s` 面；
    - 具备全注意力专用槽时：前 `CHAINS` 槽的 `proj_out` 只按 `qg_rows` 分配（各槽独立，
      避免 `LANE_LONG` 上 `gather_q` 争用）；线性槽在层位数 ≥ 3 时按 `(pos + par) % n`
      交错共享 `n` 张 `cout_gdn` 面（同层双链与相邻层同奇偶均错开，零等待增量）。
    - 共享的 `proj_out` 由首次引用它的 `SurfaceSet` 持有释放权，调用方照旧逐套 `free()` 即可。
    """
    n_slots = pool_slots(roles)
    if not has_dedicated_full_slots(roles):
        cout = max(geometry.cout_full, geometry.cout_gdn)
        sets: list[SurfaceSet] = []
        try:
            for _ in range(n_slots):
                sets.append(SurfaceSet(
                    runtime, hidden=geometry.hid, core_out=geometry.core_out, cout=cout, s=s,
                ))
        except BaseException:
            for st in sets:
                st.free()
            raise
        return sets

    gdn_positions = (n_slots - CHAINS) // CHAINS
    share_gdn = gdn_positions >= 3
    gdn_shared: list[Surface] = []
    claimed: set[int] = set()
    sets = []
    try:
        if share_gdn:
            gdn_shared = [runtime.surface(geometry.cout_gdn * s * 2) for _ in range(gdn_positions)]
        for slot in range(n_slots):
            if slot < CHAINS:
                sets.append(SurfaceSet(
                    runtime, hidden=geometry.hid, core_out=geometry.core_out,
                    cout=geometry.qg_rows, s=s,
                ))
            elif share_gdn:
                pos = (slot - CHAINS) // CHAINS
                par = (slot - CHAINS) % CHAINS
                idx = (pos + par) % gdn_positions
                surf = gdn_shared[idx]
                own = idx not in claimed
                claimed.add(idx)
                sets.append(SurfaceSet(
                    runtime, hidden=geometry.hid, core_out=geometry.core_out,
                    cout=geometry.cout_gdn, s=s, proj_out=surf, own_proj_out=own,
                ))
            else:
                sets.append(SurfaceSet(
                    runtime, hidden=geometry.hid, core_out=geometry.core_out,
                    cout=geometry.cout_gdn, s=s,
                ))
    except BaseException:
        for st in sets:
            st.free()
        for surf in gdn_shared:
            surf.free()
        raise
    return sets


@dataclass
class LayerBuffers:
    """一层的 ANE 面（按槽位）与 GPU 侧的权重表。

    `surfaces` 是**整个表面池**的 wrap 视图：入口是 ANE 槽位（= 池里的第几套），值是那一套的
    四张面。GPU 核与 ANE 程序看的是同一块内存。这些面属于池、由流水线统一 wrap 一次：同一张面
    wrap 两次在 dylib 里拿到同一个句柄（`e8_mtl.m:241` 按 IOSurface 指针缓存），`unwind` 一次
    就够，所以 `free()` 只放权重，面留给 `MudePipeline.close()`。
    """

    ane: AneLayer
    role: AttentionRole
    surfaces: list[dict[str, MetalBuffer]]
    weights: dict[str, MetalBuffer]

    def surface(self, key: str, slot: int = 0) -> MetalBuffer:
        return self.surfaces[slot][key]

    def free(self) -> None:
        for buffer in self.weights.values():
            buffer.free()
        self.weights.clear()


def _float_buffer(runtime: MetalRuntime, array: np.ndarray, dtype) -> MetalBuffer:
    data = np.ascontiguousarray(np.asarray(array, dtype))
    buffer = runtime.alloc(max(data.nbytes, 4))
    view = buffer.array(dtype, data.shape)
    view[:] = data
    return buffer


AT_BM = 128   # 注意力的 query 块（`e8_attn.metal`），槽宽必须是它的整数倍


@dataclass(frozen=True)
class SlotLayout:
    """批尾巴的槽位布局（票据 10）：一题一格，格宽 `slotw`，打包区一共 `nt` 列。

    `per` 是一瓦片几格（`bucket // slotw`），`starts[j]` 是第 j 题尾巴在画布上的绝对首列。
    """

    slotw: int
    per: int
    ntiles: int
    nt: int
    starts: tuple[int, ...]


def _row_count(rows: object) -> int:
    shape = getattr(rows, "shape", None)
    return int(shape[0]) if shape is not None else int(np.asarray(rows).shape[0])


class MudePipeline:
    """20 层的零拷贝流水线（mude 几何：hidden 2048 / ffn 6144 / 8 全注意力层）。"""

    def __init__(
        self,
        *,
        runtime: MetalRuntime,
        layers: list[AneLayer],
        roles: list[AttentionRole],
        params: list[dict[str, np.ndarray]],
        cos: np.ndarray,
        sin: np.ndarray,
        geometry: Geometry | None = None,
        bucket: int,
        width: int,
        pool: Sequence[SurfaceSet],
        residency: Residency | None = None,
    ) -> None:
        self._runtime = runtime
        # 在飞长度的跨进程预算：合计超过一条满宽序列时后来者排队，单条永远整趟跑
        # （`longpass.py` 有预算与实测的推导）。
        self._longpass = LongPass()
        self._geometry = mude_geometry() if geometry is None else geometry
        self._geometry.validate()
        self._hidden = self._geometry.hid
        # 核心输出宽度（`o_proj` 的输入行数）：2B 恰好等于 hidden，4B 是 4096 ≠ 2560。
        self._core_out = self._geometry.core_out
        self._bucket = int(bucket)
        self._width = int(width)
        if self._width < self._bucket:
            raise ConfigError("傍宽不能小于桶宽", width=width, bucket=bucket)
        # `qg` 的环：每条瓦片链一个槽位（票据 06）。整窗只有一片瓦片时一个槽位就够，
        # 所以 1k/4k 那种 `width == bucket` 的路不会因为成环多花内存。
        self._ring = ring_columns(self._width, self._bucket)
        if not pool:
            raise ConfigError("表面池至少要有一套面")
        if self._geometry.kv_rows > pool[0].out_in_rows:
            # 拆投影之后 kv 段借 `out_in` 的前 kv_rows 行（`compile.SET_KEYS`），借不出落脚点
            # 就别装作能拆 —— 否则 ANE 会写过界，那是坏答案不是慢答案。
            raise ConfigError("kv 行数超过 out_in 面，拆投影没有落脚点",
                              kv_rows=self._geometry.kv_rows,
                              out_in_rows=pool[0].out_in_rows)
        need = pool_slots(roles)
        if len(pool) < need:
            raise ConfigError("表面池不够：一条 (层, 瓦片奇偶) 链要独占一套",
                              sets=len(pool), needed=need)
        # 四张面在池里只 wrap 一次（见 `LayerBuffers`）。别名或跨槽共享的同一张 IOSurface
        # 复用同一个 `MetalBuffer`，避免 `close()` 重复解绑。包出来的句柄归流水线。
        self._wrapped: list[dict[str, MetalBuffer]] = []
        self.buffers: list[LayerBuffers] = []
        # 常驻窗口：`None` 表示 20 层全装（今天的行为）。块边界由 `run` 驱动它换窗。
        self._residency = residency
        self._dedicated_full = has_dedicated_full_slots(roles)
        try:
            wrap_cache: dict[int, MetalBuffer] = {}
            for st in pool:
                row: dict[str, MetalBuffer] = {}
                for key, surface in st.surfaces.items():
                    buf = wrap_cache.get(surface.handle)
                    if buf is None:
                        buf = runtime.wrap(surface)
                        wrap_cache[surface.handle] = buf
                    row[key] = buf
                self._wrapped.append(row)
            for index, layer in enumerate(layers):
                entry = LayerBuffers(ane=layer, role=roles[index],
                                     surfaces=self._wrapped, weights={})
                self.buffers.append(entry)
                self._load_weights(entry, params[index])
            self._cos = _float_buffer(runtime, cos, np.float32)
            self._sin = _float_buffer(runtime, sin, np.float32)
            # 表是 `[width, rotary_dim/2]`，核按位置列号取行。带图的请求会把前 `length` 行换成
            # M-RoPE 的三轴表（`set_rope`），下一趟纯文本请求再盖回来 —— 表只按请求变、不按层变。
            self._rope_rows = int(cos.shape[0])
            self._rope_half = int(cos.shape[1])
            self._alloc_shared()
            # 每一列往下游推进的层数预算（对应旧引擎的 `RING = 8 // NCH`）：它是"注意力窗口里
            # 填多少 ANE 活"的旋钮 —— 取 4 时一列能推 3 个线性层 + 下一个全注意力层的投影，
            # 恰好 ≈ 一个 16k 注意力瓦片的 135 ms。
            # 每层拆成几条瓦片链。第 2 步一条，第 3 步切成两条（`NCH`）。
            self._nch = CHAINS
            self._chunks_list: list[tuple[int, int]] = []
            self._length = 0
            self._prefix = 0
            self._causal = False
            self._last_row_only = False
            self._dead = 0
            self._readout_col: int | None = None
            self._only_tile: int | None = None
            # 只有模型的最后一层能把前缀瓦片的第二相省掉：别层的 `h` 还有读者。
            self._last_is_full = bool(self.buffers) and (
                self.buffers[-1].role is AttentionRole.FULL
            )
            # S3 的回退开关。关掉它只是不省那些瓦片，答案不该变 —— 对拍拿它做 A/B。
            self._skip_dead = True
            self._committed = {LANE_LONG: 0, LANE_SMALL: 0}
            self._completed = {LANE_LONG: 0, LANE_SMALL: 0}
            self._observed_done = {LANE_LONG: 0, LANE_SMALL: 0}
        except BaseException:
            self.close()
            raise

    # ------------------------------------------------------------------ 装载

    def _load_weights(self, entry: LayerBuffers, params: dict[str, np.ndarray]) -> None:
        # buf(1) 在这些核里声明成 `device const float *`（fp32 表），与 fp16 的 qg/kv/out
        # 不同；按 fp16 上传会让核把半个 half 当成一个 float 读，最上游 xn 就错。
        for key in ("input_norm", "post_norm"):
            entry.weights[key] = _float_buffer(self._runtime, params[key], np.float32)
        if entry.role is AttentionRole.FULL:
            entry.weights["q_norm"] = _float_buffer(self._runtime, params["q_norm"], np.float32)
            entry.weights["k_norm"] = _float_buffer(self._runtime, params["k_norm"], np.float32)
        else:
            entry.weights["conv"] = _float_buffer(self._runtime, params["conv"], np.float16)
            entry.weights["a_log"] = _float_buffer(self._runtime, params["a_log"], np.float32)
            entry.weights["dt_bias"] = _float_buffer(self._runtime, params["dt_bias"], np.float32)
            entry.weights["norm"] = _float_buffer(self._runtime, params["norm"], np.float16)

    def _alloc_shared(self) -> None:
        rt, hidden, width, bucket = self._runtime, self._hidden, self._width, self._bucket
        geom = self._geometry
        self._base_cap = min(width, max(bucket, 4096))
        self._cap = self._base_cap
        # 隐藏态只有一张：逐段"读出本段、写回本段"，所以同一张 `[hidden, cap]` 当输入又当输出。
        # 段内所有读（`norm_to`、残差搬运）都在写（`out_out` 回填）之前完成，段与段的列不重叠，
        # 所以就地是安全的；这也是旧引擎 `e8_a1m.py` 的 `w_h` 的做法（它连乒乓缓冲都没有）。
        # 它同时是第 0 层的输入：embedding 直接写进来（旧引擎的 `w_h` 也只有一张，embedding
        # 就写在它上面）。同一瓦片里 `norm` 读它在先、`tail` 写它在后，同一条 lane 上有序。
        self.x = rt.alloc(2 * hidden * self._cap)
        # 注意力输出**没有**单独的缓冲：那一片直接写进本槽位 `out_in` 的前 `core_out` 行
        # （旧引擎的 `ia = w_io_a[k]`），从 `core_out` 起的 x 半由残差搬运填上
        # （`_step_norm` 的第二相残差搬运 / `_step_core`）。
        # **一份** qg / 一份 kv 就够：`blocks()` 在每个全注意力层之前切开、`run` 在块之间整段
        # 排空，所以同一时刻只有一个全注意力层碰这两张画布（16k 的活性账：同时"开着"的层恒为
        # 1）。两套是 27c6250 的"列波前"留下的 —— 那一版块间不排空，相邻两个全注意力层真的
        # 会同时在飞。
        #
        # `qg` 是**环**（票据 06）：全注意力层的投影拆成 kv 遍 + q 遍之后，q 从 `proj_q` 到
        # `attn` 只活一个瓦片，所以它只需要每条瓦片链一个槽位（`self._ring` 列），不再整窗。
        # `kv` 仍是整窗缓存 —— 非因果注意力每个 query 都要读整条 kv，这一条没变。
        self.qg = rt.alloc(2 * geom.qg_rows * self._ring)
        self.kv = rt.alloc(2 * geom.kv_rows * self._cap)
        # 一个 token 一行，行距由几何算（`Geometry.gdn_scratch_halves`），与 `e8_gdn.metal` 的
        # `E8G_S_ROW` 是同一个数：4B 的 v 段是 2B 的两倍，写死 8192 会少一半。
        self.gscratch = rt.alloc(2 * geom.gdn_scratch_halves * bucket)
        # 快核不读 scratch，但 kernel 声明了 buffer(3)，必须绑定。全宽的参考核才要 (T,T)。
        self.attn_scratch = rt.alloc(32)
        # 块之间整段排空（`run_shared` 亦在块内抄出状态、跑完尾巴再进下一块），所以 GDN 的递归状态
        # 与卷积尾巴只需在同一个块内逐线性层独立，无需给全注意力层或跨块层重复常驻。
        self._gdn_slot: dict[int, int] = {}
        max_gdn = 0
        for group in blocks([entry.role for entry in self.buffers]):
            slot = 0
            for layer_idx in group:
                if self.buffers[layer_idx].role is not AttentionRole.FULL:
                    self._gdn_slot[layer_idx] = slot
                    slot += 1
            max_gdn = max(max_gdn, slot)
        self.states = [rt.alloc(4 * geom.state_floats) for _ in range(max_gdn)]
        self.tails = [rt.alloc(2 * geom.conv_dim * 3) for _ in range(max_gdn)]
        self._last: MetalBuffer = self.x
        # 共享前缀（`run_shared`）里尾巴的隐藏态：题与题共用同一段列，块边界上要按题各存一份。
        # 它只在一次共享请求期间存在（`run_shared` 结束就 `free`），不常驻。
        self._tail_hidden: MetalBuffer | None = None
        self._tail_cols = 0
        self._fresh = True
        # 独立序列合批（票据 07 §7.25n）：每个瓦片是**一条独立序列**，所以每槽的 GDN 状态
        # 从零起、卷积尾巴也当开头（`first=True`）。与批尾巴只差这一点。
        self._slot_fresh = False
        # 批尾巴（票据 10）的相位状态：`segw` = 槽宽（0 = 逐题），`_slot_counts` = 各槽位行数，
        # `_slot_per` = 一瓦片几格，`_slot_snapshot` = 本块前缀末状态（逐槽开跑前写回）。
        self._segw = 0
        self._slot_counts: tuple[int, ...] = ()
        self._slot_per = 0
        self._slot_snapshot: dict[int, tuple[np.ndarray, np.ndarray]] | None = None

    # ------------------------------------------------------------------ 执行

    def _ensure_capacity(self, needed: int) -> None:
        """按 2 倍阶梯把 `x` 与 `kv` 扩到至少 `needed` 列（上限 `self._width`）。"""
        target = int(needed)
        if target <= self._cap:
            return
        cap = self._cap
        while cap < target:
            cap = min(self._width, cap * 2)
        self._wait_all()
        self.x.free()
        self.kv.free()
        self.x = self._runtime.alloc(2 * self._hidden * cap)
        self.kv = self._runtime.alloc(2 * self._geometry.kv_rows * cap)
        self._last = self.x
        self._cap = cap

    def trim(self) -> None:
        """把扩容过的 `x`/`kv` 画布缩回基准容量 `_base_cap`，避免单次长请求后长驻峰值。

        调用方必须在读完 `last_hidden`/`hidden_rows`/`hidden_row` 之后再调它：收缩会重建 `x`。
        """
        if self._cap <= self._base_cap:
            return
        self._wait_all()
        self.x.free()
        self.kv.free()
        self.x = self._runtime.alloc(2 * self._hidden * self._base_cap)
        self.kv = self._runtime.alloc(2 * self._geometry.kv_rows * self._base_cap)
        self._last = self.x
        self._cap = self._base_cap

    def _chunks(self, length: int) -> Iterator[tuple[int, int]]:
        """把 `length` 切成不超过桶宽的段，返回 `(起始列, 列数)`。"""
        step = self._bucket
        for start in range(0, length, step):
            yield start, min(step, length - start)

    def _write_rows(self, view: np.ndarray, rows: object, s0: int = 0) -> None:
        """把 `[n, hidden]` 的行写进 `view` 的 `[s0, s0 + n)` 列（fp16，按桶转置）。

        画布的入口只剩这一条：`run` 的整条 prompt、`run_shared` 的前缀列与尾巴列都走它。
        整宽一次转置要先物化一份 `[hidden, length]` 的 fp32（16k 是 134 MB），按桶切，临时量
        是一桶（`bucket × hidden × 4`，1024 桶下 8 MB）。
        """
        step = self._bucket
        slice_fp16 = getattr(rows, "slice_fp16", None)
        if slice_fp16 is not None:
            total = _row_count(rows)
            for start in range(0, total, step):
                block = slice_fp16(start, min(total, start + step))
                view[:, s0 + start:s0 + start + block.shape[0]] = block.T
            return
        data = np.asarray(rows)
        for start in range(0, data.shape[0], step):
            block = np.asarray(data[start:start + step], np.float16)
            view[:, s0 + start:s0 + start + block.shape[0]] = block.T

    def run(self, rows: object, *, length: int, prefix: int = 0,
            causal: bool = False, last_row_only: bool = False,
            readout_col: int | None = None) -> None:
        """跑完 20 层。`rows` 是 `[length, hidden]` 的 embedding，按桶写进 `x` 画布。

        **步骤图驱动**：一层被拆成 `schedule.py` 的订单式 `(chain, step)` 序列 ——
        `norm → proj → core/gather → out → norm2 → ffn → tail`，一步一个命令缓冲，
        提交/回收的账记在每条 lane 上，靠 dylib 的 `wait_upto` 精确等到"写这一步输入的那个
        缓冲"，而不是整条 lane。重叠因此来自"CPU 在等 ANE 之前已经把另一侧的活排满"。

        每层拆成 `NCH` 条瓦片链（`schedule.py` 的 `gdn_steps` / `attention_steps`）；`block`
        之间整段排空，因为表面池与 qg/kv 画布是跨层复用的。

        `prefix` 非 0 时还会省掉最后一层的死瓦片（S3，见下面 `dead` 的注释）。
        `last_row_only=True` 表示调用方只读第 `length-1` 行（`last_hidden` / `logits`）：
        除末瓦片外的最后一层第二相都可以省掉。它不改变任何缓冲或掩码，只改 `dead`。

        `[length, width)` 那几列**不清零**：调度只覆盖 `[0, length)` 切出来的瓦片，核读的
        每一列都在自己那一相写过（探针 `.scratch/probe_stale_canvas.py` 拿"短 → 长 → 短"
        逐位对拍过，两种读法 × 两档 prefix 都是 0）。
        """
        if not 0 <= prefix <= length <= self._width:
            raise ConfigError("长度或 prefix 越界", length=length, prefix=prefix, width=self._width)
        if _row_count(rows) != length:
            raise ConfigError("行数与长度不一致", rows=_row_count(rows), length=length)
        # 占住这一趟的预算：画布与工作区按在飞的最长 pass 分配，两个进程同时跑长的会把整机
        # 压垮（`longpass.py`）。合计不超预算时这里不会阻塞。
        with self._longpass.hold(length):
            self._ensure_capacity(length)
            view = self.x.array(np.float16, (self._hidden, self._cap))
            self._write_rows(view, rows, 0)
            self._chunks_list = list(self._chunks(length))
            self._prepare(length, prefix, fresh=True, causal=causal,
                          last_row_only=last_row_only, readout_col=readout_col)
            for index, block_of_layers in enumerate(self._blocks()):
                if self._residency is not None:
                    self._residency.begin(index)
                self._run_block(block_of_layers)
                self._wait_all()    # 块之间排空：表面池与 qg/kv 画布是跨层复用的
                if self._residency is not None:
                    # 排空之后才卸：卸掉的层在这一块里刚刚用完，下一次需要它到下一轮的块
                    # （`blocks()` 的块按层号单调，窗口只往后滚）。
                    self._residency.end(index)
            if self._residency is not None:
                self._residency.finish()

    def run_shared(self, prefix_rows: np.ndarray, tails: Sequence[np.ndarray], *,
                   prefix: int, causal: bool = False) -> list[np.ndarray]:
        """一个请求内多题共享前缀：前缀一遍，每题只跑自己那条尾巴。

        `prefix_rows` 是 `[prefix, hidden]` 的 embedding，`tails` 每题一条 `[q_j, hidden]`
        （`q_j` 是尾巴的 token 数）。返回每题最后一层的 `[hidden]` fp32。

        **批尾巴（票据 10）**：能批就一个尾巴相把所有尾巴跑完（`_slot_layout` 给布局），
        批不了就原样逐题（`_run_shared_serial`）。题面长度不齐、且尾巴的掩码是双向的（补零
        行对读出可见），所以槽位规则除了 `segw` 还要一张按槽位的可行数表。

        复用单位是**一个块**：`blocks()` 在每个全注意力层之前切开，一块里至多一个全注意力层，
        所以一块 `kv` 画布就够 —— 前缀的 K/V 在本块里写完就被本块的尾巴读掉，下一块再覆盖。
        GDN 的递归状态与卷积尾巴**逐层独立**：前缀相跑完就抄到 host，尾巴相开始前再写回去
        （`first=False`，卷积尾巴继续用前缀的最后 3 行）。跨相传递就这一处。

        `prefix` 不限长度：批尾巴对任何前缀都开（槽 0 逐位、槽 1..N 差 ≤5e-3 logits，见
        `_slot_layout` 的数值契约），只有打包区装不下时才退回逐题。旧引擎的
        `--merge-align floor/pad` 在这里没有用：floor 把末尾 `prefix % 64` 行挪进每条尾巴后，
        那些行在尾巴相里是 query 行（旧引擎的尾巴相同样如此：它传 `prefix=Pc`、`nk=T_in`，
        `docs/ANE/anebench/e8_service.py:1251,1284`），实测答案移 0.08–0.11 logits —— 比"不齐
        直接批"的 ≤5e-3 大一个量级以上（票据 10 第 3 轮）；pad 在 mude 的双向前缀下也全可见。
        """
        if not 0 < prefix <= self._width:
            raise ConfigError("共享前缀的长度越界", prefix=prefix, width=self._width)
        if not tails:
            raise ConfigError("共享前缀至少需要一条尾巴")
        lengths = [_row_count(tail) for tail in tails]
        if min(lengths) <= 0:
            raise ConfigError("尾巴至少要有一个 token", lengths=lengths)
        # 这个请求最长的那一趟是 `prefix + 最长尾巴`，预算按它算（批量路径同宽）。
        with self._longpass.hold(prefix + max(lengths)):
            layout = self._slot_layout(prefix, lengths)
            if layout is None:
                cand = self._slot_layout(prefix, lengths, round_up=True)
                if cand is not None and cand.ntiles < len(lengths):
                    layout = cand
            if layout is not None:
                return self._run_shared_batched(prefix_rows, tails, prefix=prefix, layout=layout,
                                                causal=causal)
            if prefix + max(lengths) > self._width:
                raise ConfigError("共享前缀 + 最长尾巴超出缓冲宽度",
                                  prefix=prefix, tail=max(lengths), width=self._width)
            return self._run_shared_serial(prefix_rows, tails, prefix=prefix, causal=causal)

    def _run_shared_serial(self, prefix_rows: object, tails: Sequence[object], *,
                           prefix: int, causal: bool = False) -> list[np.ndarray]:
        """逐题的尾巴相（批不了时的路径，行为与票据 07 一字不差）。"""
        lengths = [_row_count(tail) for tail in tails]
        longest = max(lengths)
        self._ensure_capacity(prefix + longest)
        self._ensure_tail_hidden(len(tails), longest)
        view = self.x.array(np.float16, (self._hidden, self._cap))
        hidden = self._tail_hidden.array(np.float16, (self._hidden, self._tail_cols))
        self._write_rows(view, prefix_rows, 0)
        for index, tail in enumerate(tails):
            self._write_rows(hidden, tail, index * longest)
        prefix_chunks = list(self._chunks(prefix))
        tail_chunks = [list(self._chunks_from(prefix, prefix + q)) for q in lengths]
        result: list[np.ndarray | None] = [None] * len(tails)
        groups = self._blocks()
        try:
            for index, block_of_layers in enumerate(groups):
                if self._residency is not None:
                    self._residency.begin(index)
                last_block = index == len(groups) - 1
                self._chunks_list = list(prefix_chunks)
                self._prepare(prefix, prefix, fresh=True, causal=causal,
                              no_readers=True)
                self._run_block(block_of_layers)
                self._wait_all()
                snapshot = self._snapshot(block_of_layers)
                for question, chunks in enumerate(tail_chunks):
                    base, q = question * longest, lengths[question]
                    self._restore(block_of_layers, snapshot)
                    view[:, prefix:prefix + q] = hidden[:, base:base + q]
                    self._chunks_list = list(chunks)
                    self._prepare(prefix + q, prefix, fresh=False, causal=causal,
                                  last_row_only=last_block)
                    self._run_block(block_of_layers)
                    self._wait_all()
                    if last_block:
                        result[question] = self.last_hidden(prefix + q)
                    hidden[:, base:base + q] = view[:, prefix:prefix + q]
                if self._residency is not None:
                    self._residency.end(index)
            if self._residency is not None:
                self._residency.finish()
        finally:
            # 尾巴的隐藏态只服务这一次请求；题数/尾巴长度一变就换一块（不按见过的形状常驻）
            self._free_tail_hidden()
            self.trim()
        if any(row is None for row in result):
            raise NotReadyError("共享前缀漏读了某题的读出", questions=len(tails))
        return [row for row in result if row is not None]

    def _slot_layout(self, prefix: int, lengths: Sequence[int], *,
                     round_up: bool = False) -> SlotLayout | None:
        """槽位布局（批尾巴与块对角共用）；批不了就 None（调用方原样逐题）。

        `round_up=True`（只给块对角用）允许槽宽**不贴紧最长序列**：往上取到最近的、且整除桶宽的
        128 倍数。多出来的列是 padding，而 ANE 按**瓦片**计费 —— 一个 1024 宽的瓦片与一个 640 宽
        的一样贵，所以这不会让这一趟变大；它把落在"洞"里的长度（257–384、513–1024，比如 h2o 的
        p50 615）放进来，最少也能按 `per=1` 省掉 N−1 趟固定项。批尾巴不用它：那里槽位起点是
        `prefix + j*slotw`，改槽宽会动到前缀后半块的 64 列分组，收益与验证成本都不划算。

        条件：每条尾巴装得进一个桶、槽宽整除桶宽（这样槽位边界落在瓦片边界上、一个槽不跨
        瓦片）、`per <= 8`（可见行数表只有 8 槽），以及**宽缓冲装得下整个打包区** —— 打包区
        是整桶的整数倍，调用方要在前缀之后留出这一桶的余量。**前缀长度不设条件**：打包区从
        `prefix` 自己起切，`prefix` 不必是 64 或桶的整数倍。

        数值契约（票据 10 第 3 轮）：槽 0 的 key 与逐题整趟落在同样的绝对列上，**逐位相同**；
        槽 1..N 的 key 从 `prefix + j*slotw` 起，而 online softmax 按**绝对列号的 64 列块**分组
        （`e8_attn.metal` 的 `AT_BN`）—— 只有槽 0 能复现参考里"末尾 `prefix % 64` 个前缀 key
        与本题开头几个 key 同块"的分组（`prefix` 对齐时没有这个半块，所以四个槽都逐位）。
        实测（真实 payload、4 题）：槽 1..N 差 4.8e-3 logits / 5.4e-4 选项概率，argmax 不变，
        见 `.scratch/probe_batch_align.py`。
        """
        questions = len(lengths)
        longest = max(lengths)
        slotw = -(-int(longest) // AT_BM) * AT_BM
        if round_up:
            # 最近的"整除桶宽的 128 倍数"：桶 1024 下是 128 / 256 / 512 / 1024。
            slotw = next((factor for factor in range(slotw, self._bucket + 1, AT_BM)
                          if self._bucket % factor == 0), slotw)
        if (questions < 2 or longest > self._bucket
                or slotw % AT_BM or self._bucket % slotw):
            return None
        per = self._bucket // slotw
        # `AttnArgs` 只有 8 槽 × 16 bit 的可见行数表（`kernels.attn_args` 对第 9 槽起静默丢弃），
        # 而 `per` 是 `bucket // slotw`：bucket 1024/槽宽 128 恰好 8，bucket 2048 就 16。
        if per > 8:
            return None
        ntiles = -(-questions // per)
        nt = ntiles * self._bucket
        if prefix + nt > self._width:
            return None
        return SlotLayout(slotw=slotw, per=per, ntiles=ntiles, nt=nt,
                          starts=tuple(prefix + j * slotw for j in range(questions)))

    def _run_shared_batched(self, prefix_rows: object, tails: Sequence[object], *,
                            prefix: int, layout: SlotLayout,
                            causal: bool = False) -> list[np.ndarray]:
        """批尾巴：N 条尾巴一人一格排进打包区，整条请求只跑一个尾巴相。

        尾巴的隐藏态**不用 scratch**：每格占的是自己的列，块与块之间原样留在画布上（逐题
        那条路要 scratch 是因为所有题共用同一段列、互相覆盖）。
        """
        counts = [_row_count(tail) for tail in tails]
        self._ensure_capacity(prefix + layout.nt)
        view = self.x.array(np.float16, (self._hidden, self._cap))
        self._write_rows(view, prefix_rows, 0)
        # 打包区先清一遍：padding 列不是任何一题的尾巴，但它们的 K/V 照样会被算（掩码看不见
        # 它们），留上一趟的残值只会让这趟的中间量没有定义。
        view[:, prefix:prefix + layout.nt] = 0
        for index, tail in enumerate(tails):
            self._write_rows(view, tail, layout.starts[index])
        prefix_chunks = list(self._chunks(prefix))
        # 打包区的瓦片**从 prefix 自己起切**（不要求前缀桶对齐）：槽宽整除桶宽，所以槽位
        # 边界天然落在瓦片边界上，一个槽不会跨瓦片。
        tail_chunks = list(self._chunks_from(prefix, prefix + layout.nt))
        result: list[np.ndarray | None] = [None] * len(tails)
        groups = self._blocks()
        try:
            for index, block_of_layers in enumerate(groups):
                if self._residency is not None:
                    self._residency.begin(index)
                self._chunks_list = list(prefix_chunks)
                self._prepare(prefix, prefix, fresh=True, causal=causal,
                              no_readers=True)
                self._run_block(block_of_layers)
                self._wait_all()
                snapshot = self._snapshot(block_of_layers)
                self._slot_snapshot = snapshot
                self._chunks_list = list(tail_chunks)
                self._prepare(prefix + layout.nt, prefix, fresh=False,
                              segw=layout.slotw, counts=counts, causal=causal)
                self._run_block(block_of_layers)
                self._wait_all()
                self._slot_snapshot = None
                if index == len(groups) - 1:
                    for question, count in enumerate(counts):
                        result[question] = self.last_hidden(layout.starts[question] + count)
                if self._residency is not None:
                    self._residency.end(index)
            if self._residency is not None:
                self._residency.finish()
        finally:
            self._slot_snapshot = None
            self.trim()
        if any(row is None for row in result):
            raise NotReadyError("共享前缀漏读了某题的读出", questions=len(tails))
        return [row for row in result if row is not None]

    def run_batched(self, rows: Sequence[np.ndarray], *,
                    prefixes: Sequence[int] = (),
                    causal: bool = False,
                    positions: Sequence[int | None] | None = None,
                    ) -> list[np.ndarray] | None:
        """N 条**互不相干**的序列并排跑一个 pass，返回各自读出位置上那一行的 hidden。

        `positions[k]` 是第 k 条要读的列（`None` = 末行）；不给就是每条都读末行 —— 那是
        `last_hidden_batched` 的用法。非末位读出（pplx v1.2 的标记后面还有模板补的助手头）
        靠它才能进这个批：读哪一列不影响这趟算出什么，只是取哪一格。

        **布局**：一条序列一个**槽**，槽宽 `slotw = 向上取整到 128 的最长序列`，一格（= 一个瓦片
        = `bucket` 列）里塞 `bucket / slotw` 条。这一条是收益的全部来源：**ANE 的算力按瓦片计**
        （program 的静态宽度就是桶宽），所以 4 条挤进 1 格只花 1 格的 ANE 时间，一条一格就和
        逐条跑一样贵（实测 4 条打包 2 格：2.23× → 3.0× 量级）。

        因为槽宽 ≤ 桶宽且整除，`_slot_per = bucket / slotw`，于是：

        - `_slot_table(tile)` 给出这一格里各槽的可见行数，直接当 `nkw_slots`；
        - 注意力用块对角（`nka = _prefix = 0` + `segw = slotw`）：每行只看见自己那一槽；
          因果与非因果都已验到 4 段 × 16k 逐位（§7.25m）；
        - RoPE 靠 `e8_fold(0, segw, col) = col % slotw` 自动按槽重启（§7.25m）；
        - 每槽自己的 `prefix_noncausal` 前缀长度走 `pcw0..3` 表（§7.25n）；
        - GDN 每槽从零起（`_slot_fresh`）：**没有共享前缀可恢复**，每个槽是一条新序列。

        **限制**：每条序列必须 ≤ `bucket`（否则一条序列会跨瓦片，而递归状态只有一份）；
        打包区 `ntiles * bucket` 必须 ≤ `width`；每格最多 8 槽（`nkw`/`pcw` 表宽）；槽宽
        `slotw` 必须**整除** `bucket`（槽边界要落在瓦片边界上，一个槽不能跨瓦片）。槽宽取
        "最长序列向上到最近的、整除桶宽的 128 倍数"，所以任何 ≤ 桶宽的形状都装得下（最差
        `per=1`，每瓦片一条）。任一不满足就返回 `None`：这批没有"一次前向"的解法，调用方退回
        逐条整趟即可 —— 这不是错误。

        形状判据只在 `_slot_layout` 里有一份，调用方**不要**再抄一份预判：抄出来的那份曾经漏过
        "槽宽整除桶宽"，于是它判"能批"、这里拒，一次本该静默回退的请求变成了 500。

        **位置越界是错误，不是 `None`**：读出位置来自编码（标记在 id 里的下标），它越界说明
        编码与传进来的序列对不上，退回逐条只会算出同样的错，所以当场抛 `ValueError`。
        """
        if not rows:
            raise ConfigError("批里至少要有 一条序列")
        lengths = [_row_count(row) for row in rows]
        if min(lengths) <= 0:
            raise ConfigError("批里的序列长度必须为正", lengths=lengths)
        if positions is not None:
            if len(positions) != len(rows):
                raise ValueError(
                    f"positions 与序列条数不一致：{len(positions)} vs {len(rows)}")
            for index, position in enumerate(positions):
                if position is not None and not 0 <= int(position) < lengths[index]:
                    raise ValueError(
                        f"第 {index} 条的读出位置 {int(position)} 不在 [0, {lengths[index]}) 里")
        if len(rows) == 1:
            # 一条不成批：走普通那条路（与 `run` 逐位同一条代码），省得为 1 条造一个槽位布局。
            # 读末行时末层可以走 S3 的末行规则；要读别的列就按指定读出列裁剪末层。
            position = None if positions is None else positions[0]
            try:
                if position is None:
                    self.run(rows[0], length=lengths[0], causal=causal,
                             last_row_only=True)
                    return [self.last_hidden(lengths[0])]
                self.run(rows[0], length=lengths[0], causal=causal,
                         last_row_only=False, readout_col=int(position))
                return [self.hidden_row(int(position))]
            finally:
                self.trim()
        # 打包：一条序列一个**槽**，槽宽取"最长序列向上取到 AT_BM"，一格里能塞几条就塞几条。
        # 这一步决定赚多少 —— ANE 的算力是按**瓦片**计的（program 的静态宽度就是桶宽），
        # 所以 4 条塞进 1 格只花 1 格的 ANE 时间；一条一格就和逐条跑一样贵。
        layout = self._slot_layout(0, lengths, round_up=True)
        if layout is None:
            return None
        self._ensure_capacity(layout.nt)
        view = self.x.array(np.float16, (self._hidden, self._cap))
        # 打包区先整段清零：槽尾那些填充列的 K/V 照样会被算（槽位掩码看不见它们），
        # 留上一趟的残值只会让这一趟的中间量没有定义。
        view[:, :layout.nt] = 0
        for index, row in enumerate(rows):
            self._write_rows(view, row, layout.starts[index])
        self._chunks_list = [(tile * self._bucket, self._bucket)
                             for tile in range(layout.ntiles)]
        if prefixes and (len(prefixes) != len(rows)
                         or any(int(p) > int(n) for p, n in zip(prefixes, lengths))):
            raise ConfigError("前缀长度与序列不匹配", prefixes=list(prefixes), lengths=lengths)
        self._prepare(layout.nt, 0, fresh=True, segw=layout.slotw, counts=lengths,
                      causal=causal, fresh_slots=True,
                      prefixes=tuple(int(p) for p in prefixes))
        try:
            for index, block_of_layers in enumerate(self._blocks()):
                if self._residency is not None:
                    self._residency.begin(index)
                self._run_block(block_of_layers)
                self._wait_all()
                if self._residency is not None:
                    self._residency.end(index)
            if self._residency is not None:
                self._residency.finish()
            # `last_hidden(n)` 取的是第 `n-1` 列，所以这里传"末列 + 1"；指定位置则是槽起点 + 该列。
            out: list[np.ndarray] = []
            for index in range(len(rows)):
                start = layout.starts[index]
                position = None if positions is None else positions[index]
                if position is None:
                    out.append(self.last_hidden(start + lengths[index]))
                else:
                    out.append(self.hidden_row(start + int(position)))
            return out
        finally:
            self._slot_fresh = False
            self.trim()

    def _slot_table(self, tile: int) -> tuple[int, ...]:
        """这一瓦片里各槽位的可行行数（按片内相对槽位排，表长 = `per`）。"""
        per = self._slot_per
        table = []
        for index in range(per):
            question = tile * per + index
            table.append(self._slot_counts[question] if question < len(self._slot_counts) else 0)
        return tuple(table)

    def _tile_slots(self, tile: int) -> list[tuple[int, int]]:
        """这一瓦片里真正有尾巴的 (片内列偏移, 行数)；空槽位没有尾巴，跳过。"""
        return [(index * self._segw, count)
                for index, count in enumerate(self._slot_table(tile)) if count > 0]

    def _slot_prefix_table(self, tile: int) -> tuple[int, ...]:
        """这一瓦片里各槽位自己的 `prefix_noncausal` 前缀长度（打包时一格里不止一条序列）。"""
        per = self._slot_per or 1
        table = []
        for index in range(per):
            question = tile * per + index
            table.append(self._slot_prefix[question] if question < len(self._slot_prefix) else 0)
        return tuple(table)

    def _restore_layer(self, layer: int) -> None:
        """把本块前缀相留下的末状态写回这一层（批尾巴逐槽开跑前用）。"""
        snapshot = self._slot_snapshot or {}
        state, tail = snapshot.get(layer, (None, None))
        if state is None or tail is None:
            raise NotReadyError("批尾巴缺少前缀末状态", layer=layer)
        gslot = self._gdn_slot[layer]
        self.states[gslot].array(np.uint8)[:] = state
        self.tails[gslot].array(np.uint8)[:] = tail


    # ---- 相 / 块 -----------------------------------------------------------

    def _blocks(self) -> tuple[tuple[int, ...], ...]:
        return blocks([entry.role for entry in self.buffers])

    def _chunks_from(self, start: int, end: int) -> Iterator[tuple[int, int]]:
        """从 `start` 起把 `[start, end)` 切成不超过桶宽的段：尾巴的列不要求桶对齐。"""
        position = int(start)
        while position < int(end):
            size = min(self._bucket, int(end) - position)
            yield position, size
            position += size

    def _prepare(self, length: int, prefix: int, *, fresh: bool,
                 segw: int = 0, counts: Sequence[int] = (), causal: bool = False,
                 fresh_slots: bool = False, prefixes: Sequence[int] = (),
                 last_row_only: bool = False, no_readers: bool = False,
                 readout_col: int | None = None) -> None:
        """开一个执行相：掩码模型、S3 的死瓦片，以及各条链的游标账。

        `fresh=False` 表示这一相接着上一相的状态跑（共享前缀的尾巴相）：GDN 的递归状态与
        卷积尾巴由调用方先写回，块开头的清零要跳过（见 `_run_block`）。
        """
        self._length = int(length)
        self._prefix = int(prefix)
        self._fresh = bool(fresh)
        # 末行读出：只有 `last_hidden` / `logits` 那条出口会打开它。它只影响最后一层
        # 的 dead 计数（见下面 S3 注释），不改变掩码或任何缓冲。
        self._last_row_only = bool(last_row_only)
        # M3：这一相的掩码是不是三角。它与 `segw` 正交：批尾巴的槽位规则之上再按行收到自己
        # 那一列（见 `kernels.attn_args` 的 `caus`）。
        self._causal = bool(causal)
        # 批尾巴（票据 10）：这一相里每条尾巴占一个槽位，槽宽 `segw`、各槽位行数 `counts`。
        # `segw = 0` 是逐题整趟/前缀相，所有环节按老规则走。
        self._segw = int(segw)
        self._slot_fresh = bool(fresh_slots)
        self._slot_counts = tuple(int(count) for count in counts)
        # 独立序列合批：每瓦片一条序列，它自己的 `prefix_noncausal` 前缀长度（0 = 没有前缀项）。
        self._slot_prefix = tuple(int(value) for value in prefixes)
        self._slot_per = (self._bucket // int(segw)) if segw else 0
        # S3（旧引擎的 `LASTDEAD`，`docs/ANE/anebench/e8_a3.py:291-302`）：模型最后一层里
        # 没有读者的瓦片只欠 K/V —— 它们的注意力输出与 MLP 输出都没有下游（K/V 出自投影
        # 那一步，不依赖注意力）。所以这些瓦片丢掉第二相（`attn` 与它之后的
        # `out`/`norm2`/`ffn`/`tail`）。
        #
        # 两个触发条件：
        # - `prefix > 0`：整段落在公共前缀里的瓦片没有读者（前缀行的读出不存在）；
        # - `last_row_only`：读出只要最后一行，于是除末瓦片外都没有读者（`last_hidden` /
        #   `logits` 的出口）。末瓦片永远不丢：末行读出的那一行就在里面。
        dead = 0
        target_col: int | None = None
        only_tile: int | None = None
        if self._skip_dead and self._last_is_full:
            dead = dead_tiles(
                self._chunks_list,
                self._prefix,
                last_row_only=self._last_row_only,
                no_readers=no_readers,
            )
            if not no_readers and self._segw == 0:
                if readout_col is not None:
                    target_col = int(readout_col)
                    only_tile = target_col // self._bucket
                elif self._last_row_only and self._length > 0:
                    target_col = self._length - 1
        self._dead = dead
        self._readout_col = target_col
        self._only_tile = only_tile
        # 每条 lane 的命令缓冲账：本相提交了几个、其中前几个已经结算。
        self._committed = {LANE_LONG: 0, LANE_SMALL: 0}
        self._completed = {LANE_LONG: 0, LANE_SMALL: 0}
        self._observed_done = {LANE_LONG: 0, LANE_SMALL: 0}
        # 哪一层哪些瓦片的 `h` 已经写好（= 上一层的 `tail` 编码过）。相的边界上清空：
        # 尾巴相的 `norm` 只认本相写过的 `h`，前缀相的瓦片号不能替它作证。
        self._h: dict[int, set[int]] = {index: set() for index in range(len(self.buffers))}
        self._prev: dict[int, int | None] = {}
        # 每层本相已经编码了几个 gather（两相屏障要的是**两条奇偶链**的合计）。
        self._gathers: dict[int, int] = {}
        # 每层最后编码的那个 `core` 瓦片（两条奇偶链共用递归状态与卷积尾巴，只能按序）。
        self._core_enc: dict[int, int] = {}
        # 每张 `proj_out` 面（按 MetalBuffer 句柄键）最近一次 GPU 读者的 `(lane, cb)`：
        # 既覆盖同链上一片 `gather_q`/`core`，也覆盖跨链共享同一张 `proj_out` 时的写后防覆写。
        self._surf_reader: dict[int, tuple[int, int]] = {}

    def _snapshot(self, block: Sequence[int]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """把本块各 GDN 层的前缀末状态抄到 host（尾巴相要按题回放）。"""
        snapshot: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for index in block:
            if self.buffers[index].role is AttentionRole.FULL:
                continue
            gslot = self._gdn_slot[index]
            snapshot[index] = (np.array(self.states[gslot].array(np.uint8)),
                               np.array(self.tails[gslot].array(np.uint8)))
        return snapshot

    def _restore(self, block: Sequence[int], snapshot: dict[int, tuple[np.ndarray, np.ndarray]]) -> None:
        """尾巴相开始前把前缀末状态写回；只在块排空之后调用（不会与在飞的工作抢内存）。"""
        for index in block:
            state, tail = snapshot.get(index, (None, None))
            if state is None:
                continue
            gslot = self._gdn_slot[index]
            self.states[gslot].array(np.uint8)[:] = state
            self.tails[gslot].array(np.uint8)[:] = tail

    def _ensure_tail_hidden(self, questions: int, longest: int) -> None:
        """按 (题数, 最长尾巴) 备一块尾巴隐藏态的 scratch（不复用别的形状）。"""
        columns = int(questions) * int(longest)
        self._free_tail_hidden()
        self._tail_hidden = self._runtime.alloc(2 * self._hidden * columns)
        self._tail_cols = columns

    def _free_tail_hidden(self) -> None:
        if self._tail_hidden is not None:
            self._tail_hidden.free()
            self._tail_hidden = None
        self._tail_cols = 0

    # ---- 命令缓冲账 ---------------------------------------------------------

    def _commit(self, chain: Chain, lane: int, work: str, tile: int) -> None:
        """把刚编码完的那一步提交成一个命令缓冲，并记下它的序号。"""
        self._runtime.commit(lane)
        self._committed[lane] += 1
        chain.cbs[(work, tile)] = (lane, self._committed[lane])

    def _need(self, lane: int, index: int) -> None:
        """等到这条 lane 上第 `index` 个命令缓冲结算。

        等整条 lane（`wait`）会把那边还在跑的活也拖成串行 —— 那些活可能正好是下几层的、
        与本步无关的；`wait_upto` 只结算队首这么多个。执行期错误只在 `wait_upto` 碰到的
        缓冲上才会被记进错误串（`e8_mtl.m:403-405`），所以每次等到都要查一次。
        """
        pending = index - self._completed[lane]
        if pending <= 0:
            return
        ms = self._runtime.wait_upto(lane, pending)
        self._completed[lane] = index
        if ms < 0:
            raise NotReadyError("GPU 命令缓冲执行失败", lane=lane, index=index,
                                reason=self._runtime.error())

    def _wait_for(self, chain: Chain, work: str, tile: int) -> None:
        """等到这条链这一步写出的那个缓冲结算完（不是整条 lane）。"""
        dep = chain.cbs.get((work, tile))
        if dep is not None:
            self._need(*dep)

    def _wait_all(self) -> None:
        """两条 lane 都等到队尾（块尾与整链收尾用）。"""
        for lane in (LANE_LONG, LANE_SMALL):
            self._need(lane, self._committed[lane])

    def _copy(
        self,
        src: MetalBuffer,
        dst: MetalBuffer,
        *,
        nchan: int,
        src_c0: int = 0,
        dst_c0: int = 0,
        n: int = 0,
        s0: int = 0,
        src_s0: int = 0,
        src_stride: int = 0,
        dst_stride: int = 0,
        lane: int = LANE_SMALL,
    ) -> None:
        """跨宽缓冲的通道带搬运：`n=0` 表示整宽。"""
        kernels.copy_columns(
            self._runtime, src, dst,
            nchan=nchan, src_c0=src_c0, dst_c0=dst_c0,
            stile=n or self._cap, s0=s0,
            src_stride=src_stride or self._cap,
            dst_stride=dst_stride or self._cap,
            src_s0=src_s0,
            lane=lane,
        )

    def _refresh_done(self) -> None:
        rt = self._runtime
        self._observed_done[LANE_LONG] = self._completed[LANE_LONG] + rt.done_count(LANE_LONG)
        self._observed_done[LANE_SMALL] = self._completed[LANE_SMALL] + rt.done_count(LANE_SMALL)

    def _cb_done(self, chain: Chain, work: str, tile: int) -> bool:
        dep = chain.cbs.get((work, tile))
        if dep is None:
            return True
        lane, index = dep
        return index <= self._observed_done[lane]

    def _proj_out_reader(self, chain: Chain) -> tuple[int, int] | None:
        handle = self.buffers[chain.layer].surface("proj_out", chain.slot).handle
        return self._surf_reader.get(handle)

    def _ane_deps_done(self, chain: Chain, step: Step) -> bool:
        work, tile = step.work, step.tile
        if work in ("proj", "proj_q"):
            if not self._cb_done(chain, "norm", tile):
                return False
            dep = self._proj_out_reader(chain)
            return dep is None or dep[1] <= self._observed_done[dep[0]]
        if work == "proj_kv":
            return (
                self._cb_done(chain, "norm", tile)
                and self._cb_done(chain, "gather_kv", tile - self._nch)
            )
        if work == "out":
            prev_work = (
                "attn" if self.buffers[chain.layer].role is AttentionRole.FULL else "core"
            )
            return self._cb_done(chain, prev_work, tile)
        if work == "ffn":
            return self._cb_done(chain, "norm2", tile)
        return True

    def _wait_key(self, chain: Chain, step: Step) -> tuple[int, int]:
        work, tile = step.work, step.tile
        deps: list[tuple[int, int]] = []
        if work in ("proj", "proj_q"):
            for dep in (chain.cbs.get(("norm", tile)), self._proj_out_reader(chain)):
                if dep is not None and dep[1] > self._observed_done[dep[0]]:
                    deps.append(dep)
        elif work == "proj_kv":
            for dwork, dtile in (("norm", tile), ("gather_kv", tile - self._nch)):
                dep = chain.cbs.get((dwork, dtile))
                if dep is not None and dep[1] > self._observed_done[dep[0]]:
                    deps.append(dep)
        elif work == "out":
            prev_work = "attn" if self.buffers[chain.layer].role is AttentionRole.FULL else "core"
            dep = chain.cbs.get((prev_work, tile))
            if dep is not None and dep[1] > self._observed_done[dep[0]]:
                deps.append(dep)
        elif work == "ffn":
            dep = chain.cbs.get(("norm2", tile))
            if dep is not None and dep[1] > self._observed_done[dep[0]]:
                deps.append(dep)
        long_deps = [idx for lane, idx in deps if lane == LANE_LONG]
        if long_deps:
            return (1, max(long_deps))
        small_deps = [idx for lane, idx in deps if lane == LANE_SMALL]
        return (0, max(small_deps) if small_deps else 0)

    def _run_block(self, block: Sequence[int]) -> None:
        """跑一个 block：块内各层的链按步骤图互相推进，块尾由 `run` 整段排空。

        `blocks()` 在每个全注意力层之前切开，所以一个块里至多一个全注意力层、且它在第 0 位；
        那个注意力窗口里填的就是本块后面那几个线性层的活（旧引擎的 block 形状，
        `e8_a3.py:2235-2253`）。

        GDN 的递归状态与卷积尾巴是**逐层独立**的，在块开头清零。块之间已经排空，所以这个
        CPU 写不会与任何在飞的 GPU/ANE 工作抢同一张缓冲。
        """
        ntiles = len(self._chunks_list)
        last = len(self.buffers) - 1
        for position, index in enumerate(block):
            self._prev[index] = block[position - 1] if position else None
            entry = self.buffers[index]
            if entry.role is AttentionRole.FULL:
                continue
            if not self._fresh:
                # 共享前缀的尾巴相：状态是 `_restore` 写回的前缀末状态，不能清
                continue
            self.states[self._gdn_slot[index]].array(
                np.float32,
                (self._geometry.l_v_heads, self._geometry.l_k_dim, self._geometry.l_v_dim),
            )[:] = 0
        # 不含全注意力层的块（如第 0 块 `[0,1,2]`）在具备全注意力专用槽时偏移 1 个层位，
        # 落入线性专用槽，保证全注意力与线性槽天然隔离。
        pos_offset = (
            1
            if self._dedicated_full and block and self.buffers[block[0]].role is not AttentionRole.FULL
            else 0
        )
        chains: list[Chain] = []
        for position, index in enumerate(block):
            entry = self.buffers[index]
            dead = self._dead if index == last else 0
            only_tile = self._only_tile if index == last else None
            for par in range(self._nch):
                steps = (
                    attention_steps(
                        ntiles,
                        par,
                        dead=dead,
                        only_tile=only_tile,
                        nch=self._nch,
                    )
                    if entry.role is AttentionRole.FULL
                    else gdn_steps(ntiles, par, nch=self._nch)
                )
                # 池的槽位是按 `CHAINS` 步长分区的（前 `CHAINS` 槽专供全注意力层，其后专供线性层），
                # 即便测试临时把 `self._nch` 切到 1，槽位步长仍须跟池分区一致。
                slot = CHAINS * (position + pos_offset) + par
                chains.append(Chain(layer=index, steps=steps, sets=(slot,), slot=slot, par=par))
        while True:
            progressed = False
            self._refresh_done()
            for chain in chains:
                step = chain.cur()
                if step is None or not self._ready(chain, step):
                    continue
                if step.kind == "ane" and not self._ane_deps_done(chain, step):
                    continue
                self._issue(chain, step)
                chain.advance()
                progressed = True
                self._refresh_done()
            if all(chain.done for chain in chains):
                return
            if not progressed:
                ready_pairs = [
                    (chain, step)
                    for chain in chains
                    if (step := chain.cur()) is not None and self._ready(chain, step)
                ]
                if not ready_pairs:
                    raise NotReadyError("流水线调度死锁：无就绪步骤可推进", block=list(block))
                chosen_chain, chosen_step = min(
                    ready_pairs, key=lambda pair: self._wait_key(pair[0], pair[1])
                )
                self._issue(chosen_chain, chosen_step)
                chosen_chain.advance()

    def _ready(self, chain: Chain, step: Step) -> bool:
        """这一步能不能现在编码。判据只有"会不会读到别人还没写好的东西"：

        - `ane`：整台 ANE 只有一条固件队列、一次一个 eval 在飞，所以前一次没回收就不能发射；
        - `norm`：要读上一层同一瓦片的 `h`，而 `h` 是上一层 `tail` 那一步写的；
        - `core`：本层的递归状态与卷积尾巴是两条奇偶链共用的，所以瓦片 `s` 的 core 必须排在
          瓦片 `s-1` 的 core **编码之后**（lane 1 一条有序队列，编码序即执行序）；
        - `proj`（只出现在线性层）：用**和 `core` 同一个瓦片序 gate**。`proj` 一发射就占住整台
          ANE，而只有本链的 `core(t)` 会回收它 —— 若让 `proj(t)` 跑到 `core(t-1)` 前面，就会
          出现"一条链握着 ANE 等另一条链的 `core(t-1)`"、而另一条握着自己的 `proj` 等 ANE 的环
          （票据 06 实测：4 瓦片、桶 64 时死锁；A1 之前没触发只是步数少、跑得没那么前）。共用
          一个 gate 没有额外代价：ANE 本来就一次只有一个 eval 在飞。
        - `attn`：全序列 K/V 屏障 —— 本层所有瓦片的融合 `gather_kv`（两条链的合计）都得先编码完。
          `gather_q` 直读 `proj_out` 完成归一/RoPE/sigmoid 落入本链环槽位，与 `attn` 在同一条
          lane 0 上连着排（编码序即执行序）。

        其余依赖（`proj` 要读 `norm` 写的 `proj_in`、`out` 要读注意力 / `core` 写的那半……）
        由 `_run_block` 先做非阻塞完成扫描（`e8m_done_count`），未完成时让位给同块就绪链，
        仅在全块无可立即推进步骤时在 `_issue` 里通过 `_wait_for` 精确等到那一个命令缓冲。
        """
        work = step.work
        if step.kind == "ane" and self.buffers[chain.layer].ane.pending:
            return False
        if work == "norm":
            prev = self._prev.get(chain.layer)
            return prev is None or step.tile in self._h[prev]
        if work in ("core", "proj"):
            # `proj` 只在 GDN 层的步表里；`core` 只在 GDN 层。全注意力层的 `proj_kv`/`proj_q`
            # 不在这里：它们的回收步（`gather_kv`/`gather_q`）紧跟在本链下一步、不被任何门挡住。
            return self._core_enc.get(chain.layer, -1) >= step.tile - 1
        if work == "attn":
            return self._gathers.get(chain.layer, 0) >= len(self._chunks_list)
        return True

    def _issue(self, chain: Chain, step: Step) -> None:
        """编码/发射一步。**不阻塞在 ANE 上**：eval 发射后立刻返回，谁消费输出谁回收。"""
        entry = self.buffers[chain.layer]
        work, tile = step.work, step.tile
        if work == "norm":
            self._step_norm(chain, entry, tile)
        elif work in ("proj", "proj_q"):
            self._wait_for(chain, "norm", tile)
            # 任何使用同一张 `proj_out` 的上一片 GPU 读者（`gather_q` 或 `core`）可能仍在读，
            # 而 ANE 写不在任何一条 Metal lane 上，覆写前必须精确等它结算。
            reader = self._proj_out_reader(chain)
            if reader is not None:
                self._need(*reader)
            entry.ane.issue_proc(work, slot=chain.slot)
        elif work == "proj_kv":
            self._wait_for(chain, "norm", tile)
            self._wait_for(chain, "gather_kv", tile - self._nch)
            entry.ane.issue_proc(work, slot=chain.slot)
        elif work == "gather_kv":
            self._step_gather_kv(chain, entry, tile)
        elif work == "gather_q":
            self._step_gather_q(chain, entry, tile)
        elif work == "attn":
            self._step_attn(chain, entry, tile)
        elif work == "core":
            self._step_core(chain, entry, tile)
        elif work == "out":
            self._wait_for(chain, "attn" if entry.role is AttentionRole.FULL else "core", tile)
            entry.ane.issue_proc("out", slot=chain.slot)
        elif work == "norm2":
            self._step_norm2(chain, entry, tile)
        elif work == "ffn":
            self._wait_for(chain, "norm2", tile)
            entry.ane.issue_proc("ffn", slot=chain.slot)
        elif work == "tail":
            self._step_tail(chain, entry, tile)
        else:
            raise ConfigError("未知的 step", work=work, layer=chain.layer)

    # ---- 每一步 -------------------------------------------------------------

    def _pruned_rel(self, layer: int, tile: int) -> int | None:
        """末层唯一存活瓦片内的单列读出偏移；不能裁剪时返回 `None`。"""
        if (not self._skip_dead or self._readout_col is None
                or layer != len(self.buffers) - 1 or self._segw != 0):
            return None
        start, n = self._chunks_list[tile]
        if n <= 1 or not (start <= self._readout_col < start + n):
            return None
        return self._readout_col - start

    def _step_norm(self, chain: Chain, entry: LayerBuffers, tile: int) -> None:
        """`norm`：输入归一化写进 `proj_in`（ANE 投影那一段的入口）。

        全注意力层第二相（下一步为 `proj_q`）同步把本瓦片残差 `x` 搬进 `out_in` 的 x 半区
        （`[core_out, core_out + hidden)`），留在同一条 `LANE_SMALL` 命令缓冲内：
        - `proj_q` 本就等待 `norm` 完成，因此 `out_in` 残差半区在 `attn` 编码前已落盘，
          `out` 等完 `attn` 即可立即发射，彻底消掉原 `_step_out_in` 在 `LANE_SMALL` 队尾的同步阻塞；
        - 必须留在 `LANE_SMALL` 而不是并进 `LANE_LONG`：Metal 默认 `MTLHazardTrackingModeTracked`
          会因 `LANE_SMALL` 写 `self.x` 而把双队列串行化；
        - 第二相首片瓦片前先等本链末片第一相 `gather_kv` 回收，确保 `out_in` 不再被第一相读取。
        """
        start, n = self._chunks_list[tile]
        nxt = chain.steps[chain.ptr + 1] if chain.ptr + 1 < len(chain.steps) else None
        phase2_full = nxt is not None and nxt.work == "proj_q"
        if phase2_full and chain.ptr > 0:
            prev = chain.steps[chain.ptr - 1]
            if prev.work == "gather_kv":
                self._wait_for(chain, "gather_kv", prev.tile)
        kernels.norm_to(
            self._runtime, self.x, entry.weights["input_norm"],
            entry.surface("proj_in", chain.slot),
            stile=n, src_stride=self._cap, eps=EPS, s0=start,
            dst_stride=self._bucket, dst_s0=0,
        )
        if phase2_full:
            rel = self._pruned_rel(chain.layer, tile)
            if rel is not None:
                self._copy(self.x, entry.surface("out_in", chain.slot), nchan=self._hidden,
                           dst_c0=self._core_out, n=1, s0=rel, src_s0=start + rel,
                           src_stride=self._cap, dst_stride=self._bucket, lane=LANE_SMALL)
            else:
                self._copy(self.x, entry.surface("out_in", chain.slot), nchan=self._hidden,
                           dst_c0=self._core_out, n=n, s0=0, src_s0=start,
                           src_stride=self._cap, dst_stride=self._bucket, lane=LANE_SMALL)
        self._commit(chain, LANE_SMALL, "norm", tile)

    def _step_gather_kv(self, chain: Chain, entry: LayerBuffers, tile: int) -> None:
        """`gather_kv`：直读 `proj_kv` 写在 `out_in` 前 `kv_rows` 行的输出，在同命令缓冲内
        完成 V 半区搬运与 K 半区 RMSNorm + 部分 RoPE，直接落入整窗 `kv`（lane 0 编码序即执行序）。
        """
        entry.ane.reap_proc()                    # proj_kv 的输出就在 out_in 的前 kv_rows 行
        start, n = self._chunks_list[tile]
        surf = entry.surface("out_in", chain.slot)
        kv_proj = self._geometry.kv_proj
        self._copy(surf, self.kv,
                   nchan=kv_proj, src_c0=kv_proj, dst_c0=kv_proj,
                   n=n, s0=start,
                   src_stride=self._bucket, dst_stride=self._cap, lane=LANE_LONG)
        kernels.gather_k_prep(
            self._runtime, surf, entry.weights["k_norm"], self._cos, self._sin, self.kv,
            stile=n, s0=0, src_stride=self._bucket, dst_stride=self._cap, dst_s0=start,
            eps=EPS, pos0=0, nka=self._prefix if self._segw else 0, segw=self._segw,
            geometry=self._geometry, lane=LANE_LONG,
        )
        self._commit(chain, LANE_LONG, "gather_kv", tile)
        self._gathers[chain.layer] = self._gathers.get(chain.layer, 0) + 1

    def _step_gather_q(self, chain: Chain, entry: LayerBuffers, tile: int) -> None:
        """`gather_q`：直读 `proj_out` 上的原始 q|gate，完成 RMSNorm + 部分 RoPE + gate sigmoid
        后一次写进 `qg` 的环槽位（`ring_slot`，`dst_stride = self._ring`）。
        """
        entry.ane.reap_proc()                    # proj_q 的输出就在 proj_out 上
        start, n = self._chunks_list[tile]
        slot = ring_slot(tile, self._bucket)
        rel = self._pruned_rel(chain.layer, tile)
        surf = entry.surface("proj_out", chain.slot)
        if rel is not None:
            kernels.gather_q_prep(
                self._runtime, surf, entry.weights["q_norm"], self._cos, self._sin, self.qg,
                stile=1, s0=rel, src_stride=self._bucket, dst_stride=self._ring,
                dst_s0=slot + rel, eps=EPS, pos0=start + rel,
                nka=self._prefix if self._segw else 0, segw=self._segw,
                geometry=self._geometry, lane=LANE_LONG,
            )
        else:
            kernels.gather_q_prep(
                self._runtime, surf, entry.weights["q_norm"], self._cos, self._sin, self.qg,
                stile=n, s0=0, src_stride=self._bucket, dst_stride=self._ring,
                dst_s0=slot, eps=EPS, pos0=start,
                nka=self._prefix if self._segw else 0, segw=self._segw,
                geometry=self._geometry, lane=LANE_LONG,
            )
        self._commit(chain, LANE_LONG, "gather_q", tile)
        self._surf_reader[surf.handle] = (LANE_LONG, self._committed[LANE_LONG])

    def _step_attn(self, chain: Chain, entry: LayerBuffers, tile: int) -> None:
        """`attn`：这一段 query 的注意力，**直写**进本槽位 `out_in` 的前 `core_out` 行
        （旧引擎的 `ia`）。

        直写省掉"先落一条全宽的注意力结果、再搬进面里"那一次搬运 —— 那半区本来就是 `out`
        那一段 ANE 要读的 `[v|x]` 的 v 半，搬到别处再搬回来是白搬（16k 每瓦片 16 MB）。
        """
        start, n = self._chunks_list[tile]
        slot = ring_slot(tile, self._bucket)
        rel = self._pruned_rel(chain.layer, tile)
        if rel is not None:
            self._attention_tile(entry, chain.slot, (start + rel, 1), self.qg, self.kv,
                                 slot + rel, tile=tile, out_s0=rel)
        else:
            self._attention_tile(entry, chain.slot, (start, n), self.qg, self.kv,
                                 slot, tile=tile)
        self._commit(chain, LANE_LONG, "attn", tile)

    def _step_core(self, chain: Chain, entry: LayerBuffers, tile: int) -> None:
        """`core`：GDN 的四段快核，加上这一瓦片的残差搬运（写进 `out_in` 的 x 半）。

        `first` 只对瓦片 0 为真：递归状态与卷积尾巴在这个块开头已经清零，瓦片 0 没有前驱列。
        """
        start, n = self._chunks_list[tile]
        gslot = self._gdn_slot[chain.layer]
        state, tail = self.states[gslot], self.tails[gslot]
        entry.ane.reap_proc()                    # 投影的输出就在 proj_out 上
        self._copy(self.x, entry.surface("out_in", chain.slot), nchan=self._hidden,
                   dst_c0=self._core_out, n=n, s0=0, src_s0=start,
                   src_stride=self._cap, dst_stride=self._bucket)
        if self._segw:
            # 批尾巴（票据 10）：一个瓦片里有好几个槽位，每槽一段列、一份递归状态、一份
            # 卷积尾巴。核的读写都从 `s0` 起，所以先把这一槽的前缀末状态写回，再按该槽的行数
            # 扫自己那段。写状态前必须等上一槽的 gdn 结算（Metal 的编码序管不到主机写）。
            for lo, cnt in self._tile_slots(tile):
                self._runtime.wait(LANE_SMALL)
                if self._slot_fresh:
                    # 独立序列：这个瓦片就是一条完整序列（长度 ≤ 桶宽），状态与卷积尾巴
                    # 都从零起 —— `first=True` 让核把前三列当"不存在"，主机再把两份缓冲清零。
                    state.array(np.uint8)[:] = 0
                    tail.array(np.uint8)[:] = 0
                else:
                    self._restore_layer(chain.layer)
                kernels.gdn(
                    self._runtime, entry.surface("proj_out", chain.slot), state, tail,
                    entry.weights["conv"], entry.weights["a_log"], entry.weights["dt_bias"],
                    entry.weights["norm"], entry.surface("out_in", chain.slot), self.gscratch,
                    stile=self._bucket, cols=cnt, eps=EPS, first=self._slot_fresh,
                    T=self._bucket, out_stride=self._bucket, src_s0=lo, out_s0=lo,
                    fast=True, geometry=self._geometry,
                )
        else:
            kernels.gdn(
                self._runtime, entry.surface("proj_out", chain.slot), state, tail,
                entry.weights["conv"], entry.weights["a_log"], entry.weights["dt_bias"],
                entry.weights["norm"], entry.surface("out_in", chain.slot), self.gscratch,
                # GDN 核里的 `Stile` 既是列界也是**通道步长**（`proj[c*Stile + j]`），所以必须
                # 传桶宽而不是本段的有效列数；`T` 是它不看的多余字段。
                # `first` 只在"新序列的第一个瓦片"上为真：共享前缀的尾巴相沿用前缀的卷积尾巴。
                # `cols=n`：部分瓦片的卷积尾巴要取自最后 3 个**真实**列，而不是桶尾的 padding。
                stile=self._bucket, cols=n, eps=EPS, first=(tile == 0 and self._fresh),
                T=self._bucket, out_stride=self._bucket, fast=True, geometry=self._geometry,
            )
        self._commit(chain, LANE_SMALL, "core", tile)
        self._surf_reader[entry.surface("proj_out", chain.slot).handle] = (
            LANE_SMALL,
            self._committed[LANE_SMALL],
        )
        self._core_enc[chain.layer] = tile

    def _step_norm2(self, chain: Chain, entry: LayerBuffers, tile: int) -> None:
        """`norm2`：`[rmsnorm(out) | out]` 写进 `out_in`（ANE FFN 那一段的入口）。

        `out_in` 就是 `out` 那一段刚读过的那张面（`SET_KEYS` 的复用）：`reap_proc()` 等它
        回收，既是"读 `out_out` 前要看见 ANE 的写"，也是"覆写 `out_in` 前要等 ANE 读完"。
        """
        _, n = self._chunks_list[tile]
        entry.ane.reap_proc()
        rel = self._pruned_rel(chain.layer, tile)
        if rel is not None:
            kernels.norm_residual(
                self._runtime, entry.surface("out_out", chain.slot), entry.weights["post_norm"],
                entry.surface("out_in", chain.slot),
                stile=1, s0=rel, src_stride=self._bucket, eps=EPS,
                dst_stride=self._bucket, dst_s0=rel,
            )
        else:
            kernels.norm_residual(
                self._runtime, entry.surface("out_out", chain.slot), entry.weights["post_norm"],
                entry.surface("out_in", chain.slot),
                stile=n, src_stride=self._bucket, eps=EPS,
                dst_stride=self._bucket, dst_s0=0,
            )
        self._commit(chain, LANE_SMALL, "norm2", tile)

    def _step_tail(self, chain: Chain, entry: LayerBuffers, tile: int) -> None:
        """`tail`：把 `out_out`（FFN 的输出）写回 `x` 的同一列，并把这一瓦片记成"h 已写好"。

        下游层的 `norm` 也在 lane 1、且编码在这之后：编码序即执行序，所以"编码过"就够下游
        读了，这里不必再等这个缓冲结算。
        """
        start, n = self._chunks_list[tile]
        entry.ane.reap_proc()                    # ffn 的输出在 out_out 上
        rel = self._pruned_rel(chain.layer, tile)
        if rel is not None:
            self._copy(entry.surface("out_out", chain.slot), self.x, nchan=self._hidden,
                       n=1, s0=start + rel, src_s0=rel,
                       src_stride=self._bucket, dst_stride=self._cap)
        else:
            self._copy(entry.surface("out_out", chain.slot), self.x, nchan=self._hidden,
                       n=n, s0=start, src_stride=self._bucket, dst_stride=self._cap)
        self._commit(chain, LANE_SMALL, "tail", tile)
        self._h[chain.layer].add(tile)

    def _attention_tile(
        self, entry: LayerBuffers, slot: int, chunk: tuple[int, int],
        qg: MetalBuffer, kv: MetalBuffer, qslot: int, *, tile: int = 0,
        out_s0: int = 0,
    ) -> None:
        """一段 query 的注意力 dispatch；`prefix_noncausal` 的边界若落在这段内就拆两次。

        段内的 query 只受 `nk` 一个上界约束，所以"按段发射"与"整条一次发射"在数值上等价 ——
        `test_metal_chain.py` 的 `prefix ∈ {0,4}` 用例守住这一点。

        两套列号是分开的：`qg` 按环槽位读（`s0 = qslot`、`qgT = self._ring`），`kv` 仍按整窗
        缓存读（`T = self._width`、`nk` 是可见上界）。`k_attn` 早就把这两件事拆成了两个字段。

        输出写进本槽位 `out_in` 的前 `core_out` 行：面里只有桶宽列，所以 `out_s0` 是**段内**
        偏移（拆成
        两次时第二次从 `boundary - start` 列接着写），`out_stride` 必须显式传桶宽
        （传 0 的话核会退回 `Stile`，而那时 `Stile` 只是这一段的有效列数）。
        """
        start, n = chunk
        end = start + n
        out = entry.surface("out_in", slot)
        # 批尾巴（票据 10）：query 行按槽位只看 `[0, prefix)` + 自己那 `cnt_j` 行。`qseq` 是这
        # 一调用第一行 query 的**序列列号**（qg 成环后 `s0` 只是环槽位，不是位置）。
        rule: dict = {}
        if self._segw:
            rule = dict(nka=self._prefix, segw=self._segw, nkw_slots=self._slot_table(tile))
            if self._slot_prefix:
                # 独立序列合批：每槽自己的前缀长度（打包时一格里有好几条）。
                rule["pcap_slots"] = self._slot_prefix_table(tile)
        # M3：causal 时这一段的可见上界就是它自己的末列（末行的位置 + 1）。双向时是全长。
        # `caus` 交给核里按行再收 —— 两件事分开：这个上界省掉整块看不见的 key 块，按行的项
        # 才给出三角。共享前缀的两刀同理：前一半的上界就是 `prefix`（= `boundary`）。
        caus = 1 if self._causal else 0
        top = end if self._causal else self._length
        if self._prefix <= 0 or self._prefix >= self._length:
            kernels.attention(
                self._runtime, qg, kv, out, self.attn_scratch,
                T=self._cap, stile=n, nk=top, nq=n, s0=qslot, qgT=self._ring,
                out_stride=self._bucket, out_s0=out_s0, fast=True, geometry=self._geometry,
                qseq=start, caus=caus, **rule,
            )
            return
        # 边界钳在本段内：前缀整段落在本段之前时（`prefix <= start`）这整段都是 query 侧，
        # `nk` 取全长；原先把 `s0` 退回 `prefix` 会在邻段上重复算一遍同样的列。
        boundary = min(end, max(start, self._prefix))
        if start < boundary:
            kernels.attention(
                self._runtime, qg, kv, out, self.attn_scratch,
                T=self._cap, stile=boundary - start, nk=self._prefix, nq=boundary - start,
                s0=qslot, qgT=self._ring, out_stride=self._bucket, out_s0=out_s0, fast=True,
                geometry=self._geometry, qseq=start, caus=caus, **rule,
            )
        if boundary < end:
            kernels.attention(
                self._runtime, qg, kv, out, self.attn_scratch,
                T=self._cap, stile=end - boundary, nk=top, nq=end - boundary,
                s0=qslot + (boundary - start), qgT=self._ring, out_stride=self._bucket,
                out_s0=out_s0 + (boundary - start), fast=True, geometry=self._geometry,
                qseq=boundary, caus=caus, **rule,
            )

    # ------------------------------------------------------------------ 收尾

    def set_rope(self, cos: np.ndarray, sin: np.ndarray) -> None:
        """把本请求的 RoPE 表盖到前 `cos.shape[0]` 行（`[width, rotary_dim/2]` 的前缀）。

        带图的题面三轴位置不同（`models/vision/merge.mrope_positions`），而核是从缓冲里按列号
        读表的，所以表必须逐请求更新。只盖用得到的那几行是够的（核按 `pos < length` 取址），
        但**盖过之后要负责盖回去**：这张表是缓冲，下一次纯文本请求若沿用就会拿图像位置算文本
        token（实测会让文本 logits 变）。调用方（`SplitChain._prepare_rope`）用 `_rope_dirty`
        记着写过多少行，恢复时盖上同样的行数。
        """
        rows = int(cos.shape[0])
        if rows > self._rope_rows or cos.shape[1] != self._rope_half:
            raise ValueError(
                f"RoPE 表形状 {tuple(cos.shape)} 与流水线的 "
                f"({self._rope_rows}, {self._rope_half}) 不符")
        self._cos.array(np.float32, (self._rope_rows, self._rope_half))[:rows] = np.asarray(
            cos, np.float32)
        self._sin.array(np.float32, (self._rope_rows, self._rope_half))[:rows] = np.asarray(
            sin, np.float32)

    def last_hidden(self, length: int) -> np.ndarray:
        """最后一层的最后一条 token（`[hidden]` fp32），供 norm + 读出。"""
        view = self._last.array(np.float16, (self._hidden, self._cap))
        return np.asarray(view[:, length - 1], np.float32)

    def hidden_rows(self, length: int) -> np.ndarray:
        """最后一层的**全部** `length` 个位置（`[length, hidden]` fp32）。

        `_last` 是整张 `[hidden, cap]` 画布，所以整段都在，只是平时只取末位。逐位置对拍
        （numpy 链 vs Metal 链）与逐层 trace 需要这一份；numpy 那条路本来给的就是整段。
        """
        view = self._last.array(np.float16, (self._hidden, self._cap))
        return np.asarray(view[:, :length].T, np.float32)

    def hidden_row(self, index: int) -> np.ndarray:
        """最后一层的第 `index` 个位置（`[hidden]` fp32）。

        `last_hidden` 取末列、`hidden_rows` 取整段；这是第三种：协议把读出钉在一个**不是末位**
        的标记上（`pplx` v1.2 的 `<|fim_suffix|>` 后面还有模板补的 assistant 头），只要那一列。
        整段读回在 16k 上是 164 MB / 87 ms，一列是 0.02 ms。
        """
        view = self._last.array(np.float16, (self._hidden, self._cap))
        return np.asarray(view[:, int(index)], np.float32)

    def close(self) -> None:
        residency, self._residency = getattr(self, "_residency", None), None
        if residency is not None:
            residency.finish()          # 先收尾装卸线程：它们可能正在重绑下面的面
        for entry in self.buffers:
            entry.free()
        self.buffers.clear()
        # 解绑池里的面：必须在它们的所有者 `SurfaceSet.free()` 之前（`e8m_wrap` 的缓存
        # 按 IOSurface 指针键，地址会被下一次分配复用）。别名/共享面按对象去重解绑一次。
        seen_wrapped: set[int] = set()
        for wrapped in self._wrapped:
            for buffer in wrapped.values():
                if id(buffer) not in seen_wrapped:
                    seen_wrapped.add(id(buffer))
                    buffer.free()
            wrapped.clear()
        self._wrapped.clear()
        self._free_tail_hidden()
        for name in ("x", "qg", "kv", "gscratch", "attn_scratch", "_cos", "_sin"):
            buffer = getattr(self, name, None)
            if buffer is not None:
                buffer.free()
        for name in ("states", "tails"):
            for buffer in getattr(self, name, None) or ():
                buffer.free()
