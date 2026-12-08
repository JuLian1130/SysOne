"""ANE program 的生成与装载：一层的三段 ANE 计算（投影 / 输出投影+残差 / 融合 FFN）。

MIL 文本与旧引擎 `e8_ane.layer_mil` 的三个 func 同形（`docs/ANE/anebench/e8_ane.py`），
区别只在于把 hidden / ffn / S 参数化 —— 旧引擎把 `HID=2048`、`FFN=6144` 写死在文本里。
形状参数化是 4B 复用的前提，也让对拍能用真实的 (2048 → 6144) 权重。

两种装载形态：
- `AneProgram`：一个 program 一个 func，M2.1 的逐段对拍用它（每段独立装载/执行，便于隔离误差）。
- `AneLayer`：一个 program 三个 procedure（`main` / `p1` / `p2`，与旧引擎同序），M2.2 的
  pipeline 用它 —— 一次 `load` 拿到整层，省掉两次装载与两次 program 切换。

编译缓存分两层，别混：
- **aned 的 lowering 缓存**：`e8_compiled_exists` 能查到，`e8_load_warm` 命中即跳过编译。
  它跨进程、不跨 aned 重启，驱逐策略不透明，所以只能当"省时间"，不能当产物存储。
- **我们自己的产物目录**（`ProgramFiles`）：`program.mil` + `weights.bin` + `sidecar.json`，
  sidecar 记录 MIL 与 blob 的 sha256，用来判断"这份产物还是不是当前这份 MIL"。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from ...domain.work import ffn_segments  # 规则只有一份，装配（models）与编译（devices）共用
from ...errors import ConfigError, NotReadyError
from ...weights.packing.ane_blob import BlobEntry
from .runtime import AneRuntime, Surface

# 旧引擎的 buildInfo；ANE 的 MIL 前端要它，缺了会 compile 失败。
BUILD_INFO = (
    '[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3510.2.1"}, '
    '{"coremlc-version", "3505.4.1"}, {"coremltools-component-milinternal", ""}, '
    '{"coremltools-version", "9.0"}})]\n'
)

# ANE 的 program 形状是静态的，所以 S 分桶：1024 是单桶原生尺寸（4096 由 4 个 1024 拼，
# 见 `docs/ANE/prefill-engine-design.md`）。
S_NATIVE = 1024

SIDECAR_NAME = "sidecar.json"
MIL_NAME = "program.mil"
BLOB_NAME = "weights.bin"

# 产物的"版本盐"。MIL 生成、blob 布局或量化规则只要有一处改了，就把这个数 +1：
# sidecar 里记着它，与当前代码不一致的旧产物会被重算，而不是被悄悄当成最新的那份。
#
# 2：全注意力层的投影拆成 q/kv 两段（票据 06）—— 同一层目录里的旧 MIL 有 3 个 procedure，
#    与新的 `PROCS_SPLIT` 对不上，必须重建。
# 3：blob 的 int8 码可以来自检查点自己（row-int8 容器）而不是每次现量化。对 bf16 检查点
#    产物逐字节不变，但对 row-int8 检查点会变 —— 而"权重文件没换、量化开关没变"的 sidecar
#    认不出这个差别，所以必须靠版本盐把旧产物判掉。
ARTIFACT_VERSION = 3

# 一层的 procedure 序号。两层形态（票据 06）：
# - 线性层（以及 numpy 逐段对拍）：投影是一整段，序号与旧引擎一致（proj/out/ffn = 0/1/2）；
# - 全注意力层：投影拆成 q 段 + kv 段，`out`/`ffn` 的序号不动，kv 段排在最后。
# 两套里 `out`/`ffn` 都是 1/2，所以 `PROCS` 单独留一份给"没拆"的形态。
PROCS = {"proj": 0, "out": 1, "ffn": 2}
PROCS_SPLIT = {"proj_q": 0, "out": 1, "ffn": 2, "proj_kv": 3}

# 一个 (program, procedure) 能绑几套面。dylib 把请求按 `proc * 8 + slot` 键起来
# （`e8_ane.m:386`），所以槽位号只能落在 0..7 —— 写成 8 会撞到下一个 procedure。
MAX_SLOTS = 8


def _conv(
    tag: str,
    *,
    cin: int,
    cout: int,
    s: int,
    entry: BlobEntry,
    src: str,
    out: str,
) -> list[str]:
    """一个从 blob 取权重的 1×1 conv；int8 走向量化形式。"""
    lines = [
        f'        string {tag}_pt = const()[name = string("{tag}_pt"), val = string("valid")];',
        f'        tensor<int32, [2]> {tag}_st = const()[name = string("{tag}_st"), '
        f"val = tensor<int32, [2]>([1, 1])];",
        f'        tensor<int32, [4]> {tag}_pd = const()[name = string("{tag}_pd"), '
        f"val = tensor<int32, [4]>([0, 0, 0, 0])];",
        f'        tensor<int32, [2]> {tag}_dl = const()[name = string("{tag}_dl"), '
        f"val = tensor<int32, [2]>([1, 1])];",
        f'        int32 {tag}_g = const()[name = string("{tag}_g"), val = int32(1)];',
    ]
    path = 'string("@model_path/weights.bin")'
    if entry.quantized:
        if entry.scale_offset is None:
            raise NotReadyError("int8 权重缺少 scale 条目", tensor=entry.name)
        lines.append(
            f'        tensor<fp16, [{cout}, {cin}, 1, 1]> {tag}_w = '
            f'constexpr_affine_dequantize()[axis = int32(0), name = string("{tag}_w"), '
            f"quantized_data = tensor<int8, [{cout}, {cin}, 1, 1]>("
            f"BLOBFILE(path = {path}, offset = uint64({entry.offset}))), "
            f"scale = tensor<fp16, [{cout}]>(BLOBFILE(path = {path}, "
            f"offset = uint64({entry.scale_offset}))), zero_point = int8(0)];"
        )
    else:
        lines.append(
            f'        tensor<fp16, [{cout}, {cin}, 1, 1]> {tag}_w = const()[name = '
            f'string("{tag}_w"), val = tensor<fp16, [{cout}, {cin}, 1, 1]>('
            f"BLOBFILE(path = {path}, offset = uint64({entry.offset})))];"
        )
    lines.append(
        f'        tensor<fp16, [1, {cout}, 1, {s}]> {out} = conv(dilations = {tag}_dl, '
        f"groups = {tag}_g, pad = {tag}_pd, pad_type = {tag}_pt, strides = {tag}_st, "
        f'weight = {tag}_w, x = {src})[name = string("{out}")];'
    )
    return lines


def _slice(tag: str, *, begin: int, size: int, s: int, src: str, out: str) -> list[str]:
    return [
        f'        tensor<int32, [4]> {tag}_b = const()[name = string("{tag}_b"), '
        f"val = tensor<int32, [4]>([0, {begin}, 0, 0])];",
        f'        tensor<int32, [4]> {tag}_sz = const()[name = string("{tag}_sz"), '
        f"val = tensor<int32, [4]>([1, {size}, 1, {s}])];",
        f'        tensor<fp16, [1, {size}, 1, {s}]> {out} = slice_by_size(begin = {tag}_b, '
        f' size = {tag}_sz, x = {src})[name = string("{out}")];',
    ]


def _func(name: str, *, func_input: str, body: list[str], ret: str = "y") -> str:
    out = [f"    func {name}<ios18>({func_input}) {{\n"]
    out.extend(line + "\n" for line in body)
    out.append(f"    }} -> ({ret});\n")
    return "".join(out)


def _program(funcs: list[str]) -> str:
    return f"program(1.3)\n{BUILD_INFO}{{\n" + "".join(funcs) + "}\n"


def _proj_body(*, hidden: int, cout: int, s: int, entry: BlobEntry) -> list[str]:
    return _conv("p", cin=hidden, cout=cout, s=s, entry=entry, src="x", out="y")


def _out_body(*, hidden: int, core_out: int, s: int, entry: BlobEntry) -> list[str]:
    """入口是 `[v(core_out) | r(hidden)]`：**只有 v** 过 1×1 conv，r 直接加回去。

    2B 上 `core_out == hidden`，入口看起来像"两段等宽"；4B 是 `4096 + 2560`。
    切片的第二个字段是**宽度**（不是"另一半的起点"），所以 v 的宽度必须传 `core_out`。
    """
    return (
        _slice("sv", begin=0, size=core_out, s=s, src="x", out="v")
        + _slice("sr", begin=core_out, size=hidden, s=s, src="x", out="r")
        + _conv("o", cin=core_out, cout=hidden, s=s, entry=entry, src="v", out="ov")
        + [f'        tensor<fp16, [1, {hidden}, 1, {s}]> y = '
           f'add(x = ov, y = r)[name = string("y")];']
    )


def _ffn_body(*, hidden: int, ffn: int, s: int, entries: Mapping[str, BlobEntry]) -> list[str]:
    segments = ffn_segments(hidden, ffn)
    missing = [f"down{i}" for i in range(len(segments)) if f"down{i}" not in entries]
    if "gate" not in entries or "up" not in entries or missing:
        raise NotReadyError("FFN 权重不全", missing=sorted(set(missing)) or ["gate/up"])

    body = (
        _slice("sx", begin=0, size=hidden, s=s, src="x", out="xn")
        + _slice("sr", begin=hidden, size=hidden, s=s, src="x", out="r")
        + _conv("g", cin=hidden, cout=ffn, s=s, entry=entries["gate"], src="xn", out="gt")
        + _conv("u", cin=hidden, cout=ffn, s=s, entry=entries["up"], src="xn", out="up")
        + [f'        tensor<fp16, [1, {ffn}, 1, {s}]> gs = '
           f'silu(x = gt)[name = string("gs")];',
           f'        tensor<fp16, [1, {ffn}, 1, {s}]> h = '
           f'mul(x = gs, y = up)[name = string("h")];']
    )
    # 每段一条 conv、各自累加：`down_proj @ h = Σ_i down_i @ h_i`，段长由 `ffn_segments` 定。
    for i, columns in enumerate(segments):
        size = columns.stop - columns.start
        body += _slice(f"d{i}", begin=columns.start, size=size, s=s, src="h", out=f"h{i}")
        body += _conv(f"k{i}", cin=size, cout=hidden, s=s, entry=entries[f"down{i}"],
                      src=f"h{i}", out=f"y{i}")
    acc = "y0"
    for i in range(1, len(segments)):
        nxt = f"s{i}" if i < len(segments) - 1 else "s"
        body.append(f'        tensor<fp16, [1, {hidden}, 1, {s}]> {nxt} = '
                    f'add(x = {acc}, y = y{i})[name = string("{nxt}")];')
        acc = nxt
    body.append(f'        tensor<fp16, [1, {hidden}, 1, {s}]> y = '
                f'add(x = {acc}, y = r)[name = string("y")];')
    return body


def projection_mil(*, hidden: int, cout: int, s: int, entry: BlobEntry) -> str:
    """投影 program（旧引擎 proc 0）：`[1, hidden, 1, s]` → `[1, cout, 1, s]`。"""
    if hidden <= 0 or cout <= 0 or s <= 0:
        raise NotReadyError("MIL 形状必须为正", hidden=hidden, cout=cout, s=s)
    return _program([_func("main", func_input=f"tensor<fp16, [1, {hidden}, 1, {s}]> x",
                           body=_proj_body(hidden=hidden, cout=cout, s=s, entry=entry))])


def out_mil(*, hidden: int, core_out: int, s: int, entry: BlobEntry) -> str:
    """输出投影 + 残差（旧引擎 proc 1）：输入是 `[core_out | hidden]` 两段拼接。"""
    if hidden <= 0 or core_out <= 0 or s <= 0:
        raise NotReadyError("MIL 形状必须为正", hidden=hidden, core_out=core_out, s=s)
    return _program([_func(
        "main", func_input=f"tensor<fp16, [1, {core_out + hidden}, 1, {s}]> x",
        body=_out_body(hidden=hidden, core_out=core_out, s=s, entry=entry),
    )])


def ffn_mil(*, hidden: int, ffn: int, s: int, entries: Mapping[str, BlobEntry]) -> str:
    """融合 FFN（旧引擎 proc 2）：gate/up → silu×up → K 切分的 down → 残差。

    `entries` 的键是 `gate`、`up`、`down0`..`down{n-1}`，切分由 `ffn_segments()` 定
    （mude 3 段等长 2048；4B 是 2560/2560/2560/1536）。
    """
    if hidden <= 0 or s <= 0:
        raise NotReadyError("MIL 形状必须为正", hidden=hidden, s=s)
    return _program([_func("main", func_input=f"tensor<fp16, [1, {2 * hidden}, 1, {s}]> x",
                           body=_ffn_body(hidden=hidden, ffn=ffn, s=s, entries=entries))])


def layer_mil(
    *,
    hidden: int,
    core_out: int,
    cout: int,
    ffn: int,
    s: int,
    entries: Mapping[str, BlobEntry],
    split: bool = False,
) -> str:
    """一整层的 MIL：`main`（投影）、`p1`（输出投影+残差）、`p2`（融合 FFN）。

    `entries` 的键是 `proj`、`o`、`gate`、`up`、`down0`..`down{parts-1}`；三个 func 的
    procedure 序号与旧引擎一致（`PROCS`），`AneLayer` 用它来 `attach` / `eval`。`core_out`
    是 `o` 的输入行数（2B 恰等于 `hidden`、4B 是 4096），也是 `p1` 入口 `[v | residual]`
    里 v 的宽度。

    `split=True` 时投影拆成两段（票据 06）：`main` 只算 `[q|gate]`（`qg_rows` 行）、`p3`
    只算 `[k|v]`（`kv_rows` 行），权重键换成 `proj_q` / `proj_kv`。两段权重仍是**同一块
    投影按行切开的两份**（int8 按行量化，切行不动 scale），所以 blob 与 ANE 常驻权重一分
    不多 —— 它换到的是 `qg` 可以成环（q 只活一个瓦片，见 `schedule.attention_steps`）。
    """
    if hidden <= 0 or core_out <= 0 or cout <= 0 or s <= 0:
        raise NotReadyError("MIL 形状必须为正", hidden=hidden, core_out=core_out,
                            cout=cout, s=s)
    if split:
        missing = [key for key in ("proj_q", "proj_kv") if key not in entries]
        if missing:
            raise NotReadyError("拆投影的整层 MIL 缺少投影权重", missing=missing)
        q_rows = int(entries["proj_q"].shape[0])
        kv_rows = int(entries["proj_kv"].shape[0])
        if q_rows <= 0 or kv_rows <= 0 or q_rows + kv_rows != cout:
            # 两段加起来必须正好是原来的 cout：少一行会静默丢通道，多的行会盖到别的段。
            raise NotReadyError("拆投影的两段行数之和不等于 cout",
                                q=q_rows, kv=kv_rows, cout=cout)
        return _program([
            _func("main", func_input=f"tensor<fp16, [1, {hidden}, 1, {s}]> x",
                  body=_conv("p", cin=hidden, cout=q_rows, s=s, entry=entries["proj_q"],
                             src="x", out="y")),
            _func("p1", func_input=f"tensor<fp16, [1, {core_out + hidden}, 1, {s}]> x",
                  body=_out_body(hidden=hidden, core_out=core_out, s=s,
                                 entry=entries["o"])),
            _func("p2", func_input=f"tensor<fp16, [1, {2 * hidden}, 1, {s}]> x",
                  body=_ffn_body(hidden=hidden, ffn=ffn, s=s, entries=entries)),
            _func("p3", func_input=f"tensor<fp16, [1, {hidden}, 1, {s}]> x",
                  body=_conv("kv", cin=hidden, cout=kv_rows, s=s, entry=entries["proj_kv"],
                             src="x", out="y")),
        ])
    if "proj" not in entries or "o" not in entries:
        raise NotReadyError("整层 MIL 缺少投影或输出投影权重", keys=sorted(entries))
    return _program([
        _func("main", func_input=f"tensor<fp16, [1, {hidden}, 1, {s}]> x",
              body=_proj_body(hidden=hidden, cout=cout, s=s, entry=entries["proj"])),
        _func("p1", func_input=f"tensor<fp16, [1, {core_out + hidden}, 1, {s}]> x",
              body=_out_body(hidden=hidden, core_out=core_out, s=s, entry=entries["o"])),
        _func("p2", func_input=f"tensor<fp16, [1, {2 * hidden}, 1, {s}]> x",
              body=_ffn_body(hidden=hidden, ffn=ffn, s=s, entries=entries)),
    ])


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _recorded_hashes(payload: dict) -> tuple[str, str, str] | None:
    """sidecar 里记的三段身份哈希（`e8_load_fast` 用）；格式不对就当没记。"""
    recorded = payload.get("descriptor_hashes")
    if isinstance(recorded, list) and len(recorded) == 3 and all(
            isinstance(item, str) and item for item in recorded):
        return tuple(recorded)                      # type: ignore[return-value]
    return None


@dataclass(frozen=True)
class ProgramFiles:
    """一份落在磁盘上的编译产物。`reused` 表示 sidecar 与当前 MIL/blob 一致。"""

    directory: Path
    mil_path: Path
    blob_path: Path
    sidecar_path: Path
    mil: str
    s: int
    reused: bool
    descriptor_hashes: tuple[str, str, str] | None = None

    def load(self, runtime: AneRuntime, name: str) -> None:
        """装载。身份哈希记过就走 `load_fast`（~1 ms，免掉 ~28 ms 的权重内容哈希），
        否则先 `load_warm`/`load`，再把 dylib 自己算的三段哈希记进 sidecar。

        快路失败（aned 缓存被驱逐、dylib 没这条入口）只回落，不抛异常 —— 与改之前的行为
        一字不差，只是慢一次。
        """
        if self.descriptor_hashes and runtime.load_fast(
                name, self.mil, self.blob_path, self.descriptor_hashes):
            return
        if self.reused:
            runtime.load_warm(name, self.mil, self.blob_path)
        else:
            runtime.load(name, self.mil, self.blob_path)
        if not self.descriptor_hashes:
            try:
                hashes = runtime.descriptor_hashes(self.mil, self.blob_path)
            except NotReadyError:
                return          # 记不下来就当没有快路：以后每一次都走 load_warm
            # frozen 只挡"外面改身份"；这一格是派生缓存（aned 给的身份哈希）。记下来就地
            # 更新，否则同一进程里每一次换窗重装都要再算一次 ~26 ms。
            object.__setattr__(self, "descriptor_hashes", hashes)
            self._record_hashes(hashes)

    def _record_hashes(self, hashes: tuple[str, str, str]) -> None:
        """把三段身份哈希写回 sidecar（产物内容没变，所以其余字段原样保留）。

        sidecar 的 `mil_sha256` 就是这份 MIL 的身份：对不上说明文件被换过，不写。
        """
        try:
            payload = json.loads(self.sidecar_path.read_text())
        except (OSError, ValueError):
            return
        if payload.get("mil_sha256") != _sha256(self.mil.encode()):
            return
        payload["descriptor_hashes"] = list(hashes)
        try:
            self.sidecar_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
        except OSError:
            return


def write_program(
    directory: str | Path,
    *,
    mil: str,
    blob: bytes,
    s: int,
    meta: dict | None = None,
    source: dict | None = None,
) -> ProgramFiles:
    """把 MIL 与 blob 落盘，sidecar 写内容哈希；目录里内容没变就复用。

    `source` 是"这份产物是从哪份权重来的"的身份（`cached_program` 只比它，不比哈希），
    `meta` 是给人看与给调用方回读字段用的（层号、cout 等）。`reused=True` 不代表 aned
    一定命中，只代表"这份文件就是这份 MIL 的产物"。
    """
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    mil_path = root / MIL_NAME
    blob_path = root / BLOB_NAME
    sidecar_path = root / SIDECAR_NAME

    mil_hash = _sha256(mil.encode())
    blob_hash = _sha256(blob)
    previous: dict = {}
    try:
        previous = json.loads(sidecar_path.read_text())
    except (OSError, ValueError):
        previous = {}
    reused = bool(
        mil_path.is_file()
        and blob_path.is_file()
        and previous.get("mil_sha256") == mil_hash
        and previous.get("blob_sha256") == blob_hash
        and previous.get("s") == int(s)
    )
    # 身份哈希（`load_fast` 用）只在内容没变时继承：blob 一换，aned 给的那三段就不认了。
    payload = {
        "version": ARTIFACT_VERSION,
        "s": int(s),
        "mil_sha256": mil_hash,
        "blob_sha256": blob_hash,
        "meta": meta or {},
        "source": source,
        "descriptor_hashes": previous.get("descriptor_hashes") if reused else None,
    }
    # sidecar 与这一份记录不等（比如多了一个 `source` 字段）时也要重写：缓存靠它认身份，
    # 只在内容变化时写会让"内容没变、身份刚补上"的那一次永远错过。
    stale = previous != payload
    if not reused:
        mil_path.write_text(mil)
        blob_path.write_bytes(blob)
    if not reused or stale:
        sidecar_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return ProgramFiles(
        directory=root,
        mil_path=mil_path,
        blob_path=blob_path,
        sidecar_path=sidecar_path,
        descriptor_hashes=_recorded_hashes(payload),
        mil=mil,
        s=int(s),
        reused=reused,
    )


def cached_program(directory: str | Path, *, source: dict, s: int) -> ProgramFiles | None:
    """目录里的产物已经就是 `source` 的产物时，直接按它复用；否则 `None`。

    这里**不比 blob / MIL 的哈希**：那两个哈希要先算出来才知道，而缓存的意义正是不再算
    它们（`build_blob` 在本机要 6 s，读一遍 fp16 权重再加 2.4 s）。代价是 `source` 必须
    覆盖一切会改变产物的输入：权重文件的身份（路径、大小、mtime）、层号、层类型、几何、
    桶宽、量化开关，以及 `ARTIFACT_VERSION`。
    """
    root = Path(directory)
    mil_path = root / MIL_NAME
    blob_path = root / BLOB_NAME
    sidecar_path = root / SIDECAR_NAME
    if not (mil_path.is_file() and blob_path.is_file() and sidecar_path.is_file()):
        return None
    try:
        payload = json.loads(sidecar_path.read_text())
    except (OSError, ValueError):
        return None
    if payload.get("version") != ARTIFACT_VERSION:
        return None
    if payload.get("s") != int(s) or payload.get("source") != source:
        return None
    return ProgramFiles(
        directory=root,
        mil_path=mil_path,
        blob_path=blob_path,
        sidecar_path=sidecar_path,
        mil=mil_path.read_text(),
        s=int(s),
        reused=True,
        descriptor_hashes=_recorded_hashes(payload),
    )


# 每个 procedure 用哪两张面：`(输入, 输出)`，键都进 `SurfaceSet.surfaces`。
#
# `ffn` 与 `out` 共用同一对 io 面，是旧引擎的形状（`docs/ANE/anebench/e8_a3.py:590-610`
# 的 4 张面：`io_a` 先装 `[v|x]` 喂 `out`，再被 `k_norm_resid` 覆写成 `[xn|y]` 喂 `ffn`）。
# 两段的入口都是 `2*hidden` 行、出口都是 `hidden` 行，形状本来就一样，共用省掉每套 6144 行。
# 复用是安全的：`norm2` 覆写 `out_in` 之前已经 `reap_proc()` 等到 `out` 那一次 eval 回收，
# 而 `ffn` 发射前又等到了 `norm2` 的命令缓冲（见 `pipeline._issue` / `_step_norm2`）。
SET_KEYS = {
    "proj": ("proj_in", "proj_out"),
    # 拆投影（票据 06）：q 段落进 `proj_out`，kv 段落进 `out_in` 的前 `kv_rows` 行。借 `out_in`
    # 是安全的：它在**第一相**写、`attn` 到**第二相**才覆写同一张面的前 `hidden` 行，而那时
    # kv 早被 `gather_kv` 搬走了 —— 换成第三张面反而要多花 8 套 × `kv_rows × 桶宽`。
    "proj_q": ("proj_in", "proj_out"),
    "proj_kv": ("proj_in", "out_in"),
    "out": ("out_in", "out_out"),
    "ffn": ("out_in", "out_out"),
}


class SurfaceSet:
    """一层三段计算要的四张 IOSurface，绑成一套。

    这套面**不归某个 program 所有**，因为所有权换来的东西没有用：ANE 只有一条固件队列、
    一次只有一个 eval 在飞，所以 20 层可以轮流用同一套面。旧引擎正是这么做的
    （`docs/ANE/anebench/e8_ane.py:564-591`：20 层共享一套，省掉 0.9 GB）。池里放多套的
    唯一理由是**相邻两层不能同时用同一套**：第 i 层的 ANE 还在读 `proj_in` 时，第 i+1 层的
    `norm` 要往另一套里写 —— 双链驱动按 (层, 瓦片奇偶) 各分一套，见第 3 步。

    谁开谁关：`AneLayer` 借用的池由调用方 `free()`。`close()` 里先卸载 program 再释放面
    （卸载会 CFRelease 掉每次 `attach` 时给面加的引用，面才真的回收）。
    """

    def __init__(
        self,
        runtime: AneRuntime,
        *,
        hidden: int,
        core_out: int,
        cout: int,
        s: int,
        proj_out: Surface | None = None,
        own_proj_out: bool = True,
    ) -> None:
        self.hidden = int(hidden)
        self.core_out = int(core_out)
        self.cout = int(cout)
        self.s = int(s)
        # `out_in` 有两种写入形态：`[v(core_out) | x(hidden)]` 喂 out、`[xn | y]`（`2×hidden`）
        # 喂 ffn，同一块内存先后覆写 —— 所以行数取两者较大。2B 上两者都是 4096；
        # 4B 是 `4096 + 2560 = 6656` 对 `5120`，按旧的 `2*hidden` 会少 1536 行。
        self.out_in_rows = max(self.core_out + self.hidden, 2 * self.hidden)
        self._owned: list[Surface] = []
        self.surfaces: dict[str, Surface] = {}
        try:
            # `proj_in` 与 `out_out` 均为 `hidden × s` fp16 且单链内生命周期严格互斥：
            # `proj` 读完 `proj_in`（在 `core` / `gather_*` 回收）后 `out`/`ffn` 才写 `out_out`，
            # 下一片 `norm` 写 `proj_in` 与上一片 `tail` 读 `out_out` 同在 `LANE_SMALL` FIFO 有序。
            io_hid = runtime.surface(self.hidden * self.s * 2)
            self._owned.append(io_hid)
            out_in = runtime.surface(self.out_in_rows * self.s * 2)
            self._owned.append(out_in)
            if proj_out is None:
                proj_out = runtime.surface(self.cout * self.s * 2)
                self._owned.append(proj_out)
            elif own_proj_out:
                self._owned.append(proj_out)
            self.surfaces["proj_in"] = io_hid
            self.surfaces["out_out"] = io_hid
            self.surfaces["out_in"] = out_in
            self.surfaces["proj_out"] = proj_out
        except BaseException:
            self.free()
            raise

    def free(self) -> None:
        for surface in self._owned:
            surface.free()
        self._owned.clear()
        self.surfaces.clear()


class AneProgram:
    """装载好的单 func program：输入/输出各一张 IOSurface，零拷贝进出。

    `cin` / `cout` 是 MIL 里声明的通道数（投影是 hidden→cout，out/ffn 是 2×hidden→hidden）。
    `run()` 返回 (输出 fp16 `[cout, s]`, 设备毫秒数)，调用方负责比较数值。
    """

    def __init__(
        self,
        runtime: AneRuntime,
        files: ProgramFiles,
        *,
        name: str,
        cin: int,
        cout: int,
        s: int,
    ) -> None:
        self._runtime = runtime
        self.name = name
        self.cin = int(cin)
        self.cout = int(cout)
        self.s = int(s)
        files.load(runtime, name)
        self._in: Surface = runtime.surface(self.cin * self.s * 2)
        try:
            self._out: Surface = runtime.surface(self.cout * self.s * 2)
        except NotReadyError:
            self._in.free()
            raise
        runtime.attach(name, 0, self._in, self._out)

    def run(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        """`x` 是 `[cin, s]` fp16；返回 `[cout, s]` fp16 与设备时间（ms）。"""
        view = self._in.array(np.float16, (1, self.cin, 1, self.s))
        view[...] = np.asarray(x, dtype=np.float16).reshape(1, self.cin, 1, self.s)
        ms = self._runtime.eval(self.name, 0)
        if ms < 0:
            raise NotReadyError("ANE 执行失败", program=self.name, reason=self._runtime.error())
        out = self._out.array(np.float16, (1, self.cout, 1, self.s)).reshape(self.cout, self.s)
        return out.copy(), ms

    def close(self) -> None:
        self._runtime.unload(self.name)
        self._in.free()
        self._out.free()


class AneLayer:
    """一层装成一个 program：投影 / 输出投影+残差 / 融合 FFN（三个 procedure）。

    四张 IOSurface 各管一个 stream 边界：ANE 写投影结果 → GPU 读它、写注意力输出 →
    ANE 读 `[attn | residual]` 算 out → GPU 再读 → ANE 读 `[xn | residual]` 算 FFN。
    与 `AneProgram` 相比省掉两次 `load` 与两次 program 切换（旧引擎也是这个形态）。

    `out` 与 `ffn` 共用后两张面（`SET_KEYS`），所以 `[attn | residual]` 与 `[xn | residual]`
    是同一块内存的先后两次覆写 —— 与旧引擎的 `io_a` 完全一样。

    `split_rows=(qg_rows, kv_rows)` 时是**四个** procedure：投影拆成 q 段与 kv 段（票据 06），
    q 段落 `proj_out`、kv 段落 `out_in` 的前 `kv_rows` 行（见 `SET_KEYS`），序号见
    `PROCS_SPLIT`。`project()` 仍返回拼好的整块 `[cout, s]`，调用方不用知道拆没拆。

    `pool` 给定时这几张面是借来的：池里的第 k 套绑到 ANE 槽位 k，调用方按链选槽位
    （`eval_proc(..., slot=k)`）。不给就自己开一套（M2.1 的逐段对拍与 numpy 链用这个形态）。
    """

    def __init__(
        self,
        runtime: AneRuntime,
        files: ProgramFiles,
        *,
        name: str,
        hidden: int,
        core_out: int,
        cout: int,
        ffn: int,
        s: int,
        pool: Sequence[SurfaceSet] | None = None,
        split_rows: tuple[int, int] | None = None,
        slots: Sequence[int] | None = None,
    ) -> None:
        self._runtime = runtime
        self.name = name
        self.hidden = int(hidden)
        self.core_out = int(core_out)
        self.cout = int(cout)
        self.ffn = int(ffn)
        self.s = int(s)
        # 产物留着：常驻窗口换窗时按它重装（`reload` 不能走 `__init__`，见那里的注释）。
        self._files = files
        # 投影拆开时两段的行数（q 段, kv 段）；`None` 是一整段（线性层与 numpy 对拍）。
        self._split_rows = (int(split_rows[0]), int(split_rows[1])) if split_rows else None
        self._proc_index = dict(PROCS_SPLIT if self._split_rows else PROCS)
        # 本层还有几次已发射、未回收的 eval。`AneRuntime.pending` 是**进程级**的单槽，
        # 分不出"在飞的是哪一层"，而窗口卸载的判据必须是"这一层自己的请求都回来了"
        # （换窗时下一块常常已经在飞，全局标志一定为真）。
        self._inflight = 0
        self._owned: SurfaceSet | None = None
        self._sets: list[SurfaceSet] = []
        self._attach_slots: tuple[int, ...] = ()
        self._surfaces: dict[str, Surface] = {}
        try:
            files.load(runtime, name)
            self._owned = None if pool else SurfaceSet(
                runtime, hidden=self.hidden, core_out=self.core_out,
                cout=self.cout, s=self.s,
            )
            self._sets = [self._owned] if self._owned is not None else list(pool or ())
            if len(self._sets) > MAX_SLOTS:
                raise ConfigError("表面池超过 ANE 的槽位数", sets=len(self._sets),
                                  max_slots=MAX_SLOTS)
            if slots is None or self._owned is not None:
                self._attach_slots = tuple(range(len(self._sets)))
            else:
                self._attach_slots = tuple(int(slot) for slot in slots)
                if not self._attach_slots or any(
                    not 0 <= slot < len(self._sets) for slot in self._attach_slots
                ):
                    raise ConfigError("绑定的槽位越界", slots=list(self._attach_slots),
                                      sets=len(self._sets))
            self._surfaces = self._sets[self._attach_slots[0]].surfaces
            for slot in self._attach_slots:
                st = self._sets[slot]
                for proc in self._proc_index:
                    pair = SET_KEYS[proc]
                    runtime.attach_slot(name, self._proc_index[proc], slot,
                                        st.surfaces[pair[0]], st.surfaces[pair[1]])
        except BaseException:
            self.close()
            raise

    @property
    def surfaces(self) -> dict[str, Surface]:
        """四张 IOSurface（`proj_in` / `proj_out` / `out_in` / `out_out`）。

        Metal 侧要直接 wrap 这几张面做零拷贝：GPU 读 ANE 刚写过的面、写 ANE 下一步要读的
        面，中间不该经过 numpy。给出去的是**同一批对象**，调用方不许释放；借用池的时候它
        就是池里第 0 套（所有共享它的层拿到的是同一个 dict）。
        """
        return self._surfaces

    def _write(self, key: str, items: int, x: np.ndarray) -> None:
        """把 `[items, s]`（通道优先）写进这张面的**前** `items` 行。

        面可以比张量大：拆投影时 kv 段只有 `kv_rows` 行、而它落在 `out_in` 的 `out_in_rows`
        行里（`SET_KEYS`）；`out_in` 同时还要装得下 `[xn | y]` 的 `2×hidden`。所以这里按元素
        个数取前缀，而不是要求整张面等于张量形状。
        """
        view = self._surfaces[key].array(np.float16)[: items * self.s]
        view[...] = np.asarray(x, dtype=np.float16).reshape(-1)

    def _read(self, key: str, items: int) -> np.ndarray:
        """读回这张面的**前** `items` 行；比面小的时候只读前缀（理由同 `_write`）。"""
        flat = self._surfaces[key].array(np.float16)[: items * self.s]
        return flat.reshape(items, self.s).copy()

    def _eval(self, proc: str, cout: int) -> tuple[np.ndarray, float]:
        ms = self._runtime.eval(self.name, self._proc_index[proc])
        if ms < 0:
            raise NotReadyError("ANE 执行失败", program=self.name, procedure=proc,
                                reason=self._runtime.error())
        return self._read(SET_KEYS[proc][1], cout), ms

    def eval_proc(self, proc: str, *, slot: int = 0) -> float:
        """只执行一个 procedure，不读回结果（流水线里结果留在面上给 GPU 核用）。"""
        ms = self._runtime.eval_slot(self.name, self._proc_index[proc], slot)
        if ms < 0:
            raise NotReadyError("ANE 执行失败", program=self.name, procedure=proc, slot=slot,
                                reason=self._runtime.error())
        return ms

    @property
    def pending(self) -> bool:
        """是否还有一次已发射、未回收的 eval 在飞。"""
        return self._runtime.pending

    def issue_proc(self, proc: str, *, slot: int = 0) -> None:
        """异步发射一个 procedure（不等待），随后用 `reap_proc()` 回收。

        发射之后到回收之前，CPU 可以去 GPU 命令缓冲里编码与该 procedure 无关的 kernel ——
        这是旧引擎 `ISSUE_EVAL` 的做法。违反"只有一个 eval 在飞"会抛 `NotReadyError`。
        """
        self._runtime.issue(self.name, self._proc_index[proc], slot=slot)
        self._inflight += 1

    def reap_proc(self) -> float:
        """回收上一次 `issue_proc()` 的 eval，返回毫秒数。"""
        ms = self._runtime.reap()
        if self._inflight:
            self._inflight -= 1
        if ms < 0:
            raise NotReadyError("ANE 执行失败", program=self.name, reason=self._runtime.error())
        return ms

    def project(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        """`[hidden, s]` → `[cout, s]`；投影拆开时两段各跑一次、按行拼回整块。"""
        self._write("proj_in", self.hidden, x)
        split = self._split_rows
        if split is None:
            return self._eval("proj", self.cout)
        q, ms_q = self._eval("proj_q", split[0])
        kv, ms_kv = self._eval("proj_kv", split[1])
        return np.concatenate([q, kv], axis=0), ms_q + ms_kv

    def output(self, attn: np.ndarray, residual: np.ndarray) -> tuple[np.ndarray, float]:
        """`[core_out, s]` 核心输出 + `[hidden, s]` 残差 → `[hidden, s]`（含残差）。"""
        self._write("out_in", self.core_out + self.hidden,
                    np.concatenate([attn, residual], axis=0))
        return self._eval("out", self.hidden)

    def feed_forward(self, xn: np.ndarray, residual: np.ndarray) -> tuple[np.ndarray, float]:
        """`[hidden, s]` 归一化输入 + `[hidden, s]` 残差 → `[hidden, s]`（含残差）。

        写的是 `out` 那一步的入口面（`SET_KEYS` 的复用）：调用方要留上一次 `output()` 的
        结果就得先读走 —— `output()` 返回的是拷贝，所以逐段对拍那条路不受影响。
        """
        self._write("out_in", 2 * self.hidden,
                    np.concatenate([xn, residual], axis=0))
        return self._eval("ffn", self.hidden)

    def unload(self) -> None:
        """卸掉 device 侧常驻（权重），保留产物与对象 —— 常驻窗口换窗的"卸"那一半。

        "这个块已经排空"由调用方判（`Residency` 在流水线 `_wait_all` 之后才调）。这里只守住
        最后一道：**这一层自己还有 eval 没回收就不许卸**。在飞的请求打到已卸载的 program 上是
        这套窗口唯一会坏正确性（而不是只坏速度）的地方（旧引擎 `e8_window.py:14-16`）。

        判据是**本层**的在飞计数，不是 `AneRuntime.pending`：换窗时下一块已经在飞，那个全局
        单槽几乎总是真（实测第一版就是在这里炸的：卸载第 10 层时第 11 层正在跑）。
        """
        if self._inflight:
            raise NotReadyError("这一层还有 eval 没回收就卸载 program",
                                program=self.name, inflight=self._inflight)
        self._runtime.unload(self.name)

    def reload(self) -> None:
        """按产物重新装载，并把表面按槽位重绑 —— 常驻窗口换窗的"装"那一半。

        不能复用 `__init__`：它还会重建 `SurfaceSet`（`pool` 给定时是借的，重建会让池的
        面被第二份程序引用）。`e8_unload` 会 CFRelease 掉每次 `attach` 给面加的引用、
        也扔掉那条 program 上的绑定，所以这里必须按 `_attach_slots` 重绑一遍。
        """
        self._files.load(self._runtime, self.name)
        for slot in self._attach_slots:
            surface_set = self._sets[slot]
            for proc in self._proc_index:
                pair = SET_KEYS[proc]
                self._runtime.attach_slot(self.name, self._proc_index[proc], slot,
                                          surface_set.surfaces[pair[0]],
                                          surface_set.surfaces[pair[1]])

    def close(self) -> None:
        self._runtime.unload(self.name)
        if self._owned is not None:
            self._owned.free()
            self._owned = None
        # 用的是重新绑定而不是 `clear()`：借来的池第 0 套就是别的层的那张 dict，
        # 就地清空会把它们的面一起搬走。
        self._surfaces = {}
        self._sets = []
        self._attach_slots = ()
