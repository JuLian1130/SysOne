"""表面池压缩（P2）与动态画布回收的行为不变式：纯单元测试，不碰真实 ANE/GPU。"""

from __future__ import annotations

from types import SimpleNamespace

from sysone.devices.apple.compile import SurfaceSet
from sysone.devices.apple.geometry import Geometry, mude_geometry
from sysone.devices.apple.metal import LANE_LONG, LANE_SMALL
from sysone.devices.apple.pipeline import (
    MudePipeline,
    allocate_pool,
    has_dedicated_full_slots,
    layer_slots,
)
from sysone.devices.apple.schedule import Chain, Step
from sysone.domain.attention import AttentionRole


class _FakeSurface:
    def __init__(self, handle: int, nbytes: int, freed: list[int]) -> None:
        self.handle = handle
        self.nbytes = nbytes
        self._freed = freed

    def free(self) -> None:
        if not self.handle:
            return
        self._freed.append(self.handle)
        self.handle = 0


class _FakeAneRuntime:
    def __init__(self) -> None:
        self._next = 1
        self.allocated: dict[int, int] = {}
        self.freed: list[int] = []

    def surface(self, nbytes: int) -> _FakeSurface:
        handle = self._next
        self._next += 1
        self.allocated[handle] = int(nbytes)
        return _FakeSurface(handle, int(nbytes), self.freed)


def _qwen_roles(layers: int = 20) -> tuple[AttentionRole, ...]:
    return tuple(
        AttentionRole.FULL if (index + 1) % 4 == 0 else AttentionRole.LINEAR
        for index in range(layers)
    )


def _4b_geometry() -> Geometry:
    return Geometry(
        hid=2560,
        ffn=9216,
        q_heads=16,
        kv_heads=4,
        head_dim=256,
        rotary_dim=64,
        l_k_heads=16,
        l_k_dim=128,
        l_v_heads=32,
        l_v_dim=128,
        conv_k=4,
    )


def test_surface_set_aliases_proj_in_and_out_out_and_frees_once() -> None:
    rt = _FakeAneRuntime()
    st = SurfaceSet(rt, hidden=2048, core_out=2048, cout=8224, s=1024)
    assert st.surfaces["proj_in"] is st.surfaces["out_out"]
    assert len(rt.allocated) == 3
    st.free()
    assert len(rt.freed) == 3
    assert set(rt.freed) == set(rt.allocated)
    st.free()
    assert len(rt.freed) == 3


def test_dedicated_full_slots_matches_2b_and_4b_and_falls_back_cleanly() -> None:
    for layers in (20, 32):
        roles = _qwen_roles(layers)
        assert has_dedicated_full_slots(roles) is True
        assert layer_slots(roles, AttentionRole.FULL) == (0, 1)
        assert layer_slots(roles, AttentionRole.LINEAR) == (2, 3, 4, 5, 6, 7)

    # 纯线性、纯全注意力、以及第 0 块与最大块等长时必须安全退回全部槽位
    for roles in (
        (AttentionRole.LINEAR,) * 4,
        (AttentionRole.FULL,) * 2,
        (AttentionRole.LINEAR, AttentionRole.LINEAR, AttentionRole.FULL, AttentionRole.LINEAR),
    ):
        assert has_dedicated_full_slots(roles) is False
        assert layer_slots(roles, AttentionRole.FULL) == layer_slots(roles, AttentionRole.LINEAR)


def test_allocate_pool_2b_and_4b_surface_counts_and_disjoint_gdn_sharing() -> None:
    for geom, layers, expected_mib in (
        (mude_geometry(), 20, 160.1875),
        (_4b_geometry(), 32, 248.375),
    ):
        rt = _FakeAneRuntime()
        roles = _qwen_roles(layers)
        pool = allocate_pool(rt, geom, roles, s=1024)
        assert len(pool) == 8
        # 8×io_hid + 8×out_in + 2×FA(qg_rows) + 3×GDN(cout_gdn) = 21 张唯一 IOSurface
        assert len(rt.allocated) == 21
        total_mib = sum(rt.allocated.values()) / (1024 * 1024)
        assert total_mib == expected_mib

        # FA 双链各持独立 qg_rows 面，互不共享且与 GDN 隔离
        fa_handles = [pool[slot].surfaces["proj_out"].handle for slot in (0, 1)]
        assert len(set(fa_handles)) == 2
        assert all(rt.allocated[h] == geom.qg_rows * 1024 * 2 for h in fa_handles)

        # GDN 6 槽按 3 张 cout_gdn 交错共享：同层双链不共享、相邻层同奇偶不共享
        gdn_handles = [pool[slot].surfaces["proj_out"].handle for slot in range(2, 8)]
        assert len(set(gdn_handles)) == 3
        assert set(fa_handles).isdisjoint(gdn_handles)
        assert all(rt.allocated[h] == geom.cout_gdn * 1024 * 2 for h in gdn_handles)
        for pos in range(3):
            p0, p1 = gdn_handles[2 * pos], gdn_handles[2 * pos + 1]
            assert p0 != p1
        for pos in range(2):
            assert gdn_handles[2 * pos] != gdn_handles[2 * (pos + 1)]
            assert gdn_handles[2 * pos + 1] != gdn_handles[2 * (pos + 1) + 1]

        for st in pool:
            st.free()
        assert len(rt.freed) == 21
        assert set(rt.freed) == set(rt.allocated)


def test_shared_proj_out_blocks_other_chain_until_reader_cb_completes() -> None:
    shared_buf = SimpleNamespace(handle=99)
    entry_a = SimpleNamespace(role=AttentionRole.LINEAR, surface=lambda k, s: shared_buf)
    entry_b = SimpleNamespace(role=AttentionRole.LINEAR, surface=lambda k, s: shared_buf)
    stub = SimpleNamespace(
        buffers=[entry_a, entry_b],
        _nch=2,
        _observed_done={LANE_LONG: 0, LANE_SMALL: 4},
        _surf_reader={99: (LANE_SMALL, 5)},
    )
    stub._cb_done = lambda chain, work, tile: MudePipeline._cb_done(stub, chain, work, tile)
    stub._proj_out_reader = lambda chain: MudePipeline._proj_out_reader(stub, chain)

    chain_b = Chain(layer=1, steps=(), sets=(6,), slot=6, par=0)
    chain_b.cbs[("norm", 0)] = (LANE_SMALL, 3)  # norm 已结算，但共享 proj_out 的读者 CB #5 未结算
    step = Step("ane", "proj", 0)

    assert MudePipeline._ane_deps_done(stub, chain_b, step) is False
    assert MudePipeline._wait_key(stub, chain_b, step) == (0, 5)

    stub._observed_done[LANE_SMALL] = 5
    assert MudePipeline._ane_deps_done(stub, chain_b, step) is True
    assert MudePipeline._wait_key(stub, chain_b, step) == (0, 0)


def test_trim_shrinks_canvas_back_to_base_cap_and_is_noop_at_base() -> None:
    freed: list[int] = []
    allocs: list[int] = []

    class _Buf:
        def __init__(self, nbytes: int) -> None:
            self.nbytes = nbytes

        def free(self) -> None:
            freed.append(self.nbytes)

    class _Rt:
        def alloc(self, nbytes: int) -> _Buf:
            allocs.append(nbytes)
            return _Buf(nbytes)

    waits = []
    geom = mude_geometry()
    stub = SimpleNamespace(
        _runtime=_Rt(),
        _geometry=geom,
        _hidden=geom.hid,
        _base_cap=4096,
        _cap=32768,
        x=_Buf(2 * geom.hid * 32768),
        kv=_Buf(2 * geom.kv_rows * 32768),
        _last=None,
        _wait_all=lambda: waits.append(True),
    )

    MudePipeline.trim(stub)
    assert waits == [True]
    assert stub._cap == 4096
    assert stub._last is stub.x
    assert freed == [2 * geom.hid * 32768, 2 * geom.kv_rows * 32768]
    assert allocs == [2 * geom.hid * 4096, 2 * geom.kv_rows * 4096]

    # 已在 _base_cap 时不再重复分配或等待
    MudePipeline.trim(stub)
    assert len(waits) == 1
    assert len(allocs) == 2
