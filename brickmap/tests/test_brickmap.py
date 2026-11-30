"""brickmap 规格验收测试：两级索引、占位压缩、稀疏遍历与错误区分。"""

import random
import time

import pytest

import brickmap
from brickmap import (
    BrickMap,
    BrickDimsError,
    BrickMapError,
    BrickSizeError,
    CoordinateError,
    IndexRangeError,
    OffsetError,
)


def _brute_force_occupied(bm):
    """暴力全扫描：遍历整个域逐格查询。"""
    dx, dy, dz = bm.dims
    out = []
    for x in range(dx):
        for y in range(dy):
            for z in range(dz):
                if bm.occupied((x, y, z)):
                    out.append((x, y, z))
    return sorted(out)


@pytest.fixture(autouse=True)
def _isolated_backends():
    """每个用例前清空共享后端，保证测试互不污染。"""
    BrickMap._backends.clear()
    yield
    BrickMap._backends.clear()


# --------------------------------------------------------------------------- #
# 1. 双射与往返无损（≤1e-12）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("brick,dims", [
    (8, (16, 16, 16)),     # 规整 2 次幂
    (3, (10, 7, 5)),       # 非 2 次幂砖 + 非整除域（边缘半满砖）
    (1, (4, 4, 4)),        # 退化砖：位宽为 0
    (5, (5, 5, 5)),        # 单砖且砖与域等大
])
def test_index_unindex_bijection(brick, dims):
    bm = BrickMap(brick, dims)
    dx, dy, dz = dims
    seen = set()
    for x in range(dx):
        for y in range(dy):
            for z in range(dz):
                c = (x, y, z)
                n = bm.index(c)
                assert isinstance(n, int)
                # 往返无损：坐标 -> 索引 -> 坐标
                back = bm.unindex(n)
                assert back == c
                assert all(abs(a - b) <= 1e-12 for a, b in zip(back, c))
                # 全局唯一：不同坐标的索引互不冲突
                assert n not in seen
                seen.add(n)
    # 合法坐标数与不同索引数一致
    assert len(seen) == dx * dy * dz


def test_offset_bijection():
    bm = BrickMap(3, (9, 9, 9))
    seen = set()
    for i in range(3):
        for j in range(3):
            for k in range(3):
                off = bm.offset(i, j, k)
                assert isinstance(off, int)
                assert bm.unoffset(off) == (i, j, k)
                assert off not in seen
                seen.add(off)
    assert len(seen) == 27


def test_brick_index_bijection():
    bm = BrickMap(3, (10, 7, 5))  # nb = (4, 3, 2)
    nbx, nby, nbz = bm.brick_dims
    seen = set()
    for bx in range(nbx):
        for by in range(nby):
            for bz in range(nbz):
                bi = bm.brick_index((bx, by, bz))
                assert bm.unindex_brick(bi) == (bx, by, bz)
                assert bi not in seen
                seen.add(bi)
    assert len(seen) == nbx * nby * nbz


def test_index_deterministic():
    bm = BrickMap(8, (16, 16, 16))
    assert bm.index((1, 2, 3)) == bm.index((1, 2, 3))


def test_decompose_roundtrip():
    bm = BrickMap(3, (10, 7, 5))
    for c in [(0, 0, 0), (9, 6, 4), (3, 3, 3), (2, 0, 4)]:
        bc = bm.brick_of(c)
        loc = bm.local_of(c)
        b = bm.brick
        rebuilt = (bc[0] * b + loc[0], bc[1] * b + loc[1], bc[2] * b + loc[2])
        assert rebuilt == c


# --------------------------------------------------------------------------- #
# 2. 位宽划分可导出，且与解析式 ≤1e-12
# --------------------------------------------------------------------------- #
def test_bit_layout_export_and_analytic():
    # 仅含无填充空洞的规整配置（砖边长与砖网格各轴均为 2 次幂），完整往返校验
    for brick, dims in [(8, (16, 16, 16)), (4, (8, 16, 32))]:
        bm = BrickMap(brick, dims)
        layout = bm.bit_layout()
        dx, dy, dz = dims
        for x in range(dx):
            for y in range(dy):
                for z in range(dz):
                    c = (x, y, z)
                    packed = bm.index(c)
                    analytic = bm.analytic_index(c)
                    # 位域实现与解析式必须吻合（整数，天然无损）
                    assert abs(packed - analytic) <= 1e-12
                    assert bm.analytic_unindex(analytic) == c
                    assert bm.unindex(packed) == c

        # 导出的 shift/width 重新拼装也应得到同一索引
        fields = layout["fields"]
        b = bm.brick
        c = (min(dx - 1, b + 1), min(dy - 1, 1), min(dz - 1, 2))
        x, y, z = c
        bx, i = divmod(x, b)
        by, j = divmod(y, b)
        bz, k = divmod(z, b)
        values = {"i": i, "j": j, "k": k, "bx": bx, "by": by, "bz": bz}
        rebuilt = 0
        for name in layout["order"]:
            shift = fields[name]["shift"]
            width = fields[name]["width"]
            mask = fields[name]["mask"]
            assert (1 << width) - 1 == mask
            rebuilt |= values[name] << shift
        assert rebuilt == bm.index(c)

    # 含填充位的配置（b=1 砖网格 4 轴需 2 位、b=3 非 2 次幂）：
    # 编码层面解析式仍与位域逐位相等；空洞索引由专门用例验证报错
    for brick, dims in [(3, (10, 7, 5)), (1, (4, 4, 4))]:
        bm = BrickMap(brick, dims)
        dx, dy, dz = dims
        for x in range(dx):
            for y in range(dy):
                for z in range(dz):
                    c = (x, y, z)
                    assert abs(bm.index(c) - bm.analytic_index(c)) <= 1e-12


def test_bit_layout_widths():
    bm = BrickMap(8, (16, 16, 16))  # brick=8 -> w=3; nb=2 -> wb=1
    layout = bm.bit_layout()
    assert layout["local_width"] == 3
    assert layout["local_bits"] == 9
    assert layout["brick_widths"] == {"x": 1, "y": 1, "z": 1}
    assert layout["total_bits"] == 12
    assert bm.index_capacity() == 1 << 12

    tiny = BrickMap(1, (4, 4, 4))
    assert tiny.bit_layout()["local_width"] == 0
    assert tiny.bit_layout()["local_bits"] == 0


# --------------------------------------------------------------------------- #
# 3. 占位压缩：0 占位砖不分配、查询返回空、回收
# --------------------------------------------------------------------------- #
def test_unallocated_brick_returns_empty():
    bm = BrickMap(8, (16, 16, 16))
    assert bm.allocated() == 0
    # 空映射上任意查询均为空
    assert bm.occupied((3, 4, 5)) is False
    assert list(bm.iter_occupied()) == []
    assert list(bm.allocated_bricks()) == []
    assert bm.is_brick_allocated((0, 0, 0)) is False


def test_set_allocates_and_clear_frees():
    bm = BrickMap(8, (16, 16, 16))
    assert bm.set((1, 1, 1), True) is True
    assert bm.occupied((1, 1, 1)) is True
    assert bm.allocated() == 1
    assert bm.is_brick_allocated((0, 0, 0)) is True

    # 同砖再置位不新增砖
    bm.set((2, 2, 2), True)
    assert bm.allocated() == 1

    # 清掉一个，砖仍在
    bm.set((1, 1, 1), False)
    assert bm.occupied((1, 1, 1)) is False
    assert bm.occupied((2, 2, 2)) is True
    assert bm.allocated() == 1

    # 最后一个占位清除 -> 砖被回收，查询返回空
    bm.set((2, 2, 2), False)
    assert bm.allocated() == 0
    assert bm.occupied((2, 2, 2)) is False
    assert bm.is_brick_allocated((0, 0, 0)) is False


def test_clear_unoccupied_is_noop():
    bm = BrickMap(8, (16, 16, 16))
    bm.set((0, 0, 0), False)  # 不应分配砖
    assert bm.allocated() == 0


def test_sparse_storage_with_padded_bricks():
    # 非 2 次幂砖 + 边缘半满砖
    bm = BrickMap(3, (10, 7, 5))
    rng = random.Random(42)
    cells = set()
    for _ in range(200):
        c = (rng.randrange(10), rng.randrange(7), rng.randrange(5))
        cells.add(c)
        bm.set(c, True)

    expected_bricks = set()
    for x, y, z in cells:
        expected_bricks.add((x // 3, y // 3, z // 3))
    assert bm.allocated() == len(expected_bricks)
    assert set(bm.allocated_bricks()) == expected_bricks
    for c in cells:
        assert bm.occupied(c) is True


# --------------------------------------------------------------------------- #
# 4. 稀疏遍历与暴力全扫描一致（≤1e-12 语义，这里为精确整数集合比较）
# --------------------------------------------------------------------------- #
def test_sparse_iteration_matches_brute_force():
    bm = BrickMap(3, (10, 7, 5))
    rng = random.Random(7)
    cells = set()
    for _ in range(300):
        cells.add((rng.randrange(10), rng.randrange(7), rng.randrange(5)))
    for c in cells:
        bm.set(c, True)

    sparse = sorted(bm.iter_occupied())
    brute = _brute_force_occupied(bm)
    assert sparse == brute
    # __iter__ 同义
    assert sorted(iter(bm)) == brute
    assert len(sparse) == len(cells)


def test_iteration_after_partial_clears():
    bm = BrickMap(4, (12, 12, 12))
    rng = random.Random(99)
    cells = set()
    for _ in range(400):
        cells.add((rng.randrange(12), rng.randrange(12), rng.randrange(12)))
    for c in cells:
        bm.set(c, True)
    removed = list(cells)[:150]
    for c in removed:
        bm.set(c, False)
    remaining = cells - set(removed)
    assert sorted(bm.iter_occupied()) == sorted(remaining)
    assert sorted(bm.iter_occupied()) == _brute_force_occupied(bm)


# --------------------------------------------------------------------------- #
# 5. 越界与非法参数：可区分报错（均为 ValueError 子类）
# --------------------------------------------------------------------------- #
def test_brick_size_errors():
    with pytest.raises(BrickSizeError):
        BrickMap(0, (16, 16, 16))
    with pytest.raises(BrickSizeError):
        BrickMap(-3, (16, 16, 16))
    with pytest.raises(BrickSizeError):
        BrickMap(2.0, (16, 16, 16))
    assert issubclass(BrickSizeError, ValueError)


def test_dims_errors():
    with pytest.raises(BrickDimsError):
        BrickMap(8, (16, 16))            # 维度不足
    with pytest.raises(BrickDimsError):
        BrickMap(8, (16, 16, 0))        # 非正尺寸
    with pytest.raises(BrickDimsError):
        BrickMap(8, (16, 16, -1))
    with pytest.raises(BrickDimsError):
        BrickMap(8, "xyz")
    assert issubclass(BrickDimsError, ValueError)


def test_coordinate_errors():
    bm = BrickMap(8, (16, 16, 16))
    with pytest.raises(CoordinateError):
        bm.index((99, 0, 0))
    with pytest.raises(CoordinateError):
        bm.index((-1, 0, 0))
    with pytest.raises(CoordinateError):
        bm.index((0, 0))
    with pytest.raises(CoordinateError):
        bm.index((float("nan"), 0, 0))
    with pytest.raises(CoordinateError):
        bm.index((float("inf"), 0, 0))
    with pytest.raises(CoordinateError):
        bm.index((1.5, 0, 0))
    with pytest.raises(CoordinateError):
        bm.occupied((16, 0, 0))
    assert issubclass(CoordinateError, ValueError)


def test_offset_errors():
    bm = BrickMap(8, (16, 16, 16))
    with pytest.raises(OffsetError):
        bm.offset(8, 0, 0)
    with pytest.raises(OffsetError):
        bm.offset(0, -1, 0)
    with pytest.raises(OffsetError):
        bm.unoffset(8 * 8 * 8)
    with pytest.raises(OffsetError):
        bm.unoffset(-1)
    assert issubclass(OffsetError, ValueError)


def test_index_range_errors():
    bm = BrickMap(8, (16, 16, 16))
    with pytest.raises(IndexRangeError):
        bm.unindex(-1)
    with pytest.raises(IndexRangeError):
        bm.unindex(bm.index_capacity())
    # 非 2 次幂砖：填充位空洞索引必须被拒绝
    odd = BrickMap(3, (6, 6, 6))
    # offset=3 落在每轴 2 位宽的填充位上
    hole = odd.offset(0, 0, 0) | (3 << odd.bit_layout()["fields"]["i"]["shift"])
    with pytest.raises(IndexRangeError):
        odd.unindex(hole)
    assert issubclass(IndexRangeError, ValueError)


def test_error_types_are_distinguishable():
    # 非法砖尺寸与非法坐标必须可区分
    bm = BrickMap(8, (16, 16, 16))
    size_exc = None
    coord_exc = None
    try:
        BrickMap(0, (16, 16, 16))
    except BrickMapError as exc:  # noqa: BLE001
        size_exc = type(exc)
    try:
        bm.index((99, 0, 0))
    except BrickMapError as exc:  # noqa: BLE001
        coord_exc = type(exc)
    assert size_exc is not coord_exc
    assert size_exc is BrickSizeError
    assert coord_exc is CoordinateError

    # 全部异常都能按 ValueError 捕获，也能按具体类型区分
    assert {BrickSizeError, BrickDimsError, CoordinateError,
            OffsetError, IndexRangeError} <= set(
        BrickMapError.__subclasses__()
    )


# --------------------------------------------------------------------------- #
# 6. 性能：1 万次查询 < 400 ms
# --------------------------------------------------------------------------- #
def test_query_performance_10k():
    bm = BrickMap(8, (32, 32, 32))
    rng = random.Random(123)
    coords = [
        (rng.randrange(32), rng.randrange(32), rng.randrange(32))
        for _ in range(2000)
    ]
    for c in coords[:1000]:
        bm.set(c, True)

    queries = [
        (rng.randrange(32), rng.randrange(32), rng.randrange(32))
        for _ in range(10000)
    ]
    start = time.perf_counter()
    hits = 0
    for c in queries:
        if bm.occupied(c):
            hits += 1
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms < 400.0, "10k 查询耗时 %.2f ms 超过 400 ms" % elapsed_ms
    assert hits >= 0  # 查询本身被完整执行
