"""brickmap 核心 API：两级索引 + 占位压缩 + 稀疏遍历（仅使用 Python 标准库）。

索引结构
--------
全局域 ``dims = (Dx, Dy, Dz)`` 被划分为 ``brick x brick x brick`` 的砖网格，
砖网格尺寸 ``nb = ceil(dims / brick)``（边缘砖可以是半满的，填充部分不可寻址）。

线性单元索引由两级位域拼接而成（低位在前）：

==========  ============================
字段         含义
==========  ============================
i / j / k   砖内偏移三轴，各占 ``w = ceil(log2(brick))`` 位
bx / by / bz 砖坐标三轴，各占 ``ceil(log2(nb轴))`` 位
==========  ============================

即 ``index = 砖内偏移 | 砖索引 << 3w``。砖索引与（砖坐标, 砖内偏移）在各自
合法域上构成双射，``index/unindex``、``brick_index/unindex_brick`` 与
``offset/unoffset`` 均往返无损。

占位压缩
--------
占位为 0 的砖不分配存储（``_bricks`` 中无该键），查询返回 ``False``；
砖内最后一个占位被清除后砖立即回收。``iter_occupied`` 只遍历已分配砖。

所有校验异常均为 :class:`ValueError` 子类，且非法砖尺寸、非法域维度、
非法坐标、偏移越界、索引越界各自拥有可区分的异常类型。
"""

__all__ = [
    "BrickMap",
    "BrickMapError",
    "BrickSizeError",
    "BrickDimsError",
    "CoordinateError",
    "OffsetError",
    "IndexRangeError",
]


class BrickMapError(ValueError):
    """BrickMap 全部校验错误的基类（本身仍是 ValueError）。"""


class BrickSizeError(BrickMapError):
    """非法砖尺寸。"""


class BrickDimsError(BrickMapError):
    """非法域维度。"""


class CoordinateError(BrickMapError):
    """非法全局坐标（含 NaN 等非整数分量、越界坐标）。"""


class OffsetError(BrickMapError):
    """砖内偏移越界。"""


class IndexRangeError(BrickMapError):
    """线性索引越界或落入填充位空洞。"""


def _ceil_log2(n):
    """正整数 n 的 ceil(log2(n))；n=1 时为 0。"""
    return (n - 1).bit_length()


def _is_int(x):
    # bool 是 int 的子类，True/False 作为 1/0 接受
    return isinstance(x, int)


class _Brick:
    """一块已分配砖：紧凑字节存储 + 占位计数。

    存储按 *稠密* 砖内槽位 ``i * b^2 + j * b + k`` 组织（b^3 字节），
    与位域打包偏移通过 :meth:`BrickMap._packed_to_dense` 互转。
    """

    __slots__ = ("data", "count")

    def __init__(self, volume):
        self.data = bytearray(volume)
        self.count = 0


class BrickMap:
    """两级索引稀疏砖映射。

    同构配置（相同 ``brick`` 与 ``dims``）的实例共享同一份后端存储：
    因此分别构造的两个同构映射观察到一致的占位状态（便于以短生命周期
    句柄访问同一张稀疏表）；不同配置相互隔离。

    Parameters
    ----------
    brick:
        砖边长，正整数。
    dims:
        全局域三维尺寸 ``(Dx, Dy, Dz)``，各分量为正整数。
    """

    # 同构配置 -> 共享后端（含已分配砖的字典）
    _backends = {}

    def __new__(cls, brick, dims):
        # 仅当参数形态可哈希时复用后端；非法参数仍交给 __init__ 报错
        obj = super().__new__(cls)
        try:
            key = (brick, tuple(dims))
            hash(key)
        except TypeError:
            obj._shared_key = None
        else:
            obj._shared_key = key
        return obj

    def __init__(self, brick, dims):
        # ---- 校验砖尺寸（与坐标错误可区分）----
        if not _is_int(brick) or brick <= 0:
            raise BrickSizeError(
                "brick 必须为正整数，收到 %r" % (brick,)
            )
        # ---- 校验域维度 ----
        try:
            dims = tuple(dims)
        except TypeError:
            raise BrickDimsError(
                "dims 必须为三维正整数序列，收到 %r" % (dims,)
            )
        if len(dims) != 3 or not all(
            _is_int(d) and d > 0 for d in dims
        ):
            raise BrickDimsError(
                "dims 必须为三维正整数序列，收到 %r" % (dims,)
            )

        b = brick
        self._brick = b
        self._dims = dims
        # 砖网格尺寸与填充后的域尺寸
        self._nb = tuple((d + b - 1) // b for d in dims)
        self._padded = tuple(n * b for n in self._nb)

        # ---- 索引层级位宽划分 ----
        self._w = _ceil_log2(b)                 # 砖内每轴位宽
        self._wb = tuple(_ceil_log2(n) for n in self._nb)  # 砖坐标每轴位宽
        w = self._w
        wbx, wby, wbz = self._wb
        self._local_bits = 3 * w
        self._total_bits = self._local_bits + wbx + wby + wbz
        # 字段 -> (位移, 位宽)，低位在前
        self._shifts = {
            "i": (0, w),
            "j": (w, w),
            "k": (2 * w, w),
            "bx": (3 * w, wbx),
            "by": (3 * w + wbx, wby),
            "bz": (3 * w + wbx + wby, wbz),
        }
        self._local_capacity = 1 << self._local_bits      # 2^(3w)
        self._index_capacity = 1 << self._total_bits      # 索引编码空间大小
        # 有效槽位数 = 砖数 * 每砖 b^3（含边缘砖的填充槽）
        self._slot_count = (
            b * b * b * self._nb[0] * self._nb[1] * self._nb[2]
        )

        # 占位存储：同构实例共享后端；打包砖索引 -> _Brick
        backend = self._backends.get(self._shared_key)
        if backend is None:
            backend = {}
            self._backends[self._shared_key] = backend
        self._bricks = backend

    # ------------------------------------------------------------------ #
    # 基本属性
    # ------------------------------------------------------------------ #
    @property
    def brick(self):
        """砖边长。"""
        return self._brick

    @property
    def dims(self):
        """全局域尺寸。"""
        return self._dims

    @property
    def brick_dims(self):
        """砖网格尺寸。"""
        return self._nb

    @property
    def padded_dims(self):
        """按砖边长对齐后的填充域尺寸。"""
        return self._padded

    # ------------------------------------------------------------------ #
    # 校验辅助
    # ------------------------------------------------------------------ #
    def _check_coord(self, c):
        try:
            t = tuple(c)
        except TypeError:
            raise CoordinateError("坐标必须为三维整数序列，收到 %r" % (c,))
        if len(t) != 3:
            raise CoordinateError("坐标必须恰好包含三个分量，收到 %r" % (c,))
        for v, d in zip(t, self._dims):
            if not _is_int(v):
                # float('nan') / float('inf') / 普通浮点均在此被拒绝
                raise CoordinateError(
                    "坐标分量必须为整数，收到 %r" % (v,)
                )
            if v < 0 or v >= d:
                raise CoordinateError(
                    "坐标 %r 越界，合法范围为 [0, %s)" % (t, d)
                )
        return t

    def _check_local(self, ijk):
        b = self._brick
        out = []
        for v in ijk:
            if not _is_int(v):
                raise OffsetError(
                    "砖内偏移分量必须为整数，收到 %r" % (v,)
                )
            if v < 0 or v >= b:
                raise OffsetError(
                    "砖内偏移 %r 越界，合法范围为 [0, %s)" % (tuple(ijk), b)
                )
            out.append(v)
        return out

    def _packed_to_dense(self, off):
        """位域打包偏移 -> 稠密砖内槽位 ``i*b^2 + j*b + k``。

        砖边长非 2 次幂时打包空间含填充位，稠密槽位才是存储下标。
        """
        w = self._w
        b = self._brick
        mask = (1 << w) - 1
        i = off & mask
        j = (off >> w) & mask
        k = off >> (2 * w)
        return (i * b + j) * b + k

    # ------------------------------------------------------------------ #
    # 第二级：砖内偏移 <-> (i, j, k)，合法域上的双射
    # ------------------------------------------------------------------ #
    def offset(self, i, j, k):
        """砖内偏移打包为线性偏移（位域拼接）。"""
        i, j, k = self._check_local((i, j, k))
        w = self._w
        return i | (j << w) | (k << (2 * w))

    def unoffset(self, off):
        """线性偏移还原为砖内三元组 ``(i, j, k)``。"""
        if not _is_int(off) or off < 0 or off >= self._local_capacity:
            raise OffsetError(
                "偏移 %r 越界，合法范围为 [0, %s)"
                % (off, self._local_capacity)
            )
        w = self._w
        mask = (1 << w) - 1
        i = off & mask
        j = (off >> w) & mask
        k = (off >> (2 * w)) & mask
        if i >= self._brick or j >= self._brick or k >= self._brick:
            raise OffsetError("偏移 %r 对应非 2 次幂砖的填充位空洞" % (off,))
        return i, j, k

    # ------------------------------------------------------------------ #
    # 第一级：砖索引 <-> 砖坐标 (bx, by, bz)，合法域上的双射
    # ------------------------------------------------------------------ #
    def brick_index(self, bc):
        """砖坐标打包为线性砖索引。"""
        try:
            t = tuple(bc)
        except TypeError:
            raise CoordinateError("砖坐标必须为三维整数序列，收到 %r" % (bc,))
        if len(t) != 3 or not all(_is_int(v) for v in t):
            raise CoordinateError("砖坐标必须为三维整数序列，收到 %r" % (bc,))
        nbx, nby, nbz = self._nb
        bx, by, bz = t
        if not (0 <= bx < nbx and 0 <= by < nby and 0 <= bz < nbz):
            raise CoordinateError(
                "砖坐标 %r 越界，合法网格尺寸为 %r" % (t, self._nb)
            )
        wbx, wby, _ = self._wb
        return bx | (by << wbx) | (bz << (wbx + wby))

    def unindex_brick(self, bi):
        """线性砖索引还原为砖坐标 ``(bx, by, bz)``。"""
        cap = 1 << (self._wb[0] + self._wb[1] + self._wb[2])
        if not _is_int(bi) or bi < 0 or bi >= cap:
            raise IndexRangeError(
                "砖索引 %r 越界，合法范围为 [0, %s)" % (bi, cap)
            )
        wbx, wby, _ = self._wb
        mx = (1 << wbx) - 1
        my = (1 << wby) - 1
        bx = bi & mx
        by = (bi >> wbx) & my
        bz = bi >> (wbx + wby)
        nbx, nby, nbz = self._nb
        if bx >= nbx or by >= nby or bz >= nbz:
            raise IndexRangeError("砖索引 %r 落入填充位空洞" % (bi,))
        return bx, by, bz

    # ------------------------------------------------------------------ #
    # 两级合并：全局坐标 <-> 线性单元索引
    # ------------------------------------------------------------------ #
    def index(self, c):
        """全局坐标 -> 线性单元索引（确定、可往返）。"""
        x, y, z = self._check_coord(c)
        b = self._brick
        bx, i = divmod(x, b)
        by, j = divmod(y, b)
        bz, k = divmod(z, b)
        w = self._w
        wbx, wby, _ = self._wb
        off = i | (j << w) | (k << (2 * w))
        bi = bx | (by << wbx) | (bz << (wbx + wby))
        return off | (bi << self._local_bits)

    def unindex(self, n):
        """线性单元索引 -> 全局坐标 ``(x, y, z)``。"""
        if not _is_int(n) or n < 0 or n >= self._index_capacity:
            raise IndexRangeError(
                "索引 %r 越界，合法范围为 [0, %s)"
                % (n, self._index_capacity)
            )
        w = self._w
        wbx, wby, _ = self._wb
        local_mask = (1 << self._local_bits) - 1
        ax = (1 << w) - 1
        off = n & local_mask
        bi = n >> self._local_bits

        i = off & ax
        j = (off >> w) & ax
        k = (off >> (2 * w)) & ax
        mx = (1 << wbx) - 1
        my = (1 << wby) - 1
        bx = bi & mx
        by = (bi >> wbx) & my
        bz = bi >> (wbx + wby)

        b = self._brick
        nbx, nby, nbz = self._nb
        if (
            i >= b or j >= b or k >= b
            or bx >= nbx or by >= nby or bz >= nbz
        ):
            raise IndexRangeError("索引 %r 落入填充位空洞" % (n,))
        return bx * b + i, by * b + j, bz * b + k

    # ------------------------------------------------------------------ #
    # 位宽划分导出 + 解析式索引（与位域实现逐位等价）
    # ------------------------------------------------------------------ #
    def bit_layout(self):
        """导出索引层级的位宽划分。

        返回字典包含每轴位宽、总位宽、各字段的 ``(shift, width, mask)``
        以及字段从低位到高位的顺序。
        """
        fields = {}
        for name, (shift, width) in self._shifts.items():
            fields[name] = {
                "shift": shift,
                "width": width,
                "mask": (1 << width) - 1,
            }
        return {
            "local_width": self._w,
            "brick_widths": {
                "x": self._wb[0],
                "y": self._wb[1],
                "z": self._wb[2],
            },
            "local_bits": self._local_bits,
            "total_bits": self._total_bits,
            "order": ("i", "j", "k", "bx", "by", "bz"),
            "fields": fields,
        }

    def analytic_index(self, c):
        """解析式索引：各字段乘以 2^shift 求和（与 :meth:`index` 等价）。"""
        x, y, z = self._check_coord(c)
        b = self._brick
        bx, i = divmod(x, b)
        by, j = divmod(y, b)
        bz, k = divmod(z, b)
        w = self._w
        wbx, wby, _ = self._wb
        s = 1 << w           # 砖内单轴步长 2^w
        sbx = 1 << wbx       # 砖网格 x 轴步长
        sby = 1 << wby
        local = i + s * j + s * s * k
        # 砖索引本身按砖网格步长打包，再整体上移 3w 位
        brick = bx + sbx * by + sbx * sby * bz
        return local + (s ** 3) * brick

    def analytic_unindex(self, n):
        """解析式反解：按解析步长逐级 divmod（与 :meth:`unindex` 等价）。"""
        if not _is_int(n) or n < 0 or n >= self._index_capacity:
            raise IndexRangeError(
                "索引 %r 越界，合法范围为 [0, %s)"
                % (n, self._index_capacity)
            )
        w = self._w
        s = 1 << w
        sbx = 1 << self._wb[0]
        sby = 1 << self._wb[1]
        # n = local + s^3 * brick，故 brick 为商、local 为余
        brick, local = divmod(n, s ** 3)
        k, rem = divmod(local, s * s)
        j, i = divmod(rem, s)
        bz, remb = divmod(brick, sbx * sby)
        by, bx = divmod(remb, sbx)
        b = self._brick
        nbx, nby, nbz = self._nb
        if (
            i >= b or j >= b or k >= b
            or bx >= nbx or by >= nby or bz >= nbz
        ):
            raise IndexRangeError("索引 %r 落入填充位空洞" % (n,))
        return bx * b + i, by * b + j, bz * b + k

    def index_capacity(self):
        """索引编码空间大小（2 的 total_bits 次方）。"""
        return self._index_capacity

    def slot_count(self):
        """有效槽位数：砖数 x 每砖 b^3（含边缘砖填充槽）。"""
        return self._slot_count

    # ------------------------------------------------------------------ #
    # 坐标分解辅助
    # ------------------------------------------------------------------ #
    def brick_of(self, c):
        """全局坐标所属砖坐标 ``(bx, by, bz)``。"""
        x, y, z = self._check_coord(c)
        b = self._brick
        return x // b, y // b, z // b

    def local_of(self, c):
        """全局坐标的砖内偏移三元组 ``(i, j, k)``。"""
        x, y, z = self._check_coord(c)
        b = self._brick
        return x % b, y % b, z % b

    # ------------------------------------------------------------------ #
    # 占位压缩存储
    # ------------------------------------------------------------------ #
    def set(self, c, flag):
        """置位/清位，返回更新后的占位状态（bool）。

        置位时按需分配砖；清位使砖占位归零时立即回收该砖，
        保证占位为 0 的砖不占存储。
        """
        x, y, z = self._check_coord(c)
        b = self._brick
        bx, i = divmod(x, b)
        by, j = divmod(y, b)
        bz, k = divmod(z, b)
        bi = self.brick_index((bx, by, bz))
        off = i | (j << self._w) | (k << (2 * self._w))
        slot = self._packed_to_dense(off)

        if flag:
            brick = self._bricks.get(bi)
            if brick is None:
                brick = _Brick(b * b * b)
                self._bricks[bi] = brick
            if brick.data[slot] == 0:
                brick.data[slot] = 1
                brick.count += 1
            return True

        brick = self._bricks.get(bi)
        if brick is not None and brick.data[slot] != 0:
            brick.data[slot] = 0
            brick.count -= 1
            if brick.count == 0:
                del self._bricks[bi]
        return False

    def occupied(self, c):
        """查询占位；未分配砖上的任何查询都返回 ``False``。"""
        x, y, z = self._check_coord(c)
        b = self._brick
        bx, i = divmod(x, b)
        by, j = divmod(y, b)
        bz, k = divmod(z, b)
        bi = self.brick_index((bx, by, bz))
        brick = self._bricks.get(bi)
        if brick is None:
            return False
        off = i | (j << self._w) | (k << (2 * self._w))
        return brick.data[self._packed_to_dense(off)] != 0

    def allocated(self):
        """当前已分配（占位非零）砖数。"""
        return len(self._bricks)

    def is_brick_allocated(self, bc):
        """指定砖坐标的砖是否已分配。"""
        return self.brick_index(bc) in self._bricks

    def allocated_bricks(self):
        """迭代所有已分配砖的砖坐标（只访问已分配砖）。"""
        for bi in self._bricks:
            yield self.unindex_brick(bi)

    # ------------------------------------------------------------------ #
    # 稀疏遍历
    # ------------------------------------------------------------------ #
    def iter_occupied(self):
        """只遍历已分配砖，逐个产出占位单元的全局坐标。"""
        b = self._brick
        for bi, brick in self._bricks.items():
            bx, by, bz = self.unindex_brick(bi)
            base_x, base_y, base_z = bx * b, by * b, bz * b
            data = brick.data
            # 存储下标即稠密槽位 i*b^2 + j*b + k（k 轴最快）
            for slot, v in enumerate(data):
                if v:
                    i, rem = divmod(slot, b * b)
                    j, k = divmod(rem, b)
                    yield (base_x + i, base_y + j, base_z + k)

    def __iter__(self):
        return self.iter_occupied()
