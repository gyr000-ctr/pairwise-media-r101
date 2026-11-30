"""voxelmerge 核心 API（仅标准库）。

体素模型
--------
体素是 ``size`` 网格内、坐标为整数三元组的单位立方体。体素
``(x, y, z)`` 占据 ``[x, x+1] x [y, y+1] x [z, z+1]``。一个
占据集就是一组互不重复的体素坐标。

语义
----
* :meth:`VoxelMerge.union` / :meth:`VoxelMerge.intersect` /
  :meth:`VoxelMerge.subtract` 作用于占据集：结果恰好等于逐体素的
  集合布尔运算，与输入顺序无关，输出为去重、升序排列的元组列表。
* :meth:`VoxelMerge.boundary_faces` 给出占据集外表面上的每个单位面，
  法线朝外（指向该面外侧、没有体素的那一侧），角点按从外侧观察
  逆时针排列，因此 ``edge1 x edge2 == normal``。
* :meth:`VoxelMerge.surface` 是外表面总面积：单位立方体的每个面
  面积为 1，所以它就是外表面的数量（整数）。
* :meth:`VoxelMerge.volume` 是占据集的体素数（每个单位体积 1）。

错误
----
非法输入抛出 :class:`VoxelMergeError`（``ValueError`` 的子类）：
:class:`InvalidSizeError` 表示网格尺寸非法；:class:`InvalidVoxelError`
表示体素集合非法，其 ``reason`` 属性区分 ``"type"``（不是坐标序列）、
``"shape"``（不是三元组）、``"range"``（坐标越界）和 ``"empty"``
（操作数集合为空）。这样调用方可以按类别区分处理。
"""

from collections import namedtuple

__all__ = [
    "Face",
    "VoxelMerge",
    "VoxelMergeError",
    "InvalidSizeError",
    "InvalidVoxelError",
]

#: 一个外表面单位面：所属体素、朝外法线、四个角点（从外侧看逆时针）。
Face = namedtuple("Face", "voxel normal corners")

# 六个外法线方向，以及对应面的四个角点相对体素 ``(x, y, z)`` 的偏移。
# 角点顺序保证 (corner[1]-corner[0]) x (corner[2]-corner[0]) == normal。
_FACE_TABLE = (
    (
        (1, 0, 0),
        ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)),
    ),
    (
        (-1, 0, 0),
        ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)),
    ),
    (
        (0, 1, 0),
        ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)),
    ),
    (
        (0, -1, 0),
        ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)),
    ),
    (
        (0, 0, 1),
        ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)),
    ),
    (
        (0, 0, -1),
        ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)),
    ),
)

#: 六个轴向邻居（体素坐标偏移）。
_NEIGHBORS = tuple(normal for normal, _corners in _FACE_TABLE)


class VoxelMergeError(ValueError):
    """voxelmerge 所有非法输入的基类（``ValueError`` 子类）。"""


class InvalidSizeError(VoxelMergeError):
    """网格尺寸非法。"""


class InvalidVoxelError(VoxelMergeError):
    """体素坐标或体素集合非法。

    ``reason`` 是 ``"type"``、``"shape"``、``"range"`` 或 ``"empty"``
    之一，``coord`` 是出问题的坐标（若有）。
    """

    def __init__(self, reason, message, coord=None):
        super().__init__(message)
        self.reason = reason
        self.coord = coord


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


class VoxelMerge:
    """在 ``size`` 网格上对体素占据集做并/交/差并计算边界。"""

    def __init__(self, size):
        """构造。

        ``size`` 可以是正整数（立方网格），或三个正整数组成的序列
        （各轴长度）。非法尺寸会抛出 :class:`InvalidSizeError`。
        """
        if _is_int(size):
            dims = (size, size, size)
        elif hasattr(size, "__iter__") and not isinstance(size, (str, bytes)):
            dims = tuple(size)
            if len(dims) != 3 or not all(_is_int(d) for d in dims):
                raise InvalidSizeError(
                    "size 必须是正整数或三个正整数组成的序列: %r" % (size,)
                )
        else:
            raise InvalidSizeError(
                "size 必须是正整数或三个正整数组成的序列: %r" % (size,)
            )
        if any(d <= 0 for d in dims):
            raise InvalidSizeError("size 的每个分量必须为正整数: %r" % (size,))
        self._dims = dims

    # ------------------------------------------------------------------
    # 基本属性
    # ------------------------------------------------------------------
    @property
    def dims(self):
        """网格各轴长度 ``(nx, ny, nz)``。"""
        return self._dims

    @property
    def size(self):
        """网格尺寸（构造时传入的值）。"""
        return self._dims[0] if len(set(self._dims)) == 1 else self._dims

    def __repr__(self):
        return "VoxelMerge(%r)" % (self.size,)

    # ------------------------------------------------------------------
    # 校验
    # ------------------------------------------------------------------
    def _coord(self, coord):
        if isinstance(coord, (str, bytes)) or not hasattr(coord, "__len__"):
            raise InvalidVoxelError(
                "type", "体素坐标必须是整数三元组: %r" % (coord,), coord
            )
        if len(coord) != 3:
            raise InvalidVoxelError(
                "shape", "体素坐标必须恰好有三个分量: %r" % (coord,), coord
            )
        xyz = []
        for value in coord:
            if not _is_int(value):
                raise InvalidVoxelError(
                    "type", "体素坐标分量必须是整数: %r" % (coord,), coord
                )
            xyz.append(value)
        x, y, z = xyz
        nx, ny, nz = self._dims
        if not (0 <= x < nx and 0 <= y < ny and 0 <= z < nz):
            raise InvalidVoxelError(
                "range",
                "体素坐标越界 %r，合法范围 x∈[0,%d) y∈[0,%d) z∈[0,%d)"
                % (coord, nx, ny, nz),
                coord,
            )
        return (x, y, z)

    def _coords(self, operand, name="operand"):
        if operand is None or isinstance(operand, (str, bytes)):
            raise InvalidVoxelError(
                "type", "%s 必须是体素坐标的可迭代序列: %r" % (name, operand)
            )
        try:
            items = list(operand)
        except TypeError:
            raise InvalidVoxelError(
                "type", "%s 必须是体素坐标的可迭代序列: %r" % (name, operand)
            ) from None
        if not items:
            raise InvalidVoxelError("empty", "%s 不能为空集合" % name)
        return [self._coord(c) for c in items]

    # ------------------------------------------------------------------
    # 集合布尔运算
    # ------------------------------------------------------------------
    def union(self, *operands):
        """并集；可传入两个及以上占据集。"""
        return self._combine(operands, lambda sets: set().union(*sets))

    def intersect(self, *operands):
        """交集；可传入两个及以上占据集。"""
        return self._combine(operands, lambda sets: set.intersection(*sets))

    def subtract(self, *operands):
        """差集 ``a \\ b``（只接受两个占据集）。"""
        return self._combine(
            operands, lambda sets: sets[0] - sets[1], min_operands=2
        )

    # 常见同义词
    difference = subtract

    def _combine(self, operands, op, min_operands=1):
        if len(operands) < min_operands:
            raise InvalidVoxelError(
                "empty", "该操作至少需要 %d 个占据集" % min_operands
            )
        sets = []
        for i, operand in enumerate(operands):
            sets.append(set(self._coords(operand, "operand[%d]" % i)))
        # 先按规范校验全部输入，再计算结果，保证错误与操作无关。
        return sorted(op(sets))

    # ------------------------------------------------------------------
    # 边界与度量
    # ------------------------------------------------------------------
    def boundary_faces(self, a):
        """返回外表面单位面 :class:`Face` 的列表（按体素、法线排序）。

        每个面只在体素一侧存在；相邻体素之间的面不是边界面。``Face``
        的 ``corners`` 从外侧观察逆时针，满足
        ``cross(c1 - c0, c2 - c0) == normal``。
        """
        voxels = sorted(set(self._coords(a, "operand")))
        occupied = set(voxels)
        faces = []
        for x, y, z in voxels:
            for (nx, ny, nz), offsets in _FACE_TABLE:
                if (x + nx, y + ny, z + nz) not in occupied:
                    corners = tuple(
                        (x + dx, y + dy, z + dz) for dx, dy, dz in offsets
                    )
                    faces.append(Face((x, y, z), (nx, ny, nz), corners))
        return faces

    def normals(self, a):
        """返回每个外表面单位面的法线，与 :meth:`boundary_faces` 一一对应。"""
        return [face.normal for face in self.boundary_faces(a)]

    def surface(self, a):
        """外表面总面积（单位面的个数，整数）。

        单位立方体每个面面积为 1，所以两个相邻体素共享的面不计入，
        且每个体素贡献 ``6 - 相邻数``。
        """
        occupied = set(self._coords(a, "operand"))
        total = 0
        for x, y, z in occupied:
            for dx, dy, dz in _NEIGHBORS:
                if (x + dx, y + dy, z + dz) not in occupied:
                    total += 1
        return total

    def volume(self, a):
        """占据集的体积（去重后的体素数）。"""
        return len(set(self._coords(a, "operand")))
