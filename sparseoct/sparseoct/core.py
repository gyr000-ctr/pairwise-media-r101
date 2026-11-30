"""sparseoct 核心 API（仅标准库）。

结构
----
``SparseOct`` 是一棵规范化的稀疏八叉树：

* 根节点覆盖整个 ``[0, 2**depth)**3`` 域，根所在的层级指数为 ``depth``。
* 全空的子树不分配节点；空树没有根节点（``nodes() == 0``）。
* 内部节点恰好有 8 个孩子槽位；孩子可以是 ``None``（空子树）。
* 叶节点保存一个统一的值。插入/删除后自底向上合并：若 8 个孩子都是
  同值叶节点，则它们折叠成一个叶节点（叶层级由此一致性决定）。
* 因而不存在“所有孩子都为空”的内部节点，也不存在可以被合并却未合并
  的兄弟叶节点，节点数等于解析式给出的最小八叉树节点数。

计数
----
``nodes()`` / ``allocated()`` 是当前存活的节点数（O(1) 维护），
``leaves()`` 是叶节点数。点查询 ``get`` 只沿一条根到叶的路径下行，
``last_query_ops`` 记录访问过的节点数，最多为树高 ``depth + 1``。

错误
----
非法深度、非法坐标、非法值分别抛出 ``InvalidDepthError``、
``InvalidCoordError``、``InvalidValueError``（均为 ``ValueError`` 的子类，
因此可以互相区分，也能被 ``except ValueError`` 捕获）。
"""

import math

__all__ = [
    "SparseOct",
    "OctreeError",
    "InvalidDepthError",
    "InvalidCoordError",
    "InvalidValueError",
]

# 允许的最大深度。深度决定每轴坐标上界 2**depth；取 62 是为了让单点
# 插入/查询的递归层数与域尺寸都保持在合理范围。
MAX_DEPTH = 62

_INF = math.inf


class OctreeError(ValueError):
    """sparseoct 所有非法输入的基类。"""


class InvalidDepthError(OctreeError):
    """非法深度（类型错误、<= 0 或超过 MAX_DEPTH）。"""


class InvalidCoordError(OctreeError):
    """非法坐标（非整数、NaN、越界）。"""


class InvalidValueError(OctreeError):
    """非法值（非数值、NaN/Inf 或负数）。"""


class _Node:
    """八叉树节点。

    ``children is None`` 表示叶节点，``value`` 为叶值（非零）；
    否则为内部节点，``children`` 是长度 8 的列表，元素为 ``_Node`` 或 ``None``。
    """

    __slots__ = ("children", "value")

    def __init__(self, children=None, value=0):
        self.children = children
        self.value = value


class SparseOct:
    """稀疏八叉树（自底向上合并 + 叶层级）。"""

    def __init__(self, depth):
        # 必须是真正的 int：拒绝 bool（bool 是 int 的子类）与 float/str。
        if type(depth) is not int:
            raise InvalidDepthError(
                "depth must be an integer, got %r" % (depth,)
            )
        if not (1 <= depth <= MAX_DEPTH):
            raise InvalidDepthError(
                "depth must be in [1, %d], got %r" % (MAX_DEPTH, depth)
            )
        self._depth = depth
        self._size = 1 << depth
        self._root = None
        # 当前存活节点数 / 叶节点数，O(1) 维护。
        self._alloc = 0
        self._leaves = 0
        # 查询统计。
        self._queries = 0
        self._last_ops = 0
        self._total_ops = 0

    # ------------------------------------------------------------------
    # 基本属性
    # ------------------------------------------------------------------
    def depth(self):
        """树的深度（域边长指数），构造时指定。"""
        return self._depth

    def height(self):
        """树高（根到叶的节点数），等于 ``depth + 1``。"""
        return self._depth + 1

    def size(self):
        """每轴坐标上界 ``2**depth``。"""
        return self._size

    def nodes(self):
        """当前分配的节点总数（全空子树不计数）。"""
        return self._alloc

    def allocated(self):
        """``nodes()`` 的别名。"""
        return self._alloc

    def leaves(self):
        """当前叶节点数（合并后每个统一立方体算一个叶）。"""
        return self._leaves

    def is_empty(self):
        """树是否为空。"""
        return self._root is None

    # ------------------------------------------------------------------
    # 校验
    # ------------------------------------------------------------------
    def _check_coord(self, x, y, z):
        if type(x) is not int or type(y) is not int or type(z) is not int:
            raise InvalidCoordError(
                "coordinates must be integers, got %r" % ((x, y, z),)
            )
        n = self._size
        if not (0 <= x < n and 0 <= y < n and 0 <= z < n):
            raise InvalidCoordError(
                "coordinates %r out of range [0, %d)" % ((x, y, z), n)
            )

    @staticmethod
    def _check_value(v):
        if type(v) is not int and type(v) is not float:
            raise InvalidValueError(
                "value must be int or float, got %r" % (v,)
            )
        if v != v or v == _INF or v == -_INF or not (v >= 0):
            raise InvalidValueError(
                "value must be a finite non-negative number, got %r" % (v,)
            )

    # ------------------------------------------------------------------
    # 节点创建 / 释放（维护 O(1) 计数器）
    # ------------------------------------------------------------------
    def _new_leaf(self, v):
        self._alloc += 1
        self._leaves += 1
        return _Node(None, v)

    def _new_internal(self, children):
        self._alloc += 1
        return _Node(children, 0)

    def _discard_leaf(self):
        self._alloc -= 1
        self._leaves -= 1

    def _discard_internal(self):
        self._alloc -= 1

    def _expand_leaf(self, leaf):
        """把一个统一叶节点展开为 8 个同值叶孩子，返回内部节点。"""
        v = leaf.value
        children = []
        for _ in range(8):
            children.append(self._new_leaf(v))
        self._discard_leaf()
        return self._new_internal(children)

    def _merge(self, node):
        """自底向上合并：8 个同值叶孩子折叠为一个叶；全空内部节点删除。"""
        children = node.children
        first = children[0]
        if first is not None and first.children is None:
            value = first.value
            for c in children:
                if c is None or c.children is not None or c.value != value:
                    break
            else:
                # 8 个孩子都是同值叶：折叠。
                for c in children:
                    self._discard_leaf()
                self._discard_internal()
                return self._new_leaf(value)
        # 理论上插入路径不会产生全空内部节点，删除路径可能。
        if all(c is None for c in children):
            self._discard_internal()
            return None
        return node

    # ------------------------------------------------------------------
    # 写入 / 删除
    # ------------------------------------------------------------------
    @staticmethod
    def _octant(x, y, z, level):
        # level 是父节点的层级指数；取第 level-1 位。
        return (((x >> (level - 1)) & 1) << 2) | \
               (((y >> (level - 1)) & 1) << 1) | \
               ((z >> (level - 1)) & 1)

    def _insert(self, node, level, x, y, z, v):
        """返回 (node, changed)。"""
        if level == 0:
            if node is None:
                return self._new_leaf(v), True
            # 叶节点。
            if node.value == v:
                return node, False
            node.value = v
            return node, True

        if node is None:
            node = self._new_internal([None] * 8)
        elif node.children is None:
            if node.value == v:
                # 整块已是目标值，路径上的节点无需存在。
                return node, False
            node = self._expand_leaf(node)

        idx = self._octant(x, y, z, level)
        child, changed = self._insert(
            node.children[idx], level - 1, x, y, z, v
        )
        node.children[idx] = child
        return self._merge(node), changed

    def _remove(self, node, level, x, y, z):
        """删除 (x,y,z) 的值（置空），返回 (node, changed)。"""
        if node is None:
            return None, False
        if level == 0:
            self._discard_leaf()
            return None, True

        if node.children is None:
            # 统一叶内打洞：展开后删除目标单元。
            node = self._expand_leaf(node)

        idx = self._octant(x, y, z, level)
        child, changed = self._remove(
            node.children[idx], level - 1, x, y, z
        )
        node.children[idx] = child
        return self._merge(node), changed

    def set(self, x, y, z, v):
        """写入 ``(x, y, z)`` 的值 ``v``；``v == 0`` 表示清除。

        返回 ``bool``：是否改变了树（新值与原值不同）。
        """
        self._check_coord(x, y, z)
        self._check_value(v)
        if v == 0:
            root, changed = self._remove(self._root, self._depth, x, y, z)
        else:
            root, changed = self._insert(self._root, self._depth, x, y, z, v)
        self._root = root
        return changed

    def clear(self, x, y, z):
        """等价于 ``set(x, y, z, 0)``。"""
        return self.set(x, y, z, 0)

    def unset(self, x, y, z):
        """``clear`` 的别名。"""
        return self.set(x, y, z, 0)

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def get(self, x, y, z):
        """读取 ``(x, y, z)`` 的值；空单元返回 ``0``。

        只沿一条根到叶的路径下行；访问节点数记录在
        ``last_query_ops`` 中，最多为 ``depth + 1``（树高）。
        """
        self._check_coord(x, y, z)
        node = self._root
        level = self._depth
        ops = 0
        while node is not None:
            ops += 1
            children = node.children
            if children is None:
                break
            level -= 1
            idx = (((x >> level) & 1) << 2) | \
                  (((y >> level) & 1) << 1) | \
                  ((z >> level) & 1)
            node = children[idx]

        self._queries += 1
        self._last_ops = ops
        self._total_ops += ops
        if node is None:
            return 0
        return node.value

    def _lookup(self, x, y, z):
        """不计入查询统计的内部查询（用于辅助方法）。"""
        node = self._root
        level = self._depth
        while node is not None:
            children = node.children
            if children is None:
                return level, node.value
            level -= 1
            idx = (((x >> level) & 1) << 2) | \
                  (((y >> level) & 1) << 1) | \
                  ((z >> level) & 1)
            node = children[idx]
        return -1, 0

    def leaf_level(self, x, y, z):
        """点所在叶的层级指数。

        叶层级由“8 个孩子是否同值”自底向上合并决定；返回值 ``L`` 表示
        该点属于一个边长为 ``2**L`` 的统一立方体（``0`` 为单位体素，
        ``depth`` 为整个域）。空单元返回 ``-1``。
        """
        self._check_coord(x, y, z)
        level, _ = self._lookup(x, y, z)
        return level

    # 常见别名。
    def level(self, x, y, z):
        """``leaf_level`` 的别名。"""
        return self.leaf_level(x, y, z)

    def leaf_depth(self, x, y, z):
        """``leaf_level`` 的别名。"""
        return self.leaf_level(x, y, z)

    def cell_level(self, x, y, z):
        """``leaf_level`` 的别名。"""
        return self.leaf_level(x, y, z)

    def cell_size(self, x, y, z):
        """点所在（合并后）叶立方体的边长；空单元返回 ``0``。"""
        level = self.leaf_level(x, y, z)
        return 0 if level < 0 else (1 << level)

    # ------------------------------------------------------------------
    # 统计
    # ------------------------------------------------------------------
    @property
    def last_query_ops(self):
        """最近一次 ``get`` 访问的节点数（<= 树高）。"""
        return self._last_ops

    @property
    def last_ops(self):
        """``last_query_ops`` 的别名。"""
        return self._last_ops

    @property
    def query_count(self):
        """已执行的 ``get`` 次数。"""
        return self._queries

    @property
    def total_query_ops(self):
        """所有 ``get`` 的访问节点数之和。"""
        return self._total_ops

    def reset_stats(self):
        """清零查询统计。"""
        self._queries = 0
        self._last_ops = 0
        self._total_ops = 0

    def stats(self):
        """返回当前结构 / 查询统计。"""
        return {
            "depth": self._depth,
            "height": self._depth + 1,
            "size": self._size,
            "nodes": self._alloc,
            "leaves": self._leaves,
            "internal": self._alloc - self._leaves,
            "queries": self._queries,
            "last_query_ops": self._last_ops,
            "ops": self._last_ops,
            "total_query_ops": self._total_ops,
        }

    def __repr__(self):
        return (
            "SparseOct(depth=%d, nodes=%d, leaves=%d)"
            % (self._depth, self._alloc, self._leaves)
        )
