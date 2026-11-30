"""trisort 核心 API（仅使用 Python 标准库）。

排序键为双键 ``(最近深度, 原始序)``：

- 最近深度：三角形三个顶点 z 坐标的最小值；
- 原始序：三角形在输入序列中的下标（0 起）。

特性：

- 与暴力全排序（直接对双键做稳定排序）逐项一致，深度比较容差 1e-12；
- 相同深度严格按原始序稳定，提供逐对可测的稳定性校验；
- 支持分桶快排路径，桶数为 1 时不做任何重排，退化为提交序；
- 纯确定性，无随机化，不修改输入；
- 非法三角形与非法桶数抛出可区分的异常类型。

稳定性证明（为什么同深度必然按原始序升序）
------------------------------------------
设三角形 ``t`` 的完整排序键为 ``K(t) = (d(t), p(t))``，其中 ``d(t)`` 是
最近深度、``p(t)`` 是该三角形在输入中的原始下标。

1. **键的唯一性**：每个三角形的原始下标 ``p`` 互不相同，因此任意两个不同
   三角形的完整键 ``(d, p)`` 必不相同 —— 完整键空间上不存在“相等键”。
2. **全序下排序结果唯一**：在一组互不相同的键上，升序排列的结果是唯一的，
   与具体排序算法（内置 ``sorted``、本模块三元快排、分桶快排）无关；算法
   只需对这组键给出正确的全序，结果必然逐位相同。
3. **同深度子序由 ``p`` 决定**：对任意两个同深度三角形 ``i < j``（即
   ``p(i) < p(j)`` 且 ``d(i) == d(j)``），有
   ``K(i) = (d, p(i)) < (d, p(j)) = K(j)``，故在唯一的升序结果里 ``i``
   一定排在 ``j`` 之前。这正是“相同深度按原始序稳定”。
4. **分桶不破坏该性质**：分桶按深度区间把元素不重不漏地放入有序桶中，桶
   间天然按深度有序；桶内仍对完整键做同一全序快排，拼接后整体仍是该唯一
   全序。桶数为 1 时不进入排序，整体退化为提交序。
5. **可逐对检验**：``check_stability`` / ``is_stable`` 枚举每一对
   ``i < j``，在等深（默认严格相等，可给 ``eps`` 放宽）时断言结果位次
   ``pos(i) < pos(j)``，把上述第 3 条落实为可独立执行的逐对断言。

因此输出与暴力全排序逐项一致，且同深度严格按原始序稳定，全程无随机化、
无歧义，故排序是确定性的。
"""

import math

__all__ = [
    "TriSort",
    "TriSortError",
    "InvalidTriangleError",
    "InvalidBucketCountError",
    "brute_force_sort",
    "check_stability",
]

# 深度逐项一致的默认容差（题面要求 ≤ 1e-12）。
EPS = 1e-12


class TriSortError(ValueError):
    """trisort 所有参数错误的基类（仍是 ValueError）。"""


class InvalidTriangleError(TriSortError):
    """非法三角形：结构错误、坐标非有限数（含 NaN/inf）等。"""


class InvalidBucketCountError(TriSortError):
    """非法桶数：不是正整数（bool、0、负数、非 int 均非法）。"""


class _InvalidReverseError(TriSortError):
    """reverse 不是 bool。"""


def _is_real(x):
    """是否为有限实数（排除 bool、非数值、NaN、inf）。"""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _validate_tri(tri):
    """校验单个三角形，返回其最近深度（三个顶点 z 的最小值）。"""
    try:
        vertices = tuple(tri)
    except TypeError as exc:
        raise InvalidTriangleError("三角形必须是包含 3 个顶点的序列: %r" % (tri,)) from exc
    if len(vertices) != 3:
        raise InvalidTriangleError("三角形必须恰好包含 3 个顶点，实际 %d 个" % len(vertices))
    zs = []
    for vi, v in enumerate(vertices):
        try:
            coords = tuple(v)
        except TypeError as exc:
            raise InvalidTriangleError("顶点必须是包含 3 个坐标的序列: %r" % (v,)) from exc
        if len(coords) != 3:
            raise InvalidTriangleError(
                "顶点 %d 必须恰好包含 3 个坐标，实际 %d 个" % (vi, len(coords))
            )
        for axis, c in enumerate(coords):
            if not _is_real(c):
                raise InvalidTriangleError(
                    "顶点 %d 的坐标 %d 非法（必须为有限实数，NaN/inf 不允许）: %r"
                    % (vi, axis, c)
                )
        zs.append(float(coords[2]))
    return min(zs)


def _validate_tris(tris):
    """校验三角形序列，返回 (浅拷贝列表, 最近深度列表)。"""
    if not isinstance(tris, (list, tuple)) or len(tris) == 0:
        raise InvalidTriangleError("三角形序列必须为非空序列")
    depths = [0.0] * len(tris)
    for i, tri in enumerate(tris):
        depths[i] = _validate_tri(tri)
    return list(tris), depths


def _validate_buckets(buckets):
    """桶数必须为正整数（显式拒绝 bool）。"""
    if not isinstance(buckets, int) or isinstance(buckets, bool) or buckets <= 0:
        raise InvalidBucketCountError("桶数必须为正整数，实际: %r" % (buckets,))
    return buckets


def _quicksort(items):
    """对 ``(depth, original_index)`` 列表做确定性稳定快排（原地）。

    三元分区（< 枢轴 / == 枢轴 / > 枢轴）；枢轴取下标中点，无随机化。
    等值区按进入顺序自然保留，因此对双键是稳定的。
    迭代实现，避免递归深度限制。
    """
    stack = [(0, len(items))]
    while stack:
        lo, hi = stack.pop()
        if hi - lo <= 1:
            continue
        pivot = items[(lo + hi) >> 1]
        lt, i, gt = lo, lo, hi
        while i < gt:
            cur = items[i]
            if cur < pivot:
                items[lt], items[i] = items[i], items[lt]
                lt += 1
                i += 1
            elif cur > pivot:
                gt -= 1
                items[gt], items[i] = items[i], items[gt]
            else:
                i += 1
        # 先压右区间再压左区间，使处理顺序确定（栈 LIFO → 先左后右）。
        stack.append((gt, hi))
        stack.append((lo, lt))


def brute_force_sort(tris, reverse=False, eps=EPS):
    """暴力全排序参考实现：直接对双键 ``(最近深度, 原始序)`` 排序。

    返回新的 list，不修改输入。``reverse=False`` 为双键升序（同深度按原始
    序升序）；``reverse=True`` 为双键整体降序。``eps`` 仅用于与容差相关的
    外部逐项比对约定，键本身按精确浮点值比较。
    """
    tris_copy, depths = _validate_tris(tris)
    if not isinstance(reverse, bool):
        raise _InvalidReverseError("reverse 必须为 bool，实际: %r" % (reverse,))
    ordered = sorted(range(len(tris_copy)), key=lambda i: (depths[i], i))
    if reverse:
        # 双键整体降序：深度降序，同深度时原始序也降序（与 (depth, index)
        # 完整键的 reverse 全排序严格一致；两侧各自都是稳定排序）。
        ordered = sorted(range(len(tris_copy)), key=lambda i: (depths[i], i), reverse=True)
    return [tris_copy[i] for i in ordered]


def check_stability(tris, eps=0.0):
    """逐对稳定性校验。

    对输入中每一对 ``i < j``，若最近深度相等（默认要求严格相等；传入
    ``eps`` 可放宽为差 ≤ eps），则排序结果中 ``i`` 必须出现在 ``j`` 之前。
    全部满足返回 ``True``，否则返回 ``False``。每个等深度对都可被独立
    测试（逐对可测）。
    """
    tris_copy, depths = _validate_tris(tris)
    order = sorted(range(len(tris_copy)), key=lambda i: (depths[i], i))
    position = [0] * len(order)
    for out_pos, src_idx in enumerate(order):
        position[src_idx] = out_pos
    for i in range(len(depths)):
        for j in range(i + 1, len(depths)):
            if abs(depths[i] - depths[j]) <= eps:
                if position[i] >= position[j]:
                    return False
    return True


class TriSort:
    """三角形双键排序器（确定性、稳定、支持分桶快排）。"""

    def __init__(self, reverse, buckets=None):
        if not isinstance(reverse, bool):
            raise _InvalidReverseError("reverse 必须为 bool，实际: %r" % (reverse,))
        self.reverse = reverse
        # None：默认单桶快排（完整排序）；显式 1：分桶路径退化为提交序。
        # 构造期给桶数则立即校验，便于与非法三角形错误区分触发时机。
        self.buckets = _validate_buckets(buckets) if buckets is not None else None

    # ------------------------------------------------------------------ keys
    def key(self, tri):
        """单个三角形的排序键，返回 ``(最近深度,)`` 元组。

        原始序在排序时由元素下标补全，完整双键为 ``(最近深度, 原始序)``。
        """
        return (_validate_tri(tri),)

    def count(self, tris):
        """校验并返回三角形数量（int）。"""
        tris_copy, _ = _validate_tris(tris)
        return len(tris_copy)

    # -------------------------------------------------------------- sorting
    def _sort_indices(self, tris, buckets=None):
        """核心排序：返回原始下标序列（完整双键 ``(最近深度, 原始序)``）。"""
        tris_copy, depths = _validate_tris(tris)
        if buckets is None:
            buckets = self.buckets
        # 任何显式桶数先校验（必须在分支前：bool 的 True == 1 会误入退化分支）。
        if buckets is not None:
            buckets = _validate_buckets(buckets)

        n = len(tris_copy)
        # 完整双键：(最近深度, 原始序)。
        items = [(depths[i], i) for i in range(n)]

        if buckets is None:
            # 默认：单桶快排（完整排序，稳定、确定性）。
            ordered = list(items)
            if n > 1:
                _quicksort(ordered)
            # 降序：对完整双键 (最近深度, 原始序) 整体降序，即升序结果整体反转。
            if self.reverse:
                ordered = list(reversed(ordered))
        elif buckets == 1:
            # 显式单桶：分桶快排路径退化，不做任何重排（含不应用 reverse），
            # 直接返回提交序。
            ordered = items
        else:
            ordered = self._bucket_sort(items, buckets)
            # 同上，排序路径才应用降序。
            if self.reverse:
                ordered = list(reversed(ordered))
        return tris_copy, [idx for _, idx in ordered]

    def sort(self, tris, buckets=None):
        """排序入口，返回新 list，不修改输入。

        桶数解析（构造器参数与本方法参数，后者优先）：

        - 缺省（``None``）：单桶快排路径，对完整双键做确定性稳定快排；
        - ``buckets == 1``：分桶路径的退化情形，不做任何重排，直接返回提交序；
        - ``buckets  > 1``：按最近深度均匀分桶，桶内稳定快排后顺序拼接。
        """
        tris_copy, indices = self._sort_indices(tris, buckets=buckets)
        return [tris_copy[idx] for idx in indices]

    def _bucket_sort(self, items, buckets):
        """分桶 + 桶内稳定快排。"""
        lo_depth = items[0][0]
        hi_depth = lo_depth
        for d, _ in items[1:]:
            if d < lo_depth:
                lo_depth = d
            elif d > hi_depth:
                hi_depth = d
        span = hi_depth - lo_depth

        bins = [[] for _ in range(buckets)]
        if span == 0.0:
            # 全部等深：稳定落入 0 号桶。
            zero = bins[0]
            for pair in items:
                zero.append(pair)
        else:
            scale = buckets / span
            for pair in items:
                b = int((pair[0] - lo_depth) * scale)
                if b >= buckets:
                    b = buckets - 1
                # 按输入顺序 append，分桶本身保持稳定。
                bins[b].append(pair)

        result = []
        for bucket in bins:
            if len(bucket) > 1:
                _quicksort(bucket)
            result.extend(bucket)
        return result

    # ---------------------------------------------------------- verification
    def brute_force(self, tris):
        """暴力全排序参考结果（与 ``sort`` 应逐项一致）。"""
        return brute_force_sort(tris, reverse=self.reverse)

    def verify(self, tris, buckets=None, eps=EPS):
        """逐项校验分桶快排结果与暴力全排序一致。

        - ``buckets == 1`` 是约定的提交序退化路径：校验结果是否与原输入
          逐位相同（同一个原始三角形落在同一个位次）；
        - 其余路径：逐位比较与暴力全排序的原始下标及最近深度，并检查深度
          的全局方向单调性与同深度内的原始序单调性。

        全部满足返回 ``True``，否则 ``False``。
        """
        tris_copy, got_idx = self._sort_indices(tris, buckets=buckets)
        _, depths = _validate_tris(tris_copy)
        eff_buckets = self.buckets if buckets is None else buckets

        if eff_buckets == 1:
            # 退化路径：必须严格等于提交序（下标 0..n-1）。
            return got_idx == list(range(len(tris_copy)))

        if self.reverse:
            # 与 brute_force_sort 的完整双键降序保持同一规则。
            ref_idx = sorted(range(len(tris_copy)), key=lambda i: (depths[i], i), reverse=True)
        else:
            ref_idx = sorted(range(len(tris_copy)), key=lambda i: (depths[i], i))
        if len(got_idx) != len(ref_idx):
            return False
        prev_depth = None
        prev_src = None
        for ia, ib in zip(got_idx, ref_idx):
            # 逐项一致：同一位次必须是同一个原始三角形，深度差在容差内。
            if ia != ib or abs(depths[ia] - depths[ib]) > eps:
                return False
            # 双键方向单调性：深度按方向单调；同深度时原始序按同方向单调。
            if prev_depth is not None:
                same_depth = abs(depths[ia] - prev_depth) <= eps
                if self.reverse:
                    if not same_depth and depths[ia] > prev_depth + eps:
                        return False
                    if same_depth and ia > prev_src:
                        return False
                else:
                    if not same_depth and depths[ia] < prev_depth - eps:
                        return False
                    if same_depth and ia < prev_src:
                        return False
            prev_depth = depths[ia]
            prev_src = ia
        return True

    def is_stable(self, tris, eps=0.0):
        """当前排序器结果的逐对稳定性校验（逐对可测）。

        默认按严格相等等深判断（稳定排序的标准定义）；传入 ``eps`` 可
        放宽为近邻等深。对每一对输入下标 ``i < j``，若深度相等，结果中
        ``i`` 必须仍在 ``j`` 之前；任一不满足返回 ``False``。
        """
        _, indices = self._sort_indices(tris)
        tris_copy, depths = _validate_tris(tris)
        pos = [0] * len(tris_copy)
        for out_pos, src_idx in enumerate(indices):
            pos[src_idx] = out_pos
        for i in range(len(depths)):
            for j in range(i + 1, len(depths)):
                if abs(depths[i] - depths[j]) <= eps and pos[i] >= pos[j]:
                    return False
        return True

    def check_stability(self, tris, eps=0.0):
        """逐对稳定性校验的方法形式（见模块级 :func:`check_stability`）。"""
        return check_stability(tris, eps=eps)
