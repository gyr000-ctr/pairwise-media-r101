"""meshsdf 核心 API（仅使用 Python 标准库）。

网格有向距离场：

* 距离：点到最近 *非退化* 三角形的精确距离。
  点-三角形最近点采用 Ericson《Real-Time Collision Detection》的 Voronoi
  特征区域解析算法（非迭代近似），全程比较平方距离，最后一次 ``sqrt``。
* 符号：广义伪法线（pseudo-normal）判定。
  最近点落在面内用面法线、落在边上用相邻面法线之和归一化（边伪法线）、
  落在顶点上用角度加权顶点伪法线；``dot(n, p - closest) < 0`` 判为内部（负）。
* 退化（零面积）三角形不参与最近点搜索；若整张网格全部退化，
  回退为到最近顶点的距离，仍保证返回有限值。
* 加速：均衡中值划分 BVH + 最近优先（best-first，按节点 AABB 到查询点
  的平方距离下界做最小堆）遍历，配合近侧叶子预热建立紧初始上界。
  纯 Python 下典型网格万次查询在数百微秒量级。
"""

import heapq
import math

# 叶子节点三角形数上限（best-first 下小叶子更优）
_LEAF = 3
# 面积退化阈值：|cross|^2 <= _DEGEN_REL * |ab|^2 * |ac|^2 视为零面积
_DEGEN_REL = 1e-24


def _is_number(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def _as_vec3(v, what):
    """把输入校验成 3 个有限 float；非法一律抛 ValueError。"""
    if isinstance(v, (str, bytes, bytearray)):
        raise ValueError("%s 必须是含 3 个有限数的序列" % what)
    try:
        x, y, z = v
    except (TypeError, ValueError):
        raise ValueError("%s 必须是含 3 个有限数的序列" % what)
    if not (_is_number(x) and _is_number(y) and _is_number(z)):
        raise ValueError("%s 的分量必须是有限数" % what)
    return float(x), float(y), float(z)


def _tri_closest(px, py, pz, t):
    """点到三角形的精确最近点。

    t = (ax, ay, az, bx, by, bz, cx, cy, cz)
    返回 (距离平方, 最近点 x, y, z, 区域码)
    区域码：0=面内, 1=AB 边, 2=AC 边, 3=BC 边, 4=顶点 A, 5=B, 6=C
    """
    ax, ay, az, bx, by, bz, cx, cy, cz = t

    abx = bx - ax
    aby = by - ay
    abz = bz - az
    acx = cx - ax
    acy = cy - ay
    acz = cz - az

    apx = px - ax
    apy = py - ay
    apz = pz - az
    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz
    if d1 <= 0.0 and d2 <= 0.0:
        return apx * apx + apy * apy + apz * apz, ax, ay, az, 4

    bpx = px - bx
    bpy = py - by
    bpz = pz - bz
    d3 = abx * bpx + aby * bpy + abz * bpz
    d4 = acx * bpx + acy * bpy + acz * bpz
    if d3 >= 0.0 and d4 <= d3:
        return bpx * bpx + bpy * bpy + bpz * bpz, bx, by, bz, 5

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        denom = d1 - d3
        v = d1 / denom if denom > 0.0 else 0.0
        qx = ax + v * abx
        qy = ay + v * aby
        qz = az + v * abz
        dx = px - qx
        dy = py - qy
        dz = pz - qz
        return dx * dx + dy * dy + dz * dz, qx, qy, qz, 1

    cpx = px - cx
    cpy = py - cy
    cpz = pz - cz
    d5 = abx * cpx + aby * cpy + abz * cpz
    d6 = acx * cpx + acy * cpy + acz * cpz
    if d6 >= 0.0 and d5 <= d6:
        return cpx * cpx + cpy * cpy + cpz * cpz, cx, cy, cz, 6

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        denom = d2 - d6
        w = d2 / denom if denom > 0.0 else 0.0
        qx = ax + w * acx
        qy = ay + w * acy
        qz = az + w * acz
        dx = px - qx
        dy = py - qy
        dz = pz - qz
        return dx * dx + dy * dy + dz * dz, qx, qy, qz, 2

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        denom = (d4 - d3) + (d5 - d6)
        w = (d4 - d3) / denom if denom > 0.0 else 0.0
        qx = bx + w * (cx - bx)
        qy = by + w * (cy - by)
        qz = bz + w * (cz - bz)
        dx = px - qx
        dy = py - qy
        dz = pz - qz
        return dx * dx + dy * dy + dz * dz, qx, qy, qz, 3

    # 面内 Voronoi 区域：最近点为三角形平面上的重心投影
    denom = va + vb + vc
    v = vb / denom if denom != 0.0 else 0.0
    w = vc / denom if denom != 0.0 else 0.0
    qx = ax + abx * v + acx * w
    qy = ay + aby * v + acy * w
    qz = az + abz * v + acz * w
    dx = px - qx
    dy = py - qy
    dz = pz - qz
    return dx * dx + dy * dy + dz * dz, qx, qy, qz, 0


def _tri_dist2(px, py, pz, t):
    """仅返回点到三角形的距离平方（BVH 热路径用，避免构造多余元组）。"""
    ax, ay, az, bx, by, bz, cx, cy, cz = t
    abx = bx - ax
    aby = by - ay
    abz = bz - az
    acx = cx - ax
    acy = cy - ay
    acz = cz - az

    apx = px - ax
    apy = py - ay
    apz = pz - az
    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz
    if d1 <= 0.0 and d2 <= 0.0:
        return apx * apx + apy * apy + apz * apz

    bpx = px - bx
    bpy = py - by
    bpz = pz - bz
    d3 = abx * bpx + aby * bpy + abz * bpz
    d4 = acx * bpx + acy * bpy + acz * bpz
    if d3 >= 0.0 and d4 <= d3:
        return bpx * bpx + bpy * bpy + bpz * bpz

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        denom = d1 - d3
        v = d1 / denom if denom > 0.0 else 0.0
        qx = ax + v * abx
        qy = ay + v * aby
        qz = az + v * abz
        dx = px - qx
        dy = py - qy
        dz = pz - qz
        return dx * dx + dy * dy + dz * dz

    cpx = px - cx
    cpy = py - cy
    cpz = pz - cz
    d5 = abx * cpx + aby * cpy + abz * cpz
    d6 = acx * cpx + acy * cpy + acz * cpz
    if d6 >= 0.0 and d5 <= d6:
        return cpx * cpx + cpy * cpy + cpz * cpz

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        denom = d2 - d6
        w = d2 / denom if denom > 0.0 else 0.0
        qx = ax + w * acx
        qy = ay + w * acy
        qz = az + w * acz
        dx = px - qx
        dy = py - qy
        dz = pz - qz
        return dx * dx + dy * dy + dz * dz

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        denom = (d4 - d3) + (d5 - d6)
        w = (d4 - d3) / denom if denom > 0.0 else 0.0
        qx = bx + w * (cx - bx)
        qy = by + w * (cy - by)
        qz = bz + w * (cz - bz)
        dx = px - qx
        dy = py - qy
        dz = pz - qz
        return dx * dx + dy * dy + dz * dz

    denom = va + vb + vc
    v = vb / denom if denom != 0.0 else 0.0
    w = vc / denom if denom != 0.0 else 0.0
    qx = ax + abx * v + acx * w
    qy = ay + aby * v + acy * w
    qz = az + abz * v + acz * w
    dx = px - qx
    dy = py - qy
    dz = pz - qz
    return dx * dx + dy * dy + dz * dz


class MeshSdf:
    """三角形网格的有向距离场查询结构。

    Parameters
    ----------
    verts : 序列，每项为含 3 个有限数的序列（顶点坐标）
    tris  : 非空序列，每项为含 3 个整数下标的序列（三角形）

    Raises
    ------
    ValueError : 顶点/三角形为空、维度或下标非法、坐标含 NaN/Inf 等
    """

    def __init__(self, verts, tris):
        # ---------- 输入校验 ----------
        if isinstance(verts, (str, bytes, bytearray)):
            raise ValueError("verts 必须是顶点序列")
        try:
            verts = list(verts)
        except TypeError:
            raise ValueError("verts 必须是顶点序列")
        if not verts:
            raise ValueError("verts 不能为空")
        nverts = len(verts)
        vs = [_as_vec3(v, "顶点") for v in verts]

        if isinstance(tris, (str, bytes, bytearray)):
            raise ValueError("tris 必须是三角形下标序列")
        try:
            tris = list(tris)
        except TypeError:
            raise ValueError("tris 必须是三角形下标序列")
        if not tris:
            raise ValueError("tris 不能为空")

        clean_tris = []
        for t in tris:
            if isinstance(t, (str, bytes, bytearray)):
                raise ValueError("三角形必须是 3 个整数下标")
            try:
                i, j, k = t
            except (TypeError, ValueError):
                raise ValueError("三角形必须是 3 个整数下标")
            if not (isinstance(i, int) and isinstance(j, int)
                    and isinstance(k, int)):
                raise ValueError("三角形下标必须是整数")
            if not (0 <= i < nverts and 0 <= j < nverts
                    and 0 <= k < nverts):
                raise ValueError("三角形下标越界")
            clean_tris.append((i, j, k))

        # ---------- 三角形几何 + 伪法线累加 ----------
        tdata = []          # 每三角形 9 个坐标
        tverts = []         # 每三角形的 (i, j, k)
        fnormals = []       # 每三角形的单位面法线
        vnorm_acc = [[0.0, 0.0, 0.0] for _ in range(nverts)]
        edge_norms = {}     # (min,max) -> [法线累加]

        for (i, j, k) in clean_tris:
            ax, ay, az = vs[i]
            bx, by, bz = vs[j]
            cx, cy, cz = vs[k]

            abx, aby, abz = bx - ax, by - ay, bz - az
            acx, acy, acz = cx - ax, cy - ay, cz - az
            nxv = aby * acz - abz * acy
            nyv = abz * acx - abx * acz
            nzv = abx * acy - aby * acx
            n2 = nxv * nxv + nyv * nyv + nzv * nzv
            ab2 = abx * abx + aby * aby + abz * abz
            ac2 = acx * acx + acy * acy + acz * acz

            # 零面积（含重复顶点、共线）退化三角形：不参与最近点
            if n2 <= _DEGEN_REL * ab2 * ac2:
                continue

            nlen = math.sqrt(n2)
            ux, uy, uz = nxv / nlen, nyv / nlen, nzv / nlen
            tdata.append((ax, ay, az, bx, by, bz, cx, cy, cz))
            tverts.append((i, j, k))
            fnormals.append((ux, uy, uz))

            # 顶点角度加权伪法线：累加 夹角 * 单位面法线
            dot_a = abx * acx + aby * acy + abz * acz
            ang_a = math.atan2(nlen, dot_a)
            vnorm_acc[i][0] += ang_a * ux
            vnorm_acc[i][1] += ang_a * uy
            vnorm_acc[i][2] += ang_a * uz

            bax, bay, baz = -abx, -aby, -abz
            bcx, bcy, bcz = acx - abx, acy - aby, acz - abz
            dot_b = bax * bcx + bay * bcy + baz * bcz
            ang_b = math.atan2(nlen, dot_b)
            vnorm_acc[j][0] += ang_b * ux
            vnorm_acc[j][1] += ang_b * uy
            vnorm_acc[j][2] += ang_b * uz

            cax, cay, caz = -acx, -acy, -acz
            cbx, cby, cbz = abx - acx, aby - acy, abz - acz
            dot_c = cax * cbx + cay * cby + caz * cbz
            ang_c = math.atan2(nlen, dot_c)
            vnorm_acc[k][0] += ang_c * ux
            vnorm_acc[k][1] += ang_c * uy
            vnorm_acc[k][2] += ang_c * uz

            # 边伪法线：收集相邻面法线
            for e in ((i, j), (j, k), (k, i)):
                key = e if e[0] < e[1] else (e[1], e[0])
                acc = edge_norms.get(key)
                if acc is None:
                    edge_norms[key] = [ux, uy, uz]
                else:
                    acc[0] += ux
                    acc[1] += uy
                    acc[2] += uz

        # 归一化顶点伪法线（零向量保持零，符号判定时按外侧处理）
        vnorm = []
        for acc in vnorm_acc:
            ln = math.sqrt(acc[0] * acc[0] + acc[1] * acc[1]
                           + acc[2] * acc[2])
            if ln > 0.0:
                vnorm.append((acc[0] / ln, acc[1] / ln, acc[2] / ln))
            else:
                vnorm.append((0.0, 0.0, 0.0))

        # 归一化边伪法线
        enorm = {}
        for key, acc in edge_norms.items():
            ln = math.sqrt(acc[0] * acc[0] + acc[1] * acc[1]
                           + acc[2] * acc[2])
            if ln > 0.0:
                enorm[key] = (acc[0] / ln, acc[1] / ln, acc[2] / ln)
            else:
                enorm[key] = (0.0, 0.0, 0.0)

        self._verts = vs
        self._tdata = tdata
        self._tverts = tverts
        self._fnorm = fnormals
        self._vnorm = vnorm
        self._enorm = enorm

        # ---------- 全退化网格：回退最近顶点（建顶点 KD 树保证查询效率） ----------
        if not tdata:
            self._valid = False
            self._build_vertex_kdtree()
            return
        self._valid = True
        self._build_bvh()

    def _build_vertex_kdtree(self):
        """对全部顶点建平衡 KD 树（最长轴中值划分 + 节点 AABB）。"""
        vs = self._verts
        n = len(vs)
        bminx, bminy, bminz = [], [], []
        bmaxx, bmaxy, bmaxz = [], [], []
        lch, rch, leaves = [], [], []

        def build(ids, depth):
            node = len(bminx)
            bminx.append(0.0); bminy.append(0.0); bminz.append(0.0)
            bmaxx.append(0.0); bmaxy.append(0.0); bmaxz.append(0.0)
            lch.append(-1); rch.append(-1); leaves.append(None)

            lx = min(vs[i][0] for i in ids)
            ly = min(vs[i][1] for i in ids)
            lz = min(vs[i][2] for i in ids)
            ux = max(vs[i][0] for i in ids)
            uy = max(vs[i][1] for i in ids)
            uz = max(vs[i][2] for i in ids)
            bminx[node], bminy[node], bminz[node] = lx, ly, lz
            bmaxx[node], bmaxy[node], bmaxz[node] = ux, uy, uz

            if len(ids) <= _LEAF or depth > 80:
                leaves[node] = tuple(ids)
                return node

            ext = (ux - lx, uy - ly, uz - lz)
            axis = 0
            if ext[1] > ext[axis]:
                axis = 1
            if ext[2] > ext[axis]:
                axis = 2
            ids.sort(key=lambda i, a=axis: vs[i][a])
            mid = len(ids) // 2
            lc = build(ids[:mid], depth + 1)
            rc = build(ids[mid:], depth + 1)
            lch[node], rch[node] = lc, rc
            return node

        build(list(range(n)), 0)
        self._kbmin = (bminx, bminy, bminz)
        self._kbmax = (bmaxx, bmaxy, bmaxz)
        self._klch, self._krch, self._kleaf = lch, rch, leaves

    # ------------------------------------------------------------------
    def _build_bvh(self):
        """均衡中值划分 BVH（最长轴；质心重合则强制对分保证均衡）。"""
        tdata = self._tdata
        n = len(tdata)
        lo_x = [0.0] * n
        lo_y = [0.0] * n
        lo_z = [0.0] * n
        hi_x = [0.0] * n
        hi_y = [0.0] * n
        hi_z = [0.0] * n
        for ti, t in enumerate(tdata):
            ax, ay, az, bx, by, bz, cx, cy, cz = t
            lo_x[ti] = min(ax, bx, cx)
            lo_y[ti] = min(ay, by, cy)
            lo_z[ti] = min(az, bz, cz)
            hi_x[ti] = max(ax, bx, cx)
            hi_y[ti] = max(ay, by, cy)
            hi_z[ti] = max(az, bz, cz)
        self._lox, self._loy, self._loz = lo_x, lo_y, lo_z
        self._hix, self._hiy, self._hiz = hi_x, hi_y, hi_z

        bminx, bminy, bminz = [], [], []
        bmaxx, bmaxy, bmaxz = [], [], []
        lch, rch, leaves = [], [], []

        def bounds_of(ids):
            lx = min(lo_x[i] for i in ids)
            ly = min(lo_y[i] for i in ids)
            lz = min(lo_z[i] for i in ids)
            ux = max(hi_x[i] for i in ids)
            uy = max(hi_y[i] for i in ids)
            uz = max(hi_z[i] for i in ids)
            return lx, ly, lz, ux, uy, uz

        def build(ids, depth):
            node = len(bminx)
            bminx.append(0.0); bminy.append(0.0); bminz.append(0.0)
            bmaxx.append(0.0); bmaxy.append(0.0); bmaxz.append(0.0)
            lch.append(-1); rch.append(-1); leaves.append(None)
            lx, ly, lz, ux, uy, uz = bounds_of(ids)
            bminx[node], bminy[node], bminz[node] = lx, ly, lz
            bmaxx[node], bmaxy[node], bmaxz[node] = ux, uy, uz

            if len(ids) <= _LEAF or depth > 80:
                leaves[node] = tuple(ids)
                return node

            ext = (ux - lx, uy - ly, uz - lz)
            axis_order = sorted(range(3), key=lambda a: -ext[a])
            split = False
            for axis in axis_order:
                loa = (lo_x, lo_y, lo_z)[axis]
                hia = (hi_x, hi_y, hi_z)[axis]
                ids.sort(key=lambda i, la=loa, ha=hia: 0.5 * (la[i] + ha[i]))
                mid = len(ids) // 2
                if 0.5 * (loa[ids[mid - 1]] + hia[ids[mid - 1]]) < \
                        0.5 * (loa[ids[mid]] + hia[ids[mid]]):
                    lc = build(ids[:mid], depth + 1)
                    rc = build(ids[mid:], depth + 1)
                    lch[node], rch[node] = lc, rc
                    split = True
                    break
            if not split:
                # 质心在所有轴都重合：强制对分，保证树高为 O(log n)
                mid = len(ids) // 2
                lc = build(ids[:mid], depth + 1)
                rc = build(ids[mid:], depth + 1)
                lch[node], rch[node] = lc, rc
            return node

        build(list(range(n)), 0)
        self._bminx, self._bminy, self._bminz = bminx, bminy, bminz
        self._bmaxx, self._bmaxy, self._bmaxz = bmaxx, bmaxy, bmaxz
        self._lch, self._rch, self._leaf = lch, rch, leaves

    def _box_lb(self, ni, px, py, pz):
        """节点 AABB 到点的平方距离下界。"""
        d2 = 0.0
        if px < self._bminx[ni]:
            d = self._bminx[ni] - px
            d2 += d * d
        elif px > self._bmaxx[ni]:
            d = px - self._bmaxx[ni]
            d2 += d * d
        if py < self._bminy[ni]:
            d = self._bminy[ni] - py
            d2 += d * d
        elif py > self._bmaxy[ni]:
            d = py - self._bmaxy[ni]
            d2 += d * d
        if pz < self._bminz[ni]:
            d = self._bminz[ni] - pz
            d2 += d * d
        elif pz > self._bmaxz[ni]:
            d = pz - self._bmaxz[ni]
            d2 += d * d
        return d2

    def _nearest_tri(self, px, py, pz):
        """best-first BVH：返回最近三角形下标及其距离平方。"""
        lch, rch, leaf = self._lch, self._rch, self._leaf
        tdata = self._tdata
        push = heapq.heappush
        pop = heapq.heappop

        # 预热：沿下界更小的孩子下潜到一个叶子，建立紧初始上界，
        # 沿途兄弟节点入堆。
        heap = []
        node = 0
        guard = 0
        while leaf[node] is None and guard < 100:
            c1, c2 = lch[node], rch[node]
            l1 = self._box_lb(c1, px, py, pz)
            l2 = self._box_lb(c2, px, py, pz)
            if l1 <= l2:
                push(heap, (l2, c2))
                node = c1
            else:
                push(heap, (l1, c1))
                node = c2
            guard += 1

        best2 = math.inf
        best_ti = leaf[node][0]
        for ti in leaf[node]:
            d2 = _tri_dist2(px, py, pz, tdata[ti])
            if d2 < best2:
                best2 = d2
                best_ti = ti

        while heap:
            lb, ni = pop(heap)
            if lb >= best2:
                continue
            lt = leaf[ni]
            if lt is not None:
                for ti in lt:
                    d2 = _tri_dist2(px, py, pz, tdata[ti])
                    if d2 < best2:
                        best2 = d2
                        best_ti = ti
            else:
                c1, c2 = lch[ni], rch[ni]
                l1 = self._box_lb(c1, px, py, pz)
                if l1 < best2:
                    push(heap, (l1, c1))
                l2 = self._box_lb(c2, px, py, pz)
                if l2 < best2:
                    push(heap, (l2, c2))
        return best_ti, best2

    # ------------------------------------------------------------------
    def _check_point(self, p):
        return _as_vec3(p, "查询点")

    def _nearest_vertex(self, px, py, pz):
        """KD 树分支限界求最近顶点，返回 (距离平方, 顶点坐标 tuple)。"""
        bminx, bminy, bminz = self._kbmin
        bmaxx, bmaxy, bmaxz = self._kbmax
        lch, rch, leaves = self._klch, self._krch, self._kleaf
        vs = self._verts

        def box_lb2(ni):
            d2 = 0.0
            if px < bminx[ni]:
                d = bminx[ni] - px
                d2 += d * d
            elif px > bmaxx[ni]:
                d = px - bmaxx[ni]
                d2 += d * d
            if py < bminy[ni]:
                d = bminy[ni] - py
                d2 += d * d
            elif py > bmaxy[ni]:
                d = py - bmaxy[ni]
                d2 += d * d
            if pz < bminz[ni]:
                d = bminz[ni] - pz
                d2 += d * d
            elif pz > bmaxz[ni]:
                d = pz - bmaxz[ni]
                d2 += d * d
            return d2

        best2 = math.inf
        best_idx = 0
        stack = [0]
        while stack:
            ni = stack.pop()
            if box_lb2(ni) >= best2:
                continue
            lt = leaves[ni]
            if lt is not None:
                for vi in lt:
                    vx, vy, vz = vs[vi]
                    dx = px - vx
                    dy = py - vy
                    dz = pz - vz
                    d2 = dx * dx + dy * dy + dz * dz
                    if d2 < best2:
                        best2 = d2
                        best_idx = vi
            else:
                stack.append(rch[ni])
                stack.append(lch[ni])
        return best2, vs[best_idx]

    def _query(self, px, py, pz):
        """返回 (无符号距离, 最近点 tuple, 是否内部)。"""
        if not self._valid:
            # 全退化网格：KD 树最近顶点回退，符号取正
            best2, bestv = self._nearest_vertex(px, py, pz)
            return math.sqrt(best2), bestv, False

        best_ti, best2 = self._nearest_tri(px, py, pz)
        # 在最近三角形上求精确最近点与特征区域（用于伪法线选向）
        _d2, qx, qy, qz, region = _tri_closest(
            px, py, pz, self._tdata[best_ti])
        i, j, k = self._tverts[best_ti]

        # 依据最近点所在特征区域选取伪法线
        if region == 0:
            nx, ny, nz = self._fnorm[best_ti]
        elif region == 4:
            nx, ny, nz = self._vnorm[i]
        elif region == 5:
            nx, ny, nz = self._vnorm[j]
        elif region == 6:
            nx, ny, nz = self._vnorm[k]
        else:
            if region == 1:
                key = (i, j) if i < j else (j, i)
            elif region == 2:
                key = (i, k) if i < k else (k, i)
            else:
                key = (j, k) if j < k else (k, j)
            nx, ny, nz = self._enorm[key]

        s = nx * (px - qx) + ny * (py - qy) + nz * (pz - qz)
        return math.sqrt(best2), (qx, qy, qz), s < 0.0

    # ------------------------------------------------------------------
    def distance(self, p):
        """点 p 的有向距离：内部为负、外部为正，面上为 0。"""
        px, py, pz = self._check_point(p)
        d, _q, inside = self._query(px, py, pz)
        return -d if inside else d

    def closest(self, p):
        """最近点坐标，返回含 3 个 float 的 tuple。"""
        px, py, pz = self._check_point(p)
        _d, q, _inside = self._query(px, py, pz)
        return q
