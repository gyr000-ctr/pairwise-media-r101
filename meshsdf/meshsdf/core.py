"""meshsdf 核心 API（初始未实现，仅标准库）。"""


class MeshSdf:
    def __init__(self, verts, tris):
        """构造"""
        raise NotImplementedError

    def distance(self, p):
        """距离"""
        raise NotImplementedError

    def closest(self, p):
        """最近点"""
        raise NotImplementedError
