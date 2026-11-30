"""sparseoct 核心 API（初始未实现，仅标准库）。"""


class SparseOct:
    def __init__(self, depth):
        """构造"""
        raise NotImplementedError

    def set(self, x, y, z, v):
        """写入"""
        raise NotImplementedError

    def nodes(self):
        """节点数"""
        raise NotImplementedError
