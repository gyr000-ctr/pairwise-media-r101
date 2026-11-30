"""brickmap 核心 API（初始未实现，仅标准库）。"""


class BrickMap:
    def __init__(self, brick, dims):
        """构造"""
        raise NotImplementedError

    def index(self, c):
        """砖索引"""
        raise NotImplementedError

    def offset(self, i, j, k):
        """砖内偏移"""
        raise NotImplementedError
