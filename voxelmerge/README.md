# voxelmerge

## 题面（可直接粘贴）

体素合并（并/交/差 + 边界一致）。约束：并/交/差作用于体素占据集且结果与逐体素布尔一致（≤1e-12）；合并后边界面的法线朝外（可测）且总表面积与解析式一致（≤1e-9）；同一操作交换律成立（并、交）；1 万体素不超过 600 ms；非法体素坐标可区分报错。 工作目录为仓库内的 voxelmerge/。 验收：cd voxelmerge && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd voxelmerge && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
