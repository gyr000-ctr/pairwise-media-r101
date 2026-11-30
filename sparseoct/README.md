# sparseoct

## 题面（可直接粘贴）

稀疏八叉树（自底向上合并 + 叶层级）。约束：全空子树不得分配节点（分配数可测且与解析式 ≤1e-12）；叶层级由 8 个子节点一致性决定且与自底向上合并结果一致（≤1e-12）；点查询复杂度不超过树高（操作计数可测）；10 万次查询不超过 500 ms；非法深度可区分报错。 工作目录为仓库内的 sparseoct/。 验收：cd sparseoct && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd sparseoct && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
