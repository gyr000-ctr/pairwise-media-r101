# meshsdf

## 题面（可直接粘贴）

网格有向距离场（最近点 + 符号）。约束：距离为点到最近三角形的精确距离且与解析式 ≤1e-9；符号由伪法线判定且内部为负（逐点可测）；退化三角形（零面积）不参与最近点但仍返回有限值；1 万次查询不超过 600 ms；非法网格可区分报错。 工作目录为仓库内的 meshsdf/。 验收：cd meshsdf && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd meshsdf && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
