# ST-Adaptive-PostSmooth-Toolkit

本仓库整理了本科论文相关的主要代码、实验结果、论文图和可视化网站源码。项目核心目标是：在 STAGATE 嵌入结果基础上，引入聚类置信度、多随机种子共识聚类和自适应后平滑，使空间域识别从“全图统一平滑”转向“低置信度区域局部修正”。

## 仓库内容

```text
ST-Adaptive-PostSmooth-Toolkit/
├── scripts/            # 实验代码
├── results/            # 已整理的实验结果表
├── figures/            # 论文中使用的主要图片
├── website/            # 可视化网站前端和后端源码
├── upload_examples/    # 网站上传演示文件
└── docs/               # 文件说明、运行说明和 Git 上传说明
```

## 主要工作

- 基于 STAGATE 嵌入进行空间域识别后处理增强。
- 使用多随机种子共识聚类减少单次 mclust 初始化带来的不稳定性。
- 用聚类边际置信度估计 spot 级不确定性。
- 对低置信度 spot 执行选择性自适应后平滑。
- 补充 Trigger-MV 样本级风险触发机制，用于缓解 151671 这类基线已较好样本上的过平滑问题。
- 提供 React + Vite + ECharts 可视化网站，用于展示结果、上传 CSV/JSON、保存和读取实验数据。

## 关键结果

- DLPFC 12 个切片中，Adaptive PostSmooth 在 9 个样本上取得正向提升。
- 平均 refined ARI 从 0.422981 提升到 0.446445，平均提升 0.023463。
- 成功案例 151674 的 refined ARI 从 0.333450 提升到 0.432091。
- 失败案例 151671 在常规 Adaptive PostSmooth 下从 0.668817 降至 0.554849。
- 引入 Trigger-MV 后，151671 回升到 0.666228，接近 STAGATE-PostSmooth 基线。

## 重要说明

本仓库不包含原始 DLPFC、BRCA 数据集、大型模型权重、缓存 embedding 和本地 SQLite 数据库。这些文件体积较大，不适合直接上传 GitHub。若需要复现实验，需要将原始数据放到脚本默认的数据目录中，或在运行命令中通过参数指定路径。

## 快速查看

- 文件作用说明：见 [docs/FILE_GUIDE.md](docs/FILE_GUIDE.md)
- 实验运行说明：见 [docs/RUN_GUIDE.md](docs/RUN_GUIDE.md)
- 网站部署说明：见 [docs/WEBSITE_GUIDE.md](docs/WEBSITE_GUIDE.md)
- Git 上传说明：见 [docs/GIT_UPLOAD_GUIDE.md](docs/GIT_UPLOAD_GUIDE.md)

