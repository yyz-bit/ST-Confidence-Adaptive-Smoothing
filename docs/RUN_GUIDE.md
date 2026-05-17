# 运行说明

本仓库主要用于整理和展示论文实验。由于原始空间转录组数据、STAGATE 缓存嵌入和第三方方法代码体积较大，仓库中没有直接包含这些大文件。

## 环境依赖

Python 实验脚本常用依赖包括：

```text
numpy
pandas
scanpy
scipy
scikit-learn
torch
matplotlib
seaborn
```

如果需要使用 mclust 聚类，还需要本地安装 R 和 R 包 `mclust`。

## 数据目录约定

多数脚本默认读取：

```text
data/raw
```

STAGATE 嵌入结果通常默认读取类似目录：

```text
results_stagate_fair_dlpfc_151507_151509
```

如果你的数据不在默认位置，可以通过命令行参数指定，例如：

```powershell
python scripts/core/run_stagate_postproc_adaptive_smooth_fair_dlpfc.py `
  --data-dir C:\path\to\data\raw `
  --backbone-dir C:\path\to\stagate_embeddings `
  --output-dir C:\path\to\output
```

## 主实验脚本

Adaptive PostSmooth 主实验入口：

```powershell
python scripts/core/run_stagate_postproc_adaptive_smooth_fair_dlpfc.py
```

常规 STAGATE-PostSmooth 基线：

```powershell
python scripts/core/run_stagate_postproc_smooth_fair_dlpfc.py
```

STAGATE 主干嵌入生成：

```powershell
python scripts/core/run_stagate_fair_dlpfc.py
```

## 绘图脚本

DLPFC 论文图：

```powershell
python scripts/plotting/plot_adaptive_postsmooth_case_figures.py
```

Human Breast Cancer 补充图：

```powershell
python scripts/plotting/plot_breast_cancer_supplement_figures.py
```

## 已整理结果

如果只是检查论文结果，不需要重新跑完整实验，可以直接查看：

```text
results/tables/
figures/
website/
```

这些文件已经足够说明论文中的主要定量结果、案例图和可视化展示功能。

