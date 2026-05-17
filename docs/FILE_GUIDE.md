# 文件说明

本文档说明仓库中各类文件的作用，便于老师或答辩时快速检查。

## scripts/core

- `run_stagate_fair_dlpfc.py`：运行 STAGATE 主干表示学习，生成后续实验所需的基础嵌入。
- `run_stagate_postproc_smooth_fair_dlpfc.py`：传统 STAGATE-PostSmooth 后平滑基线，用于和本文方法对比。
- `run_stagate_postproc_adaptive_smooth_fair_dlpfc.py`：本文核心实验脚本，包含共识聚类、聚类置信度估计、自适应后平滑、MV-Gate/Trigger-MV 相关探索逻辑。
- `train_spclue_spp.py`：spCLUE 相关训练和 mclust 调用工具，本文部分实验脚本复用了其中的 `run_mclust` 和随机种子设置函数。
- `model_spclue_spp.py`：spCLUE 相关模型结构代码，用于辅助横向对比和多视图探索。

## scripts/baselines

- `run_graphst_fair_dlpfc.py`：GraphST 辅助对比实验脚本。
- `run_spclue_official_dlpfc.py`：官方 spCLUE 方向的辅助对比脚本。
- `run_spclue_spp_fair_dlpfc.py`：spCLUE-SPP 变体辅助实验脚本。
- `summarize_multiview_compare.py`：汇总多视图实验结果。
- `summarize_stagate_backbone_ablation.py`：汇总 STAGATE 主干相关消融实验结果。

## scripts/plotting

- `plot_adaptive_postsmooth_case_figures.py`：绘制 DLPFC 主实验图，包括 12 个样本 delta ARI 柱状图、151674 成功案例图、151671 失败案例图。
- `plot_breast_cancer_supplement_figures.py`：绘制 Human Breast Cancer 补充验证图。
- `plot_publication_quality_figures.py`：生成论文展示用的高质量图。
- `plot_thesis_figures.py`：生成论文初版图和辅助图。

## scripts/preprocess

- `data_preparation.py`：数据准备相关脚本。
- `preprocess_expression.py`：表达矩阵预处理脚本。
- `preprocess_he.py`：H&E 图像或组织图像相关预处理脚本。

## results/tables

- `adaptive_postsmooth_all12_compare_consensus_20260420.csv`：DLPFC 12 个样本主实验结果，对应论文中 STAGATE-PostSmooth 与 Adaptive PostSmooth 的整体对比。
- `adaptive_trigger_experiment_20260503.csv`：Trigger-MV 样本级触发机制实验结果，重点用于解释 151671 的失败修正。
- `method_compare_stagate_postsmooth_graphst_spclue_20260419.csv`：STAGATE、STAGATE-PostSmooth、GraphST、spCLUE 等代表性方法的辅助横向对比。
- `multiview_method_compare_table.csv`：多视图相关方法对比汇总表。
- `multiview_ablation_table.csv`：多视图相关消融实验汇总表。

## figures

- `figures/dlpfc/adaptive_fig1_dlpfc_delta_ari_bar.png`：DLPFC 12 个样本 refined ARI 增益柱状图。
- `figures/dlpfc/adaptive_fig2_success_case_151674.png`：151674 成功案例可视化图。
- `figures/dlpfc/adaptive_fig3_failure_case_151671.png`：151671 失败案例可视化图。
- `figures/breast_cancer/human_breast_cancer_domain_compare.png`：Human Breast Cancer 空间域对比图。
- `figures/breast_cancer/human_breast_cancer_node_alpha.png`：Human Breast Cancer node alpha 热图。

## website

- `website/src/main.jsx`：可视化网站主逻辑，包含页面切换、图表绘制、CSV/JSON 上传解析、数据库读写等功能。
- `website/src/styles.css`：网站样式文件。
- `website/server/app.py`：Python + SQLite 后端，提供数据保存、读取和删除接口。
- `website/public/data/dlpfc_results.json`：网站内置 DLPFC 演示数据。
- `website/public/figures/`：网站展示用论文图。

## upload_examples

该目录存放可直接上传到网站的演示数据文件，便于演示“上传数据后动态切换样本/方法”和“保存到数据库”的功能。

