# 可视化网站上传演示文件说明

本文件夹用于集中存放可上传到可视化网站的演示数据文件。使用时打开网站的“方法对比”页面，点击“上传 JSON / CSV 结果文件”，选择本文件夹中的文件即可。

## 1. `01_builtin_dlpfc_results.json`

这是网站内置演示数据的标准版本，也是最推荐用于测试上传、保存数据库和读取数据库的文件。

该文件包含 DLPFC 12 个切片的实验结果，每个样本包含 4 个方法：

- `STAGATE-PostSmooth`：传统后平滑基线结果。
- `Adaptive PostSmooth`：本文提出的自适应后平滑结果。
- `MV-Gate`：受 spCLUE 启发的多视图门控探索结果。
- `Trigger-MV`：样本级触发机制后的结果。

适合用途：

- 测试上传功能是否正常。
- 测试数据库保存、读取、删除功能。
- 展示论文最终整合后的核心实验数据。

上传后的预期效果：

- 页面应识别出 12 个样本和 4 个方法。
- 自动分析结论应显示 Adaptive 相对 STAGATE-PostSmooth 的平均提升。
- 151674 应表现为提升较大的成功样本。
- 151671 应表现为 Adaptive 下降明显、Trigger-MV 能缓解下降的样本。

## 2. `02_main_adaptive_postsmooth_all12.csv`

这是论文主实验数据，来自 DLPFC 12 个切片上的 Adaptive PostSmooth 对比实验。

主要字段：

- `baseline_ari_refined`：STAGATE-PostSmooth 的 refined ARI。
- `adaptive_ari_refined`：Adaptive PostSmooth 的 refined ARI。
- `baseline_nmi_refined`：STAGATE-PostSmooth 的 refined NMI。
- `adaptive_nmi_refined`：Adaptive PostSmooth 的 refined NMI。
- `delta_ari_refined`：Adaptive 相对 baseline 的 refined ARI 差值。
- `confidence_mean`：样本平均置信度。
- `effective_uncertain_frac`：实际参与平滑的低置信度节点比例。
- `baseline_cluster_stability`：基线聚类稳定性。
- `adaptive_cluster_stability`：Adaptive 后的聚类稳定性。

适合用途：

- 展示论文第四章主实验的完整数据来源。
- 说明 Adaptive PostSmooth 在 12 个 DLPFC 切片上的整体效果。
- 辅助解释论文表 4-1 的数据基础。

注意：该文件包含较多数值字段，网站可能会识别出较多“方法列”。如果只想展示最清晰的四方法对比，建议使用 `01_builtin_dlpfc_results.json`。

## 3. `03_trigger_mv_experiment.csv`

这是后期加入的 Trigger-MV 样本级触发机制实验数据。

该实验的目的不是替代主方法，而是解决论文中发现的一个问题：在 151671 这类基线结构已经较清晰的样本上，普通 Adaptive PostSmooth 可能出现过平滑，导致 refined ARI 明显下降。

主要字段：

- `baseline`：STAGATE-PostSmooth 基线结果。
- `adaptive`：普通 Adaptive PostSmooth 结果。
- `mv_gate`：多视图门控探索结果。
- `base_stability`：基线聚类稳定性。
- `adaptive_stability`：Adaptive 后聚类稳定性。
- `view_consistency`：多视图一致性指标。
- `trigger_risk`：是否触发风险判断。
- `trigger_baseline`：触发后回退 baseline 的结果。
- `trigger_mv`：触发后采用 MV-Gate 的结果。

适合用途：

- 展示论文后期结合 spCLUE 思想后的改进探索。
- 解释为什么 151671 失败案例不是简单忽略，而是进一步设计了样本级触发机制。
- 展示数据库可以保存多个实验版本。

上传后的预期效果：

- 页面应识别 baseline、adaptive、mv_gate、trigger_mv 等方法列。
- 151671 中 `adaptive` 明显低于 `baseline`。
- `trigger_mv` 在 151671 上接近 baseline，说明触发机制能缓解过平滑问题。

## 4. `04_method_compare_graphst_spclue.csv`

这是代表性方法的辅助横向对比实验数据。

该文件包含部分 DLPFC 样本上不同方法的 refined ARI 结果，主要用于对比：

- `STAGATE`
- `STAGATE-PostSmooth`
- `GraphST`
- `spCLUE`

该实验属于论文中的辅助对比，不是本文主实验。它的作用是展示本文方法与已有代表性空间域识别方法之间的大致相对位置。

注意：

- 该文件是长表格式，即一行表示某个样本上某个方法的结果。
- 样本数量较少，适合作为辅助参考，不适合作为主结论来源。
- 如果用于论文展示，应明确说明这是“小规模辅助横向对比”。

## 推荐演示顺序

1. 上传 `01_builtin_dlpfc_results.json`，展示网站默认支持 12 个样本和 4 个方法。
2. 点击“保存当前数据”，把当前结果保存到数据库。
3. 上传 `03_trigger_mv_experiment.csv`，展示 Trigger-MV 触发机制实验。
4. 再次点击“保存当前数据”，说明数据库可以保存多个实验版本。
5. 从数据库历史中切换读取不同数据集，展示结果管理功能。
6. 如需补充，再上传 `04_method_compare_graphst_spclue.csv`，展示代表性方法辅助对比。

