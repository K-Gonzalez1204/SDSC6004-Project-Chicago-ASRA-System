# 🚗 智慧城市交通安全：芝加哥事故严重度风险评估系统

> 课程：SDSC6004 Data Analytics for Smart Cities (Transportation)
> 数据来源：[Kaggle - US Accidents (March 2023)](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents)
> 项目周期：2025.10 - 2025.12（3 人小组课程项目），2026.08 完成无泄漏实验重构

基于芝加哥交通事故数据构建的**事故严重度分类与风险可视化系统**：从全美事故
数据中筛选芝加哥子集，构建时空/天气多维特征，在**严格留出评估协议**下对比
模型，并通过交互式风险地图与 SHAP 解释风险因素。

## 最新结果：2026 无泄漏重构

课程阶段的 0.8552 来自"全量 5 折 CV 选模后再切测试集"的旧流程，测试样本
已间接参与模型选择，不能作为严格留出成绩。2026 重构改为：

- 按 `Risk_Label` 分层切出 20% 一次性 outer holdout；
- 空间聚类、天气编码、缺失值统计与标准化**只在训练折 fit**；
- 只在训练集内做 5 折 CV 选模，锁定后仅在 holdout 上评估一次；
- `Region_ID` 使用 one-hot 编码；LR/KNN 使用真正标准化的数值特征分支。

结果（产物位于 `output/leak_free/`，输入哈希 `6BA87F38...F5EB0`）：

| 项目 | 值 |
|---|---|
| 最优模型（训练折 CV ROC-AUC） | RandomForest 0.8734 ± 0.0086 |
| Holdout ROC-AUC | **0.8852** |
| Holdout PR-AUC | 0.9099 |
| Holdout Accuracy | 0.8198 |
| High Risk Recall / Precision / F1 | 0.908 / 0.816 / 0.859 |
| Bootstrap 95% CI（ROC-AUC） | 0.8769 – 0.8936 |

旧 0.8552 只保留为课程阶段历史结果，不作为新协议的成绩锚点。

## 数据与处理

| 阶段 | 说明 |
|---|---|
| 源数据 | Kaggle US Accidents（7,728,394 条全美记录，2016.02–2023.03） |
| 城市筛选 | 芝加哥 32,035 条 → 清洗后 **31,011 条**（去除 25 条 >24h 时长异常与 999 条时间解析失败） |
| 缺失值 | 气象字段按**季度均值**填充（保留季节性特征，Q1 31.2°F vs Q3 73.8°F） |
| 标签 | High Risk（Severity ≥ 3）18,817 条 60.7% / Low Risk 12,194 条 39.3% |
| 特征 | 14 维：时间（Hour/Month/Weekday/周末/高峰）、空间（K=100 区域聚类）、气象（温湿能见风速、天气 5 类归并）、道路设施 |

## 可视化：12 层交互式风险地图

`output/maps/Chicago_Risk_System.html`（folium），右上角图层控制面板可自由
组合：全部事故热力、高/低危事故、高峰/非高峰时段、工作日/周末、Clear/Rain/
Snow/Fog/Other 天气层、K=100 风险区域中心。

## 模型：课程阶段 7 模型竞技（历史）

5 折 CV ROC-AUC：XGBoost 0.8572 居首 > LightGBM 0.8464 > RandomForest
0.8449 > Gradient Boosting 0.8107 > AdaBoost 0.7976 > LR 0.7244 > KNN
0.6880。课程阶段最优 XGBoost 测试 ROC-AUC 0.8552、Accuracy 78%
（历史结果，不作为严格留出成绩）。

SHAP 可解释性（`output/figures/shap_summary.png`）：Hour、Visibility、
Temperature 为 Top 风险因素——晚高峰与低能见度显著提高高危概率。

## 运行

环境：Conda base + pandas/numpy/scikit-learn/xgboost/lightgbm/catboost/
folium/shap/matplotlib/seaborn/joblib。

```bash
# Step 1: 数据清洗（约2分钟）
python code/01_data_etl.py
# Step 2: 生成交互式地图（约30秒）
python code/02_visualization.py
# Step 3: 课程阶段模型训练与评估（约3分钟）
python code/03_modeling_pipeline.py
# Step 4: 2026 无泄漏实验（约1-2分钟）
python code/04_leak_free_modeling.py
```

测试：`python -m unittest discover -s code/tests -v`

## 目录结构

```text
code/
  01_data_etl.py             # 数据清洗
  02_visualization.py        # 交互地图
  03_modeling_pipeline.py    # 课程阶段建模
  04_leak_free_modeling.py   # 2026 无泄漏建模入口
  leak_free/                 # 无泄漏实验包（config.py 固定 SEED 42、80/20、5 折）
  tests/                     # 单元测试
data/Chicago_Final_Dataset.csv
output/
  maps/Chicago_Risk_System.html
  figures/                   # 21 张图表 + 图表说明.md
  leak_free/                 # final_metrics.json、manifest.json、best_model.pkl 等
  models/                    # 课程阶段 best_model_*.pkl
docs/                        # 技术文档与课程交付件（本地保留，不进入公开仓库）
```

## 历史演进

课程阶段（2025.10–12）完成 ETL、12 层地图与 7 模型竞技；2026.08 无泄漏重构
修复了"CV 选模后再切测试"的评估泄漏问题，产出本节顶部的最新结果。旧流程与
旧指标保留在本地 `docs/` 与 `output/` 中作为历史证据，不反向改写。

## 已知限制

- 特征仅含事故发生时环境信息，缺乏驾驶员、车辆等个体因素。
- 二分类简化了原始 4 级严重度。
- 模型基于芝加哥数据训练，迁移到其他城市需重新验证。
- KNN 特征的标准化在课程阶段脚本中未实际生效（`StandardScaler` 导入未调用），
  2026 重构分支已修正。

*课程阶段 README 由项目自动生成，供报告编写参考；本文档已按最新重构结果整理。*
