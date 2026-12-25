# 金属氧化物表面 VOCs 吸附能预测

项目以晶体 CIF、分子 CIF 和 Miller 指数为输入，用双分支图神经网络预测吸附能（eV）。已有 Exp07 权重时，可直接运行单次预测或启动网页，无需先训练模型。

## 快速使用

在项目根目录打开 PowerShell。环境配置见 [Common 使用说明](Common/README.md)，完整包版本见 [requirements.txt](Common/requirements.txt)。

```powershell
conda activate vocs_adsorption
python '3 Prediction and Screening/predict.py' --surface TiO2_anatase_101 --voc 1
```

示例结果约为 `-0.5624 eV`。没有 CUDA 时，为上述命令添加 `--device cpu`。使用网页时运行 `python '6 Web Application/app.py'`，打开 <http://127.0.0.1:5000/>。

## 项目架构

| 目录 | 主要入口 | 输入与输出 |
| --- | --- | --- |
| [0 Data](0%20Data/) | `acquire_oc20_dense.py`、`prepare_dataset.py`、`generate_graphs.py` | 仅处理 OC20-Dense：原始结构和配对表转换为样本索引及晶体、分子 `.pt` 图文件。 |
| [1 Pretraining](1%20Pretraining/README.md) | `train.py`、`evaluate_pretraining.py` | 用 65,073 条 OC20-Dense 样本预训练，保存权重、指标和逐样本预测。 |
| [2 Transfer Learning](2%20Transfer%20Learning/README.md) | `transfer_learning.py`、`plot_scatter.py` | 使用本阶段数据训练 Exp01 至 Exp07，输出各实验权重、评估指标和散点图。 |
| [3 Prediction and Screening](3%20Prediction%20and%20Screening/README.md) | `predict.py`、`batch_predict.py`、`screen.py` | Exp07 对 11 个晶面和 816 个 VOC 编号的 8,976 种组合预测，输出 CSV、SQLite、排名和能量矩阵。 |
| [4 Structure Activity Relationship](4%20Structure%20Activity%20Relationship/README.md) | `audit_structures.py`、`run_exp07.py` | 核查 CIF 与 SMILES，分析 GCN、分子指纹、随机森林和 XGBoost 的预测与特征贡献。 |
| [5 Chemical Space Analysis](5%20Chemical%20Space%20Analysis/README.md) | `chemical_space.py` | 分子 PCA 读取阶段 4 的数据；联合 UMAP 和近邻分析读取阶段 0、2 的图与索引。 |
| [6 Web Application](6%20Web%20Application/README.md) | `app.py` | Flask 接收两份 CIF 和晶面指数，直接调用阶段 3 的单次预测函数。 |
| [Common](Common/README.md) | `adsorption_energy_prediction/` | 共享图特征、数据加载、模型定义和环境版本。 |

## 数据与模型流向

```text
0 OC20-Dense → 1 预训练 → 2 迁移学习 → Exp07
                                      ├─ 3 批量预测 → 筛选、排名
                                      │             └─ 4 构效分析 → 5 分子 PCA
                                      └─ 3 单次预测 ← 6 网页上传
0 OC20-Dense 图 + 2 迁移数据图 → 5 联合 UMAP、近邻分析
```

阶段 2 的 `alloy_vocs` 有 120 条，`ads0929` 有 72 条。`merged` 是二者的并集，不作为额外 192 条样本重复统计。当前预测分支使用第 166 轮预训练权重初始化 Exp06，冻结晶体网络训练；再用 Exp06 初始化 Exp07，冻结分子网络训练。阶段 3 和网页共用以下第 154 轮权重：

`2 Transfer Learning/Results/20261225_203548_088977/exp07_ads0929_freezemol_from_exp06/best_model.pt`

训练新实验不会自动切换预测模型。模型路径和配置检查集中在 `3 Prediction and Screening/predict.py`。阶段 4 的 Exp07 分析使用预测值，不是独立实验或 DFT 标签。按编号关联名称与 SMILES 时，请检查 `structure_audit.csv`；核查后可重新运行 `screen.py` 将状态写入排名表。

## 准备 OC20-Dense

已有索引和图文件时可跳过。首次准备按顺序运行：

```powershell
python '0 Data/2 Data Preparation/acquire_oc20_dense.py'
python '0 Data/2 Data Preparation/prepare_dataset.py'
python '0 Data/3 Feature Engineering/generate_graphs.py'
```

原始数据位于 `0 Data/1 Raw Data/OC20 Dense`，索引和图位于 `0 Data/4 Processed Data/OC20 Dense`。各阶段的专用数据和结果保留在对应工作目录。
