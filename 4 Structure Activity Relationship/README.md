# VOCs 分子构效关系分析

在项目根目录打开 PowerShell，按下列顺序运行。GCN 默认使用 CUDA。再次运行会更新本阶段 `Results` 下的对应文件。

## 1. 核查分子结构

```powershell
conda activate vocs_adsorption
$sar = '4 Structure Activity Relationship'
python "$sar/2 Metal Oxide GCN/audit_structures.py"
```

从 `3 Prediction and Screening/Data` 读取 816 个分子 CIF 和 `voc_reference.csv`。在孤立、电中性分子的假设下推断键连接，比较分子式及忽略立体信息的规范 SMILES。`Results/structure_audit.csv` 中的 `match` 表示推断一致，`mismatch` 表示不一致，`unresolved` 表示无法判断。该步骤不更改原编号。

## 2. Exp07 全量编号分析

```powershell
python "$sar/run_exp07.py"
```

输入为 `3 Prediction and Screening/Results/Prediction` 下 Exp07 第 154 轮的预测吸附能。按编号关联全部 816 条记录，保留结构核查状态。默认依次运行以下步骤，也可通过 `--route` 单独运行：

| 参数 | 计算内容 | 输出位置（相对 `Results/Exp07 by ID`） |
| --- | --- | --- |
| `--route A` | 11 个晶面的 GCN、原子与官能团贡献 | `gcn/`、`gcn_metrics.csv`、`test_groups.csv` |
| `--route B` | TiO2 锐钛矿 (101) 的 MACCS、Morgan 指纹与随机森林、XGBoost 组合 | `fingerprints/TiO2_anatase_101/` |
| `--route summary` | 核对共同测试编号，汇总五种模型与跨晶面贡献 | `model_comparison.csv`、`paired_test.csv`、`group_contributions_eV.csv`、`comparison.png` |

按规范 SMILES 分组。GCN 使用 571 条训练、82 条验证和 163 条测试记录。树模型在其余 653 条上进行三折分组调参，使用同一批 163 条测试记录。`model_comparison.csv` 的状态分组是同一批模型的测试子集，不代表仅用匹配记录训练。`shap_all` 和 `shap_all.npz` 包含训练样本，不能作为独立测试结果。

## 3. 仅使用结构匹配记录

```powershell
python "$sar/2 Metal Oxide GCN/batch_train.py"
python "$sar/2 Metal Oxide GCN/batch_shap_analysis_enhanced.py"
python "$sar/1 SMILES Prototype/predict.py" CCO --surface ZnO_100
```

各晶面只使用核查状态为 `match` 的编号，重新划分训练、验证和测试集。读取 `Data/Data_Smiles_AdsorptionEnergy.csv` 核对 SMILES，目标值仍来自 Exp07。输出位于 `Results/Matched GCN`。单分子命令添加 `--by-id` 可改用第 2 节的全量模型。

## 4. 本地数据表建模

```powershell
python "$sar/1 SMILES Prototype/descriptor.py"
python "$sar/1 SMILES Prototype/train.py"
python "$sar/1 SMILES Prototype/predict.py" CCO
python "$sar/1 SMILES Prototype/shap_analysis.py"
python "$sar/3 Traditional ML/randomforest_tuning.py"
python "$sar/3 Traditional ML/xgboost_tuning.py"
python "$sar/4 Fingerprint SHAP/MACCS指纹Shap分析.py"
python "$sar/4 Fingerprint SHAP/Morgan指纹Shap分析.py"
```

GCN 使用 `Data/Data_Smiles_AdsorptionEnergy.csv`，输出到 `Results/SMILES Prototype`。树模型使用 `Data/merged_adsorption_molecular_data.xlsx` 的 `Sheet1`，输出到 `Results/Traditional ML`。两表的目标数值相同，来源未核实，不能作为两套独立实验或 DFT 数据。

## 5. 汇总匹配记录与本地数据表结果

完成第 3 和第 4 节后运行：

```powershell
python "$sar/summarize_structure.py"
```

查看 `Results/Matched GCN/surface_comparison.png` 和 `Results/Traditional ML/fingerprint_importance.png`。前者仅展示测试集中至少有 5 个命中分子的官能团。

## 解读限制

晶面模型评价的是对 Exp07 预测值的拟合程度，不代表实验吸附能精度。原子贡献使用 64 次随机排列估计，以空图为基准。`mc_se_eV` 是采样标准误。官能团可重叠，贡献不能跨组直接相加。Morgan 指纹位也可能对应多个片段。以上关联不能单独证明吸附机制。
