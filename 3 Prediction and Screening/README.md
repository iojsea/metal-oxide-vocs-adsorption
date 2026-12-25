# 金属氧化物表面 VOCs 吸附能预测与筛选

在项目根目录打开 PowerShell，执行 `conda activate vocs_adsorption`。模型使用 `2 Transfer Learning/Results/20261225_203548_088977/exp07_ads0929_freezemol_from_exp06/best_model.pt`（Exp07，第 154 轮）。

## 输入

- `Data/metal_oxide`：11 个晶面 CIF。晶面代号见 `python '3 Prediction and Screening/predict.py' --help`。
- `Data/vocs`：编号 1 至 816 的分子 CIF。
- `Data/voc_reference.csv`：按编号关联的名称和 SMILES，不参与模型计算。

## 单个预测

```powershell
python '3 Prediction and Screening/predict.py' --surface TiO2_anatase_101 --voc 1
```

输出 JSON 中的 `predicted_adsorption_energy_eV` 为预测吸附能，单位 eV。单个和批量预测默认使用 CUDA；使用 CPU 时在命令末尾加 `--device cpu`。

## 批量预测与筛选

```powershell
python '3 Prediction and Screening/batch_predict.py'
python '3 Prediction and Screening/screen.py'
```

第一条命令更新 `Results/Prediction` 中的总表 `predictions.csv`、各晶面子表、`predictions.sqlite`、统计表 `summary.csv` 和模型信息 `manifest.json`。第二条命令读取总表，更新 `Results/Screening`：

- `ranking.csv`：每个晶面内按预测吸附能从低到高排名，同值并列，不剔除样本。
- `energy_matrix_eV.csv`：每行一个 VOC 编号，每列一个晶面。

预测值不是实验或 DFT 标签。分子身份以 CIF 为核查对象，不能仅凭编号认定名称或 SMILES 正确。若存在 `4 Structure Activity Relationship/Results/structure_audit.csv`，排名表会附上结构核查状态：`match` 表示推断一致，`mismatch` 表示不一致，`unresolved` 表示无法判定。没有核查表时标为 `not_checked`。更新结构文件后应重新核查。

`review_screening.py` 是可选的外部工作簿核查工具，需要另行提供含 `Data0118`、配套模型和工作簿的项目目录，不属于上述预测和筛选流程。
