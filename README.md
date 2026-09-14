# 吸附能预测项目 (Adsorption Energy Prediction)

基于图神经网络（GNN）+ 迁移学习，预测金属氧化物 / 金属合金表面对 VOC 分子的吸附能，
用于快速筛选高效的 VOC 吸附 / 催化材料，替代昂贵的 DFT 计算。

## 技术路线

1. **OC22 预训练**：Open Catalyst 2022 氧化物表面 DFT 数据集，预训练通用晶体吸附底座（`pretraining/oc22_base/`）。
2. **迁移学习**：7 组实验（`experiments/transfer_learning/exp01~exp07`），最终选定 `exp07_ads0929_freezemol_from_exp06`（冻结分子层，MAE 0.051 / RMSE 0.078 / R² 0.893）。
3. **批量预测**：816 个 VOC × 11 个金属氧化物。
4. **可解释性**：SMILES → GCN → SHAP 原子级重要性（`interpretability/`）。
5. **Web 界面**：Flask（`web_app/`），上传晶体 / 分子 CIF + Miller 指数预测吸附能。

## 目录结构

| 目录 | 说明 |
| --- | --- |
| `src/adsorption_energy_prediction/` | 核心包：晶体图 GNN + 分子图 GNN + Miller 指数融合 |
| `src/cgcnn_reference/` | CGCNN 参考实现 |
| `src/transfer_learning/` | 迁移学习训练流水线 |
| `pretraining/oc22_base/` | OC22 预训练底座 |
| `experiments/transfer_learning/` | 7 组迁移实验配置（各含 `备注.md`） |
| `voc_molecules/` | 816 个 VOC（SMILES / 名称 / 类别） |
| `metal_oxides/` | 11 个金属氧化物各自训练的 GCNNet |
| `interpretability/` | SHAP 可解释性（smiles_prototype 原型 + fingerprint_shap） |
| `web_app/` | Flask 预测界面 |
| `analysis/` | PCA / UMAP / 指纹 SHAP 等分析脚本 |
| `scripts/` | 辅助脚本 |

## 环境

Python 3.10+，PyTorch，PyTorch Geometric，Flask。

```bash
pip install -r web_app/requirements.txt
```

## 运行

- 单点预测：`python src/adsorption_energy_prediction/inference/predictor.py`（需模型权重与 `atom_init.json`）
- Web 界面：`cd web_app && python app.py`
- 迁移训练：参见 `src/transfer_learning/` 与各实验目录下的 `备注.md`

## 数据 / 模型说明

> ⚠️ 本仓库**仅含源码与文档**。原始数据（`data/`、`metal_oxides/`、`voc_molecules/` 中的 CIF）
> 与训练得到的模型检查点（`*.pt` / `*.pth` / `*.pkl`）体积约 30 GB，**未纳入版本控制**（见 `.gitignore`）。
> 如需复现实验，请按 `src/adsorption_energy_prediction/data/` 与
> `experiments/transfer_learning/exp*/transfer_learning_results/` 的结构自备数据 / 权重，或联系作者获取。

## 许可

待补充（LICENSE）。
