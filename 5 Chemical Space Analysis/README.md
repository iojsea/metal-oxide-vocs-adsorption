# 化学空间分析

在项目根目录打开 PowerShell，使用 `vocs_adsorption` 环境。以下命令运行分子 PCA、晶体与吸附物联合 UMAP 和近邻分析，更新本阶段 `Results` 下的同名文件。

```powershell
conda activate vocs_adsorption
python '5 Chemical Space Analysis/chemical_space.py' --method all
```

也可单独执行一项：

```powershell
python '5 Chemical Space Analysis/chemical_space.py' --method pca
python '5 Chemical Space Analysis/chemical_space.py' --method umap
python '5 Chemical Space Analysis/chemical_space.py' --method neighbors
```

`--method both` 只运行 PCA 和 UMAP。UMAP 依赖 `umap-learn==0.5.7` 和 `pynndescent==0.5.13`。

## 分子 PCA

使用 `4 Structure Activity Relationship/Results/Exp07 by ID/gcn/TiO2_anatase_101/predictions.csv` 和同阶段 `Data/merged_adsorption_molecular_data.xlsx`。核对编号和 SMILES 后，用标准化的 167 位 MACCS 指纹拟合 PCA。两组能量仅用于着色，不参与计算坐标。

- `pca.png`：同一组 PC1、PC2 坐标和相同色标，左图对应工作簿，右图对应 Exp07 预测值。
- `pca_points.csv`：816 条记录的编号、结构核查状态、能量及前三个主成分坐标。
- `pca_coefficients.csv`、`pca.json`：指纹位系数、唯一结构和指纹计数、各主成分解释方差比。

不同分子可能具有相同的 MACCS 指纹。散点重合不代表分子相同，按编号关联也不代表 CIF 身份已确认。

## 联合 UMAP

从 `0 Data` 读取 OC20-Dense 的原始组合表和图文件，从 `2 Transfer Learning/Data/Processed` 读取 `alloy_vocs` 与 `ads0929` 的索引和图文件。合并集 `merged` 不重复加入。每个点是一个晶体与吸附物组合，不是一个独立分子。

晶体和分子图各提取 402 维统计特征，加上三个晶面指数、shift 和 top，共 809 维。迁移数据缺失的 shift 和 top 在特征矩阵中填零，导出表保留空值。吸附能不参与降维，因此保留 20,585 条能量缺失记录。

标准化后先用 PCA 降至 50 维，再用欧氏距离、15 个近邻、`min_dist=0.1`、随机初始化和种子 42 计算二维 UMAP。查看 `umap.png`、`umap_points.csv` 和 `umap.json`。

## 近邻来源

以 120 条 Alloy+VOCs 和 72 条 ads0929 记录为查询，在标准化的 809 维空间中搜索全部组合，排除查询记录自身。第 15 位距离并列时均分剩余权重。

`neighbors.csv` 列出每条查询的近邻来源比例和到各数据集的最近距离；`neighbor_shares.csv` 按查询集取平均。近邻比例受样本数、重复结构与缺失元数据影响，不能单独用于判断迁移学习效果。
