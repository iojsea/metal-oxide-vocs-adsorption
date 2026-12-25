# 共享代码与运行环境

[项目架构与各阶段入口](../README.md) · [完整 Python 包版本](requirements.txt)

## 共享模块

`Common` 是 Python 导入根目录。各阶段脚本按自身路径定位项目根目录，无需手动设置全局 `PYTHONPATH`。

| 文件（相对 `adsorption_energy_prediction/`） | 职责 |
| --- | --- |
| `features/atom_init.json` | 按原子序数提供 92 维初始特征，与 `graphs.py` 同目录存放。 |
| `features/graphs.py` | `crystal_graph` 构建周期晶体图；OC20 使用 `molecule_graph`，迁移学习和预测使用 `transfer_molecule_graph`，两者的 CIF 读取方式不同。 |
| `data/dataset.py` | 读取样本索引和图文件，检查张量形状、组合批次、划分数据并提供 CUDA 缓存。 |
| `models/adsorption_model.py` | 定义独立的晶体、分子编码器及吸附能回归网络。 |

## 模型结构

每个原子保留半径 8 Å 内最近的 12 个邻居，不足时填充。距离以 0.2 Å 为间隔进行高斯展开。含 N 个原子的图保存 `atom_fea [N,92]`、`nbr_fea [N,12,41]`、`nbr_fea_idx [N,12]` 和 `num_atoms`。

```text
晶体图 → 两层图卷积 → 均值池化 → 92 维 ┐
分子图 → 两层图卷积 → 均值池化 → 92 维 ├→ 拼接 187 维 → 全连接 128 维 → 吸附能 1 维
晶面指数 (h, k, l)             →  3 维 ┘
```

两条分支不共享参数。回归隐藏层依次使用 BatchNorm、ReLU 和 Dropout（默认 0.2）。模型总参数量为 192,993。Exp07 批处理对邻居索引加入图内偏移，避免不同样本之间错误连接。

## 运行环境

以下为 `vocs_adsorption` 环境实测版本。系统为 Windows 11 x64，Python 3.12.16，GPU 为 NVIDIA GeForce RTX 5070 Ti。PyTorch 使用 CUDA 12.8 构建，运行时报告 cuDNN 9.7.1。这里的 CUDA 版本不代表系统单独安装的 Toolkit 版本。

| 用途 | 包及版本 |
| --- | --- |
| 深度学习 | torch 2.7.1+cu128、torchvision 0.22.1+cu128 |
| 晶体与分子 | pymatgen 2024.11.13、ASE 3.23.0、RDKit 2026.9.3、spglib 2.8.0 |
| 数值计算 | NumPy 1.26.4、SciPy 1.17.1、pandas 2.2.3 |
| 机器学习与解释 | scikit-learn 1.5.2、XGBoost 2.1.4、SHAP 0.46.0、joblib 1.6.0 |
| 降维与近邻 | umap-learn 0.5.7、pynndescent 0.5.13、Numba 0.61.2、llvmlite 0.44.0 |
| 绘图 | Matplotlib 3.9.2、seaborn 0.13.2、Plotly 7.3.0 |
| 文件与进度 | openpyxl 3.1.5、tqdm 4.70.2、SQLite 3.54.1（Python 内置接口） |
| Web | Flask 3.1.3、Werkzeug 3.1.9、Jinja2 3.1.6 |

`requirements.txt` 记录当前环境的全部 68 个 Python 发行包，包含间接依赖和安装工具，不是最小依赖集。系统驱动、数据和权重不在清单内。

## 环境配置

已有环境直接执行 `conda activate vocs_adsorption`。新建同平台 GPU 环境时，在项目根目录运行：

```powershell
conda create -n vocs_adsorption python=3.12.16
conda activate vocs_adsorption
python -m pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r Common/requirements.txt
```

若使用本地安装包，先安装对应 Python 3.12、Windows x64 的两个 `+cu128` wheel，再安装清单。仅做 CPU 预测时可使用 CPU 版 PyTorch，此时不要直接安装含 `+cu128` 的完整清单。

## 运行检查

```powershell
python -m pip check
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python '1 Pretraining/check_model.py'
python '3 Prediction and Screening/predict.py' --surface TiO2_anatase_101 --voc 1
```

模型检查需要阶段 0 的图和阶段 1 的划分文件。最后一条命令只需要阶段 2 的 Exp07 权重、阶段 3 的示例 CIF 和共享代码，预期返回 `Exp07`、`154` 和约 `-0.5624 eV`。
