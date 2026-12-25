# 吸附能迁移学习

在项目根目录打开 PowerShell，运行 `conda activate vocs_adsorption`。训练默认使用 CUDA，需保留 `0 Data` 的图构建脚本、`1 Pretraining` 的训练与评估脚本以及 `Common` 公共模块。

## 1. 准备数据

七组实验共用 `alloy_vocs`、`ads0929`、`merged` 三套数据，不按实验编号另存数据。`ads0929` 与 `merged` 中编号 21 至 28 的晶体均使用 Exp04 的晶面指数。

`Data/Raw` 存放工作簿、晶面信息和 CIF 文件，`Data/Processed` 存放样本索引和图文件。已有完整数据时可直接训练。更新原始输入后，按以下顺序构建索引并检查图文件：

```powershell
python '2 Transfer Learning/Data Preparation/prepare_transfer_data.py'
python '2 Transfer Learning/Data Preparation/generate_transfer_graphs.py'
```

`alloy_vocs` 有 120 条，`ads0929` 有 72 条，`merged` 是两者合并的 192 条，不能重复计数。`alloy_vocs` 和 `merged` 中晶体编号 5、20 的晶面指数为 `(0, 0, 0)`，使用晶面信息前需核实。

## 2. 训练

```powershell
python '2 Transfer Learning/transfer_learning.py' --experiment all --epochs 200 --batch-size 8 --lr 0.001 --offset-neighbors --refresh-stats
```

默认初始权重为 `1 Pretraining/Results/historical_20251120_210426/best_model.pt`（第 166 轮）。可用 `--pretrained` 指定项目内其他权重文件。上述参数均为默认值。`--offset-neighbors` 将邻居索引限制在各自的图内；`--refresh-stats` 在验证前使用训练集更新批归一化统计量。若要禁用邻居偏移，需同时指定 `--no-offset-neighbors --no-refresh-stats`。

将 `all` 替换为 `01` 至 `07` 可指定实验。程序自动训练所需的上游实验，并加载其验证损失最低的权重。

| 实验 | 数据集 | 初始模型 | 冻结参数 |
| --- | --- | --- | --- |
| Exp01 | alloy_vocs | 预训练模型 | 无 |
| Exp02 | merged | 预训练模型 | 无 |
| Exp03 | ads0929 | 预训练模型 | 无 |
| Exp04 | ads0929 | Exp01 | 无 |
| Exp05 | alloy_vocs | Exp03 | 无 |
| Exp06 | alloy_vocs | 预训练模型 | 晶体网络 |
| Exp07 | ads0929 | Exp06 | 分子网络 |

## 3. 检查与比较

每次训练新建 `Results/<时间戳>`。将下方路径中的 `实际目录名` 替换为训练时打印的时间戳目录名：

```powershell
$run = '2 Transfer Learning/Results/实际目录名'
python '2 Transfer Learning/check_transfer.py' $run
```

检查内容包括权重来源、冻结参数、数据划分、评价指标和单样本与批量预测的一致性。每组实验的 `config.json` 记录实际权重路径及来源轮次，`best_model.pt` 用于后续预测，`evaluation` 保存逐样本预测及图表。

`comparison/metrics_comparison.csv` 汇总测试指标，`comparison/transfer_comparison.csv` 比较迁移前后的表现。请在相同数据集和划分内比较实验；三个数据集的测试集分别只有 12、8、20 条样本。

## 4. 可选分析

完成全部七组实验后，使用 `python '2 Transfer Learning/calibrate_transfer.py' $run` 进行已见晶体与分子的预测校准，结果写入 `calibration`。校准不改变模型权重。使用 `python '2 Transfer Learning/refine_transfer.py' $run` 可为 Exp04、Exp05 追加学习率搜索，按验证损失选择参数。
