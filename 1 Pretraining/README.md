# OC20-Dense 预训练

在项目根目录打开 PowerShell，激活 `vocs_adsorption` 环境。以下训练和评估命令需要支持 CUDA 的 GPU。

## 1. 检查数据和模型

确认 `0 Data/4 Processed Data/OC20 Dense` 中已有样本索引和图文件。以下命令检查 `1 Pretraining/Data/splits` 中的数据划分、图加载、模型输出和梯度。

```powershell
conda activate vocs_adsorption
python '1 Pretraining/check_dataloader.py'
python '1 Pretraining/check_model.py'
```

## 2. 训练模型

```powershell
python '1 Pretraining/train.py' --epochs 200 --batch-size 256 --gpu-cache
```

该命令训练 200 轮，每批 256 条样本，并将图数据缓存到显存。显存不足时可去掉 `--gpu-cache`。默认使用 Adam 优化器，初始学习率为 0.001，dropout 为 0.2，随机种子为 42。

每次训练都会在 `1 Pretraining/Results/original_<时间戳>` 下新建结果目录。`best_model.pt` 保存验证集各批次 MSE 平均值最低的模型，`last.pt` 保存最近一轮的训练状态。

## 3. 评估模型

```powershell
python '1 Pretraining/evaluate_pretraining.py'
```

默认评估最近完成测试的 `original_*` 目录。要指定其他训练结果，在命令末尾添加 `--run '1 Pretraining/Results/实际目录名'`。评估指标、逐样本预测、输入重叠检查、批次顺序检查和图表保存在该目录的 `evaluation` 下。

## 4. 继续训练

将 `实际目录名` 替换为包含 `last.pt` 的训练目录名。`--epochs` 指定目标总轮数。例如，已完成 200 轮时，以下命令会再训练 50 轮：

```powershell
python '1 Pretraining/train.py' --resume '1 Pretraining/Results/实际目录名' --epochs 250 --gpu-cache
```

## 可选：分组训练

默认按行随机划分数据（`seed42.json`），不同集合可能包含相同的模型输入，预测也可能受同批样本影响。评估未见结构时，建议在数据检查、模型检查和训练命令中都添加 `--grouped`，并去掉 `--gpu-cache`。

分组模式使用 `grouped_seed42.json`，并按图调整邻居索引。测试指标保存在 `1 Pretraining/Results/baseline_<时间戳>/test_metrics.json`，无需运行仅支持默认模式的 `evaluate_pretraining.py`。超参数搜索脚本 `tune.py` 也使用分组划分。
