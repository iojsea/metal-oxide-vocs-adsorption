# 迁移学习使用指南

本指南提供了使用迁移学习进行吸附能预测的详细步骤，包括数据准备、模型训练和结果分析。

## 目录结构

```
src/transfer_learning/
├── transfer_learning.py   # 迁移学习主脚本
├── prepare_new_data.py    # 新数据准备脚本
├── config.json            # 配置文件
├── README.md              # 本指南
```

## 前提条件

1. 已安装所有依赖包
2. 已有预训练模型（best_model.pt）
3. 新的晶体和分子CIF文件

## 数据准备

### 1. 收集数据

准备新的晶体和分子CIF文件，分别放在不同的目录中。

### 2. 生成图数据

使用`prepare_new_data.py`脚本将CIF文件转换为图数据和JSON数据集：

```bash
python prepare_new_data.py \
    --crystals-dir /path/to/crystals \
    --molecules-dir /path/to/molecules \
    --output-dir new_dataset \
    --cutoff 8.0 \
    --max-num-nbr 12
```

**参数说明：**
- `--crystals-dir`: 晶体CIF文件目录
- `--molecules-dir`: 分子CIF文件目录
- `--output-dir`: 输出目录（默认：new_dataset）
- `--cutoff`: 邻居原子的截止距离（默认：8.0）
- `--max-num-nbr`: 最大邻居原子数（默认：12）

### 3. 更新数据集

编辑生成的JSON文件，填充实际的吸附能值：

```json
{
    "metadata": {
        "num_samples": 100,
        "created_at": "2023-06-01 10:00:00",
        "description": "Adsorption energy prediction dataset"
    },
    "data": [
        {
            "crystal": "/path/to/crystal_graphs/mp-123.pt",
            "molecule": "/path/to/molecule_graphs/CO.pt",
            "crystal_name": "mp-123",
            "molecule_name": "CO",
            "adsorption_energy": -0.5,  # 替换为实际吸附能值
            "miller_h": "1",
            "miller_k": "1",
            "miller_l": "1"
        },
        // 更多数据条目...
    ]
}
```

## 模型训练

### 1. 配置参数

修改`config.json`文件，调整模型和训练参数：

```json
{
    "model": {
        "orig_atom_fea_len": 92,
        "nbr_fea_len": 41,
        "atom_fea_len": 64,
        "n_conv": 3,
        "h_fea_len": 128,
        "n_h": 1
    },
    "training": {
        "batch_size": 32,
        "epochs": 50,
        "lr": 0.0001,
        "weight_decay": 0.0,
        "momentum": 0.9,
        "lr_scheduler": "step",
        "lr_step_size": 10,
        "lr_gamma": 0.1,
        "early_stopping_patience": 10,
        "checkpoint_freq": 5,
        "output_dir": "transfer_learning_results"
    },
    "data": {
        "atom_init_json": "../src/adsorption_energy_prediction/features/atom_init.json",
        "cutoff": 8.0,
        "max_num_nbr": 12
    },
    "device": "cuda"
}
```

### 2. 运行迁移学习

使用`transfer_learning.py`脚本开始迁移学习：

```bash
python transfer_learning.py \
    --config config.json \
    --pretrained-model /path/to/best_model.pt \
    --new-data new_dataset/adsorption_data.json \
    --output-dir transfer_learning_results \
    --freeze-layers 2 \
    --lr 1e-4 \
    --batch-size 32 \
    --epochs 50
```

**参数说明：**
- `--config`: 配置文件路径（默认：config.json）
- `--pretrained-model`: 预训练模型路径（必填）
- `--new-data`: 新数据集JSON文件路径（必填）
- `--output-dir`: 输出结果目录（默认：transfer_learning_results）
- `--freeze-base`: 是否冻结整个预训练模型基础层
- `--freeze-layers`: 冻结的卷积层数（默认：0）
- `--lr`: 学习率（默认：1e-4）
- `--batch-size`: 批次大小（默认：32）
- `--epochs`: 训练轮数（默认：50）

## 结果分析

### 1. 训练结果

训练完成后，结果将保存在指定的输出目录中，包括：

- `best_model.pt`: 训练过程中表现最好的模型
- `checkpoint_epoch_X.pt`: 每5个epoch保存的检查点
- `training_history.json`: 训练历史数据
- `training_history.png`: 训练历史可视化图表
- `training.log`: 训练日志

### 2. 评估模型

使用评估脚本对训练好的模型进行评估：

```bash
python ../src/adsorption_energy_prediction/evaluation/evaluate.py \
    --model transfer_learning_results/best_model.pt \
    --data new_dataset/adsorption_data.json \
    --output transfer_learning_results/evaluation_results
```

### 3. 预测新数据

使用微调后的模型进行预测：

```bash
python ../src/adsorption_energy_prediction/prediction/single_predict.py \
    --crystal /path/to/crystal.cif \
    --molecule /path/to/molecule.cif \
    --miller-h 1 \
    --miller-k 1 \
    --miller-l 1 \
    --model transfer_learning_results/best_model.pt
```

## 注意事项

1. **吸附能值**：在数据准备阶段，必须将JSON文件中的吸附能值替换为实际的实验值或计算值。

2. **密勒指数**：根据实际情况设置每个晶体的密勒指数（miller_h, miller_k, miller_l）。

3. **模型选择**：根据新数据的规模和特性，选择合适的迁移学习策略（冻结层或微调所有层）。

4. **超参数调整**：根据训练过程中的损失和评估指标，调整学习率、批次大小和训练轮数等超参数。

5. **计算资源**：迁移学习通常需要较少的计算资源，但训练大型模型时仍建议使用GPU。

## 示例工作流

1. **准备数据**：
   ```bash
   python prepare_new_data.py --crystals-dir ../data/crystals --molecules-dir ../data/molecules --output-dir new_dataset
   ```

2. **更新吸附能值**：
   ```bash
   # 使用编辑器打开 new_dataset/adsorption_data.json，填充实际的吸附能值
   ```

3. **运行迁移学习**：
   ```bash
   python transfer_learning.py --pretrained-model ../pretraining/oc22_base/checkpoints/best_model.pt --new-data new_dataset/adsorption_data.json --freeze-layers 2 --epochs 50
   ```

4. **评估模型**：
   ```bash
   python ../src/adsorption_energy_prediction/evaluation/evaluate.py --model transfer_learning_results/best_model.pt --data new_dataset/adsorption_data.json --output transfer_learning_results/evaluation_results
   ```

## 故障排除

1. **找不到模块**：确保已将项目根目录添加到Python路径中。

2. **内存不足**：减少批次大小（--batch-size）或使用更小的模型配置。

3. **训练停滞**：调整学习率（--lr）或增加训练轮数（--epochs）。

4. **数据格式错误**：检查CIF文件格式是否正确，JSON文件中的路径是否为绝对路径。

## 联系方式

如有问题或建议，请联系项目负责人。