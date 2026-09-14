# 迁移学习冻结策略说明

## 概述

本迁移学习脚本支持多种灵活的模型冻结策略，以适应不同的数据集大小和训练场景。

## 冻结策略

### 1. 不冻结任何层（默认）

**适用场景**：数据量充足（>1000样本）

```bash
python src/transfer_learning\transfer_learning.py \
    --config src/transfer_learning\config.json \
    --pretrained-model E:\桌面dsorption_energy_prediction_project\pretraining/oc22_base\checkpoints\best_model.pt \
    --new-data E:\桌面dsorption_energy_prediction_project\experiments/transfer_learning/exp03_ads0929_from_oc22\prepared_data\adsorption_data.json \
    --crystal-graph-dir E:\桌面dsorption_energy_prediction_project\experiments/transfer_learning/exp03_ads0929_from_oc22\prepared_data\crystal_graphs \
    --molecule-graph-dir E:\桌面dsorption_energy_prediction_project\experiments/transfer_learning/exp03_ads0929_from_oc22\prepared_data\molecule_graphs \
    --output-dir E:\桌面dsorption_energy_prediction_project\experiments/transfer_learning/exp03_ads0929_from_oc22\transfer_learning_results \
    --batch-size 8 --epochs 50 --lr 0.0001 --device cpu
```

**特点**：
- 所有模型参数都可训练
- 使用较小的学习率（0.0001）
- 需要较多的训练数据

---

### 2. 冻结前N层卷积网络

**适用场景**：中等数据量（500-1000样本）

#### 2.1 冻结前1层（推荐）

```bash
python src/transfer_learning\transfer_learning.py \
    --config src/transfer_learning\config.json \
    --pretrained-model E:\桌面dsorption_energy_prediction_project\pretraining/oc22_base\checkpoints\best_model.pt \
    --new-data E:\桌面dsorption_energy_prediction_project\experiments/transfer_learning/exp03_ads0929_from_oc22\prepared_data\adsorption_data.json \
    --crystal-graph-dir E:\桌面dsorption_energy_prediction_project\experiments/transfer_learning/exp03_ads0929_from_oc22\prepared_data\crystal_graphs \
    --molecule-graph-dir E:\桌面dsorption_energy_prediction_project\experiments/transfer_learning/exp03_ads0929_from_oc22\prepared_data\molecule_graphs \
    --output-dir E:\桌面dsorption_energy_prediction_project\experiments/transfer_learning/exp03_ads0929_from_oc22\transfer_learning_results \
    --batch-size 8 --epochs 50 --lr 0.0001 --device cpu \
    --freeze-layers 1
```

**冻结内容**：
- CrystalGraphConvLayer 1（晶体图网络第1层）
- MoleculeGraphConvLayer 1（分子图网络第1层）

**可训练内容**：
- CrystalGraphConvLayer 2（晶体图网络第2层）
- MoleculeGraphConvLayer 2（分子图网络第2层）
- FusionNetwork（融合网络的所有层）

#### 2.2 冻结前2层

```bash
python src/transfer_learning\transfer_learning.py \
    ... \
    --freeze-layers 2
```

**冻结内容**：
- CrystalGraphConvLayer 1 和 2
- MoleculeGraphConvLayer 1 和 2

**可训练内容**：
- FusionNetwork（融合网络的所有层）

---

### 3. 分别冻结晶体和分子网络的层数

**适用场景**：晶体和分子特征重要性不同

```bash
python src/transfer_learning\transfer_learning.py \
    ... \
    --freeze-crystal-layers 1 \
    --freeze-molecule-layers 2
```

**冻结内容**：
- 晶体图网络：前1层
- 分子图网络：前2层

**可训练内容**：
- 晶体图网络：第2层
- 分子图网络：无（全部冻结）
- 融合网络：所有层

---

### 4. 冻结特征提取器，只训练融合网络

**适用场景**：小数据集（<500样本）

```bash
python src/transfer_learning\transfer_learning.py \
    ... \
    --freeze-feature-extractor
```

**冻结内容**：
- CrystalGraphConv（晶体图网络的所有层）
- MoleculeGraphConv（分子图网络的所有层）

**可训练内容**：
- FusionNetwork（融合网络的所有层）

**优点**：
- 保留预训练的特征提取能力
- 只学习新数据集的融合模式
- 训练速度快，不易过拟合

---

### 5. 冻结融合网络，只训练特征提取器

**适用场景**：需要重新学习特征表示

```bash
python src/transfer_learning\transfer_learning.py \
    ... \
    --freeze-fusion
```

**冻结内容**：
- FusionNetwork（融合网络的所有层）

**可训练内容**：
- CrystalGraphConv（晶体图网络的所有层）
- MoleculeGraphConv（分子图网络的所有层）

**适用场景**：
- 新数据集的特征分布与预训练数据差异较大
- 需要重新学习特征提取

---

### 6. 冻结整个基础网络（不推荐）

```bash
python src/transfer_learning\transfer_learning.py \
    ... \
    --freeze-base
```

**警告**：此策略会导致模型无法训练，因为所有参数都被冻结，无法进行梯度更新。

**用途**：仅用于特征提取，不用于训练。

---

## 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--freeze-layers` | int | 0 | 要冻结的卷积层数（同时应用于晶体和分子网络） |
| `--freeze-crystal-layers` | int | 0 | 要冻结的晶体卷积层数 |
| `--freeze-molecule-layers` | int | 0 | 要冻结的分子卷积层数 |
| `--freeze-feature-extractor` | flag | False | 冻结特征提取器（晶体和分子网络），只训练融合网络 |
| `--freeze-fusion` | flag | False | 冻结融合网络，只训练特征提取器 |
| `--freeze-base` | flag | False | 冻结整个基础网络（不推荐） |

---

## 冻结策略选择建议

### 根据数据量选择

| 数据量 | 推荐策略 | 命令 |
|--------|----------|------|
| > 1000 | 不冻结 | 默认 |
| 500-1000 | 冻结前1层 | `--freeze-layers 1` |
| 200-500 | 冻结前2层 | `--freeze-layers 2` |
| < 200 | 冻结特征提取器 | `--freeze-feature-extractor` |

### 根据任务相似性选择

| 相似性 | 推荐策略 | 命令 |
|--------|----------|------|
| 高 | 冻结特征提取器 | `--freeze-feature-extractor` |
| 中 | 冻结前1-2层 | `--freeze-layers 1` 或 `--freeze-layers 2` |
| 低 | 不冻结 | 默认 |

---

## 日志输出示例

训练开始时，脚本会输出详细的冻结策略信息：

```
============================================================
模型冻结策略:
  策略: 部分冻结卷积层
  - 冻结晶体图网络的前 1 层
    ✓ 已冻结 1 层
  - 冻结分子图网络的前 1 层
    ✓ 已冻结 1 层
============================================================
参数统计:
  总参数数: 1,234,567
  可训练参数: 876,543 (71.00%)
  冻结参数: 358,024 (29.00%)
============================================================
```

---

## 注意事项

1. **学习率调整**：
   - 冻结层越多，学习率可以适当增大
   - 不冻结时使用较小的学习率（0.0001）
   - 冻结特征提取器时可以使用稍大的学习率（0.001）

2. **训练轮数**：
   - 冻结层越多，需要的训练轮数越少
   - 不冻结时可能需要更多轮数（100+）
   - 冻结特征提取器时可能只需要较少轮数（50-100）

3. **验证集监控**：
   - 密切监控验证集损失
   - 如果验证集损失不下降，考虑减少冻结层数
   - 如果验证集损失上升，可能是过拟合，考虑增加冻结层数

4. **参数统计**：
   - 查看日志中的参数统计信息
   - 确保可训练参数数量合理
   - 避免冻结过多参数导致模型容量不足

---

## 常见问题

### Q: 如何选择冻结层数？

A: 从冻结1层开始，观察训练效果。如果验证集损失不下降，尝试减少冻结层数；如果过拟合，尝试增加冻结层数。

### Q: 冻结特征提取器后效果不好怎么办？

A: 可以尝试：
1. 减少冻结层数，改为冻结前1-2层
2. 增加训练轮数
3. 调整学习率

### Q: 不冻结时训练很慢怎么办？

A: 可以尝试：
1. 增加batch size
2. 使用更小的学习率
3. 减少训练轮数
4. 使用混合精度训练

### Q: 如何判断哪个策略最好？

A: 通过对比不同策略在验证集上的表现：
1. 选择验证集损失最低的策略
2. 考虑训练时间和计算资源
3. 优先选择泛化能力好的策略（测试集表现好）
