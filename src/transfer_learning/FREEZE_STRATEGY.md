# 迁移学习冻结策略说明

## 冻结策略概述

根据 [transfer_learning.py](file:///E:\桌面dsorption_energy_prediction_project/src/transfer_learning/transfer_learning.py) 中的 `freeze_model_layers` 函数，当前迁移学习支持以下冻结策略：

### 1. 冻结整个基础网络 (`--freeze-base`)

当使用 `--freeze-base` 参数时，会冻结模型的**所有参数**：

```python
if freeze_base:
    for param in model.parameters():
        param.requires_grad = False
```

**冻结的层包括：**
- ❄️ 晶体图卷积网络的所有层
- ❄️ 分子图卷积网络的所有层
- ❄️ 融合网络的所有层
- ❄️ 所有批归一化层
- ❄️ 所有线性层

**适用场景：**
- 新数据集非常小
- 只需要微调输出层（但当前模型没有单独的输出层）
- 需要完全保留预训练特征提取能力

---

### 2. 冻结前N层卷积网络 (`--freeze-layers N`)

当使用 `--freeze-layers N` 参数时，会冻结晶体和分子图卷积网络的**前N层**：

```python
elif freeze_layers > 0:
    # 冻结晶体图网络的前几层卷积
    for i, conv in enumerate(model.crystal_net.convs):
        if i < freeze_layers:
            for param in conv.parameters():
                param.requires_grad = False
    # 冻结分子图网络的前几层卷积
    for i, conv in enumerate(model.molecule_net.convs):
        if i < freeze_layers:
            for param in conv.parameters():
                param.requires_grad = False
```

**冻结的层包括：**
- ❄️ 晶体图卷积网络的前N层
- ❄️ 分子图卷积网络的前N层

**可训练的层包括：**
- ✅ 晶体图卷积网络的后层（如果 `N < 总层数`）
- ✅ 分子图卷积网络的后层（如果 `N < 总层数`）
- ✅ 融合网络的所有层
- ✅ 所有池化层

**默认配置：**
- 晶体图卷积网络：2层
- 分子图卷积网络：2层

**示例：**
- `--freeze-layers 1`: 冻结第1层卷积，训练第2层和融合网络
- `--freeze-layers 2`: 冻结所有卷积层，只训练融合网络
- `--freeze-layers 0`: 不冻结任何层，全模型训练

---

### 3. 不冻结任何层（默认）

当不使用任何冻结参数时，模型的所有参数都是可训练的：

```python
else:
    logger.info("不冻结任何层")
```

**可训练的层包括：**
- ✅ 晶体图卷积网络的所有层
- ✅ 分子图卷积网络的所有层
- ✅ 融合网络的所有层
- ✅ 所有批归一化层
- ✅ 所有线性层

**适用场景：**
- 新数据集与预训练数据集相似
- 有足够的数据进行全模型训练
- 需要大幅调整模型以适应新任务

---

## 模型结构可视化

```mermaid
graph TB
    subgraph Inputs
        A["晶体原子特征<br/>shape: [N_atoms, 92]"]
        B["晶体邻居特征<br/>shape: [N_atoms, max_nbr, 41]"]
        C["晶体邻居索引<br/>shape: [N_atoms, max_nbr]"]
        D["分子原子特征<br/>shape: [N_atoms, 92]"]
        E["分子邻居特征<br/>shape: [N_atoms, max_nbr, 41]"]
        F["分子邻居索引<br/>shape: [N_atoms, max_nbr]"]
        G["表面特征<br/>shape: [batch_size, 3]"]
    end

    subgraph CrystalGraphConv
        H1["CrystalGraphConvLayer 1<br/>❄️ 可冻结"]
        H2["CrystalGraphConvLayer 2<br/>❄️ 可冻结"]
        
        subgraph H1_internal
            H1a["Linear: 2x92+41 -> 2x92"]
            H1b["BatchNorm1d: 2x92"]
            H1c["Softplus"]
            H1d["Gate: Sigmoid + Softplus"]
            H1e["BatchNorm1d: 92"]
            H1f["Residual: Softplus"]
        end
        
        subgraph H2_internal
            H2a["Linear: 2x92+41 -> 2x92"]
            H2b["BatchNorm1d: 2x92"]
            H2c["Softplus"]
            H2d["Gate: Sigmoid + Softplus"]
            H2e["BatchNorm1d: 92"]
            H2f["Residual: Softplus"]
        end
        
        H1_pool["Mean Pooling"]
    end

    subgraph MoleculeGraphConv
        I1["MoleculeGraphConvLayer 1<br/>❄️ 可冻结"]
        I2["MoleculeGraphConvLayer 2<br/>❄️ 可冻结"]
        
        subgraph I1_internal
            I1a["Linear: 2x92+41 -> 2x92"]
            I1b["BatchNorm1d: 2x92"]
            I1c["Softplus"]
            I1d["Gate: Sigmoid + Softplus"]
            I1e["BatchNorm1d: 92"]
            I1f["Residual: Softplus"]
        end
        
        subgraph I2_internal
            I2a["Linear: 2x92+41 -> 2x92"]
            I2b["BatchNorm1d: 2x92"]
            I2c["Softplus"]
            I2d["Gate: Sigmoid + Softplus"]
            I2e["BatchNorm1d: 92"]
            I2f["Residual: Softplus"]
        end
        
        I1_pool["Mean Pooling"]
    end

    subgraph FusionNetwork
        J1["Concat: 92+92+3=187"]
        J2["Linear: 187 -> 128"]
        J3["BatchNorm1d: 128"]
        J4["ReLU"]
        J5["Dropout: 0.2"]
        J6["Linear: 128 -> 128"]
        J7["BatchNorm1d: 128"]
        J8["ReLU"]
        J9["Dropout: 0.2"]
        J10["Linear: 128 -> 1"]
    end

    subgraph Output
        K["吸附能预测<br/>shape: [batch_size, 1]"]
    end

    A --> H1
    B --> H1
    C --> H1
    H1 --> H2
    H2 --> H1_pool
    
    D --> I1
    E --> I1
    F --> I1
    I1 --> I2
    I2 --> I1_pool
    
    H1_pool --> J1
    I1_pool --> J1
    G --> J1
    
    J1 --> J2
    J2 --> J3
    J3 --> J4
    J4 --> J5
    J5 --> J6
    J6 --> J7
    J7 --> J8
    J8 --> J9
    J9 --> J10
    J10 --> K

    style A fill:#e1f5ff
    style B fill:#e1f5ff
    style C fill:#e1f5ff
    style D fill:#fff4e1
    style E fill:#fff4e1
    style F fill:#fff4e1
    style G fill:#ffe1f5
    style K fill:#e1ffe1
    
    style H1 fill:#e0f7fa,stroke:#00bcd4,stroke-width:3px
    style H2 fill:#e0f7fa,stroke:#00bcd4,stroke-width:3px
    style I1 fill:#e0f7fa,stroke:#00bcd4,stroke-width:3px
    style I2 fill:#e0f7fa,stroke:#00bcd4,stroke-width:3px
```

---

## 使用示例

### 示例1：冻结前1层卷积

```bash
python src/transfer_learning/transfer_learning.py \
    --pretrained-model models/best_model.pt \
    --new-data data/new_dataset.json \
    --crystal-graph-dir data/crystal_graphs \
    --molecule-graph-dir data/molecule_graphs \
    --freeze-layers 1 \
    --epochs 50 \
    --lr 0.0001
```

**效果：**
- 冻结晶体图卷积第1层
- 冻结分子图卷积第1层
- 训练晶体图卷积第2层
- 训练分子图卷积第2层
- 训练融合网络所有层

---

### 示例2：冻结所有卷积层

```bash
python src/transfer_learning/transfer_learning.py \
    --pretrained-model models/best_model.pt \
    --new-data data/new_dataset.json \
    --crystal-graph-dir data/crystal_graphs \
    --molecule-graph-dir data/molecule_graphs \
    --freeze-layers 2 \
    --epochs 50 \
    --lr 0.0001
```

**效果：**
- 冻结晶体图卷积第1、2层
- 冻结分子图卷积第1、2层
- 只训练融合网络所有层

---

### 示例3：冻结整个模型

```bash
python src/transfer_learning/transfer_learning.py \
    --pretrained-model models/best_model.pt \
    --new-data data/new_dataset.json \
    --crystal-graph-dir data/crystal_graphs \
    --molecule-graph-dir data/molecule_graphs \
    --freeze-base \
    --epochs 50 \
    --lr 0.0001
```

**效果：**
- 冻结所有层（包括融合网络）
- ⚠️ 注意：这种情况下模型无法训练，因为没有可训练的参数
- 通常不推荐使用此选项，除非模型有单独的输出层

---

### 示例4：不冻结任何层（完全微调）

```bash
python src/transfer_learning/transfer_learning.py \
    --pretrained-model models/best_model.pt \
    --new-data data/new_dataset.json \
    --crystal-graph-dir data/crystal_graphs \
    --molecule-graph-dir data/molecule_graphs \
    --freeze-layers 0 \
    --epochs 100 \
    --lr 0.0005
```

**效果：**
- 不冻结任何层
- 全模型训练
- 使用较小的学习率进行微调

---

## 冻结策略选择建议

| 数据集大小 | 推荐策略 | 参数 |
|-----------|---------|------|
| < 1000 | 冻结所有卷积层 | `--freeze-layers 2` |
| 1000-5000 | 冻结第1层卷积 | `--freeze-layers 1` |
| 5000-10000 | 部分冻结 | `--freeze-layers 1` |
| > 10000 | 不冻结 | `--freeze-layers 0` |

---

## 注意事项

1. **学习率调整**：冻结层越多，学习率可以设置得越大
2. **批归一化层**：冻结时也会冻结批归一化层的统计量
3. **验证集监控**：密切关注验证集性能，防止过拟合
4. **渐进解冻**：可以先冻结较多层，然后逐步解冻更多层

---

## 相关文件

- [transfer_learning.py](file:///E:\桌面dsorption_energy_prediction_project/src/transfer_learning/transfer_learning.py) - 迁移学习主脚本
- [adsorption_model.py](file:///E:\桌面dsorption_energy_prediction_project/src/adsorption_energy_prediction/models/adsorption_model.py) - 模型定义
- [model_structure_mermaid.md](file:///E:\桌面dsorption_energy_prediction_project/model_structure_mermaid.md) - 模型结构可视化
