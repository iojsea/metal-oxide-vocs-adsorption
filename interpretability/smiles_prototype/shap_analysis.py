#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SHAP分析程序：计算分子中每个原子的重要性并可视化
参考graphshap_analysis.py
"""

import os
import torch
import numpy as np
import shap
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
from rdkit.Geometry import Point2D
import matplotlib.pyplot as plt

# 导入模型定义
from net import GCNNet

# 创建模型实例
model = GCNNet()

# 加载模型状态字典
model.load_state_dict(torch.load("models/best_model.pth"))
model.eval()

def smiles_to_graph(smiles):
    """
    将SMILES转换为图表示
    :param smiles: SMILES字符串
    :return: PyTorch Geometric Data对象
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"无法解析SMILES: {smiles}")
    
    # 隐藏H原子
    mol = Chem.RemoveHs(mol)
    
    # 提取原子特征（参考descriptor.py）
    atom_features = []
    for atom in mol.GetAtoms():
        features = []
        
        # 原子序数
        features.append(atom.GetAtomicNum())
        
        # 原子度数
        features.append(atom.GetDegree())
        
        # 形式电荷
        features.append(atom.GetFormalCharge())
        
        # 自由基电子数
        features.append(atom.GetNumRadicalElectrons())
        
        # 杂化类型
        hybridization = atom.GetHybridization()
        features.append(hybridization)
        
        # 是否芳香性
        features.append(atom.GetIsAromatic())
        
        # 原子质量
        features.append(atom.GetMass())
        
        # 原子半径
        features.append(atom.GetAtomicNum())
        
        # 价电子数
        features.append(atom.GetTotalValence())
        
        # 氢键供体数
        features.append(atom.GetNumImplicitHs())
        
        # 氢键受体数
        features.append(atom.GetNumExplicitHs())
        
        # 更多特征...
        # 确保特征维度为29（参考descriptor.py）
        # 这里需要补充更多特征，使总维度为29
        # 暂时用0填充剩余维度
        for _ in range(29 - len(features)):
            features.append(0)
        
        atom_features.append(features)
    
    # 提取边特征
    edge_index = []
    for bond in mol.GetBonds():
        edge_index.append([bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()])
        edge_index.append([bond.GetEndAtomIdx(), bond.GetBeginAtomIdx()])
    
    return {
        "x": torch.tensor(atom_features, dtype=torch.float),
        "edge_index": torch.tensor(edge_index, dtype=torch.long).t().contiguous(),
        "mol": mol
    }

def shap_analysis(smiles):
    """
    对SMILES进行SHAP分析
    :param smiles: SMILES字符串
    :return: SHAP值和分子结构
    """
    # 转换为图表示
    graph = smiles_to_graph(smiles)
    
    # 创建自定义模型包装器
    class ModelWrapper(torch.nn.Module):
        def __init__(self, model):
            super(ModelWrapper, self).__init__()
            self.model = model
        
        def forward(self, x):
            # 创建模拟的data对象
            class Data:
                def __init__(self, x, edge_index):
                    self.x = x
                    self.edge_index = graph["edge_index"]
                    self.batch = torch.zeros(x.shape[0], dtype=torch.long)
            
            data = Data(x, graph["edge_index"])
            return self.model(data)
    
    # 创建包装后的模型
    wrapped_model = ModelWrapper(model)
    
    # 创建SHAP解释器
    explainer = shap.DeepExplainer(wrapped_model, graph["x"])
    
    # 计算SHAP值
    shap_values = explainer.shap_values(graph["x"])
    
    return shap_values, graph["mol"]

def visualize_shap(shap_values, mol, save_path="shap_analysis.png"):
    """
    可视化SHAP分析结果
    :param shap_values: SHAP值
    :param mol: RDKit分子对象
    :param save_path: 图像保存路径
    """
    # 获取原子重要性
    atom_importance = np.sum(np.abs(shap_values), axis=1)
    
    # 归一化重要性
    max_importance = np.max(atom_importance)
    if max_importance > 0:
        atom_importance /= max_importance
    
    # 创建绘图对象
    drawer = Draw.MolDraw2DCairo(800, 800)
    drawer.SetFontSize(12)
    
    # 隐藏H原子
    mol = Chem.RemoveHs(mol)
    
    # 计算原子坐标
    AllChem.Compute2DCoords(mol)
    
    # 绘制分子
    opts = drawer.drawOptions()
    opts.clearBackground = True
    opts.padding = 0.2
    
    # 设置原子颜色
    for i, atom in enumerate(mol.GetAtoms()):
        importance = atom_importance[i]
        color = (1.0 - importance, 0.5 - importance/2, 0.0)  # 红色到黄色渐变
        opts.atomLabels[i] = f"{atom.GetSymbol()}"
        opts.atomColors[i] = color
    
    # 使用RDGeom.Point2D绘制标记
    for i, atom in enumerate(mol.GetAtoms()):
        pos = mol.GetConformer().GetAtomPosition(i)
        point = Point2D(pos.x, pos.y)
        
        # 在原子周围绘制重要性标记
        importance = atom_importance[i]
        radius = 0.1 + importance * 0.2
        
        # 绘制圆形标记
        drawer.DrawCircle(point, radius)
    
    # 绘制分子
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    
    # 保存图像
    with open(save_path, "wb") as f:
        f.write(drawer.GetDrawingText())
    
    print(f"SHAP分析图已保存到: {save_path}")

def main():
    """
    主函数
    """
    # 示例SMILES
    smiles = "CCO"
    
    # 进行SHAP分析
    shap_values, mol = shap_analysis(smiles)
    
    # 可视化结果
    visualize_shap(shap_values, mol)

if __name__ == "__main__":
    main()