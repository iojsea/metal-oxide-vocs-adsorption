#!/usr/bin/env python
"""
批量Shap分析程序：对CSV文件中所有SMILES进行Shap分析
"""

import os
import pandas as pd
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import Draw
from rdkit.Chem.Draw import SimilarityMaps
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap

# 导入模型和数据处理模块
from net import GCNNet
from descriptor import smiles2vec

# 设置设备（强制使用CPU）
device = torch.device('cpu')

def load_model(model_path="models/best_model.pth"):
    """
    加载训练好的模型
    :param model_path: 模型文件路径
    :return: 加载好的模型
    """
    model = GCNNet()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model

def visualize_shap_values(mol, shap_values, save_path="shap_analysis.png"):
    """
    可视化Shap值，隐藏H原子
    :param mol: RDKit分子对象
    :param shap_values: 每个原子的Shap值
    :param save_path: 图像保存路径
    """
    try:
        # 生成去氢分子并计算2D坐标
        mol_noh = Chem.RemoveHs(mol)
        AllChem.Compute2DCoords(mol_noh)

        # 创建原始分子到去氢分子的索引映射
        idx_map = {}
        noh_idx = 0
        for i, atom in enumerate(mol.GetAtoms()):
            if atom.GetAtomicNum() != 1:  # 非氢原子
                idx_map[i] = noh_idx
                noh_idx += 1

        # 创建与去氢分子匹配的权重数组
        full_weights = np.zeros(mol_noh.GetNumAtoms())
        for orig_idx, noh_idx in idx_map.items():
            if orig_idx < len(shap_values):  # 处理SHAP值的第一个维度
                full_weights[noh_idx] = shap_values[orig_idx]

        # 使用更简单的SimilarityMaps API绘制颜色映射
        fig = SimilarityMaps.GetSimilarityMapFromWeights(
            mol_noh,  # 使用去氢分子
            full_weights.tolist(),
            colorMap='bwr',
            contourLines=5
        )
        # 保存生成的图像
        fig.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close(fig)

        print(f"Shap分析图像已保存到: {save_path}")

    except Exception as e:
        print(f"可视化错误: {str(e)}")

def analyze_smiles(smiles, model):
    """
    对单个SMILES进行Shap分析
    :param smiles: SMILES字符串
    :param model: 训练好的模型
    :return: Shap值数组
    """
    try:
        # 转换为分子对象
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            print(f"无法解析SMILES: {smiles}")
            return None
        
        # 转换为图表示
        data = smiles2vec(smiles, evaluation=True)
        data = data.to(device)
        
        # 手动计算Shap值（简化版本）
        shap_values = []
        
        # 对每个原子进行扰动
        for i in range(mol.GetNumAtoms()):
            # 创建扰动后的分子
            perturbed_mol = Chem.RWMol(mol)
            perturbed_mol.RemoveAtom(i)
            
            # 转换为图表示
            try:
                perturbed_smiles = Chem.MolToSmiles(perturbed_mol)
                perturbed_data = smiles2vec(perturbed_smiles, evaluation=True)
                perturbed_data = perturbed_data.to(device)
                
                # 计算预测值
                with torch.no_grad():
                    original_pred = model(data).item()
                    perturbed_pred = model(perturbed_data).item()
                    
                # 计算Shap值（简单近似）
                shap_value = original_pred - perturbed_pred
                shap_values.append(shap_value)
            except:
                # 如果扰动失败，使用0作为Shap值
                shap_values.append(0.0)
        
        # 转换为numpy数组
        shap_values = np.array(shap_values)
        
        return shap_values
    except Exception as e:
        print(f"分析SMILES错误: {str(e)}")
        return None

def main():
    """
    主函数：批量处理CSV文件中所有SMILES
    """
    # 创建输出目录
    output_dir = "shap_analysis_results"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建输出目录: {output_dir}")
    
    # 加载模型
    model = load_model()
    
    # 读取CSV文件
    csv_path = "Data_Smiles_AdsorptionEnergy.csv"
    df = pd.read_csv(csv_path)
    
    # 批量处理每个SMILES
    for index, row in df.iterrows():
        smiles = row['SMILES']
        adsorption_energy = row['AdsorptionEnergy (eV)']
        
        print(f"\n处理第 {index+1} 个SMILES: {smiles}")
        
        # 进行Shap分析
        shap_values = analyze_smiles(smiles, model)
        
        if shap_values is not None:
            # 转换为分子对象
            mol = Chem.MolFromSmiles(smiles)
            
            # 保存Shap分析图像
            save_path = os.path.join(output_dir, f"shap_analysis_{index+1}.png")
            visualize_shap_values(mol, shap_values, save_path)

if __name__ == "__main__":
    main()