#!/usr/bin/env python
"""
批量Shap分析程序（增强版）：对CSV文件中所有SMILES进行Shap分析
新增功能：
1. 保存每个分子中每个原子的shap值
2. 绘制箱线图展示SHAP值分布
3. 将原始数据保存为CSV文件
"""

import os
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import SimilarityMaps

# 导入模型和数据处理模块
from net import GCNNet
from descriptor import smiles2vec


# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 设置设备（强制使用CPU）
device = torch.device('cpu')

# 获取脚本所在目录的绝对路径
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_model(model_path=None):
    """
    加载训练好的模型
    :param model_path: 模型文件路径，默认为脚本目录下的 models/best_model.pth
    :return: 加载好的模型
    """
    if model_path is None:
        model_path = os.path.join(SCRIPT_DIR, "models", "best_model.pth")
    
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
    :return: Shap值数组, RDKit分子对象
    """
    try:
        # 转换为分子对象
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            print(f"无法解析SMILES: {smiles}")
            return None, None
        
        # 转换为图表示
        data = smiles2vec(smiles, evaluation=True)
        data = data.to(device)
        
        # 手动计算Shap值（简化版本）
        shap_values = []
        atom_symbols = []
        
        # 对每个原子进行扰动
        for i in range(mol.GetNumAtoms()):
            atom = mol.GetAtomWithIdx(i)
            atom_symbols.append(atom.GetSymbol())
            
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
            except Exception as e:
                # 如果扰动失败，使用0作为Shap值
                shap_values.append(0.0)
        
        # 转换为numpy数组
        shap_values = np.array(shap_values)
        
        return shap_values, mol, atom_symbols
    except Exception as e:
        print(f"分析SMILES错误: {str(e)}")
        return None, None, None


def plot_boxplot(shap_data_list, output_dir):
    """
    绘制箱线图展示所有原子的SHAP值分布
    :param shap_data_list: 包含所有分子SHAP数据的列表
    :param output_dir: 输出目录路径
    """
    try:
        # 收集所有原子的SHAP值
        all_shap_values = []
        all_atom_symbols = []
        molecule_indices = []
        
        for idx, data in enumerate(shap_data_list):
            for atom_idx, (symbol, shap_val) in enumerate(zip(data['atom_symbols'], data['shap_values'])):
                all_shap_values.append(shap_val)
                all_atom_symbols.append(symbol)
                molecule_indices.append(idx + 1)
        
        # 创建箱线图
        plt.figure(figsize=(12, 6))
        
        # 按原子类型分组统计
        unique_symbols = sorted(set(all_atom_symbols))
        grouped_data = []
        for symbol in unique_symbols:
            symbol_values = [v for v, s in zip(all_shap_values, all_atom_symbols) if s == symbol]
            if symbol_values:
                grouped_data.append(symbol_values)
        
        # 绘制箱线图
        box = plt.boxplot(grouped_data, labels=unique_symbols, patch_artist=True)
        
        # 设置颜色
        colors = ['lightblue', 'lightgreen', 'lightcoral', 'lightyellow', 
                  'lavender', 'pink', 'orange', 'cyan']
        for patch, color in zip(box['boxes'], colors[:len(grouped_data)]):
            patch.set_facecolor(color)
        
        plt.title('SHAP值分布（按原子类型）', fontsize=14)
        plt.xlabel('原子类型', fontsize=12)
        plt.ylabel('SHAP值', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.7)
        
        # 保存箱线图
        boxplot_path = os.path.join(output_dir, 'shap_boxplot.png')
        plt.savefig(boxplot_path, bbox_inches='tight', dpi=300)
        plt.close()
        
        print(f"箱线图已保存到: {boxplot_path}")
        
    except Exception as e:
        print(f"绘制箱线图错误: {str(e)}")


def save_shap_to_csv(shap_data_list, output_dir):
    """
    将所有原子的SHAP值保存为CSV文件（适合直接绘制箱线图的格式）
    :param shap_data_list: 包含所有分子SHAP数据的列表
    :param output_dir: 输出目录路径
    """
    try:
        # === 格式1: 长格式 - 每行一个原子（适合seaborn/matplotlib绘制箱线图）===
        rows_long = []
        for data in shap_data_list:
            for atom_idx, (symbol, shap_val) in enumerate(zip(data['atom_symbols'], data['shap_values'])):
                rows_long.append({
                    '分子索引': data['molecule_index'],
                    'SMILES': data['smiles'],
                    '吸附能(eV)': data['adsorption_energy'],
                    '原子索引': atom_idx,
                    '原子类型': symbol,
                    'SHAP值': shap_val
                })
        
        df_long = pd.DataFrame(rows_long)
        
        # 保存长格式CSV（适合直接绘制箱线图）
        csv_long_path = os.path.join(output_dir, 'shap_values_long_format.csv')
        df_long.to_csv(csv_long_path, index=False, encoding='utf-8-sig')
        print(f"长格式SHAP数据（适合箱线图）已保存到: {csv_long_path}")
        
        # === 格式2: 宽格式 - 按原子类型分组（适合Excel直接绘制箱线图）===
        # 收集所有原子类型
        all_symbols = set()
        for data in shap_data_list:
            all_symbols.update(data['atom_symbols'])
        all_symbols = sorted(list(all_symbols))
        
        # 创建宽格式数据：每行一个分子，每列一个原子类型的SHAP值列表
        rows_wide = []
        for data in shap_data_list:
            row = {
                '分子索引': data['molecule_index'],
                'SMILES': data['smiles'],
                '吸附能(eV)': data['adsorption_energy']
            }
            
            # 按原子类型收集SHAP值
            symbol_to_shap = {}
            for symbol, shap_val in zip(data['atom_symbols'], data['shap_values']):
                if symbol not in symbol_to_shap:
                    symbol_to_shap[symbol] = []
                symbol_to_shap[symbol].append(shap_val)
            
            # 填充各原子类型的SHAP值（用分号分隔多个值）
            for symbol in all_symbols:
                row[symbol] = ';'.join(map(str, symbol_to_shap.get(symbol, [])))
            
            rows_wide.append(row)
        
        df_wide = pd.DataFrame(rows_wide)
        
        # 保存宽格式CSV
        csv_wide_path = os.path.join(output_dir, 'shap_values_wide_format.csv')
        df_wide.to_csv(csv_wide_path, index=False, encoding='utf-8-sig')
        print(f"宽格式SHAP数据已保存到: {csv_wide_path}")
        
        # === 格式3: 箱线图专用格式 - 纯原子类型和SHAP值两列 ===
        boxplot_data = []
        for data in shap_data_list:
            for symbol, shap_val in zip(data['atom_symbols'], data['shap_values']):
                boxplot_data.append({
                    '原子类型': symbol,
                    'SHAP值': shap_val
                })
        
        df_boxplot = pd.DataFrame(boxplot_data)
        
        # 保存箱线图专用CSV
        csv_boxplot_path = os.path.join(output_dir, 'shap_values_for_boxplot.csv')
        df_boxplot.to_csv(csv_boxplot_path, index=False, encoding='utf-8-sig')
        print(f"箱线图专用SHAP数据已保存到: {csv_boxplot_path}")
        
        return df_long, df_wide, df_boxplot
        
    except Exception as e:
        print(f"保存CSV错误: {str(e)}")
        return None, None, None


def main():
    """
    主函数：批量处理CSV文件中所有SMILES，保存原子SHAP值、绘制箱线图、导出CSV
    """
    # 创建输出目录（在脚本目录下）
    output_dir = os.path.join(SCRIPT_DIR, "shap_analysis_results_enhanced")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建输出目录: {output_dir}")
    
    # 加载模型
    model = load_model()
    
    # 读取CSV文件（使用脚本目录下的文件）
    csv_path = os.path.join(SCRIPT_DIR, "Data_Smiles_AdsorptionEnergy.csv")
    df = pd.read_csv(csv_path)
    print(f"成功读取CSV文件，共 {len(df)} 个分子")
    
    # 存储所有分子的SHAP数据
    shap_data_list = []
    
    # 批量处理每个SMILES
    for index, row in df.iterrows():
        smiles = row['SMILES']
        adsorption_energy = row['AdsorptionEnergy (eV)']
        
        print(f"\n处理第 {index+1} 个SMILES: {smiles}")
        
        # 进行Shap分析
        shap_values, mol, atom_symbols = analyze_smiles(smiles, model)
        
        if shap_values is not None and mol is not None:
            # 保存Shap分析图像
            save_path = os.path.join(output_dir, f"shap_analysis_{index+1}.png")
            visualize_shap_values(mol, shap_values, save_path)
            
            # 收集SHAP数据
            shap_data_list.append({
                'molecule_index': index + 1,
                'smiles': smiles,
                'adsorption_energy': adsorption_energy,
                'shap_values': shap_values,
                'atom_symbols': atom_symbols
            })
    
    # 绘制箱线图
    if shap_data_list:
        plot_boxplot(shap_data_list, output_dir)
        
        # 保存CSV（三种格式）
        save_shap_to_csv(shap_data_list, output_dir)
        
        print(f"\n处理完成！共分析了 {len(shap_data_list)} 个分子")
        print("已保存三种格式的CSV文件：")
        print("  - shap_values_long_format.csv: 长格式，包含完整信息")
        print("  - shap_values_wide_format.csv: 宽格式，按原子类型分组")
        print("  - shap_values_for_boxplot.csv: 箱线图专用格式（推荐）")
    else:
        print("\n没有成功分析任何分子")


if __name__ == "__main__":
    main()
