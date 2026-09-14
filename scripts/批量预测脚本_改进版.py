"""
批量预测晶体对多个VOC分子的吸附能

该脚本加载预训练模型，对单个晶体与多个VOC分子进行批量吸附能预测，
并将结果保存到Excel文件中。
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Tuple
import logging
from tqdm import tqdm
import re

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from adsorption_energy_prediction.models.adsorption_model import AdsorptionEnergyPredictor
from adsorption_energy_prediction.features.crystal_graph import CrystalGraphConverter
from adsorption_energy_prediction.features.molecule_graph import MoleculeGraphConverter

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def load_model(model_path: str) -> Tuple[AdsorptionEnergyPredictor, Dict[str, Any]]:
    """加载预训练模型"""
    try:
        # 加载检查点
        checkpoint = torch.load(model_path, map_location='cpu')
        
        # 获取模型配置
        if 'config' in checkpoint and 'model' in checkpoint['config']:
            model_config = checkpoint['config']['model']
        else:
            # 默认配置
            model_config = {
                'atom_fea_len': 92,
                'crystal_nbr_fea_len': 41,
                'molecule_nbr_fea_len': 41,
                'crystal_conv_num': 2,
                'molecule_conv_num': 2,
                'fusion_hidden_dim': 128,
                'fusion_num_layers': 2
            }
        
        # 创建模型
        model = AdsorptionEnergyPredictor(**model_config)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to('cpu')
        model.eval()
        
        logger.info("模型加载成功")
        return model, model_config
        
    except Exception as e:
        logger.error(f"模型加载失败: {str(e)}")
        raise

def convert_cif_to_graph(cif_file: str, is_crystal: bool = True, atom_init_json: str = None) -> Dict[str, Any]:
    """
    将CIF文件转换为图特征
    
    参数:
    ----
    cif_file: str
        CIF文件路径
    is_crystal: bool
        是否为晶体图
    atom_init_json: str
        原子初始化文件路径
        
    返回:
    ----
    Dict[str, Any]
        图特征字典
    """
    try:
        if is_crystal:
            # 创建晶体图转换器
            if atom_init_json is None:
                raise ValueError("原子初始化文件未提供")
            crystal_graph = CrystalGraphConverter(
                atom_init_json,
                max_num_nbr=12,
                radius=8.0,
                dmin=0.0,
                step=0.2
            )
            atom_fea, nbr_fea, nbr_fea_idx, num_atoms = crystal_graph.cif_to_graph(cif_file)
            
            return {
                'atom_fea': atom_fea,
                'nbr_fea': nbr_fea,
                'nbr_fea_idx': nbr_fea_idx,
                'num_atoms': num_atoms
            }
        else:
            # 创建分子图转换器 - 使用与晶体图相同的参数以保证维度匹配
            if atom_init_json is None:
                raise ValueError("原子初始化文件未提供")
            molecule_graph = MoleculeGraphConverter(
                atom_init_json,
                max_num_nbr=12,
                radius=8.0,  # 与晶体图使用相同的半径
                dmin=0.0,    # 与晶体图使用相同的最小距离
                step=0.2     # 与晶体图使用相同的步长
            )
            atom_fea, nbr_fea, nbr_fea_idx, num_atoms = molecule_graph.cif_to_graph(cif_file)
            
            return {
                'atom_fea': atom_fea,
                'nbr_fea': nbr_fea,
                'nbr_fea_idx': nbr_fea_idx,
                'num_atoms': num_atoms
            }
    except Exception as e:
        logger.error(f"图特征提取失败: {str(e)}")
        raise

def predict_adsorption_energy(
    model: AdsorptionEnergyPredictor,
    crystal_features: Dict[str, Any],
    molecule_features: Dict[str, Any],
    miller_indices: List[int]
) -> float:
    """
    预测单个样本的吸附能
    
    参数:
    ----
    model: AdsorptionEnergyPredictor
        预训练模型
    crystal_features: Dict[str, Any]
        晶体图特征
    molecule_features: Dict[str, Any]
        分子图特征
    miller_indices: List[int]
        Miller指数 [h, k, l]
        
    返回:
    ----
    float
        预测的吸附能
    """
    try:
        # 准备输入数据（不添加批次维度，模型期望单样本输入）
        crystal_atom_fea = crystal_features['atom_fea'].to('cpu')
        crystal_nbr_fea = crystal_features['nbr_fea'].to('cpu')
        crystal_nbr_idx = crystal_features['nbr_fea_idx'].to('cpu')
        crystal_atom_idx = [torch.arange(crystal_features['num_atoms']).to('cpu')]
        
        molecule_atom_fea = molecule_features['atom_fea'].to('cpu')
        molecule_nbr_fea = molecule_features['nbr_fea'].to('cpu')
        molecule_nbr_idx = molecule_features['nbr_fea_idx'].to('cpu')
        molecule_atom_idx = [torch.arange(molecule_features['num_atoms']).to('cpu')]
        
        surface_features = torch.tensor([[miller_indices[0], miller_indices[1], miller_indices[2]]], 
                                       dtype=torch.float32).to('cpu')
        
        # 预测
        with torch.no_grad():
            prediction = model(
                crystal_atom_fea=crystal_atom_fea,
                crystal_nbr_fea=crystal_nbr_fea,
                crystal_nbr_idx=crystal_nbr_idx,
                crystal_atom_idx=crystal_atom_idx,
                molecule_atom_fea=molecule_atom_fea,
                molecule_nbr_fea=molecule_nbr_fea,
                molecule_nbr_idx=molecule_nbr_idx,
                molecule_atom_idx=molecule_atom_idx,
                surface_features=surface_features
            )
        
        return prediction.item()
        
    except Exception as e:
        logger.error(f"预测失败: {str(e)}")
        raise

def extract_miller_indices(crystal_filename: str) -> List[int]:
    """
    从晶体文件名中提取Miller指数
    
    参数:
    ----
    crystal_filename: str
        晶体文件名
        
    返回:
    ----
    List[int]
        Miller指数 [h, k, l]
    """
    # 示例文件名: TiO2_anatase (1 0 1).cif
    # 提取括号内的数字
    match = re.search(r'\((\d+)\s+(\d+)\s+(\d+)\)', crystal_filename)
    if match:
        h = int(match.group(1))
        k = int(match.group(2))
        l = int(match.group(3))
        return [h, k, l]
    else:
        # 如果无法从文件名提取，则返回默认值 (1, 0, 1)
        logger.warning(f"无法从文件名 {crystal_filename} 提取Miller指数，使用默认值 [1, 0, 1]")
        return [1, 0, 1]

def extract_number_from_name(filename: str) -> int:
    """
    从文件名中提取数字部分用于排序
    
    参数:
    ----
    filename: str
        文件名
        
    返回:
    ----
    int
        提取的数字，如果没有找到数字则返回0
    """
    # 查找所有数字序列并返回第一个整数
    numbers = re.findall(r'\d+', filename)
    if numbers:
        return int(numbers[0])
    else:
        # 如果没有找到数字，返回0作为默认值
        return 0


def extract_crystal_name(crystal_filename: str) -> str:
    """
    从晶体文件名中提取晶体名称
    
    参数:
    ----
    crystal_filename: str
        晶体文件名
        
    返回:
    ----
    str
        晶体名称
    """
    # 移除扩展名
    name_without_ext = os.path.splitext(crystal_filename)[0]
    # 移除Miller指数部分 (h k l)
    name_cleaned = re.sub(r'\s*\(\d+\s+\d+\s+\d+\)\s*', '', name_without_ext)
    return name_cleaned.replace(' ', '_')

def batch_predict_adsorption_energy(
    model: AdsorptionEnergyPredictor,
    crystal_cif_path: str,
    molecules_dir: str,
    atom_init_json: str,
    miller_indices: List[int] = None,
    sort_by: str = 'energy'  # 新增参数：排序方式，默认按能量排序，可选'number'按数字排序
) -> pd.DataFrame:
    """
    批量预测吸附能
    
    参数:
    ----
    model: AdsorptionEnergyPredictor
        预训练模型
    crystal_cif_path: str
        晶体CIF文件路径
    molecules_dir: str
        分子文件目录
    atom_init_json: str
        原子初始化文件路径
    miller_indices: List[int]
        Miller指数 [h, k, l]，如果为None则从晶体文件名提取
    sort_by: str
        排序方式：'energy'(按吸附能排序) 或 'number'(按分子名称中的数字排序)
        
    返回:
    ----
    pd.DataFrame
        包含预测结果的数据框
    """
    # 如果Miller指数未提供，则从晶体文件名中提取
    if miller_indices is None:
        crystal_filename = os.path.basename(crystal_cif_path)
        miller_indices = extract_miller_indices(crystal_filename)
    
    logger.info(f"使用Miller指数: ({miller_indices[0]}, {miller_indices[1]}, {miller_indices[2]})")
    
    # 提取晶体图特征
    logger.info(f"提取晶体图特征: {os.path.basename(crystal_cif_path)}")
    crystal_features = convert_cif_to_graph(crystal_cif_path, is_crystal=True, atom_init_json=atom_init_json)
    
    # 获取分子文件列表
    molecule_files = [f for f in os.listdir(molecules_dir) if f.lower().endswith('.cif')]
    logger.info(f"找到 {len(molecule_files)} 个分子文件")
    
    # 存储结果
    results = []
    
    # 使用tqdm显示进度
    for mol_file in tqdm(molecule_files, desc="预测进度"):
        try:
            mol_path = os.path.join(molecules_dir, mol_file)
            
            # 提取分子图特征
            molecule_features = convert_cif_to_graph(mol_path, is_crystal=False, atom_init_json=atom_init_json)
            
            # 预测吸附能
            adsorption_energy = predict_adsorption_energy(model, crystal_features, molecule_features, miller_indices)
            
            # 添加结果
            results.append({
                '分子文件': mol_file,
                '分子名称': os.path.splitext(mol_file)[0],
                '吸附能 (eV)': adsorption_energy,
                '晶体文件': os.path.basename(crystal_cif_path),
                '晶面': f"({miller_indices[0]}, {miller_indices[1]}, {miller_indices[2]})",
                'number': extract_number_from_name(mol_file)  # 添加数字字段用于排序
            })
            
        except Exception as e:
            logger.error(f"处理分子 {mol_file} 时出错: {str(e)}")
            # 添加错误记录
            results.append({
                '分子文件': mol_file,
                '分子名称': os.path.splitext(mol_file)[0],
                '吸附能 (eV)': np.nan,
                '晶体文件': os.path.basename(crystal_cif_path),
                '晶面': f"({miller_indices[0]}, {miller_indices[1]}, {miller_indices[2]})",
                'number': extract_number_from_name(mol_file),  # 添加数字字段用于排序
                '错误信息': str(e)
            })
    
    # 创建DataFrame
    df = pd.DataFrame(results)
    
    # 根据指定方式排序
    if sort_by == 'number':
        # 按数字排序（NaN值排在最后）
        df = df.sort_values(by='number', na_position='last').reset_index(drop=True)
    else:
        # 按吸附能排序（NaN值排在最后）
        df = df.sort_values(by='吸附能 (eV)', na_position='last').reset_index(drop=True)
    
    return df

def main():
    """主函数"""
    # 设置设备
    device = torch.device('cpu')  # 使用CPU以避免兼容性问题
    logger.info(f"使用设备: {device}")
    
    # 模型路径
    model_path = r"E:\桌面dsorption_energy_prediction_project\experiments/transfer_learning/backups/exp07_copy\transfer_learning_results\best_model.pt"
    
    # 晶体文件路径
    crystal_path = r"E:\桌面dsorption_energy_prediction_project\voc_molecules\crystals\TiO2_rutile (1 1 0).cif"
    
    # 分子文件目录
    molecules_dir = r"E:\桌面dsorption_energy_prediction_project\voc_molecules\VOCs+cif\VOCs+cif"
    
    # 原子初始化文件
    atom_init_json = r"E:\桌面dsorption_energy_prediction_project\src\adsorption_energy_prediction\features\atom_init.json"
    
    # 从晶体文件名提取晶体名称和Miller指数
    crystal_filename = os.path.basename(crystal_path)
    crystal_name = extract_crystal_name(crystal_filename)
    miller_indices = extract_miller_indices(crystal_filename)
    
    # 生成输出文件名
    output_file = f"D:\\Projects\\adsorption_energy_prediction_project\\voc_molecules\\batch_prediction_results_{crystal_name}_({miller_indices[0]}{miller_indices[1]}{miller_indices[2]}).xlsx"
    
    # 加载模型
    logger.info("正在加载模型...")
    model, model_config = load_model(model_path)
    
    # 执行批量预测 - 修改为按number排序
    logger.info("开始批量预测...")
    df_results = batch_predict_adsorption_energy(
        model=model,
        crystal_cif_path=crystal_path,
        molecules_dir=molecules_dir,
        atom_init_json=atom_init_json,
        miller_indices=miller_indices,  # 使用从文件名提取的Miller指数
        sort_by='number'  # 按数字排序
    )
    
    # 保存结果到Excel文件
    logger.info(f"保存结果到 {output_file}...")
    df_results.to_excel(output_file, index=False, engine='openpyxl')
    
    # 输出统计信息
    logger.info("预测完成!")
    logger.info(f"总预测数: {len(df_results)}")
    logger.info(f"成功预测数: {len(df_results.dropna(subset=['吸附能 (eV)']))}")
    logger.info(f"失败预测数: {len(df_results[df_results['吸附能 (eV)'].isna()])}")
    
    # 显示前几个结果（按数字排序）
    successful_results = df_results.dropna(subset=['吸附能 (eV)'])
    if len(successful_results) > 0:
        print("\n前10个预测结果 (按数字排序):")
        print(successful_results[['分子名称', 'number', '吸附能 (eV)']].head(10).to_string(index=False))
    
    return df_results

if __name__ == "__main__":
    results = main()