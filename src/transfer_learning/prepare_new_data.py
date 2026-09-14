#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
新数据准备脚本

该脚本用于准备新的吸附能预测数据集，将晶体和分子CIF文件转换为图数据和JSON数据集格式。
"""

import os
import sys
import json
import logging
import argparse
import torch
import pandas as pd
from typing import Dict, List, Tuple
from datetime import datetime

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from Morgan指纹Shap分析.features.crystal_graph import create_crystal_graph_dataset
from Morgan指纹Shap分析.features.molecule_graph import create_molecule_graph_dataset

# 设置日志配置
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('prepare_new_data.log', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """
    解析命令行参数
    
    返回:
        argparse.Namespace: 解析后的参数
    """
    parser = argparse.ArgumentParser(description='新数据准备参数配置')
    parser.add_argument('--crystals-dir', type=str, required=True,
                        help='晶体CIF文件目录')
    parser.add_argument('--molecules-dir', type=str, required=True,
                        help='分子CIF文件目录')
    parser.add_argument('--output-dir', type=str, default='new_dataset',
                        help='输出目录')
    parser.add_argument('--atom-init', type=str, default='d:\\Projects\\adsorption_energy_prediction_project\\src\adsorption_energy_prediction\\features\\atom_init.json',
                        help='原子特征初始化JSON文件路径')
    parser.add_argument('--cutoff', type=float, default=8.0,
                        help='邻居原子的截止距离')
    parser.add_argument('--max-num-nbr', type=int, default=12,
                        help='最大邻居原子数')
    parser.add_argument('--data-json', type=str, default='adsorption_data.json',
                        help='输出的数据集JSON文件名')
    parser.add_argument('--excel-data', type=str, default='d:\\Projects\\adsorption_energy_prediction_project\\experiments/transfer_learning/exp01_alloy_vocs_from_oc22\\VOCs吸附数据库1202.xlsx',
                        help='包含实际吸附能数据的Excel文件路径')
    
    return parser.parse_args()


def generate_crystal_graphs(crystals_dir: str, output_dir: str, atom_init_json: str, 
                            cutoff: float, max_num_nbr: int) -> List[str]:
    """
    生成晶体图数据
    
    参数:
        crystals_dir: 晶体CIF文件目录
        output_dir: 输出目录
        atom_init_json: 原子特征初始化JSON文件路径
        cutoff: 邻居原子的截止距离
        max_num_nbr: 最大邻居原子数
    
    返回:
        List[str]: 生成的晶体图数据文件路径列表
    """
    logger.info(f"生成晶体图数据，目录: {crystals_dir}")
    
    # 创建晶体图输出目录
    crystal_graphs_dir = os.path.join(output_dir, 'crystal_graphs')
    os.makedirs(crystal_graphs_dir, exist_ok=True)
    
    # 生成晶体图数据集
    crystal_files = create_crystal_graph_dataset(
        cif_dir=crystals_dir,
        output_dir=crystal_graphs_dir,
        atom_init_file=atom_init_json,
        radius=cutoff,
        max_num_nbr=max_num_nbr
    )
    
    logger.info(f"生成了 {len(crystal_files)} 个晶体图数据文件")
    return crystal_files


def generate_molecule_graphs(molecules_dir: str, output_dir: str, atom_init_json: str, 
                             cutoff: float, max_num_nbr: int) -> List[str]:
    """
    生成分子图数据
    
    参数:
        molecules_dir: 分子CIF文件目录
        output_dir: 输出目录
        atom_init_json: 原子特征初始化JSON文件路径
        cutoff: 邻居原子的截止距离
        max_num_nbr: 最大邻居原子数
    
    返回:
        List[str]: 生成的分子图数据文件路径列表
    """
    logger.info(f"生成分子图数据，目录: {molecules_dir}")
    
    # 创建分子图输出目录
    molecule_graphs_dir = os.path.join(output_dir, 'molecule_graphs')
    os.makedirs(molecule_graphs_dir, exist_ok=True)
    
    # 生成分子图数据集
    molecule_files = create_molecule_graph_dataset(
        cif_dir=molecules_dir,
        output_dir=molecule_graphs_dir,
        atom_init_file=atom_init_json,
        radius=cutoff,
        max_num_nbr=max_num_nbr
    )
    
    logger.info(f"生成了 {len(molecule_files)} 个分子图数据文件")
    return molecule_files


def load_adsorption_energies(excel_path: str) -> Dict[str, float]:
    """
    从Excel文件加载实际吸附能值
    
    参数:
        excel_path: Excel文件路径
    
    返回:
        Dict[str, float]: 晶体-分子对到吸附能的映射字典，键格式为"crystal_num-molecule_num"
    """
    logger.info(f"从Excel文件加载吸附能数据: {excel_path}")
    
    # 读取Excel文件中的吸附能工作表
    df = pd.read_excel(excel_path, sheet_name='吸附能')
    
    # 创建映射字典
    energy_map = {}
    
    for _, row in df.iterrows():
        # 解析序号列，格式为"crystal_num-molecule_num"
        idx = str(row['序号'])
        if '-' in idx:
            try:
                crystal_num, molecule_num = idx.split('-')
                # 从分子文件名中提取数字部分（去掉前缀）
                # 例如："6-CH3NH2" -> "6"
                if molecule_num.startswith('mp-'):
                    molecule_num = molecule_num[3:]
                key = f"{crystal_num}-{molecule_num}"
                energy_map[key] = float(row['吸附能'])
            except (ValueError, TypeError):
                continue
    
    logger.info(f"加载了 {len(energy_map)} 个吸附能数据点")
    return energy_map

def create_adsorption_data_json(crystal_files: List[str], molecule_files: List[str], 
                                output_dir: str, json_filename: str, excel_data: str) -> str:
    """
    创建吸附能预测数据集JSON文件
    
    参数:
        crystal_files: 晶体图数据文件路径列表
        molecule_files: 分子图数据文件路径列表
        output_dir: 输出目录
        json_filename: JSON文件名
        excel_data: 包含实际吸附能数据的Excel文件路径
    
    返回:
        str: 创建的JSON文件路径
    """
    logger.info("创建吸附能预测数据集JSON文件")
    
    # 加载实际吸附能数据
    energy_map = load_adsorption_energies(excel_data)
    
    # 创建数据列表
    data_list = []
    
    # 创建晶体文件映射，键为晶体编号，值为文件路径
    crystal_map = {}
    for crystal_file in crystal_files:
        crystal_name = os.path.basename(crystal_file).replace('.pt', '')
        crystal_map[crystal_name] = crystal_file
    
    # 创建分子文件映射，键为分子编号，值为文件路径和完整名称
    molecule_map = {}
    for molecule_file in molecule_files:
        molecule_full_name = os.path.basename(molecule_file).replace('.pt', '')
        # 提取分子编号
        molecule_num = molecule_full_name
        if '-' in molecule_num:
            molecule_num = molecule_num.split('-')[0]
        molecule_map[molecule_num] = {
            'path': molecule_file,
            'full_name': molecule_full_name
        }
    
    # 只为Excel中存在的晶体-分子对创建数据条目
    for key, energy in energy_map.items():
        try:
            # 解析键格式: "crystal_num-molecule_num"
            crystal_num, molecule_num = key.split('-')
            
            # 检查晶体和分子是否存在于映射中
            if crystal_num in crystal_map and molecule_num in molecule_map:
                # 获取对应的文件路径和名称
                crystal_file = crystal_map[crystal_num]
                molecule_file = molecule_map[molecule_num]['path']
                molecule_full_name = molecule_map[molecule_num]['full_name']
                
                # 创建数据条目
                data_entry = {
                    "crystal": os.path.abspath(crystal_file),
                    "molecule": os.path.abspath(molecule_file),
                    "crystal_name": crystal_num,
                    "molecule_name": molecule_full_name,
                    "adsorption_energy": energy,
                    "miller_h": "1",  # 根据实际情况设置密勒指数
                    "miller_k": "1",
                    "miller_l": "1"
                }
                
                data_list.append(data_entry)
        except (ValueError, KeyError):
            # 如果键格式错误或找不到对应的晶体/分子，跳过
            continue
    
    # 创建JSON数据
    json_data = {
        "metadata": {
            "num_samples": len(data_list),
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "description": "Adsorption energy prediction dataset"
        },
        "data": data_list
    }
    
    # 保存JSON文件
    json_path = os.path.join(output_dir, json_filename)
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, indent=4, ensure_ascii=False)
    
    logger.info(f"数据集JSON文件已创建: {json_path}")
    logger.info(f"包含 {len(data_list)} 个样本")
    
    return json_path


def main():
    """
    主函数
    """
    # 解析参数
    args = parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 生成晶体图数据
    crystal_files = generate_crystal_graphs(
        crystals_dir=args.crystals_dir,
        output_dir=args.output_dir,
        atom_init_json=args.atom_init,
        cutoff=args.cutoff,
        max_num_nbr=args.max_num_nbr
    )
    
    # 生成分子图数据
    molecule_files = generate_molecule_graphs(
        molecules_dir=args.molecules_dir,
        output_dir=args.output_dir,
        atom_init_json=args.atom_init,
        cutoff=args.cutoff,
        max_num_nbr=args.max_num_nbr
    )
    
    # 创建吸附能数据集JSON文件
    create_adsorption_data_json(
        crystal_files=crystal_files,
        molecule_files=molecule_files,
        output_dir=args.output_dir,
        json_filename=args.data_json,
        excel_data=args.excel_data
    )
    
    logger.info("新数据准备完成")
    logger.info(f"输出目录: {args.output_dir}")


if __name__ == "__main__":
    main()