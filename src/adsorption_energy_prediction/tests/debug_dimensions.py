#!/usr/bin/env python3
"""
详细调试矩阵维度不匹配问题
"""

import torch
import json
import os
import glob
import sys
sys.path.append('..')
from models.adsorption_model import CrystalGraphConvLayer
from data.dataset import AdsorptionDataset

def debug_model_dimensions():
    """调试模型维度问题"""
    print("=== 开始调试模型维度问题 ===")
    
    # 1. 检查预处理的图数据
    print("\n1. 检查预处理的图数据文件...")
    crystal_files = glob.glob('data/crystal_graphs/*.pt')
    molecule_files = glob.glob('data/molecule_graphs/*.pt')
    
    if crystal_files:
        data = torch.load(crystal_files[0])
        print(f"晶体图数据键: {list(data.keys())}")
        if 'nbr_fea' in data:
            print(f"晶体邻居特征形状: {data['nbr_fea'].shape}")
            print(f"晶体邻居特征维度: {data['nbr_fea'].shape[-1]}")
    
    if molecule_files:
        data = torch.load(molecule_files[0])
        print(f"分子图数据键: {list(data.keys())}")
        if 'nbr_fea' in data:
            print(f"分子邻居特征形状: {data['nbr_fea'].shape}")
            print(f"分子邻居特征维度: {data['nbr_fea'].shape[-1]}")
    
    # 2. 创建测试模型层
    print("\n2. 测试CrystalGraphConvLayer维度...")
    atom_fea_len = 64
    nbr_fea_len = 41  # 预期的邻居特征维度
    
    layer = CrystalGraphConvLayer(atom_fea_len, nbr_fea_len)
    print(f"模型层配置: atom_fea_len={atom_fea_len}, nbr_fea_len={nbr_fea_len}")
    print(f"fc_full层输入维度: {layer.fc_full.in_features}")
    print(f"fc_full层输出维度: {layer.fc_full.out_features}")
    
    # 3. 模拟前向传播测试
    print("\n3. 模拟前向传播测试...")
    try:
        # 创建模拟数据
        batch_size = 4
        num_atoms = 10
        max_nbr = 12
        
        atom_fea = torch.randn(num_atoms, atom_fea_len)
        nbr_fea = torch.randn(num_atoms, max_nbr, nbr_fea_len)  # 使用预期的41维
        nbr_idx = torch.randint(0, num_atoms, (num_atoms, max_nbr))
        
        print(f"输入数据形状:")
        print(f"  atom_fea: {atom_fea.shape}")
        print(f"  nbr_fea: {nbr_fea.shape}")
        print(f"  nbr_idx: {nbr_idx.shape}")
        
        # 执行前向传播
        output = layer(atom_fea, nbr_fea, nbr_idx)
        print(f"输出形状: {output.shape}")
        print("✓ 前向传播成功")
        
    except Exception as e:
        print(f"✗ 前向传播失败: {str(e)}")
        
        # 4. 详细分析维度
        print("\n4. 详细分析维度...")
        
        # 重新创建数据但不执行前向传播，而是手动检查每一步
        atom_fea = torch.randn(num_atoms, atom_fea_len)
        nbr_fea = torch.randn(num_atoms, max_nbr, nbr_fea_len)
        nbr_idx = torch.randint(0, num_atoms, (num_atoms, max_nbr))
        
        print(f"原始输入:")
        print(f"  atom_fea: {atom_fea.shape}")
        print(f"  nbr_fea: {nbr_fea.shape}")
        print(f"  nbr_idx: {nbr_idx.shape}")
        
        # 手动执行forward步骤来定位问题
        # 第一步：扩展原子特征
        atom_fea_expanded = atom_fea.unsqueeze(1).expand(-1, max_nbr, -1)
        print(f"atom_fea_expanded: {atom_fea_expanded.shape}")
        
        # 第二步：重新排列邻居特征
        atom_nbr_fea = atom_fea[nbr_idx.view(-1)].view(num_atoms, max_nbr, -1)
        print(f"atom_nbr_fea: {atom_nbr_fea.shape}")
        
        # 第三步：连接特征
        total_fea = torch.cat([atom_fea_expanded, atom_nbr_fea, nbr_fea], dim=-1)
        print(f"total_fea (连接后): {total_fea.shape}")
        print(f"total_fea最后一维: {total_fea.shape[-1]}")
        
        # 第四步：展平
        total_fea_flat = total_fea.view(-1, total_fea.shape[-1])
        print(f"total_fea_flat (展平后): {total_fea_flat.shape}")
        
        # 第五步：线性变换
        print(f"fc_full期望输入维度: {layer.fc_full.in_features}")
        print(f"实际输入维度: {total_fea_flat.shape[-1]}")
        
        if total_fea_flat.shape[-1] != layer.fc_full.in_features:
            print(f"✗ 维度不匹配!")
            print(f"  期望: {layer.fc_full.in_features}")
            print(f"  实际: {total_fea_flat.shape[-1]}")
            print(f"  差值: {total_fea_flat.shape[-1] - layer.fc_full.in_features}")

def debug_real_data():
    """调试真实数据"""
    print("\n\n=== 调试真实数据 ===")
    
    # 加载小数据集
    try:
        with open('small_adsorption_data.json', 'r') as f:
            data = json.load(f)
        
        print(f"数据集大小: {len(data)}")
        if len(data) > 0:
            print(f"第一个样本: {data[0]}")
            
        # 尝试加载数据集
        dataset = AdsorptionDataset(
            data_file='small_adsorption_data.json',
            crystal_graph_dir='data/crystal_graphs',
            molecule_graph_dir='data/molecule_graphs'
        )
        
        print(f"数据集长度: {len(dataset)}")
        
        if len(dataset) > 0:
            # 获取第一个样本 (features, label)
            features, label = dataset[0]
            print(f"第一个样本的键: {list(features.keys())}")
            print(f"标签: {label}")
            
            # 检查晶体数据
            if 'crystal_nbr_fea' in features:
                print(f"晶体邻居特征形状: {features['crystal_nbr_fea'].shape}")
                print(f"晶体邻居特征维度: {features['crystal_nbr_fea'].shape[-1]}")
            
            # 检查分子数据
            if 'molecule_nbr_fea' in features:
                print(f"分子邻居特征形状: {features['molecule_nbr_fea'].shape}")
                print(f"分子邻居邻居特征维度: {features['molecule_nbr_fea'].shape[-1]}")
                
    except Exception as e:
        print(f"调试真实数据失败: {str(e)}")

if __name__ == "__main__":
    debug_model_dimensions()
    debug_real_data()