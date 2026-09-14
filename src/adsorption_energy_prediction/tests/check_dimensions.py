#!/usr/bin/env python3
"""
检查预处理的图数据文件维度
"""

import torch
import os
import glob

def check_graph_dimensions():
    # 查找预处理的图数据文件
    crystal_graph_files = glob.glob('data/crystal_graphs/*.pt')
    molecule_graph_files = glob.glob('data/molecule_graphs/*.pt')
    
    print(f'找到晶体图文件: {len(crystal_graph_files)} 个')
    print(f'找到分子图文件: {len(molecule_graph_files)} 个')
    
    if crystal_graph_files:
        # 加载一个晶体图数据文件
        data = torch.load(crystal_graph_files[0])
        print(f'晶体数据键: {list(data.keys())}')
        if "nbr_fea" in data:
            nbr_fea = data["nbr_fea"]
            print(f'邻居特征形状: {nbr_fea.shape}')
            print(f'邻居特征维度: {nbr_fea.shape[-1]}')
        
    if molecule_graph_files:
        # 加载一个分子图数据文件
        data = torch.load(molecule_graph_files[0])
        print(f'分子数据键: {list(data.keys())}')
        if "nbr_fea" in data:
            nbr_fea = data["nbr_fea"]
            print(f'邻居特征形状: {nbr_fea.shape}')
            print(f'邻居特征维度: {nbr_fea.shape[-1]}')

if __name__ == "__main__":
    check_graph_dimensions()