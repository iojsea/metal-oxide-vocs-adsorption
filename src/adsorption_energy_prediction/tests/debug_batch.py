#!/usr/bin/env python3
"""
调试批次数据合并过程中的维度问题
"""

import torch
from Morgan指纹Shap分析.data.dataset import AdsorptionDataModule

def debug_batch_collate():
    """调试批次合并过程"""
    print("=== 调试批次合并过程 ===")
    
    # 创建数据模块
    data_module = AdsorptionDataModule(
        data_file='small_adsorption_data.json',
        crystal_graph_dir='data/crystal_graphs',
        molecule_graph_dir='data/molecule_graphs',
        batch_size=4,  # 使用与错误相同的批次大小
        num_workers=0
    )
    
    # 设置数据
    data_module.setup()
    
    # 获取训练加载器
    train_loader = data_module.train_dataloader()
    
    print("数据模块设置完成")
    print(f"训练集大小: {len(data_module.train_dataset)}")
    
    # 获取第一个批次
    for batch_idx, (batch_features, batch_labels) in enumerate(train_loader):
        print(f"\n批次 {batch_idx}:")
        print(f"标签形状: {batch_labels.shape}")
        print(f"标签值: {batch_labels}")
        
        # 检查晶体特征
        crystal_atom_fea = batch_features['crystal_atom_fea']
        crystal_nbr_fea = batch_features['crystal_nbr_fea']
        crystal_nbr_fea_idx = batch_features['crystal_nbr_fea_idx']
        crystal_atom_idx = batch_features['crystal_atom_idx']
        
        print(f"晶体原子特征形状: {crystal_atom_fea.shape}")
        print(f"晶体邻居特征形状: {crystal_nbr_fea.shape}")
        print(f"晶体邻居索引形状: {crystal_nbr_fea_idx.shape}")
        print(f"晶体原子索引长度: {len(crystal_atom_idx)}")
        
        # 检查分子特征
        molecule_atom_fea = batch_features['molecule_atom_fea']
        molecule_nbr_fea = batch_features['molecule_nbr_fea']
        molecule_nbr_fea_idx = batch_features['molecule_nbr_fea_idx']
        molecule_atom_idx = batch_features['molecule_atom_idx']
        
        print(f"分子原子特征形状: {molecule_atom_fea.shape}")
        print(f"分子邻居特征形状: {molecule_nbr_fea.shape}")
        print(f"分子邻居索引形状: {molecule_nbr_fea_idx.shape}")
        print(f"分子原子索引长度: {len(molecule_atom_idx)}")
        
        # 检查表面特征
        surface_features = batch_features['surface_features']
        print(f"表面特征形状: {surface_features.shape}")
        
        # 检查索引范围是否正确
        print(f"\n索引范围检查:")
        print(f"晶体邻居索引最大值: {crystal_nbr_fea_idx.max()}")
        print(f"晶体原子特征原子数: {crystal_atom_fea.shape[0]}")
        print(f"晶体邻居索引是否越界: {crystal_nbr_fea_idx.max() >= crystal_atom_fea.shape[0]}")
        
        print(f"分子邻居索引最大值: {molecule_nbr_fea_idx.max()}")
        print(f"分子原子特征原子数: {molecule_atom_fea.shape[0]}")
        print(f"分子邻居索引是否越界: {molecule_nbr_fea_idx.max() >= molecule_atom_fea.shape[0]}")
        
        if batch_idx >= 2:  # 只检查前3个批次
            break

def debug_single_sample():
    """调试单个样本"""
    print("\n\n=== 调试单个样本 ===")
    
    from Morgan指纹Shap分析.data.dataset import AdsorptionDataset
    
    dataset = AdsorptionDataset(
        data_file='small_adsorption_data.json',
        crystal_graph_dir='data/crystal_graphs',
        molecule_graph_dir='data/molecule_graphs'
    )
    
    print(f"数据集大小: {len(dataset)}")
    
    # 检查前几个样本
    for i in range(min(3, len(dataset))):
        print(f"\n样本 {i}:")
        features, label = dataset[i]
        
        print(f"标签: {label}")
        print(f"晶体原子特征: {features['crystal_atom_fea'].shape}")
        print(f"晶体邻居特征: {features['crystal_nbr_fea'].shape}")
        print(f"晶体邻居索引: {features['crystal_nbr_fea_idx'].shape}")
        print(f"晶体邻居索引最大值: {features['crystal_nbr_fea_idx'].max()}")
        print(f"晶体原子数: {features['crystal_atom_fea'].shape[0]}")
        print(f"索引是否越界: {features['crystal_nbr_fea_idx'].max() >= features['crystal_atom_fea'].shape[0]}")

if __name__ == "__main__":
    debug_single_sample()
    debug_batch_collate()