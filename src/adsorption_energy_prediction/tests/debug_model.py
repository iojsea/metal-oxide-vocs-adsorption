#!/usr/bin/env python3
"""
调试模型训练过程中的维度问题
"""

import torch
import torch.nn as nn
from Morgan指纹Shap分析.data.dataset import AdsorptionDataModule
from Morgan指纹Shap分析.models.adsorption_model import AdsorptionEnergyPredictor
from Morgan指纹Shap分析.models.model_configs import get_model_config

def debug_model_forward():
    """调试模型前向传播"""
    print("=== 调试模型前向传播 ===")
    
    # 创建数据模块
    data_module = AdsorptionDataModule(
        data_file='small_adsorption_data.json',
        crystal_graph_dir='data/crystal_graphs',
        molecule_graph_dir='data/molecule_graphs',
        batch_size=2,  # 小批次便于调试
        num_workers=0
    )
    
    data_module.setup()
    train_loader = data_module.train_dataloader()
    
    # 获取模型配置
    model_config = get_model_config('base')  # 修正配置名称
    model_config.update({
        'atom_fea_len': 92,
        'nbr_fea_len': 16,
        'crystal_nbr_fea_len': 41,
        'molecule_nbr_fea_len': 41,
        'crystal_conv_num': 2,
        'molecule_conv_num': 2,
        'fusion_hidden_dim': 128,
        'fusion_num_layers': 2
    })
    
    print(f"模型配置: {model_config}")
    
    # 创建模型
    model = AdsorptionEnergyPredictor(
        atom_fea_len=model_config['atom_fea_len'],
        nbr_fea_len=model_config['nbr_fea_len'],
        crystal_nbr_fea_len=model_config['crystal_nbr_fea_len'],
        molecule_nbr_fea_len=model_config['molecule_nbr_fea_len'],
        crystal_conv_num=model_config['crystal_conv_num'],
        molecule_conv_num=model_config['molecule_conv_num'],
        fusion_hidden_dim=model_config['fusion_hidden_dim'],
        fusion_num_layers=model_config['fusion_num_layers']
    )
    
    print(f"模型结构: {model}")
    
    # 获取一个批次
    batch_features, batch_labels = next(iter(train_loader))
    
    print(f"\n批次特征:")
    for key, value in batch_features.items():
        if hasattr(value, 'shape'):
            print(f"  {key}: {value.shape}")
        else:
            print(f"  {key}: {len(value)}")
    
    print(f"批次标签: {batch_labels.shape}")
    
    # 设置模型为训练模式
    model.train()
    
    # 手动执行前向传播，逐步检查维度
    try:
        print("\n=== 逐步执行前向传播 ===")
        
        # 1. 晶体图卷积
        print("1. 晶体图卷积...")
        crystal_atom_fea = batch_features['crystal_atom_fea']
        crystal_nbr_fea = batch_features['crystal_nbr_fea']
        crystal_nbr_fea_idx = batch_features['crystal_nbr_fea_idx']
        crystal_atom_idx = batch_features['crystal_atom_idx']
        
        print(f"   晶体原子特征: {crystal_atom_fea.shape}")
        print(f"   晶体邻居特征: {crystal_nbr_fea.shape}")
        print(f"   晶体邻居索引: {crystal_nbr_fea_idx.shape}")
        
        # 调用晶体图网络
        crystal_output = model.crystal_net(
            atom_fea=crystal_atom_fea,
            nbr_fea=crystal_nbr_fea,
            nbr_idx=crystal_nbr_fea_idx,
            crystal_atom_idx=crystal_atom_idx
        )
        
        print(f"   晶体图卷积输出: {crystal_output.shape}")
        
        # 2. 分子图卷积
        print("2. 分子图卷积...")
        molecule_atom_fea = batch_features['molecule_atom_fea']
        molecule_nbr_fea = batch_features['molecule_nbr_fea']
        molecule_nbr_fea_idx = batch_features['molecule_nbr_fea_idx']
        molecule_atom_idx = batch_features['molecule_atom_idx']
        
        print(f"   分子原子特征: {molecule_atom_fea.shape}")
        print(f"   分子邻居特征: {molecule_nbr_fea.shape}")
        print(f"   分子邻居索引: {molecule_nbr_fea_idx.shape}")
        
        # 调用分子图网络
        molecule_output = model.molecule_net(
            atom_fea=molecule_atom_fea,
            nbr_fea=molecule_nbr_fea,
            nbr_idx=molecule_nbr_fea_idx,
            molecule_atom_idx=molecule_atom_idx
        )
        
        print(f"   分子图卷积输出: {molecule_output.shape}")
        
        # 3. 融合层
        print("3. 融合层...")
        surface_features = batch_features['surface_features']
        print(f"   表面特征: {surface_features.shape}")
        
        # 融合所有特征
        combined_features = torch.cat([
            crystal_output,
            molecule_output,
            surface_features
        ], dim=1)
        
        print(f"   融合特征: {combined_features.shape}")
        
        # 4. 最终预测
        print("4. 最终预测...")
        predictions = model.fusion_net(crystal_output, molecule_output, surface_features)
        print(f"   预测输出: {predictions.shape}")
        
        print("\n✅ 前向传播成功！")
        
    except Exception as e:
        print(f"\n❌ 前向传播失败: {e}")
        import traceback
        traceback.print_exc()

def debug_crystal_graph_conv():
    """专门调试晶体图卷积层"""
    print("\n\n=== 专门调试晶体图卷积层 ===")
    
    # 创建数据
    data_module = AdsorptionDataModule(
        data_file='small_adsorption_data.json',
        crystal_graph_dir='data/crystal_graphs',
        molecule_graph_dir='data/molecule_graphs',
        batch_size=1,
        num_workers=0
    )
    
    data_module.setup()
    train_loader = data_module.train_dataloader()
    batch_features, _ = next(iter(train_loader))
    
    # 获取晶体特征
    crystal_atom_fea = batch_features['crystal_atom_fea']
    crystal_nbr_fea = batch_features['crystal_nbr_fea']
    crystal_nbr_fea_idx = batch_features['crystal_nbr_fea_idx']
    crystal_atom_idx = batch_features['crystal_atom_idx']
    
    print(f"晶体原子特征: {crystal_atom_fea.shape}")
    print(f"晶体邻居特征: {crystal_nbr_fea.shape}")
    print(f"晶体邻居索引: {crystal_nbr_fea_idx.shape}")
    print(f"晶体原子索引: {len(crystal_atom_idx)}")
    
    # 创建单个图卷积层
    from Morgan指纹Shap分析.models.adsorption_model import CrystalGraphConvLayer
    
    layer = CrystalGraphConvLayer(
        atom_fea_len=92,  # 实际原子特征维度
        nbr_fea_len=16
    )
    
    print(f"\n图卷积层: {layer}")
    print(f"fc_full层: {layer.fc_full}")
    print(f"fc_full权重形状: {layer.fc_full.weight.shape}")
    
    # 测试前向传播
    try:
        output = layer(crystal_atom_fea, crystal_nbr_fea, crystal_nbr_fea_idx)
        print(f"输出形状: {output.shape}")
        print("✅ 图卷积层成功！")
    except Exception as e:
        print(f"❌ 图卷积层失败: {e}")
        
        # 手动检查维度计算
        print("\n手动检查维度计算:")
        atom_num = crystal_atom_fea.shape[0]
        nbr_num = crystal_nbr_fea.shape[1]
        atom_fea_len = crystal_atom_fea.shape[2] if len(crystal_atom_fea.shape) > 2 else crystal_atom_fea.shape[1]
        nbr_fea_len = crystal_nbr_fea.shape[2] if len(crystal_nbr_fea.shape) > 2 else crystal_nbr_fea.shape[1]
        
        print(f"原子数: {atom_num}")
        print(f"邻居数: {nbr_num}")
        print(f"原子特征维度: {atom_fea_len}")
        print(f"邻居特征维度: {nbr_fea_len}")
        
        # 模拟图卷积中的操作
        atom_fea_expanded = crystal_atom_fea.unsqueeze(1).expand(-1, nbr_num, -1)
        print(f"扩展原子特征: {atom_fea_expanded.shape}")
        
        nbr_fea_expanded = crystal_nbr_fea
        print(f"邻居特征: {nbr_fea_expanded.shape}")
        
        # 尝试拼接
        total_fea = torch.cat([atom_fea_expanded, atom_fea_expanded, nbr_fea_expanded], dim=2)
        print(f"拼接特征: {total_fea.shape}")
        
        # 重塑
        total_fea_reshaped = total_fea.view(-1, total_fea.shape[2])
        print(f"重塑特征: {total_fea_reshaped.shape}")
        
        # 检查与fc_full层的匹配
        expected_input_dim = 2 * atom_fea_len + nbr_fea_len
        actual_input_dim = total_fea_reshaped.shape[1]
        print(f"期望输入维度: {expected_input_dim}")
        print(f"实际输入维度: {actual_input_dim}")

if __name__ == "__main__":
    debug_crystal_graph_conv()
    debug_model_forward()