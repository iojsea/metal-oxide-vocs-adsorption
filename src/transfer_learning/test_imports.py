#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试迁移学习脚本的导入功能
"""

import os
import sys

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    # 测试导入关键组件
    from Morgan指纹Shap分析.training.trainer import create_trainer
    from Morgan指纹Shap分析.data.dataset import AdsorptionDataset, AdsorptionDataModule
    from Morgan指纹Shap分析.models.adsorption_model import AdsorptionEnergyPredictor
    
    print("✅ 所有关键组件导入成功！")
    
    # 测试配置加载
    import json
    with open('config.json', 'r') as f:
        config = json.load(f)
    print("✅ 配置文件加载成功！")
    print(f"配置内容: {json.dumps(config, indent=2, ensure_ascii=False)[:1000]}...")
    
    # 测试模型创建
    model = AdsorptionEnergyPredictor(
        atom_fea_len=config['model']['atom_fea_len'],
        crystal_nbr_fea_len=config['model']['crystal_nbr_fea_len'],
        molecule_nbr_fea_len=config['model']['molecule_nbr_fea_len'],
        crystal_conv_num=config['model']['crystal_conv_num'],
        molecule_conv_num=config['model']['molecule_conv_num'],
        fusion_hidden_dim=config['model']['fusion_hidden_dim'],
        fusion_num_layers=config['model']['fusion_num_layers']
    )
    print("✅ 模型创建成功！")
    
    print("\n🎉 所有测试通过！迁移学习脚本已准备就绪。")
    
except Exception as e:
    print(f"❌ 测试失败: {str(e)}")
    import traceback
    traceback.print_exc()
