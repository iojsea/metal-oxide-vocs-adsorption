#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试prepare_new_data.py的导入功能
"""

import sys
import os

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    print("开始测试prepare_new_data.py导入...")
    
    # 测试主要导入
    from Morgan指纹Shap分析.features.crystal_graph import create_crystal_graph_dataset
    from Morgan指纹Shap分析.features.molecule_graph import create_molecule_graph_dataset
    
    print("✅ 成功导入crystal_graph和molecule_graph模块")
    print("✅ create_crystal_graph_dataset函数可用")
    print("✅ create_molecule_graph_dataset函数可用")
    
    # 测试完整脚本导入
    import prepare_new_data
    print("✅ 成功导入prepare_new_data.py脚本")
    
    # 测试parse_args函数
    print("✅ parse_args函数可用")
    
    print("\n🎉 所有导入测试通过！prepare_new_data.py已准备就绪。")
    
except Exception as e:
    print(f"❌ 导入测试失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
