"""
测试晶体CIF文件转图结构的功能
"""

import os
import sys
import torch

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from Morgan指纹Shap分析.features import CrystalGraphConverter


def test_crystal_graph_conversion():
    """
    测试晶体图转换功能
    """
    print("=" * 60)
    print("测试晶体CIF文件转图结构功能")
    print("=" * 60)
    
    # 设置路径
    atom_init_file = "E:\桌面dsorption_energy_prediction_project/src/adsorption_energy_prediction/features/atom_init.json"
    crystal_dir = "E:\桌面dsorption_energy_prediction_project/data/crystals"
    
    # 检查文件是否存在
    if not os.path.exists(atom_init_file):
        print(f"错误: 原子初始化文件不存在: {atom_init_file}")
        return
    
    if not os.path.exists(crystal_dir):
        print(f"错误: 晶体目录不存在: {crystal_dir}")
        return
    
    # 创建转换器
    print("创建晶体图转换器...")
    converter = CrystalGraphConverter(
        atom_init_file=atom_init_file,
        max_num_nbr=12,
        radius=8.0,
        dmin=0.0,
        step=0.2
    )
    
    # 获取一些CIF文件进行测试
    cif_files = [f for f in os.listdir(crystal_dir) if f.endswith('.cif')]
    
    if not cif_files:
        print("错误: 未找到CIF文件")
        return
    
    print(f"找到 {len(cif_files)} 个CIF文件")
    
    # 测试前5个文件
    test_files = cif_files[:5]
    
    for i, cif_file in enumerate(test_files):
        print(f"\n测试文件 {i+1}: {cif_file}")
        
        cif_path = os.path.join(crystal_dir, cif_file)
        
        try:
            # 转换CIF到图结构
            atom_fea, nbr_fea, nbr_fea_idx, num_atoms = converter.cif_to_graph(cif_path)
            
            print(f"  原子数量: {num_atoms}")
            print(f"  原子特征形状: {atom_fea.shape}")
            print(f"  邻居特征形状: {nbr_fea.shape}")
            print(f"  邻居索引形状: {nbr_fea_idx.shape}")
            
            # 验证数据类型
            assert isinstance(atom_fea, torch.Tensor), "原子特征应该是torch.Tensor"
            assert isinstance(nbr_fea, torch.Tensor), "邻居特征应该是torch.Tensor"
            assert isinstance(nbr_fea_idx, torch.LongTensor), "邻居索引应该是torch.LongTensor"
            
            # 验证形状
            n_atoms, atom_fea_len = atom_fea.shape
            _, max_nbr, nbr_fea_len = nbr_fea.shape
            
            assert nbr_fea.shape[0] == n_atoms, "邻居特征的原子数量应与原子特征一致"
            assert nbr_fea_idx.shape[0] == n_atoms, "邻居索引的原子数量应与原子特征一致"
            assert nbr_fea.shape[1] == converter.max_num_nbr, "邻居数量应与max_num_nbr一致"
            assert nbr_fea_idx.shape[1] == converter.max_num_nbr, "邻居索引数量应与max_num_nbr一致"
            
            print(f"  原子特征维度: {atom_fea_len}")
            print(f"  邻居特征维度: {nbr_fea_len}")
            print(f"  最大邻居数: {converter.max_num_nbr}")
            
            print("  ✓ 测试通过")
            
        except Exception as e:
            print(f"  ✗ 测试失败: {str(e)}")
            continue
    
    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)


def test_batch_processing():
    """
    测试批量处理功能
    """
    print("\n" + "=" * 60)
    print("测试批量处理功能")
    print("=" * 60)
    
    # 设置路径
    atom_init_file = "E:\桌面dsorption_energy_prediction_project/src/adsorption_energy_prediction/features/atom_init.json"
    crystal_dir = "E:\桌面dsorption_energy_prediction_project/data/crystals"
    output_dir = "E:\桌面dsorption_energy_prediction_project/test_output/crystal_graphs"
    
    try:
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 批量处理
        from Morgan指纹Shap分析.features import create_crystal_graph_dataset
        
        crystal_graphs = create_crystal_graph_dataset(
            cif_dir=crystal_dir,
            atom_init_file=atom_init_file,
            output_dir=output_dir,
            max_num_nbr=12,
            radius=8.0,
            dmin=0.0,
            step=0.2
        )
        
        print(f"成功处理 {len(crystal_graphs)} 个晶体文件")
        print(f"图数据已保存到: {output_dir}")
        
        # 验证保存的文件
        saved_files = [f for f in os.listdir(output_dir) if f.endswith('.pt')]
        print(f"保存的文件数量: {len(saved_files)}")
        
        if saved_files:
            # 加载一个文件进行验证
            test_file = os.path.join(output_dir, saved_files[0])
            data = torch.load(test_file)
            
            print(f"测试加载文件: {saved_files[0]}")
            print(f"包含的键: {list(data.keys())}")
            print(f"原子特征形状: {data['atom_fea'].shape}")
            print(f"邻居特征形状: {data['nbr_fea'].shape}")
            print(f"邻居索引形状: {data['nbr_fea_idx'].shape}")
            
        print("✓ 批量处理测试通过")
        
    except Exception as e:
        print(f"✗ 批量处理测试失败: {str(e)}")


if __name__ == "__main__":
    # 运行测试
    test_crystal_graph_conversion()
    test_batch_processing()