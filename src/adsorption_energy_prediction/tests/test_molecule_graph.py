"""
分子图转换功能测试脚本

测试分子CIF文件转换为图结构的功能，包括：
1. 单个分子文件转换测试
2. 批量分子文件处理测试
3. 验证输出数据格式和维度
"""

import os
import sys
import torch

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from Morgan指纹Shap分析.features import MoleculeGraphConverter, create_molecule_graph_dataset


def test_single_molecule():
    """
    测试单个分子CIF文件转换
    """
    print("=" * 50)
    print("测试单个分子CIF文件转换")
    print("=" * 50)
    
    # 分子CIF文件路径
    molecule_cif = "data/molecules/ads_000_starO.cif"
    atom_init_file = "src/adsorption_energy_prediction/features/atom_init.json"
    
    # 创建分子图转换器
    converter = MoleculeGraphConverter(
        atom_init_file=atom_init_file,
        max_num_nbr=12,
        radius=3.0,  # 分子使用较小的半径
        dmin=0.0,
        step=0.2
    )
    
    try:
        # 转换为图结构
        atom_fea, nbr_fea, nbr_fea_idx, num_atoms = converter.cif_to_graph(molecule_cif)
        
        print(f"分子文件: {molecule_cif}")
        print(f"原子数量: {num_atoms}")
        print(f"原子特征形状: {atom_fea.shape}")
        print(f"邻居特征形状: {nbr_fea.shape}")
        print(f"邻居索引形状: {nbr_fea_idx.shape}")
        
        # 验证数据类型
        assert isinstance(atom_fea, torch.Tensor), "原子特征应该是PyTorch张量"
        assert isinstance(nbr_fea, torch.Tensor), "邻居特征应该是PyTorch张量"
        assert isinstance(nbr_fea_idx, torch.LongTensor), "邻居索引应该是LongTensor"
        
        # 验证维度
        assert atom_fea.dim() == 2, "原子特征应该是2维张量"
        assert nbr_fea.dim() == 3, "邻居特征应该是3维张量"
        assert nbr_fea_idx.dim() == 2, "邻居索引应该是2维张量"
        
        # 验证形状一致性
        assert atom_fea.shape[0] == num_atoms, "原子特征第一维应该等于原子数量"
        assert nbr_fea.shape[0] == num_atoms, "邻居特征第一维应该等于原子数量"
        assert nbr_fea_idx.shape[0] == num_atoms, "邻居索引第一维应该等于原子数量"
        assert nbr_fea.shape[1] == 12, "邻居特征第二维应该等于最大邻居数"
        assert nbr_fea_idx.shape[1] == 12, "邻居索引第二维应该等于最大邻居数"
        
        print("✓ 单个分子转换测试通过")
        return True
        
    except Exception as e:
        print(f"✗ 测试失败: {str(e)}")
        return False


def test_multiple_molecules():
    """
    测试多个分子CIF文件转换
    """
    print("\n" + "=" * 50)
    print("测试多个分子CIF文件转换")
    print("=" * 50)
    
    # 分子目录和输出目录
    molecule_dir = "data/molecules"
    output_dir = "test_output/molecule_graphs"
    atom_init_file = "src/adsorption_energy_prediction/features/atom_init.json"
    
    # 测试几个不同的分子
    test_molecules = [
        "ads_000_starO.cif",      # 单原子分子
        "ads_002_starOH.cif",     # 双原子分子
        "ads_015_starCH4.cif",    # 甲烷分子
        "ads_085_starOOH.cif"     # 较大的分子
    ]
    
    # 创建分子图转换器
    converter = MoleculeGraphConverter(
        atom_init_file=atom_init_file,
        max_num_nbr=12,
        radius=3.0,
        dmin=0.0,
        step=0.2
    )
    
    success_count = 0
    
    for molecule_file in test_molecules:
        molecule_path = os.path.join(molecule_dir, molecule_file)
        
        if not os.path.exists(molecule_path):
            print(f"分子文件不存在: {molecule_path}")
            continue
            
        try:
            print(f"\n处理分子: {molecule_file}")
            
            # 转换为图结构
            atom_fea, nbr_fea, nbr_fea_idx, num_atoms = converter.cif_to_graph(molecule_path)
            
            print(f"  原子数量: {num_atoms}")
            print(f"  原子特征形状: {atom_fea.shape}")
            print(f"  邻居特征形状: {nbr_fea.shape}")
            print(f"  邻居索引形状: {nbr_fea_idx.shape}")
            
            # 验证数据合理性
            assert atom_fea.shape[0] == num_atoms
            assert nbr_fea.shape[0] == num_atoms
            assert nbr_fea_idx.shape[0] == num_atoms
            
            success_count += 1
            print(f"  ✓ 成功")
            
        except Exception as e:
            print(f"  ✗ 失败: {str(e)}")
    
    print(f"\n成功处理 {success_count}/{len(test_molecules)} 个分子")
    return success_count == len(test_molecules)


def test_batch_processing():
    """
    测试批量分子处理
    """
    print("\n" + "=" * 50)
    print("测试批量分子处理")
    print("=" * 50)
    
    # 分子目录和输出目录
    molecule_dir = "data/molecules"
    output_dir = "test_output/molecule_graphs"
    atom_init_file = "src/adsorption_energy_prediction/features/atom_init.json"
    
    try:
        # 使用便捷函数批量处理
        molecule_graphs = create_molecule_graph_dataset(
            cif_dir=molecule_dir,
            atom_init_file=atom_init_file,
            output_dir=output_dir,
            max_num_nbr=12,
            radius=3.0,
            dmin=0.0,
            step=0.2
        )
        
        print(f"成功处理 {len(molecule_graphs)} 个分子文件")
        
        # 验证输出文件
        if os.path.exists(output_dir):
            output_files = [f for f in os.listdir(output_dir) if f.endswith('.pt')]
            print(f"输出目录中的文件数量: {len(output_files)}")
            
            # 验证几个输出文件
            for i, pt_file in enumerate(output_files[:3]):  # 测试前3个文件
                pt_path = os.path.join(output_dir, pt_file)
                data = torch.load(pt_path)
                
                print(f"\n验证文件 {pt_file}:")
                print(f"  原子特征形状: {data['atom_fea'].shape}")
                print(f"  邻居特征形状: {data['nbr_fea'].shape}")
                print(f"  邻居索引形状: {data['nbr_fea_idx'].shape}")
                print(f"  原子数量: {data['num_atoms']}")
                
                # 验证数据一致性
                assert data['atom_fea'].shape[0] == data['num_atoms']
                assert data['nbr_fea'].shape[0] == data['num_atoms']
                assert data['nbr_fea_idx'].shape[0] == data['num_atoms']
        
        print("\n✓ 批量处理测试通过")
        return True
        
    except Exception as e:
        print(f"✗ 批量处理测试失败: {str(e)}")
        return False


def main():
    """
    运行所有测试
    """
    print("开始分子图转换功能测试...")
    
    # 创建输出目录
    os.makedirs("test_output/molecule_graphs", exist_ok=True)
    
    # 运行测试
    test1_passed = test_single_molecule()
    test2_passed = test_multiple_molecules()
    test3_passed = test_batch_processing()
    
    # 总结结果
    print("\n" + "=" * 50)
    print("测试结果总结")
    print("=" * 50)
    print(f"单个分子转换测试: {'✓ 通过' if test1_passed else '✗ 失败'}")
    print(f"多个分子转换测试: {'✓ 通过' if test2_passed else '✗ 失败'}")
    print(f"批量处理测试: {'✓ 通过' if test3_passed else '✗ 失败'}")
    
    all_passed = test1_passed and test2_passed and test3_passed
    print(f"\n总体结果: {'✓ 所有测试通过' if all_passed else '✗ 部分测试失败'}")
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)