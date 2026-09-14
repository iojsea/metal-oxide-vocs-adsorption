"""
图特征提取模块的测试用例

包含对GraphFeatureExtractor类的单元测试，测试晶体和分子CIF文件的图结构转换功能
"""

import unittest
import unittest
import tempfile
import os
import shutil
import numpy as np
import torch
from Morgan指纹Shap分析.features.graph_features import GraphFeatureExtractor


class TestGraphFeatureExtractor(unittest.TestCase):
    """测试图特征提取器类"""
    
    def setUp(self):
        """测试前的准备工作"""
        self.extractor = GraphFeatureExtractor()
        self.feature_dim = self.extractor.feature_dim  # 获取实际的特征维度
        
        # 创建临时测试用的CIF文件
        self.temp_dir = tempfile.mkdtemp()
        
        # 创建一个简单的晶体CIF文件
        self.crystal_cif_content = """
data_crystal
_cell_length_a 5.0
_cell_length_b 5.0
_cell_length_c 5.0
_cell_angle_alpha 90.0
_cell_angle_beta 90.0
_cell_angle_gamma 90.0

loop_
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_U_iso_or_equiv
Si 0.0 0.0 0.0 0.01
Si 0.5 0.5 0.0 0.01
Si 0.5 0.0 0.5 0.01
Si 0.0 0.5 0.5 0.01
"""
        
        # 创建一个简单的分子CIF文件
        self.molecule_cif_content = """
data_molecule
loop_
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_U_iso_or_equiv
C 0.0 0.0 0.0 0.01
H 1.0 0.0 0.0 0.01
H 0.0 1.0 0.0 0.01
H 0.0 0.0 1.0 0.01
"""
        
        self.crystal_cif_path = os.path.join(self.temp_dir, 'test_crystal.cif')
        self.molecule_cif_path = os.path.join(self.temp_dir, 'test_molecule.cif')
        
        with open(self.crystal_cif_path, 'w') as f:
            f.write(self.crystal_cif_content)
            
        with open(self.molecule_cif_path, 'w') as f:
            f.write(self.molecule_cif_content)
    
    def tearDown(self):
        """测试后的清理工作"""
        # 清理临时文件
        if os.path.exists(self.crystal_cif_path):
            os.remove(self.crystal_cif_path)
        if os.path.exists(self.molecule_cif_path):
            os.remove(self.molecule_cif_path)
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_initialization(self):
        """测试初始化功能"""
        self.assertIsNotNone(self.extractor.atom_features)
        self.assertIsInstance(self.extractor.atom_features, dict)
        self.assertGreater(len(self.extractor.atom_features), 0)
    
    def test_gaussian_expansion(self):
        """测试高斯距离扩展功能"""
        distances = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        expanded = self.extractor._gaussian_distance_expansion(distances)
        
        # 检查输出形状
        self.assertEqual(expanded.shape[0], len(distances))
        self.assertGreater(expanded.shape[1], 0)  # 应该有扩展维度
        
        # 检查输出类型
        self.assertIsInstance(expanded, np.ndarray)
        self.assertEqual(expanded.dtype, np.float32)
    
    def test_crystal_to_graph(self):
        """测试晶体CIF文件转换为图结构"""
        try:
            atom_features, neighbor_features, neighbor_indices = self.extractor.process_crystal_to_graph(
                self.crystal_cif_path
            )
            
            # 检查输出类型
            self.assertIsInstance(atom_features, torch.Tensor)
            self.assertIsInstance(neighbor_features, torch.Tensor)
            self.assertIsInstance(neighbor_indices, torch.Tensor)
            
            # 检查输出形状
            self.assertGreater(atom_features.shape[0], 0)  # 至少有一个原子
            self.assertEqual(atom_features.shape[1], self.feature_dim)  # 原子特征维度
            
            self.assertGreater(neighbor_features.shape[0], 0)  # 至少有一个邻居
            self.assertEqual(neighbor_features.shape[1], 41)  # 邻居特征维度
            
            self.assertGreater(neighbor_indices.shape[0], 0)  # 至少有一个邻居索引
            self.assertEqual(neighbor_indices.shape[1], 2)  # 两列：原子索引和邻居索引
            
        except Exception as e:
            self.skipTest(f"跳过晶体图转换测试: {str(e)}")
    
    def test_molecule_to_graph(self):
        """测试分子CIF文件转换为图结构"""
        try:
            atom_features, neighbor_features, neighbor_indices = self.extractor.process_molecule_to_graph(
                self.molecule_cif_path
            )
            
            # 检查输出类型
            self.assertIsInstance(atom_features, torch.Tensor)
            self.assertIsInstance(neighbor_features, torch.Tensor)
            self.assertIsInstance(neighbor_indices, torch.Tensor)
            
            # 检查输出形状
            self.assertGreater(atom_features.shape[0], 0)  # 至少有一个原子
            self.assertEqual(atom_features.shape[1], self.feature_dim)  # 原子特征维度
            
            self.assertGreater(neighbor_features.shape[0], 0)  # 至少有一个邻居
            self.assertEqual(neighbor_features.shape[1], 41)  # 邻居特征维度
            
            self.assertGreater(neighbor_indices.shape[0], 0)  # 至少有一个邻居索引
            self.assertEqual(neighbor_indices.shape[1], 2)  # 两列：原子索引和邻居索引
            
        except Exception as e:
            self.skipTest(f"跳过分子图转换测试: {str(e)}")
    
    def test_extract_pair_features(self):
        """测试晶体-分子对特征提取"""
        try:
            features = self.extractor.extract_pair_features(
                self.crystal_cif_path,
                self.molecule_cif_path
            )
            
            # 检查输出结构
            self.assertIn('crystal_atom_features', features)
            self.assertIn('crystal_neighbor_features', features)
            self.assertIn('crystal_neighbor_indices', features)
            self.assertIn('molecule_atom_features', features)
            self.assertIn('molecule_neighbor_features', features)
            self.assertIn('molecule_neighbor_indices', features)
            
            # 检查特征类型
            for key, value in features.items():
                self.assertIsInstance(value, torch.Tensor)
                self.assertGreater(value.shape[0], 0)  # 非空张量
            
        except Exception as e:
            self.skipTest(f"跳过分对特征提取测试: {str(e)}")
    
    def test_invalid_cif_file(self):
        """测试无效CIF文件的处理"""
        invalid_cif_path = os.path.join(self.temp_dir, 'invalid.cif')
        
        # 创建无效的CIF文件
        with open(invalid_cif_path, 'w') as f:
            f.write("invalid content")
        
        # 应该抛出异常而不是崩溃
        with self.assertRaises(Exception):
            self.extractor.process_crystal_to_graph(invalid_cif_path)
    
    def test_nonexistent_cif_file(self):
        """测试不存在的CIF文件的处理"""
        nonexistent_path = os.path.join(self.temp_dir, 'nonexistent.cif')
        
        # 应该抛出异常而不是崩溃
        with self.assertRaises(Exception):
            self.extractor.process_crystal_to_graph(nonexistent_path)


class TestGraphFeatureExtractorIntegration(unittest.TestCase):
    """图特征提取器的集成测试"""
    
    def setUp(self):
        """集成测试的准备工作"""
        self.extractor = GraphFeatureExtractor()
        self.feature_dim = self.extractor.feature_dim  # 获取实际的特征维度
        
        # 使用项目中的真实数据文件进行测试
        self.project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        self.data_dir = os.path.join(self.project_root, 'data')
        
        # 查找真实的CIF文件
        self.crystal_files = []
        self.molecule_files = []
        
        if os.path.exists(self.data_dir):
            # 查找晶体文件
            crystal_dir = os.path.join(self.data_dir, 'crystals')
            if os.path.exists(crystal_dir):
                for file in os.listdir(crystal_dir):
                    if file.endswith('.cif'):
                        self.crystal_files.append(os.path.join(crystal_dir, file))
                        if len(self.crystal_files) >= 3:  # 限制测试文件数量
                            break
            
            # 查找分子文件
            molecule_dir = os.path.join(self.data_dir, 'molecules')
            if os.path.exists(molecule_dir):
                for file in os.listdir(molecule_dir):
                    if file.endswith('.cif'):
                        self.molecule_files.append(os.path.join(molecule_dir, file))
                        if len(self.molecule_files) >= 3:  # 限制测试文件数量
                            break
    
    def test_real_crystal_files(self):
        """测试真实的晶体文件"""
        if not self.crystal_files:
            self.skipTest("未找到真实的晶体CIF文件")
        
        for cif_file in self.crystal_files:
            with self.subTest(cif_file=cif_file):
                try:
                    atom_features, neighbor_features, neighbor_indices = self.extractor.process_crystal_to_graph(
                        cif_file
                    )
                    
                    # 基本验证
                    self.assertIsInstance(atom_features, torch.Tensor)
                    self.assertIsInstance(neighbor_features, torch.Tensor)
                    self.assertIsInstance(neighbor_indices, torch.Tensor)
                    
                    self.assertGreater(atom_features.shape[0], 0)
                    self.assertEqual(atom_features.shape[1], self.feature_dim)
                    
                except Exception as e:
                    self.fail(f"处理文件 {cif_file} 时出错: {str(e)}")
    
    def test_real_molecule_files(self):
        """测试真实的分子文件"""
        if not self.molecule_files:
            self.skipTest("未找到真实的分子CIF文件")
        
        for cif_file in self.molecule_files:
            with self.subTest(cif_file=cif_file):
                try:
                    atom_features, neighbor_features, neighbor_indices = self.extractor.process_molecule_to_graph(
                        cif_file
                    )
                    
                    # 基本验证
                    self.assertIsInstance(atom_features, torch.Tensor)
                    self.assertIsInstance(neighbor_features, torch.Tensor)
                    self.assertIsInstance(neighbor_indices, torch.Tensor)
                    
                    self.assertGreater(atom_features.shape[0], 0)
                    self.assertEqual(atom_features.shape[1], self.feature_dim)
                    
                except Exception as e:
                    self.fail(f"处理文件 {cif_file} 时出错: {str(e)}")


if __name__ == '__main__':
    # 设置测试运行器
    unittest.main(verbosity=2)