"""
模型构建模块的测试用例

包含对AdsorptionEnergyPredictor等模型类的单元测试，测试模型的前向传播、参数初始化等功能
"""

import unittest
import torch
import torch.nn as nn
from Morgan指纹Shap分析.models.adsorption_model import (
    CrystalGraphConv, MoleculeGraphConv, FusionNetwork, AdsorptionEnergyPredictor
)


class TestCrystalGraphConv(unittest.TestCase):
    """测试晶体图卷积网络"""
    
    def setUp(self):
        """测试前的准备工作"""
        self.model = CrystalGraphConv(
            atom_fea_len=92,
            h_fea_len=128,
            n_conv=2,  # 按照BASE_CONFIG标准
            n_h=2
        )
        
        # 创建模拟数据
        self.atom_features = torch.randn(10, 92)  # 10个原子，每个92维特征
        self.neighbor_features = torch.randn(20, 41)  # 20个邻居，每个41维特征
        self.neighbor_indices = torch.LongTensor([
            [0, 1], [0, 2], [1, 3], [1, 4], [2, 5], [3, 6], [4, 7], [5, 8], [6, 9], [7, 0],
            [8, 1], [9, 2], [0, 3], [1, 4], [2, 6], [3, 7], [4, 8], [5, 9], [6, 0], [7, 1]
        ])
    
    def test_forward_pass(self):
        """测试前向传播"""
        try:
            output = self.model(
                self.atom_features,
                self.neighbor_features,
                self.neighbor_indices
            )
            
            # 检查输出类型和形状
            self.assertIsInstance(output, torch.Tensor)
            self.assertEqual(output.shape[0], self.atom_features.shape[0])  # 原子数量不变
            self.assertEqual(output.shape[1], 128)  # 隐藏层特征维度
            
        except Exception as e:
            self.fail(f"晶体图卷积前向传播失败: {str(e)}")
    
    def test_parameter_initialization(self):
        """测试参数初始化"""
        # 检查模型参数
        for name, param in self.model.named_parameters():
            self.assertIsNotNone(param)
            self.assertFalse(torch.isnan(param).any(), f"参数 {name} 包含NaN值")
            self.assertFalse(torch.isinf(param).any(), f"参数 {name} 包含无穷值")


class TestMoleculeGraphConv(unittest.TestCase):
    """测试分子图卷积网络"""
    
    def setUp(self):
        """测试前的准备工作"""
        self.model = MoleculeGraphConv(
            atom_fea_len=92,
            h_fea_len=128,
            n_conv=2,  # 按照BASE_CONFIG标准
            n_h=2
        )
        
        # 创建模拟数据
        self.atom_features = torch.randn(8, 92)  # 8个原子，每个92维特征
        self.neighbor_features = torch.randn(16, 41)  # 16个邻居，每个41维特征
        self.neighbor_indices = torch.LongTensor([
            [0, 1], [0, 2], [1, 3], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7],
            [7, 0], [1, 4], [2, 5], [3, 6], [4, 7], [5, 0], [6, 1], [7, 2]
        ])
    
    def test_forward_pass(self):
        """测试前向传播"""
        try:
            output = self.model(
                self.atom_features,
                self.neighbor_features,
                self.neighbor_indices
            )
            
            # 检查输出类型和形状
            self.assertIsInstance(output, torch.Tensor)
            self.assertEqual(output.shape[0], self.atom_features.shape[0])  # 原子数量不变
            self.assertEqual(output.shape[1], 128)  # 隐藏层特征维度
            
        except Exception as e:
            self.fail(f"分子图卷积前向传播失败: {str(e)}")
    
    def test_parameter_initialization(self):
        """测试参数初始化"""
        # 检查模型参数
        for name, param in self.model.named_parameters():
            self.assertIsNotNone(param)
            self.assertFalse(torch.isnan(param).any(), f"参数 {name} 包含NaN值")
            self.assertFalse(torch.isinf(param).any(), f"参数 {name} 包含无穷值")


class TestFusionNetwork(unittest.TestCase):
    """测试融合网络"""
    
    def setUp(self):
        """测试前的准备工作"""
        self.model = FusionNetwork(
            crystal_fea_len=128,
            molecule_fea_len=128,
            n_fea=256,
            n_hidden=2  # 按照BASE_CONFIG标准
        )
        
        # 创建模拟数据
        self.crystal_features = torch.randn(4, 128)  # 4个晶体特征，每个128维
        self.molecule_features = torch.randn(4, 128)  # 4个分子特征，每个128维
    
    def test_forward_pass(self):
        """测试前向传播"""
        try:
            output = self.model(
                self.crystal_features,
                self.molecule_features
            )
            
            # 检查输出类型和形状
            self.assertIsInstance(output, torch.Tensor)
            self.assertEqual(output.shape[0], self.crystal_features.shape[0])  # 批次大小不变
            self.assertEqual(output.shape[1], 256)  # 融合特征维度
            
        except Exception as e:
            self.fail(f"融合网络前向传播失败: {str(e)}")
    
    def test_parameter_initialization(self):
        """测试参数初始化"""
        # 检查模型参数
        for name, param in self.model.named_parameters():
            self.assertIsNotNone(param)
            self.assertFalse(torch.isnan(param).any(), f"参数 {name} 包含NaN值")
            self.assertFalse(torch.isinf(param).any(), f"参数 {name} 包含无穷值")


class TestAdsorptionEnergyPredictor(unittest.TestCase):
    """测试主预测模型"""
    
    def setUp(self):
        """测试前的准备工作"""
        self.model = AdsorptionEnergyPredictor(
            atom_fea_len=92,
            nbr_fea_len=16,  # 按照BASE_CONFIG标准
            crystal_nbr_fea_len=41,  # 添加BASE_CONFIG参数
            molecule_nbr_fea_len=41,  # 添加BASE_CONFIG参数
            crystal_conv_num=2,  # 按照BASE_CONFIG标准
            molecule_conv_num=2,  # 按照BASE_CONFIG标准
            fusion_hidden_dim=128,  # 按照BASE_CONFIG标准
            fusion_num_layers=2  # 按照BASE_CONFIG标准
        )
        
        # 创建模拟数据
        self.crystal_atom_features = torch.randn(10, 92)
        self.crystal_neighbor_features = torch.randn(20, 41)
        self.crystal_neighbor_indices = torch.LongTensor([
            [0, 1], [0, 2], [1, 3], [1, 4], [2, 5], [3, 6], [4, 7], [5, 8], [6, 9], [7, 0],
            [8, 1], [9, 2], [0, 3], [1, 4], [2, 6], [3, 7], [4, 8], [5, 9], [6, 0], [7, 1]
        ])
        
        self.molecule_atom_features = torch.randn(8, 92)
        self.molecule_neighbor_features = torch.randn(16, 41)
        self.molecule_neighbor_indices = torch.LongTensor([
            [0, 1], [0, 2], [1, 3], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7],
            [7, 0], [1, 4], [2, 5], [3, 6], [4, 7], [5, 0], [6, 1], [7, 2]
        ])
    
    def test_forward_pass(self):
        """测试前向传播"""
        try:
            output = self.model(
                self.crystal_atom_features,
                self.crystal_neighbor_features,
                self.crystal_neighbor_indices,
                self.molecule_atom_features,
                self.molecule_neighbor_features,
                self.molecule_neighbor_indices
            )
            
            # 检查输出类型和形状
            self.assertIsInstance(output, torch.Tensor)
            self.assertEqual(output.shape[0], 1)  # 单个预测值
            self.assertEqual(len(output.shape), 1)  # 一维输出
            
        except Exception as e:
            self.fail(f"主预测模型前向传播失败: {str(e)}")
    
    def test_parameter_initialization(self):
        """测试参数初始化"""
        # 检查模型参数
        for name, param in self.model.named_parameters():
            self.assertIsNotNone(param)
            self.assertFalse(torch.isnan(param).any(), f"参数 {name} 包含NaN值")
            self.assertFalse(torch.isinf(param).any(), f"参数 {name} 包含无穷值")
    
    def test_gradient_flow(self):
        """测试梯度流动"""
        # 前向传播
        output = self.model(
            self.crystal_atom_features,
            self.crystal_neighbor_features,
            self.crystal_neighbor_indices,
            self.molecule_atom_features,
            self.molecule_neighbor_features,
            self.molecule_neighbor_indices
        )
        
        # 创建虚拟目标值
        target = torch.randn_like(output)
        
        # 计算损失
        loss = nn.MSELoss()(output, target)
        
        # 反向传播
        loss.backward()
        
        # 检查梯度
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                self.assertFalse(torch.isnan(param.grad).any(), f"参数 {name} 的梯度包含NaN值")
                self.assertFalse(torch.isinf(param.grad).any(), f"参数 {name} 的梯度包含无穷值")


class TestModelIntegration(unittest.TestCase):
    """模型集成测试"""
    
    def setUp(self):
        """集成测试的准备工作"""
        self.model = AdsorptionEnergyPredictor(
            atom_fea_len=92,
            nbr_fea_len=16,  # 按照BASE_CONFIG标准
            crystal_nbr_fea_len=41,  # 添加BASE_CONFIG参数
            molecule_nbr_fea_len=41,  # 添加BASE_CONFIG参数
            crystal_conv_num=2,  # 按照BASE_CONFIG标准
            molecule_conv_num=2,  # 按照BASE_CONFIG标准
            fusion_hidden_dim=128,  # 按照BASE_CONFIG标准
            fusion_num_layers=2  # 按照BASE_CONFIG标准
        )
    
    def test_batch_processing(self):
        """测试批量处理"""
        batch_size = 4
        
        # 创建批量数据
        batch_data = []
        for i in range(batch_size):
            crystal_atom_features = torch.randn(10, 92)
            crystal_neighbor_features = torch.randn(20, 41)
            crystal_neighbor_indices = torch.LongTensor([
                [0, 1], [0, 2], [1, 3], [1, 4], [2, 5], [3, 6], [4, 7], [5, 8], [6, 9], [7, 0],
                [8, 1], [9, 2], [0, 3], [1, 4], [2, 6], [3, 7], [4, 8], [5, 9], [6, 0], [7, 1]
            ])
            
            molecule_atom_features = torch.randn(8, 92)
            molecule_neighbor_features = torch.randn(16, 41)
            molecule_neighbor_indices = torch.LongTensor([
                [0, 1], [0, 2], [1, 3], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7],
                [7, 0], [1, 4], [2, 5], [3, 6], [4, 7], [5, 0], [6, 1], [7, 2]
            ])
            
            batch_data.append({
                'crystal_atom_features': crystal_atom_features,
                'crystal_neighbor_features': crystal_neighbor_features,
                'crystal_neighbor_indices': crystal_neighbor_indices,
                'molecule_atom_features': molecule_atom_features,
                'molecule_neighbor_features': molecule_neighbor_features,
                'molecule_neighbor_indices': molecule_neighbor_indices
            })
        
        # 逐个处理批量数据
        predictions = []
        for data in batch_data:
            prediction = self.model(
                data['crystal_atom_features'],
                data['crystal_neighbor_features'],
                data['crystal_neighbor_indices'],
                data['molecule_atom_features'],
                data['molecule_neighbor_features'],
                data['molecule_neighbor_indices']
            )
            predictions.append(prediction)
        
        # 检查预测结果
        self.assertEqual(len(predictions), batch_size)
        for pred in predictions:
            self.assertIsInstance(pred, torch.Tensor)
            self.assertEqual(pred.shape[0], 1)


if __name__ == '__main__':
    # 设置测试运行器
    unittest.main(verbosity=2)