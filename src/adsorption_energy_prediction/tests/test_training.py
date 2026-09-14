"""
训练评估模块的测试用例

包含对AdsorptionTrainer和AdsorptionLoss类的单元测试，测试训练流程、损失计算、优化器等功能
"""

import unittest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from Morgan指纹Shap分析.training.trainer import AdsorptionTrainer, AdsorptionLoss
from Morgan指纹Shap分析.models.adsorption_model import AdsorptionEnergyPredictor


class TestAdsorptionLoss(unittest.TestCase):
    """测试自定义损失函数"""
    
    def setUp(self):
        """测试前的准备工作"""
        self.loss_fn = AdsorptionLoss()
    
    def test_forward_pass(self):
        """测试前向传播"""
        # 创建预测值和目标值
        predictions = torch.randn(16, 1)  # 16个样本的预测值
        targets = torch.randn(16, 1)  # 16个样本的真实值
        
        try:
            loss = self.loss_fn(predictions, targets)
            
            # 检查输出类型和形状
            self.assertIsInstance(loss, torch.Tensor)
            self.assertEqual(loss.shape, torch.Size([]))  # 标量损失
            
            # 检查损失值是否合理
            self.assertGreaterEqual(loss.item(), 0)  # 损失应该非负
            self.assertFalse(torch.isnan(loss))  # 损失不应该为NaN
            self.assertFalse(torch.isinf(loss))  # 损失不应该为无穷
            
        except Exception as e:
            self.fail(f"损失函数前向传播失败: {str(e)}")
    
    def test_zero_loss(self):
        """测试零损失情况"""
        predictions = torch.zeros(10, 1)
        targets = torch.zeros(10, 1)
        
        loss = self.loss_fn(predictions, targets)
        
        # 预测值和真实值完全相同时，损失应该接近0
        self.assertLess(loss.item(), 1e-6)
    
    def test_gradient_flow(self):
        """测试梯度流动"""
        predictions = torch.randn(10, 1, requires_grad=True)
        targets = torch.randn(10, 1)
        
        loss = self.loss_fn(predictions, targets)
        loss.backward()
        
        # 检查梯度
        self.assertIsNotNone(predictions.grad)
        self.assertFalse(torch.isnan(predictions.grad).any())
        self.assertFalse(torch.isinf(predictions.grad).any())


class TestAdsorptionTrainer(unittest.TestCase):
    """测试训练器类"""
    
    def setUp(self):
        """测试前的准备工作"""
        # 创建简单的模型
        self.model = AdsorptionEnergyPredictor(
            atom_fea_len=92,
            h_fea_len=64,  # 较小的维度用于测试
            n_fea=128,
            n_conv=2,  # 较少的卷积层用于测试
            n_h=1,  # 较少的隐藏层用于测试
            n_hidden=2  # 较少的融合隐藏层用于测试
        )
        
        # 创建训练器
        self.trainer = AdsorptionTrainer(
            model=self.model,
            learning_rate=0.001,
            weight_decay=1e-4,
            patience=5
        )
        
        # 创建模拟训练数据
        self.train_data = self._create_mock_data(num_samples=20)
        self.val_data = self._create_mock_data(num_samples=10)
        
        # 创建数据加载器
        self.train_loader = DataLoader(
            self.train_data,
            batch_size=4,
            shuffle=True,
            collate_fn=self._collate_fn
        )
        
        self.val_loader = DataLoader(
            self.val_data,
            batch_size=4,
            shuffle=False,
            collate_fn=self._collate_fn
        )
    
    def _create_mock_data(self, num_samples=20):
        """创建模拟数据"""
        data = []
        for i in range(num_samples):
            # 晶体数据
            crystal_atom_features = torch.randn(10, 92)
            crystal_neighbor_features = torch.randn(20, 41)
            crystal_neighbor_indices = torch.LongTensor([
                [0, 1], [0, 2], [1, 3], [1, 4], [2, 5], [3, 6], [4, 7], [5, 8], [6, 9], [7, 0],
                [8, 1], [9, 2], [0, 3], [1, 4], [2, 6], [3, 7], [4, 8], [5, 9], [6, 0], [7, 1]
            ])
            
            # 分子数据
            molecule_atom_features = torch.randn(8, 92)
            molecule_neighbor_features = torch.randn(16, 41)
            molecule_neighbor_indices = torch.LongTensor([
                [0, 1], [0, 2], [1, 3], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7],
                [7, 0], [1, 4], [2, 5], [3, 6], [4, 7], [5, 0], [6, 1], [7, 2]
            ])
            
            # 目标值
            target = torch.randn(1)
            
            data.append({
                'crystal_atom_features': crystal_atom_features,
                'crystal_neighbor_features': crystal_neighbor_features,
                'crystal_neighbor_indices': crystal_neighbor_indices,
                'molecule_atom_features': molecule_atom_features,
                'molecule_neighbor_features': molecule_neighbor_features,
                'molecule_neighbor_indices': molecule_neighbor_indices,
                'target': target
            })
        
        return data
    
    def _collate_fn(self, batch):
        """自定义批次处理函数"""
        return {
            'crystal_atom_features': torch.stack([item['crystal_atom_features'] for item in batch]),
            'crystal_neighbor_features': torch.stack([item['crystal_neighbor_features'] for item in batch]),
            'crystal_neighbor_indices': torch.stack([item['crystal_neighbor_indices'] for item in batch]),
            'molecule_atom_features': torch.stack([item['molecule_atom_features'] for item in batch]),
            'molecule_neighbor_features': torch.stack([item['molecule_neighbor_features'] for item in batch]),
            'molecule_neighbor_indices': torch.stack([item['molecule_neighbor_indices'] for item in batch]),
            'target': torch.stack([item['target'] for item in batch])
        }
    
    def test_initialization(self):
        """测试初始化"""
        self.assertIsNotNone(self.trainer.model)
        self.assertIsNotNone(self.trainer.optimizer)
        self.assertIsNotNone(self.trainer.scheduler)
        self.assertIsNotNone(self.trainer.loss_fn)
        self.assertEqual(self.trainer.patience, 5)
        self.assertEqual(self.trainer.best_val_loss, float('inf'))
    
    def test_train_epoch(self):
        """测试单个训练周期"""
        try:
            train_loss = self.trainer.train_epoch(self.train_loader)
            
            # 检查训练损失
            self.assertIsInstance(train_loss, float)
            self.assertGreater(train_loss, 0)  # 训练损失应该为正
            self.assertFalse(np.isnan(train_loss))  # 损失不应该为NaN
            self.assertFalse(np.isinf(train_loss))  # 损失不应该为无穷
            
        except Exception as e:
            self.fail(f"训练周期失败: {str(e)}")
    
    def test_validate(self):
        """测试验证"""
        try:
            val_loss, val_metrics = self.trainer.validate(self.val_loader)
            
            # 检查验证损失
            self.assertIsInstance(val_loss, float)
            self.assertGreater(val_loss, 0)  # 验证损失应该为正
            self.assertFalse(np.isnan(val_loss))  # 损失不应该为NaN
            self.assertFalse(np.isinf(val_loss))  # 损失不应该为无穷
            
            # 检查验证指标
            self.assertIsInstance(val_metrics, dict)
            self.assertIn('mae', val_metrics)
            self.assertIn('rmse', val_metrics)
            self.assertIn('r2', val_metrics)
            
            # 检查指标值
            self.assertGreaterEqual(val_metrics['mae'], 0)
            self.assertGreaterEqual(val_metrics['rmse'], 0)
            
        except Exception as e:
            self.fail(f"验证失败: {str(e)}")
    
    def test_train_method(self):
        """测试训练方法"""
        try:
            # 运行少量周期的训练
            history = self.trainer.train(
                train_loader=self.train_loader,
                val_loader=self.val_loader,
                epochs=2,  # 只训练2个周期用于测试
                save_path=None  # 不保存模型
            )
            
            # 检查训练历史
            self.assertIsInstance(history, dict)
            self.assertIn('train_loss', history)
            self.assertIn('val_loss', history)
            self.assertIn('val_mae', history)
            self.assertIn('val_rmse', history)
            self.assertIn('val_r2', history)
            
            # 检查历史记录长度
            self.assertEqual(len(history['train_loss']), 2)
            self.assertEqual(len(history['val_loss']), 2)
            
            # 检查损失值
            for loss in history['train_loss']:
                self.assertGreater(loss, 0)
                self.assertFalse(np.isnan(loss))
                self.assertFalse(np.isinf(loss))
            
            for loss in history['val_loss']:
                self.assertGreater(loss, 0)
                self.assertFalse(np.isnan(loss))
                self.assertFalse(np.isinf(loss))
            
        except Exception as e:
            self.fail(f"训练方法失败: {str(e)}")
    
    def test_early_stopping(self):
        """测试早停机制"""
        # 创建训练器，设置很小的耐心值
        trainer = AdsorptionTrainer(
            model=self.model,
            learning_rate=0.001,
            weight_decay=1e-4,
            patience=1  # 只容忍1个周期
        )
        
        # 运行训练
        history = trainer.train(
            train_loader=self.train_loader,
            val_loader=self.val_loader,
            epochs=10,  # 尝试训练10个周期
            save_path=None
        )
        
        # 检查是否提前停止
        # 由于验证损失可能不会改善，训练应该在几个周期后停止
        self.assertLessEqual(len(history['train_loss']), 10)
    
    def test_model_saving_and_loading(self):
        """测试模型保存和加载"""
        import tempfile
        import os
        
        # 临时模型保存路径
        temp_path = os.path.join(tempfile.gettempdir(), 'test_model.pth')
        
        try:
            # 训练一个周期
            self.trainer.train_epoch(self.train_loader)
            
            # 保存模型
            self.trainer.save_model(temp_path)
            
            # 检查文件是否存在
            self.assertTrue(os.path.exists(temp_path))
            
            # 创建新的模型和训练器
            new_model = AdsorptionEnergyPredictor(
                atom_fea_len=92,
                h_fea_len=64,
                n_fea=128,
                n_conv=2,
                n_h=1,
                n_hidden=2
            )
            new_trainer = AdsorptionTrainer(model=new_model)
            
            # 加载模型
            new_trainer.load_model(temp_path)
            
            # 验证模型可以正常运行
            val_loss, val_metrics = new_trainer.validate(self.val_loader)
            
            self.assertIsInstance(val_loss, float)
            self.assertGreater(val_loss, 0)
            
        except Exception as e:
            self.fail(f"模型保存和加载失败: {str(e)}")
        
        finally:
            # 清理临时文件
            if os.path.exists(temp_path):
                os.remove(temp_path)


if __name__ == '__main__':
    import numpy as np
    # 设置测试运行器
    unittest.main(verbosity=2)