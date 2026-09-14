"""
训练管道

该模块定义了完整的训练管道，包括数据准备、模型创建、
训练和评估的完整流程。
"""

import os
import json
import logging
import time
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# 导入项目模块
from ..data.dataset import AdsorptionDataModule
from ..models.adsorption_model import AdsorptionEnergyPredictor
from ..training.trainer import AdsorptionTrainer, create_trainer
from ..evaluation.evaluator import AdsorptionEvaluator, create_evaluator
from ..models.model_configs import (
    get_model_config, get_training_config, 
    combine_configs, get_config_recommendations
)


class TrainingPipeline:
    """完整的训练管道"""
    
    def __init__(self, config: Dict[str, Any], work_dir: str = "training_results"):
        """
        初始化训练管道
        
        参数:
        ----
        config: Dict[str, Any]
            配置字典
        work_dir: str
            工作目录
        """
        self.config = config
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        
        # 设置日志
        self._setup_logging()
        self.logger = logging.getLogger(__name__)
        
        # 组件
        self.data_module = None
        self.model = None
        self.trainer = None
        self.evaluator = None
        
        # 训练历史
        self.training_history = None
        self.evaluation_results = None
        
    def _setup_logging(self):
        """设置日志配置"""
        log_file = self.work_dir / 'training.log'
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
    
    def prepare_data(self) -> AdsorptionDataModule:
        """
        准备数据
        
        返回:
        ----
        AdsorptionDataModule
            数据模块
        """
        self.logger.info("准备数据...")
        
        data_config = self.config.get('data', {})
        
        self.data_module = AdsorptionDataModule(
            data_file=data_config.get('data_file'),
            crystal_graph_dir=data_config.get('crystal_graph_dir'),
            molecule_graph_dir=data_config.get('molecule_graph_dir'),
            batch_size=self.config.get('batch_size', 16),
            num_workers=data_config.get('num_workers', 0),
            train_ratio=data_config.get('train_ratio', 0.8),
            val_ratio=data_config.get('val_ratio', 0.1)
        )
        
        self.data_module.setup()
        
        # 记录数据信息
        train_size = len(self.data_module.train_dataset)
        val_size = len(self.data_module.val_dataset)
        test_size = len(self.data_module.test_dataset)
        
        self.logger.info(f"数据集大小 - 训练: {train_size}, 验证: {val_size}, 测试: {test_size}")
        
        return self.data_module
    
    def create_model(self) -> AdsorptionEnergyPredictor:
        """
        创建模型
        
        返回:
        ----
        AdsorptionEnergyPredictor
            模型
        """
        self.logger.info("创建模型...")
        
        model_config = self.config.get('model', {})
        
        self.model = AdsorptionEnergyPredictor(
            atom_fea_len=model_config.get('atom_fea_len', 92),
            nbr_fea_len=model_config.get('nbr_fea_len', 41),  # 修正：与实际邻居特征维度一致
            crystal_nbr_fea_len=model_config.get('crystal_nbr_fea_len', 41),
            molecule_nbr_fea_len=model_config.get('molecule_nbr_fea_len', 41),
            crystal_conv_num=model_config.get('crystal_conv_num', 2),
            molecule_conv_num=model_config.get('molecule_conv_num', 2),
            fusion_hidden_dim=model_config.get('fusion_hidden_dim', 128),
            fusion_num_layers=model_config.get('fusion_num_layers', 2)
        )
        
        # 记录模型信息
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        self.logger.info(f"模型参数 - 总计: {total_params:,}, 可训练: {trainable_params:,}")
        
        return self.model
    
    def train_model(self) -> Dict[str, Any]:
        """
        训练模型
        
        返回:
        ----
        Dict[str, Any]
            训练历史
        """
        self.logger.info("开始训练模型...")
        
        # 创建训练器
        self.trainer = create_trainer(self.model, self.config)
        
        # 获取数据加载器
        train_loader = self.data_module.train_dataloader()
        val_loader = self.data_module.val_dataloader()
        
        # 开始训练
        start_time = time.time()
        
        self.training_history = self.trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=self.config.get('num_epochs', 100),
            save_dir=str(self.work_dir / 'checkpoints')
        )
        
        training_time = time.time() - start_time
        self.logger.info(f"训练完成，耗时: {training_time:.2f} 秒")
        
        # 保存训练历史
        history_path = self.work_dir / 'training_history.json'
        with open(history_path, 'w', encoding='utf-8') as f:
            json.dump(self.training_history, f, indent=2, ensure_ascii=False)
        
        # 绘制训练历史
        plot_path = self.work_dir / 'training_history.png'
        self.trainer.plot_training_history(str(plot_path))
        
        return self.training_history
    
    def evaluate_model(self) -> Dict[str, float]:
        """
        评估模型
        
        返回:
        ----
        Dict[str, float]
            评估结果
        """
        self.logger.info("开始评估模型...")
        
        # 创建评估器
        device = self.config.get('device', 'auto')
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.evaluator = create_evaluator(self.model, device)
        
        # 获取测试数据加载器
        test_loader = self.data_module.test_dataloader()
        
        # 评估模型
        start_time = time.time()
        
        self.evaluation_results = self.evaluator.evaluate(
            test_loader=test_loader,
            save_dir=str(self.work_dir / 'evaluation_results')
        )
        
        evaluation_time = time.time() - start_time
        self.logger.info(f"评估完成，耗时: {evaluation_time:.2f} 秒")
        
        # 记录评估结果
        self.logger.info("评估指标:")
        for metric, value in self.evaluation_results.items():
            if isinstance(value, float):
                self.logger.info(f"  {metric}: {value:.4f}")
            else:
                self.logger.info(f"  {metric}: {value}")
        
        return self.evaluation_results
    
    def run_complete_pipeline(self) -> Tuple[Dict[str, Any], Dict[str, float]]:
        """
        运行完整的训练管道
        
        返回:
        ----
        Tuple[Dict[str, Any], Dict[str, float]]
            训练历史和评估结果
        """
        self.logger.info("开始完整的训练管道...")
        
        try:
            # 1. 准备数据
            self.prepare_data()
            
            # 2. 创建模型
            self.create_model()
            
            # 3. 训练模型
            self.train_model()
            
            # 4. 评估模型
            self.evaluate_model()
            
            # 5. 保存最终结果
            self._save_final_results()
            
            self.logger.info("完整训练管道完成!")
            
            return self.training_history, self.evaluation_results
            
        except Exception as e:
            self.logger.error(f"训练管道失败: {str(e)}")
            raise
    
    def _save_final_results(self):
        """保存最终结果"""
        import numpy as np
        
        def convert_numpy_types(obj):
            """递归转换numpy数据类型为Python原生类型"""
            if isinstance(obj, dict):
                return {key: convert_numpy_types(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            elif isinstance(obj, (np.integer, np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float32, np.float64)):
                return float(obj)
            else:
                return obj
        
        results = {
            'config': self.config,
            'training_history': self.training_history,
            'evaluation_results': self.evaluation_results,
            'data_info': {
                'train_size': len(self.data_module.train_dataset),
                'val_size': len(self.data_module.val_dataset),
                'test_size': len(self.data_module.test_dataset)
            },
            'model_info': {
                'total_params': sum(p.numel() for p in self.model.parameters()),
                'trainable_params': sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            }
        }
        
        # 转换numpy数据类型
        results = convert_numpy_types(results)
        
        results_path = self.work_dir / 'final_results.json'
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"最终结果已保存到: {results_path}")


def create_pipeline(config: Dict[str, Any], work_dir: str = "training_results") -> TrainingPipeline:
    """
    创建训练管道
    
    参数:
    ----
    config: Dict[str, Any]
        配置字典
    work_dir: str
        工作目录
        
    返回:
    ----
    TrainingPipeline
        训练管道
    """
    return TrainingPipeline(config, work_dir)


def quick_train(data_file: str, crystal_graph_dir: str, molecule_graph_dir: str,
                work_dir: str = "quick_training", config_name: str = 'base') -> Tuple[Dict[str, Any], Dict[str, float]]:
    """
    快速训练函数
    
    参数:
    ----
    data_file: str
        数据文件路径
    crystal_graph_dir: str
        晶体图数据目录
    molecule_graph_dir: str
        分子图数据目录
    work_dir: str
        工作目录
    config_name: str
        配置名称
        
    返回:
    ----
    Tuple[Dict[str, Any], Dict[str, float]]
        训练历史和评估结果
    """
    # 获取推荐配置
    configs = get_config_recommendations(data_size=1000, complexity='low')
    model_config = get_model_config(config_name)
    training_config = get_training_config('fast')
    
    # 创建完整配置
    config = {
        **model_config,
        **training_config,
        'data': {
            'data_file': data_file,
            'crystal_graph_dir': crystal_graph_dir,
            'molecule_graph_dir': molecule_graph_dir,
            'train_ratio': 0.8,
            'val_ratio': 0.1,
            'test_ratio': 0.1
        },
        'device': 'auto'
    }
    
    # 创建并运行管道
    pipeline = create_pipeline(config, work_dir)
    return pipeline.run_complete_pipeline()


if __name__ == "__main__":
    """测试训练管道"""
    import sys
    
    # 添加项目路径
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    
    # 测试配置
    test_config = {
        'atom_fea_len': 92,
        'nbr_fea_len': 16,
        'crystal_conv_num': 2,
        'molecule_conv_num': 2,
        'fusion_hidden_dim': 128,
        'fusion_num_layers': 2,
        'drop_prob': 0.0,
        'num_epochs': 2,  # 测试用，只训练2个epoch
        'batch_size': 4,
        'device': 'cpu',  # 测试用，使用CPU
        'optimizer': {
            'type': 'Adam',
            'lr': 1e-3,
            'weight_decay': 1e-5
        },
        'scheduler': {
            'type': 'StepLR',
            'step_size': 10,
            'gamma': 0.1
        },
        'criterion': {
            'type': 'MSELoss'
        },
        'data': {
            'data_file': 'src/adsorption_energy_prediction/data/adsorption_data.json',
            'crystal_graph_dir': 'test_output/crystal_graphs',
            'molecule_graph_dir': 'test_output/molecule_graphs',
            'num_workers': 0,
            'train_ratio': 0.8,
            'val_ratio': 0.1,
            'test_ratio': 0.1
        }
    }
    
    try:
        print("=== 测试训练管道 ===")
        
        # 创建管道
        pipeline = create_pipeline(test_config, "test_pipeline")
        
        # 运行管道
        training_history, evaluation_results = pipeline.run_complete_pipeline()
        
        print("\n=== 测试完成 ===")
        print(f"训练历史包含 {len(training_history)} 个指标")
        print(f"评估结果包含 {len(evaluation_results)} 个指标")
        
    except Exception as e:
        print(f"训练管道测试失败: {str(e)}")
        import traceback
        traceback.print_exc()