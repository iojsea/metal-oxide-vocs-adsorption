"""
测试模块

包含吸附能预测项目的所有单元测试和集成测试
"""

from .test_graph_features import TestGraphFeatureExtractor, TestGraphFeatureExtractorIntegration
from .test_models import (
    TestCrystalGraphConv, TestMoleculeGraphConv, TestFusionNetwork, 
    TestAdsorptionEnergyPredictor, TestModelIntegration
)
from .test_training import TestAdsorptionLoss, TestAdsorptionTrainer

__all__ = [
    # 图特征测试
    'TestGraphFeatureExtractor',
    'TestGraphFeatureExtractorIntegration',
    
    # 模型测试
    'TestCrystalGraphConv',
    'TestMoleculeGraphConv',
    'TestFusionNetwork',
    'TestAdsorptionEnergyPredictor',
    'TestModelIntegration',
    
    # 训练测试
    'TestAdsorptionLoss',
    'TestAdsorptionTrainer'
]