"""
推理预测模块

该模块提供训练好的模型的推理和预测功能，支持批量预测和单样本预测。
"""

from .predictor import AdsorptionPredictor, create_predictor, batch_predict

__all__ = [
    'AdsorptionPredictor',
    'create_predictor',
    'batch_predict'
]