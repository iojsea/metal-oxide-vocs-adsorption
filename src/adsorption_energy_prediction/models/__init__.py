"""
模型模块

该模块包含吸附能预测模型的核心组件，包括图神经网络模型和融合网络。
"""

from .adsorption_model import (
    AdsorptionEnergyPredictor,
    CrystalGraphConv,
    MoleculeGraphConv,
    FusionNetwork
)
from .model_configs import (
    get_model_config,
    get_training_config,
    combine_configs,
    get_config_recommendations,
    ModelConfig,
    TrainingConfig
)
from .model_factory import (
    ModelFactory,
    create_model,
    create_adsorption_model,
    create_recommended_model,
    list_models,
    get_model_info
)

__all__ = [
    # 模型类
    'AdsorptionEnergyPredictor',
    'CrystalGraphConv',
    'MoleculeGraphConv',
    'FusionNetwork',
    
    # 配置函数
    'get_model_config',
    'get_training_config',
    'combine_configs',
    'get_config_recommendations',
    'ModelConfig',
    'TrainingConfig',
    
    # 工厂函数
    'ModelFactory',
    'create_model',
    'create_adsorption_model',
    'create_recommended_model',
    'list_models',
    'get_model_info'
]