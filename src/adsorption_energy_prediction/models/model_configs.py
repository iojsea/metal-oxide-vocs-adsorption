"""
模型配置模块

该模块定义了各种模型配置和超参数组合，
用于快速创建和比较不同的模型架构。
"""

from typing import Dict, Any, List
import torch
from dataclasses import dataclass


@dataclass
class ModelConfig:
    """模型配置数据类"""
    atom_fea_len: int = 92
    nbr_fea_len: int = 16
    crystal_nbr_fea_len: int = 41  # 晶体邻居特征维度 (根据实际数据)
    molecule_nbr_fea_len: int = 41  # 分子邻居特征维度 (根据实际数据)
    crystal_conv_num: int = 2
    molecule_conv_num: int = 2
    fusion_hidden_dim: int = 128
    fusion_num_layers: int = 2
    drop_prob: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            'atom_fea_len': self.atom_fea_len,
            'nbr_fea_len': self.nbr_fea_len,
            'crystal_conv_num': self.crystal_conv_num,
            'molecule_conv_num': self.molecule_conv_num,
            'fusion_hidden_dim': self.fusion_hidden_dim,
            'fusion_num_layers': self.fusion_num_layers,
            'drop_prob': self.drop_prob
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'ModelConfig':
        """从字典创建配置"""
        return cls(**config_dict)


@dataclass
class TrainingConfig:
    """训练配置数据类"""
    optimizer: Dict[str, Any]
    scheduler: Dict[str, Any]
    criterion: Dict[str, Any]
    num_epochs: int = 100
    batch_size: int = 16
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            'optimizer': self.optimizer,
            'scheduler': self.scheduler,
            'criterion': self.criterion,
            'num_epochs': self.num_epochs,
            'batch_size': self.batch_size
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'TrainingConfig':
        """从字典创建配置"""
        return cls(
            optimizer=config_dict['optimizer'],
            scheduler=config_dict['scheduler'],
            criterion=config_dict['criterion'],
            num_epochs=config_dict.get('num_epochs', 100),
            batch_size=config_dict.get('batch_size', 16)
        )


# 基础模型配置
BASE_CONFIG = {
    'atom_fea_len': 92,
    'nbr_fea_len': 41,  # 修正：与实际邻居特征维度一致
    'crystal_nbr_fea_len': 41,  # 晶体邻居特征维度 (根据实际数据)
    'molecule_nbr_fea_len': 41,  # 分子邻居特征维度 (根据实际数据)
    'crystal_conv_num': 2,
    'molecule_conv_num': 2,
    'fusion_hidden_dim': 128,
    'fusion_num_layers': 2,
    'drop_prob': 0.0
}

# 小型模型配置
SMALL_CONFIG = {
    'atom_fea_len': 64,
    'nbr_fea_len': 41,  # 修正：与实际邻居特征维度一致
    'crystal_nbr_fea_len': 41,  # 晶体邻居特征维度 (根据实际数据)
    'molecule_nbr_fea_len': 41,  # 分子邻居特征维度 (根据实际数据)
    'crystal_conv_num': 1,
    'molecule_conv_num': 1,
    'fusion_hidden_dim': 64,
    'fusion_num_layers': 1,
    'drop_prob': 0.1
}

# 大型模型配置
LARGE_CONFIG = {
    'atom_fea_len': 128,
    'nbr_fea_len': 32,
    'crystal_nbr_fea_len': 41,  # 晶体邻居特征维度 (根据实际数据)
    'molecule_nbr_fea_len': 41,  # 分子邻居特征维度 (根据实际数据)
    'crystal_conv_num': 3,
    'molecule_conv_num': 3,
    'fusion_hidden_dim': 256,
    'fusion_num_layers': 3,
    'drop_prob': 0.2
}

# 深度模型配置
DEEP_CONFIG = {
    'atom_fea_len': 92,
    'nbr_fea_len': 41,  # 修正：与实际邻居特征维度一致
    'crystal_nbr_fea_len': 41,  # 晶体邻居特征维度 (根据实际数据)
    'molecule_nbr_fea_len': 41,  # 分子邻居特征维度 (根据实际数据)
    'crystal_conv_num': 4,
    'molecule_conv_num': 4,
    'fusion_hidden_dim': 128,
    'fusion_num_layers': 3,
    'drop_prob': 0.15
}

# 宽模型配置
WIDE_CONFIG = {
    'atom_fea_len': 184,
    'nbr_fea_len': 32,
    'crystal_nbr_fea_len': 41,  # 晶体邻居特征维度 (根据实际数据)
    'molecule_nbr_fea_len': 41,  # 分子邻居特征维度 (根据实际数据)
    'crystal_conv_num': 2,
    'molecule_conv_num': 2,
    'fusion_hidden_dim': 256,
    'fusion_num_layers': 2,
    'drop_prob': 0.1
}

# 正则化模型配置
REGULARIZED_CONFIG = {
    'atom_fea_len': 92,
    'nbr_fea_len': 41,  # 修正：与实际邻居特征维度一致
    'crystal_nbr_fea_len': 41,  # 晶体邻居特征维度 (根据实际数据)
    'molecule_nbr_fea_len': 41,  # 分子邻居特征维度 (根据实际数据)
    'crystal_conv_num': 3,
    'molecule_conv_num': 3,
    'fusion_hidden_dim': 128,
    'fusion_num_layers': 3,
    'drop_prob': 0.3
}

# 训练配置模板
TRAINING_CONFIGS = {
    'fast': {
        'optimizer': {
            'type': 'Adam',
            'lr': 1e-3,
            'weight_decay': 1e-5
        },
        'scheduler': {
            'type': 'StepLR',
            'step_size': 20,
            'gamma': 0.5
        },
        'criterion': {
            'type': 'MSELoss'
        },
        'num_epochs': 50,
        'batch_size': 32
    },
    
    'standard': {
        'optimizer': {
            'type': 'Adam',
            'lr': 5e-4,
            'weight_decay': 1e-4
        },
        'scheduler': {
            'type': 'ReduceLROnPlateau',
            'patience': 10,
            'factor': 0.5
        },
        'criterion': {
            'type': 'SmoothL1Loss'
        },
        'num_epochs': 100,
        'batch_size': 16
    },
    
    'careful': {
        'optimizer': {
            'type': 'AdamW',
            'lr': 1e-4,
            'weight_decay': 1e-3
        },
        'scheduler': {
            'type': 'CosineAnnealingLR',
            'T_max': 50,
            'eta_min': 1e-6
        },
        'criterion': {
            'type': 'L1Loss'
        },
        'num_epochs': 200,
        'batch_size': 8
    }
}

# 模型架构搜索空间
SEARCH_SPACE = {
    'atom_fea_len': [64, 92, 128, 256],
    'nbr_fea_len': [16, 32, 64],
    'crystal_conv_num': [1, 2, 3, 4],
    'molecule_conv_num': [1, 2, 3, 4],
    'fusion_hidden_dim': [64, 128, 256, 512],
    'fusion_num_layers': [1, 2, 3, 4],
    'drop_prob': [0.0, 0.1, 0.2, 0.3, 0.5]
}


def get_model_config(config_name: str) -> Dict[str, Any]:
    """
    获取预定义的模型配置
    
    参数:
    ----
    config_name: str
        配置名称 ('base', 'small', 'large', 'deep', 'wide', 'regularized')
        
    返回:
    ----
    Dict[str, Any]
        模型配置
    """
    configs = {
        'base': BASE_CONFIG,
        'small': SMALL_CONFIG,
        'large': LARGE_CONFIG,
        'deep': DEEP_CONFIG,
        'wide': WIDE_CONFIG,
        'regularized': REGULARIZED_CONFIG
    }
    
    if config_name not in configs:
        raise ValueError(f"未知的配置名称: {config_name}. 可用配置: {list(configs.keys())}")
    
    return configs[config_name].copy()


def get_training_config(config_name: str) -> Dict[str, Any]:
    """
    获取预定义的训练配置
    
    参数:
    ----
    config_name: str
        配置名称 ('fast', 'standard', 'careful')
        
    返回:
    ----
    Dict[str, Any]
        训练配置
    """
    if config_name not in TRAINING_CONFIGS:
        raise ValueError(f"未知的训练配置: {config_name}. 可用配置: {list(TRAINING_CONFIGS.keys())}")
    
    return TRAINING_CONFIGS[config_name].copy()


def combine_configs(model_config_name: str, training_config_name: str) -> Dict[str, Any]:
    """
    组合模型配置和训练配置
    
    参数:
    ----
    model_config_name: str
        模型配置名称
    training_config_name: str
        训练配置名称
        
    返回:
    ----
    Dict[str, Any]
        完整配置
    """
    model_config = get_model_config(model_config_name)
    training_config = get_training_config(training_config_name)
    
    # 合并配置
    combined_config = {**model_config, **training_config}
    
    return combined_config


def generate_random_config(seed: int = None) -> Dict[str, Any]:
    """
    生成随机配置用于超参数搜索
    
    参数:
    ----
    seed: int
        随机种子
        
    返回:
    ----
    Dict[str, Any]
        随机配置
    """
    if seed is not None:
        np.random.seed(seed)
    
    config = {}
    
    # 从搜索空间中随机选择参数
    for param, values in SEARCH_SPACE.items():
        config[param] = np.random.choice(values)
    
    # 随机选择训练配置
    training_configs = list(TRAINING_CONFIGS.keys())
    training_config_name = np.random.choice(training_configs)
    training_config = get_training_config(training_config_name)
    
    # 合并配置
    config.update(training_config)
    
    return config


def get_config_recommendations(data_size: int, complexity: str = 'medium') -> List[Dict[str, Any]]:
    """
    根据数据量和复杂度推荐配置
    
    参数:
    ----
    data_size: int
        数据量大小
    complexity: str
        复杂度 ('low', 'medium', 'high')
        
    返回:
    ----
    List[Dict[str, Any]]
        推荐的配置列表
    """
    if data_size < 1000:
        # 小数据集
        if complexity == 'low':
            return [
                combine_configs('small', 'careful'),
                combine_configs('base', 'careful')
            ]
        elif complexity == 'medium':
            return [
                combine_configs('small', 'standard'),
                combine_configs('base', 'careful'),
                combine_configs('regularized', 'careful')
            ]
        else:  # high
            return [
                combine_configs('small', 'careful'),
                combine_configs('base', 'careful'),
                combine_configs('regularized', 'careful')
            ]
    
    elif data_size < 10000:
        # 中等数据集
        if complexity == 'low':
            return [
                combine_configs('base', 'standard'),
                combine_configs('large', 'fast')
            ]
        elif complexity == 'medium':
            return [
                combine_configs('base', 'standard'),
                combine_configs('large', 'standard'),
                combine_configs('deep', 'standard')
            ]
        else:  # high
            return [
                combine_configs('large', 'standard'),
                combine_configs('deep', 'standard'),
                combine_configs('wide', 'standard')
            ]
    
    else:
        # 大数据集
        if complexity == 'low':
            return [
                combine_configs('base', 'fast'),
                combine_configs('large', 'fast')
            ]
        elif complexity == 'medium':
            return [
                combine_configs('large', 'standard'),
                combine_configs('deep', 'standard'),
                combine_configs('wide', 'fast')
            ]
        else:  # high
            return [
                combine_configs('large', 'standard'),
                combine_configs('deep', 'standard'),
                combine_configs('wide', 'standard'),
                combine_configs('deep', 'careful')
            ]


def print_config_summary(config: Dict[str, Any]):
    """
    打印配置摘要
    
    参数:
    ----
    config: Dict[str, Any]
        配置字典
    """
    print("模型配置摘要:")
    print(f"  原子特征维度: {config.get('atom_fea_len', 'N/A')}")
    print(f"  邻居特征维度: {config.get('nbr_fea_len', 'N/A')}")
    print(f"  晶体卷积层数: {config.get('crystal_conv_num', 'N/A')}")
    print(f"  分子卷积层数: {config.get('molecule_conv_num', 'N/A')}")
    print(f"  融合隐藏层维度: {config.get('fusion_hidden_dim', 'N/A')}")
    print(f"  融合层数: {config.get('fusion_num_layers', 'N/A')}")
    print(f"  Dropout概率: {config.get('drop_prob', 'N/A')}")
    
    print("\n训练配置摘要:")
    print(f"  优化器: {config.get('optimizer', {}).get('type', 'N/A')}")
    print(f"  学习率: {config.get('optimizer', {}).get('lr', 'N/A')}")
    print(f"  权重衰减: {config.get('optimizer', {}).get('weight_decay', 'N/A')}")
    print(f"  学习率调度器: {config.get('scheduler', {}).get('type', 'N/A')}")
    print(f"  损失函数: {config.get('criterion', {}).get('type', 'N/A')}")
    print(f"  训练轮数: {config.get('num_epochs', 'N/A')}")
    print(f"  批次大小: {config.get('batch_size', 'N/A')}")


if __name__ == "__main__":
    """测试配置模块"""
    import numpy as np
    
    print("=== 测试配置模块 ===\n")
    
    # 测试获取配置
    print("1. 获取基础配置:")
    base_config = get_model_config('base')
    print(f"   原子特征维度: {base_config['atom_fea_len']}")
    print(f"   融合隐藏层维度: {base_config['fusion_hidden_dim']}")
    
    print("\n2. 获取训练配置:")
    standard_config = get_training_config('standard')
    print(f"   优化器: {standard_config['optimizer']['type']}")
    print(f"   学习率: {standard_config['optimizer']['lr']}")
    
    print("\n3. 组合配置:")
    combined = combine_configs('base', 'standard')
    print(f"   模型配置 + 训练配置 = {len(combined)} 个参数")
    
    print("\n4. 随机配置:")
    random_config = generate_random_config(seed=42)
    print(f"   随机生成的原子特征维度: {random_config['atom_fea_len']}")
    
    print("\n5. 配置推荐:")
    recommendations = get_config_recommendations(data_size=5000, complexity='medium')
    print(f"   为中等数据量和复杂度推荐 {len(recommendations)} 个配置")
    
    print("\n6. 配置摘要:")
    print_config_summary(combined)
    
    print("\n=== 配置模块测试完成 ===")