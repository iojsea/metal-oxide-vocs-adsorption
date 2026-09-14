"""
配置文件模块

定义项目的所有配置参数，包括模型配置、训练配置、数据配置等
"""

import os
import json
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional, List
from pathlib import Path


@dataclass
class ModelConfig:
    """模型配置类"""
    # 基本模型参数
    atom_fea_len: int = 92  # 原子特征维度
    h_fea_len: int = 128    # 隐藏层特征维度
    n_fea: int = 256        # 融合特征维度
    n_conv: int = 3         # 图卷积层数
    n_h: int = 2            # 隐藏层数
    n_hidden: int = 3       # 融合网络隐藏层数
    
    # 激活函数和正则化
    activation: str = 'relu'
    dropout_rate: float = 0.1
    batch_norm: bool = True
    
    # 初始化参数
    weight_init: str = 'xavier_uniform'
    bias_init: str = 'zeros'


@dataclass
class TrainingConfig:
    """训练配置类"""
    # 基本训练参数
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    
    # 优化器参数
    optimizer: str = 'adam'
    momentum: float = 0.9  # 用于SGD
    betas: tuple = (0.9, 0.999)  # 用于Adam
    eps: float = 1e-8
    
    # 学习率调度
    scheduler: str = 'step'
    step_size: int = 30
    gamma: float = 0.1
    
    # 早停机制
    patience: int = 10
    min_delta: float = 0.001
    
    # 梯度裁剪
    grad_clip: Optional[float] = 1.0
    
    # 验证设置
    validation_split: float = 0.2
    validation_freq: int = 1  # 每多少个epoch验证一次
    
    # 模型保存
    save_best_only: bool = True
    save_freq: int = 10  # 每多少个epoch保存一次


@dataclass
class DataConfig:
    """数据配置类"""
    # 数据路径
    data_dir: str = 'data'
    crystal_dir: str = 'crystals'
    molecule_dir: str = 'molecules'
    pairs_file: str = 'adsorption_data.csv'
    
    # 特征提取参数
    max_num_nbr: int = 12      # 最大邻居数
    radius: float = 8.0        # 邻居搜索半径
    dmin: float = 0.0          # 最小距离
    step: float = 0.2          # 高斯扩展步长
    
    # 数据预处理
    normalize_features: bool = True
    feature_scaling: str = 'standard'  # 'standard', 'minmax', 'robust'
    
    # 数据增强
    augmentation: bool = False
    rotation_range: float = 15.0  # 旋转角度范围
    translation_range: float = 0.1  # 平移范围
    
    # 数据加载
    num_workers: int = 4
    pin_memory: bool = True
    prefetch_factor: int = 2


@dataclass
class PredictionConfig:
    """预测配置类"""
    # 模型加载
    model_path: str = 'trained_models/best_model.pth'
    
    # 预测参数
    batch_size: int = 64
    device: str = 'auto'  # 'auto', 'cpu', 'cuda'
    
    # 结果输出
    output_dir: str = 'predictions'
    save_predictions: bool = True
    save_plots: bool = True
    
    # 可视化参数
    plot_format: str = 'png'
    plot_dpi: int = 300
    figsize: tuple = (10, 6)
    
    # 评估指标
    calculate_metrics: bool = True
    confidence_intervals: bool = True
    
    # 后处理
    inverse_transform: bool = True
    rounding_precision: int = 4


@dataclass
class LoggingConfig:
    """日志配置类"""
    # 日志级别
    log_level: str = 'INFO'
    
    # 日志文件
    log_file: Optional[str] = 'logs/training.log'
    log_dir: str = 'logs'
    
    # 日志格式
    log_format: str = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    date_format: str = '%Y-%m-%d %H:%M:%S'
    
    # 控制台输出
    console_output: bool = True
    
    # 文件轮转
    max_log_size_mb: int = 100
    backup_count: int = 5
    
    # 特殊日志文件
    error_log_file: str = 'logs/errors.log'
    metrics_log_file: str = 'logs/metrics.log'


@dataclass
class SystemConfig:
    """系统配置类"""
    # 随机种子
    random_seed: int = 42
    
    # 设备设置
    device: str = 'auto'  # 'auto', 'cpu', 'cuda'
    gpu_id: int = 0
    
    # 内存设置
    max_memory_gb: Optional[float] = None
    
    # 多线程
    num_threads: int = 4
    
    # 缓存设置
    cache_dir: str = 'cache'
    clear_cache_on_start: bool = False
    
    # 临时文件
    temp_dir: str = 'temp'
    cleanup_temp: bool = True


class Config:
    """主配置类"""
    
    def __init__(
        self,
        model_config: Optional[ModelConfig] = None,
        training_config: Optional[TrainingConfig] = None,
        data_config: Optional[DataConfig] = None,
        prediction_config: Optional[PredictionConfig] = None,
        logging_config: Optional[LoggingConfig] = None,
        system_config: Optional[SystemConfig] = None,
        config_file: Optional[str] = None
    ):
        """
        初始化配置
        
        Args:
            model_config: 模型配置
            training_config: 训练配置
            data_config: 数据配置
            prediction_config: 预测配置
            logging_config: 日志配置
            system_config: 系统配置
            config_file: 配置文件路径
        """
        # 使用提供的配置或默认配置
        self.model = model_config or ModelConfig()
        self.training = training_config or TrainingConfig()
        self.data = data_config or DataConfig()
        self.prediction = prediction_config or PredictionConfig()
        self.logging = logging_config or LoggingConfig()
        self.system = system_config or SystemConfig()
        
        # 如果提供了配置文件，则加载配置
        if config_file and os.path.exists(config_file):
            self.load_from_file(config_file)
        
        # 确保必要的目录存在
        self._create_directories()
    
    def _create_directories(self) -> None:
        """创建必要的目录"""
        directories = [
            self.data.data_dir,
            self.logging.log_dir,
            self.system.cache_dir,
            self.system.temp_dir,
            self.prediction.output_dir,
        ]
        
        # 添加模型路径的目录（处理空路径情况）
        model_dir = os.path.dirname(self.prediction.model_path)
        if model_dir:  # 确保路径不为空
            directories.append(model_dir)
        
        for directory in directories:
            if directory and not os.path.exists(directory):
                os.makedirs(directory, exist_ok=True)
    
    def save_to_file(self, filepath: str) -> None:
        """
        保存配置到文件
        
        Args:
            filepath: 输出文件路径
        """
        config_dict = {
            'model': asdict(self.model),
            'training': asdict(self.training),
            'data': asdict(self.data),
            'prediction': asdict(self.prediction),
            'logging': asdict(self.logging),
            'system': asdict(self.system)
        }
        
        # 确保目录存在
        directory = os.path.dirname(filepath)
        if directory:  # 确保目录路径不为空
            os.makedirs(directory, exist_ok=True)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False)
    
    def load_from_file(self, filepath: str) -> None:
        """
        从文件加载配置
        
        Args:
            filepath: 配置文件路径
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"配置文件不存在: {filepath}")
        
        with open(filepath, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        
        # 更新各个配置
        if 'model' in config_dict:
            for key, value in config_dict['model'].items():
                if hasattr(self.model, key):
                    setattr(self.model, key, value)
        
        if 'training' in config_dict:
            for key, value in config_dict['training'].items():
                if hasattr(self.training, key):
                    setattr(self.training, key, value)
        
        if 'data' in config_dict:
            for key, value in config_dict['data'].items():
                if hasattr(self.data, key):
                    setattr(self.data, key, value)
        
        if 'prediction' in config_dict:
            for key, value in config_dict['prediction'].items():
                if hasattr(self.prediction, key):
                    setattr(self.prediction, key, value)
        
        if 'logging' in config_dict:
            for key, value in config_dict['logging'].items():
                if hasattr(self.logging, key):
                    setattr(self.logging, key, value)
        
        if 'system' in config_dict:
            for key, value in config_dict['system'].items():
                if hasattr(self.system, key):
                    setattr(self.system, key, value)
    
    def update_from_args(self, args) -> None:
        """
        从命令行参数更新配置
        
        Args:
            args: 命令行参数对象
        """
        # 更新训练配置
        if hasattr(args, 'epochs') and args.epochs is not None:
            self.training.epochs = args.epochs
        
        if hasattr(args, 'batch_size') and args.batch_size is not None:
            self.training.batch_size = args.batch_size
        
        if hasattr(args, 'learning_rate') and args.learning_rate is not None:
            self.training.learning_rate = args.learning_rate
        
        if hasattr(args, 'weight_decay') and args.weight_decay is not None:
            self.training.weight_decay = args.weight_decay
        
        # 更新模型配置
        if hasattr(args, 'atom_fea_len') and args.atom_fea_len is not None:
            self.model.atom_fea_len = args.atom_fea_len
        
        if hasattr(args, 'h_fea_len') and args.h_fea_len is not None:
            self.model.h_fea_len = args.h_fea_len
        
        if hasattr(args, 'n_conv') and args.n_conv is not None:
            self.model.n_conv = args.n_conv
        
        # 更新系统配置
        if hasattr(args, 'device') and args.device is not None:
            self.system.device = args.device
        
        if hasattr(args, 'random_seed') and args.random_seed is not None:
            self.system.random_seed = args.random_seed
    
    def to_dict(self) -> Dict[str, Any]:
        """
        将配置转换为字典
        
        Returns:
            配置字典
        """
        return {
            'model': asdict(self.model),
            'training': asdict(self.training),
            'data': asdict(self.data),
            'prediction': asdict(self.prediction),
            'logging': asdict(self.logging),
            'system': asdict(self.system)
        }
    
    def __str__(self) -> str:
        """字符串表示"""
        config_str = "Configuration Summary:\n"
        config_str += "="*50 + "\n"
        
        for section_name, section_config in self.to_dict().items():
            config_str += f"\n{section_name.upper()} CONFIG:\n"
            config_str += "-"*30 + "\n"
            for key, value in section_config.items():
                config_str += f"{key}: {value}\n"
        
        return config_str


def create_default_config_file(filepath: str) -> None:
    """
    创建默认配置文件
    
    Args:
        filepath: 输出文件路径
    """
    config = Config()
    config.save_to_file(filepath)
    print(f"默认配置文件已创建: {filepath}")


def load_config(config_file: Optional[str] = None) -> Config:
    """
    加载配置
    
    Args:
        config_file: 配置文件路径，如果为None则使用默认配置
    
    Returns:
        配置对象
    """
    if config_file and os.path.exists(config_file):
        return Config(config_file=config_file)
    else:
        return Config()


if __name__ == '__main__':
    # 测试配置系统
    print("Testing configuration system...")
    
    # 创建默认配置
    config = Config()
    print(config)
    
    # 保存配置到文件
    test_config_file = 'test_config.json'
    config.save_to_file(test_config_file)
    
    # 从文件加载配置
    loaded_config = Config(config_file=test_config_file)
    print("\nLoaded configuration:")
    print(loaded_config)
    
    # 清理测试文件
    if os.path.exists(test_config_file):
        os.remove(test_config_file)
    
    print("Configuration system test completed!")