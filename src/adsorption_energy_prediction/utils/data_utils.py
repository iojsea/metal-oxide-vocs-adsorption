"""
数据工具函数模块

提供数据处理、文件操作、可视化等实用功能
"""

import os
import json
import pickle
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Optional, Union, Tuple
from pathlib import Path


def setup_logging(
    log_level: str = "INFO",
    log_file: Optional[str] = None,
    format_string: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
) -> logging.Logger:
    """
    设置日志配置
    
    Args:
        log_level: 日志级别 (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: 日志文件路径，如果为None则只输出到控制台
        format_string: 日志格式字符串
    
    Returns:
        配置好的日志记录器
    """
    # 创建日志记录器
    logger = logging.getLogger('adsorption_prediction')
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # 清除现有的处理器
    logger.handlers.clear()
    
    # 创建格式化器
    formatter = logging.Formatter(format_string)
    
    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, log_level.upper()))
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # 文件处理器（如果指定了日志文件）
    if log_file:
        # 确保日志目录存在
        log_dir = os.path.dirname(log_file)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(getattr(logging, log_level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def load_json_file(file_path: str) -> Dict[str, Any]:
    """
    加载JSON文件
    
    Args:
        file_path: JSON文件路径
    
    Returns:
        解析后的JSON数据
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"JSON文件不存在: {file_path}")
    except json.JSONDecodeError as e:
        raise ValueError(f"JSON文件格式错误: {file_path} - {str(e)}")


def save_json_file(data: Dict[str, Any], file_path: str, indent: int = 2) -> None:
    """
    保存数据到JSON文件
    
    Args:
        data: 要保存的数据
        file_path: 输出文件路径
        indent: JSON格式化缩进
    """
    # 确保目录存在
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=indent, ensure_ascii=False)
    except Exception as e:
        raise IOError(f"保存JSON文件失败: {file_path} - {str(e)}")


def load_pickle_file(file_path: str) -> Any:
    """
    加载Pickle文件
    
    Args:
        file_path: Pickle文件路径
    
    Returns:
        反序列化后的数据
    """
    try:
        with open(file_path, 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Pickle文件不存在: {file_path}")
    except pickle.UnpicklingError as e:
        raise ValueError(f"Pickle文件格式错误: {file_path} - {str(e)}")


def save_pickle_file(data: Any, file_path: str) -> None:
    """
    保存数据到Pickle文件
    
    Args:
        data: 要保存的数据
        file_path: 输出文件路径
    """
    # 确保目录存在
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    try:
        with open(file_path, 'wb') as f:
            pickle.dump(data, f)
    except Exception as e:
        raise IOError(f"保存Pickle文件失败: {file_path} - {str(e)}")


def find_files_by_pattern(
    directory: str,
    pattern: str,
    recursive: bool = True
) -> List[str]:
    """
    根据模式查找文件
    
    Args:
        directory: 搜索目录
        pattern: 文件模式（如 "*.cif", "*.csv"）
        recursive: 是否递归搜索子目录
    
    Returns:
        匹配的文件路径列表
    """
    directory = Path(directory)
    
    if recursive:
        files = list(directory.rglob(pattern))
    else:
        files = list(directory.glob(pattern))
    
    return [str(f) for f in files]


def get_file_statistics(directory: str, extensions: List[str]) -> Dict[str, Any]:
    """
    获取目录中文件的统计信息
    
    Args:
        directory: 目标目录
        extensions: 要统计的文件扩展名列表
    
    Returns:
        文件统计信息字典
    """
    stats = {}
    
    for ext in extensions:
        files = find_files_by_pattern(directory, f"*{ext}")
        stats[ext] = {
            'count': len(files),
            'files': files,
            'total_size_mb': sum(os.path.getsize(f) for f in files) / (1024 * 1024)
        }
    
    return stats


def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 8)
) -> None:
    """
    绘制训练历史图表
    
    Args:
        history: 训练历史字典，包含损失和指标
        save_path: 保存图表的路径，如果为None则显示图表
        figsize: 图表大小
    """
    # 设置中文字体支持
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle('Training History', fontsize=16)
    
    epochs = range(1, len(history.get('train_loss', [])) + 1)
    
    # 训练损失和验证损失
    ax = axes[0, 0]
    if 'train_loss' in history:
        ax.plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    if 'val_loss' in history:
        ax.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    ax.set_title('Loss History')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # MAE指标
    ax = axes[0, 1]
    if 'val_mae' in history:
        ax.plot(epochs, history['val_mae'], 'g-', label='Validation MAE', linewidth=2)
        ax.set_title('Mean Absolute Error')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('MAE')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # RMSE指标
    ax = axes[1, 0]
    if 'val_rmse' in history:
        ax.plot(epochs, history['val_rmse'], 'm-', label='Validation RMSE', linewidth=2)
        ax.set_title('Root Mean Square Error')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('RMSE')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # R2指标
    ax = axes[1, 1]
    if 'val_r2' in history:
        ax.plot(epochs, history['val_r2'], 'c-', label='Validation R2', linewidth=2)
        ax.set_title('R-squared Score')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('R2')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        # 确保目录存在
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_prediction_results(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (15, 5)
) -> Dict[str, float]:
    """
    绘制预测结果分析图表
    
    Args:
        y_true: 真实值
        y_pred: 预测值
        save_path: 保存图表的路径，如果为None则显示图表
        figsize: 图表大小
    
    Returns:
        包含各种评估指标的字典
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    
    # 设置中文字体支持
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 计算指标
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    fig.suptitle('Prediction Results Analysis', fontsize=16)
    
    # 散点图
    ax = axes[0]
    ax.scatter(y_true, y_pred, alpha=0.6, s=50)
    
    # 添加完美预测线
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    
    ax.set_xlabel('True Values')
    ax.set_ylabel('Predicted Values')
    ax.set_title(f'Scatter Plot\nMAE: {mae:.3f}, RMSE: {rmse:.3f}, R2: {r2:.3f}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 残差图
    ax = axes[1]
    residuals = y_true - y_pred
    ax.scatter(y_pred, residuals, alpha=0.6, s=50)
    ax.axhline(y=0, color='r', linestyle='--', linewidth=2)
    ax.set_xlabel('Predicted Values')
    ax.set_ylabel('Residuals')
    ax.set_title('Residual Plot')
    ax.grid(True, alpha=0.3)
    
    # 分布图
    ax = axes[2]
    ax.hist(y_true, bins=30, alpha=0.7, label='True', density=True)
    ax.hist(y_pred, bins=30, alpha=0.7, label='Predicted', density=True)
    ax.set_xlabel('Value')
    ax.set_ylabel('Density')
    ax.set_title('Distribution Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        # 确保目录存在
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
    
    return {
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'residuals_mean': np.mean(residuals),
        'residuals_std': np.std(residuals)
    }


def create_data_summary_report(
    data: pd.DataFrame,
    output_path: str,
    title: str = "Data Summary Report"
) -> None:
    """
    创建数据摘要报告
    
    Args:
        data: 数据DataFrame
        output_path: 输出HTML文件路径
        title: 报告标题
    """
    import pandas_profiling as pp
    
    # 生成数据报告
    profile = pp.ProfileReport(data, title=title, explorative=True)
    
    # 保存报告
    profile.to_file(output_path)


def validate_cif_file(file_path: str) -> Dict[str, Any]:
    """
    验证CIF文件格式
    
    Args:
        file_path: CIF文件路径
    
    Returns:
        验证结果字典
    """
    result = {
        'valid': False,
        'error': None,
        'warnings': [],
        'info': {}
    }
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 基本格式检查
        if not content.strip():
            result['error'] = "文件为空"
            return result
        
        # 检查必要的CIF标签
        required_keywords = ['data_', '_atom_site_']
        found_keywords = []
        
        for keyword in required_keywords:
            if keyword in content:
                found_keywords.append(keyword)
        
        if not found_keywords:
            result['warnings'].append("未找到标准的CIF关键字")
        
        # 统计原子数量
        atom_lines = [line for line in content.split('\n') if line.strip() and not line.startswith('#')]
        atom_count = len([line for line in atom_lines if any(element in line for element in ['C ', 'H ', 'O ', 'N ', 'Si '])])
        
        result['info'] = {
            'file_size': os.path.getsize(file_path),
            'line_count': len(content.split('\n')),
            'atom_count': atom_count,
            'found_keywords': found_keywords
        }
        
        result['valid'] = True
        
    except FileNotFoundError:
        result['error'] = f"文件不存在: {file_path}"
    except Exception as e:
        result['error'] = f"验证失败: {str(e)}"
    
    return result


def get_system_info() -> Dict[str, Any]:
    """
    获取系统信息
    
    Returns:
        系统信息字典
    """
    import platform
    import psutil
    
    return {
        'platform': platform.system(),
        'platform_version': platform.version(),
        'architecture': platform.architecture(),
        'processor': platform.processor(),
        'memory_total_gb': psutil.virtual_memory().total / (1024**3),
        'memory_available_gb': psutil.virtual_memory().available / (1024**3),
        'cpu_count': psutil.cpu_count(),
        'python_version': platform.python_version()
    }


def set_random_seed(seed: int = 42) -> None:
    """
    设置随机种子以确保结果可重现
    
    Args:
        seed: 随机种子值
    """
    import random
    
    # Python随机种子
    random.seed(seed)
    
    # Numpy随机种子
    np.random.seed(seed)
    
    # PyTorch随机种子
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass  # PyTorch未安装时跳过
    
    # Python哈希种子
    os.environ['PYTHONHASHSEED'] = str(seed)


if __name__ == '__main__':
    # 测试工具函数
    print("Testing utility functions...")
    
    # 测试日志设置
    logger = setup_logging(log_level="DEBUG")
    logger.info("Logger setup successful")
    
    # 测试系统信息获取
    system_info = get_system_info()
    print(f"System info: {system_info}")
    
    # 测试随机种子设置
    set_random_seed(42)
    print("Random seed set to 42")
    
    print("All utility functions tested successfully!")