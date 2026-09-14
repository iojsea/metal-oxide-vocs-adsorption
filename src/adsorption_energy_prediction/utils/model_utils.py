"""
模型工具模块

该模块提供模型相关的工具函数，包括模型保存、加载、参数统计等功能。
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Union, Tuple
import torch
import torch.nn as nn
import numpy as np
from datetime import datetime


def count_model_parameters(model: nn.Module) -> Dict[str, Any]:
    """
    统计模型参数数量
    
    Args:
        model: PyTorch模型
    
    Returns:
        参数字典，包含总参数数、可训练参数数、不可训练参数数等
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params
    
    # 按层统计参数
    layer_params = {}
    for name, param in model.named_parameters():
        layer_name = name.split('.')[0]
        if layer_name not in layer_params:
            layer_params[layer_name] = 0
        layer_params[layer_name] += param.numel()
    
    return {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'non_trainable_params': non_trainable_params,
        'layer_params': layer_params,
        'model_size_mb': total_params * 4 / (1024 * 1024)  # 假设float32，每个参数4字节
    }


def analyze_model_complexity(model: nn.Module, input_shapes: List[tuple]) -> Dict[str, Any]:
    """
    分析模型复杂度，包括计算量和内存使用
    
    Args:
        model: PyTorch模型
        input_shapes: 输入张量的形状列表
    
    Returns:
        复杂度分析结果
    """
    # 统计参数
    param_stats = count_model_parameters(model)
    
    # 计算FLOPs（简化估算）
    # 这里使用一个简化的方法，实际应用中可能需要更精确的工具
    total_flops = 0
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            # 卷积层FLOPs估算
            if hasattr(module, 'weight'):
                kernel_flops = module.weight.numel()
                output_size = 1
                for s in input_shapes[0]:
                    output_size *= s
                total_flops += kernel_flops * output_size
        elif isinstance(module, nn.Linear):
            # 全连接层FLOPs
            if hasattr(module, 'weight'):
                total_flops += module.weight.numel()
    
    return {
        'parameters': param_stats,
        'estimated_flops': total_flops,
        'input_shapes': input_shapes,
        'complexity_score': total_flops + param_stats['total_params']
    }


def save_model_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    metrics: Dict[str, float],
    filepath: str,
    additional_info: Optional[Dict[str, Any]] = None
) -> None:
    """
    保存模型检查点
    
    Args:
        model: 要保存的模型
        optimizer: 优化器
        epoch: 当前训练周期
        loss: 当前损失值
        metrics: 评估指标字典
        filepath: 保存路径
        additional_info: 额外的保存信息
    """
    # 确保目录存在
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'metrics': metrics,
        'model_parameters': count_model_parameters(model)
    }
    
    if additional_info:
        checkpoint.update(additional_info)
    
    try:
        torch.save(checkpoint, filepath)
    except Exception as e:
        raise IOError(f"保存模型检查点失败: {filepath} - {str(e)}")


def load_model_checkpoint(
    filepath: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str = 'cpu'
) -> Dict[str, Any]:
    """
    加载模型检查点
    
    Args:
        filepath: 检查点文件路径
        model: 要加载的模型
        optimizer: 优化器（可选）
        device: 设备（cpu或cuda）
    
    Returns:
        检查点信息字典
    """
    try:
        checkpoint = torch.load(filepath, map_location=device)
        
        # 加载模型状态
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # 加载优化器状态（如果提供）
        if optimizer and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        return checkpoint
        
    except FileNotFoundError:
        raise FileNotFoundError(f"检查点文件不存在: {filepath}")
    except Exception as e:
        raise ValueError(f"加载检查点失败: {filepath} - {str(e)}")


def compare_models(
    model1: nn.Module,
    model2: nn.Module,
    model1_name: str = "Model1",
    model2_name: str = "Model2"
) -> Dict[str, Any]:
    """
    比较两个模型的参数和结构
    
    Args:
        model1: 第一个模型
        model2: 第二个模型
        model1_name: 第一个模型的名称
        model2_name: 第二个模型的名称
    
    Returns:
        比较结果字典
    """
    stats1 = count_model_parameters(model1)
    stats2 = count_model_parameters(model2)
    
    comparison = {
        model1_name: stats1,
        model2_name: stats2,
        'comparison': {
            'param_ratio': stats1['total_params'] / stats2['total_params'] if stats2['total_params'] > 0 else float('inf'),
            'trainable_param_ratio': stats1['trainable_params'] / stats2['trainable_params'] if stats2['trainable_params'] > 0 else float('inf'),
            'size_ratio': stats1['model_size_mb'] / stats2['model_size_mb'] if stats2['model_size_mb'] > 0 else float('inf')
        }
    }
    
    return comparison


def plot_model_architecture(
    model: nn.Module,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 8)
) -> None:
    """
    可视化模型架构和参数分布
    
    Args:
        model: PyTorch模型
        save_path: 保存图表的路径，如果为None则显示图表
        figsize: 图表大小
    """
    # 设置中文字体支持
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 获取模型参数统计
    param_stats = count_model_parameters(model)
    layer_params = param_stats['layer_params']
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle(f'Model Architecture Analysis: {model.__class__.__name__}', fontsize=16)
    
    # 参数分布饼图
    ax = axes[0, 0]
    param_types = ['Trainable', 'Non-trainable']
    param_counts = [param_stats['trainable_params'], param_stats['non_trainable_params']]
    colors = ['lightblue', 'lightcoral']
    
    ax.pie(param_counts, labels=param_types, colors=colors, autopct='%1.1f%%', startangle=90)
    ax.set_title('Parameter Distribution')
    
    # 各层参数柱状图
    ax = axes[0, 1]
    if layer_params:
        layers = list(layer_params.keys())
        params = list(layer_params.values())
        
        ax.bar(layers, params, color='skyblue', alpha=0.7)
        ax.set_title('Parameters by Layer')
        ax.set_xlabel('Layer')
        ax.set_ylabel('Parameter Count')
        ax.tick_params(axis='x', rotation=45)
    
    # 模型大小信息
    ax = axes[1, 0]
    ax.axis('off')
    info_text = f"""
    Model Statistics:
    Total Parameters: {param_stats['total_params']:,}
    Trainable Parameters: {param_stats['trainable_params']:,}
    Non-trainable Parameters: {param_stats['non_trainable_params']:,}
    Model Size: {param_stats['model_size_mb']:.2f} MB
    """
    ax.text(0.1, 0.5, info_text, fontsize=12, verticalalignment='center',
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.5))
    
    # 空白子图
    ax = axes[1, 1]
    ax.axis('off')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def get_model_summary(model: nn.Module, input_size: tuple, device: str = 'cpu') -> str:
    """
    获取模型摘要信息
    
    Args:
        model: PyTorch模型
        input_size: 输入张量大小
        device: 设备类型
    
    Returns:
        模型摘要字符串
    """
    def register_hook(module):
        def hook(module, input, output):
            class_name = str(module.__class__).split('.')[-1].split("'")[0]
            module_idx = len(summary)
            
            m_key = f"{class_name}-{module_idx+1}"
            summary[m_key] = {
                'input_shape': list(input[0].size()),
                'output_shape': list(output.size()),
                'nb_params': sum(p.numel() for p in module.parameters())
            }
        
        if not isinstance(module, nn.Sequential) and not isinstance(module, nn.ModuleList) and module != model:
            hooks.append(module.register_forward_hook(hook))
    
    # 创建输入张量
    if isinstance(input_size, tuple):
        x = torch.randn(1, *input_size).to(device)
    else:
        x = [torch.randn(1, *size).to(device) for size in input_size]
    
    # 注册钩子
    summary = {}
    hooks = []
    
    model.apply(register_hook)
    
    # 前向传播
    model(x)
    
    # 移除钩子
    for h in hooks:
        h.remove()
    
    # 生成摘要字符串
    summary_str = f"{'Layer':<20} {'Input Shape':<20} {'Output Shape':<20} {'Param #':<10}\n"
    summary_str += "="*70 + "\n"
    
    total_params = 0
    for layer, info in summary.items():
        summary_str += f"{layer:<20} {str(info['input_shape']):<20} {str(info['output_shape']):<20} {info['nb_params']:<10}\n"
        total_params += info['nb_params']
    
    summary_str += "="*70 + "\n"
    summary_str += f"Total params: {total_params:,}\n"
    summary_str += f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}\n"
    summary_str += f"Non-trainable params: {sum(p.numel() for p in model.parameters() if not p.requires_grad):,}\n"
    
    return summary_str


def freeze_model_layers(model: nn.Module, layer_names: List[str]) -> None:
    """
    冻结指定层的参数
    
    Args:
        model: PyTorch模型
        layer_names: 要冻结的层名称列表
    """
    for name, param in model.named_parameters():
        layer_name = name.split('.')[0]
        if layer_name in layer_names:
            param.requires_grad = False


def unfreeze_model_layers(model: nn.Module, layer_names: List[str]) -> None:
    """
    解冻指定层的参数
    
    Args:
        model: PyTorch模型
        layer_names: 要解冻的层名称列表
    """
    for name, param in model.named_parameters():
        layer_name = name.split('.')[0]
        if layer_name in layer_names:
            param.requires_grad = True


def get_learning_rate(optimizer: torch.optim.Optimizer) -> float:
    """
    获取当前学习率
    
    Args:
        optimizer: PyTorch优化器
    
    Returns:
        当前学习率
    """
    for param_group in optimizer.param_groups:
        return param_group['lr']
    return 0.0


def set_learning_rate(optimizer: torch.optim.Optimizer, lr: float) -> None:
    """
    设置学习率
    
    Args:
        optimizer: PyTorch优化器
        lr: 新的学习率
    """
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def clip_gradients(model: nn.Module, max_norm: float = 1.0) -> float:
    """
    梯度裁剪
    
    Args:
        model: PyTorch模型
        max_norm: 最大梯度范数
    
    Returns:
        梯度范数
    """
    return torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)


if __name__ == '__main__':
    # 测试模型工具函数
    print("Testing model utility functions...")
    
    # 创建简单的测试模型
    class SimpleModel(nn.Module):
        def __init__(self):
            super(SimpleModel, self).__init__()
            self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
            self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
            self.fc1 = nn.Linear(64 * 28 * 28, 128)
            self.fc2 = nn.Linear(128, 10)
        
        def forward(self, x):
            x = torch.relu(self.conv1(x))
            x = torch.relu(self.conv2(x))
            x = x.view(x.size(0), -1)
            x = torch.relu(self.fc1(x))
            x = self.fc2(x)
            return x
    
    model = SimpleModel()
    
    # 测试参数统计
    param_stats = count_model_parameters(model)
    print(f"Model parameters: {param_stats}")
    
    # 测试模型摘要
    summary = get_model_summary(model, (1, 28, 28))
    print(f"Model summary:\n{summary}")
    
    print("Model utility functions tested successfully!")