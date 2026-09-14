

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
迁移学习脚本

该脚本用于加载预训练模型并在新数据集上进行微调，支持迁移学习。
"""

import os
import sys
import json
import logging
import argparse
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.model_selection import train_test_split
from typing import Dict, List, Tuple, Optional

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from adsorption_energy_prediction.training.trainer import create_trainer
from adsorption_energy_prediction.data.dataset import AdsorptionDataset, AdsorptionDataModule
from adsorption_energy_prediction.models.adsorption_model import AdsorptionEnergyPredictor
from adsorption_energy_prediction.config.config import load_config

# 设置日志配置
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('transfer_learning.log', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)


def set_random_seed(seed: int = 42):
    """
    设置随机种子以确保结果可复现
    
    参数:
    ----
    seed: int
        随机种子值，默认为42
    """
    import random
    
    # 设置Python随机种子
    random.seed(seed)
    
    # 设置NumPy随机种子
    np.random.seed(seed)
    
    # 设置PyTorch随机种子
    torch.manual_seed(seed)
    
    # 如果使用CUDA，设置CUDA随机种子
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    # 设置确定性算法（可选，可能会降低性能）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    logger.info(f"随机种子已设置为: {seed}")
    logger.info("确定性模式已启用，训练结果将可复现")


def parse_args():    
    """
    解析命令行参数
    """
    parser = argparse.ArgumentParser(description='迁移学习参数配置')
    parser.add_argument('--config', type=str, default='config.json',
                        help='配置文件路径')
    parser.add_argument('--pretrained-model', type=str, required=True,
                        help='预训练模型路径')
    parser.add_argument('--new-data', type=str, required=True,
                        help='新数据集JSON文件路径')
    parser.add_argument('--crystal-graph-dir', type=str, required=True,
                        help='晶体图数据目录')
    parser.add_argument('--molecule-graph-dir', type=str, required=True,
                        help='分子图数据目录')
    parser.add_argument('--output-dir', type=str, default='./transfer_learning_results',
                        help='输出目录')
    parser.add_argument('--freeze-layers', type=int, default=0,
                        help='要冻结的卷积层数（同时应用于晶体和分子网络）')
    parser.add_argument('--freeze-crystal-layers', type=int, default=0,
                        help='要冻结的晶体卷积层数')
    parser.add_argument('--freeze-molecule-layers', type=int, default=0,
                        help='要冻结的分子卷积层数')
    parser.add_argument('--freeze-feature-extractor', action='store_true',
                        help='冻结特征提取器（晶体和分子网络），只训练融合网络')
    parser.add_argument('--freeze-fusion', action='store_true',
                        help='冻结融合网络，只训练特征提取器')
    parser.add_argument('--freeze-base', action='store_true',
                        help='冻结整个基础网络（不推荐，会导致模型无法训练）')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='批次大小')
    parser.add_argument('--epochs', type=int, default=100,
                        help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.0001,
                        help='学习率')
    parser.add_argument('--device', type=str, default='cuda', help='设备选择 (cuda 或 cpu)')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子，用于确保结果可复现')
    return parser.parse_args()


def load_pretrained_model(pretrained_path: str, config: Dict) -> AdsorptionEnergyPredictor:
    """
    加载预训练模型
    
    参数:
        pretrained_path: 预训练模型路径
        config: 模型配置
    
    返回:
        AdsorptionEnergyPredictor: 加载了预训练权重的模型
    """
    logger.info(f"加载预训练模型: {pretrained_path}")
    
    # 创建模型实例
    model = AdsorptionEnergyPredictor(
        atom_fea_len=config['model']['atom_fea_len'],
        crystal_nbr_fea_len=config['model']['crystal_nbr_fea_len'],
        molecule_nbr_fea_len=config['model']['molecule_nbr_fea_len'],
        crystal_conv_num=config['model']['crystal_conv_num'],
        molecule_conv_num=config['model']['molecule_conv_num'],
        fusion_hidden_dim=config['model']['fusion_hidden_dim'],
        fusion_num_layers=config['model']['fusion_num_layers']
    )
    
    # 加载预训练权重
    checkpoint = torch.load(pretrained_path, map_location='cpu')
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    logger.info("预训练模型加载成功")
    return model


def freeze_model_layers(model: nn.Module, freeze_layers: int = 0, 
                        freeze_crystal_layers: int = 0, freeze_molecule_layers: int = 0,
                        freeze_feature_extractor: bool = False, freeze_fusion: bool = False,
                        freeze_base: bool = False) -> None:
    """
    冻结模型层 - 支持多种冻结策略
    
    参数:
        model: 模型实例
        freeze_layers: 要冻结的卷积层数（同时应用于晶体和分子网络）
        freeze_crystal_layers: 要冻结的晶体卷积层数
        freeze_molecule_layers: 要冻结的分子卷积层数
        freeze_feature_extractor: 是否冻结特征提取器（晶体和分子网络），只训练融合网络
        freeze_fusion: 是否冻结融合网络，只训练特征提取器
        freeze_base: 是否冻结整个基础网络（不推荐）
    """
    # 记录冻结策略
    logger.info("=" * 60)
    logger.info("模型冻结策略:")
    
    # 策略1: 冻结整个基础网络（不推荐）
    if freeze_base:
        logger.warning("⚠️  冻结整个基础网络 - 这会导致模型无法训练！")
        logger.warning("⚠️  建议使用其他冻结策略")
        for param in model.parameters():
            param.requires_grad = False
        logger.info("  ✓ 已冻结所有模型参数")
        logger.info("=" * 60)
        return
    
    # 策略2: 冻结特征提取器，只训练融合网络（推荐用于小数据集）
    if freeze_feature_extractor:
        logger.info("  策略: 冻结特征提取器，只训练融合网络")
        logger.info("  - 冻结晶体图网络的所有层")
        for param in model.crystal_net.parameters():
            param.requires_grad = False
        logger.info("  - 冻结分子图网络的所有层")
        for param in model.molecule_net.parameters():
            param.requires_grad = False
        logger.info("  ✓ 融合网络保持可训练")
        logger.info("=" * 60)
        return
    
    # 策略3: 冻结融合网络，只训练特征提取器
    if freeze_fusion:
        logger.info("  策略: 冻结融合网络，只训练特征提取器")
        logger.info("  - 冻结融合网络的所有层")
        for param in model.fusion_net.parameters():
            param.requires_grad = False
        logger.info("  ✓ 晶体图网络保持可训练")
        logger.info("  ✓ 分子图网络保持可训练")
        logger.info("=" * 60)
        return
    
    # 策略4: 部分冻结卷积层
    total_frozen = 0
    
    # 处理晶体网络冻结
    crystal_freeze_count = max(freeze_layers, freeze_crystal_layers)
    if crystal_freeze_count > 0:
        logger.info(f"  策略: 部分冻结卷积层")
        logger.info(f"  - 冻结晶体图网络的前 {crystal_freeze_count} 层")
        for i, conv in enumerate(model.crystal_net.convs):
            if i < crystal_freeze_count:
                for param in conv.parameters():
                    param.requires_grad = False
                total_frozen += 1
        logger.info(f"    ✓ 已冻结 {min(crystal_freeze_count, len(model.crystal_net.convs))} 层")
    
    # 处理分子网络冻结
    molecule_freeze_count = max(freeze_layers, freeze_molecule_layers)
    if molecule_freeze_count > 0:
        if crystal_freeze_count == 0:
            logger.info(f"  策略: 部分冻结卷积层")
        logger.info(f"  - 冻结分子图网络的前 {molecule_freeze_count} 层")
        for i, conv in enumerate(model.molecule_net.convs):
            if i < molecule_freeze_count:
                for param in conv.parameters():
                    param.requires_grad = False
                total_frozen += 1
        logger.info(f"    ✓ 已冻结 {min(molecule_freeze_count, len(model.molecule_net.convs))} 层")
    
    # 如果没有指定任何冻结策略
    if total_frozen == 0:
        logger.info("  策略: 不冻结任何层")
        logger.info("  ✓ 所有模型参数都可训练")
    
    logger.info("=" * 60)
    
    # 打印可训练参数统计
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    
    logger.info(f"参数统计:")
    logger.info(f"  总参数数: {total_params:,}")
    logger.info(f"  可训练参数: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")
    logger.info(f"  冻结参数: {frozen_params:,} ({100*frozen_params/total_params:.2f}%)")
    logger.info("=" * 60)


def prepare_data(data_path: str, crystal_graph_dir: str, molecule_graph_dir: str, batch_size: int = 32) -> AdsorptionDataModule:
    """
    准备数据
    
    参数:
        data_path: 数据集JSON文件路径
        crystal_graph_dir: 晶体图数据目录
        molecule_graph_dir: 分子图数据目录
        batch_size: 批次大小
    
    返回:
        AdsorptionDataModule: 数据模块
    """
    logger.info(f"加载数据集: {data_path}")
    
    # 创建数据模块
    data_module = AdsorptionDataModule(
        data_file=data_path,
        crystal_graph_dir=crystal_graph_dir,
        molecule_graph_dir=molecule_graph_dir,
        batch_size=batch_size,
        num_workers=0,  # Windows下建议使用0
        train_ratio=0.8,
        val_ratio=0.1
    )
    
    logger.info("数据集准备完成")
    return data_module


def main():
    """
    主函数
    """
    # 解析参数
    args = parse_args()
    
    # 设置随机种子以确保结果可复现
    set_random_seed(args.seed)
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载配置
    if os.path.exists(args.config):
        logger.info(f"加载配置文件: {args.config}")
        with open(args.config, 'r') as f:
            config = json.load(f)
    else:
        logger.error(f"配置文件不存在: {args.config}")
        sys.exit(1)
    
    # 更新配置
    config['training']['batch_size'] = args.batch_size
    config['training']['epochs'] = args.epochs
    config['training']['lr'] = args.lr
    config['training']['output_dir'] = args.output_dir
    config['device'] = args.device  # 添加设备配置
    
    # 保存更新后的配置
    updated_config_path = os.path.join(args.output_dir, 'transfer_learning_config.json')
    with open(updated_config_path, 'w') as f:
        json.dump(config, f, indent=4)
    
    logger.info("配置更新完成")
    
    # 加载预训练模型
    model = load_pretrained_model(args.pretrained_model, config)
    
    # 冻结指定层
    freeze_model_layers(model, 
                        freeze_layers=args.freeze_layers,
                        freeze_crystal_layers=args.freeze_crystal_layers,
                        freeze_molecule_layers=args.freeze_molecule_layers,
                        freeze_feature_extractor=args.freeze_feature_extractor,
                        freeze_fusion=args.freeze_fusion,
                        freeze_base=args.freeze_base)
    
    # 准备数据 - 使用命令行参数指定的图数据目录
    data_module = prepare_data(args.new_data, args.crystal_graph_dir, args.molecule_graph_dir, args.batch_size)
    
    # 创建训练器
    trainer = create_trainer(
        model=model,
        config=config
    )
    
    # 开始训练
    logger.info("开始迁移学习训练")
    # 获取数据加载器
    data_module.setup()
    train_loader = data_module.train_dataloader()
    val_loader = data_module.val_dataloader()
    
    # 检查数据加载器
    logger.info(f"训练数据加载器批次数量: {len(train_loader)}")
    logger.info(f"验证数据加载器批次数量: {len(val_loader)}")
    
    # 尝试加载一个批次的数据进行测试
    logger.info("测试数据加载...")
    for i, (features, labels) in enumerate(train_loader):
        logger.info(f"批次 {i+1} 数据类型:")
        logger.info(f"  features类型: {type(features)}")
        logger.info(f"  labels类型: {type(labels)}")
        logger.info(f"  labels形状: {labels.shape}")
        
        # 检查features字典中的键
        if isinstance(features, dict):
            logger.info(f"  features键: {list(features.keys())}")
            for key, value in features.items():
                if isinstance(value, torch.Tensor):
                    logger.info(f"    {key}形状: {value.shape}")
                elif isinstance(value, list):
                    logger.info(f"    {key}长度: {len(value)}, 元素类型: {type(value[0])}")
                    if value and isinstance(value[0], torch.Tensor):
                        logger.info(f"    {key}第一个元素形状: {value[0].shape}")
        
        # 只测试一个批次
        break
    
    logger.info("数据加载测试完成")
    
    # 训练模型 - 指定保存目录为输出目录
    trainer.train(train_loader, val_loader, config['training']['epochs'], save_dir=args.output_dir)
    
    # 加载最佳模型进行测试
    best_model_path = os.path.join(args.output_dir, 'best_model.pt')
    if os.path.exists(best_model_path):
        logger.info(f"加载最佳模型: {best_model_path}")
        checkpoint = torch.load(best_model_path, map_location=trainer.device)
        trainer.model.load_state_dict(checkpoint['model_state_dict'])
    else:
        logger.warning(f"最佳模型文件不存在: {best_model_path}")
    
    # 测试集评估
    logger.info("开始测试集评估")
    test_loader = data_module.test_dataloader()
    test_results = trainer.validate_epoch(test_loader)
    
    # 保存测试结果
    test_results_path = os.path.join(args.output_dir, 'test_results.json')
    with open(test_results_path, 'w') as f:
        json.dump(test_results, f, indent=4)
    
    logger.info(f"测试集评估完成")
    logger.info(f"测试损失: {test_results['loss']:.6f}")
    logger.info(f"测试MAE: {test_results['mae']:.6f}")
    logger.info(f"测试RMSE: {test_results['rmse']:.6f}")
    logger.info(f"测试R²: {test_results['r2']:.6f}")
    
    # 生成预测值与实际值对比图
    logger.info("生成预测值与实际值对比图")
    import matplotlib.pyplot as plt
    from sklearn.metrics import r2_score
    
    # 设置中文字体支持
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
    
    # 收集测试集的预测值和实际值
    train_preds = []
    train_labels = []
    test_preds = []
    test_labels = []
    
    trainer.model.eval()
    with torch.no_grad():
        # 获取训练集数据
        logger.info("处理训练集数据...")
        for features, labels in data_module.train_dataloader():
            features = trainer._move_to_device(features)
            preds = trainer._forward_pass(features)
            
            train_preds.extend(preds.cpu().numpy())
            train_labels.extend(labels.cpu().numpy())
        
        # 获取验证集数据并合并到测试集中
        logger.info("处理验证集数据并合并到测试集中...")
        for features, labels in data_module.val_dataloader():
            features = trainer._move_to_device(features)
            preds = trainer._forward_pass(features)
            
            test_preds.extend(preds.cpu().numpy())  # 合并到测试集预测值
            test_labels.extend(labels.cpu().numpy())  # 合并到测试集实际值
        
        # 获取测试集数据
        logger.info("处理测试集数据...")
        for features, labels in data_module.test_dataloader():
            features = trainer._move_to_device(features)
            preds = trainer._forward_pass(features)
            
            test_preds.extend(preds.cpu().numpy())
            test_labels.extend(labels.cpu().numpy())
            
    # 合并所有数据用于计算范围
    all_labels = np.concatenate([train_labels, test_labels]).flatten()
    all_preds = np.concatenate([train_preds, test_preds]).flatten()
    
    # 确保数据是一维数组
    train_labels = np.array(train_labels).flatten()
    train_preds = np.array(train_preds).flatten()
    test_labels = np.array(test_labels).flatten()
    test_preds = np.array(test_preds).flatten()
    
    # 计算各数据集的R²值
    train_r2 = r2_score(train_labels, train_preds)
    test_r2 = r2_score(test_labels, test_preds)
    all_r2 = r2_score(all_labels, all_preds)
    
    # 创建对比图
    plt.figure(figsize=(12, 8))  # 调整图表尺寸
    
    # 绘制x=y参考线
    min_val = min(np.min(all_labels), np.min(all_preds))
    max_val = max(np.max(all_labels), np.max(all_preds))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='理想拟合线 (y=x)')
    
    # 绘制各数据集的散点图
    plt.scatter(train_labels, train_preds, alpha=0.6, s=50, color='blue', label=f'训练集 (n={len(train_labels)})')
    plt.scatter(test_labels, test_preds, alpha=0.6, s=50, color='red', label=f'测试集 (含验证集) (n={len(test_labels)})')
    
    # 添加线性拟合线（基于所有数据）
    z = np.polyfit(all_labels, all_preds, 1)
    p = np.poly1d(z)
    plt.plot(all_labels, p(all_labels), 'g--', linewidth=2, label=f'线性拟合 (斜率={z[0]:.3f})')
    
    # 图表设置
    plt.xlabel('实际吸附能 (eV)', fontsize=12)  # 调整字体大小
    plt.ylabel('预测吸附能 (eV)', fontsize=12)  # 调整字体大小
    plt.title(f'预测值 vs 实际值散点图\n训练集 R$^2$ = {train_r2:.4f}, 测试集(含验证集) R$^2$ = {test_r2:.4f}', fontsize=14)  # 使用LaTeX格式的R²
    plt.legend(fontsize=10)  # 添加图例
    plt.grid(True, alpha=0.3)  # 调整网格透明度
    
    # 保存对比图
    all_comparison_plot_path = os.path.join(args.output_dir, 'prediction_vs_actual_all_data.png')
    plt.savefig(all_comparison_plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"全部数据的预测值与实际值对比图已保存到: {all_comparison_plot_path}")
    
    # 保存预测结果到xlsx文件
    logger.info("保存预测结果到xlsx文件...")
    
    # 加载原始数据以获取样本信息
    with open(args.new_data, 'r', encoding='utf-8') as f:
        original_data = json.load(f)
    
    # 处理新的数据格式（包含metadata和data键）
    if isinstance(original_data, dict) and 'data' in original_data:
        data_list = original_data['data']
    else:
        data_list = original_data
    
    # 创建数据集以获取索引映射
    full_dataset = AdsorptionDataset(
        args.new_data, args.crystal_graph_dir, args.molecule_graph_dir
    )
    
    # 重新划分数据集以获取索引
    dataset_size = len(full_dataset)
    train_size = int(0.8 * dataset_size)
    val_size = int(0.1 * dataset_size)
    test_size = dataset_size - train_size - val_size
    
    # 使用相同的随机种子划分数据集
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # 获取索引映射
    train_indices = train_dataset.indices
    val_indices = val_dataset.indices
    test_indices = test_dataset.indices
    
    # 合并验证集和测试集索引
    test_indices = val_indices + test_indices
    
    # 创建预测结果DataFrame
    results = []
    
    # 添加训练集结果
    for i, (idx, pred, actual) in enumerate(zip(train_indices, train_preds, train_labels)):
        item = data_list[idx]
        results.append({
            '索引': idx,
            '数据集': '训练集',
            '晶体': item['crystal'],
            '分子': item['molecule'],
            'Miller指数': f"({item['miller_h']}, {item['miller_k']}, {item['miller_l']})",
            '实际吸附能 (eV)': float(actual),
            '预测吸附能 (eV)': float(pred),
            '绝对误差 (eV)': abs(float(pred) - float(actual))
        })
    
    # 添加测试集结果（包含验证集）
    for i, (idx, pred, actual) in enumerate(zip(test_indices, test_preds, test_labels)):
        item = data_list[idx]
        results.append({
            '索引': idx,
            '数据集': '测试集',
            '晶体': item['crystal'],
            '分子': item['molecule'],
            'Miller指数': f"({item['miller_h']}, {item['miller_k']}, {item['miller_l']})",
            '实际吸附能 (eV)': float(actual),
            '预测吸附能 (eV)': float(pred),
            '绝对误差 (eV)': abs(float(pred) - float(actual))
        })
    
    # 创建DataFrame
    df = pd.DataFrame(results)
    
    # 按索引排序
    df = df.sort_values('索引').reset_index(drop=True)
    
    # 保存到xlsx文件
    xlsx_path = os.path.join(args.output_dir, 'prediction_results.xlsx')
    df.to_excel(xlsx_path, index=False, engine='openpyxl')
    
    logger.info(f"预测结果已保存到: {xlsx_path}")
    logger.info(f"  - 总样本数: {len(df)}")
    logger.info(f"  - 训练集样本数: {len(df[df['数据集'] == '训练集'])}")
    logger.info(f"  - 测试集样本数: {len(df[df['数据集'] == '测试集'])}")
    logger.info(f"  - 平均绝对误差: {df['绝对误差 (eV)'].mean():.4f} eV")
    
    logger.info("迁移学习训练完成")
    logger.info(f"结果保存在: {args.output_dir}")


if __name__ == "__main__":
    main()