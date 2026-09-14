#!/usr/bin/env python3
"""
训练测试脚本 - 训练全部数据
"""

# 添加项目根目录到Python路径
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from Morgan指纹Shap分析.training import quick_train
import logging

# 设置日志级别为INFO以查看更多输出
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

print("开始训练全部数据...")

# 导入必要的库
import torch

# 创建配置用于训练全部数据
custom_config = {
    'model': {
        'atom_fea_len': 92,  # ✓ 与预处理数据一致
        'nbr_fea_len': 16,   # ✓ 与预处理数据一致
        'crystal_nbr_fea_len': 41,  # 晶体邻居特征维度
        'molecule_nbr_fea_len': 41,  # 分子邻居特征维度
        'crystal_conv_num': 2,
        'molecule_conv_num': 2,
        'fusion_hidden_dim': 128,
        'fusion_num_layers': 2,
        'drop_prob': 0.0,
    },
    'num_epochs': 200,  # 训练200个epoch
    'batch_size': 32,   # 标准批次大小
    'device': 'cpu',   # 强制使用CPU避免CUDA兼容性问题
    'optimizer': {
        'type': 'Adam',
        'lr': 1e-3,
        'weight_decay': 1e-5
    },
    'scheduler': {
        'type': 'StepLR',
        'step_size': 15,
        'gamma': 0.5
    },
    'criterion': {
        'type': 'MSELoss'
    },
    'data': {
        'data_file': 'src/adsorption_energy_prediction/data/adsorption_data.json',  # 使用全部数据
        'crystal_graph_dir': 'data/crystal_graphs',
        'molecule_graph_dir': 'data/molecule_graphs',
        'num_workers': 0,  # Windows下设置为0避免多进程问题
        'train_ratio': 0.8,
        'val_ratio': 0.1,
        'test_ratio': 0.1
    }
}

# 导入训练管道
from Morgan指纹Shap分析.training import create_pipeline, quick_train

# 创建带日期时间的输出目录
import os
from datetime import datetime

# 生成日期时间格式的目录名
current_time = datetime.now()
date_time_str = current_time.strftime('%Y%m%d_%H%M%S')
output_dir = f'training_results_{date_time_str}'
os.makedirs(output_dir, exist_ok=True)

print(f"训练结果将保存到目录: {output_dir}")

# 保存配置文件到结果目录
import json
config_file_path = os.path.join(output_dir, 'training_config.json')
with open(config_file_path, 'w', encoding='utf-8') as f:
    json.dump(custom_config, f, indent=2, ensure_ascii=False)
print(f"训练配置已保存到: {config_file_path}")

# 创建训练管道
pipeline = create_pipeline(custom_config, output_dir)

# 准备数据（这会初始化data_module）
pipeline.prepare_data()

print(f"开始训练，使用设备: {custom_config['device']}")
print(f"训练轮数: {custom_config['num_epochs']}")
print(f"批次大小: {custom_config['batch_size']}")
total_samples = len(pipeline.data_module.train_dataset) + len(pipeline.data_module.val_dataset) + len(pipeline.data_module.test_dataset)
print(f"总数据量: {total_samples} 个样本")

# 记录训练开始时间
import time
training_start_time = time.time()
start_time_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
print(f"训练开始时间: {start_time_str}")

# 运行完整训练流程
results = pipeline.run_complete_pipeline()

# 记录训练结束时间
training_end_time = time.time()
end_time_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
training_duration = training_end_time - training_start_time
training_duration_minutes = training_duration / 60

print('训练完成！')
print(f"训练结束时间: {end_time_str}")
print(f"训练耗时: {training_duration:.2f} 秒 ({training_duration_minutes:.2f} 分钟)")

# 生成训练总结报告
summary_report = f"""
# 吸附能预测模型训练总结报告

## 基本信息
- 训练日期时间: {date_time_str}
- 训练开始时间: {start_time_str}
- 训练结束时间: {end_time_str}
- 训练耗时: {training_duration:.2f} 秒 ({training_duration_minutes:.2f} 分钟)

## 模型配置
- 原子特征维度: {custom_config['model']['atom_fea_len']}
- 邻居特征维度: {custom_config['model']['nbr_fea_len']}
- 晶体邻居特征维度: {custom_config['model']['crystal_nbr_fea_len']}
- 分子邻居特征维度: {custom_config['model']['molecule_nbr_fea_len']}
- 晶体卷积层数: {custom_config['model']['crystal_conv_num']}
- 分子卷积层数: {custom_config['model']['molecule_conv_num']}
- 融合隐藏层维度: {custom_config['model']['fusion_hidden_dim']}
- 融合层数: {custom_config['model']['fusion_num_layers']}

## 训练参数
- 训练轮数: {custom_config['num_epochs']}
- 批次大小: {custom_config['batch_size']}
- 设备: {custom_config['device']}
- 优化器: {custom_config['optimizer']['type']} (lr={custom_config['optimizer']['lr']}, weight_decay={custom_config['optimizer']['weight_decay']})
- 学习率调度器: {custom_config['scheduler']['type']} (step_size={custom_config['scheduler']['step_size']}, gamma={custom_config['scheduler']['gamma']})
- 损失函数: {custom_config['criterion']['type']}

## 数据信息
- 总数据量: {total_samples} 个样本
- 训练集比例: {custom_config['data']['train_ratio']}
- 验证集比例: {custom_config['data']['val_ratio']}
- 测试集比例: {custom_config['data']['test_ratio']}
- 训练集样本数: {len(pipeline.data_module.train_dataset)}
- 验证集样本数: {len(pipeline.data_module.val_dataset)}
- 测试集样本数: {len(pipeline.data_module.test_dataset)}

## 输出目录
- 结果保存目录: {output_dir}
- 配置文件: training_config.json
- 时间信息: training_time_info.json
"""

# 保存训练总结报告
summary_report_path = os.path.join(output_dir, 'training_summary_report.md')
with open(summary_report_path, 'w', encoding='utf-8') as f:
    f.write(summary_report)
print(f"训练总结报告已保存到: {summary_report_path}")

# 保存训练时间信息到结果目录
time_info = {
    'start_time': start_time_str,
    'end_time': end_time_str,
    'duration_seconds': training_duration,
    'duration_minutes': training_duration_minutes
}
time_info_path = os.path.join(output_dir, 'training_time_info.json')
with open(time_info_path, 'w', encoding='utf-8') as f:
    json.dump(time_info, f, indent=2, ensure_ascii=False)
print(f"训练时间信息已保存到: {time_info_path}")
if results:
    if isinstance(results, tuple) and len(results) == 2:
        training_history, evaluation_results = results
        print(f'训练历史包含 {len(training_history)} 个指标')
        print(f'评估结果包含 {len(evaluation_results)} 个指标')
        
        # 显示最后几个epoch的结果
        if training_history and 'loss' in training_history:
            losses = training_history['loss'][-5:]  # 最后5个loss
            print(f'最后5个训练损失: {losses}')
        
        if evaluation_results:
            print(f'最终评估结果: {evaluation_results}')
            
            # 添加预测值与实际值的散点图 - 分别获取训练集和测试集结果
            import matplotlib.pyplot as plt
            import numpy as np
            import os
            import pandas as pd
            from sklearn.metrics import r2_score
            import torch
            from torch.utils.data import DataLoader
            
            # 设置中文字体
            plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False
            
            print("正在生成训练集和测试集的散点图...")
            
            # 获取训练集和测试集的预测结果
            try:
                # 获取数据加载器
                train_loader = pipeline.data_module.train_dataloader()
                test_loader = pipeline.data_module.test_dataloader()
                
                # 获取评估器
                evaluator = pipeline.evaluator
                
                # 获取训练集预测结果
                print("正在获取训练集预测结果...")
                train_predictions, train_targets, train_info = evaluator._get_predictions(train_loader)
                
                # 获取测试集预测结果（已有）
                print("正在获取测试集预测结果...")
                test_predictions, test_targets, test_info = evaluator._get_predictions(test_loader)
                
                # 创建散点图
                plt.figure(figsize=(12, 8))
                
                # 绘制x=y参考线
                all_targets = np.concatenate([train_targets, test_targets])
                all_predictions = np.concatenate([train_predictions, test_predictions])
                min_val = min(np.min(all_targets), np.min(all_predictions))
                max_val = max(np.max(all_targets), np.max(all_predictions))
                plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='理想拟合线 (y=x)')
                
                # 绘制训练集散点图
                plt.scatter(train_targets, train_predictions, alpha=0.6, s=50, color='blue', label=f'训练集 (n={len(train_targets)})')
                
                # 绘制测试集散点图
                plt.scatter(test_targets, test_predictions, alpha=0.6, s=50, color='red', label=f'测试集 (n={len(test_targets)})')
                
                # 计算R²值
                train_r2 = r2_score(train_targets, train_predictions)
                test_r2 = r2_score(test_targets, test_predictions)
                
                # 添加拟合线（基于所有数据）
                z = np.polyfit(all_targets, all_predictions, 1)
                p = np.poly1d(z)
                plt.plot(all_targets, p(all_targets), 'g--', linewidth=2, label=f'线性拟合 (斜率={z[0]:.3f})')
                
                # 图表设置
                plt.xlabel('实际吸附能 (eV)', fontsize=12)
                plt.ylabel('预测吸附能 (eV)', fontsize=12)
                plt.title(f'预测值 vs 实际值散点图\n训练集 R$^2$ = {train_r2:.4f}, 测试集 R$^2$ = {test_r2:.4f}', fontsize=14)
                plt.legend(fontsize=10)
                plt.grid(True, alpha=0.3)
                
                # 保存图表
                scatter_plot_path = os.path.join(output_dir, 'train_test_scatter_plot.png')
                plt.savefig(scatter_plot_path, dpi=300, bbox_inches='tight')
                plt.close()
                
                print(f'训练集和测试集散点图已保存到: {scatter_plot_path}')
                print(f'训练集数据点数量: {len(train_targets)}, R^2 值: {train_r2:.4f}')
                print(f'测试集数据点数量: {len(test_targets)}, R^2 值: {test_r2:.4f}')
                
                # 也保存详细结果到CSV文件
                results_df = pd.DataFrame({
                    'target': all_targets,
                    'prediction': all_predictions,
                    'dataset': ['训练集'] * len(train_targets) + ['测试集'] * len(test_targets)
                })
                
                detailed_results_path = os.path.join(output_dir, 'train_test_detailed_results.csv')
                results_df.to_csv(detailed_results_path, index=False, encoding='utf-8')
                print(f'详细结果已保存到: {detailed_results_path}')
                
            except Exception as e:
                print(f'生成散点图时出错: {str(e)}')
                import traceback
                traceback.print_exc()
                
                # 如果新方法失败，回退到使用现有的详细结果文件
                print("回退到使用现有的详细结果文件...")
                detailed_results_path = None
                for root, dirs, files in os.walk(output_dir):
                    for file in files:
                        if file == 'detailed_results.csv':
                            detailed_results_path = os.path.join(root, file)
                            break
                    if detailed_results_path:
                        break
                
                if detailed_results_path and os.path.exists(detailed_results_path):
                    print(f'使用现有的详细结果文件: {detailed_results_path}')
                    
                    # 读取CSV文件
                    results_df = pd.read_csv(detailed_results_path)
                    
                    if 'target' in results_df.columns and 'prediction' in results_df.columns:
                        # 提取真实值和预测值
                        y_true = results_df['target'].values
                        y_pred = results_df['prediction'].values
                        
                        # 创建散点图
                        plt.figure(figsize=(10, 8))
                        
                        # 绘制x=y参考线
                        min_val = min(np.min(y_true), np.min(y_pred))
                        max_val = max(np.max(y_true), np.max(y_pred))
                        plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='理想拟合线 (y=x)')
                        
                        # 绘制散点图
                        plt.scatter(y_true, y_pred, alpha=0.6, s=50, color='blue', label='预测结果')
                        
                        # 添加拟合线
                        z = np.polyfit(y_true, y_pred, 1)
                        p = np.poly1d(z)
                        plt.plot(y_true, p(y_true), 'g--', linewidth=2, label=f'线性拟合 (斜率={z[0]:.3f})')
                        
                        # 计算R²
                        r2 = r2_score(y_true, y_pred)
                        
                        # 图表设置
                        plt.xlabel('实际吸附能 (eV)', fontsize=12)
                        plt.ylabel('预测吸附能 (eV)', fontsize=12)
                        plt.title(f'预测值 vs 实际值散点图\nR$^2$ = {r2:.4f}', fontsize=14)
                        plt.legend(fontsize=10)
                        plt.grid(True, alpha=0.3)
                        
                        # 保存图表
                        scatter_plot_path = os.path.join(output_dir, 'prediction_scatter_plot.png')
                        plt.savefig(scatter_plot_path, dpi=300, bbox_inches='tight')
                        plt.close()
                        
                        print(f'散点图已保存到: {scatter_plot_path}')
                        print(f'数据点数量: {len(y_true)}')
                        print(f'R^2 值: {r2:.4f}')
                    else:
                        print('详细结果文件中缺少 target 或 prediction 列')
                else:
                    print('未找到详细结果文件，无法生成散点图')
                
    else:
        print(f'结果类型: {type(results)}')
else:
    print('训练失败或没有返回结果')