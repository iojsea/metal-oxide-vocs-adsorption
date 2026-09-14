"""
模型评估模块

该模块定义了模型评估和测试的流程，
包括各种评估指标的计算和结果可视化。
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score, 
    mean_absolute_percentage_error, max_error
)
from scipy import stats
import logging
import json
import os
from pathlib import Path
from torch.utils.data import DataLoader


class AdsorptionEvaluator:
    """吸附能预测模型评估器"""
    
    def __init__(self, model: torch.nn.Module, device: str = 'auto'):
        """
        初始化评估器
        
        参数:
        ----
        model: torch.nn.Module
            要评估的模型
        device: str
            计算设备 ('auto', 'cpu', 'cuda')
        """
        self.model = model
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.model.to(self.device)
        self.model.eval()
        
        self.logger = logging.getLogger(__name__)
        
    def evaluate(self, test_loader: DataLoader, save_dir: str = "evaluation_results") -> Dict[str, float]:
        """
        评估模型
        
        参数:
        ----
        test_loader: DataLoader
            测试数据加载器
        save_dir: str
            结果保存目录
            
        返回:
        ----
        Dict[str, float]
            评估指标
        """
        self.logger.info("开始模型评估...")
        
        # 创建保存目录
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        # 获取预测结果
        predictions, targets, sample_info = self._get_predictions(test_loader)
        
        # 计算评估指标
        metrics = self._calculate_metrics(predictions, targets)
        
        # 保存评估结果
        self._save_results(predictions, targets, sample_info, metrics, save_dir)
        
        # 生成可视化图表
        self._plot_results(predictions, targets, metrics, save_dir)
        
        self.logger.info(f"评估完成，结果保存在: {save_dir}")
        return metrics
    
    def _get_predictions(self, test_loader: DataLoader) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
        """
        获取模型预测结果
        
        参数:
        ----
        test_loader: DataLoader
            测试数据加载器
            
        返回:
        ----
        Tuple[np.ndarray, np.ndarray, List[Dict]]
            预测值、真实值、样本信息
        """
        predictions = []
        targets = []
        sample_info = []
        
        self.model.eval()
        
        with torch.no_grad():
            for batch_idx, (features, batch_targets) in enumerate(test_loader):
                # 将数据移到设备上
                features = self._move_to_device(features)
                batch_targets = batch_targets.to(self.device)
                
                # 前向传播
                batch_predictions = self._forward_pass(features)
                
                # 记录结果
                predictions.extend(batch_predictions.squeeze().cpu().numpy())
                targets.extend(batch_targets.cpu().numpy())
                
                # 记录样本信息
                if 'crystal_id' in features:
                    for i in range(len(batch_targets)):
                        info = {
                            'crystal_id': features['crystal_id'][i] if 'crystal_id' in features else None,
                            'molecule_id': features['molecule_id'][i] if 'molecule_id' in features else None,
                            'miller_indices': features['miller_indices'][i].tolist() if 'miller_indices' in features else None
                        }
                        sample_info.append(info)
                
                if batch_idx % 10 == 0:
                    self.logger.info(f"处理批次 {batch_idx}/{len(test_loader)}")
        
        return np.array(predictions), np.array(targets), sample_info
    
    def _move_to_device(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """将特征数据移到设备上"""
        device_features = {}
        for key, value in features.items():
            if isinstance(value, torch.Tensor):
                device_features[key] = value.to(self.device)
            elif isinstance(value, list) and all(isinstance(v, torch.Tensor) for v in value):
                device_features[key] = [v.to(self.device) for v in value]
            else:
                device_features[key] = value
        return device_features
    
    def _forward_pass(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """前向传播"""
        return self.model(
            crystal_atom_fea=features['crystal_atom_fea'],
            crystal_nbr_fea=features['crystal_nbr_fea'],
            crystal_nbr_idx=features['crystal_nbr_fea_idx'],
            crystal_atom_idx=features['crystal_atom_idx'],
            molecule_atom_fea=features['molecule_atom_fea'],
            molecule_nbr_fea=features['molecule_nbr_fea'],
            molecule_nbr_idx=features['molecule_nbr_fea_idx'],
            molecule_atom_idx=features['molecule_atom_idx'],
            surface_features=features['surface_features']
        )
    
    def _calculate_metrics(self, predictions: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
        """
        计算评估指标
        
        参数:
        ----
        predictions: np.ndarray
            预测值
        targets: np.ndarray
            真实值
            
        返回:
        ----
        Dict[str, float]
            评估指标
        """
        # 基本回归指标
        mae = mean_absolute_error(targets, predictions)
        mse = mean_squared_error(targets, predictions)
        rmse = np.sqrt(mse)
        r2 = r2_score(targets, predictions)
        
        # 百分比误差
        try:
            mape = mean_absolute_percentage_error(targets, predictions) * 100
        except:
            mape = np.nan
        
        # 最大误差
        max_err = max_error(targets, predictions)
        
        # 统计指标
        residuals = predictions - targets
        mean_residual = np.mean(residuals)
        std_residual = np.std(residuals)
        
        # 相关性分析
        correlation, p_value = stats.pearsonr(targets, predictions)
        
        # 相对误差分析
        relative_errors = np.abs(residuals) / (np.abs(targets) + 1e-8)  # 避免除零
        mean_relative_error = np.mean(relative_errors) * 100
        
        # 误差分布分析
        error_percentiles = np.percentile(np.abs(residuals), [25, 50, 75, 90, 95])
        
        metrics = {
            'MAE': mae,
            'MSE': mse,
            'RMSE': rmse,
            'R2': r2,
            'MAPE': mape,
            'Max_Error': max_err,
            'Mean_Residual': mean_residual,
            'Std_Residual': std_residual,
            'Correlation': correlation,
            'P_Value': p_value,
            'Mean_Relative_Error': mean_relative_error,
            'Error_Q25': error_percentiles[0],
            'Error_Q50': error_percentiles[1],
            'Error_Q75': error_percentiles[2],
            'Error_Q90': error_percentiles[3],
            'Error_Q95': error_percentiles[4]
        }
        
        return metrics
    
    def _save_results(self, predictions: np.ndarray, targets: np.ndarray,
                     sample_info: List[Dict], metrics: Dict[str, float], save_dir: str):
        """保存评估结果"""
        # 保存指标 - 将numpy数据类型转换为Python原生类型
        metrics_path = os.path.join(save_dir, 'metrics.json')
        
        # 转换numpy数据类型为Python原生类型以便JSON序列化
        serializable_metrics = {}
        for key, value in metrics.items():
            if isinstance(value, (np.integer, np.int32, np.int64)):
                serializable_metrics[key] = int(value)
            elif isinstance(value, (np.floating, np.float32, np.float64)):
                serializable_metrics[key] = float(value)
            else:
                serializable_metrics[key] = value
        
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(serializable_metrics, f, indent=2, ensure_ascii=False)
        
        # 保存详细结果
        results_df = pd.DataFrame({
            'target': targets,
            'prediction': predictions,
            'residual': predictions - targets,
            'abs_error': np.abs(predictions - targets),
            'relative_error': np.abs(predictions - targets) / (np.abs(targets) + 1e-8) * 100
        })
        
        # 添加样本信息
        if sample_info:
            for key in sample_info[0].keys():
                results_df[key] = [info.get(key) for info in sample_info]
        
        results_path = os.path.join(save_dir, 'detailed_results.csv')
        results_df.to_csv(results_path, index=False, encoding='utf-8')
        
        self.logger.info(f"评估结果已保存到 {save_dir}")
    
    def _plot_results(self, predictions: np.ndarray, targets: np.ndarray, 
                     metrics: Dict[str, float], save_dir: str):
        """生成评估结果可视化图表"""
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. 预测值 vs 真实值散点图
        ax = axes[0, 0]
        ax.scatter(targets, predictions, alpha=0.6, s=30)
        
        # 添加完美预测线
        min_val = min(np.min(targets), np.min(predictions))
        max_val = max(np.max(targets), np.max(predictions))
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='完美预测')
        
        # 添加拟合线
        z = np.polyfit(targets, predictions, 1)
        p = np.poly1d(z)
        ax.plot(targets, p(targets), 'g-', linewidth=2, label=f'拟合线 (斜率={z[0]:.3f})')
        
        ax.set_xlabel('真实值 (eV)')
        ax.set_ylabel('预测值 (eV)')
        ax.set_title(f'预测值 vs 真实值\nR$^2$ = {metrics["R2"]:.4f}, 相关系数 = {metrics["Correlation"]:.4f}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 2. 残差图
        ax = axes[0, 1]
        residuals = predictions - targets
        ax.scatter(targets, residuals, alpha=0.6, s=30)
        ax.axhline(y=0, color='r', linestyle='--', linewidth=2)
        ax.set_xlabel('真实值 (eV)')
        ax.set_ylabel('残差 (eV)')
        ax.set_title(f'残差图\n均值 = {metrics["Mean_Residual"]:.4f}, 标准差 = {metrics["Std_Residual"]:.4f}')
        ax.grid(True, alpha=0.3)
        
        # 3. 残差分布直方图
        ax = axes[0, 2]
        ax.hist(residuals, bins=30, alpha=0.7, edgecolor='black')
        ax.axvline(x=0, color='r', linestyle='--', linewidth=2)
        ax.axvline(x=np.mean(residuals), color='g', linestyle='-', linewidth=2, label=f'均值 = {np.mean(residuals):.4f}')
        ax.set_xlabel('残差 (eV)')
        ax.set_ylabel('频次')
        ax.set_title('残差分布')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 4. 误差分布箱线图
        ax = axes[1, 0]
        abs_errors = np.abs(residuals)
        ax.boxplot(abs_errors, labels=['绝对误差'])
        ax.set_ylabel('绝对误差 (eV)')
        ax.set_title(f'绝对误差分布\nQ25 = {metrics["Error_Q25"]:.4f}, Q50 = {metrics["Error_Q50"]:.4f}, Q75 = {metrics["Error_Q75"]:.4f}')
        ax.grid(True, alpha=0.3)
        
        # 5. 相对误差分布
        ax = axes[1, 1]
        relative_errors = np.abs(residuals) / (np.abs(targets) + 1e-8) * 100
        ax.hist(relative_errors, bins=30, alpha=0.7, edgecolor='black')
        ax.axvline(x=np.mean(relative_errors), color='r', linestyle='--', linewidth=2, 
                  label=f'均值 = {np.mean(relative_errors):.2f}%')
        ax.set_xlabel('相对误差 (%)')
        ax.set_ylabel('频次')
        ax.set_title('相对误差分布')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 6. 误差统计信息
        ax = axes[1, 2]
        ax.axis('off')
        
        # 创建统计信息文本 - 使用英文避免中文字体问题
        stats_text = f"""
        Evaluation Metrics Summary
        
        Basic Metrics:
        MAE: {metrics['MAE']:.4f} eV
        RMSE: {metrics['RMSE']:.4f} eV
        R2: {metrics['R2']:.4f}
        MAPE: {metrics['MAPE']:.2f}%
        
        Error Distribution:
        Q25: {metrics['Error_Q25']:.4f} eV
        Q50: {metrics['Error_Q50']:.4f} eV
        Q75: {metrics['Error_Q75']:.4f} eV
        Q90: {metrics['Error_Q90']:.4f} eV
        Q95: {metrics['Error_Q95']:.4f} eV
        
        Correlation Analysis:
        Correlation: {metrics['Correlation']:.4f}
        P-value: {metrics['P_Value']:.2e}
        
        Sample Count: {len(targets)}
        """
        
        ax.text(0.1, 0.9, stats_text, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        
        # 保存图表
        plot_path = os.path.join(save_dir, 'evaluation_plots.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"评估图表已保存到: {plot_path}")
    
    def error_analysis(self, predictions: np.ndarray, targets: np.ndarray, 
                      save_dir: str = "error_analysis") -> Dict[str, Any]:
        """
        详细的误差分析
        
        参数:
        ----
        predictions: np.ndarray
            预测值
        targets: np.ndarray
            真实值
        save_dir: str
            保存目录
            
        返回:
        ----
        Dict[str, Any]
            误差分析结果
        """
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        residuals = predictions - targets
        abs_errors = np.abs(residuals)
        
        # 误差分段分析
        error_ranges = [
            (0, 0.1, "极低误差"),
            (0.1, 0.3, "低误差"),
            (0.3, 0.5, "中等误差"),
            (0.5, 1.0, "高误差"),
            (1.0, float('inf'), "极高误差")
        ]
        
        error_analysis = {}
        for min_err, max_err, label in error_ranges:
            mask = (abs_errors >= min_err) & (abs_errors < max_err)
            count = np.sum(mask)
            percentage = count / len(targets) * 100
            
            if count > 0:
                mean_target = np.mean(targets[mask])
                mean_pred = np.mean(predictions[mask])
                mean_abs_error = np.mean(abs_errors[mask])
            else:
                mean_target = mean_pred = mean_abs_error = np.nan
            
            error_analysis[label] = {
                'count': count,
                'percentage': percentage,
                'mean_target': mean_target,
                'mean_prediction': mean_pred,
                'mean_abs_error': mean_abs_error
            }
        
        # 保存误差分析结果 - 转换numpy数据类型为Python原生类型
        analysis_path = os.path.join(save_dir, 'error_analysis.json')
        
        # 转换numpy数据类型为Python原生类型以便JSON序列化
        serializable_error_analysis = {}
        for key, value in error_analysis.items():
            serializable_error_analysis[key] = {}
            for sub_key, sub_value in value.items():
                if isinstance(sub_value, (np.integer, np.int32, np.int64)):
                    serializable_error_analysis[key][sub_key] = int(sub_value)
                elif isinstance(sub_value, (np.floating, np.float32, np.float64)):
                    serializable_error_analysis[key][sub_key] = float(sub_value)
                else:
                    serializable_error_analysis[key][sub_key] = sub_value
        
        with open(analysis_path, 'w', encoding='utf-8') as f:
            json.dump(serializable_error_analysis, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"误差分析结果已保存到: {analysis_path}")
        return error_analysis
    
    def compare_models(self, models: Dict[str, torch.nn.Module], test_loader: DataLoader,
                      save_dir: str = "model_comparison") -> Dict[str, Dict[str, float]]:
        """
        比较多个模型
        
        参数:
        ----
        models: Dict[str, torch.nn.Module]
            模型字典，key为模型名称，value为模型
        test_loader: DataLoader
            测试数据加载器
        save_dir: str
            保存目录
            
        返回:
        ----
        Dict[str, Dict[str, float]]
            各模型的评估指标
        """
        Path(save_dir).mkdir(parents_ok=True, exist_ok=True)
        
        all_metrics = {}
        
        for model_name, model in models.items():
            self.logger.info(f"评估模型: {model_name}")
            
            # 临时替换模型
            original_model = self.model
            self.model = model
            
            # 评估模型
            metrics = self.evaluate(test_loader, os.path.join(save_dir, model_name))
            all_metrics[model_name] = metrics
            
            # 恢复原始模型
            self.model = original_model
        
        # 创建比较表格
        comparison_df = pd.DataFrame(all_metrics).T
        comparison_path = os.path.join(save_dir, 'model_comparison.csv')
        comparison_df.to_csv(comparison_path, encoding='utf-8')
        
        # 创建比较图表
        self._plot_model_comparison(all_metrics, save_dir)
        
        self.logger.info(f"模型比较结果已保存到: {save_dir}")
        return all_metrics
    
    def _plot_model_comparison(self, all_metrics: Dict[str, Dict[str, float]], save_dir: str):
        """绘制模型比较图表"""
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        model_names = list(all_metrics.keys())
        
        # 1. MAE比较
        ax = axes[0, 0]
        mae_values = [all_metrics[name]['MAE'] for name in model_names]
        bars = ax.bar(model_names, mae_values, alpha=0.7)
        ax.set_ylabel('MAE (eV)')
        ax.set_title('MAE比较')
        ax.grid(True, alpha=0.3)
        
        # 添加数值标签
        for bar, value in zip(bars, mae_values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{value:.3f}', ha='center', va='bottom')
        
        # 2. RMSE比较
        ax = axes[0, 1]
        rmse_values = [all_metrics[name]['RMSE'] for name in model_names]
        bars = ax.bar(model_names, rmse_values, alpha=0.7, color='orange')
        ax.set_ylabel('RMSE (eV)')
        ax.set_title('RMSE比较')
        ax.grid(True, alpha=0.3)
        
        for bar, value in zip(bars, rmse_values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{value:.3f}', ha='center', va='bottom')
        
        # 3. R2比较
        ax = axes[1, 0]
        r2_values = [all_metrics[name]['R2'] for name in model_names]
        bars = ax.bar(model_names, r2_values, alpha=0.7, color='green')
        ax.set_ylabel('R$^2$')
        ax.set_title('R$^2$比较')
        ax.grid(True, alpha=0.3)
        
        for bar, value in zip(bars, r2_values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{value:.3f}', ha='center', va='bottom')
        
        # 4. 综合评分
        ax = axes[1, 1]
        # 计算综合评分 (归一化后的指标)
        max_mae = max(mae_values)
        max_rmse = max(rmse_values)
        
        scores = []
        for name in model_names:
            metrics = all_metrics[name]
            # 综合评分 = 1 - (归一化MAE + 归一化RMSE + (1-R$^2$)) / 3
            score = 1 - ((metrics['MAE']/max_mae + metrics['RMSE']/max_rmse + (1-metrics['R2'])) / 3)
            scores.append(score)
        
        bars = ax.bar(model_names, scores, alpha=0.7, color='purple')
        ax.set_ylabel('综合评分')
        ax.set_title('综合评分比较 (越高越好)')
        ax.grid(True, alpha=0.3)
        
        for bar, value in zip(bars, scores):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        # 保存图表
        comparison_plot_path = os.path.join(save_dir, 'model_comparison.png')
        plt.savefig(comparison_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"模型比较图表已保存到: {comparison_plot_path}")


def create_evaluator(model: torch.nn.Module, device: str = 'auto') -> AdsorptionEvaluator:
    """
    根据配置创建评估器
    
    参数:
    ----
    model: torch.nn.Module
        要评估的模型
    device: str
        计算设备
        
    返回:
    ----
    AdsorptionEvaluator
        评估器
    """
    return AdsorptionEvaluator(model, device)


