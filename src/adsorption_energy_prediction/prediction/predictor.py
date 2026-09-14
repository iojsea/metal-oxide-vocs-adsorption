"""
预测模块

该模块实现了模型的推理和预测功能，支持批量预测、单个预测以及
预测结果的可视化和分析。
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
import os
import json
from datetime import datetime
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 导入项目模块
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.adsorption_model import AdsorptionEnergyPredictor, create_model
from features.crystal_graph import CrystalGraphConverter
from features.molecule_graph import MoleculeGraphConverter
from data.data_processor import DataProcessor


class AdsorptionPredictor:
    """吸附能预测器 - 用于模型推理和预测"""
    
    def __init__(self, model_path: str, config_path: str = None, 
                 device: str = 'auto', atom_init_file: str = None):
        """
        初始化预测器
        
        参数:
        ----
        model_path: str
            模型文件路径
        config_path: str, optional
            配置文件路径
        device: str
            计算设备 ('auto', 'cpu', 'cuda')
        """
        self.model_path = model_path
        self.config_path = config_path
        self.device = self._setup_device(device)
        
        # 日志记录
        self.logger = logging.getLogger(__name__)
        
        # 先加载配置，再加载模型（因为模型加载需要配置）
        self.config = self._load_config()
        self.model = self._load_model()
        
        # 初始化特征提取器
        atom_init_file = atom_init_file or self.config.get('atom_init_file', 'atom_init.json')
        
        # 使用与模型配置一致的参数
        nbr_fea_len = self.config.get('nbr_fea_len', 41)
        max_nbr = self.config.get('max_nbr', 12)
        cutoff = self.config.get('cutoff', 8.0)
        
        # 计算正确的高斯步长，确保生成精确的nbr_fea_len个特征
        # 高斯滤波器的范围是 [dmin, dmax]，步长决定了滤波器的数量
        dmin = 0.0
        dmax = cutoff
        step = (dmax - dmin) / (nbr_fea_len - 1)  # 确保生成恰好nbr_fea_len个特征
        
        # 晶体图转换器使用配置的参数
        self.crystal_converter = CrystalGraphConverter(
            atom_init_file=atom_init_file,
            max_num_nbr=max_nbr,
            radius=cutoff,
            dmin=dmin,
            step=step  # 确保生成正确的邻居特征维度
        )
        
        # 分子图转换器也使用相同的邻居特征维度参数
        # 注意：分子通常使用较小的半径，但我们需要保持特征维度一致
        molecule_radius = min(cutoff, 5.0)  # 分子使用较小的半径
        molecule_step = (molecule_radius - dmin) / (nbr_fea_len - 1)  # 相同的逻辑
        self.molecule_converter = MoleculeGraphConverter(
            atom_init_file=atom_init_file,
            max_num_nbr=max_nbr,
            radius=molecule_radius,
            dmin=dmin,
            step=molecule_step  # 确保生成正确的邻居特征维度
        )
        
        # 预测历史
        self.prediction_history = []
        
    def _setup_device(self, device: str) -> torch.device:
        """设置计算设备"""
        if device == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            return torch.device(device)
    
    def _load_model(self) -> AdsorptionEnergyPredictor:
        """加载模型"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")
        
        try:
            # 加载检查点
            checkpoint = torch.load(self.model_path, map_location=self.device)
            
            # 优先使用当前配置中的模型参数，确保维度一致性
            model_config = self.config
            self.logger.info(f"使用当前配置创建模型: {model_config}")
            
            # 创建模型（使用正确的配置）
            model = create_model(model_config)
            
            # 加载模型状态
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            
            model.to(self.device)
            # 设置模型为评估模式，避免BatchNorm层在单样本时出错
            model.eval()
            
            self.logger.info(f"模型加载成功: {self.model_path}")
            return model
            
        except Exception as e:
            self.logger.error(f"模型加载失败: {str(e)}")
            raise
    
    def _load_config(self) -> Dict[str, Any]:
        """加载配置"""
        if self.config_path and os.path.exists(self.config_path):
            try:
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                self.logger.info(f"配置加载成功: {self.config_path}")
                return config
            except Exception as e:
                self.logger.warning(f"配置加载失败，使用默认配置: {str(e)}")
                return self._get_default_config()
        else:
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """获取默认配置 - 使用与训练时相同的配置"""
        return {
            'atom_fea_len': 92,
            'nbr_fea_len': 41,  # 邻居特征维度，与训练时一致
            'crystal_nbr_fea_len': 41,  # 晶体邻居特征维度
            'molecule_nbr_fea_len': 41,  # 分子邻居特征维度
            'crystal_conv_num': 2,
            'molecule_conv_num': 2,
            'fusion_hidden_dim': 128,
            'fusion_num_layers': 2,
            'drop_prob': 0.0,
            'max_nbr': 12,
            'cutoff': 8.0,
            'atom_init_file': 'atom_init.json',
            'surface_features': ['miller_h', 'miller_k', 'miller_l']
        }
    
    def predict_single(self, crystal_cif_path: str, molecule_cif_path: str,
                      surface_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        预测单个晶体-分子对的吸附能
        
        参数:
        ----
        crystal_cif_path: str
            晶体CIF文件路径
        molecule_cif_path: str
            分子CIF文件路径
        surface_info: Dict[str, Any]
            表面信息（包含晶面指数等）
            
        返回:
        ----
        Dict[str, Any]
            预测结果
        """
        try:
            # 提取晶体特征
            crystal_atom_fea, crystal_nbr_fea, crystal_nbr_idx, crystal_num_atoms = self.crystal_converter.cif_to_graph(crystal_cif_path)
            
            # 提取分子特征
            molecule_atom_fea, molecule_nbr_fea, molecule_nbr_idx, molecule_num_atoms = self.molecule_converter.cif_to_graph(molecule_cif_path)
            
            # 构建表面特征
            surface_features = self._build_surface_features(surface_info)
            
            # 转换为张量并移到设备上
            crystal_atom_fea = crystal_atom_fea.to(self.device)
            crystal_nbr_fea = crystal_nbr_fea.to(self.device)
            crystal_nbr_idx = crystal_nbr_idx.to(self.device)
            
            molecule_atom_fea = molecule_atom_fea.to(self.device)
            molecule_nbr_fea = molecule_nbr_fea.to(self.device)
            molecule_nbr_idx = molecule_nbr_idx.to(self.device)
            
            surface_features_tensor = torch.FloatTensor(surface_features).unsqueeze(0).to(self.device)
            
            # 创建原子索引 - 修复格式：使用列表中的张量
            crystal_atom_idx = [torch.arange(len(crystal_atom_fea)).to(self.device)]
            molecule_atom_idx = [torch.arange(len(molecule_atom_fea)).to(self.device)]
            
            # 验证格式正确性
            assert isinstance(crystal_atom_idx, list), "crystal_atom_idx 应该是列表格式"
            assert isinstance(molecule_atom_idx, list), "molecule_atom_idx 应该是列表格式"
            assert len(crystal_atom_idx) == 1, "crystal_atom_idx 应该只包含一个张量"
            assert len(molecule_atom_idx) == 1, "molecule_atom_idx 应该只包含一个张量"
            
            # 打印维度调试信息
            self.logger.info(f"晶体邻居索引维度: {crystal_nbr_idx.dim()}")
            self.logger.info(f"分子邻居索引维度: {molecule_nbr_idx.dim()}")
            self.logger.info(f"晶体原子特征维度: {crystal_atom_fea.dim()}")
            self.logger.info(f"分子原子特征维度: {molecule_atom_fea.dim()}")
            self.logger.info(f"晶体邻居特征维度: {crystal_nbr_fea.dim()}")
            self.logger.info(f"分子邻居特征维度: {molecule_nbr_fea.dim()}")
            self.logger.info(f"晶体原子索引格式: 列表长度 {len(crystal_atom_idx)}, 张量形状 {crystal_atom_idx[0].shape}")
            self.logger.info(f"分子原子索引格式: 列表长度 {len(molecule_atom_idx)}, 张量形状 {molecule_atom_idx[0].shape}")
            
            # 添加详细的形状信息
            self.logger.info(f"晶体原子特征形状: {crystal_atom_fea.shape}")
            self.logger.info(f"晶体邻居特征形状: {crystal_nbr_fea.shape}")
            self.logger.info(f"分子原子特征形状: {molecule_atom_fea.shape}")
            self.logger.info(f"分子邻居特征形状: {molecule_nbr_fea.shape}")
            self.logger.info(f"期望的分子邻居特征维度: 41, 实际维度: {molecule_nbr_fea.shape[-1] if molecule_nbr_fea.dim() > 1 else 'N/A'}")
            
            # 准备输入数据
            input_data = {
                'crystal_atom_fea': crystal_atom_fea,
                'crystal_nbr_fea': crystal_nbr_fea,
                'crystal_nbr_idx': crystal_nbr_idx,
                'crystal_atom_idx': crystal_atom_idx,
                'molecule_atom_fea': molecule_atom_fea,
                'molecule_nbr_fea': molecule_nbr_fea,
                'molecule_nbr_idx': molecule_nbr_idx,
                'molecule_atom_idx': molecule_atom_idx,
                'surface_features': surface_features_tensor
            }

            # 模型预测
            with torch.no_grad():
                prediction = self.model(**input_data)
            
            adsorption_energy = prediction.item()
            
            result = {
                'crystal_cif': crystal_cif_path,
                'molecule_cif': molecule_cif_path,
                'surface_info': surface_info,
                'predicted_adsorption_energy': float(adsorption_energy),
                'prediction_timestamp': datetime.now().isoformat()
            }
            
            # 记录预测历史
            self.prediction_history.append(result)
            
            self.logger.info(f"预测完成: 吸附能 = {adsorption_energy:.4f} eV")
            return result
            
        except Exception as e:
            self.logger.error(f"预测失败: {str(e)}")
            raise
    
    def predict_batch(self, data_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        批量预测多个晶体-分子对的吸附能
        
        参数:
        ----
        data_list: List[Dict[str, Any]]
            数据列表，每个元素包含crystal_cif, molecule_cif, surface_info
            
        返回:
        ----
        List[Dict[str, Any]]
            预测结果列表
        """
        results = []
        
        for i, data in enumerate(data_list):
            try:
                self.logger.info(f"正在预测第 {i + 1}/{len(data_list)} 个样本...")
                
                result = self.predict_single(
                    data['crystal_cif'],
                    data['molecule_cif'],
                    data['surface_info']
                )
                
                results.append(result)
                
            except Exception as e:
                self.logger.error(f"第 {i + 1} 个样本预测失败: {str(e)}")
                # 记录失败信息
                failed_result = {
                    'crystal_cif': data.get('crystal_cif', 'unknown'),
                    'molecule_cif': data.get('molecule_cif', 'unknown'),
                    'surface_info': data.get('surface_info', {}),
                    'predicted_adsorption_energy': None,
                    'prediction_timestamp': datetime.now().isoformat(),
                    'error': str(e)
                }
                results.append(failed_result)
        
        self.logger.info(f"批量预测完成，成功: {len([r for r in results if r.get('predicted_adsorption_energy') is not None])}/{len(data_list)}")
        return results
    
    def _build_surface_features(self, surface_info: Dict[str, Any]) -> np.ndarray:
        """构建表面特征向量"""
        features = []
        
        # 晶面指数
        surface_features = self.config.get('surface_features', ['miller_h', 'miller_k', 'miller_l'])
        for key in surface_features:
            value = surface_info.get(key, 0)
            features.append(float(value))
        
        return np.array(features)
    
    def evaluate_predictions(self, predictions: List[Dict[str, Any]], 
                           true_values: Optional[List[float]] = None) -> Dict[str, Any]:
        """
        评估预测结果
        
        参数:
        ----
        predictions: List[Dict[str, Any]]
            预测结果列表
        true_values: Optional[List[float]]
            真实值列表（可选）
            
        返回:
        ----
        Dict[str, Any]
            评估指标
        """
        # 提取预测值
        pred_values = [p['predicted_adsorption_energy'] for p in predictions 
                      if p.get('predicted_adsorption_energy') is not None]
        
        if not pred_values:
            return {'error': '没有有效的预测结果'}
        
        pred_values = np.array(pred_values)
        
        evaluation = {
            'num_predictions': len(predictions),
            'num_valid_predictions': len(pred_values),
            'prediction_statistics': {
                'mean': float(np.mean(pred_values)),
                'std': float(np.std(pred_values)),
                'min': float(np.min(pred_values)),
                'max': float(np.max(pred_values))
            }
        }
        
        # 如果有真实值，计算误差指标
        if true_values is not None and len(true_values) == len(pred_values):
            true_values = np.array(true_values)
            
            mae = mean_absolute_error(true_values, pred_values)
            rmse = np.sqrt(mean_squared_error(true_values, pred_values))
            r2 = r2_score(true_values, pred_values)
            
            evaluation['error_metrics'] = {
                'mae': float(mae),
                'rmse': float(rmse),
                'r2': float(r2)
            }
        
        return evaluation
    
    def visualize_predictions(self, predictions: List[Dict[str, Any]], 
                            true_values: Optional[List[float]] = None,
                            save_path: str = None) -> None:
        """
        可视化预测结果
        
        参数:
        ----
        predictions: List[Dict[str, Any]]
            预测结果列表
        true_values: Optional[List[float]]
            真实值列表（可选）
        save_path: str
            保存路径（可选）
        """
        # 提取预测值
        pred_values = [p['predicted_adsorption_energy'] for p in predictions 
                      if p.get('predicted_adsorption_energy') is not None]
        
        if not pred_values:
            self.logger.warning("没有有效的预测结果用于可视化")
            return
        
        pred_values = np.array(pred_values)
        
        # 设置中文字体支持
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 预测值分布直方图
        axes[0, 0].hist(pred_values, bins=30, alpha=0.7, color='blue', edgecolor='black')
        axes[0, 0].set_title('预测值分布')
        axes[0, 0].set_xlabel('吸附能 (eV)')
        axes[0, 0].set_ylabel('频次')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 预测值箱线图
        axes[0, 1].boxplot(pred_values, labels=['预测值'])
        axes[0, 1].set_title('预测值箱线图')
        axes[0, 1].set_ylabel('吸附能 (eV)')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 如果有真实值，绘制散点图和相关性分析
        if true_values is not None and len(true_values) == len(pred_values):
            true_values = np.array(true_values)
            
            # 散点图
            axes[1, 0].scatter(true_values, pred_values, alpha=0.6, s=50)
            axes[1, 0].plot([true_values.min(), true_values.max()], 
                           [true_values.min(), true_values.max()], 
                           'r--', lw=2, label='理想拟合线')
            
            # 添加拟合线
            z = np.polyfit(true_values, pred_values, 1)
            p = np.poly1d(z)
            axes[1, 0].plot(true_values, p(true_values), 'g--', lw=2, label=f'拟合线 (斜率={z[0]:.3f})')
            
            axes[1, 0].set_xlabel('真实值 (eV)')
            axes[1, 0].set_ylabel('预测值 (eV)')
            axes[1, 0].set_title('预测值 vs 真实值')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
            
            # 残差图
            residuals = pred_values - true_values
            axes[1, 1].scatter(true_values, residuals, alpha=0.6, s=50)
            axes[1, 1].axhline(y=0, color='r', linestyle='--', lw=2)
            axes[1, 1].set_xlabel('真实值 (eV)')
            axes[1, 1].set_ylabel('残差 (eV)')
            axes[1, 1].set_title('残差图')
            axes[1, 1].grid(True, alpha=0.3)
        else:
            # 如果没有真实值，显示预测值的统计信息
            axes[1, 0].text(0.5, 0.5, f'预测值统计:\n'
                           f'均值: {np.mean(pred_values):.3f} eV\n'
                           f'标准差: {np.std(pred_values):.3f} eV\n'
                           f'最小值: {np.min(pred_values):.3f} eV\n'
                           f'最大值: {np.max(pred_values):.3f} eV',
                           transform=axes[1, 0].transAxes, 
                           ha='center', va='center', fontsize=12,
                           bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
            axes[1, 0].set_title('预测值统计信息')
            axes[1, 0].axis('off')
            
            axes[1, 1].text(0.5, 0.5, '真实值未提供，\n无法计算误差指标',
                           transform=axes[1, 1].transAxes,
                           ha='center', va='center', fontsize=12,
                           bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow"))
            axes[1, 1].set_title('误差分析')
            axes[1, 1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"预测可视化图保存到: {save_path}")
        else:
            plt.show()
    
    def save_predictions(self, predictions: List[Dict[str, Any]], 
                        save_path: str, format: str = 'json') -> None:
        """
        保存预测结果
        
        参数:
        ----
        predictions: List[Dict[str, Any]]
            预测结果列表
        save_path: str
            保存路径
        format: str
            保存格式 ('json', 'csv')
        """
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        if format.lower() == 'json':
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(predictions, f, indent=2, ensure_ascii=False)
        elif format.lower() == 'csv':
            # 转换为DataFrame并保存
            df = pd.DataFrame(predictions)
            df.to_csv(save_path, index=False, encoding='utf-8')
        else:
            raise ValueError(f"不支持的保存格式: {format}")
        
        self.logger.info(f"预测结果保存到: {save_path}")
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        return {
            'model_path': self.model_path,
            'config_path': self.config_path,
            'device': str(self.device),
            'model_architecture': str(type(self.model).__name__),
            'prediction_count': len(self.prediction_history)
        }


def create_predictor(model_path: str, config_path: str = None, 
                      device: str = 'auto') -> AdsorptionPredictor:
    """
    创建预测器
    
    参数:
    ----
    model_path: str
        模型文件路径
    config_path: str, optional
        配置文件路径
    device: str
        计算设备
        
    返回:
    ----
    AdsorptionPredictor
        预测器实例
    """
    return AdsorptionPredictor(model_path, config_path, device)


def main():
    """主函数 - 测试预测器"""
    import logging
    
    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    logger = logging.getLogger(__name__)
    logger.info("预测模块测试")


if __name__ == "__main__":
    main()