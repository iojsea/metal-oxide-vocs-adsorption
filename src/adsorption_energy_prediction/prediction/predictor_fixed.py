"""
修复后的预测模块 - 解决批次处理维度问题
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
from models.adsorption_model import AdsorptionEnergyPredictor, create_model
from features.crystal_graph import CrystalGraphConverter
from features.molecule_graph import MoleculeGraphConverter
from data.data_processor import DataProcessor


class AdsorptionPredictorFixed:
    """修复后的吸附能预测器 - 用于模型推理和预测"""
    
    def __init__(self, model_path: str, config_path: str = None, 
                 device: str = 'cpu', atom_init_file: str = None):
        """
        初始化预测器
        
        参数:
        ----
        model_path: str
            模型文件路径
        config_path: str, optional
            配置文件路径
        device: str
            计算设备 ('auto', 'cpu', 'cuda') - 默认使用CPU
        """
        self.model_path = model_path
        self.config_path = config_path
        self.device = self._setup_device(device)
        
        # 日志记录
        self.logger = logging.getLogger(__name__)
        
        # 先加载配置，再加载模型（因为模型加载需要配置）
        self.config = self._load_config()
        self.model = self._load_model()
        
        # 初始化特征提取器 - 使用正确的路径
        atom_init_file = atom_init_file or self.config.get('atom_init_file', '../features/atom_init.json')
        self.crystal_converter = CrystalGraphConverter(atom_init_file=atom_init_file)
        self.molecule_converter = MoleculeGraphConverter(atom_init_file=atom_init_file)
        
        # 预测历史
        self.prediction_history = []
        
    def _setup_device(self, device: str) -> torch.device:
        """设置计算设备 - 默认使用CPU"""
        if device == 'auto':
            return torch.device('cpu')  # 强制使用CPU
        else:
            return torch.device(device)
    
    def _load_model(self) -> AdsorptionEnergyPredictor:
        """加载模型"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")
        
        try:
            # 加载检查点
            checkpoint = torch.load(self.model_path, map_location=self.device)
            
            # 从检查点获取模型配置，如果没有则使用当前配置
            if 'model_config' in checkpoint:
                model_config = checkpoint['model_config']
                self.logger.info(f"从检查点加载模型配置: {model_config}")
            else:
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
        """获取默认配置"""
        return {
            'atom_fea_len': 92,
            'nbr_fea_len': 16,
            'crystal_nbr_fea_len': 41,  # 晶体邻居特征维度
            'molecule_nbr_fea_len': 41,  # 分子邻居特征维度
            'crystal_conv_num': 2,
            'molecule_conv_num': 2,
            'fusion_hidden_dim': 128,
            'fusion_num_layers': 2,
            'drop_prob': 0.0,
            'max_nbr': 12,
            'cutoff': 8.0,
            'atom_init_file': '../features/atom_init.json',
            'surface_features': ['miller_h', 'miller_k', 'miller_l']
        }
    
    def predict_single(self, crystal_cif_path: str, molecule_cif_path: str,
                      surface_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        预测单个晶体-分子对的吸附能 - 修复版本
        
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
            
            # 修复原子索引格式 - 使用列表中的张量格式
            crystal_atom_idx = [torch.arange(len(crystal_atom_fea)).to(self.device)]  # 列表中的张量
            molecule_atom_idx = [torch.arange(len(molecule_atom_fea)).to(self.device)]  # 列表中的张量
            
            # 打印维度调试信息
            self.logger.info(f"晶体邻居索引维度: {crystal_nbr_idx.dim()}")
            self.logger.info(f"分子邻居索引维度: {molecule_nbr_idx.dim()}")
            self.logger.info(f"晶体原子特征维度: {crystal_atom_fea.dim()}")
            self.logger.info(f"分子原子特征维度: {molecule_atom_fea.dim()}")
            self.logger.info(f"晶体邻居特征维度: {crystal_nbr_fea.dim()}")
            self.logger.info(f"分子邻居特征维度: {molecule_nbr_fea.dim()}")
            self.logger.info(f"晶体原子索引格式: 列表长度 {len(crystal_atom_idx)}, 张量形状 {crystal_atom_idx[0].shape}")
            self.logger.info(f"分子原子索引格式: 列表长度 {len(molecule_atom_idx)}, 张量形状 {molecule_atom_idx[0].shape}")
            
            # 准备输入数据
            input_data = {
                'crystal_atom_fea': crystal_atom_fea,
                'crystal_nbr_fea': crystal_nbr_fea,
                'crystal_nbr_idx': crystal_nbr_idx,
                'crystal_atom_idx': crystal_atom_idx,  # 修复：使用列表格式
                'molecule_atom_fea': molecule_atom_fea,
                'molecule_nbr_fea': molecule_nbr_fea,
                'molecule_nbr_idx': molecule_nbr_idx,
                'molecule_atom_idx': molecule_atom_idx,  # 修复：使用列表格式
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
        批量预测多个晶体-分子对的吸附能 - 修复版本
        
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


def create_predictor_fixed(model_path: str, config_path: str = None, 
                          device: str = 'cpu') -> AdsorptionPredictorFixed:
    """
    创建修复后的预测器
    
    参数:
    ----
    model_path: str
        模型文件路径
    config_path: str, optional
        配置文件路径
    device: str
        计算设备 - 默认使用CPU
        
    返回:
    ----
    AdsorptionPredictorFixed
        修复后的预测器实例
    """
    return AdsorptionPredictorFixed(model_path, config_path, device)


def main():
    """主函数 - 测试修复后的预测器"""
    import logging
    
    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    logger = logging.getLogger(__name__)
    logger.info("修复后的预测模块测试")


if __name__ == "__main__":
    main()