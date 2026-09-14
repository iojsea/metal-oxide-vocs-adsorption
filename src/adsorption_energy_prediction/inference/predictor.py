"""
推理预测模块

该模块提供训练好的模型的推理和预测功能，支持批量预测和单样本预测。
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Union, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

# 导入项目模块
from ..models.adsorption_model import AdsorptionEnergyPredictor
from ..data.dataset import AdsorptionDataset


class AdsorptionPredictor:
    """吸附能预测器"""
    
    def __init__(self, model_path: str, device: str = 'auto', config: Optional[Dict[str, Any]] = None):
        """
        初始化预测器
        
        参数:
        ----
        model_path: str
            模型文件路径
        device: str
            设备 ('cpu', 'cuda', 'auto')
        config: Optional[Dict[str, Any]]
            模型配置
        """
        self.model_path = Path(model_path)
        self.device = self._get_device(device)
        self.config = config or {}
        
        # 设置日志
        self.logger = logging.getLogger(__name__)
        
        # 加载模型
        self.model = self._load_model()
        
        # 设置评估模式
        self.model.eval()
        
        self.logger.info(f"模型加载完成，使用设备: {self.device}")
    
    def _get_device(self, device: str) -> torch.device:
        """获取设备"""
        if device == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            return torch.device(device)
    
    def _load_model(self) -> AdsorptionEnergyPredictor:
        """加载模型"""
        try:
            # 加载检查点
            checkpoint = torch.load(self.model_path, map_location=self.device)
            
            # 获取模型配置
            if 'model_config' in checkpoint:
                model_config = checkpoint['model_config']
            elif hasattr(checkpoint, 'model_config'):
                model_config = checkpoint.model_config
            else:
                model_config = self.config.get('model', {})
            
            # 创建模型
            model = AdsorptionEnergyPredictor(**model_config)
            
            # 加载模型权重
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            
            # 移动到指定设备
            model = model.to(self.device)
            
            return model
            
        except Exception as e:
            self.logger.error(f"模型加载失败: {str(e)}")
            raise
    
    def predict_single(self, crystal_graph_path: str, molecule_graph_path: str,
                      miller_indices: List[int], surface_features: Optional[torch.Tensor] = None) -> float:
        """
        预测单个样本的吸附能
        
        参数:
        ----
        crystal_graph_path: str
            晶体图文件路径
        molecule_graph_path: str
            分子图文件路径
        miller_indices: List[int]
            米勒指数 [h, k, l]
        surface_features: Optional[torch.Tensor]
            表面特征
            
        返回:
        ----
        float
            预测的吸附能
        """
        try:
            # 加载图数据
            crystal_graph = torch.load(crystal_graph_path, map_location=self.device)
            molecule_graph = torch.load(molecule_graph_path, map_location=self.device)
            
            # 准备表面特征
            if surface_features is None:
                surface_features = torch.tensor(miller_indices, dtype=torch.float32).unsqueeze(0).to(self.device)
            else:
                surface_features = surface_features.to(self.device)
            
            # 创建批次（单样本）
            batch_crystal = self._create_batch(crystal_graph)
            batch_molecule = self._create_batch(molecule_graph)
            
            # 预测
            with torch.no_grad():
                prediction = self.model(
                    crystal_graph=batch_crystal,
                    molecule_graph=batch_molecule,
                    surface_features=surface_features
                )
            
            return prediction.item()
            
        except Exception as e:
            self.logger.error(f"单样本预测失败: {str(e)}")
            raise
    
    def predict_batch(self, data_list: List[Dict[str, Any]],
                     batch_size: int = 32) -> List[float]:
        """
        批量预测
        
        参数:
        ----
        data_list: List[Dict[str, Any]]
            数据列表，每个元素包含:
            - crystal_graph_path: 晶体图文件路径
            - molecule_graph_path: 分子图文件路径
            - miller_indices: 米勒指数
            - surface_features: 表面特征（可选）
        batch_size: int
            批次大小
            
        返回:
        ----
        List[float]
            预测结果列表
        """
        try:
            predictions = []
            
            # 分批处理
            for i in range(0, len(data_list), batch_size):
                batch_data = data_list[i:i + batch_size]
                batch_predictions = self._predict_batch(batch_data)
                predictions.extend(batch_predictions)
                
                self.logger.info(f"已处理 {i + len(batch_data)}/{len(data_list)} 个样本")
            
            return predictions
            
        except Exception as e:
            self.logger.error(f"批量预测失败: {str(e)}")
            raise
    
    def _predict_batch(self, batch_data: List[Dict[str, Any]]) -> List[float]:
        """预测一个批次"""
        try:
            # 准备批次数据
            crystal_graphs = []
            molecule_graphs = []
            surface_features_list = []
            
            for data in batch_data:
                crystal_graph = torch.load(data['crystal_graph_path'], map_location=self.device)
                molecule_graph = torch.load(data['molecule_graph_path'], map_location=self.device)
                
                # 表面特征
                if 'surface_features' in data and data['surface_features'] is not None:
                    surface_features = data['surface_features'].to(self.device)
                else:
                    surface_features = torch.tensor(data['miller_indices'], dtype=torch.float32).unsqueeze(0).to(self.device)
                
                crystal_graphs.append(crystal_graph)
                molecule_graphs.append(molecule_graph)
                surface_features_list.append(surface_features)
            
            # 创建批次
            batch_crystal = self._create_batch_from_list(crystal_graphs)
            batch_molecule = self._create_batch_from_list(molecule_graphs)
            batch_surface = torch.cat(surface_features_list, dim=0)
            
            # 预测
            with torch.no_grad():
                predictions = self.model(
                    crystal_graph=batch_crystal,
                    molecule_graph=batch_molecule,
                    surface_features=batch_surface
                )
            
            return predictions.cpu().numpy().tolist()
            
        except Exception as e:
            self.logger.error(f"批次预测失败: {str(e)}")
            raise
    
    def _create_batch(self, graph_data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """创建单样本批次"""
        batch_data = {}
        for key, value in graph_data.items():
            if isinstance(value, torch.Tensor):
                batch_data[key] = value.unsqueeze(0)  # 添加批次维度
            else:
                batch_data[key] = [value]  # 转换为列表
        return batch_data
    
    def _create_batch_from_list(self, graph_list: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """从列表创建批次"""
        batch_data = {}
        keys = graph_list[0].keys()
        
        for key in keys:
            values = [graph[key] for graph in graph_list]
            
            if isinstance(values[0], torch.Tensor):
                # 如果是张量，进行拼接
                batch_data[key] = torch.cat(values, dim=0)
            else:
                # 如果是其他类型，保持为列表
                batch_data[key] = values
        
        return batch_data
    
    def predict_dataset(self, dataset: AdsorptionDataset, batch_size: int = 32) -> Tuple[List[float], List[float]]:
        """
        预测整个数据集
        
        参数:
        ----
        dataset: AdsorptionDataset
            数据集
        batch_size: int
            批次大小
            
        返回:
        ----
        Tuple[List[float], List[float]]
            预测值列表和真实值列表
        """
        try:
            # 创建数据加载器
            dataloader = DataLoader(
                dataset, 
                batch_size=batch_size, 
                shuffle=False, 
                collate_fn=dataset.collate_fn
            )
            
            predictions = []
            targets = []
            
            # 批量预测
            with torch.no_grad():
                for batch in dataloader:
                    # 移动到设备
                    batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                            for k, v in batch.items()}
                    
                    # 预测
                    pred = self.model(batch)
                    
                    predictions.extend(pred.cpu().numpy().tolist())
                    targets.extend(batch['target'].cpu().numpy().tolist())
            
            return predictions, targets
            
        except Exception as e:
            self.logger.error(f"数据集预测失败: {str(e)}")
            raise
    
    def save_predictions(self, predictions: List[float], data_info: List[Dict[str, Any]], 
                        save_path: str, include_targets: bool = False):
        """
        保存预测结果
        
        参数:
        ----
        predictions: List[float]
            预测结果
        data_info: List[Dict[str, Any]]
            数据信息
        save_path: str
            保存路径
        include_targets: bool
            是否包含真实值
        """
        try:
            results = []
            
            for i, (pred, info) in enumerate(zip(predictions, data_info)):
                result = {
                    'index': i,
                    'prediction': float(pred),
                    'crystal_cif': info.get('crystal_cif', ''),
                    'molecule_cif': info.get('molecule_cif', ''),
                    'miller_indices': info.get('miller_indices', []),
                    'adsorption_energy': info.get('adsorption_energy', None)
                }
                
                if include_targets and 'target' in info:
                    result['target'] = float(info['target'])
                    result['error'] = abs(float(pred) - float(info['target']))
                
                results.append(result)
            
            # 保存为JSON文件
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"预测结果已保存到: {save_path}")
            
        except Exception as e:
            self.logger.error(f"保存预测结果失败: {str(e)}")
            raise


def create_predictor(model_path: str, device: str = 'auto', 
                    config: Optional[Dict[str, Any]] = None) -> AdsorptionPredictor:
    """
    创建预测器
    
    参数:
    ----
    model_path: str
        模型文件路径
    device: str
        设备
    config: Optional[Dict[str, Any]]
        模型配置
        
    返回:
    ----
    AdsorptionPredictor
        预测器
    """
    return AdsorptionPredictor(model_path, device, config)


def batch_predict(model_path: str, data_file: str, crystal_graph_dir: str, 
                 molecule_graph_dir: str, output_file: str, 
                 device: str = 'auto', batch_size: int = 32) -> List[float]:
    """
    批量预测函数
    
    参数:
    ----
    model_path: str
        模型文件路径
    data_file: str
        数据文件路径
    crystal_graph_dir: str
        晶体图数据目录
    molecule_graph_dir: str
        分子图数据目录
    output_file: str
        输出文件路径
    device: str
        设备
    batch_size: int
        批次大小
        
    返回:
    ----
    List[float]
        预测结果
    """
    try:
        # 创建预测器
        predictor = create_predictor(model_path, device)
        
        # 加载数据
        with open(data_file, 'r', encoding='utf-8') as f:
            data_list = json.load(f)
        
        # 准备预测数据
        pred_data = []
        for item in data_list:
            pred_item = {
                'crystal_graph_path': f"{crystal_graph_dir}/{item['crystal_cif'].split('/')[-1].replace('.cif', '.pt')}",
                'molecule_graph_path': f"{molecule_graph_dir}/{item['molecule_cif'].split('/')[-1].replace('.cif', '.pt')}",
                'miller_indices': item['miller_indices'],
                'crystal_cif': item['crystal_cif'],
                'molecule_cif': item['molecule_cif'],
                'adsorption_energy': item.get('adsorption_energy')
            }
            pred_data.append(pred_item)
        
        # 批量预测
        predictions = predictor.predict_batch(pred_data, batch_size)
        
        # 保存结果
        predictor.save_predictions(predictions, pred_data, output_file, include_targets=True)
        
        print(f"批量预测完成，共预测 {len(predictions)} 个样本")
        print(f"结果已保存到: {output_file}")
        
        return predictions
        
    except Exception as e:
        print(f"批量预测失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return []


if __name__ == "__main__":
    """测试推理预测"""
    import sys
    
    # 添加项目路径
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    
    # 测试单样本预测
    print("=== 测试单样本预测 ===")
    
    # 这里需要实际的模型文件路径
    # test_predictor = create_predictor("path/to/model.pt")
    # prediction = test_predictor.predict_single(
    #     crystal_graph_path="test_output/crystal_graphs/mp-1.pt",
    #     molecule_graph_path="test_output/molecule_graphs/ads_002_starOH.pt", 
    #     miller_indices=[1, 0, 0]
    # )
    # print(f"预测结果: {prediction}")
    
    print("注意：需要训练好的模型文件才能进行预测测试")