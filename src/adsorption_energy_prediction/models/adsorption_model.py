"""
模型构建模块

该模块定义了用于晶体-分子吸附能预测的深度学习模型，
包括晶体图神经网络、分子图神经网络以及融合网络。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
# 不再使用torch_geometric的池化函数，改为直接使用torch.mean
# from torch_geometric.nn import global_mean_pool, global_max_pool, global_add_pool
from torch_geometric.nn.conv import GCNConv, GATConv, SAGEConv
from typing import Dict, List, Tuple, Optional, Any
import logging
import numpy as np


class CrystalGraphConv(nn.Module):
    """晶体图卷积网络"""
    
    def __init__(self, atom_fea_len: int, nbr_fea_len: int, num_conv: int = 3):
        """
        初始化晶体图卷积网络
        
        参数:
        ----
        atom_fea_len: int
            原子特征维度
        nbr_fea_len: int
            邻居特征维度
        num_conv: int
            图卷积层数
        """
        super(CrystalGraphConv, self).__init__()
        
        self.atom_fea_len = atom_fea_len
        self.nbr_fea_len = nbr_fea_len
        self.num_conv = num_conv
        
        # 定义图卷积层
        self.convs = nn.ModuleList()
        self.convs.append(CrystalGraphConvLayer(atom_fea_len, nbr_fea_len))
        
        for _ in range(num_conv - 1):
            self.convs.append(CrystalGraphConvLayer(atom_fea_len, nbr_fea_len))
    
    def forward(self, atom_fea: torch.Tensor, nbr_fea: torch.Tensor, 
                nbr_idx: torch.Tensor, crystal_atom_idx: List[torch.Tensor]) -> torch.Tensor:
        """
        前向传播
        
        参数:
        ----
        atom_fea: torch.Tensor
            原子特征 [num_atoms, atom_fea_len]
        nbr_fea: torch.Tensor
            邻居特征 [num_atoms, max_nbr, nbr_fea_len]
        nbr_idx: torch.Tensor
            邻居索引 [num_atoms, max_nbr]
        crystal_atom_idx: List[torch.Tensor]
            晶体原子索引列表
            
        返回:
        ----
        torch.Tensor
            晶体级特征 [num_crystals, atom_fea_len]
        """
        try:
            logging.info(f"CrystalGraphConv forward: atom_fea shape={atom_fea.shape}")
            logging.info(f"CrystalGraphConv forward: nbr_fea shape={nbr_fea.shape}")
            logging.info(f"CrystalGraphConv forward: nbr_idx shape={nbr_idx.shape}")
            logging.info(f"CrystalGraphConv forward: crystal_atom_idx length={len(crystal_atom_idx)}")
            
            # 图卷积
            for i, conv in enumerate(self.convs):
                logging.info(f"CrystalGraphConv forward: 执行卷积层 {i+1}/{len(self.convs)}")
                logging.info(f"  输入atom_fea形状: {atom_fea.shape}")
                atom_fea = conv(atom_fea, nbr_fea, nbr_idx)
                logging.info(f"  输出atom_fea形状: {atom_fea.shape}")
                
                # 添加内存清理
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
            
            # 池化操作
            logging.info("CrystalGraphConv forward: 开始池化操作")
            crystal_fea = []
            for idx in crystal_atom_idx:
                # 直接对每个晶体的原子特征进行平均池化
                logging.info(f"  处理晶体原子索引: 长度={len(idx)}")
                crystal_fea.append(torch.mean(atom_fea[idx], dim=0, keepdim=True))
            
            crystal_fea = torch.cat(crystal_fea, dim=0)
            logging.info(f"CrystalGraphConv forward: 池化完成，输出形状={crystal_fea.shape}")
            
            return crystal_fea
        except Exception as e:
            logging.error(f"CrystalGraphConv forward error: {str(e)}")
            import traceback
            logging.error(f"Stack trace: {traceback.format_exc()}")
            raise


class CrystalGraphConvLayer(nn.Module):
    """晶体图卷积层"""
    
    def __init__(self, atom_fea_len: int, nbr_fea_len: int):
        """
        初始化晶体图卷积层
        
        参数:
        ----
        atom_fea_len: int
            原子特征维度
        nbr_fea_len: int
            邻居特征维度
        """
        super(CrystalGraphConvLayer, self).__init__()
        
        self.atom_fea_len = atom_fea_len
        self.nbr_fea_len = nbr_fea_len
        
        # 定义网络层
        self.fc_full = nn.Linear(2 * atom_fea_len + nbr_fea_len, 2 * atom_fea_len)
        self.sigmoid = nn.Sigmoid()
        self.softplus1 = nn.Softplus()
        self.bn1 = nn.BatchNorm1d(2 * atom_fea_len)
        self.bn2 = nn.BatchNorm1d(atom_fea_len)
        self.softplus2 = nn.Softplus()
        
    def forward(self, atom_fea: torch.Tensor, nbr_fea: torch.Tensor, 
                nbr_idx: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        参数:
        ----
        atom_fea: torch.Tensor
            原子特征
        nbr_fea: torch.Tensor
            邻居特征
        nbr_idx: torch.Tensor
            邻居索引
            
        返回:
        ----
        torch.Tensor
            更新后的原子特征
        """
        try:
            logging.info(f"CrystalGraphConvLayer forward: atom_fea shape={atom_fea.shape}")
            logging.info(f"CrystalGraphConvLayer forward: nbr_fea shape={nbr_fea.shape}")
            logging.info(f"CrystalGraphConvLayer forward: nbr_idx shape={nbr_idx.shape}")
            
            N, M = nbr_idx.shape
            logging.info(f"CrystalGraphConvLayer forward: N={N}, M={M}")
            
            # 扩展原子特征
            logging.info(f"CrystalGraphConvLayer forward: 扩展原子特征 - 邻居索引展平前形状={nbr_idx.shape}")
            flattened_nbr_idx = nbr_idx.view(-1)
            logging.info(f"CrystalGraphConvLayer forward: 扩展原子特征 - 邻居索引展平后形状={flattened_nbr_idx.shape}")
            
            logging.info(f"CrystalGraphConvLayer forward: 扩展原子特征 - 从atom_fea中获取邻居特征")
            atom_nbr_fea = atom_fea[flattened_nbr_idx]
            logging.info(f"CrystalGraphConvLayer forward: 扩展原子特征 - 邻居原子特征形状={atom_nbr_fea.shape}")
            
            logging.info(f"CrystalGraphConvLayer forward: 扩展原子特征 - 重塑邻居原子特征形状")
            atom_nbr_fea = atom_nbr_fea.view(N, M, -1)
            logging.info(f"CrystalGraphConvLayer forward: 扩展原子特征 - 重塑后邻居原子特征形状={atom_nbr_fea.shape}")
            
            logging.info(f"CrystalGraphConvLayer forward: 扩展原子特征 - 扩展当前原子特征")
            atom_fea_expanded = atom_fea.unsqueeze(1).expand(N, M, -1)
            logging.info(f"CrystalGraphConvLayer forward: 扩展原子特征 - 扩展后当前原子特征形状={atom_fea_expanded.shape}")
            
            # 连接特征
            logging.info(f"CrystalGraphConvLayer forward: 连接特征 - 连接前三个特征")
            total_fea = torch.cat([atom_fea_expanded, atom_nbr_fea, nbr_fea], dim=2)
            logging.info(f"CrystalGraphConvLayer forward: 连接特征 - 连接后总特征形状={total_fea.shape}")
            
            # 全连接层
            logging.info(f"CrystalGraphConvLayer forward: 全连接层 - 输入形状={total_fea.shape}")
            total_fea = self.fc_full(total_fea)
            logging.info(f"CrystalGraphConvLayer forward: 全连接层 - 输出形状={total_fea.shape}")
            
            logging.info(f"CrystalGraphConvLayer forward: 批归一化1 - 重塑前形状={total_fea.shape}")
            total_fea = self.bn1(total_fea.view(-1, 2 * self.atom_fea_len)).view(N, M, -1)
            logging.info(f"CrystalGraphConvLayer forward: 批归一化1 - 重塑后形状={total_fea.shape}")
            
            logging.info(f"CrystalGraphConvLayer forward: Softplus1激活")
            total_fea = self.softplus1(total_fea)
            logging.info(f"CrystalGraphConvLayer forward: Softplus1后形状={total_fea.shape}")
            
            # 门控机制
            logging.info(f"CrystalGraphConvLayer forward: 门控机制 - 分块前形状={total_fea.shape}")
            nbr_filter, nbr_core = total_fea.chunk(2, dim=2)
            logging.info(f"CrystalGraphConvLayer forward: 门控机制 - nbr_filter形状={nbr_filter.shape}")
            logging.info(f"CrystalGraphConvLayer forward: 门控机制 - nbr_core形状={nbr_core.shape}")
            
            logging.info(f"CrystalGraphConvLayer forward: 门控机制 - Sigmoid激活")
            nbr_filter = self.sigmoid(nbr_filter)
            logging.info(f"CrystalGraphConvLayer forward: 门控机制 - Sigmoid后nbr_filter形状={nbr_filter.shape}")
            
            logging.info(f"CrystalGraphConvLayer forward: 门控机制 - Softplus2激活")
            nbr_core = self.softplus2(nbr_core)
            logging.info(f"CrystalGraphConvLayer forward: 门控机制 - Softplus2后门nbr_core形状={nbr_core.shape}")
            
            # 邻居特征聚合
            logging.info(f"CrystalGraphConvLayer forward: 邻居特征聚合 - 乘法操作")
            nbr_sumed = torch.sum(nbr_filter * nbr_core, dim=1)
            logging.info(f"CrystalGraphConvLayer forward: 邻居特征聚合 - 求和后形状={nbr_sumed.shape}")
            
            logging.info(f"CrystalGraphConvLayer forward: 批归一化2 - 输入形状={nbr_sumed.shape}")
            nbr_sumed = self.bn2(nbr_sumed)
            logging.info(f"CrystalGraphConvLayer forward: 批归一化2 - 输出形状={nbr_sumed.shape}")
            
            # 残差连接
            logging.info(f"CrystalGraphConvLayer forward: 残差连接 - 加法操作前atom_fea形状={atom_fea.shape}")
            out = self.softplus2(atom_fea + nbr_sumed)
            logging.info(f"CrystalGraphConvLayer forward: 残差连接 - 输出形状={out.shape}")
            
            return out
        except Exception as e:
            logging.error(f"CrystalGraphConvLayer forward error: {str(e)}")
            import traceback
            logging.error(f"Stack trace: {traceback.format_exc()}")
            raise


class MoleculeGraphConv(nn.Module):
    """分子图卷积网络"""
    
    def __init__(self, atom_fea_len: int, nbr_fea_len: int, num_conv: int = 3):
        """
        初始化分子图卷积网络
        
        参数:
        ----
        atom_fea_len: int
            原子特征维度
        nbr_fea_len: int
            邻居特征维度
        num_conv: int
            图卷积层数
        """
        super(MoleculeGraphConv, self).__init__()
        
        self.atom_fea_len = atom_fea_len
        self.nbr_fea_len = nbr_fea_len
        self.num_conv = num_conv
        
        # 定义图卷积层
        self.convs = nn.ModuleList()
        self.convs.append(MoleculeGraphConvLayer(atom_fea_len, nbr_fea_len))
        
        for _ in range(num_conv - 1):
            self.convs.append(MoleculeGraphConvLayer(atom_fea_len, nbr_fea_len))
    
    def forward(self, atom_fea: torch.Tensor, nbr_fea: torch.Tensor, 
                nbr_idx: torch.Tensor, molecule_atom_idx: List[torch.Tensor]) -> torch.Tensor:
        """
        前向传播
        
        参数:
        ----
        atom_fea: torch.Tensor
            原子特征
        nbr_fea: torch.Tensor
            邻居特征
        nbr_idx: torch.Tensor
            邻居索引
        molecule_atom_idx: List[torch.Tensor]
            分子原子索引列表
            
        返回:
        ----
        torch.Tensor
            分子级特征
        """
        # 图卷积
        for conv in self.convs:
            atom_fea = conv(atom_fea, nbr_fea, nbr_idx)
        
        # 池化操作
        molecule_fea = []
        for idx in molecule_atom_idx:
            # 直接对每个分子的原子特征进行平均池化
            molecule_fea.append(torch.mean(atom_fea[idx], dim=0, keepdim=True))
        
        molecule_fea = torch.cat(molecule_fea, dim=0)
        return molecule_fea


class MoleculeGraphConvLayer(nn.Module):
    """分子图卷积层"""
    
    def __init__(self, atom_fea_len: int, nbr_fea_len: int):
        """
        初始化分子图卷积层
        
        参数:
        ----
        atom_fea_len: int
            原子特征维度
        nbr_fea_len: int
            邻居特征维度
        """
        super(MoleculeGraphConvLayer, self).__init__()
        
        self.atom_fea_len = atom_fea_len
        self.nbr_fea_len = nbr_fea_len
        
        # 定义网络层
        self.fc_full = nn.Linear(2 * atom_fea_len + nbr_fea_len, 2 * atom_fea_len)
        self.sigmoid = nn.Sigmoid()
        self.softplus1 = nn.Softplus()
        self.bn1 = nn.BatchNorm1d(2 * atom_fea_len)
        self.bn2 = nn.BatchNorm1d(atom_fea_len)
        self.softplus2 = nn.Softplus()
        
    def forward(self, atom_fea: torch.Tensor, nbr_fea: torch.Tensor, 
                nbr_idx: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        参数:
        ----
        atom_fea: torch.Tensor
            原子特征
        nbr_fea: torch.Tensor
            邻居特征
        nbr_idx: torch.Tensor
            邻居索引
            
        返回:
        ----
        torch.Tensor
            更新后的原子特征
        """
        N, M = nbr_idx.shape
        
        # 扩展原子特征
        atom_nbr_fea = atom_fea[nbr_idx.view(-1)].view(N, M, -1)
        atom_fea_expanded = atom_fea.unsqueeze(1).expand(N, M, -1)
        
        # 连接特征
        total_fea = torch.cat([atom_fea_expanded, atom_nbr_fea, nbr_fea], dim=2)
        
        # 全连接层
        total_fea = self.fc_full(total_fea)
        total_fea = self.bn1(total_fea.view(-1, 2 * self.atom_fea_len)).view(N, M, -1)
        total_fea = self.softplus1(total_fea)
        
        # 门控机制
        nbr_filter, nbr_core = total_fea.chunk(2, dim=2)
        nbr_filter = self.sigmoid(nbr_filter)
        nbr_core = self.softplus2(nbr_core)
        
        # 邻居特征聚合
        nbr_sumed = torch.sum(nbr_filter * nbr_core, dim=1)
        nbr_sumed = self.bn2(nbr_sumed)
        
        # 残差连接
        out = self.softplus2(atom_fea + nbr_sumed)
        return out


class FusionNetwork(nn.Module):
    """融合网络 - 融合晶体、分子和表面特征"""
    
    def __init__(self, crystal_fea_len: int, molecule_fea_len: int, 
                 surface_fea_len: int, hidden_dim: int = 256, num_layers: int = 3):
        """
        初始化融合网络
        
        参数:
        ----
        crystal_fea_len: int
            晶体特征维度
        molecule_fea_len: int
            分子特征维度
        surface_fea_len: int
            表面特征维度
        hidden_dim: int
            隐藏层维度
        num_layers: int
            网络层数
        """
        super(FusionNetwork, self).__init__()
        
        self.crystal_fea_len = crystal_fea_len
        self.molecule_fea_len = molecule_fea_len
        self.surface_fea_len = surface_fea_len
        self.hidden_dim = hidden_dim
        
        # 特征融合层
        input_dim = crystal_fea_len + molecule_fea_len + surface_fea_len
        
        # 定义网络层
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(input_dim, hidden_dim))
        
        for _ in range(num_layers - 2):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))
        
        self.layers.append(nn.Linear(hidden_dim, 1))  # 输出吸附能
        
        # 批归一化层
        self.batch_norms = nn.ModuleList()
        for _ in range(num_layers - 1):
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        # 激活函数
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, crystal_fea: torch.Tensor, molecule_fea: torch.Tensor, 
                surface_fea: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        参数:
        ----
        crystal_fea: torch.Tensor
            晶体特征
        molecule_fea: torch.Tensor
            分子特征
        surface_fea: torch.Tensor
            表面特征
            
        返回:
        ----
        torch.Tensor
            预测的吸附能
        """
        # 连接所有特征
        combined_fea = torch.cat([crystal_fea, molecule_fea, surface_fea], dim=1)
        
        # 前向传播
        x = combined_fea
        
        # 处理所有层，除了最后一层
        for i, layer in enumerate(self.layers[:-1]):
            x = layer(x)
            
            # 如果有对应的批归一化层，应用它
            if i < len(self.batch_norms):
                x = self.batch_norms[i](x)
                x = self.activation(x)
                x = self.dropout(x)
        
        # 处理最后一层（输出层）
        if len(self.layers) > 0:
            x = self.layers[-1](x)
        
        return x


class AdsorptionEnergyPredictor(nn.Module):
    """吸附能预测模型 - 主模型"""
    
    def __init__(self, atom_fea_len: int = 92, nbr_fea_len: int = 16,
                 crystal_nbr_fea_len: int = 41, molecule_nbr_fea_len: int = 41,
                 crystal_conv_num: int = 2, molecule_conv_num: int = 2,
                 fusion_hidden_dim: int = 128, fusion_num_layers: int = 2):
        """
        初始化吸附能预测模型
        
        参数:
        ----
        atom_fea_len: int
            原子特征维度
        nbr_fea_len: int
            邻居特征维度（默认值，向后兼容）
        crystal_nbr_fea_len: int
            晶体邻居特征维度
        molecule_nbr_fea_len: int
            分子邻居特征维度
        crystal_conv_num: int
            晶体图卷积层数
        molecule_conv_num: int
            分子图卷积层数
        fusion_hidden_dim: int
            融合网络隐藏层维度
        fusion_num_layers: int
            融合网络层数
        """
        super(AdsorptionEnergyPredictor, self).__init__()
        
        self.atom_fea_len = atom_fea_len
        self.nbr_fea_len = nbr_fea_len
        self.crystal_nbr_fea_len = crystal_nbr_fea_len
        self.molecule_nbr_fea_len = molecule_nbr_fea_len
        
        # 晶体图网络
        self.crystal_net = CrystalGraphConv(atom_fea_len, crystal_nbr_fea_len, crystal_conv_num)
        
        # 分子图网络
        self.molecule_net = MoleculeGraphConv(atom_fea_len, molecule_nbr_fea_len, molecule_conv_num)
        
        # 融合网络
        self.fusion_net = FusionNetwork(atom_fea_len, atom_fea_len, 3,  # 表面特征维度设为3
                                      fusion_hidden_dim, fusion_num_layers)
        
        # 日志记录
        self.logger = logging.getLogger(__name__)
        
    def forward(self, crystal_atom_fea: torch.Tensor, crystal_nbr_fea: torch.Tensor,
                crystal_nbr_idx: torch.Tensor, crystal_atom_idx: List[torch.Tensor],
                molecule_atom_fea: torch.Tensor, molecule_nbr_fea: torch.Tensor,
                molecule_nbr_idx: torch.Tensor, molecule_atom_idx: List[torch.Tensor],
                surface_features: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        参数:
        ----
        crystal_atom_fea: torch.Tensor
            晶体原子特征
        crystal_nbr_fea: torch.Tensor
            晶体邻居特征
        crystal_nbr_idx: torch.Tensor
            晶体邻居索引
        crystal_atom_idx: List[torch.Tensor]
            晶体原子索引
        molecule_atom_fea: torch.Tensor
            分子原子特征
        molecule_nbr_fea: torch.Tensor
            分子邻居特征
        molecule_nbr_idx: torch.Tensor
            分子邻居索引
        molecule_atom_idx: List[torch.Tensor]
            分子原子索引
        surface_features: torch.Tensor
            表面特征
            
        返回:
        ----
        torch.Tensor
            预测的吸附能
        """
        try:
            # 添加调试信息
            logging.info(f"AdsorptionEnergyPredictor forward: crystal_atom_fea shape={crystal_atom_fea.shape}")
            logging.info(f"AdsorptionEnergyPredictor forward: crystal_nbr_fea shape={crystal_nbr_fea.shape}")
            logging.info(f"AdsorptionEnergyPredictor forward: crystal_nbr_idx shape={crystal_nbr_idx.shape}")
            logging.info(f"AdsorptionEnergyPredictor forward: crystal_atom_idx length={len(crystal_atom_idx)}")
            logging.info(f"AdsorptionEnergyPredictor forward: molecule_atom_fea shape={molecule_atom_fea.shape}")
            logging.info(f"AdsorptionEnergyPredictor forward: molecule_nbr_fea shape={molecule_nbr_fea.shape}")
            logging.info(f"AdsorptionEnergyPredictor forward: molecule_nbr_idx shape={molecule_nbr_idx.shape}")
            logging.info(f"AdsorptionEnergyPredictor forward: molecule_atom_idx length={len(molecule_atom_idx)}")
            logging.info(f"AdsorptionEnergyPredictor forward: surface_features shape={surface_features.shape}")
            
            # 晶体特征提取
            logging.info("AdsorptionEnergyPredictor forward: extracting crystal features")
            crystal_fea = self.crystal_net(crystal_atom_fea, crystal_nbr_fea, crystal_nbr_idx, crystal_atom_idx)
            logging.info(f"AdsorptionEnergyPredictor forward: crystal features shape={crystal_fea.shape}")
            
            # 分子特征提取
            logging.info("AdsorptionEnergyPredictor forward: extracting molecule features")
            molecule_fea = self.molecule_net(molecule_atom_fea, molecule_nbr_fea, molecule_nbr_idx, molecule_atom_idx)
            logging.info(f"AdsorptionEnergyPredictor forward: molecule features shape={molecule_fea.shape}")
            
            # 特征融合和预测
            logging.info("AdsorptionEnergyPredictor forward: fusing features and predicting")
            adsorption_energy = self.fusion_net(crystal_fea, molecule_fea, surface_features)
            logging.info(f"AdsorptionEnergyPredictor forward: adsorption energy shape={adsorption_energy.shape}")
            
            return adsorption_energy
        except Exception as e:
            logging.error(f"AdsorptionEnergyPredictor forward error: {str(e)}")
            import traceback
            logging.error(f"Stack trace: {traceback.format_exc()}")
            raise
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        获取模型信息
        
        返回:
        ----
        Dict[str, Any]
            模型信息字典
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        info = {
            'model_name': 'AdsorptionEnergyPredictor',
            'atom_fea_len': self.atom_fea_len,
            'nbr_fea_len': self.nbr_fea_len,
            'crystal_nbr_fea_len': self.crystal_nbr_fea_len,
            'molecule_nbr_fea_len': self.molecule_nbr_fea_len,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'model_size_mb': total_params * 4 / (1024 * 1024)  # 假设float32
        }
        
        return info


def create_model(config: Dict[str, Any]) -> AdsorptionEnergyPredictor:
    """
    根据配置创建模型
    
    参数:
    ----
    config: Dict[str, Any]
        模型配置字典
        
    返回:
    ----
    AdsorptionEnergyPredictor
        创建的模型
    """
    # 优先使用新的邻居特征维度参数，如果没有则使用旧的nbr_fea_len作为默认值
    crystal_nbr_fea_len = config.get('crystal_nbr_fea_len', config.get('nbr_fea_len', 41))
    molecule_nbr_fea_len = config.get('molecule_nbr_fea_len', config.get('nbr_fea_len', 41))
    
    model = AdsorptionEnergyPredictor(
        atom_fea_len=config.get('atom_fea_len', 92),
        nbr_fea_len=config.get('nbr_fea_len', 16),
        crystal_nbr_fea_len=crystal_nbr_fea_len,
        molecule_nbr_fea_len=molecule_nbr_fea_len,
        crystal_conv_num=config.get('crystal_conv_num', 2),
        molecule_conv_num=config.get('molecule_conv_num', 2),
        fusion_hidden_dim=config.get('fusion_hidden_dim', 128),
        fusion_num_layers=config.get('fusion_num_layers', 2)
    )
    
    return model


def main():
    """主函数 - 测试模型"""
    import logging
    
    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # 创建模型
    model = AdsorptionEnergyPredictor()
    
    # 获取模型信息
    model_info = model.get_model_info()
    print("模型信息:")
    for key, value in model_info.items():
        print(f"  {key}: {value}")
    
    # 测试前向传播
    batch_size = 2
    num_crystal_atoms = 10
    num_molecule_atoms = 8
    max_nbr = 12
    
    # 创建测试数据
    crystal_atom_fea = torch.randn(num_crystal_atoms, 92)
    crystal_nbr_fea = torch.randn(num_crystal_atoms, max_nbr, 16)
    crystal_nbr_idx = torch.randint(0, num_crystal_atoms, (num_crystal_atoms, max_nbr))
    crystal_atom_idx = [torch.arange(num_crystal_atoms)]
    
    molecule_atom_fea = torch.randn(num_molecule_atoms, 92)
    molecule_nbr_fea = torch.randn(num_molecule_atoms, max_nbr, 16)
    molecule_nbr_idx = torch.randint(0, num_molecule_atoms, (num_molecule_atoms, max_nbr))
    molecule_atom_idx = [torch.arange(num_molecule_atoms)]
    
    surface_features = torch.randn(batch_size, 3)
    
    # 前向传播
    try:
        output = model(crystal_atom_fea, crystal_nbr_fea, crystal_nbr_idx, crystal_atom_idx,
                      molecule_atom_fea, molecule_nbr_fea, molecule_nbr_idx, molecule_atom_idx,
                      surface_features)
        print(f"\n模型输出形状: {output.shape}")
        print(f"输出值: {output.detach().numpy()}")
    except Exception as e:
        print(f"模型测试失败: {str(e)}")


if __name__ == "__main__":
    main()