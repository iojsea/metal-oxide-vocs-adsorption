"""
晶体CIF文件转图结构的模块
基于CGCNN的实现，用于将晶体结构转换为图结构数据
"""

from __future__ import print_function, division

import json
import os
import warnings
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
from pymatgen.core.structure import Structure


class GaussianDistance:
    """
    通过高斯基组扩展距离，用于构建键特征
    
    该类将原子间距离转换为高斯基组表示，用于构建图结构中的边特征
    """
    
    def __init__(self, dmin: float, dmax: float, step: float, var: Optional[float] = None):
        """
        初始化高斯距离转换器
        
        参数:
            dmin: 最小原子间距（埃）
            dmax: 最大原子间距（埃）
            step: 高斯滤波器的步长
            var: 高斯方差，如果为None则使用step作为方差
        """
        assert dmin < dmax, f"dmin ({dmin}) must be less than dmax ({dmax})"
        assert dmax - dmin > step, f"Distance range ({dmax - dmin}) must be greater than step ({step})"
        
        self.filter = np.arange(dmin, dmax + step, step)
        self.var = var if var is not None else step
    
    def expand(self, distances: np.ndarray) -> np.ndarray:
        """
        对距离数组应用高斯距离滤波器
        
        参数:
            distances: 任意形状的距离矩阵
            
        返回:
            expanded_distance: 扩展后的距离矩阵，最后一个维度的长度为self.filter的长度
        """
        return np.exp(-(distances[..., np.newaxis] - self.filter)**2 / self.var**2)


class AtomInitializer:
    """
    用于初始化原子向量表示的基类
    
    提供原子特征向量的初始化和编码功能
    """
    
    def __init__(self, atom_types: List[int]):
        """
        初始化原子特征初始化器
        
        参数:
            atom_types: 原子类型列表（原子序数）
        """
        self.atom_types = set(atom_types)
        self._embedding = {}
        self._decodedict = {}
    
    def get_atom_fea(self, atom_type: int) -> np.ndarray:
        """
        获取指定原子类型的特征向量
        
        参数:
            atom_type: 原子类型（原子序数）
            
        返回:
            原子特征向量
        """
        assert atom_type in self.atom_types, f"Atom type {atom_type} not in available types {self.atom_types}"
        return self._embedding[atom_type]
    
    def load_state_dict(self, state_dict):
        """
        加载状态字典
        
        参数:
            state_dict: 包含原子特征的字典
        """
        self._embedding = state_dict
        self.atom_types = set(self._embedding.keys())
        self._decodedict = {idx: atom_type for atom_type, idx in self._embedding.items()}
    
    def state_dict(self):
        """
        获取状态字典
        
        返回:
            包含原子特征的字典
        """
        return self._embedding
    
    def decode(self, idx: int) -> int:
        """
        根据索引解码原子类型
        
        参数:
            idx: 特征向量索引
            
        返回:
            原子类型
        """
        if not hasattr(self, '_decodedict'):
            self._decodedict = {idx: atom_type for atom_type, idx in self._embedding.items()}
        return self._decodedict[idx]


class AtomCustomJSONInitializer(AtomInitializer):
    """
    使用JSON文件初始化原子特征向量
    
    该文件是一个Python字典，将元素序号映射到表示该元素特征向量的列表
    """
    
    def __init__(self, elem_embedding_file: str):
        """
        初始化原子特征初始化器
        
        参数:
            elem_embedding_file: JSON文件路径
        """
        assert os.path.exists(elem_embedding_file), f"Element embedding file {elem_embedding_file} does not exist"
        
        with open(elem_embedding_file, 'r', encoding='utf-8') as f:
            elem_embedding = json.load(f)
        
        # 将字符串键转换为整数
        elem_embedding = {int(key): value for key, value in elem_embedding.items()}
        
        atom_types = list(elem_embedding.keys())
        super(AtomCustomJSONInitializer, self).__init__(atom_types)
        
        for key, value in elem_embedding.items():
            self._embedding[key] = np.array(value, dtype=float)


class CrystalGraphConverter:
    """
    晶体CIF文件转图结构的转换器
    
    将晶体结构文件（CIF格式）转换为图结构数据，用于图神经网络训练
    """
    
    def __init__(self, 
                 atom_init_file: str,
                 max_num_nbr: int = 12,
                 radius: float = 8.0,
                 dmin: float = 0.0,
                 step: float = 0.2):
        """
        初始化晶体图转换器
        
        参数:
            atom_init_file: 原子特征初始化JSON文件路径
            max_num_nbr: 构建晶体图时的最大邻居数量
            radius: 搜索邻居的截断半径（埃）
            dmin: 构建GaussianDistance的最小距离
            step: 构建GaussianDistance的步长
        """
        self.max_num_nbr = max_num_nbr
        self.radius = radius
        self.dmin = dmin
        self.step = step
        
        # 初始化原子特征初始化器
        self.atom_initializer = AtomCustomJSONInitializer(atom_init_file)
        
        # 初始化高斯距离转换器
        self.gdf = GaussianDistance(dmin=dmin, dmax=radius, step=step)
    
    def cif_to_graph(self, cif_file: str) -> Tuple[torch.Tensor, torch.Tensor, torch.LongTensor, int]:
        """
        将CIF文件转换为图结构数据
        
        参数:
            cif_file: CIF文件路径
            
        返回:
            atom_fea: 原子特征矩阵，形状为(n_i, atom_fea_len)
            nbr_fea: 邻居特征矩阵，形状为(n_i, M, nbr_fea_len)
            nbr_fea_idx: 邻居索引矩阵，形状为(n_i, M)
            num_atoms: 原子总数
        """
        assert os.path.exists(cif_file), f"CIF file {cif_file} does not exist"
        
        # 从CIF文件读取晶体结构
        crystal = Structure.from_file(cif_file)
        
        # 获取原子特征
        atom_fea = self._get_atom_features(crystal)
        
        # 获取邻居信息
        nbr_fea_idx, nbr_fea = self._get_neighbor_features(crystal)
        
        return atom_fea, nbr_fea, nbr_fea_idx, len(crystal)
    
    def _get_atom_features(self, crystal: Structure) -> torch.Tensor:
        """
        从晶体结构中提取原子特征
        
        参数:
            crystal: 晶体结构对象
            
        返回:
            原子特征矩阵
        """
        # 为每个原子获取其对应的特征向量
        atom_fea = np.vstack([
            self.atom_initializer.get_atom_fea(crystal[i].specie.number)
            for i in range(len(crystal))
        ])
        
        return torch.Tensor(atom_fea)
    
    def _get_neighbor_features(self, crystal: Structure) -> Tuple[torch.LongTensor, torch.Tensor]:
        """
        获取邻居特征和索引
        
        参数:
            crystal: 晶体结构对象
            
        返回:
            nbr_fea_idx: 邻居索引矩阵
            nbr_fea: 邻居特征矩阵
        """
        # 获取所有邻居信息
        all_nbrs = crystal.get_all_neighbors(self.radius, include_index=True)
        
        # 按距离排序邻居
        all_nbrs = [sorted(nbrs, key=lambda x: x[1]) for nbrs in all_nbrs]
        
        nbr_fea_idx, nbr_fea = [], []
        
        for nbr in all_nbrs:
            if len(nbr) < self.max_num_nbr:
                # 如果邻居数量不足，用零填充
                warnings.warn(
                    f'Not enough neighbors to build graph. '
                    f'Found {len(nbr)} neighbors, expected {self.max_num_nbr}. '
                    f'Consider increasing radius (current: {self.radius} Å).'
                )
                
                # 邻居索引（用0填充不足的部分）
                nbr_fea_idx.append(
                    list(map(lambda x: x[2], nbr)) + 
                    [0] * (self.max_num_nbr - len(nbr))
                )
                
                # 邻居距离（用radius+1填充不足的部分）
                nbr_fea.append(
                    list(map(lambda x: x[1], nbr)) + 
                    [self.radius + 1.0] * (self.max_num_nbr - len(nbr))
                )
            else:
                # 邻居数量足够，取前max_num_nbr个
                nbr_fea_idx.append(list(map(lambda x: x[2], nbr[:self.max_num_nbr])))
                nbr_fea.append(list(map(lambda x: x[1], nbr[:self.max_num_nbr])))
        
        nbr_fea_idx = np.array(nbr_fea_idx)
        nbr_fea = np.array(nbr_fea)
        
        # 应用高斯距离扩展
        nbr_fea = self.gdf.expand(nbr_fea)
        
        return torch.LongTensor(nbr_fea_idx), torch.Tensor(nbr_fea)
    
    def process_crystal_directory(self, crystal_dir: str, output_dir: str):
        """
        处理整个晶体目录
        
        参数:
            crystal_dir: 包含CIF文件的目录
            output_dir: 输出目录
            
        返回:
            包含所有晶体图数据的字典
        """
        assert os.path.exists(crystal_dir), f"Crystal directory {crystal_dir} does not exist"
        
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        crystal_graphs = {}
        
        # 获取所有CIF文件
        cif_files = [f for f in os.listdir(crystal_dir) if f.endswith('.cif')]
        
        print(f"Processing {len(cif_files)} crystal files...")
        
        for i, cif_file in enumerate(cif_files):
            if i % 100 == 0:
                print(f"Processed {i}/{len(cif_files)} files")
            
            cif_path = os.path.join(crystal_dir, cif_file)
            crystal_id = os.path.splitext(cif_file)[0]
            
            try:
                # 转换为图结构
                atom_fea, nbr_fea, nbr_fea_idx, num_atoms = self.cif_to_graph(cif_path)
                
                # 保存结果
                crystal_graphs[crystal_id] = {
                    'atom_fea': atom_fea,
                    'nbr_fea': nbr_fea,
                    'nbr_fea_idx': nbr_fea_idx,
                    'num_atoms': num_atoms
                }
                
                # 可选：保存为单独的文件
                output_file = os.path.join(output_dir, f"{crystal_id}.pt")
                torch.save({
                    'atom_fea': atom_fea,
                    'nbr_fea': nbr_fea,
                    'nbr_fea_idx': nbr_fea_idx,
                    'num_atoms': num_atoms
                }, output_file)
                
            except Exception as e:
                print(f"Error processing {cif_file}: {str(e)}")
                continue
        
        print(f"Successfully processed {len(crystal_graphs)} crystal files")
        return crystal_graphs


def create_crystal_graph_dataset(cif_dir: str, 
                                atom_init_file: str,
                                output_dir: str,
                                max_num_nbr: int = 12,
                                radius: float = 8.0,
                                dmin: float = 0.0,
                                step: float = 0.2):
    """
    创建晶体图数据集
    
    这是一个便捷的函数，用于从CIF文件目录创建完整的图数据集
    
    参数:
        cif_dir: CIF文件目录路径
        atom_init_file: 原子特征初始化JSON文件路径
        output_dir: 输出目录路径
        max_num_nbr: 最大邻居数量
        radius: 邻居搜索半径
        dmin: 最小距离
        step: 高斯步长
        
    返回:
        包含所有晶体图数据的字典
    """
    # 创建转换器
    converter = CrystalGraphConverter(
        atom_init_file=atom_init_file,
        max_num_nbr=max_num_nbr,
        radius=radius,
        dmin=dmin,
        step=step
    )
    
    # 处理整个目录
    return converter.process_crystal_directory(cif_dir, output_dir)