"""
特征提取模块

该模块提供晶体和分子的特征提取功能，用于吸附能预测项目。
主要功能包括：
- 晶体CIF文件转图结构
- 分子CIF文件转图结构
- 原子特征初始化
- 高斯距离扩展
"""

from .crystal_graph import CrystalGraphConverter, AtomCustomJSONInitializer, GaussianDistance, create_crystal_graph_dataset
from .molecule_graph import MoleculeGraphConverter, create_molecule_graph_dataset

__all__ = [
    'CrystalGraphConverter',
    'MoleculeGraphConverter',
    'AtomCustomJSONInitializer',
    'GaussianDistance',
    'create_crystal_graph_dataset',
    'create_molecule_graph_dataset'
]