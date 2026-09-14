"""
分子图结构转换模块

该模块提供将分子CIF文件转换为图结构数据的功能，适用于吸附能预测项目。
主要功能包括：
- 从分子CIF文件读取分子结构
- 提取分子中的原子特征
- 构建分子内原子间的连接关系图
- 生成用于图神经网络的特征张量
"""

import os
import json
import numpy as np
import torch
import warnings
from typing import List, Tuple, Optional
from pymatgen.core import Molecule
from pymatgen.io.cif import CifParser

# 忽略pymatgen的CIF解析警告
warnings.filterwarnings('ignore', message='data_image0', category=UserWarning)
import warnings


class MoleculeGraphConverter:
    """
    分子图结构转换器
    
    将分子CIF文件转换为图结构数据，包括原子特征和分子内连接关系。
    与晶体不同，分子没有周期性边界条件，直接使用原子间距离判断连接关系。
    
    参数:
        atom_init_file: 原子特征初始化JSON文件路径
        max_num_nbr: 每个原子的最大邻居数量（默认12）
        radius: 邻居搜索半径（默认3.0 Å，比晶体小）
        dmin: 最小距离（默认0.0 Å）
        step: 高斯距离扩展步长（默认0.2 Å）
    """
    
    def __init__(self, 
                 atom_init_file: str,
                 max_num_nbr: int = 12,
                 radius: float = 3.0,
                 dmin: float = 0.0,
                 step: float = 0.2):
        """
        初始化分子图转换器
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
        将分子CIF文件转换为图结构数据
        
        参数:
            cif_file: 分子CIF文件路径
            
        返回:
            atom_fea: 原子特征矩阵，形状为(n_i, atom_fea_len)
            nbr_fea: 邻居特征矩阵，形状为(n_i, M, nbr_fea_len)
            nbr_fea_idx: 邻居索引矩阵，形状为(n_i, M)
            num_atoms: 原子总数
        """
        assert os.path.exists(cif_file), f"CIF file {cif_file} does not exist"
        
        # 从CIF文件读取分子结构
        molecule = self._read_molecule_from_cif(cif_file)
        
        # 获取原子特征
        atom_fea = self._get_atom_features(molecule)
        
        # 获取邻居信息
        nbr_fea_idx, nbr_fea = self._get_neighbor_features(molecule)
        
        return atom_fea, nbr_fea, nbr_fea_idx, len(molecule)
    
    def _read_molecule_from_cif(self, cif_file: str) -> Molecule:
        """
        从CIF文件读取分子结构
        
        分子CIF文件没有晶胞参数，需要特殊处理
        
        参数:
            cif_file: CIF文件路径
            
        返回:
            分子对象
        """
        try:
            # 尝试直接解析为分子
            parser = CifParser(cif_file)
            structure = parser.get_structures()[0]
            
            # 将结构转换为分子（非周期性）
            coords = []
            species = []
            
            for site in structure:
                coords.append(site.coords)
                species.append(site.specie)
            
            # 创建分子对象，不设置周期性
            molecule = Molecule(species, coords)
            return molecule
            
        except Exception as e:
            # 如果直接解析失败，手动读取原子信息
            return self._manual_read_molecule(cif_file)
    
    def _manual_read_molecule(self, cif_file: str) -> Molecule:
        """
        手动读取分子CIF文件
        
        处理没有晶胞参数的分子CIF文件
        
        参数:
            cif_file: CIF文件路径
            
        返回:
            分子对象
        """
        coords = []
        species = []
        
        with open(cif_file, 'r') as f:
            lines = f.readlines()
        
        # 查找原子位置数据
        in_atom_loop = False
        atom_site_labels = []
        reading_data = False
        
        for line in lines:
            line = line.strip()
            
            # 检测原子位置循环开始
            if 'loop_' in line:
                in_atom_loop = True
                atom_site_labels = []
                reading_data = False
                continue
            
            if in_atom_loop:
                # 检测原子位置标签
                if line.startswith('_atom_site_'):
                    atom_site_labels.append(line)
                    continue
                
                # 如果没有更多标签，开始读取数据
                if not line.startswith('_') and line and not line.startswith('#'):
                    reading_data = True
                
                # 读取原子数据
                if reading_data and line and not line.startswith('#'):
                    parts = line.split()
                    if len(parts) >= 4:  # 至少需要元素符号和3个坐标
                        try:
                            # 解析原子信息
                            element = parts[0]
                            
                            # 找到坐标列的索引
                            x_idx = -1
                            y_idx = -1
                            z_idx = -1
                            
                            for i, label in enumerate(atom_site_labels):
                                if 'Cartn_x' in label:
                                    x_idx = i
                                elif 'Cartn_y' in label:
                                    y_idx = i
                                elif 'Cartn_z' in label:
                                    z_idx = i
                            
                            # 提取坐标
                            if x_idx >= 0 and y_idx >= 0 and z_idx >= 0:
                                # 使用找到的坐标索引 - 坐标在数据部分的位置
                                # 数据格式: [元素, 标签, 多重性, x, y, z, 占位率]
                                # 或者类似的格式，我们需要找到x,y,z的位置
                                coord_start = 1  # 跳過元素符号
                                
                                # 尝试不同的坐标位置
                                if len(parts) >= 7:  # 完整格式
                                    x = float(parts[-4])  # x在倒数第4个位置
                                    y = float(parts[-3])  # y在倒数第3个位置
                                    z = float(parts[-2])  # z在倒数第2个位置
                                elif len(parts) >= 4:  # 最少需要4个字段
                                    # 尝试最后三个作为坐标
                                    x = float(parts[-3])
                                    y = float(parts[-2])
                                    z = float(parts[-1])
                                else:
                                    continue
                            else:
                                # 如果没有找到笛卡尔坐标标签，使用最后三列
                                x = float(parts[-3])
                                y = float(parts[-2])
                                z = float(parts[-1])
                            
                            coords.append([x, y, z])
                            
                            # 提取元素符号
                            element_symbol = ''.join(filter(str.isalpha, element))
                            species.append(element_symbol)
                            
                        except (ValueError, IndexError) as e:
                            print(f"解析行失败: {line}, 错误: {e}")
                            continue
        
        if not coords:
            raise ValueError(f"无法从CIF文件 {cif_file} 中读取原子坐标")
        
        # 创建分子对象
        from pymatgen.core import Element
        species_objects = [Element(s) for s in species]
        molecule = Molecule(species_objects, coords)
        return molecule
    
    def _get_atom_features(self, molecule: Molecule) -> torch.Tensor:
        """
        从分子中提取原子特征
        
        参数:
            molecule: 分子对象
            
        返回:
            原子特征矩阵
        """
        # 为每个原子获取其对应的特征向量
        atom_fea = np.vstack([
            self.atom_initializer.get_atom_fea(molecule[i].specie.number)
            for i in range(len(molecule))
        ])
        
        return torch.Tensor(atom_fea)
    
    def _get_neighbor_features(self, molecule: Molecule) -> Tuple[torch.LongTensor, torch.Tensor]:
        """
        获取分子内邻居特征和索引
        
        与晶体不同，分子没有周期性边界条件
        
        参数:
            molecule: 分子对象
            
        返回:
            nbr_fea_idx: 邻居索引矩阵
            nbr_fea: 邻居特征矩阵
        """
        nbr_fea_idx, nbr_fea = [], []
        
        for i in range(len(molecule)):
            # 获取当前原子的所有邻居
            neighbors = []
            
            for j in range(len(molecule)):
                if i != j:  # 排除自身
                    distance = molecule.get_distance(i, j)
                    if distance <= self.radius:
                        neighbors.append((j, distance))
            
            # 按距离排序
            neighbors.sort(key=lambda x: x[1])
            
            if len(neighbors) < self.max_num_nbr:
                # 如果邻居数量不足，用零填充
                if len(neighbors) == 0:
                    warnings.warn(
                        f'No neighbors found for atom {i} within radius {self.radius} Å. '
                        f'Consider increasing radius.'
                    )
                
                # 邻居索引（用0填充不足的部分）
                nbr_fea_idx.append(
                    [nbr[0] for nbr in neighbors] + 
                    [0] * (self.max_num_nbr - len(neighbors))
                )
                
                # 邻居距离（用radius+1填充不足的部分）
                nbr_fea.append(
                    [nbr[1] for nbr in neighbors] + 
                    [self.radius + 1.0] * (self.max_num_nbr - len(neighbors))
                )
            else:
                # 邻居数量足够，取前max_num_nbr个
                nbr_fea_idx.append([nbr[0] for nbr in neighbors[:self.max_num_nbr]])
                nbr_fea.append([nbr[1] for nbr in neighbors[:self.max_num_nbr]])
        
        nbr_fea_idx = np.array(nbr_fea_idx)
        nbr_fea = np.array(nbr_fea)
        
        # 应用高斯距离扩展
        nbr_fea = self.gdf.expand(nbr_fea)
        
        return torch.LongTensor(nbr_fea_idx), torch.Tensor(nbr_fea)
    
    def process_molecule_directory(self, molecule_dir: str, output_dir: str):
        """
        处理整个分子目录
        
        参数:
            molecule_dir: 包含分子CIF文件的目录
            output_dir: 输出目录
            
        返回:
            包含所有分子图数据的字典
        """
        assert os.path.exists(molecule_dir), f"Molecule directory {molecule_dir} does not exist"
        
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        molecule_graphs = {}
        
        # 获取所有CIF文件
        cif_files = [f for f in os.listdir(molecule_dir) if f.endswith('.cif')]
        
        print(f"Processing {len(cif_files)} molecule files...")
        
        for i, cif_file in enumerate(cif_files):
            if i % 10 == 0:
                print(f"Processed {i}/{len(cif_files)} files")
            
            cif_path = os.path.join(molecule_dir, cif_file)
            molecule_id = os.path.splitext(cif_file)[0]
            
            try:
                # 转换为图结构
                atom_fea, nbr_fea, nbr_fea_idx, num_atoms = self.cif_to_graph(cif_path)
                
                # 保存结果
                molecule_graphs[molecule_id] = {
                    'atom_fea': atom_fea,
                    'nbr_fea': nbr_fea,
                    'nbr_fea_idx': nbr_fea_idx,
                    'num_atoms': num_atoms
                }
                
                # 可选：保存为单独的文件
                output_file = os.path.join(output_dir, f"{molecule_id}.pt")
                torch.save({
                    'atom_fea': atom_fea,
                    'nbr_fea': nbr_fea,
                    'nbr_fea_idx': nbr_fea_idx,
                    'num_atoms': num_atoms
                }, output_file)
                
            except Exception as e:
                print(f"Error processing {cif_file}: {str(e)}")
                continue
        
        print(f"Successfully processed {len(molecule_graphs)} molecule files")
        return molecule_graphs


# 导入晶体图转换器中的类（重用）
from .crystal_graph import GaussianDistance, AtomInitializer, AtomCustomJSONInitializer


def create_molecule_graph_dataset(cif_dir: str, 
                                 atom_init_file: str,
                                 output_dir: str,
                                 max_num_nbr: int = 12,
                                 radius: float = 3.0,
                                 dmin: float = 0.0,
                                 step: float = 0.2):
    """
    创建分子图数据集
    
    这是一个便捷的函数，用于从分子CIF文件目录创建完整的图数据集
    
    参数:
        cif_dir: 分子CIF文件目录路径
        atom_init_file: 原子特征初始化JSON文件路径
        output_dir: 输出目录路径
        max_num_nbr: 最大邻居数量
        radius: 邻居搜索半径（分子通常使用较小的半径）
        dmin: 最小距离
        step: 高斯步长
        
    返回:
        包含所有分子图数据的字典
    """
    # 创建转换器
    converter = MoleculeGraphConverter(
        atom_init_file=atom_init_file,
        max_num_nbr=max_num_nbr,
        radius=radius,
        dmin=dmin,
        step=step
    )
    
    # 处理整个目录
    return converter.process_molecule_directory(cif_dir, output_dir)