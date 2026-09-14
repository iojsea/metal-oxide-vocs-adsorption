from __future__ import print_function, division

import csv
import functools
import json
import os
import random
import warnings

import numpy as np
import torch
from pymatgen.core.structure import Structure
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.dataloader import default_collate
from torch.utils.data.sampler import SubsetRandomSampler
from typing import Any, Dict, Set, Optional, Tuple, List, Union, Iterable


def get_train_val_test_loader(dataset, collate_fn=default_collate,
                              batch_size=64, train_ratio=None,
                              val_ratio=0.1, test_ratio=0.1, return_test=False,
                              num_workers=1, pin_memory=False, **kwargs):
    """
    将数据集划分为训练、验证、测试数据集的实用函数。

    !!! 使用该函数前需要先对数据集进行打乱处理！！！

    参数
    ----------
    dataset: torch.utils.data.Dataset
    待划分的完整数据集。
    collate_fn: torch.utils.data.DataLoader
    batch_size: int
    train_ratio: float
    val_ratio: float
    test_ratio: float
    return_test: bool
    是否返回测试数据集加载器。如果为False，最后的test_size数据将被隐藏。
    num_workers: int
    pin_memory: bool

    返回值
    -------
    train_loader: torch.utils.data.DataLoader
    随机采样训练数据的DataLoader。
    val_loader: torch.utils.data.DataLoader
    随机采样验证数据的DataLoader。
    (test_loader): torch.utils.data.DataLoader
    随机采样测试数据的DataLoader，当return_test=True时返回。
    """
    total_size = len(dataset)
    train_size_kw = kwargs.get('train_size')
    test_size_kw = kwargs.get('test_size')
    val_size_kw = kwargs.get('val_size')
    if train_size_kw is None:
        if train_ratio is None:
            assert val_ratio + test_ratio < 1
            train_ratio = 1 - val_ratio - test_ratio
            print(f'[Warning] train_ratio is None, using 1 - val_ratio - '
                  f'test_ratio = {train_ratio} as training data.')
        else:
            assert train_ratio + val_ratio + test_ratio <= 1
    indices = list(range(total_size))
    if train_size_kw is not None:
        train_size = int(train_size_kw)
    else:
        assert train_ratio is not None
        train_size = int(float(train_ratio) * total_size)
    test_size = int(test_size_kw) if test_size_kw is not None else int(test_ratio * total_size)
    valid_size = int(val_size_kw) if val_size_kw is not None else int(val_ratio * total_size)
    train_sampler = SubsetRandomSampler(indices[:train_size])
    val_sampler = SubsetRandomSampler(
        indices[-(valid_size + test_size):-test_size])
    test_sampler: Optional[SubsetRandomSampler] = None  # 避免静态检查“可能未绑定”
    if return_test:
        test_sampler = SubsetRandomSampler(indices[-test_size:])
    train_loader = DataLoader(dataset, batch_size=batch_size,
                              sampler=train_sampler,
                              num_workers=num_workers,
                              collate_fn=collate_fn, pin_memory=pin_memory)
    val_loader = DataLoader(dataset, batch_size=batch_size,
                            sampler=val_sampler,
                            num_workers=num_workers,
                            collate_fn=collate_fn, pin_memory=pin_memory)
    test_loader: Optional[DataLoader[Any]] = None  # 避免静态检查“可能未绑定”
    if return_test:
        test_loader = DataLoader(dataset, batch_size=batch_size,
                                 sampler=test_sampler,
                                 num_workers=num_workers,
                                 collate_fn=collate_fn, pin_memory=pin_memory)
    if return_test:
        return train_loader, val_loader, test_loader
    else:
        return train_loader, val_loader


def collate_pool(dataset_list):
    """
    整理数据列表并返回用于预测晶体性质的批次。

    参数
    ----------

    dataset_list：每个数据点的元组列表。
    （atom_fea、nbr_fea、nbr_fea_idx、target）

    atom_fea：torch.Tensor，形状为（n_i，atom_fea_len）
    nbr_fea：torch.Tensor，形状为（n_i，M，nbr_fea_len）
    nbr_fea_idx：torch.LongTensor，形状为（n_i，M）
    target：torch.Tensor，形状为（1，）
    cif_id：字符串或整数

    返回值
    -------
    N = sum(n_i)；N0 = sum(i)

    batch_atom_fea：torch.Tensor，形状为（N，orig_atom_fea_len）
    来自原子类型的原子特征
    batch_nbr_fea：torch.Tensor，形状为（N，M，nbr_fea_len）
    每个原子的M个邻居的键特征
    batch_nbr_fea_idx：torch.LongTensor，形状为（N，M）
    每个原子的M个邻居的索引
    crystal_atom_idx：长度为N0的torch.LongTensor列表
    从晶体索引到原子索引的映射
    target：torch.Tensor，形状为（N，1）
    用于预测的目标值
    batch_cif_ids：列表
    """
    batch_atom_fea, batch_nbr_fea, batch_nbr_fea_idx = [], [], []
    crystal_atom_idx, batch_target = [], []
    batch_cif_ids = []
    base_idx = 0
    for i, ((atom_fea, nbr_fea, nbr_fea_idx), target, cif_id)\
            in enumerate(dataset_list):
        n_i = atom_fea.shape[0]  # number of atoms for this crystal
        batch_atom_fea.append(atom_fea)
        batch_nbr_fea.append(nbr_fea)
        batch_nbr_fea_idx.append(nbr_fea_idx+base_idx)
        new_idx = torch.LongTensor(np.arange(n_i)+base_idx)
        crystal_atom_idx.append(new_idx)
        batch_target.append(target)
        batch_cif_ids.append(cif_id)
        base_idx += n_i
    return (torch.cat(batch_atom_fea, dim=0),
            torch.cat(batch_nbr_fea, dim=0),
            torch.cat(batch_nbr_fea_idx, dim=0),
            crystal_atom_idx),\
        torch.stack(batch_target, dim=0),\
        batch_cif_ids


class GaussianDistance(object):
    """
    通过高斯基组扩展距离。

    Unit: angstrom
    """
    def __init__(self, dmin, dmax, step, var=None):
        """
        参数
        ----------

        dmin: 浮点数
          最小原子间距
        dmax: 浮点数
          最大原子间距
        step: 浮点数
          高斯滤波器的步长
        """
        assert dmin < dmax
        assert dmax - dmin > step
        self.filter = np.arange(dmin, dmax+step, step)
        if var is None:
            var = step
        self.var = var

    def expand(self, distances):
        """
        对numpy距离数组应用高斯距离滤波器

        参数
        ----------

        distance: np.array，形状为n维数组
          任意形状的距离矩阵

        返回值
        -------
        expanded_distance: 形状为（n+1）维数组
          扩展后的距离矩阵，最后一个维度的长度为self.filter的长度
        """
        return np.exp(-(distances[..., np.newaxis] - self.filter)**2 /
                      self.var**2)


class AtomInitializer(object):
    """
    用于初始化原子向量表示的基类。

    !!! 每个数据集使用一个AtomInitializer !!!
    """
    def __init__(self, atom_types: Iterable[int]):
        self.atom_types: Set[int] = set(atom_types)
        self._embedding: Dict[int, Any] = {}
        self._decodedict: Dict[Any, int] = {}

    def get_atom_fea(self, atom_type):
        assert atom_type in self.atom_types
        return self._embedding[atom_type]

    def load_state_dict(self, state_dict):
        self._embedding = state_dict
        self.atom_types = set(self._embedding.keys())
        self._decodedict = {idx: atom_type for atom_type, idx in
                            self._embedding.items()}

    def state_dict(self):
        return self._embedding

    def decode(self, idx):
        if not hasattr(self, '_decodedict'):
            self._decodedict = {idx: atom_type for atom_type, idx in
                                self._embedding.items()}
        return self._decodedict[idx]


class AtomCustomJSONInitializer(AtomInitializer):
    """
    使用JSON文件初始化原子特征向量，该文件是一个Python字典，将元素序号映射到表示该元素特征向量的列表。

    参数
    ----------

    elem_embedding_file: str
    .json文件的路径
    """
    def __init__(self, elem_embedding_file):
        with open(elem_embedding_file) as f:
            elem_embedding = json.load(f)
        elem_embedding = {int(key): value for key, value
                          in elem_embedding.items()}
        atom_types = set(elem_embedding.keys())
        super(AtomCustomJSONInitializer, self).__init__(atom_types)
        for key, value in elem_embedding.items():
            self._embedding[key] = np.array(value, dtype=float)


class CIFData(Dataset[Tuple[Tuple[torch.Tensor, torch.Tensor, torch.LongTensor], torch.Tensor, str]]):
    """
    CIFData数据集是一个数据集的包装器，其中晶体结构以CIF文件的形式存储。该数据集应具有以下目录结构：

    root_dir
    ├── id_prop.csv
    ├── atom_init.json
    ├── id0.cif
    ├── id1.cif
    ├── ...

    id_prop.csv：一个包含两列的CSV文件。第一列记录每个晶体的唯一ID，第二列记录目标属性的值。

    atom_init.json：一个JSON文件，存储每个元素的初始化向量。

    ID.cif：一个记录晶体结构的CIF文件，其中ID是该晶体的唯一标识。

    参数
    ----------

    root_dir：字符串
        数据集根目录的路径
    max_num_nbr：整数
        构建晶体图时的最大邻居数量
    radius：浮点数
        搜索邻居的截断半径
    dmin：浮点数
        构建GaussianDistance的最小距离
    step：浮点数
        构建GaussianDistance的步长
    random_seed：整数
        用于打乱数据集的随机种子

    返回值
    -------

    atom_fea：torch.Tensor，形状为 (n_i, atom_fea_len)
    nbr_fea：torch.Tensor，形状为 (n_i, M, nbr_fea_len)
    nbr_fea_idx：torch.LongTensor，形状为 (n_i, M)
    target：torch.Tensor，形状为 (1, )
    cif_id：字符串或整数
    """
    def __init__(self, root_dir, max_num_nbr=12, radius=8, dmin=0, step=0.2,
                 random_seed=123):
        self.root_dir = root_dir
        self.max_num_nbr, self.radius = max_num_nbr, radius
        assert os.path.exists(root_dir), 'root_dir does not exist!'
        id_prop_file = os.path.join(self.root_dir, 'id_prop.csv')
        assert os.path.exists(id_prop_file), 'id_prop.csv does not exist!'
        with open(id_prop_file) as f:
            reader = csv.reader(f)
            self.id_prop_data = [row for row in reader]
        random.seed(random_seed)
        random.shuffle(self.id_prop_data)
        atom_init_file = os.path.join(self.root_dir, 'atom_init.json')
        assert os.path.exists(atom_init_file), 'atom_init.json does not exist!'
        self.ari = AtomCustomJSONInitializer(atom_init_file)
        self.gdf = GaussianDistance(dmin=dmin, dmax=self.radius, step=step)

    def __len__(self) -> int:
        return len(self.id_prop_data)


    def __getitem__(self, idx: int) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.LongTensor], torch.Tensor, str]:
        cif_id, target = self.id_prop_data[idx]
        crystal = Structure.from_file(os.path.join(self.root_dir,
                                                   cif_id+'.cif'))
        atom_fea = np.vstack([self.ari.get_atom_fea(crystal[i].specie.number)
                              for i in range(len(crystal))])
        atom_fea = torch.Tensor(atom_fea)
        all_nbrs = crystal.get_all_neighbors(self.radius, include_index=True)
        all_nbrs = [sorted(nbrs, key=lambda x: x[1]) for nbrs in all_nbrs]
        nbr_fea_idx, nbr_fea = [], []
        for nbr in all_nbrs:
            if len(nbr) < self.max_num_nbr:
                warnings.warn('{} not find enough neighbors to build graph. '
                              'If it happens frequently, consider increase '
                              'radius.'.format(cif_id))
                nbr_fea_idx.append(list(map(lambda x: x[2], nbr)) +
                                   [0] * (self.max_num_nbr - len(nbr)))
                nbr_fea.append(list(map(lambda x: x[1], nbr)) +
                               [self.radius + 1.] * (self.max_num_nbr -
                                                     len(nbr)))
            else:
                nbr_fea_idx.append(list(map(lambda x: x[2],
                                            nbr[:self.max_num_nbr])))
                nbr_fea.append(list(map(lambda x: x[1],
                                        nbr[:self.max_num_nbr])))
        nbr_fea_idx, nbr_fea = np.array(nbr_fea_idx), np.array(nbr_fea)
        nbr_fea = self.gdf.expand(nbr_fea)
        atom_fea = torch.Tensor(atom_fea)
        nbr_fea = torch.Tensor(nbr_fea)
        nbr_fea_idx = torch.LongTensor(nbr_fea_idx)
        target = torch.Tensor([float(target)])
        return (atom_fea, nbr_fea, nbr_fea_idx), target, cif_id
