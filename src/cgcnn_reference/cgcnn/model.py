from __future__ import print_function, division

import torch
import torch.nn as nn


class ConvLayer(nn.Module):
    """
    图上的卷积操作
    """
    def __init__(self, atom_fea_len, nbr_fea_len):
        """
        初始化卷积层（ConvLayer）。

        参数
        ----------

        atom_fea_len: int
          原子隐藏特征的维度。
        nbr_fea_len: int
          键（邻接）特征的维度。
        """
        super(ConvLayer, self).__init__()
        self.atom_fea_len = atom_fea_len
        self.nbr_fea_len = nbr_fea_len
        self.fc_full = nn.Linear(2*self.atom_fea_len+self.nbr_fea_len,
                                 2*self.atom_fea_len)
        self.sigmoid = nn.Sigmoid()
        self.softplus1 = nn.Softplus()
        self.bn1 = nn.BatchNorm1d(2*self.atom_fea_len)
        self.bn2 = nn.BatchNorm1d(self.atom_fea_len)
        self.softplus2 = nn.Softplus()

    def forward(self, atom_in_fea, nbr_fea, nbr_fea_idx):
        """
        前向传播

        N: 批次中原子的总数
        M: 每个原子的最大邻居数

        参数
        ----------

        atom_in_fea: Variable(torch.Tensor)，形状 (N, atom_fea_len)
          卷积前的原子隐藏特征
        nbr_fea: Variable(torch.Tensor)，形状 (N, M, nbr_fea_len)
          每个原子的 M 个邻居的键特征
        nbr_fea_idx: torch.LongTensor，形状 (N, M)
          每个原子的 M 个邻居的索引

        返回
        -------

        atom_out_fea: nn.Variable，形状 (N, atom_fea_len)
          卷积后的原子隐藏特征

        """
        # TODO 索引为 0 的填充是否会带来问题？
        N, M = nbr_fea_idx.shape
        # convolution
        atom_nbr_fea = atom_in_fea[nbr_fea_idx, :]
        total_nbr_fea = torch.cat(
            [atom_in_fea.unsqueeze(1).expand(N, M, self.atom_fea_len),
             atom_nbr_fea, nbr_fea], dim=2)
        total_gated_fea = self.fc_full(total_nbr_fea)
        total_gated_fea = self.bn1(total_gated_fea.view(
            -1, self.atom_fea_len*2)).view(N, M, self.atom_fea_len*2)
        nbr_filter, nbr_core = total_gated_fea.chunk(2, dim=2)
        nbr_filter = self.sigmoid(nbr_filter)
        nbr_core = self.softplus1(nbr_core)
        nbr_sumed = torch.sum(nbr_filter * nbr_core, dim=1)
        nbr_sumed = self.bn2(nbr_sumed)
        out = self.softplus2(atom_in_fea + nbr_sumed)
        return out


class CrystalGraphConvNet(nn.Module):
    """
    创建用于预测材料整体性质的晶体图卷积神经网络（CGCNN）。
    """
    def __init__(self, orig_atom_fea_len, nbr_fea_len,
                 atom_fea_len=64, n_conv=3, h_fea_len=128, n_h=1,
                 classification=False):
        """
        初始化晶体图卷积网络（CrystalGraphConvNet）。

        参数
        ----------

        orig_atom_fea_len: int
          输入中的原子特征维度。
        nbr_fea_len: int
          键（邻接）特征维度。
        atom_fea_len: int
          卷积层中的原子隐藏特征维度。
        n_conv: int
          卷积层数量。
        h_fea_len: int
          池化之后的隐藏特征维度。
        n_h: int
          池化之后的全连接隐藏层数量。
        classification: bool
          是否为分类任务（True 输出两类的对数概率；False 为回归输出标量）。
        """
        super(CrystalGraphConvNet, self).__init__()
        self.classification = classification
        self.embedding = nn.Linear(orig_atom_fea_len, atom_fea_len)
        self.convs = nn.ModuleList([ConvLayer(atom_fea_len=atom_fea_len,
                                    nbr_fea_len=nbr_fea_len)
                                    for _ in range(n_conv)])
        self.conv_to_fc = nn.Linear(atom_fea_len, h_fea_len)
        self.conv_to_fc_softplus = nn.Softplus()
        if n_h > 1:
            self.fcs = nn.ModuleList([nn.Linear(h_fea_len, h_fea_len)
                                      for _ in range(n_h-1)])
            self.softpluses = nn.ModuleList([nn.Softplus()
                                             for _ in range(n_h-1)])
        if self.classification:
            self.fc_out = nn.Linear(h_fea_len, 2)
        else:
            self.fc_out = nn.Linear(h_fea_len, 1)
        if self.classification:
            self.logsoftmax = nn.LogSoftmax(dim=1)
            self.dropout = nn.Dropout()

    def forward(self, atom_fea, nbr_fea, nbr_fea_idx, crystal_atom_idx):
        """
        前向传播

        N: 批次中原子的总数
        M: 每个原子的最大邻居数
        N0: 批次中晶体的总数

        参数
        ----------

        atom_fea: Variable(torch.Tensor)，形状 (N, orig_atom_fea_len)
          由原子类型得到的原子特征
        nbr_fea: Variable(torch.Tensor)，形状 (N, M, nbr_fea_len)
          每个原子的 M 个邻居的键特征
        nbr_fea_idx: torch.LongTensor，形状 (N, M)
          每个原子的 M 个邻居的索引
        crystal_atom_idx: 长度为 N0 的 torch.LongTensor 列表
          从晶体索引到原子索引的映射

        返回
        -------

        prediction: nn.Variable，形状 (N, ) 或 (N, 2)
          若为回归任务返回标量预测；若为分类任务返回每类的对数概率。
        """
        atom_fea = self.embedding(atom_fea)
        for conv_func in self.convs:
            atom_fea = conv_func(atom_fea, nbr_fea, nbr_fea_idx)
        crys_fea = self.pooling(atom_fea, crystal_atom_idx)
        crys_fea = self.conv_to_fc(self.conv_to_fc_softplus(crys_fea))
        crys_fea = self.conv_to_fc_softplus(crys_fea)
        if self.classification:
            crys_fea = self.dropout(crys_fea)
        if hasattr(self, 'fcs') and hasattr(self, 'softpluses'):
            for fc, softplus in zip(self.fcs, self.softpluses):
                crys_fea = softplus(fc(crys_fea))
        out = self.fc_out(crys_fea)
        if self.classification:
            out = self.logsoftmax(out)
        return out

    def pooling(self, atom_fea, crystal_atom_idx):
        """
        将原子特征汇聚（池化）为晶体级特征

        N: 批次中原子的总数
        N0: 批次中晶体的总数

        参数
        ----------

        atom_fea: Variable(torch.Tensor)，形状 (N, atom_fea_len)
          批次内的原子特征向量
        crystal_atom_idx: 长度为 N0 的 torch.LongTensor 列表
          从晶体索引到原子索引的映射
        """
        assert sum([len(idx_map) for idx_map in crystal_atom_idx]) ==\
            atom_fea.data.shape[0]
        summed_fea = [torch.mean(atom_fea[idx_map], dim=0, keepdim=True)
                      for idx_map in crystal_atom_idx]
        return torch.cat(summed_fea, dim=0)
