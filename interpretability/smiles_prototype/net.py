import torch
import torch.nn.functional as F

from torch import nn
from torch.nn import Linear
from torch.nn import BatchNorm1d
from torch_geometric.nn import GCNConv, GlobalAttention
from torch_geometric.nn import global_add_pool, global_mean_pool

n_features = 29  # 原子特征维度
hidden = 1024

class GCNNet(torch.nn.Module):
    """
    图卷积神经网络模型，用于吸附能预测
    """
    def __init__(self):
        super(GCNNet, self).__init__()
        self.conv1 = GCNConv(n_features, 1024, cached=False)  # 第一层GCN卷积
        self.bn1 = BatchNorm1d(1024)  # 批归一化
        self.conv2 = GCNConv(1024, 512, cached=False)  # 第二层GCN卷积
        self.bn2 = BatchNorm1d(512)  # 批归一化
        self.conv3 = GCNConv(512, 256, cached=False)  # 第三层GCN卷积
        self.bn3 = BatchNorm1d(256)  # 批归一化
        self.conv4 = GCNConv(256, 512, cached=False)  # 第四层GCN卷积
        self.bn4 = BatchNorm1d(512)  # 批归一化
        self.conv5 = GCNConv(512, 1024, cached=False)  # 第五层GCN卷积
        self.bn5 = BatchNorm1d(1024)  # 批归一化

        self.att = GlobalAttention(Linear(hidden, 1))  # 全局注意力池化
        self.fc2 = Linear(1024, 128)  # 全连接层
        self.fc3 = Linear(128, 16)  # 全连接层
        self.fc4 = Linear(16, 1)  # 输出层，预测吸附能

    def reset_parameters(self):
        """
        重置模型参数
        """
        self.conv1.reset_parameters()
        self.conv2.reset_parameters()
        self.conv3.reset_parameters()
        self.conv4.reset_parameters()
        self.conv5.reset_parameters()

        self.att.reset_parameters()
        self.fc2.reset_parameters()
        self.fc3.reset_parameters()
        self.fc4.reset_parameters()

    def forward(self, data):
        """
        前向传播
        :param data: PyTorch Geometric Data对象
        :return: 预测的吸附能
        """
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = F.relu(self.conv1(x, edge_index))
        x = self.bn1(x)
        x = F.relu(self.conv2(x, edge_index))
        x = self.bn2(x)
        x = F.relu(self.conv3(x, edge_index))
        x = self.bn3(x)
        x = F.relu(self.conv4(x, edge_index))
        x = self.bn4(x)
        x = F.relu(self.conv5(x, edge_index))
        x = self.bn5(x)
        x = self.att(x, batch)  # 全局注意力池化

        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.fc4(x)
        return x