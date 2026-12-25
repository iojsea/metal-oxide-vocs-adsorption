import torch
from torch import nn


class GCNNet(nn.Module):
    def __init__(self, features, mean, std):
        super().__init__()
        self.register_buffer('mean', torch.tensor(float(mean)))
        self.register_buffer('std', torch.tensor(float(std)))
        self.input_layer = nn.Linear(features, 64)
        self.convs = nn.ModuleList(nn.Linear(64, 64) for _ in range(3))
        self.head = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Dropout(.1), nn.Linear(64, 1))

    def forward(self, x, adj):
        # The adjacency already includes self loops; zero diagonals mark padding or masked atoms.
        mask = adj.diagonal(dim1=1, dim2=2).unsqueeze(-1)
        inv = adj.sum(-1).clamp_min(1).rsqrt()
        norm = inv[:,:,None] * adj * inv[:,None,:]
        h = self.input_layer(x).relu() * mask
        for layer in self.convs:
            h = h + layer(norm @ h).relu() * mask
        total = h.sum(1)
        pooled = torch.cat([total / mask.sum(1).clamp_min(1), total / 10], dim=1)
        return self.mean + self.std * self.head(pooled).flatten()
