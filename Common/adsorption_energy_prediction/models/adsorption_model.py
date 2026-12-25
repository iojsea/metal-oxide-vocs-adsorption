"""Two independent graph encoders and the original OC20 regression head."""
import torch
from torch import nn
from torch.nn import functional as F


class GraphConvLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc_full = nn.Linear(2 * 92 + 41, 184)
        self.bn1 = nn.BatchNorm1d(184)
        self.bn2 = nn.BatchNorm1d(92)

    def forward(self, atoms, edges, neighbors):
        centers = atoms[:, None, :].expand(-1, edges.size(1), -1)
        pairs = torch.cat((centers, atoms[neighbors], edges), dim=-1)
        hidden = self.fc_full(pairs)
        hidden = self.bn1(hidden.flatten(0, 1)).reshape_as(hidden)
        # The original model applies softplus both before splitting and to the core.
        gate, core = F.softplus(hidden).chunk(2, dim=-1)
        messages = (gate.sigmoid() * F.softplus(core)).sum(dim=1)
        return F.softplus(atoms + self.bn2(messages))


class GraphEncoder(nn.Module):
    def __init__(self, per_graph_mean=False):
        super().__init__()
        self.per_graph_mean = per_graph_mean
        self.convs = nn.ModuleList([GraphConvLayer(), GraphConvLayer()])

    def forward(self, batch, kind):
        atoms = batch[kind + '_atom_fea']
        for conv in self.convs:
            atoms = conv(atoms, batch[kind + '_nbr_fea'], batch[kind + '_nbr_fea_idx'])
        # Collation concatenates each graph's atoms contiguously in sample order.
        if self.per_graph_mean:
            graphs = atoms.split(batch[kind + '_lengths'].tolist())
            return torch.stack([graph.mean(dim=0) for graph in graphs])
        return torch.segment_reduce(atoms, 'mean', lengths=batch[kind + '_lengths'], unsafe=True)


class FusionNetwork(nn.Module):
    def __init__(self, dropout=0.2):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(187, 128), nn.Linear(128, 1)])
        self.batch_norms = nn.ModuleList([nn.BatchNorm1d(128)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, crystal, molecule, surface):
        joined = torch.cat((crystal, molecule, surface), dim=1)
        hidden = self.batch_norms[0](self.layers[0](joined))
        return self.layers[1](self.dropout(F.relu(hidden)))


class AdsorptionEnergyPredictor(nn.Module):
    def __init__(self, dropout=0.2, *, per_graph_mean=False):
        super().__init__()
        self.crystal_net = GraphEncoder(per_graph_mean)
        self.molecule_net = GraphEncoder(per_graph_mean)
        self.fusion_net = FusionNetwork(dropout)

    def forward(self, batch):
        crystal = self.crystal_net(batch, 'crystal')
        molecule = self.molecule_net(batch, 'molecule')
        return self.fusion_net(crystal, molecule, batch['surface_features']).squeeze(-1)
