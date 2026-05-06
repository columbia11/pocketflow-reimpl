import torch
from torch import nn
from .mlp import make_mlp


class TriangleInteraction(nn.Module):
    """Simplified triangle interaction for (new_atom, candidate, focal) triplets."""
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.edge_mlp = make_mlp([hidden_dim * 3 + 3, hidden_dim, hidden_dim])
        self.out = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, new_feat, cand_feat, focal_feat, d_new_cand, d_new_focal, d_cand_focal):
        x = torch.cat([
            new_feat,
            cand_feat,
            focal_feat,
            d_new_cand.unsqueeze(-1),
            d_new_focal.unsqueeze(-1),
            d_cand_focal.unsqueeze(-1),
        ], dim=-1)
        h = self.edge_mlp(x)
        return self.out(h)
