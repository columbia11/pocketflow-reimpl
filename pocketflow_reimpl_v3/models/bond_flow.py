import torch
from torch import nn
from ..layers.mlp import make_mlp
from ..layers.triangle import TriangleInteraction


class BondFlow(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.cand_mlp = make_mlp([hidden_dim*3 + 9, hidden_dim, hidden_dim])
        self.tri = TriangleInteraction(hidden_dim)
        self.out = nn.Linear(hidden_dim, 4)  # 0 none, 1 single, 2 double, 3 triple

    def score_candidates(self, new_feat, focal_feat, focal_pos, cand_feats, cand_pos, new_pos):
        n = cand_feats.size(0)
        new_expand = new_feat.expand(n, -1)
        focal_expand = focal_feat.expand(n, -1)
        d_new_cand = torch.norm(new_pos - cand_pos, dim=-1)
        d_new_focal = torch.norm(new_pos - focal_pos, dim=-1).expand(n)
        d_cand_focal = torch.norm(cand_pos - focal_pos, dim=-1)
        base = self.cand_mlp(torch.cat([new_expand, cand_feats, focal_expand, new_pos.expand(n, -1), cand_pos, focal_pos.expand(n, -1)], dim=-1))
        tri = self.tri(new_expand, cand_feats, focal_expand, d_new_cand, d_new_focal, d_cand_focal)
        logits = self.out(base + tri)
        return logits
