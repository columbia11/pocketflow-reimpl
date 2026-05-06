import torch
from torch import nn
from ..layers.mlp import make_mlp
from ..data.pocket import ATOM_TYPES


class AtomFlow(nn.Module):
    def __init__(self, hidden_dim=128, num_atom_types=None):
        super().__init__()
        self.num_atom_types = num_atom_types or len(ATOM_TYPES)
        self.atom_types = ATOM_TYPES
        self.head = make_mlp([hidden_dim*2 + 3, hidden_dim, self.num_atom_types])

    def forward(self, ctx_g, focal_feat, focal_pos, temperature=1.0, penalties=None):
        logits = self.head(torch.cat([ctx_g, focal_feat, focal_pos], dim=-1)).squeeze(0)
        if penalties is not None:
            logits = logits - penalties.to(logits.device)
        probs = torch.softmax(logits / max(temperature, 1e-3), dim=-1)
        idx = torch.multinomial(probs, 1).item()
        z = self.atom_types[idx]
        return z, idx, probs
