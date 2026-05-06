import torch
from torch import nn
from ..layers.mlp import make_mlp


class FocalNet(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.score = make_mlp([hidden_dim*2 + 3, hidden_dim, 1])

    def forward(self, ctx, pocket, mol, temperature=1.0):
        # choose ligand atom if exists else pocket surface atom
        if mol.atom_z:
            lig_h = ctx['ligand_h']
            lig_pos = torch.tensor(mol.atom_pos, dtype=torch.float32, device=lig_h.device)
            center = pocket.pos.mean(dim=0, keepdim=True).to(lig_h.device)
            logits = self.score(torch.cat([lig_h, ctx['context_g'].expand_as(lig_h), lig_pos - center], dim=-1)).squeeze(-1)
            probs = torch.softmax(logits / max(temperature, 1e-3), dim=0)
            idx = torch.multinomial(probs, 1).item()
            return {'source':'ligand', 'index': idx, 'feature': lig_h[idx:idx+1], 'pos': lig_pos[idx:idx+1]}
        else:
            p_h = ctx['pocket_h']
            p_pos = pocket.pos.to(p_h.device)
            surf_bias = pocket.surface.to(p_h.device) * 1.5
            center = p_pos.mean(dim=0, keepdim=True)
            logits = self.score(torch.cat([p_h, ctx['context_g'].expand_as(p_h), p_pos - center], dim=-1)).squeeze(-1) + surf_bias
            probs = torch.softmax(logits / max(temperature, 1e-3), dim=0)
            idx = torch.multinomial(probs, 1).item()
            return {'source':'pocket', 'index': idx, 'feature': p_h[idx:idx+1], 'pos': p_pos[idx:idx+1]}
