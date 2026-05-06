import torch
from torch import nn
from ..layers.mlp import make_mlp
from ..data.pocket import ATOM_TYPES


class ContextEncoder(nn.Module):
    def __init__(self, hidden_dim=128, aa_vocab=20):
        super().__init__()
        self.atom_emb = nn.Embedding(max(ATOM_TYPES)+1, hidden_dim)
        self.aa_emb = nn.Embedding(aa_vocab, hidden_dim)
        self.surface_emb = nn.Linear(1, hidden_dim)
        self.mol_atom_emb = nn.Embedding(max(ATOM_TYPES)+1, hidden_dim)
        self.pocket_mix = make_mlp([hidden_dim + 3, hidden_dim, hidden_dim])
        self.ligand_mix = make_mlp([hidden_dim + 3, hidden_dim, hidden_dim])
        self.ctx_proj = make_mlp([hidden_dim*2, hidden_dim, hidden_dim])

    def encode_pocket(self, pocket):
        z = self.atom_emb(pocket.z)
        aa = self.aa_emb(pocket.aa)
        surf = self.surface_emb(pocket.surface.unsqueeze(-1))
        pos = pocket.pos
        local = torch.cat([z + aa + surf, pos], dim=-1)
        h = self.pocket_mix(local)
        g = h.mean(dim=0, keepdim=True)
        return h, g

    def encode_ligand(self, mol, device):
        if not mol.atom_z:
            return torch.zeros((0, self.atom_emb.embedding_dim), device=device), torch.zeros((1, self.atom_emb.embedding_dim), device=device)
        z = torch.tensor(mol.atom_z, dtype=torch.long, device=device)
        pos = torch.tensor(mol.atom_pos, dtype=torch.float32, device=device)
        h = self.mol_atom_emb(z)
        h = self.ligand_mix(torch.cat([h, pos], dim=-1))
        g = h.mean(dim=0, keepdim=True)
        return h, g

    def forward(self, pocket, mol, device):
        p_h, p_g = self.encode_pocket(pocket)
        l_h, l_g = self.encode_ligand(mol, device)
        ctx_g = self.ctx_proj(torch.cat([p_g, l_g], dim=-1))
        return {
            'pocket_h': p_h,
            'pocket_g': p_g,
            'ligand_h': l_h,
            'ligand_g': l_g,
            'context_g': ctx_g,
        }
