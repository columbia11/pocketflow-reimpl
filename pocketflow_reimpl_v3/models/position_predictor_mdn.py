import torch
from torch import nn
from ..layers.mlp import make_mlp


class PositionPredictorMDN(nn.Module):
    def __init__(self, hidden_dim=128, n_components=4):
        super().__init__()
        self.n_components = n_components
        self.net = make_mlp([hidden_dim*2 + 3 + 16, hidden_dim, hidden_dim])
        self.pi = nn.Linear(hidden_dim, n_components)
        self.mu = nn.Linear(hidden_dim, n_components * 3)
        self.sigma = nn.Linear(hidden_dim, n_components * 3)
        self.atom_emb = nn.Embedding(64, 16)

    def forward(self, ctx_g, focal_feat, focal_pos, atom_type_idx, temperature=1.0):
        atom_emb = self.atom_emb(torch.tensor([atom_type_idx], device=ctx_g.device))
        h = self.net(torch.cat([ctx_g, focal_feat, focal_pos, atom_emb], dim=-1))
        pi = torch.softmax(self.pi(h).squeeze(0) / max(temperature, 1e-3), dim=-1)
        mu = self.mu(h).view(self.n_components, 3)
        sigma = torch.exp(self.sigma(h).view(self.n_components, 3)).clamp(0.05, 1.5)
        return pi, mu, sigma

    def sample(self, focal_pos, pi, mu, sigma, max_tries=24):
        comp = torch.multinomial(pi, 1).item()
        for _ in range(max_tries):
            eps = torch.randn(3, device=focal_pos.device)
            rel = mu[comp] + eps * sigma[comp]
            pos = focal_pos.squeeze(0) + rel
            d = torch.norm(rel).item()
            if 1.0 <= d <= 2.2:
                return pos.unsqueeze(0)
        rel = mu[comp]
        return (focal_pos.squeeze(0) + rel).unsqueeze(0)
