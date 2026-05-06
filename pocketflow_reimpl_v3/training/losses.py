import torch
import torch.nn.functional as F


def focal_loss(logits, targets):
    return F.binary_cross_entropy_with_logits(logits, targets.float())


def atom_loss(logits, targets):
    return F.cross_entropy(logits, targets.long())


def bond_loss(logits, targets):
    return F.cross_entropy(logits, targets.long())


def mdn_nll(pi, mu, sigma, target):
    target = target.unsqueeze(0).expand_as(mu)
    norm = torch.distributions.Normal(mu, sigma)
    logp = norm.log_prob(target).sum(dim=-1)
    weighted = torch.log(pi + 1e-8) + logp
    return -torch.logsumexp(weighted, dim=0)
