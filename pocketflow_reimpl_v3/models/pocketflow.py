from torch import nn
from .context_encoder import ContextEncoder
from .focal_net import FocalNet
from .atom_flow import AtomFlow
from .position_predictor_mdn import PositionPredictorMDN
from .bond_flow import BondFlow


class PocketFlowV3(nn.Module):
    def __init__(self, hidden_dim=128, n_mdn_components=4):
        super().__init__()
        self.context_encoder = ContextEncoder(hidden_dim=hidden_dim)
        self.focal_net = FocalNet(hidden_dim=hidden_dim)
        self.atom_flow = AtomFlow(hidden_dim=hidden_dim)
        self.position_predictor = PositionPredictorMDN(hidden_dim=hidden_dim, n_components=n_mdn_components)
        self.bond_flow = BondFlow(hidden_dim=hidden_dim)
