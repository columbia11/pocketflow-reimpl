from __future__ import annotations
import json
from pathlib import Path
from typing import List
import torch
from rdkit import Chem
from rdkit.Chem import SDWriter
from ..data.pocket import parse_pocket_pdb, ATOM_TYPE_TO_IDX
from ..data.molecule import GeneratedMol
from ..chemistry.constraints import can_add_bond, anti_collapse_penalty, bond_distance_ok
from .. import PocketFlowV3


class PocketFlowGenerator:
    def __init__(self, device='cpu', hidden_dim=128, temperature_atom=1.2, temperature_pos=1.1, temperature_bond=1.0):
        self.device = torch.device(device)
        self.model = PocketFlowV3(hidden_dim=hidden_dim).to(self.device)
        self.temperature_atom = temperature_atom
        self.temperature_pos = temperature_pos
        self.temperature_bond = temperature_bond

    def _atom_penalties(self, mol: GeneratedMol):
        vals = []
        for z in self.model.atom_flow.atom_types:
            vals.append(anti_collapse_penalty(mol, z))
        return torch.tensor(vals, dtype=torch.float32, device=self.device)

    def _candidate_features(self, ctx, mol, pocket):
        if mol.atom_z:
            l_h = ctx['ligand_h']
            l_pos = torch.tensor(mol.atom_pos, dtype=torch.float32, device=self.device)
            return l_h, l_pos
        return torch.zeros((0, ctx['context_g'].size(-1)), device=self.device), torch.zeros((0, 3), device=self.device)

    def generate_one(self, pocket, max_atoms=12):
        mol = GeneratedMol()
        for _ in range(max_atoms):
            ctx = self.model.context_encoder(pocket, mol, self.device)
            focal = self.model.focal_net(ctx, pocket, mol)
            penalties = self._atom_penalties(mol)
            z, atom_idx, _ = self.model.atom_flow(ctx['context_g'], focal['feature'], focal['pos'], temperature=self.temperature_atom, penalties=penalties)
            pi, mu, sigma = self.model.position_predictor(ctx['context_g'], focal['feature'], focal['pos'], ATOM_TYPE_TO_IDX[z], temperature=self.temperature_pos)
            new_pos = self.model.position_predictor.sample(focal['pos'], pi, mu, sigma)
            new_idx = mol.add_atom(z, new_pos.squeeze(0).detach().cpu().tolist())
            # recompute context after adding atom for bond scoring
            ctx2 = self.model.context_encoder(pocket, mol, self.device)
            if new_idx > 0:
                cand_feats = ctx2['ligand_h'][:-1]
                cand_pos = torch.tensor(mol.atom_pos[:-1], dtype=torch.float32, device=self.device)
                if cand_feats.size(0) > 0:
                    new_feat = ctx2['ligand_h'][-1:]
                    logits = self.model.bond_flow.score_candidates(new_feat, focal['feature'], focal['pos'], cand_feats, cand_pos, new_pos)
                    probs = torch.softmax(logits / max(self.temperature_bond, 1e-3), dim=-1)
                    bond_types = torch.multinomial(probs, 1).squeeze(-1)
                    for cand_idx, b in enumerate(bond_types.tolist()):
                        if b <= 0:
                            continue
                        if not bond_distance_ok(mol.atom_pos[new_idx], mol.atom_pos[cand_idx], b):
                            continue
                        if can_add_bond(mol, new_idx, cand_idx, b):
                            mol.add_bond(new_idx, cand_idx, b)
        return mol

    def generate_many(self, pocket_path: str, num_gen: int, out_dir: str, max_atoms=12):
        pocket = parse_pocket_pdb(pocket_path)
        pocket.pos = pocket.pos.to(self.device)
        pocket.z = pocket.z.to(self.device)
        pocket.aa = pocket.aa.to(self.device)
        pocket.surface = pocket.surface.to(self.device)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        smis: List[str] = []
        mols: List[Chem.Mol] = []
        for i in range(num_gen):
            gm = self.generate_one(pocket, max_atoms=max_atoms)
            mol = gm.to_rdkit()
            try:
                Chem.SanitizeMol(mol)
                smi = Chem.MolToSmiles(mol)
            except Exception:
                smi = gm.smiles()
            mol.SetProp('_Name', f'mol_{i}')
            smis.append(smi)
            mols.append(mol)
        smi_path = out / 'generated.smi'
        sdf_path = out / 'generated.sdf'
        with smi_path.open('w', encoding='utf-8') as f:
            for s in smis:
                f.write(s + '\n')
        writer = SDWriter(str(sdf_path))
        for m in mols:
            writer.write(m)
        writer.close()
        metrics = {
            'requested': int(num_gen),
            'generated': int(len(smis)),
            'validity': float(len(smis) / max(num_gen, 1)),
            'uniqueness': float(len(set(smis)) / max(len(smis), 1)),
        }
        (out / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
        return metrics
