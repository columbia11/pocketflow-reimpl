from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple
import torch
from rdkit import Chem
from .pocket import IDX_TO_SYMBOL

MAX_VALENCE = {6:4, 7:3, 8:2, 9:1, 15:5, 16:6, 17:1, 35:1, 53:1}
BOND_VALENCE = {1:1, 2:2, 3:3}

@dataclass
class GeneratedMol:
    atom_z: List[int] = field(default_factory=list)
    atom_pos: List[List[float]] = field(default_factory=list)
    bonds: List[Tuple[int,int,int]] = field(default_factory=list)

    def add_atom(self, z: int, pos):
        self.atom_z.append(int(z))
        self.atom_pos.append([float(pos[0]), float(pos[1]), float(pos[2])])
        return len(self.atom_z) - 1

    def add_bond(self, i: int, j: int, b: int):
        if i == j:
            return
        key = tuple(sorted((i, j)))
        for k, (a, c, _) in enumerate(self.bonds):
            if tuple(sorted((a, c))) == key:
                self.bonds[k] = (a, c, int(b))
                return
        self.bonds.append((i, j, int(b)))

    def valence_of(self, idx: int) -> int:
        out = 0
        for i, j, b in self.bonds:
            if i == idx or j == idx:
                out += BOND_VALENCE.get(int(b), 0)
        return out

    def to_rdkit(self):
        rw = Chem.RWMol()
        for z in self.atom_z:
            rw.AddAtom(Chem.Atom(int(z)))
        bmap = {1: Chem.rdchem.BondType.SINGLE, 2: Chem.rdchem.BondType.DOUBLE, 3: Chem.rdchem.BondType.TRIPLE}
        for i, j, b in self.bonds:
            if rw.GetBondBetweenAtoms(int(i), int(j)) is None:
                rw.AddBond(int(i), int(j), bmap[int(b)])
        mol = rw.GetMol()
        conf = Chem.Conformer(len(self.atom_z))
        for i, p in enumerate(self.atom_pos):
            conf.SetAtomPosition(i, p)
        mol.AddConformer(conf)
        return mol

    def smiles(self) -> str:
        mol = self.to_rdkit()
        try:
            Chem.SanitizeMol(mol)
            return Chem.MolToSmiles(mol)
        except Exception:
            # fallback pseudo-smiles for debugging
            return ''.join(IDX_TO_SYMBOL.get(z, 'C') for z in self.atom_z)
