from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import List
import torch

AA_TO_IDX = {
    'ALA':0,'ARG':1,'ASN':2,'ASP':3,'CYS':4,'GLN':5,'GLU':6,'GLY':7,'HIS':8,'ILE':9,
    'LEU':10,'LYS':11,'MET':12,'PHE':13,'PRO':14,'SER':15,'THR':16,'TRP':17,'TYR':18,'VAL':19,
}
ELEMENT_TO_Z = {'C':6, 'N':7, 'O':8, 'S':16, 'P':15, 'F':9, 'CL':17, 'BR':35, 'I':53, 'SE':34}
ATOM_TYPES = [6,7,8,9,15,16,17,35,53]
ATOM_TYPE_TO_IDX = {z:i for i,z in enumerate(ATOM_TYPES)}
IDX_TO_SYMBOL = {6:'C',7:'N',8:'O',9:'F',15:'P',16:'S',17:'Cl',35:'Br',53:'I'}

@dataclass
class Pocket:
    z: torch.Tensor
    aa: torch.Tensor
    pos: torch.Tensor
    surface: torch.Tensor

    @property
    def device(self):
        return self.pos.device


def parse_pocket_pdb(path: str | Path) -> Pocket:
    zs: List[int] = []
    aas: List[int] = []
    pos = []
    surface = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if not (line.startswith('ATOM') or line.startswith('HETATM')):
            continue
        atom_name = line[12:16].strip()
        res_name = line[17:20].strip().upper()
        x = float(line[30:38].strip())
        y = float(line[38:46].strip())
        z = float(line[46:54].strip())
        tail = line[54:].strip().upper()
        elem = line[76:78].strip().upper() if len(line) >= 78 else ''
        if not elem:
            elem = ''.join(ch for ch in atom_name if ch.isalpha()).upper()
        elem = elem[:2]
        if elem not in ELEMENT_TO_Z:
            continue
        zs.append(ELEMENT_TO_Z[elem])
        aas.append(AA_TO_IDX.get(res_name, 0))
        pos.append([x, y, z])
        surface.append(1 if 'SURF' in tail else 0)
    if not pos:
        raise ValueError(f'No valid pocket atoms parsed from {path}')
    return Pocket(
        z=torch.tensor(zs, dtype=torch.long),
        aa=torch.tensor(aas, dtype=torch.long),
        pos=torch.tensor(pos, dtype=torch.float32),
        surface=torch.tensor(surface, dtype=torch.float32),
    )
