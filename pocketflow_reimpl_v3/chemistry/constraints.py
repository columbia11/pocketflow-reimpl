from __future__ import annotations
from typing import Iterable
import math
from ..data.molecule import GeneratedMol, MAX_VALENCE

FORBIDDEN_PAIRS = {(8,8), (17,17), (35,35), (53,53)}


def distance(a, b):
    return math.sqrt(sum((x-y)**2 for x,y in zip(a,b)))


def can_add_bond(mol: GeneratedMol, i: int, j: int, bond_type: int) -> bool:
    zi, zj = mol.atom_z[i], mol.atom_z[j]
    if tuple(sorted((zi, zj))) in FORBIDDEN_PAIRS:
        return False
    if mol.valence_of(i) + bond_type > MAX_VALENCE.get(zi, 4):
        return False
    if mol.valence_of(j) + bond_type > MAX_VALENCE.get(zj, 4):
        return False
    return True


def anti_collapse_penalty(mol: GeneratedMol, z: int) -> float:
    if not mol.atom_z:
        return 0.0
    same = sum(1 for x in mol.atom_z if x == z)
    # stronger penalty for repeated halogens / same-type chains
    halogen = z in {9,17,35,53}
    return (1.5 if halogen else 0.5) * same


def bond_distance_ok(new_pos, other_pos, bond_type: int) -> bool:
    d = distance(new_pos, other_pos)
    if bond_type == 1:
        return 1.0 <= d <= 2.0
    if bond_type == 2:
        return 1.0 <= d <= 1.8
    if bond_type == 3:
        return 1.0 <= d <= 1.6
    return False
