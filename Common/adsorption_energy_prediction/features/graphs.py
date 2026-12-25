"""Periodic crystal and nonperiodic adsorbate graphs for OC20-Dense."""
import json
from pathlib import Path
import warnings

import numpy as np
import torch
from ase.io import read
from pymatgen.core import Molecule, Structure

RADIUS = 8.0
STEP = 0.2
NEIGHBORS = 12
CENTERS = np.arange(0, RADIUS + STEP, STEP)
EMBEDDINGS = json.loads(Path(__file__).with_name('atom_init.json').read_text(encoding='utf-8'))


def crystal_graph(path):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message=r'Issues encountered while parsing CIF: \d+ fractional coordinates rounded')
        crystal = Structure.from_file(str(path))
    neighbors = crystal.get_all_neighbors(RADIUS, include_index=True)
    return _encode(crystal, [[(n.index, n.nn_distance) for n in row] for row in neighbors])


def molecule_graph(path):
    atoms = read(path, format='cif')
    return _molecule_graph(Molecule(atoms.get_chemical_symbols(), atoms.positions))


def transfer_molecule_graph(path):
    # Historical transfer graphs use primitive-cell site order and wrapped positions.
    structure = Structure.from_file(path, primitive=True)
    return _molecule_graph(Molecule(structure.species, structure.cart_coords))


def _molecule_graph(molecule):
    neighbors = []
    for i in range(len(molecule)):
        row = []
        for j in range(len(molecule)):
            if i != j:
                distance = molecule.get_distance(i, j)
                if distance <= RADIUS:
                    row.append((j, distance))
        neighbors.append(row)
    return _encode(molecule, neighbors)


def _encode(sites, neighbors):
    count = len(sites)
    atoms = torch.tensor([EMBEDDINGS[str(s.specie.number)] for s in sites], dtype=torch.float32)
    indices = np.zeros((count, NEIGHBORS), dtype=np.int64)
    # Preserve the original padding before Gaussian expansion, including isolated atoms.
    distances = np.full(indices.shape, RADIUS + 1.0)
    for i, row in enumerate(neighbors):
        for k, (j, dist) in enumerate(sorted(row, key=lambda pair: pair[1])[:NEIGHBORS]):
            indices[i, k] = j
            distances[i, k] = dist
    edges = np.exp(-(distances[..., None] - CENTERS)**2 / STEP**2)
    if not count or atoms.shape != (count, 92) or not np.isfinite(edges).all():
        raise ValueError('Invalid graph features')
    return {'atom_fea': atoms, 'nbr_fea': torch.tensor(edges, dtype=torch.float32),
            'nbr_fea_idx': torch.from_numpy(indices), 'num_atoms': count}
