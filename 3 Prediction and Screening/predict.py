"""Predict one adsorption energy using the retained Exp07 transfer checkpoint."""
import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'Common'))
from adsorption_energy_prediction.features.graphs import crystal_graph, transfer_molecule_graph
from adsorption_energy_prediction.models.adsorption_model import AdsorptionEnergyPredictor

STAGE = Path(__file__).resolve().parent
DATA = STAGE / 'Data'
RESULTS = STAGE / 'Results'
PREDICTIONS = RESULTS / 'Prediction'
MODEL = ROOT / '2 Transfer Learning/Results/20261225_203548_088977/exp07_ads0929_freezemol_from_exp06/best_model.pt'
SURFACES = ('Al2O3_110', 'CeO2_100', 'CeO2_111', 'Co3O4_100', 'CuO_111', 'Fe2O3_110',
            'MnO2_110', 'TiO2_anatase_101', 'TiO2_brookite_210', 'TiO2_rutile_110', 'ZnO_100')


def surface_info(key):
    oxide, hkl = key.rsplit('_', 1)
    return DATA / 'metal_oxide' / f"{oxide} ({' '.join(hkl)}).cif", tuple(map(int, hkl))


def load_model(device):
    torch.set_num_threads(2)
    state = torch.load(MODEL, weights_only=True, map_location='cpu')
    cfg = state['config']
    if (state['epoch'] != 154 or cfg['neighbor_indices'] != 'offset'
            or cfg['dataset'] != 'ads0929' or cfg['frozen'] != 'molecule_net'):
        raise ValueError('Unexpected Exp07 checkpoint')
    model = AdsorptionEnergyPredictor(per_graph_mean=cfg.get('per_graph_mean', False))
    model.load_state_dict(state['model_state_dict'])
    return model.to(device).eval(), state['epoch']


def graph_input(path, kind, device):
    graph = (crystal_graph if kind == 'crystal' else transfer_molecule_graph)(path)
    batch = {kind+'_'+k: graph[k].to(device) for k in ('atom_fea', 'nbr_fea', 'nbr_fea_idx')}
    batch[kind+'_lengths'] = torch.tensor([graph['num_atoms']], device=device)
    return batch


@torch.inference_mode()
def predict(model, crystal, molecule, hkl, device):
    batch = graph_input(crystal, 'crystal', device)
    batch.update(graph_input(molecule, 'molecule', device))
    batch['surface_features'] = torch.tensor([hkl], device=device, dtype=torch.float32)
    return model(batch).item()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--surface', required=True, choices=SURFACES)
    parser.add_argument('--voc', required=True, type=int)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = parser.parse_args()
    crystal, hkl = surface_info(args.surface)
    molecule = DATA / 'vocs' / f'{args.voc}.cif'
    if not molecule.is_file():
        parser.error(f'Missing CIF: {molecule}')
    model, epoch = load_model(args.device)
    energy = predict(model, crystal, molecule, hkl, args.device)
    print(json.dumps(dict(surface=args.surface, voc_id=args.voc, model='Exp07', epoch=epoch,
                          value_type='model_prediction', predicted_adsorption_energy_eV=energy), allow_nan=False))
