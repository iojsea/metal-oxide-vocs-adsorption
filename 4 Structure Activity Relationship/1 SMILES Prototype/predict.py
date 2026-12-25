import argparse
from hashlib import sha256
import torch
from descriptor import dataset, parse, tensors
from net import GCNNet


def load(surface=None, device='cpu', *, by_id=False):
    df, path, folder = dataset(surface, by_id=by_id)
    state = torch.load(folder/'best.pt', map_location='cpu', weights_only=True)
    if surface and state.get('numbers') != df.number.tolist():
        raise ValueError('Model and audited IDs differ')
    if state['surface'] != surface or state['sha256'] != sha256(path.read_bytes()).hexdigest():
        raise ValueError('Source changed since training')
    model = GCNNet(state['features'], 0, 1)
    model.load_state_dict(state['weights'])
    return model.to(device).eval(), df, folder


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('smiles')
    parser.add_argument('--surface')
    parser.add_argument('--by-id', action='store_true')
    args = parser.parse_args()
    model, _, _ = load(args.surface, by_id=args.by_id)
    with torch.no_grad():
        print('GCN estimate (eV):', model(*tensors([parse(args.smiles)], 'cpu')).item())
