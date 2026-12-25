"""Audit a historical checkpoint on its original validation split, without training."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'Common'))
from train import AdsorptionDataModule, run_epoch
from adsorption_energy_prediction.models.adsorption_model import AdsorptionEnergyPredictor


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Historical training_results directory')
    args = parser.parse_args()
    run = ROOT / args.run
    history = json.loads((run / 'training_history.json').read_text(encoding='utf-8'))
    losses = history['val_loss']
    best = min(range(len(losses)), key=losses.__getitem__)
    with torch.serialization.safe_globals([np.core.multiarray.scalar, np.dtype,
                                           type(np.dtype('float64')), type(np.dtype('float32'))]):
        state = torch.load(run / 'checkpoints/best_model.pt', weights_only=True, map_location='cpu')
    if state['epoch'] != best + 1 or not np.isclose(state['best_val_loss'], losses[best]):
        raise ValueError('Best checkpoint does not match training history')
    torch.set_num_threads(1)
    model = AdsorptionEnergyPredictor().eval()
    model.load_state_dict(state['model_state_dict'])
    data = AdsorptionDataModule()
    data.setup()
    metrics, _, _ = run_epoch(model, data.val_dataloader(), torch.device('cpu'), 'Replay')
    replay = metrics['loss']
    print(f'Best epoch: {best + 1}/{len(losses)}; validation rows: {len(data.val_dataset)}')
    print(f'Historical loss: {losses[best]:.10f}; replay: {replay:.10f}')
    if abs(replay - losses[best]) > 1e-6:
        raise ValueError('Historical loss mismatch')


if __name__ == '__main__':
    main()
