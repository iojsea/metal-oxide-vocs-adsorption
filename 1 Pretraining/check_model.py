"""Check the baseline with real samples without taking an optimizer step."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'Common'))
from adsorption_energy_prediction.data.dataset import AdsorptionDataModule
from adsorption_energy_prediction.models.adsorption_model import AdsorptionEnergyPredictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, help='Optional original best_model.pt')
    parser.add_argument('--grouped', action='store_true')
    args = parser.parse_args()
    torch.manual_seed(42)
    data = AdsorptionDataModule(grouped=args.grouped)
    data.setup()
    splits = {name: getattr(data, name + '_dataset').indices for name in ('train', 'val', 'test')}
    saved = data.split_file
    if splits != json.loads(saved.read_text()) or sorted(sum(splits.values(), [])) != list(range(65073)):
        raise ValueError('Expected all 65073 rows in the verified split')
    print('Sample counts:', {name: len(rows) for name, rows in splits.items()})
    model = AdsorptionEnergyPredictor()
    if args.checkpoint:
        # Historical checkpoints include NumPy scalars in the training log.
        with torch.serialization.safe_globals([np.core.multiarray.scalar, np.dtype,
                                               type(np.dtype('float64')), type(np.dtype('float32'))]):
            state = torch.load(ROOT / args.checkpoint, map_location='cpu', weights_only=True)
        model.load_state_dict(state['model_state_dict'], strict=True)
        print('Checkpoint loaded strictly:', args.checkpoint)
    print('Parameters:', sum(p.numel() for p in model.parameters()))
    batch, labels = next(iter(data.train_dataloader()))
    model.eval()
    with torch.no_grad():
        # Only corrected offsets make predictions independent of batch composition.
        samples = [data.train_dataset[i] for i in (0, -1)]
        pair = model(data.collate(samples)[0])
        if args.grouped:
            separate = torch.cat([model(data.collate([s])[0]) for s in samples])
            torch.testing.assert_close(pair, separate, atol=1e-5, rtol=1e-5)
        elif not pair.isfinite().all():
            raise ValueError('Non-finite historical batch predictions')
    model.train()
    pred = model(batch)
    if pred.shape != labels.shape:
        raise ValueError('Prediction and label shapes differ')
    loss = F.mse_loss(pred, labels)
    loss.backward()
    if not torch.isfinite(loss) or any(p.grad is None or not p.grad.isfinite().all() for p in model.parameters()):
        raise ValueError('Invalid loss or gradients')
    print(f'OK: {saved.name}, batch size {len(labels)}, finite MSE and gradients')


if __name__ == '__main__':
    main()
