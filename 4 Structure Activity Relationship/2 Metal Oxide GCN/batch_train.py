import json
from pathlib import Path
import sys
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '1 SMILES Prototype'))
from descriptor import ROOT, OXIDES, dataset
from train import train


def surfaces():
    keys = json.loads((ROOT/'3 Prediction and Screening/Results/Prediction/manifest.json').read_text())['surfaces']
    if len(set(keys)) != 11 or len(keys) != 11:
        raise ValueError('Expected 11 surface IDs')
    return keys


if __name__ == '__main__':
    reference = dataset()[0].set_index('number').SMILES
    results = []
    for key in surfaces():
        observed = dataset(key)[0].set_index('number').SMILES
        if not reference.loc[observed.index].equals(observed):
            raise ValueError(f'Inconsistent SMILES IDs: {key}')
        results.append(train(key))
        pd.DataFrame(results).to_csv(OXIDES/'metrics.csv',index=False)
