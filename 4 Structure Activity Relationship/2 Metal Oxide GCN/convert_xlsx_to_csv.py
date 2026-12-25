"""Optional conversion of legacy prediction exports, separate from the Exp07 training inputs."""
import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('xlsx',type=Path)
    args = parser.parse_args()
    target = '\u5438\u9644\u80fd (eV)'
    frame = pd.read_excel(args.xlsx, usecols=['number',target])
    ref = pd.read_csv(ROOT/'3 Prediction and Screening/Data/voc_reference.csv')
    result = frame.merge(ref,on='number',how='left',validate='one_to_one')
    if result[['SMILES',target]].isna().any().any():
        raise ValueError('Unmatched ID or missing energy')
    dest = ROOT/'4 Structure Activity Relationship/Results/Matched GCN/legacy_import'/args.xlsx.parent.name
    dest.mkdir(parents=True,exist_ok=True)
    result.rename(columns={target:'legacy_energy_eV'}).to_csv(dest/(args.xlsx.stem+'.csv'),index=False, encoding='utf-8-sig')
