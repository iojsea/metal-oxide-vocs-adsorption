"""RDKit graph inputs for target-specific SMILES surrogate models."""
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
import torch
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[2]
PROTO = ROOT / '4 Structure Activity Relationship/Results/SMILES Prototype'
OXIDES = ROOT / '4 Structure Activity Relationship/Results/Matched GCN'
ELEMENTS = ('C', 'N', 'O', 'F', 'P', 'S', 'Cl', 'Br', 'I', 'Si', 'B', 'H')


def dataset(surface=None, *, by_id=False):
    if surface:
        path = ROOT / '3 Prediction and Screening/Results/Prediction' / surface / 'predictions.csv'
        df = pd.read_csv(path, keep_default_na=False)
        if not ((df.surface == surface) & (df.value_type == 'model_prediction') & (df.model == 'Exp07') & (df.epoch == 154)).all():
            raise ValueError('Unexpected target source')
        df = df.rename(columns={'voc_id':'number', 'reference_smiles':'SMILES', 'predicted_adsorption_energy_eV':'target_eV'})
    else:
        path = ROOT / '4 Structure Activity Relationship/Data/Data_Smiles_AdsorptionEnergy.csv'
        df = pd.read_csv(path, keep_default_na=False).rename(columns={'AdsorptionEnergy (eV)':'target_eV'})
    df = df[['number','SMILES','target_eV']].sort_values('number').reset_index(drop=True)
    df.SMILES = df.SMILES.str.strip()
    if df.number.tolist() != list(range(1,817)) or not np.isfinite(df.target_eV).all():
        raise ValueError(path)
    if surface:
        audit = pd.read_csv(ROOT/'4 Structure Activity Relationship/Results/structure_audit.csv')
        if audit.number.tolist() != df.number.tolist() or not all(
                Chem.MolToSmiles(parse(s), isomericSmiles=False) == ref for s,ref in zip(df.SMILES,audit.reference)):
            raise ValueError('Rerun audit_structures.py for these input structures')
        if by_id:
            df['structure_status'] = audit.status
            return df, path, ROOT/'4 Structure Activity Relationship/Results/Exp07 by ID/gcn'/surface
        df = df.loc[audit.status.eq('match')].reset_index(drop=True)
    return df, path, OXIDES / surface if surface else PROTO


def parse(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if not mol or not mol.GetNumAtoms():
        raise ValueError(f'Invalid SMILES: {smiles}')
    return mol


def tensors(mols, device):
    size = max(m.GetNumAtoms() for m in mols)
    x = np.zeros((len(mols), size, len(ELEMENTS)+10), dtype=np.float32)
    adj = np.zeros((len(mols), size, size), dtype=np.float32)
    for j, mol in enumerate(mols):
        for a in mol.GetAtoms():
            i = a.GetIdx()
            symbol = a.GetSymbol()
            x[j,i] = [*(symbol == e for e in ELEMENTS), symbol not in ELEMENTS, a.GetAtomicNum()/50,
                      a.GetFormalCharge(), a.GetDegree()/4, a.GetTotalNumHs()/4, a.GetIsAromatic(),
                      a.IsInRing(), *(str(a.GetHybridization()) == t for t in ('SP','SP2','SP3'))]
            adj[j,i,i] = 1
        for b in mol.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            adj[j,u,v] = adj[j,v,u] = b.GetBondTypeAsDouble()
    return torch.from_numpy(x).to(device), torch.from_numpy(adj).to(device)


def split(mols):
    groups = np.array([Chem.MolToSmiles(m) for m in mols])
    pool, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42).split(groups, groups=groups))
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=.125, random_state=43).split(pool, groups=groups[pool]))
    return {'train':pool[tr], 'val':pool[va], 'test':test}


if __name__ == '__main__':
    mols = [parse(s) for s in dataset()[0].SMILES]
    print([t.shape for t in tensors(mols, 'cpu')], {k:len(v) for k,v in split(mols).items()})
