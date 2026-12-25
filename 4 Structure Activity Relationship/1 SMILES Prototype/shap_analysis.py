"""Permutation Shapley estimates on induced subgraphs, relative to an empty graph."""
import argparse
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from descriptor import parse, tensors, split
from predict import load

GROUPS = {'hydroxyl':'[OX2H]', 'carbonyl':'[CX3]=[OX1]', 'ether':'[OD2]([#6])[#6]',
          'amine':'[NX3;!$(N-C=O)]', 'nitrile':'[C]#[N]', 'alkene':'[C]=[C]', 'aromatic_ring':'a1aaaaa1',
          'halogen':'[F,Cl,Br,I]', 'methyl':'[CH3]', 'sulfur':'[#16]', 'nitro':'[N+](=O)[O-]'}
PATTERNS = {k:Chem.MolFromSmarts(s) for k,s in GROUPS.items()}


@torch.inference_mode()
def explain(surface=None, device='cuda', permutations=64, *, by_id=False, all_rows=False):
    model, df, folder = load(surface, device, by_id=by_id)
    mols = [parse(s) for s in df.SMILES]
    ids = range(len(df)) if all_rows else split(mols)['test']
    stored = pd.read_csv(folder/'predictions.csv').set_index('number')
    rng = np.random.default_rng(42)
    atoms, groups, checks = [], [], []
    for i in ids:
        mol = mols[i]
        x, adj = tensors([mol], device)
        n = mol.GetNumAtoms()
        order = np.array([rng.permutation(n) for _ in range(permutations)])
        # Each prefix of a random order defines a coalition. Remove absent nodes and incident edges.
        masks = torch.tensor(order.argsort(1)[:,None,:] < np.arange(n+1)[None,:,None],
                             device=device, dtype=x.dtype).reshape(-1,n)
        preds = []
        for mask in masks.split(512):
            preds.append(model(x*mask[:,:,None], adj*mask[:,:,None]*mask[:,None,:]))
        v = torch.cat(preds).reshape(permutations,n+1).cpu().numpy().astype(float)
        increments = np.take_along_axis(np.diff(v,axis=1), order.argsort(1), axis=1)
        phi = increments.mean(0)
        number = int(df.number.iloc[i])
        saved = stored.loc[number]
        if (not all_rows and saved['split'] != 'test') or not np.allclose(v[:,-1], saved.gcn_eV, atol=1e-4, rtol=0):
            raise ValueError(number)
        error = abs(phi.sum()+v[:,0].mean()-saved.gcn_eV)
        if error > 1e-4:
            raise ValueError('Additivity failed')
        checks.append(dict(number=number, baseline_eV=v[:,0].mean(), gcn_eV=saved.gcn_eV,
                           sum_shap_eV=phi.sum(), error_eV=error, permutations=permutations))
        for j, a in enumerate(mol.GetAtoms()):
            atoms.append(dict(number=number, atom_index=j, element=a.GetSymbol(), shap_eV=phi[j],
                              mc_se_eV=increments[:,j].std(ddof=1)/np.sqrt(permutations)))
        for name, pattern in PATTERNS.items():
            members = sorted({j for match in mol.GetSubstructMatches(pattern) for j in match})
            if members:
                groups.append(dict(number=number, group=name, smarts=GROUPS[name], atoms=len(members),
                                   sum_atom_shap_eV=phi[members].sum(), target_eV=df.target_eV.iloc[i]))
    out = folder/('shap_all' if all_rows else 'shap')
    out.mkdir(exist_ok=True)
    pd.DataFrame(atoms).to_csv(out/'atoms.csv', index=False)
    pd.DataFrame(checks).to_csv(out/'additivity.csv', index=False)
    frame = pd.DataFrame(groups)
    frame.to_csv(out/'groups.csv', index=False)
    summary = frame.groupby('group').agg(molecules=('number','size'), mean_target_eV=('target_eV','mean'),
                        mean_shap_eV=('sum_atom_shap_eV','mean'),
                        mean_abs_shap_eV=('sum_atom_shap_eV',lambda s:s.abs().mean())).reset_index()
    summary.insert(0,'surface',surface or 'prototype')
    summary.to_csv(out/'group_summary.csv',index=False)
    print(surface, len(checks), 'molecules; max error:',max(c['error_eV'] for c in checks),flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda')
    explain(device=parser.parse_args().device)
