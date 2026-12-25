"""Screen CIF/SMILES agreement; neutral, isolated molecules, no stereochemical claims."""
from pathlib import Path
from ase.io import read
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds, rdMolDescriptors
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'3 Prediction and Screening/Data'


def audit(row):
    a = read(DATA/'vocs'/f'{row.number}.cif')
    ref = Chem.MolFromSmiles(row.SMILES.strip())
    canonical = Chem.MolToSmiles(ref, isomericSmiles=False)
    xyz = f'{len(a)}\n\n' + '\n'.join(z.symbol+' '+' '.join(map(str,z.position)) for z in a)
    m = Chem.MolFromXYZBlock(xyz)
    result = dict(number=row.number, reference=canonical, reference_formula=rdMolDescriptors.CalcMolFormula(ref),
                  cif_formula=a.get_chemical_formula(), inferred='', status='unresolved', reason='')
    try:
        rdDetermineBonds.DetermineBonds(m,embedChiral=False)
        Chem.SanitizeMol(m)
        inferred = Chem.MolToSmiles(Chem.RemoveHs(m), isomericSmiles=False)
        result['inferred'] = inferred
        result['status'] = 'match' if inferred == canonical and result['reference_formula']==result['cif_formula'] else 'mismatch'
    except (ValueError, RuntimeError) as exc:
        result['reason'] = str(exc)
    return result


if __name__ == '__main__':
    df = pd.read_csv(DATA/'voc_reference.csv')
    out = pd.DataFrame([audit(r) for r in df.itertuples()])
    target = Path(__file__).resolve().parents[1] / 'Results/structure_audit.csv'
    target.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(target, index=False)
    print(out.status.value_counts())
