"""Train and explain fingerprint models on a selected workbook."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV

ROOT = Path(__file__).resolve().parents[2]
BOOK = ROOT / '4 Structure Activity Relationship/Data/merged_adsorption_molecular_data.xlsx'
OUT = ROOT / '4 Structure Activity Relationship/Results/Traditional ML'
TARGET = '\u5438\u9644\u80fd (eV)'


def load(kind, book=BOOK):
    df = pd.read_excel(book, sheet_name='Sheet1', usecols=['number', 'SMILES', TARGET])
    if df.isna().any().any() or not df.number.is_unique or not np.isfinite(df[TARGET]).all():
        raise ValueError('Invalid workbook rows')
    mols = [Chem.MolFromSmiles(s.strip()) for s in df.SMILES]
    if any(m is None for m in mols):
        raise ValueError(df.loc[[m is None for m in mols], 'number'].tolist())
    groups = np.array([Chem.MolToSmiles(m) for m in mols])
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fn = MACCSkeys.GenMACCSKeys if kind == 'MACCS' else gen.GetFingerprint
    x = np.array([list(fn(m)) for m in mols], dtype=np.uint8)
    y = df[TARGET].to_numpy(float)
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42).split(x, y, groups))
    return df, mols, x, y, groups, train, test


def tune(name, book=BOOK, out=OUT, source_type='historical_unverified'):
    if name == 'RF':
        model = RandomForestRegressor(n_estimators=120, random_state=42, n_jobs=4)
        grid = dict(max_features=[.3, 1.], min_samples_leaf=[1, 3])
    else:
        from xgboost import XGBRegressor
        model = XGBRegressor(n_estimators=150, tree_method='hist', random_state=42, n_jobs=4)
        grid = dict(max_depth=[3, 6], learning_rate=[.04, .1])
    for kind in ('MACCS', 'Morgan'):
        df, _, x, y, groups, tr, te = load(kind, book)
        folder = out / kind / name
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / 'features.npz', X=x, number=df.number.to_numpy(), train=tr, test=te)
        search = GridSearchCV(model, grid, scoring='neg_mean_squared_error', cv=GroupKFold(3), error_score='raise')
        search.fit(x[tr], y[tr], groups=groups[tr])
        p = search.predict(x[te])
        metrics = dict(source=book.name, target=TARGET, source_type=source_type,
                       fingerprint=kind, model=name, dimensions=x.shape[1], train=len(tr), test=len(te),
                       best_params=search.best_params_, cv_rmse=(-search.best_score_)**.5,
                       r2=r2_score(y[te], p), mae=mean_absolute_error(y[te], p), rmse=np.mean((y[te]-p)**2)**.5)
        joblib.dump(search.best_estimator_, folder / 'model.joblib', compress=3)
        pd.DataFrame(search.cv_results_).to_csv(folder / 'tuning.csv', index=False)
        df.iloc[te].assign(predicted_eV=p).to_csv(folder / 'test_predictions.csv', index=False, encoding='utf-8-sig')
        (folder / 'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding='utf8')
        print(metrics, flush=True)


def describe(kind, bit, mols, x):
    if kind == 'MACCS':
        return MACCSkeys.smartsPatts.get(bit, ('?', 0))[0] + ' count > ' + str(MACCSkeys.smartsPatts.get(bit, ('?', 0))[1])
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fragments = set()
    for i in np.flatnonzero(x[:, bit])[:20]:
        mol = mols[i]
        info = rdFingerprintGenerator.AdditionalOutput()
        info.AllocateBitInfoMap()
        gen.GetFingerprint(mol, additionalOutput=info)
        for atom, radius in info.GetBitInfoMap()[bit]:
            bonds = Chem.FindAtomEnvironmentOfRadiusN(mol, radius, atom)
            atoms = {atom}
            for b in bonds:
                bond = mol.GetBondWithIdx(b)
                atoms.update([bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()])
            fragments.add(Chem.MolFragmentToSmiles(mol, sorted(atoms), bondsToUse=list(bonds)) + f' (r={radius})')
    return '; '.join(sorted(fragments)[:5])


def explain(kind, book=BOOK, out=OUT, *, include_all=False):
    import shap
    df, mols, x, _, _, tr, te = load(kind, book)
    for name in ('RF', 'XGB'):
        folder = out / kind / name
        model = joblib.load(folder / 'model.joblib')
        stored = np.load(folder / 'features.npz')
        for key, array in [('X', x), ('train', tr), ('test', te), ('number', df.number.to_numpy())]:
            np.testing.assert_array_equal(stored[key], array)
        background = np.random.default_rng(42).choice(tr, 32, replace=False)
        explainer = shap.TreeExplainer(model, data=x[background].astype(float), feature_perturbation='interventional')
        selected = np.arange(len(x)) if include_all else te
        values = explainer.shap_values(x[selected])
        base = float(np.asarray(explainer.expected_value).item())
        np.testing.assert_allclose(values.sum(1)+base, model.predict(x[selected]), atol=1e-4)
        if include_all:
            np.savez_compressed(folder / 'shap_all.npz', shap=values, base_eV=base,
                                number=df.number.to_numpy(), background_numbers=df.number.to_numpy()[background])
            values = values[te]
        np.savez_compressed(folder / 'shap.npz', shap=values, base_eV=base, number=df.number.to_numpy()[te],
                            background_numbers=df.number.to_numpy()[background])
        importance = np.abs(values).mean(0)
        rows = []
        for bit in importance.argsort()[::-1]:
            if importance[bit] == 0:
                continue
            present = x[te, bit].astype(bool)
            rows.append(dict(bit=int(bit), mean_abs_shap_eV=importance[bit], test_present=int(present.sum()),
                             mean_when_present_eV=values[present, bit].mean() if present.any() else None,
                             pattern_or_examples=describe(kind, int(bit), mols, x) if len(rows)<30 else ''))
        pd.DataFrame(rows).to_csv(folder / 'importance.csv', index=False, encoding='utf-8-sig')
        print(kind, name, rows[:2], flush=True)
