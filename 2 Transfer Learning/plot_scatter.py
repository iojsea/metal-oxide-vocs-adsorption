"""Plot training and test predictions from a completed transfer run."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


STAGE = Path(__file__).resolve().parent
LABELS = {'ads0929': 'ADS0929', 'alloy_vocs': 'Alloy + VOCs', 'merged': 'Merged'}
STYLES = {'train': ('Training', '#226ba1', 'o'), 'test': ('Test', '#d65419', 'D')}
INK = '#162f42'


def read_experiment(folder):
    dataset = json.loads((folder / 'config.json').read_text())['dataset']
    evaluation = folder / 'evaluation'
    metrics = json.loads((evaluation / 'metrics.json').read_text())
    splits = json.loads((folder / 'splits.json').read_text())
    points = {}
    for split in STYLES:
        df = pd.read_csv(evaluation / f'{split}_predictions.csv')
        if df['index'].tolist() != splits[split] or not df.split.eq(split).all():
            raise ValueError(f'Unexpected {split} samples in {folder}')
        x, y = df[['actual_eV', 'predicted_eV']].to_numpy().T
        r2 = 1 - np.sum((x-y)**2) / np.sum((x-x.mean())**2)
        mae = np.abs(x-y).mean()
        np.testing.assert_allclose([r2, mae], [metrics[split]['r2'], metrics[split]['mae']], atol=1e-10, rtol=0)
        points[split] = x, y, r2, mae
    return dataset, points


def panel(ax, title, points, bounds, small=False):
    ax.plot(bounds, bounds, '--', lw=1.2, color='#667886', zorder=1)
    for split, (label, color, marker) in STYLES.items():
        x, y, r2, mae = points[split]
        test = split == 'test'
        ax.scatter(x, y, s=(64 if test else 40)*(.58 if small else 1), marker=marker,
                   color=color, edgecolor='white', linewidth=.65, alpha=.96 if test else .74, zorder=3 if test else 2)
        ax.text(0, -.19 if test else -.11,
                f'{label}   n={len(x)}    R²={r2:.4f}    MAE={mae:.4f} eV',
                transform=ax.transAxes, fontsize=9 if small else 12, color=color, weight='medium')
    ax.set(xlim=bounds, ylim=bounds, aspect='equal', axisbelow=True)
    ax.set_title(title, loc='left', fontsize=13 if small else 17, weight='bold', pad=10)
    ax.grid(color='#e1e8ea', lw=.7)
    ax.tick_params(length=0, pad=5, labelsize=9 if small else 11)
    for spine in ax.spines.values():
        spine.set_color('#bac8ce')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=STAGE / 'Results/20261225_203548_088977')
    run = STAGE.parent / parser.parse_args().run
    experiments, limits = {}, {}
    for i in range(1, 8):
        folder, = run.glob(f'exp{i:02d}_*')
        dataset, points = read_experiment(folder)
        experiments[f'Exp{i:02d}'] = dataset, points
        values = np.concatenate([v for x, y, _, _ in points.values() for v in (x, y)])
        lo, hi = limits.get(dataset, (np.inf, -np.inf))
        limits[dataset] = min(lo, values.min()), max(hi, values.max())

    out = run / 'comparison/scatter'
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK,
                         'ytick.color': INK, 'pdf.fonttype': 42})
    overview, axes = plt.subplots(2, 4, figsize=(18, 10.8))
    overview.subplots_adjust(left=.055, right=.985, bottom=.14, top=.93, hspace=.40, wspace=.22)
    overview.supxlabel('Actual adsorption energy (eV)', y=.02, fontsize=14)
    overview.supylabel('Predicted adsorption energy (eV)', x=.007, fontsize=14)
    key = axes.flat[0]
    key.axis('off')
    key.text(.02, .87, 'Adsorption energy', fontsize=22, weight='bold')
    key.text(.02, .75, 'Transfer learning  /  Exp01–07', fontsize=14)
    handles = [Line2D([], [], ls='', marker=m, color=c, ms=9, label=l) for l,c,m in STYLES.values()]
    handles.append(Line2D([], [], ls='--', color='#667886', label='Ideal prediction  (y = x)'))
    key.legend(handles=handles, loc='center left', frameon=False, fontsize=13, labelspacing=1.1)
    key.text(.02, .15, 'Each dataset uses a common axis range.\nValidation samples are excluded.', fontsize=11, linespacing=1.6)
    for ax, (name, (dataset, points)) in zip(list(axes.flat)[1:], experiments.items(), strict=True):
        lo, hi = limits[dataset]
        pad = .06*(hi-lo)
        bounds = (lo-pad, hi+pad)
        title = f'{name}   /   {LABELS[dataset]}'
        panel(ax, title, points, bounds, small=True)
        fig, single = plt.subplots(figsize=(7, 8.2))
        fig.subplots_adjust(left=.16, right=.96, top=.88, bottom=.19)
        panel(single, title, points, bounds)
        single.set_ylabel('Predicted adsorption energy (eV)', fontsize=13)
        single.set_xlabel('Actual adsorption energy (eV)', fontsize=13)
        single.xaxis.set_label_coords(.5, -.255)
        fig.savefig(out / f'{name}.png', dpi=300, bbox_inches='tight', pad_inches=.25)
        plt.close(fig)
    overview.savefig(out / 'Exp01-07.png', dpi=300)
    overview.savefig(out / 'Exp01-07.pdf')
    plt.close(overview)
    print(out)


if __name__ == '__main__':
    main()
