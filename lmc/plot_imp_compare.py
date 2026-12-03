"""IMP curves for several rewind steps k side by side: test and train RMSE vs % of conv weights remaining.

Shaded band = full network (mean +- sd of the k=0 children of the instability run). A level "matches" when its
RMSE is at or below the top of the band.
Usage: python -m lmc.plot_imp_compare --inst runs/<inst run> --imp runs/<imp run k=0> runs/<imp run k=2000> ...
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from lmc.core import ROOT

K_C = ['#257de0', '#f47230', '#00b894', '#f2a600']
INK, INK2, GRID = '#222222', '#6b6b6b', '#e6e6e6'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--inst', required=True)
    p.add_argument('--imp', nargs='+', required=True)
    p.add_argument('--full_k', type=int, default=0, help='k of the instability children that define the full band')
    p.add_argument('--min_pct', type=float, default=None, help='only plot levels with at least this %% of weights')
    p.add_argument('--out', default=None)
    a = p.parse_args()

    full = []
    for f in glob.glob(os.path.join(a.inst, 'instability*.json')):
        full += [r for r in json.load(open(f))['rows'] if r['k'] == a.full_k]
    curves = {}  # k -> levels
    for run in a.imp:
        for f in glob.glob(os.path.join(run, 'imp_i*.json')):
            for rec in json.load(open(f)):
                curves.setdefault(rec['k'], []).extend(
                    l for l in rec['levels'] if a.min_pct is None or 100 * l['density'] >= 0.99 * a.min_pct)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    dmin = 100
    for ax, split in zip(axes, ('test', 'train')):
        fe = np.array([e for r in full for e in r[f'end_{split}']])
        ax.axhspan(fe.mean() - fe.std(), fe.mean() + fe.std(), color='0.82', lw=0, label='full network')
        for n, (k, levs) in enumerate(sorted(curves.items())):
            levs = sorted(levs, key=lambda l: -l['density'])
            d = [100 * l['density'] for l in levs]
            dmin = min(dmin, min(d))
            ax.plot(d, [l[split] for l in levs], 'o-', c=K_C[n % len(K_C)], lw=2, ms=5,
                    label=f'IMP, rewind to k = {k:,}')
        ax.set_xscale('log')
        ax.invert_xaxis()
        ticks = [100 * 0.8 ** L for L in range(0, 60, 2) if 100 * 0.8 ** L >= dmin * 0.99]
        ax.set_xticks(ticks)
        ax.set_xticks([], minor=True)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:.3g}'))
        ax.set_xlabel('% of conv weights remaining', color=INK)
        ax.set_title(split, fontsize=10.5, color=INK, loc='left')
        ax.grid(axis='y', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=INK2)
    axes[0].set_ylabel('lat-weighted RMSE (m$^2$/s$^2$)', color=INK)
    axes[0].legend(fontsize=8.5, frameon=False, loc='upper left')
    fig.suptitle('IMP: rewinding to initialization k = 0 versus ' + ', '.join(f'k={k:,}' for k in sorted(curves) if k),
                 fontsize=11, color=INK)
    fig.tight_layout()
    out = a.out or os.path.join(ROOT, 'figures', 'imp_compare_k' + '_'.join(map(str, sorted(curves))) + '.png')  # same file with or without --min_pct
    fig.savefig(out, dpi=200)
    print('saved', out)

    fe = np.array([e for r in full for e in r['end_test']])
    thr = fe.mean() + fe.std()
    print(f'full network test {fe.mean():.1f} +- {fe.std():.1f}  (match if test <= {thr:.1f})')
    for k, levs in sorted(curves.items()):
        levs = sorted(levs, key=lambda l: -l['density'])
        ok = [l for l in levs if l['test'] <= thr]
        best = min(levs, key=lambda l: l['test'])
        print(f"k={k:>5}: {len(levs)} levels; best test {best['test']:.1f} at {100 * best['density']:.1f}%; "
              f"sparsest matching level {ok[-1]['level']} ({100 * ok[-1]['density']:.1f}%)" if ok else '')
        print('   ' + ' '.join(f"{l['test']:.1f}" for l in levs))


if __name__ == '__main__':
    main()
