"""Instability (barrier as % of endpoint RMSE) vs branch step k, one point per pair of SGD seeds.

k values are placed at even spacing (k=0 cannot sit on a log axis); tick labels give k and % of T.
Usage: python -m lmc.plot_inst_vs_k runs/<instability run> [--seeds 0] [--split test] [--out f.png]
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from lmc.core import ROOT

PAIR_C = ['#257de0', '#f47230', '#00b894']
INK, INK2, GRID = '#222222', '#6b6b6b', '#e6e6e6'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--seeds', type=int, nargs='*', default=None)
    p.add_argument('--split', default='test')
    p.add_argument('--thr', type=float, default=0.02)
    p.add_argument('--out', default=None)
    a = p.parse_args()
    rows = []
    for f in sorted(glob.glob(os.path.join(a.run, 'instability*.json'))):
        rows += json.load(open(f))['rows']
    if a.seeds is not None:
        rows = [r for r in rows if r['init'] in a.seeds]
    T = json.load(open(os.path.join(a.run, 'config.json')))['config']['steps']
    ks = sorted({r['k'] for r in rows})
    xpos = {k: i for i, k in enumerate(ks)}
    pairs = sorted({tuple(r['pair']) for r in rows})
    seeds = sorted({r['init'] for r in rows})

    fig, ax = plt.subplots(figsize=(7, 4.2))
    rng = np.random.default_rng(0)
    for n, pr in enumerate(pairs):
        sel = [r for r in rows if tuple(r['pair']) == pr]
        x = np.array([xpos[r['k']] for r in sel]) + (n - 1) * 0.08 + (rng.uniform(-0.03, 0.03, len(sel))
                                                                     if len(seeds) > 1 else 0)
        ax.plot(x, [100 * r[f'inst_{a.split}_rel'] for r in sel], 'o', c=PAIR_C[n % 3], ms=7, mec='white', mew=1,
                label=f'SGD seed {pr[0]} ↔ SGD seed {pr[1]}', zorder=3)
    mean = [np.mean([100 * r[f'inst_{a.split}_rel'] for r in rows if r['k'] == k]) for k in ks]
    ax.plot(range(len(ks)), mean, '-', c=INK, lw=1.5, label='mean over pairs', zorder=2)
    ax.axhline(100 * a.thr, c=INK2, lw=1, ls='--')
    ax.text(len(ks) - 1 + 0.3, 100 * a.thr, f'{100 * a.thr:g}% threshold', ha='right', va='bottom', fontsize=8,
            color=INK2)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([f'{k:,}' for k in ks], fontsize=8.5)
    ax.set_xlim(-0.4, len(ks) - 0.6)
    ax.set_xlabel('branch step k', color=INK)
    ax.set_ylabel(f'{a.split} barrier (% of endpoint RMSE)', color=INK)
    ax.set_ylim(bottom=0)
    ax.set_title('Instability to SGD noise vs. branch step k' +
                 (f'  (init seed {seeds[0]})' if len(seeds) == 1 else ''), fontsize=10.5, color=INK, loc='left')
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=INK2)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    name = os.path.basename(os.path.normpath(a.run))
    out = a.out or os.path.join(ROOT, 'figures', f"{name}_inst_vs_k_s{'_'.join(map(str, seeds))}"
                                                 f"{'' if a.split == 'test' else '_' + a.split}.png")
    fig.savefig(out, dpi=200)
    print('saved', out)
    for k in ks:
        v = [100 * r[f'inst_{a.split}_rel'] for r in rows if r['k'] == k]
        print(f'k={k:>6,}: ' + '  '.join(f'{x:5.2f}%' for x in v) + f'   mean {np.mean(v):5.2f}%')


if __name__ == '__main__':
    main()
