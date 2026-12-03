"""Per-pair interpolation curves: one panel per (seed, k), one line per child pair (no averaging, so a
split into basins stays visible). Dashed line = 2% stability threshold above the pair-mean endpoint.

Usage: python -m lmc.plot_pairs runs/<instability run> [--k 0 ...] [--seeds 0 1 2] [--split test] [--out f.png]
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

PAIR_C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']
INK, INK2, GRID = '#222222', '#6b6b6b', '#e6e6e6'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--k', type=int, nargs='*', default=None)
    p.add_argument('--seeds', type=int, nargs='*', default=None)
    p.add_argument('--split', default='test')
    p.add_argument('--thr', type=float, default=0.02)
    p.add_argument('--out', default=None)
    a = p.parse_args()
    rows = []
    for f in sorted(glob.glob(os.path.join(a.run, 'instability*.json'))):
        rows += json.load(open(f))['rows']
    rows = [r for r in rows if (a.k is None or r['k'] in a.k) and (a.seeds is None or r['init'] in a.seeds)]
    panels = sorted({(r['k'], r['init']) for r in rows})
    if not panels:
        raise SystemExit('no rows')
    ks = sorted({k for k, _ in panels})
    seeds = sorted({s for _, s in panels})
    wrap = len(seeds) == 1 and len(ks) > 1  # one init seed: k panels in a grid of up to 3 columns
    nr, nc = ((int(np.ceil(len(ks) / 3)), min(3, len(ks))) if wrap else (len(ks), len(seeds)))
    fig, axes = plt.subplots(nr, nc, figsize=(max(4.6 * nc, 6.4), 3.6 * nr + 0.5), squeeze=False,
                             sharey='all')  # one scale everywhere, so k values compare honestly
    for ax in axes.flat[len(ks) * len(seeds):]:
        ax.set_visible(False)
    for i, k in enumerate(ks):
        for j, s in enumerate(seeds):
            ax = axes.flat[i] if wrap else axes[i, j]
            col = i % nc if wrap else j
            prs = sorted([r for r in rows if r['k'] == k and r['init'] == s], key=lambda r: r['pair'])
            if not prs:
                ax.set_visible(False)
                continue
            for n, r in enumerate(prs):
                c = np.array(r[f'curve_{a.split}'])
                al = np.linspace(0, 1, len(c))
                ax.plot(al, c, c=PAIR_C[n % len(PAIR_C)], lw=2,
                        label=f"SGD seed {min(r['pair'])} ↔ SGD seed {max(r['pair'])}")
            ends = np.mean([e for r in prs for e in r[f'end_{a.split}']])
            ax.axhline(ends * (1 + a.thr), c=INK2, lw=1, ls='--')
            ax.text(0.5, ends * (1 + a.thr), f'{100 * a.thr:g}% threshold', ha='center', va='bottom', fontsize=7.5,
                    color=INK2)
            ax.set_title(f'init seed {s}, k = {k:,}', fontsize=10, color=INK, loc='left')
            ax.grid(axis='y', color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
            ax.tick_params(colors=INK2, labelsize=8)
            ax.legend(fontsize=7.5, frameon=False, loc='upper left')
            ax.set_xlabel('interpolation $\\alpha$', fontsize=9, color=INK)
            if col == 0:
                ax.set_ylabel(f'{a.split} lat-weighted RMSE (m$^2$/s$^2$)', fontsize=9, color=INK)
    lo = min(min(r[f'curve_{a.split}']) for r in rows)
    top = max(max(max(r[f'curve_{a.split}']) for r in rows),  # include the threshold lines
              max(np.mean(r[f'end_{a.split}']) for r in rows) * (1 + a.thr))
    axes[0, 0].set_ylim(lo - 2, top + 0.35 * (top - lo) + 3)  # headroom for the legend
    name = os.path.basename(os.path.normpath(a.run))
    fig.suptitle(f"{a.split.capitalize()} RMSE when interpolating between same-init, different SGD noise models",
                 fontsize=9.5, color=INK)
    fig.tight_layout()
    tag = 'k' + '_'.join(map(str, ks)) + '_s' + '_'.join(map(str, seeds))
    out = a.out or os.path.join(ROOT, 'figures', f"{name}_pairs_{tag}{'' if a.split == 'test' else '_' + a.split}.png")
    fig.savefig(out, dpi=220)
    print('saved', out)


if __name__ == '__main__':
    main()
