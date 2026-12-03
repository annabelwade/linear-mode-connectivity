"""Figures for instability runs: interpolation curves (cf. Frankle Fig. 2) and instability vs k (Fig. 3).

Usage: python -m lmc.plot runs/<name> [runs/<name2> ...]   -> writes figures/<name>_*.png
"""
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from lmc.core import ROOT


def summarize(run):
    import glob
    by_k = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(run, 'instability*.json'))):  # one file per job (init-seed group)
        d = json.load(open(f))
        for r in d['rows']:
            by_k[r['k']].append(r)
    return np.asarray(d['alphas']), dict(sorted(by_k.items()))


def main():
    os.makedirs(os.path.join(ROOT, 'figures'), exist_ok=True)
    for run in sys.argv[1:]:
        name = os.path.basename(os.path.normpath(run))
        alphas, by_k = summarize(run)
        ks = list(by_k)

        fig, axes = plt.subplots(1, len(ks), figsize=(3 * len(ks), 2.8), sharey=True, squeeze=False)
        for ax, k in zip(axes[0], ks):
            for split, c in (('test', 'C3'), ('train', 'C4')):
                cur = np.array([r[f'curve_{split}'] for r in by_k[k]])
                m, s = cur.mean(0), cur.std(0)
                ax.plot(alphas, m, c=c, label=split)
                ax.fill_between(alphas, m - s, m + s, color=c, alpha=0.25)
            ax.set_title(f'k = {k}')
            ax.set_xlabel('interpolation')
        axes[0][0].set_ylabel('lat-weighted RMSE (m$^2$/s$^2$)')
        axes[0][0].legend()
        fig.suptitle(f'{name}: RMSE along linear path between children branched at step k')
        fig.tight_layout()
        fig.savefig(os.path.join(ROOT, 'figures', f'{name}_curves.png'), dpi=120)

        fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
        x = np.arange(len(ks))
        for split, c in (('test', 'C3'), ('train', 'C4')):
            rel = [np.array([100 * r[f'inst_{split}'] / np.mean(r[f'end_{split}']) for r in by_k[k]]) for k in ks]
            ab = [np.array([r[f'inst_{split}'] for r in by_k[k]]) for k in ks]  # n pairs may differ between k
            axes[0].errorbar(x, [v.mean() for v in ab], [v.std() for v in ab], c=c, marker='o', label=split)
            axes[1].errorbar(x, [v.mean() for v in rel], [v.std() for v in rel], c=c, marker='o', label=split)
        axes[1].axhline(2, ls='--', c='k', lw=0.8, label='2% threshold')
        axes[0].set_ylabel('instability (m$^2$/s$^2$)')
        axes[1].set_ylabel('instability (% of endpoint RMSE)')
        for ax in axes:
            ax.set_xticks(x, [str(k) for k in ks])
            ax.set_xlabel('k (branch step)')
            ax.legend()
        fig.suptitle(name)
        fig.tight_layout()
        fig.savefig(os.path.join(ROOT, 'figures', f'{name}_instability_vs_k.png'), dpi=120)

        print(name)
        for k in ks:
            rel = [100 * r['inst_test'] / np.mean(r['end_test']) for r in by_k[k]]
            ends = [e for r in by_k[k] for e in r['end_test']]
            print(f'  k={k:6d}  n={len(rel)}  endpoint test RMSE {np.mean(ends):7.1f}  '
                  f'instability {np.mean([r["inst_test"] for r in by_k[k]]):7.2f}  ({np.mean(rel):5.2f} +- {np.std(rel):4.2f} %)')


if __name__ == '__main__':
    main()
