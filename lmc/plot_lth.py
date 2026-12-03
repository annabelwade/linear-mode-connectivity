"""Lottery-ticket figures (cf. Frankle et al. Figs. 2, 5, 7).

  (a) full network, k=0: test RMSE along the linear path between children (from the instability runs)
  (b) IMP: test RMSE vs % weights remaining, against the full network's endpoint RMSE (matching = within its spread)
  (c) at each analyzed sparsity: test RMSE along the path for full vs IMP vs random pruning vs random reinit

Usage: python -m lmc.plot_lth --inst runs/<instability run> --imp runs/<imp run> [--k 0] [--out figures/<prefix>]
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from lmc.core import ROOT

COL = {'full': '#222222', 'imp': '#1f77b4', 'random_prune': '#ff7f0e', 'random_reinit': '#2ca02c'}
LAB = {'full': 'full network', 'imp': 'IMP subnetwork', 'random_prune': 'random pruning',
       'random_reinit': 'random reinit'}


def full_rows(inst_dir, k):
    rows = []
    for f in glob.glob(os.path.join(inst_dir, 'instability*.json')):
        rows += [r for r in json.load(open(f))['rows'] if r['k'] == k]
    return rows


def band(ax, curves, key, label):
    c = np.asarray(curves)
    x = np.linspace(0, 1, c.shape[1])
    m, s = c.mean(0), c.std(0)
    ax.plot(x, m, c=COL[key], label=f'{label} (n={len(c)})')
    ax.fill_between(x, m - s, m + s, color=COL[key], alpha=0.2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--inst', required=True)
    p.add_argument('--imp', required=True)
    p.add_argument('--k', type=int, default=0)
    p.add_argument('--out', default=None)
    p.add_argument('--ref_imp', default=None, help='overlay the IMP levels of another run (e.g. a shorter T)')
    p.add_argument('--ref_label', default='reference run')
    a = p.parse_args()
    out = a.out or os.path.join(ROOT, 'figures', os.path.basename(os.path.normpath(a.imp)))
    os.makedirs(os.path.dirname(out), exist_ok=True)

    # ---- full network (a)
    full = full_rows(a.inst, a.k)
    full_end = np.array([e for r in full for e in r['end_test']]) if full else np.array([])
    print(f'(a) full network k={a.k}: {len(full)} pairs from '
          f"{len(set(r['init'] for r in full))} seeds; endpoint test RMSE {full_end.mean():.1f} +- {full_end.std():.1f}"
          if full else '(a) no full-network rows yet')
    for r in full:
        print(f"    seed {r['init']} pair {r['pair']}: barrier {r['inst_test']:.2f} ({100 * r['inst_test_rel']:.2f}%)")

    # ---- IMP levels (b)
    levels = []
    for f in glob.glob(os.path.join(a.imp, 'imp_i*.json')):
        for rec in json.load(open(f)):
            if rec['k'] == a.k:
                levels += [dict(l, init=rec['init']) for l in rec['levels']]
    analyses = defaultdict(list)  # level -> list of analysis dicts
    for f in glob.glob(os.path.join(a.imp, 'imp_analysis_*.json')):
        for rec in json.load(open(f)):
            if rec['k'] == a.k:
                analyses[rec['level']] += rec['analyses']
    for lev in levels:  # analyses run inline during pruning
        for an in lev.get('analyses', []):
            analyses[lev['level']].append(dict(an, level=lev['level'], density=lev['density']))

    if levels:
        fig, ax = plt.subplots(figsize=(7, 4.4))
        SPLIT_C = {'test': '#257de0', 'train': '#f47230'}
        MARK = {'random_prune': 's', 'random_reinit': '^'}
        dens = np.array([100 * l['density'] for l in levels])
        order = np.argsort(-dens)
        d_sorted = np.sort(dens)[::-1]  # pruning fraction per level, from the first two levels
        args_pf = 1 - d_sorted[1] / d_sorted[0] if len(d_sorted) > 1 else 0.2
        for split in ('test', 'train'):
            c = SPLIT_C[split]
            fe = np.array([e for r in full for e in r[f'end_{split}']]) if full else np.array([])
            if len(fe):
                ax.axhspan(fe.mean() - fe.std(), fe.mean() + fe.std(), color=c, alpha=0.18, lw=0,
                           label=f'full network, {split}')
            y = np.array([l[split] for l in levels])
            ax.plot(dens[order], y[order], 'o-', c=c, lw=2, ms=6, label=f'IMP subnetwork, {split}')
            kinds_seen = set()
            for L, ans in sorted(analyses.items()):
                for an in ans:
                    if an['kind'] not in MARK:
                        continue
                    ct = np.array(an[f'child_{split}'])
                    ax.errorbar(100 * an['density'], ct.mean(), ct.std(), fmt=MARK[an['kind']], c=c, mfc='white',
                                ms=7, capsize=3, label=None if an['kind'] in kinds_seen else
                                f"{LAB[an['kind']]}, {split} (mean $\\pm$ sd)")
                    kinds_seen.add(an['kind'])
        if a.ref_imp:
            rl = []
            for f in glob.glob(os.path.join(a.ref_imp, 'imp_i*.json')):
                for rec in json.load(open(f)):
                    if rec['k'] == a.k:
                        rl += rec['levels']
            rl.sort(key=lambda l: -l['density'])
            ax.plot([100 * l['density'] for l in rl], [l['test'] for l in rl], 'o--', c=SPLIT_C['test'],
                    alpha=0.35, ms=4, label=f'IMP test, {a.ref_label}')
        ax.set_xscale('log')
        ax.invert_xaxis()
        lo_d = min(dens.min(), *(100 * l['density'] for l in rl)) if a.ref_imp else dens.min()
        ticks = [100 * (1 - args_pf) ** L for L in range(60) if 100 * (1 - args_pf) ** L >= lo_d * 0.99]
        ticks = ticks[::max(1, int(np.ceil(len(ticks) / 9)))]  # every level when few, else thin to ~9 ticks
        ax.set_xticks(ticks)
        ax.set_xticks([], minor=True)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:.3g}'))
        ax.set_xlabel('% of conv weights remaining')
        ax.set_ylabel('lat-weighted RMSE (m$^2$/s$^2$)')
        ax.set_title(f'IMP with rewinding to k={a.k}')
        ax.grid(axis='y', color='#e6e6e6', lw=0.8)
        ax.set_axisbelow(True)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=8, frameon=False, loc='best')
        fig.tight_layout()
        fig.savefig(out + f'_k{a.k}_imp_vs_density.png', dpi=200)
        print(f'(b) IMP levels (k={a.k}):')
        thr = full_end.mean() + full_end.std() if len(full_end) else np.nan
        for l in sorted(levels, key=lambda l: -l['density']):
            tag = 'matching' if l['test'] <= thr else ''
            print(f"    level {l['level']:2d}  {100 * l['density']:6.2f}% weights  test {l['test']:.1f}  {tag}")

    # ---- interpolation curves (c)
    for L, ans in sorted(analyses.items()):
        if not ans:
            continue
        fig, ax = plt.subplots(figsize=(6.4, 4))
        if full:
            band(ax, [r['curve_test'] for r in full], 'full', LAB['full'])
        for an in sorted(ans, key=lambda an: list(COL).index(an['kind'])):
            band(ax, [r['curve_test'] for r in an['pairs']], an['kind'], LAB[an['kind']])
        ax.set_xlabel('interpolation $\\alpha$')
        ax.set_ylabel('test lat-weighted RMSE (m$^2$/s$^2$)')
        ax.set_title(f"linear interpolation, {100 * ans[0]['density']:.1f}% weights remaining (IMP level {L}, k={a.k})")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out + f'_k{a.k}_interp_level{L}.png', dpi=130)
        print(f"(c) level {L} ({100 * ans[0]['density']:.1f}%):")
        for an in ans:
            print(f"    {an['kind']:>13}: child test {np.mean(an['child_test']):7.1f}  barrier "
                  f"{np.mean([r['inst_test'] for r in an['pairs']]):7.2f} "
                  f"({100 * np.mean([r['inst_test_rel'] for r in an['pairs']]):.2f}%)")


if __name__ == '__main__':
    main()
