"""Learning curve of one baseline run (lmc.baseline): where does test RMSE stop falling?

Left: train/valid/test lat-weighted RMSE vs step, with persistence and climatology for scale.
Right: zoom on test RMSE, with means over --window-step windows to read the plateau off the noise.

Usage: python -m lmc.plot_learning runs/<baseline run> [--ref runs/<shorter run>] [--window 10000] [--out figures/x.png]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from lmc.core import ROOT

C = {'train': '#257de0', 'valid': '#f47230', 'test': '#00b894'}
INK, INK2, GRID = '#222222', '#6b6b6b', '#e6e6e6'


def window_means(step, y, w):
    edges = np.arange(0, step.max() + w, w)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (step > lo) & (step <= hi)
        if sel.sum() >= 0.5 * w / max(np.median(np.diff(step)), 1):  # skip a mostly-empty last window
            out.append((lo, hi, y[sel].mean(), y[sel].std(), sel.sum()))
    return out


def style(ax):
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--ref', default=None, help='shorter run of the same config, overlaid as a check')
    p.add_argument('--window', type=int, default=10_000)
    p.add_argument('--out', default=None)
    a = p.parse_args()
    res = json.load(open(os.path.join(a.run, 'baseline.json')))
    cfg = json.load(open(os.path.join(a.run, 'config.json')))['config']
    cur = res['curve']
    step = np.array([r['step'] for r in cur])
    out = a.out or os.path.join(ROOT, 'figures', f"learning_curve_{os.path.basename(os.path.normpath(a.run))}.png")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={'width_ratios': [1, 1.25]})
    # ---- left: whole run with skill baselines
    for k in ('train', 'valid', 'test'):
        ax1.plot(step, [r[k] for r in cur], c=C[k], lw=2 if k == 'test' else 1.4, label=k)
    for name, v in res['baselines'].items():
        ax1.axhline(v, c=INK2, lw=1, ls='--')
        ax1.text(step.max(), v, f'{name} {v:.0f}', ha='right', va='bottom', fontsize=8, color=INK2)
    ax1.set_ylim(200, max(res['baselines'].values()) * 1.06)
    ax1.set_xlabel('training step', color=INK)
    ax1.set_ylabel('lat-weighted RMSE (m$^2$/s$^2$)', color=INK)
    ax1.set_title('whole run', fontsize=10, color=INK, loc='left')
    ax1.legend(fontsize=8, frameon=False, loc='center right')
    style(ax1)

    # ---- right: zoom on test, window means
    test = np.array([r['test'] for r in cur])
    lo_y = test[step > step.max() * 0.1]
    ax2.plot(step, test, 'o', c=C['test'], ms=3, alpha=0.45, label='test (every 1k steps)')
    wm = window_means(step, test, a.window)
    for i, (lo, hi, m, s, n) in enumerate(wm):
        ax2.plot([lo, hi], [m, m], c=INK, lw=2, solid_capstyle='butt',
                 label=f'{a.window // 1000}k-step window mean' if i == 0 else None)
        if i > 0:
            ax2.text((lo + hi) / 2, m - 1.2, f'{m - wm[i - 1][2]:+.1f}', ha='center', va='top', fontsize=7.5,
                     color=INK2)
    if a.ref:
        rc = json.load(open(os.path.join(a.ref, 'baseline.json')))['curve']
        ax2.plot([r['step'] for r in rc], [r['test'] for r in rc], c=C['valid'], lw=1.2,
                 label=f"earlier run, T={rc[-1]['step']:,} (should overlap)")
    for T, lab in ((25_300, 'current T = 25,300'),):
        ax2.axvline(T, c=INK2, lw=1, ls=':')
        ax2.text(T, 1.0, f' {lab}', transform=ax2.get_xaxis_transform(), fontsize=8, color=INK2, va='top')
    ax2.set_ylim(np.floor(lo_y.min() - 6), np.ceil(np.percentile(lo_y, 98) + 4))
    ax2.set_xlim(step.max() * 0.08, step.max() * 1.01)
    ax2.set_xlabel('training step', color=INK)
    ax2.set_title('test RMSE, zoomed (numbers: change vs previous window)', fontsize=10, color=INK, loc='left')
    ax2.legend(fontsize=8, frameon=False, loc='upper right')
    style(ax2)

    fig.suptitle(f"24 h z500 CNN {cfg['width']}x{cfg['depth']}, {cfg['opt']} lr {cfg['lr']:g} {cfg['schedule']}, "
                 f"T = {cfg['steps']:,} ({cfg['steps'] / res['steps_per_epoch']:.0f} epochs)", fontsize=11, color=INK)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=140)
    print('saved', out)
    print(f"{'window':>17} {'test mean':>9} {'sd':>5} {'change':>7}")
    for i, (lo, hi, m, s, n) in enumerate(wm):
        d = f'{m - wm[i - 1][2]:+7.1f}' if i else ''
        print(f'{lo:>7,}-{hi:<9,} {m:9.1f} {s:5.1f} {d}')
    best = int(np.argmin(test))
    print(f"final test {test[-1]:.1f}; best {test[best]:.1f} at step {step[best]:,}; "
          f"min valid {min(r['valid'] for r in cur):.1f}")


if __name__ == '__main__':
    main()
