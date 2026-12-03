"""Barriers between networks trained from DIFFERENT initializations (no training; uses saved networks).

Loads the saved children init{i}_k{k}_child{c}.pt of an instability run and linearly interpolates every pair of
networks whose init seeds differ (3 init seeds x 3 SGD seeds -> 27 pairs). Same barrier definition as the
instability analysis: max along the path minus the mean of the two endpoints.

Usage: python -m lmc.cross_init --run runs/<instability run> [--k 0] [--n_alpha 30]
Writes <run>/cross_init_k{k}.json.
"""
import argparse
import glob
import itertools
import json
import os
import re

import numpy as np
import torch

from lmc.core import Config, init_model, instability, interpolate, load_data, set_determinism


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--k', type=int, default=0)
    p.add_argument('--n_alpha', type=int, default=30)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    set_determinism()
    dev = torch.device(a.device)
    cfg = Config(**json.load(open(os.path.join(a.run, 'config.json')))['config'])
    data = load_data(cfg.lead_hours, cfg.step_hours, dev)
    alphas = np.linspace(0, 1, a.n_alpha)

    nets = {}
    for f in sorted(glob.glob(os.path.join(a.run, f'init*_k{a.k}_child*.pt'))):
        i, c = map(int, re.search(rf'init(\d+)_k{a.k}_child(\d+)\.pt$', f).groups())
        nets[(i, c)] = torch.load(f, map_location=dev)
    print(f'{len(nets)} networks: {sorted(nets)}', flush=True)
    model = init_model(cfg, 0, dev)
    rows, out = [], os.path.join(a.run, f'cross_init_k{a.k}.json')
    for (ia, ca), (ib, cb) in itertools.combinations(sorted(nets), 2):
        if ia == ib:
            continue  # same-init pairs are already in the instability results
        cur = interpolate(model, nets[(ia, ca)], nets[(ib, cb)], data, alphas)
        row = {'k': a.k, 'a': [ia, ca], 'b': [ib, cb],  # alpha=1 -> network a, alpha=0 -> network b
               'end_test': [float(cur['test'][-1]), float(cur['test'][0])],
               'end_train': [float(cur['train'][-1]), float(cur['train'][0])],
               'inst_test': instability(cur['test']), 'inst_train': instability(cur['train']),
               'curve_test': cur['test'].tolist(), 'curve_train': cur['train'].tolist()}
        row['inst_test_rel'] = row['inst_test'] / np.mean(row['end_test'])
        row['inst_train_rel'] = row['inst_train'] / np.mean(row['end_train'])
        rows.append(row)
        print(f"init {ia} SGD {ca} <-> init {ib} SGD {cb}: end test {row['end_test'][0]:.1f}/{row['end_test'][1]:.1f}"
              f"  max {max(row['curve_test']):.1f}  barrier test {row['inst_test']:.1f} "
              f"({100 * row['inst_test_rel']:.1f}%)  train {row['inst_train']:.1f} "
              f"({100 * row['inst_train_rel']:.1f}%)", flush=True)
        with open(out, 'w') as fp:
            json.dump({'run': a.run, 'k': a.k, 'rows': rows}, fp)
    print('wrote', out)


if __name__ == '__main__':
    main()
