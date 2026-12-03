"""Instability analysis of the unpruned network (Frankle et al. Algorithm 1, Figs. 2-3).

For each init seed: train a parent from W0 with data order s_parent, saving the full state (weights +
optimizer) at every k in --ks. From each W_k, train --n_children copies to step T with different data
orders, then linearly interpolate every pair and record the error-barrier height (test and train).
"""
import itertools
import json
import os

import torch

from lmc import cli
from lmc.core import evaluate, init_model, instability, interpolate, load_data, set_determinism, train


def main():
    p = cli.parser(__doc__)
    p.add_argument('--init_seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--ks', type=int, nargs='+', default=[0, 25, 100, 500, 2000, 8000])
    p.add_argument('--n_children', type=int, default=3)
    p.add_argument('--n_alpha', type=int, default=30)
    p.add_argument('--parent_full', action='store_true', help='also train the parent to T and record its error')
    p.add_argument('--reset_opt', action='store_true',
                   help='children start with a fresh optimizer at k instead of inheriting the parent state')
    args = p.parse_args()
    cfg = cli.config_from(args)
    out = cli.outdir(args, cfg)
    set_determinism()
    dev = torch.device(args.device)
    data = load_data(cfg.lead_hours, cfg.step_hours, dev)
    ks = sorted(set(args.ks))
    import numpy as np
    alphas = np.linspace(0, 1, args.n_alpha)

    results = []
    res_path = os.path.join(out, 'instability_i' + '_'.join(map(str, args.init_seeds))
                            + '_k' + '_'.join(map(str, ks)) + '.json')  # unique per job (seed/k split)
    for init in args.init_seeds:
        model = init_model(cfg, init, dev)
        # parent only needs to reach the largest branch step (a full run to T only with --parent_full)
        p_end = cfg.steps if args.parent_full else max(ks)
        _, _, saved = train(model, data, cfg, data_seed=10_000 + init, end_step=p_end, save_at=ks)
        parent_final = ({'test': evaluate(model, data, 'test'), 'train': evaluate(model, data, 'train')}
                        if args.parent_full else None)
        print(f'init {init}: parent trained to step {p_end}; final {parent_final}', flush=True)
        for k in ks:
            finals = []
            for c in range(args.n_children):
                m = init_model(cfg, init, dev)
                m.load_state_dict(saved[k]['model'])
                opt_state = saved[k]['opt'] if (k > 0 and not args.reset_opt) else None
                train(m, data, cfg, data_seed=100 * (c + 1) + init, start_step=k, opt_state=opt_state)
                sd = {kk: v.detach().clone() for kk, v in m.state_dict().items()}
                torch.save(sd, os.path.join(out, f'init{init}_k{k}_child{c}.pt'))
                finals.append(sd)
            for a, b in itertools.combinations(range(args.n_children), 2):
                curve = interpolate(model, finals[a], finals[b], data, alphas)
                row = {'init': init, 'k': k, 'pair': [a, b],
                       'end_test': [float(curve['test'][-1]), float(curve['test'][0])],
                       'end_train': [float(curve['train'][-1]), float(curve['train'][0])],
                       'inst_test': instability(curve['test']), 'inst_train': instability(curve['train']),
                       'curve_test': curve['test'].tolist(), 'curve_train': curve['train'].tolist(),
                       'parent_final': parent_final}
                row['inst_test_rel'] = row['inst_test'] / np.mean(row['end_test'])
                row['inst_train_rel'] = row['inst_train'] / np.mean(row['end_train'])
                for sp in ('test', 'train'):  # BatchNorm: stats re-estimated at every alpha
                    if sp + '_bnre' in curve:
                        cb = curve[sp + '_bnre']
                        row[f'curve_{sp}_bnre'] = cb.tolist()
                        row[f'end_{sp}_bnre'] = [float(cb[-1]), float(cb[0])]
                        row[f'inst_{sp}_bnre'] = instability(cb)
                        row[f'inst_{sp}_bnre_rel'] = instability(cb) / np.mean(row[f'end_{sp}_bnre'])
                results.append(row)
                print(f"init {init} k {k:6d} pair {a}{b}: end test {row['end_test'][0]:.1f}/{row['end_test'][1]:.1f}"
                      f"  barrier test {row['inst_test']:.2f} ({100 * row['inst_test_rel']:.2f}%)"
                      f"  train {row['inst_train']:.2f} ({100 * row['inst_train_rel']:.2f}%)"
                      + (f"  | BN-recomputed test {row['inst_test_bnre']:.2f} ({100 * row['inst_test_bnre_rel']:.2f}%)"
                         if 'inst_test_bnre' in row else ''), flush=True)
            with open(res_path, 'w') as fp:
                json.dump({'alphas': alphas.tolist(), 'rows': results}, fp)
            del saved[k]


if __name__ == '__main__':
    main()
