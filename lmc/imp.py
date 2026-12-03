"""Iterative magnitude pruning with rewinding to step k (Frankle et al. Algorithm 2, Figs. 5-9).

For each init seed and rewind step k:
  1. train the dense network W0 -> W_k (data order s) and keep W_k;
  2. level 0: train W_k -> W_T (dense); level L: prune 20% of remaining conv weights of the level L-1
     result by global magnitude, rewind survivors to W_k, train m*W_k -> T. Record test/train RMSE.
  3. at --inst_levels: instability analysis of the IMP subnetwork (m, W_k) with --n_children data orders,
     plus the controls: random pruning (layerwise-shuffled m applied to W_k) and random reinitialization
     (m applied to a fresh init, trained from step k).
Optimizer state is reset at the rewind point (as open_lth does for rewinding).
"""
import itertools
import json
import os

import numpy as np
import torch

from lmc import cli
from lmc.core import (density, evaluate, init_model, instability, interpolate, load_data, magnitude_prune,
                      ones_mask, random_prune_layerwise, set_determinism, train)


def children(cfg, data, init, start_sd, mask, k, n, alphas, dev, tag, save_prefix):
    finals, ends, ends_tr = [], [], []
    for c in range(n):
        m = init_model(cfg, init, dev)
        m.load_state_dict(start_sd)
        train(m, data, cfg, data_seed=100 * (c + 1) + init, start_step=k, mask=mask)
        finals.append({kk: v.detach().clone() for kk, v in m.state_dict().items()})
        torch.save(finals[-1], f'{save_prefix}_{tag}_child{c}.pt')
        ends.append(evaluate(m, data, 'test'))
        ends_tr.append(evaluate(m, data, 'train'))
    rows = []
    for a, b in itertools.combinations(range(n), 2):
        cur = interpolate(m, finals[a], finals[b], data, alphas)
        end_test = [float(cur['test'][-1]), float(cur['test'][0])]  # alpha=1 -> child a, alpha=0 -> child b
        end_train = [float(cur['train'][-1]), float(cur['train'][0])]
        rows.append({'kind': tag, 'pair': [a, b], 'end_test': end_test, 'end_train': end_train,
                     'inst_test': instability(cur['test']), 'inst_train': instability(cur['train']),
                     'inst_test_rel': instability(cur['test']) / np.mean(end_test),
                     'inst_train_rel': instability(cur['train']) / np.mean(end_train),
                     'curve_test': cur['test'].tolist(), 'curve_train': cur['train'].tolist(),
                     **({'curve_test_bnre': cur['test_bnre'].tolist(), 'curve_train_bnre': cur['train_bnre'].tolist(),
                         'inst_test_bnre': instability(cur['test_bnre']),
                         'inst_train_bnre': instability(cur['train_bnre'])} if 'test_bnre' in cur else {})})
    return {'kind': tag, 'child_test': ends, 'child_train': ends_tr, 'pairs': rows}


def analyses(cfg, data, init, k, wk, mask, L, kinds, args, alphas, dev, out):
    """Instability analysis of the level-L subnetwork and its controls (each kind = n_children runs + pairs)."""
    pre = os.path.join(out, f'init{init}_k{k}_level{L}')
    res = []
    for kind in kinds:
        if kind == 'imp':
            start, msk = wk, mask
        elif kind == 'random_prune':  # same per-layer density, random positions, weights from W_k
            start, msk = wk, random_prune_layerwise(mask, seed=7_000 + 31 * init + L)
        elif kind == 'random_reinit':  # IMP mask applied to a fresh random initialization
            start, msk = init_model(cfg, 5_000 + init, dev).state_dict(), mask
        else:
            raise ValueError(kind)
        a = children(cfg, data, init, start, msk, k, args.n_children, alphas, dev, kind, pre)
        a['level'], a['density'] = L, density(mask)
        res.append(a)
        print(f"init {init} k {k} level {L:2d} density {100 * density(mask):6.2f}%  {kind:>13}: child test "
              f"{np.mean(a['child_test']):.1f}  instability test {np.mean([r['inst_test'] for r in a['pairs']]):.2f} "
              f"({100 * np.mean([r['inst_test_rel'] for r in a['pairs']]):.2f}%)", flush=True)
    return res


def main():
    p = cli.parser(__doc__)
    p.add_argument('--init_seeds', type=int, nargs='+', default=[0])
    p.add_argument('--ks', type=int, nargs='+', default=[0])
    p.add_argument('--levels', type=int, default=15)
    p.add_argument('--prune_frac', type=float, default=0.2)
    p.add_argument('--inst_levels', type=int, nargs='*', default=[],
                   help='run the instability analyses inline at these levels while pruning')
    p.add_argument('--analyze_levels', type=int, nargs='*', default=None,
                   help='skip pruning; load the saved level masks of an earlier IMP run and analyze them')
    p.add_argument('--kinds', nargs='+', default=['imp', 'random_prune', 'random_reinit'])
    p.add_argument('--n_children', type=int, default=3)
    p.add_argument('--n_alpha', type=int, default=30)
    args = p.parse_args()
    cfg = cli.config_from(args)
    out = cli.outdir(args, cfg)
    set_determinism()
    dev = torch.device(args.device)
    data = load_data(cfg.lead_hours, cfg.step_hours, dev)
    alphas = np.linspace(0, 1, args.n_alpha)
    tag = 'i' + '_'.join(map(str, args.init_seeds)) + '_k' + '_'.join(map(str, args.ks))
    results = []

    for init in args.init_seeds:
        for k in args.ks:
            s = 10_000 + init
            model = init_model(cfg, init, dev)
            if k > 0:
                train(model, data, cfg, data_seed=s, end_step=k)
            wk = {kk: v.detach().clone() for kk, v in model.state_dict().items()}

            if args.analyze_levels is not None:  # analysis-only job on saved masks
                res_path = os.path.join(out, f'imp_analysis_{tag}_L' + '_'.join(map(str, args.analyze_levels))
                                        + '_' + '_'.join(args.kinds) + '.json')
                for L in args.analyze_levels:
                    mask = torch.load(os.path.join(out, f'init{init}_k{k}_level{L}.pt'), map_location=dev)['mask']
                    results.append({'init': init, 'k': k, 'level': L,
                                    'analyses': analyses(cfg, data, init, k, wk, mask, L, args.kinds, args,
                                                         alphas, dev, out)})
                    with open(res_path, 'w') as fp:
                        json.dump(results, fp)
                continue

            res_path = os.path.join(out, f'imp_{tag}.json')
            mask = ones_mask(model)
            rec = {'init': init, 'k': k, 'levels': []}
            for L in range(args.levels + 1):
                if L > 0:
                    mask = magnitude_prune(prev_final, mask, args.prune_frac)
                m = init_model(cfg, init, dev)
                m.load_state_dict(wk)
                train(m, data, cfg, data_seed=s, start_step=k, mask=mask)
                prev_final = {kk: v.detach().clone() for kk, v in m.state_dict().items()}
                lev = {'level': L, 'density': density(mask),
                       'layer_density': {kk: float(v.mean()) for kk, v in mask.items()},
                       'test': evaluate(m, data, 'test'), 'train': evaluate(m, data, 'train')}
                torch.save({'mask': mask, 'final': prev_final},
                           os.path.join(out, f'init{init}_k{k}_level{L}.pt'))
                print(f"init {init} k {k} level {L:2d} density {100 * lev['density']:6.2f}%  "
                      f"test {lev['test']:.1f}  train {lev['train']:.1f}  "
                      f"layers {[round(100 * v, 1) for v in lev['layer_density'].values()]}", flush=True)
                if L in args.inst_levels:
                    kinds = args.kinds if L > 0 else ['imp']
                    lev['analyses'] = analyses(cfg, data, init, k, wk, mask, L, kinds, args, alphas, dev, out)
                rec['levels'].append(lev)
                with open(res_path, 'w') as fp:
                    json.dump(results + [rec], fp)
            results.append(rec)


if __name__ == '__main__':
    main()
