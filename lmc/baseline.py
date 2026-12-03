"""Train one network, report learning curve vs persistence/climatology, and check determinism.

Determinism check: two copies trained from the same state with the SAME data order must end bit-identical
(otherwise GPU nondeterminism would add a noise source on top of data order).
"""
import json
import os
import time

import numpy as np
import torch

from lmc import cli
from lmc.core import (DATA_PATH, SPLITS, evaluate, init_model, load_data, set_determinism, train)


def baselines(cfg):
    """Persistence and day-of-year climatology lat-weighted RMSE on the test years (same samples as the CNN)."""
    import xarray as xr
    z = xr.open_dataset(DATA_PATH)['z'].isel(time=slice(None, None, cfg.step_hours // 6))
    lead = cfg.lead_hours // cfg.step_hours
    w = np.cos(np.deg2rad(z.lat.values)); w /= w.mean()
    test = z.sel(time=slice(*SPLITS['test']))
    tgt = test.isel(time=slice(lead, None)).values
    rmse = lambda fc: float(np.sqrt(((fc - tgt) ** 2 * w[None, :, None]).mean()))
    clim = z.sel(time=slice(*SPLITS['train'])).groupby('time.dayofyear').mean()
    doy = test.time.dt.dayofyear.values[lead:]
    return {'persistence': rmse(test.isel(time=slice(None, -lead)).values),
            'climatology': rmse(clim.sel(dayofyear=doy).values)}


def main():
    p = cli.parser(__doc__)
    p.add_argument('--init_seed', type=int, default=0)
    p.add_argument('--data_seed', type=int, default=0)
    p.add_argument('--eval_every', type=int, default=1000)
    p.add_argument('--det_steps', type=int, default=300)
    args = p.parse_args()
    cfg = cli.config_from(args)
    out = cli.outdir(args, cfg)
    set_determinism()
    dev = torch.device(args.device)
    data = load_data(cfg.lead_hours, cfg.step_hours, dev)
    res = {'baselines': baselines(cfg), 'n_train': data.train.n, 'steps_per_epoch': data.train.n // cfg.batch}
    print(res, flush=True)

    try:
        run(args, cfg, out, dev, data, res)
    except FloatingPointError as e:
        res['diverged'] = str(e)
        print('DIVERGED:', e, flush=True)
        with open(os.path.join(out, 'baseline.json'), 'w') as fp:
            json.dump(res, fp, indent=2)


def run(args, cfg, out, dev, data, res):
    # determinism check
    m0 = init_model(cfg, args.init_seed, dev)
    sd0 = {k: v.clone() for k, v in m0.state_dict().items()}
    finals = []
    for _ in range(2):
        m = init_model(cfg, args.init_seed, dev)
        m.load_state_dict(sd0)
        train(m, data, cfg, data_seed=args.data_seed, end_step=args.det_steps)
        finals.append(torch.cat([v.flatten() for v in m.state_dict().values()]))
    res['determinism_max_abs_diff'] = float((finals[0] - finals[1]).abs().max())
    print('determinism max |diff| after', args.det_steps, 'steps:', res['determinism_max_abs_diff'], flush=True)

    # learning curve
    m = init_model(cfg, args.init_seed, dev)
    curve = []
    step, t0 = 0, time.time()
    while step < cfg.steps:
        nxt = min(step + args.eval_every, cfg.steps)
        opt_state = None if step == 0 else opt.state_dict()
        _, opt, _ = train(m, data, cfg, args.data_seed, start_step=step, end_step=nxt, opt_state=opt_state)
        step = nxt
        row = {'step': step, 'train': evaluate(m, data, 'train'), 'valid': evaluate(m, data, 'valid'),
               'test': evaluate(m, data, 'test'), 'sec': time.time() - t0}
        curve.append(row)
        print(row, flush=True)
    res['curve'] = curve
    res['sec_per_step'] = (time.time() - t0) / cfg.steps
    torch.save(m.state_dict(), os.path.join(out, 'final.pt'))
    with open(os.path.join(out, 'baseline.json'), 'w') as fp:
        json.dump(res, fp, indent=2)


if __name__ == '__main__':
    main()
