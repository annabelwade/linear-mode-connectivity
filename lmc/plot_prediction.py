"""One 24 h z500 forecast from two IMP levels (e.g. the full network, level 0, and the best pruned network).

Top row: input z500 at t, truth at t+24 h, prediction of each model. Bottom row: 24 h change (truth - input),
error of each model (prediction - truth), and the difference between the two predictions.
The default sample is the test case whose full-model RMSE is closest to the median (a typical case).

Usage: python -m lmc.plot_prediction --run runs/<imp run> --k 2000 --levels 0 5 [--date 2018-01-15T00] [--out f.png]
"""
import argparse
import json
import os

import cartopy.crs as ccrs
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import xarray as xr

from lmc.core import DATA_PATH, ROOT, SPLITS, Config, density, load_data

INK, INK2 = '#222222', '#6b6b6b'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--k', type=int, default=2000)
    p.add_argument('--init', type=int, default=0)
    p.add_argument('--levels', type=int, nargs=2, default=[0, 5])
    p.add_argument('--date', default=None, help='forecast start time, e.g. 2018-01-15T00 (default: median-error case)')
    p.add_argument('--out', default=None)
    a = p.parse_args()
    cfg = Config(**json.load(open(os.path.join(a.run, 'config.json')))['config'])
    data = load_data(cfg.lead_hours, cfg.step_hours, 'cpu')
    lead = cfg.lead_hours // cfg.step_hours
    ds = xr.open_dataset(DATA_PATH)
    z = ds['z'].isel(time=slice(None, None, cfg.step_hours // 6)).sel(time=slice(*SPLITS['test']))
    times, lat, lon = z.time.values, z.lat.values, z.lon.values
    w = data.lat_w.numpy()[:, None]

    models, info = [], []
    for L in a.levels:
        ck = torch.load(os.path.join(a.run, f'init{a.init}_k{a.k}_level{L}.pt'), map_location='cpu')
        m = cfg.model()
        m.load_state_dict(ck['final'])
        m.eval()
        models.append(m)
        info.append((L, 100 * density(ck['mask'])))

    with torch.no_grad():
        n = data.test.n
        x_all, y_all = data.test.batch(torch.arange(n))
        preds = [torch.cat([m(x_all[i:i + 512]) for i in range(0, n, 512)]) for m in models]
    to_phys = lambda t: t[:, 0].numpy() * data.std + data.mean
    X, Y, P = to_phys(x_all), to_phys(y_all), [to_phys(t) for t in preds]
    rmse = lambda f, i: float(np.sqrt(((f[i] - Y[i]) ** 2 * w).mean()))
    per = np.sqrt((((P[0] - Y) ** 2) * w[None]).mean(axis=(1, 2)))
    for j, (L, d) in enumerate(info):
        print(f'level {L} ({d:.1f}% weights): test RMSE over all {n} cases '
              f'{np.sqrt((((P[j] - Y) ** 2) * w[None]).mean()):.1f}')
    if a.date:
        i = int(np.argmin(np.abs(times[:n] - np.datetime64(a.date))))
    else:
        i = int(np.argmin(np.abs(per - np.median(per))))
    t0 = np.datetime_as_string(times[i], unit='h')
    t1 = np.datetime_as_string(times[i + lead], unit='h')
    print(f'case: start {t0}, valid {t1}; ' + ', '.join(f'level {L}: RMSE {rmse(P[j], i):.1f}'
                                                         for j, (L, _) in enumerate(info)))

    lab = [f'full network ({info[0][1]:.0f}% of weights)' if info[0][1] > 99.9 else
           f'IMP level {info[0][0]} ({info[0][1]:.1f}% of weights)',
           f'pruned network ({info[1][1]:.1f}% of weights)']
    proj = ccrs.Robinson(central_longitude=0)
    fig, axes = plt.subplots(2, 4, figsize=(17, 6.6), subplot_kw={'projection': proj})
    lon_c = np.append(lon, lon[0] + 360)  # close the seam
    cyc = lambda f: np.concatenate([f, f[:, :1]], axis=1)
    fields = [(X[i], f'input z500, {t0} UTC'), (Y[i], f'truth, {t1} UTC'),
              (P[0][i], f'{lab[0]}\nRMSE {rmse(P[0], i):.1f}'), (P[1][i], f'{lab[1]}\nRMSE {rmse(P[1], i):.1f}')]
    vmin, vmax = min(f.min() for f, _ in fields), max(f.max() for f, _ in fields)
    levels = np.arange(np.floor(vmin / 1000) * 1000, vmax + 1000, 1000)
    for ax, (f, title) in zip(axes[0], fields):
        im = ax.pcolormesh(lon_c, lat, cyc(f), transform=ccrs.PlateCarree(), cmap='viridis', vmin=vmin, vmax=vmax,
                           shading='nearest')
        ax.contour(lon_c, lat, cyc(f), levels=levels, colors='k', linewidths=0.5, transform=ccrs.PlateCarree())
        ax.set_title(title, fontsize=9.5, color=INK)
    cb = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, pad=0.01)
    cb.set_label('z500 (m$^2$/s$^2$)', fontsize=9)

    diffs = [(Y[i] - X[i], '24 h change (truth − input)'), (P[0][i] - Y[i], f'error: {lab[0]}'),
             (P[1][i] - Y[i], f'error: {lab[1]}'), (P[1][i] - P[0][i], 'pruned − full prediction')]
    lim = np.percentile(np.abs(np.concatenate([d.ravel() for d, _ in diffs[1:]])), 99.5)
    for ax, (f, title) in zip(axes[1], diffs):
        im = ax.pcolormesh(lon_c, lat, cyc(f), transform=ccrs.PlateCarree(), cmap='RdBu_r', vmin=-lim, vmax=lim,
                           shading='nearest')
        ax.set_title(title, fontsize=9.5, color=INK)
    cb = fig.colorbar(im, ax=axes[1].tolist(), shrink=0.8, pad=0.01, extend='both')
    cb.set_label('difference (m$^2$/s$^2$)', fontsize=9)
    for ax in axes.flat:
        ax.coastlines(lw=0.5, color='0.25')
        ax.set_global()
    fig.suptitle(f'24 h z500 forecast from {t0} UTC: full vs. pruned network (IMP, rewind to k = {a.k:,})',
                 fontsize=11.5, color=INK)
    out = a.out or os.path.join(ROOT, 'figures', f'prediction_k{a.k}_levels{a.levels[0]}_{a.levels[1]}_{t0}.png')
    fig.savefig(out, dpi=180, bbox_inches='tight')
    print('saved', out)


if __name__ == '__main__':
    main()
