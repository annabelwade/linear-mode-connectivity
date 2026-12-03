"""GIF of the 32x64 z500 frames (6-hourly) evolving in time.
Usage: python -m lmc.make_gif [start] [n_frames]   -> figures/z500_frames_<start>.gif
"""
import os, sys
import numpy as np, xarray as xr
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
start = sys.argv[1] if len(sys.argv) > 1 else '2017-01-01'
n = int(sys.argv[2]) if len(sys.argv) > 2 else 120   # 120 frames = 30 days
z = xr.open_dataset(os.path.join(ROOT, 'data', 'z500_6h_5.625deg.nc')).z.sel(time=slice(start, None)).isel(time=slice(n)).load()
assert z.shape[1:] == (32, 64), z.shape
vmin, vmax = float(z.min()), float(z.max())
fig, ax = plt.subplots(figsize=(7, 3.8))
im = ax.imshow(z[0].values, cmap='RdBu_r', vmin=vmin, vmax=vmax, origin='lower', aspect='auto',
               extent=[0, 360, -90, 90], interpolation='nearest')
fig.colorbar(im, label='z500 (m$^2$/s$^2$)')
ax.set_xlabel('longitude'); ax.set_ylabel('latitude')
title = ax.set_title('')
def upd(i):
    im.set_data(z[i].values)
    title.set_text(str(z.time.values[i])[:13].replace('T', ' ') + ' UTC')
    return im, title
fig.tight_layout()
out = os.path.join(ROOT, 'figures', f'z500_frames_{start}.gif')
FuncAnimation(fig, upd, frames=len(z)).save(out, writer=PillowWriter(fps=12), dpi=90)
print(out, z.shape, os.path.getsize(out) / 1e6, 'MB')
