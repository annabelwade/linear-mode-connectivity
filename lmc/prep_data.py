"""Unzip the WeatherBench 5.625deg z500 archive and keep a single 6-hourly file.

Usage: python -m lmc.prep_data   (from linear-mode-connectivity/)
Result: data/z500_6h_5.625deg.nc  (time, lat, lon) float32, 1979-2018, 00/06/12/18 UTC.
The hourly NetCDFs and the zip are deleted afterwards (only if the output checks out).
"""
import glob
import os
import subprocess

import numpy as np
import xarray as xr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'data', 'raw')
ZIP = os.path.join(RAW, 'geopotential_500_5.625deg.zip')
OUT = os.path.join(ROOT, 'data', 'z500_6h_5.625deg.nc')


def main():
    if not glob.glob(os.path.join(RAW, 'geopotential_500hPa_*_5.625deg.nc')):
        subprocess.run(['unzip', '-q', '-o', ZIP, '-d', RAW], check=True)
    files = sorted(glob.glob(os.path.join(RAW, 'geopotential_500hPa_*_5.625deg.nc')))
    assert len(files) == 40, f'expected 40 yearly files, found {len(files)}'

    ds = xr.open_mfdataset(files, combine='by_coords')
    z = ds['z'].isel(time=slice(None, None, 6)).load().astype(np.float32)
    hours = np.unique(z.time.dt.hour.values)
    assert set(hours) == {0, 6, 12, 18}, hours
    assert np.all(np.diff(z.time.values) == np.timedelta64(6, 'h')), 'gap in 6-hourly time axis'
    assert np.isfinite(z.values).all()

    out = z.drop_vars('level', errors='ignore').to_dataset(name='z')
    out.attrs['source'] = 'WeatherBench (Rasp et al. 2020) geopotential_500_5.625deg, subsampled to 6-hourly'
    out.to_netcdf(OUT + '.tmp')
    os.replace(OUT + '.tmp', OUT)

    check = xr.open_dataset(OUT)
    assert check.z.shape == z.shape
    print(f'wrote {OUT}: {dict(check.sizes)}, {os.path.getsize(OUT) / 1e6:.0f} MB')
    check.close()
    ds.close()

    for f in files:
        os.remove(f)
    os.remove(ZIP)
    print('removed hourly NetCDFs and zip')


if __name__ == '__main__':
    main()
