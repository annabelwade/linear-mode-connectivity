"""Shared command-line handling: every Config field becomes a --flag."""
import argparse
import dataclasses
import json
import os

import torch

from lmc.core import Config, ROOT


def parser(desc):
    p = argparse.ArgumentParser(description=desc)
    for f in dataclasses.fields(Config):
        if f.type in (bool, 'bool'):
            p.add_argument(f'--{f.name}', type=lambda s: s.lower() in ('1', 'true', 'yes'), default=f.default)
        else:
            typ = {'int': int, 'float': float, 'str': str}.get(f.type, f.type) if isinstance(f.type, str) else f.type
            p.add_argument(f'--{f.name}', type=typ, default=f.default)
    p.add_argument('--name', required=True, help='run name; outputs go to runs/<name>/')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p


def config_from(args):
    return Config(**{f.name: getattr(args, f.name) for f in dataclasses.fields(Config)})


def outdir(args, cfg):
    d = os.path.join(ROOT, 'runs', args.name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'config.json'), 'w') as fp:
        json.dump({'config': dataclasses.asdict(cfg), 'args': vars(args)}, fp, indent=2)
    return d
