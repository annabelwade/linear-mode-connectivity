"""Core pieces for linear-mode-connectivity / lottery-ticket experiments on z500 forecasting.

Follows Frankle et al. (2020), "Linear Mode Connectivity and the Lottery Ticket Hypothesis":
  * SGD noise  = the order of training examples (data_seed); initialization is fixed by init_seed.
  * instability = max_alpha E(alpha W1 + (1-alpha) W2) - mean(E(W1), E(W2)), 30 evenly spaced alphas
  * IMP        = global magnitude pruning of conv weights (biases never pruned), 20% per level,
                 rewinding the surviving weights to their value at step k.
Here "error" E is the latitude-weighted RMSE of the 5-day z500 forecast in m^2/s^2 (as in the notebook).
"""
import copy
import dataclasses
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, 'data', 'z500_6h_5.625deg.nc')
SPLITS = dict(train=('1979', '2015'), valid=('2016', '2016'), test=('2017', '2018'))


# ----------------------------------------------------------------------------------------------- data
@dataclasses.dataclass
class Split:
    field: torch.Tensor  # (time, 1, lat, lon), normalized
    lead: int

    @property
    def n(self):
        return self.field.shape[0] - self.lead

    def batch(self, idx):
        return self.field[idx], self.field[idx + self.lead]


@dataclasses.dataclass
class Data:
    train: Split
    valid: Split
    test: Split
    mean: float
    std: float
    lat_w: torch.Tensor  # (lat,) cos(lat)/mean
    train_eval_idx: torch.Tensor  # fixed subset of training samples used to measure train error


def load_data(lead_hours=120, step_hours=6, device='cpu', n_train_eval=4096, path=DATA_PATH):
    import xarray as xr
    ds = xr.open_dataset(path)
    z = ds['z']
    assert step_hours % 6 == 0
    z = z.isel(time=slice(None, None, step_hours // 6))
    assert lead_hours % step_hours == 0
    lead = lead_hours // step_hours

    arrs = {k: z.sel(time=slice(a, b)).values.astype(np.float32) for k, (a, b) in SPLITS.items()}
    mean = float(arrs['train'].astype(np.float64).mean())
    std = float(arrs['train'].astype(np.float64).std())
    splits = {k: Split(torch.from_numpy((v - mean) / std)[:, None].to(device), lead) for k, v in arrs.items()}
    w = np.cos(np.deg2rad(z.lat.values))
    w = w / w.mean()
    n_tr = splits['train'].n
    tei = torch.from_numpy(np.linspace(0, n_tr - 1, n_train_eval).round().astype(np.int64)).to(device)
    ds.close()
    return Data(**splits, mean=mean, std=std, lat_w=torch.tensor(w, dtype=torch.float32, device=device),
                train_eval_idx=tei)


# ---------------------------------------------------------------------------------------------- model
class Conv(nn.Module):
    """5x5 conv. periodic=True wraps in longitude (zero pad in latitude); else zero 'same' padding (= keras)."""

    def __init__(self, cin, cout, k, periodic, bias=True):
        super().__init__()
        self.p = k // 2
        self.periodic = periodic
        self.conv = nn.Conv2d(cin, cout, k, padding=0 if periodic else self.p, bias=bias)

    def forward(self, x):
        if self.periodic:
            x = F.pad(x, (self.p, self.p, 0, 0), mode='circular')
            x = F.pad(x, (0, 0, self.p, self.p))
        return self.conv(x)


class CNN(nn.Module):
    """Notebook CNN generalized: depth conv layers (depth-1 hidden layers of `width` channels).

    Hidden layer = conv -> [BatchNorm] -> act (conv bias dropped when BN follows, as in the paper's ResNets/VGGs).
    The output conv has no BN."""

    def __init__(self, width=32, depth=3, kernel=5, periodic=False, act='elu', residual=False, bn=False):
        super().__init__()
        chans = [1] + [width] * (depth - 1) + [1]
        n = len(chans) - 1
        self.convs = nn.ModuleList(Conv(a, b, kernel, periodic, bias=not (bn and i < n - 1))
                                   for i, (a, b) in enumerate(zip(chans[:-1], chans[1:])))
        self.norms = nn.ModuleList(nn.BatchNorm2d(width) for _ in range(n - 1)) if bn else None
        self.act = {'elu': nn.ELU(), 'relu': nn.ReLU(), 'gelu': nn.GELU()}[act]
        self.residual = residual  # predict the increment y - x
        for m in self.modules():  # keras defaults: glorot_uniform kernels, zero bias; BN: gamma=1, beta=0
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        h = x
        for i, c in enumerate(self.convs):
            h = c(h)
            if i < len(self.convs) - 1:
                if self.norms is not None:
                    h = self.norms[i](h)
                h = self.act(h)
        return x + h if self.residual else h

    @property
    def prunable(self):
        """Conv kernels only (never biases or BatchNorm scale/shift), as open_lth."""
        return [n + '.weight' for n, m in self.named_modules() if isinstance(m, nn.Conv2d)]

    @property
    def has_bn(self):
        return self.norms is not None


@dataclasses.dataclass
class Config:
    # model
    width: int = 64
    depth: int = 6
    kernel: int = 5
    periodic: bool = True
    act: str = 'elu'
    residual: bool = False
    bn: bool = False           # BatchNorm option (tried with SGD; best 24 h test RMSE ~318 vs Adam 286, dropped)
    # optimization
    opt: str = 'adam'          # adam | sgd  (main setting = paper's LeNet: Adam, constant lr, no BN)
    lr: float = 1e-4           # Adam lr (24 h baseline 286.1 test RMSE); smaller lrs under test
    momentum: float = 0.9      # sgd only
    weight_decay: float = 0.0
    batch: int = 32
    steps: int = 25300         # T; ~15 epochs at 6-hourly sampling and batch 32
    warmup: int = 0            # linear warmup steps
    schedule: str = 'constant'  # constant | step (x0.1 at 50%,75% of T) | cosine | final (x0.1 for last 25% of T)
    # data
    lead_hours: int = 24       # project uses 24 h lead only (5-day runs retired)
    step_hours: int = 6

    def model(self):
        return CNN(self.width, self.depth, self.kernel, self.periodic, self.act, self.residual, self.bn)

    def lr_at(self, step):
        f = 1.0
        if self.warmup and step < self.warmup:
            f = (step + 1) / self.warmup
        if self.schedule == 'step':
            f *= 0.1 ** (int(step >= 0.5 * self.steps) + int(step >= 0.75 * self.steps))
        elif self.schedule == 'cosine':
            f *= 0.5 * (1 + math.cos(math.pi * min(step, self.steps) / self.steps))
        elif self.schedule == 'final':  # settle endpoints: Adam lr x0.1 for the last 25% of T
            f *= 0.1 if step >= 0.75 * self.steps else 1.0
        elif self.schedule != 'constant':
            raise ValueError(self.schedule)
        return self.lr * f

    def optimizer(self, params):
        if self.opt == 'adam':
            return torch.optim.Adam(params, lr=self.lr, weight_decay=self.weight_decay)
        return torch.optim.SGD(params, lr=self.lr, momentum=self.momentum, weight_decay=self.weight_decay)


def set_determinism():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def init_model(cfg, init_seed, device):
    torch.manual_seed(init_seed)
    return cfg.model().to(device)


# ------------------------------------------------------------------------------------------- training
def epoch_order(n, data_seed, epoch, device):
    """Data order is the only SGD noise: a fixed permutation per (data_seed, epoch)."""
    g = torch.Generator()
    g.manual_seed(int(data_seed) * 1_000_003 + int(epoch))
    return torch.randperm(n, generator=g).to(device)


def apply_mask(model, mask):
    if mask is None:
        return
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in mask:
                p.mul_(mask[n])


def train(model, data, cfg, data_seed, start_step=0, end_step=None, opt_state=None, mask=None,
          save_at=(), log_every=0):
    """Train from global step start_step to end_step (exclusive) with data order data_seed.

    Returns (model, opt, saved) where saved[k] = {'model': state_dict, 'opt': opt state} for k in save_at
    (k == start_step is saved before any update)."""
    end_step = cfg.steps if end_step is None else end_step
    opt = cfg.optimizer(model.parameters())
    if opt_state is not None:
        # deepcopy: torch's load_state_dict reuses the given tensors, so without it every child trained from the
        # same snapshot would mutate it in place (bug found 2026-12-02; invalidated all earlier k>0 children 1-2)
        opt.load_state_dict(copy.deepcopy(opt_state))
    apply_mask(model, mask)
    model.train()
    device = next(model.parameters()).device
    n = data.train.n
    spe = n // cfg.batch  # steps per epoch (drop last partial batch)
    save_at = set(save_at)
    saved = {}
    order, order_ep = None, -1
    t0 = time.time()
    for step in range(start_step, end_step):
        if step in save_at:
            saved[step] = snapshot(model, opt)
        ep, j = divmod(step, spe)
        if ep != order_ep:
            order, order_ep = epoch_order(n, data_seed, ep, device), ep
        idx = order[j * cfg.batch:(j + 1) * cfg.batch]
        x, y = data.train.batch(idx)
        for g in opt.param_groups:
            g['lr'] = cfg.lr_at(step)
        loss = F.mse_loss(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if mask is not None:
            for nme, p in model.named_parameters():
                if nme in mask:
                    p.grad.mul_(mask[nme])
        opt.step()
        apply_mask(model, mask)
        if step % 100 == 0 and not torch.isfinite(loss):
            raise FloatingPointError(f'training diverged: loss={loss.item()} at step {step} (lr={cfg.lr_at(step)})')
        if log_every and (step + 1) % log_every == 0:
            print(f'  step {step + 1}/{end_step} loss {loss.item():.5f} ({time.time() - t0:.0f}s)', flush=True)
    if end_step in save_at:
        saved[end_step] = snapshot(model, opt)
    return model, opt, saved


def snapshot(model, opt):
    return {'model': {k: v.detach().clone() for k, v in model.state_dict().items()},
            'opt': copy.deepcopy(opt.state_dict())}


# ------------------------------------------------------------------------------------------ evaluation
@torch.no_grad()
def evaluate(model, data, split='test', bs=512):
    """Latitude-weighted RMSE in physical units (m^2/s^2), as computed_weighted_rmse in the notebook."""
    s = getattr(data, split)
    idx_all = data.train_eval_idx if split == 'train' else torch.arange(s.n, device=s.field.device)
    was_training = model.training
    model.eval()  # BatchNorm uses running statistics
    se = 0.0
    for i in range(0, len(idx_all), bs):
        x, y = s.batch(idx_all[i:i + bs])
        err = (model(x) - y) * data.std
        se += (err ** 2 * data.lat_w[None, None, :, None]).sum().item()
    model.train(was_training)
    return math.sqrt(se / (len(idx_all) * s.field.shape[-2] * s.field.shape[-1]))


@torch.no_grad()
def recompute_bn_stats(model, data, n_samples=8192, bs=256, seed=0):
    """Reset BatchNorm running stats and re-estimate them (exact average) on a fixed set of training inputs."""
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if not bns:
        return
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative moving average = exact mean over the batches seen
    g = torch.Generator()
    g.manual_seed(seed)
    idx = torch.randperm(data.train.n, generator=g)[:n_samples].to(data.train.field.device)
    was_training = model.training
    model.train()
    for i in range(0, n_samples, bs):
        model(data.train.batch(idx[i:i + bs])[0])
    model.train(was_training)
    for m in bns:
        m.momentum = 0.1


@torch.no_grad()
def interpolate(model, sd1, sd2, data, alphas=None, splits=('test', 'train')):
    """E(alpha*W1 + (1-alpha)*W2) along the linear path. Returns dict split -> array over alphas."""
    """With BatchNorm, '<split>' uses interpolated running stats and '<split>_bnre' re-estimates them at each alpha
    (on training inputs) before evaluating. Integer buffers (num_batches_tracked) are not interpolated."""
    alphas = np.linspace(0, 1, 30) if alphas is None else alphas
    m = copy.deepcopy(model)
    bn = getattr(m, 'has_bn', False)
    keys = list(splits) + ([s + '_bnre' for s in splits] if bn else [])
    out = {s: [] for s in keys}
    for a in alphas:
        m.load_state_dict({k: (a * sd1[k] + (1 - a) * sd2[k]) if sd1[k].is_floating_point() else sd1[k]
                           for k in sd1})
        for s in splits:
            out[s].append(evaluate(m, data, s))
        if bn:
            recompute_bn_stats(m, data)
            for s in splits:
                out[s + '_bnre'].append(evaluate(m, data, s))
    return {'alphas': np.asarray(alphas), **{s: np.asarray(v) for s, v in out.items()}}


def instability(curve):
    """Error-barrier height: max along path minus mean of the endpoints (Frankle et al. Sec. 2)."""
    return float(curve.max() - 0.5 * (curve[0] + curve[-1]))


# --------------------------------------------------------------------------------------------- pruning
def ones_mask(model):
    return {n: torch.ones_like(p) for n, p in model.named_parameters() if n in model.prunable}


def magnitude_prune(state_dict, mask, fraction):
    """Global magnitude pruning (open_lth sparse_global): remove `fraction` of the remaining weights."""
    remaining = torch.cat([state_dict[k][mask[k] == 1].abs().flatten() for k in mask])
    n_prune = int(math.ceil(fraction * remaining.numel()))
    thresh = torch.sort(remaining).values[n_prune]
    return {k: torch.where(state_dict[k].abs() > thresh, mask[k], torch.zeros_like(mask[k])) for k in mask}


def random_prune_layerwise(mask, seed):
    """Shuffle each layer's mask (keeps per-layer density), as open_lth randomly_prune 'layerwise'."""
    g = torch.Generator()
    g.manual_seed(seed)
    out = {}
    for k, v in mask.items():
        flat = v.flatten().cpu()
        out[k] = flat[torch.randperm(flat.numel(), generator=g)].reshape(v.shape).to(v.device)
    return out


def density(mask):
    tot = sum(v.numel() for v in mask.values())
    return float(sum(v.sum().item() for v in mask.values()) / tot)
