# Linear mode connectivity & lottery tickets for z500 forecasting

Frankle, Dziugaite, Roy & Carbin (2020) methods applied to the ECMWF-MOOC "simple forecasting" CNN
(`ex_Simple_Forecasting.ipynb`), ported to PyTorch.

Questions: (1) does the model become *stable* to SGD noise after some point in training?
(2) does stability mean the outcome lies in a linearly connected region? (3) does IMP (with rewinding)
find sparse subnetworks that train to full accuracy?

## Current setting (defaults in `lmc/core.py`)
Adam, constant learning rate, no BatchNorm, no schedule, no warmup.
24 h lead; CNN 64 ch x 6 conv layers, 5x5, ELU, periodic padding in longitude (413k params); batch 32, T = 25,300.
24 h baselines on test: persistence 602.8, climatology 820.9. Adam lr 1e-4: 286.1.
T = 25,300 is fixed by decision (still improving ~7 RMSE per 5k steps at the end; constant-lr jitter +-3-4).

Tried and dropped (24 h, final test RMSE): SGD momentum 0.9 + step decay without BN: lr 0.003 -> 339.5, lr >= 0.01 NaN;
with BN: lr 0.001 -> 329.8, lr 0.002 -> ~318, lr 0.005 NaN within 10 steps (BN raised early gradients 4-5x).

Retired: the notebook CNN at 5-day lead with constant-lr Adam (`runs/base_cnn32`, `runs/inst_cnn32`, seed 0 only).
It was no better than climatology (819 vs 820.5) and its constant-lr endpoints are noisy; kept only as an appendix
note. Its k>0 results are INVALID (optimizer-state bug below); only its k=0 rows are usable.

## Known bug (fixed 2026-12-02, 19:58)
`train()` loaded the branch-point optimizer state with `opt.load_state_dict(opt_state)`, which in torch 2.10 *reuses*
the snapshot's tensors. Child 0 therefore mutated the shared snapshot, and children 1-2 at every k>0 started from the
previous child's end-of-training Adam moments and step count. Fixed with `copy.deepcopy(opt_state)`. Affected: every
instability result at k>0 before the fix (`runs/inst_cnn32`, and the first `inst24_w64d6_adam_lr1e-4` k=25/100/500 seed-0
jobs, deleted and rerun). Not affected: k=0 (fresh optimizer), baselines, IMP (optimizer reset at rewind).

## Setup
- Data: WeatherBench 5.625° z500, 6-hourly, 1979-2018 (`data/z500_6h_5.625deg.nc`, built by `lmc/prep_data.py`).
  Train 1979-2015, valid 2016, test 2017-2018; lead time configurable (24 h used); global mean/std normalization from train.
    - Credit to Mariana Clare's simple forecasting example notebook: [link to notebook](https://github.com/ecmwf-training/ml-examples/blob/develop/ex_Simple_Forecasting.ipynb)
- Error metric: latitude-weighted RMSE in m²/s² (notebook's `computed_weighted_rmse`). Loss: MSE (normalized).
  5-day baselines on test: persistence 1033, climatology 820.5.
- SGD noise = data order (`data_seed`); initialization fixed by `init_seed`. cuDNN deterministic: identical
  seeds give bit-identical weights, so data order is the only noise source.
- Instability = max over 30 evenly spaced α of E(αW1+(1-α)W2) minus the mean of the endpoint errors.
  **Stable** if instability < 2% of the mean endpoint test RMSE.
- When branching the unpruned net at step k, the copies inherit the optimizer (Adam/momentum) state.
  For IMP rewinding the optimizer is reset at k (as in open_lth).
- IMP: global magnitude pruning of all conv weights (biases not pruned), 20%/level, rewind to W_k.
  Controls: random pruning (layerwise-shuffled mask on W_k), random reinit (IMP mask on fresh init).


## Code
| file | what |
|---|---|
| `lmc/core.py` | data, CNN, step-based training with seeded data order + masks, eval, interpolation, pruning |
| `lmc/baseline.py` | one training run with learning curve; determinism check; persistence/climatology |
| `lmc/instability.py` | Algorithm 1 from many k (Figs. 2-3) |
| `lmc/imp.py` | Algorithm 2: IMP with rewinding + instability of subnetworks + controls (Figs. 5-8) |
| `lmc/plot.py` | curves and instability-vs-k figures → `figures/` |
| `run_job.sh` | SGE GPU job wrapper: `qsub -N name run_job.sh lmc.instability --name X [--flags]` |

All `Config` fields (width, depth, periodic, opt, lr, schedule, warmup, steps, ...) are command-line flags.
Outputs go to `runs/<name>/`.

## 60-epoch setting (2026-12-02, late)

- T = 101,200 steps (60 epochs) with `--schedule final` (Adam lr x0.1 for the last 25% of T). Constant-lr plateau
  run: test RMSE 280 at 25k steps -> 243 at 101,200 (still ~-3 per 10k steps); figure
  `figures/learning_curve_base24_w64d6_adam_lr1e-4_T101200.png`. The T=25,300 results are kept only as a reference.
- k=0 is UNSTABLE at this setting: 8 of 9 pairs (init seeds 0-2) exceed the 2% threshold, mean barrier ~9.8%,
  endpoints all ~243 (`runs/inst24_w64d6_adam_lr1e-4_T101200_final`, `python -m lmc.plot_pairs <run> --k 0`).
- k sweep (k = 500, 2000, 5000, 10000, 25000) is run for **init seed 0 only** (decision 2026-12-02); not extended
  to init seeds 1-2.
- IMP rerun at this setting (rewind to k=0): `runs/imp24_w64d6_adam_lr1e-4_T101200_final`.
