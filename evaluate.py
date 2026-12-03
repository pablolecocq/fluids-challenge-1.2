"""Evaluation of a trained network: errors, timings and planes for the figures.

Use:
    python evaluate.py              every network of config.NETWORKS
    python evaluate.py 16x2x16      only this one
    python evaluate.py 16x2x16 --seed 1     its repetition with another seed
    python evaluate.py 16x2x16 --mirror     the run trained with the mirror in z

It reads checkpoints/ae_<name>_best.pt and writes results/ae_<name>.json and
results/planes_<name>.npz. From checkpoints/ae_<name>.pt it takes only the
training history.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

import config
from data import load_snapshots, split, to_network
from metrics import ErrorMeter
from model import Autoencoder, code_shape, parse_pool


@torch.no_grad()
def reconstruct(model, A, idx, xmin, xmax):
    """Compress and reconstruct the snapshots idx. The result is in physical units."""
    # autocast runs the network in 16-bit precision: half the memory, and faster.
    with torch.autocast('cuda', dtype=torch.bfloat16):
        r = model(to_network(A, idx, xmin, xmax))
    r = r.float().squeeze(1).cpu().numpy().astype(np.float64)
    return r * (xmax - xmin) + xmin                   # undo the scaling to [0, 1]


def measure(model, A, idx, xmin, xmax, mean, dy):
    """Error metrics of the model over the snapshots idx. The model must be in eval mode."""
    meter = ErrorMeter(dy)
    for s in range(0, len(idx), config.MICRO_BATCH):
        batch = idx[s:s + config.MICRO_BATCH]
        r = reconstruct(model, A, batch, xmin, xmax)
        for i, k in enumerate(batch):
            meter.add(A[k], r[i], mean)
    return meter.result()


@torch.no_grad()
def recalibrate_batchnorm(model, A, n_train, xmin, xmax):
    """Recompute the statistics of the batch normalization over the training set.

    During training each batch-norm layer keeps a moving average of the mean and
    the variance of its inputs. The MATLAB baseline replaces it, when training
    ends, with the average over the whole training set. We do the same.
    """
    for m in model.modules():
        if isinstance(m, nn.BatchNorm3d):
            m.reset_running_stats()
            m.momentum = None                         # plain average, not a moving one
    model.train()                                     # in train mode the layers update their statistics
    for s in range(0, n_train, config.MICRO_BATCH):
        idx = np.arange(s, min(s + config.MICRO_BATCH, n_train))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            model(to_network(A, idx, xmin, xmax))
    model.eval()


@torch.no_grad()
def time_codec(model, A, val_idx, xmin, xmax):
    """Seconds to compress and to reconstruct the validation set, as two separate times."""
    x = to_network(A, val_idx[:config.MICRO_BATCH], xmin, xmax)
    for _ in range(2):                                # warm-up: the first calls are slower
        with torch.autocast('cuda', dtype=torch.bfloat16):
            model.decode(model.encode(x))
    t_compress = t_decompress = 0.0
    for s in range(0, len(val_idx), config.MICRO_BATCH):
        x = to_network(A, val_idx[s:s + config.MICRO_BATCH], xmin, xmax)
        torch.cuda.synchronize()                      # wait for the GPU before reading the clock
        t0 = time.time()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            code = model.encode(x)
        torch.cuda.synchronize()
        t1 = time.time()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            model.decode(code)
        torch.cuda.synchronize()
        t_compress += t1 - t0
        t_decompress += time.time() - t1
    return t_compress, t_decompress


def save_planes(model, A, y, k, xmin, xmax, file):
    """Save two planes of snapshot k, original and reconstructed, for the figures:
    the plane xz at the height closest to y+ = 10 and the plane xy at the middle z."""
    j = int(np.argmin(np.abs(y * config.Y_TO_YPLUS - 10)))
    mid = A.shape[1] // 2
    r = reconstruct(model, A, [k], xmin, xmax)[0]
    np.savez(file, snapshot=k, yplus=y[j] * config.Y_TO_YPLUS,
             original_xz=A[k][:, j], reconstruction_xz=r[:, j],
             original_xy=A[k][mid], reconstruction_xy=r[mid])


def evaluate(name, data=None, seed=config.SEED, mirror=False):
    device = 'cuda'
    os.makedirs(config.RESULTS, exist_ok=True)
    A, y, dy = data or load_snapshots()
    n_train, val_idx, sample_idx = split(A)

    # The mirror changes only the training. Here it only selects the files of that
    # run: every error is measured on snapshots that are not reflected.
    run = config.run_name(name, seed, mirror)
    file = config.checkpoint_file(name, best=True, seed=seed, mirror=mirror)
    ck = torch.load(file, map_location=device, weights_only=False)
    print(f'evaluating {file}, epoch {ck["epoch"]}')
    xmin, xmax = ck['xmin'], ck['xmax']
    pool = parse_pool(config.NETWORKS[name])
    model = Autoencoder(pool).to(device)
    model.load_state_dict(ck['model'])
    recalibrate_batchnorm(model, A, n_train, xmin, xmax)

    # The best checkpoint keeps the history only up to its own epoch. The complete
    # history, with the epochs trained after the best one, is in the last checkpoint.
    log = torch.load(config.checkpoint_file(name, seed=seed, mirror=mirror), map_location='cpu',
                     weights_only=False)['log']

    mean = A[:n_train].mean(axis=0, dtype=np.float64)     # mean field of the training set
    code_size = int(np.prod(code_shape(pool)))
    t_compress, t_decompress = time_codec(model, A, val_idx, xmin, xmax)
    results = {
        'network': name,
        'seed': seed,
        'mirror': mirror,
        'pool': config.NETWORKS[name],
        'code_size': code_size,
        'ratio': A[0].size / code_size,
        'best_epoch': ck['epoch'],
        'val': measure(model, A, val_idx, xmin, xmax, mean, dy),
        'train': measure(model, A, sample_idx, xmin, xmax, mean, dy),
        'compress_time_s': t_compress,
        'decompress_time_s': t_decompress,
        'yplus': (y * config.Y_TO_YPLUS).tolist(),
        'log': log,
    }
    with open(os.path.join(config.RESULTS, f'ae_{run}.json'), 'w') as f:
        json.dump(results, f, indent=1)
    save_planes(model, A, y, int(val_idx[0]), xmin, xmax,
                os.path.join(config.RESULTS, f'planes_{run}.npz'))

    v, t = results['val'], results['train']
    print(f"{run}: code {code_size}, ratio {results['ratio']:,.0f}, epoch {ck['epoch']}")
    print(f"  RRMSE       val {v['rrmse']:.4f}   train {t['rrmse']:.4f}")
    print(f"  turbulence  val {v['turbulence']:.1%}   train {t['turbulence']:.1%}")
    print(f"  time for {len(val_idx)} snapshots: compress {t_compress:.3f} s, "
          f"reconstruct {t_decompress:.3f} s")
    return results


if __name__ == '__main__':
    args = sys.argv[1:]
    seed = config.read_seed(args)
    mirror = config.read_mirror(args)
    names = args or list(config.NETWORKS)
    data = load_snapshots()
    for name in names:
        evaluate(name, data, seed, mirror)
