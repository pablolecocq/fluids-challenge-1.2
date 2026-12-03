"""POD baseline, with the method of snapshots.

Use:
    python pod.py

It writes results/pod_<N>.json for each N of config.POD_MODES. It needs no GPU.

The idea. The training snapshots, minus their mean, are the rows of a matrix X.
POD looks for the N patterns, the modes, that capture the most energy of X. A new
snapshot is then stored as N numbers: its projection on each mode.

A mode has 4.2 million values, so 400 modes take a lot of memory. The method of
snapshots avoids building them. Each mode is a combination of the 450 training
snapshots, so everything can be computed from G, the 450 x 450 matrix of inner
products between snapshots. The fields are read in slabs of 8 planes in z to keep
the memory low.
"""
import json
import os

import numpy as np

import config
from data import load_snapshots, split
from metrics import ErrorMeter

SLAB = 8        # planes in z that are processed at once


def pod(data=None):
    os.makedirs(config.RESULTS, exist_ok=True)
    A, y, dy = data or load_snapshots()
    n_train, val_idx, sample_idx = split(A)
    n_snapshots, nz = A.shape[:2]
    mean = A[:n_train].mean(axis=0, dtype=np.float64)     # mean field of the training set

    # The snapshots that we measure: 50 from training and the 50 of validation.
    measured = np.concatenate([sample_idx, val_idx])
    groups = {'train': slice(0, len(sample_idx)), 'val': slice(len(sample_idx), None)}

    def centered(z0):
        """A slab of all the snapshots, minus the training mean. Shape (500, 8, y, x)."""
        return A[:, z0:z0 + SLAB].astype(np.float64) - mean[z0:z0 + SLAB]

    # Step 1. G[i, j] is the inner product of snapshots i and j, both centered.
    G = np.zeros((n_snapshots, n_snapshots))
    for z0 in range(0, nz, SLAB):
        F = centered(z0).reshape(n_snapshots, -1)
        G += F @ F.T

    # Step 2. Eigenvectors of the training part of G. Each eigenvalue is the energy
    # of one mode. eigh gives them in increasing order, so we reverse them.
    lam, V = np.linalg.eigh(G[:n_train, :n_train])
    lam, V = lam[::-1], V[:, ::-1]
    print(f'energy of mode 1 over mode 400: {lam[0] / lam[399]:.1f}')

    # Step 3. Mode n is a combination of the training snapshots:
    #     mode_n = sum_i V[i, n] * snapshot_i / sqrt(lam[n])
    # so the projection of a snapshot q on mode n needs only inner products:
    #     code_n = V[:, n] . G[:, q] / sqrt(lam[n])
    # and the reconstruction, sum_n code_n * mode_n, is again a combination of the
    # training snapshots, with the weights computed below.
    weights = {}
    for N in config.POD_MODES:
        code = (V[:, :N].T @ G[:n_train, measured]) / np.sqrt(lam[:N, None])   # (N, 100)
        weights[N] = (V[:, :N] / np.sqrt(lam[:N])) @ code                      # (450, 100)

    # Step 4. Reconstruct the measured snapshots, slab by slab, and add up the error.
    meters = {N: {g: ErrorMeter(dy) for g in groups} for N in config.POD_MODES}
    for z0 in range(0, nz, SLAB):
        slab_mean = mean[z0:z0 + SLAB]
        original = A[measured, z0:z0 + SLAB]                       # (100, 8, y, x)
        X = centered(z0)[:n_train].reshape(n_train, -1)            # training snapshots as rows
        for N in config.POD_MODES:
            reconstruction = (weights[N].T @ X).reshape(original.shape) + slab_mean
            for g, s in groups.items():
                meters[N][g].add(original[s], reconstruction[s], slab_mean)

    for N in config.POD_MODES:
        results = {'method': 'POD', 'code_size': N, 'ratio': A[0].size / N,
                   'val': meters[N]['val'].result(), 'train': meters[N]['train'].result(),
                   'yplus': (y * config.Y_TO_YPLUS).tolist(), 'eigenvalues': lam[:N].tolist()}
        with open(os.path.join(config.RESULTS, f'pod_{N}.json'), 'w') as f:
            json.dump(results, f, indent=1)
        v, t = results['val'], results['train']
        print(f"N = {N:3d}: RRMSE val {v['rrmse']:.4f}  train {t['rrmse']:.4f}   "
              f"turbulence val {v['turbulence']:.1%}  train {t['turbulence']:.1%}")


if __name__ == '__main__':
    pod()
