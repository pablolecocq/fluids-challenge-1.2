"""Loading the data set and preparing batches for the network."""
import time

import h5py
import numpy as np
import torch

import config


def load_snapshots():
    """Read the 500 snapshots into memory.

    Returns
        A  : the snapshots, shape (snapshot, z, y, x) = (500, 256, 64, 256), float32
        y  : the 64 heights of the grid
        dy : the weight of each height in the error metric
    """
    t0 = time.time()
    with h5py.File(config.DATA_FILE, 'r') as f:
        U = f['/U']                                   # stored as float64
        A = np.empty(U.shape, dtype=np.float32)       # 8.4 GB instead of 16.8 GB
        for i in range(U.shape[0]):                   # one by one, to save memory
            A[i] = U[i]
        y = np.asarray(f['/y']).ravel().astype(np.float64)
    # The grid is finer near the wall, so each height counts in proportion to its
    # spacing. Same rule as the official evaluation script: forward differences,
    # with the last one repeated.
    dy = np.diff(y)
    dy = np.concatenate([dy, dy[-1:]])
    print(f'data loaded in {time.time() - t0:.0f} s, shape {A.shape}')
    return A, y, dy


def load_snapshot(k):
    """Read only snapshot k, shape (z, y, x). For a figure that needs a single field."""
    with h5py.File(config.DATA_FILE, 'r') as f:
        return np.asarray(f['/U'][k], dtype=np.float32)


def load_grid():
    """The coordinates x, y, z of the grid. Only the figures need them."""
    with h5py.File(config.DATA_FILE, 'r') as f:
        return [np.asarray(f[k]).ravel() for k in ('/x', '/y', '/z')]


def split(A):
    """How the 500 snapshots are divided.

    Returns
        n_train    : the training set is the first n_train snapshots, A[:n_train]
        val_idx    : indices of the validation set, the last 50
        sample_idx : 50 training snapshots spread over the whole training set. They
                     are used to measure the training error without using all 450.
    """
    n_train = A.shape[0] - config.N_VAL
    val_idx = np.arange(n_train, A.shape[0])
    sample_idx = np.linspace(0, n_train - 1, config.N_TRAIN_SAMPLE).astype(int)
    return n_train, val_idx, sample_idx


def to_network(A, idx, xmin, xmax, device='cuda'):
    """Take the snapshots idx, move them to the GPU and scale them to [0, 1].

    The result has shape (batch, 1, z, y, x): the 1 is the single input channel.
    """
    x = torch.from_numpy(A[idx]).unsqueeze(1).to(device, non_blocking=True)
    return (x - xmin) / (xmax - xmin)
