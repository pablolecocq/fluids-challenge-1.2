"""Training of one network.

Use:
    python train.py 16x2x16
    python train.py 16x2x16 --seed 1      the same network with another seed
    python train.py 16x2x16 --mirror      with the training set doubled by a mirror in z

The name is one of the keys of config.NETWORKS. The training stops by itself after
PATIENCE epochs without a better validation error. If it is interrupted, run the
same command again: it continues from the last finished epoch.

It writes checkpoints/ae_<name>.pt and checkpoints/ae_<name>_best.pt. A run with
another seed or with the mirror adds it to the name: ae_16x2x16_seed1.pt,
ae_16x2x16_mirror.pt.
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

import config
from data import load_snapshots, split, to_network
from evaluate import measure
from model import Autoencoder, parse_pool


def make_optimizer(model):
    """Adam with L2 regularization, set up as in the MATLAB baseline: the L2 term
    acts on the convolution weights and on the batch-norm parameters, but not on
    the convolution biases."""
    with_l2, without_l2 = [], []
    for m in model.modules():
        if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
            with_l2.append(m.weight)
            without_l2.append(m.bias)
        elif isinstance(m, nn.BatchNorm3d):
            with_l2 += [m.weight, m.bias]
    return torch.optim.Adam([{'params': with_l2, 'weight_decay': config.L2},
                             {'params': without_l2, 'weight_decay': 0.0}],
                            lr=config.LEARNING_RATE)


def loss_function(prediction, target):
    """Half of the squared error, added over the grid points of each snapshot and
    averaged over the snapshots. It is the regression loss of MATLAB."""
    return 0.5 * ((prediction.float() - target) ** 2).sum(dim=(1, 2, 3, 4)).mean()


def train(name, data=None, max_epochs=config.MAX_EPOCHS, seed=config.SEED, mirror=False):
    device = 'cuda'
    torch.backends.cudnn.benchmark = True             # let cuDNN pick its fastest algorithm
    torch.manual_seed(seed)                           # fixes the initial weights
    rng = np.random.default_rng(seed)                 # fixes the order of the snapshots
    os.makedirs(config.CHECKPOINTS, exist_ok=True)
    last_file = config.checkpoint_file(name, seed=seed, mirror=mirror)
    best_file = config.checkpoint_file(name, best=True, seed=seed, mirror=mirror)

    A, y, dy = data or load_snapshots()
    n_train, val_idx, _ = split(A)
    # Everything the network needs from the data comes from the training set only.
    xmin, xmax = float(A[:n_train].min()), float(A[:n_train].max())
    mean = A[:n_train].mean(axis=0, dtype=np.float64)
    print(f'{name}: scaling with min {xmin:.4f} and max {xmax:.4f}')

    model = Autoencoder(parse_pool(config.NETWORKS[name])).to(device)
    optimizer = make_optimizer(model)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, config.LR_HALVING_EPOCHS, gamma=0.5)

    # Continue a previous run if there is one.
    epoch, log = 0, []
    if os.path.exists(last_file):
        ck = torch.load(last_file, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['opt'])
        scheduler.load_state_dict(ck['sched'])
        epoch, log = ck['epoch'], ck['log']
        rng = np.random.default_rng(seed + epoch)
        print(f'continuing from epoch {epoch}')
        del ck

    # The best validation error so far and its epoch.
    best_epoch, best_error = 0, float('inf')
    for entry in log:
        if entry.get('rrmse_val', float('inf')) < best_error:
            best_epoch, best_error = entry['epoch'], entry['rrmse_val']

    # A batch of 12 snapshots does not fit in 8 GB of GPU memory. Each batch goes
    # through the network as 3 micro-batches of 4. The gradients of the three add
    # up, and the weights are updated once per batch, so the update is the same as
    # with a real batch of 12.
    micro = config.MICRO_BATCH
    steps = config.BATCH // micro
    # With the mirror, every epoch uses each training snapshot twice: once as it is
    # and once reflected in z. Sample i is snapshot i. Sample n_train + i is
    # snapshot i reflected. The validation set is never reflected.
    n_samples = 2 * n_train if mirror else n_train
    n_batches = n_samples // config.BATCH             # the incomplete last batch is dropped
    model.train()
    while epoch < max_epochs and epoch - best_epoch < config.PATIENCE:
        t0 = time.time()
        order = rng.permutation(n_samples)            # new random order in every epoch
        total = 0.0
        for b in range(n_batches):
            batch = order[b * config.BATCH:(b + 1) * config.BATCH]
            for k in range(steps):
                idx = np.sort(batch[k * micro:(k + 1) * micro])
                x = to_network(A, idx % n_train, xmin, xmax)
                if mirror:
                    reflected = torch.from_numpy(idx >= n_train).to(device)
                    # Axis 2 of (batch, 1, z, y, x) is z. The values of u keep their sign.
                    x[reflected] = x[reflected].flip(2)
                with torch.autocast('cuda', dtype=torch.bfloat16):   # 16-bit precision, to fit in memory
                    loss = loss_function(model(x), x) / steps       # the target is the input itself
                loss.backward()                       # adds the gradient of this micro-batch
                total += loss.item()
            optimizer.step()                          # one update with the gradient of the 12
            optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        epoch += 1

        entry = {'epoch': epoch, 'loss': total / n_batches,
                 'lr': optimizer.param_groups[0]['lr'], 's': time.time() - t0}
        if epoch % config.EVAL_EVERY == 0 or epoch == max_epochs:
            model.eval()
            entry['rrmse_val'] = measure(model, A, val_idx, xmin, xmax, mean, dy)['rrmse']
            model.train()
        log.append(entry)

        # Save the last epoch, to be able to continue, and the best one, to evaluate.
        state = {'model': model.state_dict(), 'epoch': epoch, 'log': log,
                 'xmin': xmin, 'xmax': xmax}
        torch.save({**state, 'opt': optimizer.state_dict(), 'sched': scheduler.state_dict()},
                   last_file)
        text = f"epoch {epoch:4d}  loss {entry['loss']:10.2f}  {entry['s']:4.0f} s"
        if 'rrmse_val' in entry:
            text += f"  RRMSE val {entry['rrmse_val']:.4f}"
            if entry['rrmse_val'] < best_error:
                best_epoch, best_error = epoch, entry['rrmse_val']
                torch.save(state, best_file)
                text += '  (best so far, saved)'
        print(text, flush=True)

    print(f'{config.run_name(name, seed, mirror)}: finished at epoch {epoch}. '
          f'Best validation RRMSE {best_error:.4f} at epoch {best_epoch}.')


if __name__ == '__main__':
    args = sys.argv[1:]
    seed = config.read_seed(args)
    mirror = config.read_mirror(args)
    if len(args) != 1 or args[0] not in config.NETWORKS:
        sys.exit('use: python train.py <name> [--seed N] [--mirror], with a name from '
                 + ', '.join(config.NETWORKS))
    train(args[0], seed=seed, mirror=mirror)
