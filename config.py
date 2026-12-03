"""Every fixed choice of the project, in one place.

The other files import their numbers from here. To change the protocol or to add a
network, this is the only file to edit.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------- files
# The data file of the challenge (16.8 GB). It is not copied into this folder.
# To use another location, set the environment variable CHALLENGE12_DATA.
DATA_FILE = os.environ.get(
    'CHALLENGE12_DATA',
    os.path.join(HERE, '..', 'project', 'DATA', 'Challenge1.2_train.h5'))

CHECKPOINTS = os.path.join(HERE, 'checkpoints')   # trained networks
RESULTS = os.path.join(HERE, 'results')           # error metrics, as JSON files
FIGURES = os.path.join(HERE, 'figures')           # figures of the report

# ---------------------------------------------------------------------- data
N_VAL = 50              # the last 50 snapshots are the validation set
N_TRAIN_SAMPLE = 50     # training snapshots used to measure the training error
Y_TO_YPLUS = 18133.0    # wall units per unit of y: Re_tau / delta99 at the box

# ---------------------------------------------------------------------- network
# Filters of the six encoder blocks. The decoder uses them in reverse order.
FILTERS = [16, 32, 64, 128, 128, 256]

# The four networks of the report. The key is the size of the code along z, y
# and x. The value is the pooling of each of the six blocks along (z, y, x):
# 2 halves that direction, 1 leaves it as it is.
NETWORKS = {
    '16x2x16': '222,222,222,222,121,111',   # 512 values, 2 points in y
    '8x8x8':   '222,222,222,212,212,111',   # 512 values, 8 points in y
    '8x2x8':   '222,222,222,222,222,111',   # 128 values, 2 points in y
    '4x8x4':   '222,222,222,212,212,212',   # 128 values, 8 points in y
    # Extra network: the best one with more points in y and the same x and z.
    '16x8x16': '222,222,222,212,111,111',   # 2048 values, 8 points in y
}

# ---------------------------------------------------------------------- training
SEED = 0
BATCH = 12              # batch size of the challenge baseline
MICRO_BATCH = 4         # snapshots that go through the GPU at once (8 GB of memory)
LEARNING_RATE = 1e-3
LR_HALVING_EPOCHS = 100     # the learning rate is halved every 100 epochs
L2 = 1e-4               # weight of the L2 regularization
MAX_EPOCHS = 650
EVAL_EVERY = 10         # the validation error is measured every 10 epochs
PATIENCE = 50           # stop after 50 epochs without a better validation error

# ---------------------------------------------------------------------- POD
POD_MODES = [50, 100, 200, 400]


def run_name(name, seed=SEED, mirror=False):
    """Name of one training run. A run with the usual seed and without the mirror
    has the name of its network. The other runs add what changes: '16x2x16_seed1'
    or '16x2x16_mirror'."""
    return name + ('_mirror' if mirror else '') + ('' if seed == SEED else f'_seed{seed}')


def checkpoint_file(name, best=False, seed=SEED, mirror=False):
    """File of a trained network. Each run has two files:
    ae_<run>.pt       the last epoch, with everything needed to continue training
    ae_<run>_best.pt  the epoch with the best validation error, the one we evaluate
    """
    return os.path.join(CHECKPOINTS,
                        f'ae_{run_name(name, seed, mirror)}' + ('_best' if best else '') + '.pt')


def read_seed(args):
    """Take '--seed N' out of a list of command-line arguments and return N.
    Without it, the seed is the usual one."""
    seed = SEED
    if '--seed' in args:
        i = args.index('--seed')
        seed = int(args[i + 1])
        del args[i:i + 2]
    return seed


def read_mirror(args):
    """Take '--mirror' out of a list of command-line arguments. True if it was there."""
    mirror = '--mirror' in args
    if mirror:
        args.remove('--mirror')
    return mirror
