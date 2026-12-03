"""Everything, from the data to the figures: POD, the networks and the extra runs.

Use:
    python run_all.py

The networks are trained and evaluated one after another. It takes many hours on
a laptop GPU. A network that is already trained is not trained again.
"""
import config
from data import load_snapshots
from evaluate import evaluate
from figures import all_figures
from pod import pod
from train import train

if __name__ == '__main__':
    data = load_snapshots()               # loaded once and shared by every step
    pod(data)
    for name in config.NETWORKS:
        print(f'===== {name} =====', flush=True)
        train(name, data)
        evaluate(name, data)
    # The extra runs: two repetitions with another seed and one run with the mirror in z.
    for name, seed, mirror in (('16x2x16', 1, False), ('8x8x8', 1, False), ('16x2x16', 0, True)):
        print(f'===== {config.run_name(name, seed, mirror)} =====', flush=True)
        train(name, data, seed=seed, mirror=mirror)
        evaluate(name, data, seed=seed, mirror=mirror)
    all_figures()
