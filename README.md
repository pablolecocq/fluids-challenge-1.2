# Compression of 3D turbulent boundary layers

Final project of MMAE 506, Fluids Challenge 1.2.
Pablo Lecocq Rael, Irene Segura Cubells and Pablo Canela.

Each snapshot of the data set has 4,194,304 values. We store it with 128 or 512
numbers and reconstruct it. We compare POD with a 3D convolutional autoencoder,
and we ask one question: for the same number of stored values, does it matter how
the code is split between the three directions?

## Files

| File | What it does |
|---|---|
| `config.py` | Every fixed choice: file locations, the networks, the training protocol |
| `data.py` | Loads the data set, splits it and prepares batches |
| `model.py` | The autoencoder |
| `metrics.py` | The error metrics, shared by POD and the autoencoder |
| `train.py` | Trains one network |
| `evaluate.py` | Evaluates a trained network |
| `pod.py` | The POD baseline |
| `figures.py` | Draws the figures of the report from the results |
| `run_all.py` | POD, the networks, the extra runs and the figures, one after another |

`code_guide.tex` explains the code in detail.

## How to run

The data file `Challenge1.2_train.h5` comes from the Fluids Challenge. Set its
location in `config.py` or in the environment variable `CHALLENGE12_DATA`.

```
pip install -r requirements.txt
python pod.py                 # POD baseline, CPU only, a few minutes
python train.py 16x2x16       # train one network, several hours on a laptop GPU
python evaluate.py 16x2x16    # measure it
python figures.py             # draw the figures, a few seconds
python run_all.py             # everything
```

The names of the networks are `16x2x16`, `8x8x8`, `8x2x8`, `4x8x4` and `16x8x16`:
the size of the code along z, y and x. The results are written to `results/` as
JSON files and the figures to `figures/`.

`train.py` and `evaluate.py` take two options.

```
python train.py 16x2x16 --seed 1     # the same network with another seed
python train.py 16x2x16 --mirror     # each training snapshot is used twice: as it is and reflected in z
```

Training needs a GPU with 8 GB of memory and about 12 GB of RAM.

## Results

Validation set: the last 50 of the 500 snapshots.

| Method | Stored values | Compression ratio | RRMSE validation | RRMSE training |
|---|---|---|---|---|
| Autoencoder 16x2x16 | 512 | 8,192 | 21.1 % | 15.3 % |
| Autoencoder 8x8x8 | 512 | 8,192 | 22.6 % | 18.6 % |
| Autoencoder 8x2x8 | 128 | 32,768 | 23.3 % | 19.5 % |
| Autoencoder 4x8x4 | 128 | 32,768 | 23.9 % | 20.1 % |
| POD, 400 modes | 400 | 10,486 | 26.5 % | 6.5 % |
| POD, 100 modes | 100 | 41,943 | 28.3 % | 22.5 % |

Extra runs.

| Run | Stored values | Compression ratio | RRMSE validation | RRMSE training |
|---|---|---|---|---|
| Autoencoder 16x8x16 | 2,048 | 2,048 | 18.8 % | 15.7 % |
| Autoencoder 16x2x16, seed 1 | 512 | 8,192 | 20.7 % | 16.0 % |
| Autoencoder 8x8x8, seed 1 | 512 | 8,192 | 23.7 % | 24.0 % |
| Autoencoder 16x2x16, mirror in z | 512 | 8,192 | 22.0 % | 17.2 % |
