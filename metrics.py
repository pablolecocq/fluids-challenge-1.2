"""The error metrics. POD and the autoencoder are both measured with this file."""
import numpy as np


class ErrorMeter:
    """Adds up the error over many snapshots and gives the final metrics.

    Use: create one meter, call add() for each snapshot, then call result().

    The arrays given to add() must end in (..., y, x): the height y is always the
    axis before the last one. This works for a full snapshot (z, y, x) and also
    for a piece of several snapshots (snapshot, z, y, x).
    """

    def __init__(self, dy):
        self.w = dy[:, None]                # weight of each height, shaped to match (..., y, x)
        self.error = 0.0                    # sum of w * (reconstruction - original)^2
        self.field = 0.0                    # sum of w * original^2
        self.fluct = 0.0                    # sum of w * (original - mean)^2
        self.error_y = np.zeros(len(dy))    # the same two sums, separated by height
        self.fluct_y = np.zeros(len(dy))

    def add(self, q, q_rec, mean):
        """q: original. q_rec: reconstruction. mean: mean of the training set."""
        q = q.astype(np.float64)
        e2 = (q_rec - q) ** 2
        f2 = (q - mean) ** 2
        self.error += float((self.w * e2).sum())
        self.field += float((self.w * q ** 2).sum())
        self.fluct += float((self.w * f2).sum())
        not_y = tuple(i for i in range(q.ndim) if i != q.ndim - 2)   # every axis except y
        self.error_y += e2.sum(axis=not_y)
        self.fluct_y += f2.sum(axis=not_y)

    def result(self):
        return {
            # Official metric: the denominator is the full field, with its mean.
            'rrmse': float(np.sqrt(self.error / self.field)),
            # Fraction of the energy of the fluctuations that is recovered.
            # A method that returns only the mean field gives 0.
            'turbulence': float(1 - self.error / self.fluct),
            'turbulence_by_height': (1 - self.error_y / np.maximum(self.fluct_y, 1e-30)).tolist(),
        }
