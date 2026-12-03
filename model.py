"""The 3D convolutional autoencoder.

It follows the baseline network of the challenge, with three changes:
  * the pooling of each block can be different in each direction,
  * there are six blocks instead of five,
  * there is no ReLU on the code. With it, the code started almost all negative,
    the ReLU set it to zero and the network did not train.
"""
import torch.nn as nn

import config


def parse_pool(text):
    """'222,212' -> [(2, 2, 2), (2, 1, 2)]: the pooling of each block along (z, y, x)."""
    return [tuple(int(c) for c in block) for block in text.split(',')]


def code_shape(pool, grid=(256, 64, 256)):
    """Size of the code along (z, y, x) for a grid of 256 x 64 x 256 points."""
    shape = list(grid)
    for block in pool:
        shape = [n // p for n, p in zip(shape, block)]
    return tuple(shape)


class Autoencoder(nn.Module):
    def __init__(self, pool, filters=config.FILTERS):
        super().__init__()
        if len(pool) != len(filters):
            raise ValueError(f'{len(filters)} pooling blocks are needed, got {len(pool)}')

        # Encoder. Each block: convolution, batch normalization, ReLU, average pooling.
        layers, c = [], 1
        for f, p in zip(filters, pool):
            layers += [nn.Conv3d(c, f, 3, padding=1), nn.BatchNorm3d(f), nn.ReLU(inplace=True),
                       nn.AvgPool3d(p, p)]
            c = f
        layers.append(nn.Conv3d(c, 1, 3, padding=1))      # the code: one channel, no activation
        self.encoder = nn.Sequential(*layers)

        # Decoder: the mirror of the encoder. Each block: a transposed convolution
        # that undoes the pooling, then a normal convolution.
        layers, c = [], 1
        for f, p in zip(filters[::-1], pool[::-1]):
            # Kernel 4 with stride 2 doubles the size. Kernel 3 with stride 1 keeps it.
            kernel = tuple(4 if s == 2 else 3 for s in p)
            layers += [nn.ConvTranspose3d(c, f, kernel, stride=p, padding=1), nn.BatchNorm3d(f),
                       nn.ReLU(inplace=True),
                       nn.Conv3d(f, f, 3, padding=1), nn.BatchNorm3d(f), nn.ReLU(inplace=True)]
            c = f
        layers.append(nn.Conv3d(c, 1, 3, padding=1))      # back to one channel, no activation
        self.decoder = nn.Sequential(*layers)

        # The baseline is written in MATLAB, which starts with Glorot weights and
        # zero biases. PyTorch uses another rule, so we set these by hand.
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, code):
        return self.decoder(code)

    def forward(self, x):
        return self.decode(self.encode(x))
