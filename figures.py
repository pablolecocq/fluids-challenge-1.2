"""The figures of the report.

Use:
    python figures.py

It reads the files of results/ and writes every figure to figures/, as PDF for the
report and as PNG for the slides. It does not train or evaluate anything, so it
takes a few seconds. Run pod.py and evaluate.py first. Only the figure of the
mirror reads the data file, to take one snapshot.
"""
import json
import os

import matplotlib
matplotlib.use('Agg')                       # draw to files, without opening windows
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

import config
from data import load_grid, load_snapshot
from model import parse_pool

# ---------------------------------------------------------------------- style
# One style per network, the same in every figure.
# The colour says how many points the code has in y: blue is 2, orange is 8.
# The line says how many values the code stores: solid is 512, dashed is 128.
BLUE, ORANGE, GREY = '#2a78d6', '#eb6834', '#52514e'
STYLE = {
    '16x2x16': dict(color=BLUE, linestyle='-', marker='o'),
    '8x2x8':   dict(color=BLUE, linestyle='--', marker='o'),
    '8x8x8':   dict(color=ORANGE, linestyle='-', marker='s'),
    '4x8x4':   dict(color=ORANGE, linestyle='--', marker='s'),
}
POD_STYLE = dict(color=GREY, linestyle=':', marker='^')

# Colours of the velocity planes: one hue, from light (slow) to dark (fast).
FIELD_COLOURS = LinearSegmentedColormap.from_list(
    'field', ['#ffffff', '#cde2fb', '#6da7ec', '#2a78d6', '#104281', '#0b2a55'])

WIDTH = 6.3                                 # inches: the text width of the report

plt.rcParams.update({
    'font.size': 9,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.edgecolor': '#898781',
    'axes.grid': True,
    'grid.color': '#e1e0d9',
    'grid.linewidth': 0.6,
    'xtick.color': '#52514e',
    'ytick.color': '#52514e',
    'lines.linewidth': 1.8,
    'lines.markersize': 5,
    'legend.frameon': False,
})


# ---------------------------------------------------------------------- helpers
def label(name):
    """'16x2x16' written with multiplication signs."""
    return name.replace('x', '×')


def load_json(name):
    with open(os.path.join(config.RESULTS, name + '.json')) as f:
        return json.load(f)


def load_planes(name):
    return np.load(os.path.join(config.RESULTS, f'planes_{name}.npz'))


def wall_units():
    """The grid in wall units: x+ measured from the start of the box, y+ and z+."""
    x, y, z = load_grid()
    return (x - x[0]) * config.Y_TO_YPLUS, y * config.Y_TO_YPLUS, z * config.Y_TO_YPLUS


def draw_plane(ax, a, b, plane, vmin, vmax):
    """Draw one plane with its coordinates a (horizontal) and b (vertical)."""
    ax.grid(False)
    return ax.pcolormesh(a, b, plane, cmap=FIELD_COLOURS, vmin=vmin, vmax=vmax,
                         shading='nearest', rasterized=True)


def save(fig, name):
    os.makedirs(config.FIGURES, exist_ok=True)
    fig.savefig(os.path.join(config.FIGURES, name + '.pdf'), dpi=300)
    fig.savefig(os.path.join(config.FIGURES, name + '.png'), dpi=200)
    plt.close(fig)
    print('saved', name)


# ---------------------------------------------------------------------- figures
def figure_data():
    """One snapshot of the data: a plane xy and a plane xz near the wall."""
    xp, yp, zp = wall_units()
    p = load_planes(list(config.NETWORKS)[0])           # the original is the same in every file
    xy, xz = p['original_xy'], p['original_xz']
    vmin, vmax = min(xy.min(), xz.min()), max(xy.max(), xz.max())

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(WIDTH, 5.7), layout='constrained',
                                      height_ratios=[1, 3.3], sharex=True)
    draw_plane(top, xp, yp, xy, vmin, vmax)
    top.axhline(float(p['yplus']), color='black', linewidth=0.8, linestyle='--')
    top.set_ylabel('$y^+$')
    top.set_title('Plane $xy$ at the middle of $z$. The $y$ axis is stretched.',
                  fontsize=9, loc='left')

    mesh = draw_plane(bottom, xp, zp, xz, vmin, vmax)
    bottom.axhline(zp[len(zp) // 2], color='black', linewidth=0.8, linestyle='--')
    bottom.set_aspect('equal')
    bottom.set_xlabel('$x^+$')
    bottom.set_ylabel('$z^+$')
    bottom.set_title(f'Plane $xz$ at $y^+ = {float(p["yplus"]):.0f}$', fontsize=9, loc='left')

    fig.colorbar(mesh, ax=[top, bottom], label='$u$', shrink=0.6, pad=0.02)
    save(fig, 'fig_data')


def figure_ratio():
    """Validation error against compression ratio: POD and the four networks."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.4), layout='constrained')

    pod = [load_json(f'pod_{n}') for n in config.POD_MODES]
    ax.plot([r['ratio'] for r in pod], [100 * r['val']['rrmse'] for r in pod],
            label='POD', **POD_STYLE)
    for r in pod:
        ax.annotate(f"{r['code_size']} modes", (r['ratio'], 100 * r['val']['rrmse']),
                    xytext=(0, 7), textcoords='offset points', ha='center', fontsize=8)

    # One line for each shape of the code: it joins the network with 512 values
    # and the network with 128 values.
    for names, text in ((('16x2x16', '8x2x8'), 'Autoencoder, 2 points in $y$'),
                        (('8x8x8', '4x8x4'), 'Autoencoder, 8 points in $y$')):
        results = [load_json(f'ae_{n}') for n in names]
        style = dict(STYLE[names[0]], linestyle='-')
        ax.plot([r['ratio'] for r in results], [100 * r['val']['rrmse'] for r in results],
                label=text, **style)
        above = names[0] == '8x8x8'                     # orange labels above, blue below
        for n, r in zip(names, results):
            ax.annotate(label(n), (r['ratio'], 100 * r['val']['rrmse']),
                        xytext=(0, 7 if above else -13), textcoords='offset points',
                        ha='center', fontsize=8)

    ax.set_xscale('log')
    ax.set_xlim(6500, 110000)
    ax.set_xticks([8192, 16384, 32768, 65536])
    ax.set_xticklabels(['8,192', '16,384', '32,768', '65,536'])
    ax.minorticks_off()
    ax.set_ylim(20, 30.5)
    ax.set_xlabel('Compression ratio')
    ax.set_ylabel('RRMSE on validation (%)')
    ax.legend(loc='lower right')
    save(fig, 'fig_ratio')


def figure_heights():
    """Reconstructed turbulence at each height: the four networks and POD."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.4), layout='constrained')

    def draw(result, text, style):
        yplus = np.array(result['yplus'])[1:]           # the first point is the wall: no turbulence there
        T = 100 * np.array(result['val']['turbulence_by_height'])[1:]
        ax.plot(yplus, T, label=text, **dict(style, marker=None))

    for name in STYLE:                                  # the four networks of the comparison
        draw(load_json(f'ae_{name}'), label(name), STYLE[name])
    n = config.POD_MODES[-1]
    draw(load_json(f'pod_{n}'), f'POD, {n} modes', POD_STYLE)

    ax.set_xscale('log')
    ax.set_xticks([1, 2, 5, 10, 20, 50])
    ax.set_xticklabels(['1', '2', '5', '10', '20', '50'])
    ax.minorticks_off()
    ax.set_ylim(0, 80)
    ax.set_xlabel('$y^+$')
    ax.set_ylabel('Reconstructed turbulence $T$ (%)')
    ax.legend(loc='lower right', ncols=2)
    save(fig, 'fig_heights')


def figure_reconstruction(names=('16x2x16', '8x8x8')):
    """One validation snapshot near the wall: the original and two reconstructions."""
    xp, _, zp = wall_units()
    planes = [load_planes(n) for n in names]
    original = planes[0]['original_xz']
    vmin, vmax = original.min(), original.max()

    fig, axes = plt.subplots(1, 1 + len(names), figsize=(WIDTH, 1.8), layout='constrained',
                             sharex=True, sharey=True)
    mesh = draw_plane(axes[0], xp, zp, original, vmin, vmax)
    axes[0].set_title('Original', fontsize=9)
    for ax, name, p in zip(axes[1:], names, planes):
        draw_plane(ax, xp, zp, p['reconstruction_xz'], vmin, vmax)
        ax.set_title(label(name), fontsize=9)
    for ax in axes:
        ax.set_aspect('equal')
        ax.set_xlabel('$x^+$')
    axes[0].set_ylabel('$z^+$')
    fig.colorbar(mesh, ax=axes, label='$u$', shrink=0.62, pad=0.02)
    save(fig, 'fig_reconstruction')


def figure_training(names=('16x2x16', '8x8x8')):
    """Training loss and validation error during training.

    They are two different quantities, so each one has its own panel. The vertical
    line marks the epoch with the best validation error, the one we keep.
    """
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(WIDTH, 4.4), layout='constrained',
                                      sharex=True)
    for name in names:
        r = load_json(f'ae_{name}')
        style = dict(STYLE[name], marker=None)
        log = r['log']
        top.plot([e['epoch'] for e in log], [e['loss'] for e in log],
                 label=label(name), **style)
        measured = [e for e in log if 'rrmse_val' in e]     # validation is measured every 10 epochs
        bottom.plot([e['epoch'] for e in measured], [100 * e['rrmse_val'] for e in measured],
                    label=label(name), **style)
        for ax in (top, bottom):
            ax.axvline(r['best_epoch'], color=style['color'], linewidth=0.8, linestyle=':')

    top.set_yscale('log')
    top.set_ylabel('Training loss')
    top.legend(loc='upper right')
    bottom.set_ylim(20, 32)
    bottom.set_xlim(0, None)
    bottom.set_xlabel('Epoch')
    bottom.set_ylabel('RRMSE on validation (%)')
    save(fig, 'fig_training')


def figure_mirror(k=0):
    """One plane yz of snapshot k and the same plane after the reflection in z.

    The reflection reverses the order of the points along z. The values of u keep
    their sign: a reflection in z changes the sign of w only.
    """
    _, yp, zp = wall_units()
    field = load_snapshot(k)                            # shape (z, y, x)
    mirrored = field[::-1]                              # the reflection: reverse the z axis
    i = field.shape[2] // 2                             # the plane at the middle of x
    planes = [field[:, :, i].T, mirrored[:, :, i].T]    # as (y, z), to draw z across
    vmin, vmax = planes[0].min(), planes[0].max()

    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 3.4), layout='constrained',
                             sharex=True, sharey=True)
    for ax, plane, title in zip(axes, planes, ('Original', 'Reflected in $z$')):
        mesh = draw_plane(ax, zp, yp, plane, vmin, vmax)
        ax.axvline((zp[0] + zp[-1]) / 2, color='black', linewidth=0.8, linestyle='--')
        ax.set_ylabel('$y^+$')
        ax.set_title(title, fontsize=9, loc='left')
    axes[1].set_xlabel('$z^+$')
    fig.colorbar(mesh, ax=axes, label='$u$', shrink=0.8, pad=0.02)
    save(fig, 'fig_mirror')


def figure_network(name='16x2x16'):
    """Block diagram of one network: the encoder above, the decoder below, the code on the right.

    Each decoder block is drawn under the encoder block that it mirrors. The height
    of a box follows the number of grid points at its output, on a logarithmic scale.
    The sizes are written as x by y by z, as in the report.
    """
    pool = parse_pool(config.NETWORKS[name])            # pooling of each block along (z, y, x)
    sizes = [(256, 64, 256)]                            # (z, y, x) at the input and after each block
    for p in pool:
        sizes.append(tuple(n // k for n, k in zip(sizes[-1], p)))
    n_blocks = len(pool)

    def text_of(size):
        return f'{size[2]}×{size[1]}×{size[0]}'

    def height(size):
        return 0.30 + 0.85 * np.log2(np.prod(size)) / np.log2(np.prod(sizes[0]))

    LIGHT_BLUE, LIGHT_GREY, EDGE = '#cde2fb', '#efeee9', '#898781'
    fig, ax = plt.subplots(figsize=(WIDTH, 3.9))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    ax.axis('off')
    ax.set_xlim(0, n_blocks + 2)
    ax.set_ylim(-0.45, 5.0)
    top, bottom = 3.95, 1.85                            # height of the two rows

    def box(x, y, w, h, face, edge, text='', **text_style):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0,rounding_size=0.06',
                                    facecolor=face, edgecolor=edge, linewidth=0.9))
        if text:
            ax.text(x, y, text, ha='center', va='center', **text_style)

    def arrow(x0, y0, x1, y1):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle='-|>', color=GREY, linewidth=0.9,
                                    shrinkA=0, shrinkB=0, mutation_scale=8))

    def stage(column, y, size, face, edge, title, filters):
        """One box of the chain, with its name above and its output below."""
        x = column + 0.5
        box(x, y, 0.62, height(size), face, edge)
        ax.text(x, y + 0.78, title, ha='center', va='center', fontsize=7.5)
        ax.text(x, y - 0.74, filters, ha='center', va='center', fontsize=7, color=GREY)
        ax.text(x, y - 0.97, text_of(size), ha='center', va='center', fontsize=6.6, color=GREY)

    # Encoder, from left to right.
    stage(0, top, sizes[0], 'white', EDGE, 'Input', '1 channel')
    for k in range(n_blocks):
        stage(k + 1, top, sizes[k + 1], LIGHT_BLUE, BLUE, f'Encoder {k + 1}',
              f'{config.FILTERS[k]} filters')
        arrow(k + 0.5 + 0.31, top, k + 1.5 - 0.31, top)

    # The code, at the right end.
    x_code = n_blocks + 1.5
    box(x_code, (top + bottom) / 2, 0.5, top - bottom + 0.9, BLUE, BLUE,
        f'Code, 1 channel, {text_of(sizes[-1])}', rotation=90, fontsize=8, color='white')
    arrow(n_blocks + 0.5 + 0.31, top, x_code - 0.25, top)

    # Decoder, from right to left. Decoder block j mirrors encoder block n_blocks + 1 - j.
    arrow(x_code - 0.25, bottom, n_blocks + 0.5 + 0.31, bottom)
    for j in range(n_blocks):
        column = n_blocks - j
        stage(column, bottom, sizes[n_blocks - 1 - j], LIGHT_GREY, GREY, f'Decoder {j + 1}',
              f'{config.FILTERS[n_blocks - 1 - j]} filters')
        arrow(column + 0.5 - 0.31, bottom, column - 0.5 + 0.31, bottom)
    stage(0, bottom, sizes[0], 'white', EDGE, 'Output', '1 channel')

    # What is inside one block of each kind.
    def chain(y, title, layers, face, edge):
        ax.text(0.08, y, title, ha='left', va='center', fontsize=7.5)
        for i, layer in enumerate(layers):
            x = 2.15 + i * 1.0
            box(x, y, 0.88, 0.3, face, edge, layer, fontsize=6.8)
            if i:
                arrow(x - 0.56, y, x - 0.44, y)

    chain(0.25, 'One encoder block:',
          ['Conv. 3×3×3', 'Batch norm.', 'ReLU', 'Avg. pooling'], LIGHT_BLUE, BLUE)
    chain(-0.2, 'One decoder block:',
          ['Transp. conv.', 'Batch norm.', 'ReLU', 'Conv. 3×3×3', 'Batch norm.', 'ReLU'],
          LIGHT_GREY, GREY)
    save(fig, 'fig_network')


def all_figures():
    figure_network()
    figure_data()
    figure_ratio()
    figure_heights()
    figure_reconstruction()
    figure_training()
    figure_mirror()


if __name__ == '__main__':
    all_figures()
