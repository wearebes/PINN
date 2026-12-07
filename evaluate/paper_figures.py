"""Formal manuscript plots from the unique PINN/out/paper evaluation results."""
from pathlib import Path
import argparse
import csv
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / 'cfd/figures'))
from cfd_style import MATH_TEXT_PT, TICK_TEXT_PT, PANEL_LABEL_STYLE, apply_cfd_style, figure_size, save_figure
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter
import numpy as np

RESULTS = ROOT / 'out/paper'
OUTPUT = RESULTS / 'figures'
COLORS = {9: '#CC79A7', 11: '#E69F00', 15: '#D55E00', 19: '#009E73', 27: '#0072B2'}
RESOLUTION_COLORS = {32: '#E69F00', 64: '#0072B2', 128: '#D62728', 256: '#009E73', 512: '#7A3DB8'}
FLOWER_RATIOS = (8, 16, 32, 64, 128, 256, 512)


def log_y(ax, minimum, maximum):
    lower = int(np.floor(np.log10(minimum)))
    upper = int(np.ceil(np.log10(maximum)))
    stride = max(1, int(np.ceil((upper - lower) / 6)))
    exponents = list(range(lower, upper + 1, stride))
    if exponents[-1] != upper:
        if len(exponents) > 1 and upper - exponents[-1] < stride:
            exponents.pop()
        exponents.append(upper)
    ax.set_yscale('log')
    ax.set_ylim(10.0 ** lower, 10.0 ** upper)
    ax.set_yticks(10.0 ** np.asarray(exponents))


def log_x(ax, limits, ticks, labels):
    ax.set_xscale('log')
    ax.set_xlim(*limits)
    ax.set_xticks(ticks, labels)
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=range(2, 10)))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis='x', labelsize=TICK_TEXT_PT)


def feature_ablation():
    directory = RESULTS / 'feature_ablation'
    with (directory / 'circle_metrics.csv').open() as stream:
        circle = list(csv.DictReader(stream))
    with (directory / 'flower_metrics.csv').open() as stream:
        flower = list(csv.DictReader(stream))
    assert len(circle) == 37 * 6 and len(flower) == 31 * 2 * 6
    apply_cfd_style()
    fig, axes = plt.subplots(1, 3, figsize=figure_size('double', 66))
    fig.subplots_adjust(left=.095, right=.98, bottom=.22, top=.76, wspace=.34)
    panels = [(circle, None, 'Circle (SDF)'), (flower, 'smooth', 'Smooth flower'),
              (flower, 'acute', 'Acute flower')]
    for index, (ax, (rows, family, title)) in enumerate(zip(axes, panels)):
        xkey = 'r_over_h' if family is None else 'step'
        plotted = []
        for dim in (*COLORS, 'FD'):
            method = 'FD' if dim == 'FD' else f'{dim}D train 32'
            selected = sorted((row for row in rows if row['method'] == method and
                               (family is None or row['family'] == family)), key=lambda row: float(row[xkey]))
            assert len(selected) == (37 if family is None else 31)
            values = [float(row['mse']) for row in selected]
            plotted.extend(values)
            label = '9D ($\\phi/h$)' if dim == 9 else 'FD' if dim == 'FD' else f'{dim}D'
            ax.plot([float(row[xkey]) for row in selected], values, label=label,
                    color='black' if dim == 'FD' else COLORS[dim],
                    linestyle=':' if dim == 'FD' else '-', linewidth=1.35 if dim == 'FD' else 1.2,
                    marker=None)
        log_y(ax, min(plotted), max(plotted))
        ax.tick_params(axis='y', labelsize=MATH_TEXT_PT)
        ax.set_ylabel('MSE of $h\\kappa$')
        if family is None:
            log_x(ax, (1, 300), [1, 10, 100, 300], ['$10^{0}$', '$10^{1}$', '$10^{2}$', '300'])
            ax.set_xlabel('$R/h$')
        else:
            ax.set_xlim(0, 30)
            ax.set_xticks([0, 10, 20, 30])
            ax.set_xlabel('Reinitialization step')
        ax.set_title(title, pad=6)
        ax.text(s=f'({chr(97 + index)})', transform=ax.transAxes,
                **{**PANEL_LABEL_STYLE, 'y': 1.085})
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center',
               bbox_to_anchor=(.53, .975), ncol=6, handlelength=2.2, columnspacing=1.15)
    paths = save_figure(fig, OUTPUT / 'FigC1')
    plt.close(fig)
    return paths


def flower_rows(lobes):
    directory = RESULTS / f'flower_resolution/p{lobes}'
    manifest = json.loads((directory / 'manifest.json').read_text())
    assert manifest['geometry'] == {'R0': 1, 'A': .25, 'p': lobes}
    points = [json.loads((directory / f'N{ratio:04d}.json').read_text()) for ratio in FLOWER_RATIOS]
    for ratio, point in zip(FLOWER_RATIOS, points):
        assert point['n'] == ratio and point['placements'] == 512
        assert len(point['configurations']) == 512 and len(point['rows']) == 6
        assert point['max_projection_residual'] <= 1e-10
        counts = np.asarray([item['samples'] for item in point['configurations']])
        for row in point['rows']:
            assert row['sample_count'] == int(counts.sum())
            key = str(row['train_n'])
            for metric in ['mse', 'mae']:
                values = np.asarray([item[key][metric] for item in point['configurations']])
                assert np.isfinite(values).all() and (values > 0).all()
                np.testing.assert_allclose(np.average(values, weights=counts), row[metric], rtol=2e-12, atol=0)
    return [row for point in points for row in point['rows']]


def flower_resolution():
    rows = {lobes: flower_rows(lobes) for lobes in (4, 6)}
    apply_cfd_style()
    paths = []
    for lobes, number in [(4, 5), (6, 6)]:
        fig, axes = plt.subplots(1, 2, figsize=figure_size('double', 70))
        fig.subplots_adjust(left=.085, right=.975, bottom=.24, top=.75, wspace=.2)
        for index, (ax, metric) in enumerate(zip(axes, ['mse', 'mae'])):
            for train in (*RESOLUTION_COLORS, 0):
                selected = sorted((row for row in rows[lobes] if row['train_n'] == train), key=lambda row: row['r_over_h'])
                assert [row['r_over_h'] for row in selected] == list(FLOWER_RATIOS)
                ax.plot([row['r_over_h'] for row in selected], [row[metric] for row in selected],
                        color=RESOLUTION_COLORS[train] if train else 'black',
                        linestyle='-' if train else ':', linewidth=1.2 if train else 1.35,
                        marker='o', markersize=2.8, markeredgewidth=.65,
                        markerfacecolor='white' if train else 'black', clip_on=False,
                        label=f'$N_{{\\mathrm{{train}}}}={train}$' if train else 'FD')
            values = [row[metric] for row in rows[lobes]]
            log_y(ax, min(values), max(values))
            ax.set_xscale('log', base=2)
            ax.set_xlim(FLOWER_RATIOS[0], FLOWER_RATIOS[-1])
            ax.set_xticks(FLOWER_RATIOS, [str(value) for value in FLOWER_RATIOS])
            ratios = np.asarray(FLOWER_RATIOS)
            ax.xaxis.set_minor_locator(FixedLocator(np.sqrt(ratios[:-1] * ratios[1:])))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(axis='x', labelsize=TICK_TEXT_PT)
            ax.set_ylabel(metric.upper())
            ax.tick_params(axis='y', labelsize=MATH_TEXT_PT)
            ax.text(s=f'({chr(97 + index)})', transform=ax.transAxes,
                **{**PANEL_LABEL_STYLE, 'y': 1.085})
        fig.supxlabel('$R_0/h$', x=.53, y=.06)
        handles = [Line2D([0], [0], color=color, marker='o', markersize=2.8, markerfacecolor='white',
                          markeredgewidth=.65, label=f'$N_{{\\mathrm{{train}}}}={train}$')
                   for train, color in RESOLUTION_COLORS.items()]
        handles.append(Line2D([0], [0], color='black', linestyle=':', marker='o', markersize=2.8,
                              markerfacecolor='black', markeredgewidth=.65, label='FD'))
        fig.legend(handles=handles, loc='upper center', ncol=6, bbox_to_anchor=(.53, .965),
                   fontsize=MATH_TEXT_PT, handlelength=2.4, columnspacing=1.1)
        paths.extend(save_figure(fig, OUTPUT / f'Fig{number}'))
        plt.close(fig)
    return paths


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('figure', choices=('feature-ablation', 'flower-resolution'))
    args = parser.parse_args()
    for path in (feature_ablation() if args.figure == 'feature-ablation' else flower_resolution()):
        print(path)
