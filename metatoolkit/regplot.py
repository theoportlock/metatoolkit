#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Scatter plot with regression trendline(s) and a legend.

Examples
  regplot.py data -x age -y shannon
  regplot.py data -x age -y shannon --hue group --fit group
  regplot.py data -x age -y shannon -y richness --legend outside
  regplot.py data -x dose -y abundance --logx --logy
"""

import argparse
import colorsys
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from scipy.stats import t as t_dist

LINE_SHADE = 0.6  # trendline lightness as a fraction of its group's point colour


def parse_arguments():
    parser = argparse.ArgumentParser(description='Produces a regression plot of a given dataset')
    parser.add_argument('subject', help='Path to dataset file or subject name (read from results/<subject>.tsv)')
    parser.add_argument('-o', '--output', help='Output path (default: <subject>_regplot; format from matplotlibrc)')
    parser.add_argument('-x', help='Column for x-axis (default: first column)')
    parser.add_argument('-y', action='append',
                        help='Column for y-axis (default: second column); repeat for several columns, each gets its own trendline')
    parser.add_argument('--hue', help='Column to colour points by')
    parser.add_argument('--hue-order', help='Comma-separated order of hue levels; levels not listed are dropped')
    parser.add_argument('--fit', choices=['overall', 'group', 'both', 'none'],
                        help='One trendline for all points, one per hue level / y column, both, or none '
                             '(default: group for several -y columns, else overall)')
    parser.add_argument('--order', type=int, default=1, help='Polynomial order of the fit (default: 1)')
    parser.add_argument('--ci', type=float, default=95, help='Confidence band width in %% (0 for none; default: 95)')
    parser.add_argument('--legend', choices=['best', 'outside', 'none'], default='best',
                        help='Legend placement (default: best)')
    parser.add_argument('--palette', help='Seaborn palette for groups (default: matplotlibrc colour cycle)')
    parser.add_argument('--size', type=float, default=2, help='Point size (default: 2)')
    parser.add_argument('--alpha', type=float, default=1, help='Point opacity (default: 1)')
    parser.add_argument('--logx', action='store_true', help='Log x-axis; the fit uses log10(x)')
    parser.add_argument('--logy', action='store_true', help='Log y-axis; the fit uses log10(y)')
    parser.add_argument('--figsize', default='2,2', help='Figure size as width,height in inches (default: 2,2)')
    parser.add_argument(
        '-m', '--meta',
        nargs='+',
        help='Path(s) to metadata file(s) to inner-join with subject data before plotting'
    )
    return parser.parse_args()


def load_data(subject):
    subject_path = Path(subject)
    if subject_path.is_file():
        return pd.read_csv(subject_path, sep='\t', index_col=0)
    # If not a file, assume subject name and look in results folder
    default_path = Path('results') / f'{subject}.tsv'
    return pd.read_csv(default_path, sep='\t', index_col=0)


def merge_meta(df, meta_paths):
    for mpath in meta_paths:
        mdf = pd.read_csv(mpath, sep='\t', index_col=0)
        df = df.join(mdf, how='inner')
    return df


def warn(msg):
    print(f'regplot.py: {msg}', file=sys.stderr)


def to_long(df, x, ys, hue):
    """Return (data, y column, group column) with one row per point."""
    if len(ys) == 1:
        cols = list(dict.fromkeys([x, ys[0]] + ([hue] if hue else [])))
        return df[cols].copy(), ys[0], hue
    if hue:
        sys.exit('regplot.py: use either several -y columns or --hue, not both')
    data = df[[x] + ys].melt(id_vars=x, var_name='variable', value_name='value')
    return data, 'value', 'variable'


def clean(data, x, y, group, logx, logy):
    """Coerce to numeric, drop missing values, and drop non-positive values on log axes."""
    data = data.assign(**{x: pd.to_numeric(data[x], errors='coerce'),
                          y: pd.to_numeric(data[y], errors='coerce')})
    data = data.dropna(subset=[c for c in (x, y, group) if c])
    for col, is_log in ((x, logx), (y, logy)):
        bad = data[col] <= 0
        if is_log and bad.any():
            warn(f'dropping {bad.sum()} non-positive value(s) of {col} for the log scale')
            data = data[~bad]
    if group:
        data = data.assign(**{group: data[group].astype(str)})
    return data


def group_levels(data, group, ys, hue_order):
    present = set(data[group])
    if hue_order:
        return [lvl for lvl in hue_order if lvl in present]
    if len(ys) > 1:
        return [y for y in ys if y in present]
    try:
        return sorted(present, key=float)  # numeric-looking levels in numeric order
    except ValueError:
        return sorted(present)


def group_colors(n, palette=None):
    if palette:
        import seaborn as sns
        return sns.color_palette(palette, n)
    cycle = plt.rcParams['axes.prop_cycle'].by_key().get('color', ['black'])
    return [cycle[i % len(cycle)] for i in range(n)]


def darken(color, factor=LINE_SHADE):
    """Same hue, lower lightness, so trendlines stand out from pastel points."""
    h, l, s = colorsys.rgb_to_hls(*to_rgb(color))
    return colorsys.hls_to_rgb(h, l * factor, s)


def transforms(is_log):
    """Forward and inverse transforms between data space and fitting space."""
    if is_log:
        return np.log10, lambda v: np.power(10.0, v)
    return (lambda v: v), (lambda v: v)


def fit_line(x, y, order=1, ci=95, n_grid=100):
    """Least-squares polynomial fit with an analytical confidence band for the mean."""
    k = order + 1
    dof = len(x) - k
    if dof < 1 or np.ptp(x) == 0:
        return None
    x0 = x.mean()  # centring keeps higher-order fits well conditioned
    X = np.vander(x - x0, k)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    grid = np.linspace(x.min(), x.max(), n_grid)
    G = np.vander(grid - x0, k)
    yhat = G @ beta
    band = None
    if ci:
        resid = y - X @ beta
        cov = (resid @ resid / dof) * np.linalg.pinv(X.T @ X)
        se = np.sqrt(np.einsum('ij,jk,ik->i', G, cov, G))
        t = t_dist.ppf(0.5 + ci / 200, dof)
        band = (yhat - t * se, yhat + t * se)
    return grid, yhat, band


def draw_trendline(ax, xvals, yvals, color, name, ls='-', order=1, ci=95, logx=False, logy=False):
    """Fit in (log-)transformed space and draw the line back in data space."""
    fx, ix = transforms(logx)
    fy, iy = transforms(logy)
    line = fit_line(fx(xvals.to_numpy(float)), fy(yvals.to_numpy(float)), order, ci)
    if line is None:
        warn(f'too few points for a trendline for {name} (n={len(xvals)})')
        return
    grid, yhat, band = line
    if band is not None:
        ax.fill_between(ix(grid), iy(band[0]), iy(band[1]), color=color, alpha=0.2, lw=0, zorder=1)
    ax.plot(ix(grid), iy(yhat), color=color, ls=ls, zorder=3)


def style_axes(ax):
    for side in ('right', 'top'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('black')
        ax.spines[side].set_linewidth(0.4)
    ax.tick_params(axis='both', which='major', width=0.4, size=4)
    ax.tick_params(axis='both', which='minor', width=0.4, size=2)


def plot_reg(df, x=None, y=None, hue=None, ax=None, figsize=(2, 2), fit=None, order=1, ci=95,
             legend='best', palette=None, hue_order=None, size=2, alpha=1, logx=False, logy=False):
    # Defaults come from the data columns, not the index
    x = x or df.columns[0]
    ys = [y] if isinstance(y, str) else list(y or [df.columns[1]])
    df = df.reset_index()  # the index can still be named as a column

    missing = [c for c in (x, *ys, hue) if c and c not in df.columns]
    if missing:
        sys.exit(f"regplot.py: column(s) not found: {', '.join(missing)}")

    data, ycol, group = to_long(df, x, ys, hue)
    data = clean(data, x, ycol, group, logx, logy)
    if data.empty:
        sys.exit('regplot.py: no data left to plot')

    if fit is None:
        fit = 'group' if len(ys) > 1 else 'overall'
    if group is None and fit in ('group', 'both'):
        warn('--fit group/both needs --hue or several -y columns; fitting overall instead')
        fit = 'overall'

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    fit_kw = dict(order=order, ci=ci, logx=logx, logy=logy)
    per_group = fit in ('group', 'both')
    handles = []

    if group is None:
        ax.scatter(data[x], data[ycol], s=size, color='black', alpha=alpha, lw=0, zorder=2)
        if fit != 'none':
            draw_trendline(ax, data[x], data[ycol], 'red', 'all', **fit_kw)
    else:
        levels = group_levels(data, group, ys, hue_order)
        data = data[data[group].isin(levels)]
        if per_group and len(levels) > 12:
            warn(f'{group} has {len(levels)} levels; fitting a line for each')
        for level, color in zip(levels, group_colors(len(levels), palette)):
            sub = data[data[group] == level]
            ax.scatter(sub[x], sub[ycol], s=size, color=color, alpha=alpha, lw=0, zorder=2)
            line_color = darken(color)
            if per_group:
                draw_trendline(ax, sub[x], sub[ycol], line_color, level, **fit_kw)
            handles.append(Line2D([], [], color=line_color, ls='-' if per_group else '',
                                  marker='o', markersize=3, markerfacecolor=color,
                                  markeredgecolor=color, label=level))
        if fit in ('overall', 'both'):
            color, ls = ('red', '-') if fit == 'overall' else ('black', '--')
            draw_trendline(ax, data[x], data[ycol], color, 'all', ls=ls, **fit_kw)
            handles.append(Line2D([], [], color=color, ls=ls, label='all'))

    if logx:
        ax.set_xscale('log')
    if logy:
        ax.set_yscale('log')

    ax.set_xlabel(x)
    ax.set_ylabel(ys[0] if len(ys) == 1 else '')
    if legend != 'none' and handles:
        kw = dict(handles=handles, title=hue, frameon=False, handlelength=1.2, handletextpad=0.4)
        if legend == 'outside':
            ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0, **kw)
        else:
            ax.legend(loc='best', **kw)

    style_axes(ax)
    return ax


def save_plot(fig, filename, tight=False):
    # bbox_inches=None falls back to savefig.bbox from matplotlibrc
    fig.savefig(filename, bbox_inches='tight' if tight else None)
    plt.close(fig)


def main():
    args = parse_arguments()
    if not 0 <= args.ci < 100:
        sys.exit('regplot.py: --ci must be at least 0 and below 100')
    figsize = tuple(float(v) for v in args.figsize.split(','))

    df = load_data(args.subject)

    # Optionally merge in metadata explainers
    if args.meta:
        df = merge_meta(df, args.meta)

    ax = plot_reg(
        df, x=args.x, y=args.y, hue=args.hue, figsize=figsize, fit=args.fit,
        order=args.order, ci=args.ci, legend=args.legend, palette=args.palette,
        hue_order=args.hue_order.split(',') if args.hue_order else None,
        size=args.size, alpha=args.alpha, logx=args.logx, logy=args.logy,
    )

    out_file = args.output or f"{args.subject.removesuffix('.tsv')}_regplot"
    save_plot(ax.figure, out_file, tight=args.legend == 'outside')


if __name__ == '__main__':
    main()
