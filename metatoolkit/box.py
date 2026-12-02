#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import seaborn as sns
import sys

def parse_arguments():
    parser = argparse.ArgumentParser(description='Produces a Boxplot of a given dataset')
    parser.add_argument('subject', help='Path to dataset file or subject name')
    parser.add_argument('-x', help='Column name for x-axis')
    parser.add_argument('-y', help='Column name for y-axis')
    parser.add_argument('--hue', help='Column name for hue grouping')
    parser.add_argument(
        '--hue-order',
        help='Comma-separated order of hue categories (e.g. placebo,treatment)'
    )
    parser.add_argument(
        '--order',
        help='Comma-separated order of categories for x-axis (or y-axis if horizontal)'
    )
    parser.add_argument(
        '--logy',
        action='store_true',
        help='Set y-axis to log scale (or x-axis if horizontal)'
    )
    parser.add_argument('--show', action='store_true', help='Display the plot window')
    parser.add_argument(
        '--figsize',
        default='3,3',
        help='Figure size per facet as width,height'
    )
    parser.add_argument('-o', '--output', help='Output filename without extension')
    parser.add_argument(
        '--meta',
        nargs='+',
        help='Path(s) to metadata file(s) to inner-join with subject data before plotting'
    )
    parser.add_argument(
        '--horizontal',
        action='store_true',
        help='Plot horizontally (swap x and y axes)'
    )
    parser.add_argument('--ymin', type=float, help='Minimum value for y-axis')
    parser.add_argument('--ymax', type=float, help='Maximum value for y-axis')
    parser.add_argument(
        '--linewidth',
        type=float,
        default=0.4,
        help='Line width used for boxes, whiskers, medians, caps, axis spines and ticks (default: 0.4)'
    )

    # Faceting arguments
    parser.add_argument('--row', help='Column name to facet across rows')
    parser.add_argument('--col', help='Column name to facet across columns')
    parser.add_argument(
        '--sharey',
        default='all',
        choices=['all', 'none', 'row', 'col'],
        help='Whether to share the y-axis across facets. Options: all (default), none, row, col'
    )

    # Color palette argument
    parser.add_argument(
        '--palette',
        default='pastel',
        help='Seaborn color palette for the boxplot (default: pastel)'
    )

    return parser.parse_args()

def load_data(path_or_name):
    path = Path(path_or_name)
    return pd.read_csv(path, sep='\t', index_col=0)

def merge_meta(df, meta_paths):
    for mpath in meta_paths:
        mdf = pd.read_csv(mpath, sep='\t', index_col=0)
        df = df.join(mdf, how='inner')
    return df

def plot_box(df, x, y, hue, figsize, horizontal=False, order=None, row=None, col=None,
             sharey=True, palette='pastel', hue_order=None):
    df = df.reset_index()

    # swap x/y if horizontal
    if horizontal:
        x, y = y, x

    order_list = order.split(",") if order else None

    x_col = x or df.columns[0]
    y_col = y or df.columns[1]

    # Lock the hue order globally so missing variables in subplots don't shift colors.
    # Use the user-supplied order if given, otherwise order of first appearance.
    if hue:
        present = df[hue].dropna().drop_duplicates().tolist()
        if hue_order:
            # Match the comma-separated strings to the real values in the column
            # (compared as text, so numeric hue columns such as 0/1 also work)
            lookup = {str(v): v for v in present}
            requested = [h.strip() for h in hue_order.split(",")]
            missing = [h for h in requested if h not in lookup]
            if missing:
                sys.exit(
                    f"error: --hue-order value(s) {missing} not found in column "
                    f"'{hue}'. Values present: {sorted(lookup)}"
                )
            hue_order_list = [lookup[h] for h in requested]
            omitted = [str(v) for v in present if v not in hue_order_list]
            if omitted:
                print(
                    f"warning: '{hue}' values not in --hue-order will be omitted: {omitted}",
                    file=sys.stderr
                )
        else:
            hue_order_list = present
    else:
        hue_order_list = None

    # Seaborn FacetGrid takes height (per facet) and aspect ratio (width/height)
    width, height = figsize
    aspect = width / height if height != 0 else 1

    g = sns.FacetGrid(
        data=df,
        row=row,
        col=col,
        sharey=sharey,
        height=height,
        aspect=aspect
    )

    # Every line element gets the same explicit width
    g.map_dataframe(
        sns.boxplot,
        x=x_col,
        y=y_col,
        hue=hue,
        order=order_list,
        hue_order=hue_order_list,  # Enforce consistent colors
        palette=palette,
        showfliers=False,
        showcaps=False,
        linewidth=linewidth,
        boxprops={'edgecolor': 'black', 'linewidth': linewidth},
        whiskerprops={'color': 'black', 'linewidth': linewidth},
        medianprops={'color': 'black', 'linewidth': linewidth},
        capprops={'color': 'black', 'linewidth': linewidth}
    )

    # Setup Stripplot arguments dynamically to avoid Seaborn Warnings
    strip_kwargs = {
        'x': x_col,
        'y': y_col,
        'order': order_list,
        'size': 1,
        'dodge': bool(hue)
    }

    if hue:
        strip_kwargs['hue'] = hue
        strip_kwargs['hue_order'] = hue_order_list  # Enforce consistent dodge positioning

        # Provide an array of black colors matching the exact number of global hues
        n_hues = len(hue_order_list)
        strip_kwargs['palette'] = ['black'] * n_hues

        # Suppress the stripplot legend so it doesn't overwrite the boxplot colors
        strip_kwargs['legend'] = False
    else:
        strip_kwargs['color'] = 'black'

    g.map_dataframe(
        sns.stripplot,
        **strip_kwargs
    )

    g.despine(right=True, top=True)

    if hue:
        g.add_legend()

    return g

def apply_linewidth(g, linewidth):
    """Make axis spines and tick marks the same thickness as the box/whisker lines."""
    for ax in g.axes.flat:
        for spine in ax.spines.values():
            spine.set_linewidth(linewidth)
        ax.tick_params(axis='both', which='both', width=linewidth)

def save_plots(filename, show):
    filename = Path(filename)
    if filename.suffix:  # If the filename has an extension
        out_path = filename
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = Path('results')
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f'{filename}.svg'

    plt.savefig(out_path)
    if show:
        plt.show()
    plt.clf()

def main():
    args = parse_arguments()

    # load subject data
    df = load_data(args.subject)

    # optionally merge in metadata explainers
    if args.meta:
        df = merge_meta(df, args.meta)

    # parse figsize
    figsize = tuple(map(float, args.figsize.split(',')))

    # Parse sharey argument mapping
    sharey_val = args.sharey
    if sharey_val == 'all':
        sharey_val = True
    elif sharey_val == 'none':
        sharey_val = False

    # plot
    g = plot_box(
        df,
        args.x,
        args.y,
        args.hue,
        figsize,
        horizontal=args.horizontal,
        order=args.order,
        row=args.row,
        col=args.col,
        sharey=sharey_val,
        palette=args.palette,
        hue_order=args.hue_order
    )

    # handle log scaling across all facet axes
    if args.logy:
        for ax in g.axes.flat:
            if args.horizontal:
                ax.set_xscale('log')
            else:
                ax.set_yscale('log')

    # apply y-axis (or x-axis) limits across the grid
    if args.horizontal:
        if args.ymin is not None or args.ymax is not None:
            g.set(xlim=(args.ymin, args.ymax))
    else:
        if args.ymin is not None or args.ymax is not None:
            g.set(ylim=(args.ymin, args.ymax))

    # unify spine/tick thickness (after log scaling so minor ticks are covered too)
    apply_linewidth(g, args.linewidth)

    plt.tight_layout()

    # save (and optionally show)
    save_plots(args.output or f'{Path(args.subject).stem}_box', args.show)

if __name__ == '__main__':
    main()
