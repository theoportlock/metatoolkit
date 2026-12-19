#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Author: Theo Portlock
Join two TSV files using pandas merge with optional smart handling of identical suffixed columns.
"""

import argparse
import pandas as pd
import os

# Temporary column names used to carry each file's original index through a column-based merge
INDEX_TAGS = {1: '__index_df1__', 2: '__index_df2__'}


def load(filepath):
    """Load TSV file from path or from 'results/' subfolder if not a full path."""
    if os.path.isfile(filepath):
        return pd.read_csv(filepath, sep='\t', index_col=0)
    return pd.read_csv(f'results/{filepath}.tsv', sep='\t', index_col=0)


def save(df, name):
    """Save DataFrame"""
    os.makedirs(os.path.dirname(name), exist_ok=True)
    df.to_csv(name, sep='\t')


def combine_identical_columns(df, suffixes):
    """Drop duplicated suffixed columns if values are identical, restoring base name."""
    suffix1, suffix2 = suffixes
    to_drop, to_add = [], {}

    for base in set(col.removesuffix(suffix1).removesuffix(suffix2) for col in df.columns):
        col1, col2 = f'{base}{suffix1}', f'{base}{suffix2}'
        if col1 in df.columns and col2 in df.columns and df[col1].equals(df[col2]):
            to_add[base] = df[col1]
            to_drop.extend([col1, col2])

    return df.drop(columns=to_drop).assign(**to_add)


def _get_join_keys(df, on=None, left_on=None, right_on=None, use_index=False):
    """Return a Series of join keys as tuples (robust to multi-key joins)."""
    if use_index:
        return df.index.to_series().apply(lambda x: (x,))
    if on:
        return df[on].apply(tuple, axis=1)
    if left_on:
        return df[left_on].apply(tuple, axis=1)
    raise RuntimeError("Unable to determine join keys")


def print_join_stats(stats):
    print("Join summary")
    print("------------")
    for label, s in stats.items():
        print(
            f"{label}: "
            f"{s['lost']} / {s['total']} rows lost "
            f"({s['pct_lost']:.2f}%)"
        )


def _index_to_column(df, tag, keys):
    """Move the index into a column so it survives a column-based merge.

    If the index name is itself a join key it keeps its name (so --on <index_name>
    still works). Otherwise it is renamed to `tag`, so it can never collide with a
    real column. Returns (df, carrier_column, label), where label is the name to
    restore on the index afterwards.
    """
    df = df.reset_index()
    label = df.columns[0]
    if label in keys:
        return df, label, label
    return df.rename(columns={label: tag}), tag, label


def _restore_index(merged, carriers, labels, keep, suffixes):
    """Make the kept dataframe's index the index of the merged result.

    The other dataframe's index stays in the output as an ordinary column.
    """
    other = 3 - keep
    merged = merged.set_index(carriers[keep])
    merged.index.name = labels[keep]

    if carriers[other] == INDEX_TAGS[other]:
        name = labels[other]
        if name in merged.columns or name == merged.index.name:
            name += suffixes[other - 1]
        merged = merged.rename(columns={INDEX_TAGS[other]: name})

    return merged


def join_dataframes(file1, file2, how='inner',
                    on=None, left_on=None, right_on=None,
                    suffixes=('_x', '_y'), keep_index=1):

    if keep_index not in (1, 2):
        raise ValueError("keep_index must be 1 (first file) or 2 (second file)")

    df1 = load(file1)
    df2 = load(file2)

    n1, n2 = len(df1), len(df2)

    merge_kwargs = {'how': how, 'suffixes': suffixes}

    # Handle join keys
    if on:
        merge_kwargs['on'] = on
    elif left_on and right_on:
        merge_kwargs['left_on'] = left_on
        merge_kwargs['right_on'] = right_on
    else:
        merge_kwargs['left_index'] = True
        merge_kwargs['right_index'] = True

    use_index = 'left_index' in merge_kwargs

    if not use_index:
        # Column join: pandas discards the indexes, so carry them through as columns
        keys1 = set(on or []) | set(left_on or [])
        keys2 = set(on or []) | set(right_on or [])
        df1, carrier1, label1 = _index_to_column(df1, INDEX_TAGS[1], keys1)
        df2, carrier2, label2 = _index_to_column(df2, INDEX_TAGS[2], keys2)
        carriers = {1: carrier1, 2: carrier2}
        labels = {1: label1, 2: label2}

    merged = pd.merge(df1, df2, **merge_kwargs)

    # Compute join loss statistics
    k1 = _get_join_keys(df1, on=on, left_on=left_on, use_index=use_index)
    k2 = _get_join_keys(df2, on=on, left_on=right_on, use_index=use_index)
    km = _get_join_keys(merged, on=on, left_on=left_on, use_index=use_index)

    k1_set, k2_set, km_set = set(k1), set(k2), set(km)

    stats = {
        'df1': {
            'total': n1,
            'lost': len(k1_set - km_set),
            'pct_lost': 100 * len(k1_set - km_set) / n1 if n1 else 0
        },
        'df2': {
            'total': n2,
            'lost': len(k2_set - km_set),
            'pct_lost': 100 * len(k2_set - km_set) / n2 if n2 else 0
        }
    }

    # Clean duplicated columns
    merged = combine_identical_columns(merged, suffixes)

    # Restore the requested index (index joins already have the join key as index)
    if not use_index:
        merged = _restore_index(merged, carriers, labels, keep_index, suffixes)

    return merged, stats


def parse_args():
    parser = argparse.ArgumentParser(description='Join two dataframes using pandas merge.')
    parser.add_argument('file1', help='First input file.')
    parser.add_argument('file2', help='Second input file.')
    parser.add_argument('-o', '--output', default='joined', help='Output filename prefix.')
    parser.add_argument('--how', default='inner',
                        choices=['inner', 'outer', 'left', 'right', 'cross'],
                        help='Merge method.')
    parser.add_argument('--on', help='Column(s) to join on (comma-separated).')
    parser.add_argument('--left_on', help='Left join key(s) (comma-separated).')
    parser.add_argument('--right_on', help='Right join key(s) (comma-separated).')
    parser.add_argument('--suffixes', default='_x,_y',
                        help='Suffixes for overlapping columns (comma-separated).')
    parser.add_argument('--keep_index', type=int, choices=[1, 2], default=1,
                        help='Whose index becomes the output index when joining on columns: '
                             '1 = first file, 2 = second file. The other index is kept as a '
                             'column. Has no effect on index joins (no --on/--left_on). '
                             'Default: 1.')
    parser.add_argument('-q', '--quiet', action='store_true',
                        help='Suppress join summary output.')
    return parser.parse_args()


def main():
    args = parse_args()
    suffixes = tuple(args.suffixes.split(','))
    if len(suffixes) != 2:
        raise ValueError("Please provide exactly two comma-separated suffixes (e.g., '_x,_y')")

    merged_df, stats = join_dataframes(
        file1=args.file1,
        file2=args.file2,
        how=args.how,
        on=args.on.split(',') if args.on else None,
        left_on=args.left_on.split(',') if args.left_on else None,
        right_on=args.right_on.split(',') if args.right_on else None,
        suffixes=suffixes,
        keep_index=args.keep_index
    )

    if not args.quiet:
        print_join_stats(stats)

    save(merged_df, args.output)


if __name__ == '__main__':
    main()
