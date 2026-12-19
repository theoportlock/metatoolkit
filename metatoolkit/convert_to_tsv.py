#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import pandas as pd
import os
from pathlib import Path

COMPRESSION = {'.gz', '.bz2', '.xz', '.zst', '.zip'}

EXT_TO_FORMAT = {
    '.csv': 'csv',
    '.tsv': 'tsv', '.tab': 'tsv',
    '.txt': 'text', '.dat': 'text',
    '.xlsx': 'excel', '.xlsm': 'excel', '.xls': 'excel', '.xlsb': 'excel', '.ods': 'excel',
    '.json': 'json',
    '.jsonl': 'jsonl', '.ndjson': 'jsonl',
    '.parquet': 'parquet', '.pq': 'parquet',
    '.feather': 'feather',
    '.pkl': 'pickle', '.pickle': 'pickle',
    '.dta': 'stata',
    '.sas7bdat': 'sas', '.xpt': 'sas',
    '.sav': 'spss',
    '.html': 'html', '.htm': 'html',
    '.xml': 'xml',
    '.orc': 'orc',
}


def split_ext(path):
    """Return (stem, extension, compression) with any .gz/.bz2/... suffix peeled off."""
    name = Path(path).name
    compression = ''
    if Path(name).suffix.lower() in COMPRESSION:
        compression = Path(name).suffix.lower()
        name = name[:-len(compression)]
    return Path(name).stem, Path(name).suffix.lower(), compression


def resolve_input(subject):
    """Use subject as a file path, else look for results/{subject}[.*]."""
    if os.path.isfile(subject):
        return subject
    if os.path.isfile(f'results/{subject}'):
        return f'results/{subject}'

    matches = sorted(
        str(p) for p in Path('results').glob(f'{subject}.*')
        if split_ext(p)[1] in EXT_TO_FORMAT
    )
    # A previous conversion may have left results/{subject}.tsv behind; prefer the source
    if len(matches) > 1:
        matches = [m for m in matches if split_ext(m)[1] != '.tsv'] or matches
    if len(matches) > 1:
        raise ValueError(f'Several files match "{subject}": {", ".join(matches)}. Pass the full path.')
    if not matches:
        raise FileNotFoundError(f'File not found: {subject} or results/{subject}.*')
    return matches[0]


def read_frames(path, fmt, args):
    """Return {label: DataFrame}. The label is None unless several Excel sheets are read."""
    if fmt in ('csv', 'tsv', 'text'):
        sep = {'csv': ',', 'tsv': '\t', 'text': None}[fmt]
        if args.sep:
            sep = args.sep.replace('\\t', '\t')
        # sep=None makes pandas sniff the delimiter (python engine only)
        df = pd.read_csv(path, sep=sep, engine='python' if sep is None else 'c')
    elif fmt == 'excel':
        if args.all_sheets:
            return pd.read_excel(path, sheet_name=None)
        sheet = int(args.sheet) if args.sheet.isdigit() else args.sheet
        df = pd.read_excel(path, sheet_name=sheet)
    elif fmt == 'json':
        df = pd.read_json(path)
    elif fmt == 'jsonl':
        df = pd.read_json(path, lines=True)
    elif fmt == 'parquet':
        df = pd.read_parquet(path)
    elif fmt == 'feather':
        df = pd.read_feather(path)
    elif fmt == 'pickle':
        df = pd.read_pickle(path)
    elif fmt == 'stata':
        df = pd.read_stata(path)
    elif fmt == 'sas':
        df = pd.read_sas(path)
    elif fmt == 'spss':
        df = pd.read_spss(path)
    elif fmt == 'html':
        df = pd.read_html(path)[0]  # first table on the page
    elif fmt == 'xml':
        df = pd.read_xml(path)
    elif fmt == 'orc':
        df = pd.read_orc(path)
    else:
        raise ValueError(f'Unsupported format: {fmt}')
    return {None: df}


def set_index(df, index_col):
    if index_col is None:
        return df
    col = df.columns[int(index_col)] if index_col.isdigit() else index_col
    return df.set_index(col)


def has_default_index(df):
    return df.index.name is None and df.index.equals(pd.RangeIndex(len(df)))


def main():
    parser = argparse.ArgumentParser(
        description='Convert a table (csv, xlsx, json, parquet, ...) to a TSV file.'
    )
    parser.add_argument(
        'subject',
        help='Input file path or subject name (if file not found, "results/{subject}.*" will be used)'
    )
    parser.add_argument(
        '-o', '--output',
        help='Output file path (default: results/{subject}.tsv)'
    )
    parser.add_argument(
        '-f', '--format',
        choices=sorted(set(EXT_TO_FORMAT.values())),
        help='Input format (default: inferred from the file extension)'
    )
    parser.add_argument(
        '-s', '--sep',
        help='Delimiter for text inputs (default: comma for csv, tab for tsv, auto-detected otherwise)'
    )
    parser.add_argument(
        '-i', '--index-col',
        help='Column name or 0-based position to use as the index'
    )
    parser.add_argument(
        '--sheet', default='0',
        help='Excel sheet name or 0-based position (default: first sheet)'
    )
    parser.add_argument(
        '--all-sheets', action='store_true',
        help='Convert every Excel sheet to {output}_{sheet}.tsv'
    )

    args = parser.parse_args()

    input_path = resolve_input(args.subject)
    stem, ext, _ = split_ext(input_path)
    fmt = args.format or EXT_TO_FORMAT.get(ext)
    if fmt is None:
        parser.error(f'Cannot infer format from extension "{ext}"; use --format')
    if args.all_sheets and fmt != 'excel':
        parser.error('--all-sheets only applies to Excel files')

    # Determine output path
    output_path = Path(args.output or f'results/{stem}.tsv')
    if output_path.resolve() == Path(input_path).resolve():
        parser.error(f'Output would overwrite the input ({input_path}); use -o to choose another path')
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Read and write
    for label, df in read_frames(input_path, fmt, args).items():
        if isinstance(df, pd.Series):
            df = df.to_frame()
        df = set_index(df, args.index_col)

        out = output_path
        if label is not None:
            safe_label = str(label).replace('/', '_').replace(' ', '_')
            out = output_path.with_name(f'{output_path.stem}_{safe_label}{output_path.suffix}')

        # Only write the index when it carries information (not a default 0..n-1 range)
        df.to_csv(out, sep='\t', index=not has_default_index(df))
        print(f'Converted {input_path} ({fmt}) to: {out} [{df.shape[0]} rows x {df.shape[1]} columns]')


if __name__ == '__main__':
    main()
