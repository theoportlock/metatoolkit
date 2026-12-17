#!/usr/bin/env python

import argparse
import pandas as pd
from lifelines import CoxPHFitter

TABLE_COLS = ["coef", "exp(coef)", "se(coef)", "coef lower 95%", "coef upper 95%",
              "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]


def parse_args():
    parser = argparse.ArgumentParser(description="Generic Cox Proportional Hazards CLI")
    parser.add_argument("--input", required=True, help="Path to primary data file")
    parser.add_argument("--meta", required=True, help="Path to metadata file")
    parser.add_argument("--index", default="sampleID")
    parser.add_argument("--subject", default="subjectID")
    parser.add_argument("--time", required=True, help="Time column")
    parser.add_argument("--event", required=True, help="Event column (1/0)")
    parser.add_argument("--covariates", nargs='+', required=True,
                        help="List of columns to include (e.g., Condition Sex Ethnicity)")
    parser.add_argument("--reference", nargs='+', default=[], metavar="COL=LEVEL",
                        help="Reference level for categorical covariates, e.g. Feed=L-RUSF. "
                             "Default: first level in sorted order (as get_dummies drop_first did).")
    parser.add_argument("--per-sd", nargs='+', default=[], metavar="COL",
                        help="Numeric covariates divided by their SD in the analysed sample (HR per 1 SD)")
    parser.add_argument("--table", action="store_true",
                        help="Write only the Table 3 columns, rounded to 3 dp")
    parser.add_argument("--output", help="Path to save coefficients (TSV)")
    return parser.parse_args()


def encode(data, covariates, refs, per_sd):
    """Build the design matrix with explicit references and self-describing labels."""
    out = data[['duration', 'event']].copy()
    sds = {}
    for cov in covariates:
        s = data[cov]
        if cov in per_sd:
            if not pd.api.types.is_numeric_dtype(s):
                raise SystemExit(f"--per-sd column '{cov}' is not numeric")
            sds[cov] = s.std()                      # sample SD (ddof=1) of the analysed subjects
            out[f"{cov} (per SD)"] = s / sds[cov]
        elif pd.api.types.is_numeric_dtype(s):
            out[cov] = s.astype(float)
        else:
            levels = sorted(s.astype(str).unique())
            ref = refs.get(cov, levels[0])
            if ref not in levels:
                raise SystemExit(f"Reference '{ref}' not in {cov} levels: {levels}")
            for lvl in levels:
                if lvl != ref:
                    out[f"{cov}: {lvl} vs {ref}"] = (s.astype(str) == lvl).astype(float)
    return out, sds


def main():
    args = parse_args()
    missing = [c for c in args.per_sd if c not in args.covariates]
    if missing:
        raise SystemExit(f"--per-sd columns not in --covariates: {missing}")
    refs = dict(r.split('=', 1) for r in args.reference)

    # Load and Merge
    df = pd.merge(pd.read_csv(args.input, sep='\t'),
                  pd.read_csv(args.meta, sep='\t'), on=args.index)

    # Process to survival format
    def summarize(group):
        occ = group[group[args.event] == 1]
        res = {
            'duration': occ[args.time].min() if not occ.empty else group[args.time].max(),
            'event': 1 if not occ.empty else 0
        }
        for cov in args.covariates:
            res[cov] = group[cov].iloc[0]
        return pd.Series(res)

    surv_df = df.groupby(args.subject).apply(summarize, include_groups=False).reset_index()
    model_data = surv_df[['duration', 'event'] + args.covariates].dropna()
    model_data, sds = encode(model_data, args.covariates, refs, set(args.per_sd))

    cph = CoxPHFitter()
    cph.fit(model_data, duration_col='duration', event_col='event')

    print(f"\nn = {len(model_data)}, events = {int(model_data['event'].sum())}")
    for cov, sd in sds.items():
        print(f"SD of {cov} used for scaling: {sd:.4f}")
    print("\n--- Cox Proportional Hazards Model Summary ---")
    cph.print_summary()

    if args.output:
        res = cph.summary[TABLE_COLS].round(3) if args.table else cph.summary
        res.to_csv(args.output, sep='\t')
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
