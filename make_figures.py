#!/usr/bin/env python3
"""Draw the publication figures without the graphical interface.

Bias-detection curves (Classes.PlotManager.Plotter.Plot_Bias_Curve), best k
pipelines plus the best traditional one - the four figures that
``run_the_bests`` and ``run_the_bests_out_of_tea`` wrote to Output/The Besties:

    AllNonZero        ranked by SumMNPed
    NoDisExcl         ranked by SumMNPed, configurations without exclusion ('Dışlama')
    All_TeaOutside    ranked by MNPed summed over the bias levels outside TEa
    NoDis_TeaOutside  the same, configurations without exclusion ('Dışlama')

    # from the original code's joblib records (reproduces the published figures)
    python make_figures.py curves --joblib "<...>/Output/Kreatinin/daily_extremes_percentiles/add/Bias Curves Infos" --out Figures

    # from a workbook exported by this application (needs its 'Curves' sheet)
    python make_figures.py curves --workbook Creatinine_add_performances.xlsx --out Figures --format tiff

    # all four figures
    python make_figures.py curves --joblib "<folder>" --variant all

    # chosen ones
    python make_figures.py curves --joblib "<folder>" --variant NoDisExcl All_TeaOutside

    # English labels (terms of the manuscript); the file gets an _EN suffix
    python make_figures.py curves --joblib "<folder>" --lang en

Distribution of the transformed training data
(Plotter.Plot_Distribution_Data), for every pre-processing configuration of
a configuration saved from the interface:

    python make_figures.py distributions --config creatinine.json --out Figures

The plotting functions themselves are used unchanged.
"""

from __future__ import annotations

import argparse
import os
import sys

from gui import config as C
from gui import engine as E
from gui import figures as F


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("curves", help="bias-detection curves (Plot_Bias_Curve)")
    src = c.add_mutually_exclusive_group(required=True)
    src.add_argument("--joblib", help="'Bias Curves Infos' folder written by the original code")
    src.add_argument("--workbook", help="workbook exported by this application")
    c.add_argument("--mode", choices=C.BIAS_MODES,
                   help="bias type to read from the joblib folder (add/mult)")
    c.add_argument("-k", type=int, default=5, help="number of best pipelines (default 5)")
    c.add_argument("--variant", nargs="+", default=["AllNonZero"],
                   choices=F.VARIANTS + ["all"],
                   help="figure(s) to draw (default AllNonZero; 'all' = the four)")
    c.add_argument("--no-exclusion", action="store_true",
                   help="shorthand for --variant NoDisExcl")
    c.add_argument("--no-conventional", action="store_true",
                   help="do not add the best traditional pipeline")
    c.add_argument("--title", help="figure title (default: the original one)")
    c.add_argument("--no-title", action="store_true",
                   help="save the figures without a title above the plot")
    c.add_argument("--xlabel", default="Bias (%)")

    d = sub.add_parser("distributions", help="training distributions (Plot_Distribution_Data)")
    d.add_argument("-c", "--config", required=True, help="configuration saved from the interface")
    d.add_argument("--data", help="override the input file path")

    for q in (c, d):
        q.add_argument("-o", "--out", default="Figures", help="output folder (default: Figures)")
        q.add_argument("--format", choices=F.FIGURE_FORMATS, default="png")
        q.add_argument("--dpi", type=int, default=300)
        q.add_argument("--lang", choices=["tr", "en"], default="tr",
                       help="figure language: tr (original) or en (manuscript terms)")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "curves":
        if args.joblib:
            records, meta = F.records_from_joblib_dir(args.joblib, args.mode)
        else:
            records, meta = F.records_from_workbook(args.workbook)
        variants = F.VARIANTS if "all" in args.variant else list(dict.fromkeys(args.variant))
        if args.no_exclusion:
            variants = ["NoDisExcl"]
        mode = meta["bias_mode"]
        print(f"{len(records)} pipelines read ({meta['analyte']}, {mode}).")
        for variant in variants:
            chosen = F.select_variant(records, variant, mode, args.k,
                                      add_best_conventional=not args.no_conventional)
            if not chosen:
                print(f"{variant}: no pipeline passed the selection.", file=sys.stderr)
                continue
            title = args.title or F.variant_title(meta["analyte"], mode, args.k, variant,
                                                  args.lang)
            stem = F.variant_file_stem(meta["analyte"], args.k, variant, args.lang)
            path = os.path.join(args.out, mode, f"{stem}.{args.format}")
            F.draw_bias_curves(chosen, path, title=title, x_label=args.xlabel,
                               bias_mode=mode, dpi=args.dpi, lang=args.lang,
                               show_title=not args.no_title)
            print(f"\n{F.variant_label(variant, args.lang)} [{variant}]: {len(chosen)} drawn")
            for r in sorted(chosen, key=lambda r: r[0]):
                print("  " + F.describe(r, args.lang))
            print(f"Written: {os.path.abspath(path)}")
        if args.joblib:
            print("\nNote: RCVM in original-code records is the last model's value for each "
                  "configuration; it is shown as stored.")
        return 0

    cfg = C.AppConfig.from_json(args.config)
    if args.data:
        cfg.data.data_path = args.data
    data = E.load_data(cfg, print)
    for trunc, excl, trans in E.preprocess_combinations(cfg):
        values, op, tp = F.normalise_training(cfg, data, trunc, excl, trans)
        stem = F.distribution_file_stem(cfg.data.analyte_name, trunc, tp.exclusion_param, trans,
                                        args.lang)
        path = os.path.join(args.out, f"{stem}.{args.format}")
        F.draw_distribution(values, op, path, dpi=args.dpi, lang=args.lang)
        print(f"{trunc} / {tp.exclusion_param or '-'} / {trans}: skew={op.skewness:.4f}, "
              f"kurt={op.kurtosis:.4f} -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
