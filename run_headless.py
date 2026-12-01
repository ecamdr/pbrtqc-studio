#!/usr/bin/env python3
"""Run a saved configuration without the graphical interface.

Useful for long grids on a server, and for checking that a run started from
the interface and a run started from the command line agree.

    # 1. Set everything up in the GUI, then File > Save configuration
    # 2. Run it here
    python run_headless.py --config pbrtqc_config.json --out results.xlsx

Options given on the command line override the saved configuration, so one
configuration file can serve several analytes or both bias types:

    python run_headless.py -c calcium.json --bias-mode mult -o calcium_mult.xlsx
"""

from __future__ import annotations

import argparse
import sys
import time

from gui import config as C
from gui import engine as E


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-c", "--config", required=True,
                   help="configuration file saved from the interface (JSON)")
    p.add_argument("-o", "--out", default="results.xlsx",
                   help="Excel workbook to write (default: results.xlsx)")
    p.add_argument("--data", help="override the input file path")
    p.add_argument("--analyte", help="override the analyte name")
    p.add_argument("--bias-mode", choices=C.BIAS_MODES,
                   help="override the bias type: add = constant, mult = proportional")
    p.add_argument("--tea", type=float, help="override the total allowable error, in percent")
    p.add_argument("--oof-cv", type=int,
                   help="cross-validation folds for the diagnostic fit metrics (0 is fastest)")
    p.add_argument("--quiet", action="store_true", help="print only the summary")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    cfg = C.AppConfig.from_json(args.config)

    if args.data:
        cfg.data.data_path = args.data
    if args.analyte:
        cfg.data.analyte_name = args.analyte
    if args.bias_mode:
        cfg.bias.bias_mode = args.bias_mode
    if args.tea is not None:
        cfg.bias.tea_percent = args.tea
    if args.oof_cv is not None:
        cfg.run.oof_cv = args.oof_cv

    def log(message: str) -> None:
        if not args.quiet:
            print(message, flush=True)

    def progress(done: int, total: int) -> None:
        if not args.quiet and (done % 10 == 0 or done == total):
            print(f"  {done}/{total} pipelines", flush=True)

    started = time.time()
    data = E.load_data(cfg, log)
    preprocess_df = E.evaluate_preprocessing(cfg, data, log)

    results = list(E.run_simulation(cfg, data, log, progress, lambda: False))
    if not results:
        print("No pipeline produced a result. Check the log above.", file=sys.stderr)
        return 2

    written = E.export_excel(args.out, results, preprocess_df, cfg, data.summary)

    best = min(results, key=lambda r: r["SumMNPed"])
    print("\nWritten: " + "\n         ".join(written))
    print(f"Pipelines evaluated: {len(results)} in {(time.time() - started) / 60:.1f} minutes")
    print(f"Best SumMNPed: {best['SumMNPed']:,.0f}  "
          f"({best['Model']} | {best['Truncation']} | {best['Handling']} | "
          f"{best['Transformation']} | {best['Moving statistic']} | window {best['Window']})")
    improvement = E.improvement_table(results)
    if not improvement.empty:
        print("\nImprovement over the best traditional configuration:")
        print(improvement.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
