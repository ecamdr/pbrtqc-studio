"""Simulation engine.

This module is a thin driver around the computational core in ``Classes``.
It reproduces, step for step, the call sequence of the original batch script
(``Classes/Runner.py`` -> ``RARTQCBatchRunner.run_single``):

    ProcessingModel(tp)
      -> Normalization_Process(training, "Results")
      -> normality gate on skewness / kurtosis
      -> RegressionCorrection(...)      for each model family
      -> VerifyTestSystematic(...)      for each model family

Nothing here re-implements truncation, transformation, the moving statistic,
the control limits or the detection metric.  Those all remain in
``Classes/Transformation.py`` and ``Classes/Regression.py``, so a run driven
from the graphical interface produces the same numbers as a run driven from
the original script with the same settings.
"""

from __future__ import annotations

import io
import itertools
import os
import time
import traceback
from contextlib import redirect_stdout
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

from Classes import (
    CommonDfColsNames, CommonConfigs, DataLoader,
    TrainingParameters, ControlLimits, ProcessingModel,
)

from .config import AppConfig

# Canonical internal column names.  The core addresses the result column as
# "Results"; the loader renames the user's columns onto these.
CANONICAL = CommonDfColsNames(
    "Sampling_Time", "Gender", "Age", "Admission", "Results")


class Cancelled(Exception):
    """Raised inside the worker thread when the user asks it to stop."""


# --------------------------------------------------------------------------
# Hyperparameter values that cannot live in JSON as-is
# --------------------------------------------------------------------------
def resolve_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """Turn 'logspace(a, b, n)' / 'linspace(a, b, n)' strings into arrays.

    Search grids such as RidgeCV's ``alphas`` are naturally written as a
    NumPy call.  Storing them as a short string keeps the saved configuration
    readable and round-trippable through JSON.
    """
    out: Dict[str, Any] = {}
    for key, value in (params or {}).items():
        if isinstance(value, str):
            text = value.strip().replace(" ", "")
            for name, fn in (("logspace(", np.logspace), ("linspace(", np.linspace)):
                if text.startswith(name) and text.endswith(")"):
                    args = [float(x) for x in text[len(name):-1].split(",")]
                    value = fn(args[0], args[1], int(args[2]))
                    break
        elif isinstance(value, dict):
            value = resolve_params(value)
        out[key] = value
    return out


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
@dataclass
class LoadedData:
    loader: DataLoader
    configs: CommonConfigs
    summary: Dict[str, Any]


def load_data(cfg: AppConfig, log: Callable[[str], None]) -> LoadedData:
    """Read the extract, apply the exclusions and split it into partitions.

    Delegates to ``Classes.DataImport.DataLoader`` unchanged, so filtering,
    the whole-day rule and the training/test split behave exactly as in the
    published analysis.
    """
    d = cfg.data
    if not d.data_path or not os.path.isfile(d.data_path):
        raise FileNotFoundError(f"Data file not found: {d.data_path!r}")

    source_cols = CommonDfColsNames(
        d.col_sampling_time, d.col_gender, d.col_age, d.col_admission, d.col_result)

    age_filter: Tuple = (int(d.age_min),) if not d.age_max else (int(d.age_min), int(d.age_max))

    configs = CommonConfigs(
        selected_analyte=d.analyte_name,
        output_path=os.path.join(cfg.run.output_dir, d.analyte_name),
        icu_filter=list(d.admission_filters.get("icu", [])),
        inpatient_filter=list(d.admission_filters.get("inpatient", [])),
        emergency_filter=list(d.admission_filters.get("emergency", [])),
        outpatient_filter=list(d.admission_filters.get("outpatient", [])),
        column_for_sorting=CANONICAL.sampling_time,
        target_population=d.target_population,
        lower_measurement_limit=float(d.lower_measurement_limit),
        upper_measurement_limit=float(d.upper_measurement_limit),
        allocation_ratio=float(d.training_ratio),
        age_filter=age_filter,
        ppd=int(d.results_per_day),
        tea=float(cfg.bias.tea_percent) / 100.0,
    )

    loader = DataLoader(source_cols, CANONICAL, configs, d.male_label, d.female_label)

    log(f"Reading {os.path.basename(d.data_path)} ...")
    # The loader prints diagnostics of its own; they are swallowed here and
    # replaced by the tidy summary below.
    with redirect_stdout(io.StringIO()):
        loader.Read_DataFrame(
            prepared_df_before=bool(d.already_prepared),
            df_path=d.data_path,
            save=bool(d.save_prepared_csv),
        )

    whole, train, test = loader.df_org_whole, loader.df_org_training, loader.df_org_test
    res = CANONICAL.result
    period = ""
    if CANONICAL.sampling_time in whole.columns:
        times = pd.to_datetime(whole[CANONICAL.sampling_time], errors="coerce")
        if times.notna().any():
            period = (f"{times.min():%d.%m.%Y} - {times.max():%d.%m.%Y}")

    summary = {
        "n_total": int(len(whole)),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "days_total": int(len(whole)) // configs.ppd,
        "days_train": int(len(train)) // configs.ppd,
        "days_test": int(len(test)) // configs.ppd,
        "min": float(whole[res].min()) if len(whole) else float("nan"),
        "max": float(whole[res].max()) if len(whole) else float("nan"),
        "mean": float(whole[res].mean()) if len(whole) else float("nan"),
        "median": float(whole[res].median()) if len(whole) else float("nan"),
        "period": period,
    }
    log(f"Loaded {summary['n_total']:,} results "
        f"({summary['n_train']:,} training / {summary['n_test']:,} test, "
        f"{summary['days_total']} simulated days).")
    return LoadedData(loader=loader, configs=configs, summary=summary)


# --------------------------------------------------------------------------
# Pre-processing grid
# --------------------------------------------------------------------------
def preprocess_combinations(cfg: AppConfig) -> List[Tuple[str, str, str]]:
    """Distinct (truncation, handling rule, transformation) triples.

    Without truncation the handling rule has nothing to act on — the core
    blanks it in ``TrainingParameters.__post_init__`` — so those rows are
    de-duplicated here rather than being evaluated twice.
    """
    pp = cfg.preprocess
    seen, combos = set(), []
    exclusions = pp.exclusions or ["Dışlama"]
    for trunc, excl, trans in itertools.product(
            pp.truncations, exclusions, pp.transformations or ["Transformasyon Yok"]):
        eff_excl = "" if trunc == "Kesme Yok" else excl
        key = (trunc, eff_excl, trans)
        if key not in seen:
            seen.add(key)
            combos.append((trunc, excl, trans))
    return combos


def evaluate_preprocessing(cfg: AppConfig, data: LoadedData,
                           log: Callable[[str], None]) -> pd.DataFrame:
    """Data loss, Yeo-Johnson lambda, skewness and kurtosis per configuration.

    This is the table that decides which configurations survive the normality
    gate, and it is what belongs in supplementary Table S2.
    """
    rows = []
    for trunc, excl, trans in preprocess_combinations(cfg):
        tp = TrainingParameters(
            analyte_name=cfg.data.analyte_name,
            unit=cfg.data.unit,
            truncation_param=trunc,
            exclusion_param=excl,
            limit_RCVg=cfg.preprocess.rcvg_percent,
            mad_k=cfg.preprocess.mad_k,
            transformation_param=trans,
            apply_standard_scaler=cfg.preprocess.apply_standard_scaler,
        )
        process = ProcessingModel(tp)
        with redirect_stdout(io.StringIO()):
            process.Normalization_Process(data.loader.df_org_training, CANONICAL.result)
        op = process.output_params
        passes = (abs(op.kurtosis) <= cfg.preprocess.kurtosis_limit
                  and abs(op.skewness) <= cfg.preprocess.skewness_limit)
        rows.append({
            "Truncation": trunc,
            "Handling": tp.exclusion_param or "-",
            "Transformation": trans,
            "Lower limit": op.LTL,
            "Upper limit": op.UTL,
            "Data loss (%)": op.loss_perc,
            "YJ lambda": op.lambda_value,
            "Skewness": op.skewness,
            "Kurtosis": op.kurtosis,
            "Normality": "pass" if passes else "REJECTED",
        })
    df = pd.DataFrame(rows)
    n_rej = int((df["Normality"] == "REJECTED").sum())
    log(f"Evaluated {len(df)} pre-processing configurations; "
        f"{n_rej} rejected by the normality criterion.")
    return df


# --------------------------------------------------------------------------
# Main simulation
# --------------------------------------------------------------------------
def build_bias_array(cfg: AppConfig) -> np.ndarray:
    """Bias levels as fractions of TEa, zero excluded.

    Mirrors the original ``np.arange(-tea*5, tea*5, tea/4)``.
    """
    tea = float(cfg.bias.tea_percent) / 100.0
    span = float(cfg.bias.tea_multiple)
    step = tea / float(cfg.bias.step_divisor)
    return np.arange(-tea * span, tea * span, step)


def run_simulation(cfg: AppConfig, data: LoadedData,
                   log: Callable[[str], None],
                   progress: Callable[[int, int], None],
                   should_stop: Callable[[], bool]) -> Iterator[Dict[str, Any]]:
    """Evaluate the full grid, yielding one dictionary per pipeline.

    A pipeline is one (truncation, handling rule, transformation, moving
    statistic, window, model family) combination.  Results are yielded as they
    are produced so the interface can fill its table while the run continues.
    """
    bias_array = build_bias_array(cfg)
    combos = preprocess_combinations(cfg)
    movstats = cfg.control.movstats or ["Hareketli Ortalama"]
    windows = cfg.control.windows or [20]
    models = cfg.run.models or [("Geleneksel", {})]

    total = len(combos) * len(movstats) * len(windows) * len(models)
    done = 0
    started = time.time()
    log(f"Grid: {len(combos)} pre-processing x {len(movstats)} moving statistic "
        f"x {len(windows)} window x {len(models)} model = {total} pipelines.")
    log(f"Bias levels: {len(bias_array)} "
        f"({bias_array.min() * 100:+.2f} % to {bias_array.max() * 100:+.2f} % of concentration).")

    for trunc, excl, trans in combos:
        for movstat, window in itertools.product(movstats, windows):
            if should_stop():
                raise Cancelled()

            tp = TrainingParameters(
                analyte_name=cfg.data.analyte_name,
                unit=cfg.data.unit,
                truncation_param=trunc,
                exclusion_param=excl,
                limit_RCVg=cfg.preprocess.rcvg_percent,
                mad_k=cfg.preprocess.mad_k,
                transformation_param=trans,
                apply_standard_scaler=cfg.preprocess.apply_standard_scaler,
                mov_stat_param=movstat,
                block_size=int(window),
                control_limits_config=ControlLimits(
                    cfg.control.control_limit_method,
                    cfg.control.lower_percentile,
                    cfg.control.upper_percentile,
                    cfg.control.k_sigma),
                ppd=int(cfg.data.results_per_day),
                bias_start_in_day=int(cfg.bias.bias_start_in_day),
                bias_array=bias_array,
                tea=float(cfg.bias.tea_percent) / 100.0,
                kurt_limit=cfg.preprocess.kurtosis_limit,
                skew_limit=cfg.preprocess.skewness_limit,
            )
            tag = (f"{trunc} / {tp.exclusion_param or '-'} / {trans} / "
                   f"{movstat} / {window}")

            process = ProcessingModel(tp)
            try:
                with redirect_stdout(io.StringIO()):
                    _out_trunc, out_trans = process.Normalization_Process(
                        data.loader.df_org_training, CANONICAL.result)
            except Exception as exc:
                log(f"  [skipped] {tag}: {exc}")
                done += len(models)
                progress(done, total)
                continue

            op = process.output_params
            if cfg.preprocess.enforce_normality and (
                    abs(op.kurtosis) > tp.kurt_limit or abs(op.skewness) > tp.skew_limit):
                log(f"  [not normal] {tag}: "
                    f"skew={op.skewness:.4f}, kurt={op.kurtosis:.4f} - not simulated")
                done += len(models)
                progress(done, total)
                continue

            # The transformed training target comes straight out of
            # Normalization_Process; re-deriving it here would refit the
            # scaler and re-estimate lambda, which must not happen.
            train_df = data.loader.df_org_training.copy()
            train_df[CANONICAL.result] = out_trans.copy()
            test_df = data.loader.df_org_test

            data_loss = op.loss_perc
            lam = op.lambda_value

            for model_name, model_params in models:
                if should_stop():
                    raise Cancelled()
                t0 = time.time()
                try:
                    with redirect_stdout(io.StringIO()):
                        qc, _resid, oof, _mov, _summary = process.RegressionCorrection(
                            training_df=train_df.copy(),
                            cols_names=CANONICAL,
                            model_name=model_name,
                            model_params=resolve_params(model_params),
                            oof_cv=int(cfg.run.oof_cv),
                        )
                        sum_mnped, curve = process.VerifyTestSystematic(
                            reg_model=qc,
                            test_df=test_df.copy(),
                            res_col=CANONICAL.result,
                            bias_mode=cfg.bias.bias_mode,
                            bias_levels=bias_array,
                            seed=42,
                        )
                except Exception as exc:
                    log(f"  [error] {tag} / {model_name}: {exc}")
                    if os.environ.get("PBRTQC_DEBUG"):
                        log(traceback.format_exc())
                    done += 1
                    progress(done, total)
                    continue

                op = process.output_params
                yield {
                    "Analyte": cfg.data.analyte_name,
                    "Bias type": cfg.bias.bias_mode,
                    "SumMNPed": float(sum_mnped),
                    "RCVM": float(op.RCVM_overall) if op.RCVM_overall is not None else np.nan,
                    "RCVQ": float(op.RCVQ_overall) if op.RCVQ_overall is not None else np.nan,
                    "Data loss (%)": data_loss,
                    "Truncation": trunc,
                    "Handling": tp.exclusion_param or "-",
                    "Transformation": trans,
                    "Moving statistic": movstat,
                    "Window": int(window),
                    "Model": model_name,
                    "Lower truncation limit": op.LTL,
                    "Upper truncation limit": op.UTL,
                    "LCL": op.LCL,
                    "UCL": op.UCL,
                    "False positive rate (days)": op.false_positive_rate_days,
                    "YJ lambda": lam,
                    "Skewness": op.skewness,
                    "Kurtosis": op.kurtosis,
                    "Seconds": round(time.time() - t0, 1),
                    "_curve": curve,
                    "_oof": oof or {},
                }
                done += 1
                progress(done, total)

    log(f"Finished {done} of {total} pipelines in "
        f"{(time.time() - started) / 60:.1f} minutes.")


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def results_frame(results: List[Dict[str, Any]]) -> pd.DataFrame:
    """Tidy table of every evaluated pipeline, best detection first."""
    if not results:
        return pd.DataFrame()
    df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")}
                       for r in results])
    return df.sort_values("SumMNPed", ascending=True).reset_index(drop=True)


def improvement_table(results: List[Dict[str, Any]]) -> pd.DataFrame:
    """Percentage reduction in SumMNPed of each model family.

    The reference is the best configuration reachable without a regression
    step, i.e. the lowest SumMNPed among the 'Geleneksel' (traditional) rows,
    which is how the contribution of regression adjustment is defined.
    """
    df = results_frame(results)
    if df.empty or "Model" not in df:
        return pd.DataFrame()
    traditional = df[df["Model"] == "Geleneksel"]
    if traditional.empty:
        return pd.DataFrame()
    reference = float(traditional["SumMNPed"].min())
    rows = []
    for model, group in df.groupby("Model", sort=False):
        best = float(group["SumMNPed"].min())
        rows.append({
            "Model": model,
            "Best SumMNPed": best,
            "Reference (traditional)": reference,
            "Improvement (%)": (reference - best) / reference * 100.0 if reference else np.nan,
        })
    return (pd.DataFrame(rows)
            .sort_values("Improvement (%)", ascending=False)
            .reset_index(drop=True))


def _settings_frame(cfg: AppConfig, summary: Optional[Dict[str, Any]]) -> pd.DataFrame:
    """Every setting that produced the run, so the workbook is self-documenting."""
    rows = []
    for section in ("data", "preprocess", "control", "bias", "run"):
        obj = getattr(cfg, section)
        for key, value in vars(obj).items():
            if key == "models":
                value = ", ".join(name for name, _ in value)
            rows.append({"Section": section, "Setting": key, "Value": str(value)})
    if summary:
        for key, value in summary.items():
            rows.append({"Section": "cohort", "Setting": key, "Value": str(value)})
    return pd.DataFrame(rows)


def export_excel(path: str, results: List[Dict[str, Any]],
                 preprocess_df: Optional[pd.DataFrame],
                 cfg: AppConfig, summary: Optional[Dict[str, Any]]) -> List[str]:
    """Write results, the improvement table, Table S2, the settings and the curves.

    A run can take hours, so this never fails for want of a writer library.
    XlsxWriter is tried first, then openpyxl; if neither is installed the four
    sheets are written as CSV files beside the requested path, which lose only
    the sheet grouping.  The Curves sheet holds MNPed at each bias level for
    every pipeline (linked by '#'). The list of files actually written is returned.
    """
    # '#' links a pipeline row to its curve; the GUI sets it as results
    # arrive, the headless runner does not.
    for i, r in enumerate(results):
        r.setdefault("#", i)

    from .figures import curves_frame
    sheets = {
        "Pipelines": results_frame(results),
        "Improvement": improvement_table(results),
        "Pre-processing": preprocess_df if preprocess_df is not None else pd.DataFrame(),
        "Settings": _settings_frame(cfg, summary),
        # MNPed at every bias level, so the bias-detection figure can be
        # redrawn from the workbook alone (Figures tab / make_figures.py).
        "Curves": curves_frame(results, build_bias_array(cfg)),
    }
    if sheets["Pipelines"].empty:
        sheets["Pipelines"] = pd.DataFrame({"note": ["no results"]})

    last_error: Optional[Exception] = None
    for engine in ("xlsxwriter", "openpyxl"):
        try:
            with pd.ExcelWriter(path, engine=engine) as writer:
                for name, frame in sheets.items():
                    if not frame.empty:
                        frame.to_excel(writer, sheet_name=name, index=False)
            return [path]
        except ImportError as exc:        # engine not installed
            last_error = exc
        except ValueError as exc:         # pandas: unknown engine
            last_error = exc

    # Neither Excel writer is available: fall back to CSV rather than lose a run.
    stem = os.path.splitext(path)[0]
    written = []
    for name, frame in sheets.items():
        if frame.empty:
            continue
        csv_path = f"{stem}_{name.lower().replace(' ', '_').replace('-', '_')}.csv"
        frame.to_csv(csv_path, index=False, encoding="utf-8-sig")
        written.append(csv_path)
    if not written:
        raise RuntimeError(f"Nothing to write, and no Excel engine available ({last_error})")
    return written
