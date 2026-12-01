"""Publication figures, drawn by the original ``Classes.PlotManager.Plotter``.

Two figures are produced exactly as the batch scripts produced them for the
journal submissions:

* ``Plotter.Plot_Bias_Curve`` - bias-detection curves (MNPed against bias),
  best k pipelines plus the best traditional pipeline, with the TEa band,
  the red-green background and the MNPed labels at +/-TEa.
* ``Plotter.Plot_Distribution_Data`` - histogram of the transformed,
  standardised training distribution with data loss, kurtosis, skewness and
  the Yeo-Johnson lambda.

Nothing in ``Classes`` is modified.  This module only (a) assembles the
7-element record the plotter expects,

    (sum_MNPed, med_df, output_params, bias_array, common_configs,
     train_params, add_info)

from one of three sources, (b) selects the pipelines the same way
``RARTQCBatchRunner.run_the_bests`` does, and (c) calls the plotter with the
interactive ``plt.show()`` suppressed so it can run inside the GUI.

Record sources
--------------
1. the current run held in memory by the GUI,
2. a workbook exported by this application (needs the ``Curves`` sheet,
   written by ``engine.export_excel`` from this version on),
3. a ``Bias Curves Infos`` folder of ``info_<mode>_*.joblib`` files written
   by the original batch code (``02_kod_ORJINAL``) - this reproduces the
   published figures.

A ``*_performances.xlsx`` written by the original ``main.py`` holds only one
summary row per pipeline, not the 40-point curve, so it cannot be plotted
on its own; use its ``Bias Curves Infos`` folder instead.
"""

from __future__ import annotations

import contextlib
import glob
import os
import re
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

Record = Tuple[Any, ...]

CONVENTIONAL_NAMES = ("konvansiyonel", "konvensiyonel", "geleneksel", "conventional")
CURVE_COLUMNS = ["Npeds_min", "Npeds_median", "Npeds_mean", "Npeds_95NPed", "Npeds_max"]
FIGURE_FORMATS = ["png", "tiff", "pdf", "svg", "eps"]
_AGG_SET = False


# --------------------------------------------------------------------------
# Figure language (Turkish = the original figures, English = the manuscript)
# --------------------------------------------------------------------------
LANGUAGES = {"Türkçe": "tr", "English": "en"}

# Configuration names as they appear in the legend.  English terms follow
# the manuscript (makale_metni.docx): exclusion, winsorisation, RCVg, EWMA,
# moving median, no transformation, traditional, ...
EN_TERMS = {
    # truncation
    "Kesme Yok": "No truncation",
    "%1-%99": "1st-99th percentile",
    "%5-%95": "5th-95th percentile",
    "RDDg": "RCVg",
    "MAD": "MAD",
    "ÇAA": "IQR",
    # out-of-limit handling
    "Dışlama": "Exclusion",
    "Winsorizasyon": "Winsorisation",
    # transformation
    "Transformasyon Yok": "No transformation",
    "Yeo-Johnson": "Yeo-Johnson",
    "Ln": "ln",
    "Log10": "log10",
    "Karekök": "Square root",
    # moving statistic
    "Hareketli Ortalama": "Moving average",
    "Hareketli Medyan": "Moving median",
    "ÜAHO": "EWMA",
    "Hareketli SS": "Moving SD",
}
EN_MODELS = {
    "Geleneksel": "Traditional",
    "Konvansiyonel": "Traditional",
    "Lineer": "OLS",
    "RidgeCV": "Ridge",
    "LassoCV": "Lasso",
    "ElasticNetCV": "Elastic net",
    "BayesianRidge": "Bayesian ridge",
    "Huber": "Huber",
    "Hgb": "HGB",
    "Xgboost": "XGBoost",
    "Stack_Ridge_Hgb_Xgb": "Stacked (Ridge+HGB+XGB)",
}
ANALYTE_TR_EN = {"Kalsiyum": "Calcium", "Sodyum": "Sodium", "Kreatinin": "Creatinine"}
ANALYTE_EN_TR = {v: k for k, v in ANALYTE_TR_EN.items()}

# Text written inside Classes/PlotManager.py itself; replaced when the
# figure is saved, so the plotting code stays untouched.
_EN_FIXED_TEXT = [
    (re.compile(r"\(pencere=(\d+)\)"), r"(window=\1)"),
    (re.compile(r"TEa : \[%(-?[\d.]+), %(-?[\d.]+)\]"), r"TEa: [\1 %, \2 %]"),
    (re.compile(r"Veri Kaybı= %(-?[\d.]+)"), r"Data loss: \1 %"),
    (re.compile(r"Basıklık:"), "Kurtosis:"),
    (re.compile(r"Çarpıklık:"), "Skewness:"),
]


def lang_code(value: Optional[str]) -> str:
    """'Türkçe'/'English'/'tr'/'en' -> 'tr' or 'en' (default 'tr')."""
    v = (value or "tr").strip()
    return LANGUAGES.get(v, v.lower() if v.lower() in ("tr", "en") else "tr")


def analyte_label(analyte: str, lang: str) -> str:
    if lang == "en":
        return ANALYTE_TR_EN.get(analyte, analyte)
    return ANALYTE_EN_TR.get(analyte, analyte)


def term(value: Any, lang: str) -> Any:
    if lang != "en" or not isinstance(value, str):
        return value
    return EN_TERMS.get(value, value)


def translate_records(records: Sequence[Record], lang: str) -> List[Record]:
    """Copies of the records with names in the chosen language.

    Only labels change (analyte, configuration names, model name); the
    numbers and curves are the same objects.  The originals are not modified.
    """
    lang = lang_code(lang)
    out: List[Record] = []
    for rec in records:
        cc = dict(rec[4])
        cc["selected_analyte"] = analyte_label(str(cc.get("selected_analyte", "")), lang)
        tp = dict(rec[5])
        info = dict(rec[6]) if len(rec) > 6 and isinstance(rec[6], dict) else {}
        if lang == "en":
            for key in ("truncation_param", "exclusion_param", "transformation_param",
                        "mov_stat_param"):
                tp[key] = term(tp.get(key), lang)
            model = info.get("Model", "Model")
            info["Model"] = EN_MODELS.get(model, model)
        out.append((rec[0], rec[1], rec[2], rec[3], cc, tp, info) + tuple(rec[7:]))
    return out


@contextlib.contextmanager
def _figure_language(lang: str):
    """Translate the fixed Turkish text of PlotManager at save time."""
    if lang_code(lang) != "en":
        yield
        return
    import matplotlib.figure
    from matplotlib.text import Text

    original = matplotlib.figure.Figure.savefig

    def savefig(fig, *args, **kwargs):
        for t in fig.findobj(Text):
            text = t.get_text()
            new = text
            for pattern, repl in _EN_FIXED_TEXT:
                new = pattern.sub(repl, new)
            if new != text:
                t.set_text(new)
        return original(fig, *args, **kwargs)

    matplotlib.figure.Figure.savefig = savefig
    try:
        yield
    finally:
        matplotlib.figure.Figure.savefig = original


@contextlib.contextmanager
def _hide_title(hide: bool):
    """Drop the axes title at save time, leaving no empty band above the plot.

    ``Plot_Bias_Curve`` always calls ``ax.set_title``; hiding the title text
    (instead of passing an empty string) also takes it out of the tight
    bounding box, so the saved figure starts at the top of the plot frame.
    """
    if not hide:
        yield
        return
    import matplotlib.figure

    original = matplotlib.figure.Figure.savefig

    def savefig(fig, *args, **kwargs):
        for ax in fig.get_axes():
            for t in (ax.title, getattr(ax, "_left_title", None),
                      getattr(ax, "_right_title", None)):
                if t is not None:
                    t.set_visible(False)
        if getattr(fig, "_suptitle", None) is not None:
            fig._suptitle.set_visible(False)
        return original(fig, *args, **kwargs)

    matplotlib.figure.Figure.savefig = savefig
    try:
        yield
    finally:
        matplotlib.figure.Figure.savefig = original


# --------------------------------------------------------------------------
# Running the original plotter quietly
# --------------------------------------------------------------------------
@contextlib.contextmanager
def _quiet_pyplot(savefig_dpi: Optional[int] = None):
    """Non-interactive backend, no-op ``plt.show``, optional default save dpi.

    ``Plotter`` calls ``plt.show()`` after every figure.  Inside a Tkinter
    application that would open a second, blocking window, so it is replaced
    by a no-op for the duration of the call.  ``Plot_Distribution_Data`` saves
    with matplotlib's default resolution; ``savefig_dpi`` sets that default
    without touching the function itself.
    """
    import matplotlib
    import matplotlib.pyplot as plt

    # The pyplot backend is left on Agg afterwards: the GUI never uses pyplot
    # itself (its own plots go through FigureCanvasTkAgg), and these figures
    # are drawn on a worker thread, where an interactive backend must not be
    # touched.
    # switch_backend("Agg") is used rather than get_backend(): the latter
    # would first auto-resolve an interactive backend, probing for a running
    # Tk mainloop from this (worker) thread.
    global _AGG_SET
    if not _AGG_SET:
        plt.switch_backend("Agg")
        _AGG_SET = True
    old_show = plt.show
    old_dpi = matplotlib.rcParams["savefig.dpi"]
    plt.show = lambda *a, **k: None
    if savefig_dpi:
        matplotlib.rcParams["savefig.dpi"] = savefig_dpi
    try:
        yield plt
    finally:
        plt.show = old_show
        matplotlib.rcParams["savefig.dpi"] = old_dpi


def _plotter():
    from Classes.PlotManager import Plotter
    return Plotter()


# --------------------------------------------------------------------------
# Records from the three sources
# --------------------------------------------------------------------------
def _record(sum_mnped: float, curve: pd.DataFrame, rcvm: float, bias_array: np.ndarray,
            analyte: str, tea_fraction: float, truncation: str, exclusion: str,
            transformation: str, movstat: str, window: int, model: str,
            extra: Optional[Dict[str, Any]] = None) -> Record:
    """Build the 7-tuple that ``Plot_Bias_Curve`` unpacks."""
    output_params = SimpleNamespace(RCVM_overall=rcvm)
    common_configs = {"selected_analyte": analyte, "tea": tea_fraction}
    train_params = {
        "truncation_param": truncation,
        "exclusion_param": "" if exclusion in (None, "-", "nan") else exclusion,
        "transformation_param": transformation,
        "mov_stat_param": movstat,
        "block_size": int(window),
        "tea": tea_fraction,
        "bias_array": np.asarray(bias_array, dtype=float),
    }
    add_info = {"Model": model}
    if extra:
        add_info.update(extra)
    return (float(sum_mnped), curve, output_params, np.asarray(bias_array, dtype=float),
            common_configs, train_params, add_info)


def records_from_results(results: Sequence[Dict[str, Any]], analyte: str,
                         tea_percent: float, bias_array: np.ndarray,
                         indices: Optional[Iterable[int]] = None) -> List[Record]:
    """Records from the GUI's in-memory results (``engine.run_simulation``).

    The GUI engine reads RCVM straight after each model is evaluated, so the
    RCVM shown in the legend belongs to that pipeline's own model.
    """
    chosen = list(range(len(results))) if indices is None else list(indices)
    out: List[Record] = []
    for i in chosen:
        if i < 0 or i >= len(results):
            continue
        r = results[i]
        curve = r.get("_curve")
        if curve is None:
            continue
        out.append(_record(
            r["SumMNPed"], curve, r.get("RCVM", np.nan), bias_array, analyte,
            float(tea_percent) / 100.0, r["Truncation"], r["Handling"],
            r["Transformation"], r["Moving statistic"], r["Window"], r["Model"],
            {"#": r.get("#", i), "Source": "current run"}))
    return out


def records_from_workbook(path: str) -> Tuple[List[Record], Dict[str, Any]]:
    """Records from a workbook exported by this application.

    Requires the ``Curves`` sheet.  Returns the records and the run metadata
    (analyte, bias mode, TEa) read from the ``Settings`` sheet.
    """
    sheets = pd.read_excel(path, sheet_name=None)
    if "Curves" not in sheets:
        raise ValueError(
            "This workbook has no 'Curves' sheet, so the bias-detection curves are not in it.\n\n"
            "A performances workbook holds one summary row per pipeline; the curve itself "
            "(MNPed at each of the 40 bias levels) is needed for the figure.\n\n"
            "- Workbooks exported by the original main.py: use the matching "
            "'Bias Curves Infos' folder (joblib) instead.\n"
            "- Workbooks exported by an earlier version of this app: run the grid again "
            "and export; the export now includes the curves.")
    pipes = sheets["Pipelines"]
    curves = sheets["Curves"]
    settings = sheets.get("Settings", pd.DataFrame(columns=["Section", "Setting", "Value"]))
    lookup = {(str(a), str(b)): v for a, b, v in
              settings[["Section", "Setting", "Value"]].itertuples(index=False)}

    analyte = str(lookup.get(("data", "analyte_name"),
                             pipes["Analyte"].iloc[0] if "Analyte" in pipes else "Analyte"))
    bias_mode = str(lookup.get(("bias", "bias_mode"),
                               pipes["Bias type"].iloc[0] if "Bias type" in pipes else "add"))
    tea_percent = float(lookup.get(("bias", "tea_percent"), np.nan))
    if not np.isfinite(tea_percent):
        raise ValueError("TEa could not be read from the 'Settings' sheet.")

    out: List[Record] = []
    groups = {k: g.sort_values("Level") for k, g in curves.groupby("#")}
    for _, row in pipes.iterrows():
        key = row["#"]
        if key not in groups:
            continue
        g = groups[key]
        curve = g[["Bias"] + CURVE_COLUMNS].rename(columns={"Bias": "bias"}).reset_index(drop=True)
        out.append(_record(
            row["SumMNPed"], curve, row.get("RCVM", np.nan),
            g["Bias level (fraction)"].to_numpy(dtype=float), analyte, tea_percent / 100.0,
            row["Truncation"], row["Handling"], row["Transformation"],
            row["Moving statistic"], row["Window"], row["Model"],
            {"#": int(key), "Source": os.path.basename(path)}))
    meta = {"analyte": analyte, "bias_mode": bias_mode, "tea_percent": tea_percent}
    return out, meta


def detect_joblib_modes(folder: str) -> List[str]:
    modes = set()
    for p in glob.glob(os.path.join(folder, "info_*_*.joblib")):
        name = os.path.basename(p)
        modes.add(name.split("_", 2)[1])
    return sorted(modes)


def records_from_joblib_dir(folder: str, bias_mode: Optional[str] = None,
                            log: Callable[[str], None] = print
                            ) -> Tuple[List[Record], Dict[str, Any]]:
    """Records saved by the original batch code (``Runner.run_single``).

    These are the records ``run_the_bests`` plotted for the publications.
    Note: the original ``Runner`` stored one shared ``output_params`` object
    per configuration, so the RCVM in these records is the value of the last
    model evaluated for that configuration, not necessarily the plotted
    model's own value (see ``kisaltma_gui_kod_ve_rcvm_bulgusu.md``).  The
    figure is drawn from the records as they are; nothing is corrected here.
    """
    import joblib

    modes = detect_joblib_modes(folder)
    if not modes:
        raise FileNotFoundError(f"No info_<mode>_*.joblib files in:\n{folder}")
    if bias_mode is None:
        if len(modes) > 1:
            raise ValueError(f"Several bias modes in this folder ({', '.join(modes)}); choose one.")
        bias_mode = modes[0]
    files = sorted(glob.glob(os.path.join(folder, f"info_{bias_mode}_*.joblib")))
    if not files:
        raise FileNotFoundError(f"No info_{bias_mode}_*.joblib files in:\n{folder}")

    out: List[Record] = []
    for path in files:
        try:
            out.extend(joblib.load(path))
        except Exception as exc:
            log(f"[load error] {os.path.basename(path)}: {exc}")
    if not out:
        raise ValueError("None of the joblib files could be read.")
    cc = out[0][4]
    meta = {"analyte": cc.get("selected_analyte", "Analyte"), "bias_mode": bias_mode,
            "tea_percent": float(cc.get("tea", np.nan)) * 100.0, "n_files": len(files)}
    return out, meta


# --------------------------------------------------------------------------
# Selection - mirrors RARTQCBatchRunner.run_the_bests
# --------------------------------------------------------------------------
def _score(rec: Record) -> float:
    try:
        return float(rec[0])
    except (TypeError, ValueError):
        return np.inf


def is_conventional(rec: Record) -> bool:
    meta = rec[6] if len(rec) > 6 and isinstance(rec[6], dict) else {}
    name = str(meta.get("Model", "")).lower()
    return any(s in name for s in CONVENTIONAL_NAMES)


def _exclusion(rec: Record) -> str:
    tp = rec[5] if len(rec) > 5 and isinstance(rec[5], dict) else {}
    return str(tp.get("exclusion_param", "") or "")


def select_best(records: Sequence[Record], k: int = 5, no_exclusion: bool = False,
                add_best_conventional: bool = True) -> List[Record]:
    """Best ``k`` by ∑MNPed (non-zero, finite), plus the best traditional one.

    ``no_exclusion=False`` reproduces ``*_Top5_AllNonZero(+BestConv)``,
    ``no_exclusion=True`` reproduces ``*_Top5_NoDisExcl(+BestConv)`` (only
    configurations without the 'Dışlama' rule, i.e. no data loss).
    """
    all_recs = [r for r in records if np.isfinite(_score(r))]
    filtered = [r for r in all_recs if "Dışlama" not in _exclusion(r) and _score(r) != 0.0]
    pool = filtered if no_exclusion else all_recs

    top = sorted((r for r in pool if _score(r) != 0.0), key=_score)[:k]
    if not add_best_conventional:
        return top

    best_conv_all = min((r for r in all_recs if is_conventional(r) and _score(r) != 0.0),
                        key=_score, default=None)
    if no_exclusion:
        best_conv_f = min((r for r in filtered if is_conventional(r)), key=_score, default=None)
        conv = best_conv_f if best_conv_f is not None else best_conv_all
    else:
        conv = best_conv_all
    if conv is not None and not any(conv is r for r in top):
        top = top + [conv]
    return top


def score_outside_tea(rec: Record, bias_mode: str) -> float:
    """Sum of median NPed over the bias levels outside TEa (smaller is better).

    A line-for-line copy of ``record_score`` in the original
    ``RARTQCBatchRunner.run_the_bests_out_of_tea``, kept unchanged so that the
    published *_TeaOutside figures are reproduced.

    Note on units, reproduced as in the original: the records store TEa and
    the bias levels as fractions (e.g. tea = 0.115).  For ``add`` the
    threshold is |tea|, i.e. |bias| > TEa.  For ``mult`` the original divides
    TEa by 100 once more (t = 0.00115), so every non-zero bias level counts as
    "outside TEa" and the ranking reduces to the sum over the whole curve.
    """
    _, med_df, _output_params, bias_array, _, train_params, _ = tuple(rec)[:7]
    biases = np.asarray(train_params.get("bias_array", bias_array), dtype=float)
    try:
        npeds = med_df["Npeds_median"].to_numpy(dtype=float)
    except Exception:
        npeds = np.asarray(med_df["Npeds_median"], dtype=float)
    if len(npeds) != len(biases) or len(npeds) == 0:
        return np.nan
    tea_raw = train_params.get("tea", 0.0)
    try:
        tea_val = float(str(tea_raw).replace(",", "."))
    except Exception:
        tea_val = 0.0
    if bias_mode == "add":
        t = abs(tea_val)
    elif bias_mode == "mult":
        t = abs(tea_val) / 100.0
        biases = biases / 100.0 if np.max(np.abs(biases)) > 1.0 else biases
    else:
        t = abs(tea_val)
    mask = (biases < -t) | (biases > t)
    if not np.any(mask):
        return np.nan
    return float(np.nansum(npeds[mask]))


def select_best_outside_tea(records: Sequence[Record], bias_mode: str, k: int = 5,
                            no_exclusion: bool = False,
                            add_best_conventional: bool = True) -> List[Record]:
    """Best ``k`` by the outside-TEa score, plus the best traditional one.

    Mirrors ``run_the_bests_out_of_tea``: ``no_exclusion=False`` gives
    ``*_Top5_All_TeaOutside(+BestConv)``, ``True`` gives
    ``*_Top5_NoDis_TeaOutside(+BestConv)``.  Unlike the ∑MNPed rule, records
    with ∑MNPed = 0 are not removed here (as in the original).
    """
    scores = {id(r): score_outside_tea(r, bias_mode) for r in records}

    def key(r):
        return scores[id(r)]

    all_recs = list(records)
    filtered = [r for r in all_recs
                if "Dışlama" not in _exclusion(r) and np.isfinite(key(r))]
    pool = filtered if no_exclusion else all_recs
    top = sorted((r for r in pool if np.isfinite(key(r))), key=key)[:k]
    if not add_best_conventional:
        return top
    best_all = min((r for r in all_recs if is_conventional(r) and np.isfinite(key(r))),
                   key=key, default=None)
    if no_exclusion:
        best_f = min((r for r in filtered if is_conventional(r)), key=key, default=None)
        conv = best_f if best_f is not None else best_all
    else:
        conv = best_all
    if conv is not None and not any(conv is r for r in top):
        top = top + [conv]
    return top


# The four figures the original batch code wrote per analyte and bias type.
VARIANTS = ["AllNonZero", "NoDisExcl", "All_TeaOutside", "NoDis_TeaOutside"]
VARIANT_LABELS = {
    "AllNonZero": "Ranked by total ∑MNPed - all pipelines",
    "NoDisExcl": "Ranked by total ∑MNPed - no data loss (without 'Dışlama')",
    "All_TeaOutside": "Ranked by MNPed outside TEa - all pipelines",
    "NoDis_TeaOutside": "Ranked by MNPed outside TEa - no data loss (without 'Dışlama')",
}
VARIANT_LABELS_EN = {
    "AllNonZero": "Ranked by total ∑MNPed - all pipelines",
    "NoDisExcl": "Ranked by total ∑MNPed - no data loss (without exclusion)",
    "All_TeaOutside": "Ranked by MNPed outside TEa - all pipelines",
    "NoDis_TeaOutside": "Ranked by MNPed outside TEa - no data loss (without exclusion)",
}
# The same four figures laid out as ranking (rows) x pipeline pool (columns),
# which is how the interface shows them.
VARIANT_GRID = {
    ("sum", "all"): "AllNonZero",
    ("sum", "noloss"): "NoDisExcl",
    ("outside", "all"): "All_TeaOutside",
    ("outside", "noloss"): "NoDis_TeaOutside",
}


def variant_label(variant: str, lang: str = "tr") -> str:
    """Readable name of a figure variant (file names keep the original tag)."""
    labels = VARIANT_LABELS_EN if lang_code(lang) == "en" else VARIANT_LABELS
    return labels.get(variant, variant)


def select_variant(records: Sequence[Record], variant: str, bias_mode: str, k: int = 5,
                   add_best_conventional: bool = True) -> List[Record]:
    if variant == "AllNonZero":
        return select_best(records, k, False, add_best_conventional)
    if variant == "NoDisExcl":
        return select_best(records, k, True, add_best_conventional)
    if variant == "All_TeaOutside":
        return select_best_outside_tea(records, bias_mode, k, False, add_best_conventional)
    if variant == "NoDis_TeaOutside":
        return select_best_outside_tea(records, bias_mode, k, True, add_best_conventional)
    raise ValueError(f"Unknown figure variant: {variant}")


def variant_title(analyte: str, bias_mode: str, k: int, variant: str, lang: str = "tr") -> str:
    """Titles of the original figures (Turkish) or their English versions."""
    lang = lang_code(lang)
    name = analyte_label(analyte, lang)
    no_loss = variant in ("NoDisExcl", "NoDis_TeaOutside")
    outside = variant in ("All_TeaOutside", "NoDis_TeaOutside")
    if lang == "en":
        kind = "constant" if bias_mode == "add" else "proportional"
        rank = ", ranked outside TEa" if outside else ""
        title = f"{name}, {kind} bias{rank}: best {k} + traditional"
        return title + (" (no data loss)" if no_loss else "")
    prefix = "Sabit" if bias_mode == "add" else "Orantısal"
    middle = "TEa Dışı Performansa Göre " if outside else ""
    title = f"{name} {middle}{prefix} Bias Eğrileri: İlk {k} + Geleneksel"
    return title + (" (Veri Kaybı Olmadan)" if no_loss else "")


def variant_file_stem(analyte: str, k: int, variant: str, lang: str = "tr") -> str:
    """``<analyte>_Top<k>_<variant>(+BestConv)`` as in ``Output/The Besties``."""
    suffix = "_EN" if lang_code(lang) == "en" else ""
    return f"{analyte}_Top{k}_{variant}(+BestConv){suffix}"


def describe(rec: Record, lang: str = "tr") -> str:
    """One line per record, matching the legend text of the figure."""
    if lang_code(lang) == "en":
        rec = translate_records([rec], "en")[0]
    tp, info = rec[5], rec[6]
    excl = f"({tp['exclusion_param']})" if tp.get("exclusion_param") not in (None, "") else ""
    rcvm = getattr(rec[2], "RCVM_overall", np.nan)
    return (f"∑MNPed {rec[0]:.0f}; RCVM {rcvm:.2f}; {tp['truncation_param']}{excl} -> "
            f"{tp['transformation_param']} -> {info.get('Model', '?')} -> "
            f"{tp['mov_stat_param']} (window {tp['block_size']})")


def default_title(analyte: str, bias_mode: str, k: int, no_exclusion: bool,
                  lang: str = "tr") -> str:
    """The title ``run_the_bests`` used (Turkish) or its English version."""
    lang = lang_code(lang)
    name = analyte_label(analyte, lang)
    if lang == "en":
        kind = "constant" if bias_mode == "add" else "proportional"
        title = f"{name}, {kind} bias: best {k} + traditional"
        if no_exclusion:
            title += " (no data loss)"
        return title
    prefix = "Sabit" if bias_mode == "add" else "Orantısal"
    title = f"{name} {prefix} Bias Eğrileri: İlk {k} + Geleneksel"
    if no_exclusion:
        title += " (Veri Kaybı Olmadan)"
    return title


def default_file_stem(analyte: str, bias_mode: str, k: int, no_exclusion: bool,
                      lang: str = "tr") -> str:
    """The file name ``run_the_bests`` used, prefixed with the bias mode.

    English figures get an ``_EN`` suffix so both versions can sit side by side.
    """
    tag = f"Top{k}_NoDisExcl(+BestConv)" if no_exclusion else f"Top{k}_AllNonZero(+BestConv)"
    suffix = "_EN" if lang_code(lang) == "en" else ""
    return f"{analyte}_{bias_mode}_{tag}{suffix}"


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
def draw_bias_curves(records: Sequence[Record], out_path: str, *, title: Optional[str] = None,
                     x_label: str = "Bias (%)", bias_mode: str = "add", dpi: int = 300,
                     preview_path: Optional[str] = None, preview_dpi: int = 80,
                     lang: str = "tr", show_title: bool = True) -> str:
    """Call ``Plotter.Plot_Bias_Curve`` unchanged and save the figure.

    The output format follows the file extension (png, tiff, pdf, svg, eps).
    ``preview_path`` additionally writes a small PNG for on-screen display.
    ``lang='en'`` labels the figure in English (terms of the manuscript).
    ``show_title=False`` saves the figure without the title above the plot
    (e.g. when the journal caption carries it).
    """
    if not records:
        raise ValueError("No pipelines to plot.")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    records = translate_records(records, lang)
    plotter = _plotter()
    with _quiet_pyplot(), _figure_language(lang), _hide_title(not show_title):
        plotter.Plot_Bias_Curve(list(records), "", x_label, bias_mode, out_path,
                                dpi=int(dpi), is_save=True, extra_info=title)
        if preview_path:
            plotter.Plot_Bias_Curve(list(records), "", x_label, bias_mode, preview_path,
                                    dpi=int(preview_dpi), is_save=True, extra_info=title)
    return out_path


def normalise_training(cfg, data, truncation: str, exclusion: str, transformation: str):
    """Transformed training series and its output parameters.

    Same call as ``engine.evaluate_preprocessing`` and ``Runner.run_single``:
    ``ProcessingModel(tp).Normalization_Process(training, 'Results')``.
    """
    import io
    from contextlib import redirect_stdout
    from Classes import TrainingParameters, ProcessingModel
    from .engine import CANONICAL

    tp = TrainingParameters(
        analyte_name=cfg.data.analyte_name,
        unit=cfg.data.unit,
        truncation_param=truncation,
        exclusion_param=exclusion,
        limit_RCVg=cfg.preprocess.rcvg_percent,
        mad_k=cfg.preprocess.mad_k,
        transformation_param=transformation,
        apply_standard_scaler=cfg.preprocess.apply_standard_scaler,
    )
    process = ProcessingModel(tp)
    with redirect_stdout(io.StringIO()):
        _trunc, out_trans = process.Normalization_Process(
            data.loader.df_org_training, CANONICAL.result)
    return np.asarray(out_trans, dtype=float), process.output_params, tp


def distribution_file_stem(analyte: str, truncation: str, exclusion: str,
                           transformation: str, lang: str = "tr") -> str:
    """``Runner.run_single`` names these ``<trunc>_<excl>_<trans>.png``."""
    excl = "" if truncation == "Kesme Yok" else exclusion
    suffix = "_EN" if lang_code(lang) == "en" else ""
    return f"{analyte}_{truncation}_{excl}_{transformation}{suffix}"


def draw_distribution(values: np.ndarray, output_params, out_path: str, *,
                      title: str = "", dpi: int = 300,
                      preview_path: Optional[str] = None, preview_dpi: int = 100,
                      lang: str = "tr") -> str:
    """Call ``Plotter.Plot_Distribution_Data`` unchanged and save the figure."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    plotter = _plotter()
    op = output_params
    with _quiet_pyplot(savefig_dpi=int(dpi)), _figure_language(lang):
        plotter.Plot_Distribution_Data(values, title, op.kurtosis, op.skewness,
                                       out_path, True, op.lambda_value)
    if preview_path:
        with _quiet_pyplot(savefig_dpi=int(preview_dpi)), _figure_language(lang):
            plotter.Plot_Distribution_Data(values, title, op.kurtosis, op.skewness,
                                           preview_path, True, op.lambda_value)
    return out_path


# --------------------------------------------------------------------------
# Curves sheet for the Excel export
# --------------------------------------------------------------------------
def curves_frame(results: Sequence[Dict[str, Any]], bias_array: np.ndarray) -> pd.DataFrame:
    """Long table: one row per pipeline (#) and bias level.

    ``Bias level (fraction)`` is the level as passed to the core; ``Bias`` is
    the x value the core itself reports (x100 for proportional bias).
    """
    frames = []
    ba = np.asarray(bias_array, dtype=float)
    for i, r in enumerate(results):
        curve = r.get("_curve")
        if curve is None or len(curve) != len(ba):
            continue
        f = pd.DataFrame({
            "#": r.get("#", i),
            "Level": np.arange(len(ba)),
            "Bias level (fraction)": ba,
            "Bias": np.asarray(curve["bias"], dtype=float),
        })
        for c in CURVE_COLUMNS:
            f[c] = np.asarray(curve[c], dtype=float) if c in curve else np.nan
        frames.append(f)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
