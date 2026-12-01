"""Tkinter interface for the PBRTQC / regression-adjusted PBRTQC simulator.

Six tabs, in the order the work is actually done:

    1 Data            where the results come from, and how they are filtered
    2 Pre-processing  truncation, out-of-limit handling, transformation
    3 Control & bias  moving statistic, window, control limits, error model
    4 Models          which regression families to compare, and their settings
    5 Run & results   run the grid, watch it, sort the results, export them
    6 Figures         publication figures drawn by Classes.PlotManager.Plotter

Everything numeric happens in ``Classes``; this module only collects settings,
starts a worker thread and displays what comes back.
"""

from __future__ import annotations

import copy
import gc
import json
import os
import queue
import sys
import tempfile
import threading
import traceback
from typing import Any, Dict, List, Optional

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import pandas as pd

from . import config as C
from . import engine as E
from . import figures as F
from . import terms as T

def _main_thread_only(finaliser):
    """Run a Tk finaliser only on the main thread.

    Tk variables and images delete their Tcl counterpart when garbage
    collected.  The collector can run on a worker thread (the simulation and
    the figures run on one), and a Tcl call from there fails with
    "RuntimeError: main thread is not in main loop" - most visibly when the
    application is started again in the same console (e.g. Spyder), because
    the previous window's variables are then collected.  Off the main thread
    the deletion is skipped; the only cost is an unused Tcl variable name.
    """
    def wrapper(self):
        if threading.current_thread() is threading.main_thread():
            try:
                finaliser(self)
            except Exception:
                pass
    return wrapper


if not getattr(tk.Variable.__del__, "_pbrtqc_safe", False):
    tk.Variable.__del__ = _main_thread_only(tk.Variable.__del__)
    tk.Variable.__del__._pbrtqc_safe = True
    tk.Image.__del__ = _main_thread_only(tk.Image.__del__)

APP_TITLE = "PBRTQC Studio - patient-based real-time quality control simulator"
PAD = {"padx": 6, "pady": 4}


# --------------------------------------------------------------------------
# Small reusable widgets
# --------------------------------------------------------------------------
class Field(ttk.Frame):
    """A label, an entry and an optional hint, laid out on one row."""

    def __init__(self, master, text: str, value: Any = "", width: int = 22,
                 hint: str = "", **kw):
        super().__init__(master, **kw)
        self.label = ttk.Label(self, text=text, width=26, anchor="w")
        self.label.pack(side="left")
        self.var = tk.StringVar(value="" if value is None else str(value))
        self.entry = ttk.Entry(self, textvariable=self.var, width=width)
        self.entry.pack(side="left")
        if hint:
            ttk.Label(self, text=hint, foreground="#666").pack(side="left", padx=(8, 0))

    def get(self) -> str:
        return self.var.get().strip()

    def get_float(self, default: float = 0.0) -> float:
        try:
            return float(self.get().replace(",", "."))
        except ValueError:
            return default

    def get_int(self, default: int = 0) -> int:
        try:
            return int(float(self.get().replace(",", ".")))
        except ValueError:
            return default

    def set(self, value: Any) -> None:
        self.var.set("" if value is None else str(value))


class CheckList(ttk.LabelFrame):
    """A titled group of check buttons over a fixed set of options."""

    def __init__(self, master, title: str, options: List[str],
                 selected: List[str], labeller=C.label, columns: int = 1, **kw):
        super().__init__(master, text=title, **kw)
        self.vars: Dict[str, tk.BooleanVar] = {}
        self.buttons: Dict[str, ttk.Checkbutton] = {}
        self.labeller = labeller
        for i, option in enumerate(options):
            var = tk.BooleanVar(value=option in selected)
            self.vars[option] = var
            button = ttk.Checkbutton(self, text=labeller(option), variable=var)
            button.grid(row=i // columns, column=i % columns, sticky="w", padx=6, pady=2)
            self.buttons[option] = button

    def relabel(self) -> None:
        """Re-read every label (after the language has changed)."""
        for option, button in self.buttons.items():
            button.configure(text=self.labeller(option))

    def get(self) -> List[str]:
        return [k for k, v in self.vars.items() if v.get()]

    def set(self, selected: List[str]) -> None:
        for key, var in self.vars.items():
            var.set(key in selected)


class SortableTable(ttk.Frame):
    """A Treeview with click-to-sort headings and a vertical scrollbar."""

    def __init__(self, master, columns: List[str], widths: Optional[Dict[str, int]] = None, **kw):
        super().__init__(master, **kw)
        widths = widths or {}
        self.columns = columns
        self.tree = ttk.Treeview(self, columns=columns, show="headings",
                                 selectmode="extended")
        for col in columns:
            self.tree.heading(col, text=col,
                              command=lambda c=col: self.sort_by(c))
            self.tree.column(col, width=widths.get(col, 110), anchor="w",
                             stretch=False)
        ysb = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        xsb = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        ysb.grid(row=0, column=1, sticky="ns")
        xsb.grid(row=1, column=0, sticky="ew")
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)
        self._descending: Dict[str, bool] = {}

    def clear(self) -> None:
        self.tree.delete(*self.tree.get_children())

    def append(self, values: List[Any]) -> None:
        self.tree.insert("", "end", values=values)

    def fill(self, df: pd.DataFrame, cell=None) -> None:
        """Fill from a frame; ``cell(column, value)`` may change what is shown."""
        self.clear()
        for _, row in df.iterrows():
            self.append([_fmt(cell(c, row.get(c)) if cell else row.get(c))
                         for c in self.columns])

    def sort_by(self, col: str) -> None:
        descending = not self._descending.get(col, False)
        self._descending[col] = descending
        index = self.columns.index(col)
        rows = [(self.tree.set(k, col), k) for k in self.tree.get_children("")]

        def key(pair):
            try:
                return (0, float(str(pair[0]).replace(",", "")))
            except ValueError:
                return (1, str(pair[0]).lower())

        rows.sort(key=key, reverse=descending)
        for position, (_value, item) in enumerate(rows):
            self.tree.move(item, "", position)
        del index

    def selected_indices(self) -> List[int]:
        all_items = list(self.tree.get_children(""))
        return [all_items.index(i) for i in self.tree.selection()]

    def selected_rows(self) -> List[List[str]]:
        return [list(self.tree.item(i, "values")) for i in self.tree.selection()]


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if np.isnan(value):
            return ""
        if abs(value) >= 1000:
            return f"{value:,.0f}"
        return f"{value:.4g}"
    return str(value)


# --------------------------------------------------------------------------
# Main application
# --------------------------------------------------------------------------
class PBRTQCApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1180x780")
        self.minsize(980, 640)

        self.cfg = C.AppConfig()
        self.data: Optional[E.LoadedData] = None
        self.preprocess_df: Optional[pd.DataFrame] = None
        self.results: List[Dict[str, Any]] = []
        # Settings the current results were produced with (TEa, bias type,
        # analyte); the widgets may be changed after a run, the figure must not.
        self._run_cfg: Optional[C.AppConfig] = None
        self._busy_kind = ""
        self._preview_dir = tempfile.mkdtemp(prefix="pbrtqc_fig_")
        self._previews: List[Any] = []

        self._queue: "queue.Queue[tuple]" = queue.Queue()
        self._worker: Optional[threading.Thread] = None
        self._stop = threading.Event()

        # Language of the terms in the interface and of the figures
        # ('Language / Dil' on the Figures tab).  The core names
        # (Dışlama, Geleneksel, ...) are what the program stores; only their
        # display follows this choice.
        self.v_lang = tk.StringVar(value="English")
        self._log_lines: List[str] = []

        self._build_menu()
        self._build_body()
        self._build_status()
        self.v_lang.trace_add("write", lambda *_: self._apply_language())
        self.after(120, self._drain_queue)

    # ---------------- language of the terms ----------------
    def _lang(self) -> str:
        return T.lang_code(self.v_lang.get())

    def _long(self, key: Any) -> Any:
        return T.long(key, self._lang())

    def _short(self, key: Any) -> Any:
        return T.short(key, self._lang())

    def _cell(self, column: str, value: Any) -> Any:
        return T.cell(column, value, self._lang())

    def _fig_texts(self) -> Dict[str, str]:
        if self._lang() == "en":
            return {
                "noloss": "No data loss (without exclusion)",
                "conv": "Add the best traditional pipeline",
                "variants": ("Each ticked figure shows the best k pipelines of its pool. "
                             "'Outside TEa' sums MNPed only over the bias levels beyond TEa. "
                             "'No data loss' leaves out configurations that exclude "
                             "out-of-limit results (exclusion). The file tag is the name the "
                             "original code used (e.g. Kreatinin_Top5_AllNonZero(+BestConv)_EN)."),
                "title": ("Show title off = no title above the plot (e.g. when the journal "
                          "caption carries it). Empty box = the original title of each figure, "
                          "e.g. 'Creatinine, constant bias: best 5 + traditional'. "
                          "A title typed here is used for every figure drawn."),
            }
        return {
            "noloss": "No data loss (without 'Dışlama')",
            "conv": "Add the best traditional pipeline (Geleneksel)",
            "variants": ("Each ticked figure shows the best k pipelines of its pool. "
                         "'Outside TEa' sums MNPed only over the bias levels beyond TEa. "
                         "'No data loss' leaves out configurations that exclude "
                         "out-of-limit results ('Dışlama'). The file tag is the name the "
                         "original code used (e.g. Kreatinin_Top5_AllNonZero(+BestConv))."),
            "title": ("Show title off = no title above the plot (e.g. when the journal "
                      "caption carries it). Empty box = the original title of each figure, "
                      "e.g. 'Kreatinin Sabit Bias Eğrileri: İlk 5 + Geleneksel'. "
                      "A title typed here is used for every figure drawn."),
        }

    def _rcvg_texts(self) -> tuple:
        abbr = "RCVg" if self._lang() == "en" else "RDDg"
        return (f"{abbr} limit (%)",
                f"Needs the data loaded on the Data tab; MAD k, {abbr} % and "
                "standardisation are taken from the Pre-processing tab.")

    def _models_note(self) -> str:
        return (f"Select the regression families to compare. Keep '{self._long('Geleneksel')}' "
                "selected: it is the reference against which every improvement is measured.")

    def _apply_language(self) -> None:
        """Show every term in the chosen language; stored values do not change."""
        for checklist in (self.cl_trunc, self.cl_excl, self.cl_trans, self.cl_mov):
            checklist.relabel()
        self.cmb_bias.configure(values=[self._long(m) for m in C.BIAS_MODES])
        self.v_bias_mode.set(self._long(T.to_key(self.v_bias_mode.get())))
        for name, button in self.model_buttons.items():
            button.configure(text=self._long(name))
        self.lbl_models_note.configure(text=self._models_note())
        rcvg_field, dist_help = self._rcvg_texts()
        self.f_rcvg.label.configure(text=rcvg_field)
        self.lbl_dist_help.configure(text=dist_help)
        if self._editing_model:
            self.lbl_params.config(text=self._long(self._editing_model))
        texts = self._fig_texts()
        self.lbl_fig_noloss.configure(text=texts["noloss"])
        self.chk_fig_conv.configure(text=texts["conv"])
        self.lbl_fig_variants.configure(text=texts["variants"])
        self.lbl_fig_title_help.configure(text=texts["title"])
        for var, combo, options in self._dist_combos:
            combo.configure(values=[self._short(o) for o in options])
            var.set(self._short(T.to_key(var.get())))
        if self.preprocess_df is not None:
            self.tbl_pp.fill(self.preprocess_df, self._cell)
        self.tbl_results.clear()
        for result in self.results:
            self.tbl_results.append([_fmt(self._cell(c, result.get(c)))
                                     for c in self.tbl_results.columns])
        self.txt_log.configure(state="normal")
        self.txt_log.delete("1.0", "end")
        for line in self._log_lines:
            self.txt_log.insert("end", T.log_line(line, self._lang()) + "\n")
        self.txt_log.see("end")
        self.txt_log.configure(state="disabled")

    # ---------------- layout ----------------
    def _build_menu(self) -> None:
        menu = tk.Menu(self)
        file_menu = tk.Menu(menu, tearoff=0)
        file_menu.add_command(label="Load configuration...", command=self.load_config)
        file_menu.add_command(label="Save configuration...", command=self.save_config)
        file_menu.add_separator()
        file_menu.add_command(label="Export results to Excel...", command=self.export_results)
        file_menu.add_separator()
        file_menu.add_command(label="Quit", command=self.destroy)
        menu.add_cascade(label="File", menu=file_menu)

        help_menu = tk.Menu(menu, tearoff=0)
        help_menu.add_command(label="About", command=self.show_about)
        menu.add_cascade(label="Help", menu=help_menu)
        self.config(menu=menu)

    def _build_body(self) -> None:
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=8, pady=(8, 0))
        self._tab_data()
        self._tab_preprocess()
        self._tab_control()
        self._tab_models()
        self._tab_run()
        self._tab_figures()

    def _build_status(self) -> None:
        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=8, pady=6)
        self.status = tk.StringVar(value="Ready. Start on the Data tab.")
        ttk.Label(bar, textvariable=self.status, anchor="w").pack(side="left", fill="x", expand=True)
        self.progress = ttk.Progressbar(bar, length=240, mode="determinate")
        self.progress.pack(side="right")

    # ---------------- tab 1: data ----------------
    def _tab_data(self) -> None:
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="1 · Data")
        d = self.cfg.data

        top = ttk.LabelFrame(tab, text="Source file")
        top.pack(fill="x", **PAD)
        row = ttk.Frame(top)
        row.pack(fill="x", **PAD)
        ttk.Label(row, text="Result file (.csv / .xlsx)", width=26, anchor="w").pack(side="left")
        self.f_path = tk.StringVar(value=d.data_path)
        ttk.Entry(row, textvariable=self.f_path).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Browse...", command=self.browse_data).pack(side="left", padx=6)

        opts = ttk.Frame(top)
        opts.pack(fill="x", **PAD)
        self.v_prepared = tk.BooleanVar(value=d.already_prepared)
        ttk.Checkbutton(opts, text="File is already prepared (skip filtering and renaming)",
                        variable=self.v_prepared).pack(side="left", padx=(0, 18))
        self.v_save_prepared = tk.BooleanVar(value=d.save_prepared_csv)
        ttk.Checkbutton(opts, text="Save the prepared file next to the source",
                        variable=self.v_save_prepared).pack(side="left")

        cols = ttk.LabelFrame(tab, text="Column mapping - name the column in your file that holds each field")
        cols.pack(fill="x", **PAD)
        left, right = ttk.Frame(cols), ttk.Frame(cols)
        left.pack(side="left", fill="both", expand=True)
        right.pack(side="left", fill="both", expand=True)
        self.f_col_time = Field(left, "Sampling time", d.col_sampling_time); self.f_col_time.pack(fill="x", **PAD)
        self.f_col_result = Field(left, "Result", d.col_result); self.f_col_result.pack(fill="x", **PAD)
        self.f_col_age = Field(left, "Age", d.col_age); self.f_col_age.pack(fill="x", **PAD)
        self.f_col_gender = Field(right, "Sex", d.col_gender); self.f_col_gender.pack(fill="x", **PAD)
        self.f_col_adm = Field(right, "Admission location", d.col_admission); self.f_col_adm.pack(fill="x", **PAD)
        sexrow = ttk.Frame(right); sexrow.pack(fill="x", **PAD)
        self.f_male = Field(sexrow, "Male is written as", d.male_label, width=12); self.f_male.pack(side="left")
        self.f_female = Field(sexrow, "Female is written as", d.female_label, width=12); self.f_female.pack(side="left")

        filt = ttk.LabelFrame(tab, text="Analyte, exclusions and partitioning")
        filt.pack(fill="x", **PAD)
        a, b = ttk.Frame(filt), ttk.Frame(filt)
        a.pack(side="left", fill="both", expand=True)
        b.pack(side="left", fill="both", expand=True)
        self.f_analyte = Field(a, "Analyte name", d.analyte_name); self.f_analyte.pack(fill="x", **PAD)
        self.f_unit = Field(a, "Unit", d.unit, hint="e.g. mg/dL"); self.f_unit.pack(fill="x", **PAD)
        self.f_lower = Field(a, "Measuring range, lower", d.lower_measurement_limit,
                             hint="results at or below are dropped"); self.f_lower.pack(fill="x", **PAD)
        self.f_upper = Field(a, "Measuring range, upper", d.upper_measurement_limit,
                             hint="results at or above are dropped"); self.f_upper.pack(fill="x", **PAD)
        self.f_age_min = Field(b, "Minimum age", d.age_min); self.f_age_min.pack(fill="x", **PAD)
        self.f_age_max = Field(b, "Maximum age", d.age_max, hint="0 = no upper limit"); self.f_age_max.pack(fill="x", **PAD)
        self.f_ppd = Field(b, "Results per simulated day", d.results_per_day); self.f_ppd.pack(fill="x", **PAD)
        self.f_ratio = Field(b, "Training fraction", d.training_ratio,
                             hint="0.6 = first 60 % trains"); self.f_ratio.pack(fill="x", **PAD)
        poprow = ttk.Frame(b); poprow.pack(fill="x", **PAD)
        ttk.Label(poprow, text="Target population", width=26, anchor="w").pack(side="left")
        self.v_population = tk.StringVar(value=d.target_population)
        ttk.Combobox(poprow, textvariable=self.v_population, state="readonly", width=20,
                     values=["All", "Inpatient", "ICU", "Emergency", "Outpatient"]).pack(side="left")

        adm = ttk.LabelFrame(tab, text="Admission-location keywords - comma separated, matched case-insensitively "
                                       "as substrings; replace these with your own site's wording")
        adm.pack(fill="both", expand=True, **PAD)
        self.adm_vars: Dict[str, tk.StringVar] = {}
        for key, title in (("outpatient", "Outpatient"), ("inpatient", "Inpatient"),
                           ("icu", "Intensive care"), ("emergency", "Emergency")):
            row = ttk.Frame(adm)
            row.pack(fill="x", **PAD)
            ttk.Label(row, text=title, width=26, anchor="w").pack(side="left")
            var = tk.StringVar(value=", ".join(d.admission_filters.get(key, [])))
            ttk.Entry(row, textvariable=var).pack(side="left", fill="x", expand=True)
            self.adm_vars[key] = var

        actions = ttk.Frame(tab)
        actions.pack(fill="x", **PAD)
        ttk.Button(actions, text="Load and prepare data", command=self.on_load_data).pack(side="left")
        self.lbl_data_summary = ttk.Label(actions, text="No data loaded.", foreground="#444")
        self.lbl_data_summary.pack(side="left", padx=12)

    # ---------------- tab 2: pre-processing ----------------
    def _tab_preprocess(self) -> None:
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="2 · Pre-processing")
        p = self.cfg.preprocess

        top = ttk.Frame(tab)
        top.pack(fill="x", **PAD)
        self.cl_trunc = CheckList(top, "Truncation strategies", C.TRUNCATION_OPTIONS, p.truncations,
                                 labeller=self._long)
        self.cl_trunc.pack(side="left", fill="both", expand=True, **PAD)
        self.cl_excl = CheckList(top, "Out-of-limit handling", C.EXCLUSION_OPTIONS, p.exclusions,
                                 labeller=self._long)
        self.cl_excl.pack(side="left", fill="both", expand=True, **PAD)
        self.cl_trans = CheckList(top, "Transformations", C.TRANSFORMATION_OPTIONS, p.transformations,
                                 labeller=self._long)
        self.cl_trans.pack(side="left", fill="both", expand=True, **PAD)

        params = ttk.LabelFrame(tab, text="Limit parameters and the normality gate")
        params.pack(fill="x", **PAD)
        a, b = ttk.Frame(params), ttk.Frame(params)
        a.pack(side="left", fill="both", expand=True)
        b.pack(side="left", fill="both", expand=True)
        self.f_mad_k = Field(a, "MAD multiplier k", p.mad_k,
                             hint="median ± k × 1.4826 × MAD"); self.f_mad_k.pack(fill="x", **PAD)
        self.f_rcvg = Field(a, self._rcvg_texts()[0], p.rcvg_percent,
                            hint="between-subject RCV, desirable level"); self.f_rcvg.pack(fill="x", **PAD)
        self.v_scaler = tk.BooleanVar(value=p.apply_standard_scaler)
        ttk.Checkbutton(a, text="Standardise after transformation",
                        variable=self.v_scaler).pack(anchor="w", **PAD)
        self.f_kurt = Field(b, "Kurtosis limit (±)", p.kurtosis_limit); self.f_kurt.pack(fill="x", **PAD)
        self.f_skew = Field(b, "Skewness limit (±)", p.skewness_limit); self.f_skew.pack(fill="x", **PAD)
        self.v_normality = tk.BooleanVar(value=p.enforce_normality)
        ttk.Checkbutton(b, text="Discard configurations that fail the gate",
                        variable=self.v_normality).pack(anchor="w", **PAD)

        actions = ttk.Frame(tab)
        actions.pack(fill="x", **PAD)
        ttk.Button(actions, text="Evaluate pre-processing on the training set",
                   command=self.on_evaluate_preprocess).pack(side="left")
        ttk.Button(actions, text="Export this table (.csv)",
                   command=self.export_preprocess).pack(side="left", padx=6)
        self.lbl_pp = ttk.Label(actions, text="", foreground="#444")
        self.lbl_pp.pack(side="left", padx=12)

        cols = ["Truncation", "Handling", "Transformation", "Lower limit", "Upper limit",
                "Data loss (%)", "YJ lambda", "Skewness", "Kurtosis", "Normality"]
        self.tbl_pp = SortableTable(tab, cols, {"Truncation": 150, "Handling": 150,
                                                "Transformation": 140, "Normality": 90})
        self.tbl_pp.pack(fill="both", expand=True, **PAD)

    # ---------------- tab 3: control & bias ----------------
    def _tab_control(self) -> None:
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="3 · Control & bias")
        c, bi = self.cfg.control, self.cfg.bias

        top = ttk.Frame(tab)
        top.pack(fill="x", **PAD)
        self.cl_mov = CheckList(top, "Moving statistics", C.MOVSTAT_OPTIONS, c.movstats,
                                 labeller=self._long)
        self.cl_mov.pack(side="left", fill="both", expand=True, **PAD)
        self.cl_win = CheckList(top, "Windows (block sizes)", ["10", "20", "30", "50", "100", "200"],
                                [str(w) for w in c.windows], labeller=str, columns=2)
        self.cl_win.pack(side="left", fill="both", expand=True, **PAD)

        limits = ttk.LabelFrame(tab, text="Control limits")
        limits.pack(fill="x", **PAD)
        row = ttk.Frame(limits); row.pack(fill="x", **PAD)
        ttk.Label(row, text="Derivation method", width=26, anchor="w").pack(side="left")
        self.v_cl_method = tk.StringVar(value=c.control_limit_method)
        ttk.Combobox(row, textvariable=self.v_cl_method, state="readonly", width=32,
                     values=C.CONTROL_LIMIT_METHODS).pack(side="left")
        ttk.Label(row, text="daily_extremes_percentiles = percentile of daily minima and maxima",
                  foreground="#666").pack(side="left", padx=10)
        inner = ttk.Frame(limits); inner.pack(fill="x")
        a, b = ttk.Frame(inner), ttk.Frame(inner)
        a.pack(side="left", fill="both", expand=True); b.pack(side="left", fill="both", expand=True)
        self.f_lowq = Field(a, "Lower percentile", c.lower_percentile); self.f_lowq.pack(fill="x", **PAD)
        self.f_highq = Field(a, "Upper percentile", c.upper_percentile); self.f_highq.pack(fill="x", **PAD)
        self.f_ksigma = Field(b, "k (for mean ± k·sigma)", c.k_sigma); self.f_ksigma.pack(fill="x", **PAD)

        bias = ttk.LabelFrame(tab, text="Systematic error introduced into the test set")
        bias.pack(fill="x", **PAD)
        a, b = ttk.Frame(bias), ttk.Frame(bias)
        a.pack(side="left", fill="both", expand=True); b.pack(side="left", fill="both", expand=True)
        row = ttk.Frame(a); row.pack(fill="x", **PAD)
        ttk.Label(row, text="Bias type", width=26, anchor="w").pack(side="left")
        self.v_bias_mode = tk.StringVar(value=self._long(bi.bias_mode))
        self.cmb_bias = ttk.Combobox(row, textvariable=self.v_bias_mode, state="readonly",
                                     width=28, values=[self._long(m) for m in C.BIAS_MODES])
        self.cmb_bias.pack(side="left")
        self.f_tea = Field(a, "Total allowable error (%)", bi.tea_percent,
                           hint="Rili-BAEK TEa of this analyte"); self.f_tea.pack(fill="x", **PAD)
        self.f_span = Field(b, "Range, in multiples of TEa", bi.tea_multiple,
                            hint="±5 gives −5·TEa to +5·TEa"); self.f_span.pack(fill="x", **PAD)
        self.f_step = Field(b, "Steps per TEa", bi.step_divisor,
                            hint="4 gives steps of TEa/4"); self.f_step.pack(fill="x", **PAD)
        self.f_bias_start = Field(b, "Bias starts at result no.", bi.bias_start_in_day,
                                  hint="within each simulated day"); self.f_bias_start.pack(fill="x", **PAD)

        note = ("The moving statistic is computed within each simulated day. Control limits are fitted on the "
                "training set only; the test set is then biased from the chosen result onwards, and detection "
                "is the number of results until the statistic first leaves those limits.")
        ttk.Label(tab, text=note, wraplength=1080, foreground="#444",
                  justify="left").pack(fill="x", padx=10, pady=10)

    # ---------------- tab 4: models ----------------
    def _tab_models(self) -> None:
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="4 · Models")

        self.lbl_models_note = ttk.Label(tab, text=self._models_note(), wraplength=1080,
                                         foreground="#444", justify="left")
        self.lbl_models_note.pack(fill="x", padx=10, pady=(10, 0))

        body = ttk.Frame(tab)
        body.pack(fill="both", expand=True, **PAD)

        left = ttk.LabelFrame(body, text="Model families")
        left.pack(side="left", fill="both", expand=True, padx=(0, 6))
        self.model_vars: Dict[str, tk.BooleanVar] = {}
        self.model_params: Dict[str, Dict[str, Any]] = {}
        self.model_buttons: Dict[str, ttk.Checkbutton] = {}
        selected = {name for name, _ in self.cfg.run.models}
        for name, params in C.DEFAULT_MODEL_GRID:
            self.model_params[name] = dict(params)
            var = tk.BooleanVar(value=name in selected)
            self.model_vars[name] = var
            row = ttk.Frame(left)
            row.pack(fill="x", padx=6, pady=1)
            button = ttk.Checkbutton(row, text=self._long(name), variable=var, width=42)
            button.pack(side="left")
            self.model_buttons[name] = button
            ttk.Button(row, text="Settings",
                       command=lambda n=name: self.edit_model_params(n)).pack(side="left")

        right = ttk.LabelFrame(body, text="Hyperparameters of the selected family (JSON)")
        right.pack(side="left", fill="both", expand=True)
        self.txt_params = tk.Text(right, height=16, width=44, wrap="word")
        self.txt_params.pack(fill="both", expand=True, padx=6, pady=6)
        btns = ttk.Frame(right)
        btns.pack(fill="x", padx=6, pady=(0, 6))
        ttk.Button(btns, text="Apply", command=self.apply_model_params).pack(side="left")
        ttk.Button(btns, text="Reset to published values",
                   command=self.reset_model_params).pack(side="left", padx=6)
        self.lbl_params = ttk.Label(btns, text="", foreground="#444")
        self.lbl_params.pack(side="left", padx=8)
        self._editing_model: Optional[str] = None

        run_opts = ttk.LabelFrame(tab, text="Run options")
        run_opts.pack(fill="x", **PAD)
        self.f_oof = Field(run_opts, "Cross-validation folds", self.cfg.run.oof_cv,
                           hint="diagnostic fit quality only; 0 is faster and changes no result")
        self.f_oof.pack(fill="x", **PAD)
        row = ttk.Frame(run_opts); row.pack(fill="x", **PAD)
        ttk.Label(row, text="Output folder", width=26, anchor="w").pack(side="left")
        self.v_outdir = tk.StringVar(value=self.cfg.run.output_dir)
        ttk.Entry(row, textvariable=self.v_outdir).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Browse...", command=self.browse_outdir).pack(side="left", padx=6)

        self.edit_model_params("Xgboost")

    def edit_model_params(self, name: str) -> None:
        self._editing_model = name
        self.txt_params.delete("1.0", "end")
        self.txt_params.insert("1.0", json.dumps(self.model_params.get(name, {}),
                                                 indent=2, ensure_ascii=False))
        self.lbl_params.config(text=self._long(name))

    def apply_model_params(self) -> None:
        if not self._editing_model:
            return
        text = self.txt_params.get("1.0", "end").strip() or "{}"
        try:
            parsed = json.loads(text)
            if not isinstance(parsed, dict):
                raise ValueError("expected a JSON object")
        except Exception as exc:
            messagebox.showerror("Hyperparameters", f"Could not read the JSON:\n{exc}")
            return
        self.model_params[self._editing_model] = parsed
        self.lbl_params.config(text=f"{self._long(self._editing_model)} - applied")

    def reset_model_params(self) -> None:
        if not self._editing_model:
            return
        default = dict(next((p for n, p in C.DEFAULT_MODEL_GRID
                             if n == self._editing_model), {}))
        self.model_params[self._editing_model] = default
        self.edit_model_params(self._editing_model)

    # ---------------- tab 5: run & results ----------------
    def _tab_run(self) -> None:
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="5 · Run & results")

        top = ttk.Frame(tab)
        top.pack(fill="x", **PAD)
        self.btn_run = ttk.Button(top, text="Run simulation", command=self.on_run)
        self.btn_run.pack(side="left")
        self.btn_stop = ttk.Button(top, text="Stop", command=self.on_stop, state="disabled")
        self.btn_stop.pack(side="left", padx=6)
        ttk.Button(top, text="Grid size", command=self.show_grid_size).pack(side="left", padx=6)
        ttk.Button(top, text="Export results...", command=self.export_results).pack(side="left", padx=6)
        ttk.Button(top, text="Plot selected bias-detection curves",
                   command=self.plot_selected).pack(side="left", padx=6)
        ttk.Button(top, text="Improvement by model family",
                   command=self.show_improvement).pack(side="left", padx=6)

        panes = ttk.PanedWindow(tab, orient="vertical")
        panes.pack(fill="both", expand=True, **PAD)

        cols = ["#", "SumMNPed", "RCVM", "Data loss (%)", "Model", "Truncation", "Handling",
                "Transformation", "Moving statistic", "Window", "LCL", "UCL",
                "Lower truncation limit", "Upper truncation limit", "YJ lambda",
                "Skewness", "Kurtosis", "Seconds"]
        table_frame = ttk.Frame(panes)
        self.tbl_results = SortableTable(table_frame, cols,
                                         {"#": 50, "Model": 200, "Truncation": 130,
                                          "Handling": 130, "Transformation": 130,
                                          "Moving statistic": 130})
        self.tbl_results.pack(fill="both", expand=True)
        panes.add(table_frame, weight=3)

        log_frame = ttk.LabelFrame(panes, text="Log")
        self.txt_log = tk.Text(log_frame, height=9, wrap="none")
        log_sb = ttk.Scrollbar(log_frame, orient="vertical", command=self.txt_log.yview)
        self.txt_log.configure(yscrollcommand=log_sb.set, state="disabled")
        self.txt_log.pack(side="left", fill="both", expand=True)
        log_sb.pack(side="right", fill="y")
        panes.add(log_frame, weight=1)

    # ---------------- tab 6: figures ----------------
    def _tab_figures(self) -> None:
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="6 · Figures")

        # --- bias-detection curves -------------------------------------
        bc = ttk.LabelFrame(tab, text="Bias-detection curves  -  Plotter.Plot_Bias_Curve "
                                      "(as in the journal figures)")
        bc.pack(fill="x", **PAD)

        row = ttk.Frame(bc); row.pack(fill="x", **PAD)
        ttk.Label(row, text="Source", width=16).pack(side="left")
        self.v_fig_source = tk.StringVar(value="run")
        for value, text in (("run", "Current run"),
                            ("workbook", "Workbook exported by this app (.xlsx)"),
                            ("joblib", "Original-code folder (Bias Curves Infos, .joblib)")):
            ttk.Radiobutton(row, text=text, value=value, variable=self.v_fig_source
                            ).pack(side="left", padx=4)

        row = ttk.Frame(bc); row.pack(fill="x", **PAD)
        ttk.Label(row, text="File / folder", width=16).pack(side="left")
        self.v_fig_path = tk.StringVar(value="")
        ttk.Entry(row, textvariable=self.v_fig_path).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Workbook...", command=self.browse_fig_workbook).pack(side="left", padx=4)
        ttk.Button(row, text="Folder...", command=self.browse_fig_folder).pack(side="left")
        ttk.Label(row, text="  Bias type (folder)").pack(side="left")
        self.v_fig_mode = tk.StringVar(value="add")
        ttk.Combobox(row, textvariable=self.v_fig_mode, values=C.BIAS_MODES, width=6,
                     state="readonly").pack(side="left", padx=4)

        row = ttk.Frame(bc); row.pack(fill="x", **PAD)
        ttk.Label(row, text="Pipelines", width=16).pack(side="left")
        self.v_fig_sel = tk.StringVar(value="top")
        ttk.Radiobutton(row, text="Best k (figures ticked below)", value="top",
                        variable=self.v_fig_sel).pack(side="left", padx=4)
        ttk.Label(row, text="k").pack(side="left")
        self.v_fig_k = tk.StringVar(value="5")
        ttk.Entry(row, textvariable=self.v_fig_k, width=4).pack(side="left", padx=(2, 10))
        ttk.Radiobutton(row, text="Rows selected on the Run & results tab", value="selected",
                        variable=self.v_fig_sel).pack(side="left", padx=4)

        # The four figures the original batch code (run_the_bests and
        # run_the_bests_out_of_tea) wrote for every analyte and bias type,
        # laid out as ranking (rows) x pipeline pool (columns).
        row = ttk.Frame(bc); row.pack(fill="x", **PAD)
        ttk.Label(row, text="Figures", width=16, anchor="nw").pack(side="left", anchor="n")
        grid = ttk.Frame(row); grid.pack(side="left", anchor="w")
        self.v_fig_variants: Dict[str, tk.BooleanVar] = {}
        ttk.Label(grid, text="All pipelines").grid(row=0, column=1, sticky="w", padx=6)
        self.lbl_fig_noloss = ttk.Label(grid, text=self._fig_texts()["noloss"])
        self.lbl_fig_noloss.grid(row=0, column=2, sticky="w", padx=6)
        for r, (rank, rank_text) in enumerate(
                (("sum", "Ranked by total ∑MNPed (all bias levels)"),
                 ("outside", "Ranked by MNPed outside TEa only")), start=1):
            ttk.Label(grid, text=rank_text).grid(row=r, column=0, sticky="w", padx=(0, 10))
            for c, pool in enumerate(("all", "noloss"), start=1):
                variant = F.VARIANT_GRID[(rank, pool)]
                var = tk.BooleanVar(value=(variant == "AllNonZero"))
                self.v_fig_variants[variant] = var
                ttk.Checkbutton(grid, text=f"file tag: {variant}", variable=var
                                ).grid(row=r, column=c, sticky="w", padx=6, pady=1)
        buttons = ttk.Frame(row); buttons.pack(side="left", padx=12, anchor="n")
        ttk.Button(buttons, text="Tick all", command=lambda: [v.set(True) for v in
                                                              self.v_fig_variants.values()]
                   ).pack(fill="x")
        ttk.Button(buttons, text="Clear", command=lambda: [v.set(False) for v in
                                                           self.v_fig_variants.values()]
                   ).pack(fill="x", pady=(2, 0))
        self.lbl_fig_variants = ttk.Label(bc, text=self._fig_texts()["variants"],
                                          foreground="#666", wraplength=900, justify="left")
        self.lbl_fig_variants.pack(anchor="w", padx=12)

        row = ttk.Frame(bc); row.pack(fill="x", **PAD)
        ttk.Label(row, text="", width=16).pack(side="left")
        self.v_fig_conv = tk.BooleanVar(value=True)
        self.chk_fig_conv = ttk.Checkbutton(row, text=self._fig_texts()["conv"],
                                            variable=self.v_fig_conv)
        self.chk_fig_conv.pack(side="left", padx=4)

        row = ttk.Frame(bc); row.pack(fill="x", **PAD)
        ttk.Label(row, text="Title", width=16).pack(side="left")
        self.v_fig_show_title = tk.BooleanVar(value=True)
        self.v_fig_title = tk.StringVar(value="")
        self.ent_fig_title = ttk.Entry(row, textvariable=self.v_fig_title)
        ttk.Checkbutton(row, text="Show title", variable=self.v_fig_show_title,
                        command=lambda: self.ent_fig_title.configure(
                            state="normal" if self.v_fig_show_title.get() else "disabled")
                        ).pack(side="left", padx=(0, 6))
        self.ent_fig_title.pack(side="left", fill="x", expand=True)
        ttk.Label(row, text="  X-axis label").pack(side="left")
        self.v_fig_xlabel = tk.StringVar(value="Bias (%)")
        ttk.Entry(row, textvariable=self.v_fig_xlabel, width=26).pack(side="left", padx=4)
        self.lbl_fig_title_help = ttk.Label(bc, text=self._fig_texts()["title"],
                                            foreground="#666", wraplength=900, justify="left")
        self.lbl_fig_title_help.pack(anchor="w", padx=12)

        # --- output settings (shared) ----------------------------------
        out = ttk.LabelFrame(tab, text="Output")
        out.pack(fill="x", **PAD)
        row = ttk.Frame(out); row.pack(fill="x", **PAD)
        ttk.Label(row, text="Folder", width=16).pack(side="left")
        self.v_fig_outdir = tk.StringVar(value=os.path.join(self.cfg.run.output_dir, "Figures"))
        ttk.Entry(row, textvariable=self.v_fig_outdir).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Browse...", command=self.browse_fig_outdir).pack(side="left", padx=4)
        ttk.Button(row, text="Open", command=self.open_fig_outdir).pack(side="left")
        row = ttk.Frame(out); row.pack(fill="x", **PAD)
        ttk.Label(row, text="Format", width=16).pack(side="left")
        self.v_fig_format = tk.StringVar(value="png")
        ttk.Combobox(row, textvariable=self.v_fig_format, values=F.FIGURE_FORMATS, width=6,
                     state="readonly").pack(side="left", padx=4)
        ttk.Label(row, text="  dpi").pack(side="left")
        self.v_fig_dpi = tk.StringVar(value="300")
        ttk.Entry(row, textvariable=self.v_fig_dpi, width=6).pack(side="left", padx=4)
        ttk.Label(row, text="  Language / Dil").pack(side="left")
        self.v_fig_lang = self.v_lang
        ttk.Combobox(row, textvariable=self.v_lang, values=list(F.LANGUAGES), width=9,
                     state="readonly").pack(side="left", padx=4)
        ttk.Label(row, text="figures and the terms throughout the interface",
                  foreground="#666").pack(side="left", padx=4)
        ttk.Button(row, text="Draw bias-detection curves",
                   command=self.on_draw_bias_curves).pack(side="right", padx=4)

        # --- distribution ----------------------------------------------
        dc = ttk.LabelFrame(tab, text="Distribution of the transformed training data  -  "
                                      "Plotter.Plot_Distribution_Data")
        dc.pack(fill="x", **PAD)
        row = ttk.Frame(dc); row.pack(fill="x", **PAD)
        p = self.cfg.preprocess
        # These lists show the terms in the chosen language; T.to_key turns
        # the shown text back into the core name before anything is drawn.
        self.v_dist_trunc = tk.StringVar(
            value=self._short((p.truncations or C.TRUNCATION_OPTIONS)[0]))
        self.v_dist_excl = tk.StringVar(
            value=self._short((p.exclusions or C.EXCLUSION_OPTIONS)[0]))
        self.v_dist_trans = tk.StringVar(
            value=self._short((p.transformations or C.TRANSFORMATION_OPTIONS)[-1]))
        self._dist_combos = []
        for text, var, options, width in (("Truncation", self.v_dist_trunc, C.TRUNCATION_OPTIONS, 18),
                                          ("Handling", self.v_dist_excl, C.EXCLUSION_OPTIONS, 14),
                                          ("Transformation", self.v_dist_trans,
                                           C.TRANSFORMATION_OPTIONS, 18)):
            ttk.Label(row, text=text).pack(side="left", padx=(4, 2))
            combo = ttk.Combobox(row, textvariable=var, values=[self._short(o) for o in options],
                                 width=width, state="readonly")
            combo.pack(side="left", padx=(0, 8))
            self._dist_combos.append((var, combo, options))
        row = ttk.Frame(dc); row.pack(fill="x", **PAD)
        ttk.Button(row, text="Draw this configuration",
                   command=self.on_draw_distribution).pack(side="left")
        ttk.Button(row, text="Use the row selected on the Pre-processing tab",
                   command=self.use_selected_preprocess_row).pack(side="left", padx=6)
        ttk.Button(row, text="Draw every configuration of the pre-processing grid",
                   command=self.on_draw_all_distributions).pack(side="left", padx=6)
        self.lbl_dist_help = ttk.Label(dc, text=self._rcvg_texts()[1], foreground="#666")
        self.lbl_dist_help.pack(anchor="w", padx=12, pady=(0, 4))

        # --- what was drawn --------------------------------------------
        lf = ttk.LabelFrame(tab, text="Drawn")
        lf.pack(fill="both", expand=True, **PAD)
        self.txt_fig = tk.Text(lf, height=8, wrap="none")
        sb = ttk.Scrollbar(lf, orient="vertical", command=self.txt_fig.yview)
        self.txt_fig.configure(yscrollcommand=sb.set, state="disabled")
        self.txt_fig.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    # ---------------- configuration <-> widgets ----------------
    def collect_config(self) -> C.AppConfig:
        cfg = self.cfg
        d = cfg.data
        d.data_path = self.f_path.get()
        d.already_prepared = self.v_prepared.get()
        d.save_prepared_csv = self.v_save_prepared.get()
        d.col_sampling_time = self.f_col_time.get()
        d.col_result = self.f_col_result.get()
        d.col_age = self.f_col_age.get()
        d.col_gender = self.f_col_gender.get()
        d.col_admission = self.f_col_adm.get()
        d.male_label = self.f_male.get()
        d.female_label = self.f_female.get()
        d.analyte_name = self.f_analyte.get() or "Analyte"
        d.unit = self.f_unit.get()
        d.lower_measurement_limit = self.f_lower.get_float(0.0)
        d.upper_measurement_limit = self.f_upper.get_float(1e9)
        d.age_min = self.f_age_min.get_int(0)
        d.age_max = self.f_age_max.get_int(0)
        d.results_per_day = max(self.f_ppd.get_int(1000), 1)
        d.training_ratio = self.f_ratio.get_float(0.6)
        d.target_population = self.v_population.get()
        d.admission_filters = {
            key: [w.strip() for w in var.get().split(",") if w.strip()]
            for key, var in self.adm_vars.items()
        }

        p = cfg.preprocess
        p.truncations = self.cl_trunc.get() or ["Kesme Yok"]
        p.exclusions = self.cl_excl.get() or ["Dışlama"]
        p.transformations = self.cl_trans.get() or ["Transformasyon Yok"]
        p.mad_k = self.f_mad_k.get_float(3.0)
        p.rcvg_percent = self.f_rcvg.get_float(5.0)
        p.apply_standard_scaler = self.v_scaler.get()
        p.kurtosis_limit = self.f_kurt.get_float(7.0)
        p.skewness_limit = self.f_skew.get_float(2.0)
        p.enforce_normality = self.v_normality.get()

        c = cfg.control
        c.movstats = self.cl_mov.get() or ["Hareketli Ortalama"]
        c.windows = [int(w) for w in self.cl_win.get()] or [20]
        c.control_limit_method = self.v_cl_method.get()
        c.lower_percentile = self.f_lowq.get_float(5.0)
        c.upper_percentile = self.f_highq.get_float(95.0)
        c.k_sigma = self.f_ksigma.get_float(3.0)

        b = cfg.bias
        b.bias_mode = T.to_key(self.v_bias_mode.get())
        b.tea_percent = self.f_tea.get_float(6.0)
        b.tea_multiple = self.f_span.get_float(5.0)
        b.step_divisor = max(self.f_step.get_float(4.0), 1.0)
        b.bias_start_in_day = self.f_bias_start.get_int(150)

        r = cfg.run
        r.models = [(name, dict(self.model_params.get(name, {})))
                    for name, var in self.model_vars.items() if var.get()]
        r.oof_cv = max(self.f_oof.get_int(0), 0)
        r.output_dir = self.v_outdir.get() or "Output"
        return cfg

    def apply_config(self, cfg: C.AppConfig) -> None:
        self.cfg = cfg
        d = cfg.data
        self.f_path.set(d.data_path)
        self.v_prepared.set(d.already_prepared)
        self.v_save_prepared.set(d.save_prepared_csv)
        for field, value in ((self.f_col_time, d.col_sampling_time), (self.f_col_result, d.col_result),
                             (self.f_col_age, d.col_age), (self.f_col_gender, d.col_gender),
                             (self.f_col_adm, d.col_admission), (self.f_male, d.male_label),
                             (self.f_female, d.female_label), (self.f_analyte, d.analyte_name),
                             (self.f_unit, d.unit), (self.f_lower, d.lower_measurement_limit),
                             (self.f_upper, d.upper_measurement_limit), (self.f_age_min, d.age_min),
                             (self.f_age_max, d.age_max), (self.f_ppd, d.results_per_day),
                             (self.f_ratio, d.training_ratio)):
            field.set(value)
        self.v_population.set(d.target_population)
        for key, var in self.adm_vars.items():
            var.set(", ".join(d.admission_filters.get(key, [])))

        p = cfg.preprocess
        self.cl_trunc.set(p.truncations); self.cl_excl.set(p.exclusions)
        self.cl_trans.set(p.transformations)
        self.f_mad_k.set(p.mad_k); self.f_rcvg.set(p.rcvg_percent)
        self.v_scaler.set(p.apply_standard_scaler)
        self.f_kurt.set(p.kurtosis_limit); self.f_skew.set(p.skewness_limit)
        self.v_normality.set(p.enforce_normality)

        c = cfg.control
        self.cl_mov.set(c.movstats); self.cl_win.set([str(w) for w in c.windows])
        self.v_cl_method.set(c.control_limit_method)
        self.f_lowq.set(c.lower_percentile); self.f_highq.set(c.upper_percentile)
        self.f_ksigma.set(c.k_sigma)

        b = cfg.bias
        self.v_bias_mode.set(self._long(b.bias_mode))
        self.f_tea.set(b.tea_percent); self.f_span.set(b.tea_multiple)
        self.f_step.set(b.step_divisor); self.f_bias_start.set(b.bias_start_in_day)

        chosen = {name for name, _ in cfg.run.models}
        for name, var in self.model_vars.items():
            var.set(name in chosen)
        for name, params in cfg.run.models:
            self.model_params[name] = dict(params)
        self.f_oof.set(cfg.run.oof_cv)
        self.v_outdir.set(cfg.run.output_dir)

    # ---------------- actions ----------------
    def browse_data(self) -> None:
        path = filedialog.askopenfilename(
            title="Select the result file",
            filetypes=[("Data files", "*.csv *.xlsx"), ("All files", "*.*")])
        if path:
            self.f_path.set(path)

    def browse_outdir(self) -> None:
        path = filedialog.askdirectory(title="Select an output folder")
        if path:
            self.v_outdir.set(path)

    def log(self, message: str) -> None:
        message = message.rstrip()
        self._log_lines.append(message)
        self.txt_log.configure(state="normal")
        self.txt_log.insert("end", T.log_line(message, self._lang()) + "\n")
        self.txt_log.see("end")
        self.txt_log.configure(state="disabled")

    def on_load_data(self) -> None:
        cfg = self.collect_config()
        self.nb.select(4)
        self._start_worker(self._work_load, cfg, busy="Loading data...")

    def on_evaluate_preprocess(self) -> None:
        if not self._require_data():
            return
        cfg = self.collect_config()
        self._start_worker(self._work_preprocess, cfg, busy="Evaluating pre-processing...")

    def on_run(self) -> None:
        if not self._require_data():
            return
        cfg = self.collect_config()
        if not cfg.run.models:
            messagebox.showwarning("Models", "Select at least one model family on the Models tab.")
            return
        total = cfg.n_pipelines()
        if not messagebox.askyesno(
                "Run simulation",
                f"{total} pipelines will be evaluated "
                f"({cfg.n_preprocess_configs()} pre-processing × "
                f"{len(cfg.control.movstats)} moving statistic × "
                f"{len(cfg.control.windows)} window × {len(cfg.run.models)} model).\n\n"
                "On a full-size cohort this can take hours. Continue?"):
            return
        self.results = []
        self._run_cfg = copy.deepcopy(cfg)
        self.tbl_results.clear()
        self.nb.select(4)
        self._start_worker(self._work_run, cfg, busy="Running...", stoppable=True)

    def on_stop(self) -> None:
        self._stop.set()
        self.status.set("Stopping after the current pipeline...")

    def show_grid_size(self) -> None:
        cfg = self.collect_config()
        messagebox.showinfo(
            "Grid size",
            f"Pre-processing configurations: {cfg.n_preprocess_configs()}\n"
            f"Moving statistics: {len(cfg.control.movstats)}\n"
            f"Windows: {len(cfg.control.windows)}\n"
            f"Model families: {len(cfg.run.models)}\n\n"
            f"Pipelines to evaluate: {cfg.n_pipelines()}\n"
            f"Bias levels per pipeline: {len(E.build_bias_array(cfg))}")

    def show_improvement(self) -> None:
        table = E.improvement_table(self.results)
        if table.empty:
            messagebox.showinfo("Improvement", "Run the simulation first, including the "
                                               "traditional (no regression) arm.")
            return
        window = tk.Toplevel(self)
        window.title("Improvement over the best traditional configuration")
        window.geometry("640x360")
        cols = list(table.columns)
        widget = SortableTable(window, cols, {"Model": 240})
        widget.pack(fill="both", expand=True, padx=8, pady=8)
        widget.fill(table, self._cell)

    def plot_selected(self) -> None:
        rows = self.tbl_results.selected_rows()
        if not rows:
            messagebox.showinfo("Bias-detection curves",
                                "Select one or more rows in the results table first.")
            return
        indices = []
        for row in rows:
            try:
                indices.append(int(row[0]))
            except (ValueError, IndexError):
                continue
        try:
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            from matplotlib.figure import Figure
        except ImportError:
            messagebox.showerror("Matplotlib", "Matplotlib is required for plotting.")
            return

        window = tk.Toplevel(self)
        window.title("Bias-detection curves")
        window.geometry("820x560")
        figure = Figure(figsize=(8, 5.2), dpi=100)
        axis = figure.add_subplot(111)
        for i in indices[:8]:
            if i >= len(self.results):
                continue
            match = self.results[i]
            if match.get("_curve") is None:
                continue
            curve = match["_curve"]
            axis.plot(curve["bias"], curve["Npeds_median"], marker="",
                      label=f"{self._long(match['Model'])} - "
                            f"{self._short(match['Truncation'])}/"
                            f"{self._short(match['Moving statistic'])}/{match['Window']}")
        axis.set_xlabel("Systematic bias (%)" if self.cfg.bias.bias_mode == "mult"
                        else "Systematic bias (fraction of mean concentration × 100)")
        axis.set_ylabel("MNPed - patient results until detection")
        axis.set_title(f"{self.cfg.data.analyte_name} - {self._long(self.cfg.bias.bias_mode)}")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=7, loc="upper center")
        figure.tight_layout()
        canvas = FigureCanvasTkAgg(figure, master=window)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def export_preprocess(self) -> None:
        if self.preprocess_df is None or self.preprocess_df.empty:
            messagebox.showinfo("Export", "Evaluate the pre-processing grid first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv",
                                            filetypes=[("CSV", "*.csv")],
                                            initialfile="preprocessing_table.csv")
        if path:
            self.preprocess_df.to_csv(path, index=False)
            self.status.set(f"Written: {path}")

    def export_results(self) -> None:
        if not self.results:
            messagebox.showinfo("Export", "There are no results to export yet.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".xlsx", filetypes=[("Excel workbook", "*.xlsx")],
            initialfile=f"{self.cfg.data.analyte_name}_{self.cfg.bias.bias_mode}_performances.xlsx")
        if not path:
            return
        try:
            written = E.export_excel(path, self.results, self.preprocess_df, self.cfg,
                                     self.data.summary if self.data else None)
        except Exception as exc:
            messagebox.showerror("Export", str(exc))
            return
        self.status.set(f"Written: {written[0]}")
        if len(written) == 1:
            messagebox.showinfo("Export", f"Results written to:\n{written[0]}")
        else:
            listing = "\n".join(written)
            messagebox.showinfo(
                "Export",
                "No Excel writer library is installed, so the sheets were written "
                "as separate CSV files instead. Install XlsxWriter "
                "(pip install xlsxwriter) for a single workbook.\n\n" + listing)

    def save_config(self) -> None:
        cfg = self.collect_config()
        path = filedialog.asksaveasfilename(defaultextension=".json",
                                            filetypes=[("JSON", "*.json")],
                                            initialfile="pbrtqc_config.json")
        if path:
            cfg.to_json(path)
            self.status.set(f"Configuration saved: {path}")

    def load_config(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("JSON", "*.json"), ("All files", "*.*")])
        if not path:
            return
        try:
            cfg = C.AppConfig.from_json(path)
        except Exception as exc:
            messagebox.showerror("Configuration", str(exc))
            return
        self.apply_config(cfg)
        self.status.set(f"Configuration loaded: {path}")

    def show_about(self) -> None:
        messagebox.showinfo(
            "About",
            f"{APP_TITLE}\n\n"
            "A graphical front end for simulating patient-based real-time quality control "
            "with and without covariate-based regression adjustment.\n\n"
            "The interface only collects settings and displays results. Truncation, "
            "transformation, the moving statistic, the control limits and the detection "
            "metric are computed by the unchanged core in the Classes package, so a run "
            "started here reproduces a run started from the command line.")

    # ---------------- figures ----------------
    def browse_fig_workbook(self) -> None:
        path = filedialog.askopenfilename(
            title="Workbook exported by this application",
            filetypes=[("Excel workbook", "*.xlsx"), ("All files", "*.*")])
        if path:
            self.v_fig_path.set(path)
            self.v_fig_source.set("workbook")

    def browse_fig_folder(self) -> None:
        path = filedialog.askdirectory(title="'Bias Curves Infos' folder of the original code")
        if not path:
            return
        self.v_fig_path.set(path)
        self.v_fig_source.set("joblib")
        modes = F.detect_joblib_modes(path)
        if len(modes) == 1:
            self.v_fig_mode.set(modes[0])
        elif not modes:
            messagebox.showwarning("Folder", "No info_<mode>_*.joblib files in this folder.")

    def browse_fig_outdir(self) -> None:
        path = filedialog.askdirectory(title="Folder for the figures")
        if path:
            self.v_fig_outdir.set(path)

    def open_fig_outdir(self) -> None:
        path = os.path.abspath(self.v_fig_outdir.get() or ".")
        os.makedirs(path, exist_ok=True)
        try:
            if sys.platform.startswith("win"):
                os.startfile(path)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                import subprocess; subprocess.Popen(["open", path])
            else:
                import subprocess; subprocess.Popen(["xdg-open", path])
        except Exception as exc:
            messagebox.showinfo("Output folder", f"{path}\n\n({exc})")

    def fig_log(self, message: str) -> None:
        self.txt_fig.configure(state="normal")
        self.txt_fig.insert("end", message.rstrip() + "\n")
        self.txt_fig.see("end")
        self.txt_fig.configure(state="disabled")

    def _fig_output(self) -> tuple:
        fmt = self.v_fig_format.get() or "png"
        try:
            dpi = int(float(self.v_fig_dpi.get()))
        except ValueError:
            raise ValueError("dpi must be a number, e.g. 300.")
        outdir = self.v_fig_outdir.get() or os.path.join(self.cfg.run.output_dir, "Figures")
        return outdir, fmt, dpi, F.lang_code(self.v_fig_lang.get())

    def on_draw_bias_curves(self) -> None:
        source = self.v_fig_source.get()
        try:
            k = int(self.v_fig_k.get())
            outdir, fmt, dpi, lang = self._fig_output()
        except ValueError as exc:
            messagebox.showwarning("Figures", str(exc))
            return
        variants = [v for v in F.VARIANTS if self.v_fig_variants[v].get()]
        if self.v_fig_sel.get() == "top" and not variants:
            messagebox.showinfo("Figures", "Tick at least one figure (e.g. 'Ranked by total ∑MNPed - all pipelines').")
            return
        job = {"source": source, "path": self.v_fig_path.get().strip(),
               "mode": self.v_fig_mode.get(), "sel": self.v_fig_sel.get(), "k": k,
               "conv": self.v_fig_conv.get(), "variants": variants,
               "title": self.v_fig_title.get().strip(),
               "show_title": self.v_fig_show_title.get(),
               "xlabel": self.v_fig_xlabel.get() or "Bias (%)",
               "outdir": outdir, "fmt": fmt, "dpi": dpi, "lang": lang}

        if source == "run":
            if not self.results or self._run_cfg is None:
                messagebox.showinfo("Figures", "There is no run in memory. Run the grid on the "
                                               "Run & results tab, or choose a workbook or a "
                                               "'Bias Curves Infos' folder as the source.")
                return
            rc = self._run_cfg
            job.update(results=list(self.results), analyte=rc.data.analyte_name,
                       tea=rc.bias.tea_percent, bias_mode=rc.bias.bias_mode,
                       bias_array=E.build_bias_array(rc))
            if job["sel"] == "selected":
                idx = []
                for row in self.tbl_results.selected_rows():
                    try:
                        idx.append(int(row[0]))
                    except (ValueError, IndexError):
                        pass
                if not idx:
                    messagebox.showinfo("Figures", "Select one or more rows on the "
                                                   "Run & results tab first.")
                    return
                job["indices"] = idx
        else:
            if job["sel"] == "selected":
                messagebox.showinfo("Figures", "'Rows selected' works with the current run only. "
                                               "Use 'Best k' for a workbook or a folder.")
                return
            if not job["path"]:
                messagebox.showinfo("Figures", "Choose the workbook or the folder first.")
                return
        self._start_worker(lambda _cfg: self._work_bias_curves(job), self.cfg,
                           busy="Drawing bias-detection curves...", kind="figures")

    def _work_bias_curves(self, job: Dict[str, Any]) -> None:
        source = job["source"]
        warn = ""
        if source == "run":
            records = F.records_from_results(job["results"], job["analyte"], job["tea"],
                                             job["bias_array"], job.get("indices"))
            analyte, bias_mode = job["analyte"], job["bias_mode"]
            origin = "current run"
        elif source == "workbook":
            records, meta = F.records_from_workbook(job["path"])
            analyte, bias_mode = meta["analyte"], meta["bias_mode"]
            origin = os.path.basename(job["path"])
        else:
            records, meta = F.records_from_joblib_dir(job["path"], job["mode"], self._emit_log)
            analyte, bias_mode = meta["analyte"], meta["bias_mode"]
            origin = f"{meta['n_files']} joblib files ({bias_mode})"
            warn = ("Note: RCVM in original-code records is the value of the last model of each "
                    "configuration (shared output_params); the legend shows it as stored.")
        if not records:
            raise ValueError("No curves found in the chosen source.")

        lang = job["lang"]
        outdir = os.path.join(job["outdir"], bias_mode)
        if job["sel"] == "selected":
            chosen = sorted(records, key=lambda r: r[0])
            plan = [("selected", chosen,
                     job["title"] or F.variant_title(analyte, bias_mode, len(chosen),
                                                     "AllNonZero", lang),
                     f"{analyte}_selected_{len(chosen)}" + ("_EN" if lang == "en" else ""))]
        else:
            plan = []
            for variant in job["variants"]:
                chosen = F.select_variant(records, variant, bias_mode, job["k"], job["conv"])
                plan.append((variant, chosen,
                             job["title"] or F.variant_title(analyte, bias_mode, job["k"],
                                                             variant, lang),
                             F.variant_file_stem(analyte, job["k"], variant, lang)))

        for n, (variant, chosen, title, stem) in enumerate(plan, 1):
            if not chosen:
                self._queue.put(("figure", {"title": title, "path": "-", "preview": None,
                                            "lines": [f"{variant}: no pipeline passed the "
                                                      f"selection - nothing drawn."]}))
                continue
            out_path = os.path.join(outdir, f"{stem}.{job['fmt']}")
            preview = os.path.join(self._preview_dir, f"{stem}_{len(self._previews)}_{n}.png")
            F.draw_bias_curves(chosen, out_path, title=title, x_label=job["xlabel"],
                               bias_mode=bias_mode, dpi=job["dpi"], preview_path=preview,
                               lang=lang, show_title=job.get("show_title", True))
            lines = [f"{F.variant_label(variant, lang)} [{variant}] - {origin} - "
                     f"{len(records)} pipelines read, {len(chosen)} drawn"
                     + ("" if job.get("show_title", True) else " (no title)") + ":"]
            outside = variant in ("All_TeaOutside", "NoDis_TeaOutside")
            for r in sorted(chosen, key=lambda r: r[0]):
                extra = (f"; outside-TEa score {F.score_outside_tea(r, bias_mode):.0f}"
                         if outside else "")
                lines.append("   " + F.describe(r, lang) + extra)
            if outside and bias_mode == "mult":
                lines.append("   Note: as in the original code, for proportional bias the "
                             "outside-TEa threshold is TEa/100, so every non-zero bias level "
                             "is counted.")
            if warn:
                lines.append("   " + warn)
            lines.append(f"   -> {os.path.abspath(out_path)}")
            self._queue.put(("figure", {"title": title, "path": out_path,
                                        "preview": preview, "lines": lines}))
            self._emit_progress(n, len(plan))

    def use_selected_preprocess_row(self) -> None:
        rows = self.tbl_pp.selected_rows()
        if not rows:
            messagebox.showinfo("Figures", "Select a row on the Pre-processing tab first "
                                           "(evaluate the pre-processing grid there).")
            return
        trunc, excl, trans = (T.to_key(v) for v in rows[0][:3])
        self.v_dist_trunc.set(self._short(trunc))
        if excl and excl != "-":
            self.v_dist_excl.set(self._short(excl))
        self.v_dist_trans.set(self._short(trans))

    def on_draw_distribution(self) -> None:
        self._start_distribution_jobs([(T.to_key(self.v_dist_trunc.get()),
                                        T.to_key(self.v_dist_excl.get()),
                                        T.to_key(self.v_dist_trans.get()))])

    def on_draw_all_distributions(self) -> None:
        cfg = self.collect_config()
        self._start_distribution_jobs(E.preprocess_combinations(cfg))

    def _start_distribution_jobs(self, combos) -> None:
        if not self._require_data():
            return
        try:
            outdir, fmt, dpi, lang = self._fig_output()
        except ValueError as exc:
            messagebox.showwarning("Figures", str(exc))
            return
        cfg = copy.deepcopy(self.collect_config())
        self._start_worker(lambda _cfg: self._work_distributions(cfg, list(combos), outdir, fmt,
                                                                 dpi, lang),
                           cfg, busy="Drawing distribution plots...", kind="figures")

    def _work_distributions(self, cfg: C.AppConfig, combos, outdir: str, fmt: str, dpi: int,
                            lang: str = "tr") -> None:
        show_preview = len(combos) == 1
        for n, (trunc, excl, trans) in enumerate(combos, 1):
            values, op, tp = F.normalise_training(cfg, self.data, trunc, excl, trans)
            stem = F.distribution_file_stem(cfg.data.analyte_name, trunc, tp.exclusion_param,
                                            trans, lang)
            out_path = os.path.join(outdir, f"{stem}.{fmt}")
            preview = (os.path.join(self._preview_dir, f"{stem}_{len(self._previews)}.png")
                       if show_preview else None)
            F.draw_distribution(values, op, out_path, dpi=dpi, preview_path=preview, lang=lang)
            lam = "" if op.lambda_value is None else f", lambda={op.lambda_value:.4f}"
            name = (f"{T.short(trunc, lang)} / {T.short(tp.exclusion_param, lang) or '-'} / "
                    f"{T.short(trans, lang)}")
            line = (f"Distribution - {name}: "
                    f"loss={op.loss_perc:.2f} %, skew={op.skewness:.4f}, kurt={op.kurtosis:.4f}{lam}"
                    f"\n   -> {os.path.abspath(out_path)}")
            self._queue.put(("figure", {"title": f"Distribution - {name}",
                                        "path": out_path, "preview": preview, "lines": [line]}))
            self._emit_progress(n, len(combos))

    def _show_preview(self, title: str, png_path: str) -> None:
        window = tk.Toplevel(self)
        window.title(title)
        try:
            image = tk.PhotoImage(file=png_path)
        except tk.TclError as exc:
            window.destroy()
            self.fig_log(f"   (preview not available: {exc})")
            return
        self._previews.append(image)          # keep a reference, or Tk drops it
        w, h = image.width(), image.height()
        window.geometry(f"{min(w + 24, self.winfo_screenwidth() - 80)}x"
                        f"{min(h + 24, self.winfo_screenheight() - 120)}")
        canvas = tk.Canvas(window, width=w, height=h, background="white")
        xs = ttk.Scrollbar(window, orient="horizontal", command=canvas.xview)
        ys = ttk.Scrollbar(window, orient="vertical", command=canvas.yview)
        canvas.configure(xscrollcommand=xs.set, yscrollcommand=ys.set,
                         scrollregion=(0, 0, w, h))
        canvas.create_image(0, 0, image=image, anchor="nw")
        ys.pack(side="right", fill="y")
        xs.pack(side="bottom", fill="x")
        canvas.pack(side="left", fill="both", expand=True)

    # ---------------- worker plumbing ----------------
    def _require_data(self) -> bool:
        if self.data is None:
            messagebox.showwarning("Data", "Load and prepare the data first, on the Data tab.")
            self.nb.select(0)
            return False
        return True

    def _start_worker(self, target, cfg: C.AppConfig, busy: str, stoppable: bool = False,
                      kind: str = "") -> None:
        if self._worker and self._worker.is_alive():
            messagebox.showinfo("Busy", "A task is already running.")
            return
        self._busy_kind = kind
        # Collect pending garbage here, on the main thread, so that Tk objects
        # are not finalised later on the worker thread.
        gc.collect()
        self._stop.clear()
        self.progress.configure(value=0, maximum=100)
        self.status.set(busy)
        self.btn_run.configure(state="disabled")
        self.btn_stop.configure(state="normal" if stoppable else "disabled")
        self._worker = threading.Thread(target=self._guard, args=(target, cfg), daemon=True)
        self._worker.start()

    def _guard(self, target, cfg: C.AppConfig) -> None:
        try:
            target(cfg)
        except E.Cancelled:
            self._queue.put(("log", "Stopped by the user."))
        except Exception as exc:
            self._queue.put(("log", f"ERROR: {exc}"))
            if os.environ.get("PBRTQC_DEBUG"):
                self._queue.put(("log", traceback.format_exc()))
            self._queue.put(("error", str(exc)))
        finally:
            self._queue.put(("done", None))

    def _emit_log(self, message: str) -> None:
        self._queue.put(("log", message))

    def _emit_progress(self, done: int, total: int) -> None:
        self._queue.put(("progress", (done, total)))

    def _work_load(self, cfg: C.AppConfig) -> None:
        data = E.load_data(cfg, self._emit_log)
        self._queue.put(("data", data))

    def _work_preprocess(self, cfg: C.AppConfig) -> None:
        df = E.evaluate_preprocessing(cfg, self.data, self._emit_log)
        self._queue.put(("preprocess", df))

    def _work_run(self, cfg: C.AppConfig) -> None:
        for result in E.run_simulation(cfg, self.data, self._emit_log,
                                       self._emit_progress, self._stop.is_set):
            self._queue.put(("result", result))

    def _drain_queue(self) -> None:
        try:
            while True:
                kind, payload = self._queue.get_nowait()
                if kind == "log":
                    self.log(payload)
                elif kind == "progress":
                    done, total = payload
                    self.progress.configure(maximum=max(total, 1), value=done)
                    if self._busy_kind == "figures":
                        self.status.set(f"Drawing... {done} of {total} figures")
                    else:
                        self.status.set(f"Running... {done} of {total} pipelines")
                elif kind == "data":
                    self.data = payload
                    s = payload.summary
                    self.lbl_data_summary.config(
                        text=(f"{s['n_total']:,} results  |  train {s['n_train']:,} "
                              f"({s['days_train']} days) / test {s['n_test']:,} "
                              f"({s['days_test']} days)  |  range {s['min']:.3g}-{s['max']:.3g}"
                              + (f"  |  {s['period']}" if s["period"] else "")))
                    self.status.set("Data ready. Continue on the Pre-processing tab.")
                elif kind == "preprocess":
                    self.preprocess_df = payload
                    self.tbl_pp.fill(payload, self._cell)
                    rejected = int((payload["Normality"] == "REJECTED").sum())
                    self.lbl_pp.config(
                        text=f"{len(payload)} configurations, {rejected} rejected by the normality gate")
                    self.status.set("Pre-processing evaluated.")
                elif kind == "result":
                    payload["#"] = len(self.results)
                    self.results.append(payload)
                    self.tbl_results.append(
                        [_fmt(self._cell(c, payload.get(c))) for c in self.tbl_results.columns])
                elif kind == "figure":
                    for line in payload["lines"]:
                        self.fig_log(line)
                    self.status.set(f"Written: {payload['path']}")
                    if payload.get("preview"):
                        self._show_preview(payload["title"], payload["preview"])
                elif kind == "error":
                    messagebox.showerror("Error", payload)
                elif kind == "done":
                    self.btn_run.configure(state="normal")
                    self.btn_stop.configure(state="disabled")
                    if self._busy_kind == "figures":
                        self._busy_kind = ""
                        self.progress.configure(value=0)
                    elif self.results:
                        best = min(self.results, key=lambda r: r["SumMNPed"])
                        self.status.set(
                            f"Done. Best ∑MNPed {best['SumMNPed']:,.0f} - "
                            f"{self._long(best['Model'])}, "
                            f"{self._short(best['Truncation'])} / "
                            f"{self._short(best['Moving statistic'])} / {best['Window']}")
                    elif self.data is not None:
                        self.status.set("Done.")
        except queue.Empty:
            pass
        self.after(120, self._drain_queue)


def main() -> None:
    app = PBRTQCApp()
    try:
        app.call("tk", "scaling", 1.15)
    except tk.TclError:
        pass
    app.mainloop()
