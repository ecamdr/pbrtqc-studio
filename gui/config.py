"""Configuration objects for the GUI.

Everything the user can set in the interface is held here, so that a whole
run can be saved to (and restored from) a single JSON file.  Saving the
configuration next to the results is what makes a run reproducible.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Tuple

# --------------------------------------------------------------------------
# Vocabulary understood by the computational core (Classes/Transformation.py).
# These strings are passed straight through to TrainingParameters, so they
# must not be translated or renamed.
# --------------------------------------------------------------------------
TRUNCATION_OPTIONS = ["Kesme Yok", "%1-%99", "%5-%95", "RDDg", "MAD", "ÇAA"]
EXCLUSION_OPTIONS = ["Dışlama", "Winsorizasyon"]
TRANSFORMATION_OPTIONS = [
    "Transformasyon Yok", "Yeo-Johnson", "Ln", "Log10", "Karekök",
]
MOVSTAT_OPTIONS = ["Hareketli Ortalama", "Hareketli Medyan", "ÜAHO", "Hareketli SS"]
CONTROL_LIMIT_METHODS = [
    "daily_extremes_percentiles",
    "overall_percentiles",
    "daily_mean_pm_k_sigma",
    "mean_of_daily_percentiles",
]
BIAS_MODES = ["add", "mult"]

# English labels shown in the interface, mapped onto the core vocabulary.
LABELS = {
    "Kesme Yok": "No truncation",
    "%1-%99": "1st-99th percentile",
    "%5-%95": "5th-95th percentile",
    "RDDg": "RDDg (between-subject RCV)",
    "MAD": "Median ± k x 1.4826 x MAD",
    "ÇAA": "Interquartile range (Tukey)",
    "Dışlama": "Exclusion (set to missing)",
    "Winsorizasyon": "Winsorisation (clip to limit)",
    "Transformasyon Yok": "No transformation",
    "Yeo-Johnson": "Yeo-Johnson",
    "Ln": "Natural log",
    "Log10": "Log10",
    "Karekök": "Square root",
    "Hareketli Ortalama": "Moving mean",
    "Hareketli Medyan": "Moving median",
    "ÜAHO": "EWMA",
    "Hareketli SS": "Moving SD",
    "add": "Constant (additive) bias",
    "mult": "Proportional (multiplicative) bias",
}


def label(key: str) -> str:
    return LABELS.get(key, key)


def unlabel(text: str) -> str:
    for k, v in LABELS.items():
        if v == text:
            return k
    return text


# --------------------------------------------------------------------------
# Model grid
# --------------------------------------------------------------------------
# The ten families evaluated in the published analysis, with the exact
# hyperparameters used there.  "Geleneksel" is the traditional (unadjusted)
# arm: its prediction is identically zero, so the moving statistic runs on the
# observed results.  Keep it selected whenever you want a reference against
# which the regression-adjusted arms can be compared.
DEFAULT_MODEL_GRID: List[Tuple[str, Dict[str, Any]]] = [
    ("Geleneksel", {}),
    ("Lineer", {}),
    ("RidgeCV", {"alphas": "logspace(-4, 4, 25)"}),
    ("LassoCV", {"alphas": "logspace(-4, 1, 20)", "max_iter": 200000,
                 "tol": 1e-4, "n_jobs": -1}),
    ("ElasticNetCV", {"l1_ratio": [0.2, 0.5, 0.8], "n_alphas": 200,
                      "max_iter": 200000, "tol": 1e-4, "cv": 5, "n_jobs": -1}),
    ("BayesianRidge", {}),
    ("Huber", {"epsilon": 1.35}),
    ("Hgb", {"learning_rate": 0.1, "random_state": 42}),
    ("Xgboost", {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 6,
                 "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0,
                 "n_jobs": -1, "random_state": 42}),
    ("Stack_Ridge_Hgb_Xgb", {
        "Ridge": {"alpha": 1.0},
        "Hgb": {"learning_rate": 0.1, "random_state": 42},
        "Xgboost": {"n_estimators": 300, "learning_rate": 0.05,
                    "random_state": 42, "n_jobs": -1},
        "final": {"alpha": 1.0},
    }),
]

MODEL_LABELS = {
    "Geleneksel": "Traditional (no regression)",
    "Lineer": "Ordinary least squares",
    "RidgeCV": "Ridge (cross-validated)",
    "LassoCV": "Lasso (cross-validated)",
    "ElasticNetCV": "Elastic net (cross-validated)",
    "BayesianRidge": "Bayesian ridge",
    "Huber": "Huber (robust linear)",
    "Hgb": "Histogram-based gradient boosting",
    "Xgboost": "XGBoost",
    "Stack_Ridge_Hgb_Xgb": "Stacked ensemble (ridge + HGB + XGBoost)",
}

# Default admission-location keyword filters.  These are matched
# case-insensitively as substrings of the admission field, and they are the
# one part of the configuration that is genuinely site-specific: replace them
# with the wording your own laboratory information system uses.
DEFAULT_ADMISSION_FILTERS = {
    "icu": ["YOĞUN", "YOĞ.", "YOG.", "yoğun"],
    "inpatient": ["Servis", "SERVİS", "Klinik", "KLİNİĞİ", "KLİN", "Klin",
                  "ONKO.", "ONKO", "PALYATİ", "TRAVMA"],
    "emergency": ["ACİL", "Acil", "ALAN", "Alan", "alan", "Sarı", "sarı",
                  "Yeşil", "yeşil", "Kırmızı", "kırmızı"],
    "outpatient": ["POL.", "Poliklinik", "POLİKLİNİĞİ", "pol.", "Pol.",
                   "pol", "Pol", "POLÜ"],
}


@dataclass
class DataConfig:
    """Where the results come from and how a raw extract becomes a series."""

    data_path: str = ""
    analyte_name: str = "Analyte"
    unit: str = ""
    # Source column names, mapped onto the canonical internal names.
    col_sampling_time: str = "Sampling_Time"
    col_gender: str = "Gender"
    col_age: str = "Age"
    col_admission: str = "Admission"
    col_result: str = "Results"
    male_label: str = "MALE"
    female_label: str = "FEMALE"
    already_prepared: bool = False
    save_prepared_csv: bool = False

    lower_measurement_limit: float = 0.0
    upper_measurement_limit: float = 1000.0
    age_min: int = 18
    age_max: int = 0            # 0 = no upper age limit
    target_population: str = "All"
    admission_filters: Dict[str, List[str]] = field(
        default_factory=lambda: {k: list(v) for k, v in DEFAULT_ADMISSION_FILTERS.items()}
    )

    results_per_day: int = 1000
    training_ratio: float = 0.6


@dataclass
class PreprocessConfig:
    """Truncation, out-of-limit handling, transformation, normality gate."""

    truncations: List[str] = field(
        default_factory=lambda: ["Kesme Yok", "%1-%99", "MAD", "RDDg"])
    exclusions: List[str] = field(
        default_factory=lambda: ["Dışlama", "Winsorizasyon"])
    transformations: List[str] = field(
        default_factory=lambda: ["Transformasyon Yok", "Yeo-Johnson"])
    mad_k: float = 3.0
    rcvg_percent: float = 5.0       # RDDg limit, in percent
    apply_standard_scaler: bool = True
    kurtosis_limit: float = 7.0
    skewness_limit: float = 2.0
    enforce_normality: bool = True


@dataclass
class ControlConfig:
    """Moving statistic, window and control-limit derivation."""

    movstats: List[str] = field(
        default_factory=lambda: ["Hareketli Ortalama", "Hareketli Medyan", "ÜAHO"])
    windows: List[int] = field(default_factory=lambda: [20, 30, 50])
    control_limit_method: str = "daily_extremes_percentiles"
    lower_percentile: float = 5.0
    upper_percentile: float = 95.0
    k_sigma: float = 3.0


@dataclass
class BiasConfig:
    """How systematic error is introduced into the test set."""

    bias_mode: str = "add"
    tea_percent: float = 6.0        # total allowable error, in percent
    tea_multiple: float = 5.0       # series runs from -n x TEa to +n x TEa
    step_divisor: float = 4.0       # in steps of TEa / divisor
    bias_start_in_day: int = 150


@dataclass
class RunConfig:
    """Model grid and run-time behaviour."""

    models: List[Tuple[str, Dict[str, Any]]] = field(
        default_factory=lambda: [(n, dict(p)) for n, p in DEFAULT_MODEL_GRID])
    oof_cv: int = 5
    output_dir: str = "Output"
    save_joblib: bool = True
    save_plots: bool = False


@dataclass
class AppConfig:
    data: DataConfig = field(default_factory=DataConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    bias: BiasConfig = field(default_factory=BiasConfig)
    run: RunConfig = field(default_factory=RunConfig)

    # ---- persistence -----------------------------------------------------
    def to_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, path: str) -> "AppConfig":
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        cfg = cls()
        for section, klass in (("data", DataConfig), ("preprocess", PreprocessConfig),
                               ("control", ControlConfig), ("bias", BiasConfig),
                               ("run", RunConfig)):
            if section in raw:
                obj = getattr(cfg, section)
                for key, value in raw[section].items():
                    if hasattr(obj, key):
                        setattr(obj, key, value)
        # JSON turns the model grid into lists; restore the tuple shape.
        cfg.run.models = [(m[0], dict(m[1])) for m in cfg.run.models]
        return cfg

    # ---- derived values --------------------------------------------------
    def n_preprocess_configs(self) -> int:
        """Pre-processing combinations, after collapsing the vacuous ones.

        Without truncation the handling rule has nothing to act on, so
        'no truncation' contributes one configuration per transformation
        rather than one per (handling rule x transformation).
        """
        n_trans = max(len(self.preprocess.transformations), 1)
        n_excl = max(len(self.preprocess.exclusions), 1)
        n = 0
        for trunc in self.preprocess.truncations:
            n += n_trans if trunc == "Kesme Yok" else n_trans * n_excl
        return n

    def n_pipelines(self) -> int:
        return (self.n_preprocess_configs()
                * max(len(self.control.movstats), 1)
                * max(len(self.control.windows), 1)
                * max(len(self.run.models), 1))
