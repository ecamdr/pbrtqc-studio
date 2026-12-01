from __future__ import annotations
from dataclasses import dataclass, asdict
from pickle import NONE
from typing import Optional, Tuple, Dict, Any, Literal, List

import hashlib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler

from .DataImport import CommonDfColsNames
from .Regression import RARTQC
try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - progress bars only
    def tqdm(iterable=None, *args, **kwargs):
        return iterable if iterable is not None else []
# ==========================================================
# Parameter classes
# ==========================================================

@dataclass
class ControlLimits:
    method: Literal[
        "overall_percentiles",
        "daily_extremes_percentiles",
        "daily_mean_pm_k_sigma",
        "mean_of_daily_percentiles"
    ] = "daily_extremes_percentiles"
    lower_q: float = 5.0     # lower percentile
    upper_q: float = 95.0    # upper percentile
    k_sigma: float = 3.0     # for daily_mean_pm_k_sigma
    # allowed pairs for mean_of_daily_percentiles:
    # (5,95), (2.5,97.5), (1,99)

@dataclass
class NPeds:
    mins_list: np.ndarray
    medians_list: np.ndarray
    means_list: np.ndarray
    maxs_list: np.ndarray
    NPed_95_list : np.ndarray
    def to_series(self):
        return pd.Series(asdict(self))

    def to_dict(self):
        return asdict(self)

    def to_df(self):
        return pd.DataFrame(asdict(self))



@dataclass
class TrainingParameters:
    """Training / processing parameters.

    Notlar
    -----
    - truncation_param: ["Kesme Yok", "%1-%99", "%5-%95", "RDDg", "MAD", "ÇAA"]
    - exclusion_param: ["Dışlama", "Winsorizasyon"]
    - transformation_param: ["Transformasyon Yok", "None", "Box-Cox", "Yeo-Johnson", "Ln", "Log10", "Karekök"]
    - mov_stat_param: ["ÜAHO", "Hareketli Ortalama", "Hareketli Medyan"]  # Example; the moving-statistic calculations are kept as a template in this file
    """
    analyte_name: str = None
    unit:str = None
    # --- Truncation & Exclusion ---
    truncation_param: str = "Kesme Yok"          # ["Kesme Yok", "%1-%99", "%5-%95", "RDDg", "MAD", "ÇAA"]
    exclusion_param: str = "Dışlama"             # ["Dışlama", "Winsorizasyon"]
    limit_RCVg: float = 5.0                       # percent for RDDg (RCVg), e.g. 5.0 → 5 %
    mad_k: float = 3.0                            # k for the MAD-based limits

    # --- Transformation ---
    transformation_param: str = "Transformasyon Yok"  # ["Transformasyon Yok", "None", "Box-Cox", "Yeo-Johnson", "Ln", "Log10", "Karekök"]
    apply_standard_scaler: bool = True
    # --- Moving statistics (template) ---
    mov_stat_param: str = "Hareketli Ortalama"
    block_size: int = 20
    control_limits_config: Optional[ControlLimits] = None

    # --- Data shape / bias (opsiyonel) ---
    ppd: int = 1000
    bias_start_in_day: int = 0
    bias_array: Optional[np.ndarray] = None

    # --- Domain constants ---
    tea: Optional[float] = None

    # --- Diagnostics ---
    kurt_limit: float = 7.0
    skew_limit: float = 2.0

    
    def to_series(self):
        return pd.Series(asdict(self))

    def to_dict(self):
        return asdict(self)

    def __post_init__(self):
        if isinstance(self.control_limits_config, dict):
            self.control_limits_config = ControlLimits(**self.control_limits_config)
        if self.truncation_param == "Kesme Yok":
            self.exclusion_param = ""     
@dataclass
class OutputInfoParameters:
    # Limits & statistics
    UTL: Optional[float]
    LTL: Optional[float]
    sigma: Optional[float]  # half-width/sigma
    
    # Transform parametreleri
    lambda_value: Optional[float]

    # Descriptive statistics
    kurtosis: Optional[float]
    skewness: Optional[float]
    scaler_mean: Optional[float]
    scaler_std: Optional[float]
    nan_after_transformation: Optional[int]
    loss_perc: Optional[float]
    full_file_name: Optional[str]
    full_caption_name: Optional[str]

    # Control limits (template)
    UCL: Optional[float]
    LCL: Optional[float]
    percentage_out_of_limits: float

    false_positive_rate_points: Optional[float] # α_points (0–1)
    false_positive_rate_days:   Optional[float] # α_days   (0–1)
    arl0_points:                Optional[float] # 1/α_points
    arl0_days:                  Optional[float] # 1/α_days
    RCVQ_overall: Optional[float]
    RCVM_overall: Optional[float]
    # Sampling deviations (template)
    daily_stats_df: Optional[pd.DataFrame]
    nped_stats_df: Optional[pd.DataFrame]
    
    def to_series(self):
        return pd.Series(asdict(self))

    def to_dict(self):
        return asdict(self)

# ==========================================================
# Helper functions (limits, summary hash, etc.)
# ==========================================================

def _compose_names(tp: TrainingParameters) -> Tuple[str, str]:
    full_file_name = (
        f"{tp.truncation_param}_"
        f"{tp.exclusion_param}_"
        f"{tp.transformation_param}_"
        f"{tp.mov_stat_param}_"
        f"{tp.block_size}"
    )
    full_caption_name = (
        f"{tp.truncation_param}, "
        f"{tp.exclusion_param}, "
        f"{tp.transformation_param}, "
        f"{tp.mov_stat_param}(Pencere - {tp.block_size})"
    )
    return full_file_name, full_caption_name 

def _limits_percentile(y: np.ndarray, p_low: float = 1.0, p_high: float = 99.0) -> Tuple[float, float]:
    lo = float(np.nanpercentile(y, p_low))
    hi = float(np.nanpercentile(y, p_high))
    return lo, hi


def _limits_iqr(y: np.ndarray, whisker: float = 1.5) -> Tuple[float, float]:
    q1 = float(np.nanpercentile(y, 25))
    q3 = float(np.nanpercentile(y, 75))
    iqr = q3 - q1
    return q1 - whisker * iqr, q3 + whisker * iqr


def _sigma_halfwidth(lower: float, upper: float, std_data: float) -> float:
    """Express the half-width of the lower/upper limits in sigma units (0 if std=0)."""
    if not np.isfinite(std_data) or std_data <= 0:
        return 0.0
    return float(((upper - lower) / 2.0) / std_data)


def _limits_rddg(y: np.ndarray, rcv_percent: float = 5.0) -> Tuple[float, float]:
    """
    RDDg (RCVg): mean-based percentage limits.
    ll = mean - mean * (RCVg/100)
    ul = mean + mean * (RCVg/100)
    """
    mean_data = float(np.nanmean(y))
    delta = abs(mean_data) * (rcv_percent / 100.0)
    lo = mean_data - delta
    hi = mean_data + delta
    return lo, hi


def _mad_sigma(x: np.ndarray) -> Tuple[float, float]:
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    sigma_hat = 1.4826 * mad
    return med, sigma_hat


def _mad_bounds(x: np.ndarray, k: float = 3.0) -> Tuple[float, float, float]:
    med, sigma_hat = _mad_sigma(x)
    if not np.isfinite(sigma_hat) or sigma_hat <= 0:
        raise ValueError("MAD=0 or NaN: limits could not be computed.")
    lower = med - k * sigma_hat
    upper = med + k * sigma_hat
    return lower, upper, k


def _get_kurt_skew(arr: np.ndarray) -> Tuple[float, float]:
    kurt = stats.kurtosis(arr, axis=None, fisher=True, nan_policy='omit')
    skew = stats.skew(arr, axis=None, nan_policy='omit')
    return float(kurt), float(skew)


def _apply_daily_bias(series: pd.Series,
                      bias: float,
                      day_len: int = 1000,
                      start_idx: int = 150) -> tuple[np.ndarray, int]:
    """
    Applies bias to data split into daily blocks.
    Multiplikatif: x -> x * (1 + bias)
    
    Parameters
    ----------
    series : pd.Series veya array-like
        Tek kolonluk veri.
    bias : float
        Bias coefficient (e.g. 0.02 -> 2 % increase).
    day_len : int
        Number of observations per day.
    start_idx : int
        Index at which the bias starts (0-based).
    
    Returns
    -------
    out : np.ndarray
        1D array with the bias applied.
    n : int
        Total length to which the bias was applied (trimmed).
    """
    arr = np.asarray(series, dtype=float)
    n_days = arr.size // day_len
    n = n_days * day_len
    if n == 0:
        return np.array([], dtype=float), 0

    if not (0 <= start_idx < day_len):
        raise ValueError(f"start_idx {start_idx} [0,{day_len-1}] range required.")

    arr = arr[:n]                       # trim to whole days
    blocks = arr.reshape(n_days, day_len)
    if bias != 0.0:
        blocks[:, start_idx:] *= (1.0 + bias)  # vectorised multiplication
    return blocks.ravel(), n


def _extract_Xy(df: pd.DataFrame, cols_names) -> tuple[pd.DataFrame, pd.Series]:
    """Extracts X and y according to CommonDfColsNames; silently skips missing population flags."""
    y_col = getattr(cols_names, "results", "Results")
    st_col = getattr(cols_names, "sampling_time", "Sampling_Time")
    g_col  = getattr(cols_names, "gender", "Gender")
    age_col= getattr(cols_names, "age", "Age")
    popflag_list = getattr(cols_names, "popflags", ["popflag_all","popflag_inpatient","popflag_icu","popflag_emergency","popflag_outpatient"])

    base_cols = [st_col, g_col, age_col]
    pop_cols = [c for c in popflag_list if c in df.columns]
    X_cols = base_cols + pop_cols

    X = df[X_cols].copy()
    y = df[y_col].astype(float).copy()
    return X, y

# ==========================================================
# Main processing class
# ==========================================================

class ProcessingModel:
    def __init__(self, training_params: TrainingParameters):
        self.training_params = training_params
        self.scaler = None
        self.output_params = OutputInfoParameters(
            UTL=None,
            LTL=None,
            sigma=None,
            lambda_value=None,
            kurtosis=None,
            skewness=None,
            scaler_mean=None,
            scaler_std=None,
            UCL=None,
            LCL=None,
            percentage_out_of_limits=None,
            false_positive_rate_points=None,
            false_positive_rate_days=None, 
            arl0_points=None, 
            arl0_days=None, 
            nan_after_transformation=None,
            loss_perc=None,
            full_file_name=None,
            full_caption_name=None,
            RCVM_overall=None,
            RCVQ_overall=None,
            daily_stats_df=None,
            nped_stats_df=None,

        )

    # -----------------------------
    # Mask / winsorisation generation (cached)
    # -----------------------------

    def Determine_Truncation_Limit(self, data_array: np.ndarray) -> Dict[str, Any]:
        """
        Computes the limits for the selected truncation strategy.
        Returns:
          {
            'method': str,
            'lower': float,
            'upper': float,
            'z_halfwidth': float,   # (upper-lower)/2 divided by std
            'mean': float,
            'std': float,
            'extras': dict          # method-specific extra information
          }
        Also sets self.lower_tl, self.upper_tl and self.z_score.
        """
        tp = self.training_params
    
        # Safe statistics
        mean_data = float(np.nanmean(data_array))
        std_data = float(np.nanstd(data_array))
    
        # Reasonable defaults if not in the parameters
        rcv = getattr(tp, "limit_RCVg", 5.0)            # %
        whisker = getattr(tp, "iqr_whisker", 1.5)       # IQR multiplier
        mad_k = getattr(tp, "mad_k", 3.0)               # k for MAD
        method = getattr(tp, "truncation_param", "Kesme Yok")
    
        # Stratejiler
        def _no_cut():
            lo = float(np.nanmin(data_array))
            hi = float(np.nanmax(data_array))
            return lo, hi, {'note': 'Full range (min-max)'}
    
        def _rddg():
            lo, hi = _limits_rddg(data_array, rcv_percent=rcv)
            return lo, hi, {'rcv_percent': rcv, 'center': mean_data}
    
        def _p5_95():
            lo, hi = _limits_percentile(data_array, 5.0, 95.0)
            return lo, hi, {'p_low': 5.0, 'p_high': 95.0}
    
        def _p1_99():
            lo, hi = _limits_percentile(data_array, 1.0, 99.0)
            return lo, hi, {'p_low': 1.0, 'p_high': 99.0}
    
        def _iqr():
            lo, hi = _limits_iqr(data_array, whisker=whisker)
            return lo, hi, {'whisker': whisker}
    
        def _mad():
            lo, hi, k = _mad_bounds(data_array, k=mad_k)
            med, sigma_hat = _mad_sigma(data_array)
            return lo, hi, {'k': k, 'median': float(med), 'sigma_hat': float(sigma_hat)}
        
        strategies = {
            "Kesme Yok": _no_cut,
            "RDDg": _rddg,
            "%5-%95": _p5_95,
            "%1-%99": _p1_99,
            "ÇAA": _iqr,          # Tukey box-plot whiskers (IQR); 'ÇAA' is the Turkish abbreviation for IQR
            "MAD": _mad,          # Alternative name
        }
    
        if method not in strategies:
            raise ValueError(f"Unknown truncation_param: {method}")
    
        lower, upper, extras = strategies[method]()
        z_half = _sigma_halfwidth(lower, upper, std_data)
    
        # Keep the legacy fields
        self.output_params.LTL = lower
        self.output_params.UTL = upper
        self.output_params.sigma = z_half
    
        # Structured return value
        return {
            'method': method,
            'lower': float(lower),
            'upper': float(upper),
            'z_halfwidth': float(z_half),
            'mean': mean_data,
            'std': std_data,
            'extras': extras
        }

    def Truncate_Data(self, data_array):

        if self.training_params.truncation_param == "Kesme Yok":
            return data_array
        if not self.training_params.exclusion_param:
            return data_array
        if self.training_params.exclusion_param == "Dışlama":
            trunc_idx = (data_array > self.output_params.UTL) | (data_array < self.output_params.LTL)
            data_array[trunc_idx] = np.nan
        elif self.training_params.exclusion_param == "Winsorizasyon":
            data_array = np.clip(data_array, self.output_params.LTL, self.output_params.UTL)
        else:
            raise ValueError(f"Unknown exclusion_param: {self.training_params.exclusion_param}")

        cur_mask = np.isnan(data_array)
        if np.all(cur_mask):
            print("Warning: All data became NaN after TRUNCATION.")

        return data_array

    # -----------------------------
    # Transform appliers
    # -----------------------------

    def _transform_target_no_fit(self, arr: np.ndarray) -> np.ndarray:
        x = np.asarray(arr, dtype=float)

        method = getattr(self.training_params, "transformation_param", "Transformasyon Yok")
        lam    = getattr(self.output_params,   "lambda_value",        None)

        # 1) The same target transformation
        if method == "Transformasyon Yok":
            y = x
        elif method == "Yeo-Johnson":
            if lam is None:
                raise ValueError("No lambda_value for Yeo-Johnson; it was not fitted on the training set.")
            y = stats.yeojohnson(x, lmbda=lam)
        elif method == "Karekök":
            if np.any(x < 0): raise ValueError("Negative prediction for the square-root transformation.")
            y = np.sqrt(x)
        elif method == "Ln":
            if np.any(x <= 0): raise ValueError("Zero/negative prediction for the ln transformation.")
            y = np.log(x)
        elif method == "Log10":
            if np.any(x <= 0): raise ValueError("Zero/negative prediction for the log10 transformation.")
            y = np.log10(x)
        else:
            raise ValueError(f"Bilinmeyen transformation_param: {method}")

        # 2) The same StandardScaler (must have been fitted on the training set)
        if self.training_params.apply_standard_scaler:
            if getattr(self, "scaler", None) is None:
                raise ValueError("No scaler: it was not fitted during training (was Normalization_Process called?).")
            y = self.scaler.transform(y.reshape(-1, 1)).ravel()

        return y

    def Transformation_Data(self, data_array, *, is_training: bool = False):
        nan_mask = np.isnan(data_array)
        x = data_array[~nan_mask]

        # Stored lambda (filled after training)
        lam = getattr(self.output_params, "lambda_value", None)

        def require(cond, msg):
            if not cond:
                raise ValueError(msg)

        # --- TRANSFORMATIONS ---
        if self.training_params.transformation_param == "Transformasyon Yok":
            y = x.astype(float)
            lam_out = lam

        elif self.training_params.transformation_param == "Yeo-Johnson":
            # Learn lambda on the training set; apply the stored lambda on the test set
            if is_training or (lam is None):
                y, lam_out = stats.yeojohnson(x)
            else:
                y = stats.yeojohnson(x, lmbda=lam)
                lam_out = lam

        elif self.training_params.transformation_param == "Karekök":
            require(np.all(x >= 0), "Values must be >= 0 for the square-root transformation.")
            y = np.sqrt(x)
            lam_out = None

        elif self.training_params.transformation_param == "Ln":
            require(np.all(x > 0), "Values must be > 0 for ln. Zero/negative values found.")
            y = np.log(x)
            lam_out = None

        elif self.training_params.transformation_param == "Log10":
            require(np.all(x > 0), "Values must be > 0 for log10. Zero/negative values found.")
            y = np.log10(x)
            lam_out = None

        else:
            raise ValueError(f"Invalid transformation parameter: {self.training_params.transformation_param}")

        # --- STANDARD SCALER ---
        if self.training_params.apply_standard_scaler:
            if is_training or (self.scaler is None):
                # FIT ON THE TRAINING SET ONLY
                self.scaler = StandardScaler().fit(y.reshape(-1, 1))
                self.output_params.scaler_mean = float(self.scaler.mean_[0])
                self.output_params.scaler_std  = float(self.scaler.scale_[0])
            # TRANSFORM ONLY IN THE TEST/BIAS STAGE
            y = self.scaler.transform(y.reshape(-1, 1)).ravel()

        # Update lambda
        self.output_params.lambda_value = lam_out

        # --- WRITE THE OUTPUT BACK ---
        out = np.full_like(data_array, np.nan, dtype=float)
        out[~nan_mask] = y
        cur_mask = np.isnan(out)
        self.output_params.nan_after_transformation = int(cur_mask.sum())
        total = data_array.size 
        nan_after = int(np.isnan(out).sum())
        self.output_params.loss_perc = (nan_after / total * 100) if total else 0.0
        return out



    # -----------------------------
    # Truncation followed by transformation
    # -----------------------------
    def Normalization_Process(self, df: pd.DataFrame, result_name: str):
        data_array = df[result_name].to_numpy(dtype=float, copy=True)
        self.Determine_Truncation_Limit(data_array)
        out_truncated   = self.Truncate_Data(data_array)
        # is_training=True because this is the training flow
        out_transformed = self.Transformation_Data(out_truncated, is_training=True)
        kurt, skew = _get_kurt_skew(out_transformed)
        self.output_params.kurtosis = kurt
        self.output_params.skewness = skew
        return out_truncated, out_transformed


    # -----------------------------
    # Deriving the control limits from the moving statistic
    # -----------------------------

    def Apply_Mov_Stat_Daily(self, arr1d: np.ndarray, is_training: bool = False):
        """
        Reshapes the 1D series to (n_days, ppd), drops days that are all NaN,
        and computes the within-day moving statistic with the selected method
        (ÜAHO = EWMA / moving mean / SD / median). Default return: numpy array (n_days_kept, ppd).
        With is_training=True it also builds the daily summary + control limits and returns (array, df).
        """

        ppd = int(self.training_params.ppd)
        bs  = int(self.training_params.block_size)
        if bs <= 0:
            raise ValueError("block_size must be > 0.")

        n = (arr1d.size // ppd) * ppd
        if n == 0:
            raise ValueError(f"Data length does not fill one day (ppd={ppd}).")
        arr1d = arr1d[:n]

        arr2d = arr1d.reshape(-1, ppd) 

        df = pd.DataFrame(arr2d) 

        strategies = {
            # Exponentially weighted moving average (span=bs). Transpose for a within-day window.
            "ÜAHO"              : lambda _df: _df.T.ewm(span=bs, adjust=False).mean().T.to_numpy(dtype=float),
            "Hareketli Ortalama": lambda _df: _df.T.rolling(window=bs, min_periods=1).mean().T.to_numpy(dtype=float),
            "Hareketli SS"      : lambda _df: _df.T.rolling(window=bs, min_periods=1).std(ddof=0).T.to_numpy(dtype=float),
            "Hareketli Medyan"  : lambda _df: _df.T.rolling(window=bs, min_periods=1).median().T.to_numpy(dtype=float),
        }
        key = self.training_params.mov_stat_param
        if key not in strategies:
            raise ValueError(f"Unknown mov_stat_param: {key}")

        movstat_data = strategies[key](df)  
        
        # --- Training mode: summary + control limits + metrics ---

        if is_training:
            
            # --- per-row (day) summary ---
            def summarize_row(row: pd.Series) -> pd.Series:
                return pd.Series({
                    "min":    np.nanmin(row.values),
                    "max":    np.nanmax(row.values),
                    "mean":   np.nanmean(row.values),
                    "median": np.nanmedian(row.values),
                    "std":    np.nanstd(row.values, ddof=0),   # daily std
                    "p01":    np.nanpercentile(row.values, 1),
                    "p02_5":  np.nanpercentile(row.values, 2.5),
                    "p05":    np.nanpercentile(row.values, 5),
                    "p95":    np.nanpercentile(row.values, 95),
                    "p97_5":  np.nanpercentile(row.values, 97.5),
                    "p99":    np.nanpercentile(row.values, 99),
                })

            # movstat_array: output of strategies[...] (2D numpy), df: original DataFrame
            movstat_df = pd.DataFrame(movstat_data, index=df.index)
            summary_df  = movstat_df.apply(summarize_row, axis=1)

            # --- Control limit selection ---
            control_limits = self.training_params.control_limits_config
            if control_limits is None:
                control_limits = ControlLimits()
            elif isinstance(control_limits, dict):
                control_limits = ControlLimits(**control_limits)

            m  = control_limits.method
            lq = float(control_limits.lower_q)
            uq = float(control_limits.upper_q)

            # Helpers
            V = movstat_df.to_numpy(dtype=float)                # (day, within-day)
            valid_row = np.isfinite(V).any(axis=1)              # at least one valid value in the row
            day_min  = summary_df["min"].to_numpy()
            day_max  = summary_df["max"].to_numpy()
            day_mean = summary_df["mean"].to_numpy()
            day_std  = summary_df["std"].to_numpy()

            def row_nanpercentile(A: np.ndarray, q: float) -> np.ndarray:
                """NaN-safe percentile for each row (A: 2D)."""
                return np.nanpercentile(A, q, axis=1)

            if m == "overall_percentiles":
                flat = V.reshape(-1)
                self.output_params.LCL = float(np.nanpercentile(flat, lq))
                self.output_params.UCL = float(np.nanpercentile(flat, uq))

            elif m == "daily_extremes_percentiles":
                self.output_params.LCL = float(np.nanpercentile(day_min[valid_row], lq)) if valid_row.any() else np.nan
                self.output_params.UCL = float(np.nanpercentile(day_max[valid_row], uq)) if valid_row.any() else np.nan

            elif m == "daily_mean_pm_k_sigma":
                k = float(control_limits.k_sigma)
                lcls = day_mean - k * day_std
                ucls = day_mean + k * day_std
                self.output_params.LCL = float(np.nanmean(lcls[valid_row])) if valid_row.any() else np.nan
                self.output_params.UCL = float(np.nanmean(ucls[valid_row])) if valid_row.any() else np.nan

            elif m == "mean_of_daily_percentiles":
                if (lq, uq) not in [(5.0, 95.0), (2.5, 97.5), (1.0, 99.0)]:
                    raise ValueError("mean_of_daily_percentiles requires (5,95), (2.5,97.5) or (1,99).")
                daily_L = row_nanpercentile(V, lq)
                daily_U = row_nanpercentile(V, uq)
                self.output_params.LCL = float(np.nanmean(daily_L[valid_row])) if valid_row.any() else np.nan
                self.output_params.UCL = float(np.nanmean(daily_U[valid_row])) if valid_row.any() else np.nan

            else:
                raise ValueError(f"Bilinmeyen ControlLimits.method: {m}")

            self.output_params.daily_stats_df = summary_df
            
            mov_stat_1d = movstat_data.flatten()
            valid_points = np.isfinite(mov_stat_1d)
            num_total_points = int(valid_points.sum())
            num_out_of_limits = ((mov_stat_1d > self.output_params.UCL) | 
                                 (mov_stat_1d < self.output_params.LCL)) & valid_points
            num_out_of_limits = int(num_out_of_limits.sum())
            
            alpha_points = (num_out_of_limits / num_total_points) if num_total_points > 0 else np.nan
            arl0_points = (1.0 / alpha_points) if (alpha_points and alpha_points > 0) else np.inf
            
            self.output_params.percentage_out_of_limits = (num_out_of_limits / num_total_points) * 100 if num_total_points > 0 else 0.0

            
            # ---- ARL0 (False Positive Rate -> 1/alpha) ----

            # Per day (at least one alarm in a day => "flagged day")
            flags_2d = (movstat_data > self.output_params.UCL) | (movstat_data < self.output_params.LCL)
            valid_2d = np.isfinite(movstat_data)
            # So that days without valid points do not enter the false-alarm rate:
            has_any_valid = valid_2d.any(axis=1)
            flagged_day = (flags_2d & valid_2d).any(axis=1) & has_any_valid
            
            num_days_total = int(has_any_valid.sum())
            num_days_flagged = int(flagged_day.sum())
            
            if num_days_total > 0:
                alpha_days = num_days_flagged / num_days_total
            else:
                alpha_days = np.nan
            
            arl0_days = (1.0 / alpha_days) if (alpha_days and alpha_days > 0) else np.inf
            
            # Store the results
            self.output_params.false_positive_rate_points = float(alpha_points) if np.isfinite(alpha_points) else None
            self.output_params.false_positive_rate_days   = float(alpha_days)   if np.isfinite(alpha_days)   else None
            self.output_params.arl0_points                = float(arl0_points)  if np.isfinite(arl0_points)  else None
            self.output_params.arl0_days                  = float(arl0_days)    if np.isfinite(arl0_days)    else None  
            
            print("LCL, UCL= ", f"[{self.output_params.LCL:.2f}-{self.output_params.UCL:.2f}]", "Daily Min:", day_min.min())
            
            return movstat_data, summary_df

        # in test/production mode return only the numpy array
        return movstat_data



 
    # ---------------------------------------------------------------------------------------
    # TRADITIONAL / REGRESSION (SIMPLE, ML)
    # ---------------------------------------------------------------------------------------
    def RegressionCorrection(
        self,
        training_df: pd.DataFrame,
        cols_names,
        model_name: str = "conventional",
        model_params: dict | None = None,
        progress_cb=None,
        oof_cv: int = 0,   # >1 for a fast OOF
        ):
        """
        - Regr. modelini kur + fit
        - Produce the residuals
        - Daily moving statistic + control limits
        """
        prog = progress_cb or (lambda *a, **k: None)

        X_train, y_train = _extract_Xy(training_df, cols_names)
        mask = y_train.notna()
        X_train = X_train.loc[mask]
        y_train = y_train.loc[mask]
        prog("reg:build_model")
        qc = RARTQC(
            col=cols_names,
            model_name=model_name,
            model_params=model_params or {},
            use_popflags=True,
            time_series=False,
            use_tqdm_joblib=False,
        )

        prog("reg:fit")
        oof_metrics = qc.train(X_train, y_train, oof_cv=oof_cv)  # {'OOF_*': ...} or {}
        
        prog("reg:predict_residuals")
        yhat_tr = qc.est_.predict(qc.Xtr_fe_)
        y_tr = pd.Series(y_train, index=X_train.index, dtype=float)   
        residuals_train = (y_tr - yhat_tr).rename("residuals")

        residuals_train_array = residuals_train.to_numpy(copy=True)
        prog("movstat+CL:start")
        mov_array, movstat_summary_df = self.Apply_Mov_Stat_Daily(residuals_train_array, is_training=True)
        prog("movstat+CL:done")
        
        self.output_params.full_file_name, self.output_params.full_caption_name = _compose_names(self.training_params)
          
        return qc, residuals_train, oof_metrics, mov_array, movstat_summary_df





    # ---------------------------------------------------------------------------------------
    # VERIFY WITH TEST def VerifyTest(self, reg_model, test_df: pd.DataFrame, res_col: str):
    # ---------------------------------------------------------------------------------------

    def VerifyTestSystematic(
        self,
        reg_model,
        test_df: pd.DataFrame,
        res_col: str,
        *,
        bias_mode: str = "mult",                  # "mult" (percent) or "add" (absolute)
        bias_levels: np.ndarray | list | None = None,
        seed: int = 42,
    ):
        """
        Applies SYSTEMATIC error only:
          - bias_mode="mult": b as a % multiplier (e.g. 0.05 -> +5 %)
          - bias_mode="add" : b as an absolute shift (e.g. +0.2 units)

        Returns:
          sum_MNPed: float
          out_df   : DataFrame [bias, Npeds_*]
        """

        # ---------- 0) bias dizisi ----------
        if bias_levels is None:
            bias_array = np.asarray(self.training_params.bias_array, dtype=float)
        else:
            bias_array = np.asarray(bias_levels, dtype=float)

        if bias_mode not in ("mult", "add"):
            raise ValueError("bias_mode must be 'mult' or 'add'.")

        # ---- parametreler ----
        ppd        = self.training_params.ppd
        start_idx  = self.training_params.bias_start_in_day

        # ---- temel seri (Results) ----
        base_series = test_df[res_col].to_numpy(dtype=float, copy=True)
        n = (base_series.size // ppd) * ppd
        if n == 0:
            raise ValueError("Data length does not fill one day.")
        base_series = base_series[:n]
        test_head   = test_df.iloc[:n].copy()

        # ---- control-limit safety check ----
        LCL, UCL = self.output_params.LCL, self.output_params.UCL
        if not (np.isfinite(LCL) and np.isfinite(UCL)):
            raise ValueError("LCL/UCL are not defined.")
        if LCL > UCL:
            LCL, UCL = UCL, LCL

        # ---- model name / is it the traditional arm? ----
        model_name = (reg_model.model_name or "").lower() if hasattr(reg_model, "model_name") else ""
        is_conventional = model_name in ("conventional", "none") or \
                          getattr(reg_model, "est_", None).__class__.__name__ == "ConventionalRegressor"

        # ---- produce the predictions once ----
        if is_conventional:
            yhat_series = pd.Series(np.zeros(n, dtype=float), index=test_head.index, name="y_pred")
        else:
            test_out = reg_model.test(test_head, y_test=None)  # fit YOK
            yhat_series = test_out["y_pred"].iloc[:n].copy()

        # ---- prediction in z-space (ŷ) ----
        if is_conventional:
            yhat_z_full = np.zeros(n, dtype=float)
        else:
            # The model was already trained in YJ+StandardScaler space,
            # so no re-transformation: it stays in z-space.
            yhat_z_full = yhat_series.values.astype(float)

        # ---- NPed result stores ----
        npeds = NPeds(
            mins_list=np.empty(len(bias_array)),
            medians_list=np.empty(len(bias_array)),
            means_list=np.empty(len(bias_array)),
            maxs_list=np.empty(len(bias_array)),
            NPed_95_list=np.empty(len(bias_array)),
        )

        # Day blocks and bias mask
        blocks = base_series.reshape(-1, ppd)
        bias_mask = np.zeros_like(blocks, dtype=float)
        bias_mask[:, start_idx:] = 1.0  # part of the day that receives the bias
        
        all_first_errs = [] 
        
        # ---- Bias loop ----
        for i, bf in enumerate(bias_array):
            if bias_mode == "mult":
                biased = blocks * (1.0 + bf * bias_mask)
            else:
                C_ref = np.nanmean(base_series)
                delta_abs = bf * C_ref
                biased = blocks + (delta_abs * bias_mask)

            biased_values = biased.ravel()

            # --- Y (observed) side: truncate + transform + scale ---
            y = self.Truncate_Data(biased_values)
            y = self.Transformation_Data(y, is_training=False)  # transform only (no fitting)

            # --- Residuals: difference in the same space ---
            residuals = y - yhat_z_full

            # Daily moving statistic (QC statistic)
            mov_daily_array = self.Apply_Mov_Stat_Daily(residuals, is_training=False)

            start = max(
                start_idx,
                (self.training_params.block_size - 1)
                if self.training_params.mov_stat_param in ("Hareketli Ortalama",
                                                           "Hareketli SS",
                                                           "Hareketli Medyan")
                else 0,
            )

            S = mov_daily_array[:, start:]
            valid  = np.isfinite(S)
            inside = ((S >= LCL) & (S <= UCL)) | (~valid)
            width  = S.shape[1]

            first_err = np.argmax(~inside, axis=1)
            first_err = np.where(inside.all(axis=1), width, first_err).astype(float)
            all_first_errs.append(first_err)
            


            npeds.mins_list[i]    = np.nanmin(first_err)
            npeds.medians_list[i] = np.nanmedian(first_err)
            npeds.means_list[i]   = np.nanmean(first_err)
            npeds.maxs_list[i]    = np.nanmax(first_err)
            npeds.NPed_95_list[i] = np.nanpercentile(first_err, 95)

        # ---- output table ----
        all_first_errs = np.concatenate(all_first_errs)
        IQR  = np.nanpercentile(all_first_errs, 75) - np.nanpercentile(all_first_errs, 25)
        MED  = np.nanmedian(all_first_errs)
        MAD  = np.nanmedian(np.abs(all_first_errs - MED))
        RCVQ = 0.75 * IQR / MED if MED != 0 else np.nan
        RCVM = 1.4826 * MAD / MED if MED != 0 else np.nan
        

        x_bias = (bias_array * 100.0) if (bias_mode == "mult") else bias_array
        sum_MNPed = float(np.nansum(npeds.medians_list))
        out_df = pd.DataFrame({
            "bias":         x_bias,
            "Npeds_min":    npeds.mins_list,
            "Npeds_median": npeds.medians_list,
            "Npeds_mean":   npeds.means_list,
            "Npeds_95NPed": npeds.NPed_95_list,
            "Npeds_max":    npeds.maxs_list,
        })
        
        self.output_params.RCVQ_overall = RCVQ
        self.output_params.RCVM_overall = RCVM
        print("RCVQ= ", RCVQ, ";RCVM= ", RCVM)
        self.output_params.daily_stats_df = out_df
        return sum_MNPed, out_df



