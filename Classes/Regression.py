from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import Ridge, ElasticNet, LinearRegression, BayesianRidge, LassoCV, HuberRegressor
from sklearn.svm import SVR, LinearSVR
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor, StackingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import KFold, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Lasso, RidgeCV, ElasticNetCV
from sklearn.kernel_approximation import Nystroem
try:
    import xgboost as xgb
    _HAS_XGB = True
except ImportError:  # pragma: no cover
    xgb = None
    _HAS_XGB = False
from sklearn.pipeline import Pipeline

from sklearn.base import BaseEstimator

# --- Optional dependencies -------------------------------------------------
# PyTorch is used only by SklearnPyTorchMLP, which is not part of the model
# grid evaluated in the paper. tqdm / tqdm_joblib are progress bars only.
# Both are made optional so that the package installs from requirements.txt
# without a deep-learning stack. Neither affects any computed value.
try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None
    nn = None
    _HAS_TORCH = False

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable=None, *args, **kwargs):
        if iterable is None:
            class _Null:
                def __enter__(self): return self
                def __exit__(self, *a): return False
                def update(self, *a, **k): pass
                def set_postfix_str(self, *a, **k): pass
            return _Null()
        return iterable

try:
    from tqdm_joblib import tqdm_joblib
except ImportError:  # pragma: no cover
    from contextlib import contextmanager as _cm

    @_cm
    def tqdm_joblib(*args, **kwargs):
        yield

from .DataImport import CommonDfColsNames

# ---------------- helpers ----------------
def _to_frame(X, cols: List[str]):
    if isinstance(X, pd.DataFrame):
        return X
    return pd.DataFrame(X, columns=cols[:X.shape[1]])


# ---------------- transformers ----------------
class DateTimeFeatures(BaseEstimator, TransformerMixin):
    """
    Sampling_Time → Month_sin/cos, DayOfWeek_sin/cos, Hour_sin/cos
    """
    def __init__(self, col: str = "Sampling_Time"):
        self.col = col
        self.feature_names_out_ = []

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = _to_frame(X, [self.col])
        dt = pd.to_datetime(X[self.col], errors="coerce")
        out = pd.DataFrame(index=X.index)

        month = dt.dt.month.fillna(0).astype(int)
        out["Month_sin"] = np.sin(2 * np.pi * month / 12.0)
        out["Month_cos"] = np.cos(2 * np.pi * month / 12.0)

        dow = dt.dt.dayofweek.fillna(0).astype(int)
        out["DayOfWeek_sin"] = np.sin(2 * np.pi * dow / 7.0)
        out["DayOfWeek_cos"] = np.cos(2 * np.pi * dow / 7.0)

        hour = dt.dt.hour.fillna(0).astype(int)
        out["Hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
        out["Hour_cos"] = np.cos(2 * np.pi * hour / 24.0)

        self.feature_names_out_ = list(out.columns)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_out_)


class GenderNormalize(BaseEstimator, TransformerMixin):
    """Gender → {'female','male','other'}; sonra OHE."""
    def __init__(self, col: str = "Gender"):
        self.col = col

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = _to_frame(X, [self.col])
        def norm(v):
            if pd.isna(v): return "other"
            if isinstance(v, str):
                t = v.strip().lower()
                if t in {"female","f","0"}: return "female"
                if t in {"male","m","1"}:   return "male"
                return "other"
            try:
                return "male" if float(v) != 0 else "female"
            except:
                return "other"
        return pd.DataFrame({self.col: X[self.col].map(norm)}, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.array([self.col])


class SelectColumns(BaseEstimator, TransformerMixin):
    def __init__(self, cols: List[str]):
        self.cols = cols
    def fit(self, X, y=None): return self
    def transform(self, X):
        X = _to_frame(X, self.cols)
        out = pd.DataFrame(index=X.index)
        for c in self.cols:
            out[c] = pd.to_numeric(X[c], errors="coerce")
        return out.fillna(0.0)
    def get_feature_names_out(self, input_features=None):
        return np.array(self.cols)


class SklearnPyTorchMLP(BaseEstimator):
    def __init__(self, hidden=[256,128,64], dropout=0.3,
                 lr=1e-3, epochs=100, batch_size=512):
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size

    def fit(self, X, y):
        if not _HAS_TORCH:
            raise ImportError(
                "SklearnPyTorchMLP requires PyTorch. Install it with "
                "`pip install torch`. This model is optional and is not part "
                "of the model grid used in the published analysis."
            )
        # X has already been through StandardScaler (in the preprocessor)
        X_t = torch.FloatTensor(X)
        y_t = torch.FloatTensor(y.values if hasattr(y,'values') else y)
        
        layers = []
        in_dim = X_t.shape[1]
        for h in self.hidden:
            layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(self.dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.model_ = nn.Sequential(*layers)
        
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        
        for epoch in range(self.epochs):
            for i in range(0, len(X_t), self.batch_size):
                xb = X_t[i:i+self.batch_size]
                yb = y_t[i:i+self.batch_size].unsqueeze(1)
                opt.zero_grad()
                loss_fn(self.model_(xb), yb).backward()
                opt.step()
        return self

    def predict(self, X):
        X_t = torch.FloatTensor(X)
        with torch.no_grad():
            return self.model_(X_t).squeeze().numpy()


# ---------------- estimators ----------------
class ConventionalRegressor(BaseEstimator):
    """Applies no correction; predict always returns 0 (residual = y)."""
    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=float)



def _require_xgboost():
    if not _HAS_XGB:
        raise ImportError(
            "This model family needs the XGBoost library. Install it with "
            "`pip install xgboost`, or deselect the XGBoost and stacked-ensemble "
            "families on the Models tab."
        )


def _filtered(est, params: Dict[str, Any]):
    """Keeps only the parameters the given estimator supports."""
    if isinstance(est, Pipeline):
        base = est
    else:
        base = est
    valid = base.get_params().keys()
    return {k: v for k, v in (params or {}).items() if k in valid}

def make_estimator(name: str, params: Optional[Dict[str, Any]] = None):
    params = params or {}
    key = (name or "").strip().lower()

    alias = {
        "geleneksel":"conventional", "lineer":"linear",
        "rastgele orman":"rf", "randomforest":"rf",
        "histgb":"hgb", "histgradientboosting":"hgb",
        "lineersvr":"linearsvr",
        "stack_ridge_hgb_xgb":"stack_ridge_hgb_xgb",
        "ridge":"ridge","lasso":"lasso","lassocv":"lassocv",
        "ridgecv":"ridgecv","elasticnetcv":"elasticnetcv",
        "elasticnet":"elasticnet","svr":"svr","mlp":"mlp",
        "conventional":"conventional","none":"conventional",
        "rf":"rf","hgb":"hgb","bayesianridge":"bayesianridge",
        "xgboost":"xgboost","kernelridge":"kernelridge",
        "krr_nystroem":"krr_nystroem",
        "linear":"linear","ols":"linear",
        "huber":"huber"
    }
    key = alias.get(key, key)

    # --- helpers: builders for scaled pipelines ---
    def _scaled(est):
        return Pipeline([("scaler", StandardScaler()), ("model", est)])

    # --- modeller ---
    if key == "conventional":
        return ConventionalRegressor()

    if key == "linear":
        est = _scaled(LinearRegression())
        return est.set_params(**_filtered(est, params))

    if key == "ridge":
        est = _scaled(Ridge())
        return est.set_params(**_filtered(est, params))

    if key == "ridgecv":
        # wide default grid (if none given)
        if "alphas" not in params:
            params = {**params, "alphas": np.logspace(-4, 4, 25)}
        est = _scaled(RidgeCV())
        return est.set_params(**_filtered(est, params))

    if key == "lasso":
        est = _scaled(Lasso())
        return est.set_params(**_filtered(est, params))

    if key == "lassocv":
        # LassoCV added: safer selection
        if "alphas" not in params:
            params = {**params, "alphas": np.logspace(-4, 1, 20)}
        est = _scaled(LassoCV())
        return est.set_params(**_filtered(est, params))

    if key == "elasticnet":
        est = _scaled(ElasticNet())
        return est.set_params(**_filtered(est, params))

    if key == "elasticnetcv":
        # ElasticNetCV has no 'selection' parameter; add n_alphas/cv
        default = {"l1_ratio": [0.2, 0.5, 0.8], "n_alphas": 200, "cv": 5}
        for k, v in default.items():
            params.setdefault(k, v)
        params.pop("selection", None)
        est = _scaled(ElasticNetCV())
        return est.set_params(**_filtered(est, params))

    if key == "bayesianridge":
        est = _scaled(BayesianRidge())
        return est.set_params(**_filtered(est, params))

    if key == "huber":
        est = _scaled(HuberRegressor())
        return est.set_params(**_filtered(est, params))

    if key == "svr":
        est = _scaled(SVR())
        return est.set_params(**_filtered(est, params))

    if key == "linearsvr":
        est = _scaled(LinearSVR())
        return est.set_params(**_filtered(est, params))

    if key == "kernelridge":
        est = _scaled(KernelRidge())
        return est.set_params(**_filtered(est, params))

    if key == "krr_nystroem":
        gamma = params.get("gamma", 1e-3)
        n_comp = params.get("n_components", 8000)
        alpha = params.get("alpha", 1.0)
        # scaling + Nyström + Ridge
        return Pipeline([
            ("scaler", StandardScaler()),
            ("feat", Nystroem(kernel="rbf", gamma=gamma, n_components=n_comp, random_state=42)),
            ("reg", Ridge(alpha=alpha))
        ])

    if key == "rf":
        return RandomForestRegressor(**_filtered(RandomForestRegressor(), params))

    if key == "hgb":
        return HistGradientBoostingRegressor(**_filtered(HistGradientBoostingRegressor(), params))

    if key == "mlp":
        est = _scaled(MLPRegressor())
        return est.set_params(**_filtered(est, params))

    if key == "xgboost":
        _require_xgboost()
        return xgb.XGBRegressor(**params)

    if key == "stack_ridge_hgb_xgb":
        _require_xgboost()
        # wrap the base models that need scaling in a pipeline
        ridge = _scaled(Ridge(**params.get("Ridge", {})))
        hgb   = HistGradientBoostingRegressor(**params.get("Hgb", {}))
        xgbm  = xgb.XGBRegressor(**params.get("Xgboost", {}))
        final = Ridge(**params.get("final", {"alpha": 1.0}))
        return StackingRegressor(
            estimators=[("ridge", ridge), ("hgb", hgb), ("xgb", xgbm)],
            final_estimator=final
        )

    if key == "stack_ridge_hgb":
        ridge = _scaled(Ridge(**params.get("ridge", params.get("Ridge", {}))))
        hgb   = HistGradientBoostingRegressor(**params.get("hgb", params.get("Hgb", {})))
        final = Ridge(**params.get("final", {"alpha": 1.0}))
        return StackingRegressor(estimators=[("ridge", ridge), ("hgb", hgb)], final_estimator=final)

    raise ValueError(f"Bilinmeyen model: {name}")





# ======================= RARTQC ==========================
class RARTQC:
    """
    - train(X_train, y_train): FITS the preprocessor on the training set only, fits the selected model,
      (optionally) computes a fast OOF; stores the metrics and OOF residuals.
    - test(X_test, y_test=None): transforms/predicts with the preprocessor LEARNED IN TRAINING;
      returns metrics and residuals if y_test is given (NO fitting).
    - fast_compare(models): quickly compares several models on the same TRAIN feature matrix.
    - safe_oof(...): returns OOF scores, fitting preproc+model per fold (strict methodology).
    """
    def __init__(
        self,
        col: CommonDfColsNames,
        model_name: str = "ridge",
        model_params: Optional[Dict[str, Any]] = None,
        use_popflags: bool = True,
        time_series: bool = False,
        random_state: int = 42,
        use_tqdm_joblib: bool = True
    ):
        self.col = col
        self.model_name = model_name
        self.model_params = model_params or {}
        self.use_popflags = use_popflags
        self.time_series = time_series
        self.random_state = random_state
        self.use_tqdm_joblib = use_tqdm_joblib

        self.pre_: Optional[ColumnTransformer] = None
        self.est_: Optional[BaseEstimator] = None

        self.feat_names_: Optional[np.ndarray] = None
        self.Xtr_fe_: Optional[np.ndarray] = None
        self.ytr: Optional[pd.Series] = None

        self.oof_pred_: Optional[pd.Series] = None
        self.oof_resid_: Optional[pd.Series] = None
        self.oof_metrics_: Optional[Dict[str, float]] = None

    # ---------- internal: build preprocessor ----------
    def _build_preprocessor(self, X_columns: List[str]) -> ColumnTransformer:
        dt_block = Pipeline([("dt", DateTimeFeatures(col=self.col.sampling_time)),
                             ("scale", StandardScaler())])

        num_block = Pipeline([("sel", SelectColumns([self.col.age])),
                              ("scale", StandardScaler())])

        gender_block = Pipeline([("norm", GenderNormalize(col=self.col.gender)),
                                 ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))])

        transformers = [
            ("dt", dt_block, [self.col.sampling_time]),
            ("num", num_block, [self.col.age]),
            ("gender", gender_block, [self.col.gender]),
        ]

        if self.use_popflags:
            candidate = ["popflag_all","popflag_inpatient","popflag_icu","popflag_emergency","popflag_outpatient"]
            pop_cols = [c for c in candidate if c in X_columns]
            if pop_cols:
                transformers.append(("pop", SelectColumns(pop_cols), pop_cols))

        pre = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            sparse_threshold=0.0,
            verbose_feature_names_out=False
        )
        return pre

    # ---------- internal: fit/transform features ----------
    def _fit_transform_train_features(self, X_train: pd.DataFrame) -> np.ndarray:
        self.pre_ = self._build_preprocessor(X_train.columns.tolist())
        desc = "Preprocessor fit_transform (train)"
        if self.use_tqdm_joblib:
            with tqdm_joblib(tqdm(desc=desc, total=None)):
                self.Xtr_fe_ = self.pre_.fit_transform(X_train)
        else:
            print(desc)
            self.Xtr_fe_ = self.pre_.fit_transform(X_train)

        try:
            self.feat_names_ = self.pre_.get_feature_names_out()
        except Exception:
            self.feat_names_ = np.array([f"f{i}" for i in range(self.Xtr_fe_.shape[1])])

        return self.Xtr_fe_



    def _transform_features(self, X: pd.DataFrame, stage: str = "test") -> np.ndarray:
        if self.pre_ is None:
            raise RuntimeError("The preprocessor has not been fitted yet. Call train() first.")
        desc = f"Preprocessor transform ({stage})"
        if self.use_tqdm_joblib:
            with tqdm_joblib(tqdm(desc=desc, total=None)):
                X_fe = self.pre_.transform(X)
        else:
            print(desc)
            X_fe = self.pre_.transform(X)
        return X_fe


    # ------------------ public API ------------------
    def train(self, X_train: pd.DataFrame, y_train: pd.Series, oof_cv: int = 0) -> Dict[str, float]:
        """
        Training: fit the preprocessor + estimator.
        If oof_cv>1, computes a fast estimator-level OOF with the preprocessor fixed (fast, small leakage risk).
        """
        self.ytr = pd.Series(y_train, index=X_train.index, dtype=float)
        Xtr_fe = self._fit_transform_train_features(X_train)
        print(f"Feature matrix shapes → train: {Xtr_fe.shape}")
        # estimator
        self.est_ = make_estimator(self.model_name, self.model_params)

        # fast OOF (preprocessor fixed)
        metrics = {}
        if oof_cv and oof_cv > 1:
            kf = KFold(n_splits=oof_cv, shuffle=not self.time_series, random_state=self.random_state)
            y_pred_oof = np.zeros(len(self.ytr), dtype=float)
            fold_iter = tqdm(enumerate(kf.split(Xtr_fe, self.ytr), 1), total=oof_cv, desc=f"OOF {self.model_name}")
            for fold, (tr_idx, val_idx) in fold_iter:
                est_fold = clone(self.est_)
                if self.use_tqdm_joblib:
                    with tqdm_joblib(tqdm(desc=f"fit {self.model_name} (fold {fold})", total=None)):
                        est_fold.fit(Xtr_fe[tr_idx], self.ytr.iloc[tr_idx])
                else:
                    est_fold.fit(Xtr_fe[tr_idx], self.ytr.iloc[tr_idx])
                y_pred_oof[val_idx] = est_fold.predict(Xtr_fe[val_idx])

            self.oof_pred_  = pd.Series(y_pred_oof, index=self.ytr.index)
            self.oof_resid_ = self.ytr - self.oof_pred_
            metrics = {
                "OOF_RMSE": float(np.sqrt(mean_squared_error(self.ytr, y_pred_oof))),
                "OOF_MAE":  float(mean_absolute_error(self.ytr, y_pred_oof)),
                "OOF_R2":   float(r2_score(self.ytr, y_pred_oof))
            }
            self.oof_metrics_ = metrics

        # full fit
        if self.use_tqdm_joblib:
            with tqdm_joblib(tqdm(desc=f"fit full {self.model_name}", total=None)):
                self.est_.fit(Xtr_fe, self.ytr)
        else:
            self.est_.fit(Xtr_fe, self.ytr)

        return metrics  # may be empty (if oof_cv=0)

    def test(self, X_test: pd.DataFrame, y_test: Optional[pd.Series] = None) -> Dict[str, Any]:
        """
        Test/inference: preprocessor transform + estimator predict.
        If y_test is given, metrics and residuals are computed as well.
        """
        Xte_fe = self._transform_features(X_test, stage="test")
        yhat = self.est_.predict(Xte_fe)

        out = {"y_pred": pd.Series(yhat, index=X_test.index, name="y_pred")}
        if y_test is not None:
            y_test = pd.Series(y_test, index=X_test.index, dtype=float)
            out["metrics"] = {
                "RMSE": float(np.sqrt(mean_squared_error(y_test, yhat))),
                "MAE":  float(mean_absolute_error(y_test, yhat)),
                "R2":   float(r2_score(y_test, yhat))
            }
            out["residuals"] = (y_test - yhat).rename("residuals")
        return out

    def fast_compare(self, models: Dict[str, Dict[str, Any]], X_test: Optional[pd.DataFrame] = None, y_test: Optional[pd.Series] = None, oof_cv: int = 0) -> pd.DataFrame:
        """
        After training (with the preprocessor fitted), quickly compares several
        models on the same TRAIN feature matrix. (oof_cv>1 → fast OOF)
        """
        if self.Xtr_fe_ is None:
            raise RuntimeError("Fit the preprocessor with train() first.")

        Xte_fe = None
        if X_test is not None:
            Xte_fe = self._transform_features(X_test, stage="fast_compare:test")
        results = []
        model_iter = tqdm(models.items(), desc="Models", total=len(models))
        for name, cfg in model_iter:
            model_iter.set_postfix_str(name)
            est = make_estimator(name, cfg)
            row = {"model": name}

            if oof_cv and oof_cv > 1:
                kf = KFold(n_splits=oof_cv, shuffle=not self.time_series, random_state=self.random_state)
                y_pred_oof = np.zeros(len(self.ytr), dtype=float)
                for tr_idx, val_idx in kf.split(self.Xtr_fe_, self.ytr):
                    est_fold = clone(est).fit(self.Xtr_fe_[tr_idx], self.ytr.iloc[tr_idx])
                    y_pred_oof[val_idx] = est_fold.predict(self.Xtr_fe_[val_idx])
                row["OOF_RMSE"] = float(np.sqrt(mean_squared_error(self.ytr, y_pred_oof)))
                row["OOF_MAE"]  = float(mean_absolute_error(self.ytr, y_pred_oof))
                row["OOF_R2"]   = float(r2_score(self.ytr, y_pred_oof))

            est_full = clone(est).fit(self.Xtr_fe_, self.ytr)
            if Xte_fe is not None and y_test is not None:
                y_test = pd.Series(y_test, index=X_test.index, dtype=float)
                yhat = est_full.predict(Xte_fe)
                row["TEST_RMSE"] = float(np.sqrt(mean_squared_error(y_test, yhat)))
                row["TEST_MAE"]  = float(mean_absolute_error(y_test, yhat))
                row["TEST_R2"]   = float(r2_score(y_test, yhat))
            results.append(row)

        order_cols = [c for c in ["OOF_RMSE","TEST_RMSE"] if c in results[0]]
        return pd.DataFrame(results).set_index("model").sort_values(by=order_cols, ascending=True)

    def safe_oof(self, X: pd.DataFrame, y: pd.Series, n_splits: int = 5) -> Dict[str, float]:
        """
        Strict OOF: preproc+estimator refitted from scratch in each fold (slow, no leakage).
        """
        splitter = TimeSeriesSplit(n_splits=n_splits) if self.time_series else KFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        y = pd.Series(y, index=X.index, dtype=float)
        y_pred_oof = pd.Series(index=X.index, dtype=float)

        for fold, (tr_idx, val_idx) in enumerate(splitter.split(X, y), 1):
            X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
            y_tr        = y.iloc[tr_idx]

            pre = self._build_preprocessor(X_tr.columns.tolist())
            with tqdm_joblib(tqdm(desc=f"pre fit (fold {fold})", total=None)) if self.use_tqdm_joblib else nullcontext():
                Xtr_fe = pre.fit_transform(X_tr)
            Xval_fe = pre.transform(X_val)

            est = make_estimator(self.model_name, self.model_params)
            with tqdm_joblib(tqdm(desc=f"fit {self.model_name} (fold {fold})", total=None)) if self.use_tqdm_joblib else nullcontext():
                est.fit(Xtr_fe, y_tr)

            y_pred_oof.iloc[val_idx] = est.predict(Xval_fe)

        return {
            "OOF_RMSE": float(np.sqrt(mean_squared_error(y, y_pred_oof))),
            "OOF_MAE":  float(mean_absolute_error(y, y_pred_oof)),
            "OOF_R2":   float(r2_score(y, y_pred_oof))
        }


# ------- small helper (nullcontext) -------
from contextlib import contextmanager
@contextmanager
def nullcontext():
    yield