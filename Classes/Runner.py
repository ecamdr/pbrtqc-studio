# runners.py
from typing import Dict, Any, Tuple, Iterable, List, Optional
import os, time, glob, joblib, numpy as np, pandas as pd
from Classes import (
    CommonDfColsNames, CommonConfigs, DataLoader,
    TrainingParameters, ControlLimits, ProcessingModel,
    Plotter, 
)





def compose_names(tp: TrainingParameters) -> Tuple[str, str]:
    full_file = f"{tp.truncation_param}_{tp.exclusion_param}_{tp.transformation_param}_{tp.mov_stat_param}_{tp.block_size}"
    normalization_file_name = f"{tp.truncation_param}_{tp.exclusion_param}_{tp.transformation_param}"
    full_caption = (f"{tp.truncation_param}, {tp.exclusion_param}, "
                    f"{tp.transformation_param}, {tp.mov_stat_param}(Pencere - {tp.block_size})")
    return normalization_file_name, full_file, full_caption

def _safe_float(x, default=np.nan):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default




def _get_lambda(op_or_dict) -> Optional[float]:
    """Safely read lambda_value from an output_params object or dict."""
    try:
        if isinstance(op_or_dict, dict):
            lv = op_or_dict.get("lambda_value", None)
        else:
            lv = getattr(op_or_dict, "lambda_value", None)
        # keep None as None (no transformation); convert a number to float
        if lv is None:
            return None
        return _safe_float(lv, default=np.nan)
    except Exception:
        return np.nan

class RARTQCBatchRunner:
    def __init__(
        self,
        data_loader: DataLoader,
        plotter: Plotter,
        common_cols: CommonDfColsNames,
        common_configs: CommonConfigs,
        analyte_info: Dict[str, Any],
        performance_level: str,
        apply_standard_scaler:bool,
        bias_mode: str,
        unit: str,
        dist_dir: str,
        daily_dir: str,
        bias_dir: str,
        output_cfg_dir: str,
        is_save_plot: Tuple[bool, bool, bool],
    ):
        self.DATA_LOADER = data_loader
        self.PLOT = plotter
        self.common_cols = common_cols
        self.common_configs = common_configs
        self.analyte_info = analyte_info
        self.performance_level = performance_level
        self.output_cfg_dir = output_cfg_dir
        self.apply_standard_scaler= apply_standard_scaler
        self.bias_mode = bias_mode
        self.unit = unit
        self.bias_curve_x_label = None
        self.dist_dir = dist_dir
        self.daily_dir = daily_dir
        self.bias_dir = bias_dir
        self.is_save_plot = is_save_plot
    

    def _save_bias_curves(self, path: str, bias_curve_info):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(bias_curve_info, path, compress=3)
        print(f"📦 Bias curve info kaydedildi: {path}")

    def _load_bias_curves(self, path: str):
        return joblib.load(path)

    def build_training_params(
        self,
        analyte_name:str,
        unit:str,
        truncation: str,
        exclusion: str,
        transformation: str,
        movstat: str,
        block_size: int,
        control_limits_method: str,
        control_limits_percentiles: Tuple[int, int] = (5, 95),
        bias_array_pct_or_abs: np.ndarray = None,
        bias_start_in_day: int = 150,
        mad_k: int = 3,
        kurt_limit: float = 7,
        skew_limit: float = 2,
    ) -> TrainingParameters:

        return TrainingParameters(
            analyte_name=analyte_name,
            unit=analyte_name,
            truncation_param=truncation,
            exclusion_param=exclusion,
            limit_RCVg=self.analyte_info[f"RCVg ({self.performance_level})"],
            mad_k=mad_k,
            transformation_param=transformation,
            mov_stat_param=movstat,
            block_size=block_size,
            control_limits_config=ControlLimits(control_limits_method, control_limits_percentiles[0], control_limits_percentiles[1], 3),        
            ppd=self.common_configs.ppd,
            bias_start_in_day=bias_start_in_day,
            bias_array=bias_array_pct_or_abs,
            tea=self.common_configs.tea,
            apply_standard_scaler=self.apply_standard_scaler,
            kurt_limit=kurt_limit,
            skew_limit=skew_limit,
        )

    def run_single(
        self,
        tp: TrainingParameters,
        model_grid: Iterable[Tuple[str, Dict[str, Any]]],
        skip_if_exists: bool = True,
        load_only: bool = False,
    ) -> Tuple[str, str]:
        """One configuration: normalise → (optional plots) → RegressionCorrection + VerifyTest for each model → save/plot."""
        process = ProcessingModel(tp)
        normalization_file_name, full_file, full_caption = compose_names(tp)
        process.output_params.full_file_name = f"{full_file}_{self.bias_mode}"
        process.output_params.full_caption_name = full_caption
        analyte_name = tp.analyte_name
        if self.bias_mode == "mult":
            self.bias_curve_x_label = "Sistematik Orantılı Yanlılık %"
        elif self.bias_mode == "add":
            self.bias_curve_x_label = "Sistematik Sabit Yanlılık %"
            
        save_path = os.path.join(self.output_cfg_dir, f"info_{self.bias_mode}_{full_file}.joblib")

        # skip if it already exists
        if skip_if_exists and os.path.isfile(save_path) and not load_only:
            print(f"[ATLANDI - KAYIT VAR] {full_file}")
            return "SKIPPED_EXISTING", full_file

        if load_only:
            if not os.path.isfile(save_path):
                print(f"[FILE MISSING] {save_path} not found, {full_file} skipped.")
                return "SKIPPED_MISSING_FILE", full_file
            bias_curve_info = self._load_bias_curves(save_path)
            self.PLOT.Plot_Bias_Curve(bias_curve_info, full_caption, self.bias_curve_x_label, self.bias_mode, save=True, dpi=300)
            print(f"[PLOTTED - LOAD] {full_file}")
            return "DONE_LOADED", full_file

        # 1) Normalize
        out_trunc, out_trans = process.Normalization_Process(self.DATA_LOADER.df_org_training, self.common_cols.result)

        # Normality check + distribution plot
        if not (-7 <= process.output_params.kurtosis <= 7) or not (-2 <= process.output_params.skewness <= 2):
            print(f"[NOT NORMAL] {full_file} -> kurt={process.output_params.kurtosis:.3f}, skew={process.output_params.skewness:.3f} (skipped)")
            return f"SKIPPED_NON_NORMAL({analyte_name})", full_file

            

        lam = process.output_params.lambda_value

        # Training data (update with the transformed target)
        train_df_transformed = self.DATA_LOADER.df_org_training.copy()
        train_df_transformed[self.common_cols.result] = out_trans.copy()
        test_df_original = self.DATA_LOADER.df_org_test.copy()
        

        dist_plot_path = f"{self.dist_dir}/{normalization_file_name}.png"
        if not os.path.exists(dist_plot_path):
            title = f"{tp.truncation_param}_({tp.exclusion_param})_{self.common_configs.selected_analyte}"     
            self.PLOT.Plot_Distribution_Data(
                    out_trans, title,
                    process.output_params.kurtosis, process.output_params.skewness, 
                    dist_plot_path, self.is_save_plot[0],
                    process.output_params.lambda_value
            )

        training_output_params = process.output_params.to_series()
        print(f"Training completed:\n{training_output_params}")
        bias_curve_info = []
        start = time.time()

        # 2) Model loop
        for mdl_name, mdl_params in model_grid:
            print(f"\n===== MODEL: {mdl_name} =====")
            qc, residuals_train, oof_metrics, movstat_data, movstat_summary_df = process.RegressionCorrection(
                training_df=train_df_transformed.copy(),
                cols_names=self.common_cols,
                model_name=mdl_name,          # internal name (conventional, ridge, hgb, ...)
                model_params=mdl_params,
                oof_cv=5
            )


            daily_plot_path = f"{self.daily_dir}/{self.bias_mode}_{full_file}.png"
            if not os.path.exists(daily_plot_path): 
                self.PLOT.Draw_Daily_Stats(
                movstat_summary_df,
                f"Günlük {mdl_name} (Out of CLs : {process.output_params.percentage_out_of_limits:.2f}%)",
                process.output_params.LCL, process.output_params.UCL,
                daily_plot_path, is_save= self.is_save_plot[1]
                )

            sum_MNPed, out_df_bias_performance = process.VerifyTestSystematic(
                reg_model=qc,
                test_df=test_df_original.copy(),
                res_col=self.common_cols.result,
                bias_mode=self.bias_mode,
                bias_levels=tp.bias_array,
                seed=42
            )
 
            bias_curve = (
                sum_MNPed,
                out_df_bias_performance,
                process.output_params,
                np.array(tp.bias_array, copy=True),
                self.common_configs.to_dict(),

                tp.to_dict(),
                {
                    "Assessment": "MNPed",
                    "Data Type": "Test",
                    "Model": mdl_name,                 # internal name
                    "Caption": full_caption,
                    "Tag": "abc",
                    "OOF": oof_metrics or {},
                },
            )
            bias_curve_info.append(bias_curve)

        mins = (time.time() - start) / 60.0
        print(f"\n✅ All models finished in {mins:.2f} minutes.")

    
        self._save_bias_curves(save_path, bias_curve_info)
        os.makedirs(self.bias_dir, exist_ok=True)
        bias_plot_path = os.path.join(self.bias_dir, f"{full_file}.png")
        if not os.path.exists(bias_plot_path): 
             self.PLOT.Plot_Bias_Curve(bias_curve_info, full_caption, 
                                  self.bias_curve_x_label, self.bias_mode, bias_plot_path, 
                                  is_save=self.is_save_plot[2], dpi=300)


        return "DONE", full_file

    def run_all(
        self,
        param_grid: Iterable[Tuple[str, str, str, str, int, str, Tuple[int,int]]],
        model_grid: Iterable[Tuple[str, Dict[str, Any]]],
        bias_array: np.ndarray = None,
        skip_if_exists: bool = True,
        load_only: bool = False,
    ):
        try:
            from tqdm.auto import tqdm
        except ImportError:  # pragma: no cover - progress bars only
            def tqdm(iterable=None, *args, **kwargs):
                return iterable if iterable is not None else []
        for (analyte_name, unit, truncation, exclusion, transformation, movstat, block_size, cl_method, cl_perc) in tqdm(param_grid, desc="Parameter combinations"):
            try:
                tp = self.build_training_params(
                    analyte_name=analyte_name, unit=unit,
                    truncation=truncation,
                    exclusion=exclusion,
                    transformation=transformation,
                    movstat=movstat,
                    block_size=block_size,
                    control_limits_method=cl_method,
                    control_limits_percentiles=cl_perc,
                    bias_array_pct_or_abs=bias_array
                )
                status, tag = self.run_single(tp, model_grid, skip_if_exists=skip_if_exists, load_only=load_only)
                print(f"{status}: {tag}")
            except Exception as ex:
                print(f"Hata ({truncation}, {exclusion}, {transformation}, {movstat}, {block_size}): {ex}")
    
   

    def run_the_bests(
        self,
        analyte_name,
        unit,
        control_limit_name,
        k: int = 5,
        save_plots: bool = True,
        dpi: int = 300,
    ) -> Tuple[List[Any], List[Any]]:
        """
        Seven-field record layout:
          (sum_MNPed, med_df, output_params, bias_array, common_cfg, train_params, meta_dict)
    
        Outputs:
          1) the k smallest sum_of_MNPed != 0 + the BEST traditional (if not already listed)
          2) among configurations WITHOUT 'Dışlama' (exclusion), the k smallest sum_of_MNPed != 0 + the BEST traditional (preferably without exclusion)
        """
        DEBUG = False
        pattern = os.path.join(self.output_cfg_dir, f"info_{self.bias_mode}_*.joblib")
        all_records: List[Any] = []
        filtered_records: List[Any] = []
    
        files = glob.glob(pattern)
        if DEBUG:
            print(f"[DEBUG] aranan desen: {pattern} | bulunan dosya: {len(files)}")
    
        # --- Load the files and prepare the lists ---
        for path in files:
            try:
                bias_curve_info = self._load_bias_curves(path)
            except Exception as ex:
                print(f"[LOAD ERROR] {path}: {ex}")
                continue
    
            for rec in bias_curve_info:
                try:
                    # safe unpacking
                    sum_of_MNPed = _safe_float(rec[0], default=np.inf)
                    tp_dict = rec[5] if len(rec) > 5 and isinstance(rec[5], dict) else {}
                    exclusion = str(tp_dict.get("exclusion_param", ""))
    
                    # lambda from output_params
                    lambda_value = _get_lambda(rec[2])
    
                    # 1) collect every record (if lambda is OK)
                    if np.isfinite(sum_of_MNPed):
                        all_records.append(rec)
    
                    # 2) filtered list: no exclusion + non-zero score
                    if ("Dışlama" not in exclusion) and (sum_of_MNPed != 0.0) and np.isfinite(sum_of_MNPed):
                        filtered_records.append(rec)
    
                except Exception as ex_rec:
                    print(f"[KAYIT ATLANDI] {os.path.basename(path)}: {ex_rec}")
    
        def _safe_score(rec):
            return _safe_float(rec[0], default=np.inf)
    
        # --- Top-k selection ---
        topk_all_nonzero = sorted(
            (r for r in all_records if np.isfinite(_safe_score(r)) and _safe_score(r) != 0.0),
            key=_safe_score
        )[:k]
    
        topk_no_dis_excl = sorted(
            (r for r in filtered_records if np.isfinite(_safe_score(r))),
            key=_safe_score
        )[:k]
    
        # --- BEST traditional (minimum sum_of_MNPed) ---
        def is_conventional(rec: Any) -> bool:
            meta = rec[6] if len(rec) > 6 and isinstance(rec[6], dict) else {}
            n = str(meta.get("Model", "")).lower()
            return any(s in n for s in ("konvansiyonel", "konvensiyonel", "geleneksel", "conventional"))
    
        best_conv_in_all = min(
            (r for r in all_records
             if is_conventional(r)
             and np.isfinite(_safe_score(r)) and _safe_score(r) != 0.0),
            key=_safe_score,
            default=None
        )
    
        best_conv_in_filtered = min(
            (r for r in filtered_records
             if is_conventional(r)
             and np.isfinite(_safe_score(r)) and _safe_score(r) != 0.0),
            key=_safe_score,
            default=None
        )
    
        # --- Add to the lists (after trimming, if not already present) ---
        if best_conv_in_all is not None and best_conv_in_all not in topk_all_nonzero:
            topk_all_nonzero = topk_all_nonzero + [best_conv_in_all]
    
        conv_for_no_dis = best_conv_in_filtered if best_conv_in_filtered is not None else best_conv_in_all
        if conv_for_no_dis is not None and conv_for_no_dis not in topk_no_dis_excl:
            topk_no_dis_excl = topk_no_dis_excl + [conv_for_no_dis]
    
        # --- Plotting ---
        x_axis_label = "Bias (%)" 
        prefix_bias = "Sabit" if self.bias_mode == "add" else "Orantısal"
        new_output = f"Output/The Besties/{control_limit_name}/{self.bias_mode}/{analyte_name}"
        os.makedirs(os.path.dirname(new_output), exist_ok=True)
    
        if DEBUG:
            print(f"[DEBUG] counts -> all:{len(all_records)}, filtered:{len(filtered_records)}, "
                  f"topk_all_nonzero:{len(topk_all_nonzero)}, topk_no_dis_excl:{len(topk_no_dis_excl)}")
    

    
        if topk_all_nonzero:
            top_all_nonzero_path = f"{new_output}/{analyte_name}_Top{k}_AllNonZero(+BestConv).png"
            self.PLOT.Plot_Bias_Curve(
                topk_all_nonzero,
                f"Top{k}_AllNonZero(+BestConv)",
                x_axis_label,
                self.bias_mode, top_all_nonzero_path,
                is_save=save_plots, 
                dpi=dpi,
                extra_info=f"{analyte_name} {prefix_bias} Bias Eğrileri: İlk 5 + Geleneksel",
            )
    
        if topk_no_dis_excl:
            top_no_dis_excl_path = f"{new_output}/{analyte_name}_Top{k}_NoDisExcl(+BestConv).png"
            self.PLOT.Plot_Bias_Curve(
                topk_no_dis_excl,
                f"Top{k}_NoDisExcl(+BestConv)",
                x_axis_label,
                self.bias_mode,top_no_dis_excl_path,
                is_save=save_plots,
                dpi=dpi,
                extra_info=f"{analyte_name} {prefix_bias} Bias Eğrileri: İlk 5 + Geleneksel (Veri Kaybı Olmadan)",
            )
    
        return topk_all_nonzero, topk_no_dis_excl

    def run_the_bests_out_of_tea(
        self,
        analyte_name,
        unit,
        control_limit_name,
        k: int = 5,
        save_plots: bool = True,
        dpi: int = 300,
    ):
        """
        Seven-field record layout:
          (sum_MNPed, med_df, output_params, bias_array, common_configs, train_params, add_info)
    
        New BEST criterion:
          - Score = SUM of med_df['Npeds_median'] over points with |bias| > |tea| (smaller is better).
        Outputs:
          1) the k smallest scores + the BEST traditional
          2) among configurations without 'Dışlama' (exclusion), the k smallest scores + the BEST traditional (preferably without exclusion)
        """
        DEBUG = False
        pattern = os.path.join(self.output_cfg_dir, f"info_{self.bias_mode}_*.joblib")
        all_records, filtered_records = [], []
    
        def record_score(bias_mode, rec) -> float:
            # unpack
            _, med_df, output_params, bias_array, _, train_params, _ = rec
    
            # biases
            bias_array_ = train_params.get("bias_array", bias_array)
            biases = np.asarray(bias_array_, dtype=float)
    
            # npeds
            try:
                npeds = med_df["Npeds_median"].to_numpy(dtype=float)
            except Exception:
                npeds = np.asarray(med_df["Npeds_median"], dtype=float)
    
            if len(npeds) != len(biases) or len(npeds) == 0:
                return np.nan
    
            # tea
            tea_raw = train_params.get("tea", 0.0)
            try:
                tea_val = float(str(tea_raw).replace(",", "."))
            except Exception:
                tea_val = 0.0
    
            # Unit handling
            if bias_mode == "add":
                t = abs(tea_val)                # fraksiyon
            elif bias_mode == "mult":
                t = abs(tea_val) / 100.0        # percent -> fraction
                biases = biases / 100.0 if np.max(np.abs(biases)) > 1.0 else biases
            else:
                t = abs(tea_val)
    
            # OUTSIDE tea (end points excluded)
            mask = (biases < -t) | (biases > t)
            if not np.any(mask):
                return np.nan
    
            return float(np.nansum(npeds[mask]))
    
        # load the files
        loaded_groups = []
        files = glob.glob(pattern)
        for path in files:
            try:
                bias_curve_info = self._load_bias_curves(path)
                loaded_groups.append((path, bias_curve_info))
            except Exception as ex:
                print(f"[LOAD ERROR] {path}: {ex}")
    
        # collect the records
        for path, group in loaded_groups:
            for rec in group:
                try:
    
                    # 1) collect every record
                    all_records.append(rec)
    
                    # 2) to the filtered list if there is no 'Dışlama' (exclusion) and the score is countable
                    def has_dis_exclusion(rec) -> bool:
                        try:
                            _, _, output_params, _, _, train_params, _ = rec
                            ex1 = str(output_params.get("exclusion_param", "")) if isinstance(output_params, dict) else ""
                            ex2 = str(train_params.get("exclusion_param", "")) if isinstance(train_params, dict) else ""
                            return ("Dışlama" in ex1) or ("Dışlama" in ex2)
                        except Exception:
                            return False
    
                    if not has_dis_exclusion(rec):
                        s = record_score(self.bias_mode, rec)
                        if np.isfinite(s):
                            filtered_records.append(rec)
    
                except Exception as ex_rec:
                    print(f"[KAYIT ATLANDI] {os.path.basename(path)}: {ex_rec}")
    
        def sort_key(rec):  # smaller score is better
            return record_score(self.bias_mode, rec)
    
        # top-k'ler
        topk_all = sorted(
            (r for r in all_records if np.isfinite(sort_key(r))),
            key=sort_key
        )[:k]
        topk_no_dis = sorted(
            (r for r in filtered_records if np.isfinite(sort_key(r))),
            key=sort_key
        )[:k]
    
        # --- BEST traditional (minimum score) ---
        def is_conventional(rec: Any) -> bool:
            meta = rec[6] if len(rec) > 6 and isinstance(rec[6], dict) else {}
            n = str(meta.get("Model", "")).lower()
            return any(s in n for s in ("konvansiyonel", "konvensiyonel", "geleneksel", "conventional"))
    
        best_conv_in_all = min(
            (r for r in all_records
             if is_conventional(r)
             and np.isfinite(sort_key(r))),
            key=sort_key,
            default=None
        )
        best_conv_in_filtered = min(
            (r for r in filtered_records
             if is_conventional(r)
             and np.isfinite(sort_key(r))),
            key=sort_key,
            default=None
        )
    
        # add to the lists
        if best_conv_in_all is not None and best_conv_in_all not in topk_all:
            topk_all = topk_all + [best_conv_in_all]
    
        conv_for_no_dis = best_conv_in_filtered if best_conv_in_filtered is not None else best_conv_in_all
        if conv_for_no_dis is not None and conv_for_no_dis not in topk_no_dis:
            topk_no_dis = topk_no_dis + [conv_for_no_dis]
    
        # plotting
        x_axis_label = "Bias (%)"
        prefix_bias = "Sabit" if self.bias_mode == "add" else "Orantısal"
        new_output = f"Output/The Besties/{control_limit_name}/{self.bias_mode}/{analyte_name}"
        os.makedirs(os.path.dirname(new_output), exist_ok=True)
    
        if DEBUG:
            print(f"[DEBUG] counts -> all:{len(all_records)}, filtered:{len(filtered_records)}, "
                  f"topk_all:{len(topk_all)}, topk_no_dis:{len(topk_no_dis)}")
    

            
        if topk_all:
            top_all_path = f"{new_output}/{analyte_name}_Top{k}_All_TeaOutside(+BestConv).png"
            os.makedirs(os.path.dirname(new_output), exist_ok=True)
            self.PLOT.Plot_Bias_Curve(
                topk_all,
                f"Top{k}_All_TeaOutside(+BestConv)",
                x_axis_label,
                self.bias_mode, top_all_path,
                is_save=save_plots, 
                dpi=dpi,
                extra_info= f"{analyte_name} TEa Dışı Performansa Göre {prefix_bias} Bias Eğrileri: İlk 5 + Geleneksel",
            )
    
        if topk_no_dis:
            top_no_dis_path = f"{new_output}/{analyte_name}_Top{k}_NoDis_TeaOutside(+BestConv).png"
            self.PLOT.Plot_Bias_Curve(
                topk_no_dis,
                f"Top{k}_NoDis_TeaOutside(+BestConv)",
                x_axis_label,
                self.bias_mode, top_no_dis_path,
                is_save=save_plots,
                dpi=dpi,
                extra_info=f"{analyte_name} TEa Dışı Performansa Göre {prefix_bias} Bias Eğrileri: İlk 5 + Geleneksel (Veri Kaybı Olmadan)",
            )
    
        return topk_all, topk_no_dis


    

