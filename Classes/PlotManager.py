import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FormatStrFormatter

class Plotter:

        
    def Plot_Distribution_Data(self, np_data: np.ndarray,  
                        title, 
                        kurt, skw, file_name, is_save: bool,
                        lambda_value=None):
        mask = np.isfinite(np_data)
        counts, bins = np.histogram(np_data[mask], bins=100)

        plt.figure(figsize=(5, 3))
        plt.bar(bins[:-1], counts, width=(bins[1] - bins[0]))
        #plt.title(f"{title}")
        #plt.xlabel("Value", fontsize=12, fontweight='bold')
        #plt.ylabel("Frequency", fontsize=12, fontweight='bold')

        loss_perc = ((len(np_data) - len(np_data[mask])) / len(np_data)) * 100
        if lambda_value is not None:
            textstr = f"Veri Kaybı= %{loss_perc:.1f}\nBasıklık: {kurt:.2f}\nÇarpıklık: {skw:.2f}\nLambda: {lambda_value:.2f}"
        else:
            textstr = f"Veri Kaybı= %{loss_perc:.1f}\nBasıklık: {kurt:.3f}\nÇarpıklık: {skw:.3f}"

        plt.gca().text(
            0.95, 0.95, textstr,
            transform=plt.gca().transAxes,
            fontsize=15, verticalalignment='top', horizontalalignment='right',family="monospace", weight="light" ,
            bbox=dict(facecolor='white', alpha=0.7))

        plt.grid(False)


        if is_save:
            plt.savefig(file_name)
        plt.show()
        plt.close()
    
    def Draw_Daily_Stats(self, df, label, LL, UL, file_name,  is_save: bool,):      
         
        means_arr = df["mean"]   
        mins_arr  = df["min"]     
        maxs_arr  = df["max"]    
        lowers_arr  = df["p05"] 
        uppers_arr = df["p95"] 

        means_range = np.arange(len(means_arr))
        
        plt.figure(figsize=(5, 3))
        plt.errorbar(
            means_range, means_arr,
            yerr=[means_arr - lowers_arr, uppers_arr - means_arr],
            fmt='o', ecolor='gray', capsize=0.5, color="#568C29", ms=2, label="5%-Ortalama-95%"
            )

        plt.scatter(means_range, mins_arr, color="#FF747F", marker='v', s=5,) #label='Minimum')
        plt.scatter(means_range, maxs_arr, color="#FF747F", marker='^', s=5,) #label='Maksimum')
         
        
        plt.hlines(LL, min(means_range), max(means_range), color="#6929E7", linestyles="--", label=f"KL: [{LL:.2f}-{UL:.2f}]")
        plt.hlines(UL, min(means_range), max(means_range), color="#6929E7", linestyles="--")

        #plt.title(f"Daily chart [{label}]")
        #plt.xlabel("Day", fontsize=12, fontweight='bold')
        #plt.ylabel("Moving value", fontsize=12, fontweight='bold')
        small_font = FontProperties(size=15, family="monospace", weight="light" ) 
        plt.legend(prop=small_font)

        if (is_save):  
            plt.savefig(file_name)
        
        plt.show()
        plt.close()

    def Plot_Bias_Curve(
        self,
        bias_curve_info,
        label,
        x_axis_label,
        bias_mode,
        bias_output_path,
        dpi: int = 300,
        is_save: bool = False,
        extra_info: str = None
    ):
        """
        bias_curve_info: iterable[
            (sum_of_MNPed, med_df, output_params, bias_array, common_configs, train_params, add_info)
        ]
        common_configs['tea']    : TEa value (0-1 range), converted to % on the plot.
        med_df['Npeds_median']   : y ekseni verisi
        bias_array               : x axis (bias), 0-1 range, converted to % on the plot.
        output_params.RCVM_overall: RCVM value shown in the text
        """

        # --- Title / meta ---
        sum_of_MNPed0, med_df0, output_params0, bias_array0, common_configs0, train_params0, add_info0 = bias_curve_info[0]
        selected_analyte = common_configs0['selected_analyte']
        tea = float(common_configs0['tea']) * 100.0  # convert to percent

        # --- Figure / Axes ---
        fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(16, 8), sharex=True)

        # Make room at the bottom for the legend (box below the x axis)
        fig.subplots_adjust(bottom=0.24)

        # --- Biriktiriciler ---
        all_medians = []
        all_xmins, all_xmaxs = [], []
        color_map = plt.cm.tab10

        # Keep the best curve (idx==0, '--') so it can be highlighted later
        best_curve = None

        # Sort by MNPed, smallest first (first tuple element is sum_of_MNPed)
        sorted_bias_info = sorted(bias_curve_info, key=lambda x: x[0])

        # --- Draw the curves ---
        for idx, (sum_of_MNPed, med_df, output_params, bias_array, common_config, train_params, add_info) in enumerate(sorted_bias_info):
            medians_arr = np.asarray(med_df['Npeds_median'], dtype=float)
            bias_percentiles = np.asarray(bias_array, dtype=float) * 100.0
            RCVM = output_params.RCVM_overall

            # collect data for the global min-max
            all_medians.extend(medians_arr.tolist())
            if np.isfinite(bias_percentiles).any():
                all_xmins.append(np.nanmin(bias_percentiles))
                all_xmaxs.append(np.nanmax(bias_percentiles))

            model_name = add_info.get("Model", "Model")

            exclusion_str = (
                f"({train_params['exclusion_param']})"
                if train_params.get('exclusion_param') not in (None, "")
                else ""
            )

            info = (
                f"∑MNPed: {sum_of_MNPed:.0f}; RCVM: {RCVM:.2f} "
                f"({train_params['truncation_param']}{exclusion_str} --> "
                f"{train_params['transformation_param']} --> {model_name} --> "
                f"{train_params['mov_stat_param']}(pencere={train_params['block_size']}))"
            )

            linestyles = ['-', '--']
            lw = 3 if idx == 0 else 1

            ax.plot(
                bias_percentiles,
                medians_arr,
                linestyle=linestyles[1] if idx == 0 else linestyles[0],
                linewidth=lw,
                color=color_map(idx % 10),
                alpha=0.8,
                label=info
            )

            # Best curve: the one with idx==0
            if idx == 0:
                order = np.argsort(bias_percentiles)
                x_sorted = np.asarray(bias_percentiles)[order]
                y_sorted = np.asarray(medians_arr)[order]
                best_curve = {'x': x_sorted, 'y': y_sorted}

        # --- Y ekseni global min-max ---
        global_min = float(np.nanmin(all_medians)) if len(all_medians) else 0.0
        global_max = float(np.nanmax(all_medians)) if len(all_medians) else 1.0

        # --- Global x-axis min-max (for the gradient) ---
        if len(all_xmins) and len(all_xmaxs):
            x_min = float(np.nanmin(all_xmins))
            x_max = float(np.nanmax(all_xmaxs))
        else:
            # Fallback: based on TEa
            x_min, x_max = -tea, tea

        # --- GRADIENT BACKGROUND ---
        gradient = np.linspace(0, 1, 256)
        gradient = np.vstack((gradient, gradient))
        colors = [(0.0, 'tomato'), (0.5, 'limegreen'), (1.0, 'tomato')]
        custom_cmap = LinearSegmentedColormap.from_list("custom_gradient", colors)

        ax.imshow(
            gradient,
            aspect='auto',
            cmap=custom_cmap,
            extent=[x_min, x_max, global_min, global_max],
            alpha=0.4,
            zorder=0
        )

        # --- TEa vertical lines ---
        ax.vlines(-tea, global_min, global_max, colors="b", linestyles=":", linewidth=1.5,
                  label=f"TEa : [%{-tea:.2f}, %{tea:.2f}]")
        ax.vlines(tea,  global_min, global_max, colors="b", linestyles=":", linewidth=1.5)

        # --- MNPed (y0) labels at the intersections ---
        if best_curve is not None:
            x_sorted = best_curve['x']
            y_sorted = best_curve['y']

            def _interp_y_at(x0, allow_nearest=False):
                """Interpolates y at x0. With allow_nearest=True, returns the nearest point for x0 outside the range."""
                finite = np.isfinite(x_sorted) & np.isfinite(y_sorted)
                xs = x_sorted[finite]
                ys = y_sorted[finite]
                if xs.size < 2:
                    return None
                xmin_, xmax_ = float(xs.min()), float(xs.max())
                if xmin_ <= x0 <= xmax_:
                    return float(np.interp(x0, xs, ys))
                if allow_nearest:
                    j = int(np.argmin(np.abs(xs - x0)))
                    return float(ys[j])
                return None

            for x0 in (-tea, tea):
                y0 = _interp_y_at(x0, allow_nearest=False)
                if y0 is not None and np.isfinite(y0):
                    ax.scatter([x0], [y0], s=35, zorder=5)

                    # position the label according to y0 relative to the axis height
                    if y0 > ax.get_ylim()[1] * 0.8:  # if in the upper part
                        text_offset = (6, -15)
                        va_align = 'top'
                    else:
                        text_offset = (6, 6)
                        va_align = 'bottom'

                    ax.annotate(
                        f"MNPed: {y0:.0f}",
                        xy=(x0, y0),
                        xycoords='data',
                        xytext=text_offset, textcoords='offset points',
                        ha='left', va=va_align,
                        fontsize=9, fontweight='light',
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.5", alpha=0.4),
                        zorder=6
                    )

        # --- X tick layout ---
        xticks = ax.get_xticks()
        # drop 0, always include ±tea
        ticks = np.array([t for t in xticks if not np.isclose(t, 0.0)])
        ticks = np.r_[ticks, -tea, tea]
        # Round + de-duplicate + drop ticks outside the axis limits
        ticks = np.unique(np.round(ticks, 2))
        xmin, xmax = ax.get_xlim()
        ticks = ticks[(ticks >= xmin) & (ticks <= xmax)]
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))

        # --- Axes / title ---
        ax.set_xlabel(x_axis_label, fontsize=12, fontweight='bold')
        ax.set_ylabel("MNPed", fontsize=12, fontweight='bold')
        if extra_info is None:
            ax.set_title(f'{selected_analyte}', fontsize=14, fontweight='bold')
        else:
            ax.set_title(f'{extra_info}', fontsize=14, fontweight='bold')

        # --- Legend (below the x axis, at figure level, boxed) ---
        handles, labels = ax.get_legend_handles_labels()
        # Optionally reverse to show the best curve in the first column (uncomment)
        # handles, labels = handles[::-1], labels[::-1]

        leg = fig.legend(
            handles, labels,
            loc='lower center',            # altta merkez
            bbox_to_anchor=(0.12, -0.02, 0.78, 0.02),  # full width, left to right
            mode='expand',                           # fixed box width
            ncol=1,     # 2-3 columns usually work well
            frameon=True, fancybox=True,
            framealpha=0.9,               # box transparency
            borderpad=0.4, handletextpad=0.6, columnspacing=1.0,
            prop={'family': 'Arial', 'size': 11}
        )

        # Legend text formatting (highlight the first line)
        for i, t in enumerate(leg.get_texts()):
            if i == 0:
                t.set_fontweight("bold")
                t.set_fontsize(10)
            else:
                t.set_fontweight("light")
                t.set_fontsize(9)
                
        fig.subplots_adjust(bottom=0.25)
        # No margin on the x axis
        ax.set_xmargin(0)
        
        # --- Save / show ---
        if is_save:
            fig.savefig(bias_output_path, dpi=dpi, bbox_inches='tight')

        plt.show()
        plt.close(fig)
