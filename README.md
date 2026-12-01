# PBRTQC Studio

**A desktop application for simulating patient-based real-time quality control (PBRTQC), with and without covariate-based regression adjustment.**

PBRTQC turns routine patient results into a continuous control signal. Whether it works for a given analyte depends on a long chain of choices — where to truncate the distribution, what to do with the values outside those limits, whether to transform, which moving statistic, how wide a window, how to set the control limits, and whether to subtract a regression prediction first. This application evaluates that whole chain as a grid, introduces systematic error into a held-out test set, and reports how many patient results pass before each configuration raises an alarm.

Everything is set from the interface. No code is edited to change an analyte, a truncation rule, a window or a model.

---

## What it does

For every combination of

- **truncation** — none, 1st–99th percentile, 5th–95th percentile, median ± *k* × 1.4826 × MAD, RDDg (between-subject reference change value), Tukey IQR
- **out-of-limit handling** — exclusion (set to missing) or winsorisation (clip to the limit)
- **transformation** — none, Yeo-Johnson, natural log, log10, square root
- **moving statistic** — moving mean, moving median, EWMA, moving SD
- **window** — any block size
- **regression family** — traditional (no adjustment), ordinary least squares, ridge, lasso, elastic net, Bayesian ridge, Huber, histogram-based gradient boosting, XGBoost, or a stacked ensemble

the application:

1. fits every pre-processing parameter, control limit and regression model on the **training partition only**;
2. rejects configurations whose transformed training distribution fails a skewness/kurtosis gate, because the control limits assume an approximately symmetric moving-statistic distribution;
3. introduces constant or proportional bias into the **test partition**, from −*n* × TEa to +*n* × TEa, leaving the first results of each simulated day untouched so that every day contributes one independent detection episode;
4. records, for each bias level and each simulated day, how many patient results pass before the moving statistic first leaves the control limits;
5. reports **∑MNPed** (the sum over bias levels of the median number of patient results affected before error detection — lower is earlier detection), **RCVM** (day-to-day stability of that distance), and **data loss** (the share of training results discarded by truncation).

The regression-adjusted arms differ from the traditional arm in one respect: a prediction from patient covariates — age, sex, admission location, and the sine and cosine of month, day of week and hour — is subtracted before the moving statistic is computed, so the statistic runs on residuals rather than on raw results. In the traditional arm that prediction is identically zero.

---

## Installing

Python 3.9 or newer.

```bash
git clone https://github.com/ecamdr/pbrtqc-studio.git
cd pbrtqc-studio
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

Libraries used: **pandas** and **NumPy** for data handling, **SciPy** for distributional statistics and the Yeo-Johnson transformation, **scikit-learn** for feature encoding and the linear, robust and histogram-based gradient boosting models, **XGBoost** for the gradient-boosted tree model and the stacked ensemble, **joblib** for persistence, **Matplotlib** for the plots, **XlsxWriter** for the Excel export, and **Tkinter** for the interface itself.

XGBoost is optional. Without it everything else runs; only the XGBoost and stacked-ensemble families are unavailable, and the application says so rather than failing.

Tkinter ships with the official Python installers on Windows and macOS. On Debian or Ubuntu it is a separate package:

```bash
sudo apt install python3-tk
```

## Running

```bash
python app.py
```

---

## Preparing your data

One row per result, in chronological order, with five fields. The names do not matter — you map them on the **Data** tab — but the content does:

| Field | Example | Notes |
|---|---|---|
| Sampling time | `2023-04-17 09:41:00` | anything `pandas` can parse as a date |
| Result | `9.4` | numeric; the measurand itself |
| Age | `57` | numeric in years. Ages recorded as free text (`"8 months 3 days"`) become missing and the row is dropped — check this before you assume your paediatric workload is included |
| Sex | `Erkek` / `Kadın`, `M` / `F` | you declare the two labels used in your file |
| Admission location | `POL. DAHILIYE` | free text; matched against your own keyword lists |

CSV or XLSX. Direct identifiers should be removed before the file reaches this application: nothing here needs them.

**Admission keywords are site-specific.** The defaults are the ward-naming conventions of one Turkish hospital information system. Replace them on the Data tab with the wording your own system uses, otherwise every result will fall into the outpatient indicator and the admission covariates will carry no information.

---

## Using it

The five tabs follow the order of the work.

### 1 · Data

Point at the file, map the five columns, set the measuring range (results outside it are dropped), the age filter, how many results make up one simulated day, and what fraction of the series trains the models. Press **Load and prepare data**. The summary line reports how many results survived, how the training and test partitions split, and the observed range and date span.

Results are sorted by sampling time and cut to whole simulated days; a trailing partial day is discarded, and the whole-day rule is applied to each partition separately.

### 2 · Pre-processing

Tick the truncation strategies, handling rules and transformations you want compared, set *k* for MAD and the RDDg percentage, and press **Evaluate pre-processing**. The table shows, for every surviving combination: the truncation limits, the training data loss, the fitted Yeo-Johnson λ, and the skewness and kurtosis after transformation, with a pass/reject verdict against the gate.

Read this table before running anything. It is where you find out that a strategy with an attractive statistical rationale costs 15 % of your training results, or that an untransformed distribution is far too skewed for percentile-based control limits to mean anything. It is also the table that belongs in a supplement.

Combinations that cannot differ are evaluated once: without truncation there is nothing for the handling rule to act on, so those rows collapse.

### 3 · Control & bias

Choose the moving statistics and windows, how the control limits are derived, and how systematic error is introduced.

The default limit method, `daily_extremes_percentiles`, takes the 5th percentile of the daily minima and the 95th percentile of the daily maxima of the training moving statistic. The alternatives are a percentile of all training points, the mean daily mean ± *k* × the daily SD, and the mean of daily percentiles.

Bias magnitudes are expressed in multiples of the analyte's total allowable error, so the same settings mean the same thing across analytes. Proportional bias multiplies each result by one plus the bias fraction; constant bias adds the bias fraction times the mean concentration of the test series.

### 4 · Models

Tick the families to compare and edit any family's hyperparameters as JSON. Search grids can be written as `"logspace(-4, 4, 25)"` or `"linspace(0, 1, 11)"`, which keeps a saved configuration readable.

**Keep "Traditional (no regression)" selected.** It is the reference against which every improvement is computed; without it the improvement table cannot be produced.

The cross-validation folds setting produces out-of-fold fit metrics for the regression models. These are diagnostic only — they do not enter ∑MNPed, RCVM or any control limit — so setting it to 0 makes a large grid several times faster and changes no reported result.

### 5 · Run & results

**Grid size** tells you how many pipelines you are about to evaluate before you commit to them. **Run simulation** starts the grid in a background thread; the table fills in as results arrive, the log records what was skipped and why, and **Stop** ends the run cleanly after the current pipeline.

Click any heading to sort. Select rows and press **Plot selected bias-detection curves** to see MNPed against bias magnitude for those configurations together. **Improvement by model family** shows the percentage reduction in ∑MNPed each family achieved against the best configuration reachable without a regression step. **Export results** writes a workbook with five sheets: every pipeline, the improvement table, the pre-processing table, the complete settings used, and `Curves` - MNPed at every bias level for every pipeline (linked by `#`), so the bias-detection figure can be redrawn from the workbook alone.

### 6 · Figures

The publication figures, drawn by the unchanged `Classes/PlotManager.py`:

- **Bias-detection curves** (`Plotter.Plot_Bias_Curve`): the best *k* pipelines plus the best traditional pipeline, with the TEa lines, the red-green background and the MNPed labels at ±TEa. Tick any of the four figures the original batch code wrote to `Output/The Besties/<method>/<bias type>/<analyte>/` (selection rules copied from `run_the_bests` and `run_the_bests_out_of_tea`):
  - `Top5_AllNonZero(+BestConv)` - ranked by ∑MNPed;
  - `Top5_NoDisExcl(+BestConv)` - ranked by ∑MNPed, configurations without 'Dışlama' only (no data loss);
  - `Top5_All_TeaOutside(+BestConv)` - ranked by median NPed summed over the bias levels outside TEa;
  - `Top5_NoDis_TeaOutside(+BestConv)` - the same, without 'Dışlama'.

  Or plot the rows selected on the Run & results tab instead. The curves can come from the current run, from a workbook exported by this application, or from a `Bias Curves Infos` folder of `.joblib` records written by the original batch code (which reproduces the published figures). Figures are written to `<output folder>/<bias type>/` with the original file names. A `*_performances.xlsx` written by the original `main.py` holds one summary row per pipeline, not the curve, so it cannot be plotted by itself - point to its `Bias Curves Infos` folder instead. As in the original code, for proportional bias the outside-TEa threshold is TEa/100 (the records store TEa as a fraction), so every non-zero bias level is counted there.
- **Distribution plots** (`Plotter.Plot_Distribution_Data`): the transformed, standardised training distribution of one pre-processing configuration, or of every configuration in the grid, with data loss, kurtosis, skewness and the Yeo-Johnson λ.

Choose the folder, format (PNG, TIFF, PDF, SVG, EPS), resolution and **language** under *Output*; a preview opens after each figure. *Türkçe* reproduces the original figures; *English* labels titles, legends, the TEa line and the distribution statistics with the manuscript's terms (e.g. *MAD(Exclusion) --> Yeo-Johnson --> XGBoost --> Moving median(window=20)*, *Data loss*, *Kurtosis*, *Skewness*) and adds `_EN` to the file name, so both versions can be kept side by side. Only labels change; the curves and numbers are identical. The same figures from the command line:

```bash
python make_figures.py curves --joblib "<...>/Output/Kreatinin/daily_extremes_percentiles/add/Bias Curves Infos" --out Figures --format tiff
python make_figures.py curves --workbook Creatinine_add_performances.xlsx --variant all --lang en
python make_figures.py distributions --config creatinine.json --out Figures
```

### Saving your work

**File → Save configuration** writes every setting to a JSON file. Keep it beside your results: it is what makes a run reproducible, and it is what you attach when someone asks how a number was produced.

The same file drives the command line, for long grids on a server:

```bash
python run_headless.py --config calcium.json --out calcium_add.xlsx
python run_headless.py --config calcium.json --bias-mode mult --out calcium_mult.xlsx
```

---

## How long does it take?

The cost is (number of pipelines) × (bias levels) × (test-set size). A grid of 14 pre-processing configurations × 3 moving statistics × 3 windows × 10 model families is 1,260 pipelines, and on a cohort of several hundred thousand results that is hours, not minutes.

Three things shorten it, in order of effect: set cross-validation folds to 0; narrow the model grid to the families you actually intend to compare; and check the pre-processing table first, so you do not spend hours on configurations the normality gate will reject anyway.

---

## Repository layout

```
app.py                 launches the interface
run_headless.py        runs a saved configuration from the command line
make_figures.py        draws the publication figures from the command line
Classes/               computational core - the computations of the published analysis
  DataImport.py          reading, filtering, partitioning
  Transformation.py      truncation, transformation, moving statistics,
                         control limits, bias simulation, detection metric
  Regression.py          covariate encoding and the model families
  PlotManager.py         distribution, daily and bias-detection plots
  Runner.py              the original batch driver
gui/
  config.py              every setting, and its JSON form
  engine.py              drives the core; produces one row per pipeline
  figures.py             feeds PlotManager.Plotter (bias curves, distributions)
  app.py                 the interface
data/
  analytes_indices_template.csv   biological variation and TEa, per analyte
```

`gui/engine.py` deliberately reproduces the call sequence of `Classes/Runner.py`: `ProcessingModel` → `Normalization_Process` → normality gate → `RegressionCorrection` → `VerifyTestSystematic`. No statistic is re-implemented in the interface layer, so a run started from the application and a run started from the original script agree.

### Changes to the core

Two kinds of change, neither affecting a computed value:

- `torch`, `tqdm`, `tqdm_joblib` and `xgboost` are imported optionally, so the package installs and runs without a deep-learning stack and without XGBoost. The optional PyTorch model was never part of the evaluated grid; selecting an XGBoost family without the library raises a clear message.
- Code comments, docstrings, console messages and error messages were translated from Turkish into English. The program logic was not changed: the syntax tree of every file is identical to the previous version apart from the text of those messages, and a test run on synthetic data gave identical results (every sheet of the exported workbook, apart from the run-time column).

### Configuration names

The core identifies each option by its original Turkish name, and these names are what saved configurations, `.joblib` records and exported workbooks contain. They are kept so that results produced with the original code can still be read and re-plotted. The interface and the English figures show the English terms; the correspondence is:

| Stored name | English term |
|---|---|
| `Kesme Yok` | No truncation |
| `%1-%99`, `%5-%95` | 1st-99th, 5th-95th percentile |
| `RDDg` | RCVg (between-subject reference change value) |
| `ÇAA` | Interquartile range (Tukey) |
| `Dışlama` | Exclusion (set to missing) |
| `Winsorizasyon` | Winsorisation (clip to the limit) |
| `Transformasyon Yok` | No transformation |
| `Karekök` | Square root |
| `Hareketli Ortalama` | Moving average (moving mean) |
| `Hareketli Medyan` | Moving median |
| `ÜAHO` | EWMA |
| `Hareketli SS` | Moving SD |
| `Geleneksel` | Traditional (no regression adjustment) |
| `Lineer` | Ordinary least squares |

The figure language option *Türkçe* reproduces the labels of the original (Turkish) figures; *English* uses the manuscript's terms.

### One known defect in the original batch driver

`Classes/Runner.py` stores a **reference** to the live `output_params` object in each of the records it saves for a configuration, rather than a copy. Because the same `ProcessingModel` is reused across the model families of that configuration, all records in a saved `.joblib` file end up sharing the values of the **last** model evaluated.

∑MNPed is unaffected — it is stored as a plain number — but RCVM, the control limits (LCL/UCL) and the other `output_params` fields in a performance workbook built from those files carry the last model's values on every row.

`gui/engine.py` reads each model's values immediately after that model is evaluated, so the results this application reports are per-model and correct. If you are comparing against tables produced by the original batch script, expect RCVM and the control limits to differ for every row except the one belonging to the last model in the grid.

---

## Method notes and limits

- **Everything is fitted on the training partition.** λ, truncation limits, the scaler, the control limits and the regression models are all estimated there and applied unchanged to the test set. Nothing is refitted after bias is introduced.
- **Detection is measured within simulated days.** Each day contributes one detection episode, counted from the first biased result.
- **Analysis is at sample level.** Repeated measurements from the same patient are treated as independent observations. There is no patient-level de-duplication.
- **This is a retrospective simulation.** Artificially introduced bias is not the same as a real analytical shift, and the method of error introduction affects the apparent efficacy of a control procedure. Verify a configuration prospectively before you rely on it.
- **The gain from regression adjustment is analyte-specific.** It scales with between-subject biological variation: a model can only remove the variability its covariates explain. For an analyte with a narrow between-subject distribution there is little for the regression step to subtract, and the residual series is close to the original.

`data/analytes_indices_template.csv` holds the per-analyte constants — within- and between-subject biological variation, the derived RCV limits, allowable error specifications, and measuring range. Fill it in for your own analytes from your chosen biological variation source and quality specification; the file shipped here is a template with the three analytes used in the original study.

---

## Disclaimer

PBRTQC Studio is a research tool for retrospective simulation. It has not been validated as a medical device and must not be used on its own to make decisions about patient results or the release of analytical runs. Like any software, it may contain errors. Check its output against your own data and judgement, verify any configuration prospectively before relying on it, and report discrepancies as an issue (see *Contributing*). The software is provided "as is", without warranty of any kind; see `LICENSE`.

## Development and use of AI assistance

The computational core (`Classes/`) was written by the author for the original analysis. The application was then developed further with the help of Claude (Anthropic), a large language model, used as a programming assistant. It was used to:

- find and fix errors and bugs in the existing code;
- design and extend the graphical user interface (`gui/`), including the figure tools and the command-line scripts;
- write and revise the documentation, and translate code comments and messages from Turkish into English.

Code suggested by the assistant was reviewed, tested and accepted or rejected by the author, who takes full responsibility for the code and for the results reported with it. AI-assisted code can contain errors that are not obvious on reading, so the checks recommended under *Disclaimer* apply to every part of the application.

---

## Citing

If this application contributes to work you publish, please cite the article it was written for:

> Çam E, et al. *[Article title].* [Journal] [Year];[volume]:[pages]. doi:[DOI]

and, if you wish, the software itself through `CITATION.cff`.

## Licence

MIT — see `LICENSE`. The licence covers the code. It says nothing about your data, which remains yours and your institution's responsibility.

## Contributing

Issues and pull requests are welcome. If you report a discrepancy in a computed value, please attach the saved configuration JSON: without it a result cannot be reproduced.
