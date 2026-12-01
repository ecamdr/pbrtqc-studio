# Example configurations

`calcium_constant_bias.json` reproduces the settings of the published serum
calcium arm under constant bias: four truncation strategies, two handling
rules and two transformations (14 distinct pre-processing configurations after
the vacuous ones collapse), three moving statistics, windows of 20/30/50, and
all ten model families — 1,260 pipelines.

Load it with **File → Load configuration**, change `data_path` and the column
names on the Data tab to match your own extract, and set `tea_percent` and
`rcvg_percent` to the values for your analyte (see
`../data/analytes_indices_template.csv`).

For the proportional-bias arm, either switch the bias type on the
**Control & bias** tab or override it from the command line:

```bash
python run_headless.py -c examples/calcium_constant_bias.json --bias-mode mult -o calcium_mult.xlsx
```

Note that `oof_cv` is 0 here. Cross-validated fit metrics are diagnostic only
and do not enter any reported result, so leaving them off makes a full grid
considerably faster.
