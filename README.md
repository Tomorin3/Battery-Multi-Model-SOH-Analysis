# Battery Multi-Model SOH Analysis

This project performs a first-pass analysis of the Stanford electrochemical characterization data.

The current workflow keeps the diagnostic sources separate:

1. `C/20 capacity test`: calculates `Q_dis`, `SOH`, and `Q_fade`.
2. `HPPC`: plots voltage/current pulse curves at early, middle, and late diagnostic points.
3. `EIS`: extracts `Rs` and `Rct` from impedance spectra at 20%, 50%, and 80% SOC.
4. `IC/DV`: calculates incremental-capacity and differential-voltage curves from the C/20 capacity tests.
5. `OCV-SOC`: combines Module 2 SOC integration and Module 3 OCV-SOC plotting.

HPPC pulse resistance and EIS `Rs` are not treated as the same quantity. They are plotted and stored separately because they come from different physical measurements.

## Data

The selected `.mat` files are stored in:

```text
data/stanford_characterization
```

Current files:

```text
capacity_test_10cells.mat
hppc_test_10cells.mat
EIS_test_10cells.mat
```

## Selected Cells

The first run focuses on the cells with the most diagnostic points:

```text
W5, W8, W9, W10
```

Each has 15 diagnostic tests in the downloaded subset.

## Run

Use the same PyTorch/Anaconda interpreter as the ECM project:

```text
E:\anaconda\envs\pytorch\python.exe
```

Then run:

```powershell
python main.py
```

## Outputs

Figures:

```text
outputs/figures/01_soh_selected_cells.png
outputs/figures/02_capacity_selected_cells.png
outputs/figures/03_hppc_voltage_current_W5.png
outputs/figures/03_hppc_voltage_current_W8.png
outputs/figures/03_hppc_voltage_current_W9.png
outputs/figures/03_hppc_voltage_current_W10.png
outputs/figures/04_eis_rs_selected_cells.png
outputs/figures/05_eis_rct_selected_cells.png
```

Tables:

```text
outputs/tables/capacity_soh_all_cells.csv
outputs/tables/capacity_soh_selected_cells.csv
outputs/tables/eis_rs_rct_selected_cells.csv
```

## Interpretation

`Q_dis` and `SOH` are labels from reference capacity tests.

HPPC curves show pulse voltage response under dynamic current excitation. They are useful for inspecting pulse behavior and later extracting pulse resistance features.

EIS `Rs` and `Rct` come from frequency-domain impedance spectra. They are better suited for mechanism-level resistance analysis than direct online EV usage.

IC/DV is not a separate physical test in this first workflow. It is calculated from each diagnostic C/20 capacity curve:

```text
time, current, voltage
-> Q = integral(|I| dt) / 3600
-> DV = dV/dQ
-> IC = dQ/dV = 1 / DV
```

The project stores peak indicators, voltage-window capacities, and correlations with SOH in:

```text
outputs/tables/icdv_features_selected_cells.csv
outputs/tables/icdv_feature_soh_correlations.csv
```

OCV-SOC analysis uses the Module 2/3 idea:

```text
Q_dis from C/20 capacity test
+ current integration
-> SOC(t)
-> C/20 voltage-SOC quasi-OCV curve
-> HPPC pre-discharge-pulse V0 relaxed-voltage points
```

Generated files include:

```text
outputs/figures/10_ocv_soc_head_middle_tail_*.png
outputs/figures/11_delta_ocv_vs_soc_*.png
outputs/figures/12_fixed_soc_voltage_vs_cycle.png
outputs/tables/ocv_soc_features_selected_cells.csv
```
