from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import argrelextrema

from src.config import CELL_NAMES, CYCLES_BY_CELL, EIS_SOC_LABELS, FIGURE_DIR, SELECTED_CELLS, TABLE_DIR
from src.data_utils import as_1d_float, is_valid_signal, load_dataset, save_csv_safely


def run_eis_analysis() -> pd.DataFrame:
    """Calculate EIS Rs and Rct, then plot their aging trends."""

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    eis = load_dataset("EIS_test_10cells.mat").data
    rows: list[dict] = []

    for cell_name in SELECTED_CELLS:
        cell_index = CELL_NAMES.index(cell_name)
        cycles = CYCLES_BY_CELL[cell_name]

        for diag_index, cycle_number in enumerate(cycles):
            re_value = eis["re_z"][diag_index, cell_index]
            im_value = eis["im_z"][diag_index, cell_index]

            if not (is_valid_signal(re_value) and is_valid_signal(im_value)):
                continue

            re_matrix = np.asarray(re_value, dtype=float)
            im_matrix = np.asarray(im_value, dtype=float)

            for soc_index, soc_label in enumerate(EIS_SOC_LABELS):
                rs_mohm, rct_mohm = calculate_eis_rs_rct(
                    re_matrix[:, soc_index] * 1000.0,
                    im_matrix[:, soc_index] * 1000.0,
                )

                rows.append(
                    {
                        "cell": cell_name,
                        "diag_number": diag_index + 1,
                        "cycle_number": cycle_number,
                        "soc": soc_label,
                        "EIS_Rs_mOhm": rs_mohm,
                        "EIS_Rct_mOhm": rct_mohm,
                    }
                )

    table = pd.DataFrame(rows)
    save_csv_safely(table, TABLE_DIR / "eis_rs_rct_selected_cells.csv")
    plot_eis_metric(table, "EIS_Rs_mOhm", "04_eis_rs_selected_cells.png", "EIS Rs from Nyquist High-Frequency Intercept")
    plot_eis_metric(table, "EIS_Rct_mOhm", "05_eis_rct_selected_cells.png", "EIS Rct from Nyquist Semicircle")
    return table


def calculate_eis_rs_rct(z_re_mohm: np.ndarray, z_im_mohm: np.ndarray) -> tuple[float, float]:
    """Replicate the Module 4 EIS extraction idea in Python.

    Rs is estimated from the high-frequency real-axis intercept. Rct is
    estimated from the real-axis distance between the semicircle feature and Rs.
    """

    z_re = as_1d_float(z_re_mohm)
    z_im = as_1d_float(z_im_mohm)
    y = -z_im

    positive_indices = np.flatnonzero(y > 0)
    if len(positive_indices) == 0:
        return np.nan, np.nan

    start_index = max(int(positive_indices[0]) - 1, 0)
    z_re = z_re[start_index:]
    y = y[start_index:]

    if len(z_re) < 3:
        return np.nan, np.nan

    # Interpolate the first real-axis crossing. np.interp expects ascending x.
    x_pair = y[:2]
    re_pair = z_re[:2]
    order = np.argsort(x_pair)
    rs_mohm = float(np.interp(0.0, x_pair[order], re_pair[order]))

    local_min_indices = argrelextrema(y, np.less)[0]
    if len(local_min_indices) == 0:
        # Some spectra are noisy or sparse. Fall back to the lowest positive
        # point after the intercept so the script still produces an inspection table.
        local_min_indices = np.array([int(np.argmin(y[1:])) + 1])

    rct_candidates = z_re[local_min_indices] - rs_mohm
    rct_candidates = rct_candidates[np.isfinite(rct_candidates)]
    rct_candidates = rct_candidates[rct_candidates > 0]
    rct_mohm = float(np.min(rct_candidates)) if len(rct_candidates) else np.nan
    return rs_mohm, rct_mohm


def plot_eis_metric(table: pd.DataFrame, metric: str, file_name: str, title: str) -> None:
    """Plot one EIS metric versus aging cycles, separated by SOC."""

    fig, axes = plt.subplots(1, len(EIS_SOC_LABELS), figsize=(15, 4), sharey=True)

    for axis, soc_label in zip(axes, EIS_SOC_LABELS):
        subset = table[table["soc"] == soc_label]
        for cell_name, group in subset.groupby("cell"):
            axis.plot(group["cycle_number"], group[metric], marker="o", linewidth=2, label=cell_name)

        axis.set_title(soc_label)
        axis.set_xlabel("Aging cycle number")
        axis.grid(True, linestyle="--", alpha=0.35)

    axes[0].set_ylabel(metric.replace("_", " "))
    axes[-1].legend(loc="best")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / file_name, dpi=200)
    plt.close(fig)
