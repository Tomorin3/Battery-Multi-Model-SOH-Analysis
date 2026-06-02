from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

from src.config import CELL_NAMES, CYCLES_BY_CELL, FIGURE_DIR, SELECTED_CELLS, TABLE_DIR
from src.data_utils import as_1d_float, build_capacity_table, calculate_capacity_energy, is_valid_signal, load_dataset, save_csv_safely


VOLTAGE_WINDOWS = [(3.2, 3.4), (3.4, 3.6), (3.6, 3.8), (3.8, 4.0), (4.0, 4.2)]


def run_icdv_analysis() -> pd.DataFrame:
    """Calculate IC/DV curves and simple quantitative indicators."""

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    capacity = load_dataset("capacity_test_10cells.mat").data
    soh_table = build_capacity_table()
    rows: list[dict] = []

    for cell_name in SELECTED_CELLS:
        cell_index = CELL_NAMES.index(cell_name)
        cycles = CYCLES_BY_CELL[cell_name]
        curve_cache: list[dict] = []

        for diag_index, cycle_number in enumerate(cycles):
            time_value = capacity["time"][diag_index, cell_index]
            current_value = capacity["curr"][diag_index, cell_index]
            voltage_value = capacity["vcell"][diag_index, cell_index]

            if not (is_valid_signal(time_value) and is_valid_signal(current_value) and is_valid_signal(voltage_value)):
                continue

            time_s = as_1d_float(time_value)
            current_a = as_1d_float(current_value)
            voltage_v = as_1d_float(voltage_value)
            q_ah, _, _, _ = calculate_capacity_energy(time_s, current_a, voltage_v)

            ic_curve, dv_curve, v_plot, q_plot = calculate_ic_dv(voltage_v[1:], q_ah[1:])
            features = extract_icdv_features(v_plot, q_plot, ic_curve, dv_curve)

            row = {
                "cell": cell_name,
                "diag_number": diag_index + 1,
                "cycle_number": cycle_number,
                **features,
            }
            rows.append(row)
            curve_cache.append(
                {
                    "diag_number": diag_index + 1,
                    "cycle_number": cycle_number,
                    "raw_voltage": voltage_v,
                    "raw_capacity": q_ah,
                    "voltage": v_plot,
                    "capacity": q_plot,
                    "ic": ic_curve,
                    "dv": dv_curve,
                }
            )

        plot_icdv_head_middle_tail(cell_name, curve_cache)
        plot_ic_trend_style(cell_name, curve_cache)

    feature_table = pd.DataFrame(rows)
    feature_table = feature_table.merge(
        soh_table[["cell", "diag_number", "SOH_percent", "Q_fade_percent"]],
        on=["cell", "diag_number"],
        how="left",
    )
    save_csv_safely(feature_table, TABLE_DIR / "icdv_features_selected_cells.csv")

    plot_icdv_feature_trends(feature_table)
    plot_icdv_soh_correlations(feature_table)
    return feature_table


def calculate_ic_dv(voltage_v: np.ndarray, capacity_ah: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Replicate Module 5 logic: DV=dV/dQ, smoothed, IC=1/DV."""

    voltage = as_1d_float(voltage_v)
    capacity = as_1d_float(capacity_ah)

    valid = np.isfinite(voltage) & np.isfinite(capacity)
    voltage = voltage[valid]
    capacity = capacity[valid]

    # Remove repeated capacity values so the numerical derivative is stable.
    keep = np.concatenate([[True], np.diff(capacity) > 1e-8])
    voltage = voltage[keep]
    capacity = capacity[keep]

    dv_raw = np.gradient(voltage, capacity)
    frame_length = choose_savgol_frame(len(dv_raw))
    dv_filtered = savgol_filter(dv_raw, window_length=frame_length, polyorder=3, mode="interp")

    with np.errstate(divide="ignore", invalid="ignore"):
        ic_filtered = 1.0 / dv_filtered

    finite = np.isfinite(ic_filtered) & np.isfinite(dv_filtered)
    return ic_filtered[finite], dv_filtered[finite], voltage[finite], capacity[finite]


def choose_savgol_frame(n_points: int) -> int:
    """Use about 3% of the curve length, matching the Module 5 suggestion."""

    if n_points < 9:
        return max(5, n_points if n_points % 2 == 1 else n_points - 1)

    frame = int(round(n_points * 0.03))
    frame = max(frame, 51)
    if frame % 2 == 0:
        frame += 1
    if frame >= n_points:
        frame = n_points - 1 if n_points % 2 == 0 else n_points
    if frame % 2 == 0:
        frame -= 1
    return max(frame, 5)


def extract_icdv_features(voltage_v: np.ndarray, capacity_ah: np.ndarray, ic: np.ndarray, dv: np.ndarray) -> dict:
    """Extract easy-to-interpret IC/DV indicators for SOH comparison."""

    # Discharge IC/DV curves are negative in this dataset, so the strongest
    # feature is usually the most negative point. We store both signed and
    # magnitude values to keep the physical direction visible.
    ic_peak_index = int(np.nanargmin(ic))
    dv_peak_index = int(np.nanargmin(dv))

    features = {
        "IC_peak_signed_Ah_per_V": float(ic[ic_peak_index]),
        "IC_peak_magnitude_Ah_per_V": float(abs(ic[ic_peak_index])),
        "IC_peak_voltage_V": float(voltage_v[ic_peak_index]),
        "IC_peak_capacity_Ah": float(capacity_ah[ic_peak_index]),
        "DV_peak_signed_V_per_Ah": float(dv[dv_peak_index]),
        "DV_peak_magnitude_V_per_Ah": float(abs(dv[dv_peak_index])),
        "DV_peak_capacity_Ah": float(capacity_ah[dv_peak_index]),
    }

    for low_v, high_v in VOLTAGE_WINDOWS:
        mask = (voltage_v >= low_v) & (voltage_v < high_v)
        key = f"Q_{low_v:.1f}_{high_v:.1f}V_Ah".replace(".", "p")
        if np.count_nonzero(mask) >= 2:
            features[key] = float(np.nanmax(capacity_ah[mask]) - np.nanmin(capacity_ah[mask]))
        else:
            features[key] = np.nan

    return features


def plot_icdv_head_middle_tail(cell_name: str, curves: list[dict]) -> None:
    """Plot IC and DV for first, middle, and last diagnostics of one cell."""

    if not curves:
        return

    indices = [0, len(curves) // 2, len(curves) - 1]
    selected_curves = [curves[index] for index in indices]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for curve in selected_curves:
        label = f"Diag #{curve['diag_number']}, cycle {curve['cycle_number']}"
        axes[0].plot(curve["voltage"], curve["ic"], linewidth=2, label=label)
        axes[1].plot(curve["capacity"], curve["dv"], linewidth=2, label=label)

    axes[0].set_xlabel("Voltage / V")
    axes[0].set_ylabel("IC = dQ/dV / Ah V^-1")
    axes[0].set_title(f"{cell_name} IC Curves")
    axes[0].invert_xaxis()
    axes[0].grid(True, linestyle="--", alpha=0.35)

    axes[1].set_xlabel("Extracted capacity Q / Ah")
    axes[1].set_ylabel("DV = dV/dQ / V Ah^-1")
    axes[1].set_title(f"{cell_name} DV Curves")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="best")

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"06_icdv_head_middle_tail_{cell_name}.png", dpi=200)
    plt.close(fig)


def plot_ic_trend_style(cell_name: str, curves: list[dict]) -> None:
    """Plot a paper-style V-Q and IC-V comparison for all diagnostics."""

    if not curves:
        return

    colors = plt.cm.YlOrRd(np.linspace(0.2, 0.95, len(curves)))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for color, curve in zip(colors, curves):
        label = f"{curve['cycle_number']} cyc"

        axes[0].plot(
            curve["raw_capacity"],
            curve["raw_voltage"],
            color=color,
            linewidth=1.6,
            alpha=0.95,
            label=label,
        )

        # The C/20 diagnostic data here is discharge-dominant, so dQ/dV is
        # negative. Plotting -IC makes peak height easier to compare visually.
        axes[1].plot(
            curve["voltage"],
            -curve["ic"],
            color=color,
            linewidth=1.6,
            alpha=0.95,
            label=label,
        )

    axes[0].set_xlabel("Extracted capacity Q / Ah")
    axes[0].set_ylabel("Voltage / V")
    axes[0].set_title(f"{cell_name} Voltage-Capacity Curves")
    axes[0].grid(True, linestyle="--", alpha=0.25)

    axes[1].set_xlabel("Voltage / V")
    axes[1].set_ylabel("Discharge IC = -dQ/dV / Ah V^-1")
    axes[1].set_title(f"{cell_name} IC Curves")
    axes[1].grid(True, linestyle="--", alpha=0.25)

    # Avoid a huge legend while still giving enough anchors for the trend.
    handles, labels = axes[1].get_legend_handles_labels()
    if len(handles) > 6:
        keep = [0, 1, len(handles) // 2, len(handles) - 2, len(handles) - 1]
        handles = [handles[index] for index in keep]
        labels = [labels[index] for index in keep]
    axes[1].legend(handles, labels, loc="best", title="Aging")

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"09_ic_trend_style_{cell_name}.png", dpi=200)
    plt.close(fig)


def plot_icdv_feature_trends(table: pd.DataFrame) -> None:
    """Plot two representative IC/DV indicators versus cycle number."""

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for cell_name, group in table.groupby("cell"):
        axes[0].plot(group["cycle_number"], group["IC_peak_magnitude_Ah_per_V"], marker="o", linewidth=2, label=cell_name)
        axes[1].plot(group["cycle_number"], group["IC_peak_voltage_V"], marker="o", linewidth=2, label=cell_name)

    axes[0].set_xlabel("Aging cycle number")
    axes[0].set_ylabel("|IC peak| / Ah V^-1")
    axes[0].set_title("IC Peak Magnitude")
    axes[0].grid(True, linestyle="--", alpha=0.35)

    axes[1].set_xlabel("Aging cycle number")
    axes[1].set_ylabel("IC peak voltage / V")
    axes[1].set_title("IC Peak Voltage")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="best")

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "07_icdv_feature_trends.png", dpi=200)
    plt.close(fig)


def plot_icdv_soh_correlations(table: pd.DataFrame) -> None:
    """Plot absolute Pearson correlations between IC/DV features and SOH."""

    feature_columns = [column for column in table.columns if column not in {"cell", "diag_number", "cycle_number", "SOH_percent", "Q_fade_percent"}]
    correlations = []

    for column in feature_columns:
        subset = table[[column, "SOH_percent"]].dropna()
        if len(subset) < 3:
            continue
        corr = subset[column].corr(subset["SOH_percent"])
        if np.isfinite(corr):
            correlations.append((column, corr, abs(corr)))

    corr_table = pd.DataFrame(correlations, columns=["feature", "pearson_corr_with_SOH", "abs_corr"])
    corr_table = corr_table.sort_values("abs_corr", ascending=False)
    save_csv_safely(corr_table, TABLE_DIR / "icdv_feature_soh_correlations.csv")

    top = corr_table.head(10).sort_values("abs_corr")
    plt.figure(figsize=(9, 5))
    plt.barh(top["feature"], top["pearson_corr_with_SOH"], color="#4c78a8")
    plt.xlabel("Pearson correlation with SOH")
    plt.title("Top IC/DV Feature Correlations")
    plt.grid(True, axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "08_icdv_soh_correlation.png", dpi=200)
    plt.close()
