from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import CELL_NAMES, CYCLES_BY_CELL, FIGURE_DIR, SELECTED_CELLS, TABLE_DIR
from src.data_utils import (
    as_1d_float,
    build_capacity_table,
    calculate_capacity_energy,
    cumulative_trapezoid,
    is_valid_signal,
    load_dataset,
    save_csv_safely,
)


FIXED_SOC_POINTS = [20.0, 50.0, 80.0]
SOC_GRID = np.linspace(20.0, 90.0, 71)


def run_ocv_soc_analysis() -> pd.DataFrame:
    """Combine Module 2 SOC calculation and Module 3 OCV-SOC plotting."""

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    capacity = load_dataset("capacity_test_10cells.mat").data
    hppc = load_dataset("hppc_test_10cells.mat").data
    soh_table = build_capacity_table()

    rows: list[dict] = []
    curves_by_cell: dict[str, list[dict]] = {}

    for cell_name in SELECTED_CELLS:
        cell_index = CELL_NAMES.index(cell_name)
        cycles = CYCLES_BY_CELL[cell_name]
        cell_curves: list[dict] = []

        for diag_index, cycle_number in enumerate(cycles):
            time_value = capacity["time"][diag_index, cell_index]
            current_value = capacity["curr"][diag_index, cell_index]
            voltage_value = capacity["vcell"][diag_index, cell_index]

            if not (is_valid_signal(time_value) and is_valid_signal(current_value) and is_valid_signal(voltage_value)):
                continue

            time_s = as_1d_float(time_value)
            current_a = as_1d_float(current_value)
            voltage_v = as_1d_float(voltage_value)
            _, q_dis_ah, _, e_dis_wh = calculate_capacity_energy(time_s, current_a, voltage_v)
            soc_capacity = calculate_soc(time_s, current_a, q_dis_ah)

            hppc_soc, hppc_v0 = extract_hppc_relaxed_points(hppc, cell_index, diag_index, q_dis_ah)

            feature_row = {
                "cell": cell_name,
                "diag_number": diag_index + 1,
                "cycle_number": cycle_number,
                "Q_dis_Ah": q_dis_ah,
                "E_dis_Wh": e_dis_wh,
            }
            for fixed_soc in FIXED_SOC_POINTS:
                feature_row[f"C20_quasi_OCV_at_{int(fixed_soc)}SOC_V"] = interpolate_voltage_at_soc(soc_capacity, voltage_v, fixed_soc)
                feature_row[f"HPPC_relaxed_V0_at_{int(fixed_soc)}SOC_V"] = interpolate_voltage_at_soc(hppc_soc, hppc_v0, fixed_soc)

            rows.append(feature_row)
            cell_curves.append(
                {
                    "diag_number": diag_index + 1,
                    "cycle_number": cycle_number,
                    "soc_capacity": soc_capacity,
                    "voltage_capacity": voltage_v,
                    "hppc_soc": hppc_soc,
                    "hppc_v0": hppc_v0,
                }
            )

        curves_by_cell[cell_name] = cell_curves
        plot_ocv_soc_head_middle_tail(cell_name, cell_curves)
        plot_delta_ocv_vs_soc(cell_name, cell_curves)

    table = pd.DataFrame(rows)
    table = table.merge(
        soh_table[["cell", "diag_number", "SOH_percent", "Q_fade_percent"]],
        on=["cell", "diag_number"],
        how="left",
    )
    save_csv_safely(table, TABLE_DIR / "ocv_soc_features_selected_cells.csv")
    plot_fixed_soc_voltage_vs_cycle(table)
    return table


def calculate_soc(time_s: np.ndarray, current_a: np.ndarray, q_dis_ah: float) -> np.ndarray:
    """Module 2 SOC calculation using current integration and Q_dis."""

    delta_q_ah = cumulative_trapezoid(time_s, current_a / 3600.0)
    return 100.0 - delta_q_ah / q_dis_ah * 100.0


def extract_hppc_relaxed_points(hppc: dict, cell_index: int, diag_index: int, q_dis_ah: float) -> tuple[np.ndarray, np.ndarray]:
    """Extract HPPC pre-discharge-pulse V0 points used by Module 3."""

    time_value = hppc["time"][diag_index, cell_index]
    current_value = hppc["curr"][diag_index, cell_index]
    voltage_value = hppc["vcell"][diag_index, cell_index]

    if not (is_valid_signal(time_value) and is_valid_signal(current_value) and is_valid_signal(voltage_value)):
        return np.array([]), np.array([])

    time_s = as_1d_float(time_value)
    current_a = as_1d_float(current_value)
    voltage_v = as_1d_float(voltage_value)
    delta_i = np.diff(current_a)
    positive_step_indices = np.flatnonzero(delta_i > 0.01)

    if len(positive_step_indices) < 2:
        return np.array([]), np.array([])

    # MATLAB: delta_I_pos_ind(2:3:end). In zero-based Python this is [1::3].
    v0_indices = positive_step_indices[1::3]
    soc_hppc = calculate_soc(time_s, current_a, q_dis_ah)

    return soc_hppc[v0_indices], voltage_v[v0_indices]


def interpolate_voltage_at_soc(soc: np.ndarray, voltage: np.ndarray, target_soc: float) -> float:
    """Interpolate voltage at one SOC point from a SOC-voltage curve."""

    if len(soc) < 2 or len(voltage) < 2:
        return np.nan

    soc = as_1d_float(soc)
    voltage = as_1d_float(voltage)
    valid = np.isfinite(soc) & np.isfinite(voltage)
    soc = soc[valid]
    voltage = voltage[valid]

    if len(soc) < 2 or target_soc < np.nanmin(soc) or target_soc > np.nanmax(soc):
        return np.nan

    order = np.argsort(soc)
    soc_sorted = soc[order]
    voltage_sorted = voltage[order]
    unique_soc, unique_indices = np.unique(soc_sorted, return_index=True)
    unique_voltage = voltage_sorted[unique_indices]

    return float(np.interp(target_soc, unique_soc, unique_voltage))


def voltage_on_soc_grid(soc: np.ndarray, voltage: np.ndarray) -> np.ndarray:
    """Interpolate a curve onto the common SOC grid for delta plots."""

    return np.array([interpolate_voltage_at_soc(soc, voltage, point) for point in SOC_GRID])


def choose_head_middle_tail(curves: list[dict]) -> list[dict]:
    """Pick first, middle, and last diagnostics for compact comparison."""

    if not curves:
        return []
    indices = [0, len(curves) // 2, len(curves) - 1]
    return [curves[index] for index in indices]


def plot_ocv_soc_head_middle_tail(cell_name: str, curves: list[dict]) -> None:
    """Plot C/20 quasi-OCV and HPPC relaxed points together."""

    selected_curves = choose_head_middle_tail(curves)
    if not selected_curves:
        return

    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(selected_curves)))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)

    for color, curve in zip(colors, selected_curves):
        label = f"Diag #{curve['diag_number']}, cycle {curve['cycle_number']}"
        axes[0].plot(curve["soc_capacity"], curve["voltage_capacity"], color=color, linewidth=2, label=label)
        axes[1].plot(curve["soc_capacity"], curve["voltage_capacity"], color=color, linewidth=1.5, alpha=0.35)
        axes[1].scatter(curve["hppc_soc"], curve["hppc_v0"], color=color, s=35, label=label)

    axes[0].set_title(f"{cell_name} C/20 Quasi-OCV-SOC")
    axes[0].set_xlabel("SOC / %")
    axes[0].set_ylabel("Voltage / V")
    axes[0].invert_xaxis()
    axes[0].grid(True, linestyle="--", alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].set_title(f"{cell_name} HPPC Relaxed V0 Points")
    axes[1].set_xlabel("SOC / %")
    axes[1].invert_xaxis()
    axes[1].grid(True, linestyle="--", alpha=0.3)
    axes[1].legend(loc="best")

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"10_ocv_soc_head_middle_tail_{cell_name}.png", dpi=200)
    plt.close(fig)


def plot_delta_ocv_vs_soc(cell_name: str, curves: list[dict]) -> None:
    """Plot C/20 quasi-OCV shift from the fresh diagnostic curve."""

    if len(curves) < 2:
        return

    reference = voltage_on_soc_grid(curves[0]["soc_capacity"], curves[0]["voltage_capacity"])
    colors = plt.cm.YlOrRd(np.linspace(0.25, 0.95, len(curves) - 1))

    plt.figure(figsize=(8, 5))
    for color, curve in zip(colors, curves[1:]):
        voltage_grid = voltage_on_soc_grid(curve["soc_capacity"], curve["voltage_capacity"])
        delta_mv = (voltage_grid - reference) * 1000.0
        plt.plot(SOC_GRID, delta_mv, color=color, linewidth=1.8, label=f"{curve['cycle_number']} cyc")

    plt.axhline(0.0, color="black", linewidth=1)
    plt.xlabel("SOC / %")
    plt.ylabel("Delta quasi-OCV from Diag #1 / mV")
    plt.title(f"{cell_name} Quasi-OCV Shift vs SOC")
    plt.gca().invert_xaxis()
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.legend(loc="best", ncol=2)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / f"11_delta_ocv_vs_soc_{cell_name}.png", dpi=200)
    plt.close()


def plot_fixed_soc_voltage_vs_cycle(table: pd.DataFrame) -> None:
    """Plot fixed-SOC voltage indicators against aging cycle number."""

    fig, axes = plt.subplots(1, len(FIXED_SOC_POINTS), figsize=(15, 4.5), sharey=True)

    for axis, fixed_soc in zip(axes, FIXED_SOC_POINTS):
        c20_column = f"C20_quasi_OCV_at_{int(fixed_soc)}SOC_V"
        hppc_column = f"HPPC_relaxed_V0_at_{int(fixed_soc)}SOC_V"

        for cell_name, group in table.groupby("cell"):
            axis.plot(group["cycle_number"], group[c20_column], marker="o", linewidth=1.8, label=f"{cell_name} C/20")
            axis.plot(group["cycle_number"], group[hppc_column], marker="x", linestyle="--", linewidth=1.4, label=f"{cell_name} HPPC")

        axis.set_title(f"{int(fixed_soc)}% SOC")
        axis.set_xlabel("Aging cycle number")
        axis.grid(True, linestyle="--", alpha=0.3)

    axes[0].set_ylabel("Voltage / V")
    axes[-1].legend(loc="best", fontsize=8)
    fig.suptitle("Fixed-SOC Quasi-OCV / HPPC Relaxed Voltage")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "12_fixed_soc_voltage_vs_cycle.png", dpi=200)
    plt.close(fig)
