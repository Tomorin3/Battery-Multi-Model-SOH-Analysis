from __future__ import annotations

import matplotlib.pyplot as plt

from src.config import CELL_NAMES, CYCLES_BY_CELL, FIGURE_DIR, SELECTED_CELLS
from src.data_utils import as_1d_float, is_valid_signal, load_dataset


def run_hppc_voltage_preview() -> None:
    """Plot HPPC voltage/current curves at early, middle, and late diagnostics."""

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    hppc = load_dataset("hppc_test_10cells.mat").data

    for cell_name in SELECTED_CELLS:
        cell_index = CELL_NAMES.index(cell_name)
        diag_indices = choose_head_middle_tail(cell_name)
        plot_cell_hppc_curves(hppc, cell_name, cell_index, diag_indices)


def choose_head_middle_tail(cell_name: str) -> list[int]:
    """Return zero-based diagnostic indices for the first, middle, and last test."""

    n_diag = len(CYCLES_BY_CELL[cell_name])
    return [0, n_diag // 2, n_diag - 1]


def plot_cell_hppc_curves(hppc: dict, cell_name: str, cell_index: int, diag_indices: list[int]) -> None:
    """Create one figure with three HPPC voltage/current previews for one cell."""

    fig, axes = plt.subplots(len(diag_indices), 1, figsize=(10, 8), sharex=False)
    cycles = CYCLES_BY_CELL[cell_name]

    for axis, diag_index in zip(axes, diag_indices):
        time_value = hppc["time"][diag_index, cell_index]
        current_value = hppc["curr"][diag_index, cell_index]
        voltage_value = hppc["vcell"][diag_index, cell_index]

        if not (is_valid_signal(time_value) and is_valid_signal(current_value) and is_valid_signal(voltage_value)):
            axis.set_title(f"{cell_name} Diag #{diag_index + 1}: no valid HPPC data")
            continue

        time_h = as_1d_float(time_value) / 3600.0
        current_a = as_1d_float(current_value)
        voltage_v = as_1d_float(voltage_value)

        axis.plot(time_h, voltage_v, color="#1f77b4", linewidth=1.5, label="Voltage")
        axis.set_ylabel("Voltage / V")
        axis.grid(True, linestyle="--", alpha=0.3)

        current_axis = axis.twinx()
        current_axis.plot(time_h, current_a, color="#d62728", linewidth=0.8, alpha=0.55, label="Current")
        current_axis.set_ylabel("Current / A")

        axis.set_title(f"{cell_name} HPPC Diag #{diag_index + 1}, cycle {cycles[diag_index]}")

    axes[-1].set_xlabel("Time / h")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"03_hppc_voltage_current_{cell_name}.png", dpi=200)
    plt.close(fig)
