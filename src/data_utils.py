from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from src.config import CELL_NAMES, CYCLES_BY_CELL, DATA_DIR


@dataclass(frozen=True)
class MatDataset:
    """Container for a MATLAB .mat file after scipy loading."""

    path_name: str
    data: dict


def load_dataset(file_name: str) -> MatDataset:
    """Load a .mat file using options that simplify MATLAB cell arrays."""

    path = DATA_DIR / file_name
    data = loadmat(path, squeeze_me=True, struct_as_record=False)
    useful_data = {key: value for key, value in data.items() if not key.startswith("__")}
    return MatDataset(path_name=file_name, data=useful_data)


def is_valid_signal(value: object) -> bool:
    """Return True when a MATLAB cell entry contains a numeric vector/array."""

    if value is None:
        return False

    array = np.asarray(value)
    if array.size == 0:
        return False

    if array.shape == () and np.issubdtype(array.dtype, np.number):
        return not np.isnan(float(array))

    return np.issubdtype(array.dtype, np.number) and np.isfinite(array).any()


def as_1d_float(value: object) -> np.ndarray:
    """Convert a MATLAB cell value to a clean one-dimensional float array."""

    return np.asarray(value, dtype=float).reshape(-1)


def calculate_capacity_energy(time_s: np.ndarray, current_a: np.ndarray, voltage_v: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Replicate Module 1 capacity/energy integration.

    Q is cumulative extracted capacity in Ah. Q_dis is the scalar final
    discharged capacity used as the SOH label.
    """

    q_ah = cumulative_trapezoid(time_s, np.abs(current_a) / 3600.0)
    e_wh = cumulative_trapezoid(time_s, voltage_v * np.abs(current_a) / 3600.0)
    q_dis_ah = float(np.trapz(np.abs(current_a) / 3600.0, time_s))
    e_dis_wh = float(np.trapz(voltage_v * np.abs(current_a) / 3600.0, time_s))
    return q_ah, q_dis_ah, e_wh, e_dis_wh


def cumulative_trapezoid(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Small local replacement for MATLAB cumtrapz."""

    if len(x) < 2:
        return np.zeros_like(x, dtype=float)

    dx = np.diff(x)
    area = dx * (y[1:] + y[:-1]) / 2.0
    return np.concatenate([[0.0], np.cumsum(area)])


def build_capacity_table() -> pd.DataFrame:
    """Create one row per valid cell diagnostic capacity test."""

    capacity = load_dataset("capacity_test_10cells.mat").data
    rows: list[dict] = []

    for cell_index, cell_name in enumerate(CELL_NAMES):
        q_initial = None
        cycles = CYCLES_BY_CELL[cell_name]

        for diag_index, cycle_number in enumerate(cycles):
            if diag_index >= capacity["time"].shape[0]:
                continue

            time_value = capacity["time"][diag_index, cell_index]
            current_value = capacity["curr"][diag_index, cell_index]
            voltage_value = capacity["vcell"][diag_index, cell_index]

            if not (is_valid_signal(time_value) and is_valid_signal(current_value) and is_valid_signal(voltage_value)):
                continue

            time_s = as_1d_float(time_value)
            current_a = as_1d_float(current_value)
            voltage_v = as_1d_float(voltage_value)
            _, q_dis_ah, _, e_dis_wh = calculate_capacity_energy(time_s, current_a, voltage_v)

            if q_initial is None:
                q_initial = q_dis_ah

            soh_percent = q_dis_ah / q_initial * 100.0
            q_fade_percent = 100.0 - soh_percent

            rows.append(
                {
                    "cell": cell_name,
                    "diag_number": diag_index + 1,
                    "cycle_number": cycle_number,
                    "Q_dis_Ah": q_dis_ah,
                    "E_dis_Wh": e_dis_wh,
                    "SOH_percent": soh_percent,
                    "Q_fade_percent": q_fade_percent,
                }
            )

    return pd.DataFrame(rows)


def save_csv_safely(table: pd.DataFrame, path: Path) -> Path:
    """Save a CSV, falling back to a timestamped file if Windows locks it."""

    try:
        table.to_csv(path, index=False)
        return path
    except PermissionError:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        fallback_path = path.with_name(f"{path.stem}_{timestamp}{path.suffix}")
        table.to_csv(fallback_path, index=False)
        return fallback_path
