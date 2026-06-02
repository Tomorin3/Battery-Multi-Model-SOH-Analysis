from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from src.config import FIGURE_DIR, SELECTED_CELLS, TABLE_DIR
from src.data_utils import build_capacity_table, save_csv_safely


def run_soh_analysis() -> pd.DataFrame:
    """Calculate and plot SOH from C/20 capacity tests."""

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    capacity_table = build_capacity_table()
    save_csv_safely(capacity_table, TABLE_DIR / "capacity_soh_all_cells.csv")

    selected = capacity_table[capacity_table["cell"].isin(SELECTED_CELLS)].copy()
    save_csv_safely(selected, TABLE_DIR / "capacity_soh_selected_cells.csv")

    plot_soh(selected)
    plot_capacity(selected)
    return selected


def plot_soh(table: pd.DataFrame) -> None:
    """Plot SOH decrease for the selected high-diagnostic-count cells."""

    plt.figure(figsize=(9, 5))
    for cell_name, group in table.groupby("cell"):
        plt.plot(group["cycle_number"], group["SOH_percent"], marker="o", linewidth=2, label=cell_name)

    plt.xlabel("Aging cycle number")
    plt.ylabel("SOH / %")
    plt.title("SOH from C/20 Capacity Test")
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "01_soh_selected_cells.png", dpi=200)
    plt.close()


def plot_capacity(table: pd.DataFrame) -> None:
    """Plot absolute discharged capacity for the same selected cells."""

    plt.figure(figsize=(9, 5))
    for cell_name, group in table.groupby("cell"):
        plt.plot(group["cycle_number"], group["Q_dis_Ah"], marker="o", linewidth=2, label=cell_name)

    plt.xlabel("Aging cycle number")
    plt.ylabel("Discharged capacity Q_dis / Ah")
    plt.title("Discharged Capacity from C/20 Capacity Test")
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "02_capacity_selected_cells.png", dpi=200)
    plt.close()
