from pathlib import Path


# Project root: Battery-Multi-Model-SOH-Analysis
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# The selected Stanford characterization .mat files are copied into this folder.
DATA_DIR = PROJECT_ROOT / "data" / "stanford_characterization"

# All generated plots and tables are written here.
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"


# Cell order follows the MATLAB module files.
CELL_NAMES = ["W3", "W4", "W5", "W7", "W8", "W9", "W10", "G1", "V4", "V5"]


# Aging cycle numbers corresponding to Diag.#1, Diag.#2, ... for each cell.
# These are not continuous full charge-discharge cycles. They mark when each
# reference performance test was performed during aging.
CYCLES_BY_CELL = {
    "W3": [0, 25, 75],
    "W4": [0, 25, 75, 123, 132, 159, 176, 179],
    "W5": [0, 25, 75, 125, 159, 167, 187, 194, 219, 244, 269, 294, 319, 344, 369],
    "W7": [0, 25, 75, 125],
    "W8": [0, 25, 75, 125, 148, 150, 151, 157, 185, 222, 247, 272, 297, 322, 347],
    "W9": [0, 25, 75, 122, 144, 145, 146, 150, 179, 216, 241, 266, 291, 316, 341],
    "W10": [0, 25, 75, 122, 146, 148, 151, 159, 188, 225, 250, 275, 300, 325, 350],
    "G1": [0, 25, 30, 37, 62, 87, 112, 137, 162, 187, 212],
    "V4": [0, 20, 45, 70, 95, 120, 145, 170, 194, 219, 244],
    "V5": [0, 12, 18, 29],
}


# The four cells below have the largest number of diagnostic tests in this
# downloaded subset, so they are the cleanest first comparison group.
SELECTED_CELLS = ["W5", "W8", "W9", "W10"]


# EIS files provide spectra at three SOC levels.
EIS_SOC_LABELS = ["20% SOC", "50% SOC", "80% SOC"]
