from src.analyze_eis import run_eis_analysis
from src.analyze_hppc import run_hppc_voltage_preview
from src.analyze_icdv import run_icdv_analysis
from src.analyze_ocv_soc import run_ocv_soc_analysis
from src.analyze_soh import run_soh_analysis
from src.config import FIGURE_DIR, TABLE_DIR


def main() -> None:
    """Run the first-pass multi-model battery analysis."""

    print("Running SOH analysis from C/20 capacity tests...")
    soh_table = run_soh_analysis()
    print(f"  SOH rows: {len(soh_table)}")

    print("Plotting HPPC voltage/current previews...")
    run_hppc_voltage_preview()

    print("Running EIS Rs/Rct extraction...")
    eis_table = run_eis_analysis()
    print(f"  EIS rows: {len(eis_table)}")

    print("Running IC/DV analysis from C/20 capacity curves...")
    icdv_table = run_icdv_analysis()
    print(f"  IC/DV rows: {len(icdv_table)}")

    print("Running OCV-SOC analysis from Module 2/3 logic...")
    ocv_soc_table = run_ocv_soc_analysis()
    print(f"  OCV-SOC rows: {len(ocv_soc_table)}")

    print(f"Figures saved to: {FIGURE_DIR}")
    print(f"Tables saved to:  {TABLE_DIR}")


if __name__ == "__main__":
    main()
