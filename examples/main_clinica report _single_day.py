# -*- coding: utf-8 -*-
"""
Example script: build the single-day Capacity vs Performance report (PDF).

This script must be run after the WB-level analysis (main_dmos_extraction.py),
which creates
    <patient_id>_multiple_dates_wb_parameters_average.csv

The script:
1. loads the walking bouts of one patient and one day;
2. compares them with the values of a standardised test (capacity) typed in
   below, or asked in the console;
3. saves one PDF, the "test reached" table as CSV, and optionally one PNG
   per page.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dmos_pipeline import CapacityPerformanceReport


def main():
    """
    Build and save the Capacity vs Performance report for one patient and day.
    """

    # ------------------------------------------------------------------
    # User inputs
    # ------------------------------------------------------------------
    patient_id = "PAT401"
    day = "2023-07-11"                      # single day to analyse

    project_folder = Path(
        r"C:\Users\francesca.boschi\OneDrive - University of Luxembourg (1)\MobilityAPP_Pipeline\Prova_dmos_kit"
    )

    patient_directory = project_folder / patient_id
    input_folder = patient_directory / "outputs_"

    wb_level_path = input_folder / f"{patient_id}_multiple_dates_wb_parameters_average.csv"
    output_folder = project_folder / "prova_clinical_report"

    # ------------------------------------------------------------------
    # Test (capacity) - type the values here; None = not measured
    # ------------------------------------------------------------------
    test_name = "10m preffered gait velocity"
    test_values = {
        "gait velocity [m/s]": 0.86,
        "stride length [m]": 1.14,
        "cadence_[steps_per_min]": 88,
        "stride time [s]": 1.32,
    }
    ask_test_values = False         # True = ask the values in the console when running
    test_band_pct = 5               # ± % band around the test value (0 = line only)

    # ------------------------------------------------------------------
    # Report options
    # ------------------------------------------------------------------
    # x axis of page 1 - first available: clock time -> time since start of
    # recording (from the 'start' samples) -> WB order
    time_column = "start_time"      # used only if the column exists in the WB file
    recording_start = None          # e.g. "08:15:00" turns the elapsed time into clock time
    sampling_rate_hz = 102.4

    include_very_short = False      # very short WBs give unreliable gait parameters
    rolling_window = 5              # WBs in the rolling median
    reached_min_wb = 3              # min WBs of a category to show its "test reached" bar

    sections = {"bout_sequence": True, "test_reached": True, "speed_vs_duration": True}
    show_values = True

    save_png = False                # also save one PNG per page
    save_reached_csv = True         # "test reached" counts as a table
    show_plots = True               # open the pages in a window

    # ------------------------------------------------------------------
    # Check inputs
    # ------------------------------------------------------------------
    if not wb_level_path.exists():
        raise FileNotFoundError(f"WB-level input file not found: {wb_level_path}")

    print("\nInput:")
    print(f"  WB-level: {wb_level_path}")
    print(f"  day:      {day}")

    if ask_test_values:
        test_name = input(f"Test name ({test_name}): ").strip() or test_name
        test_values = CapacityPerformanceReport.ask_test_values(test_values)

    # ------------------------------------------------------------------
    # Build report
    # ------------------------------------------------------------------
    plt.close("all")

    report = CapacityPerformanceReport(
        patient_id=patient_id,
        day=day,
        wb_level_path=wb_level_path,
        test_name=test_name,
        test_values=test_values,
        test_band_pct=test_band_pct,
        time_column=time_column,
        recording_start=recording_start,
        sampling_rate_hz=sampling_rate_hz,
        include_very_short=include_very_short,
        rolling_window=rolling_window,
        reached_min_wb=reached_min_wb,
        sections=sections,
        show_values=show_values,
    )

    print("\nTest reached in daily life:")
    print(report.reached[["parameter", "WB_label", "n_reached", "n_wb", "pct_reached"]]
          .to_string(index=False, float_format="%.0f"))

    report.build()

    # ------------------------------------------------------------------
    # Save outputs
    # ------------------------------------------------------------------
    pdf_path = report.save_pdf(
        output_folder / f"{patient_id}_{day}_capacity_vs_performance.pdf"
    )

    reached_csv_path = None
    if save_reached_csv:
        reached_csv_path = report.save_reached_table(
            output_folder / f"{patient_id}_{day}_test_reached.csv"
        )

    png_paths = []
    if save_png:
        png_paths = report.save_pngs(output_folder)

    if show_plots:
        plt.show()

    # ------------------------------------------------------------------
    # Outputs available in Spyder
    # ------------------------------------------------------------------
    return {
        "report": report,
        "wb": report.wb,
        "reached": report.reached,
        "pdf_path": pdf_path,
        "reached_csv_path": reached_csv_path,
        "png_paths": png_paths,
    }


if __name__ == "__main__":
    results = main()