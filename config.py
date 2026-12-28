import os

# ── Directories ───────────────────────────────────────────────────────────────

# Folder from which CSV input files are read
INPUT_DIR = "input"

# Root folder under which all output subfolders are created
OUTPUT_DIR = "output"

# Output subfolder name for a given analysis run.
#
#   None   → auto-name the subfolder after the dataset file
#            (e.g. "patch_16.7.1_champStats.csv" → "output/patch_16.7.1_champStats/")
#   str    → use this exact name as the subfolder
#            (e.g. "my_run" → "output/my_run/")
#
# Using None keeps results from different datasets neatly separated without any
# manual configuration. Set a fixed string when you want a stable, predictable
# output path regardless of which CSV is being analysed.
OUTPUT_SUBDIR: str | None = None


def get_output_dir(csv_file: str = "") -> str:
    """
    Return the resolved output directory path for a given CSV file.

    If ``OUTPUT_SUBDIR`` is set to a non-empty string that value is used as-is.
    Otherwise the subfolder is derived from the CSV filename by stripping its
    extension (e.g. ``"patch_16.7.1_champStats.csv"`` → ``"patch_16.7.1_champStats"``).
    When no csv_file is provided and OUTPUT_SUBDIR is None the bare OUTPUT_DIR
    is returned unchanged (backward-compatible behaviour).
    """
    if OUTPUT_SUBDIR:
        return os.path.join(OUTPUT_DIR, OUTPUT_SUBDIR)
    if csv_file:
        base = os.path.splitext(os.path.basename(csv_file))[0]
        return os.path.join(OUTPUT_DIR, base)
    return OUTPUT_DIR


# ── Plot quality ──────────────────────────────────────────────────────────────

# DPI (dots per inch) used when saving heatmap and other analysis plots.
# 150 is a good balance between file size and sharpness for on-screen viewing.
# Increase to 300 for print-quality output; decrease to 72–100 for smaller files.
PLOT_DPI: int = 150

# DPI used when saving dendrogram PNGs.
# Dendrograms typically contain many small labels so a higher DPI (300) is the
# default. Lower to 150 if file size is a concern.
DENDROGRAM_DPI: int = 300

# ── Output file names ─────────────────────────────────────────────────────────

# Filename for the plain-text comprehensive analysis report.
REPORT_FILE_NAME: str = "comprehensive_analysis_report.txt"

# Filename for the JSON results file produced by the comprehensive analysis.
COMPREHENSIVE_JSON_NAME: str = "comprehensive_results_output.json"
