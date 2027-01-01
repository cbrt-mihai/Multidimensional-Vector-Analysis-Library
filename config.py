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

# Sub-folder (inside the run output directory) where individual section files
# are written.  Each enabled section produces one file, e.g.
# ``sections/section_01_raw_data.txt``.
# Set to an empty string to write section files directly into the output dir.
SECTIONS_DIR_NAME: str = "sections"

# Filename for the JSON results file produced by the comprehensive analysis.
COMPREHENSIVE_JSON_NAME: str = "comprehensive_results_output.json"

# Sub-directory (inside the run's output folder) where individual section files
# are written.  Set to "" to write them directly into the output root.
SECTIONS_OUTPUT_SUBDIR: str = "sections"

# Mapping of section number → filename for individual section report files.
# Sections not listed here will not get their own file (plots-only sections
# such as 10, 11, 15 are excluded by default).
SECTION_FILE_NAMES: dict = {
    1:  "section_01_raw_data.txt",
    2:  "section_02_feature_summary.txt",
    3:  "section_03_global_statistics.txt",
    4:  "section_04_pairwise_similarity.txt",
    5:  "section_05_cluster_profiles.txt",
    6:  "section_06_category_clusters.txt",
    7:  "section_07_subcluster_hierarchy.txt",
    8:  "section_08_cross_category_patterns.txt",
    9:  "section_09_feature_importance.txt",
    12: "section_12_explanations.txt",
    13: "section_13_rule_classification.txt",
    14: "section_14_entity_query.txt",
    16: "section_16_bootstrap_stability.txt",
    17: "section_17_delta_analysis.txt",
    18: "section_18_archetype_fit.txt",
    20: "section_20_comparison_toolset.txt",
}

# ── Section toggles ───────────────────────────────────────────────────────────

# Set any section to False to skip it entirely.  Useful for large datasets where
# some sections are slow (Section 10 heatmaps) or noisy (Section 1 raw dump).
#
# Section numbers:
#   1  – Raw data dump
#   2  – Formatted summary table
#   3  – Global statistics
#   4  – Pairwise similarity
#   5  – Cluster profiles
#   6  – Per-category clustering
#   7  – Sub-cluster analysis
#   8  – Cross-category patterns
#   9  – Feature importance
#  10  – Heatmaps
#  11  – Dendrograms
#  12  – Auto-generated explanations
#  13  – Rule-based classification (skipped automatically when no rules given)
#  14  – Entity query / filter results
#  15  – Radar / spider charts per cluster
#  16  – Cluster stability bootstrap report
#  17  – Cross-CSV delta analysis
#  18  – Archetype fit scores (per-entity distance to every cluster centroid)
#  19  – Per-entity classification CSV export
#  20  – Entity / Group / Cluster comparison toolset
SECTIONS_ENABLED: dict = {
    1:  True,
    2:  True,
    3:  True,
    4:  True,
    5:  True,
    6:  True,
    7:  True,
    8:  True,
    9:  True,
    10: True,
    11: True,
    12: True,
    13: True,
    14: True,
    15: True,
    16: True,
    17: True,
    18: True,
    19: True,
    20: True,
}

# ── Bootstrap stability defaults ──────────────────────────────────────────────

# Number of bootstrap subsampling iterations for Section 16.
BOOTSTRAP_N_ITERATIONS: int = 100

# Fraction of entities to include in each bootstrap subsample.
BOOTSTRAP_SUBSAMPLE_FRACTION: float = 0.80

# Number of top/bottom entities and pairs shown in the stability report (Section 16).
STABILITY_REPORT_TOP_N: int = 10

# ── Radar chart defaults ──────────────────────────────────────────────────────

# Maximum number of features (axes) to show on a single radar chart.
# If the dataset has more features the top-N most variable ones are selected.
RADAR_MAX_AXES: int = 12

# ── Archetype fit score defaults ──────────────────────────────────────────────

# Number of top cluster fits to show per entity in Section 18.
ARCHETYPE_FIT_TOP_N: int = 5

# Number of top sub-cluster fits to show per entity in Section 18 sub-cluster analysis.
ARCHETYPE_FIT_SUB_TOP_N: int = 5

# ── Classification CSV export defaults ───────────────────────────────────────

# Filename for the per-entity classification CSV produced by Section 19.
CLASSIFICATION_CSV_NAME: str = "entity_classification.csv"

# ── RuleBasedClassifier report defaults ──────────────────────────────────────

# Section 16 (Bootstrap Stability): number of top co-clustering pairs to display
# in the stability report.  Increase for a broader view of stable / unstable pairs;
# decrease for a tighter summary.
BOOTSTRAP_TOP_N: int = 15

# Section 2 (Cluster Summary): number of member names to preview per sub-cluster row.
# Entities beyond this count are shown as "+N more".
REPORT_SUMMARY_PREVIEW_N: int = 8

# Section 6 (Borderline & Overlap): number of entities to show in the borderline table.
# Entities are ranked by the smallest gap between their best and 2nd-best sub-cluster scores.
REPORT_BORDERLINE_TOP_N: int = 15

# Section 6 (Borderline & Overlap): number of *extra* sub-cluster columns to show per row,
# beyond the assigned (best-scoring) sub-cluster.
# 1 = show assigned + 2nd-best; 2 = additionally show 3rd-best; etc.
REPORT_BORDERLINE_EXTRA_SUBCLUSTERS: int = 2

# ── Section 20 — Comparison toolset defaults ─────────────────────────────────

# When True, Section 20 automatically compares every pair of sub-clusters that
# share the same parent cluster (in addition to the top-level cluster pairs).
COMPARISON_AUTO_SUBCLUSTERS: bool = True

# Explicit list of feature names to use in every Section 20 comparison.
# When set, this overrides COMPARISON_TOP_N_FEATURES and the per-comparison top_n.
# Set to [] or None to disable.
#   Example: ["HP", "Armor", "AttackDamage"]
COMPARISON_FEATURES: list | None = None

# Number of most-variable features to select automatically for every Section 20
# comparison.  Only used when COMPARISON_FEATURES is empty / None.
# Set to None to fall back to the per-comparison top_n heuristic (default 5).
#   Example: 8  → pick the 8 features with the highest std across the dataset
COMPARISON_TOP_N_FEATURES: int | None = None
