"""Section 17: Cross-CSV delta analysis (compare two datasets / patches).

Standalone usage
----------------
::

    from analysis_sections.delta_analysis import run_delta_analysis

    run_delta_analysis(
        csv_file_a="patch_16.24.1_champStats.csv",
        csv_file_b="patch_16.25.0_champStats.csv",
        n_clusters=6,
    )
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, TYPE_CHECKING

import config as _config
from helpers import _banner, _ensure_output

if TYPE_CHECKING:
    from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer


def _run_delta_analysis_section(
    az_a: "MultiDimensionalAnalyzer",
    az_b: "MultiDimensionalAnalyzer",
    n_clusters: int,
    metric: str = "euclidean",
    top_n: int = 10,
    label_a: str = "Dataset A",
    label_b: str = "Dataset B",
    out_dir: str = "",
) -> Dict[str, Any]:
    """
    Section 17 — Cross-CSV Delta Analysis.

    Compares two ``MultiDimensionalAnalyzer`` instances (e.g. two different CSV
    patches/versions) and reports:
      * entities added / removed
      * which entities changed raw values most (top movers)
      * which entities changed clusters between the two versions
      * per-entity, per-feature breakdown for top movers

    Parameters
    ----------
    az_a       : first (baseline) analyzer, already loaded and normalised.
    az_b       : second (comparison) analyzer, already loaded and normalised.
    n_clusters : number of clusters to use when clustering both datasets.
    metric     : distance metric.
    top_n      : number of top movers / changed entities to report.
    label_a    : human-readable label for the baseline dataset.
    label_b    : human-readable label for the comparison dataset.
    out_dir    : output directory (used if a JSON export is desired later).

    Returns
    -------
    The raw delta dict returned by ``az_a.compare_csv_delta()``.
    """
    _banner("SECTION 17 — CROSS-CSV DELTA ANALYSIS")
    print(
        f"  Comparing '{label_a}'  →  '{label_b}'.\n"
        "  This section shows which entities changed clusters between the two\n"
        "  datasets, which features changed most, and which archetypes gained\n"
        "  or lost members.  All comparisons use raw (un-normalised) values\n"
        "  for feature deltas and normalised vectors for clustering.\n"
    )

    delta = az_a.compare_csv_delta(
        other=az_b,
        n_clusters=n_clusters,
        metric=metric,
        top_n=top_n,
    )

    az_a.print_csv_delta_report(
        delta=delta,
        top_n=top_n,
        label_a=label_a,
        label_b=label_b,
    )

    # ── Archetype gain / loss summary ─────────────────────────────────────────
    cluster_changes = delta.get("cluster_changes", {})
    if cluster_changes:
        print(f"\n  Archetype membership changes (entities that switched clusters):")
        # Count how many entities moved into / out of each cluster
        from collections import Counter
        gains: Counter = Counter()
        losses: Counter = Counter()
        for entity, (old_cid, new_cid) in cluster_changes.items():
            if old_cid is not None:
                losses[old_cid] += 1
            if new_cid is not None:
                gains[new_cid] += 1

        print(f"  {'Cluster ID':<14} {'Gained':>8} {'Lost':>8}")
        print(f"  {'─' * 14} {'─' * 8} {'─' * 8}")
        all_cids = sorted(set(list(gains.keys()) + list(losses.keys())))
        for cid in all_cids:
            print(f"  {str(cid):<14} {gains.get(cid, 0):>8} {losses.get(cid, 0):>8}")

    print()
    return delta


# ═══════════════════════════════════════════════════════════════════════════════
# STANDALONE PUBLIC API
# ═══════════════════════════════════════════════════════════════════════════════

def run_delta_analysis(
    csv_file_a: str,
    csv_file_b: str,
    n_clusters: int = 5,
    metric: str = "euclidean",
    norm_method: str = "minmax_positive",
    top_n: int = 10,
    label_a: str = "",
    label_b: str = "",
    category_definitions_a: Optional[Dict] = None,
    category_definitions_b: Optional[Dict] = None,
    out_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Standalone entry-point: load two CSV files and run the cross-dataset delta
    analysis without the full comprehensive pipeline.

    Parameters
    ----------
    csv_file_a             : baseline CSV filename inside the input directory.
    csv_file_b             : comparison CSV filename inside the input directory.
    n_clusters             : number of clusters to form in both datasets.
    metric                 : distance metric.
    norm_method            : normalisation method applied to both datasets.
    top_n                  : number of top movers / changed entities to report.
    label_a                : human-readable label for the baseline (defaults to
                             the filename stem of *csv_file_a*).
    label_b                : human-readable label for the comparison (defaults
                             to the filename stem of *csv_file_b*).
    category_definitions_a : optional category selector dict for dataset A.
    category_definitions_b : optional category selector dict for dataset B.
                             Defaults to *category_definitions_a* when ``None``.
    out_dir                : output directory (informational; not written to by
                             this function unless extended).

    Returns
    -------
    The raw delta dict returned by ``MultiDimensionalAnalyzer.compare_csv_delta()``.

    Examples
    --------
    ::

        from analysis_sections.delta_analysis import run_delta_analysis

        delta = run_delta_analysis(
            "patch_16.24.1_champStats.csv",
            "patch_16.25.0_champStats.csv",
            n_clusters=6,
        )
        print("Cluster changes:", delta["cluster_changes"])
    """
    from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer as _MDA

    _label_a = label_a or os.path.splitext(os.path.basename(csv_file_a))[0]
    _label_b = label_b or os.path.splitext(os.path.basename(csv_file_b))[0]
    _out_dir = out_dir or _config.get_output_dir(csv_file_a)

    az_a = _MDA(category_definitions_a)
    az_a.load_data_from_csv(csv_file_a)
    az_a.normalize_all_data(method=norm_method)

    az_b = _MDA(
        category_definitions_b if category_definitions_b is not None
        else category_definitions_a
    )
    az_b.load_data_from_csv(csv_file_b)
    az_b.normalize_all_data(method=norm_method)

    return _run_delta_analysis_section(
        az_a=az_a,
        az_b=az_b,
        n_clusters=n_clusters,
        metric=metric,
        top_n=top_n,
        label_a=_label_a,
        label_b=_label_b,
        out_dir=_out_dir,
    )
