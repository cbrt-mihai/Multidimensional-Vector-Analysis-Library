"""Section 10: runs all the heatmaps."""

from typing import Dict, List, Optional
from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer
from default_configuration_comprehensive import _DEFAULT_N_PAIRS, _DEFAULT_HEATMAP_ENTITIES
from helpers import _banner, _ensure_output
from .heatmaps_overview import (
    _overview_heatmaps,
    _similarity_heatmap,
)
from .heatmaps_category import (
    _centroid_heatmaps,
    _category_clustering_heatmaps,
)
from .heatmaps_category_membership import (
    _category_membership_heatmaps,
    _raw_category_membership_heatmaps,
)
from .heatmaps_category_detail import _category_detail_heatmaps


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 10 — HEATMAPS
# ═══════════════════════════════════════════════════════════════════════════════

def _generate_heatmaps(az: MultiDimensionalAnalyzer,
                        clusters: Dict[int, List[str]],
                        category_clusters: Optional[Dict[str, Dict[int, List[str]]]] = None,
                        out_dir: str = "",
                        datasets: Optional[List[MultiDimensionalAnalyzer]] = None) -> None:
    """
    Generate all heatmaps for the given analyzer.

    Parameters
    ----------
    az : MultiDimensionalAnalyzer
        Primary analyzer instance (normalized data used for most plots).
    clusters : dict
        Full cluster assignments from comprehensive_analysis().
    category_clusters : dict, optional
        Per-category cluster assignments.
    out_dir : str
        Output directory for saved PNG files.
    datasets : list of MultiDimensionalAnalyzer, optional
        Additional analyzer instances to include in multi-dataset heatmaps.
        When provided, raw-value heatmaps are generated for each dataset in
        addition to the primary normalized plots.  Defaults to ``[az]``.
    """
    # Build the effective list of datasets to iterate over for raw heatmaps.
    # Always include the primary analyzer; additional ones extend the list.
    _datasets: List[MultiDimensionalAnalyzer] = datasets if datasets is not None else [az]
    if az not in _datasets:
        _datasets = [az] + list(_datasets)

    _banner("SECTION 10 — GENERATING HEATMAPS")
    _ensure_output(out_dir)

    _overview_heatmaps(az, clusters, out_dir, _datasets)

    n_pairs          = getattr(_generate_heatmaps, '_n_pairs',          _DEFAULT_N_PAIRS)
    pinned_entities  = getattr(_generate_heatmaps, '_heatmap_entities', _DEFAULT_HEATMAP_ENTITIES)
    _similarity_heatmap(az, out_dir, n_pairs, pinned_entities)

    _centroid_heatmaps(az, clusters, out_dir, _datasets)
    _category_clustering_heatmaps(az, category_clusters, out_dir)
    category_clusters_map = getattr(_generate_heatmaps, '_category_clusters', {})
    _category_membership_heatmaps(az, category_clusters_map, out_dir)
    _raw_category_membership_heatmaps(clusters, out_dir, _datasets)
    _category_detail_heatmaps(az, clusters, out_dir, _datasets)
