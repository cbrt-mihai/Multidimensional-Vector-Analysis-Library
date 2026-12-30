"""Section 10: runs all the heatmaps."""

from typing import Dict, List, Optional
from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer
from default_configuration_comprehensive import _DEFAULT_N_PAIRS, _DEFAULT_HEATMAP_ENTITIES
from helpers import _banner, _ensure_output
from .heatmaps_overview import (
    _overview_heatmaps,
    _similarity_heatmap,
    _subcluster_membership_heatmap,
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
                        datasets: Optional[List[MultiDimensionalAnalyzer]] = None,
                        subcluster_tree: Optional[Dict] = None) -> None:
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
    subcluster_tree : dict, optional
        Nested sub-cluster dict returned by ``cluster_with_subclusters()`` or
        ``_build_rule_subcluster_tree()``.  When provided, heatmaps sorted by
        sub-cluster (and cluster+sub-cluster) are also generated.
    """
    # Build the effective list of datasets to iterate over for raw heatmaps.
    # Always include the primary analyzer; additional ones extend the list.
    _datasets: List[MultiDimensionalAnalyzer] = datasets if datasets is not None else [az]
    if az not in _datasets:
        _datasets = [az] + list(_datasets)

    # Build a cluster_name_map {cid: name} from the subcluster_tree when names
    # are available (e.g. rule-based classification stores them as node['name']).
    cluster_name_map: Dict[int, str] = {}
    if subcluster_tree:
        for cid, node in subcluster_tree.items():
            name = node.get("name", "")
            if name:
                cluster_name_map[cid] = name

    _banner("SECTION 10 — GENERATING HEATMAPS")
    _ensure_output(out_dir)

    _overview_heatmaps(az, clusters, out_dir, _datasets, cluster_name_map=cluster_name_map)

    n_pairs          = getattr(_generate_heatmaps, '_n_pairs',          _DEFAULT_N_PAIRS)
    pinned_entities  = getattr(_generate_heatmaps, '_heatmap_entities', _DEFAULT_HEATMAP_ENTITIES)
    _similarity_heatmap(az, out_dir, n_pairs, pinned_entities)

    _centroid_heatmaps(az, clusters, out_dir, _datasets, cluster_name_map=cluster_name_map)
    _category_clustering_heatmaps(az, category_clusters, out_dir, cluster_name_map=cluster_name_map)
    category_clusters_map = getattr(_generate_heatmaps, '_category_clusters', {})
    _category_membership_heatmaps(az, category_clusters_map, out_dir)
    _raw_category_membership_heatmaps(clusters, out_dir, _datasets)
    _category_detail_heatmaps(az, clusters, out_dir, _datasets)

    # ── Sub-cluster membership heatmaps (sub-clusters only + clusters+sub-clusters)
    _subcluster_membership_heatmap(az, subcluster_tree, out_dir, clusters)
