"""
Section 20: Entity / Group / Cluster / Sub-cluster comparison toolset.

Provides a structured, report-style output of comparisons between individual
entities, manually specified groups, entire clusters, and sub-clusters.

Standalone usage
----------------
::

    from analysis_sections.cluster_comparison import run_cluster_comparison

    run_cluster_comparison(
        csv_file="champStats.csv",
        n_clusters=5,
        comparisons=[
            {"type": "entity_vs_entity", "a": "Trundle", "b": "Tryndamere"},
        ],
    )
"""

from __future__ import annotations

import numpy as np
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

from helpers import _banner, _sub_banner

if TYPE_CHECKING:
    from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _cluster_to_group(
    clusters: Dict[int, List[str]],
    cid: int,
) -> List[str]:
    """Return the member list for a given cluster id."""
    return clusters.get(cid, [])


def _all_cluster_pairs(
    clusters: Dict[int, List[str]],
) -> List[Tuple[int, int]]:
    """Return all ordered (i, j) pairs of distinct cluster ids."""
    ids = sorted(clusters.keys())
    return [(ids[i], ids[j]) for i in range(len(ids)) for j in range(i + 1, len(ids))]


# ─────────────────────────────────────────────────────────────────────────────
# Public section entry-point
# ─────────────────────────────────────────────────────────────────────────────

def _run_comparison_toolset(
    az: "MultiDimensionalAnalyzer",
    clusters: Dict[int, List[str]],
    id_to_name: Optional[Dict[int, str]] = None,
    metric: str = "euclidean",
    comparisons: Optional[List[Dict[str, Any]]] = None,
    auto_compare_clusters: bool = True,
    top_n: int = 5,
) -> None:
    """
    Section 20 — Entity / Group / Cluster / Sub-cluster Comparison Toolset.

    Parameters
    ----------
    az                    : loaded + normalised MultiDimensionalAnalyzer.
    clusters              : cluster assignments {cluster_id: [entity_names]}.
    id_to_name            : optional {cluster_id: name} mapping.
    metric                : distance metric for all comparisons.
    comparisons           : list of explicit comparison requests.
                            Each entry is a dict with a ``'type'`` key:
                            ``'entity_vs_entity'`` → {type, a, b}
                            ``'entity_vs_group'``  → {type, entity, group}
                            ``'entity_vs_cluster'``→ {type, entity, cluster_id}
                            ``'group_vs_group'``   → {type, group_a, group_b}
                            ``'cluster_vs_cluster'``→ {type, cluster_id_a, cluster_id_b}
    auto_compare_clusters : when True, automatically compare every pair of
                            clusters — a quick centroid-vs-centroid overview.
    top_n                 : number of features to highlight per comparison.
    """
    _banner("SECTION 20 — ENTITY / GROUP / CLUSTER COMPARISON TOOLSET")
    print(
        "  This section runs structured comparisons between entities, manually\n"
        "  defined groups, and statistical / rule-based clusters.  Each comparison\n"
        "  highlights the most differing and most similar features and reports a\n"
        f"  per-category breakdown where available.  Metric: {metric}.\n"
    )

    name_of = lambda cid: (id_to_name or {}).get(cid, f"Cluster {cid}")

    # ── Auto cluster-vs-cluster overview ─────────────────────────────────────
    if auto_compare_clusters and len(clusters) >= 2:
        _sub_banner("Automatic cluster-vs-cluster centroid overview")
        pairs = _all_cluster_pairs(clusters)
        for cid_a, cid_b in pairs:
            group_a = _cluster_to_group(clusters, cid_a)
            group_b = _cluster_to_group(clusters, cid_b)
            if not group_a or not group_b:
                continue
            print(f"\n  ── {name_of(cid_a)}  vs  {name_of(cid_b)} ──")
            try:
                az.compare_group_to_group(
                    group_a=group_a,
                    group_b=group_b,
                    top_n_features=top_n,
                    metric=metric,
                )
            except Exception as exc:
                print(f"  ⚠ Comparison failed: {exc}")

    # ── Explicit user-defined comparisons ────────────────────────────────────
    if comparisons:
        _sub_banner("User-defined comparisons")
        for i, comp in enumerate(comparisons, start=1):
            comp_type = comp.get("type", "").strip().lower()
            print(f"\n  [{i}] type={comp_type}")

            try:
                if comp_type == "entity_vs_entity":
                    az.compare_entities(
                        a=comp["a"],
                        b=comp["b"],
                        top_n_features=top_n,
                        metric=metric,
                    )

                elif comp_type == "entity_vs_group":
                    az.compare_entity_to_group(
                        entity_name=comp["entity"],
                        group=comp["group"],
                        top_n_features=top_n,
                        metric=metric,
                    )

                elif comp_type == "entity_vs_cluster":
                    cid = comp["cluster_id"]
                    group = _cluster_to_group(clusters, cid)
                    if not group:
                        print(f"  ⚠ Cluster {cid} is empty.")
                        continue
                    print(f"  Entity '{comp['entity']}' vs cluster {name_of(cid)}")
                    az.compare_entity_to_group(
                        entity_name=comp["entity"],
                        group=group,
                        top_n_features=top_n,
                        metric=metric,
                    )

                elif comp_type == "group_vs_group":
                    az.compare_group_to_group(
                        group_a=comp["group_a"],
                        group_b=comp["group_b"],
                        top_n_features=top_n,
                        metric=metric,
                    )

                elif comp_type == "cluster_vs_cluster":
                    cid_a = comp["cluster_id_a"]
                    cid_b = comp["cluster_id_b"]
                    group_a = _cluster_to_group(clusters, cid_a)
                    group_b = _cluster_to_group(clusters, cid_b)
                    if not group_a or not group_b:
                        print(f"  ⚠ One or both clusters are empty.")
                        continue
                    print(f"  {name_of(cid_a)}  vs  {name_of(cid_b)}")
                    az.compare_group_to_group(
                        group_a=group_a,
                        group_b=group_b,
                        top_n_features=top_n,
                        metric=metric,
                    )

                else:
                    print(f"  ⚠ Unknown comparison type '{comp_type}'.  "
                          "Supported: entity_vs_entity, entity_vs_group, "
                          "entity_vs_cluster, group_vs_group, cluster_vs_cluster.")

            except (KeyError, ValueError) as exc:
                print(f"  ⚠ Comparison [{i}] failed: {exc}")

    print()


# ═══════════════════════════════════════════════════════════════════════════════
# STANDALONE PUBLIC API
# ═══════════════════════════════════════════════════════════════════════════════

def run_cluster_comparison(
    csv_file: Optional[str] = None,
    n_clusters: int = 5,
    metric: str = "euclidean",
    norm_method: str = "minmax_positive",
    category_definitions: Optional[Dict[str, Any]] = None,
    id_to_name: Optional[Dict[int, str]] = None,
    comparisons: Optional[List[Dict[str, Any]]] = None,
    auto_compare_clusters: bool = True,
    top_n: int = 5,
    az: Optional["MultiDimensionalAnalyzer"] = None,
    clusters: Optional[Dict[int, List[str]]] = None,
) -> None:
    """
    Standalone entry-point: load a CSV (or reuse an existing analyzer + clusters)
    and run the comparison toolset without the full comprehensive pipeline.

    Parameters
    ----------
    csv_file             : CSV filename inside the input directory.  Required
                           when *az* is not provided.
    n_clusters           : number of clusters to form (ignored when *clusters*
                           is supplied).
    metric               : distance metric for both clustering and comparisons.
    norm_method          : normalisation method (ignored when *az* is given).
    category_definitions : optional category selector dict (ignored when *az*
                           is given).
    id_to_name           : optional ``{cluster_id: name}`` mapping.
    comparisons          : list of explicit comparison request dicts.
                           Each dict needs a ``'type'`` key — supported values:
                           ``'entity_vs_entity'``, ``'entity_vs_group'``,
                           ``'entity_vs_cluster'``, ``'group_vs_group'``,
                           ``'cluster_vs_cluster'``.
    auto_compare_clusters: when ``True`` (default), automatically compare every
                           pair of clusters centroid-to-centroid.
    top_n                : number of features to highlight per comparison.
    az                   : pre-built, pre-loaded analyzer (skips loading).
    clusters             : pre-computed cluster dict (skips clustering).

    Examples
    --------
    ::

        from analysis_sections.cluster_comparison import run_cluster_comparison

        # Fully automatic — load, cluster, compare all cluster pairs
        run_cluster_comparison("champStats.csv", n_clusters=6)

        # With explicit comparisons
        run_cluster_comparison(
            csv_file="champStats.csv",
            n_clusters=6,
            comparisons=[
                {"type": "entity_vs_entity", "a": "Trundle", "b": "Tryndamere"},
                {"type": "entity_vs_cluster", "entity": "Zed", "cluster_id": 2},
            ],
        )

        # Reuse an already-loaded analyzer
        run_cluster_comparison(az=my_az, clusters=my_clusters, auto_compare_clusters=False,
                               comparisons=[{"type": "group_vs_group",
                                             "group_a": ["Leona", "Thresh"],
                                             "group_b": ["Zed", "Talon"]}])
    """
    from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer as _MDA

    if az is None:
        if csv_file is None:
            raise ValueError("Either 'csv_file' or 'az' must be provided.")
        az = _MDA(category_definitions)
        az.load_data_from_csv(csv_file)
        az.normalize_all_data(method=norm_method)

    if clusters is None:
        _clusters, _, _ = az.cluster_full_vectors(n_clusters=n_clusters, metric=metric)
        clusters = _clusters

    _run_comparison_toolset(
        az=az,
        clusters=clusters,
        id_to_name=id_to_name,
        metric=metric,
        comparisons=comparisons,
        auto_compare_clusters=auto_compare_clusters,
        top_n=top_n,
    )
