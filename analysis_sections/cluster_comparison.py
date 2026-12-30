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

def _resolve_comparison_features(
    az: "MultiDimensionalAnalyzer",
    comparison_features: Optional[List[str]] = None,
    comparison_top_n_features: Optional[int] = None,
) -> Optional[List[str]]:
    """
    Resolve which features to compare.

    If *comparison_features* is a non-empty list, those exact features are used.
    If *comparison_top_n_features* is set (and comparison_features is None/empty),
    the N most variable features (by std across the whole dataset) are selected.
    If neither is set, None is returned (use the compare_* method's own default).
    """
    if comparison_features:
        return list(comparison_features)
    if comparison_top_n_features and comparison_top_n_features > 0:
        import numpy as _np
        headers = az.headers
        # Compute std of each feature across all normalised vectors
        all_vecs = list(az.normalized_data.values())
        if not all_vecs:
            return None
        mat = _np.array(all_vecs, dtype=float)
        stds = _np.std(mat, axis=0)
        # Sort features by descending std
        sorted_indices = list(_np.argsort(stds)[::-1])
        selected = [headers[i] for i in sorted_indices[:comparison_top_n_features]
                    if i < len(headers)]
        return selected if selected else None
    return None


def _run_comparison_toolset(
    az: "MultiDimensionalAnalyzer",
    clusters: Dict[int, List[str]],
    id_to_name: Optional[Dict[int, str]] = None,
    metric: str = "euclidean",
    comparisons: Optional[List[Dict[str, Any]]] = None,
    auto_compare_clusters: bool = True,
    top_n: int = 5,
    subcluster_tree: Optional[Dict[int, Any]] = None,
    comparison_features: Optional[List[str]] = None,
    comparison_top_n_features: Optional[int] = None,
) -> None:
    """
    Section 20 — Entity / Group / Cluster / Sub-cluster Comparison Toolset.

    Parameters
    ----------
    az                        : loaded + normalised MultiDimensionalAnalyzer.
    clusters                  : cluster assignments {cluster_id: [entity_names]}.
    id_to_name                : optional {cluster_id: name} mapping.
    metric                    : distance metric for all comparisons.
    comparisons               : list of explicit comparison requests.
                                Each entry is a dict with a ``'type'`` key:
                                ``'entity_vs_entity'``    → {type, a, b}
                                ``'entity_vs_group'``     → {type, entity, group}
                                ``'entity_vs_cluster'``   → {type, entity, cluster_id}
                                ``'group_vs_group'``      → {type, group_a, group_b}
                                ``'cluster_vs_cluster'``  → {type, cluster_id_a, cluster_id_b}
                                ``'subcluster_vs_subcluster'`` →
                                    {type, parent_cluster_id_a, subcluster_id_a,
                                           parent_cluster_id_b, subcluster_id_b}
    auto_compare_clusters     : when True, automatically compare every pair of
                                clusters AND every pair of sub-clusters within
                                the same parent cluster.
    top_n                     : number of features to highlight per comparison
                                (used only when comparison_features and
                                comparison_top_n_features are both unset).
    subcluster_tree           : sub-cluster tree returned by the rule/statistical
                                sub-clustering step.  Required for sub-cluster
                                comparisons.
    comparison_features       : explicit ordered list of feature names to include
                                in every comparison.  When set, overrides top_n
                                and comparison_top_n_features.
    comparison_top_n_features : when set and comparison_features is unset, select
                                the N most variable features (by std across the
                                whole dataset) for every comparison.
    """
    _banner("SECTION 20 — ENTITY / GROUP / CLUSTER COMPARISON TOOLSET")
    print(
        "  This section runs structured comparisons between entities, manually\n"
        "  defined groups, and statistical / rule-based clusters.  Each comparison\n"
        "  highlights the most differing and most similar features and reports a\n"
        f"  per-category breakdown where available.  Metric: {metric}.\n"
    )

    name_of = lambda cid: (id_to_name or {}).get(cid, f"Cluster {cid}")

    # Resolve feature selection for comparisons
    resolved_features = _resolve_comparison_features(
        az, comparison_features, comparison_top_n_features
    )
    # Determine effective top_n for the compare_* methods
    effective_top_n = len(resolved_features) if resolved_features else top_n

    def _do_compare(group_a: List[str], group_b: List[str]) -> None:
        """Run compare_group_to_group with the resolved feature set."""
        try:
            if resolved_features:
                az.compare_group_to_group(
                    group_a=group_a,
                    group_b=group_b,
                    top_n_features=effective_top_n,
                    metric=metric,
                    feature_subset=resolved_features,
                )
            else:
                az.compare_group_to_group(
                    group_a=group_a,
                    group_b=group_b,
                    top_n_features=effective_top_n,
                    metric=metric,
                )
        except TypeError:
            # Fallback: compare_group_to_group may not support feature_subset
            az.compare_group_to_group(
                group_a=group_a,
                group_b=group_b,
                top_n_features=effective_top_n,
                metric=metric,
            )

    # Feature selection note
    if resolved_features:
        note = (f"  Features compared ({len(resolved_features)}): "
                + ", ".join(resolved_features) + "\n")
    elif comparison_top_n_features:
        note = f"  Comparing top {comparison_top_n_features} most variable features.\n"
    else:
        note = f"  Comparing top {top_n} most differing features per comparison.\n"
    print(note)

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
                _do_compare(group_a, group_b)
            except Exception as exc:
                print(f"  ⚠ Comparison failed: {exc}")

    # ── Auto sub-cluster-vs-sub-cluster overview ──────────────────────────────
    if auto_compare_clusters and subcluster_tree:
        # Collect all named sub-clusters grouped by their parent
        sub_groups: Dict[str, Dict[str, List[str]]] = {}  # parent_name → {sc_name: members}
        for cid in sorted(clusters.keys()):
            cluster_name = name_of(cid)
            node = subcluster_tree.get(cid, {})
            sub_nodes = node.get("subclusters", {})
            if not sub_nodes:
                continue
            sc_map: Dict[str, List[str]] = {}
            for sid, snode in sub_nodes.items():
                sc_members = snode.get("members", [])
                if not sc_members:
                    continue
                # Use stored name if available, otherwise fall back to numeric id
                sc_name  = snode.get("name") or f"Sub-cluster {sid}"
                sc_label = f"{cluster_name} / {sc_name}"
                sc_map[sc_label] = sc_members
            if sc_map:
                sub_groups[cluster_name] = sc_map

        if sub_groups:
            _sub_banner("Automatic sub-cluster-vs-sub-cluster centroid overview")
            for parent_name, sc_map in sub_groups.items():
                sc_names = list(sc_map.keys())
                if len(sc_names) < 2:
                    continue
                print(f"\n  ── Sub-clusters within '{parent_name}' ──")
                for i in range(len(sc_names)):
                    for j in range(i + 1, len(sc_names)):
                        sc_a = sc_names[i]
                        sc_b = sc_names[j]
                        g_a = sc_map[sc_a]
                        g_b = sc_map[sc_b]
                        if not g_a or not g_b:
                            continue
                        print(f"\n    ── {sc_a}  vs  {sc_b} ──")
                        try:
                            _do_compare(g_a, g_b)
                        except Exception as exc:
                            print(f"    ⚠ Comparison failed: {exc}")

    # ── Explicit user-defined comparisons ────────────────────────────────────
    if comparisons:
        _sub_banner("User-defined comparisons")
        for i, comp in enumerate(comparisons, start=1):
            comp_type = comp.get("type", "").strip().lower()
            # Per-comparison feature overrides
            comp_features = comp.get("features", None)
            comp_top_n = comp.get("top_n_features", None)
            comp_resolved = _resolve_comparison_features(az, comp_features, comp_top_n)
            comp_eff_top_n = len(comp_resolved) if comp_resolved else effective_top_n
            print(f"\n  [{i}] type={comp_type}")

            def _do_comp(ga: List[str], gb: List[str]) -> None:
                try:
                    if comp_resolved:
                        az.compare_group_to_group(
                            group_a=ga, group_b=gb,
                            top_n_features=comp_eff_top_n,
                            metric=metric,
                            feature_subset=comp_resolved,
                        )
                    else:
                        az.compare_group_to_group(
                            group_a=ga, group_b=gb,
                            top_n_features=comp_eff_top_n,
                            metric=metric,
                        )
                except TypeError:
                    az.compare_group_to_group(
                        group_a=ga, group_b=gb,
                        top_n_features=comp_eff_top_n,
                        metric=metric,
                    )

            try:
                if comp_type == "entity_vs_entity":
                    try:
                        az.compare_entities(
                            a=comp["a"],
                            b=comp["b"],
                            top_n_features=comp_eff_top_n,
                            metric=metric,
                        )
                    except TypeError:
                        az.compare_entities(
                            a=comp["a"],
                            b=comp["b"],
                            top_n_features=comp_eff_top_n,
                            metric=metric,
                        )

                elif comp_type == "entity_vs_group":
                    try:
                        az.compare_entity_to_group(
                            entity_name=comp["entity"],
                            group=comp["group"],
                            top_n_features=comp_eff_top_n,
                            metric=metric,
                        )
                    except TypeError:
                        az.compare_entity_to_group(
                            entity_name=comp["entity"],
                            group=comp["group"],
                            top_n_features=comp_eff_top_n,
                            metric=metric,
                        )

                elif comp_type == "entity_vs_cluster":
                    cid = comp["cluster_id"]
                    group = _cluster_to_group(clusters, cid)
                    if not group:
                        print(f"  ⚠ Cluster {cid} is empty.")
                        continue
                    print(f"  Entity '{comp['entity']}' vs cluster {name_of(cid)}")
                    try:
                        az.compare_entity_to_group(
                            entity_name=comp["entity"],
                            group=group,
                            top_n_features=comp_eff_top_n,
                            metric=metric,
                        )
                    except TypeError:
                        az.compare_entity_to_group(
                            entity_name=comp["entity"],
                            group=group,
                            top_n_features=comp_eff_top_n,
                            metric=metric,
                        )

                elif comp_type == "group_vs_group":
                    _do_comp(comp["group_a"], comp["group_b"])

                elif comp_type == "cluster_vs_cluster":
                    cid_a = comp["cluster_id_a"]
                    cid_b = comp["cluster_id_b"]
                    group_a = _cluster_to_group(clusters, cid_a)
                    group_b = _cluster_to_group(clusters, cid_b)
                    if not group_a or not group_b:
                        print(f"  ⚠ One or both clusters are empty.")
                        continue
                    print(f"  {name_of(cid_a)}  vs  {name_of(cid_b)}")
                    _do_comp(group_a, group_b)

                elif comp_type == "subcluster_vs_subcluster":
                    # {type, parent_cluster_id_a, subcluster_id_a,
                    #        parent_cluster_id_b, subcluster_id_b}
                    if not subcluster_tree:
                        print("  ⚠ subcluster_tree is not available for sub-cluster comparisons.")
                        continue
                    pc_a = comp["parent_cluster_id_a"]
                    sc_a = comp["subcluster_id_a"]
                    pc_b = comp["parent_cluster_id_b"]
                    sc_b = comp["subcluster_id_b"]
                    node_a = subcluster_tree.get(pc_a, {}).get("subclusters", {}).get(sc_a, {})
                    node_b = subcluster_tree.get(pc_b, {}).get("subclusters", {}).get(sc_b, {})
                    ga = node_a.get("members", [])
                    gb = node_b.get("members", [])
                    if not ga or not gb:
                        print(f"  ⚠ One or both sub-clusters are empty.")
                        continue
                    label_a = f"{name_of(pc_a)}/Sub-cluster {sc_a}"
                    label_b = f"{name_of(pc_b)}/Sub-cluster {sc_b}"
                    print(f"  {label_a}  vs  {label_b}")
                    _do_comp(ga, gb)

                else:
                    print(f"  ⚠ Unknown comparison type '{comp_type}'.  "
                          "Supported: entity_vs_entity, entity_vs_group, "
                          "entity_vs_cluster, group_vs_group, cluster_vs_cluster, "
                          "subcluster_vs_subcluster.")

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
    subcluster_tree: Optional[Dict[int, Any]] = None,
    comparison_features: Optional[List[str]] = None,
    comparison_top_n_features: Optional[int] = None,
) -> None:
    """
    Standalone entry-point: load a CSV (or reuse an existing analyzer + clusters)
    and run the comparison toolset without the full comprehensive pipeline.

    Parameters
    ----------
    csv_file                  : CSV filename inside the input directory.  Required
                                when *az* is not provided.
    n_clusters                : number of clusters to form (ignored when *clusters*
                                is supplied).
    metric                    : distance metric for both clustering and comparisons.
    norm_method               : normalisation method (ignored when *az* is given).
    category_definitions      : optional category selector dict (ignored when *az*
                                is given).
    id_to_name                : optional ``{cluster_id: name}`` mapping.
    comparisons               : list of explicit comparison request dicts.
                                Each dict needs a ``'type'`` key — supported values:
                                ``'entity_vs_entity'``, ``'entity_vs_group'``,
                                ``'entity_vs_cluster'``, ``'group_vs_group'``,
                                ``'cluster_vs_cluster'``,
                                ``'subcluster_vs_subcluster'``.
    auto_compare_clusters     : when ``True`` (default), automatically compare every
                                pair of clusters centroid-to-centroid, plus every
                                pair of sub-clusters within the same parent cluster.
    top_n                     : number of features to highlight per comparison (used
                                when comparison_features and comparison_top_n_features
                                are both unset).
    az                        : pre-built, pre-loaded analyzer (skips loading).
    clusters                  : pre-computed cluster dict (skips clustering).
    subcluster_tree           : optional sub-cluster tree for sub-cluster comparisons.
    comparison_features       : explicit ordered list of feature names to include in
                                every comparison.  Overrides top_n and
                                comparison_top_n_features.
    comparison_top_n_features : when set and comparison_features is unset, select the
                                N most variable features (by std) for every comparison.

    Examples
    --------
    ::

        from analysis_sections.cluster_comparison import run_cluster_comparison

        # Fully automatic — load, cluster, compare all cluster pairs
        run_cluster_comparison("champStats.csv", n_clusters=6)

        # With explicit comparisons and feature selection
        run_cluster_comparison(
            csv_file="champStats.csv",
            n_clusters=6,
            comparison_top_n_features=5,
            comparisons=[
                {"type": "entity_vs_entity", "a": "Trundle", "b": "Tryndamere"},
                {"type": "entity_vs_cluster", "entity": "Zed", "cluster_id": 2},
                {"type": "subcluster_vs_subcluster",
                 "parent_cluster_id_a": 1, "subcluster_id_a": 1,
                 "parent_cluster_id_b": 1, "subcluster_id_b": 2},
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
        subcluster_tree=subcluster_tree,
        comparison_features=comparison_features,
        comparison_top_n_features=comparison_top_n_features,
    )
