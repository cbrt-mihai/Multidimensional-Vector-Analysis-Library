"""Section 15: Radar / spider charts — one polygon per cluster centroid.

Standalone usage
----------------
::

    from analysis_sections.radar_charts import run_radar_charts

    run_radar_charts(
        csv_file="patch_16.25.0_champStats.csv",
        n_clusters=5,
        out_dir="output/my_run",
    )
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, TYPE_CHECKING

import config as _config
from helpers import _banner, _ensure_output

if TYPE_CHECKING:
    from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer


def _select_axes(az: "MultiDimensionalAnalyzer", max_axes: int) -> List[int]:
    """
    Choose up to *max_axes* feature indices to display on the radar chart.

    Selection strategy: pick the features with the highest standard deviation
    across the **normalised** dataset — these are the most discriminating axes.
    If the dataset has <= max_axes features, all features are used.
    """
    vectors = np.array(list(az.normalized_data.values()))
    stds = np.std(vectors, axis=0)
    if len(stds) <= max_axes:
        return list(range(len(stds)))
    return list(np.argsort(stds)[::-1][:max_axes])


def _make_radar_chart(
    az: "MultiDimensionalAnalyzer",
    clusters: Dict[int, List[str]],
    out_dir: str,
    id_to_name: Optional[Dict[int, str]] = None,
    max_axes: int = 12,
    filename_prefix: str = "radar_clusters",
) -> None:
    """
    Generate a radar / spider chart where each polygon represents the average
    normalised profile of one cluster.

    The chart uses matplotlib's polar projection.  Filled, semi-transparent
    polygons are drawn for each cluster so overlapping shapes remain readable.

    Parameters
    ----------
    az            : loaded + normalised MultiDimensionalAnalyzer instance.
    clusters      : cluster assignments {cluster_id: [entity_names]}.
    out_dir       : directory to write the PNG into.
    id_to_name    : optional mapping cluster_id → human-readable name.
    max_axes      : cap on the number of radar axes (most variable features chosen).
    filename_prefix : base name for the saved PNG.
    """
    if not az.normalized_data:
        print("  ⚠ Radar chart skipped — no normalised data available.")
        return

    _ensure_output(out_dir)
    radar_dir = os.path.join(out_dir, "radar_charts")
    os.makedirs(radar_dir, exist_ok=True)

    axis_indices = _select_axes(az, max_axes)
    labels = [az.headers[i] for i in axis_indices]
    N = len(labels)

    if N < 2:
        print("  ⚠ Radar chart skipped — need at least 2 feature axes.")
        return
    # Radar charts need ≥ 3 axes; pad a 2-axis set by repeating the first axis.
    if N == 2:
        axis_indices = axis_indices + [axis_indices[0]]
        labels = labels + [labels[0]]
        N = 3

    # Angles for each axis (evenly spaced, closed loop)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    # ── Compute per-cluster centroids (normalised, projected onto chosen axes) ─
    # Normalise centroid values to [0, 1] range for radar readability.
    all_vecs = np.array(list(az.normalized_data.values()))
    global_min = all_vecs[:, axis_indices].min(axis=0)
    global_max = all_vecs[:, axis_indices].max(axis=0)
    global_range = np.where(global_max - global_min == 0, 1.0, global_max - global_min)

    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))

    cluster_ids = sorted(clusters.keys())

    for idx, cid in enumerate(cluster_ids):
        members = clusters[cid]
        if not members:
            continue
        vecs = np.array([az.normalized_data[m] for m in members if m in az.normalized_data])
        if len(vecs) == 0:
            continue
        centroid = np.mean(vecs, axis=0)[axis_indices]
        # Scale to [0, 1] within the global min/max of each displayed axis
        scaled = (centroid - global_min) / global_range

        values = scaled.tolist()
        values += values[:1]  # close polygon

        color = cmap(idx % 10)
        name = (id_to_name or {}).get(cid, f"Cluster {cid}")
        label = f"{name} (n={len(members)})"

        ax.plot(angles, values, color=color, linewidth=2, linestyle='solid', label=label)
        ax.fill(angles, values, color=color, alpha=0.15)

    # ── Formatting ────────────────────────────────────────────────────────────
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, size=8)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], size=7, color="grey")
    ax.set_ylim(0, 1)

    n_clusters = len([c for c in cluster_ids if clusters.get(c)])
    ax.set_title(
        f"Cluster Radar Chart  ({n_clusters} clusters, {N} axes)\n"
        f"Values scaled per-axis to [0 = min, 1 = max]",
        size=11, pad=20,
    )
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15), fontsize=8)

    path = os.path.join(radar_dir, f"{filename_prefix}.png")
    plt.tight_layout()
    plt.savefig(path, dpi=_config.PLOT_DPI, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Radar chart saved  →  {path}")


def _make_focused_radar_chart(
    az: "MultiDimensionalAnalyzer",
    focus_members: List[str],
    all_clusters: Dict[int, List[str]],
    out_dir: str,
    focus_label: str,
    filename_prefix: str,
    id_to_name: Optional[Dict[int, str]] = None,
    max_axes: int = 12,
    title_suffix: str = "",
) -> None:
    """
    Generate a radar chart that highlights one cluster / sub-cluster.

    The *focus_members* polygon is drawn bold and opaque; every other cluster's
    centroid polygon is drawn at low opacity as a grey backdrop so the reader
    can compare the focused group against the rest of the dataset.

    Parameters
    ----------
    az            : loaded + normalised MultiDimensionalAnalyzer instance.
    focus_members : entity names that belong to the focused group.
    all_clusters  : full cluster dict for the backdrop polygons.
    out_dir       : directory to write the PNG into (the PNG is placed directly
                    in this directory, not in a ``radar_charts`` sub-folder —
                    callers are responsible for passing the right target dir).
    focus_label   : human-readable name for the focused group (legend + title).
    filename_prefix : base filename (without extension) for the saved PNG.
    id_to_name    : optional cluster-id → name map (used for backdrop labels).
    max_axes      : maximum number of radar axes.
    title_suffix  : extra text appended to the chart title (e.g. a category name).
    """
    if not az.normalized_data:
        return

    os.makedirs(out_dir, exist_ok=True)

    axis_indices = _select_axes(az, max_axes)
    labels = [az.headers[i] for i in axis_indices]
    N = len(labels)
    if N < 2:
        return
    if N == 2:
        axis_indices = axis_indices + [axis_indices[0]]
        labels = labels + [labels[0]]
        N = 3

    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    all_vecs = np.array(list(az.normalized_data.values()))
    global_min = all_vecs[:, axis_indices].min(axis=0)
    global_max = all_vecs[:, axis_indices].max(axis=0)
    global_range = np.where(global_max - global_min == 0, 1.0, global_max - global_min)

    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))

    # ── Backdrop: all other clusters drawn faded ──────────────────────────────
    for idx, (cid, members) in enumerate(sorted(all_clusters.items())):
        backdrop_members = [m for m in members if m in az.normalized_data
                            and m not in focus_members]
        if not backdrop_members:
            continue
        vecs = np.array([az.normalized_data[m] for m in backdrop_members])
        centroid = np.mean(vecs, axis=0)[axis_indices]
        scaled = (centroid - global_min) / global_range
        values = scaled.tolist() + scaled.tolist()[:1]
        name = (id_to_name or {}).get(cid, f"Cluster {cid}")
        ax.plot(angles, values, color="grey", linewidth=1, linestyle='dashed', alpha=0.4)
        ax.fill(angles, values, color="grey", alpha=0.05)

    # ── Focus polygon ─────────────────────────────────────────────────────────
    valid_focus = [m for m in focus_members if m in az.normalized_data]
    if valid_focus:
        vecs = np.array([az.normalized_data[m] for m in valid_focus])
        centroid = np.mean(vecs, axis=0)[axis_indices]
        scaled = (centroid - global_min) / global_range
        values = scaled.tolist() + scaled.tolist()[:1]
        color = cmap(0)
        ax.plot(angles, values, color=color, linewidth=2.5, linestyle='solid',
                label=f"{focus_label} (n={len(valid_focus)})")
        ax.fill(angles, values, color=color, alpha=0.25)

    # ── Formatting ────────────────────────────────────────────────────────────
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, size=8)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], size=7, color="grey")
    ax.set_ylim(0, 1)
    ax.set_title(
        f"Radar Chart — {focus_label}{title_suffix}  ({N} axes)\n"
        "Values scaled per-axis to [0 = min, 1 = max]  |  grey = other clusters",
        size=11, pad=20,
    )
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15), fontsize=8)

    path = os.path.join(out_dir, f"{filename_prefix}.png")
    plt.tight_layout()
    plt.savefig(path, dpi=_config.PLOT_DPI, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Radar chart saved  →  {path}")


def _generate_per_cluster_radar_charts(
    az: "MultiDimensionalAnalyzer",
    clusters: Dict[int, List[str]],
    radar_dir: str,
    id_to_name: Optional[Dict[int, str]] = None,
    max_axes: int = 12,
    subcluster_tree: Optional[Dict] = None,
) -> None:
    """
    Generate one focused radar chart per cluster (and per sub-cluster when
    *subcluster_tree* is provided).

    Directory layout produced inside *radar_dir*::

        radar_dir/
          cluster_1/
            radar_cluster_1.png
            subcluster_1/
              radar_cluster_1_1.png
            subcluster_2/
              radar_cluster_1_2.png
          cluster_2/
            radar_cluster_2.png
            ...

    Parameters
    ----------
    az            : loaded + normalised MultiDimensionalAnalyzer instance.
    clusters      : top-level cluster assignments {cluster_id: [entity_names]}.
    radar_dir     : root radar charts output directory.
    id_to_name    : optional cluster_id → name mapping.
    max_axes      : maximum number of radar axes.
    subcluster_tree : optional nested sub-cluster dict returned by
                      ``MultiDimensionalAnalyzer.cluster_with_subclusters()``.
    """
    for cid in sorted(clusters.keys()):
        members = clusters[cid]
        if not members:
            continue

        cluster_name = (id_to_name or {}).get(cid, f"Cluster {cid}")
        safe_name = cluster_name.replace(" ", "_").replace("/", "-")
        cluster_dir = os.path.join(radar_dir, f"cluster_{cid}")
        os.makedirs(cluster_dir, exist_ok=True)

        _make_focused_radar_chart(
            az=az,
            focus_members=members,
            all_clusters=clusters,
            out_dir=cluster_dir,
            focus_label=cluster_name,
            filename_prefix=f"radar_cluster_{cid}",
            id_to_name=id_to_name,
            max_axes=max_axes,
        )

        # ── Sub-cluster charts ────────────────────────────────────────────────
        if subcluster_tree is None:
            continue

        node = subcluster_tree.get(cid)
        if node is None:
            continue

        subclusters = node.get("subclusters", {})
        if not subclusters:
            continue

        def _recurse_subclusters(
            sub_node: Dict,
            parent_label: str,
            parent_safe: str,
            parent_dir: str,
            depth_members: List[str],
        ) -> None:
            """Recursively generate charts for sub-cluster nodes."""
            sub_subs = sub_node.get("subclusters", {})
            if not sub_subs:
                return
            for sid in sorted(sub_subs.keys()):
                child = sub_subs[sid]
                child_members = child.get("members", [])
                if not child_members:
                    continue
                child_label = f"{parent_label}.{sid}"
                child_safe = f"{parent_safe}_{sid}"
                child_dir = os.path.join(parent_dir, f"subcluster_{sid}")
                os.makedirs(child_dir, exist_ok=True)

                _make_focused_radar_chart(
                    az=az,
                    focus_members=child_members,
                    all_clusters=clusters,
                    out_dir=child_dir,
                    focus_label=f"Sub-cluster {child_label}",
                    filename_prefix=f"radar_cluster_{child_safe}",
                    id_to_name=id_to_name,
                    max_axes=max_axes,
                    title_suffix=f"  (sub-cluster of {cluster_name})",
                )

                # Recurse deeper if there are further sub-levels
                _recurse_subclusters(
                    sub_node=child,
                    parent_label=child_label,
                    parent_safe=child_safe,
                    parent_dir=child_dir,
                    depth_members=child_members,
                )

        _recurse_subclusters(
            sub_node=node,
            parent_label=str(cid),
            parent_safe=str(cid),
            parent_dir=cluster_dir,
            depth_members=members,
        )


def _generate_radar_charts(
    az: "MultiDimensionalAnalyzer",
    clusters: Dict[int, List[str]],
    out_dir: str,
    id_to_name: Optional[Dict[int, str]] = None,
    max_axes: int = _config.RADAR_MAX_AXES,
    subcluster_tree: Optional[Dict] = None,
) -> None:
    """Entry-point called from run_comprehensive_analysis (Section 15)."""
    _banner("SECTION 15 — RADAR / SPIDER CHARTS PER CLUSTER")
    print(
        "  Each filled polygon represents the average normalised feature profile\n"
        "  of one cluster (centroid). Axes show the most variable features scaled\n"
        "  to [0 = dataset minimum, 1 = dataset maximum] for that feature.\n"
        "  Overlapping polygons reveal shared traits; non-overlapping regions\n"
        "  indicate the defining differences between archetypes.\n"
        "  Individual charts are also saved per cluster (and sub-cluster) in\n"
        "  their respective sub-folders inside radar_charts/.\n"
    )

    _ensure_output(out_dir)
    radar_dir = os.path.join(out_dir, "radar_charts")
    os.makedirs(radar_dir, exist_ok=True)

    # ── Combined overview chart (all clusters on one chart) ───────────────────
    _make_radar_chart(
        az=az,
        clusters=clusters,
        out_dir=out_dir,
        id_to_name=id_to_name,
        max_axes=max_axes,
        filename_prefix="radar_clusters",
    )

    # ── Per-cluster (and per-sub-cluster) individual charts ───────────────────
    _generate_per_cluster_radar_charts(
        az=az,
        clusters=clusters,
        radar_dir=radar_dir,
        id_to_name=id_to_name,
        max_axes=max_axes,
        subcluster_tree=subcluster_tree,
    )

    # ── Per-category charts (combined + per-cluster) ───────────────────────────
    if az.has_categories:
        for cat, cat_data in az.category_normalized_data.items():
            cat_indices = list(range(len(list(cat_data.values())[0])))
            cat_headers = []
            # Identify which global headers map to this category
            if cat in az.category_definitions:
                try:
                    cat_indices_global = az._resolve_category_indices(az.category_definitions[cat])
                    cat_headers = [az.headers[i] for i in cat_indices_global if i < len(az.headers)]
                except Exception:
                    cat_headers = [f"feat_{i}" for i in cat_indices]
            else:
                cat_headers = [f"feat_{i}" for i in cat_indices]

            safe_cat = cat.replace(' ', '_')

            # Combined category chart (all clusters)
            _make_radar_chart_from_dict(
                data=cat_data,
                headers=cat_headers,
                clusters=clusters,
                out_dir=out_dir,
                id_to_name=id_to_name,
                max_axes=max_axes,
                filename_prefix=f"radar_{safe_cat}",
                title_suffix=f" — {cat}",
            )

            # Per-cluster category charts
            cat_radar_dir = os.path.join(radar_dir, f"category_{safe_cat}")
            os.makedirs(cat_radar_dir, exist_ok=True)
            for cid in sorted(clusters.keys()):
                members = clusters[cid]
                if not members:
                    continue
                cluster_name = (id_to_name or {}).get(cid, f"Cluster {cid}")
                cluster_cat_dir = os.path.join(cat_radar_dir, f"cluster_{cid}")
                os.makedirs(cluster_cat_dir, exist_ok=True)
                _make_radar_chart_from_dict(
                    data=cat_data,
                    headers=cat_headers,
                    clusters={cid: members},
                    out_dir=cluster_cat_dir,
                    id_to_name=id_to_name,
                    max_axes=max_axes,
                    filename_prefix=f"radar_{safe_cat}_cluster_{cid}",
                    title_suffix=f" — {cat}  |  {cluster_name}",
                )

                # Per-sub-cluster category charts
                if subcluster_tree is not None:
                    node = subcluster_tree.get(cid)
                    if node:
                        def _recurse_cat(sub_node, parent_label, parent_safe, parent_dir):
                            sub_subs = sub_node.get("subclusters", {})
                            if not sub_subs:
                                return
                            for sid in sorted(sub_subs.keys()):
                                child = sub_subs[sid]
                                child_members = child.get("members", [])
                                if not child_members:
                                    continue
                                child_label = f"{parent_label}.{sid}"
                                child_safe = f"{parent_safe}_{sid}"
                                child_dir = os.path.join(parent_dir, f"subcluster_{sid}")
                                os.makedirs(child_dir, exist_ok=True)
                                _make_radar_chart_from_dict(
                                    data=cat_data,
                                    headers=cat_headers,
                                    clusters={cid: child_members},
                                    out_dir=child_dir,
                                    id_to_name=id_to_name,
                                    max_axes=max_axes,
                                    filename_prefix=f"radar_{safe_cat}_cluster_{child_safe}",
                                    title_suffix=f" — {cat}  |  Sub-cluster {child_label}",
                                )
                                _recurse_cat(child, child_label, child_safe, child_dir)
                        _recurse_cat(node, str(cid), str(cid), cluster_cat_dir)

    print()


# ═══════════════════════════════════════════════════════════════════════════════
# STANDALONE PUBLIC API
# ═══════════════════════════════════════════════════════════════════════════════

def run_radar_charts(
    csv_file: Optional[str] = None,
    n_clusters: int = 5,
    metric: str = "cosine",
    norm_method: str = "minmax_positive",
    out_dir: Optional[str] = None,
    category_definitions: Optional[Dict] = None,
    id_to_name: Optional[Dict[int, str]] = None,
    max_axes: int = _config.RADAR_MAX_AXES,
    az: Optional["MultiDimensionalAnalyzer"] = None,
    clusters: Optional[Dict[int, List[str]]] = None,
    subcluster_tree: Optional[Dict] = None,
    subcluster_depth: int = 2,
) -> None:
    """
    Standalone entry-point: load a CSV (or reuse an existing analyzer + clusters)
    and generate radar / spider charts without the full comprehensive pipeline.

    Parameters
    ----------
    csv_file             : CSV filename inside the input directory.  Required
                           when *az* is not provided.
    n_clusters           : number of clusters to form (ignored when *clusters*
                           is supplied directly).
    metric               : distance metric used for clustering.
    norm_method          : normalisation method (ignored when *az* is given).
    out_dir              : directory to write charts into.  Defaults to
                           ``config.get_output_dir(csv_file)``.
    category_definitions : optional category selector dict (ignored when *az*
                           is given).
    id_to_name           : optional ``{cluster_id: name}`` labels for the chart
                           legend (ignored when *clusters* is given with names).
    max_axes             : maximum number of radar axes.
    az                   : pre-built, pre-loaded analyzer.  When supplied,
                           *csv_file*, *category_definitions*, and *norm_method*
                           are ignored.
    clusters             : pre-computed cluster dict.  When supplied, *n_clusters*
                           and *metric* are not used for clustering.
    subcluster_tree      : optional nested sub-cluster dict (returned by
                           ``MultiDimensionalAnalyzer.cluster_with_subclusters()``).
                           When provided, individual charts are generated for
                           each sub-cluster in their respective sub-folders.
                           When ``None`` (default), sub-clusters are computed
                           automatically from *clusters* using *subcluster_depth*.
    subcluster_depth     : hierarchy depth used when auto-computing sub-clusters
                           (only used when *subcluster_tree* is ``None``).

    Examples
    --------
    ::

        from analysis_sections.radar_charts import run_radar_charts

        # Minimal — just point at a CSV
        run_radar_charts("champStats.csv", n_clusters=6)

        # Reuse an already-clustered analyzer
        run_radar_charts(az=my_az, clusters=my_clusters, out_dir="output/run1")

        # Pass a pre-computed sub-cluster tree for per-sub-cluster charts
        run_radar_charts(az=my_az, clusters=my_clusters,
                         subcluster_tree=my_tree, out_dir="output/run1")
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

    # Auto-compute sub-clusters when not supplied
    _subcluster_tree = subcluster_tree
    if _subcluster_tree is None and subcluster_depth > 1:
        try:
            _subcluster_tree = az.cluster_with_subclusters(
                n_clusters=n_clusters,
                depth=subcluster_depth,
                metric=metric,
            )
        except Exception as exc:
            print(f"  ⚠ Could not compute sub-clusters for radar charts: {exc}")
            _subcluster_tree = None

    _out_dir = out_dir or _config.get_output_dir(csv_file or "")

    _generate_radar_charts(
        az=az,
        clusters=clusters,
        out_dir=_out_dir,
        id_to_name=id_to_name,
        max_axes=max_axes,
        subcluster_tree=_subcluster_tree,
    )


def _make_radar_chart_from_dict(
    data: Dict[str, List[float]],
    headers: List[str],
    clusters: Dict[int, List[str]],
    out_dir: str,
    id_to_name: Optional[Dict[int, str]] = None,
    max_axes: int = 12,
    filename_prefix: str = "radar",
    title_suffix: str = "",
) -> None:
    """
    Lower-level radar chart helper that works directly on a data dict.
    Used for per-category charts.
    """
    if not data:
        return

    radar_dir = os.path.join(out_dir, "radar_charts")
    os.makedirs(radar_dir, exist_ok=True)

    vectors_arr = np.array(list(data.values()))
    n_feats = vectors_arr.shape[1]

    if n_feats > max_axes:
        stds = np.std(vectors_arr, axis=0)
        axis_indices = list(np.argsort(stds)[::-1][:max_axes])
    else:
        axis_indices = list(range(n_feats))

    labels = [headers[i] if i < len(headers) else f"f{i}" for i in axis_indices]
    N = len(labels)
    if N < 2:
        return
    # A radar chart needs at least 3 axes to render; pad a 2-axis category by
    # repeating the first axis so the polygon closes properly.
    if N == 2:
        axis_indices = axis_indices + [axis_indices[0]]
        labels = labels + [labels[0]]
        N = 3

    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    global_min = vectors_arr[:, axis_indices].min(axis=0)
    global_max = vectors_arr[:, axis_indices].max(axis=0)
    global_range = np.where(global_max - global_min == 0, 1.0, global_max - global_min)

    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))

    cluster_ids = sorted(clusters.keys())
    for idx, cid in enumerate(cluster_ids):
        members = [m for m in clusters[cid] if m in data]
        if not members:
            continue
        vecs = np.array([data[m] for m in members])
        centroid = np.mean(vecs, axis=0)[axis_indices]
        scaled = (centroid - global_min) / global_range
        values = scaled.tolist() + scaled.tolist()[:1]
        color = cmap(idx % 10)
        name = (id_to_name or {}).get(cid, f"Cluster {cid}")
        ax.plot(angles, values, color=color, linewidth=2, label=f"{name} (n={len(members)})")
        ax.fill(angles, values, color=color, alpha=0.15)

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, size=8)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], size=7, color="grey")
    ax.set_ylim(0, 1)
    ax.set_title(
        f"Cluster Radar Chart{title_suffix}  ({N} axes)\n"
        "Values scaled per-axis to [0 = min, 1 = max]",
        size=11, pad=20,
    )
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15), fontsize=8)
    path = os.path.join(radar_dir, f"{filename_prefix}.png")
    plt.tight_layout()
    plt.savefig(path, dpi=_config.PLOT_DPI, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Radar chart saved  →  {path}")
