"""
Sections 18 & 19:
  18 — Per-entity archetype fit score (ranked distance to every cluster centroid).
  19 — Per-entity classification CSV export.

Standalone usage
----------------
::

    from analysis_sections.archetype_fit import run_archetype_fit, run_classification_csv

    # Print the fit-score report
    run_archetype_fit("champStats.csv", n_clusters=5)

    # Export the classification CSV only
    run_classification_csv("champStats.csv", n_clusters=5, out_dir="output/my_run")
"""

from __future__ import annotations

import csv
import os
import numpy as np
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

import config as _config
from helpers import _banner, _sub_banner, _ensure_output

if TYPE_CHECKING:
    from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 18 — ARCHETYPE FIT SCORES
# ═══════════════════════════════════════════════════════════════════════════════

def _compute_centroids(
    az: "MultiDimensionalAnalyzer",
    clusters: Dict[int, List[str]],
) -> Dict[int, np.ndarray]:
    """Return a dict of {cluster_id: centroid_vector} in normalised space."""
    centroids: Dict[int, np.ndarray] = {}
    for cid, members in clusters.items():
        vecs = [az.normalized_data[m] for m in members if m in az.normalized_data]
        if vecs:
            centroids[cid] = np.mean(np.array(vecs), axis=0)
    return centroids


def _archetype_fit_scores(
    az: "MultiDimensionalAnalyzer",
    clusters: Dict[int, List[str]],
    id_to_name: Optional[Dict[int, str]] = None,
    metric: str = "euclidean",
) -> Dict[str, List[Tuple[int, str, float]]]:
    """
    For each entity compute its distance to every cluster centroid.

    Returns
    -------
    dict  {entity_name: [(cluster_id, cluster_name, distance), ...]}
    sorted ascending by distance (closest cluster first).
    """
    centroids = _compute_centroids(az, clusters)
    result: Dict[str, List[Tuple[int, str, float]]] = {}

    for entity, vec in az.normalized_data.items():
        v = np.array(vec, dtype=float)
        scores: List[Tuple[int, str, float]] = []
        for cid, centroid in centroids.items():
            c = centroid.astype(float)
            if metric == "cosine":
                nv, nc = np.linalg.norm(v), np.linalg.norm(c)
                dist = (1.0 - float(np.dot(v, c) / (nv * nc))
                        if nv > 0 and nc > 0 else 1.0)
            else:  # euclidean (default)
                dist = float(np.linalg.norm(v - c))
            name = (id_to_name or {}).get(cid, f"Cluster {cid}")
            scores.append((cid, name, dist))
        scores.sort(key=lambda x: x[2])
        result[entity] = scores

    return result


def _print_archetype_fit_report(
    az: "MultiDimensionalAnalyzer",
    clusters: Dict[int, List[str]],
    id_to_name: Optional[Dict[int, str]] = None,
    metric: str = "euclidean",
    top_n: int = _config.ARCHETYPE_FIT_TOP_N,
) -> Dict[str, List[Tuple[int, str, float]]]:
    """Section 18 entry-point."""
    _banner("SECTION 18 — PER-ENTITY ARCHETYPE FIT SCORES")
    print(
        "  For each entity the ranked list of distances to every cluster centroid\n"
        "  is shown. The closest cluster is the entity's primary assignment.\n"
        "  Entities near the boundary between two clusters will show similar\n"
        "  distances for their top-2 slots, revealing gradient membership.\n"
        f"  Metric: {metric}  |  Showing top {top_n} fits per entity.\n"
    )

    fit_scores = _archetype_fit_scores(az, clusters, id_to_name=id_to_name, metric=metric)
    n_clusters = len(clusters)

    # Header
    rank_cols = "  ".join(f"{'Rank '+str(r):>18}" for r in range(1, min(top_n, n_clusters) + 1))
    print(f"  {'Entity':<30}  {rank_cols}")
    print(f"  {'─' * 30}  " + "  ".join("─" * 18 for _ in range(min(top_n, n_clusters))))

    for entity in sorted(fit_scores.keys()):
        scores = fit_scores[entity][:top_n]
        cols = "  ".join(f"{s[1][:10]:>10}={s[2]:>7.4f}" for s in scores)
        print(f"  {entity:<30}  {cols}")

    # Also print a summary: for each cluster, which entities fit it best / worst
    print()
    _sub_banner("Archetype fit summary — most / least central members per cluster")
    for cid in sorted(clusters.keys()):
        members = clusters[cid]
        name = (id_to_name or {}).get(cid, f"Cluster {cid}")
        # For this cluster, get each member's distance to its own centroid
        member_dists = [
            (entity, next((s[2] for s in fit_scores[entity] if s[0] == cid), float("inf")))
            for entity in members
            if entity in fit_scores
        ]
        member_dists.sort(key=lambda x: x[1])
        print(f"\n  {name}  ({len(members)} members)")
        if member_dists:
            best = member_dists[:3]
            worst = member_dists[-3:] if len(member_dists) > 3 else []
            print(f"    Most central : " +
                  ", ".join(f"{e} ({d:.4f})" for e, d in best))
            if worst:
                print(f"    Most outlying: " +
                      ", ".join(f"{e} ({d:.4f})" for e, d in reversed(worst)))

    return fit_scores


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 19 — PER-ENTITY CLASSIFICATION CSV EXPORT
# ═══════════════════════════════════════════════════════════════════════════════

def _export_classification_csv(
    az: "MultiDimensionalAnalyzer",
    clusters: Dict[int, List[str]],
    out_dir: str,
    id_to_name: Optional[Dict[int, str]] = None,
    fit_scores: Optional[Dict[str, List[Tuple[int, str, float]]]] = None,
    metric: str = "euclidean",
    filename: str = _config.CLASSIFICATION_CSV_NAME,
) -> str:
    """
    Write a CSV with one row per entity containing:
      - entity name
      - assigned cluster id & name
      - distance to assigned centroid
      - distances to all other centroids (ranked)

    Returns the path of the saved file.
    """
    _ensure_output(out_dir)

    if fit_scores is None:
        fit_scores = _archetype_fit_scores(az, clusters, id_to_name=id_to_name, metric=metric)

    # Build a mapping entity → cluster_id from the clusters dict
    entity_to_cid: Dict[str, int] = {
        e: cid for cid, members in clusters.items() for e in members
    }

    n_clusters = len(clusters)
    sorted_cids = sorted(clusters.keys())
    cid_names = {cid: (id_to_name or {}).get(cid, f"Cluster {cid}") for cid in sorted_cids}

    path = os.path.join(out_dir, filename)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        # Header row
        header = ["Entity", "Assigned_Cluster_ID", "Assigned_Cluster_Name",
                  f"Distance_to_Assigned ({metric})"]
        for cid in sorted_cids:
            header.append(f"Dist_to_{cid_names[cid].replace(' ', '_')}")
        writer.writerow(header)

        for entity in sorted(az.normalized_data.keys()):
            assigned_cid = entity_to_cid.get(entity, -1)
            assigned_name = cid_names.get(assigned_cid, "Unassigned")
            scores_map = {s[0]: s[2] for s in (fit_scores.get(entity) or [])}
            dist_assigned = scores_map.get(assigned_cid, float("nan"))

            row = [entity, assigned_cid, assigned_name, f"{dist_assigned:.6f}"]
            for cid in sorted_cids:
                row.append(f"{scores_map.get(cid, float('nan')):.6f}")
            writer.writerow(row)

    print(f"  ✓ Classification CSV saved  →  {path}")
    return path


def _run_archetype_fit_and_export(
    az: "MultiDimensionalAnalyzer",
    clusters: Dict[int, List[str]],
    out_dir: str,
    id_to_name: Optional[Dict[int, str]] = None,
    metric: str = "euclidean",
    top_n: int = _config.ARCHETYPE_FIT_TOP_N,
    run_section_18: bool = True,
    run_section_19: bool = True,
) -> None:
    """Combined entry-point for Sections 18 and 19."""
    fit_scores: Optional[Dict] = None

    if run_section_18:
        fit_scores = _print_archetype_fit_report(
            az=az,
            clusters=clusters,
            id_to_name=id_to_name,
            metric=metric,
            top_n=top_n,
        )

    if run_section_19:
        _banner("SECTION 19 — PER-ENTITY CLASSIFICATION CSV EXPORT")
        print(
            "  Exporting a CSV file with one row per entity.  Each row contains the\n"
            "  entity's assigned cluster, its distance to that cluster's centroid,\n"
            "  and its distance to every other cluster centroid (ranked).\n"
        )
        _export_classification_csv(
            az=az,
            clusters=clusters,
            out_dir=out_dir,
            id_to_name=id_to_name,
            fit_scores=fit_scores,
            metric=metric,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# STANDALONE PUBLIC API
# ═══════════════════════════════════════════════════════════════════════════════

def _setup_az_and_clusters(
    csv_file: Optional[str],
    az: Optional["MultiDimensionalAnalyzer"],
    clusters: Optional[Dict[int, List[str]]],
    category_definitions: Optional[Dict],
    norm_method: str,
    n_clusters: int,
    metric: str,
) -> tuple:
    """
    Internal helper shared by run_archetype_fit() and run_classification_csv().
    Returns (az, clusters).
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

    return az, clusters


def run_archetype_fit(
    csv_file: Optional[str] = None,
    n_clusters: int = 5,
    metric: str = "cosine",
    fit_metric: str = "euclidean",
    norm_method: str = "minmax_positive",
    top_n: int = _config.ARCHETYPE_FIT_TOP_N,
    category_definitions: Optional[Dict] = None,
    id_to_name: Optional[Dict[int, str]] = None,
    az: Optional["MultiDimensionalAnalyzer"] = None,
    clusters: Optional[Dict[int, List[str]]] = None,
) -> Dict[str, List[Tuple[int, str, float]]]:
    """
    Standalone entry-point: load a CSV (or reuse an existing analyzer + clusters)
    and print the per-entity archetype fit score report.

    Parameters
    ----------
    csv_file             : CSV filename inside the input directory.  Required
                           when *az* is not provided.
    n_clusters           : number of clusters to form (ignored when *clusters*
                           is supplied directly).
    metric               : distance metric used for clustering (ignored when
                           *clusters* is supplied).
    fit_metric           : distance metric used to measure entity-to-centroid
                           distance (``'euclidean'`` or ``'cosine'``).
    norm_method          : normalisation method (ignored when *az* is given).
    top_n                : number of cluster fits to show per entity.
    category_definitions : optional category selector dict (ignored when *az*
                           is given).
    id_to_name           : optional ``{cluster_id: name}`` mapping.
    az                   : pre-built, pre-loaded analyzer.
    clusters             : pre-computed cluster dict.

    Returns
    -------
    fit_scores dict — same as ``_archetype_fit_scores()``.

    Examples
    --------
    ::

        from analysis_sections.archetype_fit import run_archetype_fit

        scores = run_archetype_fit("champStats.csv", n_clusters=6, top_n=3)
        # scores["Trundle"] → [(2, "Cluster 2", 0.12), (1, "Cluster 1", 0.34), ...]
    """
    az, clusters = _setup_az_and_clusters(
        csv_file=csv_file, az=az, clusters=clusters,
        category_definitions=category_definitions,
        norm_method=norm_method, n_clusters=n_clusters, metric=metric,
    )
    return _print_archetype_fit_report(
        az=az, clusters=clusters, id_to_name=id_to_name,
        metric=fit_metric, top_n=top_n,
    )


def run_classification_csv(
    csv_file: Optional[str] = None,
    n_clusters: int = 5,
    metric: str = "cosine",
    fit_metric: str = "euclidean",
    norm_method: str = "minmax_positive",
    out_dir: Optional[str] = None,
    filename: str = _config.CLASSIFICATION_CSV_NAME,
    category_definitions: Optional[Dict] = None,
    id_to_name: Optional[Dict[int, str]] = None,
    az: Optional["MultiDimensionalAnalyzer"] = None,
    clusters: Optional[Dict[int, List[str]]] = None,
) -> str:
    """
    Standalone entry-point: load a CSV (or reuse an existing analyzer + clusters)
    and export the per-entity classification CSV.

    Parameters
    ----------
    csv_file             : CSV filename inside the input directory.  Required
                           when *az* is not provided.
    n_clusters           : number of clusters to form.
    metric               : distance metric for clustering.
    fit_metric           : distance metric for entity-to-centroid scores.
    norm_method          : normalisation method.
    out_dir              : output directory.  Defaults to
                           ``config.get_output_dir(csv_file)``.
    filename             : output CSV filename.
    category_definitions : optional category selector dict.
    id_to_name           : optional ``{cluster_id: name}`` mapping.
    az                   : pre-built analyzer (skips loading/normalising).
    clusters             : pre-computed cluster dict (skips clustering).

    Returns
    -------
    Path of the saved CSV file.

    Examples
    --------
    ::

        from analysis_sections.archetype_fit import run_classification_csv

        path = run_classification_csv("champStats.csv", n_clusters=6)
        print("Saved to:", path)
    """
    az, clusters = _setup_az_and_clusters(
        csv_file=csv_file, az=az, clusters=clusters,
        category_definitions=category_definitions,
        norm_method=norm_method, n_clusters=n_clusters, metric=metric,
    )
    _out_dir = out_dir or _config.get_output_dir(csv_file or "")
    _ensure_output(_out_dir)

    _banner("SECTION 19 — PER-ENTITY CLASSIFICATION CSV EXPORT")
    print(
        "  Exporting a CSV file with one row per entity.  Each row contains the\n"
        "  entity's assigned cluster, its distance to that cluster's centroid,\n"
        "  and its distance to every other cluster centroid (ranked).\n"
    )
    return _export_classification_csv(
        az=az, clusters=clusters, out_dir=_out_dir,
        id_to_name=id_to_name, metric=fit_metric, filename=filename,
    )
