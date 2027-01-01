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
from TeeWriterClass import _SectionTeeWriter

if TYPE_CHECKING:
    from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 18 — ARCHETYPE FIT SCORES  (full names, configurable top-N, + sub-cluster analysis)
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
    subcluster_tree: Optional[Dict] = None,
    rule_subclusters: Optional[Dict] = None,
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
    n_cols = min(top_n, n_clusters)

    # Determine column width from full cluster names (no truncation)
    all_names = [(id_to_name or {}).get(cid, f"Cluster {cid}") for cid in clusters]
    col_w = max(max((len(n) for n in all_names), default=10), 10)

    # Header
    rank_cols = "  ".join(f"{'Rank '+str(r):>{col_w + 9}}" for r in range(1, n_cols + 1))
    print(f"  {'Entity':<30}  {rank_cols}")
    print(f"  {'─' * 30}  " + "  ".join("─" * (col_w + 9) for _ in range(n_cols)))

    for entity in sorted(fit_scores.keys()):
        scores = fit_scores[entity][:top_n]
        cols = "  ".join(f"{s[1]:>{col_w}}={s[2]:>7.4f}" for s in scores)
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

    # ── Sub-cluster fit scores ─────────────────────────────────────────────────
    if subcluster_tree and id_to_name:
        _sub_banner("Sub-cluster archetype fit scores")
        print(
            "  For each top-level cluster, the entities are ranked by their distance\n"
            "  to every sub-cluster centroid within that cluster.\n"
        )

        for cid in sorted(clusters.keys()):
            cluster_name = id_to_name.get(cid, f"Cluster {cid}")
            node = subcluster_tree.get(cid, {})
            sub_nodes = node.get("subclusters", {})
            if not sub_nodes:
                continue

            # Build sub-cluster name mapping from rule_subclusters if available
            parent_arch = cluster_name
            sub_id_to_name: Dict[int, str] = {}
            for sid, snode in sub_nodes.items():
                # Try to get name from rule_subclusters definition order
                if rule_subclusters and parent_arch in rule_subclusters:
                    sc_names = list(rule_subclusters[parent_arch].keys())
                    if isinstance(sid, int) and sid <= len(sc_names):
                        sub_id_to_name[sid] = sc_names[sid - 1]
                    else:
                        sub_id_to_name[sid] = f"Sub-cluster {sid}"
                else:
                    sub_id_to_name[sid] = f"Sub-cluster {sid}"

            # Build sub-cluster membership dict
            sub_clusters: Dict[int, List[str]] = {
                sid: snode.get("members", [])
                for sid, snode in sub_nodes.items()
            }

            # Only include entities that belong to this top-level cluster
            cluster_members = clusters.get(cid, [])
            if not cluster_members:
                continue

            # Compute sub-cluster centroids
            sub_centroids: Dict[int, np.ndarray] = {}
            for sid, sc_members in sub_clusters.items():
                vecs = [az.normalized_data[m] for m in sc_members if m in az.normalized_data]
                if vecs:
                    sub_centroids[sid] = np.mean(np.array(vecs), axis=0)

            if not sub_centroids:
                continue

            # Determine display column width for sub-cluster names
            sc_all_names = [sub_id_to_name.get(sid, f"Sub-cluster {sid}") for sid in sub_clusters]
            sc_col_w = max(max((len(n) for n in sc_all_names), default=12), 12)
            n_sc = len(sub_centroids)
            n_sc_cols = min(top_n, n_sc)

            print(f"\n  ── {cluster_name}  ({len(cluster_members)} members) ──\n")
            rank_cols = "  ".join(
                f"{'Rank '+str(r):>{sc_col_w + 9}}" for r in range(1, n_sc_cols + 1)
            )
            print(f"  {'Entity':<30}  {rank_cols}")
            print(f"  {'─' * 30}  " + "  ".join("─" * (sc_col_w + 9) for _ in range(n_sc_cols)))

            for entity in sorted(cluster_members):
                vec = az.normalized_data.get(entity)
                if vec is None:
                    continue
                v = np.array(vec, dtype=float)
                sc_scores: List[Tuple[int, str, float]] = []
                for sid, centroid in sub_centroids.items():
                    c = centroid.astype(float)
                    if metric == "cosine":
                        nv, nc = np.linalg.norm(v), np.linalg.norm(c)
                        dist = (1.0 - float(np.dot(v, c) / (nv * nc))
                                if nv > 0 and nc > 0 else 1.0)
                    else:
                        dist = float(np.linalg.norm(v - c))
                    sc_scores.append((sid, sub_id_to_name.get(sid, f"Sub-cluster {sid}"), dist))
                sc_scores.sort(key=lambda x: x[2])
                cols = "  ".join(
                    f"{s[1]:>{sc_col_w}}={s[2]:>7.4f}" for s in sc_scores[:top_n]
                )
                print(f"  {entity:<30}  {cols}")

            # Summary per sub-cluster
            print()
            _sub_banner(f"Sub-cluster fit summary — {cluster_name}")
            for sid in sorted(sub_clusters.keys()):
                sc_members = sub_clusters[sid]
                sc_name = sub_id_to_name.get(sid, f"Sub-cluster {sid}")
                sc_dists = []
                for entity in sc_members:
                    vec = az.normalized_data.get(entity)
                    if vec is None or sid not in sub_centroids:
                        continue
                    v = np.array(vec, dtype=float)
                    c = sub_centroids[sid].astype(float)
                    if metric == "cosine":
                        nv, nc = np.linalg.norm(v), np.linalg.norm(c)
                        dist = (1.0 - float(np.dot(v, c) / (nv * nc))
                                if nv > 0 and nc > 0 else 1.0)
                    else:
                        dist = float(np.linalg.norm(v - c))
                    sc_dists.append((entity, dist))
                sc_dists.sort(key=lambda x: x[1])
                print(f"\n  {sc_name}  ({len(sc_members)} members)")
                if sc_dists:
                    best = sc_dists[:3]
                    worst = sc_dists[-3:] if len(sc_dists) > 3 else []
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
    subcluster_tree: Optional[Dict] = None,
    rule_subclusters: Optional[Dict] = None,
    sec_file_18: Optional[str] = None,
    sec_file_19: Optional[str] = None,
    sec_header_fn=None,
) -> None:
    """Combined entry-point for Sections 18 and 19."""
    fit_scores: Optional[Dict] = None

    if run_section_18:
        def _do_section_18():
            nonlocal fit_scores
            if sec_header_fn is not None:
                sec_header_fn(18)
            fit_scores = _print_archetype_fit_report(
                az=az,
                clusters=clusters,
                id_to_name=id_to_name,
                metric=metric,
                top_n=top_n,
                subcluster_tree=subcluster_tree,
                rule_subclusters=rule_subclusters,
            )

        if sec_file_18:
            with _SectionTeeWriter(sec_file_18):
                _do_section_18()
        else:
            _do_section_18()

    if run_section_19:
        def _do_section_19():
            if sec_header_fn is not None:
                sec_header_fn(19)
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

        if sec_file_19:
            with _SectionTeeWriter(sec_file_19):
                _do_section_19()
        else:
            _do_section_19()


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


def _fit_scores_table(
    entities: list,
    centroid_map: dict,          # {name: centroid_vector (np.ndarray)}
    top_n: int,
    metric: str,
    section_label: str,
    description_lines: list[str],
) -> str:
    """
    Generic helper: build a per-entity archetype-fit score table.

    Parameters
    ----------
    entities      : list of (entity_name, feature_vector) tuples
    centroid_map  : dict mapping archetype/sub-cluster name → centroid vector
    top_n         : how many ranked fits to show per entity
    metric        : distance metric name (for the header)
    section_label : printed at the top of the block
    description_lines : extra lines printed after the section header
    """
    import numpy as np
    from scipy.spatial.distance import cdist

    names = list(centroid_map.keys())
    centroids = np.array([centroid_map[n] for n in names])

    entity_names = [e[0] for e in entities]
    entity_vecs  = np.array([e[1] for e in entities])

    dists = cdist(entity_vecs, centroids, metric=metric)   # (n_entities, n_clusters)

    top_n_actual = min(top_n, len(names))

    # Determine column width from the longest name + "= X.XXXX"
    max_name_len = max(len(n) for n in names)
    col_w = max_name_len + 9   # e.g. "Upper Wildcard= 0.8243"
    col_w = max(col_w, 24)

    sep_line = "  " + "─" * 48 + "  " + ("─" * col_w + "  ") * top_n_actual

    header_entity = f"  {'Entity':<48}"
    header_ranks  = "".join(
        f"  {'Rank ' + str(r + 1):>{col_w}}" for r in range(top_n_actual)
    )

    lines = []
    lines.append(section_label)
    lines.extend(description_lines)
    lines.append("")
    lines.append(header_entity + header_ranks)
    lines.append(sep_line)

    # Per-entity rows
    for i, ename in enumerate(entity_names):
        row_dists = dists[i]
        ranked_idx = np.argsort(row_dists)[:top_n_actual]
        row_str = f"  {ename:<48}"
        for idx in ranked_idx:
            cell = f"{names[idx]}= {row_dists[idx]:.4f}"
            row_str += f"  {cell:>{col_w}}"
        lines.append(row_str)

    lines.append("")

    # Summary: most / least central per archetype
    lines.append(
        "  " + "─" * 76 + "\n"
        "    Archetype fit summary — most / least central members per archetype\n"
        "  " + "─" * 76
    )
    for ci, cname in enumerate(names):
        col_dists = dists[:, ci]
        sorted_idx = np.argsort(col_dists)
        members_in = [entity_names[j] for j in sorted_idx]
        most_central  = [(members_in[j], col_dists[sorted_idx[j]]) for j in range(min(3, len(members_in)))]
        most_outlying = [(members_in[j], col_dists[sorted_idx[j]]) for j in range(len(members_in) - 1, max(len(members_in) - 4, -1), -1)]
        lines.append(f"\n  {cname}")
        lines.append(
            "    Most central : "
            + ", ".join(f"{n} ({d:.4f})" for n, d in most_central)
        )
        lines.append(
            "    Most outlying: "
            + ", ".join(f"{n} ({d:.4f})" for n, d in most_outlying)
        )

    lines.append("")
    return "\n".join(lines)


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
