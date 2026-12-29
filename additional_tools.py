"""
additional_tools.py
===================
Supplementary analysis tools for MultiDimensionalAnalyzer.

Provides:
  - Entity search / query interface (filter by column conditions)
  - Radar / spider charts per cluster or archetype
  - Intra-cluster delta analysis (how much each entity deviates from its cluster centroid)
  - Cluster stability / bootstrap confidence
  - Two-CSV delta analysis (compare two runs / patches)

All functions accept a MultiDimensionalAnalyzer and optional config kwargs.
Plots are saved to the output directory defined in config.py (or an override).
"""

from __future__ import annotations

import os
import random
import textwrap
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

import config as _config

# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _ensure(out_dir: str) -> None:
    os.makedirs(out_dir or _config.OUTPUT_DIR, exist_ok=True)


def _save(filename: str, out_dir: str = "", dpi: int = 150) -> None:
    base = out_dir or _config.OUTPUT_DIR
    path = os.path.join(base, filename)
    plt.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved  →  {path}")


def _banner(title: str) -> None:
    w = 80
    print(f"\n{'=' * w}")
    print(title.center(w))
    print('=' * w)


def _sub(title: str) -> None:
    print(f"\n{'─' * 80}")
    print(f"  {title}")
    print(f"{'─' * 80}")


def _wrap(text: str, indent: int = 2) -> str:
    prefix = ' ' * indent
    return textwrap.fill(text, width=100, initial_indent=prefix, subsequent_indent=prefix)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Entity Search / Query Interface
# ─────────────────────────────────────────────────────────────────────────────

def _parse_condition(cond_str: str) -> Tuple[str, str, float]:
    """
    Parse a simple condition string of the form ``"ColumnName OP value"`` where
    OP is one of ``>``, ``>=``, ``<``, ``<=``, ``==``, ``!=``.

    Returns ``(column_name, operator, value)``.
    """
    import re
    m = re.match(r'^(.+?)\s*(>=|<=|==|!=|>|<)\s*(-?[\d.]+)$', cond_str.strip())
    if not m:
        raise ValueError(
            f"Cannot parse condition '{cond_str}'.  "
            "Expected format: 'ColumnName OP value' where OP ∈ {{>, >=, <, <=, ==, !=}}."
        )
    return m.group(1).strip(), m.group(2), float(m.group(3))


def _eval_condition(value: float, op: str, threshold: float) -> bool:
    ops = {'>': value > threshold, '>=': value >= threshold,
           '<': value < threshold, '<=': value <= threshold,
           '==': value == threshold, '!=': value != threshold}
    return ops.get(op, False)


def query_entities(
    az,
    *conditions: str,
    use_raw:    bool = True,
    logic:      str  = 'AND',
    out_dir:    str  = "",
    print_results: bool = True,
) -> List[str]:
    """
    Filter entities by one or more column conditions.

    Parameters
    ----------
    az : MultiDimensionalAnalyzer
        A loaded analyzer instance.
    *conditions : str
        Condition strings, e.g. ``"HP > 600"``, ``"Armor >= 30"``.
        Multiple conditions are combined with ``logic``.
    use_raw : bool
        If True (default) evaluate against raw CSV values; otherwise normalised.
    logic : str
        ``'AND'`` (all conditions must hold) or ``'OR'`` (any condition suffices).
    out_dir : str
        Output directory (unused here but kept for API consistency).
    print_results : bool
        Print matching entities to stdout.

    Returns
    -------
    list of str
        Names of matching entities, sorted alphabetically.

    Examples
    --------
    ::

        matches = query_entities(az, "HP > 600", "Armor >= 30")
        matches = query_entities(az, "Move Speed > 345", logic='OR')
    """
    data = az.data if use_raw else az.normalized_data
    parsed = [_parse_condition(c) for c in conditions]

    _banner("ENTITY QUERY")
    value_lbl = 'raw' if use_raw else 'normalised'
    print(f"  Logic : {logic}")
    print(f"  Values: {value_lbl}")
    for c in conditions:
        print(f"    • {c}")

    matching: List[str] = []
    for entity, vec in data.items():
        results = []
        for col, op, thr in parsed:
            if col not in az.headers:
                raise ValueError(
                    f"Column '{col}' not found.  Available: {az.headers}"
                )
            idx   = az.headers.index(col)
            val   = float(vec[idx]) if idx < len(vec) else 0.0
            results.append(_eval_condition(val, op, thr))

        if logic.upper() == 'AND':
            if all(results):
                matching.append(entity)
        else:  # OR
            if any(results):
                matching.append(entity)

    matching.sort()

    if print_results:
        print(f"\n  Found {len(matching)} / {len(data)} entities matching the query:\n")
        if matching:
            # Print a compact table with the queried column values
            queried_cols = [col for col, _, _ in parsed]
            col_w        = [max(len(c), 10) for c in queried_cols]
            hdr = f"  {'Entity':<30} " + "  ".join(f"{c:>{w}}" for c, w in zip(queried_cols, col_w))
            sep = f"  {'─' * 30} " + "  ".join("─" * w for w in col_w)
            print(hdr)
            print(sep)
            for entity in matching:
                vec   = data[entity]
                vals  = "  ".join(
                    f"{float(vec[az.headers.index(c)]):>{w}.2f}" if c in az.headers else '?'
                    for c, w in zip(queried_cols, col_w)
                )
                print(f"  {entity:<30} {vals}")
        else:
            print("  (no entities matched)")

    return matching


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Radar / Spider Chart per Cluster
# ─────────────────────────────────────────────────────────────────────────────

def plot_radar_charts(
    az,
    clusters:        Dict[int, List[str]],
    cluster_names:   Optional[Dict[int, str]] = None,
    out_dir:         str                      = "",
    title_prefix:    str                      = "Cluster",
    use_categories:  bool                     = True,
    filename_prefix: str                      = "radar",
    combine:         bool                     = True,
) -> None:
    """
    Generate radar / spider charts showing each cluster's normalised centroid
    across either named categories or all individual features.

    Parameters
    ----------
    az : MultiDimensionalAnalyzer
        Loaded and normalised analyzer.
    clusters : dict
        ``{cluster_id: [entity, ...]}`` mapping.
    cluster_names : dict, optional
        ``{cluster_id: 'display_name'}`` overrides for labels.
    out_dir : str
        Output directory.
    title_prefix : str
        Prefix for subplot titles.
    use_categories : bool
        If True and categories are defined, use per-category centroid norms as axes.
        If False (or no categories), use all features as axes.
    filename_prefix : str
        Filename prefix for saved PNGs.
    combine : bool
        If True, draw all clusters on the same radar chart (overlaid polygons).
        Also saves individual charts per cluster.
    """
    _ensure(out_dir)
    _banner("RADAR CHARTS — PER CLUSTER")

    # Decide axes
    if use_categories and az.has_categories:
        cats       = list(az.category_definitions.keys())
        axis_labels = cats

        def _get_values(members: List[str]) -> np.ndarray:
            vals = []
            for cat in cats:
                cat_data = az.category_normalized_data.get(cat, {})
                vecs     = [np.array(cat_data[m]) for m in members if m in cat_data]
                if vecs:
                    centroid = np.mean(vecs, axis=0)
                    vals.append(float(np.linalg.norm(centroid)))
                else:
                    vals.append(0.0)
            return np.array(vals)

    else:
        axis_labels = az.headers

        def _get_values(members: List[str]) -> np.ndarray:
            vecs = np.array([az.normalized_data[m] for m in members if m in az.normalized_data])
            if len(vecs) == 0:
                return np.zeros(len(az.headers))
            return np.mean(vecs, axis=0)

    N     = len(axis_labels)
    if N < 3:
        print("  Radar chart requires at least 3 axes — skipping.")
        return

    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]   # close the polygon

    colors = ['#E69F00', '#56B4E9', '#009E73', '#F0E442',
              '#0072B2', '#D55E00', '#CC79A7', '#888888']

    # Collect per-cluster data
    cluster_data = {}
    for cid in sorted(clusters.keys()):
        members = clusters[cid]
        vals    = _get_values(members)
        # Normalise to [0, 1] range across all clusters for comparable display
        cluster_data[cid] = vals

    # Global max for consistent scale
    all_vals = np.concatenate([v for v in cluster_data.values()])
    global_max = float(np.max(all_vals)) if len(all_vals) > 0 else 1.0
    if global_max == 0:
        global_max = 1.0

    def _plot_one(ax, vals: np.ndarray, label: str, color: str, alpha: float = 0.25) -> None:
        normed = (vals / global_max).tolist()
        normed += normed[:1]
        ax.plot(angles, normed, color=color, linewidth=2, linestyle='solid', label=label)
        ax.fill(angles, normed, color=color, alpha=alpha)

    # ── Combined chart (all clusters overlaid) ────────────────────────────────
    if combine:
        fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
        for i, cid in enumerate(sorted(cluster_data.keys())):
            vals     = cluster_data[cid]
            name     = (cluster_names or {}).get(cid, f"{title_prefix} {cid}")
            color    = colors[i % len(colors)]
            _plot_one(ax, vals, name, color)

        # Axis labels
        ax.set_thetagrids(np.degrees(angles[:-1]), axis_labels, fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(['0.25', '0.50', '0.75', '1.00'], fontsize=7, color='grey')
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9)
        ax.set_title("All Clusters — Radar Chart", size=13, pad=20)
        plt.tight_layout()
        _save(f"{filename_prefix}_all_clusters.png", out_dir)
        print(f"  Generated combined radar chart.")

    # ── Individual charts ─────────────────────────────────────────────────────
    for i, cid in enumerate(sorted(cluster_data.keys())):
        vals  = cluster_data[cid]
        name  = (cluster_names or {}).get(cid, f"{title_prefix} {cid}")
        color = colors[i % len(colors)]

        fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
        _plot_one(ax, vals, name, color, alpha=0.35)
        ax.set_thetagrids(np.degrees(angles[:-1]), axis_labels, fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(['0.25', '0.50', '0.75', '1.00'], fontsize=7, color='grey')
        ax.set_title(f"{name} — Radar Chart", size=13, pad=20)
        plt.tight_layout()
        safe_name = name.replace(' ', '_').replace('/', '_')
        _save(f"{filename_prefix}_{safe_name}.png", out_dir)

    print(f"  ✓ Radar charts saved to '{out_dir or _config.OUTPUT_DIR}/'")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Intra-Cluster Delta Analysis
# ─────────────────────────────────────────────────────────────────────────────

def delta_from_centroid(
    az,
    clusters:      Dict[int, List[str]],
    cluster_names: Optional[Dict[int, str]] = None,
    metric:        str                      = 'euclidean',
    top_n:         int                      = 10,
    out_dir:       str                      = "",
) -> Dict[int, List[Tuple[str, float, np.ndarray]]]:
    """
    For each cluster, compute how much each entity deviates from the cluster
    centroid and report the results.

    Parameters
    ----------
    az : MultiDimensionalAnalyzer
    clusters : dict
    cluster_names : dict, optional
    metric : str
        ``'euclidean'`` or ``'cosine'``.
    top_n : int
        Number of most-deviant / most-central entities to list per cluster.
    out_dir : str

    Returns
    -------
    dict
        ``{cluster_id: [(entity, distance, delta_vector), ...]}`` sorted by distance.
    """
    _banner("INTRA-CLUSTER DELTA ANALYSIS")
    print(_wrap(
        "This section shows how much each entity deviates from its cluster's centroid. "
        "A large delta means the entity sits far from the 'typical' cluster member — "
        "it may be a boundary case or a sub-type. A small delta means it closely "
        "represents the cluster archetype."
    ))

    result: Dict[int, List[Tuple[str, float, np.ndarray]]] = {}

    for cid in sorted(clusters.keys()):
        members = clusters[cid]
        name    = (cluster_names or {}).get(cid, f"Cluster {cid}")
        _sub(f"{name}  ({len(members)} members)")

        vecs = np.array([az.normalized_data[m] for m in members if m in az.normalized_data])
        if len(vecs) == 0:
            result[cid] = []
            continue

        centroid = np.mean(vecs, axis=0)

        rows: List[Tuple[str, float, np.ndarray]] = []
        for m in members:
            if m not in az.normalized_data:
                continue
            v     = np.array(az.normalized_data[m])
            delta = v - centroid

            if metric == 'cosine':
                n_v = np.linalg.norm(v)
                n_c = np.linalg.norm(centroid)
                dist = 1.0 - float(np.dot(v, centroid) / (n_v * n_c)) if n_v > 0 and n_c > 0 else 1.0
            else:
                dist = float(np.linalg.norm(delta))

            rows.append((m, dist, delta))

        rows.sort(key=lambda x: x[1])
        result[cid] = rows

        # Print
        print(f"\n  Most central entities (closest to centroid — most 'typical'):")
        print(f"  {'#':<4} {'Entity':<30} {'Distance':>12}")
        print(f"  {'─' * 4} {'─' * 30} {'─' * 12}")
        for rank, (m, dist, _) in enumerate(rows[:top_n], 1):
            print(f"  {rank:<4} {m:<30} {dist:>12.4f}")

        print(f"\n  Most deviant entities (furthest from centroid — most 'atypical'):")
        print(f"  {'#':<4} {'Entity':<30} {'Distance':>12}")
        print(f"  {'─' * 4} {'─' * 30} {'─' * 12}")
        for rank, (m, dist, _) in enumerate(reversed(rows[-top_n:]), 1):
            print(f"  {rank:<4} {m:<30} {dist:>12.4f}")

        # Feature breakdown for most deviant entity
        if rows:
            most_deviant_name, most_deviant_dist, most_deviant_delta = rows[-1]
            abs_delta = np.abs(most_deviant_delta)
            top_feat_idx = np.argsort(abs_delta)[::-1][:top_n]
            print(f"\n  Most deviant entity: '{most_deviant_name}' (distance={most_deviant_dist:.4f})")
            print(f"  Top {top_n} features driving the deviation from centroid:")
            print(f"  {'Feature':<28} {'Δ (entity − centroid)':>24} {'Entity val':>12} {'Centroid':>12}")
            print(f"  {'─' * 28} {'─' * 24} {'─' * 12} {'─' * 12}")
            centroid_vals = centroid
            entity_vec    = np.array(az.normalized_data.get(most_deviant_name, [0.0] * len(az.headers)))
            for idx in top_feat_idx:
                feat    = az.headers[idx] if idx < len(az.headers) else str(idx)
                dv      = float(most_deviant_delta[idx])
                ev      = float(entity_vec[idx])
                cv      = float(centroid_vals[idx])
                dir_chr = '▲' if dv > 0 else '▼'
                print(f"  {feat:<28} {dir_chr}{abs(dv):>23.4f} {ev:>12.4f} {cv:>12.4f}")

    return result


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Cluster Stability / Bootstrap Confidence
# ─────────────────────────────────────────────────────────────────────────────

def cluster_stability(
    az,
    n_clusters:    int   = 3,
    n_iterations:  int   = 100,
    sample_ratio:  float = 0.80,
    metric:        str   = 'euclidean',
    seed:          Optional[int] = 42,
    out_dir:       str   = "",
) -> Dict[str, Any]:
    """
    Estimate cluster stability by bootstrapping: repeatedly cluster a random
    subsample of entities and measure how often each pair of entities ends up
    in the same cluster.

    A high co-clustering rate (close to 1.0) for a pair means they are always
    grouped together → stable neighbours.
    A low rate (close to 0.0) means they rarely share a cluster → may be boundary
    cases between two archetypes.

    Parameters
    ----------
    az : MultiDimensionalAnalyzer
    n_clusters : int
    n_iterations : int
        Number of bootstrap resampling rounds.
    sample_ratio : float
        Fraction of entities to include in each bootstrap sample.
    metric : str
    seed : int or None
    out_dir : str

    Returns
    -------
    dict with keys:
      - ``'co_cluster_matrix'``: np.ndarray (N × N) of co-clustering rates
      - ``'entity_names'``: list of entity names (row/column order)
      - ``'mean_stability'``: float, average co-cluster rate across all pairs
      - ``'unstable_pairs'``: list of (entity_a, entity_b, rate) for rate < 0.5
    """
    _banner("CLUSTER STABILITY — BOOTSTRAP CONFIDENCE")
    print(_wrap(
        f"Running {n_iterations} bootstrap iterations (each with "
        f"{int(sample_ratio * 100)}% of entities).  "
        "A co-clustering rate near 1.0 for a pair means they always end up together "
        "→ very stable membership.  A rate near 0.0 means they rarely share a cluster "
        "→ boundary / borderline pair.  "
        "Rates below 0.5 are highlighted as 'unstable'."
    ))

    rng   = np.random.default_rng(seed)
    names = list(az.normalized_data.keys())
    N     = len(names)
    n_idx = {n: i for i, n in enumerate(names)}

    co_counts = np.zeros((N, N), dtype=np.float64)
    pair_counts = np.zeros((N, N), dtype=np.float64)

    for it in range(n_iterations):
        # Subsample
        k       = max(n_clusters + 1, int(N * sample_ratio))
        idx_set = rng.choice(N, size=k, replace=False)
        sub_names = [names[i] for i in sorted(idx_set)]
        sub_vecs  = np.array([az.normalized_data[n] for n in sub_names])

        if len(sub_names) <= n_clusters:
            continue

        # Cluster
        try:
            dists = pdist(sub_vecs, metric=metric)
            lm    = linkage(dists, method='average')
            labels = fcluster(lm, n_clusters, criterion='maxclust')
        except Exception:
            continue

        # Record co-clustering
        for a in range(len(sub_names)):
            for b in range(a + 1, len(sub_names)):
                ia = n_idx[sub_names[a]]
                ib = n_idx[sub_names[b]]
                pair_counts[ia, ib] += 1
                pair_counts[ib, ia] += 1
                if labels[a] == labels[b]:
                    co_counts[ia, ib] += 1
                    co_counts[ib, ia] += 1

    # Rate matrix
    with np.errstate(divide='ignore', invalid='ignore'):
        rate_matrix = np.where(pair_counts > 0, co_counts / pair_counts, np.nan)

    mean_stability = float(np.nanmean(rate_matrix[np.triu_indices(N, k=1)]))

    # Identify unstable pairs
    unstable: List[Tuple[str, str, float]] = []
    for a in range(N):
        for b in range(a + 1, N):
            rate = rate_matrix[a, b]
            if not np.isnan(rate) and rate < 0.5:
                unstable.append((names[a], names[b], float(rate)))
    unstable.sort(key=lambda x: x[2])

    print(f"\n  Mean co-clustering stability: {mean_stability:.4f}")
    print(f"  Unstable pairs (rate < 0.50): {len(unstable)}")

    if unstable:
        _sub("Most unstable entity pairs (rate < 0.50 — frequently split across clusters)")
        print(f"  {'Entity A':<30} {'Entity B':<30} {'Co-cluster rate':>16}")
        print(f"  {'─' * 30} {'─' * 30} {'─' * 16}")
        for a, b, rate in unstable[:20]:
            print(f"  {a:<30} {b:<30} {rate:>16.4f}")

    # Heatmap of co-clustering rates
    _ensure(out_dir)
    fig_sz = max(8, int(N * 0.15))
    fig, ax = plt.subplots(figsize=(fig_sz, fig_sz))
    masked = np.where(np.isnan(rate_matrix), 0, rate_matrix)
    im = ax.imshow(masked, aspect='auto', cmap='RdYlGn', vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label='Co-clustering rate')
    tick_fs = max(4, 7 - N // 20)
    ax.set_xticks(range(N))
    ax.set_yticks(range(N))
    ax.set_xticklabels(names, rotation=90, fontsize=tick_fs)
    ax.set_yticklabels(names, fontsize=tick_fs)
    ax.set_title(f"Cluster Stability Heatmap ({n_iterations} bootstrap iterations)", fontsize=11, pad=12)
    plt.tight_layout()
    _save("cluster_stability_heatmap.png", out_dir)

    return {
        'co_cluster_matrix': rate_matrix,
        'entity_names':      names,
        'mean_stability':    mean_stability,
        'unstable_pairs':    unstable,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Two-CSV Delta Analysis
# ─────────────────────────────────────────────────────────────────────────────

def compare_two_csvs(
    csv_a:               str,
    csv_b:               str,
    category_definitions = None,
    norm_method:         str = 'minmax_positive',
    n_clusters:          int = 3,
    metric:              str = 'euclidean',
    top_n:               int = 10,
    out_dir:             str = "",
) -> Dict[str, Any]:
    """
    Load two CSV files (e.g. different patches / versions) and report:
      - Which entities are new, removed, or shared.
      - Per-entity per-feature changes (absolute and relative).
      - Entities with the largest overall change vector.
      - Cluster membership changes (which entities switched clusters).

    Parameters
    ----------
    csv_a, csv_b : str
        CSV filenames (located in the input directory from config.py).
    category_definitions : dict or None
    norm_method : str
    n_clusters : int
    metric : str
    top_n : int
    out_dir : str

    Returns
    -------
    dict with keys:
      - ``'shared'``: list of entity names present in both CSVs
      - ``'added'``: entities in B but not A
      - ``'removed'``: entities in A but not B
      - ``'feature_deltas'``: dict entity -> np.ndarray of raw value differences (B − A)
      - ``'cluster_changes'``: list of (entity, cluster_a, cluster_b) for entities
        that changed cluster
    """
    from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer

    _banner("TWO-CSV DELTA ANALYSIS")
    print(f"  CSV A : {csv_a}")
    print(f"  CSV B : {csv_b}")

    _ensure(out_dir)

    az_a = MultiDimensionalAnalyzer(category_definitions)
    az_a.load_data_from_csv(csv_a)
    az_a.normalize_all_data(method=norm_method)

    az_b = MultiDimensionalAnalyzer(category_definitions)
    az_b.load_data_from_csv(csv_b)
    az_b.normalize_all_data(method=norm_method)

    names_a = set(az_a.data.keys())
    names_b = set(az_b.data.keys())

    shared  = sorted(names_a & names_b)
    added   = sorted(names_b - names_a)
    removed = sorted(names_a - names_b)

    _sub("Entity Changes")
    print(f"  Shared  : {len(shared)}")
    print(f"  Added   : {len(added)}")
    print(f"  Removed : {len(removed)}")
    if added:
        print(f"    + {', '.join(added[:20])}" + ("..." if len(added) > 20 else ""))
    if removed:
        print(f"    − {', '.join(removed[:20])}" + ("..." if len(removed) > 20 else ""))

    # ── Per-entity feature deltas ─────────────────────────────────────────────
    headers = az_a.headers   # assume same column layout
    feature_deltas: Dict[str, np.ndarray] = {}
    for entity in shared:
        v_a = np.array(az_a.data[entity])
        v_b = np.array(az_b.data[entity])
        # Pad if lengths differ
        max_len = max(len(v_a), len(v_b))
        v_a = np.pad(v_a, (0, max_len - len(v_a)))
        v_b = np.pad(v_b, (0, max_len - len(v_b)))
        feature_deltas[entity] = v_b - v_a

    # Rank entities by L2 norm of their change vector
    change_norms = [(e, float(np.linalg.norm(d))) for e, d in feature_deltas.items()]
    change_norms.sort(key=lambda x: x[1], reverse=True)

    _sub(f"Top {top_n} Most Changed Entities (L2 norm of raw feature delta B − A)")
    print(f"  {'Entity':<30} {'||Δ||':>10}")
    print(f"  {'─' * 30} {'─' * 10}")
    for entity, norm in change_norms[:top_n]:
        print(f"  {entity:<30} {norm:>10.4f}")

    _sub("Per-Feature Average Change (B − A, shared entities only)")
    if shared:
        all_deltas = np.array([feature_deltas[e] for e in shared])
        mean_delta = np.mean(all_deltas, axis=0)
        feat_change_sorted = sorted(
            enumerate(mean_delta[:len(headers)]),
            key=lambda x: abs(x[1]), reverse=True
        )
        print(f"  {'Feature':<30} {'Mean Δ':>12} {'Direction':>10}")
        print(f"  {'─' * 30} {'─' * 12} {'─' * 10}")
        for idx, delta_val in feat_change_sorted[:top_n]:
            feat = headers[idx] if idx < len(headers) else str(idx)
            dir_lbl = '▲ buffed' if delta_val > 0 else '▼ nerfed'
            print(f"  {feat:<30} {delta_val:>12.4f} {dir_lbl:>10}")

    # ── Cluster membership changes ────────────────────────────────────────────
    _sub("Cluster Membership Changes")
    try:
        clusters_a_full, _, _ = az_a.cluster_full_vectors(n_clusters=n_clusters, metric=metric)
        clusters_b_full, _, _ = az_b.cluster_full_vectors(n_clusters=n_clusters, metric=metric)

        # Build entity -> cluster mapping
        entity_to_cluster_a: Dict[str, int] = {}
        for cid, members in clusters_a_full.items():
            for m in members:
                entity_to_cluster_a[m] = cid

        entity_to_cluster_b: Dict[str, int] = {}
        for cid, members in clusters_b_full.items():
            for m in members:
                entity_to_cluster_b[m] = cid

        cluster_changes: List[Tuple[str, int, int]] = []
        for entity in shared:
            ca = entity_to_cluster_a.get(entity)
            cb = entity_to_cluster_b.get(entity)
            if ca is not None and cb is not None and ca != cb:
                cluster_changes.append((entity, ca, cb))

        print(f"  {len(cluster_changes)} / {len(shared)} shared entities changed cluster.")
        if cluster_changes:
            print(f"  {'Entity':<30} {'Cluster A':>10} {'Cluster B':>10}")
            print(f"  {'─' * 30} {'─' * 10} {'─' * 10}")
            for entity, ca, cb in cluster_changes[:top_n]:
                print(f"  {entity:<30} {ca:>10} {cb:>10}")
    except Exception as e:
        print(f"  Could not compute cluster changes: {e}")
        cluster_changes = []

    # ── Change heatmap ────────────────────────────────────────────────────────
    if shared and len(shared) <= 300:
        try:
            delta_mat = np.array([feature_deltas[e][:len(headers)] for e in shared])
            n_ent = len(shared)
            n_feat = len(headers)
            cell_h = 0.22
            cell_w = 0.55
            fig_h  = max(6, n_ent * cell_h)
            fig_w  = max(8, n_feat * cell_w + 2.0 + 0.8)
            fig, ax = plt.subplots(figsize=(fig_w, fig_h))
            vabs = max(abs(float(np.min(delta_mat))), abs(float(np.max(delta_mat))), 1e-9)
            im = ax.imshow(delta_mat, aspect='auto', cmap='RdBu_r',
                           interpolation='nearest', vmin=-vabs, vmax=vabs)
            plt.colorbar(im, ax=ax, label='Raw Δ (B − A)', fraction=0.03, pad=0.02)
            feat_fs = max(5, min(9, int(200 / max(n_feat, 1))))
            ax.set_xticks(range(n_feat))
            ax.set_xticklabels(headers, rotation=45, ha='right', fontsize=feat_fs)
            ent_fs = max(4, min(8, int(400 / max(n_ent, 1))))
            ax.set_yticks(range(n_ent))
            ax.set_yticklabels(shared, fontsize=ent_fs)
            ax.set_title(f"Feature Delta Heatmap ({csv_a} → {csv_b})", fontsize=11, pad=12)
            plt.tight_layout()
            _save("delta_analysis_heatmap.png", out_dir)
        except Exception as e:
            print(f"  Could not generate delta heatmap: {e}")

    return {
        'shared':          shared,
        'added':           added,
        'removed':         removed,
        'feature_deltas':  feature_deltas,
        'cluster_changes': cluster_changes,
    }
