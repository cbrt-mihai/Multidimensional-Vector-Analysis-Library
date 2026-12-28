"""
comprehensive_dataset_analysis.py
===================================
A self-contained, end-to-end analysis of any CSV dataset using
MultiDimensionalAnalyzer and Dendrogram.

Sections produced
-----------------
1.  Raw data dump                – every entity and its raw feature vector
2.  Formatted summary table      – mean / std / min / max / median per feature
3.  Global statistics            – dataset-level descriptive stats + outlier report
4.  Pairwise similarity          – most & least similar entity pairs (sample)
5.  Full clustering              – cluster assignments + per-cluster profiles
6.  Per-category clustering      – cluster assignments per semantic category
7.  Sub-cluster analysis         – hierarchical sub-clusters
8.  Cross-category patterns      – consistency scores between category clusterings
9.  Feature importance           – which features distinguish each cluster most
10. Heatmaps                     – correlation heatmap + cluster heatmap + similarity heatmap
11. Dendrograms                  – full + per-category coloured dendrograms
12. Auto-generated explanations  – natural-language narrative for every result

Primary entry-point
-------------------
Call ``run_comprehensive_analysis()`` with your configuration, e.g. from main.py::

    from comprehensive_dataset_analysis import run_comprehensive_analysis
    run_comprehensive_analysis(
        csv_file="my_data.csv",
        category_definitions=my_cats,
        n_clusters=6,
        metric='euclidean',
    )

All plots are saved to the ``output/`` folder defined in config.py.
"""

import io
import os
import sys
import textwrap
from typing import Dict, List, Optional, Tuple, Any, Union

import matplotlib
matplotlib.use('Agg')          # non-interactive backend – works without a display
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import pdist, squareform

import config as _config
from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer
from Dendrogram import Dendrogram


# ═══════════════════════════════════════════════════════════════════════════════
# TEE WRITER — mirrors stdout to a file simultaneously
# ═══════════════════════════════════════════════════════════════════════════════

class _TeeWriter:
    """
    Context manager that transparently duplicates all stdout writes to a file.
    Use as::

        with _TeeWriter(filepath):
            print("hello")   # appears on console AND in the file
    """

    def __init__(self, filepath: str, encoding: str = 'utf-8') -> None:
        self._filepath = filepath
        self._encoding = encoding
        self._file: Optional[io.TextIOWrapper] = None
        self._original_stdout = None

    # noinspection PyAttributeOutsideInit
    def __enter__(self) -> '_TeeWriter':
        os.makedirs(os.path.dirname(self._filepath) or '.', exist_ok=True)
        self._file = open(self._filepath, 'w', encoding=self._encoding)
        self._original_stdout = sys.stdout
        sys.stdout = self
        return self

    def __exit__(self, *_) -> None:
        sys.stdout = self._original_stdout
        if self._file:
            self._file.close()
            self._file = None

    # --- file-like interface (required by sys.stdout replacement) -------------

    def write(self, text: str) -> int:
        self._original_stdout.write(text)
        if self._file:
            self._file.write(text)
        return len(text)

    def flush(self) -> None:
        self._original_stdout.flush()
        if self._file:
            self._file.flush()

    @property
    def encoding(self) -> str:
        return self._encoding

# ═══════════════════════════════════════════════════════════════════════════════
# DEFAULT CONFIGURATION  (used when running this file directly)
# ═══════════════════════════════════════════════════════════════════════════════

_DEFAULT_CSV_FILE                    = "patch_16.24.1_champStats.csv"
_DEFAULT_N_CLUSTERS                  = 7
_DEFAULT_SUBCLUSTER_DEPTH            = 3
_DEFAULT_METRIC                      = 'euclidean'
_DEFAULT_NORM_METHOD                 = 'minmax_positive'
_DEFAULT_SAMPLE_PAIRS                = 10
_DEFAULT_N_SUBCLUSTERS               = None
_DEFAULT_MAX_SUB_PER_LVL             = 4
_DEFAULT_DENDROGRAM_TITLE            = "Dataset — Full Dendrogram"
_DEFAULT_DENDROGRAM_SAVE             = "analysis_full_dendrogram"
# Number of top/bottom correlated feature pairs shown in Section 3
_DEFAULT_TOP_PAIRS                   = 5
# Number of random entities to include in the pairwise cosine similarity heatmap (10c)
_DEFAULT_N_PAIRS                     = 40
# When a dendrogram label represents multiple items (e.g. "Ryze (+2)"),
# abbreviate the name by removing vowels if the multiplicity group is at most
# this threshold (0 or negative = never abbreviate; None = always abbreviate)
_DEFAULT_DENDROGRAM_SHORT_LABEL_MAX  = 3
# Optional pinned entity list for the pairwise cosine similarity heatmap.
# If provided these entities are always included; random fill reaches N_PAIRS total.
# None means purely random selection up to N_PAIRS.
_DEFAULT_HEATMAP_ENTITIES: Optional[List[str]] = None

_DEFAULT_CATEGORY_DEFINITIONS = {
    'Health':        [(0, 2), (10, 12)],
    'Mana':          [(2, 4), (12, 14)],
    'Mobility':      (4, 5),
    'Defense':       (5, 9),
    'Attack Range':  (9, 10),
    'Attack':        (14, 18),
}

_CATEGORY_COLOR_PALETTE = [
    '#E69F00', '#56B4E9', '#009E73', '#F0E442',
    '#0072B2', '#D55E00', '#CC79A7', '#000000',
]

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _banner(title: str, char: str = '=', width: int = 80) -> None:
    print(f"\n{char * width}")
    print(title.center(width))
    print(char * width)


def _sub_banner(title: str) -> None:
    print(f"\n{'─' * 80}")
    print(f"  {title}")
    print(f"{'─' * 80}")


def _wrap(text: str, indent: int = 2) -> str:
    prefix = ' ' * indent
    return textwrap.fill(text, width=100, initial_indent=prefix,
                         subsequent_indent=prefix)


def _ensure_output(out_dir: str = "") -> None:
    os.makedirs(out_dir or _config.OUTPUT_DIR, exist_ok=True)


def _save_fig(filename: str, out_dir: str = "") -> None:
    base = out_dir or _config.OUTPUT_DIR
    path = os.path.join(base, filename)
    plt.savefig(path, dpi=_config.PLOT_DPI, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved  →  {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — RAW DATA DUMP
# ═══════════════════════════════════════════════════════════════════════════════

def _print_raw_data(az: MultiDimensionalAnalyzer, csv_file: str) -> None:
    _banner("SECTION 1 — RAW DATA DUMP")
    print(f"  Dataset  : {csv_file}")
    print(f"  Entities : {len(az.data)}")
    print(f"  Features : {len(az.headers)}")
    # Build column widths: entity name column is 30 chars; each feature is
    # max(len(header), 8) wide so the separator dashes align with the header text.
    col_widths = [max(len(h), 8) for h in az.headers]
    header_row = f"  {'Entity':<30} " + "  ".join(f"{h:>{w}}" for h, w in zip(az.headers, col_widths))
    sep_row    = f"  {'─' * 30} " + "  ".join("─" * w for w in col_widths)
    print(f"\n{header_row}")
    print(sep_row)
    for name in sorted(az.data.keys()):
        vec  = az.data[name]
        vals = "  ".join(f"{v:>{w}.2f}" for v, w in zip(vec, col_widths))
        print(f"  {name:<30} {vals}")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — FORMATTED FEATURE SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════

def _print_formatted_summary(az: MultiDimensionalAnalyzer) -> Dict[str, Dict[str, float]]:
    _banner("SECTION 2 — FORMATTED FEATURE SUMMARY TABLE")

    vectors = np.array(list(az.data.values()))
    stats: Dict[str, Dict[str, float]] = {}

    header = (f"  {'Feature':<28} {'Mean':>10} {'Std':>10} {'Min':>10} "
              f"{'Max':>10} {'Median':>10} {'Range':>10}")
    print(header)
    print(f"  {'─' * 28} {'─' * 10} {'─' * 10} {'─' * 10} "
          f"{'─' * 10} {'─' * 10} {'─' * 10}")

    for i, feat in enumerate(az.headers):
        col    = vectors[:, i]
        mean   = float(np.mean(col))
        std    = float(np.std(col))
        mn     = float(np.min(col))
        mx     = float(np.max(col))
        median = float(np.median(col))
        rng    = mx - mn
        stats[feat] = dict(mean=mean, std=std, min=mn, max=mx, median=median, range=rng)
        print(f"  {feat:<28} {mean:>10.3f} {std:>10.3f} {mn:>10.3f} "
              f"{mx:>10.3f} {median:>10.3f} {rng:>10.3f}")

    return stats


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — GLOBAL STATISTICS & OUTLIERS
# ═══════════════════════════════════════════════════════════════════════════════

def _print_global_statistics(az: MultiDimensionalAnalyzer,
                              feat_stats: Dict[str, Dict[str, float]],
                              top_pairs: int = 5) -> None:
    _banner("SECTION 3 — GLOBAL STATISTICS & OUTLIER REPORT")
    print(_wrap(
        "This section provides descriptive statistics for each feature across all entities. "
        "'Std' (standard deviation) measures how spread out values are — a high std means "
        "entities vary widely on that feature. 'Range' is simply max minus min. "
        "The 'raw L2 norm' is the Euclidean length of an entity's raw (un-normalised) feature "
        "vector — it reflects the overall magnitude across all stats. Entities with a larger "
        "raw L2 norm have higher absolute numbers on many features simultaneously. "
        "The Outlier Report (3σ rule) flags any entity whose value on a feature is more than "
        "3 standard deviations away from the dataset mean for that feature — these are "
        "statistically unusual values. The z-score shown in parentheses indicates exactly how "
        "many standard deviations above or below the mean the value sits. "
        "The Feature Correlation Summary reports Pearson r values between pairs of features. "
        "r = +1.0 is a perfect positive correlation (both rise together), r = -1.0 is perfect "
        "negative (one rises as the other falls), and r ≈ 0 means the two features are "
        "essentially unrelated to each other."
    ))

    vectors = np.array(list(az.data.values()))
    names   = list(az.data.keys())
    n_ent   = len(names)
    n_feat  = len(az.headers)

    print(f"\n  Total entities         : {n_ent}")
    print(f"  Total features         : {n_feat}")
    print(f"  Feature × entity matrix: {n_ent} × {n_feat}")

    by_std = sorted(feat_stats.items(), key=lambda x: x[1]['std'], reverse=True)
    print(f"\n  Top-{top_pairs} most variable features (highest std):")
    for feat, s in by_std[:top_pairs]:
        print(f"    {feat:<30} std={s['std']:.4f}  range={s['range']:.4f}")

    print(f"\n  Top-{top_pairs} least variable features (lowest std):")
    for feat, s in by_std[-top_pairs:]:
        print(f"    {feat:<30} std={s['std']:.4f}  range={s['range']:.4f}")

    norms       = np.linalg.norm(vectors, axis=1)
    norm_sorted = sorted(zip(names, norms), key=lambda x: x[1], reverse=True)
    print(f"\n  Top-{top_pairs} entities by overall feature magnitude (raw L2 norm):")
    print(f"  (The raw L2 norm is the Euclidean length of the un-normalised feature vector.")
    print(f"   Higher = larger absolute stat values across all features simultaneously.)")
    for n, v in norm_sorted[:top_pairs]:
        print(f"    {n:<30} L2={v:.2f}")
    print(f"\n  Bottom-{top_pairs} entities by overall feature magnitude:")
    for n, v in norm_sorted[-top_pairs:]:
        print(f"    {n:<30} L2={v:.2f}")

    means = np.mean(vectors, axis=0)
    stds  = np.std(vectors, axis=0)
    stds  = np.where(stds == 0, 1, stds)
    z     = np.abs((vectors - means) / stds)
    print(f"\n  Outlier report (entities with at least one feature > 3σ from mean):")
    print(f"  (3σ rule: a z-score > 3.0 means the value is more than 3 standard deviations")
    print(f"   from the feature's dataset mean — a statistically rare occurrence.)")
    found_any = False
    for i, name in enumerate(names):
        flags = [(az.headers[j], float(z[i, j]), float(vectors[i, j]))
                 for j in range(n_feat) if z[i, j] > 3.0]
        if flags:
            found_any = True
            flag_str = "; ".join(
                f"{feat}={val:.2f} (z={zv:.2f})" for feat, zv, val in flags
            )
            print(f"    {name:<30} → {flag_str}")
    if not found_any:
        print("    No entities exceeded the 3σ threshold on any feature.")

    # Exclude zero-variance features from correlation (they produce NaN in corrcoef)
    feat_stds   = np.std(vectors, axis=0)
    valid_mask  = feat_stds > 0
    valid_indices = [i for i, v in enumerate(valid_mask) if v]
    skipped_feats = [az.headers[i] for i, v in enumerate(valid_mask) if not v]

    if skipped_feats:
        print(f"\n  Note: the following feature(s) have zero variance and are excluded from "
              f"the correlation analysis: {', '.join(skipped_feats)}")

    if len(valid_indices) >= 2:
        vectors_valid  = vectors[:, valid_indices]
        headers_valid  = [az.headers[i] for i in valid_indices]
        corr           = np.corrcoef(vectors_valid.T)
        triu           = corr[np.triu_indices(len(valid_indices), k=1)]
        print(f"\n  Feature correlation summary:")
        print(f"  (Pearson r measures linear co-variation between two features, range −1 to +1.")
        print(f"   |r| close to 1 → strong relationship; close to 0 → essentially independent.)")
        print(f"    Mean  |r| = {float(np.mean(np.abs(triu))):.4f}")
        print(f"    Max   |r| = {float(np.max(np.abs(triu))):.4f}")
        print(f"    Min   |r| = {float(np.min(np.abs(triu))):.4f}")

        pairs: List[Tuple[str, str, float]] = []
        for a in range(len(valid_indices)):
            for b in range(a + 1, len(valid_indices)):
                pairs.append((headers_valid[a], headers_valid[b], float(corr[a, b])))
        pairs.sort(key=lambda x: abs(x[2]), reverse=True)
        print(f"\n  Top-{top_pairs} most correlated feature pairs:")
        for fa, fb, r in pairs[:top_pairs]:
            print(f"    {fa:<28} ↔ {fb:<28}  r={r:+.4f}")
        print(f"\n  Top-{top_pairs} least correlated feature pairs (closest to zero):")
        for fa, fb, r in sorted(pairs, key=lambda x: abs(x[2]))[:top_pairs]:
            print(f"    {fa:<28} ↔ {fb:<28}  r={r:+.4f}")
    else:
        print(f"\n  Feature correlation summary: insufficient non-constant features for correlation analysis.")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — PAIRWISE SIMILARITY SAMPLE
# ═══════════════════════════════════════════════════════════════════════════════

def _print_pairwise_similarity(az: MultiDimensionalAnalyzer,
                                metric: str,
                                sample_pairs: int) -> List[Tuple[str, str, float]]:
    _banner("SECTION 4 — PAIRWISE SIMILARITY SAMPLE")
    print(_wrap(
        f"This section computes the {metric} distance between every pair of entities "
        "using their normalised feature vectors. A smaller distance means the two entities "
        "are more similar (their feature profiles are closer together in the multi-dimensional "
        "space). The 'Most similar pairs' are those whose distance is nearest to zero — they "
        "are almost interchangeable in terms of their stats. The 'Most dissimilar pairs' are "
        "those furthest apart — they represent the two most contrasting archetypes."
        "\n\n"
        "  'Most central entities' are those with the smallest *average* distance to all "
        "other entities — they sit near the centre of the cloud and are the most "
        "representative or 'typical' entries in the dataset. "
        "'Most peripheral entities' have the largest average distance to all others — they "
        "are the most unique or extreme profiles, sitting at the outer edge of the data cloud."
    ))
    print()

    names    = list(az.normalized_data.keys())
    vectors  = np.array([az.normalized_data[n] for n in names])
    dist_mat = squareform(pdist(vectors, metric=metric))

    pairs: List[Tuple[str, str, float]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            pairs.append((names[i], names[j], float(dist_mat[i, j])))
    pairs.sort(key=lambda x: x[2])

    print(f"\n  Most similar pairs (smallest {metric} distance):")
    print(f"  {'#':<4} {'Entity A':<30} {'Entity B':<30} {'Distance':>10}")
    print(f"  {'─' * 4} {'─' * 30} {'─' * 30} {'─' * 10}")
    for rank, (a, b, d) in enumerate(pairs[:sample_pairs], 1):
        print(f"  {rank:<4} {a:<30} {b:<30} {d:>10.4f}")

    print(f"\n  Most dissimilar pairs (largest {metric} distance):")
    print(f"  {'#':<4} {'Entity A':<30} {'Entity B':<30} {'Distance':>10}")
    print(f"  {'─' * 4} {'─' * 30} {'─' * 30} {'─' * 10}")
    for rank, (a, b, d) in enumerate(reversed(pairs[-sample_pairs:]), 1):
        print(f"  {rank:<4} {a:<30} {b:<30} {d:>10.4f}")

    avg_dist = [(names[i], float(np.mean(dist_mat[i]))) for i in range(len(names))]
    avg_dist.sort(key=lambda x: x[1])
    print(f"\n  Most central entities (smallest average distance to all others):")
    for name, d in avg_dist[:sample_pairs]:
        print(f"    {name:<30} avg_dist={d:.4f}")
    print(f"\n  Most peripheral entities (largest average distance to all others):")
    for name, d in avg_dist[-sample_pairs:]:
        print(f"    {name:<30} avg_dist={d:.4f}")

    return pairs   # caller uses these for Section 12


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — FULL CLUSTERING PROFILE
# ═══════════════════════════════════════════════════════════════════════════════

def _print_cluster_profiles(az: MultiDimensionalAnalyzer,
                             clusters: Dict[int, List[str]]) -> None:
    _banner("SECTION 5 — FULL CLUSTER PROFILES")
    print(_wrap(
        "Each cluster profile shows, for every feature, how the cluster's average compares "
        "to the overall dataset average after normalisation to [0, 1]. "
        "Column meanings:"
    ))
    print(_wrap(
        "  • Cluster Mean  — average normalised value of that feature across all cluster members."
    ))
    print(_wrap(
        "  • Cluster Std   — standard deviation within the cluster; low = members agree on "
        "this feature, high = members vary widely."
    ))
    print(_wrap(
        "  • Dataset Mean  — average normalised value of that feature across the entire dataset."
    ))
    print(_wrap(
        "  • Deviation     — absolute difference between Cluster Mean and Dataset Mean; "
        "larger values indicate the feature is a stronger distinguishing characteristic "
        "of this cluster."
    ))
    print(_wrap(
        "  • Dir           — ▲ if the cluster mean is above the dataset mean (entities in "
        "this cluster have relatively high values for this feature), ▼ if below."
    ))
    print(_wrap(
        "Rows are sorted by Deviation (most distinctive features first). "
        "The 'Per-category centroid norms' show the L2 norm of the cluster's average vector "
        "within each named category — a larger norm means the cluster has stronger "
        "values in that category's features."
    ))
    print()

    all_vecs = np.array(list(az.normalized_data.values()))
    all_mean = np.mean(all_vecs, axis=0)
    n_ent    = len(az.normalized_data)

    for cid in sorted(clusters.keys()):
        members = clusters[cid]
        _sub_banner(f"Cluster {cid}  ({len(members)} members,  "
                    f"{100.0 * len(members) / n_ent:.1f}% of dataset)")
        print(f"  Members: {', '.join(sorted(members))}\n")

        vecs       = np.array([az.normalized_data[m] for m in members])
        c_mean     = np.mean(vecs, axis=0)
        c_std      = np.std(vecs, axis=0)
        deviations = np.abs(c_mean - all_mean)
        idx_sorted = np.argsort(deviations)[::-1]

        print(f"  {'Feature':<28} {'Cluster Mean':>14} {'Cluster Std':>13} "
              f"{'Dataset Mean':>14} {'Deviation':>12} {'Dir':>4}")
        print(f"  {'─' * 28} {'─' * 14} {'─' * 13} {'─' * 14} {'─' * 12} {'─' * 4}")
        for idx in idx_sorted:
            feat      = az.headers[idx]
            direction = '▲' if c_mean[idx] > all_mean[idx] else '▼'
            print(f"  {feat:<28} {c_mean[idx]:>14.4f} {c_std[idx]:>13.4f} "
                  f"{all_mean[idx]:>14.4f} {deviations[idx]:>12.4f} {direction:>4}")

        # ── Actual (raw) values table ─────────────────────────────────────────
        raw_vecs   = np.array([az.data[m] for m in members])
        raw_mean   = np.mean(raw_vecs, axis=0)
        raw_std    = np.std(raw_vecs, axis=0)
        all_raw    = np.array(list(az.data.values()))
        all_raw_mean = np.mean(all_raw, axis=0)
        raw_devs   = np.abs(raw_mean - all_raw_mean)
        raw_sorted = np.argsort(raw_devs)[::-1]

        print(f"\n  Actual values for Cluster {cid} (raw, un-normalised):")
        print(f"  {'Feature':<28} {'Cluster Mean':>14} {'Cluster Std':>13} "
              f"{'Dataset Mean':>14} {'Deviation':>12} {'Dir':>4}")
        print(f"  {'─' * 28} {'─' * 14} {'─' * 13} {'─' * 14} {'─' * 12} {'─' * 4}")
        for idx in raw_sorted:
            feat      = az.headers[idx]
            direction = '▲' if raw_mean[idx] > all_raw_mean[idx] else '▼'
            print(f"  {feat:<28} {raw_mean[idx]:>14.4f} {raw_std[idx]:>13.4f} "
                  f"{all_raw_mean[idx]:>14.4f} {raw_devs[idx]:>12.4f} {direction:>4}")

        if az.has_categories:
            print(f"\n  Per-category centroid norms for Cluster {cid}:")
            for cat, cat_data in az.category_normalized_data.items():
                cat_vecs = [np.array(cat_data[m]) for m in members if m in cat_data]
                if cat_vecs:
                    cat_centroid = np.mean(cat_vecs, axis=0)
                    print(f"    {cat:<20} norm={np.linalg.norm(cat_centroid):.4f}")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — PER-CATEGORY CLUSTERING
# ═══════════════════════════════════════════════════════════════════════════════

def _print_category_clusters(category_clusters: Dict[str, Dict[int, List[str]]]) -> None:
    _banner("SECTION 6 — PER-CATEGORY CLUSTERING")
    for cat, cat_clusters in category_clusters.items():
        _sub_banner(f"Category: {cat}")
        for cid in sorted(cat_clusters.keys()):
            members = cat_clusters[cid]
            print(f"  Cluster {cid} ({len(members)} members): {', '.join(sorted(members))}")
        print()


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — SUB-CLUSTER HIERARCHY
# ═══════════════════════════════════════════════════════════════════════════════

def _format_subcluster_pretty(subcluster_tree: Dict[int, Any]) -> None:
    """
    Print a visually enhanced, reader-friendly version of the sub-cluster hierarchy.
    Each cluster is shown as a box with its members listed, then indented sub-clusters
    follow in a tree-like fashion using box-drawing characters.
    """
    BOX_H  = "─"
    BOX_TL = "┌"
    BOX_BL = "└"
    PIPE   = "│"
    TEE    = "├"
    END    = "└"

    def _box(label: str, members: List[str], indent: str, is_leaf: bool) -> None:
        count    = len(members)
        title    = f" [{label}]  {count} member{'s' if count != 1 else ''} "
        width    = max(len(title) + 4, 50)
        top_line = BOX_TL + BOX_H * width + "┐"
        bot_line = BOX_BL + BOX_H * width + "┘"
        # members wrapped to fit inside box
        body_lines = []
        line_buf   = "  "
        for m in sorted(members):
            if len(line_buf) + len(m) + 2 > width - 1:
                body_lines.append(line_buf.rstrip(", "))
                line_buf = "  " + m + ", "
            else:
                line_buf += m + ", "
        if line_buf.strip().rstrip(","):
            body_lines.append(line_buf.rstrip(", "))

        print(f"{indent}{top_line}")
        print(f"{indent}{PIPE} {title:<{width}} {PIPE}")
        print(f"{indent}{PIPE} {BOX_H * width} {PIPE}")
        for bl in body_lines:
            print(f"{indent}{PIPE} {bl:<{width}} {PIPE}")
        print(f"{indent}{bot_line}")

    def _recurse(node: Dict, label: str, indent: str, connector: str) -> None:
        members = node['members']
        sub     = node['subclusters']
        prefix  = indent + connector
        _box(label, members, prefix, not sub)
        if sub:
            child_ids = sorted(sub.keys())
            for i, sid in enumerate(child_ids):
                is_last   = (i == len(child_ids) - 1)
                new_conn  = f"  {END}── " if is_last else f"  {TEE}── "
                new_indent = indent + connector + ("     " if is_last else f"  {PIPE}  ")
                _recurse(sub[sid], f"{label}.{sid}", indent + connector, new_conn)

    for cid in sorted(subcluster_tree.keys()):
        _recurse(subcluster_tree[cid], str(cid), "", "")
        print()


def _print_subcluster_hierarchy(subcluster_tree: Dict[int, Any],
                                 depth: int) -> None:
    _banner(f"SECTION 7 — SUB-CLUSTER HIERARCHY (depth {depth})")

    def _recurse(node: Dict, label: str, indent: str) -> None:
        members = node['members']
        sub     = node['subclusters']
        if not sub:
            print(f"{indent}[{label}] ({len(members)} members): {', '.join(sorted(members))}")
        else:
            print(f"{indent}[{label}] ({len(members)} members total)")
            for sid in sorted(sub.keys()):
                _recurse(sub[sid], f"{label}.{sid}", indent + "  └─ ")

    for cid in sorted(subcluster_tree.keys()):
        _recurse(subcluster_tree[cid], str(cid), "")

    # ── Pretty-printed viewer-friendly version ────────────────────────────────
    print()
    _sub_banner("Sub-Cluster Hierarchy — Enhanced View")
    print(_wrap(
        "The boxes below show each cluster and sub-cluster. Each box contains the label "
        "[X.Y.Z], the member count, and the sorted list of entities that belong to that node. "
        "Indentation shows parent-child relationships — sub-clusters are shown below and "
        "indented relative to their parent."
    ))
    print()
    _format_subcluster_pretty(subcluster_tree)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — CROSS-CATEGORY PATTERNS
# ═══════════════════════════════════════════════════════════════════════════════

def _print_cross_category_patterns(az: MultiDimensionalAnalyzer,
                                    category_clusters: Dict[str, Dict[int, List[str]]]) -> None:
    _banner("SECTION 8 — CROSS-CATEGORY PATTERNS")
    print(_wrap(
        "This section measures how consistently two category-level clusterings agree with "
        "each other. The 'Consistency' (also called the overlap score or Rand-like index) "
        "is computed by examining every pair of entities and checking whether they are "
        "grouped together in BOTH category clusterings, or separated in both. "
        "A score of 1.0 means perfect agreement — any two entities that share a cluster "
        "under Category A also share a cluster under Category B. "
        "A score of 0.5 is chance-level (random). "
        "A high consistency between two categories means the data behaves similarly when "
        "viewed through either lens — entities that are alike in one dimension also tend "
        "to be alike in the other. "
        "A low consistency means the two categories capture largely independent aspects of "
        "the data — knowing an entity's group in Category A tells you little about where "
        "it will land in Category B."
    ))
    print()

    cats = list(category_clusters.keys())
    if len(cats) < 2:
        print("  Not enough categories for cross-category analysis.")
        return

    print(f"  {'Category A':<22} {'Category B':<22} {'Consistency':>12}")
    print(f"  {'─' * 22} {'─' * 22} {'─' * 12}")
    for i, c1 in enumerate(cats):
        for c2 in cats[i + 1:]:
            score = az._calculate_cluster_overlap(category_clusters[c1],
                                                  category_clusters[c2])
            agreement = ("high" if score >= 0.75 else
                         "moderate" if score >= 0.50 else "low")
            print(f"  {c1:<22} {c2:<22} {score:>12.4f}  ({agreement})")

    # ── Category-level Pearson correlation ────────────────────────────────────
    # Compute the Pearson r between every pair of category score vectors, where
    # each category's "score vector" is the per-entity L2 norm of that entity's
    # normalised category feature vector.  A high r means entities with strong
    # values in Category A also tend to have strong values in Category B.
    if az.has_categories and len(cats) >= 2:
        print()
        _sub_banner("Category-Level Pearson Correlation")
        print(_wrap(
            "This sub-section computes the Pearson r between every pair of categories "
            "using each entity's category strength score — defined as the L2 norm of "
            "that entity's normalised category feature vector. "
            "A high r means entities that score strongly in one category also tend to "
            "score strongly in the other (correlated design axes). "
            "A low or negative r means the two categories are largely independent or "
            "even trade off against each other. "
            "r = +1.0 is perfect positive correlation; r = −1.0 is perfect negative; "
            "r ≈ 0 means essentially no linear relationship."
        ))
        print()

        entity_names = list(az.normalized_data.keys())

        # Build a matrix: rows = entities, cols = categories
        cat_score_matrix: Dict[str, List[float]] = {}
        for cat in cats:
            cat_data = az.category_normalized_data.get(cat, {})
            scores = []
            for name in entity_names:
                if name in cat_data:
                    scores.append(float(np.linalg.norm(cat_data[name])))
                else:
                    scores.append(0.0)
            cat_score_matrix[cat] = scores

        # Compute pairwise Pearson r between all category score vectors
        cat_corr_pairs: List[Tuple[str, str, float]] = []
        for i, c1 in enumerate(cats):
            for c2 in cats[i + 1:]:
                v1 = np.array(cat_score_matrix[c1])
                v2 = np.array(cat_score_matrix[c2])
                if np.std(v1) > 0 and np.std(v2) > 0:
                    r = float(np.corrcoef(v1, v2)[0, 1])
                else:
                    r = 0.0
                cat_corr_pairs.append((c1, c2, r))

        cat_corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)

        print(f"  {'Category A':<22} {'Category B':<22} {'Pearson r':>10}  Interpretation")
        print(f"  {'─' * 22} {'─' * 22} {'─' * 10}  {'─' * 30}")
        for c1, c2, r in cat_corr_pairs:
            if abs(r) >= 0.7:
                interp = "strong"
            elif abs(r) >= 0.4:
                interp = "moderate"
            elif abs(r) >= 0.2:
                interp = "weak"
            else:
                interp = "negligible"
            direction = "positive" if r >= 0 else "negative"
            print(f"  {c1:<22} {c2:<22} {r:>+10.4f}  ({interp} {direction})")

        if cat_corr_pairs:
            strongest = cat_corr_pairs[0]
            weakest   = min(cat_corr_pairs, key=lambda x: abs(x[2]))
            print()
            print(_wrap(
                f"The most correlated category pair is '{strongest[0]}' and "
                f"'{strongest[1]}' (r = {strongest[2]:+.4f}): entities that rank high on "
                f"one of these dimensions tend to rank "
                f"{'similarly' if strongest[2] > 0 else 'inversely'} on the other."
            ))
            print(_wrap(
                f"The least correlated pair is '{weakest[0]}' and '{weakest[1]}' "
                f"(r = {weakest[2]:+.4f}): these two categories are essentially "
                f"independent design axes."
            ))


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 9 — FEATURE IMPORTANCE BY CLUSTER
# ═══════════════════════════════════════════════════════════════════════════════

def _print_feature_importance(az: MultiDimensionalAnalyzer,
                               clusters: Dict[int, List[str]]) -> None:
    _banner("SECTION 9 — FEATURE IMPORTANCE BY CLUSTER")
    print(_wrap(
        "Feature importance here is defined as the absolute difference between a cluster's "
        "mean normalised value for a feature and the overall dataset mean for that feature. "
        "A high importance score means the cluster is particularly distinctive on that "
        "dimension — its members have notably higher or lower values compared to the rest "
        "of the dataset. Features near the top of the list are the defining characteristics "
        "of that cluster. Features at the bottom are essentially the same as the dataset "
        "average and do not help distinguish the cluster from the rest. "
        "The bar chart (█) next to each score gives a quick visual sense of the magnitude."
    ))
    print()

    for cid in sorted(clusters.keys()):
        importance = az.analyze_feature_importance(cid, clusters)
        _sub_banner(f"Cluster {cid}  ({len(clusters[cid])} members)")
        print(f"  {'Rank':<6} {'Feature':<30} {'Importance Score':>18}")
        print(f"  {'─' * 6} {'─' * 30} {'─' * 18}")
        for rank, (feat, score) in enumerate(importance.items(), 1):
            bar = '█' * min(int(score * 50), 30)
            print(f"  {rank:<6} {feat:<30} {score:>18.6f}  {bar}")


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

    # ── 10a. Feature Correlation Heatmap ──────────────────────────────────────
    print("\n  10a. Feature correlation heatmap …")
    vectors = np.array(list(az.data.values()))
    corr    = np.corrcoef(vectors.T)
    n_feat  = len(az.headers)

    fig, ax = plt.subplots(figsize=(max(10, n_feat * 0.6), max(8, n_feat * 0.5)))
    im = ax.imshow(corr, aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, label='Pearson r')
    ax.set_xticks(range(n_feat))
    ax.set_yticks(range(n_feat))
    ax.set_xticklabels(az.headers, rotation=45, ha='right', fontsize=7)
    ax.set_yticklabels(az.headers, fontsize=7)
    ax.set_title("Feature Correlation Heatmap", fontsize=14, pad=12)
    for r in range(n_feat):
        for c in range(n_feat):
            val   = corr[r, c]
            color = 'white' if abs(val) > 0.6 else 'black'
            ax.text(c, r, f"{val:.2f}", ha='center', va='center',
                    fontsize=5, color=color)
    plt.tight_layout()
    _save_fig("heatmap_feature_correlation.png", out_dir)

    # ── 10b. Cluster Membership Heatmap ───────────────────────────────────────
    print("\n  10b. Cluster membership heatmap …")
    entity_order: List[str] = []
    cluster_boundaries: List[Tuple[int, int, int]] = []
    for cid in sorted(clusters.keys()):
        start = len(entity_order)
        entity_order.extend(sorted(clusters[cid]))
        cluster_boundaries.append((start, len(entity_order), cid))

    norm_vecs = np.array([az.normalized_data[e] for e in entity_order])
    n_ent = len(entity_order)

    # Sizing: each entity gets ~0.22 inches of height; each feature ~0.55 inches
    # of width.  Clamp to sensible minimums so the image is never tiny.
    cell_h   = 0.22          # inches per entity row
    cell_w   = 0.55          # inches per feature column
    y_label_w = 2.0          # inches reserved for entity name labels on the left
    cbar_w    = 0.8          # inches reserved for the colour-bar on the right
    fig_h = max(8, n_ent * cell_h)
    fig_w = max(8, n_feat * cell_w + y_label_w + cbar_w)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(norm_vecs, aspect='auto', cmap='viridis',
                   interpolation='nearest', vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label='Normalised value [0,1]', fraction=0.03, pad=0.02)

    # X axis → features
    feat_fs = max(5, min(9, int(200 / max(n_feat, 1))))
    ax.set_xticks(range(n_feat))
    ax.set_xticklabels(az.headers, rotation=45, ha='right', fontsize=feat_fs)
    ax.xaxis.set_ticks_position('bottom')

    # Y axis → entities
    ent_fs = max(4, min(8, int(400 / max(n_ent, 1))))
    ax.set_yticks(range(n_ent))
    ax.set_yticklabels(entity_order, fontsize=ent_fs)

    # Cluster separator lines and inline labels (drawn in axes-fraction coords
    # so they never push the figure boundary out of shape)
    palette = _CATEGORY_COLOR_PALETTE
    for start, end, cid in cluster_boundaries:
        color = palette[(cid - 1) % len(palette)]
        if start > 0:
            ax.axhline(start - 0.5, color=color, linewidth=1.5, linestyle='--', alpha=0.8)
        mid_y = (start + end - 1) / 2.0
        # Place cluster label just to the right of the last feature column
        ax.annotate(
            f" C{cid}",
            xy=(n_feat - 0.5, mid_y),
            xytext=(n_feat + 0.1, mid_y),
            fontsize=max(6, feat_fs),
            color=color,
            fontweight='bold',
            va='center',
            ha='left',
            annotation_clip=False,
        )

    ax.set_title("Cluster Membership Heatmap (entities × features, sorted by cluster)",
                 fontsize=11, pad=12)
    plt.tight_layout()
    _save_fig("heatmap_cluster_membership.png", out_dir)

    # ── 10b_raw. Raw-value Cluster Membership Heatmaps (one per dataset) ─────
    print("\n  10b_raw. Raw-value cluster membership heatmaps …")
    for ds_idx, ds in enumerate(_datasets):
        # Determine a filename suffix that identifies the dataset.
        # Use the index only when there are multiple datasets to avoid
        # cluttering single-dataset runs.
        ds_suffix = f"_ds{ds_idx}" if len(_datasets) > 1 else ""

        # Build entity ordering (use the same cluster order as above)
        raw_entity_order: List[str] = []
        raw_cluster_boundaries: List[Tuple[int, int, int]] = []
        for cid in sorted(clusters.keys()):
            start = len(raw_entity_order)
            raw_entity_order.extend(sorted(clusters[cid]))
            raw_cluster_boundaries.append((start, len(raw_entity_order), cid))

        # Only keep entities present in this dataset
        raw_entity_order = [e for e in raw_entity_order if e in ds.data]
        if not raw_entity_order:
            continue

        raw_vecs = np.array([ds.data[e] for e in raw_entity_order])
        n_raw_ent  = len(raw_entity_order)
        n_raw_feat = len(ds.headers)

        # Determine color-scale bounds from the actual data
        raw_vmin = float(np.min(raw_vecs))
        raw_vmax = float(np.max(raw_vecs))

        raw_fig_h = max(8, n_raw_ent * cell_h)
        raw_fig_w = max(8, n_raw_feat * cell_w + y_label_w + cbar_w)

        fig, ax = plt.subplots(figsize=(raw_fig_w, raw_fig_h))
        im = ax.imshow(raw_vecs, aspect='auto', cmap='viridis',
                       interpolation='nearest', vmin=raw_vmin, vmax=raw_vmax)
        plt.colorbar(im, ax=ax, label=f'Raw value [{raw_vmin:.0f},{raw_vmax:.0f}]',
                     fraction=0.03, pad=0.02)

        raw_feat_fs = max(5, min(9, int(200 / max(n_raw_feat, 1))))
        ax.set_xticks(range(n_raw_feat))
        ax.set_xticklabels(ds.headers, rotation=45, ha='right', fontsize=raw_feat_fs)
        ax.xaxis.set_ticks_position('bottom')

        raw_ent_fs = max(4, min(8, int(400 / max(n_raw_ent, 1))))
        ax.set_yticks(range(n_raw_ent))
        ax.set_yticklabels(raw_entity_order, fontsize=raw_ent_fs)

        palette = _CATEGORY_COLOR_PALETTE
        for start, end, cid in raw_cluster_boundaries:
            # Only annotate boundaries within the filtered entity list
            # (some entities may be absent in this dataset)
            color = palette[(cid - 1) % len(palette)]
            if start > 0:
                ax.axhline(start - 0.5, color=color, linewidth=1.5,
                           linestyle='--', alpha=0.8)
            mid_y = (start + end - 1) / 2.0
            ax.annotate(
                f" C{cid}",
                xy=(n_raw_feat - 0.5, mid_y),
                xytext=(n_raw_feat + 0.1, mid_y),
                fontsize=max(6, raw_feat_fs),
                color=color,
                fontweight='bold',
                va='center',
                ha='left',
                annotation_clip=False,
            )

        ax.set_title(
            "Cluster Membership Heatmap — Raw Values (entities × features, sorted by cluster)",
            fontsize=11, pad=12)
        plt.tight_layout()
        _save_fig(f"heatmap_cluster_membership_raw{ds_suffix}.png", out_dir)

    # ── 10c. Pairwise Cosine Similarity Heatmap ───────────────────────────────
    print("\n  10c. Pairwise cosine similarity heatmap …")
    all_names        = sorted(az.normalized_data.keys())
    n_pairs          = getattr(_generate_heatmaps, '_n_pairs',          _DEFAULT_N_PAIRS)
    pinned_entities  = getattr(_generate_heatmaps, '_heatmap_entities', _DEFAULT_HEATMAP_ENTITIES)

    # Build the sample list: pinned first (validated), then random fill up to n_pairs
    if pinned_entities:
        # Keep only valid names (entities that actually exist in the dataset)
        pinned_valid = [e for e in pinned_entities if e in az.normalized_data]
        if len(pinned_valid) < len(pinned_entities):
            missing = [e for e in pinned_entities if e not in az.normalized_data]
            print(f"  ⚠ Heatmap: {len(missing)} pinned entity/entities not found and "
                  f"will be skipped: {', '.join(missing)}")
    else:
        pinned_valid = []

    if len(pinned_valid) >= n_pairs:
        # Pinned list already meets or exceeds n_pairs → use the first n_pairs pinned
        sample_names = pinned_valid[:n_pairs]
    elif len(all_names) <= n_pairs and not pinned_valid:
        # Entire dataset fits — use everything
        sample_names = all_names
    else:
        # Fill remaining slots with random entities not already in the pinned list
        remaining_pool = [n for n in all_names if n not in set(pinned_valid)]
        slots_needed   = n_pairs - len(pinned_valid)
        if slots_needed > 0 and remaining_pool:
            rng        = np.random.default_rng(seed=None)  # no fixed seed — varies each run
            fill_count = min(slots_needed, len(remaining_pool))
            fill_idx   = rng.choice(len(remaining_pool), size=fill_count, replace=False)
            random_fill = [remaining_pool[i] for i in sorted(fill_idx)]
        else:
            random_fill = []
        sample_names = pinned_valid + random_fill

    samp_vecs = np.array([az.normalized_data[n] for n in sample_names])
    norms_s   = np.linalg.norm(samp_vecs, axis=1, keepdims=True)
    norms_s   = np.where(norms_s == 0, 1e-10, norms_s)
    sim_mat   = (samp_vecs / norms_s) @ (samp_vecs / norms_s).T
    sim_mat   = np.clip(sim_mat, -1, 1)
    n_samp    = len(sample_names)
    fig_sz    = max(10, n_samp * 0.17)
    fig, ax   = plt.subplots(figsize=(fig_sz, fig_sz))
    im = ax.imshow(sim_mat, aspect='auto', cmap='plasma', vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, label='Cosine similarity')
    tick_fs = max(4, 7 - n_samp // 15)
    ax.set_xticks(range(n_samp))
    ax.set_yticks(range(n_samp))
    ax.set_xticklabels(sample_names, rotation=90, fontsize=tick_fs)
    ax.set_yticklabels(sample_names, fontsize=tick_fs)
    title_suf = f"(random sample of {n_samp})" if n_samp < len(all_names) else ""
    ax.set_title(f"Pairwise Cosine Similarity Heatmap {title_suf}", fontsize=11, pad=12)
    plt.tight_layout()
    _save_fig("heatmap_pairwise_similarity.png", out_dir)

    # ── 10d. Per-category cluster centroid heatmap ────────────────────────────
    if az.has_categories:
        print("\n  10d. Per-category cluster centroid heatmap …")
        cats = list(az.category_definitions.keys())
        mat  = np.zeros((len(clusters), len(cats)))
        for ci, cid in enumerate(sorted(clusters.keys())):
            members = clusters[cid]
            for catj, cat in enumerate(cats):
                cat_data = az.category_normalized_data.get(cat, {})
                vecs_c = [np.array(cat_data[m]) for m in members if m in cat_data]
                if vecs_c:
                    mat[ci, catj] = float(np.linalg.norm(np.mean(vecs_c, axis=0)))
        fig, ax = plt.subplots(figsize=(max(6, len(cats) * 1.1),
                                        max(4, len(clusters) * 0.7)))
        im = ax.imshow(mat, aspect='auto', cmap='YlOrRd', vmin=0)
        plt.colorbar(im, ax=ax, label='Centroid L2 norm')
        ax.set_xticks(range(len(cats)))
        ax.set_yticks(range(len(clusters)))
        ax.set_xticklabels(cats, rotation=35, ha='right', fontsize=9)
        ax.set_yticklabels([f"Cluster {cid}" for cid in sorted(clusters.keys())],
                           fontsize=9)
        for ci in range(mat.shape[0]):
            for catj in range(mat.shape[1]):
                ax.text(catj, ci, f"{mat[ci, catj]:.3f}", ha='center', va='center',
                        fontsize=8, color='black')
        ax.set_title("Per-category centroid norms by cluster", fontsize=11, pad=10)
        plt.tight_layout()
        _save_fig("heatmap_category_cluster_centroids.png", out_dir)

        # ── 10d_raw. Raw per-category centroid norms heatmap (one per dataset) ─
        print("\n  10d_raw. Raw per-category cluster centroid heatmaps …")
        for ds_idx, ds in enumerate(_datasets):
            if not ds.has_categories:
                continue
            ds_suffix = f"_ds{ds_idx}" if len(_datasets) > 1 else ""
            cats_ds = list(ds.category_definitions.keys())
            mat_raw = np.zeros((len(clusters), len(cats_ds)))
            for ci, cid in enumerate(sorted(clusters.keys())):
                members_cid = clusters[cid]
                for catj, cat in enumerate(cats_ds):
                    cat_raw_ds = ds.category_data.get(cat, {})
                    vecs_raw_c = [np.array(cat_raw_ds[m]) for m in members_cid if m in cat_raw_ds]
                    if vecs_raw_c:
                        mat_raw[ci, catj] = float(np.linalg.norm(np.mean(vecs_raw_c, axis=0)))
            fig, ax = plt.subplots(figsize=(max(6, len(cats_ds) * 1.1),
                                            max(4, len(clusters) * 0.7)))
            im = ax.imshow(mat_raw, aspect='auto', cmap='YlOrRd', vmin=0)
            plt.colorbar(im, ax=ax, label='Centroid L2 norm (raw)')
            ax.set_xticks(range(len(cats_ds)))
            ax.set_yticks(range(len(clusters)))
            ax.set_xticklabels(cats_ds, rotation=35, ha='right', fontsize=9)
            ax.set_yticklabels([f"Cluster {cid}" for cid in sorted(clusters.keys())],
                               fontsize=9)
            for ci in range(mat_raw.shape[0]):
                for catj in range(mat_raw.shape[1]):
                    ax.text(catj, ci, f"{mat_raw[ci, catj]:.3f}", ha='center', va='center',
                            fontsize=8, color='black')
            ax.set_title("Per-category centroid norms by cluster (raw values)",
                         fontsize=11, pad=10)
            plt.tight_layout()
            _save_fig(f"heatmap_category_cluster_centroids_raw{ds_suffix}.png", out_dir)

    # ── 10e. Per-category cluster membership heatmaps ─────────────────────────
    if az.has_categories and category_clusters:
        print("\n  10e. Per-category cluster membership heatmaps …")
        for cat, cat_clusters in category_clusters.items():
            cat_data = az.category_normalized_data.get(cat, {})
            if not cat_data:
                continue

            # Build entity ordering sorted by cluster
            entity_order_cat: List[str] = []
            cluster_boundaries_cat: List[Tuple[int, int, int]] = []
            for cid in sorted(cat_clusters.keys()):
                start = len(entity_order_cat)
                entity_order_cat.extend(sorted(cat_clusters[cid]))
                cluster_boundaries_cat.append((start, len(entity_order_cat), cid))

            # Build matrix — only include entities that have category vectors
            valid_entities = [e for e in entity_order_cat if e in cat_data]
            if not valid_entities:
                continue

            cat_vecs = np.array([cat_data[e] for e in valid_entities])
            # Retrieve feature headers for this category
            cat_indices = az._resolve_category_indices(az.category_definitions[cat])
            cat_headers = [az.headers[i] for i in cat_indices if i < len(az.headers)]

            n_ent_cat = len(valid_entities)
            n_feat_cat = cat_vecs.shape[1] if cat_vecs.ndim == 2 else 1

            cell_h_c = 0.22
            cell_w_c = 0.6
            y_label_w_c = 2.0
            cbar_w_c = 0.8
            fig_h_c = max(6, n_ent_cat * cell_h_c)
            fig_w_c = max(6, n_feat_cat * cell_w_c + y_label_w_c + cbar_w_c)

            fig, ax = plt.subplots(figsize=(fig_w_c, fig_h_c))
            im = ax.imshow(cat_vecs, aspect='auto', cmap='viridis',
                           interpolation='nearest', vmin=0, vmax=1)
            plt.colorbar(im, ax=ax, label='Normalised value [0,1]', fraction=0.03, pad=0.02)

            feat_fs_c = max(5, min(9, int(200 / max(n_feat_cat, 1))))
            ax.set_xticks(range(n_feat_cat))
            ax.set_xticklabels(cat_headers, rotation=45, ha='right', fontsize=feat_fs_c)
            ax.xaxis.set_ticks_position('bottom')

            ent_fs_c = max(4, min(8, int(400 / max(n_ent_cat, 1))))
            ax.set_yticks(range(n_ent_cat))
            ax.set_yticklabels(valid_entities, fontsize=ent_fs_c)

            palette = _CATEGORY_COLOR_PALETTE
            for start, end, cid in cluster_boundaries_cat:
                # Adjust boundaries to only count valid entities
                valid_start = sum(1 for e in entity_order_cat[:start] if e in cat_data)
                valid_end = sum(1 for e in entity_order_cat[:end] if e in cat_data)
                color = palette[(cid - 1) % len(palette)]
                if valid_start > 0:
                    ax.axhline(valid_start - 0.5, color=color, linewidth=1.5,
                               linestyle='--', alpha=0.8)
                mid_y = (valid_start + valid_end - 1) / 2.0
                ax.annotate(
                    f" C{cid}",
                    xy=(n_feat_cat - 0.5, mid_y),
                    xytext=(n_feat_cat + 0.1, mid_y),
                    fontsize=max(6, feat_fs_c),
                    color=color,
                    fontweight='bold',
                    va='center',
                    ha='left',
                    annotation_clip=False,
                )

            safe_cat = cat.replace(' ', '_').replace('/', '_')
            ax.set_title(
                f"Cluster Membership Heatmap — {cat} (entities × features, sorted by cluster)",
                fontsize=10, pad=12
            )
            plt.tight_layout()
            _save_fig(f"heatmap_cluster_membership_{safe_cat}.png", out_dir)

    # ── 10e. Per-category cluster membership heatmaps ────────────────────────
    if az.has_categories:
        category_clusters_map = getattr(_generate_heatmaps, '_category_clusters', {})
        for cat in az.category_definitions.keys():
            cat_norm_data = az.category_normalized_data.get(cat, {})
            if not cat_norm_data:
                continue

            cat_clusters = category_clusters_map.get(cat, {})

            # Build entity order sorted by their category cluster (or alphabetically
            # if no category clustering data is available)
            cat_entity_order: List[str] = []
            cat_cluster_boundaries: List[Tuple[int, int, int]] = []
            if cat_clusters:
                for cid in sorted(cat_clusters.keys()):
                    start = len(cat_entity_order)
                    cat_entity_order.extend(sorted(cat_clusters[cid]))
                    cat_cluster_boundaries.append((start, len(cat_entity_order), cid))
            else:
                cat_entity_order = sorted(cat_norm_data.keys())

            # Only keep entities present in this category's normalised data
            cat_entity_order = [e for e in cat_entity_order if e in cat_norm_data]
            if not cat_entity_order:
                continue

            # Determine category feature headers
            from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer as _MDA
            cat_indices = az._resolve_category_indices(az.category_definitions[cat])
            cat_headers = [az.headers[i] for i in cat_indices if i < len(az.headers)]

            cat_norm_vecs = np.array([cat_norm_data[e] for e in cat_entity_order])
            n_cat_ent  = len(cat_entity_order)
            n_cat_feat = len(cat_headers)

            cell_h   = 0.22
            cell_w   = 0.55
            y_label_w = 2.0
            cbar_w    = 0.8
            fig_h = max(8, n_cat_ent * cell_h)
            fig_w = max(8, n_cat_feat * cell_w + y_label_w + cbar_w)

            fig, ax = plt.subplots(figsize=(fig_w, fig_h))
            im = ax.imshow(cat_norm_vecs, aspect='auto', cmap='viridis',
                           interpolation='nearest', vmin=0, vmax=1)
            plt.colorbar(im, ax=ax, label='Normalised value [0,1]', fraction=0.03, pad=0.02)

            feat_fs = max(5, min(9, int(200 / max(n_cat_feat, 1))))
            ax.set_xticks(range(n_cat_feat))
            ax.set_xticklabels(cat_headers, rotation=45, ha='right', fontsize=feat_fs)
            ax.xaxis.set_ticks_position('bottom')

            ent_fs = max(4, min(8, int(400 / max(n_cat_ent, 1))))
            ax.set_yticks(range(n_cat_ent))
            ax.set_yticklabels(cat_entity_order, fontsize=ent_fs)

            palette = _CATEGORY_COLOR_PALETTE
            for start, end, cid in cat_cluster_boundaries:
                color = palette[(cid - 1) % len(palette)]
                if start > 0:
                    ax.axhline(start - 0.5, color=color, linewidth=1.5,
                               linestyle='--', alpha=0.8)
                mid_y = (start + end - 1) / 2.0
                ax.annotate(
                    f" C{cid}",
                    xy=(n_cat_feat - 0.5, mid_y),
                    xytext=(n_cat_feat + 0.1, mid_y),
                    fontsize=max(6, feat_fs),
                    color=color,
                    fontweight='bold',
                    va='center',
                    ha='left',
                    annotation_clip=False,
                )

            safe_cat = cat.replace(' ', '_')
            ax.set_title(
                f"Category '{cat}' — Cluster Membership Heatmap (entities × features)",
                fontsize=11, pad=12,
            )
            plt.tight_layout()
            print(f"\n  10e-{safe_cat}. Per-category heatmap for '{cat}' …")
            _save_fig(f"heatmap_category_{safe_cat}.png", out_dir)

    # ── 10e. Per-category heatmaps ────────────────────────────────────────────
    print("\n  10e_raw. Raw per-category cluster membership heatmaps …")
    for ds_idx, ds in enumerate(_datasets):
        if not ds.has_categories:
            continue
        ds_suffix = f"_ds{ds_idx}" if len(_datasets) > 1 else ""
        for cat in ds.category_definitions.keys():
            cat_raw_data_ds = ds.category_data.get(cat, {})
            if not cat_raw_data_ds:
                continue

            # Build entity ordering sorted by full cluster assignment
            raw_cat_entity_order: List[str] = []
            raw_cat_cluster_boundaries: List[Tuple[int, int, int]] = []
            for cid in sorted(clusters.keys()):
                start = len(raw_cat_entity_order)
                raw_cat_entity_order.extend(sorted(clusters[cid]))
                raw_cat_cluster_boundaries.append((start, len(raw_cat_entity_order), cid))

            raw_cat_entity_order = [e for e in raw_cat_entity_order if e in cat_raw_data_ds]
            if not raw_cat_entity_order:
                continue

            raw_cat_indices = ds._resolve_category_indices(ds.category_definitions[cat])
            raw_cat_headers = [ds.headers[i] for i in raw_cat_indices if i < len(ds.headers)]

            raw_cat_vecs = np.array([cat_raw_data_ds[e] for e in raw_cat_entity_order])
            n_rce = len(raw_cat_entity_order)
            n_rcf = raw_cat_vecs.shape[1] if raw_cat_vecs.ndim == 2 else 1

            rc_vmin = float(np.min(raw_cat_vecs))
            rc_vmax = float(np.max(raw_cat_vecs))

            rc_fig_h = max(8, n_rce * 0.22)
            rc_fig_w = max(6, n_rcf * 0.55 + 2.0 + 0.8)

            fig, ax = plt.subplots(figsize=(rc_fig_w, rc_fig_h))
            im = ax.imshow(raw_cat_vecs, aspect='auto', cmap='viridis',
                           interpolation='nearest', vmin=rc_vmin, vmax=rc_vmax)
            plt.colorbar(im, ax=ax,
                         label=f'Raw value [{rc_vmin:.0f},{rc_vmax:.0f}]',
                         fraction=0.03, pad=0.02)

            rc_feat_fs = max(5, min(9, int(200 / max(n_rcf, 1))))
            ax.set_xticks(range(n_rcf))
            ax.set_xticklabels(raw_cat_headers[:n_rcf], rotation=45, ha='right',
                               fontsize=rc_feat_fs)
            ax.xaxis.set_ticks_position('bottom')

            rc_ent_fs = max(4, min(8, int(400 / max(n_rce, 1))))
            ax.set_yticks(range(n_rce))
            ax.set_yticklabels(raw_cat_entity_order, fontsize=rc_ent_fs)

            palette = _CATEGORY_COLOR_PALETTE
            for start, end, cid in raw_cat_cluster_boundaries:
                color = palette[(cid - 1) % len(palette)]
                if start > 0:
                    ax.axhline(start - 0.5, color=color, linewidth=1.5,
                               linestyle='--', alpha=0.8)
                mid_y = (start + end - 1) / 2.0
                ax.annotate(
                    f" C{cid}",
                    xy=(n_rcf - 0.5, mid_y),
                    xytext=(n_rcf + 0.1, mid_y),
                    fontsize=max(6, rc_feat_fs),
                    color=color,
                    fontweight='bold',
                    va='center',
                    ha='left',
                    annotation_clip=False,
                )

            safe_cat_raw = cat.replace(' ', '_').replace('/', '_')
            ax.set_title(
                f"[{cat}] Cluster Membership Heatmap — Raw Values"
                f" (entities × category features, sorted by cluster)",
                fontsize=10, pad=12,
            )
            plt.tight_layout()
            _save_fig(f"heatmap_{safe_cat_raw}_cluster_membership_raw{ds_suffix}.png", out_dir)

    # ── 10e. Per-category heatmaps ────────────────────────────────────────────
    if az.has_categories:
        for cat in az.category_definitions.keys():
            cat_norm_data = az.category_normalized_data.get(cat, {})
            if not cat_norm_data:
                continue

            safe_cat = cat.replace(' ', '_')

            # ── 10e-i. Category feature correlation heatmap ───────────────────
            print(f"\n  10e-i. [{cat}] Feature correlation heatmap …")
            cat_raw_data = az.category_data.get(cat, {})
            if cat_raw_data:
                cat_names_list = list(cat_raw_data.keys())
                cat_vectors_raw = np.array([cat_raw_data[n] for n in cat_names_list])
                if cat_vectors_raw.shape[1] > 1:
                    cat_corr = np.corrcoef(cat_vectors_raw.T)
                    # Derive feature headers for this category
                    from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer as _MDA
                    cat_indices = az._resolve_category_indices(az.category_definitions[cat])
                    cat_feat_headers = [az.headers[i] for i in cat_indices if i < len(az.headers)]
                    n_cf = len(cat_feat_headers)
                    fig, ax = plt.subplots(figsize=(max(6, n_cf * 0.7), max(5, n_cf * 0.6)))
                    im = ax.imshow(cat_corr, aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1)
                    plt.colorbar(im, ax=ax, label='Pearson r')
                    ax.set_xticks(range(n_cf))
                    ax.set_yticks(range(n_cf))
                    ax.set_xticklabels(cat_feat_headers, rotation=45, ha='right', fontsize=7)
                    ax.set_yticklabels(cat_feat_headers, fontsize=7)
                    ax.set_title(f"[{cat}] Feature Correlation Heatmap", fontsize=12, pad=10)
                    for r in range(n_cf):
                        for c in range(n_cf):
                            val = cat_corr[r, c]
                            color = 'white' if abs(val) > 0.6 else 'black'
                            ax.text(c, r, f"{val:.2f}", ha='center', va='center',
                                    fontsize=5, color=color)
                    plt.tight_layout()
                    _save_fig(f"heatmap_{safe_cat}_feature_correlation.png", out_dir)

            # ── 10e-ii. Category cluster membership heatmap ───────────────────
            print(f"\n  10e-ii. [{cat}] Cluster membership heatmap …")
            cat_entity_order: List[str] = []
            cat_cluster_boundaries: List[Tuple[int, int, int]] = []
            for cid in sorted(clusters.keys()):
                start = len(cat_entity_order)
                cat_entity_order.extend(sorted(clusters[cid]))
                cat_cluster_boundaries.append((start, len(cat_entity_order), cid))

            # Build matrix using category normalised vectors
            cat_norm_vecs = np.array([
                cat_norm_data.get(e, [0.0] * len(list(cat_norm_data.values())[0]))
                for e in cat_entity_order
            ])
            n_cat_ent = len(cat_entity_order)
            n_cat_feat = cat_norm_vecs.shape[1] if cat_norm_vecs.ndim == 2 else 1

            cat_cell_h = 0.22
            cat_cell_w = 0.55
            cat_y_label_w = 2.0
            cat_cbar_w = 0.8
            cat_fig_h = max(8, n_cat_ent * cat_cell_h)
            cat_fig_w = max(6, n_cat_feat * cat_cell_w + cat_y_label_w + cat_cbar_w)

            fig, ax = plt.subplots(figsize=(cat_fig_w, cat_fig_h))
            im = ax.imshow(cat_norm_vecs, aspect='auto', cmap='viridis',
                           interpolation='nearest', vmin=0, vmax=1)
            plt.colorbar(im, ax=ax, label='Normalised value [0,1]', fraction=0.03, pad=0.02)

            cat_feat_fs = max(5, min(9, int(200 / max(n_cat_feat, 1))))
            cat_indices_for_header = az._resolve_category_indices(az.category_definitions[cat])
            cat_feat_labels = [az.headers[i] for i in cat_indices_for_header if i < len(az.headers)]
            ax.set_xticks(range(n_cat_feat))
            ax.set_xticklabels(cat_feat_labels[:n_cat_feat], rotation=45, ha='right',
                               fontsize=cat_feat_fs)
            ax.xaxis.set_ticks_position('bottom')

            cat_ent_fs = max(4, min(8, int(400 / max(n_cat_ent, 1))))
            ax.set_yticks(range(n_cat_ent))
            ax.set_yticklabels(cat_entity_order, fontsize=cat_ent_fs)

            palette = _CATEGORY_COLOR_PALETTE
            for start, end, cid in cat_cluster_boundaries:
                color = palette[(cid - 1) % len(palette)]
                if start > 0:
                    ax.axhline(start - 0.5, color=color, linewidth=1.5,
                               linestyle='--', alpha=0.8)
                mid_y = (start + end - 1) / 2.0
                ax.annotate(
                    f" C{cid}",
                    xy=(n_cat_feat - 0.5, mid_y),
                    xytext=(n_cat_feat + 0.1, mid_y),
                    fontsize=max(6, cat_feat_fs),
                    color=color,
                    fontweight='bold',
                    va='center',
                    ha='left',
                    annotation_clip=False,
                )

            ax.set_title(
                f"[{cat}] Cluster Membership Heatmap (entities × category features, sorted by cluster)",
                fontsize=10, pad=12)
            plt.tight_layout()
            _save_fig(f"heatmap_{safe_cat}_cluster_membership.png", out_dir)

            # ── 10e-ii-raw. Same plot using raw (un-normalised) values ────────
            print(f"\n  10e-ii-raw. [{cat}] Raw cluster membership heatmap …")
            for ds_idx, ds in enumerate(_datasets):
                ds_suffix = f"_ds{ds_idx}" if len(_datasets) > 1 else ""
                cat_raw_ds = ds.category_data.get(cat, {})
                if not cat_raw_ds:
                    continue
                raw_cat_norm_vecs = np.array([
                    cat_raw_ds.get(e, [0.0] * len(list(cat_raw_ds.values())[0]))
                    for e in cat_entity_order
                ])
                n_raw_cat_ent  = raw_cat_norm_vecs.shape[0]
                n_raw_cat_feat = raw_cat_norm_vecs.shape[1] if raw_cat_norm_vecs.ndim == 2 else 1
                rv_min = float(np.min(raw_cat_norm_vecs))
                rv_max = float(np.max(raw_cat_norm_vecs))

                cat_cell_h_r = 0.22
                cat_cell_w_r = 0.55
                cat_y_label_w_r = 2.0
                cat_cbar_w_r = 0.8
                cat_fig_h_r = max(8, n_raw_cat_ent * cat_cell_h_r)
                cat_fig_w_r = max(6, n_raw_cat_feat * cat_cell_w_r + cat_y_label_w_r + cat_cbar_w_r)

                fig, ax = plt.subplots(figsize=(cat_fig_w_r, cat_fig_h_r))
                im = ax.imshow(raw_cat_norm_vecs, aspect='auto', cmap='viridis',
                               interpolation='nearest', vmin=rv_min, vmax=rv_max)
                plt.colorbar(im, ax=ax,
                             label=f'Raw value [{rv_min:.0f},{rv_max:.0f}]',
                             fraction=0.03, pad=0.02)

                raw_cat_feat_fs_r = max(5, min(9, int(200 / max(n_raw_cat_feat, 1))))
                cat_indices_raw_r = ds._resolve_category_indices(ds.category_definitions[cat])
                cat_feat_labels_r = [ds.headers[i] for i in cat_indices_raw_r if i < len(ds.headers)]
                ax.set_xticks(range(n_raw_cat_feat))
                ax.set_xticklabels(cat_feat_labels_r[:n_raw_cat_feat], rotation=45, ha='right',
                                   fontsize=raw_cat_feat_fs_r)
                ax.xaxis.set_ticks_position('bottom')

                raw_cat_ent_fs_r = max(4, min(8, int(400 / max(n_raw_cat_ent, 1))))
                ax.set_yticks(range(n_raw_cat_ent))
                ax.set_yticklabels(cat_entity_order, fontsize=raw_cat_ent_fs_r)

                palette = _CATEGORY_COLOR_PALETTE
                for start, end, cid in cat_cluster_boundaries:
                    color = palette[(cid - 1) % len(palette)]
                    if start > 0:
                        ax.axhline(start - 0.5, color=color, linewidth=1.5,
                                   linestyle='--', alpha=0.8)
                    mid_y = (start + end - 1) / 2.0
                    ax.annotate(
                        f" C{cid}",
                        xy=(n_raw_cat_feat - 0.5, mid_y),
                        xytext=(n_raw_cat_feat + 0.1, mid_y),
                        fontsize=max(6, raw_cat_feat_fs_r),
                        color=color,
                        fontweight='bold',
                        va='center',
                        ha='left',
                        annotation_clip=False,
                    )

                ax.set_title(
                    f"[{cat}] Cluster Membership Heatmap — Raw Values"
                    f" (entities × category features, sorted by cluster)",
                    fontsize=10, pad=12)
                plt.tight_layout()
                _save_fig(f"heatmap_{safe_cat}_cluster_membership_raw{ds_suffix}.png", out_dir)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 11 — DENDROGRAMS
# ═══════════════════════════════════════════════════════════════════════════════

def _generate_dendrograms(az: MultiDimensionalAnalyzer,
                           results: Dict,
                           n_clusters: int,
                           dendrogram_title: str,
                           dendrogram_save_name: str,
                           short_label_max: int = _DEFAULT_DENDROGRAM_SHORT_LABEL_MAX,
                           out_dir: str = "") -> None:
    _banner("SECTION 11 — GENERATING DENDROGRAMS")
    _ensure_output(out_dir)

    dg = Dendrogram(
        az, results,
        title=dendrogram_title,
        save_path_name=dendrogram_save_name,
        num_clusters=n_clusters,
        per_category_dendrogram=True,
        short_label_max=short_label_max,
        out_dir=out_dir,
    )
    dg.create_plot_dendrogram()


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 12 — AUTO-GENERATED EXPLANATIONS
# ═══════════════════════════════════════════════════════════════════════════════

def _generate_explanations(
    az:                MultiDimensionalAnalyzer,
    feat_stats:        Dict[str, Dict[str, float]],
    clusters:          Dict[int, List[str]],
    category_clusters: Dict[str, Dict[int, List[str]]],
    subcluster_tree:   Dict[int, Any],
    pairs_data:        List[Tuple[str, str, float]],
    metric:            str,
) -> None:
    _banner("SECTION 12 — AUTO-GENERATED ANALYSIS EXPLANATIONS")
    print(_wrap(
        "This section provides a natural-language narrative that ties together all of the "
        "numerical results produced by earlier sections. Each sub-section is self-contained "
        "and refers back to the section whose results it explains."
    ))

    names    = list(az.data.keys())
    n_ent    = len(names)
    n_feat   = len(az.headers)

    # ── 12.1  Dataset overview ────────────────────────────────────────────────
    _sub_banner("12.1  Dataset Overview")
    most_var        = sorted(feat_stats.items(), key=lambda x: x[1]['std'], reverse=True)
    least_var       = sorted(feat_stats.items(), key=lambda x: x[1]['std'])
    # Use full feature names (not abbreviations)
    top_var_feats   = ", ".join(f"'{feat}'" for feat, _ in most_var[:3])
    low_var_feats   = ", ".join(f"'{feat}'" for feat, _ in least_var[:3])
    high_range_feat = most_var[0][0]
    high_range_val  = most_var[0][1]['range']
    high_std_feat   = most_var[0][0]
    high_std_val    = most_var[0][1]['std']

    print(_wrap(
        f"The dataset contains {n_ent} entities described by {n_feat} numerical features. "
        f"Standard deviation (std) is used as the primary measure of variability — a high std "
        f"means entities spread across a wide range of values on that feature, so the feature "
        f"does a better job of separating entities from one another."
    ))
    print()
    print(_wrap(
        f"The features with the highest variability across entities are "
        f"{top_var_feats}. These are the dimensions that differentiate entities the most and "
        f"therefore drive the clustering results most strongly. "
        f"Conversely, {low_var_feats} show the least variability, suggesting that "
        f"most entities share similar values in those dimensions — these features contribute "
        f"less to distinguishing individual profiles and have minimal effect on clustering. "
        f"The feature with the widest absolute raw range is '{high_range_feat}' "
        f"(range = {high_range_val:.2f}, std = {high_std_val:.2f}), pointing to the "
        f"broadest spread of raw values in that dimension."
    ))
    print()
    # Mention any outliers briefly
    vectors_raw = np.array(list(az.data.values()))
    means_raw   = np.mean(vectors_raw, axis=0)
    stds_raw    = np.std(vectors_raw, axis=0)
    stds_raw    = np.where(stds_raw == 0, 1, stds_raw)
    z_raw       = np.abs((vectors_raw - means_raw) / stds_raw)
    n_outliers  = int(np.sum(np.any(z_raw > 3.0, axis=1)))
    print(_wrap(
        f"The outlier analysis (Section 3) identified {n_outliers} entities with at least one "
        f"feature value more than 3 standard deviations from the dataset mean (the 3σ rule). "
        f"These entities have exceptional values on specific stats that make them stand out "
        f"from the crowd and may cause them to form their own small clusters."
    ))

    # ── 12.2  Feature relationships ───────────────────────────────────────────
    _sub_banner("12.2  Feature Relationships and Correlations")
    corr    = np.corrcoef(vectors_raw.T)
    pairs_c: List[Tuple[str, str, float]] = [
        (az.headers[a], az.headers[b], float(corr[a, b]))
        for a in range(n_feat) for b in range(a + 1, n_feat)
    ]
    pairs_c.sort(key=lambda x: abs(x[2]), reverse=True)
    fa1, fb1, r1 = pairs_c[0]
    fa2, fb2, r2 = pairs_c[1]
    fa3, fb3, r3 = pairs_c[2] if len(pairs_c) > 2 else pairs_c[1]
    fa_l, fb_l, rl = sorted(pairs_c, key=lambda x: abs(x[2]))[0]

    # Count strongly correlated pairs
    strong_pos = [(fa, fb, r) for fa, fb, r in pairs_c if r > 0.5]
    strong_neg = [(fa, fb, r) for fa, fb, r in pairs_c if r < -0.5]
    triu       = corr[np.triu_indices(n_feat, k=1)]

    print(_wrap(
        f"The Pearson correlation matrix (Section 3) summarises the linear relationships "
        f"between all {n_feat} features. A Pearson r of +1 means two features rise and fall "
        f"perfectly in unison; −1 means one rises as the other falls; 0 means they are "
        f"completely unrelated."
    ))
    print()
    print(_wrap(
        f"The mean absolute correlation across all feature pairs is "
        f"{float(np.mean(np.abs(triu))):.4f}, indicating that the features are on average "
        f"{'weakly' if float(np.mean(np.abs(triu))) < 0.3 else 'moderately' if float(np.mean(np.abs(triu))) < 0.6 else 'strongly'} "
        f"correlated with each other overall. "
        f"There are {len(strong_pos)} feature pairs with a strong positive correlation "
        f"(r > 0.5) and {len(strong_neg)} pairs with a strong negative correlation (r < −0.5)."
    ))
    print()
    print(_wrap(
        f"The most strongly correlated pair is '{fa1}' and '{fb1}' "
        f"(r = {r1:+.4f}). This {'negative' if r1 < 0 else 'positive'} correlation implies "
        f"that entities with {'high' if r1 > 0 else 'a low'} '{fa1}' tend to have "
        f"{'high' if r1 > 0 else 'low'} '{fb1}'. "
        f"Similarly, '{fa2}' and '{fb2}' are strongly correlated "
        f"(r = {r2:+.4f}), and '{fa3}' and '{fb3}' follow the same pattern "
        f"(r = {r3:+.4f})."
    ))
    print()
    print(_wrap(
        f"At the opposite end, '{fa_l}' and '{fb_l}' are almost completely uncorrelated "
        f"(r = {rl:+.4f}). This means knowing an entity's value on '{fa_l}' tells you "
        f"essentially nothing about its value on '{fb_l}'. These two features capture "
        f"independent aspects of entity design."
    ))
    print()
    print(_wrap(
        "Pairs with high negative correlations are especially interesting in a game-design "
        "context: they may reflect deliberate trade-offs where boosting one stat comes at "
        "the cost of another, or they may reflect structural differences between melee and "
        "ranged archetypes."
    ))

    # ── 12.3  Cluster structure ───────────────────────────────────────────────
    _sub_banner("12.3  Cluster Structure and Profiles")
    all_norm_vecs = np.array(list(az.normalized_data.values()))
    all_norm_mean = np.mean(all_norm_vecs, axis=0)

    print(_wrap(
        f"The hierarchical clustering algorithm (using the {metric} metric with average "
        f"linkage) grouped the {n_ent} entities into {len(clusters)} top-level clusters. "
        f"Below is a brief profile of each cluster, explaining what makes it distinctive."
    ))
    print()

    for cid in sorted(clusters.keys()):
        members  = clusters[cid]
        pct      = 100.0 * len(members) / n_ent
        c_vecs   = np.array([az.normalized_data[m] for m in members])
        c_mean   = np.mean(c_vecs, axis=0)
        c_std    = np.std(c_vecs, axis=0)
        devs     = np.abs(c_mean - all_norm_mean)
        top_idxs = np.argsort(devs)[::-1][:5]   # top 5 for richer descriptions
        bot_idxs = np.argsort(devs)[:3]
        top_feats_desc = "; ".join(
            f"'{az.headers[i]}' ({'above' if c_mean[i] > all_norm_mean[i] else 'below'} "
            f"dataset average by Δ={devs[i]:.3f}, cluster mean={c_mean[i]:.3f} vs "
            f"dataset mean={all_norm_mean[i]:.3f})"
            for i in top_idxs
        )
        bot_feats_desc = ", ".join(
            f"'{az.headers[i]}' (Δ={devs[i]:.4f})" for i in bot_idxs
        )
        cohesion     = float(np.mean(c_std))
        cohesion_lbl = ("very tight" if cohesion < 0.05 else
                        "tight"      if cohesion < 0.10 else
                        "moderate"   if cohesion < 0.15 else "spread out")
        example_members = sorted(members)[:6]
        truncated = len(members) > 6
        print(_wrap(
            f"Cluster {cid} — {len(members)} entities ({pct:.1f}% of the dataset)."
        ))
        print(_wrap(
            f"  Example members: {', '.join(example_members)}"
            + (" …and more." if truncated else ".")
        ))
        print(_wrap(
            f"  What defines this cluster: its members are most different from the "
            f"dataset average on these features (sorted by deviation): {top_feats_desc}."
        ))
        print(_wrap(
            f"  What blends in: the features closest to the dataset average within "
            f"this cluster are {bot_feats_desc} — the cluster is unremarkable on these."
        ))
        print(_wrap(
            f"  Cohesion: the cluster is {cohesion_lbl} internally "
            f"(mean intra-cluster std = {cohesion:.4f}). "
            + ("A lower std means members are very alike; a higher std means there is "
               "more internal diversity." if cohesion >= 0.10 else
               "Members are very consistent with one another across all features.")
        ))
        print()

    # ── 12.4  Relationships between clusters ──────────────────────────────────
    _sub_banner("12.4  Relationships Between Clusters")
    cids      = sorted(clusters.keys())
    centroids = {cid: np.mean(
        np.array([az.normalized_data[m] for m in clusters[cid]]), axis=0
    ) for cid in cids}

    # Compute all pairwise centroid distances
    centroid_dists: List[Tuple[int, int, float]] = []
    for i, c1 in enumerate(cids):
        for c2 in cids[i + 1:]:
            d = float(np.linalg.norm(centroids[c1] - centroids[c2]))
            centroid_dists.append((c1, c2, d))

    centroid_dists.sort(key=lambda x: x[2])
    closest_pair    = (centroid_dists[0][0],  centroid_dists[0][1])
    closest_dist_val= centroid_dists[0][2]
    furthest_pair   = (centroid_dists[-1][0], centroid_dists[-1][1])
    furthest_dist_val = centroid_dists[-1][2]

    print(_wrap(
        "Cluster centroids are the 'average entity' of each cluster in the normalised "
        "feature space. The Euclidean distance between two centroids measures how different "
        "the two groups are in terms of their average feature profile."
    ))
    print()
    print(_wrap(
        f"Among the {len(cids)} top-level clusters, the closest pair of cluster centroids "
        f"belongs to Cluster {closest_pair[0]} and Cluster {closest_pair[1]} "
        f"(centroid distance = {closest_dist_val:.4f}). These two groups are the most similar "
        f"overall — their average profiles overlap significantly, suggesting they represent "
        f"adjacent archetypes in the data."
    ))
    print()
    print(_wrap(
        f"The most distinct pair is Cluster {furthest_pair[0]} and Cluster {furthest_pair[1]} "
        f"(centroid distance = {furthest_dist_val:.4f}). This pair represents the two most "
        f"polarised archetypes in the dataset — their average feature profiles are as far "
        f"apart as possible in the multi-dimensional space."
    ))
    if len(centroid_dists) > 2:
        print()
        print(_wrap("All pairwise centroid distances (ascending):"))
        for c1, c2, d in centroid_dists:
            members1 = clusters[c1]
            members2 = clusters[c2]
            ex1      = sorted(members1)[0] if members1 else "?"
            ex2      = sorted(members2)[0] if members2 else "?"
            print(_wrap(
                f"  Cluster {c1} (e.g. {ex1}) ↔ Cluster {c2} (e.g. {ex2}):  "
                f"centroid distance = {d:.4f}"
            ))

    # ── 12.5  Category-level patterns ─────────────────────────────────────────
    if az.has_categories and len(category_clusters) >= 2:
        _sub_banner("12.5  Category-Level Patterns")
        cats = list(az.category_definitions.keys())
        consistency_scores: List[Tuple[str, str, float]] = []
        for i, c1 in enumerate(cats):
            for c2 in cats[i + 1:]:
                if c1 in category_clusters and c2 in category_clusters:
                    score = az._calculate_cluster_overlap(category_clusters[c1],
                                                          category_clusters[c2])
                    consistency_scores.append((c1, c2, score))
        if consistency_scores:
            consistency_scores.sort(key=lambda x: x[2], reverse=True)
            best_c  = consistency_scores[0]
            worst_c = consistency_scores[-1]

            print(_wrap(
                "Category-level clustering analyses entities on sub-sets of features. "
                "The consistency score (Section 8) between two categories measures how "
                "often any given pair of entities ends up in the same cluster under both "
                "category lenses. A score near 1.0 means the two categories produce nearly "
                "identical groupings; near 0.5 is chance level."
            ))
            print()
            print(_wrap(
                f"The two most consistent categories are '{best_c[0]}' and '{best_c[1]}' "
                f"(overlap = {best_c[2]:.4f}). Entities that are grouped together by one of "
                f"these lenses also tend to be grouped together by the other — these "
                f"dimensions capture correlated aspects of entity design."
            ))
            print()
            print(_wrap(
                f"The two least consistent categories are '{worst_c[0]}' and '{worst_c[1]}' "
                f"(overlap = {worst_c[2]:.4f}). Groupings driven by '{worst_c[0]}' and "
                f"'{worst_c[1]}' are largely independent of each other — an entity's group "
                f"in one of these dimensions gives little information about where it will "
                f"land in the other."
            ))
            print()
            # List all pairs from most to least consistent
            if len(consistency_scores) > 2:
                print(_wrap("All category-pair consistency scores (descending):"))
                for c1, c2, sc in consistency_scores:
                    agreement = ("high" if sc >= 0.75 else
                                 "moderate" if sc >= 0.50 else "low")
                    print(_wrap(f"  '{c1}' ↔ '{c2}':  {sc:.4f}  ({agreement})"))

    # ── 12.6  Sub-cluster structure ───────────────────────────────────────────
    _sub_banner("12.6  Sub-Cluster Structure")
    print(_wrap(
        "The sub-cluster analysis (Sections 7 and 'CLUSTERING WITH SUB-CLUSTERS') recursively "
        "splits each top-level cluster into finer groupings. At each level the elbow heuristic "
        "looks for the largest gap in merge distances to decide how many sub-groups to form. "
        "If a node is too small to split meaningfully, it is marked as 'trivial' and not "
        "subdivided further."
    ))
    print()

    def _count_leaves(node: Dict) -> int:
        if not node['subclusters']:
            return 1
        return sum(_count_leaves(c) for c in node['subclusters'].values())

    def _all_leaf_members(node: Dict) -> List[str]:
        if not node['subclusters']:
            return list(node['members'])
        result = []
        for c in node['subclusters'].values():
            result.extend(_all_leaf_members(c))
        return result

    for cid in sorted(subcluster_tree.keys()):
        node     = subcluster_tree[cid]
        members  = node['members']
        n_sub    = len(node['subclusters'])
        n_leaves = _count_leaves(node)
        sub_desc = "no further internal structure (trivial)" if n_sub == 0 else (
            f"{n_sub} direct sub-cluster{'s' if n_sub != 1 else ''} expanding into "
            f"{n_leaves} leaf group{'s' if n_leaves != 1 else ''}"
        )
        sub_names = []
        for sid, sn in sorted(node['subclusters'].items()):
            sm = sorted(sn['members'])
            sub_names.append(
                f"sub-cluster {cid}.{sid} ({len(sm)} members: "
                f"{', '.join(sm[:4])}"
                f"{'…' if len(sm) > 4 else ''})"
            )
        sub_detail = ("; ".join(sub_names)) if sub_names else "none"
        print(_wrap(
            f"Cluster {cid} ({len(members)} members) has {sub_desc}. "
            + (f"Its immediate sub-groups are: {sub_detail}." if sub_names else "")
        ))
        # Briefly describe the deepest interesting splits
        if n_sub > 0 and n_leaves > 1:
            leaf_list = _all_leaf_members(node)
            print(_wrap(
                f"  At the finest level of subdivision, the {n_leaves} leaf groups contain "
                f"a total of {len(set(leaf_list))} distinct entities. Each leaf group "
                f"represents the most specific sub-type found within Cluster {cid} by the "
                f"hierarchical clustering algorithm."
            ))
        print()

    # ── 12.7  Notable items ───────────────────────────────────────────────────
    _sub_banner("12.7  Notable Items — Extreme Entities")
    norms_all  = np.linalg.norm(all_norm_vecs, axis=1)
    norm_names = list(az.normalized_data.keys())
    top_entity = norm_names[int(np.argmax(norms_all))]
    bot_entity = norm_names[int(np.argmin(norms_all))]
    top_norm   = float(np.max(norms_all))
    bot_norm   = float(np.min(norms_all))

    print(_wrap(
        "The normalised L2 norm of an entity's feature vector is a single number that "
        "summarises how 'extreme' it is across all features simultaneously. After "
        "min-max normalisation each feature lies in [0, 1], so the L2 norm equals the "
        "Euclidean distance from the all-zeros origin in the normalised space. "
        "A large norm → high values on many features; a small norm → consistently low values."
    ))
    print()
    print(_wrap(
        f"Entity '{top_entity}' has the largest normalised feature vector magnitude "
        f"(L2 = {top_norm:.4f}), making it the most extreme across all features "
        f"simultaneously. It sits at the outer edge of the data cloud."
    ))
    print(_wrap(
        f"Entity '{bot_entity}' has the smallest magnitude "
        f"(L2 = {bot_norm:.4f}), suggesting consistently low normalised values "
        f"across most features."
    ))
    print()
    if pairs_data:
        sim_a,  sim_b,  sim_d  = pairs_data[0]
        dis_a,  dis_b,  dis_d  = pairs_data[-1]
        # top 5 most and least similar
        print(_wrap(
            f"Pairwise similarity extremes (from Section 4, using the {metric} metric):"
        ))
        print(_wrap(
            f"  Most similar pair : '{sim_a}' and '{sim_b}' "
            f"(distance = {sim_d:.4f}). These two entities are almost interchangeable in "
            f"their normalised feature profile — they could be considered statistical twins."
        ))
        print(_wrap(
            f"  Most dissimilar pair: '{dis_a}' and '{dis_b}' "
            f"(distance = {dis_d:.4f}). These two entities represent opposite extremes "
            f"in the feature space — their profiles differ the most across all dimensions."
        ))
    print()
    # Overall dataset summary sentence
    all_dists = [d for _, _, d in pairs_data] if pairs_data else []
    if all_dists:
        mean_dist = float(np.mean(all_dists))
        print(_wrap(
            f"The mean pairwise {metric} distance across all {len(pairs_data)} entity pairs "
            f"is {mean_dist:.4f}. A lower mean distance suggests entities are generally "
            f"more similar to each other; a higher value indicates the dataset spans a "
            f"broader range of profiles."
        ))


# ═══════════════════════════════════════════════════════════════════════════════
# PUBLIC ENTRY-POINT
# ═══════════════════════════════════════════════════════════════════════════════

def run_comprehensive_analysis(
    *,
    csv_file:                  str                        = _DEFAULT_CSV_FILE,
    category_definitions:      Optional[Dict]             = _DEFAULT_CATEGORY_DEFINITIONS,
    n_clusters:                int                        = _DEFAULT_N_CLUSTERS,
    subcluster_depth:          int                        = _DEFAULT_SUBCLUSTER_DEPTH,
    metric:                    str                        = _DEFAULT_METRIC,
    norm_method:               str                        = _DEFAULT_NORM_METHOD,
    sample_pairs:              int                        = _DEFAULT_SAMPLE_PAIRS,
    n_subclusters:             Optional[int]              = _DEFAULT_N_SUBCLUSTERS,
    max_subclusters_per_level: Union[int, str, None]      = _DEFAULT_MAX_SUB_PER_LVL,
    cluster_threshold:         Optional[float]            = None,
    subcluster_threshold:      Optional[float]            = None,
    dendrogram_title:          str                        = _DEFAULT_DENDROGRAM_TITLE,
    dendrogram_save_name:      str                        = _DEFAULT_DENDROGRAM_SAVE,
    top_pairs:                 int                        = _DEFAULT_TOP_PAIRS,
    n_pairs:                   int                        = _DEFAULT_N_PAIRS,
    dendrogram_short_label_max: int                       = _DEFAULT_DENDROGRAM_SHORT_LABEL_MAX,
    heatmap_entities:          Optional[List[str]]        = _DEFAULT_HEATMAP_ENTITIES,
) -> None:
    """
    Run the full 12-section comprehensive dataset analysis.

    Parameters
    ----------
    csv_file : str
        CSV filename inside the input directory (see config.py).
    category_definitions : dict or None
        Category selector dict passed to MultiDimensionalAnalyzer.
        Pass ``None`` to auto-detect categories.
    n_clusters : int
        Number of top-level clusters.
    subcluster_depth : int
        Total hierarchy depth (1 = top-level only, 2 = +1 sub-level, …).
    metric : str
        Pairwise distance metric (``'euclidean'``, ``'cosine'``, …).
    norm_method : str
        Normalisation method (``'minmax_positive'``, ``'minmax_symmetric'``,
        or ``'standard'``).
    sample_pairs : int
        Number of most-similar / most-dissimilar pairs shown in Section 4.
    n_subclusters : int or None
        Fixed number of children at every sub-level, or ``None`` for auto.
    max_subclusters_per_level : int, ``'auto'``, or None
        Hard cap on children per node at each sub-level.
    dendrogram_title : str
        Title printed on the dendrogram figure.
    dendrogram_save_name : str
        Base filename (without extension) for dendrogram PNGs.
    cluster_threshold : float or None
        Dendrogram height threshold for top-level cluster auto-detection.
        When provided, the tree is cut at this height instead of using the
        elbow heuristic.  ``None`` (default) → let the heuristic decide.
    subcluster_threshold : float or None
        Dendrogram height threshold applied independently at every sub-level
        node when splitting sub-clusters.  ``None`` (default) → elbow heuristic.
    top_pairs : int
        Number of top/bottom correlated feature pairs to display in Section 3.
        Defaults to ``_DEFAULT_TOP_PAIRS`` (5).
    n_pairs : int
        Total number of entities to show in the pairwise cosine similarity heatmap
        (Section 10c).  If ``heatmap_entities`` is provided those are included first
        and random entities fill the rest.  Defaults to ``_DEFAULT_N_PAIRS`` (40).
    dendrogram_short_label_max : int
        When a dendrogram leaf label represents multiple tied items (e.g.
        "Ryze (+2)"), keep the compact ``(+N)`` form if N <= this threshold;
        otherwise expand the bracket with abbreviated extra names, e.g.
        ``"Ryze (+DrMnd, +Rphr)"``.
        Set to 0 or negative to never abbreviate.
        Defaults to ``_DEFAULT_DENDROGRAM_SHORT_LABEL_MAX`` (3).
    heatmap_entities : list of str or None
        Optional list of entity names that must appear in the pairwise similarity
        heatmap.  Random entities are added to reach a total of ``n_pairs``.
        Pass ``None`` (default) for a fully random selection.
    """
    out_dir = _config.get_output_dir(csv_file)
    _ensure_output(out_dir)
    report_path = os.path.join(out_dir, _config.REPORT_FILE_NAME)

    # Inject heatmap config into _generate_heatmaps via function attributes (avoids
    # changing the internal signature while keeping the public API clean).
    _generate_heatmaps._n_pairs         = n_pairs           # type: ignore[attr-defined]
    _generate_heatmaps._heatmap_entities = heatmap_entities  # type: ignore[attr-defined]

    with _TeeWriter(report_path):
        _banner("COMPREHENSIVE DATASET ANALYSIS", char='█')
        print(f"  Dataset  : {csv_file}")
        print(f"  Clusters : {n_clusters}  |  Depth : {subcluster_depth}  |  "
              f"Metric : {metric}  |  Norm : {norm_method}")

        # ── Load & normalise ──────────────────────────────────────────────────
        az = MultiDimensionalAnalyzer(category_definitions)
        az.load_data_from_csv(csv_file)
        az.normalize_all_data(method=norm_method)

        # ── Section 1: Raw data ───────────────────────────────────────────────
        _print_raw_data(az, csv_file)

        # ── Section 2: Formatted summary ─────────────────────────────────────
        feat_stats = _print_formatted_summary(az)

        # ── Section 3: Global statistics ─────────────────────────────────────
        _print_global_statistics(az, feat_stats, top_pairs=top_pairs)

        # ── Section 4: Pairwise similarity ───────────────────────────────────
        pairs_all = _print_pairwise_similarity(az, metric=metric,
                                               sample_pairs=sample_pairs)

        # ── Run comprehensive analysis (Sections 5, 6, 8 share this result) ──
        _banner("RUNNING COMPREHENSIVE ANALYSIS (CLUSTERING + CATEGORIES)", char='-')
        results           = az.comprehensive_analysis(n_clusters=n_clusters, metric=metric)
        clusters          = results['full_clusters']
        category_clusters = results['category_clusters']

        # ── Section 5: Cluster profiles ──────────────────────────────────────
        _print_cluster_profiles(az, clusters)

        # ── Section 6: Per-category clustering ───────────────────────────────
        _print_category_clusters(category_clusters)

        # ── Section 7: Sub-cluster hierarchy ─────────────────────────────────
        _banner("RUNNING SUB-CLUSTER ANALYSIS", char='-')
        subcluster_tree = az.cluster_with_subclusters(
            n_clusters=n_clusters,
            n_subclusters=n_subclusters,
            max_subclusters_per_level=max_subclusters_per_level,
            depth=subcluster_depth,
            cluster_threshold=cluster_threshold,
            subcluster_threshold=subcluster_threshold,
            metric=metric,
        )
        _print_subcluster_hierarchy(subcluster_tree, depth=subcluster_depth)

        # ── Section 8: Cross-category patterns ───────────────────────────────
        _print_cross_category_patterns(az, category_clusters)

        # ── Section 9: Feature importance ────────────────────────────────────
        _print_feature_importance(az, clusters)

        # ── Section 10: Heatmaps ─────────────────────────────────────────────
        _generate_heatmaps(az, clusters, category_clusters=category_clusters, out_dir=out_dir,
                           datasets=[az])

        # ── Section 11: Dendrograms ───────────────────────────────────────────
        _generate_dendrograms(az, results,
                              n_clusters=n_clusters,
                              dendrogram_title=dendrogram_title,
                              dendrogram_save_name=dendrogram_save_name,
                              short_label_max=dendrogram_short_label_max,
                              out_dir=out_dir)

        # ── Section 12: Auto-generated explanations ───────────────────────────
        _generate_explanations(az, feat_stats, clusters, category_clusters,
                               subcluster_tree, pairs_all, metric=metric)

        # ── Export JSON results (includes sub-clusters) ───────────────────────
        results['subcluster_tree'] = subcluster_tree
        az.export_results(results, _config.COMPREHENSIVE_JSON_NAME, out_dir=out_dir)

        # ── Done ──────────────────────────────────────────────────────────────
        _banner("ANALYSIS COMPLETE", char='█')
        print(f"  All plots saved to:  {os.path.abspath(out_dir)}/")
        print(f"  Report saved to:     {os.path.abspath(report_path)}")
        print(f"  Sections completed:  1 Raw data, 2 Summary, 3 Global stats,")
        print(f"                       4 Pairwise similarity, 5 Cluster profiles,")
        print(f"                       6 Category clusters, 7 Sub-clusters,")
        print(f"                       8 Cross-category, 9 Feature importance,")
        print(f"                      10 Heatmaps, 11 Dendrograms, 12 Explanations")


# ═══════════════════════════════════════════════════════════════════════════════
# STANDALONE USAGE
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    run_comprehensive_analysis()
