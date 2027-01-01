"""Sections 4-6: pairwise similarity and cluster profiles."""

from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING, Dict, Optional, Tuple, List
from scipy.spatial.distance import pdist, squareform
from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer
from helpers import _banner, _sub_banner, _wrap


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

def _print_cluster_profile_block(
    az:          'MultiDimensionalAnalyzer',
    label:       str,
    members:     List[str],
    n_ent:       int,
    all_mean:    'np.ndarray',
    all_raw:     'np.ndarray',
    all_raw_mean:'np.ndarray',
    indent:      str = "  ",
) -> None:
    """Print the normalised + raw feature profile table for one cluster / sub-cluster."""
    vecs       = np.array([az.normalized_data[m] for m in members])
    c_mean     = np.mean(vecs, axis=0)
    c_std      = np.std(vecs, axis=0)
    deviations = np.abs(c_mean - all_mean)
    idx_sorted = np.argsort(deviations)[::-1]

    print(f"{indent}{'Feature':<28} {'Cluster Mean':>14} {'Cluster Std':>13} "
          f"{'Dataset Mean':>14} {'Deviation':>12} {'Dir':>4}")
    print(f"{indent}{'─' * 28} {'─' * 14} {'─' * 13} {'─' * 14} {'─' * 12} {'─' * 4}")
    for idx in idx_sorted:
        feat      = az.headers[idx]
        direction = '▲' if c_mean[idx] > all_mean[idx] else '▼'
        print(f"{indent}{feat:<28} {c_mean[idx]:>14.4f} {c_std[idx]:>13.4f} "
              f"{all_mean[idx]:>14.4f} {deviations[idx]:>12.4f} {direction:>4}")

    # ── Actual (raw) values table ─────────────────────────────────────────────
    raw_vecs   = np.array([az.data[m] for m in members])
    raw_mean   = np.mean(raw_vecs, axis=0)
    raw_std    = np.std(raw_vecs, axis=0)
    raw_devs   = np.abs(raw_mean - all_raw_mean)
    raw_sorted = np.argsort(raw_devs)[::-1]

    print(f"\n{indent}Actual values for {label} (raw, un-normalised):")
    print(f"{indent}{'Feature':<28} {'Cluster Mean':>14} {'Cluster Std':>13} "
          f"{'Dataset Mean':>14} {'Deviation':>12} {'Dir':>4}")
    print(f"{indent}{'─' * 28} {'─' * 14} {'─' * 13} {'─' * 14} {'─' * 12} {'─' * 4}")
    for idx in raw_sorted:
        feat      = az.headers[idx]
        direction = '▲' if raw_mean[idx] > all_raw_mean[idx] else '▼'
        print(f"{indent}{feat:<28} {raw_mean[idx]:>14.4f} {raw_std[idx]:>13.4f} "
              f"{all_raw_mean[idx]:>14.4f} {raw_devs[idx]:>12.4f} {direction:>4}")

    if az.has_categories:
        print(f"\n{indent}Per-category centroid norms for {label}:")
        for cat, cat_data in az.category_normalized_data.items():
            cat_vecs = [np.array(cat_data[m]) for m in members if m in cat_data]
            if cat_vecs:
                cat_centroid = np.mean(cat_vecs, axis=0)
                print(f"{indent}  {cat:<20} norm={np.linalg.norm(cat_centroid):.4f}")


def _print_subcluster_profiles_recursive(
    az:              'MultiDimensionalAnalyzer',
    sub_map:         Dict,
    parent_members:  List[str],
    n_ent:           int,
    all_mean:        'np.ndarray',
    all_raw:         'np.ndarray',
    all_raw_mean:    'np.ndarray',
    sub_rules_dict:  Dict,
    label_prefix:    str,
    outer_indent:    str,
) -> None:
    """
    Recursively print profile blocks for every node in *sub_map*, then
    descend into each node's own children.

    Parameters
    ----------
    sub_map         : ``{int: {'members': [...], 'subclusters': {...}}}``
                      The subclusters dict of the *current* tree node.
    parent_members  : members of the parent node (used for % of cluster calc).
    sub_rules_dict  : the rule-definition dict for this level (may be empty).
                      Keys are sub-cluster names in definition order.
    label_prefix    : dot-separated id path so far, e.g. ``"1"`` or ``"1.2"``.
    outer_indent    : leading whitespace string for the box-drawing prefix
                      (grows by two spaces at each recursive level).
    """
    sub_name_order = list(sub_rules_dict.keys()) if sub_rules_dict else []
    pipe_indent    = outer_indent + "│  "
    box_open       = outer_indent + "┌─"
    box_close      = outer_indent + "└" + "─" * 60

    for sid in sorted(sub_map.keys()):
        node        = sub_map[sid]
        sub_members = node['members']
        children    = node.get('subclusters', {})

        # Derive name from the ordered rule-definition keys
        if sub_name_order and (sid - 1) < len(sub_name_order):
            sub_name = sub_name_order[sid - 1]
        else:
            sub_name = f"Sub-cluster {sid}"

        sub_label      = f"'{sub_name}' (Sub-cluster {label_prefix}.{sid})"
        pct_of_cluster = (100.0 * len(sub_members) / len(parent_members)
                          if parent_members else 0.0)
        pct_of_dataset = (100.0 * len(sub_members) / n_ent if n_ent else 0.0)

        print(f"\n{box_open} {sub_label}")
        print(f"{pipe_indent}Members ({len(sub_members)}, "
              f"{pct_of_cluster:.1f}% of cluster / "
              f"{pct_of_dataset:.1f}% of dataset): "
              f"{', '.join(sorted(sub_members))}\n")
        _print_cluster_profile_block(
            az, sub_label, sub_members, n_ent,
            all_mean, all_raw, all_raw_mean, indent=pipe_indent,
        )
        print(box_close)

        # ── Recurse into children if any ──────────────────────────────────────
        if children:
            # Look up the rule dict for this sub-cluster so names are correct
            child_rules = sub_rules_dict.get(sub_name, {}) if sub_rules_dict else {}
            parent_name_display = sub_name
            print(f"\n{outer_indent}  ── Sub-clusters of '{parent_name_display}' "
                  f"─────────────────────────")
            _print_subcluster_profiles_recursive(
                az=az,
                sub_map=children,
                parent_members=sub_members,
                n_ent=n_ent,
                all_mean=all_mean,
                all_raw=all_raw,
                all_raw_mean=all_raw_mean,
                sub_rules_dict=child_rules,
                label_prefix=f"{label_prefix}.{sid}",
                outer_indent=outer_indent + "  ",
            )


def _print_cluster_profiles(
    az:              'MultiDimensionalAnalyzer',
    clusters:        Dict[int, List[str]],
    rule_id_to_name: Optional[Dict[int, str]]  = None,
    subcluster_tree: Optional[Dict]            = None,
    rule_subclusters:Optional[Dict]            = None,
) -> None:
    """
    Print Section 5 — Full Cluster Profiles.

    When *rule_id_to_name* is provided (rule-based mode is active), cluster
    titles show the archetype name instead of a plain integer.  When
    *subcluster_tree* is also provided, every sub-cluster within each top-level
    cluster is profiled as well.

    Parameters
    ----------
    rule_id_to_name  : optional mapping of cluster-id → archetype name.
    subcluster_tree  : optional tree returned by the sub-cluster analysis step.
    rule_subclusters : optional raw rule dict from main.py (used for threshold
                       annotations next to the sub-cluster profiles).
    """
    is_rule_mode = rule_id_to_name is not None

    _banner("SECTION 5 — FULL CLUSTER PROFILES")
    if is_rule_mode:
        print(_wrap(
            "Rule-based classifier mode is active. Each profile below corresponds to a "
            "named rule-based archetype cluster. Where sub-cluster rules are defined, "
            "every named sub-cluster within the archetype is profiled immediately after "
            "its parent. "
            "Column meanings:"
        ))
    else:
        print(_wrap(
            "Each cluster profile shows, for every feature, how the cluster's average "
            "compares to the overall dataset average after normalisation to [0, 1]. "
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

    all_vecs     = np.array(list(az.normalized_data.values()))
    all_mean     = np.mean(all_vecs, axis=0)
    all_raw      = np.array(list(az.data.values()))
    all_raw_mean = np.mean(all_raw, axis=0)
    n_ent        = len(az.normalized_data)

    for cid in sorted(clusters.keys()):
        members      = clusters[cid]
        cluster_name = (rule_id_to_name or {}).get(cid, f"Cluster {cid}")
        label        = (f"'{cluster_name}' (Cluster {cid})"
                        if is_rule_mode else f"Cluster {cid}")

        _sub_banner(f"{label}  —  {len(members)} members,  "
                    f"{100.0 * len(members) / n_ent:.1f}% of dataset")
        print(f"  Members: {', '.join(sorted(members))}\n")

        _print_cluster_profile_block(
            az, label, members, n_ent, all_mean, all_raw, all_raw_mean, indent="  "
        )

        # ── Sub-cluster profiles (rule-based mode only) ───────────────────────
        if is_rule_mode and subcluster_tree is not None and cid in subcluster_tree:
            sub_node = subcluster_tree[cid]
            sub_map  = sub_node.get('subclusters', {})
            if sub_map:
                sub_rules_for_cluster = (rule_subclusters or {}).get(cluster_name, {})
                print(f"\n  ── Sub-clusters of '{cluster_name}' ─────────────────────────")
                _print_subcluster_profiles_recursive(
                    az=az,
                    sub_map=sub_map,
                    parent_members=members,
                    n_ent=n_ent,
                    all_mean=all_mean,
                    all_raw=all_raw,
                    all_raw_mean=all_raw_mean,
                    sub_rules_dict=sub_rules_for_cluster,
                    label_prefix=str(cid),
                    outer_indent="  ",
                )
        print()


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
