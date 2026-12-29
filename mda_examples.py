"""
mda_examples.py
===============
Self-contained showcase of EVERY feature offered by:

  • MultiDimensionalAnalyzer  (all selector types, normalization, clustering,
                                similarity, compare, group-stats, sub-clusters,
                                query, bootstrap stability, cross-CSV delta)
  • Dendrogram                (threshold / flat coloring, all palettes,
                                per-category dendrograms)
  • Heatmaps                  (overview, category, detail, membership)
  • RuleBasedClassifier       (strict / best mode, MUST / OPTIONAL rules, CSV export)
  • comprehensive_analysis    (all 20 sections via default_configuration)

No external CSV is required – every example builds its own synthetic data.

Run:
    python mda_examples.py
and choose a section from the menu, or pass a number directly:
    python mda_examples.py 3
"""

from __future__ import annotations

import os
import sys
import textwrap
from typing import Any, Dict, List

import numpy as np

# ── Project imports ────────────────────────────────────────────────────────────
from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer
from Dendrogram import Dendrogram
from RuleBasedClassifier import RuleBasedClassifier

# ── Output directory used by all examples ─────────────────────────────────────
_OUT = os.path.join("output", "mda_examples")
os.makedirs(_OUT, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
#  SYNTHETIC DATA FACTORY
# ══════════════════════════════════════════════════════════════════════════════

def _make_synthetic_data(seed: int = 42) -> tuple[Dict[str, List[float]], List[str]]:
    """
    Return (data, headers) for a synthetic dataset of 20 'champions' with
    15 numerical stats grouped logically into three sections:

        Offense  (5 features): Attack, AbilityPower, AttackSpeed, CritChance, ArmorPen
        Defense  (5 features): HP, Armor, MagicResist, HPRegen, Tenacity
        Utility  (5 features): Mana, CDR, Range, MoveSpeed, Lifesteal
    """
    rng = np.random.default_rng(seed)
    headers = [
        # Offense
        "Attack", "AbilityPower", "AttackSpeed", "CritChance", "ArmorPen",
        # Defense
        "HP", "Armor", "MagicResist", "HPRegen", "Tenacity",
        # Utility
        "Mana", "CDR", "Range", "MoveSpeed", "Lifesteal",
    ]

    # Archetypes: (mean vector, label)
    archetypes = {
        "Marksman":  [65, 20, 0.70, 0.25, 15,  520, 25, 30, 6,  10, 350, 15, 550, 330, 12],
        "Mage":      [52, 90, 0.55, 0.05,  5,  510, 22, 32, 7,  10, 800, 30, 575, 325,  2],
        "Tank":      [58, 10, 0.50, 0.00,  5, 980, 60, 52, 14, 30, 400, 10, 150, 340,  3],
        "Assassin":  [72, 40, 0.65, 0.10, 20,  540, 28, 32, 7,  10, 350, 20, 125, 345,  5],
        "Support":   [48, 55, 0.50, 0.00,  5,  575, 35, 38, 10, 20, 700, 25, 525, 330,  8],
    }
    names_per_arch = 4  # 5 archetypes × 4 = 20 champions
    data: Dict[str, List[float]] = {}
    for archetype, means in archetypes.items():
        for i in range(names_per_arch):
            noise = rng.normal(0, 1, len(headers)) * np.array(means) * 0.08
            vec = [max(0.0, float(means[j] + noise[j])) for j in range(len(headers))]
            champion_name = f"{archetype[:3]}{i + 1}"
            data[champion_name] = vec
    return data, headers


def _make_analyzer(
    category_definitions=None,
    seed: int = 42,
    normalize: bool = True,
    method: str = "minmax_symmetric",
) -> MultiDimensionalAnalyzer:
    """Create and return a fully loaded (and optionally normalized) analyzer."""
    az = MultiDimensionalAnalyzer(category_definitions=category_definitions)
    data, headers = _make_synthetic_data(seed)
    az.load_data_from_dict(data, headers)
    if normalize:
        az.normalize_all_data(method=method)
    return az


def _section_header(title: str) -> None:
    bar = "═" * 80
    print(f"\n{bar}")
    print(f"  {title}")
    print(bar)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 1 – MultiDimensionalAnalyzer: loading & normalization
# ══════════════════════════════════════════════════════════════════════════════

def demo_loading_and_normalization():
    """
    Demonstrates:
      • load_data_from_dict          – in-memory loading
      • No categories (single group) – passing an empty dict
      • Auto-inferred categories     – passing None
      • minmax_symmetric / minmax_positive / standard normalization
    """
    _section_header("1 · Loading & Normalization")

    # 1a. No categories (single-group mode)
    print("\n--- 1a. Single-group mode (category_definitions={}) ---")
    az1 = MultiDimensionalAnalyzer(category_definitions={})
    data, headers = _make_synthetic_data()
    az1.load_data_from_dict(data, headers)
    az1.normalize_all_data(method="minmax_symmetric")
    sample_entity = list(az1.normalized_data.keys())[0]
    print(f"  Sample normalized vector ({sample_entity}): "
          f"[{', '.join(f'{v:.3f}' for v in az1.normalized_data[sample_entity][:5])} ...]")

    # 1b. Auto-inferred categories
    print("\n--- 1b. Auto-inferred categories (category_definitions=None) ---")
    az2 = MultiDimensionalAnalyzer(category_definitions=None)
    az2.load_data_from_dict(data, headers)
    az2.normalize_all_data(method="minmax_positive")
    print(f"  Auto-detected categories: {list(az2.category_definitions.keys())}")

    # 1c. All three normalization methods
    for method in ("minmax_symmetric", "minmax_positive", "standard"):
        print(f"\n--- 1c. Normalization method: '{method}' ---")
        az = _make_analyzer(normalize=True, method=method)
        vals = az.normalized_data[sample_entity][:5]
        print(f"  First 5 normalized values for '{sample_entity}': "
              f"[{', '.join(f'{v:.3f}' for v in vals)}]")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 2 – Category selector types
# ══════════════════════════════════════════════════════════════════════════════

def demo_category_selectors():
    """
    Demonstrates every supported category-selector type:
      • (start, end) tuple         – classic range tuple
      • (start, end, step) tuple   – range with step
      • range() object             – Python range
      • str                        – column header name
      • int                        – single column index
      • list mixing all of above   – mixed selector list
      • multiple disjoint ranges   – list of tuples
    """
    _section_header("2 · Category Selector Types")
    data, headers = _make_synthetic_data()

    examples: List[tuple[str, Any]] = [
        ("Tuple (start,end)",          {"Offense": (0, 5), "Defense": (5, 10), "Utility": (10, 15)}),
        ("Tuple with step (0,15,3)",   {"EvenFeatures": (0, 15, 3)}),
        ("range() object",             {"First5": range(0, 5), "Last5": range(10, 15)}),
        ("String header names",        {"Economy": ["Mana", "CDR", "Lifesteal"]}),
        ("Single int index",           {"FirstFeature": 0}),
        ("Mixed list",                 {"Mixed": [(0, 3), "HP", 11, range(13, 15)]}),
        ("Disjoint ranges (list)",     {"Offense": [(0, 5)], "Defense": [(5, 10)], "Util": [(10, 15)]}),
    ]

    for label, cat_defs in examples:
        print(f"\n  Selector type: {label}")
        try:
            az = MultiDimensionalAnalyzer(category_definitions=cat_defs)
            az.load_data_from_dict(data, headers)
            az.normalize_all_data()
            print(f"    ✓ Categories resolved: {list(az.category_definitions.keys())}")
            for cat, indices in {k: az._resolve_category_indices(v)
                                  for k, v in cat_defs.items()}.items():
                print(f"      {cat}: column indices {indices}")
        except Exception as exc:
            print(f"    ✗ Error: {exc}")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 3 – Clustering (full vectors & per-category)
# ══════════════════════════════════════════════════════════════════════════════

def demo_clustering():
    """
    Demonstrates:
      • cluster_full_vectors     – cosine / euclidean / manhattan metrics
      • cluster_by_category      – per named category
      • cluster_entities         – alias method
      • linkage methods          – average, complete, ward
    """
    _section_header("3 · Clustering")
    cat_defs = {"Offense": (0, 5), "Defense": (5, 10), "Utility": (10, 15)}
    az = _make_analyzer(category_definitions=cat_defs)

    # 3a. Full-vector clustering
    print("\n--- 3a. Full vector clustering (cosine, 5 clusters) ---")
    clusters, lm, names = az.cluster_full_vectors(n_clusters=5, metric="cosine")
    print(f"  Returned {len(clusters)} cluster(s).")

    # 3b. Different metrics
    for metric in ("euclidean", "cosine", "manhattan"):
        print(f"\n--- 3b. metric='{metric}', linkage='average' ---")
        c, _, _ = az.cluster_full_vectors(n_clusters=4, metric=metric, linkage_method="average")
        print(f"  Cluster sizes: {[len(v) for v in c.values()]}")

    # 3c. Linkage methods
    for lm_method in ("average", "complete", "ward"):
        print(f"\n--- 3c. linkage_method='{lm_method}' ---")
        c, _, _ = az.cluster_full_vectors(n_clusters=4, metric="euclidean", linkage_method=lm_method)
        print(f"  Cluster sizes: {[len(v) for v in c.values()]}")

    # 3d. Per-category clustering
    for cat in cat_defs:
        print(f"\n--- 3d. cluster_by_category('{cat}', n_clusters=3) ---")
        c, _, _ = az.cluster_by_category(cat, n_clusters=3, metric="cosine")
        print(f"  Cluster sizes: {[len(v) for v in c.values()]}")

    # 3e. Auto k (n_clusters=None)
    print("\n--- 3e. Auto k (n_clusters=None) ---")
    c, _, _ = az.cluster_full_vectors(n_clusters=None, metric="euclidean")
    print(f"  Auto-detected k={len(c)} cluster(s).")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 4 – Similarity & comparison
# ══════════════════════════════════════════════════════════════════════════════

def demo_similarity_and_comparison():
    """
    Demonstrates:
      • find_similar_entities      – cosine / euclidean / partwise, global & per-category
      • compare_entities           – all three metrics
      • compare_entity_to_group    – entity vs group centroid
      • compare_group_to_group     – centroid vs centroid
      • print_similar_entities / print_compare_* convenience wrappers
    """
    _section_header("4 · Similarity & Comparison")
    cat_defs = {"Offense": (0, 5), "Defense": (5, 10), "Utility": (10, 15)}
    az = _make_analyzer(category_definitions=cat_defs)
    entities = list(az.data.keys())
    target = entities[0]

    # 4a. find_similar_entities
    for metric in ("cosine", "euclidean", "partwise"):
        print(f"\n--- 4a. find_similar_entities('{target}', metric='{metric}') ---")
        az.find_similar_entities(target, top_n=3, metric=metric)

    # 4b. find_similar_entities scoped to a category
    print(f"\n--- 4b. find_similar_entities scoped to 'Offense' ---")
    az.find_similar_entities(target, top_n=3, use_category="Offense", metric="cosine")

    # 4c. compare_entities
    b = entities[1]
    for metric in ("cosine", "euclidean", "partwise"):
        print(f"\n--- 4c. compare_entities('{target}', '{b}', metric='{metric}') ---")
        az.compare_entities(target, b, top_n_features=5, metric=metric)

    # 4d. compare_entity_to_group
    group = entities[2:7]
    print(f"\n--- 4d. compare_entity_to_group('{target}', group of {len(group)}) ---")
    az.compare_entity_to_group(target, group, top_n_features=5, metric="cosine")

    # 4e. compare_group_to_group
    group_a = entities[:5]
    group_b = entities[10:15]
    print(f"\n--- 4e. compare_group_to_group (5 vs 5 entities) ---")
    az.compare_group_to_group(group_a, group_b, top_n_features=5, metric="euclidean")

    # 4f. Convenience wrappers
    print(f"\n--- 4f. Convenience wrappers ---")
    az.print_similar_entities(target, top_n=3, metric="euclidean")
    az.print_compare_entities(target, b, top_n=5, metric="cosine")
    az.print_compare_entity_to_group(target, group, top_n=3, metric="euclidean")
    az.print_compare_group_to_group(group_a, group_b, top_n=3, metric="cosine")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 5 – Group data & feature importance
# ══════════════════════════════════════════════════════════════════════════════

def demo_group_stats_and_feature_importance():
    """
    Demonstrates:
      • print_group_data         – four within/vs-dataset sections
      • analyze_feature_importance
      • feature_importance_analysis  (full pipeline helper)
    """
    _section_header("5 · Group Stats & Feature Importance")
    cat_defs = {"Offense": (0, 5), "Defense": (5, 10), "Utility": (10, 15)}
    az = _make_analyzer(category_definitions=cat_defs)
    entities = list(az.data.keys())

    # 5a. print_group_data with top_n=5
    group = entities[:6]
    print(f"\n--- 5a. print_group_data (top 5 features per section) ---")
    az.print_group_data(group, group_name="SampleGroup", top_n=5)

    # 5b. print_group_data with print_all_features=True
    print(f"\n--- 5b. print_group_data (all features) ---")
    az.print_group_data(group[:3], group_name="SmallGroup", print_all_features=True)

    # 5c. analyze_feature_importance for a cluster
    print(f"\n--- 5c. analyze_feature_importance ---")
    clusters, _, _ = az.cluster_full_vectors(n_clusters=4, metric="euclidean")
    for cid in list(clusters.keys())[:2]:
        importance = az.analyze_feature_importance(cid, clusters)
        top5 = list(importance.items())[:5]
        print(f"  Cluster {cid}: top-5 distinguishing features:")
        for feat, score in top5:
            print(f"    {feat}: {score:.4f}")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 6 – Sub-clustering (all modes & parameters)
# ══════════════════════════════════════════════════════════════════════════════

def demo_subclustering():
    """
    Demonstrates cluster_with_subclusters / print_subclusters with:
      • depth 1, 2, 3
      • mode='flat' and mode='dendrogram'
      • n_subclusters fixed vs auto (None)
      • max_subclusters_per_level as int / 'auto' / None
      • cluster_threshold and subcluster_threshold
      • ward linkage
    """
    _section_header("6 · Sub-Clustering")
    cat_defs = {"Offense": (0, 5), "Defense": (5, 10), "Utility": (10, 15)}
    az = _make_analyzer(category_definitions=cat_defs)

    # 6a. depth=1 (top-level only)
    print("\n--- 6a. depth=1 (top-level clusters only) ---")
    az.print_subclusters(n_clusters=5, depth=1)

    # 6b. depth=2, mode='flat', auto sub-clusters
    print("\n--- 6b. depth=2, mode='flat', auto sub-clusters ---")
    az.print_subclusters(n_clusters=5, depth=2, mode="flat")

    # 6c. depth=2, mode='flat', fixed n_subclusters=2
    print("\n--- 6c. depth=2, mode='flat', n_subclusters=2 ---")
    az.print_subclusters(n_clusters=5, n_subclusters=2, depth=2, mode="flat")

    # 6d. depth=3, mode='flat', max_subclusters_per_level=3
    print("\n--- 6d. depth=3, mode='flat', max_subclusters_per_level=3 ---")
    az.print_subclusters(n_clusters=4, depth=3, max_subclusters_per_level=3, mode="flat")

    # 6e. depth=3, mode='flat', max_subclusters_per_level='auto'
    print("\n--- 6e. depth=3, mode='flat', max_subclusters_per_level='auto' ---")
    az.print_subclusters(n_clusters=4, depth=3, max_subclusters_per_level="auto", mode="flat")

    # 6f. mode='dendrogram', depth=2
    print("\n--- 6f. mode='dendrogram', depth=2 ---")
    az.print_subclusters(n_clusters=5, depth=2, mode="dendrogram")

    # 6g. mode='dendrogram', depth=3
    print("\n--- 6g. mode='dendrogram', depth=3 ---")
    az.print_subclusters(n_clusters=5, depth=3, mode="dendrogram")

    # 6h. subcluster_threshold
    print("\n--- 6h. subcluster_threshold=0.3 ---")
    az.print_subclusters(n_clusters=5, depth=2, subcluster_threshold=0.3, mode="flat")

    # 6i. ward linkage
    print("\n--- 6i. linkage_method='ward' ---")
    az.print_subclusters(n_clusters=5, depth=2, linkage_method="ward", mode="flat")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 7 – Entity query / filter
# ══════════════════════════════════════════════════════════════════════════════

def demo_query():
    """
    Demonstrates:
      • query_entities           – range, operator, scalar conditions
      • print_query_results      – formatted table output
      • raw vs normalized value_space
    """
    _section_header("7 · Entity Query / Filter")
    az = _make_analyzer(category_definitions=None)

    # 7a. Range condition
    print("\n--- 7a. Range condition: HP in [600, 9999] ---")
    res = az.print_query_results({"HP": (600, 9999)}, value_space="raw")
    print(f"  → {len(res)} match(es)")

    # 7b. Operator conditions
    print("\n--- 7b. Operator conditions: Armor > 50 AND MoveSpeed >= 340 ---")
    res = az.print_query_results(
        {"Armor": (">", 50), "MoveSpeed": (">=", 340)},
        value_space="raw"
    )
    print(f"  → {len(res)} match(es)")

    # 7c. Combined range + operator
    print("\n--- 7c. Combined: HP > 700 AND AbilityPower < 30 ---")
    res = az.print_query_results(
        {"HP": (">", 700), "AbilityPower": ("<", 30)},
        value_space="raw"
    )
    print(f"  → {len(res)} match(es)")

    # 7d. Not-equal operator
    print("\n--- 7d. Not-equal: Tenacity != 10 ---")
    res = az.query_entities({"Tenacity": ("!=", 10)}, value_space="raw")
    print(f"  → Entities with Tenacity ≠ 10: {len(res)}")

    # 7e. Normalized value space
    print("\n--- 7e. Normalized value space: Attack in [-0.5, 0.5] ---")
    res = az.print_query_results({"Attack": (-0.5, 0.5)}, value_space="normalized")
    print(f"  → {len(res)} match(es)")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 8 – Bootstrap cluster stability
# ══════════════════════════════════════════════════════════════════════════════

def demo_bootstrap_stability():
    """
    Demonstrates:
      • bootstrap_cluster_stability  – 50 iterations for speed
      • print_stability_report
    """
    _section_header("8 · Bootstrap Cluster Stability")
    az = _make_analyzer()

    result = az.bootstrap_cluster_stability(
        n_clusters=5,
        n_iterations=50,
        subsample_fraction=0.80,
        metric="euclidean",
        linkage_method="average",
        random_seed=0,
    )
    az.print_stability_report(result, top_n=5)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 9 – Cross-CSV delta analysis
# ══════════════════════════════════════════════════════════════════════════════

def demo_cross_csv_delta():
    """
    Demonstrates compare_csv_delta / print_csv_delta_report by creating a
    second analyzer with slightly perturbed data simulating a 'patch'.
    """
    _section_header("9 · Cross-CSV Delta Analysis")
    az_v1 = _make_analyzer(seed=42)

    # 'Patch': add noise to seed=99, drop two entities, add two new ones
    data2, headers2 = _make_synthetic_data(seed=99)
    keys = list(data2.keys())
    # Remove two entities (simulate entities removed in a patch)
    data2.pop(keys[0], None)
    data2.pop(keys[1], None)
    # Add two entirely new entities
    rng2 = np.random.default_rng(7)
    data2["NewChamp1"] = list(rng2.uniform(10, 100, len(headers2)))
    data2["NewChamp2"] = list(rng2.uniform(10, 100, len(headers2)))

    az_v2 = MultiDimensionalAnalyzer(category_definitions=None)
    az_v2.load_data_from_dict(data2, headers2)
    az_v2.normalize_all_data()

    delta = az_v1.compare_csv_delta(az_v2, n_clusters=5, metric="euclidean", top_n=5)
    az_v1.print_csv_delta_report(delta, top_n=5, label_a="Patch v1", label_b="Patch v2")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 10 – Comprehensive analysis
# ══════════════════════════════════════════════════════════════════════════════

def demo_comprehensive_analysis():
    """
    Demonstrates comprehensive_analysis which exercises:
      • Full-vector clustering
      • Per-category clustering
      • Category agreement within clusters
      • Cross-category pattern consistency
    """
    _section_header("10 · Comprehensive Analysis")
    cat_defs = {"Offense": (0, 5), "Defense": (5, 10), "Utility": (10, 15)}
    az = _make_analyzer(category_definitions=cat_defs)

    results = az.comprehensive_analysis(n_clusters=5, metric="cosine")
    print(f"\n  Full clusters  : {len(results['full_clusters'])}")
    print(f"  Category linkages returned for: {list(results['category_linkage'].keys())}")
    print(f"  Category clusters returned for: {list(results['category_clusters'].keys())}")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 11 – Dendrograms
# ══════════════════════════════════════════════════════════════════════════════

def demo_dendrograms():
    """
    Demonstrates Dendrogram with:
      • Default threshold coloring
      • Flat-cluster coloring with the Okabe-Ito palette
      • Flat-cluster coloring with the 'distinct' generated palette
      • Flat-cluster coloring with 'tab20' palette
      • Flat-cluster coloring with a custom user-supplied palette
      • Per-category dendrograms (per_category_dendrogram=True)
      • short_label_max=0 (no abbreviation)
      • short_label_max=5 (expand +N labels)
      • Custom ColorOptions object
    """
    _section_header("11 · Dendrograms")
    from Dendrogram import ColorOptions

    cat_defs = {"Offense": (0, 5), "Defense": (5, 10), "Utility": (10, 15)}
    az = _make_analyzer(category_definitions=cat_defs)
    results = az.comprehensive_analysis(n_clusters=5, metric="cosine")

    # 11a. Default dendrogram (threshold coloring)
    print("\n--- 11a. Default threshold coloring ---")
    d = Dendrogram(az, results, title="Demo Default", save_path_name="demo_default",
                   num_clusters=5, out_dir=_OUT)
    d.create_plot_dendrogram()

    # 11b. Flat coloring – Okabe-Ito (auto palette)
    print("\n--- 11b. Flat coloring, auto palette (Okabe-Ito) ---")
    d2 = Dendrogram(az, results, title="Demo Flat Okabe", save_path_name="demo_flat_okabe",
                    num_clusters=5, out_dir=_OUT)
    d2.plot_dendrogram(
        results["full_linkage"], results["names"],
        title="Flat Coloring – Okabe-Ito",
        save_path=os.path.join(_OUT, "dendrograms", "demo_flat_okabe.png"),
        color_by="flat", n_clusters=5,
        show=False,
    )

    # 11c. Flat coloring – 'distinct' palette
    print("\n--- 11c. Flat coloring, 'distinct' palette ---")
    d2.plot_dendrogram(
        results["full_linkage"], results["names"],
        title="Flat Coloring – Distinct Palette",
        save_path=os.path.join(_OUT, "dendrograms", "demo_flat_distinct.png"),
        color_by="flat", n_clusters=5, palette_name="distinct",
        show=False,
    )

    # 11d. Flat coloring – 'tab20' palette
    print("\n--- 11d. Flat coloring, 'tab20' palette ---")
    d2.plot_dendrogram(
        results["full_linkage"], results["names"],
        title="Flat Coloring – Tab20",
        save_path=os.path.join(_OUT, "dendrograms", "demo_flat_tab20.png"),
        color_by="flat", n_clusters=5, palette_name="tab20",
        show=False,
    )

    # 11e. Flat coloring – custom user-supplied palette
    print("\n--- 11e. Flat coloring, custom palette ---")
    custom_palette = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7"]
    d2.plot_dendrogram(
        results["full_linkage"], results["names"],
        title="Flat Coloring – Custom Palette",
        save_path=os.path.join(_OUT, "dendrograms", "demo_flat_custom_palette.png"),
        color_by="flat", n_clusters=5, palette=custom_palette,
        show=False,
    )

    # 11f. Threshold coloring with explicit color_threshold
    print("\n--- 11f. Threshold coloring with explicit color_threshold=0.5 ---")
    d2.plot_dendrogram(
        results["full_linkage"], results["names"],
        title="Threshold Coloring (0.5)",
        save_path=os.path.join(_OUT, "dendrograms", "demo_threshold.png"),
        color_by="threshold", color_threshold=0.5,
        show=False,
    )

    # 11g. short_label_max=0 (disable +N expansion)
    print("\n--- 11g. short_label_max=0 (no abbreviation) ---")
    d3 = Dendrogram(az, results, title="No Abbreviation", save_path_name="demo_no_abbrev",
                    num_clusters=5, short_label_max=0, out_dir=_OUT)
    d3.create_plot_dendrogram()

    # 11h. short_label_max=5 (expand +N labels up to 5 extras)
    print("\n--- 11h. short_label_max=5 ---")
    d4 = Dendrogram(az, results, title="Expand +N Labels", save_path_name="demo_expand_labels",
                    num_clusters=5, short_label_max=5, out_dir=_OUT)
    d4.create_plot_dendrogram()

    # 11i. Per-category dendrograms
    print("\n--- 11i. Per-category dendrograms ---")
    d5 = Dendrogram(az, results, title="Per-Category", save_path_name="demo_per_cat",
                    num_clusters=5, per_category_dendrogram=True, out_dir=_OUT)
    d5.create_plot_dendrogram()

    # 11j. Using a ColorOptions object directly
    print("\n--- 11j. ColorOptions object – flat + distinct palette ---")
    co = ColorOptions()
    co.color_by = "flat"
    co.n_clusters = 5
    co.palette_name = "distinct"
    d2.plot_dendrogram(
        results["full_linkage"], results["names"],
        title="ColorOptions Object Demo",
        save_path=os.path.join(_OUT, "dendrograms", "demo_color_options.png"),
        coloring=co,
        show=False,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 12 – Heatmaps
# ══════════════════════════════════════════════════════════════════════════════

def demo_heatmaps():
    """
    Demonstrates every heatmap module:
      • heatmaps_overview          – full-dataset correlation / feature matrix
      • heatmaps_category          – per-category correlation matrices
      • heatmaps_category_detail   – per-entity per-category feature breakdown
      • heatmaps_category_membership – cluster membership heatmap
    All plots are saved to _OUT/heatmaps/.
    """
    _section_header("12 · Heatmaps")
    try:
        from analysis_sections.heatmaps_overview import plot_heatmaps_overview
        from analysis_sections.heatmaps_category import plot_heatmaps_category
        from analysis_sections.heatmaps_category_detail import plot_heatmaps_category_detail
        from analysis_sections.heatmaps_category_membership import plot_heatmaps_category_membership
    except ImportError as exc:
        print(f"  ⚠ Could not import heatmap modules: {exc}")
        return

    cat_defs = {"Offense": (0, 5), "Defense": (5, 10), "Utility": (10, 15)}
    az = _make_analyzer(category_definitions=cat_defs)
    results = az.comprehensive_analysis(n_clusters=5, metric="cosine")

    hm_dir = os.path.join(_OUT, "heatmaps")
    os.makedirs(hm_dir, exist_ok=True)

    # 12a. Overview heatmap
    print("\n--- 12a. Overview heatmap ---")
    try:
        plot_heatmaps_overview(az, results, out_dir=hm_dir)
        print("  ✓ Overview heatmap saved.")
    except Exception as exc:
        print(f"  ⚠ Overview heatmap failed: {exc}")

    # 12b. Category heatmaps
    print("\n--- 12b. Per-category heatmaps ---")
    try:
        plot_heatmaps_category(az, results, out_dir=hm_dir)
        print("  ✓ Category heatmaps saved.")
    except Exception as exc:
        print(f"  ⚠ Category heatmaps failed: {exc}")

    # 12c. Category-detail heatmaps
    print("\n--- 12c. Category-detail heatmaps ---")
    try:
        plot_heatmaps_category_detail(az, results, out_dir=hm_dir)
        print("  ✓ Category-detail heatmaps saved.")
    except Exception as exc:
        print(f"  ⚠ Category-detail heatmaps failed: {exc}")

    # 12d. Category-membership heatmap
    print("\n--- 12d. Category-membership heatmap ---")
    try:
        plot_heatmaps_category_membership(az, results, out_dir=hm_dir)
        print("  ✓ Category-membership heatmap saved.")
    except Exception as exc:
        print(f"  ⚠ Category-membership heatmap failed: {exc}")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 13 – Rule-based classification
# ══════════════════════════════════════════════════════════════════════════════

def demo_rule_based():
    """
    Demonstrates RuleBasedClassifier with:
      • 'strict' mode — MUST rules gate assignment, OPTIONAL add score
      • 'best' mode   — all rules contribute to score, highest wins
      • MUST + OPTIONAL rules mixed
      • Fallback / catch-all sub-cluster
      • export_csv
      • clusters_from_report / int_clusters_from_report
      • raw vs normalized value_space
    """
    _section_header("13 · Rule-Based Classification")
    az = _make_analyzer(category_definitions=None, normalize=True)

    # --- Rules (using raw feature values) ------------------------------------
    rules_strict = {
        "Tank": {
            "HP":    (700, 9999),
            "Armor": {"range": (45, 9999), "type": "MUST"},
            "CDR":   {"range": (0, 20),    "type": "OPTIONAL"},
        },
        "Mage": {
            "AbilityPower": (60, 9999),
            "Mana":         (600, 9999),
            "HP":           {"range": (0, 700), "type": "OPTIONAL"},
        },
        "Marksman": {
            "Attack":      (58, 9999),
            "AttackSpeed": (0.60, 9999),
            "Range":       (450, 9999),
            "Lifesteal":   {"range": (8, 9999), "type": "OPTIONAL"},
        },
        "Assassin": {
            "Attack":    (60, 9999),
            "ArmorPen":  (12, 9999),
            "HP":        {"range": (0, 650), "type": "OPTIONAL"},
        },
        "Support": {
            "Mana":  (550, 9999),
            "CDR":   (20, 9999),
            "Range": {"range": (450, 9999), "type": "OPTIONAL"},
        },
        "Other": {},  # catch-all fallback
    }

    # 13a. Strict mode
    print("\n--- 13a. Strict mode ---")
    clf_strict = RuleBasedClassifier(
        rules_strict,
        cluster_name="AllChampions",
        match_mode="strict",
        value_space="raw",
    )
    report_strict = clf_strict.fit(az)
    clf_strict.print_report(report_strict, top_n_borderline=5)
    clf_strict.export_csv(report_strict, "rule_strict.csv", out_dir=_OUT)

    named = clf_strict.clusters_from_report(report_strict)
    print(f"\n  Named sub-cluster sizes: { {k: len(v) for k, v in named.items()} }")

    int_c, id_map = clf_strict.int_clusters_from_report(report_strict)
    print(f"  Integer cluster IDs: {id_map}")

    # 13b. Best mode (same rules, no gates)
    print("\n--- 13b. Best mode ---")
    clf_best = RuleBasedClassifier(
        rules_strict,
        cluster_name="AllChampions",
        match_mode="best",
        value_space="raw",
    )
    report_best = clf_best.fit(az)
    clf_best.print_report(report_best, top_n_borderline=5)
    clf_best.export_csv(report_best, "rule_best.csv", out_dir=_OUT)

    # 13c. Normalized value space
    print("\n--- 13c. Normalized value space ---")
    rules_norm = {
        "HighOffense":  {"Attack": (-1.0, 0.5)},
        "HighDefense":  {"HP":     (0.0,  1.0), "Armor": (0.0, 1.0)},
        "Balanced":     {},
    }
    clf_norm = RuleBasedClassifier(
        rules_norm,
        cluster_name="AllChampions",
        match_mode="strict",
        value_space="normalized",
    )
    report_norm = clf_norm.fit(az)
    clf_norm.print_report(report_norm, top_n_borderline=5)

    # 13d. OPTIONAL-only rules (should never block in strict mode)
    print("\n--- 13d. OPTIONAL-only rules (strict mode, never blocks) ---")
    rules_opt = {
        "High-CDR":    {"CDR":  {"range": (20, 9999), "type": "OPTIONAL"}},
        "High-Range":  {"Range": {"range": (400, 9999), "type": "OPTIONAL"}},
        "Other":       {},
    }
    clf_opt = RuleBasedClassifier(rules_opt, match_mode="strict", value_space="raw")
    report_opt = clf_opt.fit(az)
    summary = clf_opt.clusters_from_report(report_opt)
    print(f"  OPTIONAL-only assignment counts: { {k: len(v) for k, v in summary.items()} }")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 14 – default_configuration_comprehensive (all 20 sections)
# ══════════════════════════════════════════════════════════════════════════════

def demo_default_configuration_comprehensive():
    """
    Runs the full default_configuration_comprehensive pipeline which exercises
    all 20 analysis sections end-to-end using the synthetic data written to a
    temporary CSV so the pipeline's CSV-loading path is exercised.
    """
    _section_header("14 · default_configuration_comprehensive (all 20 sections)")

    try:
        from default_configuration_comprehensive import run_comprehensive_analysis
    except ImportError as exc:
        print(f"  ⚠ Could not import default_configuration_comprehensive: {exc}")
        _run_comprehensive_fallback()
        return

    # Build a temporary CSV from synthetic data
    import csv as _csv
    tmp_csv = os.path.join("input", "_mda_examples_synthetic.csv")
    os.makedirs("input", exist_ok=True)
    data, headers = _make_synthetic_data()
    with open(tmp_csv, "w", newline="", encoding="utf-8") as f:
        writer = _csv.writer(f)
        writer.writerow(["Name"] + headers)
        for name, vec in data.items():
            writer.writerow([name] + [f"{v:.4f}" for v in vec])
    print(f"  ✓ Synthetic CSV written to {tmp_csv}")

    try:
        run_comprehensive_analysis(
            csv_file="_mda_examples_synthetic.csv",
            category_definitions={
                "Offense": (0, 5),
                "Defense": (5, 10),
                "Utility": (10, 15),
            },
            n_clusters=5,
            out_dir=_OUT,
        )
    except TypeError:
        # Older signature – try without out_dir
        try:
            run_comprehensive_analysis(
                csv_file="_mda_examples_synthetic.csv",
                category_definitions={
                    "Offense": (0, 5),
                    "Defense": (5, 10),
                    "Utility": (10, 15),
                },
                n_clusters=5,
            )
        except Exception as exc2:
            print(f"  ⚠ Comprehensive analysis failed: {exc2}")
            _run_comprehensive_fallback()
    except Exception as exc:
        print(f"  ⚠ Comprehensive analysis failed: {exc}")
        _run_comprehensive_fallback()


def _run_comprehensive_fallback():
    """
    Fallback: manually invoke comprehensive_analysis when
    default_configuration_comprehensive is unavailable or fails.
    """
    print("\n  Running fallback: comprehensive_analysis() directly …")
    cat_defs = {"Offense": (0, 5), "Defense": (5, 10), "Utility": (10, 15)}
    az = _make_analyzer(category_definitions=cat_defs)
    az.comprehensive_analysis(n_clusters=5, metric="cosine")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 15 – analyze_category_agreement (standalone)
# ══════════════════════════════════════════════════════════════════════════════

def demo_category_agreement():
    """
    Demonstrates analyze_category_agreement for every cluster × every category.
    """
    _section_header("15 · Category Agreement within Clusters")
    cat_defs = {"Offense": (0, 5), "Defense": (5, 10), "Utility": (10, 15)}
    az = _make_analyzer(category_definitions=cat_defs)
    clusters, _, _ = az.cluster_full_vectors(n_clusters=5, metric="cosine")

    for cid, members in sorted(clusters.items()):
        print(f"\n  Cluster {cid} ({len(members)} members):")
        for cat in cat_defs:
            agr = az.analyze_category_agreement(members, cat)
            print(f"    {cat} agreement: {agr:.4f}")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 16 – export_results (JSON export)
# ══════════════════════════════════════════════════════════════════════════════

def demo_export():
    """Demonstrates export_results writing the full cluster hierarchy to JSON."""
    _section_header("16 · Export Results to JSON")
    cat_defs = {"Offense": (0, 5), "Defense": (5, 10), "Utility": (10, 15)}
    az = _make_analyzer(category_definitions=cat_defs)
    results = az.comprehensive_analysis(n_clusters=5, metric="cosine")
    az.export_results(results, filename="demo_export.json", out_dir=_OUT)
    print(f"  ✓ JSON exported to {os.path.join(_OUT, 'demo_export.json')}")


# ══════════════════════════════════════════════════════════════════════════════
#  MENU
# ══════════════════════════════════════════════════════════════════════════════

_DEMOS = [
    (1,  "Loading & Normalization",                    demo_loading_and_normalization),
    (2,  "Category Selector Types",                    demo_category_selectors),
    (3,  "Clustering (full & per-category)",           demo_clustering),
    (4,  "Similarity & Comparison",                    demo_similarity_and_comparison),
    (5,  "Group Stats & Feature Importance",           demo_group_stats_and_feature_importance),
    (6,  "Sub-Clustering (all modes & params)",        demo_subclustering),
    (7,  "Entity Query / Filter",                      demo_query),
    (8,  "Bootstrap Cluster Stability",                demo_bootstrap_stability),
    (9,  "Cross-CSV Delta Analysis",                   demo_cross_csv_delta),
    (10, "Comprehensive Analysis",                     demo_comprehensive_analysis),
    (11, "Dendrograms (all coloring & palettes)",      demo_dendrograms),
    (12, "Heatmaps (all types)",                       demo_heatmaps),
    (13, "Rule-Based Classification",                  demo_rule_based),
    (14, "default_configuration_comprehensive (all 20 sections)", demo_default_configuration_comprehensive),
    (15, "Category Agreement within Clusters",         demo_category_agreement),
    (16, "Export Results to JSON",                     demo_export),
    (0,  "Run ALL demos",                              None),
]


def _print_menu() -> None:
    print("\n" + "═" * 80)
    print("  mda_examples.py  –  MultiDimensionalAnalyzer Feature Showcase")
    print("═" * 80)
    for num, label, _ in _DEMOS:
        tag = " (run everything)" if num == 0 else ""
        print(f"  [{num:>2}]  {label}{tag}")
    print("═" * 80)


def main() -> None:
    # Allow passing the demo number directly on the command line
    if len(sys.argv) > 1:
        try:
            choice = int(sys.argv[1])
        except ValueError:
            print(f"Usage: python mda_examples.py [demo_number]")
            sys.exit(1)
    else:
        _print_menu()
        raw = input("\nEnter demo number (or press Enter for menu): ").strip()
        if not raw:
            _print_menu()
            return
        try:
            choice = int(raw)
        except ValueError:
            print("Invalid input.")
            return

    if choice == 0:
        for num, label, fn in _DEMOS:
            if fn is not None:
                print(f"\n\n{'▶' * 3}  Running demo {num}: {label}  {'◀' * 3}")
                try:
                    fn()
                except Exception as exc:
                    print(f"  ✗ Demo {num} raised an exception: {exc}")
        print("\n\n✓ All demos completed.")
        return

    matching = [(num, label, fn) for num, label, fn in _DEMOS if num == choice]
    if not matching:
        print(f"Demo {choice} not found.")
        return

    num, label, fn = matching[0]
    print(f"\n▶  Running demo {num}: {label}")
    fn()
    print(f"\n✓ Demo {num} completed.")


if __name__ == "__main__":
    main()

from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer
from Dendrogram import Dendrogram

CSV_FILE = "patch_16.7.1_champStats.csv"

# ── shared champion names used across examples ────────────────────────────────
CHAMP_A       = 'Aatrox'
CHAMP_B       = "Rek'Sai"
CHAMP_C       = 'Mordekaiser'
CHAMP_D       = 'Ahri'
GROUP_A       = [CHAMP_A, CHAMP_D]       # used as "group A" in group-vs-group
GROUP_B       = [CHAMP_B, CHAMP_C]       # used as "group B" in group-vs-group
METRIC        = 'euclidean'
TOP_N         = 5
TOP_N_GROUP   = 3

# ============================================================================
# Category definition showcase
# ============================================================================
#
# CSV feature columns (0-based, after the "Name" column):
#   0  HP                    9  Attack Range
#   1  HP Per Level         10  HP Regen
#   2  MP                   11  HP Regen Per Level
#   3  MP Per Level         12  MP Regen
#   4  Move Speed           13  MP Regen Per Level
#   5  Armor                14  Attack Damage
#   6  Armour Per Level     15  Attack Damage Per Level
#   7  Spell Block          16  Attack Speed
#   8  Spell Block Per Level 17  Attack Speed Per Level
#
# Selector types supported:
#   int          → single column by position
#   str          → single column by CSV header name
#   range(...)   → Python range object
#   (s, e)       → classic (start, end) range tuple
#   (s, e, step) → range tuple with step (any-size tuple)
#   list of any  → mix the above freely

# --- (A) Classic (start, end) tuple pairs — existing behaviour ---
category_definitions_classic = {
    'HP':           [(0, 2), (10, 12)],   # HP + HP Per Level, HP Regen + HP Regen Per Level
    'MP':           [(2, 4), (12, 14)],   # MP + MP Per Level, MP Regen + MP Regen Per Level
    'Move Speed':   (4, 5),               # Move Speed
    'Armor':        (5, 7),               # Armor + Armour Per Level
    'Spell Block':  (7, 9),               # Spell Block + Spell Block Per Level
    'Attack Range': (9, 10),              # Attack Range
    'Attack':       (14, 18),             # Attack Damage, Attack Damage Per Level, Attack Speed, Attack Speed Per Level
}

# --- (B) Single int — column by position ---
category_definitions_by_position = {
    'HP Base':          0,    # feature at index 0  → "HP"
    'MP Base':          2,    # feature at index 2  → "MP"
    'Move Speed':       4,
    'Base Armor':       5,
    'Base Spell Block': 7,
    'Attack Range':     9,
    'Base Attack Dmg':  14,
    'Attack Speed':     16,
}

# --- (C) CSV header name strings ---
category_definitions_by_name = {
    'Tankiness':     ['HP', 'Armor', 'Spell Block'],
    'Mobility':      'Move Speed',           # single string also works
    'Offense':       ['Attack Damage', 'Attack Speed', 'Attack Range'],
    'Scaling':       ['HP Per Level', 'Armor Per Level',
                      'Attack Damage Per Level', 'Attack Speed Per Level'],
    'Sustain':       ['HP Regen', 'HP Regen Per Level',
                      'MP Regen', 'MP Regen Per Level'],
}

# --- (D) range() objects ---
category_definitions_by_range = {
    'Base Stats':        range(0, 10, 2),    # every-other index: 0,2,4,6,8  (step tuple equivalent)
    'Per-Level Stats':   range(1, 18, 2),    # 1,3,5,7,9,11,13,15,17
}

# --- (E) Step tuples — (start, end, step) — any-size tuple ---
category_definitions_step_tuples = {
    'Even-indexed':  (0, 18, 2),   # 0,2,4,...,16  — base values
    'Odd-indexed':   (1, 18, 2),   # 1,3,5,...,17  — per-level values
}

# --- (F) Mixed lists — combine int, str, range, and tuple freely ---
category_definitions_mixed = {
    # HP-related columns: base HP by name + HP regen by position + HP/level by name
    'HP Group':      ['HP', 10, 'HP Per Level', 'HP Regen Per Level'],

    # Armor + Spell Block via range tuple, then Attack Range by header
    'Defensive':     [(5, 9), 'Attack Range'],

    # Attack columns: step-tuple for base attack + per-level, plus Attack Range by int
    'Offensive':     [(14, 18, 1), 9],      # (14,18,1) == range(14,18), plus index 9

    # Mobility: single string + single int (same column, deduplication test)
    'Movement':      ['Move Speed', 4],     # 'Move Speed' and index 4 are the same → deduplicated
}


# ── helpers ───────────────────────────────────────────────────────────────────

def _run_comparisons(az: MultiDimensionalAnalyzer) -> None:
    """Print entity-to-entity, entity-to-group and group-to-group comparisons."""
    print(f"\n{'─' * 60}")
    print("Entity-to-entity comparisons")
    print(f"{'─' * 60}")
    az.print_similar_entities(CHAMP_A, top_n=TOP_N, metric=METRIC)
    az.print_similar_entities(CHAMP_B, top_n=TOP_N, metric=METRIC)
    az.print_similar_entities(CHAMP_C, top_n=TOP_N, metric=METRIC)
    az.print_compare_entities(CHAMP_A, CHAMP_B, top_n=TOP_N, metric=METRIC)
    az.print_compare_entities(CHAMP_A, CHAMP_C, top_n=TOP_N, metric=METRIC)
    az.print_compare_entities(CHAMP_B, CHAMP_C, top_n=TOP_N, metric=METRIC)

    print(f"\n{'─' * 60}")
    print("Entity-to-group comparisons")
    print(f"{'─' * 60}")
    az.print_compare_entity_to_group(CHAMP_A, GROUP_B, top_n=TOP_N_GROUP, metric=METRIC)
    az.print_compare_entity_to_group(CHAMP_B, GROUP_A, top_n=TOP_N_GROUP, metric=METRIC)
    az.print_compare_entity_to_group(CHAMP_C, GROUP_A, top_n=TOP_N_GROUP, metric=METRIC)

    print(f"\n{'─' * 60}")
    print("Group-to-group comparisons")
    print(f"{'─' * 60}")
    az.print_compare_group_to_group(GROUP_A, GROUP_B, top_n=TOP_N_GROUP, metric=METRIC)

    print(f"\n{'─' * 60}")
    print("Group profile")
    print(f"{'─' * 60}")
    az.print_group_data(GROUP_B, group_name="Rek-Morde", top_n=TOP_N, print_all_features=False)


def _finish(
    az: MultiDimensionalAnalyzer,
    results,
    title: str,
    save_name: str,
    json_name: str,
    n_clusters: int = 8,
    depth: int = 2,
    n_subclusters: int = None,
    max_subclusters_per_level=None,
) -> None:
    """
    Plot dendrogram, run hierarchical sub-cluster analysis, and export results.

    Sub-cluster parameters
    ----------------------
    depth                    : Total hierarchy levels (1 = top only, 2 = top + 1
                               sub-level, 3 = top + 2 sub-levels, …).
    n_subclusters            : Fixed child count at every sub-level, or None for auto.
    max_subclusters_per_level: int cap, 'auto', or None (see cluster_with_subclusters).
    """
    dg = Dendrogram(az, results, title=title, save_path_name=save_name,
                    num_clusters=n_clusters)
    dg.create_plot_dendrogram()

    print(f"\n{'─' * 80}")
    depth_desc = (
        "top-level only" if depth == 1
        else f"{depth - 1} sub-level{'s' if depth - 1 > 1 else ''}"
    )
    mscpl_desc = (
        str(max_subclusters_per_level)
        if isinstance(max_subclusters_per_level, int)
        else ("auto" if max_subclusters_per_level == 'auto' else "uncapped auto")
    )
    print(f"SUB-CLUSTER ANALYSIS  (depth={depth} [{depth_desc}], "
          f"max_per_level={mscpl_desc})")
    print(f"{'─' * 80}")

    subcluster_tree = az.print_subclusters(
        n_clusters=n_clusters,
        n_subclusters=n_subclusters,
        max_subclusters_per_level=max_subclusters_per_level,
        depth=depth,
        metric=METRIC,
    )

    results['subcluster_tree'] = subcluster_tree
    az.export_results(results, json_name)
    print(f"\n✓ Saved dendrogram '{save_name}' and '{json_name}'")


def _finish_with_subclusters(
    az: MultiDimensionalAnalyzer,
    results,
    title: str,
    save_name: str,
    json_name: str,
    n_clusters: int = 8,
    *,
    depth: int = 2,
    n_subclusters=None,
    max_subclusters_per_level=None,
    cluster_threshold=None,
    subcluster_threshold=None,
    metric: str = METRIC,
) -> None:
    """
    Run the full dendrogram + export flow, then append a hierarchical
    sub-cluster analysis on top.
    """
    _finish(az, results, title=title, save_name=save_name,
            json_name=json_name, n_clusters=n_clusters)

    depth_label = (
        "top-level only" if depth == 1
        else f"{depth - 1} sub-level{'s' if depth - 1 > 1 else ''}"
    )
    print(f"\n{'=' * 80}")
    print(f"SUB-CLUSTER ANALYSIS  (depth={depth} → {depth_label})")
    print(f"{'=' * 80}")

    az.print_subclusters(
        n_clusters=n_clusters,
        n_subclusters=n_subclusters,
        max_subclusters_per_level=max_subclusters_per_level,
        depth=depth,
        cluster_threshold=cluster_threshold,
        subcluster_threshold=subcluster_threshold,
        metric=metric,
    )


# ── example functions ─────────────────────────────────────────────────────────

def run_example_1() -> None:
    """Auto-inferred categories — no definitions provided (baseline behaviour)."""
    print("\n### EXAMPLE 1: Auto-inferred categories ###")
    print("  Categories are detected automatically after loading the CSV.")

    az = MultiDimensionalAnalyzer()
    az.load_data_from_csv(CSV_FILE)
    az.auto_detect_categories(num_categories=8)
    az.normalize_all_data(method='minmax_positive')
    results = az.feature_importance_analysis()
    _run_comparisons(az)
    _finish(az, results,
            title="Champion Dendrogram (auto-inferred categories)",
            save_name="dendrogram_ex1_auto",
            json_name="results_ex1_auto.json")


def run_example_2() -> None:
    """Classic (start, end) range tuple definitions — existing behaviour."""
    print("\n### EXAMPLE 2: Classic (start, end) range tuples ###")
    print("  Categories defined as (start, end) or [(start, end), ...] index pairs.")
    print(f"  Definitions used: {category_definitions_classic}")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    results = az.feature_importance_analysis()
    _run_comparisons(az)
    _finish(az, results,
            title="Champion Dendrogram (classic range tuples)",
            save_name="dendrogram_ex2_classic",
            json_name="results_ex2_classic.json")


def run_example_3() -> None:
    """Single integer column position per category — NEW selector type."""
    print("\n### EXAMPLE 3: Single integer column position ###")
    print("  Each category contains exactly one feature, addressed by its 0-based index.")
    print(f"  Definitions used: {category_definitions_by_position}")

    az = MultiDimensionalAnalyzer(category_definitions_by_position)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    results = az.feature_importance_analysis()
    _run_comparisons(az)
    _finish(az, results,
            title="Champion Dendrogram (column-position categories)",
            save_name="dendrogram_ex3_position",
            json_name="results_ex3_position.json")


def run_example_4() -> None:
    """CSV header name strings as selectors — NEW selector type."""
    print("\n### EXAMPLE 4: CSV header name strings ###")
    print("  Columns are selected by their exact header name from the CSV.")
    print(f"  Definitions used: {category_definitions_by_name}")

    az = MultiDimensionalAnalyzer(category_definitions_by_name)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    results = az.feature_importance_analysis()
    _run_comparisons(az)
    _finish(az, results,
            title="Champion Dendrogram (header-name categories)",
            save_name="dendrogram_ex4_names",
            json_name="results_ex4_names.json")


def run_example_5() -> None:
    """Python range() objects as selectors — NEW selector type."""
    print("\n### EXAMPLE 5: Python range() objects ###")
    print("  range(0, 10, 2) selects feature indices 0, 2, 4, 6, 8.")
    print(f"  Definitions used: {category_definitions_by_range}")

    az = MultiDimensionalAnalyzer(category_definitions_by_range)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    results = az.feature_importance_analysis()
    _run_comparisons(az)
    _finish(az, results,
            title="Champion Dendrogram (range() categories)",
            save_name="dendrogram_ex5_range",
            json_name="results_ex5_range.json")


def run_example_6() -> None:
    """Step tuples (start, end, step) — NEW any-size tuple support."""
    print("\n### EXAMPLE 6: Step tuples (start, end, step) ###")
    print("  (0, 18, 2) behaves like range(0, 18, 2) — selects every other feature.")
    print(f"  Definitions used: {category_definitions_step_tuples}")

    az = MultiDimensionalAnalyzer(category_definitions_step_tuples)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    results = az.feature_importance_analysis()
    _run_comparisons(az)
    _finish(az, results,
            title="Champion Dendrogram (step-tuple categories)",
            save_name="dendrogram_ex6_step",
            json_name="results_ex6_step.json")


def run_example_7() -> None:
    """Mixed lists: int + str + range + tuple freely combined — NEW."""
    print("\n### EXAMPLE 7: Mixed category definitions ###")
    print("  A single category can combine header names, index positions, and range specs.")
    print("  Duplicate indices within one category are automatically deduplicated.")
    print(f"  Definitions used: {category_definitions_mixed}")

    az = MultiDimensionalAnalyzer(category_definitions_mixed)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    results = az.feature_importance_analysis()
    _run_comparisons(az)
    _finish(az, results,
            title="Champion Dendrogram (mixed category definitions)",
            save_name="dendrogram_ex7_mixed",
            json_name="results_ex7_mixed.json")


def run_example_8() -> None:
    """Find tuples of 5 similar items — the entity plus its 4 nearest neighbours."""
    print("\n### EXAMPLE 8: 5-item similarity tuples ###")
    print("  For every champion we find the 4 most similar champions,")
    print("  producing a quintuple (entity + 4 neighbours).")
    print("  Duplicate tuples (same set of 5) are removed before printing.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')

    TUPLE_SIZE = 5
    NEIGHBOURS = TUPLE_SIZE - 1

    seen: set = set()
    quintuples = []

    all_entities = list(az.normalized_data.keys())

    for entity in all_entities:
        try:
            similar = az.find_similar_entities(entity, top_n=NEIGHBOURS, metric=METRIC)
        except ValueError:
            continue

        neighbours = [name for name, _ in similar]
        if len(neighbours) < NEIGHBOURS:
            continue

        group = tuple(sorted([entity] + neighbours))
        if group in seen:
            continue
        seen.add(group)
        quintuples.append((entity, neighbours, [score for _, score in similar]))

    print(f"\n{'=' * 80}")
    print(f"5-ITEM SIMILARITY TUPLES  ({len(quintuples)} unique tuples found)")
    print(f"{'=' * 80}")
    for i, (anchor, neighbours, scores) in enumerate(quintuples, start=1):
        neighbour_str = ", ".join(
            f"{n} ({s:.4f})" for n, s in zip(neighbours, scores)
        )
        print(f"  {i:>4}. [{anchor}]  →  {neighbour_str}")

    print(f"\n✓ Total unique 5-item tuples: {len(quintuples)}")


def run_example_9() -> None:
    """Sub-clusters — both cluster count and sub-cluster count auto-detected."""
    print("\n### EXAMPLE 9: Sub-clusters — fully automatic ###")
    print("  Neither n_clusters nor n_subclusters is specified.")
    print("  The elbow heuristic independently determines both levels.\n")

    az = MultiDimensionalAnalyzer(category_definitions_by_name)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    az.print_subclusters(metric=METRIC)


def run_example_10() -> None:
    """Sub-clusters — fixed top-level clusters, auto-detected sub-clusters."""
    print("\n### EXAMPLE 10: Sub-clusters — stated clusters, auto sub-clusters ###")
    print(f"  n_clusters=6 is fixed; sub-cluster count is auto-detected per cluster.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    az.print_subclusters(n_clusters=6, metric=METRIC)


def run_example_11() -> None:
    """Sub-clusters — auto-detected clusters, fixed sub-cluster count."""
    print("\n### EXAMPLE 11: Sub-clusters — auto clusters, stated sub-clusters ###")
    print(f"  n_subclusters=3 is fixed for every cluster; top-level k is auto-detected.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    az.print_subclusters(n_subclusters=3, metric=METRIC)


def run_example_12() -> None:
    """Sub-clusters — both cluster and sub-cluster count stated explicitly."""
    print("\n### EXAMPLE 12: Sub-clusters — both counts stated ###")
    print(f"  n_clusters=5, n_subclusters=2 — fully manual configuration.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    az.print_subclusters(n_clusters=5, n_subclusters=2, metric=METRIC)


def run_example_13() -> None:
    """Sub-clusters — threshold-driven auto-detection at both levels."""
    print("\n### EXAMPLE 13: Sub-clusters — custom thresholds ###")
    print("  cluster_threshold=0.6 controls where the top-level tree is cut.")
    print("  subcluster_threshold=0.3 controls where each sub-tree is cut.")
    print("  Lower thresholds produce more (finer) groups.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    az.print_subclusters(
        cluster_threshold=0.6,
        subcluster_threshold=0.3,
        metric=METRIC,
    )


def run_example_14() -> None:
    """depth=1 — top-level clusters only, no sub-clustering at all."""
    print("\n### EXAMPLE 14: depth=1 — top-level clusters only ###")
    print("  The analysis stops after forming top-level clusters.")
    print("  No sub-clustering is performed regardless of other parameters.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    result = az.print_subclusters(
        n_clusters=6,
        depth=1,
        metric=METRIC,
    )

    for cid, node in result.items():
        assert node['subclusters'] == {}, \
            f"Expected no subclusters for depth=1, got some in cluster {cid}"
    print("\n✓ Confirmed: no sub-clusters produced at depth=1")


def run_example_15() -> None:
    """depth=2 (default), auto k — standard one sub-level behaviour."""
    print("\n### EXAMPLE 15: depth=2, auto k (default) ###")
    print("  depth=2 is the default: top-level clusters + one layer of sub-clusters.")
    print("  Both k values are auto-detected via the elbow heuristic.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    az.print_subclusters(
        depth=2,
        metric=METRIC,
    )


def run_example_16() -> None:
    """depth=2, max_subclusters_per_level=3 — hard integer cap per node."""
    print("\n### EXAMPLE 16: depth=2, max_subclusters_per_level=3 ###")
    print("  At most 3 sub-clusters are produced per top-level cluster,")
    print("  regardless of what the elbow heuristic would suggest.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    az.print_subclusters(
        n_clusters=6,
        depth=2,
        max_subclusters_per_level=3,
        metric=METRIC,
    )


def run_example_17() -> None:
    """depth=2, max_subclusters_per_level='auto' — explicit sqrt heuristic cap."""
    print("\n### EXAMPLE 17: depth=2, max_subclusters_per_level='auto' ###")
    print("  'auto' makes the sqrt-based heuristic cap explicit in the output.")
    print("  Functionally equivalent to None but documents intent clearly.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    az.print_subclusters(
        n_clusters=6,
        depth=2,
        max_subclusters_per_level='auto',
        metric=METRIC,
    )


def run_example_18() -> None:
    """depth=3, auto k — two layers of sub-clusters, all k auto-detected."""
    print("\n### EXAMPLE 18: depth=3 — two sub-levels, auto k ###")
    print("  depth=3 adds a second sub-clustering layer.")
    print("  k is auto-detected independently at each node and each level.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    az.print_subclusters(
        n_clusters=6,
        depth=3,
        metric=METRIC,
    )


def run_example_19() -> None:
    """depth=3, max_subclusters_per_level=2 — binary-like hierarchy."""
    print("\n### EXAMPLE 19: depth=3, max_subclusters_per_level=2 (binary splits) ###")
    print("  Every node at every sub-level splits into at most 2 children,")
    print("  producing a compact binary-like tree.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    az.print_subclusters(
        n_clusters=6,
        depth=3,
        max_subclusters_per_level=2,
        metric=METRIC,
    )


def run_example_20() -> None:
    """depth=3, fixed n_subclusters=3 at every level."""
    print("\n### EXAMPLE 20: depth=3, n_subclusters=3 (fixed k at every sub-level) ###")
    print("  Exactly 3 children are requested at every node at every sub-level.")
    print("  Nodes too small to split 3-ways are clamped automatically.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    az.print_subclusters(
        n_clusters=6,
        n_subclusters=3,
        depth=3,
        metric=METRIC,
    )


def run_example_21() -> None:
    """depth=3, n_subclusters=4 but cap=3 — cap overrides the fixed k."""
    print("\n### EXAMPLE 21: depth=3, n_subclusters=4 but max_subclusters_per_level=3 ###")
    print("  When both are set, effective k = min(n_subclusters, max_subclusters_per_level).")
    print("  Here n_subclusters=4 but cap=3, so at most 3 children are produced.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    az.print_subclusters(
        n_clusters=6,
        n_subclusters=4,
        max_subclusters_per_level=3,
        depth=3,
        metric=METRIC,
    )


def run_example_22() -> None:
    """depth=4, capped at 2 — three sub-levels, binary splits."""
    print("\n### EXAMPLE 22: depth=4 — three sub-levels, max_subclusters_per_level=2 ###")
    print("  depth=4 goes three layers deep below the top level.")
    print("  The cap of 2 keeps the tree readable; small nodes stop recursing early.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    az.print_subclusters(
        n_clusters=4,
        depth=4,
        max_subclusters_per_level=2,
        metric=METRIC,
    )


def run_example_23() -> None:
    """depth=3, programmatic traversal of the returned nested dict."""
    print("\n### EXAMPLE 23: depth=3 — programmatic access to the result dict ###")
    print("  cluster_with_subclusters returns a nested dict.")
    print("  This example shows how to traverse all three levels in code.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    result = az.cluster_with_subclusters(
        n_clusters=6,
        depth=3,
        max_subclusters_per_level=3,
        metric=METRIC,
    )

    print("\nProgrammatic traversal of the result dict:")
    for cid, cluster_node in sorted(result.items()):
        members = cluster_node['members']
        print(f"\nCluster {cid}  ({len(members)} members): {', '.join(members)}")
        for sid, sub_node in sorted(cluster_node['subclusters'].items()):
            sub_members = sub_node['members']
            print(f"  Sub-cluster {cid}.{sid}  ({len(sub_members)} members): {', '.join(sub_members)}")
            for ssid, subsub_node in sorted(sub_node['subclusters'].items()):
                ssub_members = subsub_node['members']
                print(f"    Sub-sub-cluster {cid}.{sid}.{ssid}  ({len(ssub_members)} members): {', '.join(ssub_members)}")


def run_example_24() -> None:
    """Full flow: depth=2, auto k — dendrogram + one sub-level (default)."""
    print("\n### EXAMPLE 24: Full flow — depth=2, auto k ###")
    print("  Runs the complete analysis and dendrogram, then appends one layer")
    print("  of sub-clustering with both k values auto-detected.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    results = az.feature_importance_analysis()
    _run_comparisons(az)
    _finish_with_subclusters(
        az, results,
        title="Champion Dendrogram — depth=2, auto k",
        save_name="dendrogram_ex24_depth2_auto",
        json_name="results_ex24_depth2_auto.json",
        n_clusters=8,
        depth=2,
    )


def run_example_25() -> None:
    """Full flow: depth=2, max_subclusters_per_level=3 — hard cap per node."""
    print("\n### EXAMPLE 25: Full flow — depth=2, max_subclusters_per_level=3 ###")
    print("  Runs the complete analysis and dendrogram, then appends one sub-level")
    print("  capped at 3 children per top-level cluster.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    results = az.feature_importance_analysis()
    _run_comparisons(az)
    _finish_with_subclusters(
        az, results,
        title="Champion Dendrogram — depth=2, cap=3",
        save_name="dendrogram_ex25_depth2_cap3",
        json_name="results_ex25_depth2_cap3.json",
        n_clusters=8,
        depth=2,
        max_subclusters_per_level=3,
    )


def run_example_26() -> None:
    """Full flow: depth=3, auto k — dendrogram + two sub-levels."""
    print("\n### EXAMPLE 26: Full flow — depth=3, two sub-levels, auto k ###")
    print("  Runs the complete analysis and dendrogram, then appends two layers")
    print("  of sub-clustering with k auto-detected at every node.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    results = az.feature_importance_analysis()
    _run_comparisons(az)
    _finish_with_subclusters(
        az, results,
        title="Champion Dendrogram — depth=3, auto k",
        save_name="dendrogram_ex26_depth3_auto",
        json_name="results_ex26_depth3_auto.json",
        n_clusters=8,
        depth=3,
    )


def run_example_27() -> None:
    """Full flow: depth=3, max_subclusters_per_level=2 — binary tree."""
    print("\n### EXAMPLE 27: Full flow — depth=3, binary splits (cap=2) ###")
    print("  Runs the complete analysis and dendrogram, then appends two sub-levels")
    print("  where every node splits into at most 2 children.\n")

    az = MultiDimensionalAnalyzer(category_definitions_classic)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    results = az.feature_importance_analysis()
    _run_comparisons(az)
    _finish_with_subclusters(
        az, results,
        title="Champion Dendrogram — depth=3, binary cap=2",
        save_name="dendrogram_ex27_depth3_binary",
        json_name="results_ex27_depth3_binary.json",
        n_clusters=8,
        depth=3,
        max_subclusters_per_level=2,
    )


def run_example_28() -> None:
    """Full flow: depth=4, fixed n_subclusters=3, cap=3 — three sub-levels."""
    print("\n### EXAMPLE 28: Full flow — depth=4, n_subclusters=3, cap=3 ###")
    print("  Runs the complete analysis and dendrogram, then appends three sub-levels.")
    print("  Each node requests exactly 3 children, also capped at 3 per level.\n")

    az = MultiDimensionalAnalyzer(category_definitions_by_name)
    az.load_data_from_csv(CSV_FILE)
    az.normalize_all_data(method='minmax_positive')
    results = az.feature_importance_analysis()
    _run_comparisons(az)
    _finish_with_subclusters(
        az, results,
        title="Champion Dendrogram — depth=4, fixed k=3",
        save_name="dendrogram_ex28_depth4_fixed3",
        json_name="results_ex28_depth4_fixed3.json",
        n_clusters=6,
        depth=4,
        n_subclusters=3,
        max_subclusters_per_level=3,
    )


# ── menu ──────────────────────────────────────────────────────────────────────

EXAMPLES = {
    1:  (run_example_1,  "Auto-inferred categories (baseline)"),
    2:  (run_example_2,  "Classic (start, end) range tuples"),
    3:  (run_example_3,  "Single integer column position"),
    4:  (run_example_4,  "CSV header name strings"),
    5:  (run_example_5,  "Python range() objects"),
    6:  (run_example_6,  "Step tuples (start, end, step)"),
    7:  (run_example_7,  "Mixed selectors: int+str+range+tuple"),
    8:  (run_example_8,  "5-item similarity tuples"),
    9:  (run_example_9,  "Sub-clusters — fully automatic"),
    10: (run_example_10, "Sub-clusters — stated k, auto sub"),
    11: (run_example_11, "Sub-clusters — auto k, stated sub"),
    12: (run_example_12, "Sub-clusters — both counts stated"),
    13: (run_example_13, "Sub-clusters — custom thresholds"),
    14: (run_example_14, "depth=1: top-level clusters only"),
    15: (run_example_15, "depth=2: one sub-level, auto k"),
    16: (run_example_16, "depth=2: one sub-level, int cap=3"),
    17: (run_example_17, "depth=2: one sub-level, 'auto' cap"),
    18: (run_example_18, "depth=3: two sub-levels, auto k"),
    19: (run_example_19, "depth=3: two sub-levels, binary cap=2"),
    20: (run_example_20, "depth=3: two sub-levels, fixed k=3"),
    21: (run_example_21, "depth=3: fixed k=4, cap=3 (cap wins)"),
    22: (run_example_22, "depth=4: three sub-levels, binary cap=2"),
    23: (run_example_23, "depth=3: programmatic traversal"),
    24: (run_example_24, "Full flow — depth=2, auto k"),
    25: (run_example_25, "Full flow — depth=2, cap=3"),
    26: (run_example_26, "Full flow — depth=3, two sub-levels, auto"),
    27: (run_example_27, "Full flow — depth=3, binary cap=2"),
    28: (run_example_28, "Full flow — depth=4, fixed k=3, cap=3"),
}


def show_menu() -> int:
    print(f"\n{'=' * 80}")
    print("MULTI-DIMENSIONAL ANALYZER — EXAMPLE SELECTOR")
    print(f"{'=' * 80}")
    for num, (_, description) in EXAMPLES.items():
        print(f"  {num}. {description}")
    print(f"{'=' * 80}")

    while True:
        raw = input("Enter example number to run (1–28): ").strip()
        if raw.isdigit() and int(raw) in EXAMPLES:
            return int(raw)
        print(f"  ✗ Invalid choice '{raw}'. Please enter a number between 1 and 28.")


if __name__ == "__main__":
    choice = show_menu()
    fn, description = EXAMPLES[choice]
    print(f"\n{'=' * 80}")
    print(f"Running Example {choice}: {description}")
    print(f"{'=' * 80}")
    fn()
    print(f"\n{'=' * 80}")
    print("DONE!")
    print(f"{'=' * 80}")
