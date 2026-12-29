"""Sections 8-9: cross-category patterns and feature importance."""

import numpy as np
from typing import Dict, Tuple, List
from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer
from helpers import _banner, _sub_banner, _wrap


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
