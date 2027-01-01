"""Section 12: auto-generated explanations."""

import numpy as np
from typing import Dict, Tuple, Any, List
from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer
from helpers import _banner, _sub_banner, _wrap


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
    triu_valid = triu[~np.isnan(triu)]

    mean_abs_corr = float(np.mean(np.abs(triu_valid))) if triu_valid.size > 0 else float('nan')
    if np.isnan(mean_abs_corr):
        mean_abs_corr_str    = "undefined (one or more features are constant)"
        mean_abs_corr_lbl    = "unclassifiable"
    else:
        mean_abs_corr_str    = f"{mean_abs_corr:.4f}"
        mean_abs_corr_lbl    = ('weakly' if mean_abs_corr < 0.3 else
                                'moderately' if mean_abs_corr < 0.6 else 'strongly')

    print(_wrap(
        f"The Pearson correlation matrix (Section 3) summarises the linear relationships "
        f"between all {n_feat} features. A Pearson r of +1 means two features rise and fall "
        f"perfectly in unison; −1 means one rises as the other falls; 0 means they are "
        f"completely unrelated."
    ))
    print()
    print(_wrap(
        f"The mean absolute correlation across all feature pairs is "
        f"{mean_abs_corr_str}, indicating that the features are on average "
        f"{mean_abs_corr_lbl} "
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
