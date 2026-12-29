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

import os
import config as _config
from typing import Dict, Union, List, Optional
from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer
from TeeWriterClass import _TeeWriter
from default_configuration_comprehensive import (
    _DEFAULT_N_PAIRS,
    _DEFAULT_HEATMAP_ENTITIES,
    _DEFAULT_DENDROGRAM_SHORT_LABEL_MAX,
    _DEFAULT_CSV_FILE,
    _DEFAULT_CATEGORY_DEFINITIONS,
    _DEFAULT_N_CLUSTERS,
    _DEFAULT_SUBCLUSTER_DEPTH,
    _DEFAULT_METRIC,
    _DEFAULT_NORM_METHOD,
    _DEFAULT_SAMPLE_PAIRS,
    _DEFAULT_N_SUBCLUSTERS,
    _DEFAULT_MAX_SUB_PER_LVL,
    _DEFAULT_DENDROGRAM_TITLE,
    _DEFAULT_DENDROGRAM_SAVE,
    _DEFAULT_TOP_PAIRS,
)
from helpers import _banner, _ensure_output

# Importing the package first selects the non-interactive matplotlib backend.
from analysis_sections.data_summary import (
    _print_raw_data,
    _print_formatted_summary,
    _print_global_statistics,
)
from analysis_sections.similarity_clusters import (
    _print_pairwise_similarity,
    _print_cluster_profiles,
    _print_category_clusters,
)
from analysis_sections.subclusters import _print_subcluster_hierarchy
from analysis_sections.patterns import _print_cross_category_patterns, _print_feature_importance
from analysis_sections.heatmaps import _generate_heatmaps
from analysis_sections.dendrograms import _generate_dendrograms
from analysis_sections.explanations import _generate_explanations
from analysis_sections.rule_classification import _build_rule_subcluster_tree, _run_rule_classification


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
    rule_categories:           Optional[Dict]             = None,
    rule_subclusters:          Optional[Dict]             = None,
    rule_match_mode:           str                        = 'strict',
    rule_value_space:          str                        = 'raw',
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
    rule_categories : dict or None
        Optional named archetype definitions for rule-based classification.
        When provided, entities are classified into these archetypes (Section 13)
        and the named clusters feed into the pipeline in place of the numbered
        statistical clusters for heatmaps and dendrograms.
        Format: ``{archetype_name: {column_name: rule_spec}}``.
        An archetype with an empty rule dict ``{}`` acts as the fallback catch-all.
        Pass ``None`` (default) to skip rule classification and use standard
        statistical clustering throughout.
    rule_subclusters : dict or None
        Optional named sub-cluster definitions for each top-level rule cluster.
        When provided alongside ``rule_categories``, each top-level rule cluster
        is further subdivided using these rules instead of statistical
        sub-clustering.  Keys must match the keys in ``rule_categories``.
        Format: ``{cluster_name: {subcluster_name: {column: rule_spec}}}``.
        Pass ``None`` (default) to use statistical sub-clustering (or no
        sub-clustering when ``rule_categories`` is ``None``).
    rule_match_mode : str
        ``'strict'`` (default) — entities must satisfy all MUST rules to qualify; OPTIONAL rules contribute a bonus score only.
        ``'best'``             — no hard gates; highest-scoring archetype wins.
    rule_value_space : str
        ``'raw'``        (default) — evaluate rules against original CSV values.
        ``'normalized'``           — evaluate rules against normalised vectors.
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
        stat_clusters     = results['full_clusters']
        category_clusters = results['category_clusters']

        # ── Section 13: Rule-based classification (optional) ─────────────────
        # Run rule classification BEFORE sections 5–9 so that rule-based
        # clusters replace the statistical ones throughout when active.
        rule_int_clusters: Optional[Dict[int, List[str]]] = None
        rule_id_to_name:   Optional[Dict[int, str]]       = None
        if rule_categories is not None:
            rule_int_clusters, rule_id_to_name = _run_rule_classification(
                az=az,
                rule_categories=rule_categories,
                match_mode=rule_match_mode,
                value_space=rule_value_space,
                out_dir=out_dir,
                rule_subclusters=rule_subclusters,
            )

        # When rule classification succeeded, use its named clusters for plots
        # and for all subsequent analysis sections; otherwise fall back to the
        # standard statistical clusters.
        clusters         = rule_int_clusters if rule_int_clusters is not None else stat_clusters
        plot_clusters    = clusters
        plot_id_to_name  = rule_id_to_name if rule_id_to_name is not None else {}

        # ── Section 6: Per-category clustering ───────────────────────────────
        _print_category_clusters(category_clusters)

        # ── Section 7: Sub-cluster hierarchy ─────────────────────────────────
        _banner("RUNNING SUB-CLUSTER ANALYSIS", char='-')
        if rule_int_clusters is not None and rule_subclusters is not None:
            # Rule mode is active and per-cluster sub-cluster rules are provided:
            # replace statistical sub-clustering with rule-based sub-clusters.
            subcluster_tree = _build_rule_subcluster_tree(
                az=az,
                rule_int_clusters=rule_int_clusters,
                rule_id_to_name=rule_id_to_name or {},
                rule_subclusters=rule_subclusters,
                match_mode=rule_match_mode,
                value_space=rule_value_space,
                out_dir=out_dir,
            )
        else:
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

        # ── Section 5: Cluster profiles ──────────────────────────────────────
        # Placed after sub-clustering so rule-based sub-cluster data is available.
        _print_cluster_profiles(
            az,
            clusters,
            rule_id_to_name=rule_id_to_name if rule_int_clusters is not None else None,
            subcluster_tree=subcluster_tree if rule_int_clusters is not None else None,
            rule_subclusters=rule_subclusters if rule_int_clusters is not None else None,
        )

        # ── Section 8: Cross-category patterns ───────────────────────────────
        _print_cross_category_patterns(az, category_clusters)

        # ── Section 9: Feature importance ────────────────────────────────────
        _print_feature_importance(az, clusters)

        # ── Section 10: Heatmaps ─────────────────────────────────────────────
        _generate_heatmaps(az, plot_clusters, category_clusters=category_clusters,
                           out_dir=out_dir, datasets=[az])

        # ── Section 11: Dendrograms ───────────────────────────────────────────
        # Build a results dict that carries the right cluster naming for the dendrogram.
        # When rule-based clusters are available, patch the full_clusters key so the
        # Dendrogram helper uses the archetype names for colouring.
        dendro_results = dict(results)
        dendro_results['full_clusters'] = plot_clusters
        _generate_dendrograms(az, dendro_results,
                              n_clusters=len(plot_clusters),
                              dendrogram_title=dendrogram_title,
                              dendrogram_save_name=dendrogram_save_name,
                              short_label_max=dendrogram_short_label_max,
                              out_dir=out_dir)

        # ── Section 12: Auto-generated explanations ───────────────────────────
        _generate_explanations(az, feat_stats, plot_clusters, category_clusters,
                               subcluster_tree, pairs_all, metric=metric)

        # ── Export JSON results (includes sub-clusters) ───────────────────────
        results['subcluster_tree'] = subcluster_tree
        if rule_int_clusters is not None:
            results['rule_clusters']  = {
                f'cluster_{k}': v for k, v in rule_int_clusters.items()
            }
            results['rule_id_to_name'] = {
                str(k): v for k, v in (rule_id_to_name or {}).items()
            }
        az.export_results(results, _config.COMPREHENSIVE_JSON_NAME, out_dir=out_dir)

        # ── Done ──────────────────────────────────────────────────────────────
        rule_section_note = (
            "\n                      13 Rule-based classification"
            if rule_categories is not None else ""
        )
        _banner("ANALYSIS COMPLETE", char='█')
        print(f"  All plots saved to:  {os.path.abspath(out_dir)}/")
        print(f"  Report saved to:     {os.path.abspath(report_path)}")
        print(f"  Sections completed:  1 Raw data, 2 Summary, 3 Global stats,")
        print(f"                       4 Pairwise similarity, 5 Cluster profiles,")
        print(f"                       6 Category clusters, 7 Sub-clusters,")
        print(f"                       8 Cross-category, 9 Feature importance,")
        print(f"                      10 Heatmaps, 11 Dendrograms, 12 Explanations"
              f"{rule_section_note}")


# ═══════════════════════════════════════════════════════════════════════════════
# STANDALONE USAGE
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    run_comprehensive_analysis()
