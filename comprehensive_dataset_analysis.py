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
from TeeWriterClass import _TeeWriter, _SectionTeeWriter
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
from helpers import _banner, _ensure_output, _section_file_header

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
from analysis_sections.dendrograms import _generate_dendrograms, _generate_rule_based_dendrograms
from analysis_sections.explanations import _generate_explanations
from analysis_sections.rule_classification import _build_rule_subcluster_tree, _run_rule_classification
from analysis_sections.radar_charts import _generate_radar_charts
from analysis_sections.archetype_fit import _run_archetype_fit_and_export
from analysis_sections.entity_query import _run_entity_query_section
from analysis_sections.delta_analysis import _run_delta_analysis_section
from analysis_sections.cluster_comparison import _run_comparison_toolset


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
    rules:                     Optional[List[Dict]]       = None,
    rule_match_mode:           str                        = 'strict',
    rule_value_space:          str                        = 'raw',
    # ── New feature parameters ────────────────────────────────────────────────
    sections_enabled:          Optional[Dict[int, bool]]  = None,
    entity_query_conditions:   Optional[List[Dict]]       = None,
    entity_query_value_space:  str                        = 'raw',
    bootstrap_n_iterations:    int                        = _config.BOOTSTRAP_N_ITERATIONS,
    bootstrap_subsample_frac:  float                      = _config.BOOTSTRAP_SUBSAMPLE_FRACTION,
    bootstrap_random_seed:     Optional[int]              = None,
    bootstrap_top_n:           int                        = _config.BOOTSTRAP_TOP_N,
    delta_csv_file_b:          Optional[str]              = None,
    delta_category_definitions: Optional[Dict]            = None,
    delta_label_a:             str                        = '',
    delta_label_b:             str                        = '',
    archetype_fit_metric:      str                        = 'euclidean',
    archetype_fit_top_n:       int                        = _config.ARCHETYPE_FIT_TOP_N,
    comparison_requests:       Optional[List[Dict]]       = None,
    comparison_features:       Optional[List[str]]        = _config.COMPARISON_FEATURES,
    comparison_top_n_features: Optional[int]              = _config.COMPARISON_TOP_N_FEATURES,
    auto_compare_subclusters:  bool                       = _config.COMPARISON_AUTO_SUBCLUSTERS,
    radar_max_axes:            int                        = _config.RADAR_MAX_AXES,
    skip_columns:              Optional[List[str]]        = None,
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
    sections_enabled : dict or None
        Per-section on/off toggles, e.g. ``{10: False, 1: False}``.  Any section
        absent from the dict falls back to the value in ``config.SECTIONS_ENABLED``.
        Pass ``None`` to use the config defaults for all sections.
    entity_query_conditions : list of dict, or None
        One or more column-filter dicts for Section 14 (entity search / query).
        Each dict in the list is run as a separate query.
        Format: ``[{column_name: condition}, …]`` — see ``MultiDimensionalAnalyzer.query_entities``
        for supported condition types (range tuple, operator tuple, scalar).
        Example: ``[{'HP': ('>', 600), 'Armor': ('>', 30)}, {'Attack Range': ('>', 500)}]``.
        Pass ``None`` to skip the section with a notice.
    entity_query_value_space : str
        ``'raw'`` (default) or ``'normalized'``.
    bootstrap_n_iterations : int
        Number of bootstrap subsampling iterations for Section 16 stability report.
        Defaults to ``config.BOOTSTRAP_N_ITERATIONS`` (100).
    bootstrap_subsample_frac : float
        Fraction of entities to include in each bootstrap subsample (default 0.80).
    bootstrap_random_seed : int or None
        Optional random seed for reproducible bootstrap results.
    delta_csv_file_b : str or None
        Second CSV filename (inside the input directory) to compare against
        *csv_file* in Section 17 (cross-CSV delta analysis).  Pass ``None`` to
        skip Section 17.
    delta_category_definitions : dict or None
        Category definitions to use when loading *delta_csv_file_b*.  Defaults
        to the same ``category_definitions`` as the primary dataset.
    delta_label_a : str
        Human-readable label for the baseline dataset in the delta report.
        Defaults to the csv_file basename when empty.
    delta_label_b : str
        Human-readable label for the comparison dataset in the delta report.
        Defaults to the delta_csv_file_b basename when empty.
    archetype_fit_metric : str
        Distance metric used for Section 18 archetype fit scores (default
        ``'euclidean'``).
    archetype_fit_top_n : int
        Number of top cluster fits to show per entity in Section 18.
    comparison_requests : list of dict or None
        Explicit comparison requests for Section 20.  Each dict must have a
        ``'type'`` key — see ``_run_comparison_toolset`` for supported formats.
        Pass ``None`` to run only the automatic cluster-vs-cluster overview.
    comparison_features : list of str or None
        Explicit ordered list of feature names used in every Section 20
        comparison.  When set, overrides ``comparison_top_n_features`` and
        the per-comparison ``top_n`` heuristic.
        Defaults to ``config.COMPARISON_FEATURES``.
    comparison_top_n_features : int or None
        When ``comparison_features`` is unset, automatically select the N
        most variable features (by std across the whole dataset) for every
        Section 20 comparison.  ``None`` falls back to the per-comparison
        ``top_n`` heuristic (default 5).
        Defaults to ``config.COMPARISON_TOP_N_FEATURES``.
    auto_compare_subclusters : bool
        When ``True`` (default), Section 20 also compares every pair of
        sub-clusters that share the same parent cluster, in addition to the
        automatic top-level cluster-vs-cluster overview.
        Defaults to ``config.COMPARISON_AUTO_SUBCLUSTERS``.
    radar_max_axes : int
        Maximum number of feature axes displayed on radar charts (Section 15).
        The most variable features are selected automatically when the dataset
        has more features than this limit.
    """
    out_dir = _config.get_output_dir(csv_file)
    _ensure_output(out_dir)
    report_path = os.path.join(out_dir, _config.REPORT_FILE_NAME)

    # ── Per-section output directory ──────────────────────────────────────────
    _sections_subdir = getattr(_config, 'SECTIONS_DIR_NAME', 'sections')
    _sections_dir = (
        os.path.join(out_dir, _sections_subdir) if _sections_subdir else out_dir
    )
    os.makedirs(_sections_dir, exist_ok=True)

    # Mapping: section number → (zero-padded filename slug, human title)
    _SEC_NAMES: Dict[int, tuple] = {
        1:  ('01_raw_data',              'RAW DATA DUMP'),
        2:  ('02_feature_summary',       'FORMATTED FEATURE SUMMARY'),
        3:  ('03_global_statistics',     'GLOBAL STATISTICS & OUTLIERS'),
        4:  ('04_pairwise_similarity',   'PAIRWISE SIMILARITY'),
        5:  ('05_cluster_profiles',      'FULL CLUSTER PROFILES'),
        6:  ('06_category_clusters',     'PER-CATEGORY CLUSTERING'),
        7:  ('07_subcluster_hierarchy',  'SUB-CLUSTER HIERARCHY'),
        8:  ('08_cross_category',        'CROSS-CATEGORY PATTERNS'),
        9:  ('09_feature_importance',    'FEATURE IMPORTANCE'),
        10: ('10_heatmaps',              'HEATMAPS'),
        11: ('11_dendrograms',           'DENDROGRAMS'),
        12: ('12_explanations',          'AUTO-GENERATED EXPLANATIONS'),
        13: ('13_rule_classification',   'RULE-BASED CLASSIFICATION'),
        14: ('14_entity_query',          'ENTITY QUERY / FILTER'),
        15: ('15_radar_charts',          'RADAR / SPIDER CHARTS'),
        16: ('16_bootstrap_stability',   'BOOTSTRAP CLUSTER STABILITY'),
        17: ('17_delta_analysis',        'CROSS-CSV DELTA ANALYSIS'),
        18: ('18_archetype_fit',         'ARCHETYPE FIT SCORES'),
        19: ('19_classification_csv',    'PER-ENTITY CLASSIFICATION CSV'),
        20: ('20_comparison_toolset',    'COMPARISON TOOLSET'),
    }

    def _sec_file(n: int) -> str:
        """Return the full path for section *n*'s standalone text file."""
        slug, _ = _SEC_NAMES.get(n, (f'{n:02d}_section_{n}', f'SECTION {n}'))
        return os.path.join(_sections_dir, f'section_{slug}.txt')

    def _sec_header(n: int) -> None:
        """Print a self-contained header at the top of a section file."""
        _, title = _SEC_NAMES.get(n, (f'{n:02d}', f'SECTION {n}'))
        _section_file_header(n, title, dataset=csv_file)

    # ── Build effective section-enable map ────────────────────────────────────
    # Start from config defaults, then overlay any caller-supplied overrides.
    _sec: Dict[int, bool] = dict(_config.SECTIONS_ENABLED)
    if sections_enabled:
        _sec.update(sections_enabled)

    def _sec_on(n: int) -> bool:
        """Return True if section *n* should run."""
        return bool(_sec.get(n, True))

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
        az.load_data_from_csv(csv_file, skip_columns=skip_columns)
        az.normalize_all_data(method=norm_method)

        # ── Section 14: Entity query (pre-clustering, raw data) ───────────────
        if _sec_on(14):
            with _SectionTeeWriter(_sec_file(14)):
                _sec_header(14)
                if entity_query_conditions:
                    for _idx, _query in enumerate(entity_query_conditions):
                        _run_entity_query_section(
                            az=az,
                            query_conditions=_query,
                            value_space=entity_query_value_space,
                            print_header=(_idx == 0),
                        )
                else:
                    _run_entity_query_section(
                        az=az,
                        query_conditions=None,
                        value_space=entity_query_value_space,
                    )

        # ── Section 1: Raw data ───────────────────────────────────────────────
        if _sec_on(1):
            with _SectionTeeWriter(_sec_file(1)):
                _sec_header(1)
                _print_raw_data(az, csv_file)

        # ── Section 2: Formatted summary ─────────────────────────────────────
        if _sec_on(2):
            with _SectionTeeWriter(_sec_file(2)):
                _sec_header(2)
                feat_stats = _print_formatted_summary(az)
        else:
            feat_stats = {}

        # ── Section 3: Global statistics ─────────────────────────────────────
        if _sec_on(3):
            with _SectionTeeWriter(_sec_file(3)):
                _sec_header(3)
                _print_global_statistics(az, feat_stats, top_pairs=top_pairs)

        # ── Section 4: Pairwise similarity ───────────────────────────────────
        if _sec_on(4):
            with _SectionTeeWriter(_sec_file(4)):
                _sec_header(4)
                pairs_all = _print_pairwise_similarity(
                    az, metric=metric, sample_pairs=sample_pairs
                )
        else:
            pairs_all = []

        # ── Run comprehensive analysis (Sections 5, 6, 8 share this result) ──
        _banner("RUNNING COMPREHENSIVE ANALYSIS (CLUSTERING + CATEGORIES)", char='-')
        results           = az.comprehensive_analysis(n_clusters=n_clusters, metric=metric)
        stat_clusters     = results['full_clusters']
        category_clusters = results['category_clusters']

        # ── Resolve the full rule chain ───────────────────────────────────────
        # ``rules`` (a list) takes precedence over the legacy scalar params.
        #   rules[0] → top-level archetypes
        #   rules[1] → first sub-level
        #   rules[2] → second sub-level (sub-sub-clusters)
        #   … and so on.
        _rules_chain: Optional[List[Dict]] = None
        if rules is not None:
            _rules_chain = [r for r in rules if r is not None]
            if _rules_chain:
                rule_categories  = _rules_chain[0]
                rule_subclusters = _rules_chain[1] if len(_rules_chain) > 1 else None
        elif rule_categories is not None:
            _rules_chain = [rule_categories]
            if rule_subclusters is not None:
                _rules_chain.append(rule_subclusters)

        # ── Section 13: Rule-based classification (optional) ─────────────────
        # Run rule classification BEFORE sections 5–9 so that rule-based
        # clusters replace the statistical ones throughout when active.
        rule_int_clusters: Optional[Dict[int, List[str]]] = None
        rule_id_to_name:   Optional[Dict[int, str]]       = None
        if rule_categories is not None and _sec_on(13):
            with _SectionTeeWriter(_sec_file(13)):
                _sec_header(13)
                rule_int_clusters, rule_id_to_name = _run_rule_classification(
                    az=az,
                    rule_categories=rule_categories,
                    match_mode=rule_match_mode,
                    value_space=rule_value_space,
                    out_dir=out_dir,
                    rule_subclusters=rule_subclusters,
                    rules_chain=_rules_chain,
                )

        # When rule classification succeeded, use its named clusters for plots
        # and for all subsequent analysis sections; otherwise fall back to the
        # standard statistical clusters.
        clusters         = rule_int_clusters if rule_int_clusters is not None else stat_clusters
        plot_clusters    = clusters
        plot_id_to_name  = rule_id_to_name if rule_id_to_name is not None else {}

        # ── Section 6: Per-category clustering ───────────────────────────────
        if _sec_on(6):
            with _SectionTeeWriter(_sec_file(6)):
                _sec_header(6)
                _print_category_clusters(category_clusters)

        # ── Section 7: Sub-cluster hierarchy ─────────────────────────────────
        _banner("RUNNING SUB-CLUSTER ANALYSIS", char='-')
        if rule_int_clusters is not None and rule_subclusters is not None:
            # Rule mode is active and sub-cluster rules are provided at one or more depths.
            # Pass the full remaining chain so sub-sub-clusters (and deeper) are handled.
            _sub_chain_for_tree = (_rules_chain[2:] if _rules_chain and len(_rules_chain) > 2
                                   else None)
            subcluster_tree = _build_rule_subcluster_tree(
                az=az,
                rule_int_clusters=rule_int_clusters,
                rule_id_to_name=rule_id_to_name or {},
                rule_subclusters=rule_subclusters,
                match_mode=rule_match_mode,
                value_space=rule_value_space,
                out_dir=out_dir,
                remaining_rules=_sub_chain_for_tree,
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
        if _sec_on(7):
            with _SectionTeeWriter(_sec_file(7)):
                _sec_header(7)
                _print_subcluster_hierarchy(
                    subcluster_tree,
                    depth=subcluster_depth,
                    id_to_name=plot_id_to_name if plot_id_to_name else None,
                )

        # ── Section 5: Cluster profiles ──────────────────────────────────────
        # Placed after sub-clustering so rule-based sub-cluster data is available.
        if _sec_on(5):
            with _SectionTeeWriter(_sec_file(5)):
                _sec_header(5)
                _print_cluster_profiles(
                    az,
                    clusters,
                    rule_id_to_name=rule_id_to_name if rule_int_clusters is not None else None,
                    subcluster_tree=subcluster_tree if rule_int_clusters is not None else None,
                    rule_subclusters=rule_subclusters if rule_int_clusters is not None else None,
                )

        # ── Section 8: Cross-category patterns ───────────────────────────────
        if _sec_on(8):
            with _SectionTeeWriter(_sec_file(8)):
                _sec_header(8)
                _print_cross_category_patterns(az, category_clusters)

        # ── Section 9: Feature importance ────────────────────────────────────
        if _sec_on(9):
            with _SectionTeeWriter(_sec_file(9)):
                _sec_header(9)
                _print_feature_importance(
                    az,
                    clusters,
                    rule_id_to_name=rule_id_to_name if rule_int_clusters is not None else None,
                    subcluster_tree=subcluster_tree,
                )

        # ── Section 10: Heatmaps ─────────────────────────────────────────────
        if _sec_on(10):
            with _SectionTeeWriter(_sec_file(10)):
                _sec_header(10)
                _generate_heatmaps(az, plot_clusters, category_clusters=category_clusters,
                                   out_dir=out_dir, datasets=[az],
                                   subcluster_tree=subcluster_tree,
                                   id_to_name=plot_id_to_name if plot_id_to_name else None)

        # ── Section 11: Dendrograms ───────────────────────────────────────────
        # Build a results dict that carries the right cluster naming for the dendrogram.
        # When rule-based clusters are available, patch the full_clusters key so the
        # Dendrogram helper uses the archetype names for colouring.
        # IMPORTANT: n_clusters passed here controls how many flat clusters the
        # dendrogram tree is cut into for colouring AND for the flat-colour overlay.
        # We must use len(plot_clusters) so that the dendrogram cut, the heatmaps,
        # and the radar charts all slice the data at the same number of groups.
        # Previously this was always `n_clusters` (e.g. 3), which caused the
        # dendrogram to be coloured with a 3-group cut while heatmaps/radar charts
        # used the (possibly much larger) set of rule-based archetypes.
        if _sec_on(11):
            with _SectionTeeWriter(_sec_file(11)):
                _sec_header(11)
                dendro_results = dict(results)
                dendro_results['full_clusters'] = plot_clusters
                # Derive the effective cluster count for the dendrogram:
                #   - Rule mode active  → use the number of rule archetypes so the
                #     dendrogram colouring matches heatmaps and radar charts exactly.
                #   - Statistical mode  → use the caller-supplied n_clusters as before.
                dendro_n_clusters = len(plot_clusters) if rule_int_clusters is not None else n_clusters
                _generate_dendrograms(az, dendro_results,
                                      n_clusters=dendro_n_clusters,
                                      dendrogram_title=dendrogram_title,
                                      dendrogram_save_name=dendrogram_save_name,
                                      short_label_max=dendrogram_short_label_max,
                                      out_dir=out_dir)

                # ── Section 11b: Rule-based dendrograms (optional) ────────────────────
                # Only generated when rule classification is active.  Each archetype gets
                # its own dendrogram built from its members alone, plus a full-dataset
                # overview coloured by rule archetype.  Output goes to
                # dendrograms_rule_based/ so it never overwrites the statistical set.
                if rule_int_clusters is not None:
                    _generate_rule_based_dendrograms(
                        az=az,
                        rule_int_clusters=rule_int_clusters,
                        rule_id_to_name=rule_id_to_name or {},
                        base_results=results,
                        dendrogram_title=dendrogram_title,
                        dendrogram_save_name=dendrogram_save_name,
                        short_label_max=dendrogram_short_label_max,
                        out_dir=out_dir,
                        metric=metric,
                    )

        # ── Section 12: Auto-generated explanations ───────────────────────────
        if _sec_on(12):
            with _SectionTeeWriter(_sec_file(12)):
                _sec_header(12)
                _generate_explanations(az, feat_stats, plot_clusters, category_clusters,
                                       subcluster_tree, pairs_all, metric=metric)

        # ── Section 15: Radar / spider charts ────────────────────────────────
        if _sec_on(15):
            with _SectionTeeWriter(_sec_file(15)):
                _sec_header(15)
                _generate_radar_charts(
                    az=az,
                    clusters=plot_clusters,
                    out_dir=out_dir,
                    id_to_name=plot_id_to_name if plot_id_to_name else None,
                    max_axes=radar_max_axes,
                    subcluster_tree=subcluster_tree,
                )

        # ── Section 16: Bootstrap cluster stability ───────────────────────────
        if _sec_on(16):
            with _SectionTeeWriter(_sec_file(16)):
                _sec_header(16)
                _banner("SECTION 16 — CLUSTER STABILITY / BOOTSTRAP CONFIDENCE")
                print(
                    "  Running bootstrap subsampling to estimate how stable the cluster\n"
                    "  assignments are.  Pairs of entities that are always co-clustered are\n"
                    "  'stably together'; pairs that sometimes split are boundary cases.\n"
                )
                stability_result = az.bootstrap_cluster_stability(
                    n_clusters=n_clusters,
                    n_iterations=bootstrap_n_iterations,
                    subsample_fraction=bootstrap_subsample_frac,
                    metric=metric,
                    random_seed=bootstrap_random_seed,
                )
                az.print_stability_report(stability_result, top_n=bootstrap_top_n)

        # ── Section 17: Cross-CSV delta analysis ─────────────────────────────
        if _sec_on(17) and delta_csv_file_b:
            with _SectionTeeWriter(_sec_file(17)):
                _sec_header(17)
                _label_a = delta_label_a or os.path.splitext(os.path.basename(csv_file))[0]
                _label_b = delta_label_b or os.path.splitext(os.path.basename(delta_csv_file_b))[0]
                az_b = MultiDimensionalAnalyzer(
                    delta_category_definitions if delta_category_definitions is not None
                    else category_definitions
                )
                az_b.load_data_from_csv(delta_csv_file_b)
                az_b.normalize_all_data(method=norm_method)
                _run_delta_analysis_section(
                    az_a=az,
                    az_b=az_b,
                    n_clusters=n_clusters,
                    metric=metric,
                    label_a=_label_a,
                    label_b=_label_b,
                    out_dir=out_dir,
                )

        # ── Sections 18 & 19: Archetype fit scores + classification CSV ───────
        _run_archetype_fit_and_export(
            az=az,
            clusters=plot_clusters,
            out_dir=out_dir,
            id_to_name=plot_id_to_name if plot_id_to_name else None,
            metric=archetype_fit_metric,
            top_n=archetype_fit_top_n,
            run_section_18=_sec_on(18),
            run_section_19=_sec_on(19),
            sec_file_18=_sec_file(18) if _sec_on(18) else None,
            sec_file_19=_sec_file(19) if _sec_on(19) else None,
            sec_header_fn=_sec_header,
        )

        # ── Section 20: Comparison toolset ───────────────────────────────────
        if _sec_on(20):
            with _SectionTeeWriter(_sec_file(20)):
                _sec_header(20)
                _run_comparison_toolset(
                    az=az,
                    clusters=plot_clusters,
                    id_to_name=plot_id_to_name if plot_id_to_name else None,
                    metric=metric,
                    comparisons=comparison_requests,
                    auto_compare_clusters=True,
                    top_n=5,
                    subcluster_tree=subcluster_tree if auto_compare_subclusters else None,
                    comparison_features=comparison_features or None,
                    comparison_top_n_features=comparison_top_n_features,
                )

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
            "\n  │                    13 Rule-based classification"
            if rule_categories is not None else ""
        )
        _banner("ANALYSIS COMPLETE", char='█')
        print(f"  All plots saved to   : {os.path.abspath(out_dir)}/")
        print(f"  Full report saved to : {os.path.abspath(report_path)}")
        print(f"  Section files saved  : {os.path.abspath(_sections_dir)}/")
        print()
        print(f"  Sections completed:")
        print(f"     1  Raw data dump")
        print(f"     2  Formatted feature summary")
        print(f"     3  Global statistics & outliers")
        print(f"     4  Pairwise similarity")
        print(f"     5  Full cluster profiles")
        print(f"     6  Per-category clustering")
        print(f"     7  Sub-cluster hierarchy")
        print(f"     8  Cross-category patterns")
        print(f"     9  Feature importance")
        print(f"    10  Heatmaps")
        print(f"    11  Dendrograms{rule_section_note}")
        print(f"    12  Auto-generated explanations")
        print(f"    13  Rule-based classification  (when rules provided)")
        print(f"    14  Entity query / filter")
        print(f"    15  Radar / spider charts")
        print(f"    16  Bootstrap cluster stability")
        print(f"    17  Cross-CSV delta analysis   (when second CSV provided)")
        print(f"    18  Archetype fit scores")
        print(f"    19  Per-entity classification CSV")
        print(f"    20  Comparison toolset")


# ═══════════════════════════════════════════════════════════════════════════════
# STANDALONE USAGE
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    run_comprehensive_analysis()
