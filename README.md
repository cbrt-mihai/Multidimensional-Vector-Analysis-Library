# MultiDimensionalAnalyzer & Matchmaker — Documentation

## Overview

**MultiDimensionalAnalyzer** is a Python toolkit for analyzing, clustering, comparing, matchmaking, and visualizing multi-dimensional tabular data. It works with datasets where rows are named entities and columns are numerical features (loaded from CSV via `config.INPUT_DIR` or directly from Python dictionaries).

Key capabilities:
- Hierarchical clustering with `cosine`, `euclidean`, and `partwise` (Manhattan/`cityblock`) distance metrics, plus configurable linkage methods (`average`, `complete`, `single`, `ward`)
- Hierarchical sub-clustering (`cluster_with_subclusters` and `print_subclusters`) supporting both `'flat'` and `'dendrogram'` merge-tree modes, auto-detection (elbow or height threshold), and depth/fan-out caps
- Flexible category-aware analysis — group features by index, header name, `range`, step tuples, or mixed lists, or auto-infer categories
- Rich pairwise and group-level comparison with per-feature breakdowns
- Entity, group, and team comparisons (`compare_entities`, `compare_entity_to_group`, `compare_group_to_group`, `compare_teams`, `compare_team_to_group`) with per-feature diffs, contributions, and neighbor ranks
- Dendrogram visualizations via `Dendrogram` (`ColorOptions`, flat-cluster coloring, Okabe-Ito and distinct palettes, multiplicity labels with optional vowel-removal abbreviation, and per-category plots)
- Auto-inference of categories when none are specified
- End-to-end 12-section reporting via `comprehensive_dataset_analysis.py` (stats, outliers, correlations, heatmaps, dendrograms, narratives, and JSON export)
- Team matchmaking (`Matchmaker`, `MatchmakerSpec`) for `balanced`, `similar`, or `diverse` rosters with feature/category weighting, fixed assignments, and swap refinement
- Game matchup generation (`MatchupSpec`) supporting `sequential`, `optimal`, and `rival` pairing strategies across 1v1 and multi-team (e.g., 3-way FFA) formats
- MMR calculation, Elo-style post-game updates, charting, and export (`MMRSpec`, `MMRFormula` subclasses, `register_mmr_formula`, `CompositeFormula`)

The toolkit is organized around these modules (note: `config.py` is also imported at runtime for input/output paths and DPI settings, though it is not shown in the source bundle):

| File | Purpose |
|---|---|
| `MultiDimensionalAnalyzerClass.py` | Core analyzer: CSV/dict loading, flexible category selectors, normalization, clustering, sub-clusters, comparisons, feature importance, JSON export |
| `MatchmakerClass.py` | Team formation (`Matchmaker`, `MatchmakerSpec`), game pairing (`MatchupSpec`), team comparisons/charts, and MMR formulas/updates |
| `Dendrogram.py` | Dendrogram plotting (`Dendrogram`, `ColorOptions`), color palettes, multiplicity label abbreviation, and per-category PNG output |
| `comprehensive_dataset_analysis.py` | Self-contained 12-section report runner (`run_comprehensive_analysis`) with heatmaps, dendrograms, auto-explanations, and mirrored report output |
| `main.py` | Configurable entry-point showing category selector examples, `config` settings, and full analysis execution |

--- 

## Table of Contents

1. [Quick Start](#quick-start)
2. [Installation & Dependencies](#installation--dependencies)
3. [Basic Usage](#basic-usage)
4. [Category Definitions](#category-definitions)
5. [Normalization Methods](#normalization-methods)
6. [Distance Metrics & Linkage](#distance-metrics--linkage)
7. [Clustering & Sub-Clusters](#clustering--sub-clusters)
8. [Similarity & Comparisons](#similarity--comparisons)
9. [Feature Importance & Comprehensive Reports](#feature-importance--comprehensive-reports)
10. [Team Matchmaking (`Matchmaker` & `MatchmakerSpec`)](#team-matchmaking-matchmaker--matchmakerspec)
11. [Game Matchups & Pairing Strategies (`MatchupSpec`)](#game-matchups--pairing-strategies-matchupspec)
12. [MMR Formulas & Post-Game Updates](#mmr-formulas--post-game-updates)
13. [Dendrogram Visualization](#dendrogram-visualization)
14. [Exporting Results](#exporting-results)
15. [API Reference](#api-reference)
16. [Common Use Cases](#common-use-cases)
17. [Extending the Tool](#extending-the-tool)
18. [Troubleshooting](#troubleshooting)
19. [Best Practices](#best-practices)
20. [Version History](#version-history)

---

## Quick Start

```python
from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer
from Dendrogram import Dendrogram

# 1. Create analyzer (None auto-infers categories after loading)
analyzer = MultiDimensionalAnalyzer()

# 2. Load CSV from config.INPUT_DIR (or use load_data_from_dict)
analyzer.load_data_from_csv("your_data.csv")

# 3. Normalize the data
analyzer.normalize_all_data(method="minmax_positive")

# 4. Run clustering & category analysis
results = analyzer.comprehensive_analysis(n_clusters=5, metric="cosine")

# 5. Find similar entities
analyzer.find_similar_entities("EntityName", top_n=5, metric="cosine")

# 6. Compare two entities in detail
analyzer.compare_entities("EntityA", "EntityB", top_n_features=10, metric="euclidean")

# 7. Visualize dendrograms via Dendrogram
dg = Dendrogram(
    analyzer,
    results,
    title="Entity Clustering",
    save_path_name="dendrogram_output",
    num_clusters=5,
    per_category_dendrogram=True,
)
dg.create_plot_dendrogram()
```

---

## Installation & Dependencies

### Required Packages

- `numpy`
- `scipy`
- `matplotlib`
- Optional: `seaborn` (supported by `Dendrogram` when `palette_name="seaborn_colorblind"`)

### Install via pip

```shell
pip install numpy scipy matplotlib
```

---

## Basic Usage

### 1. CSV Data Format

Your CSV must follow this structure:

```csv
Name,Feature1,Feature2,Feature3,...
Entity1,10,20,30,...
Entity2,15,25,35,...
```

- First column: Entity names (strings, stripped on load).
- Remaining columns: Numeric features (converted with `float(...)`; invalid rows emit a warning and are skipped).
- `load_data_from_csv(filename)` resolves `os.path.join(_config.INPUT_DIR, filename)`.

### 2. Loading In-Memory Data

```python
analyzer = MultiDimensionalAnalyzer(category_definitions={})
analyzer.load_data_from_dict(
    data={
        "Alice": [1200, 0.58, 42],
        "Bob": [980, 0.47, 38],
    },
    headers=["MMR", "Win Rate", "Rank"],
)
```

### 3. Simple Analysis & Export

```python
analyzer = MultiDimensionalAnalyzer()
analyzer.load_data_from_csv("patch_16.7.1_champStats.csv")
analyzer.normalize_all_data(method="minmax_positive")

results = analyzer.comprehensive_analysis(n_clusters=5, metric="cosine")
analyzer.export_results(results, "my_results.json")
```

---

## Category Definitions

`MultiDimensionalAnalyzer(category_definitions)` accepts a dict mapping category names to column selectors (which can be combined in a `list` and deduplicated in order):

- `int`: Single 0-based feature index (supports negative indices).
- `str`: Exact CSV header name.
- `range`: Python `range` object.
- `tuple`: `(start, end)` or `(start, end, step)` range tuple (or a tuple of sub-specs if not all `int`).
- `list`: Mix of any selectors above.

```python
categories = {
    "Tankiness": ["HP", "Armor", "Spell Block"],
    "Mobility": "Move Speed",
    "Ranges": [(0, 2), (10, 12)],
    "Stepped": (1, 18, 2),
    "Mixed": ["HP", 10, range(14, 16)],
}
analyzer = MultiDimensionalAnalyzer(categories)
```

- `category_definitions=None`: Auto-infers categories after loading (`1` if `<= 3` features, otherwise `min(12, max(2, n_features // 5))`).
- `category_definitions={}`: Treats all features as one group with no per-category breakdown.
- `auto_detect_categories(num_categories=3)`: Explicitly splits features into contiguous slices.

---

## Normalization Methods

`normalize_all_data(method=...)` normalizes both `self.data` and any extracted category vectors:

- `'minmax_positive'` (`[0, 1]`): Best for non-negative stats/measurements.
- `'minmax_symmetric'` (`[-1, 1]`): Preserves sign/direction around each feature's midpoint.
- `'standard'` (z-score): Centers at mean `0` with unit std (`std == 0` falls back to `1`).

---

## Distance Metrics & Linkage

- **`MultiDimensionalAnalyzer` metrics**: `'cosine'`, `'euclidean'`, and `'partwise'` (mapped to SciPy `'cityblock'` during clustering).
- **`Matchmaker.matchmake` metrics**: `'euclidean'` and `'cosine'`.
- **Linkage methods** (`cluster_full_vectors`, `cluster_entities`, `cluster_with_subclusters`): `'average'` (default), `'complete'`, `'single'`, and `'ward'`.

---

## Clustering & Sub-Clusters

- `cluster_full_vectors(n_clusters=4, metric='cosine', linkage_method='average')` and alias `cluster_entities(...)` collapse identical normalized vectors into representatives for plotting while expanding full member lists in returned clusters.
- `cluster_by_category(category, n_clusters=None, metric='cosine')` clusters a single category (auto-choosing `k` via `round(sqrt(N))` when `None`).
- `cluster_with_subclusters(...)` and `print_subclusters(...)` build nested sub-cluster trees to `depth` levels:
  - `mode='flat'`: Uses `fcluster` at each level with optional `n_subclusters`, `max_subclusters_per_level` (`int`, `'auto'`, or `None`), `cluster_threshold`, and `subcluster_threshold`.
  - `mode='dendrogram'`: Walks the actual binary merge hierarchy from the linkage tree.

---

## Similarity & Comparisons

### Entity-level (`MultiDimensionalAnalyzer`)

- `find_similar_entities(entity_name, top_n=5, use_category=None, metric='cosine')`
- `compare_entities(a, b, top_n_features=10, metric='cosine')`
- `compare_entity_to_group(entity_name, group, top_n_features=10, metric='cosine')`
- `compare_group_to_group(group_a, group_b, top_n_features=10, metric='cosine')`
- `print_group_data(group, group_name="Group", top_n=10, print_all_features=False)`
- `analyze_category_agreement(cluster_members, category)`
- Console-wrapped helpers on the class: `print_similar_entities`, `print_compare_entities`, `print_compare_entity_to_group`, `print_compare_group_to_group`.

### Team-level (`Matchmaker`)

- `compare_teams(team_id_a, team_id_b, results, top_n_features=10, metric='euclidean')`
- `compare_team_to_group(team_id, group_team_ids, results, top_n_features=10, metric='euclidean')`
- `find_similar_teams(team_id, results, top_n=3, metric='euclidean')`
- `find_similar_entities(entity_name, top_n=5, use_category=None, metric='cosine')` (delegates to the wrapped analyzer)

---

## Feature Importance & Comprehensive Reports

- `analyzer.analyze_feature_importance(cluster_id, clusters)` returns `{feature: abs(cluster_mean - overall_mean)}` sorted descending.
- `analyzer.feature_importance_analysis(num_clusters=5, num_top_features=10, num_characteristics=5, out_dir="")` runs clustering with `'euclidean'`, prints per-cluster summaries, and exports `feature_importance_results.json`.
- `run_comprehensive_analysis(...)` in `comprehensive_dataset_analysis.py` runs a 12-section pipeline (raw dump, summary table, global stats/outliers/correlations, pairwise similarity, full/category cluster profiles, sub-cluster tree, cross-category consistency & Pearson correlation, feature importance, heatmaps, dendrograms, and auto-generated explanations), mirroring stdout to a report file via `_TeeWriter` and exporting JSON.

---

## Team Matchmaking (`Matchmaker` & `MatchmakerSpec`)

`Matchmaker(analyzer)` partitions normalized entities via greedy initialization plus pairwise swap refinement (`refine_swaps`).

- `MatchmakerSpec` fields: `n_teams`, `team_size`, `team_sizes`, `feature_weights`, `category_weights`, `objective` (`'balanced'`, `'similar'`, `'diverse'`), `metric` (`'euclidean'`, `'cosine'`), `entity_pool`, `exclude_entities`, `fixed_assignments`, `random_seed`, `refine_swaps`, `normalize_method`.
- Visualization methods: `plot_teams(..., group_by='feature'|'team')` and `plot_team_charts(..., save_path_stem=...)`.

---

## Game Matchups & Pairing Strategies (`MatchupSpec`)

`Matchmaker.create_matchups(results, spec)` groups formed teams into games of `teams_per_game >= 2` and checks `max_strength_diff` / `max_cohesion_diff` (flagging or skipping when `strict_balance=True`, with leftover teams placed in `bye_teams` if `allow_bye=True`).

- `'sequential'`: Shuffle (optional) and slice into consecutive groups.
- `'optimal'`: Greedy minimum-cost set cover over tolerance-normalized strength and cohesion spread.
- `'rival'`: Greedy set cover maximizing `cohesion_spread / (strength_spread + eps)`.

---

## MMR Formulas & Post-Game Updates

`MatchmakerClass.py` includes a pluggable MMR subsystem:

- **Built-in formulas & shorthands (`MMR_FORMULAS`)**:
  - `WeightedStrengthFormula` (`'weighted_strength'`)
  - `WinRateAdjustedFormula` (`'win_rate_adjusted'`)
  - `TeamSizeScaledFormula` (`'team_size_scaled'`)
  - `EloStyleFormula` (`'elo_style'`)
  - `CompositeFormula`: Weighted blend of multiple `MMRFormula` instances
- **Extensibility**: Subclass `MMRFormula` (`player_mmr`, optional `team_mmr`) and register shorthands with `register_mmr_formula(name, cls)` (resolved via `resolve_mmr_formula`).
- **Workflow**: `MMRSpec` -> `compute_mmr(spec, matchmake_results=..., formula=...)` -> `update_mmr_from_outcome(...)` (returns a new dict with Elo deltas and audit metadata) -> `plot_mmr(...)` / `export_mmr(...)`.

---

## Dendrogram Visualization

Dendrogram plotting lives in `Dendrogram.py` (`Dendrogram` and `ColorOptions`), not on `MultiDimensionalAnalyzer`:

- `create_plot_dendrogram()` saves `<save_base>.png`, `<save_base>_custom.png` (flat-cluster Okabe-Ito), `<save_base>_distinct.png`, and—when `per_category_dendrogram=True` and categories exist—`dendrogram_<category>.png` and `dendrogram_<category>_custom.png`.
- `short_label_max` controls multiplicity labels: expands `Name (+N)` with vowel-removed extra names when `0 < N <= short_label_max` (keeping first/last characters), or keeps `(+N)` when `N > short_label_max` or `short_label_max <= 0`.
- `palette_name` supports `'okabe_ito'`/`'okabe'`/`'colorblind'`, `'tab20'`/`'tab10'`/`'tab20b'`/`'tab20c'`, `'distinct'`/`'maxdist'`/`'maximally_distinct'`, `'seaborn_colorblind'`, or any Matplotlib colormap name.

---

## Exporting Results

- `MultiDimensionalAnalyzer.export_results(results, filename="analysis_results.json", out_dir="")` writes JSON with `full_clusters`, `category_clusters`, and optional `subcluster_tree`.
- `Matchmaker.export_results(results, filename="matchmake_results.json")`
- `Matchmaker.export_matchups(matchup_results, filename="matchup_results.json")`
- `Matchmaker.export_mmr(mmr_results, filename="mmr_results.json")`

---

## API Reference

### `MultiDimensionalAnalyzer`

- `__init__(category_definitions=None)`
- `load_data_from_csv(filename, num_categories=None)`
- `load_data_from_dict(data, headers)`
- `auto_detect_categories(num_categories=3)`
- `normalize_all_data(method='minmax_symmetric')`
- `cluster_full_vectors(n_clusters=4, metric='cosine', linkage_method='average')` / `cluster_entities(...)`
- `cluster_by_category(category, n_clusters=None, metric='cosine')`
- `cluster_with_subclusters(...)` / `print_subclusters(...)`
- `comprehensive_analysis(n_clusters=4, metric='cosine')`
- `find_similar_entities(...)`, `analyze_category_agreement(...)`, `compare_entities(...)`, `compare_entity_to_group(...)`, `compare_group_to_group(...)`, `print_group_data(...)`
- `analyze_feature_importance(cluster_id, clusters)` / `feature_importance_analysis(...)`
- `export_results(results, filename='analysis_results.json', out_dir='')`

### `Dendrogram` & `ColorOptions`

- `Dendrogram(analyzer, results, title='Dendrogram', save_path_name=None, num_clusters=5, per_category_dendrogram=False, short_label_max=3, out_dir='')`
- `create_plot_dendrogram()` and `plot_dendrogram(linkage_matrix, names, ..., coloring=None, color_by=None, color_threshold=None, n_clusters=None, palette=None, palette_name=None, figsize=None, show=True)`

### `Matchmaker`, `MatchmakerSpec`, `MatchupSpec`, `MMRSpec`

- `matchmake(spec)`, `create_matchups(results, spec)`, `compute_mmr(spec, matchmake_results=None, formula=None)`, `update_mmr_from_outcome(...)`
- `compare_teams(...)`, `compare_team_to_group(...)`, `find_similar_teams(...)`, `find_similar_entities(...)`
- `plot_teams(...)`, `plot_team_charts(...)`, `plot_mmr(...)`, `export_results(...)`, `export_matchups(...)`, `export_mmr(...)`

### `comprehensive_dataset_analysis.py`

- `run_comprehensive_analysis(*, csv_file=..., category_definitions=..., n_clusters=..., subcluster_depth=..., metric=..., norm_method=..., sample_pairs=..., n_subclusters=..., max_subclusters_per_level=..., cluster_threshold=..., subcluster_threshold=..., dendrogram_title=..., dendrogram_save_name=..., top_pairs=..., n_pairs=..., dendrogram_short_label_max=..., heatmap_entities=...)`

---

## Common Use Cases

1. **Full dataset report + plots**: Call `run_comprehensive_analysis(...)` (or run `main.py` after editing its top-level constants).
2. **Survey / directional profiles**: Use `normalize_all_data('minmax_symmetric')` with `metric='cosine'` and named/ranged categories.
3. **Balanced rosters, matchups, and MMR**: Run `Matchmaker.matchmake`, `create_matchups`, `compute_mmr`, and `update_mmr_from_outcome`, then export JSON artifacts.

---

## Extending the Tool

- **Custom MMR formulas**: Subclass `MMRFormula` and call `register_mmr_formula("name", MyFormula)`.
- **Custom normalization / exports**: Add branches to `MultiDimensionalAnalyzer._normalize_vectors` or write CSV/JSON exporters using `normalized_data` and `comprehensive_analysis()` outputs.
- **Custom dendrogram coloring**: Pass a `ColorOptions` instance or `palette` list to `Dendrogram.plot_dendrogram(...)`.

---

## Troubleshooting

- **Entity not found**: Verify exact casing against `analyzer.data.keys()` / `analyzer.normalized_data.keys()`.
- **Missing CSV file**: Confirm `config.INPUT_DIR` points to the folder containing your CSV.
- **NaN / Inf warnings**: Non-finite vectors and distances are sanitized automatically during clustering, though cleaning inputs beforehand is recommended.
- **Zero-height merges / `(+N)` labels**: Identical normalized vectors are collapsed into representative leaves; adjust `short_label_max` in `Dendrogram` to control inline expansion.
- **Metric mismatch**: Use `'partwise'` on `MultiDimensionalAnalyzer` (not `'manhattan'`), and stick to `'euclidean'` or `'cosine'` for `Matchmaker.matchmake`.

---

## Best Practices

1. Normalize before clustering, similarity queries, matchmaking, and MMR calculation.
2. Match normalization to data semantics (`minmax_positive`, `minmax_symmetric`, `standard`).
3. Pair `compare_entities` / `compare_teams` and `analyze_feature_importance` with cluster assignments to interpret results.
4. Set `random_seed` on `MatchmakerSpec` and `MatchupSpec` for reproducible teams and pairings.
5. Export JSON results and save the mirrored report from `run_comprehensive_analysis` for auditability.

---

## Version History

- **v1.0**: Initial release with core clustering functionality.
- **v2.0**: Added auto-category detection.
- **v2.1**: Improved dendrogram visualization for large datasets.
- **v3.0**: Enhanced error handling and validation.
- **v3.1**: Custom dendrogram palettes, `analyze_feature_importance`, disjoint category ranges, auto-inferred categories, duplicate collapsing, and comparison helpers.
- **Current (expanded toolkit)**: Split `Dendrogram` module with `ColorOptions` and vowel-removal label abbreviation; `load_data_from_dict` and flexible category selectors (`int`, `str`, `range`, step tuples, lists); hierarchical sub-clustering (`flat` and `dendrogram` modes); `Matchmaker` team/group comparisons, `MatchupSpec` strategies (`sequential`, `optimal`, `rival`), and pluggable MMR formulas/updates; and 12-section `comprehensive_dataset_analysis.py`.

**Questions or Issues?** Check `main.py`, `mda_examples.py`, `matchmaker_examples.py` and `comprehensive_dataset_analysis.py` for runnable configuration defaults.