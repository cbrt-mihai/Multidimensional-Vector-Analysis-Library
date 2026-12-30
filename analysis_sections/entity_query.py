"""Section 14: Entity search / query interface.

Standalone usage
----------------
::

    from analysis_sections.entity_query import run_entity_query

    run_entity_query(
        csv_file="patch_16.25.0_champStats.csv",
        conditions={"HP": (">", 600), "Armor": (">", 30)},
    )
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TYPE_CHECKING

from helpers import _banner

if TYPE_CHECKING:
    from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer


def _run_entity_query_section(
    az: "MultiDimensionalAnalyzer",
    query_conditions: Optional[Dict[str, Any]],
    value_space: str = "raw",
    top_n_features: int = 5,
    print_header: bool = True,
) -> List[str]:
    """
    Section 14 — Entity Query / Filter.

    Prints a filtered view of entities that match *query_conditions* on raw data
    (before any normalisation or clustering), which is useful for pre-analysis
    exploration.

    Parameters
    ----------
    az               : loaded MultiDimensionalAnalyzer instance.
    query_conditions : dict of {column_name: condition}.
                       Condition formats — same as MultiDimensionalAnalyzer.query_entities:
                         (min, max)         → range inclusive
                         ('>', threshold)   → greater than
                         ('<', threshold)   → less than
                         ('>=', threshold)  → greater than or equal
                         ('<=', threshold)  → less than or equal
                         ('==', value)      → exact equality
                         ('!=', value)      → inequality
                         scalar             → exact equality
                       Pass ``None`` to skip the section with a notice.
    value_space      : ``'raw'`` (default) or ``'normalized'``.
    top_n_features   : number of additional (non-queried) features to show per entity.
    print_header     : when ``False``, skip printing the section banner and
                       description (used when multiple queries are run back-to-back).

    Returns
    -------
    List of matching entity names.
    """
    if print_header:
        _banner("SECTION 14 — ENTITY QUERY / FILTER")
        print(
            "  This section provides a filtered view of raw entity data before any\n"
            "  normalisation or clustering.  Results are determined solely by the\n"
            "  original CSV values, making it ideal for exploratory pre-analysis.\n"
            "  Example: 'Find all entities where HP > 600 AND Armor > 30'.\n"
        )

    if not query_conditions:
        print("  No query conditions provided.  Pass 'entity_query_conditions' to\n"
              "  run_comprehensive_analysis() to activate this section.\n"
              "  Example:\n"
              "    entity_query_conditions = {\n"
              "        'HP':    ('>', 600),\n"
              "        'Armor': ('>', 30),\n"
              "    }\n")
        return []

    results = az.print_query_results(
        conditions=query_conditions,
        value_space=value_space,
        top_n_features=top_n_features,
    )
    print()
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# STANDALONE PUBLIC API
# ═══════════════════════════════════════════════════════════════════════════════

def run_entity_query(
    conditions: Dict[str, Any],
    csv_file: Optional[str] = None,
    az: Optional["MultiDimensionalAnalyzer"] = None,
    category_definitions: Optional[Dict] = None,
    norm_method: str = "minmax_positive",
    value_space: str = "raw",
    top_n_features: int = 5,
) -> List[str]:
    """
    Standalone entry-point: load a CSV (or reuse an existing analyzer) and run
    an entity query without going through the full comprehensive pipeline.

    Parameters
    ----------
    conditions           : filter dict — same format as ``query_entities()``.
                           Example: ``{"HP": (">", 600), "Armor": (">", 30)}``.
    csv_file             : CSV filename inside the input directory.  Required
                           when *az* is not provided.
    az                   : pre-built, pre-loaded ``MultiDimensionalAnalyzer``.
                           When supplied, *csv_file* and *category_definitions*
                           are ignored and no extra loading/normalising is done.
    category_definitions : optional category selector dict passed to the
                           analyzer constructor (ignored when *az* is given).
    norm_method          : normalisation method (only used when loading from
                           *csv_file*; ignored when *az* is given).
    value_space          : ``'raw'`` (default) or ``'normalized'``.
    top_n_features       : extra features to show per matching entity.

    Returns
    -------
    List of matching entity names.

    Examples
    --------
    ::

        # From a CSV file — no prior setup needed
        from analysis_sections.entity_query import run_entity_query
        matches = run_entity_query(
            csv_file="champStats.csv",
            conditions={"HP": (">", 600), "Armor": (">", 30)},
        )

        # Reuse an already-loaded analyzer
        matches = run_entity_query(az=my_az, conditions={"HP": (">", 600)})
    """
    from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer as _MDA

    if az is None:
        if csv_file is None:
            raise ValueError("Either 'csv_file' or 'az' must be provided.")
        az = _MDA(category_definitions)
        az.load_data_from_csv(csv_file)
        # Normalisation is only needed when value_space == 'normalized', but
        # we run it anyway so the analyzer is fully ready for any follow-up use.
        az.normalize_all_data(method=norm_method)

    return _run_entity_query_section(
        az=az,
        query_conditions=conditions,
        value_space=value_space,
        top_n_features=top_n_features,
    )
