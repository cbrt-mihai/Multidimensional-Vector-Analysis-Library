# ═══════════════════════════════════════════════════════════════════════════════
# DEFAULT CONFIGURATION  (used when running this file directly)
# ═══════════════════════════════════════════════════════════════════════════════
from typing import Optional, List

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