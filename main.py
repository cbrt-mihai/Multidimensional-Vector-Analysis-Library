"""
main.py — Customizable starting point for MultiDimensionalAnalyzer
==================================================================
Edit the configuration below and run this file to perform your own analysis.

For a full showcase of every feature and parameter, see mda_examples.py:
    python mda_examples.py
"""

import os

from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer
from Dendrogram import Dendrogram
from comprehensive_dataset_analysis import run_comprehensive_analysis
import config as _config

# ── 1. Data source ────────────────────────────────────────────────────────────
# Path to your CSV file. The first column must contain entity names;
# all remaining columns should be numeric features.
CSV_FILE = "patch_16.24.1_champStats.csv"

# Columns to skip during automatic encoding.
# Any column whose name appears in this list will be left as-is and will not be
# passed through the encoder, even if its values match a supported encoding type
# (e.g. boolean, dates, days, months, ordinal_categorical).
#
#   None / []          → no columns are skipped; every non-numeric column is a
#                        candidate for automatic encoding.
#   ['ColA', 'ColB']   → those specific columns are always kept in their original
#                        form.  Useful when a column happens to contain words like
#                        "yes"/"no" or month names that you want to treat as raw
#                        labels rather than encoded numbers.
SKIP_COLUMNS: list | None = None

# ── 2. Category definitions ───────────────────────────────────────────────────
# Controls how CSV columns are grouped into named categories for analysis.
# Leave as None to let the analyzer auto-detect categories.
#
# Supported selector types per category value:
#   int           → single column by 0-based index            e.g.  5
#   str           → single column by CSV header name          e.g.  'Armor'
#   (start, end)  → range of columns [start, end)             e.g.  (5, 7)
#   (start, end, step) → stepped range                        e.g.  (0, 18, 2)
#   range(...)    → Python range object                       e.g.  range(0, 10, 2)
#   list          → mix any of the above freely               e.g.  ['HP', 0, (5, 7)]
#
# Example — grouping by stat theme:
#   CATEGORY_DEFINITIONS = {
#       'Tankiness': ['HP', 'Armor', 'Spell Block'],
#       'Mobility':  'Move Speed',
#       'Offense':   ['Attack Damage', 'Attack Speed', 'Attack Range'],
#       'Scaling':   (1, 18, 2),   # all per-level columns (odd indices)
#   }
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
    'Mobility':      'Move Speed',                                              # single string also works
    'Offense':       ['Attack Damage', 'Attack Speed', 'Attack Range'],
    'Scaling':       ['HP Per Level', 'Armor Per Level',
                      'Attack Damage Per Level', 'Attack Speed Per Level'],
    'Sustain':       ['HP Regen', 'HP Regen Per Level',
                      'MP Regen', 'MP Regen Per Level'],
}

category_definitions_by_name_league = {
    'Tankiness':                ['HP', 'Armor', 'Spell Block'],
    'Resources':                ['MP'],
    'Mobility':                 'Move Speed',                                               # single string also works
    'Offense':                  ['Attack Damage', 'Attack Speed', 'Attack Range'],
    'Survivability Scaling':    ['HP Per Level', 'Armor Per Level', 'Spell Block Per Level'],
    'Offense Scaling':          ['Attack Damage Per Level', 'Attack Speed Per Level'],
    'Resource Scaling':         ['MP Per Level'],
    'Life Sustain':             ['HP Regen', 'HP Regen Per Level'],
    'Resource Sustain':         ['MP Regen', 'MP Regen Per Level'],
}

# Level-ascension steps, lowest to highest
LEVELS = ['1_20', '20_20', '20_40', '40_40', '40_50', '50_50', '50_60',
          '60_60', '60_70', '70_70', '70_80', '80_80', '80_90', '90_90']

genshin_category_definitions_by_name = {
    # 'Constitution':       [f'{stat}_{lv}' for stat in ('hp', 'def') for lv in LEVELS],
    'Constitution':       [f'hp_{lv}' for lv in LEVELS],
    'Defense':            [f'def_{lv}' for lv in LEVELS],
    'Offense':            [f'atk_{lv}' for lv in LEVELS],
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

CATEGORY_DEFINITIONS = category_definitions_by_name_league   # ← replace with a dict or leave as None for auto-detect

# ── 2b. Rule-based category definitions ──────────────────────────────────────
# Optional named archetypes with column-value range rules.
# When provided, entities are classified into these archetypes instead of (or
# alongside) the statistical clustering.  Set to None to skip rule classification.
#
# Rule format per column (pick any of the following):
#   (min, max)                              → MUST rule (value must be in range)
#   ('MUST',     (min, max))                → explicit MUST rule
#   ('OPTIONAL', (min, max))                → optional — scores but doesn't gate
#   {'range': (min, max)}                   → MUST rule (dict form)
#   {'range': (min, max), 'type': 'MUST'}   → explicit MUST rule (dict form)
#   {'range': (min, max), 'type': 'OPTIONAL'} → optional rule (dict form)
#
# An archetype with an empty rule dict {} is the fallback / catch-all category.
# Entities that match no other archetype land here.
#
# Example — League of Legends archetypes:
#   rule_clusters = {
#       'Tank': {
#           'HP':          (800, 9999),    # MUST: high HP
#           'Armor':       (40, 9999),     # MUST: high Armor
#           'Attack Range': {'range': (0, 350), 'type': 'OPTIONAL'},  # optional: melee
#       },
#       'Mage': {
#           'HP':  (0, 700),               # MUST: low HP
#           'MP':  (350, 9999),            # MUST: high MP
#       },
#       'Marksman': {
#           'Attack Range': (500, 9999),   # MUST: long range
#       },
#       'Wildcard': {},  # catch-all — any champion that fits no archetype above
#   }
#
# Match modes:
#   'strict' → an entity must satisfy ALL MUST rules to qualify for an archetype.
#              OPTIONAL rules add a bonus score. Best-scoring qualifying archetype wins.
#              Entities that qualify for no archetype go to the fallback.
#
#   'best'   → no hard gates. Every rule contributes a 0–1 score. Each entity is
#              assigned to the highest-scoring archetype regardless of MUST/OPTIONAL.
#              The fallback is used only when every archetype scores 0.
#
# Value space:
#   'raw'        → rules are evaluated against the original CSV values  (default)
#   'normalized' → rules are evaluated against the normalised [0,1] vectors

RANGED = (350, 9999)
MELEE  = (0, 349)
MANA   = (1, 39)

rule_clusters = {
    # Spell Block 33 marks the ranged attack-damage carries in this patch
    'Marksman':          {'Attack Range': RANGED, 'Spell Block': (33, 33)},
    'High-Regen Caster': {'Attack Range': RANGED, 'Spell Block': (0, 32), 'MP Regen': (10, 39)},
    'Mage':              {'Attack Range': RANGED, 'Spell Block': (0, 32), 'MP Regen': (0, 9)},
    'Energy Melee':      {'Attack Range': MELEE, 'MP Regen': (40, 99)},
    'Resourceless Melee':{'Attack Range': MELEE, 'MP Regen': (0, 0)},
    'Durable Melee':     {'Attack Range': MELEE, 'MP Regen': MANA, 'Armor': (36, 999)},
    'Fighter':           {'Attack Range': MELEE, 'MP Regen': MANA, 'Armor': (0, 35), 'Attack Damage': (62, 999)},
    'Skirmisher':        {'Attack Range': MELEE, 'MP Regen': MANA, 'Armor': (0, 35), 'Attack Damage': (0, 61)},
    'Upper Wildcard': {},
}

# ── 2c. Rule-based sub-cluster definitions ───────────────────────────────────
# Optional named sub-clusters within each top-level rule cluster.
# When provided, entities inside each top-level rule cluster are further
# classified into these named sub-clusters instead of using the automatic
# statistical sub-cluster splitting.  Set to None to keep auto sub-clustering.
#
# Format:
#   rule_subclusters = {
#       '<TopLevelClusterName>': {
#           '<SubClusterName>': { <column>: <rule_spec>, … },
#           …
#           'Wildcard': {},   # catch-all within this top-level cluster
#       },
#       …
#   }
#
# The top-level keys must match the keys in rule_clusters exactly.
# Each inner dict follows the same rule_spec format as rule_clusters.
# An empty dict {} is the fallback / catch-all sub-cluster for that parent.
#
# Example:
#   rule_subclusters = {
#       'Tank': {
#           'Bruiser': {
#               'HP':    (800, 1200),
#               'Armor': (40, 80),
#               'Attack Range': {'range': (0, 350), 'type': 'OPTIONAL'},
#           },
#           'True Tank': {
#               'HP':    (1200, 9999),
#               'Armor': (80, 9999),
#               'Attack Range': {'range': (0, 350), 'type': 'OPTIONAL'},
#           },
#           'Wildcard': {},
#       },
#   }

rule_subclusters = {
    'Marksman': {
        'Long Range':    {'Attack Range': (575, 9999)},
        'Short Range':   {'Attack Range': (350, 499)},
        'Speed Scaling': {'Attack Range': (500, 574), 'Attack Speed Per Level': (3, 99)},
        'Heavy Hitter':  {'Attack Range': (500, 574), 'Attack Speed Per Level': (0, 2), 'Attack Damage': (59, 999)},
        'Utility Carry': {'Attack Range': (500, 574), 'Attack Speed Per Level': (0, 2), 'Attack Damage': (0, 58)},
        'Marksman Wildcard': {},
    },
    'High-Regen Caster': {
        'Enchanter':     {'Attack Damage': (0, 54)},
        'Battle Caster': {'Attack Damage': (55, 999)},
        'High-Regen Caster Wildcard': {},
    },
    'Mage': {
        'Alternate Resource': {'MP Regen': (0, 0)},
        'Short Range':        {'MP Regen': (1, 9), 'Attack Range': (350, 499)},
        'Deep Mana':          {'MP Regen': (1, 9), 'Attack Range': (500, 9999), 'MP': (450, 9999)},
        'Standard Mana':      {'MP Regen': (1, 9), 'Attack Range': (500, 9999), 'MP': (0, 449)},
        'Mage Wildcard': {},
    },
    'Energy Melee': {
        'Sturdy':        {'Armor': (34, 999)},
        'Agile':         {'Armor': (0, 33)},
        'Energy Melee Wildcard': {},
    },
    'Resourceless Melee': {
        'Juggernaut':    {'Armor': (35, 999)},
        'Duelist':       {'Armor': (0, 34)},
        'Resourceless Melee Wildcard': {},
    },
    'Durable Melee': {
        'Heavy Armor':   {'Armor': (39, 999)},
        'Bruiser':       {'Armor': (36, 38), 'Attack Damage': (63, 999)},
        'Frontline':     {'Armor': (36, 38), 'Attack Damage': (0, 62)},
        'Durable Melee Wildcard': {},
    },
    'Fighter': {
        'High Damage':   {'Attack Damage': (66, 999)},
        'Balanced':      {'Attack Damage': (62, 65)},
        'Fighter Wildcard': {},
    },
    'Skirmisher': {
        'Fragile':       {'Armor': (0, 29)},
        'Sturdy':        {'Armor': (30, 35)},
        'Skirmisher Wildcard': {},
    },
    'Upper Wildcard': {'Middle Wildcard': {}},
}

rule_subclusters2 = {
    'Marksman': {
        'Long Range': {
            'Fast Scaling': {'Attack Speed Per Level': (3, 6)},
            'High AD Growth': {'Attack Speed Per Level': (0, 2), 'Attack Damage Per Level': (4, 5)},
            'High Health Growth': {'Attack Speed Per Level': (0, 2), 'Attack Damage Per Level': (0, 3), 'HP Per Level': (110, 142)},
            'Long Range Wildcard': {},
        },
        'Short Range': {
            'High Health': {'HP': (645, 810)},
            'Mobile': {'HP': (410, 644), 'Move Speed': (340, 355)},
            'Standard': {'HP': (410, 644), 'Move Speed': (305, 339)},
            'Short Range Wildcard': {},
        },
        'Speed Scaling': {
            'High Growth': {'Attack Speed Per Level': (4, 6)},
            'Standard Growth': {'Attack Speed Per Level': (3, 3)},
            'Speed Scaling Wildcard': {},
        },
        'Heavy Hitter': {
            'High AD Growth': {'Attack Damage Per Level': (4, 5)},
            'High HP Growth': {'Attack Damage Per Level': (0, 3), 'HP Per Level': (110, 142)},
            'Heavy Hitter Wildcard': {},
        },
        'Utility Carry': {
            'High Utility': {'HP Regen': (8, 10)},
            'Mobile Utility': {'HP Regen': (0, 7), 'Move Speed': (340, 355)},
            'Standard Utility': {'HP Regen': (0, 7), 'Move Speed': (305, 339)},
            'Utility Carry Wildcard': {},
        },
        'Marksman Wildcard': {'Lower Marksman Wildcard': {}},
    },

    'High-Regen Caster': {
        'Enchanter': {
            'High Health': {'HP': (645, 810)},
            'High Mana': {'HP': (410, 644), 'MP': (400, 530)},
            'Mobile': {'HP': (410, 644), 'MP': (0, 399), 'Move Speed': (340, 355)},
            'Enchanter Wildcard': {},
        },
        'Battle Caster': {
            'High AD Growth': {'Attack Damage Per Level': (4, 5)},
            'High HP Growth': {'Attack Damage Per Level': (0, 3), 'HP Per Level': (110, 142)},
            'Battle Caster Wildcard': {},
        },
        'High-Regen Caster Wildcard': {'Lower High-Regen Caster Wildcard': {}},
    },

    'Mage': {
        'Alternate Resource': {
            'High HP': {'HP': (645, 810)},
            'Mobile': {'HP': (410, 644), 'Move Speed': (340, 355)},
            'Standard': {'HP': (410, 644), 'Move Speed': (305, 339)},
            'Alternate Resource Wildcard': {},
        },
        'Short Range': {
            'Battlemage': {'HP': (645, 810)},
            'Mobile Mage': {'HP': (410, 644), 'Move Speed': (340, 355)},
            'Short Range Wildcard': {},
        },
        'Deep Mana': {
            'High Mana Growth': {'MP Per Level': (50, 87)},
            'Standard Mana Growth': {'MP Per Level': (0, 49)},
            'Deep Mana Wildcard': {},
        },
        'Standard Mana': {
            'High Mana Growth': {'MP Per Level': (50, 87)},
            'Standard Mana Growth': {'MP Per Level': (30, 49)},
            'Low Mana Growth': {'MP Per Level': (0, 29)},
            'Standard Mana Wildcard': {},
        },
        'Mage Wildcard': {},
    },

    'Energy Melee': {
        'Sturdy': {
            'High Health': {'HP': (645, 810)},
            'High HP Growth': {'HP': (410, 644), 'HP Per Level': (110, 142)},
            'Sturdy Wildcard': {},
        },
        'Agile': {
            'Fast': {'Move Speed': (340, 355)},
            'Standard': {'Move Speed': (305, 339)},
            'Agile Wildcard': {},
        },
        'Energy Melee Wildcard': {},
    },

    'Resourceless Melee': {
        'Juggernaut': {
            'High Health': {'HP': (645, 810)},
            'High HP Growth': {'HP': (410, 644), 'HP Per Level': (110, 142)},
            'Juggernaut Wildcard': {},
        },
        'Duelist': {
            'High AD Growth': {'Attack Damage Per Level': (4, 5)},
            'Fast Scaling': {'Attack Damage Per Level': (0, 3), 'Attack Speed Per Level': (3, 6)},
            'Duelist Wildcard': {},
        },
        'Resourceless Melee Wildcard': {},
    },

    'Durable Melee': {
        'Heavy Armor': {
            'High Health': {'HP': (645, 810)},
            'High HP Growth': {'HP': (410, 644), 'HP Per Level': (110, 142)},
            'Heavy Armor Wildcard': {},
        },
        'Bruiser': {
            'High AD Growth': {'Attack Damage Per Level': (4, 5)},
            'High HP Growth': {'Attack Damage Per Level': (0, 3), 'HP Per Level': (110, 142)},
            'Bruiser Wildcard': {},
        },
        'Frontline': {
            'High Health': {'HP': (645, 810)},
            'High Regeneration': {'HP': (410, 644), 'HP Regen': (8, 10)},
            'Frontline Wildcard': {},
        },
        'Durable Melee Wildcard': {},
    },

    'Fighter': {
        'High Damage': {
            'High AD Growth': {'Attack Damage Per Level': (4, 5)},
            'High Attack Speed Growth': {'Attack Damage Per Level': (0, 3), 'Attack Speed Per Level': (3, 6)},
            'High Damage Wildcard': {},
        },
        'Balanced': {
            'High HP Growth': {'HP Per Level': (110, 142)},
            'Fast Scaling': {'HP Per Level': (69, 109), 'Attack Speed Per Level': (3, 6)},
            'Balanced Wildcard': {},
        },
        'Fighter Wildcard': {},
    },

    'Skirmisher': {
        'Fragile': {
            'Glass Cannon': {'Attack Damage Per Level': (4, 5)},
            'Mobile': {'Attack Damage Per Level': (0, 3), 'Move Speed': (340, 355)},
            'Fragile Wildcard': {},
        },
        'Sturdy': {
            'High HP Growth': {'HP Per Level': (110, 142)},
            'Fast Scaling': {'HP Per Level': (69, 109), 'Attack Speed Per Level': (3, 6)},
            'Sturdy Wildcard': {},
        },
        'Skirmisher Wildcard': {},
    },

    'Upper Wildcard': {
        'Middle Wildcard': {
            'Lower Wildcard': {},
        },
    },
}

RULES = [rule_clusters, rule_subclusters, rule_subclusters2]

# Match mode for rule_clusters: 'strict' or 'best'
RULE_MATCH_MODE = 'strict'

# Value space for rule evaluation: 'raw' or 'normalized'
RULE_VALUE_SPACE = 'raw'

# ── 3. Normalization ──────────────────────────────────────────────────────────
# Method used to normalize feature values before analysis.
# Options:
#   'minmax_positive' → scales each feature to [0, 1]  (recommended)
#                       Use when all features are non-negative and you want a
#                       straightforward bounded scale. Best default choice for
#                       most real-world datasets (e.g. game stats, sensor data).
#
#   'minmax_symmetric'  → scales to [-1, 1]
#                       Use when features can be negative and you want a
#                       symmetric range, or when you need to preserve the sign
#                       of values (e.g. profit/loss, temperature deltas).
#
#   'zscore'          → standardizes to mean=0, std=1
#                       Use when the distribution of values matters more than
#                       the absolute range — e.g. when features have very
#                       different scales or outliers would dominate minmax
#                       scaling. Good for statistical / ML workflows.
NORMALIZATION_METHOD = 'minmax_positive'

# ── 4. Auto-detect settings (only used when CATEGORY_DEFINITIONS is None) ─────
# Number of categories to automatically discover from the data.
# Increase for finer-grained groupings; decrease for broader ones.
NUM_AUTO_CATEGORIES = None

# ── 5. Similarity / comparison settings ──────────────────────────────────────
# Distance metric for similarity calculations.
# Common options: 'euclidean', 'cosine', 'cityblock' (partwise / Manhattan / L1 distance)
#
#   'euclidean'  → straight-line distance in feature space (L2 norm).
#                  Use when the magnitude of differences matters equally across
#                  all dimensions and outlier features should be penalised more
#                  (squaring amplifies large gaps). Good general-purpose default.
#
#   'cosine'     → measures the angle between two feature vectors, ignoring
#                  magnitude. Use when you care about the *shape* (relative
#                  proportions) of an entity's profile rather than its absolute
#                  values — e.g. comparing whether two champions have a similar
#                  stat distribution regardless of their raw power level.
#
#   'cityblock'  → Manhattan / L1 distance: sum of absolute per-feature
#                  differences. Use when you want every feature to contribute
#                  linearly (no squaring), making the metric more robust to
#                  outlier features than euclidean. Good when features are
#                  independent and equally meaningful in isolation.
METRIC = 'euclidean'

# Similarity score threshold used when evaluating pairwise similarity.
# This value is forwarded to the dendrogram height-cut logic when
# CLUSTER_SPLIT_THRESHOLD (below) is None, acting as the default cut height
# for the top-level clustering step.
#
#   None   → no threshold applied; the elbow heuristic decides automatically.
#   float  → cut the dendrogram at this height to determine the number of
#             top-level clusters. Smaller values → more clusters (finer cuts);
#             larger values → fewer clusters (coarser cuts). Typical range
#             depends on the metric: for cosine distances values are 0–2,
#             for euclidean they depend on the scale of your data.
#
#   Example: 0.5 will cut any merge whose height exceeds 0.5, grouping all
#            merges below that height into the same cluster.
SIMILARITY_THRESHOLD = None

# Number of nearest neighbours to show in similarity queries.
# Increase for a broader view of similar entities; decrease to focus on only
# the closest matches. 10–20 is a sensible range for most datasets.
TOP_N = 15

# ── 6. Clustering settings ────────────────────────────────────────────────────
# Number of top-level clusters for the dendrogram and sub-cluster analysis.
# Set to None to have the elbow heuristic choose automatically.
#
#   None      → recommended starting point; the elbow heuristic inspects the
#               within-cluster variance curve and picks the "elbow" point
#               automatically. Use this when you have no prior expectation of
#               how many groups exist in your data.
#
#   int > 1   → fix an exact number of top-level clusters. Use when you have
#               domain knowledge (e.g. "I know there are 5 archetype roles")
#               or when you want reproducible, comparable runs across datasets.
N_CLUSTERS = 3

# Dendrogram height threshold for top-level cluster splitting.
# When set, overrides the elbow heuristic: the tree is cut at this height
# and the resulting number of subtrees becomes the number of top-level clusters.
# Takes precedence over SIMILARITY_THRESHOLD when both are set.
#
#   None   → use the elbow heuristic (or N_CLUSTERS if that is also set).
#   float  → cut the dendrogram at this exact merge height. All merges whose
#             height exceeds this value are "broken", forming separate clusters.
#             Smaller values → more clusters; larger values → fewer clusters.
#
#   Metric conversion — how to turn an intuitive similarity/distance target
#   into a threshold value:
#
#     'cosine'    → threshold = 1 − similarity
#                   e.g. "split when similarity drops below 0.75" → threshold = 0.25
#                   Range: 0–2 (normalized vectors stay 0–1 in practice)
#
#     'euclidean' → threshold = desired max straight-line distance between clusters.
#                   Depends on your data scale; with minmax_positive-normalized data
#                   (features in [0,1]) a typical useful range is 0.5–3.0.
#                   e.g. "split when clusters are more than 1.0 apart" → threshold = 1.0
#
#     'cityblock' → threshold = desired max sum of per-feature absolute differences.
#                   Scales with the number of features; with N features normalized to
#                   [0,1] the maximum possible value is N.
#                   e.g. with 18 features, "split at 20% average per-feature gap"
#                   → threshold ≈ 18 × 0.20 = 3.6
#
#   When to use:
#     Use CLUSTER_SPLIT_THRESHOLD when you have a principled cut-off derived
#     from your domain (e.g. "entities are only the same cluster if their
#     pairwise distance is below 0.3") and you want that rule to apply
#     consistently, regardless of dataset size.
CLUSTER_SPLIT_THRESHOLD = None   # e.g. 0.25 (cosine) · 1.0 (euclidean) · 3.6 (cityblock)

# ── 7. Sub-cluster settings ───────────────────────────────────────────────────
# depth: total hierarchy levels.
#   1 → top-level clusters only (no sub-clustering)
#   2 → top level + one sub-level  (default)
#   3 → top level + two sub-levels
#   4 → top level + three sub-levels
#
# When to increase depth:
#   Use higher values (3–5) when your dataset is large and you expect meaningful
#   sub-structure within each top-level cluster (e.g. tank → bruiser vs. pure
#   tank). Note that very deep hierarchies on small datasets may produce
#   single-entity leaf nodes that add noise rather than insight.
# When to keep it low:
#   depth=1 is useful for a quick, flat overview. depth=2 is a good default
#   for most medium-sized datasets (100–500 entities).
DEPTH = 5

# n_subclusters: fixed number of children at every sub-level.
# Set to None to auto-detect per node using the elbow heuristic.
#   e.g. 3 → every cluster is split into exactly 3 sub-clusters
#
#   None    → recommended; each node is split into however many sub-clusters
#             the elbow heuristic considers natural. Produces variable fan-out
#             that reflects the actual structure of the data.
#
#   int > 1 → forces a uniform split at every level. Use when you need a
#             predictable, balanced tree (e.g. for a fixed UI layout) or when
#             you want to compare hierarchies across different runs with the
#             same branching factor.
N_SUBCLUSTERS = None

# max_subclusters_per_level: hard cap on children per node at each sub-level.
#   int    → e.g. 3 means at most 3 sub-clusters per parent
#   'auto' → sqrt-based heuristic cap (explicit but equivalent to None)
#   None   → uncapped (elbow heuristic decides freely)
#
#   None / 'auto' → good default for exploratory analysis; lets the data
#                   determine how wide each node fans out.
#
#   int           → use when the tree becomes unwieldy (too many siblings per
#                   node) and you want to force a more readable hierarchy. Also
#                   useful when downstream consumers (e.g. a UI) have a fixed
#                   display limit per level.
MAX_SUBCLUSTERS_PER_LEVEL = None

# Dendrogram height threshold for sub-level (sub-cluster) splitting.
# Applied independently at every recursive node below the top level.
# Works identically to CLUSTER_SPLIT_THRESHOLD but governs sub-cluster splits
# rather than the initial top-level split.
#
#   None   → use the elbow heuristic at each sub-level node independently.
#   float  → cut each sub-level linkage tree at this height. Because sub-cluster
#             vectors are a subset of the full dataset, distances tend to be
#             smaller; you may want a tighter (lower) threshold here than for
#             the top-level split.
#
#   Metric conversion — same rules as CLUSTER_SPLIT_THRESHOLD, but aim lower
#   because sub-cluster members are already more similar to each other:
#
#     'cosine'    → threshold = 1 − similarity
#                   e.g. "split sub-clusters when similarity drops below 0.90"
#                   → threshold = 0.10
#
#     'euclidean' → threshold = desired max straight-line distance within a sub-cluster.
#                   e.g. "split when members are more than 0.5 apart" → threshold = 0.5
#
#     'cityblock' → threshold = desired max summed per-feature gap within a sub-cluster.
#                   e.g. with 18 features, "split at 10% average per-feature gap"
#                   → threshold ≈ 18 × 0.10 = 1.8
#
#   When to use:
#     Set this when you want consistent, threshold-driven splitting at every
#     level of the hierarchy. Combined with CLUSTER_SPLIT_THRESHOLD you can
#     fully specify the cut height at every level without relying on heuristics.
SUBCLUSTER_SPLIT_THRESHOLD = None   # e.g. 0.10 (cosine) · 0.5 (euclidean) · 1.8 (cityblock)

# ── 8. Output file names ──────────────────────────────────────────────────────
DENDROGRAM_SAVE_NAME = "dendrogram_output"      # saved as a PNG/SVG beside the script
JSON_RESULTS_NAME    = "results_output.json"    # exported cluster + analysis data
DENDROGRAM_TITLE     = "Multi-Dimensional Analyzer — Dendrogram"

# ── 9. Report / analysis display settings ─────────────────────────────────────
# Number of top/bottom correlated feature pairs displayed in Section 3.
# Increase to see more of the correlation landscape; decrease for a tighter
# summary. 10–20 is usually enough to spot the most important relationships.
TOP_PAIRS = 15

# Maximum number of feature axes displayed on radar / spider charts (Section 15).
# When the dataset has more features than this limit, the most variable features
# are selected automatically.  Increase for finer-grained profiles; decrease for
# cleaner, less cluttered charts.  12 is a sensible default for most datasets.
RADAR_MAX_AXES = 12

# Total number of entities shown in the pairwise cosine similarity heatmap (10c).
# Pinned entities (HEATMAP_ENTITIES) are included first; random fill reaches N_PAIRS.
# Keep this small enough for the heatmap to remain readable (≤ 60 recommended).
# Increase if you want broader coverage at the cost of a denser, harder-to-read plot.
N_PAIRS = 40

# Optional list of entity names that must appear in the pairwise similarity heatmap.
# Random entities are added to reach a total of N_PAIRS.
# Set to None for a fully random selection.
#
#   None              → random sample; useful for a general overview of the dataset.
#   ['A', 'B', ...]   → pin specific entities you care about (e.g. outliers or
#                       key representatives) so they always appear in the heatmap,
#                       regardless of the random fill.
HEATMAP_ENTITIES = None   # e.g. ['Ahri', 'Zed', 'Thresh']

# ── 9b. Entity query conditions (Section 14) ──────────────────────────────────
# A list of query dicts to run in Section 14 (entity search / filter).
# Each dict maps column names to filter conditions; matching entities are printed.
#
# Supported condition formats per column:
#   (min, max)         → inclusive range      e.g. 'HP': (800, 1200)
#   ('>', value)       → greater than         e.g. 'Armor': ('>', 40)
#   ('<', value)       → less than            e.g. 'HP': ('<', 600)
#   ('>=', value)      → greater than or eq
#   ('<=', value)      → less than or eq
#   ('==', value)      → exact equality
#   ('!=', value)      → inequality
#   scalar             → exact equality       e.g. 'Attack Range': 550
#
# Set to None to skip Section 14 entirely.
#
# Examples:
#   ENTITY_QUERY_CONDITIONS = [
#       {'HP': ('>', 600), 'Armor': ('>', 30)},          # tanky bruisers
#       {'Attack Range': ('>', 500), 'HP': ('<', 650)},  # squishy marksmen
#   ]
ENTITY_QUERY_CONDITIONS = [
      {'HP': ('>', 600), 'Armor': ('>', 30)},          # tanky bruisers
      {'Attack Range': ('>', 500), 'HP': ('<', 650)},  # squishy marksmen
]

# Random seed for the heatmap entity sample.
# Controls which random entities fill the remaining slots in the pairwise cosine
# similarity heatmap (Section 10c) when the total dataset is larger than N_PAIRS.
#
#   None   → different random selection every run  (non-deterministic, default)
#   int    → fixed seed for a reproducible selection across runs  e.g. 42
HEATMAP_RANDOM_SEED = None

# Dendrogram abbreviation threshold:
#   N <= DENDROGRAM_SHORT_LABEL_MAX  → expand bracket with abbreviated names, e.g. (+DrMnd, +Rphr)
#                                      (small group, worth listing the actual members)
#   N >  DENDROGRAM_SHORT_LABEL_MAX  → keep compact (+N) form unchanged
#                                      (large group, listing every name would clutter the label)
# Set to 0 to never abbreviate (always show the compact +N count).
#
# Increase this value if your entity names are short and you want more of them
# listed inline on the dendrogram. Lower it (or set to 0) for cleaner labels
# when names are long or clusters are large.
DENDROGRAM_SHORT_LABEL_MAX = 3


# ═════════════════════════════════════════════════════════════════════════════
# Analysis — edit below this line only if you need custom behaviour
# ═════════════════════════════════════════════════════════════════════════════

def setup_analyzer() -> MultiDimensionalAnalyzer:
    """
    Load and normalize data, returning a ready-to-use MultiDimensionalAnalyzer.

    Call this to get an ``az`` instance you can query independently — no full
    analysis pipeline is triggered.  Every public method on the analyzer is
    immediately available after this call:

        az = setup_analyzer()

        # Compare two entities without running a full analysis
        az.compare_entities('Ahri', 'Lux', metric=METRIC)

        # Find similar entities
        az.find_similar_entities('Thresh', top_n=TOP_N, metric=METRIC)

        # Print sub-clusters directly
        az.print_subclusters(n_clusters=N_CLUSTERS, depth=DEPTH, metric=METRIC)

        # Query entities by raw stat ranges
        az.print_query_results({'HP': (800, 9999), 'Armor': ('>', 40)})

        # Print group stats
        az.print_group_data(['Ahri', 'Lux', 'Syndra'], group_name='Mages')

        # Bootstrap cluster stability
        result = az.bootstrap_cluster_stability(n_clusters=N_CLUSTERS)
        az.print_stability_report(result)
    """
    az = MultiDimensionalAnalyzer(CATEGORY_DEFINITIONS)
    az.load_data_from_csv(CSV_FILE)

    if CATEGORY_DEFINITIONS is None:
        az.auto_detect_categories(num_categories=NUM_AUTO_CATEGORIES)

    az.normalize_all_data(method=NORMALIZATION_METHOD)
    return az


def setup_dendrogram(az: MultiDimensionalAnalyzer) -> tuple:
    """
    Run feature-importance analysis and construct a Dendrogram instance.

    Returns ``(dg, results)`` so both can be used independently:

        az = setup_analyzer()
        dg, results = setup_dendrogram(az)

        # Generate the dendrogram without running the full analysis pipeline
        dg.create_plot_dendrogram()

        # Or plot with custom options
        dg.plot_dendrogram(
            results['full_linkage'],
            results['names'],
            title='My Custom Title',
            color_by='flat',
            n_clusters=N_CLUSTERS,
        )
    """
    out_dir = _config.get_output_dir(CSV_FILE)
    os.makedirs(out_dir, exist_ok=True)

    results = az.feature_importance_analysis(out_dir=out_dir)

    dg = Dendrogram(
        az, results,
        title=DENDROGRAM_TITLE,
        save_path_name=DENDROGRAM_SAVE_NAME,
        num_clusters=N_CLUSTERS,
        out_dir=out_dir,
    )
    return dg, results


def run_analysis() -> None:
    # ── Resolve dataset-specific output directory ─────────────────────────────
    out_dir = _config.get_output_dir(CSV_FILE)
    os.makedirs(out_dir, exist_ok=True)

    # ── Load & prepare data ───────────────────────────────────────────────────
    az = setup_analyzer()

    # ── Feature importance analysis + Dendrogram ──────────────────────────────
    dg, results = setup_dendrogram(az)
    dg.create_plot_dendrogram()

    # ── Hierarchical sub-cluster analysis ─────────────────────────────────────
    subcluster_tree = az.print_subclusters(
        n_clusters=N_CLUSTERS,
        n_subclusters=N_SUBCLUSTERS,
        max_subclusters_per_level=MAX_SUBCLUSTERS_PER_LEVEL,
        depth=DEPTH,
        cluster_threshold=CLUSTER_SPLIT_THRESHOLD,
        subcluster_threshold=SUBCLUSTER_SPLIT_THRESHOLD,
        metric=METRIC,
    )

    # ── Export results ────────────────────────────────────────────────────────
    results['subcluster_tree'] = subcluster_tree
    az.export_results(results, JSON_RESULTS_NAME, out_dir=out_dir)

    print(f"\n✓ Saved dendrogram and results to '{out_dir}/'")

    # ── Comprehensive analysis ─────────────────────────────────────────────────
    run_comprehensive_analysis(
        csv_file=CSV_FILE,
        category_definitions=CATEGORY_DEFINITIONS,
        n_clusters=N_CLUSTERS,
        subcluster_depth=DEPTH,
        metric=METRIC,
        norm_method=NORMALIZATION_METHOD,
        sample_pairs=TOP_N,
        n_subclusters=N_SUBCLUSTERS,
        max_subclusters_per_level=MAX_SUBCLUSTERS_PER_LEVEL,
        cluster_threshold=CLUSTER_SPLIT_THRESHOLD,
        subcluster_threshold=SUBCLUSTER_SPLIT_THRESHOLD,
        dendrogram_title=DENDROGRAM_TITLE,
        dendrogram_save_name=DENDROGRAM_SAVE_NAME,
        top_pairs=TOP_PAIRS,
        n_pairs=N_PAIRS,
        dendrogram_short_label_max=DENDROGRAM_SHORT_LABEL_MAX,
        heatmap_entities=HEATMAP_ENTITIES,
        rules=RULES,
        rule_match_mode=RULE_MATCH_MODE,
        rule_value_space=RULE_VALUE_SPACE,
        radar_max_axes=RADAR_MAX_AXES,
        entity_query_conditions=ENTITY_QUERY_CONDITIONS,
        skip_columns=SKIP_COLUMNS,
    )


if __name__ == "__main__":
    # ── Full pipeline ─────────────────────────────────────────────────────────
    run_analysis()

    # ── Individual operations (uncomment any block to use standalone) ─────────
    #
    # az = setup_analyzer()   # loads + normalizes data; no analysis triggered
    #
    # # Compare two entities
    # az.compare_entities('Ahri', 'Lux', metric=METRIC)
    #
    # # Find the most similar entities to one entity
    # az.find_similar_entities('Thresh', top_n=TOP_N, metric=METRIC)
    #
    # # Print hierarchical sub-clusters
    # az.print_subclusters(
    #     n_clusters=N_CLUSTERS,
    #     n_subclusters=N_SUBCLUSTERS,
    #     max_subclusters_per_level=MAX_SUBCLUSTERS_PER_LEVEL,
    #     depth=DEPTH,
    #     cluster_threshold=CLUSTER_SPLIT_THRESHOLD,
    #     subcluster_threshold=SUBCLUSTER_SPLIT_THRESHOLD,
    #     metric=METRIC,
    # )
    #
    # # Generate a dendrogram without running a full analysis
    # dg, results = setup_dendrogram(az)
    # dg.create_plot_dendrogram()
    #
    # # Compare entity to a group
    # az.compare_entity_to_group('Ahri', ['Lux', 'Syndra', 'Orianna'], metric=METRIC)
    #
    # # Compare two groups
    # az.compare_group_to_group(['Ahri', 'Lux'], ['Thresh', 'Leona'], metric=METRIC)
    #
    # # Query entities by raw stat values
    # az.print_query_results({'HP': (800, 9999), 'Armor': ('>', 40)})
    #
    # # Print stats for a custom group
    # az.print_group_data(['Ahri', 'Lux', 'Syndra'], group_name='Mages', top_n=10)
    #
    # # Bootstrap cluster stability
    # stability = az.bootstrap_cluster_stability(n_clusters=N_CLUSTERS, n_iterations=100)
    # az.print_stability_report(stability, top_n=10)