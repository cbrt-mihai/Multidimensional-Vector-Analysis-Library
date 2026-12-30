"""Section 11: dendrograms."""

import os
from typing import Dict, List, Optional

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist

from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer
from Dendrogram import Dendrogram
from default_configuration_comprehensive import _DEFAULT_DENDROGRAM_SHORT_LABEL_MAX
from helpers import _banner, _ensure_output


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 11 — DENDROGRAMS
# ═══════════════════════════════════════════════════════════════════════════════

def _generate_dendrograms(az: MultiDimensionalAnalyzer,
                           results: Dict,
                           n_clusters: int,
                           dendrogram_title: str,
                           dendrogram_save_name: str,
                           short_label_max: int = _DEFAULT_DENDROGRAM_SHORT_LABEL_MAX,
                           out_dir: str = "") -> None:
    _banner("SECTION 11 — GENERATING DENDROGRAMS")
    _ensure_output(out_dir)

    dg = Dendrogram(
        az, results,
        title=dendrogram_title,
        save_path_name=dendrogram_save_name,
        num_clusters=n_clusters,
        per_category_dendrogram=True,
        short_label_max=short_label_max,
        out_dir=out_dir,
    )
    dg.create_plot_dendrogram()


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 11b — RULE-BASED DENDROGRAMS
# ═══════════════════════════════════════════════════════════════════════════════

def _generate_rule_based_dendrograms(
    az:               MultiDimensionalAnalyzer,
    rule_int_clusters: Dict[int, List[str]],
    rule_id_to_name:   Dict[int, str],
    base_results:      Dict,
    dendrogram_title:  str,
    dendrogram_save_name: str,
    short_label_max:   int = _DEFAULT_DENDROGRAM_SHORT_LABEL_MAX,
    out_dir:           str = "",
    metric:            str = "euclidean",
) -> None:
    """
    Generate a second set of dendrograms that honour rule-based cluster
    boundaries rather than the pure-statistics tree.

    Two levels of plots are produced inside ``dendrograms_rule_based/``:

    1. **Full-dataset overview** — the same full linkage as the statistical
       dendrogram, but the flat-colour overlay uses the rule cluster
       assignments so each branch is coloured by archetype.

    2. **Per-archetype dendrograms** — one dendrogram *per rule cluster*,
       showing only the members of that archetype.  The linkage for each
       archetype is computed fresh on its own members so the internal
       distances reflect true within-archetype similarity.  Single-member
       archetypes are skipped (nothing to cluster).

    All output lands in ``<out_dir>/dendrograms_rule_based/``, keeping it
    completely separate from the statistical ``dendrograms/`` folder.

    Parameters
    ----------
    az                 : loaded + normalised MultiDimensionalAnalyzer instance.
    rule_int_clusters  : ``{cluster_id: [entity_names]}`` from rule classification.
    rule_id_to_name    : ``{cluster_id: archetype_name}`` mapping.
    base_results       : the ``results`` dict from ``az.comprehensive_analysis()``
                         (used to retrieve the full linkage matrix and name list).
    dendrogram_title   : base title string; archetype name is appended per plot.
    dendrogram_save_name : base filename stem; archetype name is appended per file.
    short_label_max    : see :class:`Dendrogram`.
    out_dir            : root output directory.
    metric             : distance metric used when re-clustering per-archetype
                         members (default ``'euclidean'``).
    """
    _banner("SECTION 11b — GENERATING RULE-BASED DENDROGRAMS")
    print(
        "  These dendrograms honour rule-based cluster boundaries.\n"
        "  Output folder: dendrograms_rule_based/\n"
        "    • Full-dataset overview  — coloured by rule archetype.\n"
        "    • Per-archetype plots    — one dendrogram per archetype,\n"
        "      built from that archetype's members only.\n"
    )
    _ensure_output(out_dir)

    subfolder = "dendrograms_rule_based"
    n_rule_clusters = len(rule_int_clusters)

    # ── 1. Full-dataset overview coloured by rule archetypes ──────────────────
    overview_results = dict(base_results)
    overview_results['full_clusters'] = rule_int_clusters

    dg_overview = Dendrogram(
        az, overview_results,
        title=f"{dendrogram_title} (Rule-Based Colours)",
        save_path_name=f"{dendrogram_save_name}_rule_overview",
        num_clusters=n_rule_clusters,
        per_category_dendrogram=False,
        short_label_max=short_label_max,
        out_dir=out_dir,
        subfolder=subfolder,
    )
    dg_overview.create_plot_dendrogram()

    # ── 2. Per-archetype dendrograms ──────────────────────────────────────────
    scipy_metric = MultiDimensionalAnalyzer._to_scipy_metric(metric)

    for cid in sorted(rule_int_clusters.keys()):
        members = rule_int_clusters[cid]
        arch_name = rule_id_to_name.get(cid, f"Cluster_{cid}")
        safe_name = arch_name.replace(" ", "_").replace("/", "-")

        if len(members) < 2:
            print(f"  ⚠ Skipping '{arch_name}' — only {len(members)} member(s), nothing to cluster.")
            continue

        # Build vectors for this archetype's members only
        arch_names_valid = [m for m in members if m in az.normalized_data]

        if len(arch_names_valid) < 2:
            print(f"  ⚠ Skipping '{arch_name}' — fewer than 2 members have normalised data.")
            continue

        # Collapse identical vectors first so linkage rows and (+N) labels match
        arch_data = {m: az.normalized_data[m] for m in arch_names_valid}
        collapsed_reps, collapsed_vecs, members_list = az._collapse_identical_vectors(arch_data)

        if len(collapsed_reps) < 2:
            print(f"  ⚠ Skipping '{arch_name}' — fewer than 2 distinct vectors to cluster.")
            continue

        # Sanitise
        arch_vecs = np.asarray(collapsed_vecs, dtype=float)
        arch_vecs = np.nan_to_num(arch_vecs, nan=0.0, posinf=0.0, neginf=0.0)
        if metric == "cosine":
            norms = np.linalg.norm(arch_vecs, axis=1, keepdims=True)
            arch_vecs = np.where(norms == 0, arch_vecs + 1e-10, arch_vecs)

        # Compute linkage for this archetype
        try:
            dists = pdist(arch_vecs, metric=scipy_metric)
            dists = np.nan_to_num(dists, nan=1.0, posinf=1.0, neginf=1.0)
            arch_linkage = linkage(dists, method="average")
        except Exception as exc:
            print(f"  ⚠ Could not compute linkage for '{arch_name}': {exc}")
            continue

        plot_names: List[str] = []
        for rep, grp in zip(collapsed_reps, members_list):
            if len(grp) > 1:
                plot_names.append(f"{rep} (+{len(grp) - 1})")
            else:
                plot_names.append(rep)

        # Build a minimal results dict for the Dendrogram helper
        arch_results = {
            'full_linkage':     arch_linkage,
            'names':            plot_names,
            'full_clusters':    {1: arch_names_valid},   # single group — colours N/A here
            'category_clusters': {},
            'category_linkage':  {},
        }

        dg_arch = Dendrogram(
            az, arch_results,
            title=f"{dendrogram_title} — {arch_name}",
            save_path_name=f"{dendrogram_save_name}_{safe_name}",
            num_clusters=1,   # single archetype — no sub-split colouring needed
            per_category_dendrogram=False,
            short_label_max=short_label_max,
            out_dir=out_dir,
            subfolder=subfolder,
        )
        dg_arch.create_plot_dendrogram()
        print(f"  ✓ Plotted '{arch_name}' ({len(arch_names_valid)} members)")

    print(f"\n  ✓ Rule-based dendrograms saved to: {os.path.join(out_dir, subfolder)}/\n")
