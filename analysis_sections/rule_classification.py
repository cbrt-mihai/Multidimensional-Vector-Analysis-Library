"""Section 13: rule-based classification and rule sub-clusters."""

from typing import Any, Dict, List, Optional, Tuple
from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer
from RuleBasedClassifier import RuleBasedClassifier
from helpers import _banner, _sub_banner, _wrap


# ═══════════════════════════════════════════════════════════════════════════════
# RULE SUB-CLUSTER TREE BUILDER
# ═══════════════════════════════════════════════════════════════════════════════

def _build_rule_subcluster_tree(
    az:               'MultiDimensionalAnalyzer',
    rule_int_clusters: Dict[int, List[str]],
    rule_id_to_name:   Dict[int, str],
    rule_subclusters:  Dict[str, Dict],
    match_mode:        str,
    value_space:       str,
    out_dir:           str = "",
) -> Dict[int, Any]:
    """
    Build a subcluster_tree in the same format as ``az.cluster_with_subclusters()``
    but driven entirely by rule-based sub-cluster definitions.

    For each top-level rule cluster (identified by its integer id in
    ``rule_int_clusters``), if a matching sub-cluster rule dict is found in
    ``rule_subclusters`` (keyed by the cluster's name from ``rule_id_to_name``),
    a ``RuleBasedClassifier`` is run on the members of that cluster and the
    resulting sub-cluster assignments are stored as children in the tree.
    Clusters with no matching sub-cluster rules produce a leaf node (no children).

    Returns
    -------
    tree : Dict[int, Any]
        ``{cluster_id: {'members': [...], 'subclusters': {sub_id: {...}, ...}}}``
    """
    tree: Dict[int, Any] = {}

    for cid in sorted(rule_int_clusters.keys()):
        members      = rule_int_clusters[cid]
        cluster_name = rule_id_to_name.get(cid, str(cid))
        sub_rules    = rule_subclusters.get(cluster_name)

        node: Dict[str, Any] = {'members': list(members), 'subclusters': {}}

        if sub_rules and members:
            try:
                clf = RuleBasedClassifier(
                    subcluster_rules=sub_rules,
                    cluster_name=cluster_name,
                    match_mode=match_mode,
                    value_space=value_space,
                )
                # Build a mini-analyzer view: only the members of this cluster
                # We pass the full analyzer but RuleBasedClassifier uses
                # az.data / az.normalized_data filtered by entity name in fit().
                # To restrict to cluster members we create a filtered proxy.
                class _FilteredAZ:
                    """Thin wrapper exposing only the cluster's members."""
                    def __init__(self, full_az, member_set):
                        self.headers         = full_az.headers
                        self.data            = {k: full_az.data[k]            for k in member_set if k in full_az.data}
                        self.normalized_data = {k: full_az.normalized_data[k] for k in member_set if k in full_az.normalized_data}

                proxy   = _FilteredAZ(az, set(members))
                report  = clf.fit(proxy)

                # Export per-cluster CSV
                csv_name = f"rule_subclassification_{cluster_name.replace(' ', '_')}.csv"
                clf.export_csv(report, csv_name, out_dir=out_dir)

                sub_int_clusters, sub_id_to_name = clf.int_clusters_from_report(report)

                # Recursively build leaf nodes (no deeper sub-clusters here)
                for sid in sorted(sub_int_clusters.keys()):
                    sub_members = sub_int_clusters[sid]
                    node['subclusters'][sid] = {
                        'name':        sub_id_to_name.get(sid, f"Sub-cluster {sid}"),
                        'members':     list(sub_members),
                        'subclusters': {},
                    }

                _sub_banner(
                    f"Rule Sub-Classification — '{cluster_name}' "
                    f"({len(members)} members → {len(sub_int_clusters)} sub-clusters)"
                )
                clf.print_report(report)

            except Exception as exc:
                print(f"\n  ⚠ Rule sub-classification failed for '{cluster_name}': {exc}")
                import traceback
                traceback.print_exc()

        tree[cid] = node

    return tree


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 13 — RULE-BASED CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════════════════

# ─── internal helpers for Section 13 extended output ────────────────────────

def _print_threshold_analysis(
    rule_dict: Dict[str, Any],
    label:     str,
    az:        Any,
    members:   List[str],
    value_space: str,
    indent:    str = "  ",
) -> None:
    """
    For each rule column in *rule_dict*, print:
      - the defined threshold range
      - the actual min / mean / max of that column across *members*
      - how many members pass and fail the rule
    This gives a concrete picture of how well the threshold fits the data.
    """
    if not rule_dict or not members:
        return

    data_src = az.normalized_data if value_space == 'normalized' else az.data
    headers  = az.headers

    print(f"{indent}Threshold analysis for '{label}'  "
          f"({len(members)} member{'s' if len(members) != 1 else ''}):")
    print(f"{indent}{'Column':<30} {'Lo':>10} {'Hi':>10} "
          f"{'Min':>10} {'Mean':>10} {'Max':>10} "
          f"{'Pass':>6} {'Fail':>6}  Type")
    print(f"{indent}{'─' * 30} {'─' * 10} {'─' * 10} "
          f"{'─' * 10} {'─' * 10} {'─' * 10} "
          f"{'─' * 6} {'─' * 6}  {'─' * 8}")

    for col, spec in rule_dict.items():
        # Parse the spec
        try:
            if isinstance(spec, dict):
                rng  = spec['range']
                rtype = str(spec.get('type', 'MUST')).upper()
            elif (isinstance(spec, (tuple, list)) and len(spec) == 2
                  and isinstance(spec[0], str)):
                rtype = spec[0].upper()
                rng   = spec[1]
            else:
                rng   = spec
                rtype = 'MUST'
            lo, hi = float(rng[0]), float(rng[1])
        except Exception:
            print(f"{indent}  {col:<30} (unparseable rule spec)")
            continue

        if col not in headers:
            print(f"{indent}  {col:<30} {'—':>10} {'—':>10}  (column not found)")
            continue

        idx  = headers.index(col)
        vals = []
        for m in members:
            vec = data_src.get(m)
            if vec is not None and idx < len(vec):
                vals.append(float(vec[idx]))

        if not vals:
            print(f"{indent}  {col:<30}  (no data)")
            continue

        import numpy as _np
        v_min  = float(_np.min(vals))
        v_mean = float(_np.mean(vals))
        v_max  = float(_np.max(vals))
        passed = sum(1 for v in vals if lo <= v <= hi)
        failed = len(vals) - passed

        print(f"{indent}{col:<30} {lo:>10.3f} {hi:>10.3f} "
              f"{v_min:>10.3f} {v_mean:>10.3f} {v_max:>10.3f} "
              f"{passed:>6} {failed:>6}  {rtype}")
    print()


def _run_rule_classification(
    az:               'MultiDimensionalAnalyzer',
    rule_categories:  Dict,
    match_mode:       str,
    value_space:      str,
    out_dir:          str                   = "",
    rule_subclusters: Optional[Dict]        = None,
) -> Optional[Dict[int, List[str]]]:
    """
    Run rule-based archetype classification (Section 13).

    Instantiates a RuleBasedClassifier, runs it against *az*, prints the full
    report, exports a CSV, and returns integer-keyed clusters compatible with
    the pipeline's ``Dict[int, List[str]]`` format.  Returns ``None`` on error.

    Extended output (rule-based mode):
      • Per-entity table showing both Cluster and Sub-cluster assignments.
      • Threshold analysis for every archetype (cluster) rule set.
      • Threshold analysis for every sub-cluster rule set within each archetype.

    Parameters
    ----------
    az : MultiDimensionalAnalyzer
        Fully loaded and normalised analyzer instance.
    rule_categories : dict
        Archetype definition dict (see RuleBasedClassifier for format).
    match_mode : str
        ``'strict'`` or ``'best'``.
    value_space : str
        ``'raw'`` or ``'normalized'``.
    out_dir : str
        Output directory for the exported CSV file.
    rule_subclusters : dict or None
        Optional sub-cluster rule definitions (same structure as in main.py).
        When provided, the extended output includes per-entity sub-cluster
        assignments and threshold analysis for every sub-cluster rule set.

    Returns
    -------
    int_clusters : dict  ``{cluster_id (int): [entity_name, ...]}``
        1-based integer clusters matching the pipeline format, or ``None`` on failure.
    id_to_name : dict ``{cluster_id (int): archetype_name}``
        Maps integer cluster IDs back to archetype name strings, or ``None`` on failure.
    """
    _banner("SECTION 13 — RULE-BASED ARCHETYPE CLASSIFICATION")
    print(_wrap(
        "This section classifies every entity into a named archetype (Cluster) using "
        "user-defined column-value range rules, rather than letting the clustering algorithm "
        "discover groupings statistically.  Each archetype has MUST and/or OPTIONAL rules "
        "that constrain which column values an entity must have to qualify.  Entities that "
        "satisfy no archetype's rules are placed in the designated fallback archetype "
        "(the one defined with an empty rule dict ``{}``)."
    ))
    if rule_subclusters:
        print(_wrap(
            "Sub-cluster rules are also defined: within each top-level archetype cluster, "
            "entities are further classified into named sub-clusters using a second round "
            "of rule-based classification."
        ))
    print(_wrap(
        f"  Match mode  : {match_mode.upper()}  "
        f"({'MUST rules gate assignment; OPTIONAL rules add score' if match_mode == 'strict' else 'All rules contribute to a 0-1 score; highest wins'})"
    ))
    print(_wrap(
        f"  Value space : {value_space}  "
        f"({'rules evaluated on original CSV values' if value_space == 'raw' else 'rules evaluated on normalised vectors'})"
    ))
    print()

    try:
        clf = RuleBasedClassifier(
            subcluster_rules=rule_categories,
            match_mode=match_mode,
            value_space=value_space,
        )
        report = clf.fit(az)
        clf.print_report(report)

        # Export CSV
        csv_path = clf.export_csv(report, 'rule_classification.csv', out_dir=out_dir)

        # Convert to pipeline-compatible int clusters
        int_clusters, id_to_name = clf.int_clusters_from_report(report)

        # ── Sub-cluster definitions overview ─────────────────────────────────
        if rule_subclusters:
            _sub_banner("13.E — Sub-Cluster Definitions Overview")
            print(_wrap(
                "The following are all named sub-cluster rule definitions, grouped by their "
                "parent top-level cluster.  Each sub-cluster lists its MUST and OPTIONAL "
                "range rules.  An empty rule dict marks the fallback catch-all sub-cluster."
            ))
            print()
            for cluster_name, sub_rules_for_cluster in rule_subclusters.items():
                if not sub_rules_for_cluster:
                    continue
                print(f"  {'─' * 80}")
                print(f"  Cluster: {cluster_name}")
                print(f"  {'─' * 80}")
                for sc_name, sc_rules in sub_rules_for_cluster.items():
                    if not sc_rules:
                        print(f"  {sc_name}  <- FALLBACK: (no rules -- catch-all)")
                    else:
                        print(f"  {sc_name}:")
                        for col, spec in sc_rules.items():
                            # Parse the rule spec to extract range and type
                            try:
                                if isinstance(spec, dict):
                                    rng   = spec['range']
                                    rtype = str(spec.get('type', 'MUST')).upper()
                                elif (isinstance(spec, (tuple, list)) and len(spec) == 2
                                      and isinstance(spec[0], str)):
                                    rtype = spec[0].upper()
                                    rng   = spec[1]
                                else:
                                    rng   = spec
                                    rtype = 'MUST'
                                lo, hi = float(rng[0]), float(rng[1])
                                print(f"    [{rtype:<8}] {col:<30} in [{lo:>10.3f}, {hi:>10.3f}]")
                            except Exception:
                                print(f"    [????????] {col:<30} (unparseable rule spec)")
                print()

        # Print a compact summary banner
        named_clusters = clf.clusters_from_report(report)
        _sub_banner("Rule Classification Summary — Named Clusters")
        total_classified = sum(len(m) for m in named_clusters.values())
        print(f"  {'Archetype':<26} {'Count':>7}  {'%':>7}  Members (first 8)")
        print(f"  {'─' * 26} {'─' * 7}  {'─' * 7}  {'─' * 50}")
        for arch_name, members in named_clusters.items():
            cnt     = len(members)
            pct     = (cnt / total_classified * 100) if total_classified else 0.0
            preview = ', '.join(sorted(members)[:8]) + (f" … +{cnt - 8} more" if cnt > 8 else "")
            fb_tag  = "  [fallback]" if arch_name in report['fallback_subclusters'] else ""
            print(f"  {arch_name:<26} {cnt:>7}  {pct:>6.1f}%  {preview}{fb_tag}")
        print(f"\n  ✓ Rule classification CSV → {csv_path}")
        print()

        # ── Run sub-cluster classification within each archetype ──────────────
        sub_assignments: Dict[str, str] = {}   # entity → sub-cluster name (all archetypes)
        sub_reports: Dict[str, Any] = {}        # archetype_name → sub-clf report

        if rule_subclusters:
            _sub_banner("13.A — Sub-Cluster Classification per Archetype")
            print(_wrap(
                "Within each top-level archetype cluster a second round of rule-based "
                "classification assigns each entity to a named sub-cluster.  The same "
                f"{match_mode.upper()} match mode and {value_space} value space apply."
            ))
            print()

            for arch_name, arch_members in named_clusters.items():
                sub_rules_for_arch = rule_subclusters.get(arch_name)
                if not sub_rules_for_arch or not arch_members:
                    # No sub-cluster rules defined for this archetype — skip
                    for m in arch_members:
                        sub_assignments[m] = "—"
                    continue

                try:
                    sub_clf = RuleBasedClassifier(
                        subcluster_rules=sub_rules_for_arch,
                        cluster_name=arch_name,
                        match_mode=match_mode,
                        value_space=value_space,
                    )

                    class _FilteredAZ:
                        def __init__(self, full_az, member_set):
                            self.headers         = full_az.headers
                            self.data            = {k: full_az.data[k]            for k in member_set if k in full_az.data}
                            self.normalized_data = {k: full_az.normalized_data[k] for k in member_set if k in full_az.normalized_data}

                    proxy      = _FilteredAZ(az, set(arch_members))
                    sub_report = sub_clf.fit(proxy)
                    sub_reports[arch_name] = sub_report

                    for entity, sc_name in sub_report['assignments'].items():
                        sub_assignments[entity] = sc_name

                    print(f"  Archetype '{arch_name}'  →  "
                          f"{len(sub_report['assignments'])} entities classified into "
                          f"{len(set(sub_report['assignments'].values()))} sub-clusters")
                    sub_named = sub_clf.clusters_from_report(sub_report)
                    for sc_name, sc_members in sub_named.items():
                        fb_tag = "  [fallback]" if sc_name in sub_report['fallback_subclusters'] else ""
                        print(f"    {sc_name:<28} {len(sc_members):>5} members{fb_tag}")
                    print()

                except Exception as sub_exc:
                    print(f"\n  ⚠ Sub-cluster classification failed for '{arch_name}': {sub_exc}")
                    import traceback
                    traceback.print_exc()
                    for m in arch_members:
                        sub_assignments[m] = "—"

        # ── Per-entity Cluster + Sub-cluster table ────────────────────────────
        _sub_banner("13.B — Per-Entity Cluster and Sub-Cluster Assignments")
        print(_wrap(
            "The table below lists every entity with its assigned top-level Cluster "
            "(archetype) and, where sub-cluster rules are defined, its Sub-Cluster."
        ))
        print()
        assignments_top = report['assignments']
        all_entities    = sorted(assignments_top.keys())

        has_sub = bool(rule_subclusters)
        col_w   = max((len(e) for e in all_entities), default=20)
        col_w   = max(col_w, 20)

        if has_sub:
            print(f"  {'Entity':<{col_w}} {'Cluster':<26} {'Sub-Cluster':<30} {'FB?':>5}")
            print(f"  {'─' * col_w} {'─' * 26} {'─' * 30} {'─' * 5}")
            for entity in all_entities:
                cluster_lbl = assignments_top.get(entity, "—")
                sub_lbl     = sub_assignments.get(entity, "—")
                fb_top      = "✓" if cluster_lbl in report['fallback_subclusters'] else ""
                print(f"  {entity:<{col_w}} {cluster_lbl:<26} {sub_lbl:<30} {fb_top:>5}")
        else:
            print(f"  {'Entity':<{col_w}} {'Cluster':<26} {'FB?':>5}")
            print(f"  {'─' * col_w} {'─' * 26} {'─' * 5}")
            for entity in all_entities:
                cluster_lbl = assignments_top.get(entity, "—")
                fb_top      = "✓" if cluster_lbl in report['fallback_subclusters'] else ""
                print(f"  {entity:<{col_w}} {cluster_lbl:<26} {fb_top:>5}")
        print()

        # ── Threshold analysis — top-level archetypes ─────────────────────────
        _sub_banner("13.C — Threshold Analysis — Top-Level Archetype Rules")
        print(_wrap(
            "For each archetype the table shows each rule column's defined threshold "
            "range (Lo / Hi) and the actual observed statistics (Min / Mean / Max) "
            "across the entities assigned to that archetype.  Pass / Fail counts show "
            "how many members satisfy the rule.  A large Fail count with a threshold "
            "range that misses the Mean suggests the threshold may need adjustment."
        ))
        print()

        for arch_name, arch_members in named_clusters.items():
            arch_rules = rule_categories.get(arch_name, {})
            fb_tag     = "  [fallback]" if arch_name in report['fallback_subclusters'] else ""
            print(f"  ══ Archetype '{arch_name}'{fb_tag}  "
                  f"({len(arch_members)} member{'s' if len(arch_members) != 1 else ''}) ══")
            if not arch_rules:
                print("  (no rules — catch-all / fallback archetype)\n")
                continue
            if not arch_members:
                print("  (no members assigned)\n")
                continue
            _print_threshold_analysis(
                arch_rules, arch_name, az, arch_members, value_space, indent="  "
            )

        # ── Threshold analysis — sub-cluster rules ────────────────────────────
        if rule_subclusters and sub_reports:
            _sub_banner("13.D — Threshold Analysis — Sub-Cluster Rules")
            print(_wrap(
                "For each defined sub-cluster within every archetype, the threshold "
                "analysis shows how the rule ranges compare to the actual values of the "
                "members assigned to that sub-cluster.  Columns are the same as 13.C."
            ))
            print()

            for arch_name, arch_members in named_clusters.items():
                sub_rules_for_arch = rule_subclusters.get(arch_name)
                if not sub_rules_for_arch:
                    continue

                sub_report = sub_reports.get(arch_name)
                if sub_report is None:
                    continue

                sub_clf_named = {}
                # Reconstruct named sub-clusters from report
                for entity, sc_name in sub_report['assignments'].items():
                    sub_clf_named.setdefault(sc_name, []).append(entity)

                print(f"  ══ Archetype '{arch_name}'  "
                      f"({len(arch_members)} member{'s' if len(arch_members) != 1 else ''}) ══")

                # Iterate in definition order
                for sc_name, sc_rules in sub_rules_for_arch.items():
                    sc_members = sorted(sub_clf_named.get(sc_name, []))
                    fb_tag     = ""
                    if sub_report and sc_name in sub_report.get('fallback_subclusters', []):
                        fb_tag = "  [fallback]"
                    print(f"\n  ── Sub-cluster '{sc_name}'{fb_tag}  "
                          f"({len(sc_members)} member{'s' if len(sc_members) != 1 else ''})")
                    if sc_members:
                        print(f"     Members: {', '.join(sc_members)}")
                    if not sc_rules:
                        print("     (no rules — catch-all sub-cluster)\n")
                        continue
                    if not sc_members:
                        print("     (no members assigned)\n")
                        continue
                    print()
                    _print_threshold_analysis(
                        sc_rules, sc_name, az, sc_members, value_space, indent="     "
                    )
                print()

        return int_clusters, id_to_name

    except Exception as exc:
        print(f"\n  ⚠ Rule-based classification failed: {exc}")
        import traceback
        traceback.print_exc()
        return None, None
