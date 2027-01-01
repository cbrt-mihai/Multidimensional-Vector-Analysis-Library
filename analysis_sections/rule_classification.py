"""Section 13: rule-based classification and rule sub-clusters."""

from typing import Any, Dict, List, Optional, Tuple
from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer
from RuleBasedClassifier import RuleBasedClassifier
from helpers import _banner, _sub_banner, _wrap


def _make_path_slug(path_parts: List[str]) -> str:
    """
    Convert a list of ancestry names into a filesystem-safe slug.

    Each part has spaces replaced with hyphens; parts are joined with ``_``.
    Example: ['Marksman', 'Short Range'] → 'Marksman_Short-Range'
    """
    return "_".join(p.replace(" ", "-") for p in path_parts)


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
    remaining_rules:   Optional[List[Dict]] = None,
    parent_path:       str = "",
) -> Dict[int, Any]:
    """
    Build a subcluster_tree in the same format as ``az.cluster_with_subclusters()``
    but driven entirely by rule-based sub-cluster definitions.

    For each top-level rule cluster (identified by its integer id in
    ``rule_int_clusters``), if a matching sub-cluster rule dict is found in
    ``rule_subclusters`` (keyed by the cluster's name from ``rule_id_to_name``),
    a ``RuleBasedClassifier`` is run on the members of that cluster and the
    resulting sub-cluster assignments are stored as children in the tree.

    When ``remaining_rules`` is provided (a list of further sub-cluster dicts),
    the function recurses into each child node using the next level of rules,
    enabling arbitrarily deep rule-based hierarchies.

    Parameters
    ----------
    remaining_rules : list of dict, optional
        Additional levels of sub-cluster rules beyond ``rule_subclusters``.
        Each element is a dict keyed by parent cluster name, mapping to that
        parent's sub-cluster rule definitions.  The first element of the list
        is used as the sub-sub-cluster rules for the children produced by
        ``rule_subclusters``; subsequent elements are passed down recursively.
    parent_path : str, optional
        Filesystem-safe slug of the ancestor chain so far (e.g.
        ``"Marksman_Short-Range"``).  Used to build unique CSV filenames
        that encode the full rule path rather than just the leaf name.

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

                # Export per-cluster CSV — filename encodes the full ancestry path
                # so that same-named sub-clusters under different parents (e.g.
                # "Sturdy" under "Energy Melee" vs "Skirmisher") never collide.
                _slug = cluster_name.replace(" ", "-")
                _full_path_slug = f"{parent_path}_{_slug}" if parent_path else _slug
                csv_name = f"rule_subclassification_{_full_path_slug}.csv"
                clf.export_csv(report, csv_name, out_dir=out_dir)

                sub_int_clusters, sub_id_to_name = clf.int_clusters_from_report(report)

                _sub_banner(
                    f"Rule Sub-Classification — [{cid}] '{cluster_name}' "
                    f"({len(members)} members → {len(sub_int_clusters)} sub-clusters)"
                )
                clf.print_report(report)

                # Next level of rules (sub-sub-clusters), if any
                next_rules_dict: Optional[Dict[str, Dict]] = None
                deeper_rules: Optional[List[Dict]] = None
                if remaining_rules:
                    next_rules_dict = remaining_rules[0]
                    deeper_rules    = remaining_rules[1:] if len(remaining_rules) > 1 else None

                for sid in sorted(sub_int_clusters.keys()):
                    sub_members  = sub_int_clusters[sid]
                    sub_name     = sub_id_to_name.get(sid, f"Sub-cluster {sid}")

                    child_node: Dict[str, Any] = {
                        'name':        sub_name,
                        'members':     list(sub_members),
                        'subclusters': {},
                    }

                    # Recurse into the next rule level if one is defined for this sub-cluster
                    if next_rules_dict is not None:
                        # next_rules_dict is keyed by parent-cluster name; look up
                        # this sub-cluster's children using the sub-cluster name.
                        sub_sub_rules_for_name = next_rules_dict.get(cluster_name, {})
                        if isinstance(sub_sub_rules_for_name, dict) and sub_name in sub_sub_rules_for_name:
                            # sub_sub_rules_for_name[sub_name] is the dict of
                            # grandchild archetypes for this specific sub-cluster.
                            grandchild_rules = {sub_name: sub_sub_rules_for_name[sub_name]}
                        else:
                            grandchild_rules = None

                        if grandchild_rules and sub_members:
                            deeper_tree = _build_rule_subcluster_tree(
                                az=az,
                                rule_int_clusters={sid: sub_members},
                                rule_id_to_name={sid: sub_name},
                                rule_subclusters=grandchild_rules,
                                match_mode=match_mode,
                                value_space=value_space,
                                out_dir=out_dir,
                                remaining_rules=(
                                    [
                                        {
                                            sub_name: deeper_rules[0].get(cluster_name, {}).get(sub_name, {})
                                            for sub_name in grandchild_rules
                                        }
                                    ] + deeper_rules[1:]
                                    if deeper_rules
                                    else None
                                ),
                                parent_path=_full_path_slug,
                            )
                            child_node['subclusters'] = deeper_tree.get(sid, {}).get('subclusters', {})

                    node['subclusters'][sid] = child_node

            except Exception as exc:
                print(f"\n  ⚠ Rule sub-classification failed for '{cluster_name}': {exc}")
                import traceback
                traceback.print_exc()

        tree[cid] = node

    return tree


def _build_rule_subcluster_tree_from_chain(
    az:          'MultiDimensionalAnalyzer',
    rules_chain: List[Dict],
    match_mode:  str,
    value_space: str,
    out_dir:     str = "",
) -> Dict[int, Any]:
    """
    Entry-point for building the full subcluster_tree when an arbitrary-depth
    ``RULES`` list is supplied.

    Parameters
    ----------
    az          : fully loaded and normalised analyzer instance.
    rules_chain : list of rule dicts, e.g. ``[rule_clusters, rule_subclusters,
                  rule_subclusters2, …]``.  The first element classifies entities
                  into top-level clusters; each subsequent element provides the
                  sub-cluster rules for the previous level.
    match_mode  : ``'strict'`` or ``'best'``.
    value_space : ``'raw'`` or ``'normalized'``.
    out_dir     : output directory for per-cluster CSV exports.

    Returns
    -------
    tree : Dict[int, Any]
        Same structure as ``az.cluster_with_subclusters()``.
    """
    if not rules_chain:
        return {}

    top_rules = rules_chain[0]
    remaining = rules_chain[1:]

    clf = RuleBasedClassifier(
        subcluster_rules=top_rules,
        match_mode=match_mode,
        value_space=value_space,
    )
    report = clf.fit(az)
    int_clusters, id_to_name = clf.int_clusters_from_report(report)

    if not remaining:
        tree: Dict[int, Any] = {}
        for cid, members in int_clusters.items():
            tree[cid] = {'members': list(members), 'subclusters': {}}
        return tree

    sub_rules_dict = remaining[0]
    deeper_chain   = remaining[1:]

    return _build_rule_subcluster_tree(
        az=az,
        rule_int_clusters=int_clusters,
        rule_id_to_name=id_to_name,
        rule_subclusters=sub_rules_dict,
        match_mode=match_mode,
        value_space=value_space,
        out_dir=out_dir,
        remaining_rules=deeper_chain if deeper_chain else None,
        parent_path="",   # top-level cluster name will be appended inside the function
    )


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 13 — RULE-BASED CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════════════════

# ─── internal helpers for Section 13 extended output ────────────────────────

def _is_rule_spec(value: Any) -> bool:
    """
    Return True if *value* looks like a single rule spec (not a sub-cluster dict).

    A rule spec is one of:
      (min, max)                              — plain range tuple
      ('MUST'/'OPTIONAL', (min, max))         — typed tuple
      {'range': (min, max), ...}              — dict with 'range' key
    A sub-cluster dict maps string names → rule dicts (or further sub-cluster dicts).
    """
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return True   # (min, max) or ('MUST'/'OPTIONAL', (...))
    if isinstance(value, dict) and 'range' in value:
        return True   # explicit dict form
    return False


def _print_sc_rules_block(
    sc_rules: Dict[str, Any],
    indent:   str = "  ",
) -> None:
    """
    Recursively print a sub-cluster rule block.

    Handles two cases:
      - Flat rule dict  : ``{col_name: spec, ...}``
        Prints each column rule on one line, e.g. ``[MUST    ] HP  in [600, 999]``
      - Nested sub-cluster dict : ``{sc_name: {col: spec, ...}, ...}``
        Recurses for each sub-cluster, printing its name as a header first.
    """
    if not sc_rules:
        return

    # Determine whether the first value looks like a rule spec or a sub-cluster dict.
    first_val = next(iter(sc_rules.values()))
    if _is_rule_spec(first_val) or (isinstance(first_val, dict) and 'range' in first_val):
        # Flat rule dict — print each column rule directly.
        for col, spec in sc_rules.items():
            try:
                if isinstance(spec, dict) and 'range' in spec:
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
                print(f"{indent}  [{rtype:<8}] {col:<30} in [{lo:>10.3f}, {hi:>10.3f}]")
            except Exception:
                print(f"{indent}  [????????] {col:<30} (unparseable rule spec)")
    else:
        # Nested sub-cluster dict — each key is a sub-cluster name.
        for sub_name, sub_rules in sc_rules.items():
            if not sub_rules:
                print(f"{indent}  {sub_name}  <- FALLBACK: (no rules -- catch-all)")
            else:
                print(f"{indent}  {sub_name}:")
                _print_sc_rules_block(sub_rules, indent=indent + "  ")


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
    rules_chain:      Optional[List[Dict]]  = None,
) -> Tuple[Optional[Dict[int, List[str]]], Optional[Dict[int, str]]]:
    """
    Run rule-based archetype classification (Section 13).

    Instantiates a RuleBasedClassifier, runs it against *az*, prints the full
    report, exports a CSV, and returns integer-keyed clusters compatible with
    the pipeline's ``Dict[int, List[str]]`` format.  Returns ``(None, None)``
    on error.

    When ``rules_chain`` is supplied it takes full precedence: the first element
    is the top-level archetype dict and each subsequent element is a sub-level
    rule dict, enabling arbitrarily deep sub-sub-cluster hierarchies.  The
    output sections (13.A–E) are repeated for every depth present in the chain.

    Parameters
    ----------
    az : MultiDimensionalAnalyzer
    rule_categories : dict
        Top-level archetype dict.  Ignored when ``rules_chain`` is provided.
    match_mode : str
        ``'strict'`` or ``'best'``.
    value_space : str
        ``'raw'`` or ``'normalized'``.
    out_dir : str
    rule_subclusters : dict or None
        First sub-level dict.  Ignored when ``rules_chain`` is provided.
    rules_chain : list of dict or None
        Full ordered chain ``[top_level, sub_level, sub_sub_level, …]``.
        When supplied, overrides ``rule_categories`` and ``rule_subclusters``.

    Returns
    -------
    int_clusters : dict  ``{cluster_id (int): [entity_name, ...]}``
    id_to_name   : dict  ``{cluster_id (int): archetype_name}``
    """
    # ── Resolve effective top-level rules and sub-chain ───────────────────────
    if rules_chain:
        _top_rules   = rules_chain[0]
        _sub_chain   = rules_chain[1:]
    else:
        _top_rules   = rule_categories
        _sub_chain   = [rule_subclusters] if rule_subclusters else []

    _banner("SECTION 13 — RULE-BASED ARCHETYPE CLASSIFICATION")
    print(_wrap(
        "This section classifies every entity into a named archetype (Cluster) using "
        "user-defined column-value range rules, rather than letting the clustering algorithm "
        "discover groupings statistically.  Each archetype has MUST and/or OPTIONAL rules "
        "that constrain which column values an entity must have to qualify.  Entities that "
        "satisfy no archetype's rules are placed in the designated fallback archetype "
        "(the one defined with an empty rule dict ``{}``)."
    ))
    if _sub_chain:
        depth_word = "sub-level" if len(_sub_chain) == 1 else f"{len(_sub_chain)}-level sub-hierarchy"
        print(_wrap(
            f"Sub-cluster rules are also defined ({depth_word}): within each top-level "
            "archetype cluster, entities are further classified into named sub-clusters "
            "using additional rounds of rule-based classification."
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

    class _FilteredAZ:
        def __init__(self, full_az, member_set):
            self.headers         = full_az.headers
            self.data            = {k: full_az.data[k]            for k in member_set if k in full_az.data}
            self.normalized_data = {k: full_az.normalized_data[k] for k in member_set if k in full_az.normalized_data}

    try:
        # ── Top-level classification ──────────────────────────────────────────
        clf = RuleBasedClassifier(
            subcluster_rules=_top_rules,
            match_mode=match_mode,
            value_space=value_space,
        )
        report = clf.fit(az)
        clf.print_report(report)

        csv_path = clf.export_csv(report, 'rule_classification.csv', out_dir=out_dir)
        int_clusters, id_to_name = clf.int_clusters_from_report(report)
        named_clusters = clf.clusters_from_report(report)   # {arch_name: [members]}

        # ── Sub-cluster definitions overview (13.E) ───────────────────────────
        if _sub_chain:
            _sub_banner("13.E — Sub-Cluster Definitions Overview (all depths)")
            print(_wrap(
                "All named sub-cluster rule definitions at every depth, grouped by parent "
                "cluster.  An empty rule dict marks the fallback catch-all."
            ))
            print()
            for depth_idx, sub_rules_at_depth in enumerate(_sub_chain):
                if not sub_rules_at_depth:
                    continue
                depth_label = f"Depth {depth_idx + 1}"
                print(f"  {'═' * 80}")
                print(f"  {depth_label}")
                print(f"  {'═' * 80}")
                for cluster_idx, (cluster_name, sub_rules_for_cluster) in enumerate(sub_rules_at_depth.items(), start=1):
                    if not sub_rules_for_cluster:
                        continue
                    print(f"  {'─' * 80}")
                    parent_label = 'Archetype' if depth_idx == 0 else 'Sub-cluster'
                    print(f"  [{cluster_idx}] {parent_label}: {cluster_name}")
                    print(f"  {'─' * 80}")
                    for sc_idx, (sc_name, sc_rules) in enumerate(sub_rules_for_cluster.items(), start=1):
                        if not sc_rules:
                            print(f"  [{cluster_idx}.{sc_idx}] {sc_name}  <- FALLBACK: (no rules -- catch-all)")
                        else:
                            print(f"  [{cluster_idx}.{sc_idx}] {sc_name}:")
                            _print_sc_rules_block(sc_rules, indent="  ")
                print()

        # ── Summary banner ────────────────────────────────────────────────────
        _sub_banner("Rule Classification Summary — Named Clusters")
        total_classified = sum(len(m) for m in named_clusters.values())
        print(f"  {'ID':<6} {'Archetype':<26} {'Count':>7}  {'%':>7}  Members (first 8)")
        print(f"  {'─' * 6} {'─' * 26} {'─' * 7}  {'─' * 7}  {'─' * 50}")
        for arch_idx, (arch_name, members) in enumerate(named_clusters.items(), start=1):
            cnt     = len(members)
            pct     = (cnt / total_classified * 100) if total_classified else 0.0
            preview = ', '.join(sorted(members)[:8]) + (f" … +{cnt - 8} more" if cnt > 8 else "")
            fb_tag  = "  [fallback]" if arch_name in report['fallback_subclusters'] else ""
            id_str  = f"[{arch_idx}]"
            print(f"  {id_str:<6} {arch_name:<26} {cnt:>7}  {pct:>6.1f}%  {preview}{fb_tag}")
        print(f"\n  ✓ Rule classification CSV → {csv_path}")
        print()

        # ── Build name→id reverse maps at every depth ─────────────────────────
        # level_name_to_id[i] : {cluster_name: id_str}  at depth i
        # depth 0 = top level (int_clusters / id_to_name)
        level_name_to_id: List[Dict[str, str]] = []
        top_name_to_id: Dict[str, str] = {v: str(k) for k, v in id_to_name.items()}
        level_name_to_id.append(top_name_to_id)

        # ── Multi-level sub-classification (13.A) ────────────────────────────
        # level_named[i]       : {parent_name: {sc_name: [members]}}  at depth i+1
        # level_assignments[i] : {entity: sc_name}                    at depth i+1
        # level_reports[i]     : {parent_name: report}                at depth i+1
        level_named:       List[Dict[str, Any]]       = []
        level_assignments: List[Dict[str, str]]       = []
        level_reports:     List[Dict[str, Any]]       = []

        if _sub_chain:
            # current_named_map starts as {arch_name: [members]} (the top level)
            current_named_map: Dict[str, List[str]] = dict(named_clusters)
            # Maps each sub-cluster name to its grandparent (top-level archetype or
            # depth-(n-1) sub-cluster name) so deeper lookups can navigate nested rule dicts.
            # At depth 0: not needed (direct lookup in sub_rules_at_depth).
            # At depth 1+: child_to_grandparent[child_name] = parent_name
            child_to_grandparent: Dict[str, str] = {}

            # parent_path_map : map_key → human-readable display path string
            # e.g. "Marksman" at depth 0, "Marksman > Short Range" at depth 1.
            # Keyed the same way as current_named_map (plain str at depth 0,
            # (grandparent, sc_name) tuple at depth 1+).
            parent_path_map: Dict[Any, str] = {name: name for name in named_clusters}

            for depth_idx, sub_rules_at_depth in enumerate(_sub_chain):
                if not sub_rules_at_depth:
                    level_named.append({})
                    level_assignments.append({})
                    level_reports.append({})
                    break

                parent_label = "Archetype" if depth_idx == 0 else f"depth-{depth_idx} sub-cluster"
                _sub_banner(
                    f"13.A.{depth_idx + 1} — Sub-Cluster Classification "
                    f"(depth {depth_idx + 1}) per {parent_label}"
                )
                print(_wrap(
                    f"Within each {parent_label} a further round of rule-based "
                    f"classification assigns each entity to a named sub-cluster at "
                    f"depth {depth_idx + 1}.  The same {match_mode.upper()} match mode "
                    f"and {value_space} value space apply."
                ))
                print()

                named_at_depth:  Dict[str, Any] = {}   # {parent_name: {sc_name: [members]}}
                asgn_at_depth:   Dict[str, str]  = {}   # {entity: sc_name}
                reports_at_depth: Dict[str, Any] = {}   # {parent_name: report}

                next_parent_path_map: Dict[Any, str] = {}

                for map_key, parent_members in current_named_map.items():
                    # At depth 0 keys are plain archetype-name strings.
                    # At depth 1+ keys are (grandparent_name, sub_cluster_name) tuples
                    # so that identical sub-cluster names under different parents do not
                    # collide (e.g. "Sturdy" under "Energy Melee" vs "Skirmisher").
                    if depth_idx == 0:
                        parent_name   = map_key
                        sub_rules_for = sub_rules_at_depth.get(parent_name)
                    else:
                        grandparent, parent_name = map_key
                        sub_rules_for = sub_rules_at_depth.get(grandparent, {}).get(parent_name)

                    # Full display path for this parent, e.g. "Marksman > Short Range"
                    display_path = parent_path_map.get(map_key, parent_name)

                    if not sub_rules_for or not parent_members:
                        for m in parent_members:
                            asgn_at_depth[m] = "—"
                        continue

                    try:
                        sub_clf = RuleBasedClassifier(
                            subcluster_rules=sub_rules_for,
                            cluster_name=parent_name,
                            match_mode=match_mode,
                            value_space=value_space,
                        )
                        proxy      = _FilteredAZ(az, set(parent_members))
                        sub_report = sub_clf.fit(proxy)
                        reports_at_depth[parent_name] = sub_report

                        for entity, sc_name in sub_report['assignments'].items():
                            asgn_at_depth[entity] = sc_name

                        sub_named = sub_clf.clusters_from_report(sub_report)
                        named_at_depth[parent_name] = sub_named

                        # Export CSV with full-path slug so same-named sub-clusters
                        # under different parents produce distinct filenames.
                        _path_slug = _make_path_slug(display_path.split(" > "))
                        _csv_name  = f"rule_subclassification_{_path_slug}.csv"
                        sub_clf.export_csv(sub_report, _csv_name, out_dir=out_dir)

                        print(f"  '{display_path}'  →  "
                              f"{len(sub_report['assignments'])} entities → "
                              f"{len(set(sub_report['assignments'].values()))} sub-clusters")
                        for sc_idx, (sc_name, sc_members) in enumerate(sub_named.items(), start=1):
                            fb_tag = "  [fallback]" if sc_name in sub_report['fallback_subclusters'] else ""
                            id_tag = f"[{sc_idx}] "
                            print(f"    {id_tag}{sc_name:<28} {len(sc_members):>5} members{fb_tag}")
                        print()

                        # Record display paths for the children produced by this parent.
                        for sc_name in sub_named:
                            top_level_key = child_to_grandparent.get(map_key, map_key) if depth_idx > 0 else parent_name
                            child_composite = (top_level_key if depth_idx == 0 else grandparent, sc_name)
                            next_parent_path_map[child_composite] = f"{display_path} > {sc_name}"

                    except Exception as sub_exc:
                        print(f"\n  ⚠ Sub-classification (depth {depth_idx + 1}) failed "
                              f"for '{display_path}': {sub_exc}")
                        import traceback
                        traceback.print_exc()
                        for m in parent_members:
                            asgn_at_depth[m] = "—"

                level_named.append(named_at_depth)
                level_assignments.append(asgn_at_depth)
                level_reports.append(reports_at_depth)

                # Build name→id mapping for this depth, using parent IDs as prefixes.
                # level_name_to_id[0] = {arch_name: "N"} (already built above)
                # level_name_to_id[1] = {sc_name: "N.M"} for depth-1 sub-clusters
                # level_name_to_id[2] = {sc_name: "N.M.P"} for depth-2 sub-clusters, etc.
                # Because the same sub-cluster name can appear under multiple parents
                # (e.g. "Sturdy" under both "Energy Melee" and "Skirmisher"), we key
                # depth_name_to_id by (grandparent, sc_name) at depth ≥ 1 to avoid
                # collisions, and store the composite key so _id_label can resolve it.
                depth_name_to_id: Dict[Any, str] = {}
                parent_n2id = level_name_to_id[depth_idx]  # the previous level's id map
                for parent_name, sc_dict in named_at_depth.items():
                    parent_id = parent_n2id.get(parent_name, str(depth_idx))
                    for sc_idx, sc_name in enumerate(sc_dict.keys(), start=1):
                        # Store under composite key so ambiguous names resolve correctly.
                        depth_name_to_id[(parent_name, sc_name)] = f"{parent_id}.{sc_idx}"
                        # Also store under plain name as fallback for unambiguous cases.
                        depth_name_to_id.setdefault(sc_name, f"{parent_id}.{sc_idx}")
                level_name_to_id.append(depth_name_to_id)

                # Prepare current_named_map for the next depth.
                # Keys are (grandparent_name, sc_name) tuples so that sub-cluster
                # names that appear under multiple parents (e.g. "Sturdy" exists
                # under both "Energy Melee" and "Skirmisher") do not overwrite each
                # other.  The grandparent is the top-level archetype name so that
                # the lookup into rule_subclusters2[archetype][sub_cluster] works.
                next_map: Dict[Any, List[str]] = {}
                next_child_to_grandparent: Dict[Any, str] = {}
                for _p, sc_dict in named_at_depth.items():
                    for sc_n, sc_m in sc_dict.items():
                        if sc_m:
                            top_level_key = child_to_grandparent.get(_p, _p)
                            composite_key = (top_level_key, sc_n)
                            next_map[composite_key] = sc_m
                            next_child_to_grandparent[composite_key] = top_level_key
                child_to_grandparent = next_child_to_grandparent
                parent_path_map = next_parent_path_map
                current_named_map = next_map
                if not current_named_map:
                    break

        # ── Per-entity assignments table (13.B) ───────────────────────────────
        _sub_banner("13.B — Per-Entity Cluster and Sub-Cluster Assignments")
        print(_wrap(
            "Every entity with its top-level Cluster and all sub-cluster levels."
        ))
        print()
        assignments_top = report['assignments']
        all_entities    = sorted(assignments_top.keys())
        col_w = max((len(e) for e in all_entities), default=20)
        col_w = max(col_w, 20)

        def _id_label(name: str, n2id: Dict[str, str]) -> str:
            """Return '[ID] name' if an ID mapping exists, otherwise just 'name'."""
            id_s = n2id.get(name)
            return f"[{id_s}] {name}" if id_s else name

        SUPERSCRIPTS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")

        def sub_cluster_label(level):
            return str(level).translate(SUPERSCRIPTS) if level > 1 else ""

        n_sub_levels = len(level_assignments)
        if n_sub_levels > 0:
            sub_col_labels = []
            for i in range(n_sub_levels):
                if i == 0:
                    sub_col_labels.append("Sub-Cluster")
                else:
                    exponent = sub_cluster_label(i+1)
                    sub_col_labels.append(f"Sub{exponent}-Cluster")
            header_str = f"  {'Entity':<{col_w}} {'Cluster':<36}"
            for lbl in sub_col_labels:
                header_str += f" {lbl:<36}"
            header_str += f" {'FB?':>5}"
            sep_str = f"  {'─' * col_w} {'─' * 36}"
            for _ in sub_col_labels:
                sep_str += f" {'─' * 36}"
            sep_str += f" {'─' * 5}"
            print(header_str)
            print(sep_str)
            for entity in all_entities:
                cluster_raw = assignments_top.get(entity, "—")
                cluster_lbl = _id_label(cluster_raw, level_name_to_id[0]) if cluster_raw != "—" else "—"
                fb_top      = "✓" if cluster_raw in report['fallback_subclusters'] else ""
                row = f"  {entity:<{col_w}} {cluster_lbl:<36}"
                for depth_i, la in enumerate(level_assignments):
                    sc_raw = la.get(entity, "—")
                    n2id_d = level_name_to_id[depth_i + 1] if (depth_i + 1) < len(level_name_to_id) else {}
                    if sc_raw != "—":
                        # Try the composite key (grandparent, sc_name) first so that
                        # ambiguous sub-cluster names resolve to the right ID.
                        if depth_i > 0 and depth_i < len(level_assignments):
                            grandparent_sc = level_assignments[depth_i - 1].get(entity, "—") if depth_i > 0 else "—"
                        else:
                            grandparent_sc = assignments_top.get(entity, "—")
                        composite = (grandparent_sc, sc_raw)
                        if composite in n2id_d:
                            id_s   = n2id_d[composite]
                            sc_lbl = f"[{id_s}] {sc_raw}"
                        else:
                            sc_lbl = _id_label(sc_raw, n2id_d)
                    else:
                        sc_lbl = "—"
                    row += f" {sc_lbl:<36}"
                row += f" {fb_top:>5}"
                print(row)
        else:
            print(f"  {'Entity':<{col_w}} {'Cluster':<36} {'FB?':>5}")
            print(f"  {'─' * col_w} {'─' * 36} {'─' * 5}")
            for entity in all_entities:
                cluster_raw = assignments_top.get(entity, "—")
                cluster_lbl = _id_label(cluster_raw, level_name_to_id[0]) if cluster_raw != "—" else "—"
                fb_top      = "✓" if cluster_raw in report['fallback_subclusters'] else ""
                print(f"  {entity:<{col_w}} {cluster_lbl:<36} {fb_top:>5}")
        print()

        # ── Threshold analysis — top-level archetypes (13.C) ─────────────────
        _sub_banner("13.C — Threshold Analysis — Top-Level Archetype Rules")
        print(_wrap(
            "For each archetype the table shows each rule column's defined threshold "
            "range (Lo / Hi) and the actual observed statistics (Min / Mean / Max) "
            "across the entities assigned to that archetype.  Pass / Fail counts show "
            "how many members satisfy the rule."
        ))
        print()
        for arch_idx, (arch_name, arch_members) in enumerate(named_clusters.items(), start=1):
            arch_rules = _top_rules.get(arch_name, {})
            fb_tag     = "  [fallback]" if arch_name in report['fallback_subclusters'] else ""
            print(f"  ══ [{arch_idx}] Archetype '{arch_name}'{fb_tag}  "
                  f"({len(arch_members)} member{'s' if len(arch_members) != 1 else ''}) ══")
            if not arch_rules:
                print("  (no rules — catch-all / fallback archetype)\n")
                continue
            if not arch_members:
                print("  (no members assigned)\n")
                continue
            _print_threshold_analysis(arch_rules, arch_name, az, arch_members, value_space, indent="  ")

        # ── Threshold analysis — sub-cluster rules at every depth (13.D) ──────
        for depth_idx, sub_rules_at_depth in enumerate(_sub_chain):
            if not sub_rules_at_depth:
                continue

            reports_at_depth = level_reports[depth_idx] if depth_idx < len(level_reports) else {}
            named_at_depth   = level_named[depth_idx]   if depth_idx < len(level_named)   else {}

            if not reports_at_depth and not named_at_depth:
                continue

            _sub_banner(
                f"13.D.{depth_idx + 1} — Threshold Analysis — "
                f"Sub-Cluster Rules (depth {depth_idx + 1})"
            )
            print(_wrap(
                f"For each sub-cluster at depth {depth_idx + 1}, the threshold analysis "
                "shows how the rule ranges compare to the actual values of the members "
                "assigned to that sub-cluster.  Columns are the same as 13.C."
            ))
            print()

            # Determine which parent-level named map to iterate over
            # Also build a grandparent lookup for depth 1+ (same logic as in 13.A).
            _d_child_to_gp: Dict[str, str] = {}
            if depth_idx == 0:
                parent_named_iter = named_clusters          # {arch_name: [members]}
            else:
                # Flatten level_named[depth_idx - 1]: {parent: {sc: [m]}} → {sc: [m]}
                parent_named_iter = {}
                for _p, sc_dict in level_named[depth_idx - 1].items():
                    for sc_n, sc_m in sc_dict.items():
                        parent_named_iter[sc_n] = sc_m
                        # Walk up to find the top-level key the same way as 13.A
                        if depth_idx >= 2 and depth_idx - 1 < len(level_named):
                            prev_flat: Dict[str, str] = {}
                            for _pp, _scd in level_named[depth_idx - 2].items():
                                for _sn in _scd:
                                    prev_flat[_sn] = _pp
                            _d_child_to_gp[sc_n] = prev_flat.get(_p, _p)
                        else:
                            _d_child_to_gp[sc_n] = _p

            for parent_idx, (parent_name, parent_members) in enumerate(parent_named_iter.items(), start=1):
                if depth_idx == 0:
                    sub_rules_for = sub_rules_at_depth.get(parent_name)
                else:
                    grandparent = _d_child_to_gp.get(parent_name, parent_name)
                    sub_rules_for = sub_rules_at_depth.get(grandparent, {}).get(parent_name)
                if not sub_rules_for:
                    continue

                sub_named_here   = named_at_depth.get(parent_name, {})
                report_here      = reports_at_depth.get(parent_name)

                print(f"  ══ [{parent_idx}] '{parent_name}'  "
                      f"({len(parent_members)} member{'s' if len(parent_members) != 1 else ''}) ══")

                for sc_idx, (sc_name, sc_rules) in enumerate(sub_rules_for.items(), start=1):
                    sc_members = sorted(sub_named_here.get(sc_name, []))
                    fb_tag = ""
                    if report_here and sc_name in report_here.get('fallback_subclusters', []):
                        fb_tag = "  [fallback]"
                    print(f"\n  ── [{parent_idx}.{sc_idx}] Sub-cluster '{sc_name}'{fb_tag}  "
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
                    _print_threshold_analysis(sc_rules, sc_name, az, sc_members, value_space, indent="     ")
                print()

        return int_clusters, id_to_name

    except Exception as exc:
        print(f"\n  ⚠ Rule-based classification failed: {exc}")
        import traceback
        traceback.print_exc()
        return None, None
