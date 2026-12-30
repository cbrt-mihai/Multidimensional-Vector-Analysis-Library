"""
RuleBasedClassifier.py
======================
Rule-based sub-cluster classifier for MultiDimensionalAnalyzer.

Assigns each entity to a named sub-cluster (e.g. "Tank", "Mage") within a
parent cluster, based on user-defined column-value range rules.  Per-entity
fit scores are computed against every sub-cluster for full transparency.

Supported match modes
---------------------
'strict'
    Every MUST rule in a sub-cluster must pass.  OPTIONAL rules contribute a
    bonus score but cannot block classification.  Entities that satisfy no
    sub-cluster's MUST rules fall into the user-defined fallback sub-cluster
    (the one with an empty rule dict ``{}``), or 'Unclassified' if none is
    defined.

'best'
    No hard gates.  Every rule contributes to a 0–1 score.  The sub-cluster
    with the highest score wins.  The fallback is used only when every
    non-fallback sub-cluster scores exactly 0.

Rule format
-----------
Each sub-cluster is defined as a dict of ``{column_name: rule_spec}`` where
rule_spec is one of:

  (min, max)
      Treated as a **MUST** rule in both modes: value must be in [min, max].

  {'range': (min, max)}
      Explicit MUST rule (identical to the tuple form).

  {'range': (min, max), 'type': 'MUST'}
      Explicit MUST rule.

  {'range': (min, max), 'type': 'OPTIONAL'}
      **OPTIONAL** rule.  In 'strict' mode a failed OPTIONAL rule does *not*
      block classification; in 'best' mode it is treated identically to a MUST
      rule (pure scoring, no gates).

An empty dict ``{}`` marks the fallback / catch-all sub-cluster.  At most one
fallback sub-cluster is allowed.  Any entity that matches no sub-cluster
(strict) or whose best non-fallback score is 0 (best) is placed in the
fallback.

Value space
-----------
  'raw'        — rules are evaluated against the original CSV values  (default)
  'normalized' — rules are evaluated against the normalized [0,1]/[-1,1] vectors

Scoring
-------
Score for one sub-cluster = (rules_passed) / (total_rules) in 'best' mode.
In 'strict' mode a weighted formula is used:
  must_score   = must_passed / must_total             (or 1.0 if no MUST rules)
  opt_score    = opt_passed  / opt_total              (or 1.0 if no OPTIONAL)
  final_score  = must_score x 0.70 + opt_score x 0.30 (or the non-zero component alone)

Usage
-----
::

    from RuleBasedClassifier import RuleBasedClassifier

    rules = {
        'Tank': {
            'HP':    (600, 9999),
            'Armor': {'range': (40, 9999), 'type': 'MUST'},
            'MP':    {'range': (0, 400),   'type': 'OPTIONAL'},
        },
        'Mage': {
            'HP': (0, 650),
            'MP': (350, 9999),
        },
        'Wildcard': {},  # catch-all fallback sub-cluster
    }

    clf = RuleBasedClassifier(
        rules,
        cluster_name='MagicCluster',
        match_mode='strict',
        value_space='raw',
    )
    report = clf.fit(analyzer)
    clf.print_report(report)
    clf.export_csv(report, 'classifications.csv', out_dir=out_dir)

    # Feed results into the pipeline as named sub-clusters
    named_subclusters = clf.clusters_from_report(report)   # {subcluster: [entity, ...]}
"""

from __future__ import annotations

import csv
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import config as _config


# ═══════════════════════════════════════════════════════════════════════════════
# INTERNAL HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _parse_rule_spec(spec: Any) -> Tuple[Tuple[float, float], str]:
    """
    Parse a single rule specification into ((min, max), rule_type).

    Accepts:
      (min, max)                                  -> MUST rule
      ('MUST',     (min, max))                    -> MUST rule (convenience)
      ('OPTIONAL', (min, max))                    -> OPTIONAL rule (convenience)
      {'range': (min, max)}                       -> MUST rule
      {'range': (min, max), 'type': 'MUST'}       -> MUST rule
      {'range': (min, max), 'type': 'OPTIONAL'}   -> OPTIONAL rule
    """
    if isinstance(spec, (tuple, list)) and len(spec) == 2:
        first = spec[0]
        if isinstance(first, str) and first.upper() in ('MUST', 'OPTIONAL'):
            rng = spec[1]
            return (float(rng[0]), float(rng[1])), first.upper()
        return (float(spec[0]), float(spec[1])), 'MUST'

    if isinstance(spec, dict):
        rng = spec.get('range')
        if rng is None:
            raise ValueError(f"Rule dict must contain a 'range' key: {spec!r}")
        rule_type = str(spec.get('type', 'MUST')).upper()
        if rule_type not in ('MUST', 'OPTIONAL'):
            raise ValueError(f"Rule 'type' must be 'MUST' or 'OPTIONAL', got {rule_type!r}")
        return (float(rng[0]), float(rng[1])), rule_type

    raise ValueError(
        f"Invalid rule spec {spec!r}. "
        f"Use (min, max), ('MUST'/'OPTIONAL', (min, max)), or "
        f"{{'range': (min, max), 'type': 'MUST'/'OPTIONAL'}}."
    )


# ═══════════════════════════════════════════════════════════════════════════════
# RULE-BASED CLASSIFIER
# ═══════════════════════════════════════════════════════════════════════════════

class RuleBasedClassifier:
    """
    Assigns each entity to a named sub-cluster within a parent cluster using
    user-defined column-value range rules.

    Parameters
    ----------
    subcluster_rules : dict
        Mapping of ``{subcluster_name: {column_name: rule_spec}}``.
        An empty dict ``{}`` as the value marks the fallback / catch-all
        sub-cluster.  At most one fallback sub-cluster is allowed.
    cluster_name : str, optional
        Name of the parent cluster that groups all sub-clusters defined here.
        Defaults to ``'Cluster'``.
    match_mode : str
        ``'strict'`` -- MUST rules gate assignment; OPTIONAL rules add score.
        ``'best'``   -- All rules purely contribute to a score; highest wins.
    value_space : str
        ``'raw'``        -- evaluate rules against original CSV values  (default).
        ``'normalized'`` -- evaluate rules against normalised feature vectors.
    fallback_label : str
        Sub-cluster name used when no sub-cluster matches AND no empty-rule
        sub-cluster is defined.  Defaults to ``'Unclassified'``.
    """

    # ── Construction ──────────────────────────────────────────────────────────

    def __init__(
        self,
        subcluster_rules: Dict[str, Dict[str, Any]],
        cluster_name: str = 'Cluster',
        match_mode: str = 'strict',
        value_space: str = 'raw',
        fallback_label: str = 'Unclassified',
    ) -> None:
        if match_mode not in ('strict', 'best'):
            raise ValueError(f"match_mode must be 'strict' or 'best', got {match_mode!r}")
        if value_space not in ('raw', 'normalized'):
            raise ValueError(f"value_space must be 'raw' or 'normalized', got {value_space!r}")

        self.cluster_name    = cluster_name
        self.match_mode      = match_mode
        self.value_space     = value_space
        self.fallback_label  = fallback_label

        # Parsed rules: {subcluster_name: {col_name: ((lo, hi), 'MUST'|'OPTIONAL')}}
        self._rules: Dict[str, Dict[str, Tuple[Tuple[float, float], str]]] = {}
        self._fallback_subclusters: List[str] = []
        self._subcluster_order: List[str] = list(subcluster_rules.keys())

        for sc, col_rules in subcluster_rules.items():
            if not col_rules:
                if self._fallback_subclusters:
                    raise ValueError(
                        f"Only one fallback (empty-rule) sub-cluster is allowed. "
                        f"Found both '{self._fallback_subclusters[0]}' and '{sc}'."
                    )
                self._fallback_subclusters.append(sc)
                self._rules[sc] = {}
                continue

            parsed: Dict[str, Tuple[Tuple[float, float], str]] = {}
            for col, spec in col_rules.items():
                rng, rtype = _parse_rule_spec(spec)
                parsed[col] = (rng, rtype)
            self._rules[sc] = parsed

    # ── Core fit / classify ───────────────────────────────────────────────────

    def fit(self, analyzer) -> Dict[str, Any]:
        """
        Classify all entities in *analyzer* according to the defined rules.

        Parameters
        ----------
        analyzer : MultiDimensionalAnalyzer
            A fully loaded (and optionally normalised) analyzer instance.

        Returns
        -------
        report : dict with keys:
            'assignments'          : {entity: subcluster_name}
            'scores'               : {entity: {subcluster: score [0,1]}}
            'must_pass'            : {entity: {subcluster: bool}}
            'details'              : {entity: {subcluster: {col: (val, (lo,hi), passed, type)}}}
            'match_mode'           : str
            'value_space'          : str
            'cluster_name'         : str  (parent cluster name)
            'subclusters'          : ordered list of sub-cluster names
            'fallback_subclusters' : list of fallback sub-cluster names
        """
        if self.value_space == 'normalized':
            if not analyzer.normalized_data:
                raise RuntimeError(
                    "Normalised data not available. "
                    "Call normalize_all_data() on the analyzer first, "
                    "or use value_space='raw'."
                )
            data = analyzer.normalized_data
        else:
            data = analyzer.data

        headers = analyzer.headers

        assignments: Dict[str, str]              = {}
        scores:      Dict[str, Dict[str, float]] = {}
        must_pass:   Dict[str, Dict[str, bool]]  = {}
        details:     Dict[str, Dict[str, Any]]   = {}

        for entity, vector in data.items():
            e_scores: Dict[str, float] = {}
            e_must:   Dict[str, bool]  = {}
            e_detail: Dict[str, Any]   = {}

            for sc in self._subcluster_order:
                col_rules = self._rules[sc]

                if not col_rules:
                    # Fallback sub-cluster: scores 0, used only if nothing else matches
                    e_scores[sc] = 0.0
                    e_must[sc]   = False
                    e_detail[sc] = {}
                    continue

                must_rules     = {c: r for c, (r, t) in col_rules.items() if t == 'MUST'}
                optional_rules = {c: r for c, (r, t) in col_rules.items() if t == 'OPTIONAL'}

                must_total     = len(must_rules)
                opt_total      = len(optional_rules)
                must_satisfied = 0
                opt_satisfied  = 0
                col_detail: Dict[str, Tuple] = {}

                for col, rng in must_rules.items():
                    if col in headers:
                        idx    = headers.index(col)
                        val    = float(vector[idx]) if idx < len(vector) else 0.0
                        passed = rng[0] <= val <= rng[1]
                        if passed:
                            must_satisfied += 1
                        col_detail[col] = (val, rng, passed, 'MUST')
                    else:
                        col_detail[col] = (None, rng, False, 'MUST')

                for col, rng in optional_rules.items():
                    if col in headers:
                        idx    = headers.index(col)
                        val    = float(vector[idx]) if idx < len(vector) else 0.0
                        passed = rng[0] <= val <= rng[1]
                        if passed:
                            opt_satisfied += 1
                        col_detail[col] = (val, rng, passed, 'OPTIONAL')
                    else:
                        col_detail[col] = (None, rng, False, 'OPTIONAL')

                all_must_pass = (must_satisfied == must_total) if must_total > 0 else True

                # ── Score calculation ────────────────────────────────────────
                if self.match_mode == 'best':
                    total_rules     = must_total + opt_total
                    total_satisfied = must_satisfied + opt_satisfied
                    score = total_satisfied / total_rules if total_rules > 0 else 0.0
                else:  # strict: weighted combination (MUST 70%, OPTIONAL 30%)
                    must_score = (must_satisfied / must_total) if must_total > 0 else 1.0
                    opt_score  = (opt_satisfied  / opt_total)  if opt_total  > 0 else 1.0
                    if must_total > 0 and opt_total > 0:
                        score = must_score * 0.70 + opt_score * 0.30
                    elif must_total > 0:
                        score = must_score
                    else:
                        score = opt_score

                e_scores[sc] = round(score, 6)
                e_must[sc]   = all_must_pass
                e_detail[sc] = col_detail

            # ── Assignment ───────────────────────────────────────────────────
            if self.match_mode == 'strict':
                candidates = [
                    (sc, e_scores[sc])
                    for sc in self._subcluster_order
                    if sc not in self._fallback_subclusters and e_must.get(sc, False)
                ]
                candidates.sort(key=lambda x: x[1], reverse=True)
                assigned = (
                    candidates[0][0] if candidates
                    else (self._fallback_subclusters[0] if self._fallback_subclusters
                          else self.fallback_label)
                )
            else:  # best
                non_fb = [
                    (sc, e_scores[sc])
                    for sc in self._subcluster_order
                    if sc not in self._fallback_subclusters
                ]
                non_fb.sort(key=lambda x: x[1], reverse=True)
                assigned = (
                    non_fb[0][0] if non_fb and non_fb[0][1] > 0.0
                    else (self._fallback_subclusters[0] if self._fallback_subclusters
                          else self.fallback_label)
                )

            assignments[entity] = assigned
            scores[entity]      = e_scores
            must_pass[entity]   = e_must
            details[entity]     = e_detail

        return {
            'assignments':          assignments,
            'scores':               scores,
            'must_pass':            must_pass,
            'details':              details,
            'match_mode':           self.match_mode,
            'value_space':          self.value_space,
            'cluster_name':         self.cluster_name,
            'subclusters':          self._subcluster_order,
            'fallback_subclusters': self._fallback_subclusters,
        }

    # ── Cluster / pipeline integration ───────────────────────────────────────

    def clusters_from_report(self, report: Dict[str, Any]) -> Dict[str, List[str]]:
        """
        Convert a classification report into ``{subcluster: [entity, ...]}``
        format, preserving the original sub-cluster definition order.
        Empty sub-clusters are omitted.
        """
        result: Dict[str, List[str]] = {sc: [] for sc in self._subcluster_order}
        for entity, sc in report['assignments'].items():
            result.setdefault(sc, []).append(entity)
        return {k: sorted(v) for k, v in result.items() if v}

    def int_clusters_from_report(
        self, report: Dict[str, Any]
    ) -> Tuple[Dict[int, List[str]], Dict[int, str]]:
        """
        Return ``(int_clusters, id_to_name)`` where int_clusters uses 1-based
        integer keys compatible with the pipeline's ``Dict[int, List[str]]``
        cluster format, and id_to_name maps those IDs back to sub-cluster names.
        """
        named   = self.clusters_from_report(report)
        ordered = [sc for sc in self._subcluster_order if sc in named]
        int_clusters = {i + 1: named[sc] for i, sc in enumerate(ordered)}
        id_to_name   = {i + 1: sc         for i, sc in enumerate(ordered)}
        return int_clusters, id_to_name

    # ── Report printing ───────────────────────────────────────────────────────

    def print_report(
        self,
        report: Dict[str, Any],
        top_n_borderline: Optional[int] = None,
        borderline_top_n_subclusters: Optional[int] = None,
    ) -> None:
        """
        Pretty-print the full classification report to stdout.

        Parameters
        ----------
        report : dict
            The report dict returned by :meth:`fit`.
        top_n_borderline : int, optional
            How many entities to show in section 6 (the borderline / overlap
            table).  Entities are ranked by the smallest gap between their
            best and 2nd-best sub-cluster scores.
            Defaults to ``config.REPORT_BORDERLINE_TOP_N``.
        borderline_top_n_subclusters : int, optional
            How many *extra* sub-cluster columns to show per row in section 6,
            beyond the assigned (best-scoring) sub-cluster.  For example, a
            value of 1 shows the assigned sub-cluster plus the 2nd-best;
            passing 2 would additionally show the 3rd-best.
            Defaults to ``config.REPORT_BORDERLINE_EXTRA_SUBCLUSTERS``.

        Sections
        --------
        1. Sub-cluster definitions (rule listing)
        2. Sub-cluster summary (member counts)
        3. Per-entity assignment table with scores for every sub-cluster
        4. Per-entity detailed rule-by-rule breakdown (assigned sub-cluster)
        5. All-entity vs all-sub-clusters score matrix
        6. Borderline / overlap entities (smallest gap between top-2 scores)
        7. Fallback entities and their closest non-fallback sub-cluster
        """
        if top_n_borderline is None:
            top_n_borderline = _config.REPORT_BORDERLINE_TOP_N
        if borderline_top_n_subclusters is None:
            borderline_top_n_subclusters = _config.REPORT_BORDERLINE_EXTRA_SUBCLUSTERS
        borderline_top_n_subclusters = max(1, borderline_top_n_subclusters)
        assignments          = report['assignments']
        scores               = report['scores']
        details              = report['details']
        subclusters          = report['subclusters']
        fallback_subclusters = report['fallback_subclusters']
        mode                 = report['match_mode']
        space                = report['value_space']
        cluster_name         = report['cluster_name']

        named_subclusters = self.clusters_from_report(report)
        score_scs         = [sc for sc in subclusters if sc not in fallback_subclusters]
        total             = len(assignments)

        def _B(t: str) -> None:
            print(f"\n{'=' * 80}\n  {t}\n{'=' * 80}")

        def _S(t: str) -> None:
            print(f"\n{'-' * 80}\n  {t}\n{'-' * 80}")

        _B(f"RULE-BASED CLUSTER REPORT  "
           f"[cluster={cluster_name}, mode={mode.upper()}, values={space}]")

        # ── 1. Cluster definitions ────────────────────────────────────────────
        _S("1. CLUSTER DEFINITIONS")
        for sc in subclusters:
            col_rules = self._rules[sc]
            fb_tag    = "  <- FALLBACK" if sc in fallback_subclusters else ""
            if not col_rules:
                print(f"  {sc}{fb_tag}: (no rules -- catch-all)")
            else:
                print(f"  {sc}{fb_tag}:")
                for col, (rng, rtype) in col_rules.items():
                    print(f"    [{rtype:<8}] {col:<30} in [{rng[0]:>10.3f}, {rng[1]:>10.3f}]")

        # ── 2. Cluster summary ───────────────────────────────────────────────
        _S("2. CLUSTER SUMMARY")
        print(f"  {'Cluster':<26} {'Count':>7} {'% Total':>9}  Members (first 6)")
        print(f"  {'-' * 26} {'-' * 7} {'-' * 9}  {'-' * 40}")
        _preview_n = _config.REPORT_SUMMARY_PREVIEW_N
        for sc in subclusters:
            members = named_subclusters.get(sc, [])
            cnt     = len(members)
            pct     = 100.0 * cnt / total if total else 0.0
            fb_tag  = " <- fallback" if sc in fallback_subclusters else ""
            preview = ', '.join(members[:_preview_n]) + (f" +{cnt - _preview_n} more" if cnt > _preview_n else "")
            print(f"  {sc:<26} {cnt:>7} {pct:>8.1f}%  {preview}{fb_tag}")
        fb_total = sum(1 for a in assignments.values() if a in fallback_subclusters)
        print(f"\n  Total entities      : {total}")
        print(f"  Fallback assignments: {fb_total}")

        # ── 3. Per-entity assignment table ────────────────────────────────────
        _S("3. PER-ENTITY ASSIGNMENT TABLE")
        ew3 = max((len(e) for e in assignments), default=20)
        ew3 = max(ew3, len("Entity"))
        sw3 = max((len(c) for c in score_scs), default=12) if score_scs else 12
        sw3 = max(sw3, len("Assigned Cluster"), 7)
        hdr = f"  {'Entity':<{ew3}} {'Assigned Cluster':<{sw3}}"
        for c in score_scs:
            hdr += f"  {c:>{max(len(c), 7)}}"
        print(hdr)
        print(f"  {'-' * ew3} {'-' * sw3}" + "".join(f"  {'-' * max(len(c), 7)}" for c in score_scs))
        for entity in sorted(assignments.keys()):
            sc      = assignments[entity]
            fb_mark = " *" if sc in fallback_subclusters else "  "
            row     = f"  {entity:<{ew3}} {sc:<{sw3}}{fb_mark}"
            for c in score_scs:
                s   = scores[entity].get(c, 0.0)
                cw  = max(len(c), 7)
                row += f"  {s:>{cw}.3f}"
            print(row)
        print(f"\n  * = placed in fallback / catch-all cluster")

        # ── 4. Per-entity detailed rule breakdown (assigned sub-cluster) ──────
        _S("4. DETAILED RULE BREAKDOWN (assigned sub-cluster, per entity)")
        print("  Shows how each entity matched the rules of its assigned sub-cluster.")
        print("  [+] = rule passed   [-] = rule failed   MUST = gates assignment (strict)\n")
        for entity in sorted(assignments.keys()):
            sc         = assignments[entity]
            col_rules  = self._rules.get(sc, {})
            sc_detail  = details[entity].get(sc, {})
            fb_tag     = "  [FALLBACK]" if sc in fallback_subclusters else ""
            score_val  = scores[entity].get(sc, 0.0)
            print(f"  {entity}")
            print(f"    Assigned sub-cluster: {sc}{fb_tag}  (score: {score_val:.3f})")
            if not col_rules:
                print("    (no rules -- catch-all)\n")
                continue
            for col, (rng, rtype) in col_rules.items():
                entry = sc_detail.get(col)
                if entry is None:
                    print(f"    ? [{rtype:<8}] {col:<30} -- column not found in data")
                    continue
                val, _, passed, _ = entry
                p_sym   = "[+]" if passed else "[-]"
                val_str = f"{val:>10.3f}" if val is not None else "     N/A  "
                print(f"    {p_sym} [{rtype:<8}] {col:<30} val={val_str}  "
                      f"range=[{rng[0]:>8.3f}, {rng[1]:>8.3f}]")
            print()

        # ── 5. All-entity vs all-sub-clusters score matrix ────────────────────
        _S("5. ALL-ENTITY x ALL-CLUSTER SCORE MATRIX")
        print("  Rows = entities (sorted), columns = non-fallback clusters.")
        print("  * marks the assigned cluster for each row.\n")
        ew5 = max((len(e) for e in assignments), default=20)
        ew5 = max(ew5, len("Entity"))
        aw5 = max((len(c) for c in score_scs), default=12) if score_scs else 12
        aw5 = max(aw5, len("Assigned"), 8)
        hdr5 = f"  {'Entity':<{ew5}} {'Assigned':<{aw5}}"
        for c in score_scs:
            hdr5 += f"  {c:>{max(len(c), 7)}}"
        print(hdr5)
        print(f"  {'-' * ew5} {'-' * aw5}" + "".join(f"  {'-' * max(len(c), 7)}" for c in score_scs))
        for entity in sorted(assignments.keys()):
            sc      = assignments[entity]
            fb_mark = " *" if sc in fallback_subclusters else "  "
            row5    = f"  {entity:<{ew5}} {sc:<{aw5}}{fb_mark}"
            for c in score_scs:
                s   = scores[entity].get(c, 0.0)
                cw5 = max(len(c), 7)
                mk  = "*" if c == sc else " "
                row5 += f"  {s:>{cw5 - 1}.3f}{mk}"
            print(row5)

        # ── 6. Borderline / overlap ───────────────────────────────────────────
        extra_label = (
            f"{borderline_top_n_subclusters} extra sub-cluster"
            + ("s" if borderline_top_n_subclusters != 1 else "")
        )
        _S(
            f"6. BORDERLINE & OVERLAP (top {top_n_borderline} entities, smallest score gap, "
            f"assigned + {extra_label})"
        )
        print(
            "  Entities closest to multiple sub-clusters -- "
            "smallest gap between assigned and 2nd-best."
        )

        # Build dynamic column headers: "Best" + up to borderline_top_n_subclusters extras
        _SC_COL_W = 22   # sub-cluster name column width
        _SC_VAL_W = 8    # score value column width
        _ENT_W    = 30
        _ASGN_W   = 22

        # Header row
        def _ordinal(n: int) -> str:
            """Return the ordinal string for integer n (e.g. 1->1st, 2->2nd, 11->11th)."""
            if 11 <= (n % 100) <= 13:
                suffix = "th"
            else:
                suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
            return f"{n}{suffix}"

        hdr6 = f"  {'Entity':<{_ENT_W}} {'Assigned':<{_ASGN_W}} {'Best Score':>{_SC_VAL_W}}"
        for rank in range(1, borderline_top_n_subclusters + 1):
            ordinal = _ordinal(rank + 1)
            hdr6 += f"  {f'{ordinal} Sub-Cluster':<{_SC_COL_W}} {f'{ordinal} Score':>{_SC_VAL_W}}"
        for rank in range(1, borderline_top_n_subclusters + 1):
            ordinal = _ordinal(rank + 1)
            hdr6 += f"  {f'Gap (vs {ordinal})':>{_SC_VAL_W}}"
        print(hdr6)

        sep6 = f"  {'-' * _ENT_W} {'-' * _ASGN_W} {'-' * _SC_VAL_W}"
        for _ in range(borderline_top_n_subclusters):
            sep6 += f"  {'-' * _SC_COL_W} {'-' * _SC_VAL_W}"
        for _ in range(borderline_top_n_subclusters):
            sep6 += f"  {'-' * _SC_VAL_W}"
        print(sep6)

        # Build rows: collect sorted sub-cluster scores per entity
        borderline_rows = []
        for entity in sorted(assignments.keys()):
            non_fb_scores = {c: scores[entity][c] for c in score_scs}
            if not non_fb_scores:
                continue
            sorted_sc = sorted(non_fb_scores.items(), key=lambda x: x[1], reverse=True)
            best_sc_name, best_sc_val = sorted_sc[0]
            # Collect the requested number of extra sub-clusters
            extras: List[Tuple[str, float]] = []
            for i in range(1, borderline_top_n_subclusters + 1):
                if i < len(sorted_sc):
                    extras.append(sorted_sc[i])
                else:
                    extras.append(('-', 0.0))
            # Gaps = best score minus each extra sub-cluster score individually
            gaps = [best_sc_val - sc_val for _, sc_val in extras]
            borderline_rows.append(
                (entity, assignments[entity], best_sc_val, extras, gaps)
            )

        # Sort by the smallest gap (assigned vs 2nd-best)
        borderline_rows.sort(key=lambda x: x[4][0] if x[4] else 0.0)
        for entity, assigned, best_val, extras, gaps in borderline_rows[:top_n_borderline]:
            fb_mark = " *" if assigned in fallback_subclusters else "  "
            row6 = (
                f"  {entity:<{_ENT_W}} {assigned:<{_ASGN_W}}{fb_mark} "
                f"{best_val:>{_SC_VAL_W}.3f}"
            )
            for sc_name, sc_val in extras:
                row6 += f"  {sc_name:<{_SC_COL_W}} {sc_val:>{_SC_VAL_W}.3f}"
            for gap_val in gaps:
                row6 += f"  {gap_val:>{_SC_VAL_W}.3f}"
            print(row6)

        # ── 7. Fallback entities ──────────────────────────────────────────────
        fb_entities = [
            (e, a) for e, a in assignments.items() if a in fallback_subclusters
        ]
        if fb_entities:
            _S(f"7. FALLBACK ENTITIES ({len(fb_entities)} entities matched no cluster)")
            print(f"  {'Entity':<30} {'Fallback Cluster':<22} "
                  f"{'Best Non-FB Cluster':<24} {'Score':>8}")
            print(f"  {'-' * 30} {'-' * 22} {'-' * 24} {'-' * 8}")
            for entity, assigned in sorted(fb_entities):
                non_fb_scores = {c: scores[entity].get(c, 0.0) for c in score_scs}
                best_non_fb   = max(non_fb_scores.items(), key=lambda x: x[1],
                                    default=('-', 0.0))
                print(f"  {entity:<30} {assigned:<22} {best_non_fb[0]:<24} "
                      f"{best_non_fb[1]:>8.3f}")

    # ── Export ────────────────────────────────────────────────────────────────

    def export_csv(
        self,
        report: Dict[str, Any],
        filename: str = 'rule_classification.csv',
        out_dir: str = '',
    ) -> str:
        """
        Export the classification report to a CSV file.

        Columns
        -------
        Entity, Assigned_Archetype, Is_Fallback,
        Score_<arch> for each non-fallback archetype,
        then Value_<col> and Pass_<col> for each unique rule column.
        """
        assignments          = report['assignments']
        scores               = report['scores']
        subclusters          = report['subclusters']
        fallback_subclusters = report['fallback_subclusters']
        details              = report['details']

        score_scs = [sc for sc in subclusters if sc not in fallback_subclusters]

        # Collect all unique rule columns in definition order
        all_rule_cols: List[str] = []
        seen_rc: set = set()
        for sc in subclusters:
            for col in self._rules.get(sc, {}):
                if col not in seen_rc:
                    seen_rc.add(col)
                    all_rule_cols.append(col)

        header_row = (
            ['Entity', 'Assigned_SubCluster', 'Is_Fallback']
            + [f'Score_{c}' for c in score_scs]
            + [f'Value_{c}' for c in all_rule_cols]
            + [f'Pass_{c}'  for c in all_rule_cols]
        )

        target_dir = out_dir or _config.OUTPUT_DIR
        os.makedirs(target_dir, exist_ok=True)
        filepath = os.path.join(target_dir, filename)

        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(header_row)
            for entity in sorted(assignments.keys()):
                sc     = assignments[entity]
                is_fb  = int(sc in fallback_subclusters)
                sc_row = [f"{scores[entity].get(c, 0.0):.6f}" for c in score_scs]

                col_vals: List[str] = []
                col_pass: List[str] = []
                for rc in all_rule_cols:
                    found = False
                    for s in subclusters:
                        entry = details[entity].get(s, {}).get(rc)
                        if entry is not None:
                            val, _, passed, _ = entry
                            col_vals.append('' if val is None else f'{val:.4f}')
                            col_pass.append(str(passed))
                            found = True
                            break
                    if not found:
                        col_vals.append('')
                        col_pass.append('')

                writer.writerow([entity, sc, is_fb] + sc_row + col_vals + col_pass)

        print(f"  Rule-classification CSV exported -> {filepath}")
        return filepath

    # ── Convenience properties ────────────────────────────────────────────────

    @property
    def subcluster_names(self) -> List[str]:
        """Return all sub-cluster names in definition order."""
        return list(self._subcluster_order)

    @property
    def archetype_names(self) -> List[str]:
        """Alias for :attr:`subcluster_names` for backwards compatibility."""
        return self.subcluster_names

    @property
    def fallback_name(self) -> Optional[str]:
        """Return the name of the fallback sub-cluster, or None."""
        return self._fallback_subclusters[0] if self._fallback_subclusters else None