"""Heatmaps 10a-10c: correlation, cluster membership, similarity."""

import matplotlib.pyplot as plt
import numpy as np
from typing import Tuple, List, Dict, Optional
from default_configuration_comprehensive import _CATEGORY_COLOR_PALETTE
from helpers import _save_fig


def _overview_heatmaps(az, clusters, out_dir, _datasets, cluster_name_map=None):
    # ── 10a. Feature Correlation Heatmap ──────────────────────────────────────
    print("\n  10a. Feature correlation heatmap …")
    vectors = np.array(list(az.data.values()))
    corr    = np.corrcoef(vectors.T)
    n_feat  = len(az.headers)

    fig, ax = plt.subplots(figsize=(max(10, n_feat * 0.6), max(8, n_feat * 0.5)))
    im = ax.imshow(corr, aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, label='Pearson r')
    ax.set_xticks(range(n_feat))
    ax.set_yticks(range(n_feat))
    ax.set_xticklabels(az.headers, rotation=45, ha='right', fontsize=7)
    ax.set_yticklabels(az.headers, fontsize=7)
    ax.set_title("Feature Correlation Heatmap", fontsize=14, pad=12)
    for r in range(n_feat):
        for c in range(n_feat):
            val   = corr[r, c]
            color = 'white' if abs(val) > 0.6 else 'black'
            ax.text(c, r, f"{val:.2f}", ha='center', va='center',
                    fontsize=5, color=color)
    plt.tight_layout()
    _save_fig("heatmap_feature_correlation.png", out_dir, subdir="heatmaps/correlation")

    # ── 10b. Cluster Membership Heatmap ───────────────────────────────────────
    print("\n  10b. Cluster membership heatmap …")
    entity_order: List[str] = []
    cluster_boundaries: List[Tuple[int, int, int]] = []
    for cid in sorted(clusters.keys()):
        start = len(entity_order)
        entity_order.extend(sorted(clusters[cid]))
        cluster_boundaries.append((start, len(entity_order), cid))

    norm_vecs = np.array([az.normalized_data[e] for e in entity_order])
    n_ent = len(entity_order)

    # Sizing: each entity gets ~0.22 inches of height; each feature ~0.55 inches
    # of width.  Clamp to sensible minimums so the image is never tiny.
    cell_h   = 0.22          # inches per entity row
    cell_w   = 0.55          # inches per feature column
    y_label_w = 2.0          # inches reserved for entity name labels on the left
    cbar_w    = 0.8          # inches reserved for the colour-bar on the right
    fig_h = max(8, n_ent * cell_h)
    fig_w = max(8, n_feat * cell_w + y_label_w + cbar_w)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(norm_vecs, aspect='auto', cmap='viridis',
                   interpolation='nearest', vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label='Normalised value [0,1]', fraction=0.03, pad=0.02)

    # X axis → features
    feat_fs = max(5, min(9, int(200 / max(n_feat, 1))))
    ax.set_xticks(range(n_feat))
    ax.set_xticklabels(az.headers, rotation=45, ha='right', fontsize=feat_fs)
    ax.xaxis.set_ticks_position('bottom')

    # Y axis → entities
    ent_fs = max(4, min(8, int(400 / max(n_ent, 1))))
    ax.set_yticks(range(n_ent))
    ax.set_yticklabels(entity_order, fontsize=ent_fs)

    # Cluster separator lines and inline labels (drawn in axes-fraction coords
    # so they never push the figure boundary out of shape)
    palette = _CATEGORY_COLOR_PALETTE
    _cname_map = cluster_name_map or {}
    for start, end, cid in cluster_boundaries:
        color = palette[(cid - 1) % len(palette)]
        if start > 0:
            ax.axhline(start - 0.5, color=color, linewidth=1.5, linestyle='--', alpha=0.8)
        mid_y = (start + end - 1) / 2.0
        clabel = _cname_map.get(cid, f"C{cid}")
        # Place cluster label just to the right of the last feature column
        ax.annotate(
            f" {clabel}",
            xy=(n_feat - 0.5, mid_y),
            xytext=(n_feat + 0.1, mid_y),
            fontsize=max(6, feat_fs),
            color=color,
            fontweight='bold',
            va='center',
            ha='left',
            annotation_clip=False,
        )

    ax.set_title("Cluster Membership Heatmap (entities × features, sorted by cluster)",
                 fontsize=11, pad=12)
    plt.tight_layout()
    plt.subplots_adjust(right=0.72)
    _save_fig("heatmap_cluster_membership.png", out_dir,
              subdir="heatmaps/cluster_membership")

    # ── 10b_raw. Raw-value Cluster Membership Heatmaps (one per dataset) ─────
    print("\n  10b_raw. Raw-value cluster membership heatmaps …")
    for ds_idx, ds in enumerate(_datasets):
        # Determine a filename suffix that identifies the dataset.
        # Use the index only when there are multiple datasets to avoid
        # cluttering single-dataset runs.
        ds_suffix = f"_ds{ds_idx}" if len(_datasets) > 1 else ""

        # Build entity ordering (use the same cluster order as above)
        raw_entity_order: List[str] = []
        raw_cluster_boundaries: List[Tuple[int, int, int]] = []
        for cid in sorted(clusters.keys()):
            start = len(raw_entity_order)
            raw_entity_order.extend(sorted(clusters[cid]))
            raw_cluster_boundaries.append((start, len(raw_entity_order), cid))

        # Only keep entities present in this dataset
        raw_entity_order = [e for e in raw_entity_order if e in ds.data]
        if not raw_entity_order:
            continue

        raw_vecs = np.array([ds.data[e] for e in raw_entity_order])
        n_raw_ent  = len(raw_entity_order)
        n_raw_feat = len(ds.headers)

        # Determine color-scale bounds from the actual data
        raw_vmin = float(np.min(raw_vecs))
        raw_vmax = float(np.max(raw_vecs))

        raw_fig_h = max(8, n_raw_ent * cell_h)
        raw_fig_w = max(8, n_raw_feat * cell_w + y_label_w + cbar_w)

        fig, ax = plt.subplots(figsize=(raw_fig_w, raw_fig_h))
        im = ax.imshow(raw_vecs, aspect='auto', cmap='viridis',
                       interpolation='nearest', vmin=raw_vmin, vmax=raw_vmax)
        plt.colorbar(im, ax=ax, label=f'Raw value [{raw_vmin:.0f},{raw_vmax:.0f}]',
                     fraction=0.03, pad=0.02)

        raw_feat_fs = max(5, min(9, int(200 / max(n_raw_feat, 1))))
        ax.set_xticks(range(n_raw_feat))
        ax.set_xticklabels(ds.headers, rotation=45, ha='right', fontsize=raw_feat_fs)
        ax.xaxis.set_ticks_position('bottom')

        raw_ent_fs = max(4, min(8, int(400 / max(n_raw_ent, 1))))
        ax.set_yticks(range(n_raw_ent))
        ax.set_yticklabels(raw_entity_order, fontsize=raw_ent_fs)

        palette = _CATEGORY_COLOR_PALETTE
        for start, end, cid in raw_cluster_boundaries:
            # Only annotate boundaries within the filtered entity list
            # (some entities may be absent in this dataset)
            color = palette[(cid - 1) % len(palette)]
            if start > 0:
                ax.axhline(start - 0.5, color=color, linewidth=1.5,
                           linestyle='--', alpha=0.8)
            mid_y = (start + end - 1) / 2.0
            raw_clabel = (_cname_map).get(cid, f"C{cid}")
            ax.annotate(
                f" {raw_clabel}",
                xy=(n_raw_feat - 0.5, mid_y),
                xytext=(n_raw_feat + 0.1, mid_y),
                fontsize=max(6, raw_feat_fs),
                color=color,
                fontweight='bold',
                va='center',
                ha='left',
                annotation_clip=False,
            )

        ax.set_title(
            "Cluster Membership Heatmap — Raw Values (entities × features, sorted by cluster)",
            fontsize=11, pad=12)
        plt.tight_layout()
        plt.subplots_adjust(right=0.72)
        _save_fig(f"heatmap_cluster_membership_raw{ds_suffix}.png", out_dir,
                  subdir="heatmaps/cluster_membership")


def _similarity_heatmap(az, out_dir, n_pairs, pinned_entities):
    # ── 10c. Pairwise Cosine Similarity Heatmap ───────────────────────────────
    print("\n  10c. Pairwise cosine similarity heatmap …")
    all_names        = sorted(az.normalized_data.keys())

    # Build the sample list: pinned first (validated), then random fill up to n_pairs
    if pinned_entities:
        # Keep only valid names (entities that actually exist in the dataset)
        pinned_valid = [e for e in pinned_entities if e in az.normalized_data]
        if len(pinned_valid) < len(pinned_entities):
            missing = [e for e in pinned_entities if e not in az.normalized_data]
            print(f"  ⚠ Heatmap: {len(missing)} pinned entity/entities not found and "
                  f"will be skipped: {', '.join(missing)}")
    else:
        pinned_valid = []

    if len(pinned_valid) >= n_pairs:
        # Pinned list already meets or exceeds n_pairs → use the first n_pairs pinned
        sample_names = pinned_valid[:n_pairs]
    elif len(all_names) <= n_pairs and not pinned_valid:
        # Entire dataset fits — use everything
        sample_names = all_names
    else:
        # Fill remaining slots with random entities not already in the pinned list
        remaining_pool = [n for n in all_names if n not in set(pinned_valid)]
        slots_needed   = n_pairs - len(pinned_valid)
        if slots_needed > 0 and remaining_pool:
            rng        = np.random.default_rng(seed=None)  # no fixed seed — varies each run
            fill_count = min(slots_needed, len(remaining_pool))
            fill_idx   = rng.choice(len(remaining_pool), size=fill_count, replace=False)
            random_fill = [remaining_pool[i] for i in sorted(fill_idx)]
        else:
            random_fill = []
        sample_names = pinned_valid + random_fill

    samp_vecs = np.array([az.normalized_data[n] for n in sample_names])
    norms_s   = np.linalg.norm(samp_vecs, axis=1, keepdims=True)
    norms_s   = np.where(norms_s == 0, 1e-10, norms_s)
    sim_mat   = (samp_vecs / norms_s) @ (samp_vecs / norms_s).T
    sim_mat   = np.clip(sim_mat, -1, 1)
    n_samp    = len(sample_names)
    fig_sz    = max(10, n_samp * 0.17)
    fig, ax   = plt.subplots(figsize=(fig_sz, fig_sz))
    im = ax.imshow(sim_mat, aspect='auto', cmap='plasma', vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, label='Cosine similarity')
    tick_fs = max(4, 7 - n_samp // 15)
    ax.set_xticks(range(n_samp))
    ax.set_yticks(range(n_samp))
    ax.set_xticklabels(sample_names, rotation=90, fontsize=tick_fs)
    ax.set_yticklabels(sample_names, fontsize=tick_fs)
    title_suf = f"(random sample of {n_samp})" if n_samp < len(all_names) else ""
    ax.set_title(f"Pairwise Cosine Similarity Heatmap {title_suf}", fontsize=11, pad=12)
    plt.tight_layout()
    _save_fig("heatmap_pairwise_similarity.png", out_dir, subdir="heatmaps/similarity")


# ═══════════════════════════════════════════════════════════════════════════════
# SUB-CLUSTER MEMBERSHIP HEATMAPS
# ═══════════════════════════════════════════════════════════════════════════════

def _build_subcluster_flat_order(
    subcluster_tree: Dict,
    clusters: Dict,
    cluster_name_map: Optional[Dict] = None,
) -> Tuple[List[str], List[Tuple[int, int, str]]]:
    """
    Flatten the subcluster_tree into a linear entity order and boundary list.

    Returns
    -------
    entity_order : list of str
        All entities sorted first by cluster, then by sub-cluster (recursively).
    boundaries : list of (start_row, end_row, label)
        Each entry marks the row span belonging to one sub-cluster leaf group,
        with a human-readable *label* (e.g. ``"ClusterName › SubClusterName"``).
    """
    entity_order: List[str] = []
    boundaries: List[Tuple[int, int, str]] = []
    _cname_map = cluster_name_map or {}

    def _walk(node: Dict, label_prefix: str, depth: int) -> None:
        subclusters = node.get("subclusters", {})
        if not subclusters:
            # Leaf node — add its members
            members = sorted(node.get("members", []))
            start = len(entity_order)
            entity_order.extend(members)
            end = len(entity_order)
            if start < end:
                boundaries.append((start, end, label_prefix))
            return
        for sid in sorted(subclusters.keys()):
            child = subclusters[sid]
            child_name = child.get("name") or f"SC{sid}"
            _walk(child, f"{label_prefix} › {child_name}", depth + 1)

    for cid in sorted(subcluster_tree.keys()):
        node = subcluster_tree[cid]
        # Prefer cluster_name_map (rule-based names), then node's stored name, then C{cid}
        cluster_label = _cname_map.get(cid) or node.get("name") or f"C{cid}"
        _walk(node, cluster_label, 0)

    return entity_order, boundaries


def _subcluster_membership_heatmap(
    az,
    subcluster_tree: Optional[Dict],
    out_dir: str,
    clusters: Optional[Dict] = None,
    cluster_name_map: Optional[Dict] = None,
) -> None:
    """
    Generate heatmaps sorted by sub-cluster (and optionally cluster+sub-cluster).

    Two variants are produced:

    * **sub-clusters only** — entities are ordered by their deepest sub-cluster
      leaf, with boundary lines and labels showing each sub-cluster group.
      Saved to ``heatmaps/subcluster_membership/``.

    * **clusters + sub-clusters** — same ordering but with an additional set of
      thicker boundary lines that mark the top-level cluster boundaries on top of
      the sub-cluster separators.
      Saved to ``heatmaps/subcluster_membership/``.

    Both normalized and raw-value variants are generated.

    Parameters
    ----------
    az              : MultiDimensionalAnalyzer (normalized data used).
    subcluster_tree : nested sub-cluster dict from ``cluster_with_subclusters()``
                      or ``_build_rule_subcluster_tree()``.  When ``None`` the
                      function prints a notice and returns immediately.
    out_dir         : root output directory.
    clusters        : top-level cluster dict ``{cid: [members]}``.  Used only
                      to draw the thick cluster-boundary lines in the
                      "clusters + sub-clusters" variant.  May be ``None`` when
                      the sub-cluster tree itself encodes the grouping.
    """
    if not subcluster_tree:
        print("\n  10b-sc. Sub-cluster heatmaps skipped (no sub-cluster tree available).")
        return

    print("\n  10b-sc. Sub-cluster membership heatmaps …")

    # ── Build flattened ordering from the sub-cluster tree ────────────────────
    entity_order, sc_boundaries = _build_subcluster_flat_order(
        subcluster_tree, clusters or {}, cluster_name_map=cluster_name_map)
    if not entity_order:
        print("  ⚠ Sub-cluster heatmap: no entities found in sub-cluster tree.")
        return

    # Filter to entities present in the analyzer
    entity_order = [e for e in entity_order if e in az.normalized_data]
    if not entity_order:
        print("  ⚠ Sub-cluster heatmap: none of the entities are in normalized_data.")
        return

    n_ent  = len(entity_order)
    n_feat = len(az.headers)
    norm_vecs = np.array([az.normalized_data[e] for e in entity_order])

    # ── Determine top-level cluster boundaries (for combined variant) ─────────
    # Build a lookup: entity → cluster id
    entity_to_cid: Dict[str, int] = {}
    if clusters:
        for cid, members in clusters.items():
            for m in members:
                entity_to_cid[m] = cid

    cluster_boundary_rows: List[int] = []   # row indices where cluster changes
    if entity_to_cid:
        prev_cid = entity_to_cid.get(entity_order[0])
        for row_i, ename in enumerate(entity_order[1:], start=1):
            cur_cid = entity_to_cid.get(ename)
            if cur_cid != prev_cid:
                cluster_boundary_rows.append(row_i)
                prev_cid = cur_cid

    # ── Shared sizing ─────────────────────────────────────────────────────────
    cell_h    = 0.22
    cell_w    = 0.55
    y_label_w = 2.0
    cbar_w    = 0.8
    fig_h = max(8, n_ent * cell_h)
    fig_w = max(8, n_feat * cell_w + y_label_w + cbar_w)

    palette = _CATEGORY_COLOR_PALETTE

    def _draw_base(ax, vecs, vmin, vmax, cmap_name, label):
        im = ax.imshow(vecs, aspect='auto', cmap=cmap_name,
                       interpolation='nearest', vmin=vmin, vmax=vmax)
        plt.colorbar(im, ax=ax, label=label, fraction=0.03, pad=0.02)
        feat_fs = max(5, min(9, int(200 / max(n_feat, 1))))
        ax.set_xticks(range(n_feat))
        ax.set_xticklabels(az.headers, rotation=45, ha='right', fontsize=feat_fs)
        ax.xaxis.set_ticks_position('bottom')
        ent_fs = max(4, min(8, int(400 / max(n_ent, 1))))
        ax.set_yticks(range(n_ent))
        ax.set_yticklabels(entity_order, fontsize=ent_fs)
        return feat_fs

    # ── Variant A: sub-clusters only ──────────────────────────────────────────
    for variant in ('subcluster_only', 'cluster_and_subcluster'):
        for data_mode in ('normalized', 'raw'):
            if data_mode == 'normalized':
                vecs   = norm_vecs
                vmin, vmax = 0.0, 1.0
                cmap_n = 'viridis'
                bar_lbl = 'Normalised value [0,1]'
            else:
                raw_vecs = np.array([az.data[e] for e in entity_order if e in az.data])
                if len(raw_vecs) == 0:
                    continue
                # Re-filter entity_order to only entities present in raw data
                raw_entity_order = [e for e in entity_order if e in az.data]
                raw_vecs = np.array([az.data[e] for e in raw_entity_order])
                vecs   = raw_vecs
                vmin   = float(np.min(vecs))
                vmax   = float(np.max(vecs))
                cmap_n = 'viridis'
                bar_lbl = f'Raw value [{vmin:.0f},{vmax:.0f}]'
                # Recalculate sc_boundaries for raw (same order, but entity_order may differ)
                # We use the same boundaries since ordering is derived from the tree

            fig, ax = plt.subplots(figsize=(fig_w, fig_h))
            feat_fs = _draw_base(ax, vecs, vmin, vmax, cmap_n, bar_lbl)

            # Draw sub-cluster boundary lines
            sc_color_idx = 0
            for start, end, label in sc_boundaries:
                color = palette[sc_color_idx % len(palette)]
                sc_color_idx += 1
                if start > 0:
                    ax.axhline(start - 0.5, color=color, linewidth=1.0,
                               linestyle=':', alpha=0.75)
                mid_y = (start + end - 1) / 2.0
                ax.annotate(
                    f" {label}",
                    xy=(n_feat - 0.5, mid_y),
                    xytext=(n_feat + 0.1, mid_y),
                    fontsize=max(5, feat_fs - 1),
                    color=color,
                    fontweight='normal',
                    va='center',
                    ha='left',
                    annotation_clip=False,
                )

            if variant == 'cluster_and_subcluster':
                # Overlay thicker cluster boundary lines
                for row_i in cluster_boundary_rows:
                    ax.axhline(row_i - 0.5, color='white', linewidth=2.5,
                               linestyle='-', alpha=0.9)
                    ax.axhline(row_i - 0.5, color='black', linewidth=1.5,
                               linestyle='--', alpha=0.7)

            suffix_raw  = "_raw" if data_mode == 'raw' else ""
            if variant == 'subcluster_only':
                title_str = "Sub-Cluster Membership Heatmap (entities × features, sorted by sub-cluster)"
                fname = f"heatmap_subcluster_membership{suffix_raw}.png"
            else:
                title_str = "Cluster + Sub-Cluster Membership Heatmap (entities × features)"
                fname = f"heatmap_cluster_subcluster_membership{suffix_raw}.png"

            ax.set_title(title_str, fontsize=11, pad=12)
            plt.tight_layout()
            plt.subplots_adjust(right=0.55)
            _save_fig(fname, out_dir, subdir="heatmaps/subcluster_membership")
