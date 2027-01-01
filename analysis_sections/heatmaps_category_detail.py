"""Heatmaps 10e-i and 10e-ii: per-category correlation and full-cluster membership.

Directory layout
----------------
  heatmaps/
    category/
      heatmap_<cat>_feature_correlation.png
      heatmap_<cat>_cluster_membership.png
      heatmap_<cat>_cluster_membership_raw[_dsN].png
"""

import matplotlib.pyplot as plt
import numpy as np
from typing import Tuple, List
from default_configuration_comprehensive import _CATEGORY_COLOR_PALETTE
from helpers import _save_fig

_SUBDIR_CATEGORY = "heatmaps/category"


def _category_detail_heatmaps(az, clusters, out_dir, _datasets, cluster_name_map=None):
    # ── 10e. Per-category heatmaps ────────────────────────────────────────────
    if az.has_categories:
        for cat in az.category_definitions.keys():
            cat_norm_data = az.category_normalized_data.get(cat, {})
            if not cat_norm_data:
                continue

            safe_cat = cat.replace(' ', '_')

            # ── 10e-i. Category feature correlation heatmap ───────────────────
            print(f"\n  10e-i. [{cat}] Feature correlation heatmap …")
            cat_raw_data = az.category_data.get(cat, {})
            if cat_raw_data:
                cat_names_list = list(cat_raw_data.keys())
                cat_vectors_raw = np.array([cat_raw_data[n] for n in cat_names_list])
                if cat_vectors_raw.shape[1] > 1:
                    cat_corr = np.corrcoef(cat_vectors_raw.T)
                    # Derive feature headers for this category
                    from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer as _MDA
                    cat_indices = az._resolve_category_indices(az.category_definitions[cat])
                    cat_feat_headers = [az.headers[i] for i in cat_indices if i < len(az.headers)]
                    n_cf = len(cat_feat_headers)
                    fig, ax = plt.subplots(figsize=(max(6, n_cf * 0.7), max(5, n_cf * 0.6)))
                    im = ax.imshow(cat_corr, aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1)
                    plt.colorbar(im, ax=ax, label='Pearson r')
                    ax.set_xticks(range(n_cf))
                    ax.set_yticks(range(n_cf))
                    ax.set_xticklabels(cat_feat_headers, rotation=45, ha='right', fontsize=7)
                    ax.set_yticklabels(cat_feat_headers, fontsize=7)
                    ax.set_title(f"[{cat}] Feature Correlation Heatmap", fontsize=12, pad=10)
                    for r in range(n_cf):
                        for c in range(n_cf):
                            val = cat_corr[r, c]
                            color = 'white' if abs(val) > 0.6 else 'black'
                            ax.text(c, r, f"{val:.2f}", ha='center', va='center',
                                    fontsize=5, color=color)
                    plt.tight_layout()
                    _save_fig(f"heatmap_{safe_cat}_feature_correlation.png", out_dir,
                              subdir="heatmaps/correlation")

            # ── 10e-ii. Category cluster membership heatmap ───────────────────
            print(f"\n  10e-ii. [{cat}] Cluster membership heatmap …")
            cat_entity_order: List[str] = []
            cat_cluster_boundaries: List[Tuple[int, int, int]] = []
            for cid in sorted(clusters.keys()):
                start = len(cat_entity_order)
                cat_entity_order.extend(sorted(clusters[cid]))
                cat_cluster_boundaries.append((start, len(cat_entity_order), cid))

            # Build matrix using category normalised vectors
            cat_norm_vecs = np.array([
                cat_norm_data.get(e, [0.0] * len(list(cat_norm_data.values())[0]))
                for e in cat_entity_order
            ])
            n_cat_ent = len(cat_entity_order)
            n_cat_feat = cat_norm_vecs.shape[1] if cat_norm_vecs.ndim == 2 else 1

            cat_cell_h = 0.22
            cat_cell_w = 0.55
            cat_y_label_w = 2.0
            cat_cbar_w = 0.8
            cat_fig_h = max(8, n_cat_ent * cat_cell_h)
            cat_fig_w = max(6, n_cat_feat * cat_cell_w + cat_y_label_w + cat_cbar_w)

            fig, ax = plt.subplots(figsize=(cat_fig_w, cat_fig_h))
            im = ax.imshow(cat_norm_vecs, aspect='auto', cmap='viridis',
                           interpolation='nearest', vmin=0, vmax=1)
            plt.colorbar(im, ax=ax, label='Normalised value [0,1]', fraction=0.03, pad=0.02)

            cat_feat_fs = max(5, min(9, int(200 / max(n_cat_feat, 1))))
            cat_indices_for_header = az._resolve_category_indices(az.category_definitions[cat])
            cat_feat_labels = [az.headers[i] for i in cat_indices_for_header if i < len(az.headers)]
            ax.set_xticks(range(n_cat_feat))
            ax.set_xticklabels(cat_feat_labels[:n_cat_feat], rotation=45, ha='right',
                               fontsize=cat_feat_fs)
            ax.xaxis.set_ticks_position('bottom')

            cat_ent_fs = max(4, min(8, int(400 / max(n_cat_ent, 1))))
            ax.set_yticks(range(n_cat_ent))
            ax.set_yticklabels(cat_entity_order, fontsize=cat_ent_fs)

            _cname_map = cluster_name_map or {}
            palette = _CATEGORY_COLOR_PALETTE
            for start, end, cid in cat_cluster_boundaries:
                color = palette[(cid - 1) % len(palette)]
                if start > 0:
                    ax.axhline(start - 0.5, color=color, linewidth=1.5,
                               linestyle='--', alpha=0.8)
                mid_y = (start + end - 1) / 2.0
                clabel = _cname_map.get(cid, f"C{cid}")
                ax.annotate(
                    f" {clabel}",
                    xy=(n_cat_feat - 0.5, mid_y),
                    xytext=(n_cat_feat + 0.1, mid_y),
                    fontsize=max(6, cat_feat_fs),
                    color=color,
                    fontweight='bold',
                    va='center',
                    ha='left',
                    annotation_clip=False,
                )

            ax.set_title(
                f"[{cat}] Cluster Membership Heatmap (entities × category features, sorted by cluster)",
                fontsize=10, pad=12)
            plt.tight_layout()
            plt.subplots_adjust(right=0.72)
            _save_fig(f"heatmap_{safe_cat}_cluster_membership.png", out_dir,
                      subdir="heatmaps/cluster_membership")

            # ── 10e-ii-raw. Same plot using raw (un-normalised) values ────────
            print(f"\n  10e-ii-raw. [{cat}] Raw cluster membership heatmap …")
            for ds_idx, ds in enumerate(_datasets):
                ds_suffix = f"_ds{ds_idx}" if len(_datasets) > 1 else ""
                cat_raw_ds = ds.category_data.get(cat, {})
                if not cat_raw_ds:
                    continue
                raw_cat_norm_vecs = np.array([
                    cat_raw_ds.get(e, [0.0] * len(list(cat_raw_ds.values())[0]))
                    for e in cat_entity_order
                ])
                n_raw_cat_ent  = raw_cat_norm_vecs.shape[0]
                n_raw_cat_feat = raw_cat_norm_vecs.shape[1] if raw_cat_norm_vecs.ndim == 2 else 1
                rv_min = float(np.min(raw_cat_norm_vecs))
                rv_max = float(np.max(raw_cat_norm_vecs))

                cat_cell_h_r = 0.22
                cat_cell_w_r = 0.55
                cat_y_label_w_r = 2.0
                cat_cbar_w_r = 0.8
                cat_fig_h_r = max(8, n_raw_cat_ent * cat_cell_h_r)
                cat_fig_w_r = max(6, n_raw_cat_feat * cat_cell_w_r + cat_y_label_w_r + cat_cbar_w_r)

                fig, ax = plt.subplots(figsize=(cat_fig_w_r, cat_fig_h_r))
                im = ax.imshow(raw_cat_norm_vecs, aspect='auto', cmap='viridis',
                               interpolation='nearest', vmin=rv_min, vmax=rv_max)
                plt.colorbar(im, ax=ax,
                             label=f'Raw value [{rv_min:.0f},{rv_max:.0f}]',
                             fraction=0.03, pad=0.02)

                raw_cat_feat_fs_r = max(5, min(9, int(200 / max(n_raw_cat_feat, 1))))
                cat_indices_raw_r = ds._resolve_category_indices(ds.category_definitions[cat])
                cat_feat_labels_r = [ds.headers[i] for i in cat_indices_raw_r if i < len(ds.headers)]
                ax.set_xticks(range(n_raw_cat_feat))
                ax.set_xticklabels(cat_feat_labels_r[:n_raw_cat_feat], rotation=45, ha='right',
                                   fontsize=raw_cat_feat_fs_r)
                ax.xaxis.set_ticks_position('bottom')

                raw_cat_ent_fs_r = max(4, min(8, int(400 / max(n_raw_cat_ent, 1))))
                ax.set_yticks(range(n_raw_cat_ent))
                ax.set_yticklabels(cat_entity_order, fontsize=raw_cat_ent_fs_r)

                palette = _CATEGORY_COLOR_PALETTE
                for start, end, cid in cat_cluster_boundaries:
                    color = palette[(cid - 1) % len(palette)]
                    if start > 0:
                        ax.axhline(start - 0.5, color=color, linewidth=1.5,
                                   linestyle='--', alpha=0.8)
                    mid_y = (start + end - 1) / 2.0
                    clabel = _cname_map.get(cid, f"C{cid}")
                    ax.annotate(
                        f" {clabel}",
                        xy=(n_raw_cat_feat - 0.5, mid_y),
                        xytext=(n_raw_cat_feat + 0.1, mid_y),
                        fontsize=max(6, raw_cat_feat_fs_r),
                        color=color,
                        fontweight='bold',
                        va='center',
                        ha='left',
                        annotation_clip=False,
                    )

                ax.set_title(
                    f"[{cat}] Cluster Membership Heatmap — Raw Values"
                    f" (entities × category features, sorted by cluster)",
                    fontsize=10, pad=12)
                plt.tight_layout()
                plt.subplots_adjust(right=0.72)
                _save_fig(f"heatmap_{safe_cat}_cluster_membership_raw{ds_suffix}.png", out_dir,
                          subdir="heatmaps/cluster_membership")
