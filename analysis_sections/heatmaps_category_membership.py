"""Heatmaps 10e: per-category membership, normalised and raw.

Directory layout
----------------
  heatmaps/
    category/
      heatmap_category_<cat>.png
      heatmap_<cat>_cluster_membership_raw[_dsN].png
"""

import matplotlib.pyplot as plt
import numpy as np
from typing import Tuple, List
from default_configuration_comprehensive import _CATEGORY_COLOR_PALETTE
from helpers import _save_fig

_SUBDIR_CATEGORY = "heatmaps/category"


def _category_membership_heatmaps(az, category_clusters_map, out_dir):
    # ── 10e. Per-category cluster membership heatmaps ────────────────────────
    if az.has_categories:

        for cat in az.category_definitions.keys():
            cat_norm_data = az.category_normalized_data.get(cat, {})
            if not cat_norm_data:
                continue

            cat_clusters = category_clusters_map.get(cat, {})

            # Build entity order sorted by their category cluster (or alphabetically
            # if no category clustering data is available)
            cat_entity_order: List[str] = []
            cat_cluster_boundaries: List[Tuple[int, int, int]] = []
            if cat_clusters:
                for cid in sorted(cat_clusters.keys()):
                    start = len(cat_entity_order)
                    cat_entity_order.extend(sorted(cat_clusters[cid]))
                    cat_cluster_boundaries.append((start, len(cat_entity_order), cid))
            else:
                cat_entity_order = sorted(cat_norm_data.keys())

            # Only keep entities present in this category's normalised data
            cat_entity_order = [e for e in cat_entity_order if e in cat_norm_data]
            if not cat_entity_order:
                continue

            # Determine category feature headers
            from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer as _MDA
            cat_indices = az._resolve_category_indices(az.category_definitions[cat])
            cat_headers = [az.headers[i] for i in cat_indices if i < len(az.headers)]

            cat_norm_vecs = np.array([cat_norm_data[e] for e in cat_entity_order])
            n_cat_ent  = len(cat_entity_order)
            n_cat_feat = len(cat_headers)

            cell_h   = 0.22
            cell_w   = 0.55
            y_label_w = 2.0
            cbar_w    = 0.8
            fig_h = max(8, n_cat_ent * cell_h)
            fig_w = max(8, n_cat_feat * cell_w + y_label_w + cbar_w)

            fig, ax = plt.subplots(figsize=(fig_w, fig_h))
            im = ax.imshow(cat_norm_vecs, aspect='auto', cmap='viridis',
                           interpolation='nearest', vmin=0, vmax=1)
            plt.colorbar(im, ax=ax, label='Normalised value [0,1]', fraction=0.03, pad=0.02)

            feat_fs = max(5, min(9, int(200 / max(n_cat_feat, 1))))
            ax.set_xticks(range(n_cat_feat))
            ax.set_xticklabels(cat_headers, rotation=45, ha='right', fontsize=feat_fs)
            ax.xaxis.set_ticks_position('bottom')

            ent_fs = max(4, min(8, int(400 / max(n_cat_ent, 1))))
            ax.set_yticks(range(n_cat_ent))
            ax.set_yticklabels(cat_entity_order, fontsize=ent_fs)

            palette = _CATEGORY_COLOR_PALETTE
            for start, end, cid in cat_cluster_boundaries:
                color = palette[(cid - 1) % len(palette)]
                if start > 0:
                    ax.axhline(start - 0.5, color=color, linewidth=1.5,
                               linestyle='--', alpha=0.8)
                mid_y = (start + end - 1) / 2.0
                ax.annotate(
                    f" C{cid}",
                    xy=(n_cat_feat - 0.5, mid_y),
                    xytext=(n_cat_feat + 0.1, mid_y),
                    fontsize=max(6, feat_fs),
                    color=color,
                    fontweight='bold',
                    va='center',
                    ha='left',
                    annotation_clip=False,
                )

            safe_cat = cat.replace(' ', '_')
            ax.set_title(
                f"Category '{cat}' — Cluster Membership Heatmap (entities × features)",
                fontsize=11, pad=12,
            )
            plt.tight_layout()
            print(f"\n  10e-{safe_cat}. Per-category heatmap for '{cat}' …")
            _save_fig(f"heatmap_category_{safe_cat}.png", out_dir,
                      subdir="heatmaps/category")


def _raw_category_membership_heatmaps(clusters, out_dir, _datasets):
    # ── 10e. Per-category heatmaps ────────────────────────────────────────────
    print("\n  10e_raw. Raw per-category cluster membership heatmaps …")
    for ds_idx, ds in enumerate(_datasets):
        if not ds.has_categories:
            continue
        ds_suffix = f"_ds{ds_idx}" if len(_datasets) > 1 else ""
        for cat in ds.category_definitions.keys():
            cat_raw_data_ds = ds.category_data.get(cat, {})
            if not cat_raw_data_ds:
                continue

            # Build entity ordering sorted by full cluster assignment
            raw_cat_entity_order: List[str] = []
            raw_cat_cluster_boundaries: List[Tuple[int, int, int]] = []
            for cid in sorted(clusters.keys()):
                start = len(raw_cat_entity_order)
                raw_cat_entity_order.extend(sorted(clusters[cid]))
                raw_cat_cluster_boundaries.append((start, len(raw_cat_entity_order), cid))

            raw_cat_entity_order = [e for e in raw_cat_entity_order if e in cat_raw_data_ds]
            if not raw_cat_entity_order:
                continue

            raw_cat_indices = ds._resolve_category_indices(ds.category_definitions[cat])
            raw_cat_headers = [ds.headers[i] for i in raw_cat_indices if i < len(ds.headers)]

            raw_cat_vecs = np.array([cat_raw_data_ds[e] for e in raw_cat_entity_order])
            n_rce = len(raw_cat_entity_order)
            n_rcf = raw_cat_vecs.shape[1] if raw_cat_vecs.ndim == 2 else 1

            rc_vmin = float(np.min(raw_cat_vecs))
            rc_vmax = float(np.max(raw_cat_vecs))

            rc_fig_h = max(8, n_rce * 0.22)
            rc_fig_w = max(6, n_rcf * 0.55 + 2.0 + 0.8)

            fig, ax = plt.subplots(figsize=(rc_fig_w, rc_fig_h))
            im = ax.imshow(raw_cat_vecs, aspect='auto', cmap='viridis',
                           interpolation='nearest', vmin=rc_vmin, vmax=rc_vmax)
            plt.colorbar(im, ax=ax,
                         label=f'Raw value [{rc_vmin:.0f},{rc_vmax:.0f}]',
                         fraction=0.03, pad=0.02)

            rc_feat_fs = max(5, min(9, int(200 / max(n_rcf, 1))))
            ax.set_xticks(range(n_rcf))
            ax.set_xticklabels(raw_cat_headers[:n_rcf], rotation=45, ha='right',
                               fontsize=rc_feat_fs)
            ax.xaxis.set_ticks_position('bottom')

            rc_ent_fs = max(4, min(8, int(400 / max(n_rce, 1))))
            ax.set_yticks(range(n_rce))
            ax.set_yticklabels(raw_cat_entity_order, fontsize=rc_ent_fs)

            palette = _CATEGORY_COLOR_PALETTE
            for start, end, cid in raw_cat_cluster_boundaries:
                color = palette[(cid - 1) % len(palette)]
                if start > 0:
                    ax.axhline(start - 0.5, color=color, linewidth=1.5,
                               linestyle='--', alpha=0.8)
                mid_y = (start + end - 1) / 2.0
                ax.annotate(
                    f" C{cid}",
                    xy=(n_rcf - 0.5, mid_y),
                    xytext=(n_rcf + 0.1, mid_y),
                    fontsize=max(6, rc_feat_fs),
                    color=color,
                    fontweight='bold',
                    va='center',
                    ha='left',
                    annotation_clip=False,
                )

            safe_cat_raw = cat.replace(' ', '_').replace('/', '_')
            ax.set_title(
                f"[{cat}] Cluster Membership Heatmap — Raw Values"
                f" (entities × category features, sorted by cluster)",
                fontsize=10, pad=12,
            )
            plt.tight_layout()
            _save_fig(f"heatmap_{safe_cat_raw}_cluster_membership_raw{ds_suffix}.png", out_dir,
                      subdir="heatmaps/category")
