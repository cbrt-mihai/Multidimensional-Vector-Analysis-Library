"""Heatmaps 10d-10e: category centroids and category clusterings.

Directory layout
----------------
  heatmaps/
    centroids/
      heatmap_category_cluster_centroids.png
      heatmap_category_cluster_centroids_raw[_dsN].png
    category/
      heatmap_cluster_membership_<cat>.png
"""

import matplotlib.pyplot as plt
import numpy as np
from typing import Tuple, List
from default_configuration_comprehensive import _CATEGORY_COLOR_PALETTE
from helpers import _save_fig

_SUBDIR_CENTROIDS = "heatmaps/centroids"
_SUBDIR_CATEGORY  = "heatmaps/category"


def _centroid_heatmaps(az, clusters, out_dir, _datasets, cluster_name_map=None):
    # ── 10d. Per-category cluster centroid heatmap ────────────────────────────
    if az.has_categories:
        print("\n  10d. Per-category cluster centroid heatmap …")
        cats = list(az.category_definitions.keys())
        mat  = np.zeros((len(clusters), len(cats)))
        for ci, cid in enumerate(sorted(clusters.keys())):
            members = clusters[cid]
            for catj, cat in enumerate(cats):
                cat_data = az.category_normalized_data.get(cat, {})
                vecs_c = [np.array(cat_data[m]) for m in members if m in cat_data]
                if vecs_c:
                    mat[ci, catj] = float(np.linalg.norm(np.mean(vecs_c, axis=0)))
        fig, ax = plt.subplots(figsize=(max(6, len(cats) * 1.1),
                                        max(4, len(clusters) * 0.7)))
        _cname_map = cluster_name_map or {}
        im = ax.imshow(mat, aspect='auto', cmap='YlOrRd', vmin=0)
        plt.colorbar(im, ax=ax, label='Centroid L2 norm')
        ax.set_xticks(range(len(cats)))
        ax.set_yticks(range(len(clusters)))
        ax.set_xticklabels(cats, rotation=35, ha='right', fontsize=9)
        ax.set_yticklabels(
            [_cname_map.get(cid, f"C{cid}") for cid in sorted(clusters.keys())],
            fontsize=9)
        for ci in range(mat.shape[0]):
            for catj in range(mat.shape[1]):
                ax.text(catj, ci, f"{mat[ci, catj]:.3f}", ha='center', va='center',
                        fontsize=8, color='black')
        ax.set_title("Per-category centroid norms by cluster", fontsize=11, pad=10)
        plt.tight_layout()
        _save_fig("heatmap_category_cluster_centroids.png", out_dir,
                  subdir="heatmaps/centroid")

        # ── 10d_raw. Raw per-category centroid norms heatmap (one per dataset) ─
        print("\n  10d_raw. Raw per-category cluster centroid heatmaps …")
        for ds_idx, ds in enumerate(_datasets):
            if not ds.has_categories:
                continue
            ds_suffix = f"_ds{ds_idx}" if len(_datasets) > 1 else ""
            cats_ds = list(ds.category_definitions.keys())
            mat_raw = np.zeros((len(clusters), len(cats_ds)))
            for ci, cid in enumerate(sorted(clusters.keys())):
                members_cid = clusters[cid]
                for catj, cat in enumerate(cats_ds):
                    cat_raw_ds = ds.category_data.get(cat, {})
                    vecs_raw_c = [np.array(cat_raw_ds[m]) for m in members_cid if m in cat_raw_ds]
                    if vecs_raw_c:
                        mat_raw[ci, catj] = float(np.linalg.norm(np.mean(vecs_raw_c, axis=0)))
            fig, ax = plt.subplots(figsize=(max(6, len(cats_ds) * 1.1),
                                            max(4, len(clusters) * 0.7)))
            im = ax.imshow(mat_raw, aspect='auto', cmap='YlOrRd', vmin=0)
            plt.colorbar(im, ax=ax, label='Centroid L2 norm (raw)')
            ax.set_xticks(range(len(cats_ds)))
            ax.set_yticks(range(len(clusters)))
            ax.set_xticklabels(cats_ds, rotation=35, ha='right', fontsize=9)
            ax.set_yticklabels(
                [_cname_map.get(cid, f"C{cid}") for cid in sorted(clusters.keys())],
                fontsize=9)
            for ci in range(mat_raw.shape[0]):
                for catj in range(mat_raw.shape[1]):
                    ax.text(catj, ci, f"{mat_raw[ci, catj]:.3f}", ha='center', va='center',
                            fontsize=8, color='black')
            ax.set_title("Per-category centroid norms by cluster (raw values)",
                         fontsize=11, pad=10)
            plt.tight_layout()
            _save_fig(f"heatmap_category_cluster_centroids_raw{ds_suffix}.png", out_dir,
                      subdir="heatmaps/centroid")


def _category_clustering_heatmaps(az, category_clusters, out_dir, cluster_name_map=None):
    # ── 10e. Per-category cluster membership heatmaps ─────────────────────────
    if az.has_categories and category_clusters:
        print("\n  10e. Per-category cluster membership heatmaps …")
        for cat, cat_clusters in category_clusters.items():
            cat_data = az.category_normalized_data.get(cat, {})
            if not cat_data:
                continue

            # Build entity ordering sorted by cluster
            entity_order_cat: List[str] = []
            cluster_boundaries_cat: List[Tuple[int, int, int]] = []
            for cid in sorted(cat_clusters.keys()):
                start = len(entity_order_cat)
                entity_order_cat.extend(sorted(cat_clusters[cid]))
                cluster_boundaries_cat.append((start, len(entity_order_cat), cid))

            # Build matrix — only include entities that have category vectors
            valid_entities = [e for e in entity_order_cat if e in cat_data]
            if not valid_entities:
                continue

            cat_vecs = np.array([cat_data[e] for e in valid_entities])
            # Retrieve feature headers for this category
            cat_indices = az._resolve_category_indices(az.category_definitions[cat])
            cat_headers = [az.headers[i] for i in cat_indices if i < len(az.headers)]

            n_ent_cat = len(valid_entities)
            n_feat_cat = cat_vecs.shape[1] if cat_vecs.ndim == 2 else 1

            cell_h_c = 0.22
            cell_w_c = 0.6
            y_label_w_c = 2.0
            cbar_w_c = 0.8
            fig_h_c = max(6, n_ent_cat * cell_h_c)
            fig_w_c = max(6, n_feat_cat * cell_w_c + y_label_w_c + cbar_w_c)

            fig, ax = plt.subplots(figsize=(fig_w_c, fig_h_c))
            im = ax.imshow(cat_vecs, aspect='auto', cmap='viridis',
                           interpolation='nearest', vmin=0, vmax=1)
            plt.colorbar(im, ax=ax, label='Normalised value [0,1]', fraction=0.03, pad=0.02)

            feat_fs_c = max(5, min(9, int(200 / max(n_feat_cat, 1))))
            ax.set_xticks(range(n_feat_cat))
            ax.set_xticklabels(cat_headers, rotation=45, ha='right', fontsize=feat_fs_c)
            ax.xaxis.set_ticks_position('bottom')

            ent_fs_c = max(4, min(8, int(400 / max(n_ent_cat, 1))))
            ax.set_yticks(range(n_ent_cat))
            ax.set_yticklabels(valid_entities, fontsize=ent_fs_c)

            _cname_map = cluster_name_map or {}
            palette = _CATEGORY_COLOR_PALETTE
            for start, end, cid in cluster_boundaries_cat:
                # Adjust boundaries to only count valid entities
                valid_start = sum(1 for e in entity_order_cat[:start] if e in cat_data)
                valid_end = sum(1 for e in entity_order_cat[:end] if e in cat_data)
                color = palette[(cid - 1) % len(palette)]
                if valid_start > 0:
                    ax.axhline(valid_start - 0.5, color=color, linewidth=1.5,
                               linestyle='--', alpha=0.8)
                mid_y = (valid_start + valid_end - 1) / 2.0
                clabel = _cname_map.get(cid, f"C{cid}")
                ax.annotate(
                    f" {clabel}",
                    xy=(n_feat_cat - 0.5, mid_y),
                    xytext=(n_feat_cat + 0.1, mid_y),
                    fontsize=max(6, feat_fs_c),
                    color=color,
                    fontweight='bold',
                    va='center',
                    ha='left',
                    annotation_clip=False,
                )

            safe_cat = cat.replace(' ', '_').replace('/', '_')
            ax.set_title(
                f"Cluster Membership Heatmap — {cat} (entities × features, sorted by cluster)",
                fontsize=10, pad=12
            )
            plt.tight_layout()
            plt.subplots_adjust(right=0.72)
            _save_fig(f"heatmap_cluster_membership_{safe_cat}.png", out_dir,
                      subdir="heatmaps/category")
