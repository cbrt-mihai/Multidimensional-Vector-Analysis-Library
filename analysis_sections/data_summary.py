"""Sections 1-3: raw data, feature summary, global statistics."""

import numpy as np
from typing import Dict, Tuple, List
from MultiDimensionalAnalyzerClass import MultiDimensionalAnalyzer
from helpers import _banner, _wrap


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — RAW DATA DUMP
# ═══════════════════════════════════════════════════════════════════════════════

def _print_raw_data(az: MultiDimensionalAnalyzer, csv_file: str) -> None:
    _banner("SECTION 1 — RAW DATA DUMP")
    print(f"  Dataset  : {csv_file}")
    print(f"  Entities : {len(az.data)}")
    print(f"  Features : {len(az.headers)}")
    # Build column widths: entity name column is 30 chars; each feature is
    # max(len(header), 8) wide so the separator dashes align with the header text.
    col_widths = [max(len(h), 8) for h in az.headers]
    header_row = f"  {'Entity':<30} " + "  ".join(f"{h:>{w}}" for h, w in zip(az.headers, col_widths))
    sep_row    = f"  {'─' * 30} " + "  ".join("─" * w for w in col_widths)
    print(f"\n{header_row}")
    print(sep_row)
    for name in sorted(az.data.keys()):
        vec  = az.data[name]
        vals = "  ".join(f"{v:>{w}.2f}" for v, w in zip(vec, col_widths))
        print(f"  {name:<30} {vals}")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — FORMATTED FEATURE SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════

def _print_formatted_summary(az: MultiDimensionalAnalyzer) -> Dict[str, Dict[str, float]]:
    _banner("SECTION 2 — FORMATTED FEATURE SUMMARY TABLE")

    vectors = np.array(list(az.data.values()))
    stats: Dict[str, Dict[str, float]] = {}

    header = (f"  {'Feature':<28} {'Mean':>10} {'Std':>10} {'Min':>10} "
              f"{'Max':>10} {'Median':>10} {'Range':>10}")
    print(header)
    print(f"  {'─' * 28} {'─' * 10} {'─' * 10} {'─' * 10} "
          f"{'─' * 10} {'─' * 10} {'─' * 10}")

    for i, feat in enumerate(az.headers):
        col    = vectors[:, i]
        mean   = float(np.mean(col))
        std    = float(np.std(col))
        mn     = float(np.min(col))
        mx     = float(np.max(col))
        median = float(np.median(col))
        rng    = mx - mn
        stats[feat] = dict(mean=mean, std=std, min=mn, max=mx, median=median, range=rng)
        print(f"  {feat:<28} {mean:>10.3f} {std:>10.3f} {mn:>10.3f} "
              f"{mx:>10.3f} {median:>10.3f} {rng:>10.3f}")

    return stats


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — GLOBAL STATISTICS & OUTLIERS
# ═══════════════════════════════════════════════════════════════════════════════

def _print_global_statistics(az: MultiDimensionalAnalyzer,
                              feat_stats: Dict[str, Dict[str, float]],
                              top_pairs: int = 5) -> None:
    _banner("SECTION 3 — GLOBAL STATISTICS & OUTLIER REPORT")
    print(_wrap(
        "This section provides descriptive statistics for each feature across all entities. "
        "'Std' (standard deviation) measures how spread out values are — a high std means "
        "entities vary widely on that feature. 'Range' is simply max minus min. "
        "The 'raw L2 norm' is the Euclidean length of an entity's raw (un-normalised) feature "
        "vector — it reflects the overall magnitude across all stats. Entities with a larger "
        "raw L2 norm have higher absolute numbers on many features simultaneously. "
        "The Outlier Report (3σ rule) flags any entity whose value on a feature is more than "
        "3 standard deviations away from the dataset mean for that feature — these are "
        "statistically unusual values. The z-score shown in parentheses indicates exactly how "
        "many standard deviations above or below the mean the value sits. "
        "The Feature Correlation Summary reports Pearson r values between pairs of features. "
        "r = +1.0 is a perfect positive correlation (both rise together), r = -1.0 is perfect "
        "negative (one rises as the other falls), and r ≈ 0 means the two features are "
        "essentially unrelated to each other."
    ))

    vectors = np.array(list(az.data.values()))
    names   = list(az.data.keys())
    n_ent   = len(names)
    n_feat  = len(az.headers)

    print(f"\n  Total entities         : {n_ent}")
    print(f"  Total features         : {n_feat}")
    print(f"  Feature × entity matrix: {n_ent} × {n_feat}")

    by_std = sorted(feat_stats.items(), key=lambda x: x[1]['std'], reverse=True)
    print(f"\n  Top-{top_pairs} most variable features (highest std):")
    for feat, s in by_std[:top_pairs]:
        print(f"    {feat:<30} std={s['std']:.4f}  range={s['range']:.4f}")

    print(f"\n  Top-{top_pairs} least variable features (lowest std):")
    for feat, s in by_std[-top_pairs:]:
        print(f"    {feat:<30} std={s['std']:.4f}  range={s['range']:.4f}")

    norms       = np.linalg.norm(vectors, axis=1)
    norm_sorted = sorted(zip(names, norms), key=lambda x: x[1], reverse=True)
    print(f"\n  Top-{top_pairs} entities by overall feature magnitude (raw L2 norm):")
    print(f"  (The raw L2 norm is the Euclidean length of the un-normalised feature vector.")
    print(f"   Higher = larger absolute stat values across all features simultaneously.)")
    for n, v in norm_sorted[:top_pairs]:
        print(f"    {n:<30} L2={v:.2f}")
    print(f"\n  Bottom-{top_pairs} entities by overall feature magnitude:")
    for n, v in norm_sorted[-top_pairs:]:
        print(f"    {n:<30} L2={v:.2f}")

    means  = np.mean(vectors, axis=0)
    stds   = np.std(vectors, axis=0)
    stds   = np.where(stds == 0, 1, stds)
    z_signed = (vectors - means) / stds
    z        = np.abs(z_signed)
    print(f"\n  Outlier report (entities with at least one feature > 3σ from mean):")
    print(f"  (3σ rule: a z-score > 3.0 means the value is more than 3 standard deviations")
    print(f"   from the feature's dataset mean — a statistically rare occurrence.)")
    found_any = False
    for i, name in enumerate(names):
        flags = [(az.headers[j], float(z_signed[i, j]), float(vectors[i, j]))
                 for j in range(n_feat) if z[i, j] > 3.0]
        if flags:
            found_any = True
            flag_str = "; ".join(
                f"{feat}={val:.2f} (z={zv:+.2f})" for feat, zv, val in flags
            )
            print(f"    {name:<30} → {flag_str}")
    if not found_any:
        print("    No entities exceeded the 3σ threshold on any feature.")

    # Exclude zero-variance features from correlation (they produce NaN in corrcoef)
    feat_stds   = np.std(vectors, axis=0)
    valid_mask  = feat_stds > 0
    valid_indices = [i for i, v in enumerate(valid_mask) if v]
    skipped_feats = [az.headers[i] for i, v in enumerate(valid_mask) if not v]

    if skipped_feats:
        print(f"\n  Note: the following feature(s) have zero variance and are excluded from "
              f"the correlation analysis: {', '.join(skipped_feats)}")

    if len(valid_indices) >= 2:
        vectors_valid  = vectors[:, valid_indices]
        headers_valid  = [az.headers[i] for i in valid_indices]
        corr           = np.corrcoef(vectors_valid.T)
        triu           = corr[np.triu_indices(len(valid_indices), k=1)]
        print(f"\n  Feature correlation summary:")
        print(f"  (Pearson r measures linear co-variation between two features, range −1 to +1.")
        print(f"   |r| close to 1 → strong relationship; close to 0 → essentially independent.)")
        print(f"    Mean  |r| = {float(np.mean(np.abs(triu))):.4f}")
        print(f"    Max   |r| = {float(np.max(np.abs(triu))):.4f}")
        print(f"    Min   |r| = {float(np.min(np.abs(triu))):.4f}")

        pairs: List[Tuple[str, str, float]] = []
        for a in range(len(valid_indices)):
            for b in range(a + 1, len(valid_indices)):
                pairs.append((headers_valid[a], headers_valid[b], float(corr[a, b])))
        pairs.sort(key=lambda x: abs(x[2]), reverse=True)
        print(f"\n  Top-{top_pairs} most correlated feature pairs:")
        for fa, fb, r in pairs[:top_pairs]:
            print(f"    {fa:<28} ↔ {fb:<28}  r={r:+.4f}")
        print(f"\n  Top-{top_pairs} least correlated feature pairs (closest to zero):")
        for fa, fb, r in sorted(pairs, key=lambda x: abs(x[2]))[:top_pairs]:
            print(f"    {fa:<28} ↔ {fb:<28}  r={r:+.4f}")
    else:
        print(f"\n  Feature correlation summary: insufficient non-constant features for correlation analysis.")
