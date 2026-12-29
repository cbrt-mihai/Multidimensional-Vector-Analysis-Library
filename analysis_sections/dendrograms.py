"""Section 11: dendrograms."""

from typing import Dict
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
