"""Sections of the comprehensive dataset analysis."""
"""analysis_sections package — exposes all section modules."""

from . import data_summary
from . import similarity_clusters
from . import subclusters
from . import patterns
from . import heatmaps
from . import dendrograms
from . import explanations
from . import rule_classification
from . import radar_charts
from . import archetype_fit
from . import entity_query
from . import delta_analysis
from . import cluster_comparison

__all__ = [
    "data_summary",
    "similarity_clusters",
    "subclusters",
    "patterns",
    "heatmaps",
    "dendrograms",
    "explanations",
    "rule_classification",
    "radar_charts",
    "archetype_fit",
    "entity_query",
    "delta_analysis",
    "cluster_comparison",
]
import matplotlib
matplotlib.use('Agg')          # non-interactive backend – works without a display
