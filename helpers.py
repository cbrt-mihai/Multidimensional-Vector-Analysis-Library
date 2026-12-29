import os
import textwrap

from matplotlib import pyplot as plt

import config as _config

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _banner(title: str, char: str = '=', width: int = 80) -> None:
    print(f"\n{char * width}")
    print(title.center(width))
    print(char * width)


def _sub_banner(title: str) -> None:
    print(f"\n{'─' * 80}")
    print(f"  {title}")
    print(f"{'─' * 80}")


def _wrap(text: str, indent: int = 2) -> str:
    prefix = ' ' * indent
    return textwrap.fill(text, width=100, initial_indent=prefix,
                         subsequent_indent=prefix)


def _ensure_output(out_dir: str = "") -> None:
    os.makedirs(out_dir or _config.OUTPUT_DIR, exist_ok=True)


def _save_fig(filename: str, out_dir: str = "") -> None:
    base = out_dir or _config.OUTPUT_DIR
    heatmaps_dir = os.path.join(base, "heatmaps")
    os.makedirs(heatmaps_dir, exist_ok=True)
    path = os.path.join(heatmaps_dir, filename)
    plt.savefig(path, dpi=_config.PLOT_DPI, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved  →  {path}")