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


def _save_fig(filename: str, out_dir: str = "", subdir: str = "heatmaps") -> None:
    """Save the current matplotlib figure to *out_dir/subdir/filename*.

    Parameters
    ----------
    filename : str
        File name including extension (e.g. ``"heatmap_foo.png"``).
    out_dir : str
        Root output directory.  Defaults to ``config.OUTPUT_DIR``.
    subdir : str
        Sub-folder inside *out_dir* where the file is placed.
        Defaults to ``"heatmaps"``.  Pass an empty string to write directly
        into *out_dir*.
    """
    base = out_dir or _config.OUTPUT_DIR
    target_dir = os.path.join(base, subdir) if subdir else base
    os.makedirs(target_dir, exist_ok=True)
    path = os.path.join(target_dir, filename)
    plt.savefig(path, dpi=_config.PLOT_DPI, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved  →  {path}")