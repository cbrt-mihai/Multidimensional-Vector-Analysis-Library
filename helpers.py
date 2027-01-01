import os
import textwrap

from matplotlib import pyplot as plt

import config as _config

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

# Width used for all banners and dividers throughout the report.
_BANNER_WIDTH: int = 84


def _banner(title: str, char: str = '═', width: int = _BANNER_WIDTH) -> None:
    """Print a prominent top-level section banner.

    ``char='█'`` → bold header (used for the overall report title and "done").
    ``char='═'`` (default) → double-line section divider.
    ``char='-'`` → single-line sub-process divider (internal runs).
    """
    if char == '█':
        # Solid-block style: eye-catching for major milestones
        bar = char * width
        print(f"\n{bar}")
        print(f"  {title}")
        print(bar)
    elif char in ('═', '='):
        bar = '═' * width
        print(f"\n╔{'═' * (width - 2)}╗")
        print(f"║  {title:<{width - 4}}║")
        print(f"╚{'═' * (width - 2)}╝")
    else:
        # Lightweight dashed divider (char == '-' etc.)
        bar = char * width
        print(f"\n{bar}")
        print(f"  {title}")
        print(bar)


def _sub_banner(title: str, width: int = _BANNER_WIDTH) -> None:
    """Print a sub-section header with a lighter single-line border."""
    print(f"\n┌{'─' * (width - 2)}┐")
    print(f"│  {title:<{width - 4}}│")
    print(f"└{'─' * (width - 2)}┘")


def _section_file_header(section_num: int, title: str,
                         dataset: str = '', width: int = _BANNER_WIDTH) -> None:
    """Print a self-contained header at the top of a standalone section file."""
    bar = '═' * width
    print(bar)
    print(f"  SECTION {section_num:02d} — {title}")
    if dataset:
        print(f"  Dataset : {dataset}")
    print(bar)
    print()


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