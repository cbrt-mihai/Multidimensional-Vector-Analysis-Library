"""Section 7: sub-cluster hierarchy."""

from typing import Dict, Any, List, Optional
from helpers import _banner, _sub_banner, _wrap


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — SUB-CLUSTER HIERARCHY
# ═══════════════════════════════════════════════════════════════════════════════

def _format_subcluster_pretty(subcluster_tree: Dict[int, Any],
                               id_to_name: Optional[Dict[int, str]] = None) -> None:
    """
    Print a visually enhanced, reader-friendly version of the sub-cluster hierarchy.
    Each cluster is shown as a box with its members listed, then indented sub-clusters
    follow in a tree-like fashion using box-drawing characters.
    """
    BOX_H  = "─"
    BOX_TL = "┌"
    BOX_BL = "└"
    PIPE   = "│"
    TEE    = "├"
    END    = "└"

    def _box(label: str, name: str, members: List[str], indent: str, is_leaf: bool) -> None:
        count    = len(members)
        name_part = f" {name}" if name else ""
        title    = f" [{label}]{name_part}  ({count} member{'s' if count != 1 else ''}) "
        width    = max(len(title) + 4, 50)
        top_line = BOX_TL + BOX_H * width + "┐"
        bot_line = BOX_BL + BOX_H * width + "┘"
        # members wrapped to fit inside box
        body_lines = []
        line_buf   = "  "
        for m in sorted(members):
            if len(line_buf) + len(m) + 2 > width - 1:
                body_lines.append(line_buf.rstrip(", "))
                line_buf = "  " + m + ", "
            else:
                line_buf += m + ", "
        if line_buf.strip().rstrip(","):
            body_lines.append(line_buf.rstrip(", "))

        print(f"{indent}{top_line}")
        print(f"{indent}{PIPE} {title:<{width}} {PIPE}")
        print(f"{indent}{PIPE} {BOX_H * width} {PIPE}")
        for bl in body_lines:
            print(f"{indent}{PIPE} {bl:<{width}} {PIPE}")
        print(f"{indent}{bot_line}")

    def _recurse(node: Dict, label: str, indent: str, connector: str) -> None:
        members = node['members']
        sub     = node['subclusters']
        name    = node.get('name', '')
        prefix  = indent + connector
        _box(label, name, members, prefix, not sub)
        if sub:
            child_ids = sorted(sub.keys())
            for i, sid in enumerate(child_ids):
                is_last   = (i == len(child_ids) - 1)
                new_conn  = f"  {END}── " if is_last else f"  {TEE}── "
                new_indent = indent + connector + ("     " if is_last else f"  {PIPE}  ")
                _recurse(sub[sid], f"{label}.{sid}", indent + connector, new_conn)

    for cid in sorted(subcluster_tree.keys()):
        node         = subcluster_tree[cid]
        cluster_name = (id_to_name or {}).get(cid, node.get('name', ''))
        display_node = dict(node)
        if cluster_name:
            display_node['name'] = cluster_name
        _recurse(display_node, str(cid), "", "")
        print()


def _print_subcluster_hierarchy(subcluster_tree: Dict[int, Any],
                                 depth: int,
                                 id_to_name: Optional[Dict[int, str]] = None) -> None:
    _banner(f"SECTION 7 — SUB-CLUSTER HIERARCHY (depth {depth})")

    # ── Legend ────────────────────────────────────────────────────────────────
    _sub_banner("Cluster & Sub-Cluster Legend")

    def _legend_recurse(node: Dict, label: str, indent: str) -> None:
        """Print this node's label then recursively print all sub-cluster children."""
        name      = node.get('name', '')
        label_str = f"[{label}] {name}" if name else f"[ID: {label}]"
        print(f"{indent}{label_str}")
        sub = node.get('subclusters', {})
        child_ids = sorted(sub.keys())
        for i, sid in enumerate(child_ids):
            is_last    = (i == len(child_ids) - 1)
            connector  = "└─ " if is_last else "├─ "
            child_cont = "   " if is_last else "│  "
            _legend_recurse(sub[sid], f"{label}.{sid}", indent + connector)
            # Update continuation indent for siblings after the connector line is printed.
            # (The connector is prepended inside the recursive call so we only need the
            # continuation prefix for deeper levels, which is handled there.)

    for cid in sorted(subcluster_tree.keys()):
        node         = subcluster_tree[cid]
        cluster_name = (id_to_name or {}).get(cid, node.get('name', ''))
        # Inject the looked-up name so _legend_recurse can use it for the root node.
        display_node = dict(node)
        if cluster_name:
            display_node['name'] = cluster_name
        _legend_recurse(display_node, str(cid), "")
    print()

    def _recurse(node: Dict, label: str, indent: str) -> None:
        members = node['members']
        sub     = node['subclusters']
        name    = node.get('name', '')
        name_part = f" {name}" if name else ""
        if not sub:
            print(f"{indent}[{label}]{name_part} ({len(members)} members): {', '.join(sorted(members))}")
        else:
            print(f"{indent}[{label}]{name_part} ({len(members)} members total)")
            for sid in sorted(sub.keys()):
                _recurse(sub[sid], f"{label}.{sid}", indent + "  └─ ")

    for cid in sorted(subcluster_tree.keys()):
        node         = subcluster_tree[cid]
        cluster_name = (id_to_name or {}).get(cid, node.get('name', ''))
        display_node = dict(node)
        if cluster_name:
            display_node['name'] = cluster_name
        _recurse(display_node, str(cid), "")

    # ── Pretty-printed viewer-friendly version ────────────────────────────────
    print()
    _sub_banner("Sub-Cluster Hierarchy — Enhanced View")
    print(_wrap(
        "The boxes below show each cluster and sub-cluster. Each box contains the label "
        "[X.Y.Z], the member count, and the sorted list of entities that belong to that node. "
        "Indentation shows parent-child relationships — sub-clusters are shown below and "
        "indented relative to their parent."
    ))
    print()
    _format_subcluster_pretty(subcluster_tree, id_to_name)
