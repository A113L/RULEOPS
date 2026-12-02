#!/usr/bin/env python3
"""Fix About sidebar spacing and align its final panel with the main column.

Incremental visual-only repair for RULEOPS installations that already have
Universal Rule Helper Patch v3, Tag Cloud Height Fix v2, and the previous
About Sidebar Alignment v1 patch applied.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import shutil
import sys
import tempfile
from pathlib import Path

OLD_MARKER = "/* RULEOPS About sidebar equal-spacing and bottom-alignment v1 */"
NEW_MARKER = "/* RULEOPS About sidebar fixed-gap and flexible-cloud alignment v2 */"
OLD_OVERRIDE = r'''/* RULEOPS About sidebar equal-spacing and bottom-alignment v1 */
/* Let the sidebar occupy the same grid row height as the primary column.
   space-between distributes the available vertical room evenly across the
   minimum 14px gaps, keeping the final cloud panel aligned with the main
   column's bottom edge on desktop layouts. */
@media (min-width:981px){
  .about-grid>.secondary-column{
    align-self:stretch;
    justify-content:space-between;
    gap:14px;
  }
}'''

NEW_OVERRIDE = r'''

/* RULEOPS About sidebar fixed-gap and flexible-cloud alignment v2 */
/* Keep every card gap identical. Let the topic cloud absorb remaining height
   instead of distributing spare space between the sidebar cards. */
@media (min-width:981px){
  .about-grid>.secondary-column{
    display:flex;
    flex-direction:column;
    align-self:stretch;
    justify-content:flex-start;
    gap:14px;
    min-height:0;
  }
  .about-grid>.secondary-column>.about-tag-cloud-panel{
    flex:1 1 294px;
    min-height:294px;
    margin-top:0;
    box-sizing:border-box;
  }
}
'''


class PatchError(RuntimeError):
    pass


def read_utf8(path: Path) -> str:
    if not path.is_file():
        raise PatchError(f"Required file is missing: {path}")
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise PatchError(f"File is not valid UTF-8: {path}") from exc


def build_changes(root: Path) -> dict[Path, str]:
    html_path = root / "web" / "index.html"
    css_path = root / "web" / "styles.css"
    html = read_utf8(html_path)
    css = read_utf8(css_path)

    cloud_anchor = '<section class="panel about-tag-cloud-panel" aria-label="RULEOPS topics">'
    if html.count(cloud_anchor) != 1 or '<h2 id="about-tag-cloud-title">Tag Cloud</h2>' in html:
        raise PatchError(
            "Expected one heading-free About topic-cloud panel. Keep the existing Rule Helper/Tag Cloud patches installed."
        )
    if "/* RULEOPS About topic cloud height adjustment v2 */" not in css:
        raise PatchError("Tag Cloud Height Fix v2 was not found in web/styles.css.")
    if NEW_MARKER in css:
        raise PatchError("This fixed-gap sidebar alignment patch is already applied.")
    if css.count(OLD_MARKER) != 1:
        raise PatchError(
            "The previous About Sidebar Alignment v1 block was not found exactly once. "
            "This repair is intended to replace that earlier space-between patch."
        )
    if css.count(OLD_OVERRIDE) != 1:
        raise PatchError(
            "The previous alignment block differs from the expected v1 patch. "
            "No files were changed; inspect the end of web/styles.css before proceeding."
        )

    return {css_path: css.replace(OLD_OVERRIDE, NEW_OVERRIDE, 1)}


def write_atomically(path: Path, content: str) -> None:
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="RULEOPS repository root (default: current directory)")
    parser.add_argument("--dry-run", action="store_true", help="validate source anchors without writing files")
    args = parser.parse_args()
    root = args.root.resolve()
    if not (root / "web" / "index.html").is_file() or not (root / "web" / "styles.css").is_file():
        print("ERROR: --root must point to a RULEOPS repository root containing web/index.html and web/styles.css.", file=sys.stderr)
        return 2

    try:
        changes = build_changes(root)
    except PatchError as exc:
        print(f"PATCH ABORTED: {exc}", file=sys.stderr)
        print("No files were changed.", file=sys.stderr)
        return 2

    print(f"Target: {root}")
    print("Planned files:")
    for path in changes:
        print(f"  modify {path.relative_to(root)}")
    if args.dry_run:
        print("\nDRY RUN OK. Sidebar card gaps will be fixed at 14px; the topic cloud will fill remaining height and align with the primary column bottom.")
        return 0

    backup_dir = root / (".ruleops-about-sidebar-backup-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
    backup_dir.mkdir(parents=True, exist_ok=False)
    try:
        for path in changes:
            backup_path = backup_dir / path.relative_to(root)
            backup_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, backup_path)
        for path, content in changes.items():
            write_atomically(path, content)
    except Exception:
        print(f"ERROR: patch write failed. Original-file backup is in {backup_dir}", file=sys.stderr)
        raise

    print(f"\nPATCH APPLIED. Backup: {backup_dir}")
    print("Sidebar gaps are now fixed at 14px. The Tag Cloud, not the gaps between cards, absorbs any remaining height.")
    print("Only web/styles.css was modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
