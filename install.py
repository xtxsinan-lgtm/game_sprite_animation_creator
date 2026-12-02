#!/usr/bin/env python3
"""Install the self-contained `game-sprite-animation-creator` skill into a project or global skills dir.

Examples:
  python3 install.py --target /path/to/my-game
  python3 install.py --target /path/to/my-game --symlink
  python3 install.py --global --symlink
  python3 install.py --target /path/to/my-game --force
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

SKILL_NAME = "game-sprite-animation-creator"
REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "skills" / SKILL_NAME


def remove_existing(dst: Path) -> None:
    if dst.is_symlink() or dst.is_file():
        dst.unlink()
    elif dst.is_dir():
        shutil.rmtree(dst)


def install_skill(dst_parent: Path, symlink: bool, force: bool) -> Path:
    if not (SRC_DIR / "SKILL.md").is_file():
        raise FileNotFoundError(f"Canonical skill directory missing SKILL.md: {SRC_DIR}")
    dst_parent.mkdir(parents=True, exist_ok=True)
    dst = dst_parent / SKILL_NAME
    if dst.exists() or dst.is_symlink():
        if not force:
            raise FileExistsError(
                f"Destination already exists: {dst} (re-run with --force to replace)"
            )
        remove_existing(dst)
    if symlink:
        os.symlink(SRC_DIR, dst)
        mode = "symlinked"
    else:
        shutil.copytree(
            SRC_DIR,
            dst,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", "*.local.json"),
        )
        mode = "copied"
    print(f"[OK] {mode} skill -> {dst}")
    return dst


def main() -> int:
    ap = argparse.ArgumentParser(description="Install game-sprite-animation-creator Agent Skill")
    loc = ap.add_mutually_exclusive_group(required=True)
    loc.add_argument("--target", type=Path, help="Target game repository root (installs to <target>/.agents/skills/)")
    loc.add_argument("--global", dest="is_global", action="store_true", help="Install globally to ~/.gemini/config/skills/")
    loc.add_argument("--skills-dir", type=Path, help="Explicit skills parent directory")
    ap.add_argument("--symlink", action="store_true", help="Create a symlink instead of copying files")
    ap.add_argument("--force", action="store_true", help="Overwrite existing installation")
    args = ap.parse_args()

    if args.is_global:
        parent = Path.home() / ".gemini" / "config" / "skills"
    elif args.skills_dir is not None:
        parent = args.skills_dir.expanduser().resolve()
    else:
        target = args.target.expanduser().resolve()
        if not target.is_dir():
            print(f"[FAIL] Target directory does not exist: {target}", file=sys.stderr)
            return 1
        parent = target / ".agents" / "skills"

    try:
        install_skill(parent, symlink=args.symlink, force=args.force)
    except Exception as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
