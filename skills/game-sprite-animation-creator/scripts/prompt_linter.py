#!/usr/bin/env python3
"""Prompt linter & contradiction auditor for AI video / static sprite spec files.

Prevents the #1 avoidable waste of daily video quota:
  - Missing locked-camera / treadmill clauses (model pans or zooms across background)
  - Missing pure solid chroma-key background negative list (model adds shadows/dust/vignette)
  - Missing first/last-frame identity lock or plate file path errors
  - **Self-contradictory era/genre anachronisms!** (Real lesson: adding generic equestrian
    physics text "rises slightly in the stirrups" while the style charter says "no stirrups"!)

Supports both spec layouts:
  1. `state_machine` dict format: `{uid: {"input": ..., "prompts": {kind: {"duration": N, "text": ...}}}}`
  2. Flat `jobs` list format: `{"jobs": [{"id": ..., "first": ..., "last": ..., "duration": N, "prompt": ...}]}`

CLI usage:
  python3 prompt_linter.py --specs specs.json [--key magenta|green]
                           [--forbid "stirrups,curved scimitar,lace-up boots"]
                           [--check-files] [--base-dir work/] [--strict]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

from _common import load_json

NEGATION_PREFIX = r"(?:no|without|zero|never|avoid|not|remove|ban|free\s+of)\s+(?:[\w-]+\s+){0,2}"


def iter_normalized_jobs(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize either flat `jobs` specs or nested `state_machine` specs into a uniform list."""
    out: list[dict[str, Any]] = []
    if isinstance(data.get("jobs"), list):
        for j in data["jobs"]:
            out.append({
                "id": str(j.get("id") or f"{j.get('uid', '?')}_{j.get('clip', '?')}"),
                "first": j.get("first") or j.get("plate") or j.get("input") or "",
                "last": j.get("last") or j.get("first") or j.get("plate") or j.get("input") or "",
                "duration": j.get("duration", 0),
                "prompt": str(j.get("prompt") or j.get("text") or ""),
                "is_loop": (j.get("first") == j.get("last")) if ("first" in j and "last" in j) else True,
            })
        return out

    units = data.get("units") if isinstance(data.get("units"), dict) else data
    for uid in sorted(units.keys()):
        if uid.startswith("_"):
            continue
        spec = units[uid]
        if not isinstance(spec, dict) or not isinstance(spec.get("prompts"), dict):
            continue
        inp = str(spec.get("input") or "")
        for kind in sorted(spec["prompts"].keys()):
            p = spec["prompts"][kind]
            out.append({
                "id": f"{uid}:{kind}",
                "first": str(p.get("first") or inp),
                "last": str(p.get("last") or p.get("first") or inp),
                "duration": p.get("duration", 0),
                "prompt": str(p.get("text") or p.get("prompt") or ""),
                "is_loop": (p.get("first") == p.get("last")) if ("first" in p and "last" in p) else True,
            })
    return out


def find_positive_forbidden_hits(text: str, forbidden_terms: list[str]) -> list[str]:
    """Return forbidden terms that appear in a POSITIVE (non-negated) context."""
    hits: list[str] = []
    low = text.lower()
    for term in forbidden_terms:
        t = term.strip().lower()
        if not t:
            continue
        pat = re.compile(r"\b" + re.escape(t) + r"\b", re.IGNORECASE)
        for m in pat.finditer(low):
            window = low[max(0, m.start() - 36):m.start()]
            # Allow explicit negation right before the term (e.g. "no stirrups", "without stirrups")
            if re.search(NEGATION_PREFIX + r"$", window):
                continue
            hits.append(term.strip())
            break
    return hits


def lint_specs(
    data: dict[str, Any],
    *,
    key: str = "magenta",
    forbidden_terms: list[str] | None = None,
    check_files: bool = False,
    base_dir: Path | None = None,
    min_dur: int = 2,
    max_dur: int = 12,
) -> tuple[list[str], list[str], int]:
    """Return (errors, warnings, total_jobs)."""
    jobs = iter_normalized_jobs(data)
    if not jobs:
        return (["No jobs found in specs JSON"], [], 0)

    forbid = list(forbidden_terms or [])
    if isinstance(data.get("forbidden_terms"), list):
        forbid.extend(str(x) for x in data["forbidden_terms"])
    forbid = sorted({t.strip() for t in forbid if t.strip()})

    errors: list[str] = []
    warnings: list[str] = []
    key_hex = "#ff00ff" if key == "magenta" else "#00ff00"

    for j in jobs:
        jid = j["id"]
        txt = j["prompt"]
        low = txt.lower()
        dur = j["duration"]

        if len(txt.strip()) < 40:
            errors.append(f"{jid}: prompt too short ({len(txt.strip())} chars)")
        if not isinstance(dur, (int, float)) or not (min_dur <= dur <= max_dur):
            errors.append(f"{jid}: duration {dur!r} outside [{min_dur}, {max_dur}]s")

        # Required chroma-key background contract
        if key not in low and key_hex not in low:
            errors.append(f"{jid}: prompt missing chroma-key background keyword ({key} / {key_hex})")
        if not any(w in low for w in ("no shadow", "zero shadow", "no ground shadow", "zero ground shadow", "no floor shadow")):
            warnings.append(f"{jid}: prompt should explicitly forbid ground shadows ('zero ground shadow')")
        if not any(w in low for w in ("no dust", "zero dust")):
            warnings.append(f"{jid}: prompt should explicitly forbid dust clouds ('zero dust clouds')")

        # Required locked-camera contract
        if not any(w in low for w in ("locked", "static camera", "fixed camera")):
            errors.append(f"{jid}: prompt missing locked/static camera directive")
        if not any(w in low for w in ("no zoom", "zero zoom")) or not any(w in low for w in ("no pan", "zero pan")):
            warnings.append(f"{jid}: prompt should forbid both pan and zoom ('zero pan, zero zoom')")

        # Warn if contradictory positive occurrence of forbidden era/genre term appears
        hits = find_positive_forbidden_hits(txt, forbid)
        if hits:
            errors.append(f"{jid}: POSITIVE occurrence of forbidden term(s): {hits}")

        # Warn if missing audio-silence token (saves wasted audio generation on some omni models)
        if "silent" not in low and "no audio" not in low:
            warnings.append(f"{jid}: consider appending 'Silent, no audio needed.'")

        # File existence check
        if check_files:
            for side in ("first", "last"):
                raw_p = j[side]
                if not raw_p:
                    errors.append(f"{jid}: missing '{side}' plate path")
                    continue
                pp = Path(raw_p)
                if not pp.is_absolute() and base_dir is not None:
                    pp = base_dir / pp
                if not pp.is_file():
                    errors.append(f"{jid}: missing {side} plate file: {pp}")

    return errors, warnings, len(jobs)


def main() -> int:
    ap = argparse.ArgumentParser(description="Lint AI sprite video prompt specs before burning quota")
    ap.add_argument("--specs", type=Path, required=True)
    ap.add_argument("--key", choices=["magenta", "green"], default="magenta")
    ap.add_argument("--forbid", default="", help="Comma-separated forbidden era/genre terms")
    ap.add_argument("--check-files", action="store_true", help="Verify all referenced input plates exist")
    ap.add_argument("--base-dir", type=Path, default=None, help="Base dir for resolving relative plate paths")
    ap.add_argument("--strict", action="store_true", help="Treat warnings as failures")
    args = ap.parse_args()

    data = load_json(args.specs)
    forbid = [t.strip() for t in args.forbid.split(",") if t.strip()]
    base_dir = args.base_dir or args.specs.resolve().parent
    errors, warnings, total = lint_specs(
        data,
        key=args.key,
        forbidden_terms=forbid,
        check_files=args.check_files,
        base_dir=base_dir,
    )
    for w in warnings:
        print(f"[WARN] {w}")
    for e in errors:
        print(f"[FAIL] {e}", file=sys.stderr)
    print(f"[SUMMARY] Linted {total} job(s): {len(errors)} error(s), {len(warnings)} warning(s)")
    if errors or (args.strict and warnings):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
