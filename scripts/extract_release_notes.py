#!/usr/bin/env python3
"""Extract GitHub release notes from CHANGELOG.md with git-log fallback."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path


def run_git(args: list[str]) -> str | None:
    """Run a git command and return stripped stdout on success, or None."""
    proc = subprocess.run(
        ["git", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def tag_exists(tag: str) -> bool:
    """Return True if the exact tag ref exists in the local git repository."""
    return run_git(["rev-parse", "-q", "--verify", f"refs/tags/{tag}"]) is not None


def find_previous_tag(tag: str) -> str | None:
    """Find the most recent v* release tag strictly preceding `tag`."""
    if tag_exists(tag):
        prev = run_git(["describe", "--tags", "--abbrev=0", "--match", "v*", f"{tag}^"])
        if prev:
            return prev

    raw = run_git(["tag", "--list", "v*", "--sort=-v:refname"])
    if not raw:
        return None
    tags = [line.strip() for line in raw.splitlines() if line.strip()]
    if tag in tags:
        idx = tags.index(tag)
        return tags[idx + 1] if idx + 1 < len(tags) else None
    return tags[0] if tags else None


def extract_changelog_section(changelog_path: Path, version: str) -> str | None:
    """Extract the markdown body for `version` (without heading) from CHANGELOG.md."""
    if not changelog_path.is_file():
        return None

    lines = changelog_path.read_text(encoding="utf-8").splitlines()
    heading_re = re.compile(rf"^##\s+\[?v?{re.escape(version)}\]?(?:\s|$|-)")
    next_section_re = re.compile(r"^##\s+")
    link_ref_re = re.compile(r"^\[[^\]]+\]:\s+https?://")

    start_idx: int | None = None
    for idx, line in enumerate(lines):
        if heading_re.match(line.strip()):
            start_idx = idx + 1
            break

    if start_idx is None:
        return None

    collected: list[str] = []
    for line in lines[start_idx:]:
        stripped = line.strip()
        if next_section_re.match(stripped) or link_ref_re.match(stripped):
            break
        collected.append(line)

    body = "\n".join(collected).strip()
    return body or None


def build_git_fallback_notes(tag: str, prev_tag: str | None) -> str:
    """Build concise bulleted commit notes when CHANGELOG.md lacks the version."""
    target_ref = tag if tag_exists(tag) else "HEAD"
    rev_range = f"{prev_tag}..{target_ref}" if prev_tag else target_ref
    log = run_git(["log", "--no-merges", "--pretty=format:- %s (%h)", rev_range])
    if log:
        return f"### What's Changed\n\n{log}"
    return "### What's Changed\n\n- Maintenance release."


def format_release_notes(tag: str, repo: str, changelog_path: Path) -> str:
    """Produce formatted markdown release notes with Full Changelog footer."""
    norm_tag = tag if tag.startswith("v") else f"v{tag}"
    version = norm_tag.lstrip("v")

    prev_tag = find_previous_tag(norm_tag)
    body = extract_changelog_section(changelog_path, version)
    if body is None:
        body = build_git_fallback_notes(norm_tag, prev_tag)

    if prev_tag:
        compare_url = f"https://github.com/{repo}/compare/{prev_tag}...{norm_tag}"
    else:
        compare_url = f"https://github.com/{repo}/commits/{norm_tag}"

    footer = f"**Full Changelog**: {compare_url}"
    if "**Full Changelog**:" in body:
        return f"{body}\n"
    return f"{body}\n\n{footer}\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract release notes for a git tag from CHANGELOG.md."
    )
    parser.add_argument("tag", help="Release tag name (e.g. v1.0.2)")
    parser.add_argument(
        "--repo",
        default="Gak88/GaleCFD",
        help="GitHub repository slug owner/name (default: Gak88/GaleCFD)",
    )
    parser.add_argument(
        "--changelog",
        default="CHANGELOG.md",
        type=Path,
        help="Path to CHANGELOG.md (default: CHANGELOG.md)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output markdown file path (prints to stdout if omitted)",
    )
    args = parser.parse_args(argv)

    notes = format_release_notes(args.tag, args.repo, args.changelog)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(notes, encoding="utf-8")
    else:
        sys.stdout.write(notes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
