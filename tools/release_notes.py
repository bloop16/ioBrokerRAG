#!/usr/bin/env python3
"""Print the CHANGELOG.md section of one version, for the GitHub release.

    tools/release_notes.py 0.5.0 [CHANGELOG.md]

Exits 1 when the section is missing, so the release workflow stops instead of publishing an empty release.
"""
import sys
from pathlib import Path


def section(text: str, version: str) -> str:
    lines, out, inside = text.splitlines(), [], False
    for line in lines:
        if line.startswith("## "):
            if inside:
                break
            inside = line[3:].strip().split()[0] == version
            continue
        if inside:
            out.append(line)
    return "\n".join(out).strip()


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    version = sys.argv[1].lstrip("v")
    path = Path(sys.argv[2] if len(sys.argv) > 2 else "CHANGELOG.md")
    notes = section(path.read_text(encoding="utf-8"), version)
    if not notes:
        print(f"no section '## {version}' in {path}", file=sys.stderr)
        return 1
    print(notes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
