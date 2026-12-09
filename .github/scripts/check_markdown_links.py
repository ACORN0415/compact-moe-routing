"""Check that relative links in tracked Markdown files point at existing paths.

External URLs and in-page anchors are not checked. Links listed in
.github/known-broken-links.txt as "file: target" lines are reported without
failing the run. Run from anywhere:
    python .github/scripts/check_markdown_links.py
"""

import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]
KNOWN = ROOT / ".github" / "known-broken-links.txt"
FENCE = re.compile(r"^\s*(```|~~~)")
INLINE_CODE = re.compile(r"`[^`\n]*`")
# [text](target) and ![alt](target); the target may be <bracketed> and may carry a "title".
INLINE_LINK = re.compile(r"\[(?:[^\[\]]|\[[^\[\]]*\])*\]\(\s*(<[^>\n]*>|[^\s()]*(?:\([^\s()]*\)[^\s()]*)*)(?:\s+[\"'(][^\n]*?[\"')])?\s*\)")
REFERENCE = re.compile(r"^\s{0,3}\[[^\]\n]+\]:\s*(<[^>\n]*>|\S+)")
SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")


def markdown_files():
    listed = subprocess.run(["git", "ls-files", "-z", "--", "*.md"], cwd=ROOT, capture_output=True, check=True)
    return [ROOT / name for name in listed.stdout.decode().split("\0") if name]


def targets(path):
    fence = None
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        marker = FENCE.match(line)
        if marker:
            if fence is None:
                fence = marker.group(1)
            elif fence == marker.group(1):
                fence = None
            continue
        if fence is not None:
            continue
        line = INLINE_CODE.sub("", line)
        reference = REFERENCE.match(line)
        if reference:
            yield number, reference.group(1)
        for match in INLINE_LINK.finditer(line):
            yield number, match.group(1)


def known_broken():
    if not KNOWN.exists():
        return set()
    lines = (line.strip() for line in KNOWN.read_text(encoding="utf-8").splitlines())
    return {line for line in lines if line and not line.startswith("#")}


def main():
    files = markdown_files()
    known = known_broken()
    checked = 0
    broken = []
    excused = set()
    for path in files:
        for number, target in targets(path):
            target = target.strip("<>").strip()
            if not target or target.startswith("#") or target.startswith("//") or SCHEME.match(target):
                continue
            name = unquote(target.split("#", 1)[0].split("?", 1)[0])
            if not name:
                continue
            resolved = ROOT / name.lstrip("/") if name.startswith("/") else path.parent / name
            checked += 1
            if resolved.exists():
                continue
            entry = f"{path.relative_to(ROOT).as_posix()}: {target}"
            if entry in known:
                excused.add(entry)
            else:
                broken.append(f"{path.relative_to(ROOT).as_posix()}:{number}: {target}")
    for line in broken:
        print("broken", line)
    for entry in sorted(excused):
        print("known ", entry)
    for entry in sorted(known - excused):
        print("stale ", entry, "(listed in known-broken-links.txt but no longer broken)")
    print(f"{len(files)} Markdown files, {checked} relative links, {len(broken)} broken, {len(excused)} known broken")
    sys.exit(1 if broken else 0)


if __name__ == "__main__":
    main()
