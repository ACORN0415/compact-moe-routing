"""Regenerate the section index of the results README between its two markers."""

import re
from pathlib import Path

README = Path("results/rtx3080/routing-storage/README.md")
START, END = "<!-- contents:start -->", "<!-- contents:end -->"


def anchor(title):
    """GitHub's heading anchor: lower case, punctuation dropped, spaces to hyphens."""
    kept = "".join(c for c in title.lower() if c.isalnum() or c in " -_")
    return kept.replace(" ", "-")


def main():
    text = README.read_text()
    body = re.sub(re.escape(START) + ".*?" + re.escape(END) + "\n\n", "", text, flags=re.S)
    titles = [line[3:] for line in body.splitlines() if line.startswith("## ") and line != "## Summary"]
    seen = {}
    lines = [START, "## Contents", ""]
    for title in titles:
        name = anchor(title)
        count = seen.get(name, 0)
        seen[name] = count + 1
        lines.append(f"- [{title}](#{name if not count else f'{name}-{count}'})")
    lines += ["", END, "", ""]
    marker = "## Summary"
    README.write_text(body.replace(marker, "\n".join(lines) + marker, 1))
    print(len(titles), "sections indexed")


if __name__ == "__main__":
    main()
