#!/usr/bin/env python3
"""Collect new Mistral release notes for the nightly client review."""

import html.parser
import os
from pathlib import Path
import re
import sys
import urllib.request

ORIGIN = "https://docs.mistral.ai"
INDEX = "/resources/release-notes"
BASELINE = Path(".github/mistral-release-notes.txt")
SLUG = re.compile(r"/resources/release-notes/[a-zA-Z0-9][a-zA-Z0-9-]*\Z")


class Links(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = set()

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href", "")
            if SLUG.fullmatch(href):
                self.paths.add(href)


def fetch(path):
    request = urllib.request.Request(ORIGIN + path, headers={"User-Agent": "mistralai-go-release-monitor"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read(2_000_001).decode("utf-8")


def main():
    parser = Links()
    parser.feed(fetch(INDEX))
    if not parser.paths:
        raise ValueError("No release-note links found; the index may have changed")
    if sys.argv[1:] == ["--baseline"]:
        BASELINE.write_text("\n".join(sorted(parser.paths)) + "\n")
        return
    previous = set(BASELINE.read_text().splitlines())
    if not previous:
        raise ValueError("The release-note baseline is empty")
    new = sorted(parser.paths - previous)
    if not new:
        return
    # Keep old links even if Mistral later removes them from the index.
    temp = Path(os.environ["RUNNER_TEMP"])
    (temp / "mistral-baseline.txt").write_text("\n".join(sorted(previous | parser.paths)) + "\n")
    notes = []
    for path in new:
        content = fetch(path + ".md")
        if not content.startswith("# ") or len(content) > 2_000_000:
            raise ValueError(f"Invalid release note: {path}")
        notes.append(f"Source: {ORIGIN}{path}\n\n{content}")
    (temp / "mistral-notes.md").write_text("\n\n---\n\n".join(notes))
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        output.write("new=true\n")


if __name__ == "__main__":
    main()
