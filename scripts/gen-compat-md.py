#!/usr/bin/env python3
"""Generate docs/compat.md from data/compat.json."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "compat.json"
OUT = ROOT / "docs" / "compat.md"


def load():
    with open(DATA) as f:
        return json.load(f)


def status_rank(statuses, status):
    try:
        return statuses.index(status)
    except ValueError:
        return -1


def md_escape(text):
    """Escape pipe characters for Markdown table cells."""
    return text.replace("|", "\\|") if text else ""


def generate(data):
    statuses = data["statuses"]
    hardware = data["testHardware"]
    entries = data["entries"]

    sorted_entries = sorted(
        entries,
        key=lambda e: (-status_rank(statuses, e["status"]), e["title"]),
    )

    lines = []
    lines.append("# Compatibility")
    lines.append("")
    lines.append("Status, lowest to highest:")
    lines.append("")
    for s in statuses:
        lines.append(f"- **{s}**: {STATUS_DESCRIPTIONS[s]}")
    lines.append("")
    lines.append(
        f"Every entry was measured on a {hardware};"
        " speeds and frame rates are that machine's."
    )
    lines.append("")

    lines.append("| Title | Title ID | Version | Status | How far it gets | Measured |")
    lines.append("|---|---|---|---|---|---|")
    for e in sorted_entries:
        status = e["status"] or ""
        notes = md_escape(e.get("notes") or "")
        lines.append(
            f"| {e['title']} | {e['titleId']} | {e['version']}"
            f" | {status} | {notes} | {e['measured']} |"
        )
    lines.append("")

    return "\n".join(lines)


STATUS_DESCRIPTIONS = {
    "Fails": "no frame; it faults, exits or stalls first.",
    "Boots": "presents frames but never reaches its menus.",
    "Menus": "reaches its menus or main screen.",
    "In-game": "reaches gameplay.",
    "Playable": "in-game in the browser at a usable speed, with working input.",
}


def main():
    data = load()
    md = generate(data)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(md)
    print(f"Wrote {OUT}")

    # Summary
    statuses = data["statuses"]
    counts = {}
    for e in data["entries"]:
        s = e["status"] or "(no status)"
        counts[s] = counts.get(s, 0) + 1
    parts = []
    for s in statuses:
        if s in counts:
            parts.append(f"{counts[s]} {s}")
    if "(no status)" in counts:
        parts.append(f"{counts['(no status)']} unlabeled")
    print(f"  {len(data['entries'])} entries: {', '.join(parts)}")


if __name__ == "__main__":
    main()
