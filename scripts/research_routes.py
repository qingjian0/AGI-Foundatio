"""Find integrated files and frozen snapshots by PR or keyword."""
import argparse
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "research"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default="")
    parser.add_argument("--files", action="store_true")
    args = parser.parse_args()
    paths = []
    for part in sorted(root.glob("pr-paths-*.json")):
        paths.extend(json.loads(part.read_text(encoding="utf-8")))
    for pr in json.loads((root / "pr-index.json").read_text(encoding="utf-8")):
        number = pr["number"]
        q = args.query.lower().lstrip("#")
        matches = [p if not owner else f"research/pr-snapshots/{owner}/{p}.snapshot"
                   for p, owner, sources in paths if number in sources]
        if q.isdigit():
            if int(q) != number:
                continue
        elif q not in (pr["title"] + " " + " ".join(matches)).lower():
            continue
        status = "merged" if pr["merged"] else pr["state"]
        print(number, status, pr["base"], pr["head_sha"], pr["title"])
        if args.files:
            for path in matches:
                print(" ", path)


if __name__ == "__main__":
    main()
