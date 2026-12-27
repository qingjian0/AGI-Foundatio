"""Read-only coverage of branch and PR tips against the current Git tree."""
import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path


def git(*args):
    return subprocess.check_output(["git", *args]).decode("utf-8", "surrogateescape")


def inventory():
    if git("rev-parse", "--is-shallow-repository").strip() != "false":
        raise ValueError("fetch full history before auditing branches")
    head = git("rev-parse", "HEAD").strip()
    tree = git("rev-parse", "HEAD^{tree}").strip()
    live = {}
    archived = {}
    for entry in git("ls-tree", "-rz", head).split("\0")[:-1]:
        meta, path = entry.split("\t", 1)
        mode, _, oid = meta.split()
        if path.startswith(("research/pr-snapshots/", "research/branch-snapshots/")):
            archived[path] = oid
        else:
            live[path] = (mode, oid)
    active = {oid for _, oid in live.values()}
    index = json.loads(Path("research/branch-index.json").read_text(encoding="utf-8"))
    names = {sha[:12] for sha in index["tips"]}
    if len(names) != len(index["tips"]):
        raise ValueError("ambiguous tip identifiers")
    for oid, stored, sources in index["objects"]:
        snapshot = Path(f"research/branch-snapshots/{oid[:12]}/{stored}.snapshot")
        if archived.get(str(snapshot)) != oid or not snapshot.is_file():
            raise ValueError(f"missing archived object: {snapshot}")
        if any(t not in names for refs in sources.values() for t in refs):
            raise ValueError(f"unknown source: {snapshot}")
    print("SNAPSHOTS", len(index["objects"]))
    stored_ids = set(archived.values())
    tips = defaultdict(list)
    for row in git("for-each-ref", "--format=%(objectname) %(refname:strip=3)",
                   "refs/remotes/origin").splitlines():
        sha, name = row.split(" ", 1)
        if name not in {"HEAD", "main"}:
            tips[sha].append(name)
    for pr in json.loads(Path("research/pr-index.json").read_text(encoding="utf-8")):
        tips[pr["head_sha"]].append(f"#{pr['number']}")
    report = []
    for sha, names in sorted(tips.items()):
        row = {"sha": sha, "refs": names, "files": []}
        report.append(row)
        try:
            base = git("merge-base", head, sha).strip()
        except subprocess.CalledProcessError:
            row["status"] = "unavailable"
            continue
        if base == sha:
            row["status"] = "ancestor"
            continue
        row["status"] = "diverged"
        # Compute the merge without moving any refs or touching the checkout.
        trial = subprocess.run(["git", "merge-tree", "--write-tree", head, sha],
                               stdout=subprocess.PIPE, check=False)
        if trial.returncode not in (0, 1):
            trial.check_returncode()
        if trial.returncode:
            row["merge"] = "conflict"
        elif trial.stdout.splitlines()[0].decode() == tree:
            row["merge"] = "unchanged"
        else:
            row["merge"] = "changes"
        delta = git("diff", "--raw", "--no-abbrev", "--no-renames", "-z", base, sha).split("\0")
        for i in range(0, len(delta) - 1, 2):
            _, mode, _, oid, change = delta[i].split()
            path = delta[i + 1]
            if change == "D":
                status = "deletion"
            elif live.get(path) == (mode, oid):
                status = "exact"
            elif oid in active:
                status = "other_path_or_mode"
            elif oid in stored_ids:
                status = "snapshot"
            else:
                status = "unmatched"
            row["files"].append([path, mode, oid, status])
    return {"head": head, "tips": report}


def review_paths(data, pinned):
    """Group unresolved PR versions by path and blob, preserving every source."""
    by_sha = defaultdict(list)
    for pr in pinned:
        if pr["state"] == "open":
            by_sha[pr["head_sha"]].append(pr["number"])
    current = {}
    for entry in git("ls-tree", "-rz", data["head"]).split("\0")[:-1]:
        meta, path = entry.split("\t", 1)
        current[path] = meta.split()[-1]
    grouped = defaultdict(list)
    for row in data["tips"]:
        if not by_sha.get(row["sha"]):
            continue
        for path, mode, oid, status in row["files"]:
            if status != "exact":
                grouped[path, mode, oid, status].extend(by_sha[row["sha"]])
    return [[path, mode, oid, current.get(path), status, sorted(ids)]
            for (path, mode, oid, status), ids in sorted(grouped.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--list-unmatched", action="store_true")
    args = parser.parse_args()
    data = inventory()
    pinned = json.loads(Path("research/pr-index.json").read_text(encoding="utf-8"))
    data["review"] = review_paths(data, pinned)
    if args.list_unmatched:
        for item in data["review"]:
            print("REVIEW", json.dumps(item, separators=(",", ":")))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=1)
    tips = data["tips"]
    missing = set()
    for row in tips:
        if "merge" in row:
            counts = {}
            for _, _, _, status in row["files"]:
                counts[status] = counts.get(status, 0) + 1
            print("TIP", row["sha"], row["merge"], json.dumps(counts), json.dumps(row["refs"]))
        for path, mode, oid, status in row["files"]:
            if status == "unmatched":
                missing.add(oid)
                if args.list_unmatched:
                    print("UNMATCHED", row["sha"], mode, oid, json.dumps(path))
    ancestors = {t["sha"] for t in tips if t["status"] == "ancestor"}
    integrated = sorted(p["number"] for p in pinned if p["head_sha"] in ancestors)
    print("PR_ANCESTORS", integrated)
    stale = [p["number"] for p in pinned if p.get("in_main_history")
             and p["head_sha"] not in ancestors]
    if stale:
        raise ValueError(f"Recorded PR tips missing from main history: {stale}")
    print("COVERAGE", len(tips), "tips", len(missing), "unmatched blobs",
          sum(t["status"] == "unavailable" for t in tips), "unavailable",
          sum(t["status"] == "ancestor" for t in tips), "ancestors")


if __name__ == "__main__":
    main()
