"""Find integrated files and frozen snapshots by PR or keyword."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "research"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=root.parent, text=True).strip()


def checkout(pr, destination):
    sha = pr["head_sha"]
    if subprocess.run(["git", "cat-file", "-e", sha], cwd=root.parent, check=False).returncode:
        git("fetch", "--no-tags", "origin", f"refs/pull/{pr['number']}/head")
    if git("rev-parse", "--verify", sha + "^{commit}") != sha:
        raise ValueError("PR revision unavailable")
    git("worktree", "add", "--detach", str(destination.resolve()), sha)


def launch(pr, args, matches):
    script = args.run
    if script not in matches or not script.startswith("scripts/") or not script.endswith(".py"):
        raise ValueError("Choose a main Python entry from --files for this PR")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(root.parent / "src"), str(root.parent)])
    command = [sys.executable, script, *args.args]
    meta = {"pr": pr["number"], "source": pr["head_sha"], "main": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain")), "script": script}
    with args.record.open("x", encoding="utf-8") as stream:
        start = time.monotonic()
        result = subprocess.run(command, cwd=root.parent, env=env, check=False)
        meta.update(seconds=time.monotonic() - start, exit_code=result.returncode)
        print(json.dumps(meta), file=stream)
    raise SystemExit(result.returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default="")
    parser.add_argument("--files", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--snapshots", action="store_true", help="Find archived branch versions")
    mode.add_argument("--joint", action="store_true", help="Launch the integrated learning system")
    mode.add_argument("--inventory", type=Path, help="Export per-PR integration coverage")
    mode.add_argument("--checkout", type=Path, help="Restore a pinned PR in a separate worktree")
    mode.add_argument("--run", help="Run an integrated script from this PR on main")
    parser.add_argument("--record", type=Path)
    parser.add_argument("--args", nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()
    if (args.run or args.checkout) and not args.query.lstrip("#").isdigit():
        parser.error("select a single PR number")
    if args.run and not args.record:
        parser.error("--run needs --record")
    if args.joint:
        if not args.record:
            parser.error("--joint needs --record")
        args.run = "scripts/unified_learning.py"
        launch({"number": None, "head_sha": git("rev-parse", "HEAD")}, args, [args.run])
    if args.snapshots:
        index = json.loads((root / "branch-index.json").read_text(encoding="utf-8"))
        names = {sha[:12]: name for sha, name in index["tips"].items()}
        count = 0
        for oid, stored, sources in index["objects"]:
            for path, tips in sources.items():
                labels = [f"{names[t]}@{t}" for t in tips]
                if args.query.lower() in " ".join([oid, path, *labels]).lower():
                    print(path, *labels)
                    if args.files:
                        print(f"  research/branch-snapshots/{oid[:12]}/{stored}.snapshot")
                    count += 1
        if not count:
            parser.error("no matching snapshot")
        return
    found = False
    paths = []
    for part in sorted(root.glob("pr-paths-*.json")):
        paths.extend(json.loads(part.read_text(encoding="utf-8")))
    prs = json.loads((root / "pr-index.json").read_text(encoding="utf-8"))
    if args.inventory:
        report = []
        for pr in prs:
            entries = [p for p, owner, sources in paths if not owner and pr["number"] in sources]
            archived = [f"research/pr-snapshots/{owner}/{p}.snapshot"
                        for p, owner, sources in paths if owner and pr["number"] in sources]
            report.append({**pr, "integrated_paths": entries, "snapshots": archived,
                           "missing": [p for p in entries + archived if not (root.parent / p).is_file()],
                           "scripts": [p for p in entries if p.startswith("scripts/") and p.endswith(".py")]})
        with args.inventory.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
        print(len(report), "PRs,", sum(bool(r["missing"]) for r in report), "with missing paths")
        return
    for pr in prs:
        number = pr["number"]
        q = args.query.lower().lstrip("#")
        matches = [p if not owner else f"research/pr-snapshots/{owner}/{p}.snapshot"
                   for p, owner, sources in paths if number in sources]
        if q.isdigit():
            if int(q) != number:
                continue
        elif q not in (pr["title"] + " " + " ".join(matches)).lower():
            continue
        found = True
        if args.checkout:
            checkout(pr, args.checkout)
        if args.run:
            launch(pr, args, matches)
        status = "merged" if pr["merged"] else pr["state"]
        if pr.get("in_main_history"):
            status += "+main-history"
        print(number, status, pr["base"], pr["head_sha"], pr["title"])
        if args.files:
            for path in matches:
                print(" ", path)
    if not found:
        parser.error("no matching PR")


if __name__ == "__main__":
    main()
