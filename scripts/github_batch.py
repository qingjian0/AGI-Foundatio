"""Bounded-concurrency GitHub Git Data API batch writer.

The orchestration layer is transport-injected so it can be tested offline.
The REST adapter uses a preflight expected-head check before updating a ref.
GitHub's REST ref update endpoint does not expose an atomic compare-and-swap
parameter; use a fresh, dedicated branch for writes from this adapter.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


class GitDataClient(Protocol):
    def create_blob(self, content: str) -> str: ...
    def create_tree(self, entries: list[dict[str, Any]], base_tree: str) -> str: ...
    def create_commit(self, message: str, tree_sha: str, parent_sha: str) -> str: ...
    def get_ref(self, branch: str) -> str: ...
    def get_commit_tree(self, commit_sha: str) -> str: ...
    def update_ref(self, branch: str, commit_sha: str) -> None: ...


@dataclass(frozen=True)
class BatchResult:
    parent_sha: str
    commit_sha: str
    tree_sha: str
    files_written: int
    blob_seconds: float
    total_seconds: float


def bounded_map(function: Any, items: list[Any], workers: int) -> list[Any]:
    """Map independent operations concurrently while preserving input order."""
    if workers < 1:
        raise ValueError("workers must be >= 1")
    if not items:
        return []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(function, items))


def commit_files(
    client: GitDataClient,
    branch: str,
    files: dict[str, str],
    message: str,
    blob_workers: int = 6,
) -> BatchResult:
    """Write file blobs concurrently, then tree, commit, and branch ref in order."""
    if not files:
        raise ValueError("files must not be empty")
    if any(not path or path.startswith("/") or ".." in Path(path).parts for path in files):
        raise ValueError("file paths must be relative and must not traverse parents")

    started = time.perf_counter()
    parent_sha = client.get_ref(branch)
    base_tree = client.get_commit_tree(parent_sha)
    paths = list(files)
    blob_started = time.perf_counter()
    blob_shas = bounded_map(
        lambda path: client.create_blob(files[path]),
        paths,
        workers=blob_workers,
    )
    blob_seconds = time.perf_counter() - blob_started
    entries = [
        {"path": path, "mode": "100644", "type": "blob", "sha": sha}
        for path, sha in zip(paths, blob_shas, strict=True)
    ]
    tree_sha = client.create_tree(entries, base_tree)
    commit_sha = client.create_commit(message, tree_sha, parent_sha)

    # Re-read immediately before mutation. This is a preflight guard, not an
    # atomic CAS; a dedicated branch prevents normal concurrent writers.
    current_sha = client.get_ref(branch)
    if current_sha != parent_sha:
        raise RuntimeError(
            f"branch moved during batch: expected {parent_sha}, found {current_sha}"
        )
    client.update_ref(branch, commit_sha)
    return BatchResult(
        parent_sha=parent_sha,
        commit_sha=commit_sha,
        tree_sha=tree_sha,
        files_written=len(files),
        blob_seconds=blob_seconds,
        total_seconds=time.perf_counter() - started,
    )


class GitHubRestClient:
    """Small stdlib-only GitHub REST adapter with bounded retry/backoff."""

    def __init__(self, repository: str, token: str, timeout: float = 30.0, retries: int = 4):
        self.base = f"https://api.github.com/repos/{repository}"
        self.token = token
        self.timeout = timeout
        self.retries = retries

    def request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        for attempt in range(self.retries + 1):
            request = urllib.request.Request(
                self.base + path,
                data=body,
                method=method,
                headers={
                    "Accept": "application/vnd.github+json",
                    "Authorization": f"Bearer {self.token}",
                    "X-GitHub-Api-Version": "2022-11-28",
                    "Content-Type": "application/json",
                    "User-Agent": "agi-foundatio-batch-executor",
                },
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as error:
                retryable = error.code in (429, 500, 502, 503, 504) or (
                    error.code == 403 and error.headers.get("X-RateLimit-Remaining") == "0"
                )
                if not retryable or attempt >= self.retries:
                    detail = error.read().decode("utf-8", errors="replace")
                    raise RuntimeError(f"GitHub API {method} {path}: {error.code}: {detail}") from error
                retry_after = error.headers.get("Retry-After")
                delay = float(retry_after) if retry_after else min(8.0, 0.5 * (2**attempt))
                time.sleep(delay + random.uniform(0.0, 0.15))
        raise RuntimeError("unreachable retry state")

    def create_blob(self, content: str) -> str:
        return self.request("POST", "/git/blobs", {"content": content, "encoding": "utf-8"})["sha"]

    def create_tree(self, entries: list[dict[str, Any]], base_tree: str) -> str:
        return self.request(
            "POST", "/git/trees", {"base_tree": base_tree, "tree": entries}
        )["sha"]

    def create_commit(self, message: str, tree_sha: str, parent_sha: str) -> str:
        return self.request(
            "POST",
            "/git/commits",
            {"message": message, "tree": tree_sha, "parents": [parent_sha]},
        )["sha"]

    def get_ref(self, branch: str) -> str:
        encoded = urllib.parse.quote(branch, safe="/")
        return self.request("GET", f"/git/ref/heads/{encoded}")["object"]["sha"]

    def get_commit_tree(self, commit_sha: str) -> str:
        return self.request("GET", f"/git/commits/{commit_sha}")["tree"]["sha"]

    def update_ref(self, branch: str, commit_sha: str) -> None:
        encoded = urllib.parse.quote(branch, safe="/")
        self.request(
            "PATCH",
            f"/git/refs/heads/{encoded}",
            {"sha": commit_sha, "force": False},
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSON object mapping repository paths to UTF-8 contents")
    parser.add_argument("--repository", default=os.getenv("GITHUB_REPOSITORY"))
    parser.add_argument("--branch", required=True)
    parser.add_argument("--message", default="chore: batch update files")
    parser.add_argument("--blob-workers", type=int, default=6)
    args = parser.parse_args()
    token = os.getenv("GITHUB_TOKEN")
    if not args.repository or not token:
        parser.error("set GITHUB_REPOSITORY and GITHUB_TOKEN, or pass --repository")
    files = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not isinstance(files, dict) or not all(
        isinstance(path, str) and isinstance(content, str) for path, content in files.items()
    ):
        parser.error("manifest must be a JSON object of string paths to string contents")
    result = commit_files(
        GitHubRestClient(args.repository, token),
        args.branch,
        files,
        args.message,
        args.blob_workers,
    )
    print(json.dumps(result.__dict__, indent=2))


if __name__ == "__main__":
    main()
