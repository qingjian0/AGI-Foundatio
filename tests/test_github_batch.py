from __future__ import annotations

import pytest

from scripts.github_batch import bounded_map, commit_files


class FakeClient:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.head = "parent"
        self.updated_to: str | None = None

    def create_blob(self, content: str) -> str:
        self.calls.append(f"blob:{content}")
        return f"blob-{content}"

    def create_tree(self, entries, base_tree):
        self.calls.append("tree")
        assert base_tree == "base-tree"
        assert len(entries) in (1, 2)
        assert {entry["path"] for entry in entries} <= {"a.txt", "b.txt"}
        return "tree-sha"

    def create_commit(self, message, tree_sha, parent_sha):
        self.calls.append("commit")
        assert message == "batch"
        assert tree_sha == "tree-sha"
        assert parent_sha == "parent"
        return "commit-sha"

    def get_ref(self, branch):
        self.calls.append("get-ref")
        return self.head

    def get_commit_tree(self, commit_sha):
        self.calls.append("get-tree")
        assert commit_sha == "parent"
        return "base-tree"

    def update_ref(self, branch, commit_sha):
        self.calls.append("update-ref")
        self.updated_to = commit_sha


def test_bounded_map_preserves_input_order() -> None:
    assert bounded_map(lambda value: value * 2, [3, 1, 2], workers=3) == [6, 2, 4]


def test_bounded_map_rejects_zero_workers() -> None:
    with pytest.raises(ValueError, match="workers"):
        bounded_map(str, ["x"], workers=0)


def test_commit_files_writes_blobs_then_tree_commit_ref() -> None:
    client = FakeClient()
    result = commit_files(client, "feature/batch", {"a.txt": "A", "b.txt": "B"}, "batch", 2)
    assert result.files_written == 2
    assert result.parent_sha == "parent"
    assert result.commit_sha == "commit-sha"
    assert client.calls.index("tree") > max(
        index for index, call in enumerate(client.calls) if call.startswith("blob:")
    )
    assert client.calls.index("commit") < client.calls.index("update-ref")
    assert client.updated_to == "commit-sha"


def test_commit_files_aborts_if_branch_moves_before_update() -> None:
    client = FakeClient()
    original_get_ref = client.get_ref
    reads = 0

    def moving_ref(branch):
        nonlocal reads
        reads += 1
        if reads == 2:
            client.head = "someone-elses-commit"
        return original_get_ref(branch)

    client.get_ref = moving_ref
    with pytest.raises(RuntimeError, match="branch moved"):
        commit_files(client, "feature/batch", {"a.txt": "A"}, "batch")
    assert client.updated_to is None


@pytest.mark.parametrize("path", ["/absolute.txt", "../escape.txt", "dir/../escape.txt"])
def test_commit_files_rejects_unsafe_paths(path: str) -> None:
    with pytest.raises(ValueError, match="relative"):
        commit_files(FakeClient(), "feature/batch", {path: "x"}, "batch")


def test_commit_files_rejects_empty_batch() -> None:
    with pytest.raises(ValueError, match="empty"):
        commit_files(FakeClient(), "feature/batch", {}, "batch")
