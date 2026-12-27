# GitHub batch executor

`scripts/github_batch.py` implements the repository's bounded-concurrency Git Data API write path.

## Guarantees

1. Independent blob creation runs through a bounded thread pool (default: 6 workers).
2. Results preserve manifest order; tree creation waits for all blobs.
3. Tree creation, commit creation, and ref update execute in dependency order.
4. The current branch head is read before work and checked again immediately before ref mutation.
5. Transient API failures (429, selected 5xx, and exhausted rate-limit 403) use bounded exponential backoff with jitter.
6. The module uses only the Python standard library; orchestration is tested offline with a fake client.

## Usage

Create a UTF-8 JSON manifest mapping repository-relative paths to file contents:

```json
{
  "docs/generated.md": "# Generated\n",
  "src/generated.py": "VALUE = 1\n"
}
```

Then run from the repository root:

```bash
export GITHUB_TOKEN="<token with repository contents write access>"
export GITHUB_REPOSITORY="owner/repository"
python scripts/github_batch.py manifest.json --branch "feature/batch-update" --message "chore: batch update"
```

The target branch must already exist. Prefer a newly created, dedicated feature branch for each batch. The adapter performs a preflight head comparison but GitHub's REST ref-update endpoint does not provide atomic compare-and-swap; therefore this is not equivalent to Git's atomic `--force-with-lease`. The separate ChatGPT GitHub connector update-ref operation supports an expected-SHA lease and should be used when that stronger guarantee is required.

## Initial tuning

Use 8 concurrent reads and 6 concurrent blob writes as measured starting points. Increase only while tracking latency, rate-limit responses, and failure rate. Keep tree, commit, and ref operations sequential.
