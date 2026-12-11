# Concurrency benchmark harness

This first version establishes a reproducible local baseline for thread-pool
concurrency. It intentionally does not claim to measure the ChatGPT GitHub
connector, GitHub REST quotas, or GitHub-hosted Actions runners.

## Run

```bash
python -m pip install -e ".[dev]"
python scripts/benchmark_concurrency.py --workload io --tasks 100 --workers 1 2 4 8 --repeats 10 --warmups 2
python scripts/benchmark_concurrency.py --workload cpu --tasks 40 --workers 1 2 4 8 --repeats 10 --warmups 2
```

The JSON report records median wall time, median throughput, median P95 task
latency, minimum success rate, completed tasks, and speedup against the
one-worker baseline. The report is written to
`performance/reports/latest.json` by default.

## Measurement rules

- Keep workload, task count, machine, Python version, and repeat count fixed
  when comparing worker counts.
- Run at least 10 measured repeats after warmups for a decision-grade local
  comparison; preserve the raw report.
- Compare medians and P95 latency, not only peak throughput.
- Treat any run with failures or changing workload as invalid for tuning.
- Thread pools are suitable for overlapping I/O. CPU-bound Python bytecode is
  constrained by the GIL; benchmark process pools or native kernels separately.
- Select remote API concurrency only after measuring that provider's own
  latency, rate-limit responses, retry-after behavior, and error rate.

## Initial operating hypothesis

Use 1/2/4/8 as the sweep, not as a pre-certified optimum. The previous
connector read test observed eight successful parallel reads in one short
sample; that observation is a starting point, not a stable P95 or rate-limit
guarantee. GitHub Actions matrix parallelism is a separate hosted-runner
capacity and must be reported independently.
