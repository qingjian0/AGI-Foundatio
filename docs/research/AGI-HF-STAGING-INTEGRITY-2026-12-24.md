# Offline staging-to-assembly integrity gate

Parent: c3eba957dc01fd73d3508d256ddc05c7711168fc. Earlier exporter recorded
per-config counts, source provenance and staging SHA, but downstream staging
audit and assembly did not check the new sidecar. A changed or stale staged
file (especially a tail beyond the assembly quota) could pass unrelated
checks. This change ensures reviewed release preparation requires the v2
export manifest for every staged source. CLI audit with production registry
also requires it. Legacy custom fixture paths without a review packet remain
available for historical unit tests; a present sidecar is always verified.
The approval/review gate still runs before production inbox access.

- Export v2 binds the exact current approval record (canonical record SHA-256
  plus approval ID), source dataset/revision/config selector/split and actual
  filenames. It embeds exact UTF-8 config plan/inventory documents and their
  byte fingerprints, including the known pinned FineWeb2 inventory.
- Offline verifier reuses the original config-plan and inventory validation,
  checks selected order, cap and stop-status arithmetic, global counts,
  recorded config coverage and every actual JSONL row's provenance/order,
  UTF-8 text bytes and full-file SHA-256. Duplicate JSON keys and nonfinite
  constants fail. Current approval revocation/staleness fails.
- Assembly consumes a second exact raw-byte digest across all rows, including
  those after a source quota has been met. Digest mismatch aborts before
  mixing/releasing output. Release source stats retain the verified export
  manifest hash, staging hash, approval binding and coverage evidence.
- These checks prove consistency with the reviewed record and frozen files,
  not cryptographically authenticated origin or independent legal review.
  Exporter evidence cannot approve sources. Legacy pre-v2 sidecars require
  re-export/revalidation; no actual staging was present.

## Verification

87 test cases, 37 subtests passed locally, including malformed provenance,
forged row SHA with wrong pinned configuration, re-fingerprinted wrong
inventory, stale/revoked approval, altered caps, duplicate keys, no sidecar,
and valid synthetic reviewed preparation. Mutation of a tail row after
preflight verification aborts assembly and leaves no published corpus/manifest.
Full bounded 1,868-config fixture: 5,604 synthetic upstream pulls, exactly
3,736 verified fixture records, 11,208 text bytes.

Independent offline 100,000-row synthetic streaming profile with the real
1,868-config *metadata* universe and eight selected fixture configs:
62,611,120 JSONL bytes / 24,900,000 text bytes; exporter 0.893 s,
whole-file verifier 0.759 s (~78.69 MiB/s), process peak RSS 23,461,888 bytes.
No dataset records downloaded. Source approval object exists only in synthetic
fixture memory; never written to actual registry or approval ledger.
Actual production-registry empty-inbox audit: 0/14 approved, 0/14 staged,
0 bytes assembled, exit 2. These measurements are integrity/engineering only.

Run the regression workflow or python -m scripts.profile_hf_staging_integrity
for the offline profile. Raw fixtures are temporary. The existing exact-byte
assembler still truncates/pads and mixes block boundaries; this change does
not establish document-level isolation or a valid production training release.
Next integrate the already-tested whole-document joint quota/dedup solver,
document-level split/contamination contract, and require export verification
evidence in the training release validator. No source approval substituted.
