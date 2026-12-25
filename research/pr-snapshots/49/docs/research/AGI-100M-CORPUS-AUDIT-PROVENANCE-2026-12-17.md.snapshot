# AGI-100M corpus audit provenance correction

Date: 2026-12-17

## Finding

The existing 600-document human-audit sample artifact was generated from acquisition run 49206377731, not from the later expanded 2B-mixture acquisition run 49860814531. Its report correctly records that provenance, but it must not be represented as an audit of the later corpus expansion.

## Current acquisition selected for the next audit

- Repository: qingjian0/AGI-Foundatio
- Workflow: .github/workflows/mixture-acquisition.yml
- Run: 49860814531
- Commit: 13f5260a87d22168214268ad79eb886f524aec9d
- Conclusion: success
- Artifact: 17030259275 (agi-100m-mixture-expansion-v1)
- Artifact size: 1,505,744,684 bytes
- Artifact digest: sha256:c731557993b77aec911f75f720dcadfc5a7e905372a8828a5dc478561dfaa89f

The audit workflow's default source_run_id is updated to 49860814531. Its provenance verification step still checks repository, workflow path, successful completion, target branch, artifact name, expiry, and SHA-256 digest before sampling.

## Required interpretation

- The old 600-row sample remains valid only for run 49206377731 and its artifact 16714964372.
- The next audit run must produce a new report whose source_provenance.workflow_run_id is 49860814531 and artifact_id is 17030259275.
- The new sample is still a review manifest, not human annotation, rights approval, or training approval.
- Do not freeze the corpus until source rights, privacy, human quality, deduplication, benchmark contamination, split isolation, and tokenizer token accounting are verified.

## References

- Acquisition run: https://github.com/qingjian0/AGI-Foundatio/actions/runs/49860814531
- Existing audit run: https://github.com/qingjian0/AGI-Foundatio/actions/runs/49863342232
- Existing audit artifact: 17029199562
