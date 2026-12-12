# G4.1 B0-B3 overfit pilot

This manually dispatched workflow runs all four retrieval ablation arms in
parallel on seed 17, with a shared 200-step / batch-4 / one-example-per-fact
budget. It uploads one JSON report per arm.

The pilot is a training-dynamics and instrumentation check, not the final
three-seed comparison. Review train exact match, each OOD split, localization,
copy accuracy, unknown routing, context lengths, elapsed time, and parameter
counts before launching the 12-run formal matrix.

The Smoke workflow proves one-step execution only. This pilot supplies the
first multi-step learning evidence. No pass/fail capability threshold is
imposed in this workflow; the reports determine the next experimental gate.
