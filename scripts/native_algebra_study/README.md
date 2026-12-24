# Reproduce the finite algebra study
Run from repository root with Python 3.12 and torch 2.6.0 CPU, no datasets downloaded.
```sh
export PYTHONPATH="$PWD/src:$PYTHONPATH"
cd scripts/native_algebra_study
cp trace-manifest.json /tmp/expected-trace-manifest.json
python program_trace.py
cmp trace-manifest.json /tmp/expected-trace-manifest.json
cd stage2
cp stage2-manifest.json /tmp/expected-stage2-manifest.json
python trace_states.py
cmp stage2-manifest.json /tmp/expected-stage2-manifest.json
python -m unittest test_algebra_generalization.py
cat jobs.txt | xargs -P 4 -n4 sh -c 'OMP_NUM_THREADS=1 python algebra_generalization.py "$@" --steps 600' _
cat cont-jobs.txt | xargs -P 4 -n4 sh -c 'OMP_NUM_THREADS=1 python algebra_anchored.py "$@" --steps 400' _
python summarize_algebra.py
```
Each continuation checks the corresponding local CE checkpoint SHA. Never upload checkpoints to the public repository. The generated JSONL is artificial bounded program syntax; no formal corpus dependency. The actual study used the original local functions in the study scripts; the new agi_ai.algebra_constraints module reproduces their structure loss and proof sequence, with stronger explicit certificate replay tests. No deployment behavior changed.
