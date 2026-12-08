# Local training harness

The training harness runs either exact-budget candidate on a local UTF-8 text file. It trains next-byte prediction only; this is an engineering smoke test and language-model baseline, not a complete AGI training recipe.

## Install

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
```

For CUDA or other accelerators, install the matching PyTorch build from the official PyTorch selector instead of the CPU wheel.

## Run

```bash
python scripts/train_byte_lm.py --candidate a --text ./corpus.txt --steps 1000 --sequence-length 128 --batch-size 16 --seed 17 --checkpoint ./runs/a-seed17.pt
python scripts/train_byte_lm.py --candidate b --text ./corpus.txt --steps 1000 --sequence-length 128 --batch-size 16 --seed 17 --checkpoint ./runs/b-seed17.pt
```

Use the same corpus, number of update steps, batch size, sequence length, optimizer settings, and seeds for a fair A/B comparison. For a strict compute match, additionally measure and equalize actual FLOPs or wall-clock budgets; equal update counts alone are not sufficient.

The script records loss in nats per byte, bits per byte, processed bytes per second, candidate ID, seed, parameter count, model weights, optimizer state, and configuration in the checkpoint. Corpus provenance, train/validation split, deduplication, and hardware details must be recorded separately with each experiment.

## Important limits

- Random training chunks reset recurrent state and memory at each chunk boundary; this is truncated-context training, not persistent document memory.
- The current script does not implement a validation loop, scheduler, distributed training, or multi-task cognitive objectives.
- Do not compare bits/byte across different corpora or tokenization schemes as if they were directly interchangeable.
- Do not infer reasoning, causal learning, planning, or general intelligence from next-byte loss.
