"""Audit parameter counts and search FFN widths for matched-budget variants."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace

from agi_ai.lm100m.model import LMConfig, expected_parameter_count


def closest_ffn_width(base: LMConfig, hidden: int, layers: int, heads: int,
                      target: int, multiple: int = 64) -> dict[str, int]:
    template = replace(base, hidden_size=hidden, n_layers=layers, n_heads=heads,
                       ffn_hidden_size=multiple)
    # Parameter count is linear in FFN width; enumerate a bounded practical range
    # to keep the result transparent and robust to future module changes.
    candidates = range(multiple, 8192 + multiple, multiple)
    width = min(
        candidates,
        key=lambda value: abs(expected_parameter_count(
            replace(template, ffn_hidden_size=value)
        ) - target),
    )
    config = replace(template, ffn_hidden_size=width)
    return {
        "layers": layers,
        "hidden_size": hidden,
        "heads": heads,
        "ffn_hidden_size": width,
        "parameters": expected_parameter_count(config),
        "delta_from_target": expected_parameter_count(config) - target,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=97_632_000)
    parser.add_argument("--vocab-size", type=int, default=16_384)
    args = parser.parse_args()
    base = LMConfig(vocab_size=args.vocab_size)
    report = {
        "target_parameters": args.target,
        "baseline": {
            "layers": base.n_layers,
            "hidden_size": base.hidden_size,
            "heads": base.n_heads,
            "ffn_hidden_size": base.ffn_hidden_size,
            "parameters": expected_parameter_count(base),
        },
        "variants": [
            closest_ffn_width(base, 640, 16, 10, args.target),
            closest_ffn_width(base, 896, 8, 14, args.target),
        ],
        "note": "Parameter matching does not imply FLOPs matching; measure both.",
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
