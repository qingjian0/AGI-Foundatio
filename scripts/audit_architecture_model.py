"""Audit actual unique trainable tensors in a user-supplied model factory."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Any

from agi_ai.architecture_search import audit_torch_model


def _load_factory(spec: str) -> Any:
    if ":" not in spec:
        raise ValueError("factory must use module.path:callable form")
    module_name, attribute = spec.split(":", maxsplit=1)
    factory = getattr(importlib.import_module(module_name), attribute)
    if not callable(factory):
        raise TypeError(f"{spec} is not callable")
    return factory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factory", required=True, help="Python factory as module:callable")
    parser.add_argument("--config-json", type=Path, help="Optional JSON object passed as kwargs")
    parser.add_argument("--candidate-id", default="unlabelled")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = {}
    if args.config_json:
        config = json.loads(args.config_json.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("--config-json must contain a JSON object")
    model = _load_factory(args.factory)(**config)
    report = audit_torch_model(model, candidate_id=args.candidate_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"candidate={args.candidate_id} "
        f"trainable_parameters={report['trainable_parameters']} "
        f"unique_tensors={report['unique_tensor_count']} "
        f"output={args.output}"
    )


if __name__ == "__main__":
    main()
