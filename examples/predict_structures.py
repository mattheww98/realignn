#!/usr/bin/env python3
"""Run a trained reALIGNN model on serialized pymatgen structures.

Examples
--------
python examples/predict_structures.py structures.json checkpoint.pt
python examples/predict_structures.py structures.json checkpoint.pt -o results.json

``structures.json`` may contain any of these forms::

    structure.as_dict()
    [structure_1.as_dict(), structure_2.as_dict()]
    [{"id": "sample-1", "structure": structure_1.as_dict()}]
    {"sample-1": structure_1.as_dict(), "sample-2": structure_2.as_dict()}
"""

import argparse
import json
from pathlib import Path

from realignn.inference import normalize_structure_records, predict_structure_records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structures", type=Path, help="JSON pymatgen structures")
    parser.add_argument("checkpoint", type=Path, help="trained reALIGNN checkpoint")
    parser.add_argument("-o", "--output", type=Path, default=Path("predictions.json"))
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--batch-size", type=int, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    payload = json.loads(args.structures.read_text(encoding="utf-8"))
    records = normalize_structure_records(payload)
    predictions = predict_structure_records(
        records,
        args.checkpoint,
        device=args.device,
        batch_size=args.batch_size,
    )
    args.output.write_text(json.dumps(predictions, indent=2), encoding="utf-8")
    print(f"Wrote {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    main()
