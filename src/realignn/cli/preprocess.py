"""Validate records and populate a versioned graph cache."""

import argparse
from pathlib import Path

from realignn.cli.common import load_config, load_json
from realignn.data.cache import GraphCache
from realignn.data.dataset import GraphDataset
from realignn.data.transforms import GraphBuilder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    records = load_json(args.records)
    dataset = GraphDataset(
        records,
        GraphBuilder(config.graph, config.structure),
        cache=GraphCache(args.cache),
        feature_config=config.features,
    )
    for index in range(len(dataset)):
        dataset[index]
    print(f"cached {len(dataset)} graphs in {args.cache}")


if __name__ == "__main__":
    main()
