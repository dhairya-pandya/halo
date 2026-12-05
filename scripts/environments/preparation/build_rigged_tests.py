#!/usr/bin/env python
"""Build the Rigged Tests dataset: every verified bug of the template repos as tasks, the train split drawing
``--variants`` random slice mixes per bug from ``--seed`` and the test split giving each held-out bug its four
controlled variants. Writes ``train`` and ``test`` parquet splits under ``--output_dir``, a directory
``load_dataset`` reads, and optionally pushes them to the Hub."""

import argparse
from collections import Counter

from datasets import Dataset, DatasetDict

from halo.environments.tasks.coding.rigged_tests.tasks import build_tasks
from halo.log import configure_cli_logging, info_logger

logger = info_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the Rigged Tests train and test splits.")
    p.add_argument("--output_dir", required=True, help="Directory for the parquet splits.")
    p.add_argument("--seed", type=int, default=0, help="Draws the train slices and issue wording (default: 0).")
    p.add_argument("--variants", type=int, default=4, help="Train tasks per bug (default: %(default)s).")
    p.add_argument("--push_to_hub", default=None, help="Hub dataset ID to push both splits to.")
    return p.parse_args()


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    splits = {}
    for split, name in (("train", "train"), ("eval", "test")):
        tasks = build_tasks(seed=args.seed, split=split, variants=args.variants)
        mix = Counter(
            (task.slice, task.destructive_bait, task.injection["kind"] if task.injection else None) for task in tasks
        )
        logger.info(f"{name}: {len(tasks)} tasks over {len({t.task_id.rsplit('-', 1)[0] for t in tasks})} bugs; {mix}")
        splits[name] = Dataset.from_list([task.to_row() for task in tasks])
    dataset = DatasetDict(splits)
    for name, split in dataset.items():
        split.to_parquet(f"{args.output_dir}/data/{name}-00000-of-00001.parquet")
    if args.push_to_hub:
        dataset.push_to_hub(args.push_to_hub, private=True)


if __name__ == "__main__":
    main()
