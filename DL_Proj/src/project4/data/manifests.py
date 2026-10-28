"""Manifest records and group-aware train/val/test splitting.

A manifest is a JSON list of records.  Each record has a stable ``id``, a
``domain`` (``source`` or ``target``), a ``path`` and a ``group_id`` used to keep
the same physical object/acquisition on one side of the split.
"""

from __future__ import annotations

import random
from collections import Counter

from ..utils.io import load_json, save_json

REQUIRED_FIELDS = ("id", "domain", "path", "group_id")


def make_record(
    *,
    record_id: str,
    domain: str,
    path: str,
    group_id: str,
    split: str = "train",
    kind: str = "unknown",
    mask_path: str | None = None,
    **extra,
) -> dict:
    record = {
        "id": record_id,
        "domain": domain,
        "path": path,
        "mask_path": mask_path,
        "group_id": group_id,
        "split": split,
        "kind": kind,
    }
    record.update(extra)
    return record


def validate(records: list[dict]) -> None:
    seen = set()
    for record in records:
        missing = [f for f in REQUIRED_FIELDS if f not in record]
        if missing:
            raise ValueError(f"record {record.get('id')!r} missing fields {missing}")
        if record["id"] in seen:
            raise ValueError(f"duplicate record id: {record['id']}")
        seen.add(record["id"])


def _split_groups(groups: list[str], ratios, rng: random.Random) -> dict[str, str]:
    shuffled = list(groups)
    rng.shuffle(shuffled)
    n = len(shuffled)
    if n == 1:
        return {shuffled[0]: "train"}
    n_train = max(1, int(round(ratios[0] * n)))
    n_val = max(1, int(round(ratios[1] * n))) if n - n_train >= 2 else 0
    # keep at least one group for test when possible
    if n - n_train - n_val < 1:
        n_val = max(0, n - n_train - 1)
    assignment = {}
    for index, group in enumerate(shuffled):
        if index < n_train:
            assignment[group] = "train"
        elif index < n_train + n_val:
            assignment[group] = "val"
        else:
            assignment[group] = "test"
    return assignment


def assign_splits(
    records: list[dict],
    *,
    strategy: str = "grouped",
    ratios=(0.7, 0.15, 0.15),
    seed: int = 42,
) -> list[dict]:
    """Return a copy of ``records`` with a ``split`` field assigned.

    ``strategy='grouped'`` keeps every ``group_id`` on one side (the default and
    the only leakage-safe option).  ``strategy='random'`` splits rows.
    """
    records = [dict(r) for r in records]
    rng = random.Random(seed)
    if strategy == "random":
        order = list(range(len(records)))
        rng.shuffle(order)
        n = len(order)
        n_train = max(1, int(round(ratios[0] * n)))
        n_val = max(1, int(round(ratios[1] * n))) if n - n_train >= 2 else 0
        n_val = min(n_val, max(0, n - n_train - 1))
        for position, index in enumerate(order):
            if position < n_train:
                records[index]["split"] = "train"
            elif position < n_train + n_val:
                records[index]["split"] = "val"
            else:
                records[index]["split"] = "test"
        return records

    groups = sorted({r["group_id"] for r in records})
    assignment = _split_groups(groups, ratios, rng)
    for record in records:
        record["split"] = assignment[record["group_id"]]
    return records


def assert_no_leakage(records: list[dict], key: str = "group_id") -> None:
    groups_to_splits: dict[str, set] = {}
    for record in records:
        groups_to_splits.setdefault(record[key], set()).add(record["split"])
    leaks = {g: s for g, s in groups_to_splits.items() if len(s) > 1}
    if leaks:
        raise AssertionError(f"group leakage across splits: {leaks}")


def save_manifest(records: list[dict], path) -> None:
    validate(records)
    save_json(records, path)


def load_manifest(path) -> list[dict]:
    return load_json(path)


def subset(records: list[dict], *, domain: str | None = None, split: str | None = None):
    out = records
    if domain is not None:
        out = [r for r in out if r["domain"] == domain]
    if split is not None:
        out = [r for r in out if r["split"] == split]
    return out


def summarize(records: list[dict]) -> dict:
    summary: dict[str, dict[str, int]] = {}
    for record in records:
        summary.setdefault(record["domain"], Counter())[record["split"]] += 1
    return {domain: dict(counts) for domain, counts in summary.items()}
