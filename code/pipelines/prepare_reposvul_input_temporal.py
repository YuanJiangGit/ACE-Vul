#!/usr/bin/env python3
"""Prepare a chronological ReposVul JSONL template, retaining input row order."""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

if __package__:
    from .prepare_reposvul_input import SPLITS, iter_samples, new_output
else:
    from prepare_reposvul_input import SPLITS, iter_samples, new_output


def uid_key(uid):
    # Historical file UIDs and the public flattener's generated UIDs both
    # encode numeric record and detail indices. Do not compare 10 before 2.
    match = re.fullmatch(r"reposvul_file_(\d+)_(\d+)|reposvul_(\d+)_(\d+)_[0-9a-f]{16}", uid)
    if match:
        a, b = match.groups()[:2] if match[1] is not None else match.groups()[2:]
        return (0, int(a), int(b), uid)
    return (1, 0, 0, uid)


def records(path):
    for i, row in enumerate(iter_samples(path, preserve_prepared=True), 1):
        uid = str(row.get("uid") or row.get("sample_id") or "")
        project, commit = row.get("project"), row.get("commit_id")
        if not uid or not all(isinstance(v, str) and v.strip() for v in (project, commit)):
            raise ValueError(f"Missing UID, project or commit_id in sample {i} ({uid!r})")
        try:
            timestamp = datetime.strptime(row["commit_date"], "%Y-%m-%dT%H:%M:%SZ")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{uid}: expected UTC commit_date in YYYY-MM-DDTHH:MM:SSZ format") from exc
        if row.get("target") not in (0, 1):
            raise ValueError(f"{uid}: expected a binary target")
        if not row.get("uid"):
            row["uid"] = uid
        yield row, uid, (timestamp, project.lower(), commit, uid_key(uid))


def prepare(source, output):
    if output.exists() and source.samefile(output):
        raise ValueError("Input and output must be different files")
    # Keep only metadata across passes, not every file's source and evidence.
    keys = {}
    for _, uid, key in records(source):
        if uid in keys:
            raise ValueError(f"Duplicate UID: {uid}")
        keys[uid] = key
    if not keys:
        raise ValueError("No labelled samples found")
    ordered = sorted(keys, key=keys.__getitem__)
    n = len(ordered)
    held_out = round(n / 10)
    train_end, val_end = n - 2 * held_out, n - held_out
    groups = (ordered[:train_end], ordered[train_end:val_end], ordered[val_end:])
    membership = {uid: split for split, group in zip(SPLITS, groups) for uid in group}
    counts = {s: dict(samples=len(g), positive=0, negative=0) for s, g in zip(SPLITS, groups)}
    output.parent.mkdir(parents=True, exist_ok=True)
    with new_output(output) as dest:
        for row, uid, key in records(source):
            if keys.pop(uid, None) != key:
                raise ValueError(f"Input changed during assignment: {uid}")
            split = row["split"] = membership[uid]
            counts[split]["positive" if row["target"] else "negative"] += 1
            dest.write(json.dumps(row, ensure_ascii=False) + "\n")
        if keys:
            raise ValueError("Input truncated during assignment")
    return dict(input=str(source), output=str(output), samples=n,
                split_counts={s: counts[s]["samples"] for s in SPLITS}, counts=counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, help="Accepted for entry.sh compatibility; unused")
    args = parser.parse_args()
    print(json.dumps(prepare(args.input, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
