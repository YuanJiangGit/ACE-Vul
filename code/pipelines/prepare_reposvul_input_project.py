#!/usr/bin/env python3
"""Build a project-disjoint evidence template from nested or file-level ReposVul JSONL.

Adapted from scripts/build_reposvul_disjoint_splits.py (seeded groups) and
scripts/build_milp_balanced_disjoint_splits.py (whole-project assignment).
Requires scipy>=1.9. Example from the public package root:

  python code/pipelines/prepare_reposvul_input_project.py \
      --input data/ReposVul.jsonl --output data/project.jsonl --seed 42

"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import block_diag, eye, hstack, vstack


if __package__:
    from .prepare_reposvul_input import SPLITS, iter_samples, new_output
else:
    from prepare_reposvul_input import SPLITS, iter_samples, new_output


SIZES = (6214, 777, 777)
POSITIVES = {"paper": (693, 86, 87)}


def records(path):
    for number, row in enumerate(iter_samples(path, preserve_prepared=True), 1):
        uid = row.get("uid") or row.get("sample_id")
        project = str(row.get("project") or row.get("repo") or row.get("repository") or "").strip().casefold()
        if not uid or not project or row.get("target") not in (0, 1):
            raise ValueError(f"Invalid UID, project or binary target in sample {number}")
        row["uid"] = row["sample_id"] = str(uid)
        yield row, str(uid), project, int(row["target"])


def assign_groups(groups, seed, positives):
    # Start with a seeded random allocation of projects. Minimize the number
    # of projects that must change from that allocation to hit all quotas.
    rng = random.Random(seed)
    names = sorted(groups)
    rng.shuffle(names)
    m = len(names)
    initial = rng.choices(SPLITS, weights=SIZES, k=m)
    # For each project i, binaries x[i], x[m+i] denote val and test.
    # Train is implicit. Costs are relative to assigning the project to train.
    cost = np.array([int(s != name) - int(s != "train")
                     for name in ("val", "test") for s in initial], dtype=float)
    sizes = [sum(groups[p].values()) for p in names]
    pos = [groups[p][1] for p in names]
    stats = np.array([sizes, pos], dtype=float)
    matrix = vstack([hstack([eye(m), eye(m)]), block_diag([stats, stats])], format="csc")
    exact = [SIZES[1], positives[1], SIZES[2], positives[2]]
    constraints = LinearConstraint(matrix, np.r_[np.zeros(m), exact], np.r_[np.ones(m), exact])
    solution = milp(cost, integrality=np.ones(2*m), bounds=Bounds(0, 1),
                    constraints=constraints, options={"time_limit": 90})
    if solution.x is None:
        raise RuntimeError(f"No exact project assignment found: {solution.message}")
    val, test = np.rint(solution.x).astype(int).reshape(2, m)
    if np.any(val + test > 1):
        raise RuntimeError("Project assigned to both validation and test")
    return {p: "val" if val[i] else "test" if test[i] else "train"
            for i, p in enumerate(names)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", choices=POSITIVES, default="paper")
    args = parser.parse_args()
    if args.output.exists() and args.input.samefile(args.output):
        parser.error("Input and output must be different files")
    groups = defaultdict(Counter)
    metadata = {}
    for _, uid, project, label in records(args.input):
        if uid in metadata:
            raise ValueError(f"Duplicate UID: {uid}")
        metadata[uid] = (project, label)
        groups[project][label] += 1
    positives = POSITIVES[args.profile]
    actual = (len(metadata), sum(c[1] for c in groups.values()))
    if actual != (sum(SIZES), sum(positives)):
        parser.error(f"Found {actual} (samples, positives); expected "
                     f"{(sum(SIZES), sum(positives))}. No labels will be changed.")
    mapping = assign_groups(groups, args.seed, positives)
    summary = {}
    for split, n, pos in zip(SPLITS, SIZES, positives):
        projects = [p for p in groups if mapping[p] == split]
        counts = sum((groups[p] for p in projects), Counter())
        if (counts[0], counts[1]) != (n - pos, pos):
            raise RuntimeError(f"Invalid quotas for {split}: {counts}")
        summary[split] = dict(samples=n, positive=pos, negative=n-pos, projects=len(projects))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with new_output(args.output) as dest:
        for row, uid, project, label in records(args.input):
            if metadata.pop(uid, None) != (project, label):
                raise RuntimeError("Input changed during assignment")
            row["split"] = mapping[project]
            dest.write(json.dumps(row, ensure_ascii=False) + "\n")
        if metadata:
            raise RuntimeError("Input truncated during assignment")
    print(json.dumps({
        "input": str(args.input),
        "output": str(args.output),
        "samples": actual[0],
        "split_counts": {split: summary[split]["samples"] for split in SPLITS},
        "seed": args.seed,
        "profile": args.profile,
        "counts": summary,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
