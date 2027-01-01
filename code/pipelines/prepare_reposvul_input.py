#!/usr/bin/env python3
"""Convert raw nested ReposVul records into an evidence-pipeline template.

The downloaded ReposVul file stores file samples under ``details``.  The
OpenClaw pipeline consumes one flat sample per JSONL line with a stable UID,
source code, and a frozen split.  This adapter performs only that schema
conversion; it does not generate evidence or edges.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Iterator


SPLITS = ("train", "val", "test")


@contextmanager
def new_output(path):
    """Replace a previous template only after the new one is complete."""
    dest = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary = Path(dest.name)
    try:
        with dest:
            yield dest
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def value(source: dict[str, Any], *keys: str, default: Any = "") -> Any:
    for key in keys:
        item = source.get(key)
        if item not in (None, "", [], {}):
            return item
    return default


def text(value_: Any) -> str:
    if value_ is None:
        return ""
    if isinstance(value_, str):
        return value_
    return json.dumps(value_, ensure_ascii=False) if isinstance(value_, (dict, list)) else str(value_)


def label(detail: dict[str, Any]) -> int | None:
    raw = value(detail, "target", "label", "vulnerable", "is_vulnerable", default=None)
    try:
        parsed = int(raw)
    except (TypeError, ValueError):
        return None
    return parsed if parsed in (0, 1) else None


def source_code(detail: dict[str, Any]) -> str:
    return text(value(detail, "code_before", "target_file_code", "code", "file_code", "source_code"))


def stable_uid(root: dict[str, Any], detail: dict[str, Any], index: int, detail_index: int) -> str:
    existing = value(detail, "uid", "sample_id", "id", default="")
    if existing:
        return str(existing)
    identity = json.dumps(
        [value(root, "project", "repo", "repository", default=""),
         value(root, "commit_id", "commit", "sha", default=""),
         value(detail, "file_name", "target_file", "file_path", "path", default=""),
         index, detail_index], ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(identity.encode()).hexdigest()[:16]
    return f"reposvul_{index}_{detail_index}_{digest}"


def iter_samples(path: Path, *, preserve_prepared: bool = False) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            root = json.loads(line)
            if not isinstance(root, dict):
                continue
            details = root.get("details")
            if not isinstance(details, list):
                if (preserve_prepared and (root.get("uid") or root.get("sample_id"))
                        and "target" in root and ("target_model_code" in root or not source_code(root))):
                    yield root
                    continue
                details = [root]
            for detail_index, detail in enumerate(details):
                if not isinstance(detail, dict):
                    continue
                sample_target = label(detail)
                if sample_target is None and details == [root]:
                    sample_target = label(root)
                if sample_target is None or not source_code(detail).strip():
                    continue
                code = source_code(detail)
                target_file = text(value(detail, "target_file", "file_name", "file_path", "path", default="unknown"))
                uid = stable_uid(root, detail, index, detail_index)
                split = value(detail, "split", "partition", default=None)
                if split in {"validation", "valid", "dev"}:
                    split = "val"
                row = dict(detail)
                for field in ("repo_url", "repository_url", "project_url", "repository", "codeLink", "parent_commit_id",
                              "parent_commit", "parent_sha", "snapshot_sha"):
                    if not row.get(field) and root.get(field):
                        row[field] = root[field]
                row.update({
                    "uid": uid,
                    "sample_id": uid,
                    "project": value(detail, "project", default=value(root, "project", "repo", "repository")),
                    "commit_id": value(detail, "commit_id", "commit", "sha", default=value(root, "commit_id", "commit", "sha")),
                    "commit_date": value(detail, "commit_date", default=value(root, "commit_date")),
                    "cve_id": value(detail, "cve_id", "cve", default=value(root, "cve_id", "cve")),
                    "cwe_id": value(detail, "cwe_id", "cwe", default=value(root, "cwe_id", "cwe")),
                    "file_name": target_file,
                    "target_file": target_file,
                    "file_language": value(detail, "file_language", "language", default=value(root, "language", default="text")),
                    "language": value(detail, "language", "file_language", default=value(root, "language", default="text")),
                    "target": sample_target,
                    "target_file_code": code,
                    "target_model_code": code,
                    "file_code": code,
                    "patch": text(value(detail, "patch", "diff", "patch_text", default=value(root, "patch", "diff", "patch_text"))),
                    "target_code_input_meta": {
                        "mode": "full_target_file",
                        "source": "raw_reposvul_code_before",
                        "original_field": "code_before",
                    },
                })
                if split in SPLITS:
                    row["split"] = split
                else:
                    row.pop("split", None)
                yield row


def flatten(path: Path) -> list[dict[str, Any]]:
    return list(iter_samples(path))


def assign_splits(rows: list[dict[str, Any]], seed: int) -> None:
    missing = [row for row in rows if row.get("split") not in SPLITS]
    if not missing:
        return
    by_label: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    for row in missing:
        by_label[int(row["target"])].append(row)
    rng = random.Random(seed)
    for group in by_label.values():
        rng.shuffle(group)
        n = len(group)
        train_end = round(n * 0.8)
        val_end = train_end + round(n * 0.1)
        for row, split in zip(group, ("train",) * train_end + ("val",) * (val_end - train_end) + ("test",) * (n - val_end)):
            row["split"] = split


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = flatten(args.input)
    if not rows:
        raise ValueError("no labelled samples with source code were found")
    assign_splits(rows, args.seed)
    uids = [row["uid"] for row in rows]
    if len(set(uids)) != len(uids):
        raise ValueError("duplicate uid values after ReposVul expansion")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = {split: sum(row["split"] == split for row in rows) for split in SPLITS}
    print(json.dumps({"input": str(args.input), "output": str(args.output), "samples": len(rows), "split_counts": counts}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
