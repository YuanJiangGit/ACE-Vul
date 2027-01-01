#!/usr/bin/env python3
"""Generate frozen, graph-aligned Jev roles with one choice per request."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
from graph_builder import normalize_sample, role_fingerprint, role_inputs, sample_graph


ENDPOINT = "https://api.typesafe.ai/v1/systemone"
ROLE_NAMES = ("support", "contradiction")


def make_request(target: str, snippet: str, model: str) -> dict:
    return {
        "model": model,
        "state": (
            "Vulnerability hypothesis: determine whether the target code contains a security vulnerability.\n"
            f"TARGET CODE:\n{target}\n\nEVIDENCE CODE:\n{snippet}"
        ),
        "questions": {"role": {
            "type": "choice",
            "instructions": "Does this evidence support or contradict the stated vulnerability hypothesis? Choose exactly one role.",
            "criteria": {
                "support": "The evidence supports the vulnerability hypothesis.",
                "contradiction": "The evidence contradicts or weakens the vulnerability hypothesis.",
            },
        }},
    }


def validate_pair(values: list) -> list[float]:
    if (not isinstance(values, list) or len(values) != 2
            or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in values)
            or abs(sum(values) - 1) > 1e-5):
        raise ValueError("Invalid Jev probability pair")
    return [float(v) for v in values]


def ask(body: dict, key: str) -> list[float]:
    for attempt in range(4):
        try:
            response = requests.post(
                ENDPOINT, headers={"Authorization": "Bearer " + key},
                json=body, timeout=90, allow_redirects=False,
            )
        except (requests.Timeout, requests.ConnectionError):
            if attempt == 3:
                raise
        else:
            status = response.status_code
            if 200 <= status < 300:
                probs = response.json()["answers"]["role"]["probabilities"]
                if not isinstance(probs, dict) or set(probs) != set(ROLE_NAMES):
                    raise ValueError("Unexpected Jev role categories")
                return validate_pair([probs[name] for name in ROLE_NAMES])
            if status not in (408, 429, 500, 502, 503, 504) or attempt == 3:
                raise RuntimeError(f"Jev returned HTTP {status}")
        time.sleep(2 ** attempt)


def read_cache(output: Path, journal: Path) -> dict:
    cache = {}
    if journal.exists():
        with journal.open(encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    digest, pair = json.loads(line)
                    cache[digest] = validate_pair(pair)
    if output.exists():
        saved = json.loads(output.read_text(encoding="utf-8"))
        for entry in saved.values():
            if "request_hashes" not in entry:
                raise ValueError(f"{output} lacks per-evidence request hashes. Set ROLES_PATH to a new "
                                 "file for generation or JEV_CACHE_ONLY=1 to train with a frozen archive.")
            hashes, pairs = entry["request_hashes"], entry["roles"]
            if len(hashes) != len(pairs):
                raise ValueError(f"Incomplete Jev cache in {output}")
            for digest, pair in zip(hashes, pairs):
                if digest is not None:
                    cache[digest] = validate_pair(pair)
    return cache


def generate(data: Path, output: Path, model: str, workers: int) -> None:
    journal = output.with_name(output.name + ".requests.jsonl")
    if any(path.resolve() == data.resolve() or (path.exists() and path.samefile(data))
           for path in (output, journal)):
        raise ValueError("Dataset and role cache paths must differ")
    cache = read_cache(output, journal)
    key = os.environ.get("TYPESAFE_API_KEY", "").strip()
    output.parent.mkdir(parents=True, exist_ok=True)
    roles = {}
    calls = 0
    with data.open(encoding="utf-8") as source, ThreadPoolExecutor(max_workers=workers) as pool, \
            journal.open("a", encoding="utf-8", buffering=1) as log:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            sample = normalize_sample(json.loads(line))
            uid = sample["sample_id"]
            target = sample["function"]
            if not uid or uid in roles or not target.strip() or sample.get("split") not in ("train", "val", "test"):
                raise ValueError(f"Missing or duplicate ID, invalid split or empty target at line {number}")
            nodes = role_inputs(sample_graph(sample))
            snippets, mask = nodes["evidence_snippets"], nodes["pool_mask"]
            hashes = []
            missing = {}
            for snippet, pooled in zip(snippets, mask):
                if not pooled:
                    hashes.append(None)
                    continue
                body = make_request(target, snippet, model)
                encoded = json.dumps(body, ensure_ascii=False, sort_keys=True).encode()
                digest = hashlib.sha256(encoded).hexdigest()
                hashes.append(digest)
                if digest not in cache:
                    missing[digest] = body
            if missing and not key:
                raise ValueError("Set TYPESAFE_API_KEY to generate missing Jev probabilities")
            pending = {pool.submit(ask, body, key): h for h, body in missing.items()}
            failure = None
            for future in as_completed(pending):
                digest = pending[future]
                try:
                    pair = future.result()
                except (requests.RequestException, ValueError, KeyError, TypeError, RuntimeError) as exc:
                    failure = exc
                    continue
                cache[digest] = pair
                log.write(json.dumps([digest, pair]) + "\n")
                calls += 1
            if failure is not None:
                raise RuntimeError(f"Jev failed for {uid}: {failure}. Rerun to resume.") from failure
            roles[uid] = {
                "fingerprint": role_fingerprint(target, snippets),
                "node_ids": nodes["node_ids"], "pool_mask": mask, "split": sample["split"],
                "roles": [cache[h] if h is not None else [0.0, 0.0] for h in hashes],
                "model": model, "request_hashes": hashes,
            }
            if len(roles) % 100 == 0:
                print(f"Jev: {len(roles)} samples, {calls} new decisions", flush=True)

    if not roles:
        raise ValueError("Empty dataset")
    dest = NamedTemporaryFile("w", encoding="utf-8", dir=output.parent, delete=False)
    tmp = Path(dest.name)
    try:
        with dest:
            json.dump(roles, dest, ensure_ascii=False, allow_nan=False)
        tmp.replace(output)
    finally:
        tmp.unlink(missing_ok=True)
    print(json.dumps({"samples": len(roles), "new_decisions": calls, "output": str(output)}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", default="jev-latest")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    try:
        generate(args.data, args.output or args.data.with_name("roles.json"), args.model, args.workers)
    except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
