#!/usr/bin/env python3
"""Run the full V3 node corpus and continuously build raw full-context edges."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE = ROOT / "experiments/diagnostics/full_generation_v3/continuous_corpus"
GENERATOR = ROOT / "code/pipelines/generate_evidence.py"
NORMALIZER = ROOT / "code/pipelines/normalize_evidence.py"
EDGE_BUILDER = ROOT / "code/pipelines/generate_edges.py"


def count(path: Path) -> int:
    return len(list(path.glob("reposvul_file_*.json"))) if path.exists() else 0


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def launch(cmd: list[str], log_path: Path) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("a", encoding="utf-8")
    handle.write("\ncommand=" + json.dumps(cmd, ensure_ascii=False) + "\n")
    handle.flush()
    return subprocess.Popen(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)


def start_incremental_edges(
    raw_nodes: Path,
    normalized: Path,
    raw_edges: Path,
    log_dir: Path,
    providers: list[str],
    workers: int,
    provider_workers: list[str],
) -> subprocess.Popen:
    subprocess.run([
        sys.executable, str(NORMALIZER.relative_to(ROOT)),
        "--input-cache-dir", str(raw_nodes.relative_to(ROOT)),
        "--output-cache-dir", str(normalized.relative_to(ROOT)),
    ], cwd=ROOT, stdout=(log_dir / "normalizer.log").open("a"), stderr=subprocess.STDOUT, check=False)
    cmd = [
        sys.executable, str(EDGE_BUILDER.relative_to(ROOT)),
        "--input-cache-dir", str(normalized.relative_to(ROOT)),
        "--output-dir", str(raw_edges.relative_to(ROOT)),
        "--providers", *providers, "--workers", str(workers),
    ]
    for spec in provider_workers:
        cmd.extend(["--provider-worker", spec])
    cmd.extend(["--retries", "5"])
    return launch(cmd, log_dir / "raw_edges.log")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected", type=int, default=7768)
    parser.add_argument("--edge-lag", type=int, default=40)
    parser.add_argument("--poll-seconds", type=int, default=20)
    parser.add_argument("--campaign", default="continuous_corpus")
    parser.add_argument("--providers", nargs="+", default=["gpt54_codeai", "gpt54_rehdasu", "gpt54_rehdasu_secondary"])
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--provider-worker", action="append", default=[])
    args = parser.parse_args()
    base = DEFAULT_BASE.parent / args.campaign
    raw_nodes = base / "raw_node_cache"
    normalized = base / "normalized_node_cache"
    raw_edges = base / "raw_full_context_edges"
    logs = base / "logs"
    for path in (raw_nodes, normalized, raw_edges, logs):
        path.mkdir(parents=True, exist_ok=True)
    generator_cmd = [
        sys.executable, str(GENERATOR.relative_to(ROOT)), "--sample-size", "0",
        "--providers", *args.providers,
        "--workers", str(args.workers), "--cache-dir", str(raw_nodes.relative_to(ROOT)),
        "--output", str((base / "all_nodes.full_debug.jsonl").relative_to(ROOT)),
        "--evidence-output", str((base / "all_nodes.evidence_only.jsonl").relative_to(ROOT)),
        "--summary", str((base / "all_nodes.summary.json").relative_to(ROOT)),
        "--case-study", str((base / "all_nodes.case_study.md").relative_to(ROOT)),
        "--retries", "5", "--skip-edge-audit",
    ]
    for spec in args.provider_worker:
        generator_cmd.extend(["--provider-worker", spec])
    generator = launch(generator_cmd, logs / "nodes.log")
    last_edge_trigger = count(raw_edges)
    edge_process: subprocess.Popen | None = None
    edge_high_throughput = False
    while True:
        nodes, edges = count(raw_nodes), count(raw_edges)
        if edge_process is not None and edge_process.poll() is not None:
            last_edge_trigger = count(raw_edges)
            edge_process = None
            edge_high_throughput = False
        if generator.poll() is not None and edge_process is not None and not edge_high_throughput:
            # Reallocate all provider capacity to the edge backlog after nodes finish.
            edge_process.terminate()
            try:
                edge_process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                edge_process.kill()
                edge_process.wait()
            edge_process = None
        atomic_json(base / "continuous_state.json", {
            "status": "running" if generator.poll() is None else "node_process_finished",
            "raw_nodes": nodes, "raw_edges": edges, "expected": args.expected,
            "node_returncode": generator.poll(), "updated_at_epoch": time.time(),
            "edge_running": edge_process is not None,
            "edge_returncode": edge_process.poll() if edge_process is not None else None,
            "providers": args.providers,
            "provider_workers": args.provider_worker,
            "edge_high_throughput": edge_high_throughput,
        })
        enough_new = nodes - last_edge_trigger >= args.edge_lag
        final_flush = generator.poll() is not None and edges < nodes
        if edge_process is None and (enough_new or final_flush):
            edge_high_throughput = generator.poll() is not None
            edge_process = start_incremental_edges(
                raw_nodes, normalized, raw_edges, logs, args.providers,
                args.workers if edge_high_throughput else max(1, args.workers // 2),
                args.provider_worker,
            )
            continue
        if generator.poll() is not None:
            if generator.returncode != 0:
                # Immutable cache makes a short restart safe; never sleep for tens of minutes.
                time.sleep(60)
                generator = launch(generator_cmd, logs / "nodes.log")
                continue
            if nodes >= args.expected and edges >= nodes and edge_process is None:
                atomic_json(base / "continuous_state.json", {
                    "status": "raw_corpus_complete", "raw_nodes": nodes,
                    "raw_edges": edges, "expected": args.expected,
                    "updated_at_epoch": time.time(),
                })
                return 0
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
