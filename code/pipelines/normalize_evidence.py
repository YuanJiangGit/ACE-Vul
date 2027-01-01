#!/usr/bin/env python3
"""Deterministically normalize grounded evidence nodes before edge generation."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


FILTER_VERSION = "node_normalization_v1_20260713"


def tokens(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z_]\w+|\d+|==|!=|<=|>=|->", text or ""))


def overlap(a: dict[str, Any], b: dict[str, Any]) -> float:
    ta, tb = tokens(a.get("code_snippet") or ""), tokens(b.get("code_snippet") or "")
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def same_scope(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return (
        (a.get("file_path") or "") == (b.get("file_path") or "")
        and (a.get("function_name") or "") == (b.get("function_name") or "")
    )


def normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    nodes = list(row.get("evidence") or row.get("evidences") or [])
    removed: set[str] = set()
    dropped_to_kept: dict[str, str] = {}
    log = []
    for i, left in enumerate(nodes):
        if left.get("evidence_id") in removed:
            continue
        for right in nodes[i + 1:]:
            if right.get("evidence_id") in removed or not same_scope(left, right):
                continue
            score = overlap(left, right)
            left_code = "".join((left.get("code_snippet") or "").split())
            right_code = "".join((right.get("code_snippet") or "").split())
            same_family = (left.get("evidence_family") or "").strip().lower() == (right.get("evidence_family") or "").strip().lower()
            exact = left_code == right_code
            contained = left_code in right_code or right_code in left_code
            if not exact and not (score > 0.8) and not (same_family and contained):
                continue
            keep, drop = (left, right) if len(left_code) >= len(right_code) else (right, left)
            removed.add(drop["evidence_id"])
            dropped_to_kept[drop["evidence_id"]] = keep["evidence_id"]
            log.append({
                "action": "drop_node",
                "node_id": drop["evidence_id"],
                "kept_node_id": keep["evidence_id"],
                "reason": "exact_duplicate" if exact else "overlapping_node",
                "token_overlap": round(score, 4),
            })
    retained = [node for node in nodes if node.get("evidence_id") not in removed]
    old_to_new = {}
    counters = {"evidence_set_1": 0, "evidence_set_2": 0}
    normalized_nodes = []
    for original in retained:
        node = dict(original)
        evidence_set = node.get("set") or "evidence_set_1"
        counters[evidence_set] = counters.get(evidence_set, 0) + 1
        prefix = "s1" if evidence_set == "evidence_set_1" else "s2"
        new_id = f"{prefix}_e{counters[evidence_set]}"
        old_to_new[node["evidence_id"]] = new_id
        node["pre_normalization_evidence_id"] = node["evidence_id"]
        node["evidence_id"] = new_id
        normalized_nodes.append(node)
    retained = normalized_nodes
    # Preserve agent-generated edges after duplicate/overlap removal by mapping
    # each removed raw ID to the canonical retained node that replaced it.
    for dropped_id, kept_id in dropped_to_kept.items():
        while kept_id in dropped_to_kept:
            kept_id = dropped_to_kept[kept_id]
        if kept_id in old_to_new:
            old_to_new[dropped_id] = old_to_new[kept_id]
    normalized_contexts = []
    for ctx in row.get("context_functions") or []:
        ctx = dict(ctx)
        old = ctx.get("source_evidence_id")
        if old in old_to_new:
            ctx["source_evidence_id"] = old_to_new[old]
        elif old in removed:
            ctx["source_evidence_id"] = ""
            ctx["source_evidence_removed_by_normalization"] = True
        normalized_contexts.append(ctx)
    result = dict(row)
    result["evidence"] = retained
    result["evidences"] = retained
    result["evidence_set_1"] = [node for node in retained if node.get("set") == "evidence_set_1"]
    result["evidence_set_2"] = [node for node in retained if node.get("set") == "evidence_set_2"]
    result["evidence_count"] = len(retained)
    result["context_functions"] = normalized_contexts
    result["graph_edges"] = []
    result["edge_count"] = 0
    result["node_normalization"] = {
        "version": FILTER_VERSION,
        "input_node_count": len(nodes),
        "output_node_count": len(retained),
        "id_map": old_to_new,
        "log": log,
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-cache-dir", type=Path, required=True)
    parser.add_argument("--output-cache-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_cache_dir.mkdir(parents=True, exist_ok=True)
    summary = {"version": FILTER_VERSION, "samples": 0, "nodes_before": 0, "nodes_after": 0, "removed": 0}
    for path in sorted(args.input_cache_dir.glob("reposvul_file_*.json")):
        output_path = args.output_cache_dir / path.name
        if output_path.exists() and output_path.stat().st_mtime_ns >= path.stat().st_mtime_ns:
            normalized = json.loads(output_path.read_text(encoding="utf-8"))
            summary["samples"] += 1
            summary["nodes_before"] += normalized["node_normalization"]["input_node_count"]
            summary["nodes_after"] += normalized["node_normalization"]["output_node_count"]
            continue
        row = json.loads(path.read_text(encoding="utf-8"))
        normalized = normalize_row(row)
        output_path.write_text(json.dumps(normalized, ensure_ascii=False, indent=2), encoding="utf-8")
        summary["samples"] += 1
        summary["nodes_before"] += normalized["node_normalization"]["input_node_count"]
        summary["nodes_after"] += normalized["node_normalization"]["output_node_count"]
    summary["removed"] = summary["nodes_before"] - summary["nodes_after"]
    (args.output_cache_dir / "normalization_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
