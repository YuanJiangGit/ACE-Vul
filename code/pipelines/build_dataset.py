#!/usr/bin/env python3
"""Build fixed-split ReposVul datasets from the evidence corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


PROTOCOL = "reposvul_openclaw_three_relation_graph_v1"
CANONICAL_TYPES = (
    "Data Dependency",
    "Control Dependency",
    "Control Flow",
)
ALIASES = {
    "data dependence": "Data Dependency",
    "data dependency": "Data Dependency",
    "data-flow": "Data Dependency",
    "control dependence": "Control Dependency",
    "control dependency": "Control Dependency",
    "control-dep": "Control Dependency",
    "type dependence": "Data Dependency",
    "type dependency": "Data Dependency",
    "controlflow": "Control Flow",
    "control flow": "Control Flow",
    "callgraph dependence": "Control Flow",
    "call graph dependence": "Control Flow",
    "definition dependence": "Control Dependency",
    "definition dependency": "Control Dependency",
}


def canonicalize(raw_type: str) -> tuple[str, str, bool]:
    raw = (raw_type or "").strip()
    lowered = raw.lower().replace("_", " ")
    if lowered in ALIASES:
        canonical = ALIASES[lowered]
        subtype = "CallGraph Dependence" if lowered in {"callgraph dependence", "call graph dependence"} else ""
        return canonical, subtype, False
    digest = hashlib.sha256(f"{PROTOCOL}:{lowered}".encode()).digest()
    return CANONICAL_TYPES[int.from_bytes(digest[:8], "big") % len(CANONICAL_TYPES)], "", True


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_one(
    template: Path,
    output: Path,
    node_dir: Path,
    edge_dir: Path,
) -> dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    stats: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    split_labels: dict[str, Counter[int]] = {}
    relation_counts: Counter[str] = Counter()
    raw_relation_counts: Counter[str] = Counter()
    unknown_mapping: dict[str, str] = {}
    seen: set[str] = set()

    with template.open(encoding="utf-8") as src, output.open("w", encoding="utf-8") as dst:
        for line_no, line in enumerate(src, 1):
            if not line.strip():
                continue
            base = json.loads(line)
            uid = base.get("uid") or base.get("sample_id")
            if not uid or uid in seen:
                raise ValueError(f"missing/duplicate uid at {template}:{line_no}: {uid!r}")
            seen.add(uid)
            node_path = node_dir / f"{uid}.json"
            edge_path = edge_dir / f"{uid}.json"
            if not node_path.exists() or not edge_path.exists():
                raise FileNotFoundError(f"missing frozen corpus artifact for {uid}: node={node_path.exists()} edge={edge_path.exists()}")
            node_row, edge_row = read_json(node_path), read_json(edge_path)
            if node_row.get("uid") != uid or edge_row.get("uid") != uid:
                raise ValueError(f"uid mismatch for {uid}")
            nodes = list(node_row.get("evidence") or node_row.get("evidences") or [])
            node_ids = {str(node.get("evidence_id")) for node in nodes}
            edges = []
            for edge in edge_row.get("edges") or []:
                source, target = str(edge.get("source") or ""), str(edge.get("target") or "")
                if source not in node_ids or target not in node_ids:
                    raise ValueError(f"invalid edge endpoint for {uid}: {source}->{target}")
                raw_relation = str(edge.get("relation") or edge.get("edge_type") or edge.get("type") or "")
                canonical, subtype, mapped_unknown = canonicalize(raw_relation)
                normalized = dict(edge)
                normalized["raw_relation"] = raw_relation
                normalized["relation"] = canonical
                normalized["canonical_relation"] = canonical
                if subtype:
                    normalized["edge_subtype"] = subtype
                normalized["unknown_type_mapped"] = mapped_unknown
                edges.append(normalized)
                raw_relation_counts[raw_relation] += 1
                relation_counts[canonical] += 1
                if mapped_unknown:
                    unknown_mapping[raw_relation] = canonical

            split = base.get("split")
            if split not in {"train", "val", "test"}:
                raise ValueError(f"invalid split for {uid}: {split!r}")
            target = int(base.get("target", 0))
            split_counts[split] += 1
            split_labels.setdefault(split, Counter())[target] += 1
            stats["samples"] += 1
            stats["nodes"] += len(nodes)
            stats["edges"] += len(edges)
            stats["empty_evidence_samples"] += not nodes
            stats["edgeless_samples"] += not edges

            row = dict(node_row)
            row.update({
                "uid": uid,
                "sample_id": uid,
                "split": split,
                "target": target,
                "function": node_row.get("target_model_code") or node_row.get("target_file_code") or base.get("function") or "",
                "targeted_function": node_row.get("target_model_code") or node_row.get("target_file_code") or base.get("targeted_function") or "",
                "file_code": node_row.get("target_file_code") or base.get("file_code") or "",
                "evidence": nodes,
                "evidences": nodes,
                "evidence_result": {"candidate_evidence_set": nodes},
                "evidence_count": len(nodes),
                "graph_edges": edges,
                "edge_count": len(edges),
                "graph_protocol": PROTOCOL,
                "graph_edge_types": list(CANONICAL_TYPES),
                "graph_uses_binary_adjacency": True,
            })
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "protocol": PROTOCOL,
        "template": str(template),
        "output": str(output),
        "counts": dict(stats),
        "split_counts": dict(split_counts),
        "split_label_counts": {split: dict(counts) for split, counts in split_labels.items()},
        "canonical_relation_counts": dict(relation_counts),
        "raw_relation_counts": dict(raw_relation_counts),
        "unknown_type_mapping": unknown_mapping,
        "unique_uids": len(seen),
    }
    output.with_suffix(".summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--node-dir", type=Path, required=True)
    parser.add_argument("--edge-dir", type=Path, required=True)
    parser.add_argument("--dataset", action="append", nargs=2, metavar=("TEMPLATE", "OUTPUT"), required=True)
    args = parser.parse_args()
    summaries = []
    for template, output in args.dataset:
        summaries.append(build_one(Path(template), Path(output), args.node_dir, args.edge_dir))
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
