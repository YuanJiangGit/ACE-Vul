#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/core"))
sys.path.insert(0, str(ROOT / "code/utils"))

from evidence_trainer import add_input_options, attach_inputs
from graph_builder import normalize_sample
from evidence_models import ContrastiveEvidenceModel, load_rgat_checkpoint
from evidence_trainer import EvidenceDataset, _forward_batch, collate_fn


class SoftmaxEvidenceAwareClassifier(nn.Module):
    def __init__(self, source_classifier: nn.Module):
        super().__init__()
        self.use_evidence = source_classifier.use_evidence
        self.mlp = nn.Sequential(*list(source_classifier.mlp.children())[:-1])
        old_last = source_classifier.mlp[-1]
        new_last = nn.Linear(old_last.in_features, 2)
        nn.init.xavier_uniform_(new_last.weight)
        nn.init.zeros_(new_last.bias)
        self.mlp.add_module("logits", new_last)

    def forward(self, h_x, h_sup, h_con):
        return F.softmax(self.logits(h_x, h_sup, h_con), dim=-1)[:, 1]

    def logits(self, h_x, h_sup, h_con):
        if self.use_evidence:
            h_cls = torch.cat([h_x, h_sup, h_con, h_sup * h_con, h_x * (h_sup - h_con)], dim=-1)
        else:
            h_cls = h_x
        return self.mlp(h_cls)


def load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(normalize_sample(json.loads(line)))
    return rows


def load_model(path: Path, device: str):
    state, hidden = load_rgat_checkpoint(path)
    role_weight = state.get("reasoner.role_head.3.weight")
    if role_weight is None or role_weight.ndim != 2 or role_weight.shape[0] < 2:
        raise ValueError("checkpoint has no valid role-head output weight")
    model = ContrastiveEvidenceModel(
        encoder_name="microsoft/codebert-base",
        d_model=768,
        gnn_hidden=hidden,
        num_roles=int(role_weight.shape[0]),
    )
    model.classifier = SoftmaxEvidenceAwareClassifier(model.classifier)
    model.load_state_dict(state)
    return model.to(device)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--target-only", action="store_true")
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"))
    add_input_options(parser)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = "cuda"
    rows = load_rows(args.data)
    if args.splits:
        selected_splits = set(args.splits)
        rows = [row for row in rows if row.get("split") in selected_splits]
    attach_inputs(args, rows)
    ds = EvidenceDataset(rows)
    model = load_model(args.checkpoint, device)
    model.eval()
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    preds = []
    offset = 0
    with torch.no_grad():
        for batch in loader:
            labels = batch["labels"].to(device).long()
            result = _forward_batch(model, batch, device, force_no_evidence=args.target_only)
            logits = model.classifier.logits(result["h_x"], result["h_sup"], result["h_con"])
            probs = F.softmax(logits, dim=-1)
            pred = probs.argmax(dim=-1)
            for i in range(len(labels)):
                row = rows[offset + i]
                p0 = float(probs[i, 0].cpu())
                p1 = float(probs[i, 1].cpu())
                y = int(labels[i].cpu())
                yhat = int(pred[i].cpu())
                correct = y == yhat
                true_prob = p1 if y == 1 else p0
                preds.append({
                    "uid": row.get("uid") or row.get("sample_id"),
                    "split": row.get("split"),
                    "target": y,
                    "pred": yhat,
                    "correct": correct,
                    "prob0": p0,
                    "prob1": p1,
                    "true_prob": true_prob,
                    "confidence": max(p0, p1),
                    "margin": abs(p1 - p0),
                    "language": row.get("language"),
                    "old_target": row.get("old_target"),
                    "evidence_count": len(row.get("evidences") or []),
                })
            offset += len(labels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in preds:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    by_split = {}
    for split in sorted({row["split"] for row in preds}):
        part = [row for row in preds if row["split"] == split]
        acc = sum(row["correct"] for row in part) / len(part)
        by_split[split] = {
            "n": len(part),
            "accuracy": acc,
            "wrong": sum(not row["correct"] for row in part),
            "mean_true_prob": float(np.mean([row["true_prob"] for row in part])),
        }
    print(json.dumps({"rows": len(preds), "by_split": by_split, "output": str(args.output)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
