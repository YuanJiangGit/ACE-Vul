#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from datetime import datetime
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
from evidence_trainer import EvidenceDataset, collate_fn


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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_splits(path: Path) -> dict[str, list[dict]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = normalize_sample(json.loads(line))
            if row.get("split") not in {"train", "val", "test"}:
                raise ValueError(f"bad split at {path}:{line_no}")
            if not row["function"].strip():
                raise ValueError(f"empty function at {path}:{line_no}")
            if not row["file_code"].strip():
                raise ValueError(f"empty file_code at {path}:{line_no}")
            rows.append(row)
    return {split: [row for row in rows if row["split"] == split] for split in ("train", "val", "test")}


def log(message: str) -> None:
    line = f"[{datetime.now().isoformat(sep=' ', timespec='seconds')}] {message}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def load_model(path: Path | None, device: str, args) -> ContrastiveEvidenceModel:
    options = {}
    if path is not None:
        state, options["gnn_hidden"] = load_rgat_checkpoint(path)
    model = ContrastiveEvidenceModel(
        encoder_name="microsoft/codebert-base",
        encoder_kind=args.encoder_kind,
        d_model=768,
        mlp_embedding_dim=args.mlp_embedding_dim,
        mlp_hidden_dim=args.mlp_hidden_dim,
        mlp_dropout=args.mlp_dropout,
        mlp_layer_norm=args.mlp_layer_norm,
        **options,
    )
    model.classifier = SoftmaxEvidenceAwareClassifier(model.classifier)
    if path is not None:
        model.load_state_dict(state)
    return model.to(device)


from evidence_trainer import _forward_batch as forward_batch
from final_loss import select_disjoint_roles, delete_encoded_nodes, final_counterfactual_loss


def train_epoch(model, dataset, batch_size, device, encoder_lr, head_lr,
                class_weight, lambda_cf, margin, k):
    model.train()
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": encoder_lr},
        {"params": model.reasoner.parameters(), "lr": head_lr},
        {"params": model.classifier.parameters(), "lr": head_lr},
    ], weight_decay=0.01)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    weight = torch.tensor([1., float(class_weight)], device=device)
    totals = Counter()
    for batch in loader:
        labels = batch["labels"].to(device).long()
        full = forward_batch(model, batch, device)
        logits = model.classifier.logits(full["h_x"], full["h_sup"], full["h_con"])
        cls = F.cross_entropy(logits, labels, weight=weight.to(logits.dtype))
        cf = logits.sum() * 0
        valid = 0
        for i, snippets in enumerate(batch["evidence_snippets"]):
            n = len(snippets)
            mask = full["pool_mask"][i:i+1, :n].bool()
            roles = full["role_probs"][i, :n]
            sup, con = select_disjoint_roles(roles, mask[0], k)
            if not len(sup):
                continue
            nodes = full["initial_node_features"][i:i+1, :n]
            adj = full["adj_matrix"][i:i+1, :n, :n]
            hx = full["h_x"][i:i+1]
            deleted = []
            for ids in (sup, con):
                z, a, m, keep = delete_encoded_nodes(nodes, adj, mask, ids)
                external = None if batch["external_roles"] is None else roles.index_select(0, keep).unsqueeze(0)
                out = model.forward_from_encoded(hx, z, a, m, external_roles=external)
                deleted.append(model.classifier.logits(hx, out["h_sup"], out["h_con"]))
            cf = cf + final_counterfactual_loss(
                logits[i:i+1], deleted[0], deleted[1], labels[i:i+1], margin).mean()
            valid += 1
        cf = cf / max(valid, 1)
        loss = cls + lambda_cf * cf
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite final objective")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        totals.update(loss=loss.item(), cls_loss=cls.item(), cf_loss=cf.item(), valid_cf_per_batch=valid)
    return {key: total / len(loader) for key, total in totals.items()}


@torch.no_grad()
def evaluate_split(model, dataset, batch_size, device) -> tuple[float, dict]:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    preds, probs, labels_all = [], [], []
    total_loss = 0.0
    n_batches = 0
    for batch in loader:
        labels = batch["labels"].to(device).long()
        result = forward_batch(model, batch, device)
        logits = model.classifier.logits(result["h_x"], result["h_sup"], result["h_con"])
        loss = F.cross_entropy(logits, labels)
        prob = F.softmax(logits, dim=-1)
        pred = prob.argmax(dim=-1)
        total_loss += float(loss.item())
        n_batches += 1
        preds.extend(pred.cpu().numpy().tolist())
        probs.extend(prob[:, 1].cpu().numpy().tolist())
        labels_all.extend(labels.cpu().numpy().tolist())

    pred_np = np.asarray(preds)
    label_np = np.asarray(labels_all)
    prob_np = np.asarray(probs)
    tp = int(((pred_np == 1) & (label_np == 1)).sum())
    fp = int(((pred_np == 1) & (label_np == 0)).sum())
    tn = int(((pred_np == 0) & (label_np == 0)).sum())
    fn = int(((pred_np == 0) & (label_np == 1)).sum())
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    accuracy = (tp + tn) / (tp + fp + tn + fn + 1e-8)
    denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = (tp * tn - fp * fn) / (denom + 1e-8)
    return total_loss / max(n_batches, 1), {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "mcc": float(mcc),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "pred_mean": float(prob_np.mean()) if len(prob_np) else 0.0,
        "pred_std": float(prob_np.std()) if len(prob_np) else 0.0,
        "decision_rule": "argmax_softmax",
    }


def evaluate_splits(model, datasets, batch_size, device, split_names):
    return {
        split: (lambda result: {"loss": result[0], "metrics": result[1]})(
            evaluate_split(model, datasets[split], batch_size, device)
        )
        for split in split_names
    }


parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, required=True)
parser.add_argument("--name", required=True)
parser.add_argument("--resume-stage1", type=Path)
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--batch-size", type=int, default=16)
parser.add_argument("--head-lr", type=float, default=1e-4)
parser.add_argument("--encoder-lr", type=float, default=2e-5)
parser.add_argument("--encoder-kind", choices=("codebert", "mlp"), default="codebert")
parser.add_argument("--mlp-embedding-dim", type=int, default=256)
parser.add_argument("--mlp-hidden-dim", type=int, default=512)
parser.add_argument("--mlp-dropout", type=float, default=0.1)
parser.add_argument("--mlp-layer-norm", action="store_true")
parser.add_argument("--class-weight-multiplier", type=float, default=1.0)
parser.add_argument("--lambda-cf", type=float, default=0.2)
parser.add_argument("--cf-margin", type=float, default=0.5)
parser.add_argument("--top-fraction", type=float, default=1.0)
parser.add_argument("--min-top-k", type=int, default=2)
parser.add_argument("--max-top-k", type=int, default=2)
parser.add_argument("--selection-metric", default="f1", choices=["f1", "mcc"])
parser.add_argument("--seed", type=int, default=20260715)
add_input_options(parser)
args = parser.parse_args()
if args.top_fraction != 1 or args.min_top_k != args.max_top_k or args.max_top_k < 1:
    parser.error("Final loss requires --top-fraction 1 and equal positive --min-top-k/--max-top-k")

LOG = ROOT / "experiments/logs" / f"{args.name}_stage2_counterfactual_strict_softmax.log"
RESULT = ROOT / "experiments/checkpoints/main" / f"{args.name}_stage2_counterfactual_strict_softmax_results.json"
CKPT = ROOT / "experiments/checkpoints/main" / f"{args.name}_stage2_counterfactual_strict_softmax_best.pt"
LOG.parent.mkdir(parents=True, exist_ok=True)
LOG.write_text("", encoding="utf-8")
set_seed(args.seed)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA required")
device = "cuda"

log("=" * 80)
log(f"Softmax Strict Counterfactual Stage II for {args.name}")
log(f"DATA={args.data}")
log(f"resume_stage1={args.resume_stage1}")
log(f"initialization={'stage1_checkpoint' if args.resume_stage1 else 'direct_encoder_initialization'}")
log(
    f"encoder_kind={args.encoder_kind}, mlp_embedding_dim={args.mlp_embedding_dim}, "
    f"mlp_hidden_dim={args.mlp_hidden_dim}, mlp_dropout={args.mlp_dropout}, "
    f"mlp_layer_norm={args.mlp_layer_norm}"
)

splits = load_splits(args.data)
attach_inputs(args, (row for rows in splits.values() for row in rows))
for split, rows in splits.items():
    log(f"{split}: n={len(rows)}, targets={dict(Counter(row['target'] for row in rows))}")

train_counts = Counter(row["target"] for row in splits["train"])
class_weight = (train_counts.get(0, 0) / train_counts.get(1, 1)) * args.class_weight_multiplier
log(f"positive_class_weight={class_weight:.6f}")
log(
    f"lambda_cf={args.lambda_cf:.4f}, cf_margin={args.cf_margin:.4f}, "
    f"top_fraction={args.top_fraction:.4f}, min_top_k={args.min_top_k}, max_top_k={args.max_top_k}"
)

datasets = {split: EvidenceDataset(rows) for split, rows in splits.items()}
model = load_model(args.resume_stage1, device, args)
log(f"torch={torch.__version__}, cuda={torch.cuda.get_device_name(0)}")

best_score = -float("inf")
results = {
    "data": str(args.data),
    "graph_reasoner": "rgat",
    "gnn_hidden": model.gnn_hidden,
    "role_mode": args.role_mode,
    "roles": str(args.roles) if args.roles else None,
    "name": args.name,
    "resume_stage1": str(args.resume_stage1),
    "initialization": "stage1_checkpoint" if args.resume_stage1 else "direct_encoder_initialization",
    "seed": args.seed,
    "encoder": {
        "kind": args.encoder_kind,
        "tokenizer": "microsoft/codebert-base",
        "max_length": 512,
        "embedding_dim": args.mlp_embedding_dim if args.encoder_kind == "mlp" else None,
        "pooling": "masked_mean_non_padding" if args.encoder_kind == "mlp" else "cls",
        "mlp_hidden_dim": args.mlp_hidden_dim if args.encoder_kind == "mlp" else None,
        "mlp_dropout": args.mlp_dropout if args.encoder_kind == "mlp" else None,
        "layer_norm_after_pool_and_output": args.mlp_layer_norm if args.encoder_kind == "mlp" else None,
        "output_dim": 768,
        "pretrained": args.encoder_kind == "codebert",
    },
    "class_weight": class_weight,
    "loss": "cross_entropy_softmax_plus_final_logit_counterfactual",
    "counterfactual": {
        "lambda_cf": args.lambda_cf,
        "margin": args.cf_margin,
        "top_fraction": args.top_fraction,
        "min_top_k": args.min_top_k,
        "max_top_k": args.max_top_k,
        "selection_rule": "disjoint detached log-odds tails; k_eff=min(k,n_pool//2)",
        "perturbation_rule": "physical node deletion; aligned logit margin, opposite zero margin",
    },
    "target_counts": {split: dict(Counter(row["target"] for row in rows)) for split, rows in splits.items()},
    "epochs": {},
}

baseline = evaluate_splits(model, datasets, args.batch_size, device, ("val",))
results["baseline"] = baseline
log(f"Baseline val={baseline['val']['metrics']}")

for epoch in range(1, args.epochs + 1):
    start = time.perf_counter()
    train_stats = train_epoch(
        model,
        datasets["train"],
        args.batch_size,
        device,
        args.encoder_lr,
        args.head_lr,
        class_weight,
        args.lambda_cf,
        args.cf_margin,
        args.max_top_k,
    )
    evals = evaluate_splits(model, datasets, args.batch_size, device, ("val",))
    val_score = float(evals["val"]["metrics"][args.selection_metric])
    ckpt_epoch = ROOT / "experiments/checkpoints/main" / f"{args.name}_stage2_epoch{epoch}.pt"
    torch.save(model.state_dict(), ckpt_epoch)
    best_note = ""
    if val_score > best_score:
        best_score = val_score
        torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, args.selection_metric: best_score}, CKPT)
        best_note = " saved_best"
    elapsed = time.perf_counter() - start
    results["epochs"][str(epoch)] = {
        "checkpoint": str(ckpt_epoch),
        "train_stats": train_stats,
        "seconds": elapsed,
        **evals,
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    log(
        f"Epoch {epoch}: loss={train_stats['loss']:.4f}, cls={train_stats['cls_loss']:.4f}, "
        f"cf={train_stats['cf_loss']:.4f}, valid_cf_per_batch={train_stats['valid_cf_per_batch']:.2f}, "
        f"val_f1={evals['val']['metrics']['f1']:.4f}, seconds={elapsed:.1f}, "
        f"checkpoint={ckpt_epoch}{best_note}"
    )

if CKPT.exists():
    best_model = load_model(CKPT, device, args)
    final = evaluate_splits(best_model, datasets, args.batch_size, device, ("val", "test"))
    results["best_checkpoint"] = str(CKPT)
    results["best_eval"] = final
    log(f"Best checkpoint eval val={final['val']['metrics']} test={final['test']['metrics']}")

RESULT.write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
log(f"Results saved to {RESULT}")
