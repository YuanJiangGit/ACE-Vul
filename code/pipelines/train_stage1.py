#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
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
from torch.utils.data import DataLoader, WeightedRandomSampler


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/core"))
sys.path.insert(0, str(ROOT / "code/utils"))

from evidence_trainer import add_input_options, attach_inputs
from graph_builder import normalize_sample
from evidence_models import ContrastiveEvidenceModel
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


class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, scale):
        ctx.scale = scale
        return inputs.view_as(inputs)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.scale * grad_output, None


class ProjectEvidenceDataset(EvidenceDataset):
    def __init__(self, samples_with_evidence, project_ids):
        super().__init__(samples_with_evidence)
        self.project_ids = project_ids

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        item["project_id"] = self.project_ids[idx]
        return item


def project_collate_fn(batch):
    result = collate_fn(batch)
    result["project_ids"] = torch.tensor([item["project_id"] for item in batch], dtype=torch.long)
    return result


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


def train_one_epoch(
    model,
    dataset,
    batch_size,
    device,
    optimizer,
    class_weight,
    target_only,
    sample_weights=None,
) -> float:
    model.train()
    sampler = None
    if sample_weights is not None:
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(dataset),
            replacement=True,
        )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        collate_fn=collate_fn,
    )
    weight = torch.tensor([1.0, float(class_weight)], device=device)
    total_loss = 0.0
    n_batches = 0
    for batch in loader:
        labels = batch["labels"].to(device).long()
        result = _forward_batch(model, batch, device, force_no_evidence=target_only)
        logits = model.classifier.logits(result["h_x"], result["h_sup"], result["h_con"])
        loss = F.cross_entropy(logits, labels, weight=weight.to(dtype=logits.dtype))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += float(loss.item())
        n_batches += 1
    return total_loss / max(n_batches, 1)


def train_one_epoch_domain_adversarial(
    model,
    domain_head,
    dataset,
    batch_size,
    device,
    optimizer,
    class_weight,
    target_only,
    domain_lambda,
) -> tuple[float, float, float]:
    model.train()
    domain_head.train()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=project_collate_fn)
    weight = torch.tensor([1.0, float(class_weight)], device=device)
    total_loss = total_domain_loss = 0.0
    domain_correct = domain_total = n_batches = 0
    for batch in loader:
        labels = batch["labels"].to(device).long()
        project_ids = batch["project_ids"].to(device)
        result = _forward_batch(model, batch, device, force_no_evidence=target_only)
        logits = model.classifier.logits(result["h_x"], result["h_sup"], result["h_con"])
        classification_loss = F.cross_entropy(logits, labels, weight=weight.to(dtype=logits.dtype))
        known = project_ids >= 0
        if known.any():
            reversed_features = GradientReversal.apply(result["h_x"][known], float(domain_lambda))
            domain_logits = domain_head(reversed_features)
            domain_loss = F.cross_entropy(domain_logits, project_ids[known])
            domain_correct += int((domain_logits.argmax(dim=-1) == project_ids[known]).sum().item())
            domain_total += int(known.sum().item())
        else:
            domain_loss = torch.zeros((), device=device, dtype=classification_loss.dtype)
        loss = classification_loss + domain_loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(domain_head.parameters()), 1.0)
        optimizer.step()
        total_loss += float(classification_loss.item())
        total_domain_loss += float(domain_loss.item())
        n_batches += 1
    return (
        total_loss / max(n_batches, 1),
        total_domain_loss / max(n_batches, 1),
        domain_correct / max(domain_total, 1),
    )


@torch.no_grad()
def evaluate_split(model, dataset, batch_size, device, target_only) -> tuple[float, dict]:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    preds, probs, labels_all = [], [], []
    total_loss = 0.0
    n_batches = 0
    for batch in loader:
        labels = batch["labels"].to(device).long()
        result = _forward_batch(model, batch, device, force_no_evidence=target_only)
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


parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, required=True)
parser.add_argument("--name", required=True)
parser.add_argument("--epochs", type=int, default=10)
parser.add_argument("--batch-size", type=int, default=16)
parser.add_argument("--head-lr", type=float, default=1e-4)
parser.add_argument("--encoder-lr", type=float, default=2e-5)
parser.add_argument("--encoder-kind", choices=("codebert", "mlp"), default="codebert")
parser.add_argument("--mlp-embedding-dim", type=int, default=256)
parser.add_argument("--mlp-hidden-dim", type=int, default=512)
parser.add_argument("--mlp-dropout", type=float, default=0.1)
parser.add_argument("--mlp-layer-norm", action="store_true")
parser.add_argument("--class-weight-multiplier", type=float, default=1.0)
parser.add_argument(
    "--project-balance-alpha",
    type=float,
    default=0.0,
    help="Training sampling weight exponent: weight_i=count(project_i)^(-alpha).",
)
parser.add_argument(
    "--project-sample-cap",
    type=int,
    default=0,
    help="Cap each project's effective sample contribution without amplifying small projects.",
)
parser.add_argument("--stage1-target-only", action="store_true")
parser.add_argument("--domain-adversarial-lambda", type=float, default=0.0)
parser.add_argument("--domain-min-project-count", type=int, default=8)
parser.add_argument("--seed", type=int, default=20260715)
add_input_options(parser)
args = parser.parse_args()

LOG = ROOT / "experiments/logs" / f"{args.name}_stage1_softmax_epochs.log"
RESULT = ROOT / "experiments/checkpoints/main" / f"{args.name}_stage1_softmax_epochs_results.json"
LOG.parent.mkdir(parents=True, exist_ok=True)
LOG.write_text("", encoding="utf-8")
set_seed(args.seed)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA required")
device = "cuda"

log("=" * 80)
log(f"Stage I softmax epochs for {args.name}")
log(f"DATA={args.data}")
log(f"seed={args.seed}")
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

sample_weights = None
project_counts = Counter()
if args.project_balance_alpha > 0 and args.project_sample_cap > 0:
    raise ValueError("Use only one of --project-balance-alpha and --project-sample-cap")
if args.project_balance_alpha > 0 or args.project_sample_cap > 0:
    if args.project_sample_cap < 0:
        raise ValueError("--project-sample-cap must be non-negative")
    if not 0 < args.project_balance_alpha <= 1:
        if args.project_sample_cap == 0:
            raise ValueError("--project-balance-alpha must be in (0, 1]")
    project_keys = [row.get("project") or row.get("repo") or "__unknown__" for row in splits["train"]]
    project_counts.update(project_keys)
    if args.project_sample_cap > 0:
        weights = [min(1.0, args.project_sample_cap / project_counts[key]) for key in project_keys]
    else:
        weights = [project_counts[key] ** (-args.project_balance_alpha) for key in project_keys]
    mean_weight = sum(weights) / len(weights)
    sample_weights = torch.tensor([weight / mean_weight for weight in weights], dtype=torch.double)
    log(
        f"project_balance_alpha={args.project_balance_alpha:.3f}, "
        f"project_sample_cap={args.project_sample_cap}, "
        f"projects={len(project_counts)}, min_count={min(project_counts.values())}, "
        f"max_count={max(project_counts.values())}"
    )

domain_head = None
if args.domain_adversarial_lambda > 0:
    train_project_counts = Counter(row.get("project") or row.get("repo") or "__unknown__" for row in splits["train"])
    domain_projects = sorted(
        project for project, count in train_project_counts.items() if count >= args.domain_min_project_count
    )
    domain_project_to_id = {project: index for index, project in enumerate(domain_projects)}
    train_project_ids = [
        domain_project_to_id.get(row.get("project") or row.get("repo") or "__unknown__", -1)
        for row in splits["train"]
    ]
    if len(domain_projects) < 2:
        raise ValueError("Domain-adversarial training requires at least two eligible projects")
    datasets = {
        "train": ProjectEvidenceDataset(splits["train"], train_project_ids),
        "val": EvidenceDataset(splits["val"]),
        "test": EvidenceDataset(splits["test"]),
    }
    log(
        f"domain_adversarial_lambda={args.domain_adversarial_lambda:.6f}, "
        f"domain_min_project_count={args.domain_min_project_count}, "
        f"domain_projects={len(domain_projects)}, known_train_samples={sum(x >= 0 for x in train_project_ids)}"
    )
else:
    domain_projects = []
    datasets = {split: EvidenceDataset(rows) for split, rows in splits.items()}
model = ContrastiveEvidenceModel(
    encoder_name="microsoft/codebert-base",
    encoder_kind=args.encoder_kind,
    d_model=768,
    mlp_embedding_dim=args.mlp_embedding_dim,
    mlp_hidden_dim=args.mlp_hidden_dim,
    mlp_dropout=args.mlp_dropout,
    mlp_layer_norm=args.mlp_layer_norm,
).to(device)
model.classifier = SoftmaxEvidenceAwareClassifier(model.classifier).to(device)
optimizer_groups = [
    {"params": model.encoder.parameters(), "lr": args.encoder_lr},
    {"params": model.reasoner.parameters(), "lr": args.head_lr},
    {"params": model.classifier.parameters(), "lr": args.head_lr},
]
if args.domain_adversarial_lambda > 0:
    domain_head = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, len(domain_projects))).to(device)
    optimizer_groups.append({"params": domain_head.parameters(), "lr": args.head_lr})
optimizer = torch.optim.AdamW(
    optimizer_groups,
    weight_decay=0.01,
)
log(f"torch={torch.__version__}, cuda={torch.cuda.get_device_name(0)}")

results = {
    "data": str(args.data),
    "graph_reasoner": "rgat",
    "gnn_hidden": model.gnn_hidden,
    "role_mode": args.role_mode,
    "roles": str(args.roles) if args.roles else None,
    "name": args.name,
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
    "project_balance_alpha": args.project_balance_alpha,
    "project_sample_cap": args.project_sample_cap,
    "project_count": len(project_counts) if project_counts else None,
    "domain_adversarial_lambda": args.domain_adversarial_lambda,
    "domain_min_project_count": args.domain_min_project_count,
    "domain_project_count": len(domain_projects),
    "loss": "cross_entropy_softmax",
    "target_counts": {split: dict(Counter(row["target"] for row in rows)) for split, rows in splits.items()},
    "epochs": {},
}
RESULT.parent.mkdir(parents=True, exist_ok=True)

for epoch in range(1, args.epochs + 1):
    start = time.perf_counter()
    if domain_head is not None:
        train_loss, domain_loss, domain_accuracy = train_one_epoch_domain_adversarial(
            model,
            domain_head,
            datasets["train"],
            args.batch_size,
            device,
            optimizer,
            class_weight,
            args.stage1_target_only,
            args.domain_adversarial_lambda,
        )
    else:
        train_loss = train_one_epoch(
            model,
            datasets["train"],
            args.batch_size,
            device,
            optimizer,
            class_weight,
            args.stage1_target_only,
            sample_weights,
        )
        domain_loss = domain_accuracy = None
    ckpt = ROOT / "experiments/checkpoints/main" / f"{args.name}_stage1_epoch{epoch}.pt"
    torch.save(model.state_dict(), ckpt)
    val_loss, val_metrics = evaluate_split(model, datasets["val"], args.batch_size, device, args.stage1_target_only)
    elapsed = time.perf_counter() - start
    results["epochs"][str(epoch)] = {
        "checkpoint": str(ckpt),
        "train_loss": train_loss,
        "domain_loss": domain_loss,
        "domain_accuracy": domain_accuracy,
        "seconds": elapsed,
        "val": {"loss": val_loss, "metrics": val_metrics},
    }
    RESULT.write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    log(
        f"Epoch {epoch}: train_loss={train_loss:.4f}, "
        f"val_f1={val_metrics['f1']:.4f}, val_p={val_metrics['precision']:.4f}, val_r={val_metrics['recall']:.4f}, "
        f"seconds={elapsed:.1f}, checkpoint={ckpt}"
    )

log(f"Results saved to {RESULT}")
