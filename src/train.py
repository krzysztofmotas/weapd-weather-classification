import argparse
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import DATA, ROOT, SPLIT, WeatherDataset, eval_transform, load_split, train_transform
from experiment_log import log_run, score
from model import build_model

DEFAULT_EPOCHS = {"frozen": 10, "finetune": 12}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="resnet18", choices=["resnet18", "mobilenet_v3_large"])
    parser.add_argument("--strategy", required=True, choices=["frozen", "finetune"])
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate nowej warstwy")
    parser.add_argument("--backbone-lr", type=float, default=1e-4, help="tylko dla finetune")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--optimizer", default="adamw", choices=["adamw", "sgd"], help="sgd używa StepLR")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--strong-augmentation", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--notes", default="")
    args = parser.parse_args()
    args.epochs = args.epochs or DEFAULT_EPOCHS[args.strategy]
    return args


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loaders(args):
    table, classes = load_split(args.split)
    train_set = WeatherDataset(table[table["split"] == "train"], classes, train_transform(args.strong_augmentation), args.data)
    val_set = WeatherDataset(table[table["split"] == "val"], classes, eval_transform(), args.data)
    options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": args.workers > 0,
    }
    order = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_set, shuffle=True, generator=order, **options)
    return train_loader, DataLoader(val_set, **options), classes


def make_optimizer(model, head, args):
    head_parameters = list(head.parameters())
    if args.strategy == "frozen":
        model.requires_grad_(False)
        head.requires_grad_(True)
        groups = [{"params": head_parameters, "lr": args.lr}]
    else:
        head_ids = {id(p) for p in head_parameters}
        backbone = [p for p in model.parameters() if id(p) not in head_ids]
        groups = [
            {"params": backbone, "lr": args.backbone_lr},
            {"params": head_parameters, "lr": args.lr},
        ]
    if args.optimizer == "sgd":
        return torch.optim.SGD(groups, momentum=0.9, weight_decay=args.weight_decay)
    return torch.optim.AdamW(groups, weight_decay=args.weight_decay)


def make_scheduler(optimizer, args):
    if args.optimizer == "sgd":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)


def describe_options(args):
    options = []
    if args.optimizer != "adamw":
        options.append(f"optimizer={args.optimizer}")
    if args.label_smoothing:
        options.append(f"label_smoothing={args.label_smoothing}")
    if args.strong_augmentation:
        options.append("strong_augmentation")
    if args.strategy == "finetune":
        options.append(f"backbone_lr={args.backbone_lr}")
    return " ".join(options)


def train_epoch(model, head, loader, criterion, optimizer, device, frozen):
    if frozen:
        # requires_grad=False nie zatrzymuje aktualizacji statystyk BatchNorm, robi to dopiero eval().
        model.eval()
        head.train()
    else:
        model.train()

    total_loss, targets, predictions = 0.0, [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
        targets += labels.tolist()
        predictions += logits.argmax(1).tolist()
    return total_loss / len(targets), score(targets, predictions)


@torch.inference_mode()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, targets, predictions = 0.0, [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += criterion(logits, labels).item() * len(labels)
        targets += labels.tolist()
        predictions += logits.argmax(1).tolist()
    return total_loss / len(targets), score(targets, predictions)


def train(args, run_id):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, classes = make_loaders(args)
    model, head = build_model(args.model, len(classes))
    model.to(device)

    train_criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    val_criterion = nn.CrossEntropyLoss()
    optimizer = make_optimizer(model, head, args)
    scheduler = make_scheduler(optimizer, args)

    checkpoint_path = args.output / "models" / f"{run_id}.pt"
    history_path = args.output / "experiments" / f"{run_id}.csv"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    history, best = [], None
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        train_loss, train_metrics = train_epoch(
            model, head, train_loader, train_criterion, optimizer, device, args.strategy == "frozen",
        )
        val_loss, val_metrics = evaluate(model, val_loader, val_criterion, device)
        scheduler.step()

        history.append({
            "epoch": epoch,
            "train_loss": train_loss, "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_loss, "val_macro_f1": val_metrics["macro_f1"],
            "val_accuracy": val_metrics["accuracy"],
            "seconds": time.perf_counter() - start,
        })
        pd.DataFrame(history).round(4).to_csv(history_path, index=False, lineterminator="\n")
        print(
            f"{epoch:2}/{args.epochs}  train loss {train_loss:.3f} F1 {train_metrics['macro_f1']:.3f}  "
            f"val loss {val_loss:.3f} F1 {val_metrics['macro_f1']:.3f} acc {val_metrics['accuracy']:.3f}  "
            f"{history[-1]['seconds']:.0f}s", flush=True,
        )

        if best is None or val_metrics["macro_f1"] > best["macro_f1"]:
            best = {**val_metrics, "epoch": epoch}
            torch.save({
                "model": args.model, "strategy": args.strategy, "classes": classes,
                "epoch": epoch, "val": val_metrics, "state_dict": model.state_dict(),
            }, checkpoint_path)
    return best


def main():
    args = parse_args()
    run_id = f"{args.model}_{args.strategy}_s{args.seed}_{datetime.now():%m%d-%H%M%S}"
    run = {
        "run_id": run_id, "model": args.model, "strategy": args.strategy, "seed": args.seed,
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
    }
    args.notes = f"{args.notes} {describe_options(args)}".strip()
    try:
        best = train(args, run_id)
    except (Exception, KeyboardInterrupt) as error:
        log_run(args.output, **run, status="failed", notes=f"{args.notes} {type(error).__name__}: {error}".strip())
        raise
    log_run(
        args.output, **run, status="ok", val_macro_f1=best["macro_f1"], val_accuracy=best["accuracy"],
        notes=f"{args.notes} best_epoch={best['epoch']}".strip(),
    )
    print(f"{run_id}: najlepsza epoka {best['epoch']}, val macro-F1 {best['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
