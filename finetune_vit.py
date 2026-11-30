from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import ViTForImageClassification, get_cosine_schedule_with_warmup

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class EuroSATCSVDataset(Dataset):
    """Images/labels loaded from one of the provided EuroSAT CSV split files.

    Parameters
    ----------
    csv_path:
        Path to a CSV with at least ``Filename`` and ``Label`` columns.
    data_dir:
        EuroSAT root directory; ``Filename`` values are resolved against it.
    transform:
        torchvision transform applied to each PIL image.
    root_override:
        Optional directory to resolve filenames against instead of ``data_dir``.
        Used to evaluate the corrupted copies of the test set, which mirror the
        original ``<class>/<name>.jpg`` layout under a different root.
    max_samples:
        If set, keep only the first ``max_samples`` rows (useful for smoke tests).
    """

    def __init__(
        self,
        csv_path: Path,
        data_dir: Path,
        transform: Any | None = None,
        root_override: Path | None = None,
        max_samples: int | None = None,
    ) -> None:
        df = pd.read_csv(csv_path)
        missing_cols = {"Filename", "Label"} - set(df.columns)
        if missing_cols:
            raise ValueError(f"{csv_path} is missing columns: {sorted(missing_cols)}")
        if max_samples is not None:
            df = df.head(max_samples).reset_index(drop=True)

        base = Path(root_override) if root_override is not None else Path(data_dir)
        self.samples: list[tuple[Path, int]] = []
        for filename, label in zip(df["Filename"], df["Label"]):
            path = base / str(filename)
            if not path.is_file():
                raise FileNotFoundError(f"Missing image listed in {csv_path}: {path}")
            self.samples.append((path, int(label)))

        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        with Image.open(path) as image:
            image = image.convert("RGB")  # discard alpha / force 3 channels
            if self.transform is not None:
                image = self.transform(image)
        return image, label


def build_transforms(image_size: int = 224, augment: bool = False) -> transforms.Compose:
    """Build the train/eval preprocessing pipelines.

    EuroSAT images are 64x64 while the pretrained ViT expects 224x224, so images
    are deterministically resized to ``image_size`` (bicubic) in both pipelines.
    Training adds only light augmentation (random flip + mild colour jitter).
    """

    ops: list[Any] = [
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
    ]
    if augment:
        ops += [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        ]
    ops += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(ops)


def build_model(
    model_name: str,
    id2label: dict[int, str],
    label2id: dict[str, int],
) -> ViTForImageClassification:
    """Load a pretrained ViT and replace its classifier head for EuroSAT."""

    model = ViTForImageClassification.from_pretrained(
        model_name,
        num_labels=len(id2label),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,  # pretrained head size != 10
    )
    return model


def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> int:
    """Number of correct predictions in a batch."""
    return int((logits.argmax(dim=-1) == labels).sum().item())


@dataclass
class EvalResult:
    loss: float
    accuracy: float
    n: int
    per_class_accuracy: dict[str, float] = field(default_factory=dict)
    confusion: list[list[int]] = field(default_factory=list)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    num_classes: int,
    id2label: dict[int, str],
    desc: str = "eval",
) -> EvalResult:
    """Return mean loss, accuracy and per-class accuracy over a dataloader."""

    model.eval()
    total_loss, total_correct, n = 0.0, 0, 0
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)

    progress = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)
    for pixel_values, labels in progress:
        pixel_values = pixel_values.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        outputs = model(pixel_values)
        logits = outputs.logits
        loss = criterion(logits, labels)
        total_loss += float(loss.item()) * labels.size(0)
        total_correct += accuracy_from_logits(logits, labels)
        n += labels.size(0)
        for true, pred in zip(labels.cpu().tolist(), logits.argmax(dim=-1).cpu().tolist()):
            confusion[true, pred] += 1
        progress.set_postfix(
            loss=f"{total_loss / max(n, 1):.4f}",
            acc=f"{total_correct / max(n, 1):.4f}",
        )

    per_class = {}
    for i in range(num_classes):
        support = int(confusion[i].sum())
        per_class[id2label.get(i, str(i))] = (
            float(confusion[i, i] / support) if support > 0 else 0.0
        )
    return EvalResult(
        loss=total_loss / max(n, 1),
        accuracy=total_correct / max(n, 1),
        n=n,
        per_class_accuracy=per_class,
        confusion=confusion.tolist(),
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scheduler: Any,
    scaler: torch.amp.GradScaler,
    use_amp: bool,
) -> tuple[float, float]:
    """Train for one epoch and return (mean loss, accuracy)."""

    model.train()
    total_loss, total_correct, n = 0.0, 0, 0

    progress = tqdm(loader, desc="train", leave=False, dynamic_ncols=True)
    for pixel_values, labels in progress:
        pixel_values = pixel_values.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", enabled=use_amp):
            outputs = model(pixel_values)
            logits = outputs.logits
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += float(loss.item()) * labels.size(0)
        total_correct += accuracy_from_logits(logits.detach(), labels)
        n += labels.size(0)
        progress.set_postfix(
            loss=f"{total_loss / max(n, 1):.4f}",
            acc=f"{total_correct / max(n, 1):.4f}",
            lr=f"{scheduler.get_last_lr()[0]:.2e}",
        )

    return total_loss / max(n, 1), total_correct / max(n, 1)


def save_checkpoint(model: nn.Module, meta: dict[str, Any], path: Path) -> None:
    """Save the model state dict plus metadata in a weights_only-friendly file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "meta": meta}, path)


def evaluate_transformed(
    model: nn.Module,
    args: argparse.Namespace,
    eval_transform: transforms.Compose,
    criterion: nn.Module,
    device: torch.device,
    id2label: dict[int, str],
    num_classes: int,
) -> dict[str, EvalResult]:
    """Evaluate on each corrupted copy of the test set under transformed_test/."""

    root = Path(args.data_dir) / "transformed_test"
    if not root.is_dir():
        print(f"[info] No transformed_test directory at {root}; skipping.")
        return {}

    test_csv = Path(args.data_dir) / "test.csv"
    results: dict[str, EvalResult] = {}
    for corruption in sorted(p for p in root.iterdir() if p.is_dir()):
        dataset = EuroSATCSVDataset(
            csv_path=test_csv,
            data_dir=args.data_dir,
            transform=eval_transform,
            root_override=corruption,
            max_samples=args.max_eval_samples,
        )
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        result = evaluate(
            model, loader, device, criterion, num_classes, id2label,
            desc=f"robust/{corruption.name}",
        )
        results[corruption.name] = result
        print(
            f"  [robustness] {corruption.name:<16s} n={result.n:5d}  "
            f"loss={result.loss:.4f}  acc={result.accuracy:.4f}"
        )
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, default=Path("EuroSAT"),
                        help="Root EuroSAT directory (default: EuroSAT)")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/vit_eurosat"),
                        help="Where to save checkpoints and logs")
    parser.add_argument("--model-name", type=str,
                        default="google/vit-base-patch16-224-in21k",
                        help="Hugging Face pretrained ViT checkpoint")
    parser.add_argument("--image-size", type=int, default=224,
                        help="Input resolution (must match the pretrained backbone)")
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=5e-5, help="Peak learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay")
    parser.add_argument("--warmup-ratio", type=float, default=0.1,
                        help="Fraction of training steps used for LR warmup")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"),
                        help="Compute device (default: auto)")
    parser.add_argument("--amp", action="store_true",
                        help="Use mixed precision (CUDA only)")
    parser.add_argument("--eval-transformed", action="store_true",
                        help="Also evaluate on transformed_test/ corrupted test sets")
    parser.add_argument("--patience", type=int, default=3,
                        help="Early stopping patience on validation accuracy (0 = disabled)")
    parser.add_argument("--max-train-samples", type=int, default=None,
                        help="Limit training samples (for smoke tests)")
    parser.add_argument("--max-eval-samples", type=int, default=None,
                        help="Limit train/val/test+transformed samples (for smoke tests)")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is unavailable.")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    use_amp = bool(args.amp and device.type == "cuda")
    print(f"Using device: {device}  |  mixed precision: {use_amp}")
    print(
        f"Epochs={args.epochs}  batch_size={args.batch_size}  lr={args.lr}  "
        f"weight_decay={args.weight_decay}  warmup_ratio={args.warmup_ratio}"
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # --- label mappings -------------------------------------------------
    with open(Path(args.data_dir) / "label_map.json", encoding="utf-8") as fh:
        label_map = json.load(fh)
    id2label = {int(v): k for k, v in label_map.items()}
    label2id = {k: int(v) for k, v in label_map.items()}
    num_classes = len(id2label)
    print(f"Classes ({num_classes}): {', '.join(id2label[i] for i in range(num_classes))}")

    # --- datasets / loaders ---------------------------------------------
    train_tf = build_transforms(args.image_size, augment=True)
    eval_tf = build_transforms(args.image_size, augment=False)

    def ds(name: str, transform: transforms.Compose, limit: int | None) -> EuroSATCSVDataset:
        return EuroSATCSVDataset(
            csv_path=Path(args.data_dir) / f"{name}.csv",
            data_dir=args.data_dir,
            transform=transform,
            max_samples=limit,
        )

    train_ds = ds("train", train_tf, args.max_train_samples)
    val_ds = ds("validation", eval_tf, args.max_eval_samples)
    test_ds = ds("test", eval_tf, args.max_eval_samples)

    def dl(dataset: Dataset, shuffle: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=args.num_workers > 0,
        )

    train_loader = dl(train_ds, shuffle=True)
    val_loader = dl(val_ds, shuffle=False)
    test_loader = dl(test_ds, shuffle=False)
    print(f"Split sizes: train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    # --- model / optimisation -------------------------------------------
    model = build_model(args.model_name, id2label, label2id).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(args.warmup_ratio * total_steps)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(f"Steps: {total_steps} total  |  {warmup_steps} warmup  |  {len(train_loader)} per epoch")

    # --- training loop ---------------------------------------------------
    best_val_acc, best_epoch, stale = -1.0, -1, 0
    best_path = args.output_dir / "best_model.pt"
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        print(
            f"\nEpoch {epoch:03d}/{args.epochs}  "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )
        train_loss, train_acc = train_one_epoch(
            model, train_loader, device, optimizer, criterion, scheduler, scaler, use_amp
        )
        val = evaluate(
            model, val_loader, device, criterion, num_classes, id2label, desc="val"
        )
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val.loss,
            "val_acc": val.accuracy,
        })
        print(
            f"Epoch {epoch:03d}/{args.epochs}  train_loss={train_loss:.4f} "
            f"train_acc={train_acc:.4f}  val_loss={val.loss:.4f} "
            f"val_acc={val.accuracy:.4f}  ({time.time() - start:.1f}s)"
        )

        if val.accuracy > best_val_acc:
            best_val_acc, best_epoch, stale = val.accuracy, epoch, 0
            save_checkpoint(
                model,
                {"epoch": epoch, "val_acc": val.accuracy, "id2label": id2label,
                 "model_name": args.model_name, "image_size": args.image_size},
                best_path,
            )
            print(f"  -> saved new best checkpoint (val_acc={val.accuracy:.4f}) to {best_path}")
        else:
            stale += 1
            if args.patience > 0 and stale >= args.patience:
                print(f"Early stopping: no improvement for {stale} epochs.")
                break

    # --- final evaluation with the best checkpoint ----------------------
    if best_epoch > 0:
        print(f"\nLoading best checkpoint from epoch {best_epoch} (val_acc={best_val_acc:.4f}).")
        ckpt = torch.load(best_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
    try:
        model.save_pretrained(args.output_dir / "best_hf")
    except Exception as exc:  # pragma: no cover - portability helper only
        print(f"[warn] Could not save HuggingFace-format model: {exc}")

    test = evaluate(
        model, test_loader, device, criterion, num_classes, id2label, desc="test"
    )
    print(f"\nTest set: n={test.n}  loss={test.loss:.4f}  acc={test.accuracy:.4f}")

    robustness: dict[str, EvalResult] = {}
    if args.eval_transformed:
        print("\nRobustness evaluation on corrupted test sets:")
        robustness = evaluate_transformed(
            model, args, eval_tf, criterion, device, id2label, num_classes
        )

    # --- persist metrics -------------------------------------------------
    def serialise(r: EvalResult) -> dict[str, Any]:
        return {
            "n": r.n,
            "loss": r.loss,
            "accuracy": r.accuracy,
            "per_class_accuracy": r.per_class_accuracy,
            "confusion": r.confusion,
        }

    metrics = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "history": history,
        "test": serialise(test),
        "robustness": {name: serialise(r) for name, r in robustness.items()},
    }
    metrics_path = args.output_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"\nMetrics saved to {metrics_path}")
    print(f"Done. Best model: {best_path}")


if __name__ == "__main__":
    main()


