from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models as tvm
from torchvision import transforms as T
from tqdm.auto import tqdm

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Display order used everywhere (clean first, then the corruptions).
CONDITIONS = ["clean", "rotated", "gaussian_noise", "gaussian_blur", "brightness_contrast"]

BICUBIC = T.InterpolationMode.BICUBIC
BILINEAR = T.InterpolationMode.BILINEAR

MODEL_SPECS = {
    "resnet18": {"display": "ResNet-18", "checkpoint": "models/resnet18_best.pth", "interp": BICUBIC},
    "efficientnet_b0": {"display": "EfficientNet-B0", "checkpoint": "models/efficientnet_b0_checkpoint.pth", "interp": BILINEAR},
    "vit": {"display": "ViT-B/16", "checkpoint": "models/vit.pt", "interp": BICUBIC},
}


class ImageListDataset(Dataset):
    def __init__(self, paths: list[Path], labels: list[int], transform: T.Compose) -> None:
        self.paths, self.labels, self.transform = paths, labels, transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as img:
            x = self.transform(img.convert("RGB"))
        return x, self.labels[idx]


class HFLogits(nn.Module):
    """Wrap a Hugging Face classifier so forward() returns a logits tensor."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=x).logits


def _state_dict(obj) -> dict:
    if isinstance(obj, dict) and "model_state_dict" in obj:
        return obj["model_state_dict"]
    return obj


def load_model(key: str, checkpoint: Path, num_classes: int) -> nn.Module:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if key == "resnet18":
        model = tvm.resnet18(num_classes=num_classes)
    elif key == "efficientnet_b0":
        model = tvm.efficientnet_b0(num_classes=num_classes)
    elif key == "vit":
        from transformers import ViTConfig, ViTForImageClassification

        meta = ckpt.get("meta", {}) if isinstance(ckpt, dict) else {}
        id2label = {int(k): v for k, v in meta.get("id2label", {}).items()} or None
        # Default ViTConfig == ViT-B/16 @ 224 (google/vit-base-patch16-224-in21k);
        # building it locally avoids a network download.
        config = ViTConfig(
            image_size=meta.get("image_size", 224),
            num_labels=num_classes,
            id2label=id2label,
            label2id={v: k for k, v in id2label.items()} if id2label else None,
        )
        model = HFLogits(ViTForImageClassification(config))
        model.model.load_state_dict(_state_dict(ckpt))
        return model.eval()
    else:
        raise ValueError(f"Unknown model {key!r}")
    model.load_state_dict(_state_dict(ckpt))
    return model.eval()


def build_transform(interp: T.InterpolationMode, size: int) -> T.Compose:
    return T.Compose([
        T.Resize((size, size), interpolation=interp),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def condition_root(data_dir: Path, condition: str) -> Path:
    return data_dir if condition == "clean" else data_dir / "transformed_test" / condition


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device, desc: str) -> np.ndarray:
    out = []
    for x, _ in tqdm(loader, desc=desc, leave=False, dynamic_ncols=True):
        logits = model(x.to(device, non_blocking=True))
        out.append(torch.softmax(logits.float(), dim=1).cpu())
    return torch.cat(out).numpy()


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def confusion(y: np.ndarray, p: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(y * k + p, minlength=k * k).reshape(k, k)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("EuroSAT"))
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/evaluation"))
    ap.add_argument("--models", default=",".join(MODEL_SPECS), help="Comma-separated subset of: " + ", ".join(MODEL_SPECS))
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--max-samples", type=int, default=None, help="Limit test images (smoke test)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    for m in model_keys:
        if m not in MODEL_SPECS:
            raise SystemExit(f"Unknown model {m!r}; choose from {list(MODEL_SPECS)}")

    label_map = json.loads((args.data_dir / "label_map.json").read_text())
    classes = [name for name, _ in sorted(label_map.items(), key=lambda kv: kv[1])]
    k = len(classes)

    test = pd.read_csv(args.data_dir / "test.csv")[["Filename", "Label", "ClassName"]]
    if args.max_samples:
        test = test.head(args.max_samples)
    y = test["Label"].to_numpy()
    print(f"Device: {device} | test images: {len(test)} | conditions: {conditions}")

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    pred_frames, summary_rows, per_class_rows = [], [], []
    cms: dict[str, dict[str, list]] = {}

    for key in model_keys:
        spec = MODEL_SPECS[key]
        model = load_model(key, Path(spec["checkpoint"]), k).to(device)
        tf = build_transform(spec["interp"], args.image_size)
        probs_by_cond: dict[str, np.ndarray] = {}
        cms[key] = {}

        for cond in conditions:
            root = condition_root(args.data_dir, cond)
            paths = [root / f for f in test["Filename"]]
            missing = [p for p in paths if not p.is_file()]
            if missing:
                raise FileNotFoundError(f"{len(missing)} images missing for {cond}, e.g. {missing[0]}")
            loader = DataLoader(ImageListDataset(paths, y.tolist(), tf), batch_size=args.batch_size,
                                shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")
            probs = predict(model, loader, device, f"{key}/{cond}")
            probs_by_cond[cond] = probs
            pred = probs.argmax(1)
            correct = pred == y

            cm = confusion(y, pred, k)
            cms[key][cond] = cm.tolist()

            acc = float(correct.mean())
            lo, hi = wilson_ci(int(correct.sum()), len(y))
            tp = np.diag(cm).astype(float)
            recall = tp / np.maximum(cm.sum(1), 1)
            precision = tp / np.maximum(cm.sum(0), 1)
            f1 = np.divide(2 * precision * recall, precision + recall,
                           out=np.zeros(k), where=(precision + recall) > 0)
            nll = float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1)).mean())
            summary_rows.append({
                "model": key, "model_display": spec["display"], "condition": cond, "n": len(y),
                "correct": int(correct.sum()), "accuracy": acc, "acc_ci_low": lo, "acc_ci_high": hi,
                "macro_f1": float(f1.mean()), "macro_precision": float(precision.mean()),
                "macro_recall": float(recall.mean()), "nll": nll,
                "mean_confidence": float(probs.max(1).mean()),
            })
            for i, cls in enumerate(classes):
                n_i = int(cm[i].sum())
                clo, chi = wilson_ci(int(cm[i, i]), n_i)
                per_class_rows.append({
                    "model": key, "model_display": spec["display"], "condition": cond,
                    "class_id": i, "class": cls, "support": n_i, "correct": int(cm[i, i]),
                    "accuracy": float(recall[i]), "acc_ci_low": clo, "acc_ci_high": chi,
                    "precision": float(precision[i]), "f1": float(f1[i]),
                })

            frame = pd.DataFrame({
                "model": key, "condition": cond, "filename": test["Filename"].to_numpy(),
                "true_label": y, "true_class": test["ClassName"].to_numpy(),
                "pred_label": pred, "pred_class": np.array(classes)[pred],
                "confidence": probs.max(1), "correct": correct,
            })
            for i, cls in enumerate(classes):
                frame[f"prob_{cls}"] = probs[:, i]
            pred_frames.append(frame)
            print(f"  {spec['display']:<16s} {cond:<20s} acc={acc:.4f}  [{lo:.4f}, {hi:.4f}]")

        (out / key).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / key / "probs.npz", labels=y, filenames=test["Filename"].to_numpy(),
                            classes=np.array(classes), **probs_by_cond)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    preds = pd.concat(pred_frames, ignore_index=True)
    summary = pd.DataFrame(summary_rows)
    per_class = pd.DataFrame(per_class_rows)

    # Merge with any previously saved models so partial re-runs don't drop data.
    def merge(new: pd.DataFrame, path: Path) -> pd.DataFrame:
        if path.exists():
            old = pd.read_csv(path)
            old = old[~(old["model"].isin(model_keys) & old["condition"].isin(conditions))]
            new = pd.concat([old, new], ignore_index=True)
        new.to_csv(path, index=False)
        return new

    merge(preds, out / "predictions.csv")
    summary = merge(summary, out / "summary.csv")
    merge(per_class, out / "per_class.csv")

    cm_path = out / "confusion_matrices.json"
    all_cms = json.loads(cm_path.read_text())["matrices"] if cm_path.exists() else {}
    for m, d in cms.items():
        all_cms.setdefault(m, {}).update(d)
    cm_path.write_text(json.dumps({"classes": classes, "rows": "true", "cols": "predicted",
                                   "matrices": all_cms}, indent=1))

    pivot = summary.pivot(index="model_display", columns="condition", values="accuracy")
    print("\nAccuracy\n" + pivot[[c for c in CONDITIONS if c in pivot.columns]].round(4).to_string())
    print(f"\nSaved results to {out}/")


if __name__ == "__main__":
    main()
