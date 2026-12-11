# EuroSAT ViT fine-tuning

Fine-tune a pretrained Vision Transformer on the EuroSAT land-use/land-cover
dataset and measure its robustness to image corruptions.

## Data layout

`EuroSAT/` contains 27,500 RGB 64x64 images in 10 class folders plus three CSV
splits (70% / 20% / 10%):

| split | rows | CSV |
|---|---:|---|
| train | 18,900 | `EuroSAT/train.csv` |
| validation | 5,400 | `EuroSAT/validation.csv` |
| test | 2,700 | `EuroSAT/test.csv` |

Each CSV has `Filename` (relative to `EuroSAT/`) and `Label` / `ClassName`.
`EuroSAT/label_map.json` maps class names to label ids.

`EuroSAT/transformed_test/` contains corrupted copies of the **test** images
(same filenames and class folders) for four perturbations generated with
`generate_transformation.ipynb`:

- `gaussian_noise/` — additive Gaussian noise (sigma = 10)
- `gaussian_blur/` — 5x5 Gaussian blur (sigma = 1.0)
- `rotated/` — random rotation in [-180, 180] degrees
- `brightness_contrast/` — per-image contrast scale alpha in [0.6, 1.4] and
  brightness shift beta in [-40, 40]; the sampled values are stored in
  `brightness_contrast_params.csv`

## Method

`finetune_vit.py` loads `google/vit-base-patch16-224-in21k` via Hugging Face
`ViTForImageClassification`, replaces the classifier head with a 10-way head,
and fine-tunes it with AdamW (cosine schedule with warmup). Images are upsampled
from 64x64 to 224x224 to match the pretrained backbone. Training uses light
augmentation (random horizontal flip, mild colour jitter); validation/test use
deterministic resizing. The best checkpoint is selected by validation accuracy
(with optional early stopping), then evaluated on the clean test set and, with
`--eval-transformed`, on each corrupted test set.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python finetune_vit.py \
    --epochs 10 --batch-size 32 --lr 5e-5 \
    --amp --patience 3 --eval-transformed \
    --output-dir outputs/vit_eurosat
```

Useful options: `--model-name`, `--image-size`, `--device {auto,cpu,cuda}`,
`--num-workers`, `--seed`, `--max-train-samples` / `--max-eval-samples` (quick
smoke tests).

## Evaluate corrupted test sets

```bash
python evaluate_transformed.py \
    --model-dir outputs/vit_eurosat \
    --output outputs/vit_eurosat/transformed_metrics.json
```

Loads `best_hf/` (or `best_model.pt` with `--checkpoint`), evaluates the clean
test split plus every directory under `EuroSAT/transformed_test/`, and prints a
summary table with accuracy and the drop relative to the clean split. Detailed
per-class metrics and confusion matrices are written when `--output` is given.

Outputs (in `--output-dir`):

- `best_model.pt` — best state dict + metadata
- `best_hf/` — model saved in Hugging Face `from_pretrained` format
- `metrics.json` — per-epoch history, clean-test metrics and robustness metrics
  (loss, accuracy, per-class accuracy and confusion matrices)

## Evaluate all three checkpoints

`evaluate_models.py` loads the three fine-tuned checkpoints in `models/` and
evaluates them on the clean test split (`EuroSAT/test.csv`) and on each
corrupted copy under `EuroSAT/transformed_test/`. `plot_evaluations.py` then
builds every figure from the cached results, so new plots never need a re-run
of inference.

```bash
python evaluate_models.py            # inference, ~1 min on an RTX 4070
python plot_evaluations.py           # figures only (no GPU)
```

Options: `--models resnet18,efficientnet_b0,vit`, `--conditions`,
`--batch-size`, `--num-workers`, `--device`, `--max-samples` (smoke test).

Preprocessing: 64x64 -> 224x224, ImageNet mean/std. ViT and ResNet-18 use
bicubic resizing, EfficientNet-B0 uses bilinear. The CNN checkpoints have no
preprocessing metadata, so the interpolation was chosen on the validation split.

Saved data (`outputs/evaluation/`):

- `predictions.csv`: one row per model x condition x image (true/predicted
  label, confidence, correct flag, all 10 class probabilities)
- `<model>/probs.npz`: the same probabilities as arrays
- `summary.csv`: accuracy with 95% Wilson CI, macro F1/precision/recall, NLL
- `per_class.csv`: per-class accuracy (recall) with CI, precision, F1
- `confusion_matrices.json`: raw count matrices `[model][condition]`

Figures:

- `<model>/plots/cm_<condition>.png`: confusion matrix for each condition;
  `cm_all_conditions.png` puts all five side by side
- `<model>/plots/super_confusion_matrix.png`: 50 x 10 matrix, one row per
  (true class, condition) against the predicted class
- `<model>/plots/accuracy_by_condition.png`,
  `accuracy_by_class.png`, `accuracy_by_class_heatmap.png`
- `comparison/accuracy_by_condition.png`, `accuracy_drop_by_condition.png`,
  `accuracy_heatmap.png`, `accuracy_by_class.png`,
  `accuracy_by_class_heatmap.png`, plus the CSV tables behind them
