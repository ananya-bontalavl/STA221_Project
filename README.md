# Evaluating the Robustness of Pretrained Deep Learning Models to Image Transformations in Satellite Imagery

## Overview

This project investigates the robustness of pretrained deep learning models when classifying satellite imagery under different image transformations. Using the EuroSAT land-cover classification dataset, we evaluate and compare three pretrained architectures:

- **ResNet-18**
- **EfficientNet-B0**
- **Vision Transformer (ViT-B/16)**

Although all three models achieve high classification accuracy on clean satellite images, their performance can differ substantially when images are subjected to visual perturbations.

The objective is to understand how different image transformations affect classification performance, identify which models are more resilient to these changes, and examine the types of classification errors introduced by each transformation.

## Dataset

We use the **EuroSAT RGB dataset**, which consists of satellite images belonging to 10 land-cover classes.

The dataset contains 27,000 RGB images, originally sized 64 × 64 pixels, distributed across the following classes:

1. AnnualCrop
2. Forest
3. HerbaceousVegetation
4. Highway
5. Industrial
6. Pasture
7. PermanentCrop
8. Residential
9. River
10. SeaLake

The dataset is divided into three subsets:

| Split | Number of images |
|---|---:|
| Training | 18,900 |
| Validation | 5,400 |
| Testing | 2,700 |
| **Total** | **27,000** |

The dataset directory contains the original class folders, CSV files defining the data splits, and a label mapping file.

## Methodology

### Model Architectures

We evaluate three pretrained image classification architectures:

- **ResNet-18:** A convolutional neural network that uses residual connections to facilitate deeper feature learning.
- **EfficientNet-B0:** A convolutional neural network designed to balance network depth, width, and resolution for computational efficiency.
- **ViT-B/16:** A Vision Transformer that processes images as sequences of patches using self-attention mechanisms.

All models are fine-tuned for the 10-class EuroSAT classification task.

### Image Preprocessing

The original 64 × 64 images are resized to 224 × 224 pixels to accommodate the input requirements of the pretrained architectures.

ImageNet normalization is applied using the corresponding channel-wise mean and standard deviation. The interpolation method differs by architecture: bilinear interpolation is used for EfficientNet-B0, while bicubic interpolation is used for ResNet-18 and ViT-B/16.

### Image Transformations

To evaluate robustness, we generate four types of transformations on the test images:

| Transformation | Configuration |
|---|---|
| Gaussian Noise | Mean = 0, standard deviation = 10 |
| Gaussian Blur | 5 × 5 kernel, sigma = 1 |
| Random Rotation | Random angle between -180° and 180° |
| Brightness and Contrast | Alpha = [0.6, 1.4], beta = [-40, 40] |

The same underlying test images and their corresponding ground-truth labels are used across the evaluation conditions.

### Evaluation Metrics

Model performance is assessed using:

- **Accuracy:** Overall proportion of correctly classified images.
- **Macro F1-score:** Average F1-score across all land-cover classes.
- **Confusion Matrices:** Class-level classification errors and misclassification patterns.
- **Prediction Flip Rate:** Proportion of images whose predicted class changes after applying a transformation.

These metrics provide complementary perspectives on model performance under clean and transformed conditions.

## Project Structure

```text
STA221_Project/
├── EuroSAT/
│   ├── [10 land-cover class directories]
│   ├── train.csv
│   ├── validation.csv
│   ├── test.csv
│   ├── label_map.json
│   └── transformed_test/
│       ├── gaussian_noise/
│       ├── gaussian_blur/
│       ├── rotated/
│       └── brightness_contrast/
│
├── EDA.ipynb
├── generate_transformation.ipynb
├── train_resnet18.ipynb
├── efficient_netb0.ipynb
├── efficient_net_results.ipynb
├── resnet18_figures.ipynb
├── finetune_vit.py
├── evaluate_models.py
├── plot_evaluations.py
│
├── results/
│   └── resnet18/
│       ├── evaluation metrics and predictions
│       └── confusion matrices and figures
│
├── eda_outputs/
├── requirements.txt
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.9 or later (use a version compatible with the dependencies in `requirements.txt`)
- Git
- pip

### 1. Clone the repository

```bash
git clone <repository-url>
cd STA221_Project
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment:

**macOS / Linux**
```bash
source .venv/bin/activate
```

**Windows**
```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the dataset

Download or obtain the EuroSAT RGB dataset and organize it according to the directory structure shown above.

Ensure that the dataset split CSV files, label mapping, and transformed test images are available in their expected locations before running the corresponding notebooks or scripts.

## Running the Project

The project is organized into exploratory analysis, transformation generation, model training, and evaluation workflows.

### Exploratory Data Analysis

Open and run:

```text
EDA.ipynb
```

This notebook contains the exploratory analysis of the EuroSAT dataset, including image characteristics and class distributions.

EDA outputs are stored in the `eda_outputs/` directory.

### Generate Image Transformations

Open and run:

```text
generate_transformation.ipynb
```

This notebook generates the transformed test datasets used in the robustness experiments:

- Gaussian noise
- Gaussian blur
- Random rotation
- Brightness and contrast adjustments

The generated images are organized under `EuroSAT/transformed_test/`.

### Model Training

The repository contains model-specific training workflows:

- `train_resnet18.ipynb` – ResNet-18 training.
- `efficient_netb0.ipynb` – EfficientNet-B0 training.
- `finetune_vit.py` – Vision Transformer fine-tuning.

`efficient_net_results.ipynb` and `resnet18_figures.ipynb` support model result analysis and visualization.

Note that training configurations and augmentation strategies are not identical across all three architectures. In particular, ViT uses horizontal flipping and mild color jitter during training, whereas the CNN training workflows do not use the same augmentation strategy.

### Model Evaluation

The script:

```bash
python evaluate_models.py
```

is used to evaluate the trained models on clean and transformed test images.

Refer to the script's available arguments and configuration for model checkpoint paths, evaluation conditions, and output locations.

### Visualization

Use:

```text
plot_evaluations.py
```

to generate visualizations from the evaluation results.

## Experimental Findings

The experiments show that the three architectures achieve comparable performance on clean EuroSAT test images, but exhibit different levels of robustness under image transformations.

The Vision Transformer demonstrates stronger robustness to several of the evaluated perturbations, particularly Gaussian noise and blur. The CNN-based models experience more substantial performance degradation under these conditions.

These findings highlight that high accuracy on clean satellite imagery does not necessarily translate into reliable predictions when image quality or visual characteristics change.

However, differences in model architecture, pretraining, and training configurations should be considered when interpreting the results. The experiments do not isolate architecture as the sole cause of the observed robustness differences.

## Limitations and Future Work

Several limitations should be considered:

- The models use different architectures and training configurations.
- Data augmentation strategies differ across the training workflows.
- The evaluation is limited to four synthetic image transformations.
- Results on EuroSAT may not generalize directly to other satellite imagery datasets or real-world acquisition conditions.

Future work could explore additional transformations, controlled training configurations, robustness under combined perturbations, and evaluation on other remote sensing datasets.

## Repository Contents

This repository contains the notebooks, scripts, dataset split files, transformation-generation workflow, evaluation utilities, and selected experimental outputs used in the project.

The project was developed as part of **STA 221: Statistical Learning**, University of California, Davis.
