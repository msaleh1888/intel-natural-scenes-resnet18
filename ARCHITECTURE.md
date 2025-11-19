# Project Architecture – Intel Natural Scenes Classification (ResNet18)

This document describes the internal architecture of the project and how the main components interact.

The goal of the project is to train a ResNet18-based classifier on the **Intel Natural Scenes** dataset (6 classes: buildings, forest, glacier, mountain, sea, street). The dataset is organized under `data/raw/intel/` with `seg_train`, `seg_test`, and `seg_pred` folders.

---

## 1. High-Level Overview

At a high level, the project is split into:

- A **notebook** for experimentation and reporting
- A small **Python “library”** under `src/` that contains all reusable logic
- A **models** folder for saved checkpoints
- A **data** folder (ignored by Git) for the dataset

```text
intel-natural-scenes-resnet/
│
├── notebooks/
│   └── 01_intel_resnet18.ipynb
│
├── src/
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   └── utils.py
│
├── models/
│   └── intel_resnet18_best.pth
│
├── data/          # not tracked in Git
│   └── raw/
│       └── intel/
│
├── requirements.txt
└── README.md
```

---

## 2. Main Components

### 2.1 Data Layer (`src/dataset.py`)

- Implements the PyTorch Dataset
- Loads images from `seg_train`, `seg_test`, `seg_pred`
- Applies transforms & preprocessing
- Returns `(image_tensor, label)` or `(image_tensor, path)` for inference

---

### 2.2 Model Layer (`src/model.py`)

- Loads pretrained ResNet18
- Replaces final FC layer with a 6-class head
- Handles freezing/unfreezing layers for transfer learning phases

---

### 2.3 Training Layer (`src/train.py`)

- Implements training & validation loops
- Calculates loss, accuracy, logging
- Saves best checkpoint in `models/`

---

### 2.4 Utilities Layer (`src/utils.py`)

- Metrics
- Checkpointing helpers
- Device selection
- Seed setting & reproducibility helpers

---

## 3. Dataset Layout

```text
data/raw/intel/
    seg_train/
    seg_test/
    seg_pred/
```

Each folder contains six class subfolders.

---

## 4. Training Workflow

### Phase 1 – Train Classification Head

1. Freeze backbone
2. Train only final layer
3. Validate & save best model

### Phase 2 – Fine-Tune Layer4

1. Unfreeze final block + head
2. Two learning rates (small for backbone, higher for head)
3. Train & validate
4. Save improved checkpoint

---

## 5. Runtime Behavior (Per Epoch)

1. **Training**
   - Forward pass → loss → backward → optimizer step  
2. **Validation**
   - Forward pass only
   - Track accuracy & best model checkpoint

---

## 6. Extensibility

- Swap model backbone (ResNet34/50, EfficientNet)
- Add datasets with same Dataset interface
- Add inference script under `src/inference.py`
- Add augmentations or schedulers

---

## 7. Design Principles

- Clean separation of concerns
- Reproducible training
- Notebook used only for orchestration
- Minimal, clear, maintainable code structure

