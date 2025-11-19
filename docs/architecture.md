# Architecture

This page summarizes the internal structure of the project. For a more detailed description, you can also check the `ARCHITECTURE.md` file at the repository root.

## High‑Level Layout

```text
intel-natural-scenes-resnet/
├── notebooks/
│   └── 01_intel_resnet18.ipynb
├── src/
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   └── utils.py
├── models/
├── data/
└── docs/
```

### Main Modules

- **`src/dataset.py`**  
  Data loading, transforms, and dataset definitions.

- **`src/model.py`**  
  ResNet18 construction, classifier head, freezing/unfreezing layers.

- **`src/train.py`**  
  Training and validation loops, checkpoint saving.

- **`src/utils.py`**  
  Helper utilities (metrics, device selection, seeding, paths, etc.).

The Jupyter notebook in `notebooks/` orchestrates the workflow but delegates core logic to the `src/` modules.
