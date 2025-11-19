# Getting Started

This guide walks you through setting up the project locally and running your first training session.

## 1. Clone the Repository

```bash
git clone https://github.com/msaleh1888/intel-natural-scenes-resnet18.git
cd intel-natural-scenes-resnet18
```

## 2. Create a Virtual Environment

```bash
python -m venv venv
# Linux / Mac
source venv/bin/activate
# Windows
venv\Scripts\activate
```

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## 4. Prepare the Dataset

1. Download the **Intel Natural Scenes** dataset.
2. Place it under:

```text
data/raw/intel/
    seg_train/
    seg_test/
    seg_pred/   # optional, for inference
```

Each folder should contain six subfolders (one per class).

## 5. Run the Notebook

```bash
jupyter notebook
```

Open:

```text
notebooks/01_intel_resnet18.ipynb
```

Run the cells to:

- Train the model
- Validate performance
- Save the best checkpoint under `models/`

## 6. Where to Go Next

- Read the [Training Guide](training-guide.md) for details on the two‑phase training strategy.
- Check the [Architecture](architecture.md) to see how the project is structured.
