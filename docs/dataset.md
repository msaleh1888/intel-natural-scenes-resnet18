# Dataset

The project uses the **Intel Natural Scenes** dataset, a small scene‑classification dataset with six classes:

- `buildings`
- `forest`
- `glacier`
- `mountain`
- `sea`
- `street`

## Folder Layout

Expected layout under `data/raw/intel/`:

```text
data/raw/intel/
    seg_train/
        buildings/
        forest/
        glacier/
        mountain/
        sea/
        street/
    seg_test/
        buildings/
        forest/
        glacier/
        mountain/
        sea/
        street/
    seg_pred/      # optional, for inference
```

Each subfolder contains RGB images belonging to that scene type.

## Usage in Code

- A custom PyTorch `Dataset` reads images from these folders.
- Directory names are mapped to integer labels (e.g. `0..5`).
- Standard transforms are applied (resize, center‑crop or random‑crop, normalization).

## Train / Validation Split

A common approach:

- Use `seg_train` as the base
- Split a portion of it (e.g. 10–20%) as a **validation set**
- Use `seg_test` as a final test set (optional)

You can implement the split either:

- Ahead of time (by copying files into `train` / `val` folders), or
- In code, by using `SubsetRandomSampler` or `random_split`.
