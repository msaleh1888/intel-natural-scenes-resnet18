# System Design

This page explains how the system behaves as a whole: how data moves through the pipeline and how components interact.

## End‑to‑End Flow

1. **Raw data** is stored under `data/raw/intel/`.
2. A **Dataset** class reads image files and applies transforms.
3. A PyTorch **DataLoader** batches samples and feeds them to the model.
4. A **ResNet18** model processes each batch in a forward pass.
5. A **loss function** compares predictions to ground‑truth labels.
6. An **optimizer** updates model weights.
7. A **training loop** iterates over epochs, with periodic **validation**.
8. The **best model** is saved to disk for later inference.

## Key Design Ideas

- Two‑phase transfer learning (head training → fine‑tuning).
- Clear separation of concerns:
  - data, model, training, utilities.
- Checkpointing and validation in every epoch.
- Ready to be extended with:
  - more backbones,
  - different datasets,
  - advanced training tricks (AMP, schedulers, callbacks).

For a more detailed, prose‑style description, see `system_design.md` at the repository root.
