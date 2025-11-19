# Training Guide

This project uses a **two‑phase transfer learning strategy** with ResNet18.

## Phase 1 – Train the Classification Head

1. Load **ResNet18 pretrained on ImageNet**.
2. Replace the final fully‑connected (FC) layer with a 6‑class classifier.
3. **Freeze** all backbone layers (no gradient updates).
4. Train only the final FC layer.

Benefits:

- Fast convergence
- Stable training
- Good baseline performance

### Typical Hyperparameters (example)

- Optimizer: `Adam` or `SGD`
- Learning rate (head): `1e-3` to `1e-4`
- Epochs: 5–10 for initial adaptation
- Loss: `CrossEntropyLoss`

## Phase 2 – Fine‑Tune the Last Block

1. Reload the best model from Phase 1.
2. **Unfreeze** the last block (e.g. `layer4`) and keep earlier layers frozen.
3. Use **two learning rates**:
   - smaller LR for the unfrozen backbone layers
   - higher LR for the classification head

Example:

- LR backbone: `1e-5`
- LR head: `1e-4`

This typically improves validation accuracy while keeping training stable.

## Training Loop Structure

Per epoch:

1. **Train step**
   - Iterate over training dataloader
   - Forward pass → compute loss
   - Backward pass → optimizer step
2. **Validation step**
   - Switch model to `eval()` mode
   - Disable gradients
   - Forward pass on validation set
   - Compute accuracy / loss
   - If improved → save checkpoint

## Checkpoints

- Best model saved to `models/intel_resnet18_best.pth` (or similar).
- You can later reuse this weight file for inference or further experiments.
