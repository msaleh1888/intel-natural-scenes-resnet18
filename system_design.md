# System Design – Intel Natural Scenes Classification (ResNet18)

This document describes the system‑level design of the project, focusing on data flow, component interactions, runtime behavior, and extension points. It complements the `ARCHITECTURE.md` file by looking at the project as a complete machine‑learning system.

---

# 1. System Overview

The system trains and evaluates a **ResNet18** classifier on the **Intel Natural Scenes** dataset using PyTorch.  
The workflow goes through four major stages:

1. **Data ingestion**  
2. **Model preparation**  
3. **Training and validation**  
4. **Model export & inference**

This is structured to be modular, reproducible, and extendable.

---

# 2. End‑to‑End Data Flow

```
        ┌──────────────────────┐
        │  Raw Dataset (Intel) │
        │ seg_train / test     │
        └──────────┬───────────┘
                   │
                   ▼
        ┌──────────────────────┐
        │   Dataset Class      │
        │ (Image loading +     │
        │  transforms)         │
        └──────────┬───────────┘
                   │
                   ▼
        ┌──────────────────────┐
        │   DataLoader         │
        │ (batching, workers)  │
        └──────────┬───────────┘
                   │
                   ▼
        ┌──────────────────────┐
        │     ResNet18         │
        │  (forward pass)      │
        └──────────┬───────────┘
                   │
                   ▼
        ┌──────────────────────┐
        │ Loss Function        │
        │ Optimizer + Scheduler│
        └──────────┬───────────┘
                   │
                   ▼
        ┌──────────────────────┐
        │  Training Loop       │
        │  (per epoch)         │
        └──────────┬───────────┘
                   │
                   ▼
        ┌──────────────────────┐
        │  Validation Loop     │
        │   Save best model    │
        └──────────────────────┘
```

---

# 3. Component Interaction

## 3.1 Dataset Layer
Responsible for:

- Scanning image directories  
- Mapping class‑folder names to integer labels  
- Applying augmentations  
- Returning tensor batches

**Inputs:**  
- `data/raw/intel/seg_train`  
- `data/raw/intel/seg_test`  

**Outputs:**  
- Batches of `(image_tensor, label)`  

---

## 3.2 Model Layer

Uses **ResNet18 pretrained on ImageNet**:

- Replace final FC layer with a 6‑class classifier  
- Freeze/unfreeze layers depending on training phase  
- Provide a clean `forward()` interface  

**Outputs:**  
- Logits (unnormalized class scores)  

---

## 3.3 Training Layer

Handles:

- Forward / backward pass  
- Loss computation  
- Optimizer step  
- Validation metrics  
- Best checkpoint saving  

**Key behaviors:**

### Phase 1 — Feature Extraction
- Freeze entire backbone  
- Train only the final classification layer  

### Phase 2 — Fine‑Tuning
- Unfreeze last block (`layer4`)  
- Use differential learning rates  

---

# 4. Runtime Workflow

## 4.1 Initialization

1. Check device (CUDA/CPU)
2. Build dataset + dataloaders  
3. Build model + optimizer + loss function  
4. Load checkpoint if resuming  

## 4.2 Training (Per Epoch)

1. **Train step**
   - Model → forward → compute loss  
   - Backprop → optimizer step  
   - Track running metrics  

2. **Validation step**
   - Model in evaluation mode  
   - Forward pass only  
   - Compute accuracy, loss  
   - Save checkpoint if improved  

## 4.3 After Training

- Save final model  
- Generate prediction samples  
- Optionally export ONNX or TorchScript model  

---

# 5. Scalability & Extension Points

The system is designed with clear separation of concerns, allowing easy improvements:

### 5.1 Data / Dataset Extensions
- Add more augmentations  
- Plug in new datasets  
- Build a `DatasetFactory` for multi‑dataset experiments  

### 5.2 Model Extensions
- Swap ResNet18 with:
  - ResNet34 / 50
  - EfficientNet
  - MobileNetV2
  - Vision Transformers  
- Multi‑head classification  
- Feature extractors for downstream tasks  

### 5.3 Training Extensions
- Mixed Precision Training (AMP)  
- K‑fold cross‑validation  
- Callbacks (early stopping, LR warmup)  
- Logging frameworks:
  - TensorBoard  
  - Weights & Biases  
  - MLflow  

### 5.4 Deployment Extensions
- Create inference module under `src/inference.py`  
- Batch prediction script  
- FastAPI / Flask inference API  
- Convert to ONNX / TensorRT  

---

# 6. Design Principles

- **Modularity** → independent dataset, model, training logic  
- **Reproducibility** → seeds, clear configs, deterministic behavior  
- **Scalability** → easy to swap models or datasets  
- **Separation of concerns** → notebook is orchestration only  
- **Maintainability** → readable modules, documented functions  
- **Minimal coupling** → components interact via clear interfaces  

---

# 7. System Constraints and Considerations

### 7.1 Performance
- Training time depends heavily on GPU availability  
- Dataloader workers should be tuned to system CPU count  
- Batch size adjusts based on GPU VRAM  

### 7.2 Memory
- Larger backbones require memory planning  
- Fine‑tuning unfreezes weights → higher memory use  

### 7.3 Reproducibility
- Affected by:
  - Random seeds  
  - CUDA non‑determinism  
  - Data ordering  

### 7.4 Maintainability
- Logic must stay inside `src/`; notebooks should remain lightweight  
- Complex experiments should avoid duplication  
- Clear function signatures improve testability  

---

# 8. Future System Improvements

- Add automated experiment tracking  
- Add a configuration system (YAML‑based)  
- Introduce a proper `Trainer` class  
- Add distributed training (DDP)  
- Provide a CLI interface:  
  ```
  python train.py --phase fine_tune --lr 1e-4
  ```  

---

This system design provides both a clean project architecture and a roadmap for future scale, experimentation, and deployment.
