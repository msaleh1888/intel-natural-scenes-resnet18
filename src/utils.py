import random
from typing import List

import numpy as np
import torch

def get_device() -> torch.device:
    """Returns CUDA device if available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed: int = 42) -> None:
    """Sets random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def predict_batch(model, images: torch.Tensor, device, topk: int = 1):
    """
    Runs inference on a batch of images and returns predicted class indices.
    """
    model.eval()
    images = images.to(device)
    with torch.no_grad():
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)
        top_probs, top_idxs = probs.topk(topk, dim=1)
    return top_probs.cpu(), top_idxs.cpu()