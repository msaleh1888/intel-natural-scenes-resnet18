import os
from typing import Tuple, List

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ImageNet normalization (for ResNet)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def get_transforms(image_size: int = 224):
    """Returns training and validation transforms."""
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    return train_transform, val_transform

def get_dataloaders(
    data_root: str = "data/raw/intel",
    batch_size: int = 32,
    num_workers: int = 2,
    image_size: int = 224,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    """
    Creates train and validation dataloaders for the Intel Natural Scenes dataset.

    Expected structure (as downloaded from Kaggle):
        data_root/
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
            seg_pred/   (optional, for inference only)
    """
    train_dir = os.path.join(data_root, "seg_train")
    val_dir = os.path.join(data_root, "seg_test")

    train_transform, val_transform = get_transforms(image_size)

    train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(root=val_dir, transform=val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    class_names = train_dataset.classes
    return train_loader, val_loader, class_names