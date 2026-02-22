import os
from typing import Tuple, List

from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold


CLASS_NAMES = [
    "Real-Face",
    "Fake-Face",
    "Real-Invoice",
    "Fake-Invoice",
    "Real-Medical",
    "Fake-Medical",
]

DOMAIN_NAMES = ["Face", "Invoice", "Medical"]


def _build_image_list(root: str) -> Tuple[List[str], List[int], List[int]]:
    """Scan the dataset directory and build image paths with labels.

    Returns:
        paths: list of image file paths
        y_class: list of 6-class labels
        y_domain: list of 3-class domain labels
    """

    paths: List[str] = []
    y_class: List[int] = []
    y_domain: List[int] = []

    structure = {
        "faces": 0,
        "invoices": 1,
        "medical": 2,
    }

    for domain_name, domain_idx in structure.items():
        for split_name, is_fake in [("real", 0), ("fake", 1)]:
            dir_path = os.path.join(root, domain_name, split_name)
            if not os.path.isdir(dir_path):
                continue
            for fname in os.listdir(dir_path):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    paths.append(os.path.join(dir_path, fname))
                    # Map domain + real/fake to 6-class index
                    class_idx = domain_idx * 2 + is_fake
                    y_class.append(class_idx)
                    y_domain.append(domain_idx)

    if not paths:
        raise RuntimeError(f"No images found under {root} with expected structure.")

    return paths, y_class, y_domain


class MultiDomainForgeryDataset(Dataset):
    """Dataset for 6-class cross-domain forgery detection.

    Each sample returns:
        image: transformed tensor [3, 224, 224]
        label_class: int in [0,5]
        label_domain: int in [0,2]
        path: original file path (for debugging/visualization)
    """

    def __init__(self, paths, y_class, y_domain, transform=None):
        self.paths = paths
        self.y_class = y_class
        self.y_domain = y_domain
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        label_class = self.y_class[idx]
        label_domain = self.y_domain[idx]
        return img, label_class, label_domain, path


def create_stratified_kfold_loaders(
    root: str,
    transform_train,
    transform_val,
    batch_size: int = 32,
    num_workers: int = 4,
    n_splits: int = 3,
    seed: int = 42,
):
    """Create Stratified K-Fold dataloaders for the 6-class task."""
    paths, y_class, y_domain = _build_image_list(root)

    y_class_tensor = torch.tensor(y_class)
    indices = torch.arange(len(paths))

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    folds = []
    for train_idx, val_idx in skf.split(indices, y_class_tensor):
        train_paths = [paths[i] for i in train_idx]
        val_paths = [paths[i] for i in val_idx]
        train_y_class = [y_class[i] for i in train_idx]
        val_y_class = [y_class[i] for i in val_idx]
        train_y_domain = [y_domain[i] for i in train_idx]
        val_y_domain = [y_domain[i] for i in val_idx]

        train_ds = MultiDomainForgeryDataset(train_paths, train_y_class, train_y_domain, transform=transform_train)
        val_ds = MultiDomainForgeryDataset(val_paths, val_y_class, val_y_domain, transform=transform_val)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

        folds.append((train_loader, val_loader))

    return folds
