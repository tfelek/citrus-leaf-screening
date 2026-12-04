from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torchvision import transforms as T

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def read_rgb(path: str) -> np.ndarray:
    image = cv2.imread(path)
    if image is None:
        return np.array(Image.open(path).convert("RGB"))
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class CitrusDataset(Dataset):
    def __init__(self, image_paths: List[str], labels: List[int], transform: Optional[Callable] = None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        path = self.image_paths[idx]
        image = read_rgb(path)
        if self.transform is not None:
            image = self.transform(image=image)["image"]
        else:
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
        return image, self.labels[idx], path


def get_train_transforms(cfg: dict) -> A.Compose:
    size = cfg["dataset"]["image_size"]
    aug = cfg["augmentation"]
    cj = aug["color_jitter"]
    return A.Compose([
        A.Resize(height=size, width=size),
        A.HorizontalFlip(p=aug["horizontal_flip_p"]),
        A.VerticalFlip(p=aug["vertical_flip_p"]),
        A.Rotate(limit=aug["rotation_limit"], border_mode=cv2.BORDER_REFLECT, p=aug["rotation_p"]),
        A.ColorJitter(brightness=cj["brightness"], contrast=cj["contrast"],
                      saturation=cj["saturation"], hue=cj["hue"], p=cj["p"]),
        A.Normalize(mean=aug["imagenet_mean"], std=aug["imagenet_std"], max_pixel_value=255.0),
        ToTensorV2(),
    ])


def get_eval_transforms(image_size: int = 224) -> A.Compose:
    return A.Compose([
        A.Resize(height=image_size, width=image_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0),
        ToTensorV2(),
    ])


def get_pil_eval_transform(image_size: int = 224) -> T.Compose:
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class PILDataset(Dataset):
    def __init__(self, image_paths: List[str], labels: List[int], transform: Callable):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        path = self.image_paths[idx]
        return self.transform(Image.open(path).convert("RGB")), self.labels[idx], path
