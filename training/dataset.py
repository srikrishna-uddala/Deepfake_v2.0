from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


def default_transforms(image_size: int = 224, augment: bool = False) -> transforms.Compose:
    base_transforms = [
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    if augment:
        augmentation = [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.RandomRotation(degrees=10),
        ]
        base_transforms = augmentation + base_transforms

    return transforms.Compose(base_transforms)


class DeepfakeFaceDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        image_size: int = 224,
        augment: bool = False,
        class_to_idx: Optional[Dict[str, int]] = None,
    ):
        self.root_dir = Path(root_dir) / split
        self.transform = transform or default_transforms(image_size=image_size, augment=augment)
        self.image_paths, self.labels = self._load_samples()
        self.class_to_idx = class_to_idx or self._build_class_map()
        missing_labels = sorted({label for label in self.labels if label not in self.class_to_idx})
        if missing_labels:
            raise ValueError(
                f"Class mapping is missing labels {missing_labels}. "
                f"Available keys: {sorted(self.class_to_idx.keys())}"
            )

    def _build_class_map(self) -> Dict[str, int]:
        # Use dataset labels (split-level class folders), not image parent folders,
        # because images can be nested under per-video subdirectories.
        classes = sorted(set(self.labels))
        return {class_name: idx for idx, class_name in enumerate(classes)}

    def _load_samples(self) -> Tuple[List[Path], List[str]]:
        image_paths: List[Path] = []
        labels: List[str] = []
        for class_dir in sorted(self.root_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            image_extensions = ("*.jpg", "*.jpeg", "*.png")
            class_images: List[Path] = []
            for extension in image_extensions:
                class_images.extend(class_dir.rglob(extension))
            for image_path in sorted(class_images):
                image_paths.append(image_path)
                labels.append(class_dir.name)

        return image_paths, labels

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        image_path = self.image_paths[index]
        label_name = self.labels[index]
        label = self.class_to_idx[label_name]

        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)
        return image, label


if __name__ == "__main__":
    dataset = DeepfakeFaceDataset(root_dir="data/processed", split="train", image_size=224, augment=True)
    print(f"Loaded {len(dataset)} samples")
    sample_image, sample_label = dataset[0]
    print(f"Sample image shape: {sample_image.shape}, label: {sample_label}")
