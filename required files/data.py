
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class FaceFrameDataset(Dataset):
    """
    Expected split layout:
      root/train/real/**/image.jpg -> label 0
      root/train/fake/**/image.jpg -> label 1
      root/val/real/**/image.jpg   -> label 0
      root/val/fake/**/image.jpg   -> label 1

    Default return:
      image, label, path

    With paired_views=True:
      view1, view2, label, path

    The two views are generated independently from the same source image.
    """

    def __init__(
        self,
        root,
        split="train",
        image_size=256,
        train=False,
        paired_views=False
    ):
        self.root = Path(root) / split
        self.train = train
        self.paired_views = paired_views

        if not self.root.exists():
            raise FileNotFoundError(
                f"Split directory not found: {self.root}"
            )

        self.samples = []

        for class_name, label in (("real", 0), ("fake", 1)):
            class_dir = self.root / class_name

            if not class_dir.exists():
                raise FileNotFoundError(
                    f"Expected directory: {class_dir}"
                )

            for path in class_dir.rglob("*"):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                    self.samples.append((path, label))

        if not self.samples:
            raise RuntimeError(
                f"No images found under {self.root}/real and fake"
            )

        # Each call to this transform samples fresh random augmentation.
        augmentation = [
            transforms.Resize((image_size, image_size))
        ]

        if self.train:
            augmentation.extend([
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(
                    brightness=0.15,
                    contrast=0.15,
                    saturation=0.12,
                    hue=0.02
                )
            ])

        augmentation.extend([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)
            )
        ])

        self.transform = transforms.Compose(augmentation)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]

        # Load the source image once; independently transform it below.
        with Image.open(path) as image:
            image = image.convert("RGB")

            if self.paired_views:
                view1 = self.transform(image)
                view2 = self.transform(image)

                return (
                    view1,
                    view2,
                    torch.tensor(label, dtype=torch.long),
                    str(path)
                )

            image_tensor = self.transform(image)

        return (
            image_tensor,
            torch.tensor(label, dtype=torch.long),
            str(path)
        )
