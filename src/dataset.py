from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "weapd"
SPLIT = ROOT / "splits" / "split.csv"

IMAGE_SIZE = 224
RESIZE_SIZE = 256
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def load_split(path=SPLIT):
    table = pd.read_csv(path)
    return table, sorted(table["label"].unique())


def to_normalized_tensor():
    return [v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]


def train_transform(strong=False):
    # Bez zmiany odcienia: kolor odróżnia sandstorm od fogsmog.
    jitter = 0.4 if strong else 0.2
    steps = [
        v2.RandomResizedCrop(IMAGE_SIZE, scale=(0.35 if strong else 0.6, 1.0)),
        v2.RandomHorizontalFlip(),
        v2.ColorJitter(brightness=jitter, contrast=jitter),
        *to_normalized_tensor(),
    ]
    if strong:
        steps.append(v2.RandomErasing(p=0.25))
    return v2.Compose(steps)


def eval_transform():
    # Resize na obrazie PIL, bo API używa Pillow i musi dać ten sam wynik.
    return v2.Compose([
        v2.Resize(RESIZE_SIZE),
        v2.CenterCrop(IMAGE_SIZE),
        *to_normalized_tensor(),
    ])


class WeatherDataset(Dataset):
    def __init__(self, table, classes, transform, root=DATA):
        self.paths = table["path"].tolist()
        self.targets = [classes.index(label) for label in table["label"]]
        self.transform = transform
        self.root = Path(root)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.root / self.paths[i]) as image:
            image = image.convert("RGB")
        return self.transform(image), self.targets[i]
