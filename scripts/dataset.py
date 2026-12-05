import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class ConcreteDataset(Dataset):

    def __init__(self, csv_file, training=False):

        self.data = pd.read_csv(csv_file)

        if training:

            self.transform = transforms.Compose([

                transforms.RandomHorizontalFlip(),

                transforms.RandomVerticalFlip(),

                transforms.RandomRotation(10),

                transforms.ColorJitter(
                    brightness=0.15,
                    contrast=0.15
                ),

                transforms.ToTensor(),

                transforms.Normalize(
                    mean=[0.5, 0.5, 0.5],
                    std=[0.5, 0.5, 0.5]
                )
            ])

        else:

            self.transform = transforms.Compose([

                transforms.ToTensor(),

                transforms.Normalize(
                    mean=[0.5, 0.5, 0.5],
                    std=[0.5, 0.5, 0.5]
                )
            ])

    def __len__(self):

        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        with Image.open(row["path"]) as image:

            image = image.convert("RGB")

            image = self.transform(image)

        label = torch.tensor(
            row["label"],
            dtype=torch.float32
        )

        return image, label


def create_loaders(
    batch_size=32,
    num_workers=4,
    seed=42
):

    train_data = ConcreteDataset(
        "data/splits/train.csv",
        training=True
    )

    val_data = ConcreteDataset(
        "data/splits/val.csv",
        training=False
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0
    }

    train_loader = DataLoader(
        train_data,
        shuffle=True,
        generator=generator,
        **options
    )

    val_loader = DataLoader(
        val_data,
        shuffle=False,
        **options
    )

    return train_loader, val_loader