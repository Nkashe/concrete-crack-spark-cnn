import torch
import torch.nn as nn


class ConcreteCrackCNN(nn.Module):

    def __init__(self, dropout=0.4):
        super().__init__()

        self.features = nn.Sequential(

            # Convolutional block 1
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Convolutional block 2
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Convolutional block 3
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x).squeeze(1)


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = ConcreteCrackCNN().to(device)

    x = torch.randn(
        32, 3, 128, 128,
        device=device
    )

    model.eval()

    with torch.no_grad():
        output = model(x)

    print(model)
    print("Device:", device)
    print("Input shape:", x.shape)
    print("Output shape:", output.shape)

    print(
        "Trainable parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )
    )

    print("CNN architecture test successful!")