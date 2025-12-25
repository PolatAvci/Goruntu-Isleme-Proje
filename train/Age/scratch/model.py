import torch.nn as nn
import torchvision.models as models

class AgeModel(nn.Module):
    def __init__(self):
        super().__init__()

        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        for param in backbone.parameters():
            param.requires_grad = True

        num_ftrs = backbone.fc.in_features
        backbone.fc = nn.Sequential(
            nn.Linear(num_ftrs, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 1)
        )

        self.model = backbone

    def forward(self, x):
        return self.model(x)
