from pathlib import Path
import torch
import torch.nn as nn
from torchvision import models
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
import numpy as np
import io


class AgeModel:
    def __init__(self, model_path=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if model_path is None:
            BASE_DIR = Path(__file__).resolve().parent.parent
            model_path = BASE_DIR / "ai_weights" / "age_model.pth"

        # --------------------
        # MODEL (ResNet18)
        # --------------------
        self.model = models.resnet18(weights=None)
        self.model.fc = nn.Linear(self.model.fc.in_features, 1)

        self.model.load_state_dict(
            torch.load(model_path, map_location=self.device)
        )
        self.model = self.model.to(self.device)
        self.model.eval()

        # --------------------
        # TRANSFORM (EĞİTİMLE AYNI)
        # --------------------
        self.transform = A.Compose([
            A.Resize(224, 224),
            A.Normalize(
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5)
            ),
            ToTensorV2()
        ])

    def predict(self, image):
        """
        image: PIL.Image | bytes | file path
        """

        # --------------------
        # INPUT HANDLING
        # --------------------
        if isinstance(image, bytes):
            image = Image.open(io.BytesIO(image)).convert("RGB")

        elif isinstance(image, str):
            image = Image.open(image).convert("RGB")

        if isinstance(image, Image.Image):
            image = np.array(image)

        # --------------------
        # TRANSFORM
        # --------------------
        image = self.transform(image=image)["image"]
        image = image.unsqueeze(0).to(self.device)

        # --------------------
        # PREDICTION
        # --------------------
        with torch.no_grad():
            pred_age = self.model(image).item()

        age_int = int(round(pred_age))
        age_range = (max(0, age_int - 7), age_int + 7)

        return {
            "predicted_age": round(pred_age, 2),
            "predicted_age_int": age_int,
            "age_range": age_range
        }
