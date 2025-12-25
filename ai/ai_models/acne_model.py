from pathlib import Path
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights
from PIL import Image
import io


class AcneModel:
    def __init__(self, model_path=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ---- LABELS ----
        self.labels = ["level 0", "level 1", "level 2", "level 3"]
        self.num_classes = len(self.labels)

        # ---- MODEL ----
        self.model = efficientnet_b3(
            weights=EfficientNet_B3_Weights.IMAGENET1K_V1
        )

        # Eğitimde kullandığın classifier ile AYNI
        in_features = self.model.classifier[1].in_features
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(in_features, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, self.num_classes)
        )

        # ---- MODEL LOAD ----
        if model_path is None:
            BASE_DIR = Path(__file__).resolve().parent
            model_path = BASE_DIR / "AcneModel.pth"

        self.model.load_state_dict(
            torch.load(model_path, map_location=self.device)
        )

        self.model.to(self.device)
        self.model.eval()

        # ---- TRANSFORM (VAL İLE AYNI) ----
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def predict(self, image):
        """
        image:
            - PIL.Image
            - bytes
            - file path (str)
        """

        # ---- IMAGE LOAD ----
        if isinstance(image, bytes):
            image = Image.open(io.BytesIO(image)).convert("RGB")
        elif isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, Image.Image):
            image = image.convert("RGB")
        else:
            raise ValueError("Desteklenmeyen image tipi")

        # ---- PREPROCESS ----
        image = self.transform(image).unsqueeze(0).to(self.device)

        # ---- INFERENCE ----
        with torch.no_grad():
            outputs = self.model(image)
            probs = torch.softmax(outputs, dim=1)
            pred_idx = torch.argmax(probs, dim=1).item()

        return {
            "predicted_class_index": pred_idx,
            "predicted_class_label": self.labels[pred_idx],
            "probabilities": {
                self.labels[i]: float(probs[0][i])
                for i in range(self.num_classes)
            }
        }
