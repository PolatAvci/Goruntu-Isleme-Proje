from pathlib import Path
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io


class SkinTypeModel:
    def __init__(self, model_path=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ---- LABELS ----
        self.skin_type_labels = ["Dry", "Oily", "Combination", "Normal"]
        self.num_classes = len(self.skin_type_labels)

        # ---- MODEL ----
        self.model = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V2
        )

        in_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, self.num_classes)
        )

        # ---- MODEL LOAD ----
        if model_path is None:
            BASE_DIR = Path(__file__).resolve().parent
            model_path = BASE_DIR / "SkinTypeModel.pth"

        self.model.load_state_dict(
            torch.load(model_path, map_location=self.device)
        )

        self.model.to(self.device)
        self.model.eval()

        # ---- TRANSFORM (EĞİTİMLE AYNI) ----
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.CenterCrop(224),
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
        elif not isinstance(image, Image.Image):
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
            "predicted_class_label": self.skin_type_labels[pred_idx],
            "probabilities": {
                self.skin_type_labels[i]: float(probs[0][i])
                for i in range(self.num_classes)
            }
        }
