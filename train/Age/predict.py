import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights
from PIL import Image
import os

MODEL_PATH = "age_model.pth"
TEST_IMAGE_FILE = "test2.jpg"
MAX_AGE = 116.0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Kullanılan cihaz:", device)

# =========================
# MODEL YÜKLE
# =========================
def load_model():
    model = models.resnet18(weights=None)

    # ⚠️ TRAIN'DEKİ FC AYNISI
    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 128),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(128, 1)
    )

    state = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state)

    model.to(device)
    model.eval()
    return model


# =========================
# TRANSFORM (VAL / TEST)
# =========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =========================
# TAHMİN
# =========================
def predict_age(img_path, model):
    if not os.path.exists(img_path):
        print("❌ Resim bulunamadı")
        return

    image = Image.open(img_path).convert("RGB")
    x = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(x)

    # 🔁 NORMALIZE GERİ AL
    age_norm = output.item()
    age_real = age_norm * MAX_AGE

    print(f"📌 Tahmini yaş: {age_real:.1f}")


if __name__ == "__main__":
    model = load_model()
    predict_age(TEST_IMAGE_FILE, model)
