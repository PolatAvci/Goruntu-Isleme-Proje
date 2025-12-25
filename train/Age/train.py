import os
import random
from glob import glob
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

# --------------------
# AYARLAR
# --------------------
DATA_DIR = "dataset/UTKFace"  # Resimlerin olduğu klasör
BATCH_SIZE = 32
IMG_SIZE = 224
EPOCHS = 20
LEARNING_RATE = 1e-4
TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.2
TEST_SPLIT = 0.1
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "age_model.pth"
LOG_FILE = "predictions.log"

# --------------------
# DATASET
# --------------------
class AgeDataset(Dataset):
    def __init__(self, image_paths, transform=None):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        age = float(os.path.basename(img_path).split("_")[0])  # isimden yaş al
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(age, dtype=torch.float32)

# --------------------
# TRANSFORMS
# --------------------
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
])

# --------------------
# DOSYALARI AYIR
# --------------------
all_images = glob(os.path.join(DATA_DIR, "*.*"))
random.shuffle(all_images)
n_total = len(all_images)
n_train = int(n_total * TRAIN_SPLIT)
n_val = int(n_total * VAL_SPLIT)
n_test = n_total - n_train - n_val

train_images = all_images[:n_train]
val_images = all_images[n_train:n_train+n_val]
test_images = all_images[n_train+n_val:]

train_dataset = AgeDataset(train_images, transform=transform)
val_dataset = AgeDataset(val_images, transform=transform)
test_dataset = AgeDataset(test_images, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# --------------------
# MODEL
# --------------------
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 1)
model = model.to(DEVICE)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# --------------------
# EĞİTİM
# --------------------
for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    for imgs, ages in train_loader:
        imgs, ages = imgs.to(DEVICE), ages.to(DEVICE).unsqueeze(1)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, ages)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    train_loss /= len(train_loader)

    model.eval()
    val_loss = 0
    with torch.no_grad():
        for imgs, ages in val_loader:
            imgs, ages = imgs.to(DEVICE), ages.to(DEVICE).unsqueeze(1)
            outputs = model(imgs)
            loss = criterion(outputs, ages)
            val_loss += loss.item()
    val_loss /= len(val_loader)

    print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

# --------------------
# TEST
# --------------------
model.eval()
test_loss = 0
with torch.no_grad():
    for imgs, ages in test_loader:
        imgs, ages = imgs.to(DEVICE), ages.to(DEVICE).unsqueeze(1)
        outputs = model(imgs)
        loss = criterion(outputs, ages)
        test_loss += loss.item()
test_loss /= len(test_loader)
print(f"Test MSE: {test_loss:.4f}")

# --------------------
# MODELİ KAYDET
# --------------------
torch.save(model.state_dict(), MODEL_PATH)
print(f"Model kaydedildi: {MODEL_PATH}")

# --------------------
# TEK RESİM TAHMİNİ VE LOG
# --------------------
def predict_age(image_path):
    if not os.path.exists(image_path):
        print(f"Hata: Dosya bulunamadı - {image_path}")
        return None

    img = Image.open(image_path).convert("RGB")
    transform_single = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
    ])
    img_tensor = transform_single(img).unsqueeze(0).to(DEVICE)

    model.eval()
    with torch.no_grad():
        predicted_age = model(img_tensor).item()

    # Logla
    with open(LOG_FILE, "a") as f:
        f.write(f"{image_path} -> Tahmini yaş: {predicted_age:.1f}\n")

    print(f"Tahmini yaş: {predicted_age:.1f}")
    return predicted_age

# Örnek kullanım
predict_age("test1.jpg")
