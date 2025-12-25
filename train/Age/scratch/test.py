import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
import os
from model import AgeModel
from train import UTKFaceDataset  # eğer dataset class'ını train.py'den alırsan

# --------------------
# DEVICE
# --------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Kullanılan cihaz:", device)

# --------------------
# TRANSFORMS
# --------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# --------------------
# TEST DATASET
# --------------------
test_dataset = UTKFaceDataset("../dataset/UTKFace", transform)
# Eğer test verilerini ayrı klasöre koyduysan o klasörü buraya yaz
# test_dataset = UTKFaceDataset("../dataset/UTKFace/test", transform)

test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# --------------------
# MODEL
# --------------------
model = AgeModel().to(device)
model.load_state_dict(torch.load("best_model.pth"))  # kaydedilen en iyi modeli yükle
model.eval()

# --------------------
# TEST
# --------------------
criterion = torch.nn.MSELoss()
test_loss = 0
all_preds = []
all_labels = []

with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).squeeze()
        loss = criterion(pred, y)
        test_loss += loss.item()
        all_preds.extend(pred.cpu().numpy())
        all_labels.extend(y.cpu().numpy())

test_loss /= len(test_loader)
print(f"Test Loss: {test_loss:.4f}")

# --------------------
# İsteğe bağlı: Tahminleri ve gerçek yaşları karşılaştır
# --------------------
import matplotlib.pyplot as plt

plt.scatter(all_labels, all_preds, alpha=0.5)
plt.xlabel("Gerçek Yaş (Normalized)")
plt.ylabel("Tahmin Edilen Yaş (Normalized)")
plt.title("Gerçek vs Tahmin Edilen Yaş")
plt.show()
