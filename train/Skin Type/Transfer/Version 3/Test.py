import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch.nn as nn
import os

# ---- HYPERPARAMETERS ----
batch_size = 32
image_size = 224
num_classes = 4
data_dir = r"C:\Users\polat\OneDrive\Masaüstü\Görüntü İşleme Proje\Skin Type Dataset"
model_path = "SkinTypeModel.pth"

# ---- CLASS NAMES ----
class_names = ["Oily", "Dry", "Combination", "Normal"]

# ---- TEST TRANSFORMS ----
test_transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.CenterCrop(image_size),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],[0.229, 0.224, 0.225])
])

# ---- TEST DATASET & LOADER ----
test_dataset = datasets.ImageFolder(os.path.join(data_dir, "test"), transform=test_transform)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# ---- DEVICE ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# ---- MODEL ----
resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
in_features = resnet.fc.in_features
resnet.fc = nn.Sequential(
    nn.Linear(in_features, 512),
    nn.BatchNorm1d(512),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(512, 128),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, num_classes),
)
model = resnet.to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()
print("✔ Model yüklendi.")

# ---- TEST LOOP ----
all_labels = []
all_preds = []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(predicted.cpu().numpy())

# ---- TEST ACCURACY ----
test_acc = np.mean(np.array(all_labels) == np.array(all_preds)) * 100
print(f"\nTest Accuracy: {test_acc:.2f}%")

# ---- CONFUSION MATRIX ----
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted", fontsize=12)
plt.ylabel("Actual", fontsize=12)
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.title("Confusion Matrix", fontsize=14)

# ---- SAVE HEATMAP ----
heatmap_path = "confusion_matrix.png"
plt.savefig(heatmap_path, bbox_inches='tight', dpi=300)
print(f"Confusion matrix heatmap kaydedildi: {heatmap_path}")
plt.show()

# ---- CLASSIFICATION REPORT ----
report = classification_report(all_labels, all_preds, target_names=class_names)
print("\nClassification Report:\n", report)
