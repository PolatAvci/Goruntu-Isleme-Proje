import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

from AcneDataset import AcneDataset
from AcneModel import AcneCNN

# ---- HYPERPARAMETERS ----
batch_size = 32
image_size = 128
num_classes = 4
base_dataset_dir = r"C:\Users\polat\OneDrive\Masaüstü\Görüntü İşleme Proje\Acne Dataset"
test_txt_file = "Test.txt"
model_path = "AcneModel.pth"

# ---- TRANSFORMS ----
val_transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ---- DATA LOADER ----
test_dataset = AcneDataset(base_dataset_dir, test_txt_file, transform=val_transform)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# ---- DEVICE ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Kullanılan cihaz:", device)

# ---- MODEL ----
model = AcneCNN(num_classes=num_classes).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# ---- TEST LOOP ----
all_labels = []
all_preds = []
all_probs = []

softmax = nn.Softmax(dim=1)

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        probs = softmax(outputs)
        _, predicted = torch.max(outputs, 1)

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(predicted.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

# ---- CONFUSION MATRIX ----
cm = confusion_matrix(all_labels, all_preds)
print("Confusion Matrix:")
print(cm)

plt.figure(figsize=(8, 6))

class_names = ["Level 0", "Level 1", "Level 2", "Level 3"]

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

# ---- HEATMAP KAYDET ----
heatmap_path = "confusion_matrix.png"
plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
print(f"Confusion matrix görseli kaydedildi: {heatmap_path}")

plt.show()

# ---- CLASSIFICATION REPORT ----
report = classification_report(all_labels, all_preds, target_names=[f"Class {i}" for i in range(num_classes)])
print("Classification Report:\n", report)

# ---- TEST ACCURACY ----
test_acc = np.mean(np.array(all_labels) == np.array(all_preds)) * 100
print(f"Test Accuracy: {test_acc:.2f}%")

# ---- PROBABILITIES EXAMPLE ----
print("\nÖrnek tahmin olasılıkları (ilk 5 görüntü):")
for i in range(min(5, len(all_probs))):
    print(f"Label: {all_labels[i]}, Probabilities: {all_probs[i]}")
