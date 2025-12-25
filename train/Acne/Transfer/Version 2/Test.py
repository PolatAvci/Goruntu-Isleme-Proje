import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

from AcneDataset import AcneDataset

# ---- HYPERPARAMETERS ----
batch_size = 32
image_size = 224
num_classes = 4
base_dataset_dir = r"C:\Users\polat\OneDrive\Masaüstü\Görüntü İşleme Proje\Acne Dataset"
test_txt_file = "Test.txt"
model_path = "AcneModel.pth"

# ---- CLASS NAMES ----
class_names = ["Level 0", "Level 1", "Level 2", "Level 3"]

# ---- TRANSFORMS ----
val_transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ---- DATA LOADER ----
test_dataset = AcneDataset(base_dataset_dir, test_txt_file, transform=val_transform)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# ---- DEVICE ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# ---- MODEL ----
model = efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1)

# Son 3 bloğu eğitilebilir bırakıyoruz
for i, block in enumerate(model.features):
    if i >= len(model.features) - 3:
        for param in block.parameters():
            param.requires_grad = True
    else:
        for param in block.parameters():
            param.requires_grad = False

in_features = model.classifier[1].in_features
model.classifier = nn.Sequential(
    nn.Dropout(0.4),
    nn.Linear(in_features, 512),
    nn.LayerNorm(512),
    nn.ReLU(),
    nn.Dropout(0.4),
    nn.Linear(512, num_classes)
)

model = model.to(device)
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
        _, predicted = outputs.max(1)

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(predicted.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

# ---- CONFUSION MATRIX ----
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png", dpi=300, bbox_inches='tight')
plt.show()
print("Confusion matrix kaydedildi: confusion_matrix.png")

# ---- CLASSIFICATION REPORT ----
report = classification_report(all_labels, all_preds, target_names=class_names)
print("Classification Report:\n", report)

# ---- TEST ACCURACY ----
test_acc = np.mean(np.array(all_labels) == np.array(all_preds)) * 100
print(f"Test Accuracy: {test_acc:.2f}%")

# ---- SAMPLE PROBABILITIES ----
print("\nÖrnek tahmin olasılıkları (ilk 5 görüntü):")
for i in range(min(5, len(all_probs))):
    print(f"Gerçek Label: {class_names[all_labels[i]]}, Probabilities: {all_probs[i]}")
