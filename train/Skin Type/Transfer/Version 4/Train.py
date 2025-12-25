import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import os

# ---- 1. HYPERPARAMETERS ----
batch_size = 32
num_epochs = 50
learning_rate = 0.0001        # Transfer learning için küçük LR
num_classes = 4
image_size = 224
early_stop_patience = 10

# ---- 2. DEVICE ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Kullanılan cihaz:", device)

# ---- 3. DATA TRANSFORMS ----
train_transforms = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # ImageNet mean/std
])

valid_transforms = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.CenterCrop(image_size),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ---- 4. DATA LOADERS ----
data_dir = r"C:\Users\polat\OneDrive\Masaüstü\Görüntü İşleme Proje\Skin Type Dataset"
train_dataset = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_transforms)
valid_dataset = datasets.ImageFolder(os.path.join(data_dir, "valid"), transform=valid_transforms)
test_dataset = datasets.ImageFolder(os.path.join(data_dir, "test"), transform=valid_transforms)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# ---- 5. MODEL ----
resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)

# Tüm katmanları dondur
for param in resnet.parameters():
    param.requires_grad = False

# Son katmanı yeniden eğit
in_features = resnet.fc.in_features
resnet.fc = nn.Sequential(
    nn.Linear(in_features, 512),
    nn.LayerNorm(512),
    nn.ReLU(),
    nn.Dropout(0.5),

    nn.Linear(512, 128),
    nn.LayerNorm(128),
    nn.ReLU(),
    nn.Dropout(0.3),

    nn.Linear(128, num_classes)

)

model = resnet.to(device)
print(model)

# ---- 6. LOSS & OPTIMIZER ----
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=learning_rate)

# ---- 7. TRAINING + EARLY STOPPING ----
best_val_acc = 0.0
no_improve_epochs = 0

for epoch in range(num_epochs):
    # ---- TRAIN ----
    model.train()
    train_loss = 0
    train_correct = 0
    total_train = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)

        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)

        total_train += labels.size(0)
        train_correct += (predicted == labels).sum().item()

    train_loss /= len(train_dataset)
    train_acc = train_correct / total_train

    # ---- VALIDATION ----
    model.eval()
    val_loss = 0
    val_correct = 0
    total_val = 0

    with torch.no_grad():
        for images, labels in valid_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)

            total_val += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    val_loss /= len(valid_dataset)
    val_acc = val_correct / total_val

    print(f"Epoch [{epoch+1}/{num_epochs}] "
          f"| Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} "
          f"| Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

    # ---- BEST MODEL SAVE ----
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        no_improve_epochs = 0

        torch.save(model.state_dict(), "SkinTypeModel.pth")
        print("✓ Yeni en iyi model kaydedildi!")
    else:
        no_improve_epochs += 1

    # ---- EARLY STOP ----
    if no_improve_epochs >= early_stop_patience:
        print("Early stopping tetiklendi. Eğitim durduruldu.")
        break

# ---- 8. TEST ----
print("\nEn iyi model yükleniyor...")
model.load_state_dict(torch.load("SkinTypeModel.pth"))
model.eval()

test_correct = 0
test_total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        test_total += labels.size(0)
        test_correct += (predicted == labels).sum().item()

print(f"\nFinal Test Accuracy: {test_correct / test_total:.4f}")
