import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import random_split
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights
from AcneDataset import AcneDataset
import os


# ---- 1. HYPERPARAMETERS ----
batch_size = 32
num_epochs = 50          # 50 epoch
patience = 10            # early stop patience
learning_rate = 0.0001
image_size = 128
num_classes = 4
base_dataset_dir = r"C:\Users\polat\OneDrive\Masaüstü\Görüntü İşleme Proje\Acne Dataset"
train_val_txt_file = "Train Val.txt"
test_txt_file = "Test.txt"


# ---- 2. TRANSFORMS ----
train_transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ---- 3. LOAD WHOLE DATA ----
full_dataset = AcneDataset(base_dataset_dir, train_val_txt_file)

train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size

train_subset, val_subset = random_split(full_dataset, [train_size, val_size])

# ---- 4. RELOAD WITH TRANSFORMS ----
train_dataset = AcneDataset(base_dataset_dir, train_val_txt_file,
                            transform=train_transform,
                            indices=train_subset.indices)

val_dataset = AcneDataset(base_dataset_dir, train_val_txt_file,
                          transform=val_transform,
                          indices=val_subset.indices)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)


# ---- DEVICE ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Kullanılan cihaz:", device)


# ---- 4. EfficientNet-B3 Model ----
model = efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1)

for param in model.features.parameters():
    param.requires_grad = False

in_features = model.classifier[1].in_features
model.classifier = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(in_features, 512),
    nn.LayerNorm(512),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(512, num_classes)
)

model = model.to(device)
print(model)


# ---- LOSS & OPTIMIZER ----
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)


# ---- 5. TRAINING LOOP with EARLY STOPPING ----
best_val_loss = float("inf")
no_improve_epochs = 0

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_loss = running_loss / len(train_loader)
    train_acc = 100 * correct / total

    # ---- VALIDATION ----
    model.eval()
    val_loss_total = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss_total += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    val_loss = val_loss_total / len(val_loader)
    val_acc = 100 * val_correct / val_total

    print(f"Epoch [{epoch+1}/{num_epochs}] | "
          f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
          f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

    # ---- EARLY STOPPING KONTROL ----
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        no_improve_epochs = 0
        torch.save(model.state_dict(), 'AcneModel.pth')
        print("Yeni en iyi model kaydedildi!")
    else:
        no_improve_epochs += 1
        print(f"Gelişme yok ({no_improve_epochs}/{patience})")

        if no_improve_epochs >= patience:
            print("Early stopping tetiklendi! Eğitim durduruluyor.")
            break


# ---- 6. BEST MODEL YÜKLE ----
model.load_state_dict(torch.load('AcneModel.pth'))
print("✔ En iyi model yüklendi.")


# ---- 7. TEST ----
test_dataset = AcneDataset(base_dataset_dir, test_txt_file, transform=val_transform)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

model.eval()
test_correct = 0
test_total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        test_total += labels.size(0)
        test_correct += (predicted == labels).sum().item()

test_acc = 100 * test_correct / test_total
print(f"Test Accuracy: {test_acc:.2f}%")
