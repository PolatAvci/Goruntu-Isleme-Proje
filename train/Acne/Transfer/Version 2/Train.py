import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import random_split, DataLoader, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights
from AcneDataset import AcneDataset
import numpy as np
import os

# ---- HYPERPARAMETERS ----
batch_size = 32
num_epochs = 50
patience = 10
learning_rate = 0.0001
image_size = 224
num_classes = 4
base_dataset_dir = r"C:\Users\polat\OneDrive\Masaüstü\Görüntü İşleme Proje\Acne Dataset"
train_val_txt_file = "Train Val.txt"
test_txt_file = "Test.txt"

# ---- TRANSFORMS ----
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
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

# ---- LOAD FULL DATA ----
full_dataset = AcneDataset(base_dataset_dir, train_val_txt_file)

train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size

train_subset, val_subset = random_split(full_dataset, [train_size, val_size])

train_dataset = AcneDataset(base_dataset_dir, train_val_txt_file,
                            transform=train_transform,
                            indices=train_subset.indices)

val_dataset = AcneDataset(base_dataset_dir, train_val_txt_file,
                          transform=val_transform,
                          indices=val_subset.indices)

# ---- CLASS WEIGHTED SAMPLER ----
labels = [full_dataset[i][1] for i in train_subset.indices]
class_sample_counts = np.bincount(labels)
weights = 1.0 / class_sample_counts
sample_weights = [weights[label] for label in labels]

sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# ---- DEVICE ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Kullanılan cihaz:", device)

# ---- MODEL ----
model = efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1)

# Sadece son 3 bloğu eğitilebilir yap
for i, block in enumerate(model.features):
    if i >= len(model.features) - 3:
        for param in block.parameters():
            param.requires_grad = True
    else:
        for param in block.parameters():
            param.requires_grad = False


# Yeni classifier
in_features = model.classifier[1].in_features
model.classifier = nn.Sequential(
    nn.Dropout(0.4),
    nn.Linear(in_features, 512),
    nn.LayerNorm(512),
    nn.ReLU(),
    nn.Dropout(0.4),
    nn.Linear(512, num_classes)
)
print(model)
model = model.to(device)

# ---- LOSS & OPTIMIZER ----
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

# ---- TRAIN LOOP (EARLY STOPPING) ----
best_val_loss = float("inf")
no_improve_epochs = 0

for epoch in range(num_epochs):
    model.train()
    train_loss, correct, total = 0, 0, 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        _, pred = outputs.max(1)
        total += labels.size(0)
        correct += pred.eq(labels).sum().item()

    scheduler.step()

    train_acc = 100 * correct / total
    train_loss /= len(train_loader)

    # ---- VALIDATION ----
    model.eval()
    val_loss_total = 0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss_total += loss.item()

            _, pred = outputs.max(1)
            val_total += labels.size(0)
            val_correct += pred.eq(labels).sum().item()

    val_loss = val_loss_total / len(val_loader)
    val_acc = 100 * val_correct / val_total

    print(f"Epoch [{epoch+1}/{num_epochs}] "
          f"| Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% "
          f"| Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

    # ---- EARLY STOPPING ----
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        no_improve_epochs = 0
        torch.save(model.state_dict(), "AcneModel.pth")
        print("Yeni en iyi model kaydedildi!")
    else:
        no_improve_epochs += 1
        print(f"Gelişme yok ({no_improve_epochs}/{patience})")

        if no_improve_epochs >= patience:
            print("Early stopping tetiklendi!")
            break

# ---- BEST MODEL YÜKLE ----
model.load_state_dict(torch.load("AcneModel.pth"))
print("✔ En iyi model yüklendi.")

# ---- TEST ----
test_dataset = AcneDataset(base_dataset_dir, test_txt_file, transform=val_transform)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

model.eval()
test_correct, test_total = 0, 0

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, pred = outputs.max(1)
        test_total += labels.size(0)
        test_correct += pred.eq(labels).sum().item()

test_acc = 100 * test_correct / test_total
print(f"Test Accuracy: {test_acc:.2f}%")
