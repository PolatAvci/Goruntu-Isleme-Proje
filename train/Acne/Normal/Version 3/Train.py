import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import random_split, DataLoader, WeightedRandomSampler
from torchvision import transforms
from AcneDataset import AcneDataset
from AcneModel import AcneCNN
import numpy as np
import os

# ---- 1. HYPERPARAMETERS ----
batch_size = 32
num_epochs = 50
learning_rate = 0.001
image_size = 128
num_classes = 4
patience = 10

base_dataset_dir = r"C:\Users\polat\OneDrive\Masaüstü\Görüntü İşleme Proje\Acne Dataset"
train_val_txt_file = "Train Val.txt"
test_txt_file = "Test.txt"

# ---- 2. TRANSFORMS ----
train_transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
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

# ---- 5. WEIGHTED SAMPLER ----
train_labels = [full_dataset.data[i][1] for i in train_subset.indices]
train_labels = list(map(int, train_labels))

class_sample_count = np.array([train_labels.count(i) for i in range(num_classes)])
weight = 1.0 / class_sample_count
samples_weight = np.array([weight[label] for label in train_labels])
samples_weight = torch.from_numpy(samples_weight).double()

sampler = WeightedRandomSampler(samples_weight, len(samples_weight), replacement=True)

# ---- 6. LOADERS ----
train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# ---- 7. MODEL ----
model = AcneCNN(num_classes).to(device)
print(model)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# ---- 8. TRAINING LOOP ----
best_val_loss = float("inf")
epochs_no_improve = 0

for epoch in range(num_epochs):
    model.train()
    train_loss_sum = 0
    correct, total = 0, 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss_sum += loss.item()
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    train_acc = 100 * correct / total
    train_loss = train_loss_sum / len(train_loader)

    # ---- VALIDATION ----
    model.eval()
    val_loss_sum = 0
    val_correct, val_total = 0, 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss_sum += loss.item()
            _, predicted = torch.max(outputs, 1)
            val_correct += (predicted == labels).sum().item()
            val_total += labels.size(0)

    val_loss = val_loss_sum / len(val_loader)
    val_acc = 100 * val_correct / val_total

    # ---- EARLY STOPPING ----
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        epochs_no_improve = 0
        torch.save(model.state_dict(), "AcneModel.pth")
        print("Yeni en iyi model kaydedildi!")
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= patience:
            print("Early stopping tetiklendi.")
            break

    print(f"Epoch [{epoch+1}/{num_epochs}] | "
          f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}% | "
          f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%")

# ---- TEST ----
print("Test veri seti yükleniyor...")
model.load_state_dict(torch.load("AcneModel.pth"))

test_dataset = AcneDataset(base_dataset_dir, test_txt_file, transform=val_transform)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

model.eval()
test_correct, test_total = 0, 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        test_correct += (predicted == labels).sum().item()
        test_total += labels.size(0)

print(f"Test Accuracy: {100 * test_correct / test_total:.2f}%")
