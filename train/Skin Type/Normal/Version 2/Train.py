import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os
from SkinTypeModel import SkinTypeCNN

# ---- 1. HYPERPARAMETERS ----
batch_size = 32
num_epochs = 10  # 10 epoch olarak değiştirildi
learning_rate = 0.001
num_classes = 4  # Örneğin: oily, dry, combination, normal
image_size = 128  # Resimleri yeniden boyutlandıracağız

# ---- 2. DEVICE ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Kullanılan cihaz:", device)

# ---- 3. DATA TRANSFORMS ----
train_transforms = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),  # biraz daha büyük rotasyon
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

valid_transforms = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# ---- 4. DATA LOADERS ----
data_dir = r"C:\Users\polat\OneDrive\Masaüstü\Görüntü İşleme Proje\Skin Type Dataset"
train_dataset = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_transforms)
valid_dataset = datasets.ImageFolder(os.path.join(data_dir, "valid"), transform=valid_transforms)
test_dataset  = datasets.ImageFolder(os.path.join(data_dir, "test"), transform=valid_transforms)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)
test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# ---- 5. CNN MODEL ----
model = SkinTypeCNN(num_classes=num_classes, image_size=image_size).to(device)
print(model)

# ---- 6. LOSS & OPTIMIZER ----
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# ---- 7. TRAINING LOOP ----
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
        
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    train_loss = running_loss / len(train_dataset)
    train_acc = correct / total
    
    # ---- VALIDATION ----
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for images, labels in valid_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()
    
    val_loss /= len(valid_dataset)
    val_acc = val_correct / val_total
    
    print(f"Epoch [{epoch+1}/{num_epochs}] | "
          f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
          f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

# ---- SAVE MODEL ----
torch.save(model.state_dict(), "SkinTypeModel.pth")


# ---- 8. TESTING ----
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

print(f"Test Accuracy: {test_correct/test_total:.4f}")
