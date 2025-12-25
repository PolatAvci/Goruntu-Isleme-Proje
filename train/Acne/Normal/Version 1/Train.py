import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import random_split
from torch.utils.data import DataLoader
from torchvision import transforms
from AcneDataset import AcneDataset
from AcneModel import AcneCNN
import os


# ---- 1. HYPERPARAMETERS ----
batch_size = 32
num_epochs = 20
learning_rate = 0.001
image_size = 128
num_classes = 4  # Sivilce şiddeti 0-3 gibi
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

# ---- 3. DATA LOADERS ----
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


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Kullanılan cihaz:", device)

model = AcneCNN(num_classes=num_classes).to(device)
print(model)

# ---- 4. LOSS & OPTIMIZER ----
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# ---- 5. TRAINING LOOP ----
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

    # ---- TEK SATIRLI FORMATLI ÇIKTI ----
    print(f"Epoch [{epoch+1}/{num_epochs}] | "
          f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
          f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")


# ---- 6. SAVE MODEL ----
torch.save(model.state_dict(), 'AcneModel.pth')


test_dataset = AcneDataset(base_dataset_dir, test_txt_file, transform=val_transform)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# ---- 7. TEST ----
model.eval()  # modeli değerlendirme moduna al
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