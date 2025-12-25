import torch
from torchvision import transforms
from PIL import Image
from model import AgeModel

MAX_AGE = 116.0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = AgeModel().to(device)
model.load_state_dict(torch.load("model.pth", map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

img = Image.open(
    "../dataset/UTKFace/10_0_20161219140623097.jpg.chip.jpg"
).convert("RGB")

img = transform(img).unsqueeze(0).to(device)

with torch.no_grad():
    pred = model(img).item()

age = pred * MAX_AGE
print("Tahmin edilen yaş:", round(age))
