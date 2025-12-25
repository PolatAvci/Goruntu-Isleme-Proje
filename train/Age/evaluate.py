import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pandas as pd
import os
import numpy as np

# --- YAPILANDIRMA ---
MODEL_PATH = "age_model.pth"
LABEL_FILE = "labels.csv" # Gerçek yaşları içeren dosya
DATASET_DIR = "dataset/UTKFace" # Resimlerin bulunduğu klasör
BATCH_SIZE = 64

# Cihaz ayarı
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Kullanılan cihaz:", device)

# --- RECURRING COMPONENTS (train.py'den alınmıştır) ---

# Özel Dataset sınıfı
class AgeDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.df = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # Gerçek yaş ve dosya adını al
        row = self.df.iloc[idx]
        img_name = os.path.join(DATASET_DIR, row["filename"])
        age = row["age"]
        
        # Resmi yükle
        try:
            image = Image.open(img_name).convert("RGB")
        except FileNotFoundError:
            print(f"Hata: Resim dosyası bulunamadı: {img_name}. Atlanıyor.")
            return None, None # Hatalı veriyi döndür
        
        if self.transform:
            image = self.transform(image)
            
        return image, torch.tensor(age, dtype=torch.float32)

# Veri dönüşümleri (train.py'deki ile aynı)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# --- MODEL YÜKLEME ---
def load_pytorch_model(model_path):
    """Kayıtlı PyTorch modelini yükler."""
    model = models.resnet18(weights=None) 
    model.fc = nn.Linear(model.fc.in_features, 1)

    try:
        # Ağırlıkları cihaza göre yükle
        map_loc = 'cpu' if not torch.cuda.is_available() else None
        model.load_state_dict(torch.load(model_path, map_location=map_loc))
    except Exception as e:
        print(f"HATA: Model yüklenirken sorun oluştu: {e}")
        return None

    model = model.to(device)
    model.eval()
    return model

# --- DEĞERLENDİRME FONKSİYONU ---
def evaluate_model():
    # Modeli yükle
    model = load_pytorch_model(MODEL_PATH)
    if model is None:
        return

    # Dataset ve DataLoader oluştur
    dataset = AgeDataset(LABEL_FILE, transform=transform)
    
    # Hata durumlarını filtrelemek için collate_fn ekleyelim
    def custom_collate_fn(batch):
        batch = [item for item in batch if item[0] is not None] # None olanları filtrele
        if not batch:
            return None, None
        images, ages = zip(*batch)
        return torch.stack(images), torch.stack(ages)

    data_loader = DataLoader(
        dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False, # Değerlendirmede karıştırmaya gerek yok
        collate_fn=custom_collate_fn
    )

    all_predictions = []
    all_true_ages = []

    print("Model değerlendiriliyor...")
    
    # Tahmin döngüsü
    with torch.no_grad(): # Gradien hesaplamayı devre dışı bırak
        for images, ages in data_loader:
            if images is None:
                continue

            images, ages = images.to(device), ages.to(device)

            # Tahmin yap
            outputs = model(images).squeeze()
            
            # Tahminleri ve gerçek yaşları kaydet
            predictions = outputs.cpu().numpy()
            true_ages = ages.cpu().numpy()
            
            all_predictions.extend(predictions)
            all_true_ages.extend(true_ages)

    # NumPy dizilerine dönüştür
    predictions_array = np.array(all_predictions)
    true_ages_array = np.array(all_true_ages)
    
    # Yaşlar tam sayı olduğundan tahminleri en yakın tam sayıya yuvarlayalım
    rounded_predictions = np.round(predictions_array)

    # --- Hata Metriklerini Hesapla ---

    # 1. Ortalama Mutlak Hata (MAE)
    mae = np.mean(np.abs(rounded_predictions - true_ages_array))

    # 2. Ortalama Kare Hata (MSE) - İsteğe bağlı
    # mse = np.mean((predictions_array - true_ages_array)**2)
    # rmse = np.sqrt(mse) # Kök Ortalama Kare Hata (RMSE)

    # Sonuçları yazdır
    print("\n--- Değerlendirme Sonuçları ---")
    print(f"Toplam örnek sayısı: {len(true_ages_array)}")
    print(f"Ortalama Mutlak Hata (MAE): {mae:.2f}")
    # print(f"Kök Ortalama Kare Hata (RMSE): {rmse:.2f}")

if __name__ == "__main__":
    evaluate_model()