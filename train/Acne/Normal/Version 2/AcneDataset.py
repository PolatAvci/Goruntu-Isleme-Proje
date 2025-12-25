from PIL import Image
from torch.utils.data import Dataset
import os

class AcneDataset(Dataset):
    def __init__(self, base_dir, txt_file, transform=None, indices=None):
        """
        base_dir: Train Val.txt ve Images klasörünün bulunduğu dizin
        txt_file: base_dir altındaki 'Train Val.txt'
        indices: (optional) sadece verilen indeksleri kullanmak için
        """
        self.base_dir = base_dir
        self.img_dir = os.path.join(base_dir, "Images")
        txt_path = os.path.join(base_dir, txt_file)
        
        with open(txt_path, 'r') as f:
            lines = f.readlines()
        
        # data = [image_filename, label1, label2]
        self.data = [line.strip().split() for line in lines]

        # indices verilmişse sadece o kayıtlar alınır
        if indices is not None:
            self.data = [self.data[i] for i in indices]

        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_filename, label1, label2 = self.data[idx]
        img_path = os.path.join(self.img_dir, img_filename)
        image = Image.open(img_path).convert('RGB')

        label = int(label1)  # sadece sivilce şiddeti

        if self.transform:
            image = self.transform(image)

        return image, label
