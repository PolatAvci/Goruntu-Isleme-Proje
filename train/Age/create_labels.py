import os
import csv

DATASET_DIR = "dataset/UTKFace"
LABEL_FILE = "labels.csv"

files = os.listdir(DATASET_DIR)

with open(LABEL_FILE, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["filename", "age"])

    for file in files:
        if file.endswith(".jpg") or file.endswith(".jpg.chip"):
            try:
                age = int(file.split("_")[0])
                writer.writerow([file, age])
            except:
                pass

print("labels.csv oluşturuldu! Toplam:", len(files), "dosya")
