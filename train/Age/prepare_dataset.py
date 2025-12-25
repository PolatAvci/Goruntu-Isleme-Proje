import os
import shutil

DATASET_DIR = "dataset/UTKFace"

files = os.listdir(DATASET_DIR)

for file in files:
    if "_" not in file:
        continue

    try:
        age = int(file.split("_")[0])
    except:
        continue

    age_folder = os.path.join(DATASET_DIR, str(age))
    os.makedirs(age_folder, exist_ok=True)

    old_path = os.path.join(DATASET_DIR, file)
    new_path = os.path.join(age_folder, file)

    shutil.move(old_path, new_path)

print("Dataset klasörlere ayrıldı!")
