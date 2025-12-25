import pandas as pd

# Label dosyasını oku
label_file = "labels.csv"
df = pd.read_csv(label_file, names=["filename", "age"])

train_list = []
test_list = []

for age, group in df.groupby("age"):
    group = group.sample(frac=1, random_state=42)  # shuffle
    if len(group) >= 5:
        test_samples = group.iloc[:5]    # ilk 5 test
        train_samples = group.iloc[5:]   # kalan train
        test_list.append(test_samples)
        if not train_samples.empty:
            train_list.append(train_samples)
    else:
        # 5'ten küçükse hepsi train
        train_list.append(group)

train_df = pd.concat(train_list).reset_index(drop=True)
test_df = pd.concat(test_list).reset_index(drop=True)

# CSV olarak kaydet
train_df.to_csv("train_labels.csv", index=False, header=False)
test_df.to_csv("test_labels.csv", index=False, header=False)

print("Train ve test dosyaları oluşturuldu:")
print(" - train_labels.csv")
print(" - test_labels.csv")
