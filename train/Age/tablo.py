import matplotlib.pyplot as plt
import pandas as pd

# Epoch logları
data = {
    "Epoch": list(range(1, 21)),
    "Train Loss": [
        534.0189, 78.7900, 48.7566, 36.0078, 26.7438, 19.8466, 14.7199,
        12.6762, 9.8546, 8.5502, 8.6359, 7.8266, 7.1575, 6.3921, 6.1292,
        5.8504, 6.1755, 5.4166, 5.1553, 5.0045
    ],
    "Val Loss": [
        105.3814, 68.0554, 67.6209, 58.1051, 59.3114, 62.5564, 63.4200,
        56.6344, 60.7278, 66.6059, 54.6945, 55.2494, 54.1544, 53.8198,
        56.1700, 60.5158, 55.4275, 52.5965, 55.5665, 53.1224
    ]
}

df = pd.DataFrame(data)

# Tabloyu çiz
fig, ax = plt.subplots(figsize=(10, 6))
ax.axis('tight')
ax.axis('off')
table = ax.table(cellText=df.values, colLabels=df.columns, cellLoc='center', loc='center')
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 1.2)

plt.title("Epoch Train & Validation Loss", fontsize=14)
plt.savefig("epoch_log_table.png", bbox_inches='tight')
plt.show()
