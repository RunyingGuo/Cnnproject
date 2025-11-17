import os
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

xrays_dir = "xrays"
masks_dir = "masks"
csv_dir = "CSVs"

os.makedirs(csv_dir, exist_ok=True)
xray_files = sorted([f for f in os.listdir(xrays_dir) if f.lower().endswith(".png")])

if len(xray_files) == 0:
    print("No X-ray images found! Please check the 'xrays' folder.")
    exit()

mask_files = set([f for f in os.listdir(masks_dir) if f.lower().endswith(".png")])
print(f"Found {len(xray_files)} X-ray images.")
print(f"Found {len(mask_files)} mask images.")
data = []
for fname in xray_files:
    xray_path = f"xrays/{fname}"
    mask_path = f"masks/{fname}" if fname in mask_files else None
    data.append({"xrays": xray_path, "masks": mask_path})

dataset_path = os.path.join(csv_dir, "dataset.csv")
pd.DataFrame(data).to_csv(dataset_path, index=False)
print(f"Created {dataset_path} with {len(data)} entries.")

df = pd.read_csv(dataset_path)
labeled = df[df["masks"].notna()]
unlabeled = df[df["masks"].isna()]

if len(labeled) == 0:
    print("No mask files detected.")
    data = []
    for fname in xray_files:
        num = int(fname.split(".")[0])
        xray_path = f"xrays/{fname}"
        mask_path = f"masks/{fname}" if num < 100 else None
        data.append({"xrays": xray_path, "masks": mask_path})
    df = pd.DataFrame(data)
    labeled = df[df["masks"].notna()]
    unlabeled = df[df["masks"].isna()]
    print(f"Simulated {len(labeled)} labeled and {len(unlabeled)} unlabeled samples.")

train_df, val_df = train_test_split(labeled, test_size=0.2, random_state=42)

train_df.to_csv(os.path.join(csv_dir, "train.csv"), index=False)
val_df.to_csv(os.path.join(csv_dir, "val.csv"), index=False)
unlabeled.to_csv(os.path.join(csv_dir, "test.csv"), index=False)

print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(unlabeled)}")

counts = {"train": len(train_df), "val": len(val_df), "test": len(unlabeled)}
plt.bar(counts.keys(), counts.values(), color=["skyblue", "orange", "green"])
plt.title("Dataset Split Summary")
plt.ylabel("Number of Images")
plt.xlabel("Set Type")
plt.savefig(os.path.join(csv_dir, "split_bar_chart.png"))
plt.show()