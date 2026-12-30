"""Create a deterministic video-level 80/20 train/validation split."""
from pathlib import Path
import argparse
import re
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

parser = argparse.ArgumentParser()
parser.add_argument("--metadata", required=True)
parser.add_argument("--video-root", required=True)
parser.add_argument("--output", default="data/FFPP_train_val_split.csv")
args = parser.parse_args()

df = pd.read_csv(args.metadata)

required = {"File Path", "Label"}
if not required.issubset(df.columns):
    raise ValueError(f"Missing columns: {required - set(df.columns)}")

if len(df) != 7000:
    raise ValueError(f"Expected 7000 videos, found {len(df)}")

# Normalize paths.
df["File Path"] = (
    df["File Path"].astype(str).str.replace("\\", "/", regex=False)
)

if df["File Path"].duplicated().any():
    raise ValueError("Duplicate video paths found.")

# Convert REAL/FAKE labels into numeric labels.
label_map = {
    "REAL": 0,
    "FAKE": 1,
    "0": 0,
    "1": 1
}

df["Label"] = df["Label"].astype(str).str.strip().str.upper().map(label_map)

if df["Label"].isna().any():
    raise ValueError("Unknown or missing labels found.")

df["Label"] = df["Label"].astype(int)

# Extract category.
df["Category"] = df["File Path"].str.split("/").str[0]

expected_categories = {
    "DeepFakeDetection", "Deepfakes", "Face2Face",
    "FaceShifter", "FaceSwap", "NeuralTextures", "original"
}

if set(df["Category"].unique()) != expected_categories:
    raise ValueError("Unexpected dataset categories found.")

# Group related videos within each category.
# DFD videos have descriptive filenames and are grouped individually.
def group_id(row):
    category = row["Category"]
    stem = Path(row["File Path"]).stem
    numbers = re.findall(r"\d+", stem)

    if category.lower() == "original":
        return f"original_{numbers[0]}" if numbers else f"original_{stem}"

    if category.lower() == "deepfakedetection" or len(numbers) < 2:
        return f"{category}_{stem}"

    return f"{category}_{numbers[0]}_{numbers[1]}"

df["Group_ID"] = df.apply(group_id, axis=1)

# Preserve manipulation-category proportions.
df["Strata"] = df["Category"] + "_" + df["Label"].astype(str)

# Verify all source videos exist before splitting.
root = Path(args.video_root)
missing = [
    rel for rel in df["File Path"]
    if not (root / Path(rel)).is_file()
]

if missing:
    raise FileNotFoundError(
        f"{len(missing)} videos not found. Examples: {missing[:10]}"
    )

# Deterministic grouped 5-fold split: one fold for validation.
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, val_idx = next(
    splitter.split(df, df["Strata"], groups=df["Group_ID"])
)

df["Split"] = "train"
df.loc[val_idx, "Split"] = "val"

# Save the same manifest for both experiments.
df.drop(columns=["Strata"]).to_csv(args.output, index=False)

print("\n========== SPLIT SUMMARY ==========")
print("Total videos:", len(df))
print("Training videos:", (df["Split"] == "train").sum())
print("Validation videos:", (df["Split"] == "val").sum())

print("\nLabel distribution (0=REAL, 1=FAKE):")
print(pd.crosstab(df["Split"], df["Label"]))

print("\nCategory distribution:")
print(pd.crosstab(df["Category"], df["Split"]))

print("\nUnique groups:", df["Group_ID"].nunique())

train_groups = set(df.loc[df["Split"] == "train", "Group_ID"])
val_groups = set(df.loc[df["Split"] == "val", "Group_ID"])
print("Group overlap:", len(train_groups & val_groups))

if train_groups & val_groups:
    raise RuntimeError("Group leakage detected!")

print("\nSaved manifest:", Path(args.output).resolve())
print("Split generation completed.")
