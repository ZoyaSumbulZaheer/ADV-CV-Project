
from pathlib import Path
import re
import pandas as pd

SOURCE = Path("data/FFPP_train_val_split.csv")
OUTPUT = Path("data/FFPP_700_train_val_split.csv")

SEED = 42

# Categories used in the original FreqDebias paper.
CATEGORY_ALIASES = {
    "original": "original",
    "deepfake": "Deepfakes",
    "deepfakes": "Deepfakes",
    "face2face": "Face2Face",
    "faceswap": "FaceSwap",
    "neuraltextures": "NeuralTextures",
}

REQUIRED_PER_SPLIT = {
    "train": 112,
    "val": 28,
}


def normalize(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def get_category(row, category_column=None):
    # Prefer a dedicated category column if available.
    if category_column:
        value = normalize(row[category_column])
        if value in CATEGORY_ALIASES:
            return CATEGORY_ALIASES[value]

    # Otherwise look for a category name as a complete path component.
    for value in row.astype(str):
        parts = re.split(r"[\\/]", value)

        for part in parts:
            key = normalize(part)

            if key in CATEGORY_ALIASES:
                return CATEGORY_ALIASES[key]

    return None


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Missing source split: {SOURCE}")

    df = pd.read_csv(SOURCE)

    print("Original split columns:", df.columns.tolist())
    print("Original rows:", len(df))

    # Detect the existing train/validation column.
    split_column = None

    preferred_names = [
        "split", "partition", "subset", "set"
    ]

    for col in preferred_names:
        if col in df.columns:
            values = set(
                df[col].astype(str).str.lower().str.strip()
            )
            if {"train", "val"}.issubset(values) or {
                "train", "validation"
            }.issubset(values):
                split_column = col
                break

    if split_column is None:
        for col in df.columns:
            values = set(
                df[col].astype(str).str.lower().str.strip()
            )
            if "train" in values and (
                "val" in values or "validation" in values
            ):
                split_column = col
                break

    if split_column is None:
        raise ValueError(
            "Could not identify train/validation column. "
            "Send me the printed column names."
        )

    # Detect a dedicated category column.
    category_column = None

    for col in [
        "category", "manipulation", "manipulation_type",
        "method", "type"
    ]:
        if col in df.columns:
            category_column = col
            break

    df["selected_category"] = df.apply(
        lambda row: get_category(row, category_column),
        axis=1
    )

    df["selected_split"] = (
        df[split_column]
        .astype(str)
        .str.lower()
        .str.strip()
        .replace({"validation": "val"})
    )

    selected = df[
        df["selected_category"].notna()
        & df["selected_split"].isin(["train", "val"])
    ].copy()

    selected = selected[
        selected["selected_category"].isin(
            ["original", "Deepfakes", "Face2Face",
             "FaceSwap", "NeuralTextures"]
        )
    ]

    print("\nAvailable source counts:")
    print(
        selected.groupby(
            ["selected_category", "selected_split"]
        ).size()
    )

    sampled_parts = []

    for category in [
        "original",
        "Deepfakes",
        "Face2Face",
        "FaceSwap",
        "NeuralTextures"
    ]:
        for split, required_count in REQUIRED_PER_SPLIT.items():

            group = selected[
                (selected["selected_category"] == category)
                & (selected["selected_split"] == split)
            ]

            if len(group) < required_count:
                raise ValueError(
                    f"Not enough {category} videos in {split}: "
                    f"found {len(group)}, need {required_count}."
                )

            sampled = group.sample(
                n=required_count,
                random_state=SEED
            )

            sampled_parts.append(sampled)

    result = pd.concat(
        sampled_parts,
        ignore_index=True
    )

    # Remove temporary columns; preserve the original manifest schema.
    result = result.drop(
        columns=["selected_category", "selected_split"]
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT, index=False)

    print("\n700-video split created:", OUTPUT)
    print("Total videos:", len(result))

    print("\nSelected counts:")
    print(
        pd.DataFrame({
            "category": [
                "original", "Deepfakes", "Face2Face",
                "FaceSwap", "NeuralTextures"
            ],
            "train": [112] * 5,
            "val": [28] * 5,
            "total": [140] * 5
        }).to_string(index=False)
    )

    print("\nOutput columns:", result.columns.tolist())


if __name__ == "__main__":
    main()
