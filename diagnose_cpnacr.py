
from pathlib import Path

import torch
import pandas as pd


FREQ_CHECKPOINT = Path(
    "outputs_700_8frames_v2/corrected_v2/"
    "freqdebias/best.pt"
)

CP_CHECKPOINT = Path(
    "outputs_700_8frames_v2_cpnacr/corrected_v2/"
    "cp_nacr/best.pt"
)

PREDICTIONS = Path(
    "outputs_700_8frames_v2_cpnacr/corrected_v2/"
    "four_model_noise_test_evaluation/"
    "noise_test_predictions.csv"
)


def load_state(path):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    return checkpoint["model"]


def inspect_batch_norm(freq_state, cp_state):

    print("\nBATCH NORMALIZATION ANALYSIS")
    print("=" * 65)

    running_mean_diffs = []
    running_var_diffs = []

    for key in freq_state:

        if key not in cp_state:
            continue

        if "running_mean" in key:

            diff = (
                freq_state[key].float()
                - cp_state[key].float()
            ).abs().mean().item()

            running_mean_diffs.append(diff)

        elif "running_var" in key:

            diff = (
                freq_state[key].float()
                - cp_state[key].float()
            ).abs().mean().item()

            running_var_diffs.append(diff)

    if running_mean_diffs:

        print(
            "Mean running_mean difference:",
            sum(running_mean_diffs) / len(running_mean_diffs),
        )

        print(
            "Mean running_var difference:",
            sum(running_var_diffs) / len(running_var_diffs),
        )

        print(
            "BN layers compared:",
            len(running_mean_diffs),
        )

    else:

        print("No Batch Normalization running statistics found.")


def inspect_clean_predictions():

    print("\nCLEAN PREDICTION ANALYSIS")
    print("=" * 65)

    if not PREDICTIONS.exists():

        raise FileNotFoundError(PREDICTIONS)

    df = pd.read_csv(PREDICTIONS)

    df = df[df["corruption"] == "clean"].copy()

    print("Total clean frame predictions:", len(df))

    for model_name in ["FreqDebias", "NACR", "CP-NACR"]:

        model_df = df[
            df["model"] == model_name
        ].copy()

        print("\nMODEL:", model_name)

        for label, class_name in [(0, "REAL"), (1, "FAKE")]:

            values = model_df[
                model_df["label"] == label
            ]["fake_probability"]

            print(f"\n{class_name}")

            print("Count:", len(values))
            print("Mean:", values.mean())
            print("Median:", values.median())
            print("Minimum:", values.min())
            print("Maximum:", values.max())
            print("Std:", values.std())
            print(
                "Predicted fake percentage:",
                (values >= 0.5).mean() * 100,
            )

    # Compare per-video scores for FreqDebias and CP-NACR.

    df["video"] = df["path"].apply(
        lambda p: str(Path(p).parent)
    )

    video_df = df.pivot_table(
        index=["video", "label"],
        columns="model",
        values="fake_probability",
        aggfunc="mean",
    ).reset_index()

    print("\nPER-VIDEO TEACHER/STUDENT AGREEMENT")
    print("=" * 65)

    if {"FreqDebias", "CP-NACR"}.issubset(video_df.columns):

        print(
            "Pearson correlation:",
            video_df["FreqDebias"].corr(
                video_df["CP-NACR"]
            ),
        )

        print(
            "Mean absolute probability difference:",
            (
                video_df["FreqDebias"]
                - video_df["CP-NACR"]
            ).abs().mean(),
        )

        print(
            "Teacher mean probability:",
            video_df["FreqDebias"].mean(),
        )

        print(
            "Student mean probability:",
            video_df["CP-NACR"].mean(),
        )


def main():

    print("CP-NACR DIAGNOSTIC")
    print("=" * 65)

    if not FREQ_CHECKPOINT.exists():
        raise FileNotFoundError(FREQ_CHECKPOINT)

    if not CP_CHECKPOINT.exists():
        raise FileNotFoundError(CP_CHECKPOINT)

    freq_state = load_state(FREQ_CHECKPOINT)
    cp_state = load_state(CP_CHECKPOINT)

    inspect_batch_norm(freq_state, cp_state)

    inspect_clean_predictions()

    print("\nDIAGNOSTIC COMPLETED")


if __name__ == "__main__":
    main()
