from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


INPUT_FILE = Path(
    "outputs_700_8frames_v2_cpnacr/frozen_bn_v1/"
    "validation_noise_multiseed/all_seeds_predictions.csv"
)

OUTPUT_DIR = Path(
    "outputs_700_8frames_v2_cpnacr/frozen_bn_v1/"
    "validation_noise_multiseed/bootstrap_analysis"
)

N_BOOTSTRAP = 10000
RANDOM_SEED = 42
EXPECTED_FRAMES_PER_VIDEO = 8

MODELS = [
    "FreqDebias",
    "Frozen-BN CP-NACR",
]

NOISY_CONDITIONS = [
    ("gaussian", 0.0196078431372549),
    ("gaussian", 0.0392156862745098),
    ("gaussian", 0.0784313725490196),
    ("salt_pepper", 0.01),
    ("salt_pepper", 0.03),
    ("salt_pepper", 0.05),
    ("speckle", 0.05),
    ("speckle", 0.10),
    ("speckle", 0.20),
]

CLEAN_CONDITION = ("clean", 0.0)


def percentile_ci(values):
    return (
        float(np.percentile(values, 2.5)),
        float(np.percentile(values, 97.5)),
    )


def condition_name(condition):
    corruption, severity = condition

    if corruption == "clean":
        return "Clean"

    return f"{corruption}_{severity:g}"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading five-seed predictions...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = {
        "seed",
        "model",
        "split",
        "corruption",
        "severity",
        "path",
        "label",
        "fake_probability",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    df["seed"] = df["seed"].astype(int)
    df["severity"] = df["severity"].astype(float)
    df["label"] = df["label"].astype(int)
    df["fake_probability"] = df[
        "fake_probability"
    ].astype(float)

    df["video_id"] = (
        df["path"]
        .astype(str)
        .str.replace("\\", "/", regex=False)
        .str.rsplit("/", n=1)
        .str[0]
    )

    seeds = sorted(df["seed"].unique().tolist())

    if len(seeds) != 5:
        raise ValueError(
            f"Expected five seeds, found {len(seeds)}: {seeds}"
        )

    if set(df["model"].unique()) != set(MODELS):
        raise ValueError("Unexpected model names in prediction file.")

    conditions = [CLEAN_CONDITION] + NOISY_CONDITIONS

    print(f"Seeds: {seeds}")
    print(f"Models: {MODELS}")
    print(f"Conditions: {len(conditions)}")

    # Aggregate the eight frame predictions into one video prediction.
    print("\nAggregating frame predictions into video predictions...")

    video_df = (
        df.groupby(
            [
                "seed",
                "model",
                "corruption",
                "severity",
                "video_id",
            ],
            as_index=False,
        )
        .agg(
            label=("label", "first"),
            label_count=("label", "nunique"),
            fake_probability=("fake_probability", "mean"),
            frame_count=("path", "nunique"),
        )
    )

    if (video_df["label_count"] != 1).any():
        raise ValueError(
            "At least one video has inconsistent frame labels."
        )

    if (
        video_df["frame_count"] != EXPECTED_FRAMES_PER_VIDEO
    ).any():
        raise ValueError(
            "At least one video does not contain exactly eight "
            "unique frame predictions."
        )

    video_df.drop(columns=["label_count"], inplace=True)

    real_videos = sorted(
        video_df.loc[
            video_df["label"] == 0, "video_id"
        ].unique().tolist()
    )

    fake_videos = sorted(
        video_df.loc[
            video_df["label"] == 1, "video_id"
        ].unique().tolist()
    )

    if len(real_videos) != 21 or len(fake_videos) != 84:
        raise ValueError(
            "Expected 21 real and 84 fake validation videos. "
            f"Found {len(real_videos)} real and "
            f"{len(fake_videos)} fake."
        )

    all_videos = set(real_videos + fake_videos)

    print(f"Validation videos: {len(all_videos)}")
    print(f"Real videos: {len(real_videos)}")
    print(f"Fake videos: {len(fake_videos)}")

    # Build fast lookup:
    # (seed, model, condition) -> video_id -> (label, probability)
    lookup = {}

    for seed in seeds:
        for model in MODELS:
            for condition in conditions:
                corruption, severity = condition

                subset = video_df[
                    (video_df["seed"] == seed)
                    & (video_df["model"] == model)
                    & (video_df["corruption"] == corruption)
                    & np.isclose(
                        video_df["severity"],
                        severity,
                    )
                ]

                records = {}

                for row in subset.itertuples(index=False):
                    records[row.video_id] = (
                        int(row.label),
                        float(row.fake_probability),
                    )

                if set(records.keys()) != all_videos:
                    raise ValueError(
                        "Missing or extra videos for "
                        f"seed={seed}, model={model}, "
                        f"condition={condition_name(condition)}"
                    )

                lookup[(seed, model, condition)] = records

    # Observed AUCs: average AUC across the five corruption seeds.
    print("\nCalculating observed video-level AUCs...")

    observed = {}

    for condition in conditions:
        observed[condition] = {}

        for model in MODELS:
            seed_aucs = []

            for seed in seeds:
                records = lookup[(seed, model, condition)]

                y_true = np.array(
                    [records[v][0] for v in sorted(all_videos)]
                )

                y_prob = np.array(
                    [records[v][1] for v in sorted(all_videos)]
                )

                seed_aucs.append(
                    roc_auc_score(y_true, y_prob)
                )

            observed[condition][model] = float(
                np.mean(seed_aucs)
            )

    observed_deltas = {}

    for condition in conditions:
        observed_deltas[condition] = (
            observed[condition][MODELS[1]]
            - observed[condition][MODELS[0]]
        )

    observed_clean_delta = observed_deltas[CLEAN_CONDITION]

    observed_mean_noisy = {
        model: float(
            np.mean(
                [
                    observed[condition][model]
                    for condition in NOISY_CONDITIONS
                ]
            )
        )
        for model in MODELS
    }

    observed_mean_noisy_delta = (
        observed_mean_noisy[MODELS[1]]
        - observed_mean_noisy[MODELS[0]]
    )

    # Hierarchical paired bootstrap:
    # 1. Resample five corruption seeds with replacement.
    # 2. Resample real and fake videos separately with replacement.
    # 3. Use exactly the same sampled seeds and videos for both models.
    print(
        f"\nRunning {N_BOOTSTRAP:,} paired hierarchical "
        "bootstrap repetitions..."
    )

    rng = np.random.default_rng(RANDOM_SEED)

    bootstrap_condition = {
        condition: {
            model: np.empty(N_BOOTSTRAP, dtype=float)
            for model in MODELS
        }
        for condition in conditions
    }

    bootstrap_condition_delta = {
        condition: np.empty(N_BOOTSTRAP, dtype=float)
        for condition in conditions
    }

    bootstrap_noisy = {
        model: np.empty(N_BOOTSTRAP, dtype=float)
        for model in MODELS
    }

    bootstrap_noisy_delta = np.empty(
        N_BOOTSTRAP,
        dtype=float,
    )

    bootstrap_clean = {
        model: np.empty(N_BOOTSTRAP, dtype=float)
        for model in MODELS
    }

    bootstrap_clean_delta = np.empty(
        N_BOOTSTRAP,
        dtype=float,
    )

    for iteration in range(N_BOOTSTRAP):

        sampled_seeds = rng.choice(
            seeds,
            size=len(seeds),
            replace=True,
        )

        sampled_real = rng.choice(
            real_videos,
            size=len(real_videos),
            replace=True,
        )

        sampled_fake = rng.choice(
            fake_videos,
            size=len(fake_videos),
            replace=True,
        )

        sampled_videos = np.concatenate(
            [sampled_real, sampled_fake]
        )

        for condition in conditions:

            condition_auc = {}

            for model in MODELS:

                seed_auc_values = []

                for seed in sampled_seeds:

                    records = lookup[
                        (int(seed), model, condition)
                    ]

                    y_true = np.array(
                        [records[v][0] for v in sampled_videos]
                    )

                    y_prob = np.array(
                        [records[v][1] for v in sampled_videos]
                    )

                    seed_auc_values.append(
                        roc_auc_score(y_true, y_prob)
                    )

                condition_auc[model] = float(
                    np.mean(seed_auc_values)
                )

                bootstrap_condition[condition][model][
                    iteration
                ] = condition_auc[model]

            bootstrap_condition_delta[condition][
                iteration
            ] = (
                condition_auc[MODELS[1]]
                - condition_auc[MODELS[0]]
            )

        # Clean result.
        clean_a = bootstrap_condition[
            CLEAN_CONDITION
        ][MODELS[0]][iteration]

        clean_b = bootstrap_condition[
            CLEAN_CONDITION
        ][MODELS[1]][iteration]

        bootstrap_clean[MODELS[0]][iteration] = clean_a
        bootstrap_clean[MODELS[1]][iteration] = clean_b
        bootstrap_clean_delta[iteration] = clean_b - clean_a

        # Average across the nine noisy conditions.
        for model in MODELS:
            bootstrap_noisy[model][iteration] = float(
                np.mean(
                    [
                        bootstrap_condition[c][model][iteration]
                        for c in NOISY_CONDITIONS
                    ]
                )
            )

        bootstrap_noisy_delta[iteration] = (
            bootstrap_noisy[MODELS[1]][iteration]
            - bootstrap_noisy[MODELS[0]][iteration]
        )

        if (iteration + 1) % 1000 == 0:
            print(
                f"Completed {iteration + 1:,}/"
                f"{N_BOOTSTRAP:,} repetitions"
            )

    # Condition-wise output.
    condition_rows = []

    for condition in conditions:

        for model in MODELS:

            values = bootstrap_condition[condition][model]
            low, high = percentile_ci(values)

            condition_rows.append(
                {
                    "condition": condition_name(condition),
                    "corruption": condition[0],
                    "severity": condition[1],
                    "model": model,
                    "observed_mean_auc": observed[condition][model],
                    "bootstrap_ci_low": low,
                    "bootstrap_ci_high": high,
                }
            )

        delta_values = bootstrap_condition_delta[condition]
        low, high = percentile_ci(delta_values)

        condition_rows.append(
            {
                "condition": condition_name(condition),
                "corruption": condition[0],
                "severity": condition[1],
                "model": "Difference: CP-NACR - FreqDebias",
                "observed_mean_auc": observed_deltas[condition],
                "bootstrap_ci_low": low,
                "bootstrap_ci_high": high,
            }
        )

    condition_output = pd.DataFrame(condition_rows)

    condition_path = (
        OUTPUT_DIR / "hierarchical_bootstrap_conditions.csv"
    )

    condition_output.to_csv(condition_path, index=False)

    # Overall clean and mean noisy output.
    overall_rows = []

    for model in MODELS:

        clean_low, clean_high = percentile_ci(
            bootstrap_clean[model]
        )

        noisy_low, noisy_high = percentile_ci(
            bootstrap_noisy[model]
        )

        overall_rows.append(
            {
                "metric": "Clean video AUC",
                "model": model,
                "observed": observed[ CLEAN_CONDITION ][model],
                "bootstrap_ci_low": clean_low,
                "bootstrap_ci_high": clean_high,
            }
        )

        overall_rows.append(
            {
                "metric": "Mean noisy video AUC",
                "model": model,
                "observed": observed_mean_noisy[model],
                "bootstrap_ci_low": noisy_low,
                "bootstrap_ci_high": noisy_high,
            }
        )

    clean_low, clean_high = percentile_ci(
        bootstrap_clean_delta
    )

    noisy_low, noisy_high = percentile_ci(
        bootstrap_noisy_delta
    )

    overall_rows.append(
        {
            "metric": "Clean video AUC difference",
            "model": "CP-NACR - FreqDebias",
            "observed": observed_clean_delta,
            "bootstrap_ci_low": clean_low,
            "bootstrap_ci_high": clean_high,
        }
    )

    overall_rows.append(
        {
            "metric": "Mean noisy video AUC difference",
            "model": "CP-NACR - FreqDebias",
            "observed": observed_mean_noisy_delta,
            "bootstrap_ci_low": noisy_low,
            "bootstrap_ci_high": noisy_high,
        }
    )

    overall_output = pd.DataFrame(overall_rows)

    overall_path = (
        OUTPUT_DIR / "hierarchical_bootstrap_overall.csv"
    )

    overall_output.to_csv(overall_path, index=False)

    print("\n" + "=" * 75)
    print("HIERARCHICAL PAIRED BOOTSTRAP RESULTS")
    print("=" * 75)

    print("\nOverall results:")
    print(
        overall_output.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nCondition-wise differences:")
    difference_output = condition_output[
        condition_output["model"]
        == "Difference: CP-NACR - FreqDebias"
    ]

    print(
        difference_output[
            [
                "condition",
                "observed_mean_auc",
                "bootstrap_ci_low",
                "bootstrap_ci_high",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nSaved:")
    print(condition_path)
    print(overall_path)

    print("\nHIERARCHICAL BOOTSTRAP COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()