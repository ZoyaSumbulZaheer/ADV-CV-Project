from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parent

INPUT = (
    ROOT
    / "outputs_celebdf_v2_external_test"
    / "freqdebias_vs_frozen_bn_cpnacr"
    / "celebdf_zero_shot_predictions.csv"
)

OUTPUT = (
    ROOT
    / "outputs_celebdf_v2_external_test"
    / "freqdebias_vs_frozen_bn_cpnacr"
    / "bootstrap_analysis"
)

N_BOOTSTRAP = 10000
RANDOM_SEED = 20261224

MODELS = ["FreqDebias", "Frozen-BN CP-NACR"]

CONDITIONS = [
    ("gaussian", 0.019608),
    ("gaussian", 0.039216),
    ("gaussian", 0.078431),
    ("salt_pepper", 0.010000),
    ("salt_pepper", 0.030000),
    ("salt_pepper", 0.050000),
    ("speckle", 0.050000),
    ("speckle", 0.100000),
    ("speckle", 0.200000),
]


def auc(y, p):
    return float(roc_auc_score(y, p))


def ci(values):
    return (
        float(np.percentile(values, 2.5)),
        float(np.percentile(values, 97.5)),
    )


def main():

    print("=" * 65)
    print("CELEB-DF PAIRED HIERARCHICAL BOOTSTRAP")
    print("=" * 65)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Load predictions
    # --------------------------------------------------------

    df = pd.read_csv(INPUT)

    required = {
        "model", "corruption", "severity",
        "seed", "path", "label", "fake_probability"
    }

    if not required.issubset(df.columns):
        raise ValueError(
            f"Missing columns: {required - set(df.columns)}"
        )

    df["video_id"] = (
        df["path"]
        .astype(str)
        .str.replace("\\", "/", regex=False)
        .str.rsplit("/", n=1)
        .str[0]
    )

    df["severity"] = df["severity"].astype(float)
    df["seed"] = df["seed"].astype(int)

    if not df["fake_probability"].between(0, 1).all():
        raise ValueError("Invalid probability values.")

    # --------------------------------------------------------
    # Aggregate eight frames into one video prediction
    # --------------------------------------------------------

    keys = [
        "model", "corruption", "severity",
        "seed", "video_id"
    ]

    videos = (
        df.groupby(keys, as_index=False)
        .agg(
            label=("label", "first"),
            probability=("fake_probability", "mean"),
            frames=("path", "nunique"),
            label_count=("label", "nunique"),
        )
    )

    if (videos["frames"] != 8).any():
        raise ValueError("Some videos do not have exactly 8 frames.")

    if (videos["label_count"] != 1).any():
        raise ValueError("Inconsistent video labels.")

    videos = videos.drop(columns=["frames", "label_count"])

    video_ids = sorted(videos["video_id"].unique())

    label_series = (
        videos[["video_id", "label"]]
        .drop_duplicates()
        .set_index("video_id")["label"]
    )

    y = label_series.reindex(video_ids).to_numpy(dtype=int)

    real_idx = np.where(y == 0)[0]
    fake_idx = np.where(y == 1)[0]

    if len(video_ids) != 518:
        raise ValueError(f"Expected 518 videos, got {len(video_ids)}")

    if len(real_idx) != 178 or len(fake_idx) != 340:
        raise ValueError("Expected 178 real and 340 fake videos.")

    seeds = sorted(
        videos.loc[
            videos["corruption"] != "clean", "seed"
        ].unique()
    )

    if len(seeds) != 5:
        raise ValueError(f"Expected 5 seeds, got {len(seeds)}")

    print("Videos:", len(video_ids))
    print("Real:", len(real_idx))
    print("Fake:", len(fake_idx))
    print("Noise seeds:", seeds)

    # --------------------------------------------------------
    # Prepare probability arrays
    # Each array uses the same sorted video order.
    # --------------------------------------------------------

    arrays = {}

    for model in MODELS:

        clean = videos[
            (videos["model"] == model)
            & (videos["corruption"] == "clean")
        ].set_index("video_id").reindex(video_ids)

        if clean["probability"].isna().any():
            raise ValueError(f"Incomplete clean predictions: {model}")

        arrays[(model, "clean", 0.0)] = (
            clean["probability"].to_numpy()
        )

    for corruption, severity in CONDITIONS:

        for model in MODELS:

            seed_arrays = []

            for seed in seeds:

                part = videos[
                    (videos["model"] == model)
                    & (videos["corruption"] == corruption)
                    & np.isclose(videos["severity"], severity)
                    & (videos["seed"] == seed)
                ].set_index("video_id").reindex(video_ids)

                if part["probability"].isna().any():
                    raise ValueError(
                        f"Missing predictions: {model}, "
                        f"{corruption}, {severity}, seed={seed}"
                    )

                seed_arrays.append(
                    part["probability"].to_numpy()
                )

            arrays[(model, corruption, severity)] = np.stack(
                seed_arrays
            )

    print("All prediction arrays verified.")

    # --------------------------------------------------------
    # Generate shared hierarchical bootstrap samples
    # --------------------------------------------------------

    rng = np.random.default_rng(RANDOM_SEED)

    video_samples = []
    seed_samples = []

    for _ in range(N_BOOTSTRAP):

        sampled_real = rng.choice(
            real_idx, size=len(real_idx), replace=True
        )

        sampled_fake = rng.choice(
            fake_idx, size=len(fake_idx), replace=True
        )

        video_samples.append(
            np.concatenate([sampled_real, sampled_fake])
        )

        seed_samples.append(
            rng.integers(0, len(seeds), size=len(seeds))
        )

    print("Generated paired bootstrap samples.")

    # --------------------------------------------------------
    # Observed AUCs
    # --------------------------------------------------------

    observed = {}

    for model in MODELS:

        observed[(model, "clean", 0.0)] = auc(
            y, arrays[(model, "clean", 0.0)]
        )

    for corruption, severity in CONDITIONS:

        for model in MODELS:

            seed_aucs = [
                auc(y, arrays[(model, corruption, severity)][i])
                for i in range(len(seeds))
            ]

            observed[(model, corruption, severity)] = float(
                np.mean(seed_aucs)
            )

    # --------------------------------------------------------
    # Bootstrap
    # --------------------------------------------------------

    bootstrap = {
        (model, corruption, severity): np.empty(N_BOOTSTRAP)
        for model in MODELS
        for corruption, severity in [("clean", 0.0)] + CONDITIONS
    }

    for b in range(N_BOOTSTRAP):

        if (b + 1) % 1000 == 0:
            print(f"Bootstrap: {b + 1}/{N_BOOTSTRAP}")

        sampled_videos = video_samples[b]
        sampled_y = y[sampled_videos]
        sampled_seeds = seed_samples[b]

        # Clean evaluation
        for model in MODELS:

            p = arrays[(model, "clean", 0.0)][sampled_videos]

            bootstrap[(model, "clean", 0.0)][b] = auc(
                sampled_y, p
            )

        # Noisy evaluations
        for corruption, severity in CONDITIONS:

            for model in MODELS:

                seed_aucs = []

                for seed_index in sampled_seeds:

                    p = arrays[
                        (model, corruption, severity)
                    ][seed_index, sampled_videos]

                    seed_aucs.append(
                        auc(sampled_y, p)
                    )

                bootstrap[
                    (model, corruption, severity)
                ][b] = float(np.mean(seed_aucs))

    # --------------------------------------------------------
    # Condition-wise results
    # --------------------------------------------------------

    condition_rows = []

    for corruption, severity in [("clean", 0.0)] + CONDITIONS:

        f = bootstrap[("FreqDebias", corruption, severity)]
        c = bootstrap[("Frozen-BN CP-NACR", corruption, severity)]

        delta = c - f

        f_low, f_high = ci(f)
        c_low, c_high = ci(c)
        d_low, d_high = ci(delta)

        condition_rows.append({
            "corruption": corruption,
            "severity": severity,
            "freqdebias_auc": observed[
                ("FreqDebias", corruption, severity)
            ],
            "freqdebias_ci_low": f_low,
            "freqdebias_ci_high": f_high,
            "frozen_bn_auc": observed[
                ("Frozen-BN CP-NACR", corruption, severity)
            ],
            "frozen_bn_ci_low": c_low,
            "frozen_bn_ci_high": c_high,
            "delta_frozen_minus_freq": (
                observed[("Frozen-BN CP-NACR", corruption, severity)]
                - observed[("FreqDebias", corruption, severity)]
            ),
            "delta_ci_low": d_low,
            "delta_ci_high": d_high,
        })

    condition_df = pd.DataFrame(condition_rows)

    # --------------------------------------------------------
    # Overall clean and noisy results
    # --------------------------------------------------------

    clean_f = bootstrap[("FreqDebias", "clean", 0.0)]
    clean_c = bootstrap[("Frozen-BN CP-NACR", "clean", 0.0)]

    noisy_f = np.mean(
        np.stack([
            bootstrap[("FreqDebias", c, s)]
            for c, s in CONDITIONS
        ]),
        axis=0,
    )

    noisy_c = np.mean(
        np.stack([
            bootstrap[("Frozen-BN CP-NACR", c, s)]
            for c, s in CONDITIONS
        ]),
        axis=0,
    )

    overall_rows = []

    entries = [
        (
            "clean_video_auc",
            "FreqDebias",
            observed[("FreqDebias", "clean", 0.0)],
            clean_f,
        ),
        (
            "clean_video_auc",
            "Frozen-BN CP-NACR",
            observed[("Frozen-BN CP-NACR", "clean", 0.0)],
            clean_c,
        ),
        (
            "mean_noisy_video_auc",
            "FreqDebias",
            np.mean([
                observed[("FreqDebias", c, s)]
                for c, s in CONDITIONS
            ]),
            noisy_f,
        ),
        (
            "mean_noisy_video_auc",
            "Frozen-BN CP-NACR",
            np.mean([
                observed[("Frozen-BN CP-NACR", c, s)]
                for c, s in CONDITIONS
            ]),
            noisy_c,
        ),
        (
            "clean_auc_difference",
            "Frozen-BN CP-NACR minus FreqDebias",
            observed[("Frozen-BN CP-NACR", "clean", 0.0)]
            - observed[("FreqDebias", "clean", 0.0)],
            clean_c - clean_f,
        ),
        (
            "mean_noisy_auc_difference",
            "Frozen-BN CP-NACR minus FreqDebias",
            np.mean([
                observed[("Frozen-BN CP-NACR", c, s)]
                - observed[("FreqDebias", c, s)]
                for c, s in CONDITIONS
            ]),
            noisy_c - noisy_f,
        ),
    ]

    for metric, model, value, distribution in entries:

        low, high = ci(distribution)

        overall_rows.append({
            "metric": metric,
            "model": model,
            "observed": value,
            "ci_low": low,
            "ci_high": high,
            "bootstrap_repetitions": N_BOOTSTRAP,
        })

    overall_df = pd.DataFrame(overall_rows)

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    condition_file = (
        OUTPUT / "celebdf_bootstrap_conditions.csv"
    )

    overall_file = (
        OUTPUT / "celebdf_bootstrap_overall.csv"
    )

    condition_df.to_csv(condition_file, index=False)
    overall_df.to_csv(overall_file, index=False)

    print("\n" + "=" * 65)
    print("OVERALL RESULTS")
    print("=" * 65)

    print(overall_df.to_string(index=False))

    print("\n" + "=" * 65)
    print("CONDITION-WISE DIFFERENCES")
    print("=" * 65)

    print(
        condition_df[
            [
                "corruption",
                "severity",
                "delta_frozen_minus_freq",
                "delta_ci_low",
                "delta_ci_high",
            ]
        ].to_string(index=False)
    )

    print("\nSaved:")
    print(condition_file)
    print(overall_file)

    print("\nBOOTSTRAP COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()