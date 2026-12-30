
import os
import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score


# --------------------------------------------------
# Configuration
# --------------------------------------------------

INPUT_CSV = (
    "outputs_700_8frames_v2_cpnacr/"
    "frozen_bn_v1/validation_noise_evaluation/"
    "validation_noise_predictions.csv"
)

OUTPUT_DIR = (
    "outputs_700_8frames_v2_cpnacr/"
    "frozen_bn_v1/bootstrap_analysis"
)

N_BOOTSTRAP = 10000
RANDOM_SEED = 42

MODEL_BASELINE = "FreqDebias"
MODEL_PROPOSED = "Frozen-BN CP-NACR"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------
# Load predictions
# --------------------------------------------------

print("\nLoading validation predictions...")

df = pd.read_csv(INPUT_CSV)

required = {
    "model",
    "corruption",
    "severity",
    "path",
    "label",
    "fake_probability",
}

missing = required - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {sorted(missing)}")

df["video_id"] = df["path"].apply(
    lambda x: os.path.dirname(str(x)).replace("\\", "/")
)

df["label"] = df["label"].astype(int)

if not set(df["label"].unique()).issubset({0, 1}):
    raise ValueError("Labels must be binary: 0 and 1.")

if not np.isfinite(df["fake_probability"]).all():
    raise ValueError("Non-finite prediction probabilities found.")


# --------------------------------------------------
# Aggregate 8 frames into one video prediction
# --------------------------------------------------

print("Aggregating frame predictions into video predictions...")

group_columns = [
    "model",
    "corruption",
    "severity",
    "video_id",
]

video_df = (
    df.groupby(group_columns, as_index=False)
    .agg(
        label=("label", "first"),
        fake_probability=("fake_probability", "mean"),
        frame_count=("path", "nunique"),
        label_count=("label", "nunique"),
    )
)

if not (video_df["frame_count"] == 8).all():
    bad = video_df[video_df["frame_count"] != 8]
    raise ValueError(
        "Some videos do not contain exactly 8 unique frames:\n"
        + bad.to_string(index=False)
    )

if not (video_df["label_count"] == 1).all():
    raise ValueError("Inconsistent labels within a video.")

print("Aggregated video records:", len(video_df))


# --------------------------------------------------
# Verify paired predictions
# --------------------------------------------------

models = {MODEL_BASELINE, MODEL_PROPOSED}

if set(video_df["model"].unique()) != models:
    raise ValueError("Expected models were not both found.")

conditions = (
    video_df[["corruption", "severity"]]
    .drop_duplicates()
    .sort_values(["corruption", "severity"])
    .itertuples(index=False, name=None)
)

conditions = list(conditions)

video_ids = sorted(video_df["video_id"].unique())

labels_by_video = (
    video_df[video_df["model"] == MODEL_BASELINE]
    .drop_duplicates("video_id")
    .set_index("video_id")["label"]
    .reindex(video_ids)
)

if labels_by_video.isna().any():
    raise ValueError("Missing video labels.")

labels = labels_by_video.to_numpy(dtype=int)

if len(video_ids) != 105:
    raise ValueError(
        f"Expected 105 validation videos, found {len(video_ids)}."
    )

real_indices = np.where(labels == 0)[0]
fake_indices = np.where(labels == 1)[0]

print("Validation videos:", len(video_ids))
print("Real videos:", len(real_indices))
print("Fake videos:", len(fake_indices))
print("Conditions:", len(conditions))

if len(real_indices) != 21 or len(fake_indices) != 84:
    raise ValueError("Unexpected validation class distribution.")


# --------------------------------------------------
# Build paired prediction arrays
# --------------------------------------------------

prediction_arrays = {}

for corruption, severity in conditions:

    condition_df = video_df[
        (video_df["corruption"] == corruption)
        & np.isclose(video_df["severity"], severity)
    ]

    for model in [MODEL_BASELINE, MODEL_PROPOSED]:

        model_df = condition_df[
            condition_df["model"] == model
        ]

        model_df = (
            model_df.set_index("video_id")
            .reindex(video_ids)
        )

        if model_df["fake_probability"].isna().any():
            raise ValueError(
                f"Missing predictions: {model}, "
                f"{corruption}, {severity}"
            )

        prediction_arrays[
            (model, corruption, severity)
        ] = model_df["fake_probability"].to_numpy(
            dtype=float
        )


# --------------------------------------------------
# Original observed AUC values
# --------------------------------------------------

print("\nCalculating observed AUC values...")

observed = []

for corruption, severity in conditions:

    p_base = prediction_arrays[
        (MODEL_BASELINE, corruption, severity)
    ]

    p_proposed = prediction_arrays[
        (MODEL_PROPOSED, corruption, severity)
    ]

    auc_base = roc_auc_score(labels, p_base)
    auc_proposed = roc_auc_score(labels, p_proposed)

    observed.append({
        "corruption": corruption,
        "severity": severity,
        "freqdebias_auc": auc_base,
        "frozen_bn_cpnacr_auc": auc_proposed,
        "auc_difference": auc_proposed - auc_base,
    })


observed_df = pd.DataFrame(observed)

print("\nObserved AUC comparison:")
print(observed_df.to_string(index=False))


# --------------------------------------------------
# Paired stratified bootstrap
# --------------------------------------------------

print(
    f"\nRunning {N_BOOTSTRAP:,} paired, "
    "class-stratified bootstrap repetitions..."
)

rng = np.random.default_rng(RANDOM_SEED)

n_conditions = len(conditions)

bootstrap_base = np.zeros(
    (N_BOOTSTRAP, n_conditions),
    dtype=np.float64,
)

bootstrap_proposed = np.zeros(
    (N_BOOTSTRAP, n_conditions),
    dtype=np.float64,
)

bootstrap_delta = np.zeros(
    (N_BOOTSTRAP, n_conditions),
    dtype=np.float64,
)

for b in range(N_BOOTSTRAP):

    # Resample real and fake videos separately.
    # Both models use exactly the same sampled videos.

    sampled_real = rng.choice(
        real_indices,
        size=len(real_indices),
        replace=True,
    )

    sampled_fake = rng.choice(
        fake_indices,
        size=len(fake_indices),
        replace=True,
    )

    sampled_indices = np.concatenate([
        sampled_real,
        sampled_fake,
    ])

    for j, (corruption, severity) in enumerate(conditions):

        p_base = prediction_arrays[
            (MODEL_BASELINE, corruption, severity)
        ][sampled_indices]

        p_proposed = prediction_arrays[
            (MODEL_PROPOSED, corruption, severity)
        ][sampled_indices]

        auc_base = roc_auc_score(
            labels[sampled_indices],
            p_base,
        )

        auc_proposed = roc_auc_score(
            labels[sampled_indices],
            p_proposed,
        )

        bootstrap_base[b, j] = auc_base
        bootstrap_proposed[b, j] = auc_proposed
        bootstrap_delta[b, j] = auc_proposed - auc_base

    if (b + 1) % 1000 == 0:
        print(f"Completed {b + 1:,}/{N_BOOTSTRAP:,}")


# --------------------------------------------------
# Confidence interval helper
# --------------------------------------------------

def confidence_interval(values):

    values = np.asarray(values)

    return (
        float(np.percentile(values, 2.5)),
        float(np.percentile(values, 97.5)),
    )


# --------------------------------------------------
# Condition-wise results
# --------------------------------------------------

results = []

for j, row in observed_df.iterrows():

    base_low, base_high = confidence_interval(
        bootstrap_base[:, j]
    )

    proposed_low, proposed_high = confidence_interval(
        bootstrap_proposed[:, j]
    )

    delta_low, delta_high = confidence_interval(
        bootstrap_delta[:, j]
    )

    results.append({
        "corruption": row["corruption"],
        "severity": row["severity"],
        "freqdebias_auc": row["freqdebias_auc"],
        "freqdebias_ci_low": base_low,
        "freqdebias_ci_high": base_high,
        "frozen_bn_cpnacr_auc": row["frozen_bn_cpnacr_auc"],
        "frozen_bn_cpnacr_ci_low": proposed_low,
        "frozen_bn_cpnacr_ci_high": proposed_high,
        "auc_difference": row["auc_difference"],
        "difference_ci_low": delta_low,
        "difference_ci_high": delta_high,
    })


results_df = pd.DataFrame(results)


# --------------------------------------------------
# Overall clean and mean noisy comparison
# --------------------------------------------------

clean_indices = [
    j for j, (c, s) in enumerate(conditions)
    if c == "clean"
]

noisy_indices = [
    j for j, (c, s) in enumerate(conditions)
    if c != "clean"
]

if len(clean_indices) != 1 or len(noisy_indices) != 9:
    raise ValueError("Unexpected clean/noisy condition counts.")

clean_j = clean_indices[0]

mean_noisy_base = bootstrap_base[:, noisy_indices].mean(axis=1)

mean_noisy_proposed = bootstrap_proposed[:, noisy_indices].mean(axis=1)

mean_noisy_delta = bootstrap_delta[:, noisy_indices].mean(axis=1)

overall = {
    "clean_freqdebias_auc": float(
        observed_df.loc[clean_j, "freqdebias_auc"]
    ),
    "clean_proposed_auc": float(
        observed_df.loc[clean_j, "frozen_bn_cpnacr_auc"]
    ),
    "clean_auc_difference": float(
        observed_df.loc[clean_j, "auc_difference"]
    ),
    "clean_difference_ci_low": confidence_interval(
        bootstrap_delta[:, clean_j]
    )[0],
    "clean_difference_ci_high": confidence_interval(
        bootstrap_delta[:, clean_j]
    )[1],

    "mean_noisy_freqdebias_auc": float(
        observed_df.loc[noisy_indices, "freqdebias_auc"].mean()
    ),
    "mean_noisy_proposed_auc": float(
        observed_df.loc[noisy_indices, "frozen_bn_cpnacr_auc"].mean()
    ),
    "mean_noisy_auc_difference": float(
        observed_df.loc[noisy_indices, "auc_difference"].mean()
    ),
    "mean_noisy_difference_ci_low": confidence_interval(
        mean_noisy_delta
    )[0],
    "mean_noisy_difference_ci_high": confidence_interval(
        mean_noisy_delta
    )[1],
}


# --------------------------------------------------
# Save outputs
# --------------------------------------------------

condition_path = os.path.join(
    OUTPUT_DIR,
    "bootstrap_condition_results.csv",
)

overall_path = os.path.join(
    OUTPUT_DIR,
    "bootstrap_overall_results.csv",
)

results_df.to_csv(condition_path, index=False)

pd.DataFrame([overall]).to_csv(
    overall_path,
    index=False,
)

print("\n" + "=" * 65)
print("PAIRED BOOTSTRAP RESULTS")
print("=" * 65)

print("\nCondition-wise 95% confidence intervals:")
print(results_df.to_string(index=False))

print("\nOverall comparison:")
for key, value in overall.items():
    print(f"{key}: {value:.6f}")

print("\nSaved:")
print(condition_path)
print(overall_path)

print("\nBOOTSTRAP ANALYSIS COMPLETED.")
