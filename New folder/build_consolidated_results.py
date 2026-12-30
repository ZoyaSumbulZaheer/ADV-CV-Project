
from pathlib import Path
import pandas as pd

# ============================================================
# CONSOLIDATED RESEARCH RESULTS BUILDER
# Reads existing FF++ and Celeb-DF CSV results.
# Does not train models or modify original experiment files.
# ============================================================

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "research_paper" / "consolidated_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SOURCES = {
    # ---------------- FF++ ----------------
    "ffpp_bootstrap_overall": (
        ROOT / "outputs_700_8frames_v2_cpnacr"
        / "frozen_bn_v1" / "validation_noise_multiseed"
        / "bootstrap_analysis" / "hierarchical_bootstrap_overall.csv",
        True,
    ),
    "ffpp_bootstrap_conditions": (
        ROOT / "outputs_700_8frames_v2_cpnacr"
        / "frozen_bn_v1" / "validation_noise_multiseed"
        / "bootstrap_analysis" / "hierarchical_bootstrap_conditions.csv",
        True,
    ),
    "ffpp_five_seed_metrics": (
        ROOT / "outputs_700_8frames_v2_cpnacr"
        / "frozen_bn_v1" / "validation_noise_multiseed"
        / "all_seeds_metrics.csv",
        True,
    ),
    "ffpp_five_seed_clean_summary": (
        ROOT / "outputs_700_8frames_v2_cpnacr"
        / "frozen_bn_v1" / "validation_noise_multiseed"
        / "five_seed_clean_summary.csv",
        True,
    ),
    "ffpp_five_seed_condition_summary": (
        ROOT / "outputs_700_8frames_v2_cpnacr"
        / "frozen_bn_v1" / "validation_noise_multiseed"
        / "five_seed_condition_summary.csv",
        True,
    ),
    "ffpp_five_seed_mean_noisy_summary": (
        ROOT / "outputs_700_8frames_v2_cpnacr"
        / "frozen_bn_v1" / "validation_noise_multiseed"
        / "five_seed_mean_noisy_summary.csv",
        True,
    ),
    "ffpp_four_model_test_metrics": (
        ROOT / "outputs_700_8frames_v2_cpnacr"
        / "corrected_v2" / "four_model_noise_test_evaluation"
        / "noise_test_metrics.csv",
        False,
    ),

    # ---------------- Celeb-DF ----------------
    "celebdf_bootstrap_overall": (
        ROOT / "outputs_celebdf_v2_external_test"
        / "freqdebias_vs_frozen_bn_cpnacr"
        / "bootstrap_analysis" / "celebdf_bootstrap_overall.csv",
        True,
    ),
    "celebdf_bootstrap_conditions": (
        ROOT / "outputs_celebdf_v2_external_test"
        / "freqdebias_vs_frozen_bn_cpnacr"
        / "bootstrap_analysis" / "celebdf_bootstrap_conditions.csv",
        True,
    ),
    "celebdf_zero_shot_metrics": (
        ROOT / "outputs_celebdf_v2_external_test"
        / "freqdebias_vs_frozen_bn_cpnacr"
        / "celebdf_zero_shot_metrics.csv",
        True,
    ),
    "celebdf_five_seed_noise_summary": (
        ROOT / "outputs_celebdf_v2_external_test"
        / "freqdebias_vs_frozen_bn_cpnacr"
        / "celebdf_five_seed_noise_summary.csv",
        True,
    ),
}

loaded = {}
manifest = []
errors = []

print("=" * 75)
print("CONSOLIDATED RESEARCH RESULTS BUILDER")
print("=" * 75)

# ------------------------------------------------------------
# 1. Read and preserve the original result tables
# ------------------------------------------------------------

for name, (path, required) in SOURCES.items():

    if not path.exists():
        status = "MISSING"

        manifest.append({
            "source_name": name,
            "source_path": str(path.relative_to(ROOT)),
            "status": status,
            "rows": None,
            "columns": None,
            "required": required,
        })

        message = f"{name}: missing file: {path}"

        if required:
            errors.append(message)
            print("[ERROR]", message)
        else:
            print("[WARNING]", message)

        continue

    try:
        df = pd.read_csv(path)

        if df.empty:
            raise ValueError("CSV contains no data rows.")

        loaded[name] = df

        # Preserve a separate copy of each source table.
        output_path = OUTPUT_DIR / f"{name}.csv"
        df.to_csv(
            output_path,
            index=False,
            encoding="utf-8-sig"
        )

        manifest.append({
            "source_name": name,
            "source_path": str(path.relative_to(ROOT)),
            "status": "LOADED",
            "rows": len(df),
            "columns": len(df.columns),
            "required": required,
        })

        print(
            f"[OK] {name}: "
            f"{len(df):,} rows, {len(df.columns)} columns"
        )

    except Exception as exc:
        message = f"{name}: {exc}"
        errors.append(message)
        print("[ERROR]", message)

# ------------------------------------------------------------
# 2. Combine overall bootstrap results
# ------------------------------------------------------------

overall_frames = []

for dataset, key in [
    ("FF++", "ffpp_bootstrap_overall"),
    ("Celeb-DF", "celebdf_bootstrap_overall"),
]:

    if key not in loaded:
        continue

    df = loaded[key].copy()
    df.insert(0, "dataset", dataset)
    df.insert(1, "source_table", key)
    overall_frames.append(df)

if overall_frames:
    combined = pd.concat(
        overall_frames,
        ignore_index=True,
        sort=False
    )

    combined.to_csv(
        OUTPUT_DIR / "combined_bootstrap_overall.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n[OK] Combined overall bootstrap table created.")

# ------------------------------------------------------------
# 3. Combine condition-wise bootstrap results
# ------------------------------------------------------------

condition_frames = []

for dataset, key in [
    ("FF++", "ffpp_bootstrap_conditions"),
    ("Celeb-DF", "celebdf_bootstrap_conditions"),
]:

    if key not in loaded:
        continue

    df = loaded[key].copy()
    df.insert(0, "dataset", dataset)
    df.insert(1, "source_table", key)
    condition_frames.append(df)

if condition_frames:
    combined = pd.concat(
        condition_frames,
        ignore_index=True,
        sort=False
    )

    combined.to_csv(
        OUTPUT_DIR / "combined_bootstrap_conditions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("[OK] Combined condition-wise bootstrap table created.")

# ------------------------------------------------------------
# 4. Save a source-file verification manifest
# ------------------------------------------------------------

manifest_df = pd.DataFrame(manifest)

manifest_df.to_csv(
    OUTPUT_DIR / "source_file_manifest.csv",
    index=False,
    encoding="utf-8-sig"
)

# ------------------------------------------------------------
# 5. Write a short README
# ------------------------------------------------------------

readme = """CONSOLIDATED EXPERIMENTAL RESULTS
=================================

This folder contains copies of the existing experimental CSV files
and combined statistical bootstrap tables.

Datasets:
1. FF++ validation
2. Celeb-DF external zero-shot evaluation

Important:
- Original experiment files were not modified.
- No model training was performed.
- Five noise seeds represent corruption realizations,
  not independent model-training runs.
- FF++ and Celeb-DF results must be interpreted separately.
- Confidence intervals are preserved from the original bootstrap files.
- Missing optional files are recorded in source_file_manifest.csv.

Main combined files:
- combined_bootstrap_overall.csv
- combined_bootstrap_conditions.csv
- source_file_manifest.csv

Individual source CSV files are also preserved in this folder.
"""

(OUTPUT_DIR / "README.txt").write_text(
    readme,
    encoding="utf-8"
)

# ------------------------------------------------------------
# 6. Final report
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("CONSOLIDATION SUMMARY")
print("=" * 75)

print("Output folder:", OUTPUT_DIR)
print("Successfully loaded:", len(loaded))
print("Total source files:", len(SOURCES))

print("\nGenerated files:")

for path in sorted(OUTPUT_DIR.iterdir()):
    if path.is_file():
        print(f"  {path.name:45s} {path.stat().st_size:>12,} bytes")

if errors:
    print("\nERRORS:")
    for error in errors:
        print(" -", error)

    print("\nPlease resolve the required-file errors before using the package.")
    raise SystemExit(1)

print("\nSUCCESS: Required results were consolidated.")
print("Review source_file_manifest.csv for file verification.")
print("=" * 75)
