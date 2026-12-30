# FreqDebias on Windows 11 (offline after setup)

This is a Windows-oriented, paper-guided pipeline based on the supplied FreqDebias ZIP. It adds Kaggle download, split generation, Dlib face alignment, offline ImageNet-weight loading, and Windows-friendly defaults.

## Important reproducibility notes

- The supplied main paper delegates preprocessing to DeepFakeBench. This project uses the tested Dlib 81-landmark / five-point alignment workflow (indices 37, 44, 30, 49, 55) and 256x256 output. Treat this as a documented preprocessing implementation, not proof of bit-for-bit equivalence to the authors' preprocessing.
- The supplied implementation README itself describes a paper-guided reimplementation; some details (frequency sector partitions, alignment block widths and other constants) are configurable choices because the main paper does not specify them fully.
- Your existing protocol is 80/20 train/validation. Therefore evaluation on `val` is held-out validation evaluation, not an independent third test set. Do not call it an independent test result. If your supervisor requires a separate test set, create a new 70/15/15 split before preprocessing and keep it fixed for all models.
- The FF++ C23 Kaggle dataset is not redistributed here. You must have permission to access/use it and provide Kaggle credentials for the initial download.

## A. Install on Windows 11

1. Install Python 3.10 or 3.11 (64-bit).
2. Install the NVIDIA driver appropriate for your exact GPU.
3. Open PowerShell in this project folder.
4. Create and activate an environment:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

5. Install a CUDA-enabled PyTorch build using the current official PyTorch selector for your driver/Python combination. Verify it with:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

6. Install the remaining packages:

```powershell
pip install -r requirements.txt
```

**Dlib note:** On Windows, `pip install dlib` may require CMake and Visual Studio C++ Build Tools. If installation fails, install the required build tools or use a compatible prebuilt wheel matching your Python version. Do not use a random wheel from an unknown source.

## B. Download data (internet required once)

Configure the Kaggle API token (`kaggle.json`) in `%USERPROFILE%\.kaggle\kaggle.json`, then run:

```powershell
python download_dataset.py
```

The script downloads `xdxd003/ff-c23` and extracts it under `data/raw/extracted`. If you already have the ZIP or extracted dataset, copy it into that location and skip downloading.

Check the exact paths of the extracted metadata and videos. If the metadata is elsewhere, pass explicit paths to `make_split.py` and `preprocess_faces.py`.

## C. Prepare the pretrained ResNet-34 weights (internet required once)

```powershell
python download_imagenet_weights.py
```

This stores the ImageNet ResNet-34 weights in `weights/resnet34_imagenet1k_v1.pth`. Once this file and all Python packages are installed, training can run offline.

Copy your Dlib file `shape_predictor_81_face_landmarks.dat` to:

```text
models/shape_predictor_81_face_landmarks.dat
```

## D. Create the video-level split

Example (change paths to match your extraction):

```powershell
python make_split.py --metadata "data/raw/extracted/FaceForensics++_C23/FaceForensics++_C23/FaceForensics++_C23/csv/FF++_Metadata_Shuffled.csv" --video-root "data/raw/extracted/FaceForensics++_C23/FaceForensics++_C23/FaceForensics++_C23" --output data/FFPP_train_val_split.csv
```

The split is deterministic (`seed=42`) and uses `StratifiedGroupKFold`. Numeric source IDs are grouped for manipulation filenames; descriptive DeepFakeDetection filenames are assigned video-level groups. This does not guarantee identity-disjointness for DeepFakeDetection.

If you already have your verified `FFPP_C23_train_validation_split.csv`, copy it to `data/FFPP_train_val_split.csv` and skip split creation. Ensure its `Split` values are `train` and `val` (or `validation`); the preprocessing script accepts both.

## E. Optional: make the recommended 1,400-video subset

If you want the smaller workload discussed in our conversation (400 original + 1,000 fake, distributed across all six fake categories), run this after creating or copying the full split:

```powershell
python make_subset.py --input data/FFPP_train_val_split.csv --output data/FFPP_1400_train_val_split.csv
```

Then use `data/FFPP_1400_train_val_split.csv` as `--split-csv` in the preprocessing commands below. This samples within the already assigned train/validation partitions, so it does not move videos between splits.

## E. Preprocess videos into aligned faces

First run a small pilot of 20 videos:

```powershell
python preprocess_faces.py --split-csv data/FFPP_train_val_split.csv --video-root "PATH_TO_EXTRACTED_VIDEO_ROOT" --predictor models/shape_predictor_81_face_landmarks.dat --output data/processed --limit 20
```

Inspect several images. If alignment is correct, run the complete dataset:

```powershell
python preprocess_faces.py --split-csv data/FFPP_train_val_split.csv --video-root "PATH_TO_EXTRACTED_VIDEO_ROOT" --predictor models/shape_predictor_81_face_landmarks.dat --output data/processed --resume
```

The output is arranged as `data/processed/train/real/...`, `train/fake/...`, `val/real/...`, and `val/fake/...`. Progress is saved to `data/processed/preprocessing_progress.csv`. Only videos marked `success` are skipped when `--resume` is used; incomplete videos are retried.

## F. Train baseline

Start with a short smoke test by temporarily setting `baseline.epochs: 1` in `configs/default.yaml`:

```powershell
python train.py --config configs/default.yaml --stage baseline
```

After confirming the pipeline works, restore 30 epochs (paper setting) and run again. The best checkpoint is `outputs/baseline/best.pt`.

## G. Train FreqDebias

Start with 1 epoch as a smoke test, then restore 50 epochs for the paper-stated schedule:

```powershell
python train.py --config configs/default.yaml --stage freqdebias --baseline-checkpoint outputs/baseline/best.pt
```

The best checkpoint is `outputs/freqdebias/best.pt`.

## H. Evaluate on held-out validation data

Your current manifest has train/validation only. Evaluate on `val`:

```powershell
python evaluate.py --config configs/default.yaml --checkpoint outputs/baseline/best.pt --split val
python evaluate.py --config configs/default.yaml --checkpoint outputs/freqdebias/best.pt --split val
```

Metrics are frame-level AUC, EER, confusion matrix and classification report. Frames from one video are correlated, so also aggregate predictions by video before making video-level claims. This supplied evaluation script is frame-level.

## RTX 8 GB suggestions

- Start with `batch_size: 4` and `num_workers: 0` on Windows.
- Keep `max_synthetic_per_batch: 4` initially; Fo-Mixup performs multiple candidate forwards and can be compute-intensive.
- If CUDA out-of-memory occurs, reduce batch size to 2 and synthetic count to 2.
- If stable and VRAM permits, try batch size 8.
- Keep the computer plugged in, use a high-performance power mode, and save outputs/checkpoints on a drive with ample free space.

## Offline checklist

Before disconnecting, ensure you have: dataset and metadata, this project, Python environment/packages, Dlib predictor, and `weights/resnet34_imagenet1k_v1.pth`. Training and evaluation do not need internet after those are ready.
