# Full 7,000-video FF++ C23 run (Windows 11)

This guide is for the **complete 7,000-video dataset**. Do not run `make_subset.py`; it is included only as an optional utility and is not part of this full-data protocol.

## Dataset protocol

- Expected manifest rows: 7,000.
- Labels in the supplied metadata: `0=REAL`, `1=FAKE`.
- Existing fixed split: 5,600 train / 1,400 validation (80/20), seed 42.
- Preserve the user's existing `FFPP_C23_train_validation_split.csv`; do not regenerate it unless explicitly required.
- The manifest has no independent test partition. Metrics produced on `val` are validation results, not independent test-set results.
- Preprocessing target: 32 aligned 256x256 frames/video. Some videos may remain incomplete if no face can be detected in a target or nearby frame; inspect the progress CSV and report the actual number of usable videos/frames.

## 1. Download and extract (only if not already present)

Create a Kaggle API token at Kaggle account settings and place `kaggle.json` at `%USERPROFILE%\.kaggle\kaggle.json`. Then:

```powershell
python -m pip install kaggle
python download_dataset.py
```

If the complete ZIP has already been downloaded and extracted from Colab, **copy the extracted dataset to the local PC** and skip this download. Do not download it again unnecessarily.

## 2. Place the existing files

Use this project layout:

```text
FreqDebias_Windows_Offline/
  data/
    raw/extracted/FaceForensics++_C23/FaceForensics++_C23/FaceForensics++_C23/
      csv/FF++_Metadata_Shuffled.csv
      original/ ...
      DeepFakeDetection/ ...
      Deepfakes/ ...
      Face2Face/ ...
      FaceShifter/ ...
      FaceSwap/ ...
      NeuralTextures/ ...
    FFPP_train_val_split.csv
  models/shape_predictor_81_face_landmarks.dat
  weights/resnet34_imagenet1k_v1.pth
```

Copy the already verified 7,000-row split CSV into `data/FFPP_train_val_split.csv`. Copy the Dlib 81-landmark predictor into `models/`. The ResNet-34 ImageNet weights are downloaded in the next step.

## 3. Validate all 7,000 paths

Run from the project root (replace the paths if your folders differ):

```powershell
python validate_manifest.py `
  --metadata "data/raw/extracted/FaceForensics++_C23/FaceForensics++_C23/FaceForensics++_C23/csv/FF++_Metadata_Shuffled.csv" `
  --split-csv "data/FFPP_train_val_split.csv" `
  --video-root "data/raw/extracted/FaceForensics++_C23/FaceForensics++_C23/FaceForensics++_C23"
```

Do not proceed until all paths resolve. If the original split file contains `validation` rather than `val`, the preprocessing script maps it to the `val` output folder.

## 4. Install environment and model weights (internet required once)

Use Python 3.10 or 3.11 (64-bit). Install the NVIDIA driver first. Create a virtual environment and install a CUDA-enabled PyTorch wheel that matches the installed NVIDIA driver using the official PyTorch installation selector. Then install the other dependencies:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Install the CUDA-enabled PyTorch/torchvision pair from the official PyTorch selector.
pip install -r requirements.txt
python download_imagenet_weights.py
```

Check CUDA:

```powershell
python -c "import torch; print(torch.__version__); print('CUDA:',torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

On Windows, Dlib installation may require CMake and Visual Studio C++ Build Tools, or a trusted wheel matching your Python version. Do not download untrusted binary wheels.

## 5. Preprocess all 7,000 videos

First run a 20-video pilot and inspect images:

```powershell
python preprocess_faces.py --split-csv data/FFPP_train_val_split.csv --video-root "data/raw/extracted/FaceForensics++_C23/FaceForensics++_C23/FaceForensics++_C23" --predictor models/shape_predictor_81_face_landmarks.dat --output data/processed --limit 20
```

If the alignment is correct, process the entire manifest and allow resumption:

```powershell
python preprocess_faces.py --split-csv data/FFPP_train_val_split.csv --video-root "data/raw/extracted/FaceForensics++_C23/FaceForensics++_C23/FaceForensics++_C23" --predictor models/shape_predictor_81_face_landmarks.dat --output data/processed --resume
```

Output folders are `data/processed/train/real`, `train/fake`, `val/real`, and `val/fake`, with category/video subfolders. Progress is written to `data/processed/preprocessing_progress.csv`. Resume skips only videos marked `success`; incomplete videos are retried. Do not delete the progress CSV if you want resume behavior.

For 7,000 videos, the measured Colab pilot rate was about 39 seconds/video; local speed will differ substantially. Ensure several hundred GB of free disk space is not necessary by default, but reserve ample space for 224,000 JPEG frames, model checkpoints, and the source videos; check actual disk usage after the 20-video pilot before launching the full run.

## 6. Train the ResNet-34 baseline

The supplied paper setup uses 30 epochs, batch size 32, and pretrained ResNet-34. On an 8 GB RTX card, begin with the provided batch size 4; increase only if memory allows. The reduced batch size is a hardware adaptation and should be reported.

```powershell
python train.py --config configs/default.yaml --stage baseline
```

Checkpoint: `outputs/baseline/best.pt`.

## 7. Train FreqDebias

```powershell
python train.py --config configs/default.yaml --stage freqdebias --baseline-checkpoint outputs/baseline/best.pt
```

Checkpoint: `outputs/freqdebias/best.pt`.

## 8. Evaluate

Because the fixed manifest contains train and validation only, evaluate on validation:

```powershell
python evaluate.py --config configs/default.yaml --checkpoint outputs/baseline/best.pt --split val
python evaluate.py --config configs/default.yaml --checkpoint outputs/freqdebias/best.pt --split val
```

The current evaluator reports frame-level metrics. For a rigorous video-level result, aggregate the 32 frame probabilities for each source video (e.g. mean probability) and report video-level AUC, accuracy, precision, recall, F1 and confusion matrix. Do not describe validation metrics as independent test performance.

## Reproducibility caveat

This project adapts the uploaded PyTorch implementation and the tested Dlib five-point alignment workflow. The paper states that preprocessing follows DeepFakeBench, but the 81-point predictor and exact alignment template are not explicitly specified in the main paper. The uploaded implementation also leaves some implementation choices under-specified. Describe this as a paper-guided implementation/adaptation, not a bit-for-bit official reproduction. Record the exact code version, package versions, split manifest, and all preprocessing failures.
