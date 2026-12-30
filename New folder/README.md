# FreqDebias — PyTorch research implementation

This project implements the main method described in:

**Kashiani et al., “FreqDebias: Towards Generalizable Deepfake Detection via
Consistency-Driven Frequency Debiasing,” CVPR 2025.**

It includes:
- ImageNet-pretrained ResNet-34 backbone
- Fourier amplitude/phase decomposition and Fo-Mixup
- frequency-sector clustering with K-means and OHEM mask selection
- entropy-based confidence sampling
- attention/CAM consistency (Jensen–Shannon divergence)
- hyperspherical vMF classification and distribution matching
- baseline pretraining, full training, checkpointing, and frame-level AUC/EER

## Important reproduction note

The supplied paper is the 11-page main CVPR paper, not its supplementary
material or the authors' source repository. Some implementation choices needed
for executable code are not numerically specified in the paper (for example,
the exact radial/angular partition resolution, the constants `r` and `theta`,
the detailed alignment-block widths, and some preprocessing details delegated
to DeepFakeBench). This implementation makes those choices explicit and
configurable in `configs/default.yaml`. It is therefore a **paper-guided
reimplementation**, not a claim of bit-for-bit reproduction of the authors'
private implementation or exact reported scores.

The paper's stated main settings are used where available:
- input size: 256 × 256
- ResNet-34 initialized with ImageNet weights
- baseline pretraining: 30 epochs, batch size 32
- FreqDebias training: 50 epochs, batch size 32, initial LR 1e-4
- tau=4, eta=0.5, delta=0.1, mu=1, rho=0.1
- Fo-Mixup k=8 clusters, t=3 hard clusters
- confidence sampling lambda=0.5
- mix coefficient xi sampled uniformly from [0, 1]

## 1. Dataset layout

This code expects **already extracted and face-cropped frames**. Use the
FaceForensics++ (HQ) videos and split by original video identity BEFORE
extracting frames. Never place frames from the same source video in both
training and validation/test sets.

Example:

```
data/ffpp/
  train/
    real/
      video_0001/frame_000001.jpg
    fake/
      Deepfakes/video_0001/frame_000001.jpg
      Face2Face/video_0002/frame_000001.jpg
      FaceSwap/video_0003/frame_000001.jpg
      NeuralTextures/video_0004/frame_000001.jpg
  val/
    real/
    fake/
  test/
    real/
    fake/
```

The loader recursively reads images under `real` as label 0 and `fake` as
label 1. It supports the nested manipulation folders shown above.

For the paper's main FF++ setup, use HQ compression and sample 32 frames per
video. The paper refers to DeepFakeBench for preprocessing. This repository
does not redistribute FF++ data, face detector weights, or video files.

## 2. Install

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## 3. Configure

Edit `configs/default.yaml`. Set `data_root`, batch size, worker count, and
the Fo-Mixup sector settings if you have the authors' supplementary details.

## 4. Run

Baseline pretraining (30 epochs by default):

```bash
python train.py --config configs/default.yaml --stage baseline
```

Full FreqDebias training (loads the baseline checkpoint and trains 50 epochs):

```bash
python train.py --config configs/default.yaml --stage freqdebias \
  --baseline-checkpoint outputs/baseline/best.pt
```

Evaluate a checkpoint:

```bash
python evaluate.py --config configs/default.yaml \
  --checkpoint outputs/freqdebias/best.pt --split test
```

For cross-domain evaluation, point `data_root` to a dataset with the same
`test/real` and `test/fake` layout, or set `--data-root` on evaluation.

## 5. Notes on the implementation

- Labels: real=0, fake=1.
- Fo-Mixup is applied to forgery samples. Real samples receive standard
  image augmentation, consistent with the paper.
- Fo-Mixup uses per-channel FFT; the original phase is retained while the
  amplitude spectrum is modified.
- Frequency sectors are represented in centered Fourier coordinates, clustered
  by their mean log-amplitude. OHEM selects the `t` masks that produce the
  largest classification losses, then one is sampled randomly.
- Confidence sampling keeps the lowest-entropy fraction of generated samples.
- The local branch computes class activation maps from the final ResNet feature
  map and classifier weights; CAM distributions are matched using JSD.
- The global branch uses a two-component vMF classifier on normalized
  concatenated multi-stage features. The distribution matching loss uses a
  symmetric vMF KL approximation implemented from the vMF log-normalizer and
  mean resultant length.
- Auxiliary heads are only used during training; inference returns the binary
  classifier logits.

## 6. What you should report

Do not claim the paper's published numbers unless you reproduce the exact
dataset protocol and preprocessing. Report your own:
- frame-level ROC-AUC and EER
- confusion matrix and classification report
- train/validation loss curves
- baseline vs FreqDebias comparison
- cross-domain results on CDFv1, CDFv2, DFD, DFDCP, and/or DFDC if available

The paper reports frame-level AUC for its main cross-domain table and also
reports video-level metrics in separate experiments. This code evaluates
frame-level metrics; video-level aggregation can be added by grouping frames
by video identifier.

## 7. Ethical / practical caution

This is a research detector, not a forensic certification system. Performance
can vary substantially with face cropping, compression, identities, video
splits, and unseen manipulation methods.
