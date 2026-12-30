"""
Optional utility: uniformly sample frames from videos into a split/class folder.
Face detection/cropping is intentionally not performed here. The paper follows
DeepFakeBench preprocessing; use a face detector/cropper for benchmark-faithful
preprocessing before training.
"""
import argparse, cv2
from pathlib import Path

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--frames-per-video", type=int, default=32)
    args = p.parse_args()
    src, dst = Path(args.video_dir), Path(args.output_dir)
    videos = [x for x in src.rglob("*") if x.suffix.lower() in VIDEO_EXTS]
    for video in videos:
        cap = cv2.VideoCapture(str(video))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n <= 0:
            cap.release(); continue
        indices = sorted(set(round(i * (n - 1) / max(args.frames_per_video - 1, 1))
                             for i in range(args.frames_per_video)))
        out = dst / video.stem
        out.mkdir(parents=True, exist_ok=True)
        for j, frame_idx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if ok:
                cv2.imwrite(str(out / f"frame_{j:04d}.jpg"), frame)
        cap.release()
    print(f"Extracted frames from {len(videos)} videos into {dst}")

if __name__ == "__main__":
    main()
