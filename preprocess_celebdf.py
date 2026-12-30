
"""Extract and align eight face frames from the Celeb-DF v2 test manifest.

Uses the same 81-landmark alignment geometry as preprocess_faces.py.

Celeb-DF manifest labels:
    1 = real
    0 = fake

FreqDebias directory labels:
    real = 0
    fake = 1
"""

from pathlib import Path
import argparse

import cv2
import dlib
import numpy as np
import pandas as pd
from tqdm import tqdm


LANDMARK_IDS = [37, 44, 30, 49, 55]

BASE = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041]
], dtype=np.float32)


def align_face(frame, shape, size=256, scale=1.3):
    """Reproduce the original FFPP five-landmark alignment."""

    pts = np.array(
        [
            [shape.part(i).x, shape.part(i).y]
            for i in LANDMARK_IDS
        ],
        dtype=np.float32
    )

    dst = (BASE - 56.0) * scale + 128.0

    matrix, _ = cv2.estimateAffinePartial2D(
        pts,
        dst,
        method=cv2.LMEDS
    )

    if matrix is None:
        return None

    return cv2.warpAffine(
        frame,
        matrix,
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )


def main():

    parser = argparse.ArgumentParser(
        description="Preprocess the Celeb-DF v2 external test set."
    )

    parser.add_argument(
        "--manifest",
        default="data/celebdf_v2_external_test_manifest.csv"
    )

    parser.add_argument(
        "--video-root",
        default="Celeb-DF-v2Celeb-DF-v2"
    )

    parser.add_argument(
        "--predictor",
        default="models/shape_predictor_81_face_landmarks.dat"
    )

    parser.add_argument(
        "--output",
        default="data/celebdf_processed_8frames"
    )

    parser.add_argument(
        "--frames",
        type=int,
        default=8
    )

    parser.add_argument(
        "--search-radius",
        type=int,
        default=10
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    video_root = Path(args.video_root)
    predictor_path = Path(args.predictor)
    output = Path(args.output)

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}"
        )

    if not video_root.is_dir():
        raise NotADirectoryError(
            f"Celeb-DF video root not found: {video_root}"
        )

    if not predictor_path.is_file():
        raise FileNotFoundError(
            f"Landmark predictor not found: {predictor_path}"
        )

    if args.frames < 1:
        raise ValueError("--frames must be at least 1")

    if args.search_radius < 0:
        raise ValueError("--search-radius cannot be negative")

    df = pd.read_csv(manifest_path)

    required = {
        "video_id",
        "video_path",
        "relative_path",
        "label",
        "class_name",
        "Category"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Manifest is missing columns: {sorted(missing)}"
        )

    if df.empty:
        raise RuntimeError("Manifest contains no videos.")

    if df["relative_path"].duplicated().any():
        raise ValueError(
            "Manifest contains duplicate relative video paths."
        )

    if not set(pd.to_numeric(df["label"]).astype(int)).issubset({0, 1}):
        raise ValueError("Manifest labels must be 0 or 1.")

    # Validate and explicitly convert the source labels.
    for _, row in df.iterrows():

        source_label = int(row["label"])
        expected_class = "real" if source_label == 1 else "fake"

        if str(row["class_name"]).lower() != expected_class:
            raise ValueError(
                f"Label mismatch for {row['relative_path']}: "
                f"label={source_label}, "
                f"class_name={row['class_name']}"
            )

    if args.limit > 0:
        df = df.head(args.limit).copy()

    progress_path = output / "preprocessing_progress.csv"

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    # Resume only videos previously recorded as successful.
    records = {}

    if args.resume and progress_path.exists():

        old = pd.read_csv(progress_path)

        for record in old.to_dict("records"):
            records[str(record["relative_path"])] = record

    completed = {
        relative_path
        for relative_path, record in records.items()
        if record.get("status") == "success"
        and int(record.get("saved_frames", 0)) == args.frames
    }

    print("=" * 65)
    print("CELEB-DF V2 FACE PREPROCESSING")
    print("=" * 65)

    print("Manifest:", manifest_path.resolve())
    print("Video root:", video_root.resolve())
    print("Output:", output.resolve())
    print("Predictor:", predictor_path.resolve())
    print("Videos selected:", len(df))
    print("Frames per video:", args.frames)
    print("Search radius:", args.search_radius)
    print("Previously completed videos:", len(completed))

    print("\nLabel convention:")
    print("Celeb-DF 1 -> real directory -> model label 0")
    print("Celeb-DF 0 -> fake directory -> model label 1")

    detector = dlib.get_frontal_face_detector()

    predictor = dlib.shape_predictor(
        str(predictor_path)
    )

    for _, row in tqdm(
        df.iterrows(),
        total=len(df),
        desc="Processing Celeb-DF videos"
    ):

        relative_path = str(row["relative_path"])

        if relative_path in completed:
            continue

        video_path = Path(str(row["video_path"]))

        if not video_path.is_file():
            video_path = video_root / relative_path

        source_label = int(row["label"])

        class_name = (
            "real" if source_label == 1 else "fake"
        )

        category = str(row["Category"])
        video_id = str(row["video_id"])

        destination = (
            output
            / "test"
            / class_name
            / category
            / video_id
        )

        destination.mkdir(
            parents=True,
            exist_ok=True
        )

        # Remove old partial frames before retrying an incomplete video.
        for old_frame in destination.glob("frame_*.jpg"):
            old_frame.unlink()

        if not video_path.is_file():

            records[relative_path] = {
                "relative_path": relative_path,
                "video_path": str(video_path),
                "video_id": video_id,
                "category": category,
                "source_label": source_label,
                "model_label": 0 if class_name == "real" else 1,
                "class_name": class_name,
                "status": "missing_video",
                "saved_frames": 0,
                "expected_frames": args.frames,
                "output_dir": str(destination)
            }

            pd.DataFrame(records.values()).to_csv(
                progress_path,
                index=False
            )

            continue

        capture = cv2.VideoCapture(str(video_path))

        if not capture.isOpened():

            capture.release()

            records[relative_path] = {
                "relative_path": relative_path,
                "video_path": str(video_path),
                "video_id": video_id,
                "category": category,
                "source_label": source_label,
                "model_label": 0 if class_name == "real" else 1,
                "class_name": class_name,
                "status": "video_open_failed",
                "saved_frames": 0,
                "expected_frames": args.frames,
                "output_dir": str(destination)
            }

            pd.DataFrame(records.values()).to_csv(
                progress_path,
                index=False
            )

            continue

        total_frames = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total_frames < args.frames:

            capture.release()

            records[relative_path] = {
                "relative_path": relative_path,
                "video_path": str(video_path),
                "video_id": video_id,
                "category": category,
                "source_label": source_label,
                "model_label": 0 if class_name == "real" else 1,
                "class_name": class_name,
                "status": "too_few_frames",
                "saved_frames": 0,
                "expected_frames": args.frames,
                "total_video_frames": total_frames,
                "output_dir": str(destination)
            }

            pd.DataFrame(records.values()).to_csv(
                progress_path,
                index=False
            )

            continue

        targets = np.linspace(
            0,
            total_frames - 1,
            args.frames
        ).round().astype(int)

        saved = 0
        used = set()

        for slot, target in enumerate(targets):

            start = max(
                0,
                target - args.search_radius
            )

            end = min(
                total_frames,
                target + args.search_radius + 1
            )

            candidates = sorted(
                range(start, end),
                key=lambda index: abs(index - target)
            )

            aligned = None
            chosen = None

            for index in candidates:

                if index in used:
                    continue

                capture.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    int(index)
                )

                ok, frame = capture.read()

                if not ok:
                    continue

                gray = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2GRAY
                )

                faces = detector(gray, 1)

                if not faces:
                    continue

                face = max(
                    faces,
                    key=lambda f: f.width() * f.height()
                )

                try:

                    shape = predictor(
                        gray,
                        face
                    )

                    aligned = align_face(
                        frame,
                        shape
                    )

                except Exception:
                    aligned = None

                if aligned is not None:
                    chosen = index
                    break

            if aligned is None:
                continue

            frame_path = (
                destination
                / f"frame_{slot:02d}.jpg"
            )

            if cv2.imwrite(
                str(frame_path),
                aligned
            ):

                saved += 1
                used.add(chosen)

        capture.release()

        status = (
            "success"
            if saved == args.frames
            else "incomplete"
        )

        records[relative_path] = {
            "relative_path": relative_path,
            "video_path": str(video_path),
            "video_id": video_id,
            "category": category,
            "source_label": source_label,
            "model_label": 0 if class_name == "real" else 1,
            "class_name": class_name,
            "status": status,
            "saved_frames": saved,
            "expected_frames": args.frames,
            "total_video_frames": total_frames,
            "output_dir": str(destination)
        }

        # Persist progress after every video.
        pd.DataFrame(records.values()).to_csv(
            progress_path,
            index=False
        )

    summary = pd.DataFrame(records.values())

    print("\n" + "=" * 65)
    print("CELEB-DF PREPROCESSING SUMMARY")
    print("=" * 65)

    print("Videos recorded:", len(summary))

    if not summary.empty:

        print("\nStatus counts:")
        print(
            summary["status"]
            .value_counts(dropna=False)
            .to_string()
        )

        print(
            "\nTotal saved frames:",
            int(summary["saved_frames"].sum())
        )

        successful = summary[
            summary["status"] == "success"
        ]

        print(
            "Fully successful videos:",
            len(successful)
        )

        print(
            "Expected frames for successful videos:",
            len(successful) * args.frames
        )

    print("\nProgress file:", progress_path.resolve())
    print("Output directory:", output.resolve())


if __name__ == "__main__":
    main()
