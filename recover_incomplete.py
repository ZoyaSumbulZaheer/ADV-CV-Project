
"""Recover missing aligned face frames for selected FF++ videos.

Preserves existing frame files and recovers only missing frame slots.
"""

from pathlib import Path
import shutil

import cv2
import dlib
import numpy as np
import pandas as pd
from tqdm import tqdm


LANDMARK_IDS = [37, 44, 30, 49, 55]

BASE = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 92.2041],
    [41.5493, 92.3655],
    [70.7299, 92.2041]
], dtype=np.float32)

# Keep the same landmark target geometry as the original preprocessing.
BASE = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041]
], dtype=np.float32)


def align_face(frame, shape, size=256, scale=1.3):
    points = np.array(
        [[shape.part(i).x, shape.part(i).y] for i in LANDMARK_IDS],
        dtype=np.float32
    )

    destination = (BASE - 56.0) * scale + 128.0

    matrix, _ = cv2.estimateAffinePartial2D(
        points,
        destination,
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


def resolve_video(root, relative_path):
    path = Path(relative_path)

    for candidate in (root / path, root / path.name, path):
        if candidate.is_file():
            return candidate

    matches = list(root.rglob(path.name))
    return matches[0] if matches else None


def main():
    split_csv = Path("data/retry_two_videos.csv")
    video_root = Path(
        "data/raw/extracted/FaceForensics++_C23"
    )
    output_root = Path("data/processed_700_8frames_v2")
    predictor_path = Path(
        "models/shape_predictor_81_face_landmarks.dat"
    )

    progress_path = output_root / "preprocessing_progress.csv"
    backup_path = (
        output_root / "preprocessing_progress_before_recovery.csv"
    )
    index_path = output_root / "recovery_frame_indices.csv"

    expected_frames = 8

    for required_path in (
        split_csv,
        video_root,
        predictor_path,
        progress_path
    ):
        if not required_path.exists():
            raise FileNotFoundError(
                f"Required path not found: {required_path}"
            )

    retry_df = pd.read_csv(split_csv)

    required_columns = {"File Path", "Label", "Split"}
    if not required_columns.issubset(retry_df.columns):
        raise ValueError(
            f"Retry CSV must contain: {required_columns}"
        )

    if len(retry_df) != 2:
        raise ValueError(
            f"Expected exactly 2 retry videos, found {len(retry_df)}"
        )

    # Keep an untouched backup of the progress file.
    if not backup_path.exists():
        shutil.copy2(progress_path, backup_path)

    progress_df = pd.read_csv(progress_path)
    records = {
        str(row["File Path"]): row
        for row in progress_df.to_dict("records")
    }

    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(predictor_path))

    recovery_records = []

    if index_path.exists():
        old_indices = pd.read_csv(index_path)
        recovery_records = old_indices.to_dict("records")

    print("Starting recovery for two incomplete videos.")
    print("Existing frames will NOT be overwritten.")

    for _, row in retry_df.iterrows():
        relative_path = str(row["File Path"])
        label = int(row["Label"])

        split = str(row["Split"]).lower()
        if split in {"validation", "valid"}:
            split = "val"

        if split not in {"train", "val", "test"}:
            raise ValueError(
                f"Unexpected split for {relative_path}: {split}"
            )

        category = str(
            row.get("Category", Path(relative_path).parts[0])
        )
        class_name = "real" if label == 0 else "fake"
        video_id = Path(relative_path).stem

        destination = (
            output_root / split / class_name / category / video_id
        )
        destination.mkdir(parents=True, exist_ok=True)

        # Identify slots already saved. Never overwrite these.
        existing_slots = set()
        for slot in range(expected_frames):
            frame_path = destination / f"frame_{slot:02d}.jpg"
            if frame_path.is_file() and frame_path.stat().st_size > 0:
                existing_slots.add(slot)

        missing_slots = [
            slot for slot in range(expected_frames)
            if slot not in existing_slots
        ]

        print(f"\nVideo: {relative_path}")
        print("Existing frame slots:", sorted(existing_slots))
        print("Missing frame slots:", missing_slots)

        if not missing_slots:
            print("All eight frame files already exist.")
            continue

        video_path = resolve_video(video_root, relative_path)
        if video_path is None:
            raise FileNotFoundError(
                f"Cannot locate source video: {relative_path}"
            )

        capture = cv2.VideoCapture(str(video_path))
        total_frames = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total_frames < expected_frames:
            capture.release()
            raise RuntimeError(
                f"Video has only {total_frames} frames: {relative_path}"
            )

        targets = np.linspace(
            0,
            total_frames - 1,
            expected_frames
        ).round().astype(int)

        # Exclude regions around existing slots. Their actual selected
        # frame indices were not recorded by the original script.
        excluded_regions = [
            int(targets[slot]) for slot in existing_slots
        ]

        aligned_candidates = []

        # Scan the entire video. Keep only successfully aligned faces.
        for frame_index in tqdm(
            range(total_frames),
            desc=f"Scanning {video_id}"
        ):
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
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
                key=lambda item: item.width() * item.height()
            )

            try:
                shape = predictor(gray, face)
                aligned = align_face(frame, shape)
            except Exception:
                aligned = None

            if aligned is not None:
                aligned_candidates.append(
                    (frame_index, aligned)
                )

        capture.release()

        print(
            "Successfully aligned candidate frames:",
            len(aligned_candidates)
        )

        if not aligned_candidates:
            print("No aligned candidates found; video remains incomplete.")
            continue

        # Do not use candidates close to already-existing slot targets.
        available_candidates = [
            candidate
            for candidate in aligned_candidates
            if all(
                abs(candidate[0] - target) > 10
                for target in excluded_regions
            )
        ]

        used_indices = set()
        saved_now = 0

        # Fill missing slots with the nearest available aligned frame
        # to each slot's original target position.
        for slot in missing_slots:
            target = int(targets[slot])

            choices = [
                item for item in available_candidates
                if item[0] not in used_indices
            ]

            if not choices:
                print(
                    f"No unused candidate remains for slot {slot}."
                )
                continue

            chosen_index, aligned_image = min(
                choices,
                key=lambda item: abs(item[0] - target)
            )

            frame_path = destination / f"frame_{slot:02d}.jpg"

            if frame_path.exists():
                print(
                    f"Slot {slot} appeared during recovery; "
                    "preserving existing file."
                )
                continue

            success = cv2.imwrite(
                str(frame_path),
                aligned_image
            )

            if not success:
                print(f"Could not save slot {slot}.")
                continue

            used_indices.add(chosen_index)
            saved_now += 1

            recovery_records.append({
                "File Path": relative_path,
                "frame_slot": slot,
                "original_frame_index": chosen_index,
                "original_target_index": target,
                "total_video_frames": total_frames
            })

            print(
                f"Recovered slot {slot:02d} "
                f"using original video frame {chosen_index}."
            )

        # Save recovery frame-index records.
        pd.DataFrame(recovery_records).to_csv(
            index_path,
            index=False
        )

        # Update the original progress record for this video only.
        saved_files = [
            destination / f"frame_{slot:02d}.jpg"
            for slot in range(expected_frames)
        ]

        total_saved = sum(
            path.is_file() and path.stat().st_size > 0
            for path in saved_files
        )

        previous = records.get(relative_path, {})

        records[relative_path] = {
            **previous,
            "File Path": relative_path,
            "status": (
                "success"
                if total_saved == expected_frames
                else "incomplete"
            ),
            "saved_frames": int(total_saved),
            "expected_frames": expected_frames,
            "output_dir": str(destination)
        }

        pd.DataFrame(records.values()).to_csv(
            progress_path,
            index=False
        )

        print(
            f"Recovery saved this run: {saved_now}; "
            f"total existing frames: {total_saved}/8"
        )

    print("\n========== RECOVERY SUMMARY ==========")

    for _, row in retry_df.iterrows():
        relative_path = str(row["File Path"])
        record = records.get(relative_path, {})
        print(
            relative_path,
            "->",
            record.get("status", "not updated"),
            record.get("saved_frames", 0),
            "/ 8 frames"
        )

    print("Progress file:", progress_path.resolve())
    print("Backup file:", backup_path.resolve())
    print("Frame-index log:", index_path.resolve())


if __name__ == "__main__":
    main()
