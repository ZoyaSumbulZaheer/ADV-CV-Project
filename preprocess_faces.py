"""Extract and align face frames from FF++ videos."""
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
    pts = np.array(
        [[shape.part(i).x, shape.part(i).y] for i in LANDMARK_IDS],
        dtype=np.float32
    )
    dst = (BASE - 56.0) * scale + 128.0
    matrix, _ = cv2.estimateAffinePartial2D(
        pts, dst, method=cv2.LMEDS
    )
    if matrix is None:
        return None

    return cv2.warpAffine(
        frame, matrix, (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )


def resolve_video(root, rel):
    path = Path(rel)
    for candidate in (root / path, root / path.name, path):
        if candidate.is_file():
            return candidate

    found = list(root.rglob(path.name))
    return found[0] if found else None


parser = argparse.ArgumentParser()
parser.add_argument('--split-csv', default='data/FFPP_train_val_split.csv')
parser.add_argument('--video-root', required=True)
parser.add_argument('--predictor', default='models/shape_predictor_81_face_landmarks.dat')
parser.add_argument('--output', default='data/processed')
parser.add_argument('--frames', type=int, default=32)
parser.add_argument('--limit', type=int, default=0)
parser.add_argument('--resume', action='store_true')
args = parser.parse_args()

root = Path(args.video_root)
output = Path(args.output)
predictor_path = Path(args.predictor)

if not predictor_path.is_file():
    raise FileNotFoundError(f'Predictor missing: {predictor_path}')

if not root.is_dir():
    raise NotADirectoryError(f'Video root missing: {root}')

if args.frames < 1:
    raise ValueError('--frames must be at least 1')

df = pd.read_csv(args.split_csv)

if args.limit > 0:
    df = df.head(args.limit).copy()

required = {'File Path', 'Label', 'Split'}
if not required.issubset(df.columns):
    raise ValueError(f'Missing columns: {required - set(df.columns)}')

progress_path = output / 'preprocessing_progress.csv'
output.mkdir(parents=True, exist_ok=True)

# Keep one latest record per video when resuming.
records = {}
if args.resume and progress_path.exists():
    old = pd.read_csv(progress_path)
    for row in old.to_dict('records'):
        records[str(row['File Path'])] = row

completed = {
    path for path, row in records.items()
    if row.get('status') == 'success'
}

detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(str(predictor_path))

for _, row in tqdm(df.iterrows(), total=len(df), desc='Processing videos'):
    rel = str(row['File Path'])

    if rel in completed:
        continue

    video = resolve_video(root, rel)
    label = int(row['Label'])
    split = str(row['Split']).lower()
    split = 'val' if split in {'validation', 'valid'} else split

    # if split not in {'train', 'val'}:
    if split not in {'train', 'val', 'test'}:
        raise ValueError(f'Unexpected split for {rel}: {split}')

    category = str(
        row.get('Category', Path(rel).parts[0])
    )
    class_name = 'real' if label == 0 else 'fake'

    if video is None:
        records[rel] = {
            'File Path': rel,
            'status': 'missing_video',
            'saved_frames': 0,
            'expected_frames': args.frames
        }
        pd.DataFrame(records.values()).to_csv(progress_path, index=False)
        continue

    capture = cv2.VideoCapture(str(video))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    if total < args.frames:
        capture.release()
        records[rel] = {
            'File Path': rel,
            'status': 'too_few_frames',
            'saved_frames': 0,
            'expected_frames': args.frames
        }
        pd.DataFrame(records.values()).to_csv(progress_path, index=False)
        continue

    targets = np.linspace(
        0, total - 1, args.frames
    ).round().astype(int)

    video_id = Path(rel).stem
    destination = (
        output / split / class_name / category / video_id
    )
    destination.mkdir(parents=True, exist_ok=True)

    saved = 0
    used = set()

    for slot, target in enumerate(targets):
        candidates = sorted(
            range(max(0, target - 10), min(total, target + 11)),
            key=lambda index: abs(index - target)
        )

        aligned = None
        chosen = None

        for index in candidates:
            if index in used:
                continue

            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()

            if not ok:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector(gray, 1)

            if not faces:
                continue

            face = max(faces, key=lambda f: f.width() * f.height())

            try:
                shape = predictor(gray, face)
                aligned = align_face(frame, shape)
            except Exception:
                aligned = None

            if aligned is not None:
                chosen = index
                break

        if aligned is None:
            continue

        used.add(chosen)

        if cv2.imwrite(
            str(destination / f'frame_{slot:02d}.jpg'),
            aligned
        ):
            saved += 1

    capture.release()

    status = 'success' if saved == args.frames else 'incomplete'

    records[rel] = {
        'File Path': rel,
        'status': status,
        'saved_frames': saved,
        'expected_frames': args.frames,
        'output_dir': str(destination)
    }

    # Save after every video so progress survives interruption.
    pd.DataFrame(records.values()).to_csv(progress_path, index=False)

summary = pd.DataFrame(records.values())

print('\n========== PREPROCESSING SUMMARY ==========')
print('Videos recorded:', len(summary))
print(summary['status'].value_counts(dropna=False).to_string())
print('Total saved frames:', summary['saved_frames'].sum())
print('Progress file:', progress_path.resolve())
