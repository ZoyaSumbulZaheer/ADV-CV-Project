"""Validate the complete FF++ C23 metadata and fixed train/validation manifest."""
from pathlib import Path
import argparse
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument('--metadata', required=True, help='Original FF++ metadata CSV')
p.add_argument('--split-csv', required=True, help='Existing fixed split CSV')
p.add_argument('--video-root', required=True, help='Folder containing category folders')
p.add_argument('--expected-videos', type=int, default=7000)
a = p.parse_args()
meta = pd.read_csv(a.metadata)
split = pd.read_csv(a.split_csv)
for name, df in [('metadata', meta), ('split', split)]:
    required = {'File Path', 'Label'}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f'{name} missing columns: {sorted(missing)}')
if len(split) != a.expected_videos:
    raise SystemExit(f'Expected {a.expected_videos} rows in split CSV, found {len(split)}')
if 'Split' not in split:
    raise SystemExit("Split CSV has no 'Split' column")
if split['File Path'].duplicated().any():
    raise SystemExit('Duplicate File Path values found in split CSV')
labels = set(pd.to_numeric(split.Label).unique())
if not labels.issubset({0, 1}):
    raise SystemExit(f'Expected binary labels 0/1; found {labels}')
root = Path(a.video_root)
paths = split['File Path'].astype(str).str.replace('\\\\', '/', regex=False)
missing = []
for rel in paths:
    candidates = [root / Path(rel), root / Path(rel).name, Path(rel)]
    if not any(x.is_file() for x in candidates):
        missing.append(rel)
print('Rows:', len(split))
print('Labels:', pd.to_numeric(split.Label).value_counts().sort_index().to_dict(), '(0=real, 1=fake)')
print('Splits:', split.Split.astype(str).value_counts().to_dict())
if 'Category' in split:
    print('Category x split:')
    print(pd.crosstab(split.Category, split.Split).to_string())
print('Missing video paths:', len(missing))
if missing:
    print('Examples:', missing[:10])
    raise SystemExit('Fix --video-root or the paths before preprocessing.')
print('Manifest validation passed.')
