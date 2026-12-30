"""Download the Kaggle FF++ C23 dataset. Internet + Kaggle API credentials required."""
from pathlib import Path
import subprocess, sys, zipfile, shutil

DATA_DIR = Path('data/raw')
DATA_DIR.mkdir(parents=True, exist_ok=True)
ZIP_PATH = DATA_DIR / 'ff-c23.zip'
DATASET = 'xdxd003/ff-c23'

if shutil.which('kaggle') is None:
    print('Kaggle CLI not found. Install it with: pip install kaggle')
    raise SystemExit(1)

if not ZIP_PATH.exists():
    cmd = ['kaggle', 'datasets', 'download', '-d', DATASET,
           '-p', str(DATA_DIR), '-f', 'ff-c23.zip']
    # Some Kaggle dataset versions do not accept -f; fall back to downloading all files.
    result = subprocess.run(cmd)
    if result.returncode != 0:
        cmd = ['kaggle', 'datasets', 'download', '-d', DATASET,
               '-p', str(DATA_DIR)]
        subprocess.run(cmd, check=True)
        candidates = list(DATA_DIR.glob('*.zip'))
        if not candidates:
            raise FileNotFoundError('Kaggle did not produce a ZIP file in data/raw')
        ZIP_PATH = candidates[0]

print('ZIP:', ZIP_PATH, 'size GB:', round(ZIP_PATH.stat().st_size / 1024**3, 2))
print('Extracting; this may take a while...')
with zipfile.ZipFile(ZIP_PATH) as zf:
    zf.extractall(DATA_DIR / 'extracted')
print('Extraction complete:', DATA_DIR / 'extracted')
