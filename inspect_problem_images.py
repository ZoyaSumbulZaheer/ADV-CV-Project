
from pathlib import Path
from PIL import Image, ImageDraw
import math

ROOT = Path("data/processed_700_8frames_v2/train")

TARGETS = [
    ("real/original/036/frame_00.jpg", 7),
    ("real/original/036/frame_01.jpg", 7),
    ("real/original/036/frame_02.jpg", 7),
    ("real/original/036/frame_03.jpg", 7),

    ("real/original/038/frame_04.jpg", 10),
    ("real/original/038/frame_05.jpg", 10),
    ("real/original/038/frame_06.jpg", 10),
    ("real/original/038/frame_07.jpg", 10),

    ("real/original/046/frame_00.jpg", 11),
    ("real/original/046/frame_01.jpg", 11),
    ("real/original/046/frame_02.jpg", 11),
    ("real/original/046/frame_03.jpg", 11),

    ("real/original/046/frame_04.jpg", 12),
    ("real/original/046/frame_05.jpg", 12),
    ("real/original/046/frame_06.jpg", 12),
    ("real/original/046/frame_07.jpg", 12),
]

OUTPUT = Path(
    "outputs_700_8frames_v2_cpnacr/"
    "corrected_v2/problem_batch_diagnostic/"
    "problem_frames_contact_sheet.jpg"
)

COLS = 4
CELL_W = 320
CELL_H = 290
IMAGE_H = 245
ROWS = math.ceil(len(TARGETS) / COLS)

sheet = Image.new(
    "RGB",
    (COLS * CELL_W, ROWS * CELL_H),
    "white",
)

draw = ImageDraw.Draw(sheet)

for index, (relative_path, batch) in enumerate(TARGETS):

    path = ROOT / relative_path

    x = (index % COLS) * CELL_W
    y = (index // COLS) * CELL_H

    if not path.exists():
        draw.text(
            (x + 10, y + 10),
            f"MISSING: {relative_path}",
            fill="red",
        )
        continue

    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((CELL_W - 20, IMAGE_H - 10))

        image_x = x + (CELL_W - image.width) // 2
        image_y = y + 5

        sheet.paste(image, (image_x, image_y))

    filename = path.parent.name + "/" + path.name

    draw.text(
        (x + 8, y + IMAGE_H),
        f"Batch {batch}: {filename}",
        fill="black",
    )

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
sheet.save(OUTPUT, quality=95)

print("Contact sheet created successfully.")
print("Output:", OUTPUT.resolve())
