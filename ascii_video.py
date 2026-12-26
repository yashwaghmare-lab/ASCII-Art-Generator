import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

VIDEO = Path(__file__).parent / "video.mp4"
OUTPUT = Path(__file__).parent / "ascii_output.mp4"
SAVE_VIDEO = False
MAX_COLS = 315
MAX_WIDTH = 1260
MAX_HEIGHT = 750
CHAR_W = 4
CHAR_H = 7
CHARS = " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
FONT_PATHS = [
    r"C:\Windows\Fonts\consolab.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/System/Library/Fonts/Menlo.ttc",
]


def make_atlas():
    font = None
    for path in FONT_PATHS:
        try:
            font = ImageFont.truetype(path, 8)
            break
        except OSError:
            pass
    if font is None:
        font = ImageFont.load_default()
    atlas = []
    for char in CHARS:
        image = Image.new("L", (CHAR_W, CHAR_H), 0)
        ImageDraw.Draw(image).text((0, -1), char, fill=255, font=font)
        atlas.append(np.asarray(image, dtype=np.float32) / 255)
    return np.stack(atlas)


def find_crop(cap, width, height):
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    top, bottom, left, right = height, 0, width, 0
    for part in (0.1, 0.3, 0.5, 0.7, 0.9):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * part))
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rows_on = np.where((gray > 18).mean(axis=1) > 0.01)[0]
        cols_on = np.where((gray > 18).mean(axis=0) > 0.01)[0]
        if len(rows_on) == 0 or len(cols_on) == 0:
            continue
        top = min(top, rows_on.min())
        bottom = max(bottom, rows_on.max())
        left = min(left, cols_on.min())
        right = max(right, cols_on.max())
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    if bottom <= top or right <= left:
        return 0, height, 0, width
    return top, bottom + 1, left, right + 1


def to_ascii(frame, cols, rows, atlas):
    small = cv2.resize(frame, (cols, rows), interpolation=cv2.INTER_AREA)
    small = small.astype(np.float32)
    mean = small.mean(axis=2, keepdims=True)
    small = np.clip(mean + (small - mean) * 1.35, 0, 255)
    small = np.clip(255 * (small / 255) ** 0.82 * 1.08, 0, 255)
    blur = cv2.GaussianBlur(small, (0, 0), 1)
    small = np.clip(small + (small - blur) * 0.7, 0, 255)
    gray = cv2.cvtColor(small.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    index = (gray.astype(np.float32) / 255 * (len(CHARS) - 1)).astype(int)
    index[gray < 16] = 0
    masks = atlas[index]
    colored = masks[:, :, :, :, None] * small[:, :, None, None, :]
    return colored.transpose(0, 2, 1, 3, 4).reshape(rows * CHAR_H, cols * CHAR_W, 3).astype(np.uint8)


def main():
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        print("video.mp4 nahi mila. Apni video isi folder mein video.mp4 naam se rakho.")
        return
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    top, bottom, left, right = find_crop(cap, width, height)
    width, height = right - left, bottom - top
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 0 < fps <= 60 else 30
    cols = min(MAX_COLS, MAX_WIDTH // CHAR_W, int(MAX_HEIGHT / (height / width * CHAR_W)))
    rows = int(cols * height / width * CHAR_W / CHAR_H)
    atlas = make_atlas()
    writer = None
    if SAVE_VIDEO:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(OUTPUT), fourcc, fps, (cols * CHAR_W, rows * CHAR_H))
    cv2.namedWindow("ASCII Video", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("ASCII Video", cols * CHAR_W, rows * CHAR_H)
    while True:
        start = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        frame = frame[top:bottom, left:right]
        ascii_frame = to_ascii(frame, cols, rows, atlas)
        if writer is not None:
            writer.write(ascii_frame)
        cv2.imshow("ASCII Video", ascii_frame)
        wait = max(1, int(1000 / fps - (time.perf_counter() - start) * 1000))
        if cv2.waitKey(wait) & 0xFF in (ord("q"), 27):
            break
    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()






    