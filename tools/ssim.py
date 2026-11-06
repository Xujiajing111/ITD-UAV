import os
import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

FRAMES_ROOT = "/media/yons/39d7afc1-3597-4e0f-9489-2513bd6576fa/data/ITD-UAV/images"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

def load_gray(path, size=None):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    if size is not None and (img.shape[1], img.shape[0]) != size:
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return img

records = []

seq_dirs = sorted(
    d for d in os.listdir(FRAMES_ROOT)
    if os.path.isdir(os.path.join(FRAMES_ROOT, d))
)

for seq in tqdm(seq_dirs, desc="sequences"):
    seq_path = os.path.join(FRAMES_ROOT, seq)
    frames = sorted(
        f for f in os.listdir(seq_path)
        if os.path.splitext(f)[1].lower() in IMG_EXTS
    )
    if len(frames) < 2:
        continue

    prev = load_gray(os.path.join(seq_path, frames[0]))
    if prev is None:
        continue
    size = (prev.shape[1], prev.shape[0])

    for i in range(1, len(frames)):
        cur = load_gray(os.path.join(seq_path, frames[i]), size)
        if cur is None:
            continue
        # win_size 必须为奇数且不超过图像短边；小图需缩小窗口
        win = min(7, prev.shape[0] // 2 * 2 - 1, prev.shape[1] // 2 * 2 - 1)
        if win < 3:
            prev = cur
            continue
        score, _ = ssim(prev, cur, full=True, win_size=win, data_range=255)
        records.append({
            "sequence": seq,
            "frame_prev": frames[i-1],
            "frame_cur": frames[i],
            "ssim": float(score),
        })
        prev = cur

df = pd.DataFrame(records)
df.to_csv("ssim_per_pair.csv", index=False)

print("总帧对数:", len(df))
print("SSIM 均值: %.4f  中位数: %.4f  标准差: %.4f" % (
    df["ssim"].mean(), df["ssim"].median(), df["ssim"].std()))
for t in [0.90, 0.95, 0.98, 0.99]:
    print(f"SSIM > {t}: {(df['ssim'] > t).mean()*100:.1f}%")

# 每个序列的均值分布
seq_stat = df.groupby("sequence")["ssim"].agg(["mean", "median", "count"])
seq_stat.to_csv("ssim_per_sequence.csv")
print(seq_stat.describe())