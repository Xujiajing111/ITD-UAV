import os
import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

# ==================== 配置 ====================
FRAMES_ROOT = "/media/yons/39d7afc1-3597-4e0f-9489-2513bd6576fa/data/ITD-UAV/images"   # 110 个序列文件夹的父目录
LABELS_ROOT = "/media/yons/39d7afc1-3597-4e0f-9489-2513bd6576fa/data/ITD-UAV/labels"   # YOLO 标注根目录（结构与 FRAMES_ROOT 一致）
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
OUT_PAIR_CSV = "ssim_obj_per_pair.csv"
OUT_SEQ_CSV  = "ssim_obj_per_sequence.csv"
PAD = 8          # 目标框并集区域外扩像素，避免边界效应
MIN_CROP = 16    # 裁剪区域最小边长，太小则跳过目标 SSIM
# ==============================================


def list_images(seq_path):
    return sorted(
        f for f in os.listdir(seq_path)
        if os.path.splitext(f)[1].lower() in IMG_EXTS
    )


def load_gray(path, size=None):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    if size is not None and (img.shape[1], img.shape[0]) != size:
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return img


def safe_ssim(a, b):
    """自适应 win_size 的 SSIM，失败返回 None。"""
    if a is None or b is None:
        return None
    if a.shape != b.shape:
        h = min(a.shape[0], b.shape[0])
        w = min(a.shape[1], b.shape[1])
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
        b = cv2.resize(b, (w, h), interpolation=cv2.INTER_AREA)
    win = min(7, a.shape[0] // 2 * 2 - 1, a.shape[1] // 2 * 2 - 1)
    if win < 3:
        return None
    score, _ = ssim(a, b, full=True, win_size=win, data_range=255)
    return float(score)


def read_yolo_boxes(txt_path, img_w, img_h):
    """返回像素坐标框列表 [(x1,y1,x2,y2), ...]。"""
    boxes = []
    if not os.path.exists(txt_path):
        return boxes
    with open(txt_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                _, cx, cy, w, h = map(float, parts[:5])
            except ValueError:
                continue
            x1 = int((cx - w / 2) * img_w)
            y1 = int((cy - h / 2) * img_h)
            x2 = int((cx + w / 2) * img_w)
            y2 = int((cy + h / 2) * img_h)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img_w, x2), min(img_h, y2)
            if x2 - x1 >= 2 and y2 - y1 >= 2:
                boxes.append((x1, y1, x2, y2))
    return boxes


def union_region(boxes_a, boxes_b, img_w, img_h, pad=PAD):
    """两帧所有框的并集外接矩形，外扩 pad 并裁剪到图像边界。"""
    allb = boxes_a + boxes_b
    if not allb:
        return None
    x1 = max(0, min(b[0] for b in allb) - pad)
    y1 = max(0, min(b[1] for b in allb) - pad)
    x2 = min(img_w, max(b[2] for b in allb) + pad)
    y2 = min(img_h, max(b[3] for b in allb) + pad)
    if x2 - x1 < MIN_CROP or y2 - y1 < MIN_CROP:
        return None
    return x1, y1, x2, y2


def label_path_for(img_path, seq_name, img_name):
    """根据图片路径推导标注路径：LABELS_ROOT/seq_name/同名.txt"""
    stem = os.path.splitext(img_name)[0]
    return os.path.join(LABELS_ROOT, seq_name, stem + ".txt")


# ==================== 主循环 ====================
records = []

seq_dirs = sorted(
    d for d in os.listdir(FRAMES_ROOT)
    if os.path.isdir(os.path.join(FRAMES_ROOT, d))
)

for seq in tqdm(seq_dirs, desc="sequences"):
    seq_path = os.path.join(FRAMES_ROOT, seq)
    frames = list_images(seq_path)
    if len(frames) < 2:
        continue

    # 预读首帧（彩色原图用于裁剪，灰度用于全局 SSIM）
    prev_name = frames[0]
    prev_path = os.path.join(seq_path, prev_name)
    prev_color = cv2.imread(prev_path)
    if prev_color is None:
        continue
    H, W = prev_color.shape[:2]
    prev_gray = cv2.cvtColor(prev_color, cv2.COLOR_BGR2GRAY)
    prev_txt = label_path_for(prev_path, seq, prev_name)
    prev_boxes = read_yolo_boxes(prev_txt, W, H)

    for i in range(1, len(frames)):
        cur_name = frames[i]
        cur_path = os.path.join(seq_path, cur_name)
        cur_color = cv2.imread(cur_path)
        if cur_color is None:
            # 当前帧读失败，把 prev 前移，避免断链
            continue
        if (cur_color.shape[1], cur_color.shape[0]) != (W, H):
            cur_color = cv2.resize(cur_color, (W, H), interpolation=cv2.INTER_AREA)
        cur_gray = cv2.cvtColor(cur_color, cv2.COLOR_BGR2GRAY)

        # --- 全局 SSIM ---
        ssim_global = safe_ssim(prev_gray, cur_gray)

        # --- 目标区域 SSIM ---
        cur_txt = label_path_for(cur_path, seq, cur_name)
        cur_boxes = read_yolo_boxes(cur_txt, W, H)
        region = union_region(prev_boxes, cur_boxes, W, H)
        ssim_obj = np.nan
        area_ratio = np.nan
        if region is not None:
            x1, y1, x2, y2 = region
            crop_prev = prev_gray[y1:y2, x1:x2]
            crop_cur = cur_gray[y1:y2, x1:x2]
            val = safe_ssim(crop_prev, crop_cur)
            if val is not None:
                ssim_obj = val
                area_ratio = (x2 - x1) * (y2 - y1) / float(W * H)

        records.append({
            "sequence": seq,
            "frame_prev": prev_name,
            "frame_cur": cur_name,
            "ssim_global": ssim_global,
            "ssim_obj": ssim_obj,
            "area_ratio": area_ratio,
            "n_boxes_prev": len(prev_boxes),
            "n_boxes_cur": len(cur_boxes),
        })

        # 推进
        prev_name = cur_name
        prev_color = cur_color
        prev_gray = cur_gray
        prev_boxes = cur_boxes

# ==================== 汇总输出 ====================
df = pd.DataFrame(records)
df.to_csv(OUT_PAIR_CSV, index=False, encoding="utf-8-sig")

def summarize(col):
    s = df[col].dropna()
    if len(s) == 0:
        return
    print(f"\n[{col}] 有效帧对: {len(s)}")
    print("  均值 %.4f  中位数 %.4f  标准差 %.4f" % (s.mean(), s.median(), s.std()))
    for t in [0.80, 0.85, 0.90, 0.95, 0.98]:
        print(f"  > {t}: {(s > t).mean() * 100:.1f}%")
    print("  分位数:", {q: round(s.quantile(q), 4) for q in [0.05, 0.25, 0.5, 0.75, 0.95]})

summarize("ssim_global")
summarize("ssim_obj")
if df["area_ratio"].notna().any():
    ar = df["area_ratio"].dropna()
    print("\n[area_ratio] 均值 %.4f  中位数 %.4f  max %.4f" % (ar.mean(), ar.median(), ar.max()))

# 按序列汇总
seq_stat = df.groupby("sequence").agg(
    ssim_global_mean=("ssim_global", "mean"),
    ssim_global_median=("ssim_global", "median"),
    ssim_obj_mean=("ssim_obj", "mean"),
    ssim_obj_median=("ssim_obj", "median"),
    area_ratio_mean=("area_ratio", "mean"),
    n_pairs=("ssim_global", "count"),
)
seq_stat.to_csv(OUT_SEQ_CSV, encoding="utf-8-sig")
print("\n序列级汇总预览：")
print(seq_stat.describe())