import os
import cv2
import numpy as np


def add_hazy(image, hazy_intension=0.5, hazy_color_intension=200):
    hazy_intension = np.clip(hazy_intension, 0, 1)
    hazy_layer = np.ones_like(image) * hazy_color_intension
    hazy_image = cv2.addWeighted(
        image, 1 - hazy_intension,
        hazy_layer, hazy_intension, 0
    )
    return hazy_image


if __name__ == "__main__":
    root_dir = "/media/yons/T7/数据集构建/images_mask"          # 原始父目录
    save_root = "/media/yons/T7/数据集构建/images_mask_fog"    # 输出父目录
    exts = (".jpg", ".png", ".jpeg")

    hazy_intension = 0.5
    hazy_color_intension = 200

    for subdir in sorted(os.listdir(root_dir)):
        subdir_path = os.path.join(root_dir, subdir)

        if not os.path.isdir(subdir_path):
            continue

        save_subdir = os.path.join(save_root, subdir)
        os.makedirs(save_subdir, exist_ok=True)

        imgs = sorted([f for f in os.listdir(subdir_path)
                        if f.lower().endswith(exts)])

        for img_name in imgs:
            img_path = os.path.join(subdir_path, img_name)
            img = cv2.imread(img_path)

            if img is None:
                print("Read failed:", img_path)
                continue

            hazy_img = add_hazy(
                img,
                hazy_intension=hazy_intension,
                hazy_color_intension=hazy_color_intension
            )

            save_path = os.path.join(save_subdir, img_name)
            cv2.imwrite(save_path, hazy_img)

            print(f"[{subdir}] {img_name}")

