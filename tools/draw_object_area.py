import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

def collect_scales(coco_json_path):
    with open(coco_json_path, "r") as f:
        coco = json.load(f)

    img_info = {img["id"]: (img["width"], img["height"]) for img in coco["images"]}

    scales = []
    for ann in coco["annotations"]:
        if ann.get("iscrowd", 0) == 1:
            continue

        _, _, w, h = ann["bbox"]
        if w <= 0 or h <= 0:
            continue

        w_img, h_img = img_info[ann["image_id"]]
        scales.append((w * h) / (w_img * h_img))

    return np.array(scales)


if __name__ == "__main__":
    json_files = {
        "Train": "/media/yons/39d7afc1-3597-4e0f-9489-2513bd6576fa/data/ITD-UAV/train.json",
        "Test":  "/media/yons/39d7afc1-3597-4e0f-9489-2513bd6576fa/data/ITD-UAV/test.json",
        "Val":   "/media/yons/39d7afc1-3597-4e0f-9489-2513bd6576fa/data/ITD-UAV/val.json",
    }

    all_scales = {}
    for split, path in json_files.items():
        all_scales[split] = collect_scales(path)

    # ================== Plot ==================
    plt.figure(figsize=(7, 5))

    bins = np.logspace(-4, -1, 80)

    colors = {
    "Train": "tab:blue",
    "Test":  "tab:green",
    "Val":   "tab:red",
    }

    for split, scales in all_scales.items():
        plt.hist(
            scales,
            bins=bins,
            histtype="step",
            linewidth=2,
            color=colors[split],
            label=f"{split} ({len(scales)})"
        )

    plt.xscale("log")
    font = FontProperties(fname= '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf', size=21)
    font2 = FontProperties(fname= '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf', size=18)
    plt.xlabel("Object area ratio (bbox area / image area)", fontproperties=font)
    plt.ylabel("Number of instances", fontproperties=font)
    plt.xticks(fontproperties=font2)
    plt.yticks(fontproperties=font2)
    plt.legend(prop=font2, frameon=False)  # 去掉图例边框
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.tight_layout()
    # 保存为 PDF
    plt.savefig("data_analysis/object_area_hist.pdf", format="pdf")
    # plt.show()

    # fc-list | grep -i "times"