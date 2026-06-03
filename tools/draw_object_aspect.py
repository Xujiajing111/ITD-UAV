import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

def collect_aspect_ratios(coco_json_path):
    """收集 COCO 数据集的长宽比 (w/h)"""
    with open(coco_json_path, "r") as f:
        coco = json.load(f)

    aspect_ratios = []
    for ann in coco["annotations"]:
        if ann.get("iscrowd", 0) == 1:
            continue

        _, _, w, h = ann["bbox"]
        if w <= 0 or h <= 0:
            continue

        aspect_ratios.append(w / h)

    return np.array(aspect_ratios)


if __name__ == "__main__":
    json_files = {
        "Train": "/media/yons/39d7afc1-3597-4e0f-9489-2513bd6576fa/data/ITD-UAV/train.json",
        "Test":  "/media/yons/39d7afc1-3597-4e0f-9489-2513bd6576fa/data/ITD-UAV/test.json",
        "Val":   "/media/yons/39d7afc1-3597-4e0f-9489-2513bd6576fa/data/ITD-UAV/val.json",
    }

    all_ratios = {}
    for split, path in json_files.items():
        all_ratios[split] = collect_aspect_ratios(path)

    # ================== 绘制直方图 ==================
    plt.figure(figsize=(7, 5))

    # 可以选择线性或对数 bin
    bins = np.linspace(0, 6, 80)  # 一般长宽比范围在 0~5
    # bins = np.logspace(-1, 1, 80)  # 对数刻度可选

    colors = {
        "Train": "tab:blue",
        "Test":  "tab:green",
        "Val":   "tab:red",
    }

    for split, ratios in all_ratios.items():
        plt.hist(
            ratios,
            bins=bins,
            histtype="step",
            linewidth=2,
            color=colors[split],
            label=f"{split} ({len(ratios)})"
        )

    # X 轴一般使用线性尺度，如果想看极端小目标可以用对数
    plt.xscale("linear")
    font = FontProperties(fname='/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf', size=21)
    font2 = FontProperties(fname='/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf', size=18)
    plt.xlabel("Aspect ratio (width / height)", fontproperties=font)
    plt.ylabel("Number of instances", fontproperties=font)
    plt.xticks(fontproperties=font2)
    plt.yticks(fontproperties=font2)
    plt.legend(prop=font2, frameon=False)
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.tight_layout()

    # 保存为 PDF
    plt.savefig("data_analysis/aspect_ratio_hist.pdf", format="pdf")
    # plt.show()
