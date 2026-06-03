import json
import numpy as np


def collect_aspect_ratios(coco_json_path):
    with open(coco_json_path, "r") as f:
        coco = json.load(f)

    ratios = []
    for ann in coco["annotations"]:
        if ann.get("iscrowd", 0) == 1:
            continue

        _, _, w, h = ann["bbox"]
        if w <= 0 or h <= 0:
            continue

        ratios.append(w / h)   # 或 max(w,h)/min(w,h)

    return ratios


def stats(ratios):
    ratios = np.array(ratios)
    return {
        "num": len(ratios),
        "min": float(ratios.min()),
        "mean": float(ratios.mean()),
        "max": float(ratios.max()),
    }


if __name__ == "__main__":
    json_files = {
        "train": "/media/yons/39d7afc1-3597-4e0f-9489-2513bd6576fa/data/ITD-UAV/train.json",
        "val":   "/media/yons/39d7afc1-3597-4e0f-9489-2513bd6576fa/data/ITD-UAV/val.json",
        "test":  "/media/yons/39d7afc1-3597-4e0f-9489-2513bd6576fa/data/ITD-UAV/test.json",
    }

    all_ratios = []

    for split, path in json_files.items():
        ratios = collect_aspect_ratios(path)
        s = stats(ratios)

        print(f"\n[{split}]")
        print(f"Instances : {s['num']}")
        print(f"Min ratio : {s['min']:.4f}")
        print(f"Mean ratio: {s['mean']:.4f}")
        print(f"Max ratio : {s['max']:.4f}")

        all_ratios.extend(ratios)

    # ===== Overall =====
    overall = stats(all_ratios)
    print("\n[Overall]")
    print(f"Total instances: {overall['num']}")
    print(f"Min ratio      : {overall['min']:.4f}")
    print(f"Mean ratio     : {overall['mean']:.4f}")
    print(f"Max ratio      : {overall['max']:.4f}")
