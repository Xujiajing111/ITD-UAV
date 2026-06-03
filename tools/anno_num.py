import json
import os
from collections import defaultdict

DATA_ROOT = "/media/yons/39d7afc1-3597-4e0f-9489-2513bd6576fa/data/ITD-UAV"
SPLITS = ["train", "val", "test"]

CLASS_NAMES = [
    "PlasticBag",
    "WovenBag",
    "Textile",
    "FoamBox",
    "DeadBranch",
    "FallenRock",
    "Pig",
    "Sheep",
    "Human",
    "Dog",
    "Cat"
]


def stat_coco(json_path):
    with open(json_path, "r") as f:
        coco = json.load(f)

    # 类别 id -> name
    id2name = {c["id"]: c["name"] for c in coco["categories"]}

    # 统计
    cls_cnt = defaultdict(int)
    img_with_ann = set()

    for ann in coco["annotations"]:
        cls_cnt[ann["category_id"]] += 1
        img_with_ann.add(ann["image_id"])

    return cls_cnt, len(coco["annotations"]), len(img_with_ann)


for split in SPLITS:
    json_path = os.path.join(DATA_ROOT, f"{split}.json")
    if not os.path.exists(json_path):
        continue

    cls_cnt, total_anns, img_cnt = stat_coco(json_path)

    print(f"\n====== {split.upper()} ======")
    print(f"Images with GT: {img_cnt}")
    print(f"Total annotations: {total_anns}\n")

    for i, name in enumerate(CLASS_NAMES):
        print(f"{name:<12}: {cls_cnt.get(i, 0)}")
