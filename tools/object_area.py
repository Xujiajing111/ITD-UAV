import json
import numpy as np
from pathlib import Path


def compute_area_ratio(coco_json):
    with open(coco_json, 'r') as f:
        coco = json.load(f)

    # image_id -> (W, H)
    img_info = {
        img['id']: (img['width'], img['height'])
        for img in coco['images']
    }

    ratios = []

    for ann in coco['annotations']:
        if ann.get('iscrowd', 0) == 1:
            continue

        img_id = ann['image_id']
        w_img, h_img = img_info[img_id]

        _, _, w, h = ann['bbox']
        ratio = (w * h) / (w_img * h_img)
        ratios.append(ratio)

    ratios = np.array(ratios)
    return {
        'min': ratios.min(),
        'mean': ratios.mean(),
        'max': ratios.max(),
        'num_instances': len(ratios)
    }


if __name__ == "__main__":
    json_files = {
        'train': '/media/yons/39d7afc1-3597-4e0f-9489-2513bd6576fa/data/ITD-UAV/train.json',
        'val': '/media/yons/39d7afc1-3597-4e0f-9489-2513bd6576fa/data/ITD-UAV/val.json',
        'test': '/media/yons/39d7afc1-3597-4e0f-9489-2513bd6576fa/data/ITD-UAV/test.json'
    }

    all_ratios = []

    for split, path in json_files.items():
        stats = compute_area_ratio(path)
        print(f'\n[{split}]')
        print(f'Instances : {stats["num_instances"]}')
        print(f'Min ratio : {stats["min"]:.6f}')
        print(f'Mean ratio: {stats["mean"]:.6f}')
        print(f'Max ratio : {stats["max"]:.6f}')

        # 收集到一起（如果你想 overall）
        with open(path, 'r') as f:
            coco = json.load(f)
        img_info = {img['id']: (img['width'], img['height']) for img in coco['images']}
        for ann in coco['annotations']:
            if ann.get('iscrowd', 0) == 1:
                continue
            w_img, h_img = img_info[ann['image_id']]
            _, _, w, h = ann['bbox']
            all_ratios.append((w * h) / (w_img * h_img))

    all_ratios = np.array(all_ratios)
    print('\n[Overall]')
    print(f'Total instances: {len(all_ratios)}')
    print(f'Min ratio      : {all_ratios.min():.6f}')
    print(f'Mean ratio     : {all_ratios.mean():.6f}')
    print(f'Max ratio      : {all_ratios.max():.6f}')
