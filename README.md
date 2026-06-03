# A Large-Scale Benchmark for Maglev Track Intrusion Detection

This is the official website of the **ITD-UAV** dataset.

## 1. Dataset Description

<p align="center"> <img src="figs/dataset.png" width="85%"> </p>
<p align="center">Fig. 1. Example images of ITD-UAV dataset.</p>

## 2. Downloads

Download for "ITD-UAV" dataset. [[Figshare](https://doi.org/10.6084/m9.figshare.32562294.v2)]

## 3. Benchmark Results

| Model     | mAP50 | mAP50-95 | MR | Params (M) | GFLOPs | FPS |
|-------|------|----------|----|------------|--------|-----|
| MFFSODNet | 0.939 | 0.809 | 0.085 | 4.5  | 55.8 | 99 |
| HR-FPN    | 0.910 | 0.885 | 0.167 | 32.1 | 405.0 | 66 |
| E-FPN     | 0.953 | 0.881 | 0.074 | 98.2 | 252.0 | 52 |
| BAFNet    | 0.972 | 0.855 | 0.023 | 132.8 | 695.6 | 10 |
| HIC-YOLOv5 | 0.957 | 0.856 | 0.083 | 9.3 | 31.3 |  357 |
| UAV-DETR  | 0.955 | 0.873 | 0.062 | 44.6 | 161.4 | 35 |
| YOLOV11-l  | 0.953 | 0.867 | 0.073 | 25.3 | 87.3 | 88 |

<!-- Checkpoints: [[BaiduYun]()] -->

## 4. Contact
Please contact xujj666@nudt.edu.cn if you have any questions.

<!-- ## ✏️ Citation
If you use ITD-UAV, please consider citing:

```bibtex
@InProceedings{xu2026Maglev,
    author    = {Xu, Jiajing and Huang, Zhen and Fan, Changrui and Wu, Jun and Zhai, Mingda},
    title     = {Maglev Track Intrusion Detection in Aerial Imagery: A Large-Scale Dataset and a Frequency-Guided Enhancement Detector},
    booktitle = {},
    month     = {},
    year      = {},
    pages     = {}
}
``` -->