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
| E-FPN     | 0.928 | 0.787 | 0.115 | 98.2 | 252.0 | 52 |
| BAFNet    | 0.947 | 0.807 | 0.166 | 132.8 | 695.6 | 10 |
| UAV-DETR  | 0.904 | 0.815 | 0.103 | 44.6 | 161.4 | 35 |
| RT-DETR  | 0.905 | 0.798 | 0.097 | 42.8 | 130.5 | 40 |
| YOLOV11-l  | 0.948 | 0.846 | 0.086 | 25.3 | 87.3 | 88 |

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