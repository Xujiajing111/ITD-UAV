import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

# Same font definitions as the histogram script
font = FontProperties(fname='/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf', size=21)
font2 = FontProperties(fname='/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf', size=18)

seq = pd.read_csv("data_analysis/ssim_per_sequence.csv")
seq.columns = [c.strip() for c in seq.columns]

bins = [0, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01]
labels = ["<0.40", "0.40–0.50", "0.50–0.60",
          "0.60–0.70", "0.70–0.80", ">0.80"]
seq["bin"] = pd.cut(seq["ssim_obj_mean"], bins=bins,
                    labels=labels, right=False)

data = [seq.loc[seq["bin"] == l, "ssim_obj_mean"].dropna() for l in labels]
counts = [len(d) for d in data]

fig, ax = plt.subplots(figsize=(8, 6))
bp = ax.boxplot(data, labels=[f"{l}\n(n={c})" for l, c in zip(labels, counts)],
                patch_artist=True, widths=0.55,
                medianprops=dict(color="black"))
for patch in bp["boxes"]:
    patch.set_facecolor("#4C72B0"); patch.set_alpha(0.5)

# Apply fonts (same as histogram)
ax.set_xlabel("SSIM bin", fontproperties=font)
ax.set_ylabel("SSIM", fontproperties=font)
ax.set_title("Per-sequence mean object-region SSIM distribution", fontproperties=font)
for label in ax.get_xticklabels():
    label.set_fontproperties(font2)
for label in ax.get_yticklabels():
    label.set_fontproperties(font2)
# ax.set_ylim(0.3, 0.9)
plt.tight_layout()
plt.savefig("SSIM_obj.png", dpi=300)