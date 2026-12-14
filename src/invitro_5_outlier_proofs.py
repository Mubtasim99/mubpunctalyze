"""
In vitro step 5: proofs for outlier droplets, per sample (cf. 7a_pullin_outlier_proofs.py).

For each image and channel, the droplets whose PC (global dilute) is furthest from the rest in log space:
    high  > Q3 + IQR_FENCE * IQR of ln PC     (unusually strong partitioning)
    low   < Q1 - IQR_FENCE * IQR of ln PC     (unusually weak, or excluded)
If none pass the fence, the top and bottom droplet are shown so every sample has a proof.
Each tile is a crop around one droplet: droplet edge (yellow), core (magenta) and dilute-phase band (cyan),
annotated with its PCs, diameter and whether it was saturated.
"""

import os
import importlib.util
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import find_objects, distance_transform_edt, binary_dilation
from loguru import logger

spec = importlib.util.spec_from_file_location('invitro_partitioning', 'src/invitro_3_partitioning.py')
invitro_partitioning = importlib.util.module_from_spec(spec)
sys.modules['invitro_partitioning'] = invitro_partitioning
spec.loader.exec_module(invitro_partitioning)
CORE_INSET_UM = invitro_partitioning.CORE_INSET_UM
BAND_INNER_UM, BAND_OUTER_UM = invitro_partitioning.BAND_INNER_UM, invitro_partitioning.BAND_OUTER_UM
EXCLUDE_UM = invitro_partitioning.EXCLUDE_UM

logger.info('import ok')

# configuration
image_folder = 'results/invitro/initial_cleanup/'
mask_folder = 'results/invitro/droplet_masks/'
metadata_path = 'results/invitro/image_metadata.csv'
input_path = 'results/invitro/summary/droplet_partitioning.csv'
output_folder = 'results/invitro/proofs/outliers/'
PC_COL = 'pc_global'
IQR_FENCE = 1.5
MAX_PER_SIDE = 4
CROP_MARGIN_UM = 2.0

os.makedirs(output_folder, exist_ok=True)


def flag(d):
    logs = np.log(d[PC_COL])
    q1, q3 = logs.quantile([0.25, 0.75])
    hi, lo = q3 + IQR_FENCE * (q3 - q1), q1 - IQR_FENCE * (q3 - q1)
    high = d[logs > hi].nlargest(MAX_PER_SIDE, PC_COL).assign(reason=f'high (> {np.exp(hi):.2f})')
    low = d[logs < lo].nsmallest(MAX_PER_SIDE, PC_COL).assign(reason=f'low (< {np.exp(lo):.2f})')
    if high.empty:
        high = d.nlargest(1, PC_COL).assign(reason='highest (none past fence)')
    if low.empty:
        low = d.nsmallest(1, PC_COL).assign(reason='lowest (none past fence)')
    return pd.concat([high, low])


def tile(ax, img, kept, all_labels, lbl, px, row, lo, hi):
    sl = find_objects((kept == lbl).astype(np.int32))[0]
    m = int(CROP_MARGIN_UM / px)
    sl = tuple(slice(max(s.start - m, 0), min(s.stop + m, n)) for s, n in zip(sl, kept.shape))
    drop = kept[sl] == lbl
    inside = distance_transform_edt(drop) * px
    core = inside >= min(CORE_INSET_UM, inside.max() / 2)
    outside = distance_transform_edt(~drop) * px
    own = np.unique(all_labels[sl][drop])
    allowed = ~binary_dilation((all_labels[sl] > 0) & ~np.isin(all_labels[sl], own), iterations=max(1, int(round(EXCLUDE_UM / px))))
    band = (outside > BAND_INNER_UM) & (outside <= BAND_OUTER_UM) & allowed
    ov = np.zeros((*drop.shape, 4))
    ov[band] = (0, 1, 1, 0.35)
    ov[core] = (1, 0, 1, 0.25)
    ax.imshow(img[sl], cmap='gray', vmin=lo, vmax=hi, interpolation='nearest')
    ax.imshow(ov, interpolation='nearest')
    ax.contour(drop, [0.5], colors='yellow', linewidths=1)
    ax.set_title(f"{row['reason']}\nPC global {row['pc_global']:.2f} | band {row['pc_band']:.2f}\n"
                 f"d = {row['diameter_um']:.1f} um{' | SATURATED' if row['saturated'] else ''}", fontsize=8)
    ax.set_axis_off()


if __name__ == '__main__':
    meta = pd.read_csv(metadata_path).set_index('image_name')
    droplets = pd.read_csv(input_path)
    droplets = droplets[np.isfinite(droplets[PC_COL]) & (droplets[PC_COL] > 0)]
    flagged_all = []
    for (name, ch), d in droplets.groupby(['image_name', 'channel']):
        flagged = flag(d)
        flagged_all.append(flagged)
        image = np.load(f'{image_folder}{name}.npy')
        kept, all_labels = np.load(f'{mask_folder}{name}_droplets.npy')
        px = meta.loc[name, 'pixel_size_um']
        img = image[ch].astype(float)
        lo, hi = np.percentile(img, [0.5, 99.8])
        n = len(flagged)
        fig, axs = plt.subplots(1, n, figsize=(3.2 * n, 3.9), squeeze=False)
        for ax, (_, row) in zip(axs[0], flagged.iterrows()):
            tile(ax, img, kept, all_labels, row['droplet'], px, row, lo, hi)
        fig.suptitle(f"{d['fluorophore'].iloc[0]} | {d['sample'].iloc[0]}  (median PC {d[PC_COL].median():.2f}, {len(d)} droplets)\n"
                     'yellow = droplet edge, magenta = core (dense), cyan = dilute-phase band', fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.84))
        fig.savefig(f"{output_folder}{name}_{d['fluorophore'].iloc[0]}_outliers.png", dpi=150)
        plt.close(fig)
    out = pd.concat(flagged_all)
    out.to_csv(f'{output_folder}droplet_outliers.csv', index=False)
    logger.info(f"{len(out)} droplets shown; {out['reason'].str.startswith(('high (', 'low (')).sum()} past the IQR fence")
