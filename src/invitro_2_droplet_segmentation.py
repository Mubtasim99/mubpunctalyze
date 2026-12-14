"""
In vitro step 2: segment droplets with Cellpose-SAM.

Droplets are segmented on transmitted light where available, so the droplet mask does not depend on whether the
client partitions in (segmenting on a client that does not partition would find no droplets, or noise).
Images without transmitted light are segmented on their fluorescence channels together.
Images are downsampled to WORKING_PX_UM for Cellpose (droplets keep a similar size in pixels across zooms) and
the labels are upsampled back to full resolution. Droplets touching the image border or smaller than
MIN_DIAMETER_UM are removed from the measured set; saved masks are [kept, all] so the dilute phase can still
exclude every droplet. A QC overlay is saved per image (replaces napari QC for this data set).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage.transform import resize
from skimage.segmentation import clear_border
from skimage.measure import regionprops
from cellpose import models
from loguru import logger

logger.info('import ok')

# configuration
image_folder = 'results/invitro/initial_cleanup/'
metadata_path = 'results/invitro/image_metadata.csv'
output_folder = 'results/invitro/droplet_masks/'
qc_folder = 'results/invitro/proofs/segmentation/'
WORKING_PX_UM = 0.132  # Cellpose runs at this pixel size
MIN_DIAMETER_UM = 1.0  # smaller droplets are dropped (too few pixels for a clean core)
QC_CROP_UM = 50  # side of the zoomed QC crop

for folder in (output_folder, qc_folder):
    os.makedirs(folder, exist_ok=True)


def normalise(x):
    lo, hi = np.percentile(x, [0.5, 99.8])
    return np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)


def segment(model, image, seg_channels, px_um):
    size = image.shape[-1]
    work = int(round(size * px_um / WORKING_PX_UM))
    planes = [resize(normalise(image[c].astype(float)), (work, work), anti_aliasing=True) for c in seg_channels]
    seg = planes[0] if len(planes) == 1 else np.mean(planes, axis=0)  # fluorescence pairs: average
    labels, _, _ = model.eval(seg, channel_axis=None, normalize=True)
    all_labels = resize(labels, image.shape[-2:], order=0, preserve_range=True, anti_aliasing=False).astype(np.int32)
    labels = clear_border(all_labels)
    min_area = np.pi * (MIN_DIAMETER_UM / 2 / px_um) ** 2
    for p in regionprops(labels):
        if p.area < min_area:
            labels[labels == p.label] = 0
    return labels, all_labels


def plot_qc(image, labels, seg_channels, measure_channels, px_um, title, save_path):
    n = len(measure_channels) + 1
    crop = min(int(QC_CROP_UM / px_um), image.shape[-1])
    y0 = x0 = (image.shape[-1] - crop) // 2
    fig, axs = plt.subplots(2, n, figsize=(5 * n, 10))
    panels = [(normalise(np.mean([image[c].astype(float) for c in seg_channels], axis=0)), 'segmentation input')]
    panels += [(normalise(image[c].astype(float)), f'ch{c} (measured)') for c in measure_channels]
    for j, (img, label) in enumerate(panels):
        for r, sl in enumerate([(slice(None), slice(None)), (slice(y0, y0 + crop), slice(x0, x0 + crop))]):
            ax = axs[r, j]
            ax.imshow(img[sl], cmap='gray', interpolation='nearest')
            ax.contour(labels[sl] > 0, [0.5], colors='yellow', linewidths=0.4 if r == 0 else 0.8)
            ax.set_title(f'{label}{" (centre zoom)" if r else ""}', fontsize=10)
            ax.set_axis_off()
    fig.suptitle(f'{title}: {len(np.unique(labels)) - 1} droplets', fontsize=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=110)
    plt.close(fig)


if __name__ == '__main__':
    meta = pd.read_csv(metadata_path)
    model = models.CellposeModel(gpu=True)
    for _, m in meta.iterrows():
        image = np.load(f"{image_folder}{m['image_name']}.npy")
        seg_ch = [int(c) for c in str(m['segmentation_channels']).split(';')]
        meas_ch = [int(c) for c in str(m['measure_channels']).split(';')]
        labels, all_labels = segment(model, image, seg_ch, m['pixel_size_um'])
        np.save(f"{output_folder}{m['image_name']}_droplets.npy", np.stack([labels, all_labels]))  # [kept, all]
        plot_qc(image, labels, seg_ch, meas_ch, m['pixel_size_um'], m['sample'], f"{qc_folder}{m['image_name']}_segmentation.png")
        logger.info(f"{m['image_name']}: {len(np.unique(labels)) - 1} droplets ({m['segmentation_source']})")
    logger.info('droplet segmentation complete')
