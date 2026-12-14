"""
Proofs for high ATXN2 pull-in outlier cells, per condition.

Outliers = cells whose whole-cell ATXN2 partition coefficient is above Q3 + 1.5 * IQR of their own condition
(Tukey fence). Conditions with no such cell show their top TOP_N_FALLBACK cells instead, so every genotype
has something to look at. Each row shows one cell: MLLE-GFP + puncta, ATXN2-647 + puncta, puncta coloured by
their own ATXN2 PC, and a zoom on the punctum with the highest PC.
"""

import os
import sys
import importlib.util
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.ndimage import find_objects
from loguru import logger

spec = importlib.util.spec_from_file_location('puncta_detection', 'src/4_puncta_detection.py')
puncta_detection_utils = importlib.util.module_from_spec(spec)
sys.modules['puncta_detection_utils'] = puncta_detection_utils
spec.loader.exec_module(puncta_detection_utils)
segment_puncta = puncta_detection_utils.segment_puncta
filter_saturated_images = puncta_detection_utils.filter_saturated_images

logger.info('import ok')

# configuration
image_folder = 'results/initial_cleanup/'
mask_folder = 'results/napari_masking/'
input_folder = 'results/summary_calculations/'
output_folder = 'results/proofs/pullin_outliers/'
reference_condition = 'MLLE-WT'
PC_COL = 'coi2_partition_coeff'  # whole-cell ATXN2 PC, as in the main pull-in figure
IQR_FENCE = 1.5
TOP_N_FALLBACK = 2
MAX_PER_CONDITION = 5
ZOOM_HALF = 20  # px

os.makedirs(output_folder, exist_ok=True)


def flag_outliers(percell):
    """Per condition: cells above the Tukey fence, else the top TOP_N_FALLBACK cells."""
    out = []
    for cond, d in percell.groupby('condition'):
        q1, q3 = d[PC_COL].quantile([0.25, 0.75])
        fence = q3 + IQR_FENCE * (q3 - q1)
        hits = d[d[PC_COL] > fence].assign(reason=f'> Q3 + {IQR_FENCE} IQR ({fence:.2f})')
        if hits.empty:
            hits = d.nlargest(TOP_N_FALLBACK, PC_COL).assign(reason=f'top {TOP_N_FALLBACK} (none past fence {fence:.2f})')
        out.append(hits.nlargest(MAX_PER_CONDITION, PC_COL).assign(condition_median_pc=d[PC_COL].median()))
    return pd.concat(out)


def plot_condition(cells, cond, save_path):
    fig = plt.figure(figsize=(17, 4.8 * len(cells)), constrained_layout=True)
    rows = np.atleast_1d(fig.subfigures(len(cells), 1))
    for r, c in enumerate(cells):
        axs_row = rows[r].subplots(1, 4)
        sl = find_objects(c['cell'].astype(int))[0]
        sl = tuple(slice(max(s.start - 5, 0), s.stop + 5) for s in sl)
        cell, coi1, coi2, lab = c['cell'][sl], c['coi1'][sl], c['coi2'][sl], c['puncta'][sl]
        pc_img = np.full(lab.shape, np.nan)
        for lbl, pc in c['puncta_pc'].items():
            pc_img[lab == lbl] = pc
        top = max(c['puncta_pc'], key=c['puncta_pc'].get) if c['puncta_pc'] else None
        for j, (img, title) in enumerate([(coi1, 'MLLE-GFP + puncta'), (coi2, 'ATXN2-647 + puncta'),
                                          (coi2, 'puncta coloured by ATXN2 PC'), (coi2, 'zoom: highest-PC punctum')]):
            ax = axs_row[j]
            vals = img[cell]
            ax.imshow(img, cmap='gray', vmin=np.percentile(vals, 1), vmax=np.percentile(vals, 99.5), interpolation='nearest')
            ax.contour(cell, [0.5], colors='w', linewidths=0.6)
            if j == 2:
                im = ax.imshow(pc_img, cmap='plasma', norm=LogNorm(vmin=0.3, vmax=30), interpolation='nearest')
                fig.colorbar(im, ax=ax, fraction=0.04, label='ATXN2 PC')
            else:
                ax.contour(lab > 0, [0.5], colors='yellow', linewidths=0.5 if j < 3 else 1.2)
            if j == 3 and top is not None:
                cy, cx = np.argwhere(lab == top).mean(axis=0)
                ax.set_xlim(cx - ZOOM_HALF, cx + ZOOM_HALF)
                ax.set_ylim(cy + ZOOM_HALF, cy - ZOOM_HALF)
                title += f' (PC {c["puncta_pc"][top]:.1f})'
            ax.set_title(title, fontsize=9)
            ax.set_axis_off()
        m = c['row']
        rows[r].suptitle(
            f"{m['image_name'].split('GFP_')[-1]} cell {m['cell_number']}  |  {m['reason']}\n"
            f"cell PC {m[PC_COL]:.2f} ({m['relative_to_ref']:.2f}x WT mean; condition median {m['condition_median_pc']:.2f})  |  "
            f"band PC {m['band_pc']:.2f}  |  {m['n_puncta']} puncta  |  ATXN2 dilute {m['dilute_atxn2']:.0f}, MLLE cell {m['cell_coi1_intensity_mean']:.0f} a.u.",
            fontsize=10, x=0.01, ha='left')
    fig.suptitle(f'{cond}: high ATXN2 pull-in cells (whole-cell PC)', fontsize=13, fontweight='bold')
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    puncta = pd.read_csv(f'{input_folder}puncta_features.csv')
    percell = pd.read_csv(f'{input_folder}percell_puncta_features.csv')
    band = pd.read_csv(f'{input_folder}percell_partition_local_band.csv')[['image_name', 'cell_number', 'band_coi2_partition_coeff']]
    percell = percell.merge(band.rename(columns={'band_coi2_partition_coeff': 'band_pc'}), on=['image_name', 'cell_number'], how='left')
    stats = puncta.groupby(['image_name', 'cell_number']).agg(n_puncta=('puncta_label', 'size'), dilute_atxn2=('cell_coi2_dilute_intensity_mean', 'first'))
    percell = percell.merge(stats.reset_index(), on=['image_name', 'cell_number'])
    percell['relative_to_ref'] = percell[PC_COL] / percell.loc[percell['condition'] == reference_condition, PC_COL].mean()

    flagged = flag_outliers(percell)
    flagged.to_csv(f'{output_folder}pullin_outliers.csv', index=False)
    logger.info('\n' + flagged[['condition', 'image_name', 'cell_number', PC_COL, 'band_pc', 'relative_to_ref', 'n_puncta', 'dilute_atxn2', 'reason']]
                .round(2).to_string(index=False))

    by_cond = {}
    for name, cells in flagged.groupby('image_name'):
        image = np.load(os.path.join(image_folder, f'{name}.npy'))
        mask = np.load(os.path.join(mask_folder, f'{name}_mask.npy'), allow_pickle=True)
        coi2, coi1, cell_labels = filter_saturated_images({name: image}, {name: mask[0]})[name]
        for _, row in cells.iterrows():
            cell_mask = cell_labels == row['cell_number']
            p = puncta[(puncta['image_name'] == name) & (puncta['cell_number'] == row['cell_number'])]
            by_cond.setdefault(row['condition'], []).append({
                'row': row, 'cell': cell_mask, 'coi1': coi1, 'coi2': coi2, 'puncta': segment_puncta(coi1, cell_mask),
                'puncta_pc': dict(zip(p['puncta_label'], p[PC_COL]))})

    for cond, cells in by_cond.items():
        cells.sort(key=lambda c: -c['row'][PC_COL])
        plot_condition(cells, cond, f'{output_folder}{cond}_pullin_outliers.png')
    logger.info('outlier proofs saved')
