"""
Partition coefficient, dilute-phase cumulative shells method.

Same as 4b_partition_radial_shells.py, but every shell starts at the punctum edge and they grow outward
(0-2.5, 0-5, 0-7.5 px), so each dilute phase covers the full range from the punctum edge, rather than a
single ring. Restricted to the same cell. Pixels belonging to any other
punctum (MLLE-GFP or ATXN2-647 segmentation, plus an EXCLUDE_DILATION px halo) are removed from every shell,
so bright neighbouring puncta do not inflate the dilute phase.

    PC(shell) = mean intensity in punctum / mean intensity within that distance of the punctum edge

Comparing with 4b shows whether the immediate rim (0-2.5 px, partly the punctum's own blur) dominates.

Runs on the same cells and the same puncta segmentation as 4_puncta_detection.py (run that first).
"""

import os
import sys
import importlib.util
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.ndimage import distance_transform_edt, binary_dilation, find_objects
from skimage.measure import label, regionprops
from loguru import logger

# special import, path to script
puncta_detection_path = 'src/4_puncta_detection.py'

# load the module dynamically due to annoying file name
spec = importlib.util.spec_from_file_location('puncta_detection', puncta_detection_path)
puncta_detection_utils = importlib.util.module_from_spec(spec)
sys.modules['puncta_detection_utils'] = puncta_detection_utils
spec.loader.exec_module(puncta_detection_utils)
segment_puncta = puncta_detection_utils.segment_puncta
filter_saturated_images = puncta_detection_utils.filter_saturated_images

logger.info('import ok')

# configuration
image_folder = 'results/initial_cleanup/'
mask_folder = 'results/napari_masking/'
features_path = 'results/summary_calculations/puncta_features.csv'  # cells kept by 4_puncta_detection.py
output_folder = 'results/summary_calculations/'
qc_folder = 'results/proofs/partition_cumulative_shells/'
SHELL_WIDTH = 2.5  # pixels
N_SHELLS = 3  # cumulative shells at (0, 2.5], (0, 5], (0, 7.5] px from the punctum edge
SHELLS = [(f'within_0-{(i + 1) * SHELL_WIDTH:g}px', 0, (i + 1) * SHELL_WIDTH) for i in range(N_SHELLS)]
EXCLUDE_DILATION = 1  # halo (pixels) removed around other puncta
MIN_SHELL_PIXELS = 5  # fewer shell pixels than this -> PC is NaN
QC_CELLS_PER_CONDITION = 4
META_COLS = ['image_name', 'cell_number', 'condition', 'tag', 'ATXN2-647', 'rep',
             'cell_coi1_intensity_mean', 'cell_coi2_intensity_mean']

os.makedirs(qc_folder, exist_ok=True)


def local_regions(puncta_labels, other_puncta, cell_mask, bounds):
    """For each punctum, yield (label, slice, punctum mask, [region masks]); bounds = [(name, inner, outer), ...].
    Each region is the pixels at distance (inner, outer] from that punctum, inside the cell,
    outside every other punctum (+ halo). Masks are cropped to the slice for speed."""
    h, w = puncta_labels.shape
    margin = int(np.ceil(max(outer for _, _, outer in bounds))) + EXCLUDE_DILATION + 1
    other_lab = label(other_puncta)
    for lbl, sl in enumerate(find_objects(puncta_labels), start=1):
        if sl is None:
            continue
        sl = tuple(slice(max(s.start - margin, 0), min(s.stop + margin, n)) for s, n in zip(sl, (h, w)))
        punctum = puncta_labels[sl] == lbl
        # other puncta = any segmented object not touching this punctum
        own = np.unique(other_lab[sl][punctum])
        others = (other_lab[sl] > 0) & ~np.isin(other_lab[sl], own[own > 0])
        exclude = binary_dilation(others, iterations=EXCLUDE_DILATION) | punctum
        allowed = cell_mask[sl] & ~exclude
        dist = distance_transform_edt(~punctum)
        yield lbl, sl, punctum, [(dist > inner) & (dist <= outer) & allowed for _, inner, outer in bounds]


def measure_cell(coi1, coi2, cell_mask, bounds):
    """Per-punctum PCs for both channels, plus a display image of the dilute regions (value = region index + 1)."""
    puncta_labels = segment_puncta(coi1, cell_mask)
    coi2_labels = segment_puncta(coi2, cell_mask)
    any_puncta = (puncta_labels > 0) | (coi2_labels > 0)
    display = np.zeros(cell_mask.shape, dtype=np.int8)
    rows = []
    for lbl, sl, punctum, regions in local_regions(puncta_labels, any_puncta, cell_mask, bounds):
        row = {'puncta_label': lbl, 'puncta_area': int(punctum.sum())}
        for ch_name, ch in [('coi1', coi1), ('coi2', coi2)]:
            dense = ch[sl][punctum].mean()
            row[f'{ch_name}_dense_mean'] = dense
            for (key, _, _), region in zip(bounds, regions):
                n = int(region.sum())
                dilute = ch[sl][region].mean() if n >= MIN_SHELL_PIXELS else np.nan
                row[f'{key}_n_pixels'] = n
                row[f'{key}_{ch_name}_dilute_mean'] = dilute
                row[f'{key}_{ch_name}_partition_coeff'] = dense / dilute
        sub = display[sl]  # view, innermost region wins where regions of neighbouring puncta overlap
        for k, region in enumerate(regions, start=1):
            sub[region & ((sub == 0) | (sub > k))] = k
        rows.append(row)
    return pd.DataFrame(rows), puncta_labels, display


def zoom_window(puncta_labels, half=25):
    """Window around the punctum whose centroid is closest to another punctum's."""
    props = regionprops(puncta_labels)
    if len(props) < 2:
        cy, cx = props[0].centroid if props else np.array(puncta_labels.shape) / 2
    else:
        cents = np.array([p.centroid for p in props])
        d = np.linalg.norm(cents[:, None] - cents[None], axis=-1)
        np.fill_diagonal(d, np.inf)
        i, k = np.unravel_index(np.argmin(d), d.shape)
        cy, cx = (cents[i] + cents[k]) / 2
    return (cy - half, cy + half), (cx - half, cx + half)


def plot_qc(qc_cells, bounds, title, save_path):
    """Rows = cells; columns = MLLE + puncta, MLLE + dilute regions, ATXN2 + dilute regions,
    and a zoom on the punctum with the closest neighbour (to check other puncta are excluded)."""
    cmap = ListedColormap(plt.cm.cool(np.linspace(0, 1, len(bounds))))  # first region cyan, last magenta
    fig, axs = plt.subplots(len(qc_cells), 4, figsize=(16, 4 * len(qc_cells)), squeeze=False)
    for r, c in enumerate(qc_cells):
        zoom = zoom_window(c['puncta'])
        for j, (img, overlay, window) in enumerate([(c['coi1'], False, None), (c['coi1'], True, None), (c['coi2'], True, None), (c['coi2'], True, zoom)]):
            ax = axs[r, j]
            vals = img[c['cell']]
            ax.imshow(img, cmap='gray', vmin=np.percentile(vals, 1), vmax=np.percentile(vals, 99.5), interpolation='nearest')
            ax.contour(c['cell'], [0.5], colors='w', linewidths=0.6)
            if overlay:
                ax.imshow(np.ma.masked_equal(c['display'], 0), cmap=cmap, vmin=0.5, vmax=len(bounds) + 0.5, alpha=0.55, interpolation='nearest')
            ax.contour(c['puncta'] > 0, [0.5], colors='yellow', linewidths=0.5 if window is None else 1.2)
            if window is not None:
                (y0, y1), (x0, x1) = window
                ax.set_xlim(x0, x1)
                ax.set_ylim(y1, y0)
            ax.set_axis_off()
        axs[r, 0].set_title(f"{c['image_name'].split('GFP_')[-1]} cell {c['cell_number']}: MLLE-GFP + puncta", fontsize=9)
        axs[r, 1].set_title('MLLE-GFP + dilute mask', fontsize=9)
        axs[r, 2].set_title('ATXN2-647 + dilute mask', fontsize=9)
        axs[r, 3].set_title('ATXN2-647 + dilute mask, zoom', fontsize=9)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def run(bounds, method, qc_folder, qc_title):
    kept = pd.read_csv(features_path).groupby(['image_name', 'cell_number'], as_index=False).first()[META_COLS]
    qc_pick = {cond: set(map(tuple, d.sample(min(QC_CELLS_PER_CONDITION, len(d)), random_state=0)[['image_name', 'cell_number']].values))
               for cond, d in kept.groupby('condition')}
    qc_cells = {cond: [] for cond in qc_pick}
    puncta_rows = []

    for name, cells in kept.groupby('image_name'):
        logger.info(f'processing {name}')
        image = np.load(os.path.join(image_folder, f'{name}.npy'))
        mask = np.load(os.path.join(mask_folder, f'{name}_mask.npy'), allow_pickle=True)
        coi2, coi1, cell_labels = filter_saturated_images({name: image}, {name: mask[0]})[name]

        for _, cell in cells.iterrows():
            cell_mask = cell_labels == cell['cell_number']
            df, puncta_labels, display = measure_cell(coi1, coi2, cell_mask, bounds)
            if not df.empty:
                df['image_name'], df['cell_number'] = name, cell['cell_number']
                puncta_rows.append(df)

            if (name, cell['cell_number']) in qc_pick[cell['condition']]:
                sl = find_objects(cell_mask.astype(int))[0]
                sl = tuple(slice(max(s.start - 5, 0), s.stop + 5) for s in sl)
                qc_cells[cell['condition']].append({'image_name': name, 'cell_number': cell['cell_number'],
                    'coi1': coi1[sl], 'coi2': coi2[sl], 'cell': cell_mask[sl], 'puncta': puncta_labels[sl], 'display': display[sl]})

    puncta = pd.concat(puncta_rows, ignore_index=True).merge(kept, on=['image_name', 'cell_number'])
    pc_cols = [c for c in puncta.columns if c.endswith('_partition_coeff')]
    percell = puncta.groupby(['image_name', 'cell_number'], as_index=False)[pc_cols].mean().merge(kept, on=['image_name', 'cell_number'])
    percell['puncta_count'] = puncta.groupby(['image_name', 'cell_number']).size().values

    puncta.to_csv(f'{output_folder}puncta_partition_{method}.csv', index=False)
    percell.to_csv(f'{output_folder}percell_partition_{method}.csv', index=False)
    logger.info(f'{len(puncta)} puncta in {len(percell)} cells saved')

    for cond, cells in qc_cells.items():
        if cells:
            plot_qc(cells, bounds, f'{cond}: {qc_title}', f'{qc_folder}{cond}_qc.png')
    logger.info('QC overviews saved')


if __name__ == '__main__':
    run(bounds=SHELLS, method='cumulative_shells', qc_folder=qc_folder,
        qc_title='dilute-phase cumulative shells ' + ', '.join(f'{i:g}-{o:g} px' for _, i, o in SHELLS)
                 + ' (nested: cyan = 0-2.5, then outward to magenta), puncta in yellow, other puncta excluded')
