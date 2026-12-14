"""
In vitro step 3: partition coefficient of each droplet, with the same dilute-phase definitions as the cell pipeline.

    dense  = mean intensity in the droplet core (pixels >= CORE_INSET_UM inside the edge, so the blurred rim is
             not counted; small droplets use their inner half instead)
    dilute = global                          all solution >= GLOBAL_GAP_UM from every droplet (cell version: whole cell)
             dilute-phase band               BAND_INNER_UM-BAND_OUTER_UM from this droplet's edge (cf. 4a)
             dilute-phase concentric shells  rings of SHELL_WIDTH_UM from the edge (cf. 4b)
             dilute-phase cumulative shells  0-SHELL_WIDTH_UM, 0-2x, 0-3x from the edge (cf. 4c)
             Local regions exclude every other droplet (+ EXCLUDE_UM halo).
    PC     = dense / dilute     (> 1 enriched in droplets, ~1 no partitioning, < 1 excluded)

Droplets with more than SAT_FRAC_CUTOFF of core pixels at the detector maximum are flagged as saturated
(their PC is a lower bound). Distances are in um, so images taken at different zooms are treated the same.
No background is subtracted (no blank images were acquired).
Output is long format: one row per droplet per measured channel, one pc_<region> column per dilute definition.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.ndimage import distance_transform_edt, binary_dilation, find_objects
from loguru import logger

logger.info('import ok')

# configuration
image_folder = 'results/invitro/initial_cleanup/'
mask_folder = 'results/invitro/droplet_masks/'
metadata_path = 'results/invitro/image_metadata.csv'
output_folder = 'results/invitro/summary/'
qc_folder = 'results/invitro/proofs/partitioning/'
CORE_INSET_UM = 0.3
GLOBAL_GAP_UM = 1.0
BAND_INNER_UM, BAND_OUTER_UM = 0.3, 1.3
SHELL_WIDTH_UM, N_SHELLS = 0.4, 3
EXCLUDE_UM = 0.3
MIN_REGION_PIXELS = 20
SAT_FRAC_CUTOFF = 0.01
QC_CROP_UM = 30
# (name, inner um, outer um) for every local dilute region
REGIONS = ([('band', BAND_INNER_UM, BAND_OUTER_UM)]
           + [(f'shell_{i * SHELL_WIDTH_UM:g}-{(i + 1) * SHELL_WIDTH_UM:g}um', i * SHELL_WIDTH_UM, (i + 1) * SHELL_WIDTH_UM) for i in range(N_SHELLS)]
           + [(f'within_0-{(i + 1) * SHELL_WIDTH_UM:g}um', 0, (i + 1) * SHELL_WIDTH_UM) for i in range(N_SHELLS)])
SHELLS = [r for r in REGIONS if r[0].startswith('shell_')]

for folder in (output_folder, qc_folder):
    os.makedirs(folder, exist_ok=True)


def measure_image(image, kept, all_labels, channels, px_um):
    """Per-droplet dense, dilute and PC for every dilute definition and channel, plus display masks."""
    sat_value = np.iinfo(image.dtype).max if np.issubdtype(image.dtype, np.integer) else np.inf
    any_droplet = all_labels > 0
    global_mask = distance_transform_edt(~any_droplet) * px_um >= GLOBAL_GAP_UM
    global_dilute = {c: image[c][global_mask].mean() if global_mask.sum() >= MIN_REGION_PIXELS else np.nan for c in channels}
    margin = int(np.ceil(max(o for _, _, o in REGIONS) / px_um)) + 2
    exclude_px = max(1, int(round(EXCLUDE_UM / px_um)))
    disp = {'core': np.zeros(kept.shape, bool), 'band': np.zeros(kept.shape, bool), 'shells': np.zeros(kept.shape, np.int8)}
    rows = []
    for lbl, sl in enumerate(find_objects(kept), start=1):
        if sl is None:
            continue
        sl = tuple(slice(max(s.start - margin, 0), min(s.stop + margin, n)) for s, n in zip(sl, kept.shape))
        drop = kept[sl] == lbl
        inside = distance_transform_edt(drop) * px_um
        core = inside >= min(CORE_INSET_UM, inside.max() / 2)
        own = np.unique(all_labels[sl][drop])
        allowed = ~binary_dilation(any_droplet[sl] & ~np.isin(all_labels[sl], own), iterations=exclude_px) & ~drop
        outside = distance_transform_edt(~drop) * px_um
        regions = {name: (outside > inner) & (outside <= outer) & allowed for name, inner, outer in REGIONS}
        disp['core'][sl] |= core
        disp['band'][sl] |= regions['band']
        sub = disp['shells'][sl]
        for k, (name, _, _) in enumerate(SHELLS, start=1):
            sub[regions[name] & ((sub == 0) | (sub > k))] = k
        row = {'droplet': lbl, 'area_um2': drop.sum() * px_um ** 2, 'diameter_um': 2 * np.sqrt(drop.sum() / np.pi) * px_um,
               'core_pixels': int(core.sum())}
        for c in channels:
            ch = image[c][sl].astype(float)
            dense = ch[core].mean()
            row.update({f'ch{c}_dense': dense, f'ch{c}_saturated_frac': (image[c][sl][core] >= sat_value).mean(),
                        f'ch{c}_global_dilute': global_dilute[c], f'ch{c}_pc_global': dense / global_dilute[c]})
            for name, region in regions.items():
                dil = ch[region].mean() if region.sum() >= MIN_REGION_PIXELS else np.nan
                row[f'ch{c}_{name}_dilute'] = dil
                row[f'ch{c}_pc_{name}'] = dense / dil
        rows.append(row)
    return pd.DataFrame(rows), disp, global_mask


def plot_qc(image, kept, disp, global_mask, channels, ch_labels, px_um, title, save_path):
    """Rows = channels; columns = image + droplets, core / band / global dilute, concentric shells."""
    crop = min(int(QC_CROP_UM / px_um), image.shape[-1])
    ys, xs = np.nonzero(kept)
    c = np.array(kept.shape) / 2
    if len(ys):  # centre on the droplet nearest the image centre
        i = np.argmin((ys - c[0]) ** 2 + (xs - c[1]) ** 2)
        c = np.array([ys[i], xs[i]])
    y0, x0 = [int(np.clip(v - crop // 2, 0, n - crop)) for v, n in zip(c, kept.shape)]
    sl = (slice(y0, y0 + crop), slice(x0, x0 + crop))
    overlay = np.zeros((*kept.shape, 4))
    overlay[global_mask] = (0.2, 0.4, 1, 0.25)
    overlay[disp['band']] = (0, 1, 1, 0.45)
    overlay[disp['core']] = (1, 0, 1, 0.35)
    shell_cmap = ListedColormap(plt.cm.cool(np.linspace(0, 1, len(SHELLS))))
    fig, axs = plt.subplots(len(channels), 3, figsize=(18, 6 * len(channels)), squeeze=False)
    for r, (ch, chl) in enumerate(zip(channels, ch_labels)):
        img = image[ch].astype(float)
        lo, hi = np.percentile(img, [0.5, 99.8])
        for j in range(3):
            ax = axs[r, j]
            ax.imshow(img[sl], cmap='gray', vmin=lo, vmax=hi, interpolation='nearest')
            ax.contour(kept[sl] > 0, [0.5], colors='yellow', linewidths=0.8)
            if j == 1:
                ax.imshow(overlay[sl], interpolation='nearest')
            if j == 2:
                ax.imshow(np.ma.masked_equal(disp['shells'][sl], 0), cmap=shell_cmap, vmin=0.5, vmax=len(SHELLS) + 0.5, alpha=0.55, interpolation='nearest')
            ax.set_axis_off()
        axs[r, 0].set_title(f'{chl} + droplets (yellow)', fontsize=10)
        axs[r, 1].set_title('core (magenta), dilute-phase band (cyan), global dilute (blue)', fontsize=10)
        axs[r, 2].set_title('dilute-phase concentric shells ' + ', '.join(f'{i:g}-{o:g}' for _, i, o in SHELLS) + ' um (cyan -> magenta)', fontsize=10)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=110)
    plt.close(fig)


if __name__ == '__main__':
    meta = pd.read_csv(metadata_path)
    droplet_rows = []
    for _, m in meta.iterrows():
        name, px = m['image_name'], m['pixel_size_um']
        image = np.load(f'{image_folder}{name}.npy')
        kept, all_labels = np.load(f'{mask_folder}{name}_droplets.npy')
        channels = [int(c) for c in str(m['measure_channels']).split(';')]
        fluors = str(m['channel_fluorophores']).split(';')
        clients = str(m['channel_clients']).split(';')
        df, disp, global_mask = measure_image(image, kept, all_labels, channels, px)
        plot_qc(image, kept, disp, global_mask, channels, [f'{cl} ({f})' if f not in cl else cl for cl, f in zip(clients, fluors)],
                px, m['sample'], f'{qc_folder}{name}_partitioning.png')
        base = ['droplet', 'area_um2', 'diameter_um', 'core_pixels']
        for c, fluor, client in zip(channels, fluors, clients):
            cols = {k: k.removeprefix(f'ch{c}_') for k in df.columns if k.startswith(f'ch{c}_')}
            d = df[base + list(cols)].rename(columns=cols)
            d.insert(0, 'client', client)
            d.insert(0, 'fluorophore', fluor)
            d.insert(0, 'channel', c)
            d.insert(0, 'condition', m['condition'])
            d.insert(0, 'image_name', name)
            d['sample'] = f'{client} | {m["condition"]}'
            d['segmentation_source'] = m['segmentation_source']
            droplet_rows.append(d)
        logger.info(f'{name}: {len(df)} droplets, global dilute pixels {global_mask.sum()}')

    droplets = pd.concat(droplet_rows, ignore_index=True)
    droplets['saturated'] = droplets['saturated_frac'] > SAT_FRAC_CUTOFF
    droplets.to_csv(f'{output_folder}droplet_partitioning.csv', index=False)
    logger.info(f'{len(droplets)} droplet measurements saved ({droplets["saturated"].sum()} saturated)')
