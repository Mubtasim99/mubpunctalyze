"""
In vitro step 1: convert Zeiss .lsm droplet images to numpy arrays (CYX) and write a metadata table.

Two acquisition types are present:
    fluorescence + transmitted light ('T PMT')  -> droplets segmented on transmitted light (independent of the client)
    two fluorescence channels, no transmitted   -> droplets segmented on both fluorescence channels together
bioio has no LSM reader installed, so tifffile is used (it reads LSM natively, including the pixel size).
"""

import re
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile
from loguru import logger

logger.info('import ok')

# configuration
input_folder = Path('raw_data_invitro')
output_folder = Path('results/invitro/initial_cleanup')
metadata_path = Path('results/invitro/image_metadata.csv')
TRANSMITTED_NAMES = ('T PMT',)  # LSM channel names that are transmitted light
FLUOROPHORES = {'Ch1': '488', 'Ch2': '594'}  # LSM channel name prefix -> excitation line (Ch1-T1 = 488/eGFP, Ch2-T2 = 594)
DUAL_CLIENTS = {'488': 'eGFP-488', '594': '594'}  # what each channel shows in the two-fluorescence-channel files
# short, editable labels: (client measured, condition). Keyed by the start of the file name.
SAMPLE_LABELS = {
    '1000mMMg_1mgmLpolyU_labelled RP3': ('RP3 (labelled)', '1 M Mg, 1 mg/mL polyU'),
    '1000mM_NaCl_2mgmL_PolyU_RRM': ('RRM', '1 M NaCl, 2 mg/mL polyU'),
    '100mMMg_Image3redo_500mMRP3': ('eGFP-488 / 594', '100 mM Mg, RP3 + 0.6x polyU'),
    '10mMgCl2_500uMRP3_2XpolyU': ('eGFP-488 / 594', '10 mM Mg, RP3 + 2x polyU'),
    '1500MgCl_1mgmLpolyU_1500mM_RP3_labelled': ('RP3 (labelled)', '1.5 M Mg, 1 mg/mL polyU'),
    '500mMgCl2_500uMRP3_2XpolyU': ('eGFP-488 / 594', '500 mM Mg, RP3 + 2x polyU'),
    '50mMMg_Image1redo_500mMRP3': ('eGFP-488 / 594', '50 mM Mg, RP3 + 0.6x polyU'),
    'AlphaSynuclein_488': ('aSyn-488', '500 mM Mg, 1 mg/mL polyU'),
    'GR20_594_1mgml_PolyU_1000mMMg': ('GR20-594', '1 M Mg, 1 mg/mL polyU'),
    'GR20_594_500mM_Mg_1mgml_PolyU': ('GR20-594', '500 mM Mg, 1 mg/mL polyU'),
    'GR20_594_500uM_RP3_0.6xPolyU': ('GR20-594', 'RP3 + 0.6x polyU'),
    'Hsp27_594_500uM_RP3_0.6x_PolyU_10mMMg': ('Hsp27-594', '10 mM Mg, RP3 + 0.6x polyU'),
    'eGFP_488_0.5uM_1mgmL_PolyU_500mMMg': ('eGFP-488', '500 mM Mg, 1 mg/mL polyU'),
    'eGFP_488_0.5uM_500uM_RP3_0.6x_PolyU_10mMMg': ('eGFP-488', '10 mM Mg, RP3 + 0.6x polyU'),
}


def safe_name(stem):
    """Drop acquisition settings (LP_, PinH_, Gain_ ...) and unsafe characters."""
    stem = re.split(r'_LP_?\d', stem)[0]
    return re.sub(r'[^A-Za-z0-9_.,-]+', '_', stem).strip('_')


def read_lsm(path):
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        data = series.asarray()
        meta = tif.lsm_metadata or {}
    axes = series.axes
    if 'Z' in axes:  # max projection, as in the cell pipeline
        data = data.max(axis=axes.index('Z'))
        axes = axes.replace('Z', '')
    if axes != 'CYX':
        raise ValueError(f'{path.name}: expected CYX after projection, got {axes}')
    colors = meta.get('ChannelColors') or {}
    names = colors.get('ColorNames') if isinstance(colors, dict) else None
    names = names or [f'ch{i}' for i in range(data.shape[0])]
    return data, names, meta.get('VoxelSizeX', np.nan) * 1e6


if __name__ == '__main__':
    output_folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(input_folder.glob('*.lsm')):
        data, names, px_um = read_lsm(path)
        name = safe_name(path.stem)
        np.save(output_folder / f'{name}.npy', data)
        transmitted = [i for i, n in enumerate(names) if n in TRANSMITTED_NAMES]
        fluor = [i for i in range(data.shape[0]) if i not in transmitted]
        client, condition = next((v for k, v in SAMPLE_LABELS.items() if path.name.startswith(k)), (name, ''))
        fluors = [next((f for k, f in FLUOROPHORES.items() if names[c].startswith(k)), names[c]) for c in fluor]
        clients = [DUAL_CLIENTS.get(f, f) for f in fluors] if len(fluor) > 1 else [client]
        rows.append({
            'image_name': name, 'source_file': path.name, 'client': client, 'condition': condition,
            'sample': f'{client} | {condition}', 'pixel_size_um': px_um, 'shape': 'x'.join(map(str, data.shape)),
            'dtype': str(data.dtype), 'channel_names': ';'.join(names),
            'segmentation_channels': ';'.join(map(str, transmitted or fluor)),
            'segmentation_source': 'transmitted' if transmitted else 'fluorescence',
            'measure_channels': ';'.join(map(str, fluor)),
            'channel_fluorophores': ';'.join(fluors), 'channel_clients': ';'.join(clients),
        })
        logger.info(f'{name}: {data.shape} {data.dtype}, {px_um:.3f} um/px, channels {names}')
    pd.DataFrame(rows).to_csv(metadata_path, index=False)
    logger.info(f'{len(rows)} images converted; metadata in {metadata_path}')
