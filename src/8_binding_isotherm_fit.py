"""
Apparent intracellular Kd of ATXN2 for MLLE puncta, from a binding isotherm across puncta.

A single partition coefficient is one point on a binding curve. Here, the cell-to-cell (and punctum-to-punctum)
spread in ATXN2 levels is used as the titration, in the spirit of concentration-series Kd measurements such as
ADAPT-M / STAMMPPING (Perez, DelRosso et al., Fordyce & Huang labs; Nat Commun 2026, doi:10.1038/s41467-026-75463-1):

    free  = ATXN2 in the local dilute-phase band around the punctum   (4a_partition_local_band.py)
    bound = ATXN2 in the punctum - free                                (excess over the dilute phase)

Two Langmuir models are fitted per condition:
    bound                     = Bmax * free / (Kd + free)    'bound'          (Bmax = binding capacity of a punctum)
    bound / MLLE in punctum   = n    * free / (Kd + free)    'bound_per_mlle' (corrects for MLLE density per punctum)

Kd is in background-subtracted ATXN2-647 a.u., so it is only comparable between conditions imaged identically;
converting to molar needs a fluorescence -> concentration calibration. Assumes nonspecific partitioning = 1
(ATXN2 not bound to MLLE is at the same concentration inside and outside the punctum).
95% CIs come from bootstrapping cells (so puncta from one cell are not treated as independent).
Kd is only reported as resolved when its 95% CI lies inside the measured free range. If the curve is flat
(Kd below the data, i.e. puncta already saturated) only the capacity is determined; if it is linear (Kd above the
data) only the initial slope Bmax/Kd is.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from loguru import logger

logger.info('import ok')

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 12, 'font.weight': 'bold', 'axes.labelweight': 'bold', 'axes.titleweight': 'bold',
    'axes.linewidth': 2, 'svg.fonttype': 'none',
})

# configuration
input_path = 'results/summary_calculations/puncta_partition_local_band.csv'
output_folder = 'results/binding_isotherm/'
reference_condition = 'MLLE-WT'
condition_order = ['MLLE-WT', 'MLLE-benignM549V', 'MLLE-P555del', 'MLLE-L562S', 'MLLE-G563S', 'MLLE-E564G', 'MLLE-AV612,613DEL']
FREE_COL = 'band_coi2_dilute_mean'
DENSE_COL = 'coi2_dense_mean'
MLLE_COL = 'coi1_dense_mean'
MODELS = {'bound': 'bound ATXN2 (a.u.)', 'bound_per_mlle': 'bound ATXN2 / MLLE in punctum'}
N_BOOT = 500
KD_MAX_FACTOR = 50  # Kd is capped at this multiple of the largest free value
N_BINS = 8  # binned medians drawn over the per-punctum points

os.makedirs(output_folder, exist_ok=True)


def langmuir(x, cap, kd):
    return cap * x / (kd + x)


def fit(x, y):
    """(capacity, Kd) or (nan, nan) if the fit fails or there is no net binding."""
    if len(x) < 5 or np.median(y) <= 0:
        return np.nan, np.nan
    try:
        (cap, kd), _ = curve_fit(langmuir, x, y, p0=(np.percentile(y, 90) * 2, np.median(x)),
                                 bounds=([0, 0], [np.inf, KD_MAX_FACTOR * x.max()]), maxfev=20000)
        return cap, kd
    except RuntimeError:
        return np.nan, np.nan


def kd_status(kd, kd_boot, x):
    """Is Kd constrained by the measured range of free ATXN2?"""
    if not np.isfinite(kd) or not len(kd_boot):
        return 'no net binding'
    lo, hi = np.percentile(kd_boot, [2.5, 97.5])
    if lo >= x.min() and hi <= x.max():
        return 'resolved'
    if kd < x.min():
        return 'saturated (Kd below data)'
    if kd > x.max():
        return 'linear (Kd above data)'
    return 'poorly constrained'


def fit_condition(d, y_col, rng):
    x, y = d[FREE_COL].values, d[y_col].values
    cap, kd = fit(x, y)
    cells = d.groupby(['image_name', 'cell_number']).indices
    groups = list(cells.values())
    boot = []
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        boot.append(fit(x[idx], y[idx]))
    boot = np.array(boot)
    kd_ok = boot[:, 1][np.isfinite(boot[:, 1])]
    slope = boot[:, 0] / boot[:, 1]
    return {
        'n_puncta': len(d), 'n_cells': len(groups), 'free_min': x.min(), 'free_max': x.max(),
        'capacity': cap, 'capacity_ci_low': np.nanpercentile(boot[:, 0], 2.5) if len(kd_ok) else np.nan,
        'capacity_ci_high': np.nanpercentile(boot[:, 0], 97.5) if len(kd_ok) else np.nan, 'Kd_au': kd,
        'Kd_ci_low': np.percentile(kd_ok, 2.5) if len(kd_ok) else np.nan,
        'Kd_ci_high': np.percentile(kd_ok, 97.5) if len(kd_ok) else np.nan,
        'initial_slope': cap / kd if kd else np.nan,
        'initial_slope_ci_low': np.nanpercentile(slope, 2.5), 'initial_slope_ci_high': np.nanpercentile(slope, 97.5),
        'Kd_status': kd_status(kd, kd_ok, x),
        'fit_failed_frac': 1 - len(kd_ok) / N_BOOT,
    }


def plot_isotherms(df, results, order, y_col, ylabel, save_name):
    fig, axs = plt.subplots(1, len(order), figsize=(3.4 * len(order), 3.8), sharex=True, sharey=True, constrained_layout=True)
    xs = np.linspace(0, df[FREE_COL].max(), 200)
    for ax, cond in zip(axs, order):
        d = df[df['condition'] == cond]
        ax.scatter(d[FREE_COL], d[y_col], s=6, color='k', alpha=0.15, lw=0)
        bins = np.quantile(d[FREE_COL], np.linspace(0, 1, N_BINS + 1))
        mid = d.groupby(pd.cut(d[FREE_COL], bins, include_lowest=True), observed=True)[[FREE_COL, y_col]].median()
        ax.plot(mid[FREE_COL], mid[y_col], 'o', color='#d64545', mec='k', ms=6, zorder=3)
        r = results[(results['condition'] == cond) & (results['model'] == y_col)].iloc[0]
        if np.isfinite(r['Kd_au']):
            ax.plot(xs, langmuir(xs, r['capacity'], r['Kd_au']), color='#b83232', lw=2)
            if r['Kd_status'] == 'resolved':
                ax.axvline(r['Kd_au'], color='#808080', ls=(0, (2, 2)), lw=1.5)
                label = f"Kd = {r['Kd_au']:.0f} a.u."
            else:
                label = r['Kd_status'].replace(' (', '\n(')
            label += f"\ncapacity = {r['capacity']:.3g}" 
        else:
            label = 'no net binding'
        ax.axhline(0, color='k', lw=1)
        ax.text(0.04, 0.96, label, transform=ax.transAxes, va='top', fontsize=10)
        ax.set_title(f"{cond.replace('MLLE-', '')} ({r['n_cells']} cells)", fontsize=12)
        ax.set_xlabel('free ATXN2\n(local dilute band, a.u.)')
        ax.spines[['top', 'right']].set_visible(False)
    axs[0].set_ylabel(ylabel)
    lo, hi = np.nanpercentile(df[y_col], [0.5, 99.5])
    axs[0].set_ylim(min(lo, 0), hi)
    for ext in ('svg', 'png'):
        fig.savefig(f'{output_folder}{save_name}.{ext}', bbox_inches='tight', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    df = pd.read_csv(input_path)
    df = df[np.isfinite(df[FREE_COL]) & (df[FREE_COL] > 0)].copy()
    df['bound'] = df[DENSE_COL] - df[FREE_COL]
    df['bound_per_mlle'] = df['bound'] / df[MLLE_COL]
    order = [c for c in condition_order if c in df['condition'].unique()]

    rng = np.random.default_rng(0)
    rows = []
    for model in MODELS:
        for cond in order:
            logger.info(f'fitting {model}: {cond}')
            rows.append({'model': model, 'condition': cond, **fit_condition(df[df['condition'] == cond], model, rng)})
    results = pd.DataFrame(rows)
    for model in MODELS:  # relative to reference; ddG_bind = ln(Kd / Kd_ref), in RT (positive = weaker binding)
        m = results['model'] == model
        ref = results[m & (results['condition'] == reference_condition)].iloc[0]
        results.loc[m, 'Kd_relative'] = results.loc[m, 'Kd_au'] / ref['Kd_au']
        results.loc[m, 'ddG_bind_RT'] = np.log(results.loc[m, 'Kd_relative'])
        results.loc[m, 'initial_slope_relative'] = results.loc[m, 'initial_slope'] / ref['initial_slope']
        results.loc[m, 'capacity_relative'] = results.loc[m, 'capacity'] / ref['capacity']
    results.to_csv(f'{output_folder}binding_isotherm_fits.csv', index=False)
    logger.info('\n' + results[['model', 'condition', 'n_cells', 'free_min', 'free_max', 'Kd_au', 'Kd_ci_low', 'Kd_ci_high', 'Kd_status',
                                'capacity', 'capacity_ci_low', 'capacity_ci_high', 'capacity_relative']].round(3).to_string(index=False))

    for model, ylabel in MODELS.items():
        plot_isotherms(df, results, order, model, ylabel, f'isotherm_{model}')
    logger.info('binding isotherm fits complete')
