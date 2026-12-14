"""
Partition coefficients relative to a reference condition (WT = 1.0).

Partition coefficient (PC) = mean intensity inside MLLE-GFP puncta / mean intensity in the dilute
(non-puncta) part of the same cell. Following Riback et al. 2020 (Nature, doi:10.1038/s41586-020-2256-2),
ln(PC) is a transfer free energy, dG_tr = -RT ln(PC). Comparing a condition to WT therefore gives
    relative PC = PC / mean(PC_WT)       (WT = 1.0; <1 = weaker pull-in than WT)
    ddG_tr      = -ln(PC / PC_WT)        (in units of RT, from log-space means; WT = 0; positive = less favourable than WT)
Riback et al. also show PC depends on concentration, so PC vs cellular MLLE-GFP intensity is plotted too,
to check that differences between conditions are not just differences in expression level.

Four ways of defining the dilute phase are compared:
    whole cell                          - all cell pixels outside puncta (4_puncta_detection.py)
    dilute-phase band                   - a band around each punctum (4a_partition_local_band.py)
    dilute-phase concentric shells      - rings at 0-2.5, 2.5-5, 5-7.5 px (4b_partition_radial_shells.py)
    dilute-phase cumulative shells      - 0-2.5, 0-5, 0-7.5 px from the edge (4c_partition_cumulative_shells.py)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
from loguru import logger

logger.info('import ok')

# plotting style, matched to GraphPad-style reference figure
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 14, 'font.weight': 'bold', 'axes.labelweight': 'bold', 'axes.titleweight': 'bold',
    'axes.linewidth': 2.5, 'xtick.major.width': 2.5, 'ytick.major.width': 2.5,
    'xtick.major.size': 6, 'ytick.major.size': 6, 'svg.fonttype': 'none',
})

# configuration
input_folder = 'results/summary_calculations/'
output_folder = 'results/partition_coefficients/'
reference_condition = 'MLLE-WT'  # set to 1.0
control_conditions = ['MLLE-benignM549V']  # non-pathogenic controls, drawn in light grey
condition_order = ['MLLE-WT', 'MLLE-benignM549V', 'MLLE-P555del', 'MLLE-L562S', 'MLLE-G563S', 'MLLE-E564G', 'MLLE-AV612,613DEL']
CHANNELS = {'coi2': ('ATXN2 pull-in', 'atxn2_pullin'), 'coi1': ('MLLE self-partitioning', 'mlle_self_partitioning')}
METHOD_FILES = {  # method -> (per-cell csv, column prefix before '{coi}_partition_coeff')
    'whole cell': ('percell_puncta_features.csv', ''),
    'dilute-phase band': ('percell_partition_local_band.csv', 'band_'),
    'dilute-phase concentric shells': ('percell_partition_radial_shells.csv', 'shell_'),
    'dilute-phase cumulative shells': ('percell_partition_cumulative_shells.csv', 'within_'),
}
MULTI_REGION_METHODS = ['dilute-phase concentric shells', 'dilute-phase cumulative shells']  # one panel per region
METHOD_FIGURES = {'': (), '_no_whole_cell': ('whole cell',)}  # file suffix -> methods left out of that methods figure
CELL_DOT_COLOR = '#000000'
REF_COLOR = '#808080'
CONTROL_COLOR = '#d9d9d9'
MUTANT_RAMP = ['#f9e0e0', '#f0b4b4', '#e78a8a', '#e06666', '#d64545', '#b83232']  # light -> dark red

os.makedirs(output_folder, exist_ok=True)


def holm(pvals):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def stars(p):
    return '****' if p < 1e-4 else '***' if p < 1e-3 else '**' if p < 1e-2 else '*' if p < 0.05 else 'ns'


def bar_colors(order):
    mutants = [c for c in order if c != reference_condition and c not in control_conditions]
    ramp = dict(zip(mutants, MUTANT_RAMP))
    return [REF_COLOR if c == reference_condition else CONTROL_COLOR if c in control_conditions else ramp[c] for c in order]


def relative_to_reference(df, col, reference=reference_condition):
    """Per-cell PC divided by the mean PC of the reference condition, so the reference bar is 1.0."""
    df = df[np.isfinite(df[col]) & (df[col] > 0)].copy()
    df['relative_pc'] = df[col] / df.loc[df['condition'] == reference, col].mean()
    return df


def summarise(df, col, order, reference=reference_condition):
    """Mean +/- SEM of relative PC, ddG_tr from log-space means, Mann-Whitney vs reference with Holm correction."""
    rows = []
    ref = df[df['condition'] == reference]
    ref_log_mean = np.log(ref[col]).mean()
    for cond in order:
        d = df[df['condition'] == cond]
        logs = np.log(d[col])
        rows.append({
            'condition': cond, 'n_cells': len(d), 'n_images': d['image_name'].nunique(),
            'relative_pc_mean': d['relative_pc'].mean(), 'relative_pc_sem': d['relative_pc'].sem(),
            'ddG_tr_RT': -(logs.mean() - ref_log_mean), 'ddG_tr_sem': logs.sem(),
            'p_raw': mannwhitneyu(d[col], ref[col]).pvalue if cond != reference else np.nan,
        })
    out = pd.DataFrame(rows)
    mask = out['condition'] != reference
    out.loc[mask, 'p_holm'] = holm(out.loc[mask, 'p_raw'])
    return out


def style_axis(ax, labels, title):
    ax.set_xticks(np.arange(len(labels)), labels, rotation=45, ha='right', rotation_mode='anchor')
    ax.set_title(title, pad=20)
    ax.spines[['top', 'right']].set_visible(False)


def plot_relative_bars(df, summary, ax, title):
    """Bars = mean +/- SEM relative PC; individual cells drawn faintly behind the bar outlines."""
    x = np.arange(len(summary))
    colors = bar_colors(summary['condition'])
    rng = np.random.default_rng(0)
    ax.bar(x, summary['relative_pc_mean'], width=0.7, color=colors, zorder=1)
    for i, cond in enumerate(summary['condition']):
        vals = df.loc[df['condition'] == cond, 'relative_pc']
        ax.scatter(i + rng.uniform(-0.2, 0.2, len(vals)), vals, s=9, color=CELL_DOT_COLOR, alpha=0.18, lw=0, zorder=2)
    ax.bar(x, summary['relative_pc_mean'], width=0.7, fill=False, edgecolor='k', linewidth=2.5, zorder=3)
    ax.errorbar(x, summary['relative_pc_mean'], yerr=[np.zeros(len(x)), summary['relative_pc_sem']],
                fmt='none', ecolor='k', elinewidth=1.5, capsize=5, capthick=1.5, zorder=4)
    ax.axhline(1.0, color='k', ls=(0, (1, 3)), lw=2, zorder=0)
    top = df['relative_pc'].max()
    for i, row in summary.iterrows():
        if row['condition'] != reference_condition:
            y = max(df.loc[df['condition'] == row['condition'], 'relative_pc'].max(), row['relative_pc_mean'] + row['relative_pc_sem'])
            ax.text(i, y + 0.03 * top, stars(row['p_holm']), ha='center', va='bottom', fontsize=11, fontweight='bold', zorder=5)
    ax.set_ylim(0, top * 1.12)
    ax.set_ylabel(f'partition coefficient\n(relative to {reference_condition.replace("MLLE-", "")})')
    style_axis(ax, [f"{c.replace('MLLE-', '')} ({n})" for c, n in zip(summary['condition'], summary['n_cells'])], title)


def plot_ddg(summary, ax, title):
    x = np.arange(len(summary))
    ax.bar(x, summary['ddG_tr_RT'], width=0.7, color=bar_colors(summary['condition']), edgecolor='k', linewidth=2.5, zorder=2)
    ax.errorbar(x, summary['ddG_tr_RT'], yerr=summary['ddG_tr_sem'], fmt='none', ecolor='k', elinewidth=1.5, capsize=5, capthick=1.5, zorder=3)
    ax.axhline(0, color='k', lw=2.5)
    ax.set_ylabel(r'$\Delta\Delta G_{tr}$ vs WT (RT)')
    style_axis(ax, [c.replace('MLLE-', '') for c in summary['condition']], title)


def plot_pc_vs_expression(df, col, ax, title, order):
    for cond, color in zip(order, bar_colors(order)):
        d = df[df['condition'] == cond]
        ax.scatter(d['cell_coi1_intensity_mean'], d[col], s=30, color=color, edgecolor='k', linewidth=0.6, label=cond.replace('MLLE-', ''))
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('cell MLLE-GFP intensity (a.u.)')
    ax.set_ylabel('partition coefficient')
    ax.set_title(title, pad=20)
    ax.spines[['top', 'right']].set_visible(False)


def load_measurements(order):
    """Yield (method, region label, channel, per-cell df with 'pc' column) for every method / region / channel."""
    for method, (fname, prefix) in METHOD_FILES.items():
        df = pd.read_csv(f'{input_folder}{fname}')
        for ch in CHANNELS:
            cols = [c for c in df.columns if c.startswith(prefix) and c.endswith(f'{ch}_partition_coeff')]
            for col in cols:
                region = col.removesuffix(f'_{ch}_partition_coeff').removeprefix(prefix) if method in MULTI_REGION_METHODS else None
                yield method, region, ch, col, df[df['condition'].isin(order)]


def save(fig, name):
    fig.savefig(f'{output_folder}{name}.svg', bbox_inches='tight')
    fig.savefig(f'{output_folder}{name}.png', bbox_inches='tight', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    percell = pd.read_csv(f'{input_folder}percell_puncta_features.csv')
    conditions = percell['condition'].unique().tolist()
    order = [c for c in condition_order if c in conditions] + sorted(c for c in conditions if c not in condition_order)

    measurements = list(load_measurements(order))
    summaries = []
    for ch, (title, name) in CHANNELS.items():
        # all methods, and again without whole cell (its dilute phase includes the nucleus; ATXN2 and MLLE are cytoplasmic)
        for suffix, excluded in METHOD_FIGURES.items():
            panels = [m for m in measurements if m[2] == ch and m[0] not in excluded]
            # grid: single-region methods share the first row, then one row per multi-region method
            rows = [[m for m in panels if m[0] not in MULTI_REGION_METHODS]] + [[m for m in panels if m[0] == meth] for meth in MULTI_REGION_METHODS]
            rows = [r for r in rows if r]
            ncols = max(len(r) for r in rows)
            fig_methods, axs = plt.subplots(len(rows), ncols, figsize=(4.8 * ncols, 6 * len(rows)), constrained_layout=True, squeeze=False)
            for r, row in enumerate(rows):
                for ax in axs[r, len(row):]:
                    ax.set_visible(False)
            grid = [(axs[r, c], m) for r, row in enumerate(rows) for c, m in enumerate(row)]

            for ax, (method, region, _, col, df) in grid:
                rel = relative_to_reference(df, col)
                summary = summarise(rel, col, order)
                summary.insert(0, 'measurement', col)
                summary.insert(0, 'method', method if region is None else f'{method} {region}')
                if not excluded:
                    summaries.append(summary)
                panel_title = method.replace('dilute-phase ', 'dilute-phase\n') + ('' if region is None else f': {region}')
                plot_relative_bars(rel, summary, ax, f'{title}\n{panel_title}')

                if method == 'whole cell' and not excluded:  # main figure, one per channel
                    fig, ax_main = plt.subplots(figsize=(5, 5.5), constrained_layout=True)
                    plot_relative_bars(rel, summary, ax_main, title)
                    save(fig, name)

            save(fig_methods, f'{name}_methods{suffix}')

    all_summaries = pd.concat(summaries)
    all_summaries.to_csv(f'{output_folder}relative_partition_coefficients.csv', index=False)
    logger.info(f'\n{all_summaries[["method", "measurement", "condition", "n_cells", "relative_pc_mean", "p_holm"]].round(3).to_string(index=False)}')

    # whole-cell supplementary figures: ddG_tr and PC vs expression
    fig_ddg, axs_ddg = plt.subplots(1, len(CHANNELS), figsize=(4.5 * len(CHANNELS), 5.5), constrained_layout=True)
    fig_conc, axs_conc = plt.subplots(1, len(CHANNELS), figsize=(6 * len(CHANNELS), 5), constrained_layout=True)
    for j, (ch, (title, _)) in enumerate(CHANNELS.items()):
        col = f'{ch}_partition_coeff'
        rel = relative_to_reference(percell[percell['condition'].isin(order)], col)
        plot_ddg(summarise(rel, col, order), axs_ddg[j], title)
        plot_pc_vs_expression(rel, col, axs_conc[j], title, order)
    axs_conc[-1].legend(frameon=False, fontsize=10, loc='center left', bbox_to_anchor=(1, 0.5))
    save(fig_ddg, 'ddG_transfer_vs_WT')
    save(fig_conc, 'partition_vs_expression')
    logger.info('relative partitioning complete')
