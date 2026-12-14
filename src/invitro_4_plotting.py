"""
In vitro step 4: the cell-pipeline plots (7_relative_partitioning.py, 6_puncta_plotting.py) for droplets.

There is no WT reference in vitro, so PCs are plotted in absolute terms against PC = 1 (no partitioning):
    <fluor>_partitioning           main figure, global dilute phase (cf. atxn2_pullin)
    <fluor>_partitioning_methods   global, dilute-phase band, concentric shells, cumulative shells
    dG_transfer                    dG_tr = -RT ln(PC) (Riback et al. 2020); negative = favourable transfer into droplets
    partition_vs_dilute            PC vs dilute-phase intensity per image (cf. partition_vs_expression)
    pc_vs_droplet_size             per-droplet PC vs droplet diameter
    droplet_features               per-sample distributions of droplet features (cf. 6_puncta_plotting.py)
Plots are split by fluorophore (488 / 594), as the cell version is split by channel.

Bars = geometric mean PC (mean of ln PC, the quantity dG_tr is built on), error = upper geometric SEM, faint dots =
droplets. Stars: one-sample Wilcoxon of ln PC vs 0 (PC = 1), Holm-corrected within each panel. Droplets from one
image are technical replicates, so stars test whether that image's droplets partition, not reproducibility.
Calls (global dilute): enriched PC >= ENRICHED_PC, excluded PC <= EXCLUDED_PC, else no partitioning.
Saturated droplets are left out everywhere. Hatched bars ('F') = dilute phase at the 8-bit detector floor: the
sample is clearly enriched but the PC magnitude is not quantitative.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from loguru import logger

logger.info('import ok')

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 14, 'font.weight': 'bold', 'axes.labelweight': 'bold', 'axes.titleweight': 'bold',
    'axes.linewidth': 2.5, 'xtick.major.width': 2.5, 'ytick.major.width': 2.5,
    'xtick.major.size': 6, 'ytick.major.size': 6, 'svg.fonttype': 'none',
})

# configuration
input_path = 'results/invitro/summary/droplet_partitioning.csv'
output_folder = 'results/invitro/plots/'
summary_path = 'results/invitro/summary/invitro_partition_coefficients.csv'
ENRICHED_PC = 1.25
EXCLUDED_PC = 0.8
DILUTE_FLOOR = 10  # a.u. (8-bit)
CALL_COLORS = {'enriched': '#d64545', 'no partitioning': '#bdbdbd', 'excluded': '#3b6fb6'}
FEATURES = {'diameter_um': 'droplet diameter (um)', 'dense': 'dense phase (a.u.)', 'global_dilute': 'global dilute (a.u.)',
            'band_dilute': 'band dilute (a.u.)', 'pc_global': 'PC, global dilute', 'pc_band': 'PC, dilute-phase band'}

os.makedirs(output_folder, exist_ok=True)


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    adj = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    order = np.argsort(p[ok])
    vals, running = p[ok][order], 0
    out = np.empty_like(vals)
    for rank, v in enumerate(vals):
        running = max(running, (len(vals) - rank) * v)
        out[rank] = min(running, 1.0)
    adj[np.flatnonzero(ok)[order]] = out
    return adj


def stars(p):
    return 'ns' if not np.isfinite(p) or p >= 0.05 else '****' if p < 1e-4 else '***' if p < 1e-3 else '**' if p < 1e-2 else '*'


def call(pc):
    return 'enriched' if pc >= ENRICHED_PC else 'excluded' if pc <= EXCLUDED_PC else 'no partitioning'


def methods(columns):
    """method -> [(region label, pc column)], in panel order."""
    shells = [c for c in columns if c.startswith('pc_shell_')]
    within = [c for c in columns if c.startswith('pc_within_')]
    return {'global dilute': [(None, 'pc_global')], 'dilute-phase band': [(None, 'pc_band')],
            'dilute-phase concentric shells': [(c.removeprefix('pc_shell_'), c) for c in shells],
            'dilute-phase cumulative shells': [(c.removeprefix('pc_within_'), c) for c in within]}


def summarise(df, col, order):
    rows = []
    for key in order:
        d = df[df['key'] == key]
        logs = np.log(d[col].dropna())
        logs = logs[np.isfinite(logs)]
        rows.append({'key': key, 'sample': d['sample'].iloc[0], 'n_droplets': len(logs), 'n_saturated': int(d['n_saturated'].iloc[0]),
                     'global_dilute': d['global_dilute'].iloc[0], 'pc_median': np.exp(np.median(logs)),
                     'pc_geomean': np.exp(logs.mean()), 'log_sem': logs.sem(), 'dG_tr_RT': -logs.mean(),
                     'p_raw': wilcoxon(logs).pvalue if len(logs) >= 6 else np.nan})
    out = pd.DataFrame(rows)
    out['p_holm'] = holm(out['p_raw'])
    out['dilute_at_floor'] = out['global_dilute'] < DILUTE_FLOOR
    return out


def short(sample, n=None):
    return sample.replace(' | ', '\n') if n is None else f"{sample.replace(' | ', ': ')} ({n})"


def plot_bars(df, summary, col, ax, title, calls):
    rng = np.random.default_rng(0)
    x = np.arange(len(summary))
    colors = [CALL_COLORS[calls[k]] for k in summary['key']]
    hatches = ['//' if f else None for f in summary['dilute_at_floor']]
    for i, row in summary.iterrows():
        ax.bar(i, row['pc_geomean'], width=0.7, color=colors[i], hatch=hatches[i], edgecolor='k', linewidth=0, zorder=1)
        vals = df.loc[df['key'] == row['key'], col].dropna()
        ax.scatter(i + rng.uniform(-0.22, 0.22, len(vals)), vals, s=7, color='k', alpha=0.15, lw=0, zorder=2)
        ax.bar(i, row['pc_geomean'], width=0.7, fill=False, edgecolor='k', linewidth=2.5, zorder=3)
        top_err = row['pc_geomean'] * (np.exp(row['log_sem']) - 1)
        ax.errorbar(i, row['pc_geomean'], yerr=[[0], [top_err]], fmt='none', ecolor='k', elinewidth=1.5, capsize=5, capthick=1.5, zorder=4)
        y = max(vals.max() if len(vals) else row['pc_geomean'], row['pc_geomean'] + top_err)
        label = stars(row['p_holm']) + (' F' if row['dilute_at_floor'] else '')
        ax.text(i, y * 1.25, label, ha='center', va='bottom', fontsize=10, fontweight='bold', zorder=5)
    ax.axhline(1.0, color='k', ls=(0, (1, 3)), lw=2, zorder=0)
    ax.set_yscale('log')
    lo = min(0.1, df[col].min() * 0.7)
    ax.set_ylim(lo, max(10, df[col].max()) * 6)
    ax.set_xticks(x, [short(s, n) for s, n in zip(summary['sample'], summary['n_droplets'])], rotation=50, ha='right', rotation_mode='anchor', fontsize=10)
    ax.set_ylabel('partition coefficient\n(dense / dilute)')
    ax.set_title(title, pad=14)
    ax.spines[['top', 'right']].set_visible(False)


def legend(ax):
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec='k') for c in CALL_COLORS.values()]
    handles.append(plt.Rectangle((0, 0), 1, 1, fc='w', ec='k', hatch='//'))
    ax.legend(handles, list(CALL_COLORS) + ['F: dilute at detector floor'], frameon=False, fontsize=9, loc='upper right')


def save(fig, name):
    for ext in ('svg', 'png'):
        fig.savefig(f'{output_folder}{name}.{ext}', bbox_inches='tight', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    raw = pd.read_csv(input_path)
    raw['key'] = raw['image_name'] + '|' + raw['channel'].astype(str)
    raw = raw.merge(raw.groupby('key')['saturated'].sum().rename('n_saturated'), on='key')
    df = raw[~raw['saturated']].copy()
    meths = methods(df.columns)
    fluors = sorted(df['fluorophore'].astype(str).unique())

    all_summaries, main = [], {}
    for fluor in fluors:
        dfl = df[df['fluorophore'].astype(str) == fluor]
        order = dfl.groupby('key')['pc_global'].median().sort_values(ascending=False).index.tolist()
        glob = summarise(dfl, 'pc_global', order)
        calls = dict(zip(glob['key'], glob['pc_geomean'].apply(call)))
        main[fluor] = (dfl, glob, calls)

        fig, ax = plt.subplots(figsize=(1.1 * len(order) + 2, 6.5), constrained_layout=True)
        plot_bars(dfl, glob, 'pc_global', ax, f'{fluor} partitioning into droplets', calls)
        legend(ax)
        save(fig, f'{fluor}_partitioning')

        panels = [[(m, r, c) for m in ('global dilute', 'dilute-phase band') for r, c in meths[m]],
                  [('dilute-phase concentric shells', r, c) for r, c in meths['dilute-phase concentric shells']],
                  [('dilute-phase cumulative shells', r, c) for r, c in meths['dilute-phase cumulative shells']]]
        ncols = max(len(p) for p in panels)
        w = 1.0 * len(order) + 2
        fig, axs = plt.subplots(len(panels), ncols, figsize=(w * ncols, 7 * len(panels)), constrained_layout=True, squeeze=False)
        for r, row in enumerate(panels):
            for ax in axs[r, len(row):]:
                ax.set_visible(False)
            for ax, (method, region, col) in zip(axs[r], row):
                s = summarise(dfl, col, order)
                s.insert(0, 'measurement', col)
                s.insert(0, 'method', method if region is None else f'{method} {region}')
                s.insert(0, 'fluorophore', fluor)
                s['call'] = s['key'].map(calls)
                all_summaries.append(s)
                plot_bars(dfl, s, col, ax, f"{fluor}: {method.replace('dilute-phase ', 'dilute-phase\n')}" + ('' if region is None else f': {region}'), calls)
        legend(axs[0, 0])
        save(fig, f'{fluor}_partitioning_methods')

    summary = pd.concat(all_summaries, ignore_index=True)
    summary.to_csv(summary_path, index=False)

    # dG_tr per sample (global dilute)
    fig, axs = plt.subplots(1, len(fluors), figsize=(sum(1.0 * len(main[f][1]) + 2 for f in fluors), 6.5), constrained_layout=True,
                            squeeze=False, gridspec_kw={'width_ratios': [len(main[f][1]) for f in fluors]})
    for ax, fluor in zip(axs[0], fluors):
        _, s, calls = main[fluor]
        ax.bar(range(len(s)), s['dG_tr_RT'], width=0.7, color=[CALL_COLORS[calls[k]] for k in s['key']], edgecolor='k', linewidth=2.5,
               hatch=None, zorder=2)
        ax.errorbar(range(len(s)), s['dG_tr_RT'], yerr=s['log_sem'], fmt='none', ecolor='k', elinewidth=1.5, capsize=5, zorder=3)
        ax.axhline(0, color='k', lw=2.5)
        ax.set_xticks(range(len(s)), [short(x) for x in s['sample']], rotation=50, ha='right', rotation_mode='anchor', fontsize=10)
        ax.set_ylabel(r'$\Delta G_{tr}$ (RT)  = $-\ln$ PC')
        ax.set_title(f'{fluor}: transfer free energy', pad=14)
        ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'dG_transfer')

    # PC vs dilute-phase intensity, per image (cf. partition_vs_expression)
    fig, axs = plt.subplots(1, len(fluors), figsize=(7 * len(fluors), 6), constrained_layout=True, squeeze=False)
    for ax, fluor in zip(axs[0], fluors):
        dfl, s, calls = main[fluor]
        q = dfl.groupby('key')['pc_global'].quantile([0.25, 0.75]).unstack()
        for _, row in s.iterrows():
            lo, hi = q.loc[row['key']]
            ax.errorbar(row['global_dilute'], row['pc_median'], yerr=[[row['pc_median'] - lo], [hi - row['pc_median']]], fmt='o', ms=9,
                        color=CALL_COLORS[calls[row['key']]], mec='k', ecolor='k', elinewidth=1, capsize=3)
            ax.annotate(short(row['sample']).replace('\n', ': '), (row['global_dilute'], row['pc_median']), fontsize=7, fontweight='normal',
                        xytext=(5, 3), textcoords='offset points')
        ax.axhline(1, color='k', ls=(0, (1, 3)), lw=2)
        ax.axvspan(ax.get_xlim()[0] if ax.get_xlim()[0] > 0 else 0.1, DILUTE_FLOOR, color='k', alpha=0.06, lw=0)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('global dilute-phase intensity (a.u.)')
        ax.set_ylabel('partition coefficient (median, IQR)')
        ax.set_title(f'{fluor}: PC vs dilute phase\n(grey: detector floor)', pad=12)
        ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'partition_vs_dilute')

    # per-droplet PC vs droplet size
    keys = [(f, k) for f in fluors for k in main[f][1]['key']]
    ncols = 6
    nrows = int(np.ceil(len(keys) / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.2 * nrows), constrained_layout=True, squeeze=False)
    for ax, (fluor, key) in zip(axs.flat, keys):
        d = raw[raw['key'] == key]
        calls = main[fluor][2]
        ax.scatter(d['diameter_um'], d['pc_global'], s=6, c=np.where(d['saturated'], '#f2a900', CALL_COLORS[calls[key]]), alpha=0.5, lw=0)
        ax.axhline(1, color='k', ls=(0, (1, 3)), lw=1.5)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_title(f"{fluor}: {d['sample'].iloc[0]}", fontsize=8)
        ax.spines[['top', 'right']].set_visible(False)
    for ax in axs.flat[len(keys):]:
        ax.set_visible(False)
    fig.supxlabel('droplet diameter (um); orange = saturated (excluded elsewhere)')
    fig.supylabel('partition coefficient (global dilute)')
    save(fig, 'pc_vs_droplet_size')

    # droplet feature distributions (cf. 6_puncta_plotting.py)
    for fluor in fluors:
        dfl, s, calls = main[fluor]
        fig, axs = plt.subplots(2, 3, figsize=(1.0 * len(s) * 3 + 3, 13), constrained_layout=True)
        for ax, (col, lab) in zip(axs.flat, FEATURES.items()):
            data = [dfl.loc[dfl['key'] == k, col].dropna() for k in s['key']]
            bp = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=False, medianprops={'color': 'k', 'lw': 2})
            for patch, k in zip(bp['boxes'], s['key']):
                patch.set_facecolor(CALL_COLORS[calls[k]])
            rng = np.random.default_rng(0)
            for i, v in enumerate(data, start=1):
                ax.scatter(i + rng.uniform(-0.2, 0.2, len(v)), v, s=4, color='k', alpha=0.15, lw=0)
            if col.startswith('pc_'):
                ax.axhline(1, color='k', ls=(0, (1, 3)), lw=2)
            ax.set_yscale('log')
            ax.set_title(lab)
            ax.set_xticks(range(1, len(s) + 1), [short(x) for x in s['sample']], rotation=50, ha='right', rotation_mode='anchor', fontsize=8)
            ax.spines[['top', 'right']].set_visible(False)
        fig.suptitle(f'{fluor}: droplet features', fontsize=16, fontweight='bold')
        save(fig, f'{fluor}_droplet_features')

    calls_tbl = pd.concat([main[f][1].assign(fluorophore=f, call=lambda x, c=main[f][2]: x['key'].map(c)) for f in fluors])
    logger.info('\n' + calls_tbl[['fluorophore', 'sample', 'n_droplets', 'n_saturated', 'pc_geomean', 'pc_median', 'dG_tr_RT', 'p_holm',
                                  'dilute_at_floor', 'call']].round(3).to_string(index=False))
    per_image = calls_tbl.assign(image=calls_tbl['key'].str.split('|').str[0]).groupby('image')['call'].agg(
        lambda c: 'enriched' if (c == 'enriched').any() else c.iloc[0])
    logger.info(f'per image: {per_image.value_counts().to_dict()}')
