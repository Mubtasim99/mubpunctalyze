"""
ARCHIVED: superseded by src/9_ddG_workflow.py, which reproduces every number and figure here and is configurable.
Kept for reference; run from the repo root as python src/archive/7b_ddG_analysis.py if needed.

Transfer free energies relative to WT: ATXN2 pull-in, MLLE self-partitioning, and their double difference.

Sign convention (Riback et al. 2020): dG_tr = -RT ln(PC), so
    ddG = dG_tr(variant) - dG_tr(WT) = -ln(PC_variant / PC_WT)      (in RT; from means of ln PC over cells)
    ddG > 0  ->  WEAKER partitioning than WT;   ddG < 0  ->  stronger.   Fold change PC/PC_WT = exp(-ddG).
    ddG(pull-in) = ATXN2 into MLLE puncta (coi2);  ddG(self) = MLLE into its own puncta (coi1)
    double difference ddddG = ddG(pull-in) - ddG(self) = -ln[(PC_ATXN2/PC_MLLE)_variant / (PC_ATXN2/PC_MLLE)_WT],
    computed per cell (both PCs come from the same puncta), so terms that move both channels together
    (punctum environment, density, optics) cancel and the interface-specific term is left.

Caveats (also printed under each figure):
    These are transfer free energies, not binding free energies. ddG(pull-in) approximates ddG_bind only if the
    mutation leaves the nonspecific (environment) term unchanged; ddG(self) shows it often does not. The double
    difference removes that term to first order, but stays an approximation until a solution Kd is measured
    for a few variants.

Uncertainty: 95% CIs by bootstrapping cells within each condition (WT resampled too), N_BOOT draws.
No-effect band: 95% CI of the benign control (benignM549V), the empirical null for 'no change'.
Tests vs WT: Mann-Whitney on per-cell ln PC (or per-cell ln ratio), Holm-corrected, as in 7_relative_partitioning.py.

Figures (results/ddG/):
    ddG_scatter                        lead figure: ddG(self) on x vs ddG(pull-in) on y, whole-cell method
    ddG_bars                           supplement: pull-in, self and double difference bars, fold-change axis, benign band
    ddG_atxn2_pullin / ddG_mlle_self   each term on its own
    ddG_double_difference              ranked double difference
    methods/ (every figure comparing dilute-phase definitions, each also as *_no_whole_cell, since the whole-cell
              dilute phase includes the nucleus while ATXN2 and MLLE are cytoplasmic):
        ddG_methods          all terms, variants on x, one dot per method
        A_keyed_dots         same, with each dot labelled by its method under the x-axis
        B_panels_<term>      one bar panel per method (variants on x), per term: pullin, self, double
        C_lines              methods on x, one line per variant (flat line = method-independent)
        ddG_scatter_methods  the ddG(self) vs ddG(pull-in) scatter for each method
        pullin_only/         ddG_methods, A, B and C with only ddG pull-in (ATXN2)
"""

import io
import os
import sys
import time
import importlib.util
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
from loguru import logger

spec = importlib.util.spec_from_file_location('relative_partitioning', 'src/7_relative_partitioning.py')
rp = importlib.util.module_from_spec(spec)
sys.modules['relative_partitioning'] = rp
spec.loader.exec_module(rp)  # also applies the GraphPad-style rcParams

# configuration
input_folder = 'results/summary_calculations/'
output_folder = 'results/archive/ddG_7b/'  # archived: superseded by src/9_ddG_workflow.py (identical numbers)
methods_subfolder = 'methods/'  # all dilute-phase-method comparison figures
pullin_subfolder = 'pullin_only/'  # inside methods/: the same layouts with only ddG pull-in (ATXN2)
reference_condition = rp.reference_condition
benign_condition = 'MLLE-benignM549V'
N_BOOT = 2000
CI = 95
# method label -> (per-cell csv, [(region label, column prefix)])
METHODS = {
    'whole cell': ('percell_puncta_features.csv', [(None, '')]),
    'dilute-phase band': ('percell_partition_local_band.csv', [(None, 'band_')]),
    'concentric shells': ('percell_partition_radial_shells.csv', [(r, f'shell_{r}_') for r in ('0-2.5px', '2.5-5px', '5-7.5px')]),
    'cumulative shells': ('percell_partition_cumulative_shells.csv', [(r, f'within_{r}_') for r in ('0-2.5px', '0-5px', '0-7.5px')]),
}
TERMS = {
    'pullin': ('ddG pull-in (ATXN2)', r'$\Delta\Delta G_{pull\text{-}in}$'),
    'self': ('ddG self (MLLE)', r'$\Delta\Delta G_{self}$'),
    'double': ('double difference', r'$\Delta\Delta G_{pull\text{-}in} - \Delta\Delta G_{self}$'),
}
# methods-figure variants: file suffix -> (methods left out, method whose benign CI is the no-effect band)
METHOD_FIGURES = {'': ((), 'whole cell'), '_no_whole_cell': (('whole cell',), 'dilute-phase band')}
METHOD_COLORS = {'whole cell': '#000000', 'dilute-phase band': '#1b9e77', 'concentric shells': '#7570b3', 'cumulative shells': '#d95f02'}
SIGN_NOTE = (r'Sign convention: $\Delta G_{tr} = -RT\,\ln PC$, so $\Delta\Delta G > 0$ = weaker partitioning than WT '
             r'(fold change $PC/PC_{WT} = e^{-\Delta\Delta G}$).')
CAVEAT_NOTE = (r'Transfer, not binding, free energies: $\Delta\Delta G_{pull\text{-}in} \approx \Delta\Delta G_{bind}$ only if the '
               r'nonspecific (environment) term is unchanged. The double difference cancels it to first order; '
               'it remains an approximation until a solution $K_d$ is measured for some variants.')
PULLIN_CAVEAT_NOTE = (r'Transfer, not binding, free energy: $\Delta\Delta G_{pull\text{-}in} \approx \Delta\Delta G_{bind}$ only if the '
                      'mutation leaves the nonspecific (punctum environment) term unchanged; this needs a solution $K_d$ '
                      'for some variants to confirm.')
BAND_NOTE = ' Grey band = 95% CI of benign M549V (empirical no-effect range).'

os.makedirs(output_folder, exist_ok=True)
logger.info('import ok')


def per_cell_logs(df, prefix):
    """Per-cell ln PC for both channels and their difference (pull-in - self ratio), finite cells only."""
    out = df[['image_name', 'cell_number', 'condition']].copy()
    out['ln_pullin'] = np.log(df[f'{prefix}coi2_partition_coeff'].where(df[f'{prefix}coi2_partition_coeff'] > 0))
    out['ln_self'] = np.log(df[f'{prefix}coi1_partition_coeff'].where(df[f'{prefix}coi1_partition_coeff'] > 0))
    out['ln_double'] = out['ln_pullin'] - out['ln_self']
    return out


def ddg_table(logs, order, rng):
    """ddG, bootstrap CI and Holm p vs WT, for every term and condition."""
    ref = logs[logs['condition'] == reference_condition]
    rows = []
    for term in TERMS:
        col = f'ln_{term}'
        r = ref[col].dropna().values
        boot_r = np.array([rng.choice(r, len(r)).mean() for _ in range(N_BOOT)])
        for cond in order:
            v = logs.loc[logs['condition'] == cond, col].dropna().values
            boot_v = np.array([rng.choice(v, len(v)).mean() for _ in range(N_BOOT)])
            boot = -(boot_v - boot_r)
            rows.append({'term': term, 'condition': cond, 'n_cells': len(v), 'ddG_RT': -(v.mean() - r.mean()),
                         'ci_low': np.percentile(boot, (100 - CI) / 2), 'ci_high': np.percentile(boot, 100 - (100 - CI) / 2),
                         'fold_change': np.exp(v.mean() - r.mean()),
                         'p_raw': mannwhitneyu(v, r).pvalue if cond != reference_condition else np.nan})
    out = pd.DataFrame(rows)
    for term in TERMS:
        m = (out['term'] == term) & (out['condition'] != reference_condition)
        out.loc[m, 'p_holm'] = rp.holm(out.loc[m, 'p_raw'])
    benign = out[out['condition'] == benign_condition].set_index('term')
    out['benign_low'] = out['term'].map(benign['ci_low'])
    out['benign_high'] = out['term'].map(benign['ci_high'])
    out['outside_benign_band'] = (out['ci_low'] > out['benign_high']) | (out['ci_high'] < out['benign_low'])
    return out


def colors_for(conds):
    """Colours tied to the condition, not its position, so re-ranked bars keep their colour."""
    canon = [c for c in rp.condition_order if c in set(conds)]
    lookup = dict(zip(canon, rp.bar_colors(canon)))
    return [lookup[c] for c in conds]


def fold_axis(ax):
    """Secondary right axis: fold change in PC relative to WT, exp(-ddG)."""
    sec = ax.secondary_yaxis('right', functions=(lambda g: np.exp(-np.asarray(g, float)), lambda f: -np.log(np.clip(np.asarray(f, float), 1e-9, None))))
    lo, hi = ax.get_ylim()
    ticks = [t for t in (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 10, 20) if np.exp(-hi) <= t <= np.exp(-lo)]
    sec.set_yticks(ticks, [f'{t:g}x' for t in ticks])
    sec.set_ylabel('fold change in PC vs WT')
    return sec


def benign_band(ax, t, horizontal=True):
    lo, hi = t['benign_low'].iloc[0], t['benign_high'].iloc[0]
    (ax.axhspan if horizontal else ax.axvspan)(lo, hi, color='#9e9e9e', alpha=0.25, lw=0, zorder=0)


def plot_term_bars(t, ax, title, order_by=None):
    t = t.set_index('condition').loc[order_by].reset_index() if order_by else t
    x = np.arange(len(t))
    benign_band(ax, t)
    ax.bar(x, t['ddG_RT'], width=0.7, color=colors_for(t['condition']), edgecolor='k', linewidth=2.5, zorder=2)
    ax.errorbar(x, t['ddG_RT'], yerr=[t['ddG_RT'] - t['ci_low'], t['ci_high'] - t['ddG_RT']], fmt='none', ecolor='k',
                elinewidth=1.5, capsize=5, capthick=1.5, zorder=3)
    ax.axhline(0, color='k', lw=2.5, zorder=1)
    span = max(abs(t['ci_low'].min()), abs(t['ci_high'].max()), 0.5)
    for i, row in t.iterrows():
        if row['condition'] != reference_condition:
            y = row['ci_high'] if row['ddG_RT'] >= 0 else row['ci_low']
            ax.text(i, y + (0.05 if row['ddG_RT'] >= 0 else -0.05) * span, rp.stars(row['p_holm']), ha='center',
                    va='bottom' if row['ddG_RT'] >= 0 else 'top', fontsize=10, fontweight='bold', zorder=5)
    ax.set_ylim(min(t['ci_low'].min(), 0) - 0.2 * span, max(t['ci_high'].max(), 0) + 0.2 * span)
    ax.set_ylabel(r'$\Delta\Delta G$ vs WT (RT)' + '\n(> 0 = weaker than WT)')
    rp.style_axis(ax, [c.replace('MLLE-', '') for c in t['condition']], title)
    fold_axis(ax)


def plot_scatter(t, ax, title, annotate=True):
    p = t[t['term'] == 'pullin'].set_index('condition')
    s = t[t['term'] == 'self'].set_index('condition')
    order = p.index.tolist()
    colors = dict(zip(order, colors_for(order)))
    # benign no-effect region in both dimensions
    ax.axvspan(s.loc[benign_condition, 'ci_low'], s.loc[benign_condition, 'ci_high'], color='#9e9e9e', alpha=0.18, lw=0, zorder=0)
    ax.axhspan(p.loc[benign_condition, 'ci_low'], p.loc[benign_condition, 'ci_high'], color='#9e9e9e', alpha=0.18, lw=0, zorder=0)
    lim = max(np.abs(np.r_[p['ci_low'], p['ci_high'], s['ci_low'], s['ci_high']]).max() * 1.15, 0.5)
    ax.plot([-lim, lim], [-lim, lim], color='k', ls=(0, (4, 3)), lw=1.5, zorder=1)
    ax.axhline(0, color='k', lw=1, zorder=1)
    ax.axvline(0, color='k', lw=1, zorder=1)
    for cond in order:
        ax.errorbar(s.loc[cond, 'ddG_RT'], p.loc[cond, 'ddG_RT'],
                    xerr=[[s.loc[cond, 'ddG_RT'] - s.loc[cond, 'ci_low']], [s.loc[cond, 'ci_high'] - s.loc[cond, 'ddG_RT']]],
                    yerr=[[p.loc[cond, 'ddG_RT'] - p.loc[cond, 'ci_low']], [p.loc[cond, 'ci_high'] - p.loc[cond, 'ddG_RT']]],
                    fmt='o', ms=12 if annotate else 8, mfc=colors[cond], mec='k', mew=1.5, ecolor='k', elinewidth=1.2, capsize=3, zorder=3)
        if annotate:
            ax.annotate(cond.replace('MLLE-', ''), (s.loc[cond, 'ddG_RT'], p.loc[cond, 'ddG_RT']), xytext=(9, 6),
                        textcoords='offset points', fontsize=11, fontweight='bold', zorder=4)
    if annotate:
        kw = dict(fontsize=9, fontweight='normal', color='#555555', bbox=dict(fc='w', ec='none', alpha=0.8, pad=1), zorder=2)
        ax.text(lim * 0.97, lim * 0.97, 'both weaker\n(environment)', ha='right', va='top', **kw)
        ax.text(-lim * 0.97, lim * 0.97, 'pull-in weaker, self stronger\n(interface-specific)', ha='left', va='top', **kw)
        ax.text(lim * 0.97, -lim * 0.97, 'self weaker,\npull-in stronger', ha='right', va='bottom', **kw)
        ax.text(-lim * 0.97, -lim * 0.97, 'both stronger', ha='left', va='bottom', **kw)
        ax.text(lim * 0.45, lim * 0.52, 'y = x: both terms\nmove together', fontsize=8, fontweight='normal', ha='center', va='bottom',
                rotation=45, rotation_mode='anchor', color='#333333', zorder=2)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')
    ax.set_xlabel(r'$\Delta\Delta G_{self}$ (MLLE, RT)' + '\n' + r'$\leftarrow$ stronger    weaker $\rightarrow$')
    ax.set_ylabel(r'$\Delta\Delta G_{pull\text{-}in}$ (ATXN2, RT)' + '\n' + r'$\leftarrow$ stronger    weaker $\rightarrow$')
    ax.set_title(title, pad=12)
    ax.spines[['top', 'right']].set_visible(False)


def caption(fig, y=-0.02, both=True, pullin_only=False, band=True):
    """Sign convention (+ benign band note), and the transfer-vs-binding caveat; pullin_only drops the double-difference text."""
    caveat = PULLIN_CAVEAT_NOTE if pullin_only else CAVEAT_NOTE
    text = SIGN_NOTE + (BAND_NOTE if band else '') + ('\n' + caveat if both else '')
    fig.text(0.01, y, text, fontsize=8, fontweight='normal', ha='left', va='top', wrap=True)


def save(fig, name, attempts=4):
    """Render in memory, then write in one go (retrying): OneDrive sync can time out slow streamed writes."""
    for ext in ('svg', 'png'):
        buf = io.BytesIO()
        fig.savefig(buf, format=ext, bbox_inches='tight', dpi=200)
        for attempt in range(attempts):
            try:
                with open(f'{output_folder}{name}.{ext}', 'wb') as fh:
                    fh.write(buf.getvalue())
                break
            except OSError as err:
                logger.warning(f'write {name}.{ext} failed ({err}); retry {attempt + 1}/{attempts}')
                time.sleep(2)
        else:
            raise OSError(f'could not write {name}.{ext}')
    plt.close(fig)


def method_code(label):
    """Short label for a dilute-phase definition, used under each dot / along the x-axis."""
    return (label.replace('whole cell', 'whole').replace('dilute-phase band', 'band')
            .replace('concentric shells ', 'ring ').replace('cumulative shells ', 'within ').replace('px', ''))


def plot_methods_keyed(table, labels, band_label, order, name, terms=tuple(TERMS)):
    """Version A: like ddG_methods, but every dot is labelled with its method under the x-axis."""
    variants = [c for c in order if c != reference_condition]
    n = len(labels)
    width = 0.84 / n
    fig, axs = plt.subplots(len(terms), 1, figsize=(2.6 * len(variants) + 1, 6.2 * len(terms)), constrained_layout=True, squeeze=False)
    axs = axs[:, 0]
    for ax, term in zip(axs, terms):
        t = table[table['term'] == term]
        null = t[(t['label'] == band_label) & (t['condition'] == benign_condition)].iloc[0]
        ax.axhspan(null['ci_low'], null['ci_high'], color='#9e9e9e', alpha=0.2, lw=0, zorder=0)
        ticks, ticklabels = [], []
        for k, lab in enumerate(labels):
            d = t[t['label'] == lab].set_index('condition').loc[variants]
            x = np.arange(len(variants)) - 0.42 + width * (k + 0.5)
            method = d['method'].iloc[0]
            first = next(l for l in labels if l.startswith(method))
            shade = 0.45 + 0.55 * (k - labels.index(first)) / 3 if method.endswith('shells') else 1
            ax.errorbar(x, d['ddG_RT'], yerr=[d['ddG_RT'] - d['ci_low'], d['ci_high'] - d['ddG_RT']], fmt='o', ms=7,
                        color=METHOD_COLORS[method], alpha=shade, mec='k', mew=0.6, elinewidth=1.2, capsize=2, zorder=3)
            for xi, (_, row) in zip(x, d.iterrows()):
                if row['p_holm'] >= 0.05:
                    ax.plot(xi, row['ddG_RT'], 'o', ms=7, mfc='w', mec=METHOD_COLORS[method], mew=1.5, zorder=4)
            ticks += list(x)
            ticklabels += [method_code(lab)] * len(x)
        for i in range(1, len(variants)):
            ax.axvline(i - 0.5, color='#dddddd', lw=1, zorder=0)
        ax.axhline(0, color='k', lw=2)
        ax.set_xticks(ticks, ticklabels, rotation=90, fontsize=8, fontweight='normal')
        ax.tick_params(axis='x', length=3, width=1)
        for i, v in enumerate(variants):
            ax.text(i, -0.30, v.replace('MLLE-', ''), transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=13)
        ax.set_xlim(-0.5, len(variants) - 0.5)
        ax.set_ylabel(r'$\Delta\Delta G$ vs WT (RT)')
        ax.set_title(f'{TERMS[term][0]}: each dot = one dilute-phase method (open = ns vs WT)', pad=10)
        ax.spines[['top', 'right']].set_visible(False)
        fold_axis(ax)
    caption(fig, y=-0.01, pullin_only=terms == ('pullin',))
    fig.text(0.01, -0.055, f'Grey band: benign M549V 95% CI ({band_label}). ring = concentric shell, within = cumulative shell (px from punctum edge).',
             fontsize=8, fontweight='normal', ha='left', va='top')
    save(fig, name)


def plot_methods_panels(table, labels, order, term, name):
    """Version B: one bar panel per method (variants on x), like the relative-PC bar grids; benign band per method."""
    rows = [[l for l in labels if not l.startswith(('concentric', 'cumulative'))],
            [l for l in labels if l.startswith('concentric')], [l for l in labels if l.startswith('cumulative')]]
    rows = [r for r in rows if r]
    ncols = max(len(r) for r in rows)
    fig, axs = plt.subplots(len(rows), ncols, figsize=(6.3 * ncols, 6.6 * len(rows)), constrained_layout=True, squeeze=False)
    for r, row in enumerate(rows):
        for ax in axs[r, len(row):]:
            ax.set_visible(False)
        for ax, lab in zip(axs[r], row):
            t = table[(table['label'] == lab) & (table['term'] == term)].reset_index(drop=True)
            plot_term_bars(t, ax, f'{TERMS[term][0]}\n{lab}')
    caption(fig, y=-0.005, both=term != 'self', pullin_only=term == 'pullin')
    save(fig, name)


def plot_methods_lines(table, labels, order, name, terms=tuple(TERMS)):
    """Version C: methods on the x-axis, one line per variant, so method-dependence reads as a sloped line."""
    variants = [c for c in order if c != reference_condition]
    colors = dict(zip(variants, colors_for(variants)))
    offsets = np.linspace(-0.18, 0.18, len(variants))
    x0 = np.arange(len(labels))
    fig, axs = plt.subplots(1, len(terms), figsize=(1.25 * len(labels) * len(terms) + 4, 6.8), constrained_layout=True, squeeze=False)
    axs = axs[0]
    for ax, term in zip(axs, terms):
        t = table[table['term'] == term]
        for off, v in zip(offsets, variants):
            d = t[t['condition'] == v].set_index('label').loc[labels]
            x = x0 + off
            ax.plot(x, d['ddG_RT'], '-', color=colors[v], lw=2.5, zorder=2)
            ax.plot(x, d['ddG_RT'], '-', color='k', lw=0.6, alpha=0.5, zorder=2)  # keeps pale variants visible
            ax.errorbar(x, d['ddG_RT'], yerr=[d['ddG_RT'] - d['ci_low'], d['ci_high'] - d['ddG_RT']], fmt='none', ecolor='#555555',
                        elinewidth=0.8, capsize=0, zorder=2)
            sig = d['p_holm'] < 0.05
            ax.scatter(x[sig], d['ddG_RT'][sig], s=60, color=colors[v], edgecolor='k', lw=1, zorder=3)
            ax.scatter(x[~sig], d['ddG_RT'][~sig], s=60, color='w', edgecolor=colors[v] if v != benign_condition else '#777777', lw=1.8, zorder=3)
        ax.axhline(0, color='k', lw=2, zorder=1)
        ax.set_xticks(x0, [method_code(l) for l in labels], rotation=45, ha='right', rotation_mode='anchor', fontsize=11)
        ax.set_xlim(-0.5, len(labels) - 0.5)
        ax.set_ylabel(r'$\Delta\Delta G$ vs WT (RT)')
        ax.set_title(f'{TERMS[term][0]}\n(filled = significant vs WT, open = ns)', pad=10)
        ax.spines[['top', 'right']].set_visible(False)
        fold_axis(ax)
    handles = [plt.Line2D([], [], color=colors[v], lw=2.5, marker='o', mfc=colors[v], mec='k', ms=8) for v in variants]
    fig.legend(handles, [v.replace('MLLE-', '') for v in variants], loc='outside right center', frameon=False, fontsize=11, title='variant')
    caption(fig, y=-0.02, pullin_only=terms == ('pullin',), band=False)
    fig.text(0.01, -0.075, 'x-axis: dilute-phase definition (ring = concentric shell, within = cumulative shell, px from punctum edge). '
             'A flat line means the result does not depend on the method; the benign control (grey) is the empirical null.',
             fontsize=8, fontweight='normal', ha='left', va='top')
    save(fig, name)


def plot_methods_strip(table, labels, band_label, order, name, terms=tuple(TERMS)):
    """Every term (rows) for every variant, one coloured point per dilute-phase definition; open = ns vs WT."""
    variants = [c for c in order if c != reference_condition]
    fig, axs = plt.subplots(len(terms), 1, figsize=(15, 5.3 * len(terms)), constrained_layout=True, squeeze=False)
    axs = axs[:, 0]
    width = 0.8 / len(labels)
    for ax, term in zip(axs, terms):
        t = table[table['term'] == term]
        null = t[(t['label'] == band_label) & (t['condition'] == benign_condition)].iloc[0]
        ax.axhspan(null['ci_low'], null['ci_high'], color='#9e9e9e', alpha=0.2, lw=0, zorder=0)
        for k, lab in enumerate(labels):
            d = t[t['label'] == lab].set_index('condition').loc[variants]
            x = np.arange(len(variants)) - 0.4 + width * (k + 0.5)
            method = d['method'].iloc[0]
            first = next(l for l in labels if l.startswith(method))
            shade = 0.45 + 0.55 * (k - labels.index(first)) / 3 if method.endswith('shells') else 1
            ax.errorbar(x, d['ddG_RT'], yerr=[d['ddG_RT'] - d['ci_low'], d['ci_high'] - d['ddG_RT']], fmt='o', ms=7,
                        color=METHOD_COLORS[method], alpha=shade, mec='k', mew=0.6, elinewidth=1.2, capsize=2, label=lab, zorder=3)
            for xi, (_, row) in zip(x, d.iterrows()):
                if row['p_holm'] >= 0.05:
                    ax.plot(xi, row['ddG_RT'], 'o', ms=7, mfc='w', mec=METHOD_COLORS[method], mew=1.5, zorder=4)  # open = ns
        ax.axhline(0, color='k', lw=2)
        ax.set_xticks(range(len(variants)), [v.replace('MLLE-', '') for v in variants])
        ax.set_ylabel(r'$\Delta\Delta G$ vs WT (RT)')
        ax.set_title(f"{TERMS[term][0]} across dilute-phase methods (open = ns vs WT)", pad=10)
        ax.spines[['top', 'right']].set_visible(False)
        fold_axis(ax)
    axs[0].legend(frameon=False, fontsize=9, ncol=4, loc='upper left')
    caption(fig, both=True, pullin_only=terms == ('pullin',))
    fig.text(0.01, -0.06, f'No-effect band: benign M549V 95% CI, {band_label} method.', fontsize=8, fontweight='normal', ha='left', va='top')
    save(fig, name)


def plot_methods_scatter(table, labels, order, name):
    """The ddG(self) vs ddG(pull-in) scatter, one panel per dilute-phase definition."""
    ncols = 4
    nrows = int(np.ceil(len(labels) / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 5.75 * nrows), constrained_layout=True, squeeze=False)
    for ax, lab in zip(axs.flat, labels):
        plot_scatter(table[table['label'] == lab], ax, lab, annotate=False)
        t = table[(table['label'] == lab) & (table['term'] == 'pullin')].set_index('condition')
        s = table[(table['label'] == lab) & (table['term'] == 'self')].set_index('condition')
        for cond in order:
            ax.annotate(cond.replace('MLLE-', ''), (s.loc[cond, 'ddG_RT'], t.loc[cond, 'ddG_RT']), xytext=(5, 4),
                        textcoords='offset points', fontsize=8, fontweight='normal')
    for ax in axs.flat[len(labels):]:
        ax.set_visible(False)
    caption(fig, y=-0.01)
    save(fig, name)


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    conditions = pd.read_csv(f'{input_folder}percell_puncta_features.csv')['condition'].unique().tolist()
    order = [c for c in rp.condition_order if c in conditions]

    tables = []
    for method, (fname, regions) in METHODS.items():
        df = pd.read_csv(f'{input_folder}{fname}')
        df = df[df['condition'].isin(order)]
        for region, prefix in regions:
            t = ddg_table(per_cell_logs(df, prefix), order, rng)
            t.insert(0, 'region', region or '')
            t.insert(0, 'method', method)
            tables.append(t)
            logger.info(f'{method} {region or ""}: done')
    table = pd.concat(tables, ignore_index=True)
    table['label'] = table['method'] + np.where(table['region'] != '', ' ' + table['region'], '')
    table.to_csv(f'{output_folder}ddG_all_methods.csv', index=False)
    main = table[table['method'] == 'whole cell']

    # lead figure: scatter
    fig, ax = plt.subplots(figsize=(8, 8.5), constrained_layout=True)
    plot_scatter(main, ax, 'ATXN2 pull-in vs MLLE self-partitioning\n(whole-cell dilute phase)')
    caption(fig)
    save(fig, 'ddG_scatter')

    # supplement: three bar panels, ranked double difference
    double_rank = main[main['term'] == 'double'].sort_values('ddG_RT', ascending=False)['condition'].tolist()
    fig, axs = plt.subplots(1, 3, figsize=(18, 6.8), constrained_layout=True)
    for ax, term in zip(axs, TERMS):
        plot_term_bars(main[main['term'] == term].reset_index(drop=True), ax, TERMS[term][0], order_by=double_rank if term == 'double' else None)
    caption(fig)
    save(fig, 'ddG_bars')

    for term, name in [('pullin', 'ddG_atxn2_pullin'), ('self', 'ddG_mlle_self'), ('double', 'ddG_double_difference')]:
        fig, ax = plt.subplots(figsize=(6.5, 6.8), constrained_layout=True)
        plot_term_bars(main[main['term'] == term].reset_index(drop=True), ax, TERMS[term][0] + ' (whole cell)',
                       order_by=double_rank if term == 'double' else None)
        caption(fig, both=term != 'self', pullin_only=term == 'pullin')
        save(fig, name)

    # every term across dilute-phase methods; again without whole cell (its dilute phase includes the nucleus,
    # while ATXN2 and MLLE are cytoplasmic), using the dilute-phase band's benign CI as the no-effect band
    all_labels = table['label'].unique().tolist()
    os.makedirs(f'{output_folder}{methods_subfolder}{pullin_subfolder}', exist_ok=True)
    for suffix, (excluded, band_label) in METHOD_FIGURES.items():
        labels = [l for l in all_labels if table.loc[table['label'] == l, 'method'].iloc[0] not in excluded]
        m = methods_subfolder
        plot_methods_strip(table, labels, band_label, order, f'{m}ddG_methods{suffix}')
        plot_methods_keyed(table, labels, band_label, order, f'{m}A_keyed_dots{suffix}')
        for term in TERMS:
            plot_methods_panels(table, labels, order, term, f'{m}B_panels_{term}{suffix}')
        plot_methods_lines(table, labels, order, f'{m}C_lines{suffix}')
        # ATXN2 pull-in only
        p = f'{m}{pullin_subfolder}'
        plot_methods_strip(table, labels, band_label, order, f'{p}ddG_methods_pullin{suffix}', terms=('pullin',))
        plot_methods_keyed(table, labels, band_label, order, f'{p}A_keyed_dots_pullin{suffix}', terms=('pullin',))
        plot_methods_panels(table, labels, order, 'pullin', f'{p}B_panels_pullin{suffix}')
        plot_methods_lines(table, labels, order, f'{p}C_lines_pullin{suffix}', terms=('pullin',))
        plot_methods_scatter(table, labels, order, f'{m}ddG_scatter_methods{suffix}')

    show = table[table['condition'] != reference_condition].pivot_table(index=['label', 'condition'], columns='term', values='ddG_RT').round(2)
    logger.info('\n' + show.to_string())
    logger.info('\n' + main[['term', 'condition', 'ddG_RT', 'ci_low', 'ci_high', 'fold_change', 'p_holm', 'outside_benign_band']].round(3).to_string(index=False))
