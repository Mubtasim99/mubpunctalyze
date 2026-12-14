"""
Reusable ddG workflow: transfer free energies vs a reference condition, across dilute-phase methods.

Standalone version of 7b_ddG_analysis.py. Everything specific to a data set lives in the CONFIGURATION block,
so the same figures can be made for other data by editing that block only. Input: per-cell CSVs (one per
dilute-phase method) with a condition column, cell id columns and one partition-coefficient column per channel,
as written by 4_puncta_detection.py / 4a / 4b / 4c (then 5_puncta_percell_calculations.py for the whole-cell file).

Sign convention (Riback et al. 2020): dG_tr = -RT ln(PC), so
    ddG = -ln(PC_condition / PC_reference)   (in RT; from means of ln PC over cells)
    ddG > 0 -> WEAKER partitioning than the reference; fold change PC/PC_ref = exp(-ddG).
    'pullin' = the client channel measured in the scaffold puncta; 'self' = the scaffold channel itself.
    double difference = ddG(pullin) - ddG(self), computed per cell, so terms that move both channels together
    (punctum environment, density, optics) cancel. Needs both channels; with one channel it is skipped.
Uncertainty: 95% CI by bootstrapping cells within each condition (reference resampled too).
No-effect band: 95% CI of a null condition. NULL_CONTROLS makes one full set of ddG figures per null:
    the benign control (empirical no-effect range) in benign_band/, and the reference's own CI in wt_band/.
Tests vs reference: Mann-Whitney on per-cell ln PC (or ln ratio), Holm-corrected per term and method.

Figures (OUTPUT_FOLDER = results/ddG/):
    benign_band/, wt_band/   one complete ddG set per entry of NULL_CONTROLS (only the grey band differs):
        ddG_scatter, ddG_bars, ddG_<client>_pullin, ddG_<scaffold>_self, ddG_double_difference   (MAIN_METHOD)
        methods/      ddG_methods, A_keyed_dots, B_panels_<term>, C_lines, ddG_scatter_methods
        methods/pullin_only/   ddG_methods, A, B, C for the pull-in term only
        every methods figure is also made for each entry of METHOD_FIGURES (e.g. *_no_whole_cell)
        ddG_all_methods.csv    every number
    dG_absolute/   absolute dG_tr = -ln PC per condition (vs PC = 1, no partitioning), not relative to the reference:
          dG_bars (MAIN_METHOD; dashed line = reference, so bar-to-line gap = ddG), dG_scatter,
          dG_panels_<term> (one panel per method), dG_lines (methods on x), dG_all_methods.csv
"""

import io
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, wilcoxon
from loguru import logger

# ============================== CONFIGURATION ==============================
INPUT_FOLDER = 'results/summary_calculations/'
OUTPUT_FOLDER = 'results/ddG/'
METHODS_SUBFOLDER = 'methods/'
DG_SUBFOLDER = 'dG_absolute/'  # absolute dG_tr (vs PC = 1) figures
PULLIN_SUBFOLDER = 'pullin_only/'  # inside METHODS_SUBFOLDER

CONDITION_COL = 'condition'
CELL_ID_COLS = ['image_name', 'cell_number']
REFERENCE = 'MLLE-WT'  # ddG = 0
CONTROL_CONDITIONS = ['MLLE-benignM549V']  # non-pathogenic controls, drawn light grey
# no-effect band: output subfolder -> condition whose 95% ddG CI is drawn as the grey band (None = no band).
# '' would write to OUTPUT_FOLDER itself; using REFERENCE draws the reference's own sampling noise (its CI around 0).
NULL_CONTROLS = {'benign_band/': 'MLLE-benignM549V', 'wt_band/': 'MLLE-WT'}
NULL_CONTROL = next(iter(NULL_CONTROLS.values()))  # the one in use; set per figure set in the main block
CONDITION_ORDER = ['MLLE-WT', 'MLLE-benignM549V', 'MLLE-P555del', 'MLLE-L562S', 'MLLE-G563S', 'MLLE-E564G', 'MLLE-AV612,613DEL']
# None = reference first, then the rest alphabetically; conditions not listed are appended
LABEL_STRIP = 'MLLE-'  # removed from condition names on axes

# term -> channel column token in the PC column name, and display names. Leave out 'self' for one-channel data.
CHANNELS = {
    'pullin': {'column': 'coi2', 'name': 'ATXN2'},  # client, measured in the scaffold puncta
    'self': {'column': 'coi1', 'name': 'MLLE'},  # scaffold, its own puncta
}
PC_COLUMN = '{prefix}{channel}_partition_coeff'  # per-cell PC column template

# method label -> (per-cell csv in INPUT_FOLDER, [(region label or None, column prefix)])
METHODS = {
    'whole cell': ('percell_puncta_features.csv', [(None, '')]),
    'dilute-phase band': ('percell_partition_local_band.csv', [(None, 'band_')]),
    'concentric shells': ('percell_partition_radial_shells.csv', [(r, f'shell_{r}_') for r in ('0-2.5px', '2.5-5px', '5-7.5px')]),
    'cumulative shells': ('percell_partition_cumulative_shells.csv', [(r, f'within_{r}_') for r in ('0-2.5px', '0-5px', '0-7.5px')]),
}
MAIN_METHOD = 'whole cell'  # method used for the main (non-methods) figures, e.g. 'dilute-phase band'
# methods-figure variants: file suffix -> (methods left out, method whose NULL_CONTROL CI is the no-effect band)
METHOD_FIGURES = {'': ((), 'whole cell'), '_no_whole_cell': (('whole cell',), 'dilute-phase band')}
METHOD_COLORS = {'whole cell': '#000000', 'dilute-phase band': '#1b9e77', 'concentric shells': '#7570b3', 'cumulative shells': '#d95f02'}
METHOD_CODES = {'whole cell': 'whole', 'dilute-phase band': 'band', 'concentric shells': 'ring', 'cumulative shells': 'within'}
METHOD_NOTE = 'ring = concentric shell, within = cumulative shell (px from punctum edge).'

REF_COLOR, CONTROL_COLOR = '#808080', '#d9d9d9'
MUTANT_RAMP = ['#f9e0e0', '#f0b4b4', '#e78a8a', '#e06666', '#d64545', '#b83232']  # light -> dark; extended from Reds if needed
N_BOOT = 2000
CI = 95
SEED = 0
# ===========================================================================

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 14, 'font.weight': 'bold', 'axes.labelweight': 'bold', 'axes.titleweight': 'bold',
    'axes.linewidth': 2.5, 'xtick.major.width': 2.5, 'ytick.major.width': 2.5,
    'xtick.major.size': 6, 'ytick.major.size': 6, 'svg.fonttype': 'none',
})

CLIENT = CHANNELS['pullin']['name']
SCAFFOLD = CHANNELS['self']['name'] if 'self' in CHANNELS else None
REF_SHORT = REFERENCE.replace(LABEL_STRIP, '')
TERMS = {'pullin': f'ddG pull-in ({CLIENT})'}
if SCAFFOLD:
    TERMS.update({'self': f'ddG self ({SCAFFOLD})', 'double': 'double difference'})
SIGN_NOTE = (rf'Sign convention: $\Delta G_{{tr}} = -RT\,\ln PC$, so $\Delta\Delta G > 0$ = weaker partitioning than {REF_SHORT} '
             rf'(fold change $PC/PC_{{ref}} = e^{{-\Delta\Delta G}}$).')
def band_note():
    if not NULL_CONTROL:
        return ''
    if NULL_CONTROL == REFERENCE:
        return f' Grey band = 95% CI of {REF_SHORT} itself (sampling noise of the reference).'
    return f' Grey band = 95% CI of {NULL_CONTROL.replace(LABEL_STRIP, "")} (empirical no-effect range).'
CAVEAT_NOTE = (r'Transfer, not binding, free energies: $\Delta\Delta G_{pull\text{-}in} \approx \Delta\Delta G_{bind}$ only if the '
               r'nonspecific (environment) term is unchanged. The double difference cancels it to first order; '
               'it remains an approximation until a solution $K_d$ is measured for some conditions.')
PULLIN_CAVEAT_NOTE = (r'Transfer, not binding, free energy: $\Delta\Delta G_{pull\text{-}in} \approx \Delta\Delta G_{bind}$ only if the '
                      'mutation leaves the nonspecific (punctum environment) term unchanged; this needs a solution $K_d$ '
                      'for some conditions to confirm.')

os.makedirs(f'{OUTPUT_FOLDER}{DG_SUBFOLDER}', exist_ok=True)  # per-band folders are made in the main block
logger.info('import ok')


# ---------------- statistics ----------------
def holm(pvals):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj, running = np.empty_like(p), 0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def stars(p):
    return 'ns' if not np.isfinite(p) else '****' if p < 1e-4 else '***' if p < 1e-3 else '**' if p < 1e-2 else '*' if p < 0.05 else 'ns'


def per_cell_logs(df, prefix):
    """Per-cell ln PC per channel, and ln(PC_pullin / PC_self) for the double difference."""
    out = df[CELL_ID_COLS + [CONDITION_COL]].rename(columns={CONDITION_COL: 'condition'})
    for term, ch in CHANNELS.items():
        pc = df[PC_COLUMN.format(prefix=prefix, channel=ch['column'])]
        out[f'ln_{term}'] = np.log(pc.where(pc > 0))
    if SCAFFOLD:
        out['ln_double'] = out['ln_pullin'] - out['ln_self']
    return out


def ddg_table(logs, order, rng):
    """ddG, bootstrap CI and Holm p vs the reference, for every term and condition."""
    ref = logs[logs['condition'] == REFERENCE]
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
                         'p_raw': mannwhitneyu(v, r).pvalue if cond != REFERENCE else np.nan})
    out = pd.DataFrame(rows)
    for term in TERMS:
        m = (out['term'] == term) & (out['condition'] != REFERENCE)
        out.loc[m, 'p_holm'] = holm(out.loc[m, 'p_raw'])
    return out


def add_null_band(table, null_control):
    """Columns for the no-effect band: the null control's 95% CI per method and term, and whether each CI is outside it."""
    table = table.copy()
    if not null_control:
        table['null_low'] = table['null_high'] = np.nan
        table['outside_null_band'] = np.nan
        return table
    null = table[table['condition'] == null_control].set_index(['label', 'term'])
    key = pd.MultiIndex.from_frame(table[['label', 'term']])
    table['null_low'] = null['ci_low'].reindex(key).values
    table['null_high'] = null['ci_high'].reindex(key).values
    table['outside_null_band'] = (table['ci_low'] > table['null_high']) | (table['ci_high'] < table['null_low'])
    return table


# ---------------- styling helpers ----------------
def short(cond):
    return cond.replace(LABEL_STRIP, '')


def condition_colors(order):
    """Colour per condition: reference grey, null control light grey, others a light -> dark ramp."""
    others = [c for c in order if c != REFERENCE and c not in CONTROL_CONDITIONS]
    ramp = MUTANT_RAMP if len(others) <= len(MUTANT_RAMP) else [plt.cm.Reds(x) for x in np.linspace(0.15, 0.85, len(others))]
    lookup = dict(zip(others, ramp))
    lookup[REFERENCE] = REF_COLOR
    for c in CONTROL_CONDITIONS:
        lookup[c] = CONTROL_COLOR
    return lookup


def method_color(method):
    if method not in METHOD_COLORS:
        METHOD_COLORS[method] = plt.cm.tab10(len(METHOD_COLORS) % 10)
    return METHOD_COLORS[method]


def method_code(label, method, region):
    return f"{METHOD_CODES.get(method, method)}{'' if not region else ' ' + region.replace('px', '')}"


def style_axis(ax, labels, title):
    ax.set_xticks(np.arange(len(labels)), labels, rotation=45, ha='right', rotation_mode='anchor')
    ax.set_title(title, pad=20)
    ax.spines[['top', 'right']].set_visible(False)


def fold_axis(ax):
    """Secondary right axis: fold change in PC relative to the reference, exp(-ddG)."""
    sec = ax.secondary_yaxis('right', functions=(lambda g: np.exp(-np.asarray(g, float)),
                                                 lambda f: -np.log(np.clip(np.asarray(f, float), 1e-9, None))))
    lo, hi = ax.get_ylim()
    ticks = [t for t in (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 10, 20) if np.exp(-hi) <= t <= np.exp(-lo)]
    sec.set_yticks(ticks, [f'{t:g}x' for t in ticks])
    sec.set_ylabel(f'fold change in PC vs {REF_SHORT}')
    return sec


def null_band(ax, lo, hi, alpha=0.25, vertical=False):
    if np.isfinite(lo) and np.isfinite(hi):
        (ax.axvspan if vertical else ax.axhspan)(lo, hi, color='#9e9e9e', alpha=alpha, lw=0, zorder=0)


def caption(fig, y=-0.02, both=True, pullin_only=False, band=True):
    caveat = PULLIN_CAVEAT_NOTE if (pullin_only or not SCAFFOLD) else CAVEAT_NOTE
    fig.text(0.01, y, SIGN_NOTE + (band_note() if band else '') + ('\n' + caveat if both else ''),
             fontsize=8, fontweight='normal', ha='left', va='top', wrap=True)


def save(fig, name, attempts=4):
    """Render in memory, then write in one go (retrying): synced folders can time out slow streamed writes."""
    for ext in ('svg', 'png'):
        buf = io.BytesIO()
        fig.savefig(buf, format=ext, bbox_inches='tight', dpi=200)
        for attempt in range(attempts):
            try:
                with open(f'{OUTPUT_FOLDER}{name}.{ext}', 'wb') as fh:
                    fh.write(buf.getvalue())
                break
            except OSError as err:
                logger.warning(f'write {name}.{ext} failed ({err}); retry {attempt + 1}/{attempts}')
                time.sleep(2)
        else:
            raise OSError(f'could not write {name}.{ext}')
    plt.close(fig)


# ---------------- figures ----------------
def plot_term_bars(t, ax, title, colors, order_by=None):
    """Bars = ddG per condition with bootstrap CI, stars vs reference, null band, fold-change axis."""
    t = t.set_index('condition').loc[order_by].reset_index() if order_by else t
    x = np.arange(len(t))
    null_band(ax, t['null_low'].iloc[0], t['null_high'].iloc[0])
    ax.bar(x, t['ddG_RT'], width=0.7, color=[colors[c] for c in t['condition']], edgecolor='k', linewidth=2.5, zorder=2)
    ax.errorbar(x, t['ddG_RT'], yerr=[t['ddG_RT'] - t['ci_low'], t['ci_high'] - t['ddG_RT']], fmt='none', ecolor='k',
                elinewidth=1.5, capsize=5, capthick=1.5, zorder=3)
    ax.axhline(0, color='k', lw=2.5, zorder=1)
    span = max(abs(t['ci_low'].min()), abs(t['ci_high'].max()), 0.5)
    for i, row in t.iterrows():
        if row['condition'] != REFERENCE:
            up = row['ddG_RT'] >= 0
            ax.text(i, (row['ci_high'] if up else row['ci_low']) + (0.05 if up else -0.05) * span, stars(row['p_holm']),
                    ha='center', va='bottom' if up else 'top', fontsize=10, fontweight='bold', zorder=5)
    ax.set_ylim(min(t['ci_low'].min(), 0) - 0.2 * span, max(t['ci_high'].max(), 0) + 0.2 * span)
    ax.set_ylabel(rf'$\Delta\Delta G$ vs {REF_SHORT} (RT)' + f'\n(> 0 = weaker than {REF_SHORT})')
    style_axis(ax, [short(c) for c in t['condition']], title)
    fold_axis(ax)


def plot_scatter(t, ax, title, colors, annotate=True, small_labels=False):
    """ddG(self) on x vs ddG(pull-in) on y; diagonal = both terms move together."""
    p = t[t['term'] == 'pullin'].set_index('condition')
    s = t[t['term'] == 'self'].set_index('condition')
    if NULL_CONTROL and NULL_CONTROL in s.index:
        null_band(ax, s.loc[NULL_CONTROL, 'ci_low'], s.loc[NULL_CONTROL, 'ci_high'], alpha=0.18, vertical=True)
        null_band(ax, p.loc[NULL_CONTROL, 'ci_low'], p.loc[NULL_CONTROL, 'ci_high'], alpha=0.18)
    lim = max(np.abs(np.r_[p['ci_low'], p['ci_high'], s['ci_low'], s['ci_high']]).max() * 1.15, 0.5)
    ax.plot([-lim, lim], [-lim, lim], color='k', ls=(0, (4, 3)), lw=1.5, zorder=1)
    ax.axhline(0, color='k', lw=1, zorder=1)
    ax.axvline(0, color='k', lw=1, zorder=1)
    for cond in p.index:
        ax.errorbar(s.loc[cond, 'ddG_RT'], p.loc[cond, 'ddG_RT'],
                    xerr=[[s.loc[cond, 'ddG_RT'] - s.loc[cond, 'ci_low']], [s.loc[cond, 'ci_high'] - s.loc[cond, 'ddG_RT']]],
                    yerr=[[p.loc[cond, 'ddG_RT'] - p.loc[cond, 'ci_low']], [p.loc[cond, 'ci_high'] - p.loc[cond, 'ddG_RT']]],
                    fmt='o', ms=12 if annotate else 8, mfc=colors[cond], mec='k', mew=1.5, ecolor='k', elinewidth=1.2, capsize=3, zorder=3)
        if annotate or small_labels:
            ax.annotate(short(cond), (s.loc[cond, 'ddG_RT'], p.loc[cond, 'ddG_RT']), xytext=(9, 6) if annotate else (5, 4),
                        textcoords='offset points', fontsize=11 if annotate else 8, fontweight='bold' if annotate else 'normal', zorder=4)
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
    ax.set_xlabel(rf'$\Delta\Delta G_{{self}}$ ({SCAFFOLD}, RT)' + '\n' + r'$\leftarrow$ stronger    weaker $\rightarrow$')
    ax.set_ylabel(rf'$\Delta\Delta G_{{pull\text{{-}}in}}$ ({CLIENT}, RT)' + '\n' + r'$\leftarrow$ stronger    weaker $\rightarrow$')
    ax.set_title(title, pad=12)
    ax.spines[['top', 'right']].set_visible(False)


def dot_style(labels, info, k):
    """Colour and alpha for method k: method colour, lighter for inner regions of a multi-region method."""
    method, _ = info[labels[k]]
    same = [l for l in labels if info[l][0] == method]
    alpha = 0.45 + 0.55 * same.index(labels[k]) / max(len(same) - 1, 1) if len(same) > 1 else 1
    return method_color(method), alpha


def methods_dots(ax, t, labels, info, variants, width, offset):
    """One dot per method per variant, CI bars, open = ns."""
    ticks = []
    for k, lab in enumerate(labels):
        d = t[t['label'] == lab].set_index('condition').loc[variants]
        x = np.arange(len(variants)) - offset + width * (k + 0.5)
        color, alpha = dot_style(labels, info, k)
        ax.errorbar(x, d['ddG_RT'], yerr=[d['ddG_RT'] - d['ci_low'], d['ci_high'] - d['ddG_RT']], fmt='o', ms=7,
                    color=color, alpha=alpha, mec='k', mew=0.6, elinewidth=1.2, capsize=2, label=lab, zorder=3)
        for xi, (_, row) in zip(x, d.iterrows()):
            if row['p_holm'] >= 0.05:
                ax.plot(xi, row['ddG_RT'], 'o', ms=7, mfc='w', mec=color, mew=1.5, zorder=4)
        ticks.append(x)
    return ticks


def plot_methods_strip(table, labels, info, band_label, variants, name, terms):
    fig, axs = plt.subplots(len(terms), 1, figsize=(15, 5.3 * len(terms)), constrained_layout=True, squeeze=False)
    for ax, term in zip(axs[:, 0], terms):
        t = table[table['term'] == term]
        n = t[t['label'] == band_label]
        null_band(ax, n['null_low'].iloc[0], n['null_high'].iloc[0], alpha=0.2)
        methods_dots(ax, t, labels, info, variants, 0.8 / len(labels), 0.4)
        ax.axhline(0, color='k', lw=2)
        ax.set_xticks(range(len(variants)), [short(v) for v in variants])
        ax.set_ylabel(rf'$\Delta\Delta G$ vs {REF_SHORT} (RT)')
        ax.set_title(f'{TERMS[term]} across dilute-phase methods (open = ns vs {REF_SHORT})', pad=10)
        ax.spines[['top', 'right']].set_visible(False)
        fold_axis(ax)
    axs[0, 0].legend(frameon=False, fontsize=9, ncol=4, loc='upper left')
    caption(fig, pullin_only=terms == ('pullin',))
    fig.text(0.01, -0.06, f'No-effect band from the {band_label} method.', fontsize=8, fontweight='normal', ha='left', va='top')
    save(fig, name)


def plot_methods_keyed(table, labels, info, band_label, variants, name, terms):
    """Version A: one dot per method, each labelled under the x-axis."""
    fig, axs = plt.subplots(len(terms), 1, figsize=(2.6 * len(variants) + 1, 6.2 * len(terms)), constrained_layout=True, squeeze=False)
    for ax, term in zip(axs[:, 0], terms):
        t = table[table['term'] == term]
        n = t[t['label'] == band_label]
        null_band(ax, n['null_low'].iloc[0], n['null_high'].iloc[0], alpha=0.2)
        xs = methods_dots(ax, t, labels, info, variants, 0.84 / len(labels), 0.42)
        ax.set_xticks(np.concatenate(xs), [method_code(l, *info[l]) for l in labels for _ in variants], rotation=90, fontsize=8, fontweight='normal')
        ax.tick_params(axis='x', length=3, width=1)
        for i in range(1, len(variants)):
            ax.axvline(i - 0.5, color='#dddddd', lw=1, zorder=0)
        for i, v in enumerate(variants):
            ax.text(i, -0.30, short(v), transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=13)
        ax.axhline(0, color='k', lw=2)
        ax.set_xlim(-0.5, len(variants) - 0.5)
        ax.set_ylabel(rf'$\Delta\Delta G$ vs {REF_SHORT} (RT)')
        ax.set_title(f'{TERMS[term]}: each dot = one dilute-phase method (open = ns vs {REF_SHORT})', pad=10)
        ax.spines[['top', 'right']].set_visible(False)
        fold_axis(ax)
    caption(fig, y=-0.01, pullin_only=terms == ('pullin',))
    fig.text(0.01, -0.055, f'No-effect band from the {band_label} method. {METHOD_NOTE}', fontsize=8, fontweight='normal', ha='left', va='top')
    save(fig, name)


def plot_methods_panels(table, labels, info, term, colors, name):
    """Version B: one bar panel per method. Row 1 = single-region methods, then one row per multi-region method."""
    methods = list(dict.fromkeys(info[l][0] for l in labels))
    multi = [m for m in methods if sum(info[l][0] == m for l in labels) > 1]
    rows = [[l for l in labels if info[l][0] not in multi]] + [[l for l in labels if info[l][0] == m] for m in multi]
    rows = [r for r in rows if r]
    ncols = max(len(r) for r in rows)
    fig, axs = plt.subplots(len(rows), ncols, figsize=(6.3 * ncols, 6.6 * len(rows)), constrained_layout=True, squeeze=False)
    for r, row in enumerate(rows):
        for ax in axs[r, len(row):]:
            ax.set_visible(False)
        for ax, lab in zip(axs[r], row):
            plot_term_bars(table[(table['label'] == lab) & (table['term'] == term)].reset_index(drop=True), ax, f'{TERMS[term]}\n{lab}', colors)
    caption(fig, y=-0.005, both=term != 'self', pullin_only=term == 'pullin')
    save(fig, name)


def plot_methods_lines(table, labels, info, variants, colors, name, terms):
    """Version C: methods on x, one line per condition; a flat line = method-independent."""
    offsets = np.linspace(-0.18, 0.18, len(variants))
    x0 = np.arange(len(labels))
    fig, axs = plt.subplots(1, len(terms), figsize=(1.25 * len(labels) * len(terms) + 4, 6.8), constrained_layout=True, squeeze=False)
    for ax, term in zip(axs[0], terms):
        t = table[table['term'] == term]
        for off, v in zip(offsets, variants):
            d = t[t['condition'] == v].set_index('label').loc[labels]
            x = x0 + off
            ax.plot(x, d['ddG_RT'], '-', color=colors[v], lw=2.5, zorder=2)
            ax.plot(x, d['ddG_RT'], '-', color='k', lw=0.6, alpha=0.5, zorder=2)
            ax.errorbar(x, d['ddG_RT'], yerr=[d['ddG_RT'] - d['ci_low'], d['ci_high'] - d['ddG_RT']], fmt='none', ecolor='#555555', elinewidth=0.8, zorder=2)
            sig = (d['p_holm'] < 0.05).values
            ax.scatter(x[sig], d['ddG_RT'][sig], s=60, color=colors[v], edgecolor='k', lw=1, zorder=3)
            ax.scatter(x[~sig], d['ddG_RT'][~sig], s=60, color='w', edgecolor=colors[v] if v not in CONTROL_CONDITIONS else '#777777', lw=1.8, zorder=3)
        ax.axhline(0, color='k', lw=2, zorder=1)
        ax.set_xticks(x0, [method_code(l, *info[l]) for l in labels], rotation=45, ha='right', rotation_mode='anchor', fontsize=11)
        ax.set_xlim(-0.5, len(labels) - 0.5)
        ax.set_ylabel(rf'$\Delta\Delta G$ vs {REF_SHORT} (RT)')
        ax.set_title(f'{TERMS[term]}\n(filled = significant vs {REF_SHORT}, open = ns)', pad=10)
        ax.spines[['top', 'right']].set_visible(False)
        fold_axis(ax)
    handles = [plt.Line2D([], [], color=colors[v], lw=2.5, marker='o', mfc=colors[v], mec='k', ms=8) for v in variants]
    fig.legend(handles, [short(v) for v in variants], loc='outside right center', frameon=False, fontsize=11, title='condition')
    caption(fig, y=-0.02, pullin_only=terms == ('pullin',), band=False)
    fig.text(0.01, -0.075, f'x-axis: dilute-phase definition. {METHOD_NOTE} A flat line means the result does not depend on the method.',
             fontsize=8, fontweight='normal', ha='left', va='top')
    save(fig, name)


def plot_methods_scatter(table, labels, colors, name):
    ncols = 4
    nrows = int(np.ceil(len(labels) / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 5.75 * nrows), constrained_layout=True, squeeze=False)
    for ax, lab in zip(axs.flat, labels):
        plot_scatter(table[table['label'] == lab], ax, lab, colors, annotate=False, small_labels=True)
    for ax in axs.flat[len(labels):]:
        ax.set_visible(False)
    caption(fig, y=-0.01)
    save(fig, name)


# ---------------- main ----------------
def condition_order(conditions):
    if CONDITION_ORDER:
        listed = [c for c in CONDITION_ORDER if c in conditions]
        return listed + sorted(c for c in conditions if c not in listed)
    return [REFERENCE] + sorted(c for c in conditions if c != REFERENCE)


# ---------------- absolute dG (vs PC = 1) ----------------
DG_TERMS = {'pullin': f'dG pull-in ({CLIENT})', **({'self': f'dG self ({SCAFFOLD})'} if SCAFFOLD else {})}
DG_SIGN_NOTE = (r'$\Delta G_{tr} = -RT\,\ln PC$ (absolute, vs no partitioning, PC = 1): $\Delta G < 0$ = enriched in puncta, '
                rf'$> 0$ = excluded. Dashed line = {REF_SHORT}; the gap between a bar and that line is $\Delta\Delta G$. '
                'Stars: one-sample Wilcoxon of ln PC vs 0 (PC = 1), Holm-corrected; bars = mean over cells, 95% bootstrap CI, dots = cells.')


def dg_table(logs, order, rng):
    """Absolute dG_tr = -ln PC per condition (mean over cells), bootstrap CI, Wilcoxon vs PC = 1 (Holm)."""
    rows = []
    for term in DG_TERMS:
        for cond in order:
            v = -logs.loc[logs['condition'] == cond, f'ln_{term}'].dropna().values
            boot = np.array([rng.choice(v, len(v)).mean() for _ in range(N_BOOT)])
            rows.append({'term': term, 'condition': cond, 'n_cells': len(v), 'dG_RT': v.mean(),
                         'ci_low': np.percentile(boot, (100 - CI) / 2), 'ci_high': np.percentile(boot, 100 - (100 - CI) / 2),
                         'pc_geomean': np.exp(-v.mean()), 'p_raw': wilcoxon(v).pvalue if len(v) >= 6 else np.nan})
    out = pd.DataFrame(rows)
    for term in DG_TERMS:
        m = (out['term'] == term) & out['p_raw'].notna()
        out.loc[m, 'p_holm'] = holm(out.loc[m, 'p_raw'])
    return out


def pc_axis(ax):
    """Secondary right axis: the PC that a dG corresponds to, exp(-dG)."""
    sec = ax.secondary_yaxis('right', functions=(lambda g: np.exp(-np.asarray(g, float)),
                                                 lambda f: -np.log(np.clip(np.asarray(f, float), 1e-9, None))))
    lo, hi = ax.get_ylim()
    ticks = [t for t in (0.25, 0.5, 1, 2, 5, 10, 20, 50, 100) if np.exp(-hi) <= t <= np.exp(-lo)]
    sec.set_yticks(ticks, [f'{t:g}' for t in ticks])
    sec.set_ylabel('partition coefficient (PC)')
    return sec


def plot_dg_bars(t, cell_logs, term, ax, title, colors):
    """Bars = mean dG per condition with CI; faint dots = cells; dashed line = reference dG."""
    rng = np.random.default_rng(0)
    x = np.arange(len(t))
    ax.bar(x, t['dG_RT'], width=0.7, color=[colors[c] for c in t['condition']], zorder=1)
    for i, cond in enumerate(t['condition']):
        vals = -cell_logs.loc[cell_logs['condition'] == cond, f'ln_{term}'].dropna()
        ax.scatter(i + rng.uniform(-0.2, 0.2, len(vals)), vals, s=9, color='k', alpha=0.18, lw=0, zorder=2)
    ax.bar(x, t['dG_RT'], width=0.7, fill=False, edgecolor='k', linewidth=2.5, zorder=3)
    ax.errorbar(x, t['dG_RT'], yerr=[t['dG_RT'] - t['ci_low'], t['ci_high'] - t['dG_RT']], fmt='none', ecolor='k',
                elinewidth=1.5, capsize=5, capthick=1.5, zorder=4)
    ax.axhline(0, color='k', lw=2.5, zorder=1)
    ref = t.loc[t['condition'] == REFERENCE, 'dG_RT']
    if len(ref):
        ax.axhline(ref.iloc[0], color='k', ls=(0, (4, 3)), lw=1.5, zorder=0)
    vals_all = -cell_logs[f'ln_{term}'].dropna()
    lo, hi = min(vals_all.min(), 0), max(vals_all.max(), 0)
    span = hi - lo
    for i, row in t.iterrows():
        cell_vals = -cell_logs.loc[cell_logs['condition'] == row['condition'], f'ln_{term}'].dropna()
        y = cell_vals.min() if row['dG_RT'] < 0 else cell_vals.max()
        ax.text(i, y + (-0.04 if row['dG_RT'] < 0 else 0.04) * span, stars(row['p_holm']), ha='center',
                va='top' if row['dG_RT'] < 0 else 'bottom', fontsize=10, fontweight='bold', zorder=5)
    ax.set_ylim(lo - 0.12 * span, hi + 0.12 * span)
    ax.set_ylabel(r'$\Delta G_{tr}$ (RT)' + '\n(< 0 = enriched)')
    style_axis(ax, [f'{short(c)} ({n})' for c, n in zip(t['condition'], t['n_cells'])], title)
    pc_axis(ax)


def plot_dg_scatter(t, ax, title, colors):
    """dG self on x vs dG pull-in on y (absolute)."""
    p = t[t['term'] == 'pullin'].set_index('condition')
    s = t[t['term'] == 'self'].set_index('condition')
    for cond in p.index:
        ax.errorbar(s.loc[cond, 'dG_RT'], p.loc[cond, 'dG_RT'],
                    xerr=[[s.loc[cond, 'dG_RT'] - s.loc[cond, 'ci_low']], [s.loc[cond, 'ci_high'] - s.loc[cond, 'dG_RT']]],
                    yerr=[[p.loc[cond, 'dG_RT'] - p.loc[cond, 'ci_low']], [p.loc[cond, 'ci_high'] - p.loc[cond, 'dG_RT']]],
                    fmt='o', ms=12, mfc=colors[cond], mec='k', mew=1.5, ecolor='k', elinewidth=1.2, capsize=3, zorder=3)
        ax.annotate(short(cond), (s.loc[cond, 'dG_RT'], p.loc[cond, 'dG_RT']), xytext=(9, 6), textcoords='offset points',
                    fontsize=11, fontweight='bold', zorder=4)
    ax.axhline(0, color='k', lw=1)
    ax.axvline(0, color='k', lw=1)
    ax.set_xlabel(rf'$\Delta G_{{tr}}$ self ({SCAFFOLD}, RT)' + '\n' + r'$\leftarrow$ more enriched')
    ax.set_ylabel(rf'$\Delta G_{{tr}}$ pull-in ({CLIENT}, RT)' + '\n' + r'$\leftarrow$ more enriched')
    ax.set_title(title, pad=12)
    ax.spines[['top', 'right']].set_visible(False)


def plot_dg_panels(dg, cell_logs, labels, info, term, colors, name):
    """One dG bar panel per dilute-phase method (row 1 = single-region methods, then one row per multi-region method)."""
    methods = list(dict.fromkeys(info[l][0] for l in labels))
    multi = [m for m in methods if sum(info[l][0] == m for l in labels) > 1]
    rows = [[l for l in labels if info[l][0] not in multi]] + [[l for l in labels if info[l][0] == m] for m in multi]
    rows = [r for r in rows if r]
    ncols = max(len(r) for r in rows)
    fig, axs = plt.subplots(len(rows), ncols, figsize=(6.3 * ncols, 6.8 * len(rows)), constrained_layout=True, squeeze=False)
    for r, row in enumerate(rows):
        for ax in axs[r, len(row):]:
            ax.set_visible(False)
        for ax, lab in zip(axs[r], row):
            plot_dg_bars(dg[(dg['label'] == lab) & (dg['term'] == term)].reset_index(drop=True), cell_logs[lab], term, ax,
                         f'{DG_TERMS[term]}\n{lab}', colors)
    fig.text(0.01, -0.005, DG_SIGN_NOTE, fontsize=8, fontweight='normal', ha='left', va='top', wrap=True)
    save(fig, name)


def plot_dg_lines(dg, labels, info, order, colors, name):
    """Methods on x, one line per condition; shows how absolute dG depends on the dilute-phase definition."""
    offsets = np.linspace(-0.18, 0.18, len(order))
    x0 = np.arange(len(labels))
    fig, axs = plt.subplots(1, len(DG_TERMS), figsize=(1.25 * len(labels) * len(DG_TERMS) + 4, 6.8), constrained_layout=True, squeeze=False)
    for ax, term in zip(axs[0], DG_TERMS):
        t = dg[dg['term'] == term]
        for off, c in zip(offsets, order):
            d = t[t['condition'] == c].set_index('label').loc[labels]
            x = x0 + off
            ax.plot(x, d['dG_RT'], '-', color=colors[c], lw=2.5, zorder=2)
            ax.plot(x, d['dG_RT'], '-', color='k', lw=0.6, alpha=0.5, zorder=2)
            ax.errorbar(x, d['dG_RT'], yerr=[d['dG_RT'] - d['ci_low'], d['ci_high'] - d['dG_RT']], fmt='none', ecolor='#555555', elinewidth=0.8, zorder=2)
            ax.scatter(x, d['dG_RT'], s=60, color=colors[c], edgecolor='k', lw=1, zorder=3)
        ax.axhline(0, color='k', lw=2, zorder=1)
        ax.set_xticks(x0, [method_code(l, *info[l]) for l in labels], rotation=45, ha='right', rotation_mode='anchor', fontsize=11)
        ax.set_xlim(-0.5, len(labels) - 0.5)
        ax.set_ylabel(r'$\Delta G_{tr}$ (RT)  (< 0 = enriched)')
        ax.set_title(DG_TERMS[term], pad=10)
        ax.spines[['top', 'right']].set_visible(False)
        pc_axis(ax)
    handles = [plt.Line2D([], [], color=colors[c], lw=2.5, marker='o', mfc=colors[c], mec='k', ms=8) for c in order]
    fig.legend(handles, [short(c) for c in order], loc='outside right center', frameon=False, fontsize=11, title='condition')
    fig.text(0.01, -0.02, DG_SIGN_NOTE + f'\nx-axis: dilute-phase definition. {METHOD_NOTE}', fontsize=8, fontweight='normal', ha='left', va='top', wrap=True)
    save(fig, name)


def build_dg(order):
    """dG table for every method/region (separate random stream, so the ddG numbers are unaffected) + per-cell logs."""
    rng = np.random.default_rng(SEED + 1)
    tables, cell_logs = [], {}
    for method, (fname, regions) in METHODS.items():
        df = pd.read_csv(f'{INPUT_FOLDER}{fname}')
        df = df[df[CONDITION_COL].isin(order)]
        for region, prefix in regions:
            logs = per_cell_logs(df, prefix)
            label = method + (f' {region}' if region else '')
            cell_logs[label] = logs
            t = dg_table(logs, order, rng)
            t.insert(0, 'region', region or '')
            t.insert(0, 'method', method)
            t['label'] = label
            tables.append(t)
    return pd.concat(tables, ignore_index=True), cell_logs


def build_table(rng):
    first_file = next(iter(METHODS.values()))[0]
    order = condition_order(pd.read_csv(f'{INPUT_FOLDER}{first_file}')[CONDITION_COL].unique().tolist())
    tables = []
    for method, (fname, regions) in METHODS.items():
        df = pd.read_csv(f'{INPUT_FOLDER}{fname}')
        df = df[df[CONDITION_COL].isin(order)]
        for region, prefix in regions:
            t = ddg_table(per_cell_logs(df, prefix), order, rng)
            t.insert(0, 'region', region or '')
            t.insert(0, 'method', method)
            tables.append(t)
            logger.info(f'{method} {region or ""}: done')
    table = pd.concat(tables, ignore_index=True)
    table['label'] = table['method'] + np.where(table['region'] != '', ' ' + table['region'], '')
    return table, order


def make_ddg_figures(base_table, order, colors, variants, info, method_tag):
    """Every ddG figure for the current NULL_CONTROL, written to the current OUTPUT_FOLDER."""
    table = add_null_band(base_table, NULL_CONTROL)
    table.to_csv(f'{OUTPUT_FOLDER}ddG_all_methods.csv', index=False)
    main = table[table['method'] == MAIN_METHOD]

    # main figures
    if SCAFFOLD:
        fig, ax = plt.subplots(figsize=(8, 8.5), constrained_layout=True)
        plot_scatter(main, ax, f'{CLIENT} pull-in vs {SCAFFOLD} self-partitioning\n{method_tag}', colors)
        caption(fig)
        save(fig, 'ddG_scatter')
    double_rank = (main[main['term'] == 'double'].sort_values('ddG_RT', ascending=False)['condition'].tolist() if SCAFFOLD else None)
    fig, axs = plt.subplots(1, len(TERMS), figsize=(6 * len(TERMS), 6.8), constrained_layout=True, squeeze=False)
    for ax, term in zip(axs[0], TERMS):
        plot_term_bars(main[main['term'] == term].reset_index(drop=True), ax, TERMS[term], colors, order_by=double_rank if term == 'double' else None)
    caption(fig, pullin_only=not SCAFFOLD)
    save(fig, 'ddG_bars')
    names = {'pullin': f'ddG_{CLIENT.lower()}_pullin', 'self': f'ddG_{(SCAFFOLD or "").lower()}_self', 'double': 'ddG_double_difference'}
    for term in TERMS:
        fig, ax = plt.subplots(figsize=(6.5, 6.8), constrained_layout=True)
        plot_term_bars(main[main['term'] == term].reset_index(drop=True), ax, f'{TERMS[term]} {method_tag}', colors,
                       order_by=double_rank if term == 'double' else None)
        caption(fig, both=term != 'self', pullin_only=term == 'pullin')
        save(fig, names[term])

    # methods figures
    all_labels = table['label'].unique().tolist()
    m, p = METHODS_SUBFOLDER, f'{METHODS_SUBFOLDER}{PULLIN_SUBFOLDER}'
    for suffix, (excluded, band_label) in METHOD_FIGURES.items():
        labels = [l for l in all_labels if info[l][0] not in excluded]
        plot_methods_strip(table, labels, info, band_label, variants, f'{m}ddG_methods{suffix}', tuple(TERMS))
        plot_methods_keyed(table, labels, info, band_label, variants, f'{m}A_keyed_dots{suffix}', tuple(TERMS))
        for term in TERMS:
            plot_methods_panels(table, labels, info, term, colors, f'{m}B_panels_{term}{suffix}')
        plot_methods_lines(table, labels, info, variants, colors, f'{m}C_lines{suffix}', tuple(TERMS))
        if SCAFFOLD:
            plot_methods_scatter(table, labels, colors, f'{m}ddG_scatter_methods{suffix}')
            plot_methods_strip(table, labels, info, band_label, variants, f'{p}ddG_methods_pullin{suffix}', ('pullin',))
            plot_methods_keyed(table, labels, info, band_label, variants, f'{p}A_keyed_dots_pullin{suffix}', ('pullin',))
            plot_methods_panels(table, labels, info, 'pullin', colors, f'{p}B_panels_pullin{suffix}')
            plot_methods_lines(table, labels, info, variants, colors, f'{p}C_lines_pullin{suffix}', ('pullin',))



def make_dg_figures(order, colors, info, method_tag):
    """Absolute dG (vs PC = 1) figures; independent of the null control, so made once."""
    all_labels = list(info)
    dg, cell_logs = build_dg(order)
    dg.to_csv(f'{OUTPUT_FOLDER}{DG_SUBFOLDER}dG_all_methods.csv', index=False)
    dmain = dg[dg['method'] == MAIN_METHOD]
    fig, axs = plt.subplots(1, len(DG_TERMS), figsize=(6.5 * len(DG_TERMS), 6.8), constrained_layout=True, squeeze=False)
    main_label = dmain['label'].iloc[0]
    for ax, term in zip(axs[0], DG_TERMS):
        plot_dg_bars(dmain[dmain['term'] == term].reset_index(drop=True), cell_logs[main_label], term, ax, f'{DG_TERMS[term]}\n{method_tag}', colors)
    fig.text(0.01, -0.02, DG_SIGN_NOTE, fontsize=8, fontweight='normal', ha='left', va='top', wrap=True)
    save(fig, f'{DG_SUBFOLDER}dG_bars')
    if SCAFFOLD:
        fig, ax = plt.subplots(figsize=(8, 8), constrained_layout=True)
        plot_dg_scatter(dmain, ax, f'absolute transfer free energies\n{method_tag}', colors)
        fig.text(0.01, -0.02, DG_SIGN_NOTE, fontsize=8, fontweight='normal', ha='left', va='top', wrap=True)
        save(fig, f'{DG_SUBFOLDER}dG_scatter')
    for suffix, (excluded, _) in METHOD_FIGURES.items():
        labels = [l for l in all_labels if info[l][0] not in excluded]
        for term in DG_TERMS:
            plot_dg_panels(dg, cell_logs, labels, info, term, colors, f'{DG_SUBFOLDER}dG_panels_{term}{suffix}')
        plot_dg_lines(dg, labels, info, order, colors, f'{DG_SUBFOLDER}dG_lines{suffix}')
    logger.info('\n' + dmain.pivot_table(index='condition', columns='term', values='dG_RT').loc[order].round(2).to_string())



if __name__ == '__main__':
    rng = np.random.default_rng(SEED)
    base_table, order = build_table(rng)
    colors = condition_colors(order)
    variants = [c for c in order if c != REFERENCE]
    info = {l: (m, r) for l, m, r in base_table[['label', 'method', 'region']].drop_duplicates().itertuples(index=False)}
    method_tag = f'({MAIN_METHOD} dilute phase)'
    base_output = OUTPUT_FOLDER
    for subfolder, null_control in NULL_CONTROLS.items():
        OUTPUT_FOLDER = f'{base_output}{subfolder}'
        NULL_CONTROL = null_control
        os.makedirs(f'{OUTPUT_FOLDER}{METHODS_SUBFOLDER}{PULLIN_SUBFOLDER}', exist_ok=True)
        make_ddg_figures(base_table, order, colors, variants, info, method_tag)
        logger.info(f'ddG figures with {null_control} no-effect band: {OUTPUT_FOLDER}')
    OUTPUT_FOLDER = base_output
    make_dg_figures(order, colors, info, method_tag)

    show = base_table[base_table['condition'] != REFERENCE].pivot_table(index=['label', 'condition'], columns='term', values='ddG_RT').round(2)
    logger.info('\n' + show.to_string())
    logger.info(f'ddG workflow complete: {base_output}')
