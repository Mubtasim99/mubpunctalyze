"""
Custom partition-coefficient / ddG / dG plot builder (GUI + command line).

Pick exactly which samples, dilute-phase methods, channels, metric and plot style to show, preview the figure live,
and export it. Every export also writes a .json settings file, so the same figure can be remade later without the GUI.

    python src/10_custom_pc_plots.py                               # open the GUI (terminal or Jupyter / VS Code Interactive)
    python src/10_custom_pc_plots.py --config results/custom_plots/my_plot.json    # remake a saved figure, no GUI

Needs the per-cell tables from steps 4, 4a, 4b, 4c and 5 (results/summary_calculations/percell_*.csv).
Styling, colours, condition order and method files come from 7_relative_partitioning.py, so plots match the pipeline.

Options (all in the GUI, and as keys of the .json):
    metric        'relative PC' (reference = 1), 'absolute PC', 'ddG vs reference' (RT, > 0 = weaker), 'dG' (RT, -ln PC)
    plot_style    'bars'        bars per sample (layout 'panels' = one panel per method, 'grouped' = methods side by side)
                  'keyed dots'  one dot + error bar per sample (and per method if several), optionally labelled with
                                its method under the x-axis (key_dots); filled = significant, open = ns
                  'lines'       methods on x, one line per sample (a flat line = the result does not depend on the method)
                  'scatter'     self (MLLE) on x vs pull-in (ATXN2) on y, one panel per method; diagonal y = x
    channels      'coi2' (client pull-in, ATXN2), 'coi1' (scaffold self-partitioning, MLLE), 'double' (double
                  difference: per-cell PC_ATXN2 / PC_MLLE, so with ddG it is ddG(pull-in) - ddG(self)); one row each
    samples       which conditions to show, in this order
    reference     condition for relative PC / ddG and for 'vs reference' tests (need not be shown)
    controls      conditions drawn light grey
    null_control  condition whose 95% CI is shaded as the no-effect band (None = no band), e.g. benign or WT
    measurements  which dilute-phase methods (any subset, in this order)
    ncols         panels per row ('bars' with 'panels' layout, and 'scatter')
    error         'SEM', 'SD', '95% CI' (bootstrap over cells; for relative PC and ddG the reference cells are
                  resampled too, as in 9_ddG_workflow.py) or 'none'
    stats         'vs reference' (Mann-Whitney, Holm within each panel / method), 'vs no partitioning' (one-sample
                  Wilcoxon of ln PC vs 0, Holm), or 'none'
    right_axis    ddG -> fold change in PC vs reference (exp(-ddG)); dG -> the PC itself (exp(-dG))
    energy_unit   'RT' or 'kcal/mol' for ddG and dG (kcal/mol = RT units x R*T, R = 1.98720 cal/mol/K); temperature_C sets T
    show_values   write each bar's / dot's mean (K, relative K, ddG or dG) on the plot; value_decimals sets the decimals
    show_x_title, x_title, y_title   axis titles: automatic ones carry units ('partition coefficient K (dense / dilute,
                  unitless)', 'ddG vs WT (kcal/mol)', ...); a custom title replaces them ('\n' = new line)
    min_puncta_area  only puncta >= this many pixels count (0 = all); each cell's PC is the mean of its kept puncta, as in
                  steps 4a-c and 5. Tokens 'median' / 'q75' = the median / upper quartile of all punctum areas
    show_cells, show_stars, key_dots, y_scale ('linear' / 'log', PC metrics), share_y, strip_prefix, title, panel size
Presets (PRESETS, GUI dropdown or --preset "<name>") are ready-made settings, e.g. absolute PC on a log axis, ddG in
kcal/mol as keyed dots, or absolute PC from the largest half of puncta.
"""

import argparse
import importlib.util
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.stats import mannwhitneyu, wilcoxon
from loguru import logger


def _go_to_repo_root():
    """All paths are relative to the repo root; move there if started elsewhere (e.g. a Jupyter window opened in src/)."""
    starts = [os.getcwd()]
    if '__file__' in globals():
        starts.insert(0, os.path.dirname(os.path.abspath(__file__)))
    for start in starts:
        d = os.path.abspath(start)
        while True:
            if os.path.exists(os.path.join(d, 'src', '7_relative_partitioning.py')):
                os.chdir(d)
                return
            if os.path.dirname(d) == d:
                break
            d = os.path.dirname(d)
    raise FileNotFoundError('could not find the repo root (a folder containing src/7_relative_partitioning.py)')


_go_to_repo_root()
IN_JUPYTER = 'ipykernel' in sys.modules  # VS Code Interactive window / notebooks

spec = importlib.util.spec_from_file_location('relative_partitioning', 'src/7_relative_partitioning.py')
rp = importlib.util.module_from_spec(spec)
sys.modules['relative_partitioning'] = rp
spec.loader.exec_module(rp)  # GraphPad-style rcParams, colours, condition order, method files

# configuration
INPUT_FOLDER = rp.input_folder
OUTPUT_FOLDER = 'results/custom_plots/'
CHANNEL_NAMES = {ch: title for ch, (title, _) in rp.CHANNELS.items()}  # coi2 -> 'ATXN2 pull-in', coi1 -> 'MLLE self-partitioning'
CLIENT, SCAFFOLD = CHANNEL_NAMES['coi2'].split()[0], CHANNEL_NAMES['coi1'].split()[0]
CHANNEL_NAMES['double'] = f'double difference ({CLIENT} / {SCAFFOLD})'
METRICS = ['relative PC', 'absolute PC', 'ddG vs reference', 'dG']
PLOT_STYLES = ['bars', 'keyed dots', 'lines', 'scatter']
ERRORS = ['SEM', 'SD', '95% CI', 'none']
STATS = ['vs reference', 'vs no partitioning', 'none']
METHOD_COLORS = {'whole cell': '#000000', 'dilute-phase band': '#1b9e77',
                 'dilute-phase concentric shells': '#7570b3', 'dilute-phase cumulative shells': '#d95f02'}
METHOD_CODES = {'whole cell': 'whole', 'dilute-phase band': 'band', 'dilute-phase concentric shells': 'ring',
                'dilute-phase cumulative shells': 'within'}
N_BOOT = 2000  # as in 9_ddG_workflow.py
R_KCAL = 1.98720425864083e-3  # gas constant, kcal/(mol K)
PIXEL_UM = 0.08594296475652408  # um per pixel, from the .czi metadata (for the um^2 readout of the size filter)
ENERGY_UNITS = ['RT', 'kcal/mol']
DEFAULTS = {
    'metric': 'relative PC', 'plot_style': 'bars', 'channels': ['coi2'], 'samples': None, 'reference': rp.reference_condition,
    'controls': list(rp.control_conditions), 'null_control': None, 'measurements': ['dilute-phase band'], 'layout': 'panels',
    'ncols': 3, 'error': 'SEM', 'stats': 'vs reference', 'show_cells': True, 'show_stars': True, 'key_dots': True,
    'right_axis': True, 'y_scale': 'linear', 'share_y': False, 'strip_prefix': 'MLLE-', 'title': '',
    'panel_width': 4.8, 'panel_height': 5.5, 'energy_unit': 'RT', 'temperature_C': 37.0, 'min_puncta_area': 0,
    'show_values': False, 'value_decimals': 2, 'show_x_title': True, 'x_title': '', 'y_title': '',
}
# ready-made settings (applied on top of DEFAULTS). Tokens: samples 'all but reference'; min_puncta_area 'median' / 'q75'
PRESETS = {
    'Absolute PC (log), whole cell vs band': {
        'metric': 'absolute PC', 'plot_style': 'bars', 'channels': ['coi2', 'coi1'], 'measurements': ['whole cell', 'dilute-phase band'],
        'y_scale': 'log', 'stats': 'vs no partitioning', 'ncols': 2, 'show_cells': True},
    'Absolute PC, largest half of puncta (band)': {
        'metric': 'absolute PC', 'plot_style': 'bars', 'channels': ['coi2', 'coi1'], 'measurements': ['dilute-phase band'],
        'y_scale': 'log', 'stats': 'vs no partitioning', 'min_puncta_area': 'median'},
    'ATXN2 pull-in ddG (kcal/mol), keyed dots, band, WT band': {
        'metric': 'ddG vs reference', 'plot_style': 'keyed dots', 'channels': ['coi2'], 'samples': 'all but reference',
        'measurements': ['dilute-phase band'], 'null_control': rp.reference_condition, 'error': '95% CI', 'energy_unit': 'kcal/mol'},
    'ddG (kcal/mol) pull-in / self / double, bars, band': {
        'metric': 'ddG vs reference', 'plot_style': 'bars', 'channels': ['coi2', 'coi1', 'double'], 'measurements': ['dilute-phase band'],
        'null_control': (rp.control_conditions or [None])[0], 'error': '95% CI', 'energy_unit': 'kcal/mol', 'ncols': 1},
    'ddG (kcal/mol) keyed dots across local methods': {
        'metric': 'ddG vs reference', 'plot_style': 'keyed dots', 'channels': ['coi2', 'double'], 'samples': 'all but reference',
        'measurements': ['dilute-phase band', 'dilute-phase concentric shells 5-7.5px', 'dilute-phase cumulative shells 0-7.5px'],
        'null_control': rp.reference_condition, 'error': '95% CI', 'energy_unit': 'kcal/mol', 'show_cells': False},
    'dG (kcal/mol) vs dilute-phase method, lines': {
        'metric': 'dG', 'plot_style': 'lines', 'channels': ['coi2', 'coi1'], 'measurements': ['dilute-phase band',
        'dilute-phase concentric shells 0-2.5px', 'dilute-phase concentric shells 2.5-5px', 'dilute-phase concentric shells 5-7.5px'],
        'error': '95% CI', 'stats': 'vs no partitioning', 'energy_unit': 'kcal/mol'},
}

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ---------------- data ----------------
def punctum_file(percell_file):
    """Per-punctum table behind a per-cell table (step 5 / 4a-c write both)."""
    return 'puncta_features.csv' if percell_file == 'percell_puncta_features.csv' else percell_file.replace('percell_', 'puncta_')


def load_data():
    """Long per-punctum table (one row per punctum x measurement x channel: pc and punctum area), the measurement list
    in pipeline order, and the condition order. cell_data() turns it into per-cell values, optionally size-filtered."""
    rows, measurements = [], []
    for method, (fname, prefix) in rp.METHOD_FILES.items():
        path = f'{INPUT_FOLDER}{punctum_file(fname)}'
        if not os.path.exists(path):
            logger.warning(f'{path} not found; {method} skipped')
            continue
        df = pd.read_csv(path)
        for ch in rp.CHANNELS:
            cols = ([f'{ch}_partition_coeff'] if prefix == '' else
                    [c for c in df.columns if c.startswith(prefix) and c.endswith(f'{ch}_partition_coeff')])
            for col in cols:
                # e.g. 'shell_0-2.5px_coi2_partition_coeff' -> '0-2.5px'; 'band_coi2_partition_coeff' -> ''
                region = col[len(prefix):-len(f'{ch}_partition_coeff')].strip('_') if prefix else ''
                label = f'{method} {region}' if region else method
                if label not in [m['label'] for m in measurements]:
                    measurements.append({'label': label, 'method': method, 'region': region})
                d = df[['image_name', 'cell_number', 'condition', 'puncta_area', col]].rename(columns={col: 'pc', 'puncta_area': 'area'})
                rows.append(d[d['pc'].notna()].assign(measurement=label, channel=ch))
    puncta = pd.concat(rows, ignore_index=True)
    present = puncta['condition'].unique()
    order = [c for c in rp.condition_order if c in present] + sorted(c for c in present if c not in rp.condition_order)
    return puncta, measurements, order


_CELL_CACHE = {}


def cell_data(puncta, min_area=0):
    """Per-cell PC = mean over the cell's puncta (as in steps 4a-c and 5), using only puncta >= min_area pixels.
    Adds channel 'double' = per-cell PC_coi2 / PC_coi1. Cached per (table, min_area)."""
    key = (id(puncta), int(min_area))
    if key not in _CELL_CACHE:
        p = puncta[puncta['area'] >= min_area] if min_area else puncta
        cells = p.groupby(['image_name', 'cell_number', 'condition', 'measurement', 'channel'], as_index=False)['pc'].mean()
        cells = cells[np.isfinite(cells['pc']) & (cells['pc'] > 0)]
        wide = cells.pivot_table(index=['image_name', 'cell_number', 'condition', 'measurement'], columns='channel', values='pc')
        if {'coi1', 'coi2'} <= set(wide.columns):
            wide = wide.dropna(subset=['coi1', 'coi2'])
            ratio = (wide['coi2'] / wide['coi1']).rename('pc').reset_index().assign(channel='double')
            cells = pd.concat([cells, ratio], ignore_index=True)
        _CELL_CACHE[key] = cells
    return _CELL_CACHE[key]


def area_threshold(puncta, how):
    """Punctum-area cutoff (px) for 'median' / 'q75' / a number, from the whole-cell puncta (one row per punctum)."""
    if isinstance(how, (int, float)):
        return how
    a = puncta.loc[(puncta['measurement'] == 'whole cell') & (puncta['channel'] == 'coi2'), 'area']
    return float(a.quantile({'median': 0.5, 'q75': 0.75}[how]))


def energy_scale(cfg):
    """Multiplier from RT units to the chosen energy unit: 1 for 'RT', R*T for 'kcal/mol' (R = 1.98720 cal/mol/K)."""
    return R_KCAL * (cfg['temperature_C'] + 273.15) if cfg['energy_unit'] == 'kcal/mol' else 1.0


def transform(pc, ref_pc, cfg):
    """Per-cell values for the chosen metric; ref_pc = the reference condition's PCs in the same panel."""
    metric = cfg['metric']
    if metric == 'relative PC':
        return pc / ref_pc.mean()
    if metric == 'absolute PC':
        return pc
    if metric == 'ddG vs reference':
        return -(np.log(pc) - np.log(ref_pc).mean()) * energy_scale(cfg)
    return -np.log(pc) * energy_scale(cfg)  # dG


def boot_stat(pc_mean, log_mean, ref_pc_mean, ref_log_mean, cfg):
    """The metric's group mean from (bootstrapped) means of PC and ln PC."""
    k = energy_scale(cfg)
    return {'relative PC': pc_mean / ref_pc_mean, 'absolute PC': pc_mean,
            'ddG vs reference': -(log_mean - ref_log_mean) * k, 'dG': -log_mean * k}[cfg['metric']]


def summarise(data, measurement, ch, cfg, conditions=None):
    """Per condition: per-cell values, mean, error bar, p value (Holm across the conditions given)."""
    conditions = cfg['samples'] if conditions is None else conditions
    d = data[(data['measurement'] == measurement) & (data['channel'] == ch)]
    ref_pc = d.loc[d['condition'] == cfg['reference'], 'pc']
    if ref_pc.empty and cfg['metric'] in ('relative PC', 'ddG vs reference'):
        raise ValueError(f"reference {cfg['reference']} has no cells for {measurement}")
    rng = np.random.default_rng(0)
    ref_boot = None
    if cfg['error'] == '95% CI' and len(ref_pc):  # resample the reference too (its mean is part of the metric)
        idx = rng.integers(0, len(ref_pc), (N_BOOT, len(ref_pc)))
        ref_boot = (ref_pc.values[idx].mean(1), np.log(ref_pc.values)[idx].mean(1))
    out = []
    for cond in conditions:
        pc = d.loc[d['condition'] == cond, 'pc']
        v = transform(pc, ref_pc, cfg).values
        if len(v) == 0:
            out.append({'condition': cond, 'values': v, 'mean': np.nan, 'lo': np.nan, 'hi': np.nan, 'p': np.nan, 'n': 0})
            continue
        mean = v.mean()
        if cfg['error'] in ('SEM', 'SD'):
            spread = v.std(ddof=1) if len(v) > 1 else 0
            spread = spread / np.sqrt(len(v)) if cfg['error'] == 'SEM' else spread
            lo, hi = mean - spread, mean + spread
        elif cfg['error'] == '95% CI':
            idx = rng.integers(0, len(pc), (N_BOOT, len(pc)))
            pcs = pc.values[idx]
            rpm, rlm = ref_boot if ref_boot is not None else (np.ones(N_BOOT), np.zeros(N_BOOT))
            boot = boot_stat(pcs.mean(1), np.log(pcs).mean(1), rpm, rlm, cfg)
            lo, hi = np.percentile(boot, [2.5, 97.5])
        else:
            lo = hi = mean
        p = np.nan
        if cfg['stats'] == 'vs reference' and cond != cfg['reference'] and len(ref_pc) and len(pc):
            p = mannwhitneyu(pc, ref_pc).pvalue  # ranks are the same for every metric (all monotone in PC)
        elif cfg['stats'] == 'vs no partitioning' and len(pc) >= 6:
            p = wilcoxon(np.log(pc)).pvalue
        out.append({'condition': cond, 'values': v, 'mean': mean, 'lo': lo, 'hi': hi, 'p': p, 'n': len(v)})
    ps = np.array([o['p'] for o in out], float)
    ok = np.isfinite(ps)
    if ok.any():
        ps[ok] = rp.holm(ps[ok])
    for o, p in zip(out, ps):
        o['p_holm'] = p
    return out


def null_band(data, measurement, ch, cfg):
    """95% CI of the null control's mean (always a bootstrap CI, whatever the error bars), or None."""
    if not cfg['null_control']:
        return None
    s = summarise(data, measurement, ch, {**cfg, 'error': '95% CI', 'stats': 'none'}, conditions=[cfg['null_control']])[0]
    return (s['lo'], s['hi']) if s['n'] else None


# ---------------- styling helpers ----------------
def condition_colors(order, cfg):
    """Colour tied to the condition (not its position), so a subset keeps the same colours as the full figure."""
    others = [c for c in order if c != cfg['reference'] and c not in cfg['controls']]
    if len(others) <= len(rp.MUTANT_RAMP):
        ramp = rp.MUTANT_RAMP
    else:  # more variants than the step-7 ramp has shades
        import matplotlib.cm as cm
        ramp = [cm.Reds(x) for x in np.linspace(0.15, 0.85, len(others))]
    colors = dict(zip(others, ramp))
    colors[cfg['reference']] = rp.REF_COLOR
    for c in cfg['controls']:
        colors[c] = rp.CONTROL_COLOR
    return colors


def method_info(measurement, measurements):
    return next(x for x in measurements if x['label'] == measurement)


def method_color(measurement, measurements):
    """Method colour, lighter for inner regions of a multi-region method."""
    m = method_info(measurement, measurements)
    same = [x['label'] for x in measurements if x['method'] == m['method']]
    base = METHOD_COLORS.get(m['method'], '#555555')
    alpha = 0.45 + 0.55 * same.index(measurement) / max(len(same) - 1, 1) if len(same) > 1 else 1
    return base, alpha


def method_code(measurement, measurements):
    m = method_info(measurement, measurements)
    return METHOD_CODES.get(m['method'], m['method']) + (f" {m['region'].replace('px', '')}" if m['region'] else '')


def short(cond, cfg):
    return cond.replace(cfg['strip_prefix'], '') if cfg['strip_prefix'] else cond


def ylabel(cfg):
    """Y-axis title with units; a custom y_title replaces it."""
    if cfg['y_title']:
        return cfg['y_title'].replace('\\n', '\n')
    ref = short(cfg['reference'], cfg)
    unit = cfg['energy_unit']
    return {'relative PC': f'relative partition coefficient\n$K / K_{{{ref}}}$ (unitless)',
            'absolute PC': 'partition coefficient $K$\n(dense / dilute, unitless)',
            'ddG vs reference': f'$\\Delta\\Delta G$ vs {ref} ({unit})\n(> 0 = weaker)', 'dG': f'$\\Delta G_{{tr}}$ ({unit})\n(< 0 = enriched)'}[cfg['metric']]


def baseline(cfg):
    return {'relative PC': 1.0, 'absolute PC': 1.0, 'ddG vs reference': 0.0, 'dG': 0.0}[cfg['metric']]


def is_log(cfg):
    return cfg['y_scale'] == 'log' and cfg['metric'] in ('relative PC', 'absolute PC')


def star_text(p, cfg):
    return '' if cfg['stats'] == 'none' or not cfg['show_stars'] or not np.isfinite(p) else rp.stars(p)


def significant(s, cfg):
    """Filled marker unless tested and not significant (the reference is not tested against itself)."""
    if cfg['stats'] == 'none' or (cfg['stats'] == 'vs reference' and s['condition'] == cfg['reference']):
        return True
    return bool(np.isfinite(s['p_holm']) and s['p_holm'] < 0.05)


def baseline_line(ax, cfg, vertical=False):
    base = baseline(cfg)
    kw = dict(color='k', ls=(0, (1, 3)) if base == 1 else '-', lw=2 if base == 1 else 2, zorder=0)
    (ax.axvline if vertical else ax.axhline)(base, **kw)


def shade(ax, band, vertical=False):
    if band and all(np.isfinite(band)):
        (ax.axvspan if vertical else ax.axhspan)(band[0], band[1], color='#9e9e9e', alpha=0.25, lw=0, zorder=0)


def right_axis(ax, cfg, ch):
    """ddG: fold change in PC vs reference (exp(-ddG)); dG: the PC itself (exp(-dG))."""
    if not cfg['right_axis'] or cfg['metric'] not in ('ddG vs reference', 'dG'):
        return
    k = energy_scale(cfg)  # fold change = exp(-ddG / RT), whatever the unit on the left axis
    sec = ax.secondary_yaxis('right', functions=(lambda g: np.exp(-np.asarray(g, float) / k),
                                                 lambda f: -k * np.log(np.clip(np.asarray(f, float), 1e-9, None))))
    lo, hi = ax.get_ylim()
    ticks = [t for t in (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 10, 20, 50, 100) if np.exp(-hi / k) <= t <= np.exp(-lo / k)]
    ratio = ' ratio' if ch == 'double' else ''
    if cfg['metric'] == 'ddG vs reference':
        sec.set_yticks(ticks, [f'{t:g}x' for t in ticks])
        sec.set_ylabel(f'fold change in PC{ratio} vs {short(cfg["reference"], cfg)}')
    else:
        sec.set_yticks(ticks, [f'{t:g}' for t in ticks])
        sec.set_ylabel(f'partition coefficient $K${ratio} (unitless)')


def plt_rc(key):
    import matplotlib as mpl
    return mpl.rcParams[key]


def finish_axis(ax, cfg, ch, title, xtitle='sample', labelpad=None):
    if cfg['show_x_title']:
        ax.set_xlabel(cfg['x_title'].replace('\\n', '\n') if cfg['x_title'] else xtitle, labelpad=labelpad)
    ax.set_ylabel(ylabel(cfg))
    ax.set_title(title, pad=16)
    ax.spines[['top', 'right']].set_visible(False)
    right_axis(ax, cfg, ch)


def plain_log_ticks(ax, axis='y'):
    """Log axis with plain numbers (0.5, 1, 2, 5, 10, ...) instead of 2x10^0 style labels."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    a = ax.yaxis if axis == 'y' else ax.xaxis
    a.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    a.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    a.set_minor_formatter(NullFormatter())


def pad_ylim(ax, values, cfg):
    """Room above (and below, for signed metrics) for stars and value labels."""
    if not len(values):
        return
    if is_log(cfg):
        plain_log_ticks(ax)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi * (2.2 if cfg['show_values'] else 1.6))
        return
    v = np.concatenate(values)
    span = (np.nanmax(v) - min(np.nanmin(v), 0)) or 1
    lo, hi = ax.get_ylim()
    extra = 0.1 if cfg['show_values'] else 0  # room for value labels
    ax.set_ylim(lo - ((0.08 + extra) * span if cfg['metric'] in ('ddG vs reference', 'dG') else 0), hi + (0.1 + extra) * span)


# ---------------- plot styles ----------------
def draw_bars(ax, summary, cfg, colors, title, ch, band):
    """Samples on x; bar = mean, faint dots = cells, error bars, stars; GraphPad style as in step 7."""
    rng = np.random.default_rng(0)
    x = np.arange(len(summary))
    means = np.array([s['mean'] for s in summary])
    log = is_log(cfg)
    shade(ax, band)
    ax.bar(x, means, width=0.7, color=[colors.get(s['condition'], '#cccccc') for s in summary], zorder=1)
    if cfg['show_cells']:
        for i, s in enumerate(summary):
            ax.scatter(i + rng.uniform(-0.2, 0.2, len(s['values'])), s['values'], s=9, color='k', alpha=0.18, lw=0, zorder=2)
    ax.bar(x, means, width=0.7, fill=False, edgecolor='k', linewidth=2.5, zorder=3)
    if cfg['error'] != 'none':
        lo = np.array([s['lo'] for s in summary]); hi = np.array([s['hi'] for s in summary])
        ax.errorbar(x, means, yerr=[means - lo, hi - means], fmt='none', ecolor='k', elinewidth=1.5, capsize=5, capthick=1.5, zorder=4)
    baseline_line(ax, cfg)
    value_labels(ax, x, summary, cfg, fontsize=9)
    stars_above(ax, x, summary, cfg, fontsize=10, values_above=True)
    if log:
        ax.set_yscale('log')
    pad_ylim(ax, [s['values'] if cfg['show_cells'] else np.array([s['lo'], s['hi']]) for s in summary if s['n']], cfg)
    ax.set_xticks(x, [f"{short(s['condition'], cfg)} ({s['n']})" for s in summary], rotation=45, ha='right', rotation_mode='anchor')
    finish_axis(ax, cfg, ch, title)


def fmt_value(v, cfg):
    return f"{v:.{int(cfg['value_decimals'])}f}"


def value_labels(ax, xs, summary, cfg, fontsize=9, rotation=0, beside=False):
    """Write each group's mean (K, relative K, ddG or dG) above its error bar, or beside a dot."""
    if not cfg['show_values']:
        return
    box = dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.75)
    for xi, s in zip(xs, summary):
        if not s['n'] or not np.isfinite(s['mean']):
            continue
        if beside:
            ax.annotate(fmt_value(s['mean'], cfg), (xi, s['mean']), xytext=(7, 0), textcoords='offset points', ha='left', va='center',
                        fontsize=fontsize, bbox=box, zorder=6)
            continue
        up = s['mean'] >= baseline(cfg) or cfg['metric'] in ('relative PC', 'absolute PC')
        y = (s['hi'] if up else s['lo']) if cfg['error'] != 'none' else s['mean']
        ax.annotate(fmt_value(s['mean'], cfg), (xi, y), xytext=(0, 3 if up else -3), textcoords='offset points', ha='center',
                    va='bottom' if up else 'top', fontsize=fontsize, rotation=rotation, bbox=box, zorder=6)


def stars_above(ax, xs, summary, cfg, fontsize=10, rotation=0, values_above=False):
    """Stars above the cells / error bar; pushed further up when value labels sit above the bars."""
    log = is_log(cfg)
    gap = 3 + ((fontsize + 6) if rotation == 0 else 6 * (int(cfg['value_decimals']) + 3)) * (cfg['show_values'] and values_above)
    for xi, s in zip(xs, summary):
        t = star_text(s['p_holm'], cfg)
        if not t or not s['n']:
            continue
        up = s['mean'] >= baseline(cfg) or cfg['metric'] in ('relative PC', 'absolute PC')
        top = max(np.nanmax(s['values']) if cfg['show_cells'] else s['hi'], s['hi'])
        bot = min(np.nanmin(s['values']) if cfg['show_cells'] else s['lo'], s['lo'])
        y = (top * 1.12 if log else top) if up else bot
        ax.annotate(t, (xi, y), xytext=(0, gap if up else -gap), textcoords='offset points', ha='center',
                    va='bottom' if up else 'top', fontsize=fontsize, fontweight='bold', rotation=rotation, zorder=5)


def draw_grouped_bars(ax, data, cfg, measurements, ch, title):
    """All chosen methods in one panel: samples on x, one bar per method side by side."""
    n = len(cfg['measurements'])
    width = 0.8 / n
    rng = np.random.default_rng(0)
    allvals = []
    for k, meas in enumerate(cfg['measurements']):
        summary = summarise(data, meas, ch, cfg)
        color, alpha = method_color(meas, measurements)
        x = np.arange(len(summary)) - 0.4 + width * (k + 0.5)
        means = np.array([s['mean'] for s in summary])
        ax.bar(x, means, width=width * 0.92, color=color, alpha=alpha * 0.85, edgecolor='k', linewidth=1.2, label=meas, zorder=1)
        if cfg['show_cells']:
            for xi, s in zip(x, summary):
                ax.scatter(xi + rng.uniform(-width * 0.3, width * 0.3, len(s['values'])), s['values'], s=5, color='k', alpha=0.15, lw=0, zorder=2)
        if cfg['error'] != 'none':
            lo = np.array([s['lo'] for s in summary]); hi = np.array([s['hi'] for s in summary])
            ax.errorbar(x, means, yerr=[means - lo, hi - means], fmt='none', ecolor='k', elinewidth=1, capsize=2, zorder=4)
        value_labels(ax, x, summary, cfg, fontsize=7, rotation=90)
        stars_above(ax, x, summary, cfg, fontsize=7, rotation=90, values_above=True)
        allvals += [s['values'] if cfg['show_cells'] else np.array([s['lo'], s['hi']]) for s in summary if s['n']]
    baseline_line(ax, cfg)
    if is_log(cfg):
        ax.set_yscale('log')
    pad_ylim(ax, allvals, cfg)
    ax.set_xticks(range(len(cfg['samples'])), [short(c, cfg) for c in cfg['samples']], rotation=45, ha='right', rotation_mode='anchor')
    ax.legend(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(1.12 if cfg['right_axis'] else 1.0, 1.0), title='dilute phase', title_fontsize=9)
    finish_axis(ax, cfg, ch, title)


def draw_keyed_dots(ax, data, cfg, measurements, ch, colors, title):
    """One dot + error bar per sample (x groups), one per method inside each group; open marker = ns.
    With one method the dots take the condition colours; with several, the method colours (and an optional key)."""
    meas = cfg['measurements']
    n = len(meas)
    samples = cfg['samples']
    width = 0.84 / n if n > 1 else 0
    rng = np.random.default_rng(0)
    shade(ax, null_band(data, meas[0], ch, cfg))
    xs_all, codes, allvals = [], [], []
    for k, m in enumerate(meas):
        summary = summarise(data, m, ch, cfg)
        x = np.arange(len(samples)) - 0.42 + width * (k + 0.5) if n > 1 else np.arange(len(samples), dtype=float)
        mcolor, alpha = method_color(m, measurements)
        for xi, s in zip(x, summary):
            if not s['n']:
                continue
            color = colors.get(s['condition'], '#cccccc') if n == 1 else mcolor
            a = 1 if n == 1 else alpha
            if cfg['show_cells']:
                jit = 0.18 if n == 1 else min(width * 0.3, 0.12)
                ax.scatter(xi + rng.uniform(-jit, jit, s['n']), s['values'], s=6, color='k', alpha=0.15, lw=0, zorder=1)
            if cfg['error'] != 'none':
                ax.errorbar(xi, s['mean'], yerr=[[s['mean'] - s['lo']], [s['hi'] - s['mean']]], fmt='none', ecolor=color if n > 1 else 'k',
                            alpha=a, elinewidth=1.4, capsize=3 if n == 1 else 2, zorder=3)
            sig = significant(s, cfg)
            ax.plot(xi, s['mean'], 'o', ms=10 if n == 1 else 7, mfc=color if sig else 'w', mec='k' if (n == 1 or sig) else color,
                    mew=1.2 if sig else 1.8, alpha=a if sig else 1, zorder=4, label=m if (n > 1 and xi == x[0]) else None)
        value_labels(ax, x, summary, cfg, fontsize=9 if n == 1 else 7, beside=True)
        if n == 1:
            stars_above(ax, x, summary, cfg, fontsize=10)
        xs_all.append(x)
        codes += [method_code(m, measurements)] * len(x)
        allvals += [s['values'] if cfg['show_cells'] else np.array([s['lo'], s['hi']]) for s in summary if s['n']]
    baseline_line(ax, cfg)
    if is_log(cfg):
        ax.set_yscale('log')
    pad_ylim(ax, allvals, cfg)
    if n > 1:
        for i in range(1, len(samples)):
            ax.axvline(i - 0.5, color='#dddddd', lw=1, zorder=0)
    if n > 1 and cfg['key_dots']:
        ax.set_xticks(np.concatenate(xs_all), codes, rotation=90, fontsize=8, fontweight='normal')
        ax.tick_params(axis='x', length=3, width=1)
        for i, sname in enumerate(samples):
            ax.text(i, -0.26, short(sname, cfg), transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=12, fontweight='bold')
        if cfg['show_x_title']:  # below the sample names (a normal x-label would sit between them)
            ax.text(0.5, -0.36, cfg['x_title'].replace('\\n', '\n') if cfg['x_title'] else 'sample', transform=ax.transAxes,
                    ha='center', va='top', fontsize=plt_rc('axes.labelsize'), fontweight='bold')
    else:
        ax.set_xticks(range(len(samples)), [short(c, cfg) for c in samples], rotation=45, ha='right', rotation_mode='anchor')
        if n > 1:
            ax.legend(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(1.12 if cfg['right_axis'] else 1.0, 1.0), title='dilute phase', title_fontsize=9)
    ax.set_xlim(-0.5, len(samples) - 0.5)
    keyed = n > 1 and cfg['key_dots']  # keyed layout already drew its x-axis title below the sample names
    finish_axis(ax, {**cfg, 'show_x_title': False} if keyed else cfg, ch, title)


def draw_lines(ax, data, cfg, measurements, ch, colors, title):
    """Methods on x, one line per sample; filled = significant (within that method), open = ns."""
    meas = cfg['measurements']
    samples = cfg['samples']
    x0 = np.arange(len(meas))
    summaries = {m: {s['condition']: s for s in summarise(data, m, ch, cfg)} for m in meas}
    offsets = np.linspace(-0.15, 0.15, len(samples)) if len(samples) > 1 else [0]
    for off, cond in zip(offsets, samples):
        rows = [summaries[m][cond] for m in meas]
        x = x0 + off
        y = np.array([r['mean'] for r in rows])
        color = colors.get(cond, '#cccccc')
        ax.plot(x, y, '-', color=color, lw=2.5, zorder=2, label=short(cond, cfg))
        ax.plot(x, y, '-', color='k', lw=0.6, alpha=0.5, zorder=2)
        if cfg['error'] != 'none':
            ax.errorbar(x, y, yerr=[y - np.array([r['lo'] for r in rows]), np.array([r['hi'] for r in rows]) - y],
                        fmt='none', ecolor='#555555', elinewidth=0.8, zorder=2)
        value_labels(ax, x, rows, cfg, fontsize=7, beside=True)
        for xi, r in zip(x, rows):
            sig = significant(r, cfg)
            ax.plot(xi, r['mean'], 'o', ms=8, mfc=color if sig else 'w', mec='k' if sig else (color if cond not in cfg['controls'] else '#777777'),
                    mew=1 if sig else 1.8, zorder=3)
    baseline_line(ax, cfg)
    if is_log(cfg):
        ax.set_yscale('log')
        plain_log_ticks(ax)
    ax.set_xticks(x0, [method_code(m, measurements) for m in meas], rotation=45, ha='right', rotation_mode='anchor', fontsize=11)
    ax.set_xlim(-0.5, len(meas) - 0.5)
    ax.legend(frameon=False, fontsize=9, loc='upper left', bbox_to_anchor=(1.12 if cfg['right_axis'] else 1.0, 1.0), title='sample', title_fontsize=9)
    finish_axis(ax, cfg, ch, title, xtitle='dilute-phase method')


def draw_scatter(ax, data, cfg, measurement, colors, title):
    """Self (scaffold) on x vs pull-in (client) on y for one method; diagonal y = x = both terms move together."""
    sx = {s['condition']: s for s in summarise(data, measurement, 'coi1', cfg)}
    sy = {s['condition']: s for s in summarise(data, measurement, 'coi2', cfg)}
    shade(ax, null_band(data, measurement, 'coi1', cfg), vertical=True)
    shade(ax, null_band(data, measurement, 'coi2', cfg))
    pts = [c for c in cfg['samples'] if sx[c]['n'] and sy[c]['n']]
    vals = np.array([[sx[c]['lo'], sx[c]['hi'], sy[c]['lo'], sy[c]['hi']] for c in pts]).ravel()
    for c in pts:
        xerr = [[sx[c]['mean'] - sx[c]['lo']], [sx[c]['hi'] - sx[c]['mean']]] if cfg['error'] != 'none' else None
        yerr = [[sy[c]['mean'] - sy[c]['lo']], [sy[c]['hi'] - sy[c]['mean']]] if cfg['error'] != 'none' else None
        ax.errorbar(sx[c]['mean'], sy[c]['mean'], xerr=xerr, yerr=yerr, fmt='o', ms=11, mfc=colors.get(c, '#cccccc'), mec='k', mew=1.4,
                    ecolor='k', elinewidth=1.1, capsize=3, zorder=3)
        ax.annotate(short(c, cfg), (sx[c]['mean'], sy[c]['mean']), xytext=(8, 5), textcoords='offset points', fontsize=10, zorder=4)
    base = baseline(cfg)
    log = is_log(cfg)
    if len(vals):
        lo, hi = np.nanmin(np.r_[vals, base]), np.nanmax(np.r_[vals, base])
        if log:
            lo, hi = lo / 1.3, hi * 1.3
        else:
            pad = 0.12 * (hi - lo or 1)
            lo, hi = lo - pad, hi + pad
        ax.plot([lo, hi], [lo, hi], color='k', ls=(0, (4, 3)), lw=1.3, zorder=1)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    baseline_line(ax, cfg); baseline_line(ax, cfg, vertical=True)
    if log:
        ax.set_xscale('log'); ax.set_yscale('log')
        plain_log_ticks(ax, 'x'); plain_log_ticks(ax, 'y')
    ax.set_aspect('equal', adjustable='box')
    lab = ylabel({**cfg, 'y_title': ''}).split('\n')[0]
    ax.set_xlabel(cfg['x_title'].replace('\\n', '\n') if cfg['x_title'] else f'{SCAFFOLD} self: {lab}')
    ax.set_ylabel(cfg['y_title'].replace('\\n', '\n') if cfg['y_title'] else f'{CLIENT} pull-in: {lab}')
    ax.set_title(title, pad=12)
    ax.spines[['top', 'right']].set_visible(False)


def note(cfg):
    stat = {'vs reference': f"significance: Mann-Whitney vs {short(cfg['reference'], cfg)}, Holm within each panel / method",
            'vs no partitioning': 'significance: one-sample Wilcoxon of ln PC vs 0 (PC = 1), Holm within each panel / method',
            'none': ''}[cfg['stats']]
    err = {'SEM': 'error = SEM', 'SD': 'error = SD', '95% CI': 'error = 95% bootstrap CI', 'none': ''}[cfg['error']]
    rt = (f" x RT, RT = {energy_scale(cfg):.3f} kcal/mol at {cfg['temperature_C']:g} °C" if cfg['energy_unit'] == 'kcal/mol' else ' (in RT)')
    sign = {'ddG vs reference': r'$\Delta\Delta G = -\ln(PC/PC_{ref})$' + rt + '; > 0 = weaker than reference',
            'dG': r'$\Delta G_{tr} = -\ln PC$' + rt + '; < 0 = enriched', 'relative PC': 'PC / mean PC of reference',
            'absolute PC': 'PC = dense / dilute'}[cfg['metric']]
    style = {'bars': 'bars = mean over cells', 'keyed dots': 'dots = mean over cells (open = ns)',
             'lines': 'points = mean over cells (open = ns)', 'scatter': 'points = mean over cells'}[cfg['plot_style']]
    parts = [sign, style + (', faint dots = cells' if cfg['show_cells'] and cfg['plot_style'] in ('bars', 'keyed dots') else ''), err, stat]
    if cfg['null_control'] and cfg['plot_style'] != 'lines':
        parts.append(f"grey band = 95% CI of {short(cfg['null_control'], cfg)}"
                     + (f" ({cfg['measurements'][0]})" if cfg['plot_style'] == 'keyed dots' and len(cfg['measurements']) > 1 else ''))
    if 'double' in cfg['channels']:
        parts.append(f'double difference = per-cell PC_{CLIENT} / PC_{SCAFFOLD}')
    if cfg['min_puncta_area']:
        parts.append(f"only puncta >= {cfg['min_puncta_area']:g} px ({cfg['min_puncta_area'] * PIXEL_UM ** 2:.2f} um^2); cell PC = mean of those puncta")
    return ' | '.join(p for p in parts if p)


# ---------------- figure ----------------
def make_figure(cfg, puncta, measurements, order, fig=None):
    """Draw the configured plot into fig (a new Figure if None) and return it."""
    cfg = resolve({**DEFAULTS, **cfg}, puncta, order)
    data = cell_data(puncta, cfg['min_puncta_area'])
    cfg['samples'] = [s for s in (cfg['samples'] or order) if s in order]
    cfg['measurements'] = [m for m in cfg['measurements'] if m in [x['label'] for x in measurements]]
    if cfg['null_control'] in ('', 'none'):
        cfg['null_control'] = None
    style = cfg['plot_style']
    if not cfg['samples'] or not cfg['measurements'] or (not cfg['channels'] and style != 'scatter'):
        raise ValueError('choose at least one sample, one dilute-phase method and one channel')
    if style == 'scatter' and not {'coi1', 'coi2'} <= set(data['channel']):
        raise ValueError('scatter needs both the pull-in and the self-partitioning channel')
    colors = condition_colors(order, cfg)
    nm, ns, rows = len(cfg['measurements']), len(cfg['samples']), len(cfg['channels'])
    w, h = cfg['panel_width'], cfg['panel_height']

    if style == 'scatter':
        ncols = min(cfg['ncols'], nm)
        grid = (int(np.ceil(nm / ncols)), ncols)
        size = (1.15 * w * ncols, 1.15 * w * grid[0])
    elif style == 'bars' and cfg['layout'] == 'panels':
        ncols = min(cfg['ncols'], nm)
        per = int(np.ceil(nm / ncols))
        grid = (rows * per, ncols)
        size = (w * ncols, h * rows * per)
    elif style == 'bars':  # grouped
        grid = (rows, 1)
        size = (max(w, 0.55 * ns * max(nm, 2) + 3), h * rows)
    elif style == 'keyed dots':
        grid = (rows, 1)
        keyed = nm > 1 and cfg['key_dots']
        size = (max(w, 1.5 + ns * (0.42 * nm + 0.6)), h * rows + (0.9 * rows if keyed else 0))
    else:  # lines
        grid = (rows, 1)
        size = (max(w, 1.0 * nm + 4.5), h * rows)

    if fig is None:
        fig = Figure(figsize=size, layout='constrained')
    else:
        fig.clear()
        fig.set_layout_engine('constrained')
    axs = fig.subplots(*grid, squeeze=False, sharey='row' if (cfg['share_y'] and style == 'bars') else False)

    if style == 'scatter':
        flat = axs.ravel()
        for ax, m in zip(flat, cfg['measurements']):
            draw_scatter(ax, data, cfg, m, colors, m.replace('dilute-phase ', ''))
        for ax in flat[nm:]:
            ax.set_visible(False)
    elif style == 'bars' and cfg['layout'] == 'panels':
        per = grid[0] // rows
        for r, ch in enumerate(cfg['channels']):
            block = axs[r * per:(r + 1) * per].ravel()
            for ax, m in zip(block, cfg['measurements']):
                title = f"{CHANNEL_NAMES[ch]}\n{m.replace('dilute-phase ', '')}" if nm > 1 or rows > 1 else CHANNEL_NAMES[ch]
                draw_bars(ax, summarise(data, m, ch, cfg), cfg, colors, title, ch, null_band(data, m, ch, cfg))
            for ax in block[nm:]:
                ax.set_visible(False)
    else:
        for r, ch in enumerate(cfg['channels']):
            ax = axs[r, 0]
            title = CHANNEL_NAMES[ch] + (f"\n{cfg['measurements'][0].replace('dilute-phase ', '')}" if nm == 1 and style != 'lines' else '')
            if style == 'bars':
                draw_grouped_bars(ax, data, cfg, measurements, ch, title)
            elif style == 'keyed dots':
                draw_keyed_dots(ax, data, cfg, measurements, ch, colors, title)
            else:
                draw_lines(ax, data, cfg, measurements, ch, colors, title)
    if cfg['title']:
        fig.suptitle(cfg['title'], fontsize=16, fontweight='bold')
    fig.text(0.0, -0.01, note(cfg), fontsize=8, fontweight='normal', ha='left', va='top', wrap=True)
    return fig


def resolve(cfg, puncta, order):
    """Turn preset tokens into values: samples 'all but reference', min_puncta_area 'median' / 'q75'."""
    cfg = dict(cfg)
    if cfg['samples'] == 'all but reference':
        cfg['samples'] = [c for c in order if c != cfg['reference']]
    cfg['min_puncta_area'] = area_threshold(puncta, cfg['min_puncta_area'] or 0)
    return cfg


def export(cfg, data, measurements, order, name):
    """Save <name>.svg, <name>.png and <name>.json (the settings) to OUTPUT_FOLDER."""
    name = name.strip().replace(' ', '_') or 'custom_pc_plot'
    fig = make_figure(cfg, data, measurements, order)
    paths = []
    for ext in ('svg', 'png'):
        path = f'{OUTPUT_FOLDER}{name}.{ext}'
        buf = io.BytesIO()
        fig.savefig(buf, format=ext, bbox_inches='tight', dpi=200)
        for attempt in range(4):  # synced folders (OneDrive) can time out slow streamed writes: write in one go, retry
            try:
                with open(path, 'wb') as fh:
                    fh.write(buf.getvalue())
                break
            except OSError as err:
                logger.warning(f'writing {path} failed ({err}); retry {attempt + 1}/4')
                time.sleep(2)
        else:
            raise OSError(f'could not write {path}')
        paths.append(path)
    with open(f'{OUTPUT_FOLDER}{name}.json', 'w') as fh:
        json.dump(resolve({**DEFAULTS, **cfg}, data, order), fh, indent=2)
    paths.append(f'{OUTPUT_FOLDER}{name}.json')
    return paths


# ---------------- GUI ----------------
def run_gui(data, measurements, order):
    from qtpy import QtCore, QtWidgets
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
    Qt = QtCore.Qt
    present = set(data['channel'])
    channel_keys = [c for c in ('coi2', 'coi1') if c in present] + (['double'] if {'coi1', 'coi2'} <= present else [])
    whole_areas = data.loc[(data['measurement'] == 'whole cell') & (data['channel'] == 'coi2'), 'area']

    def check_list(items, checked, reorder=True, height=None):
        w = QtWidgets.QListWidget()
        if reorder:
            w.setDragDropMode(QtWidgets.QAbstractItemView.DragDropMode.InternalMove)
        fill(w, items, checked)
        if height:
            w.setMaximumHeight(height)
        return w

    def fill(w, items, checked):
        w.clear()
        for it in items:
            li = QtWidgets.QListWidgetItem(it)
            li.setFlags(li.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            li.setCheckState(Qt.CheckState.Checked if it in checked else Qt.CheckState.Unchecked)
            w.addItem(li)

    def checked_items(w):
        return [w.item(i).text() for i in range(w.count()) if w.item(i).checkState() == Qt.CheckState.Checked]

    def set_where(w, keep):
        for i in range(w.count()):
            w.item(i).setCheckState(Qt.CheckState.Checked if keep(w.item(i).text()) else Qt.CheckState.Unchecked)

    def reorder(w, chosen):
        """Put the chosen items first (in that order, ticked), the rest after (unticked)."""
        items = [w.item(i).text() for i in range(w.count())]
        fill(w, [c for c in chosen if c in items] + [i for i in items if i not in chosen], chosen)

    class Window(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle('Partition coefficient / ddG / dG plot builder')
            self.resize(1520, 940)
            self.timer = QtCore.QTimer(singleShot=True, interval=250, timeout=self.redraw)

            panel = QtWidgets.QWidget()
            form = QtWidgets.QVBoxLayout(panel)

            def box(title):
                g = QtWidgets.QGroupBox(title)
                form.addWidget(g)
                return QtWidgets.QVBoxLayout(g)

            def buttons(lay, specs):
                row = QtWidgets.QHBoxLayout()
                for text, fn in specs:
                    b = QtWidgets.QPushButton(text)
                    b.clicked.connect(fn)
                    row.addWidget(b)
                lay.addLayout(row)

            lay = box('Presets')
            self.preset = QtWidgets.QComboBox(); self.preset.addItems(['choose a preset…'] + list(PRESETS))
            self.preset.activated.connect(self.apply_preset)
            lay.addWidget(self.preset)

            lay = box('What to plot')
            grid = QtWidgets.QFormLayout()
            self.metric = QtWidgets.QComboBox(); self.metric.addItems(METRICS); grid.addRow('metric', self.metric)
            self.style = QtWidgets.QComboBox(); self.style.addItems(PLOT_STYLES); grid.addRow('plot style', self.style)
            self.unit = QtWidgets.QComboBox(); self.unit.addItems(ENERGY_UNITS); grid.addRow('energy unit (ddG, dG)', self.unit)
            self.temp = QtWidgets.QDoubleSpinBox(minimum=-20, maximum=100, singleStep=1, value=DEFAULTS['temperature_C'], suffix=' °C')
            grid.addRow('temperature (for RT)', self.temp)
            self.rt_label = QtWidgets.QLabel(); grid.addRow('', self.rt_label)
            lay.addLayout(grid)
            self.channels = check_list([CHANNEL_NAMES[c] for c in channel_keys], [CHANNEL_NAMES[c] for c in DEFAULTS['channels']], height=74)
            lay.addWidget(QtWidgets.QLabel('channels (one row each, drag to reorder; scatter uses pull-in vs self)'))
            lay.addWidget(self.channels)

            lay = box('Samples (tick to show, drag to reorder)')
            self.samples = check_list(order, order, height=190)
            lay.addWidget(self.samples)
            buttons(lay, [('all', lambda: (set_where(self.samples, lambda t: True), self.schedule())),
                          ('all but reference', lambda: (set_where(self.samples, lambda t: t != self.reference.currentText()), self.schedule())),
                          ('none', lambda: (set_where(self.samples, lambda t: False), self.schedule()))])
            grid = QtWidgets.QFormLayout()
            self.reference = QtWidgets.QComboBox(); self.reference.addItems(order); self.reference.setCurrentText(DEFAULTS['reference'])
            grid.addRow('reference', self.reference)
            self.null = QtWidgets.QComboBox(); self.null.addItems(['none'] + order); grid.addRow('no-effect band', self.null)
            lay.addLayout(grid)
            self.controls = check_list(order, DEFAULTS['controls'], reorder=False, height=110)
            lay.addWidget(QtWidgets.QLabel('controls (drawn light grey)')); lay.addWidget(self.controls)

            lay = box('Dilute-phase methods (tick, drag to reorder)')
            self.methods = check_list([m['label'] for m in measurements], DEFAULTS['measurements'], height=190)
            lay.addWidget(self.methods)
            buttons(lay, [('all', lambda: (set_where(self.methods, lambda t: True), self.schedule())),
                          ('no whole cell', lambda: (set_where(self.methods, lambda t: t != 'whole cell'), self.schedule())),
                          ('none', lambda: (set_where(self.methods, lambda t: False), self.schedule()))])

            lay = box('Puncta size filter')
            row = QtWidgets.QHBoxLayout()
            self.min_area = QtWidgets.QSpinBox(minimum=0, maximum=int(whole_areas.max()), singleStep=10, value=0, suffix=' px')
            row.addWidget(QtWidgets.QLabel('only puncta ≥')); row.addWidget(self.min_area)
            lay.addLayout(row)
            self.area_label = QtWidgets.QLabel(); self.area_label.setWordWrap(True); lay.addWidget(self.area_label)
            buttons(lay, [('all puncta', lambda: self.min_area.setValue(0)),
                          ('largest 50%', lambda: self.min_area.setValue(int(np.ceil(whole_areas.quantile(0.5))))),
                          ('largest 25%', lambda: self.min_area.setValue(int(np.ceil(whole_areas.quantile(0.75)))))])

            lay = box('Layout and style')
            grid = QtWidgets.QFormLayout()
            self.layout_mode = QtWidgets.QComboBox(); self.layout_mode.addItems(['panels', 'grouped']); grid.addRow('bars layout', self.layout_mode)
            self.ncols = QtWidgets.QSpinBox(minimum=1, maximum=8, value=DEFAULTS['ncols']); grid.addRow('panels per row', self.ncols)
            self.error = QtWidgets.QComboBox(); self.error.addItems(ERRORS); grid.addRow('error bars', self.error)
            self.stats = QtWidgets.QComboBox(); self.stats.addItems(STATS); grid.addRow('statistics', self.stats)
            self.y_scale = QtWidgets.QComboBox(); self.y_scale.addItems(['linear', 'log']); grid.addRow('y scale (PC only)', self.y_scale)
            self.pw = QtWidgets.QDoubleSpinBox(minimum=2, maximum=30, singleStep=0.2, value=DEFAULTS['panel_width']); grid.addRow('panel width (in)', self.pw)
            self.ph = QtWidgets.QDoubleSpinBox(minimum=2, maximum=20, singleStep=0.2, value=DEFAULTS['panel_height']); grid.addRow('panel height (in)', self.ph)
            self.prefix = QtWidgets.QLineEdit(DEFAULTS['strip_prefix']); grid.addRow('remove from labels', self.prefix)
            self.title_edit = QtWidgets.QLineEdit(); grid.addRow('figure title', self.title_edit)
            self.x_title = QtWidgets.QLineEdit(); self.x_title.setPlaceholderText('automatic (sample / dilute-phase method)')
            grid.addRow('x-axis title', self.x_title)
            self.y_title = QtWidgets.QLineEdit(); self.y_title.setPlaceholderText('automatic, with units; \\n = new line')
            grid.addRow('y-axis title', self.y_title)
            self.decimals = QtWidgets.QSpinBox(minimum=0, maximum=4, value=DEFAULTS['value_decimals']); grid.addRow('value decimals', self.decimals)
            lay.addLayout(grid)
            self.show_cells = QtWidgets.QCheckBox('show individual cells'); self.show_cells.setChecked(True)
            self.show_stars = QtWidgets.QCheckBox('show stars (bars; dots with one method)'); self.show_stars.setChecked(True)
            self.key_dots = QtWidgets.QCheckBox('keyed dots: label each dot with its method'); self.key_dots.setChecked(True)
            self.right = QtWidgets.QCheckBox('right axis: fold change (ddG) / PC (dG)'); self.right.setChecked(True)
            self.share_y = QtWidgets.QCheckBox('same y-axis across bar panels in a row')
            self.show_values = QtWidgets.QCheckBox('show values (K, ddG or dG) on bars / next to dots')
            self.show_x_title = QtWidgets.QCheckBox('show x-axis title'); self.show_x_title.setChecked(True)
            for w in (self.show_values, self.show_x_title, self.show_cells, self.show_stars, self.key_dots, self.right, self.share_y):
                lay.addWidget(w)

            lay = box('Export')
            self.name = QtWidgets.QLineEdit('custom_pc_plot')
            lay.addWidget(QtWidgets.QLabel(f'name (saved to {OUTPUT_FOLDER} as .svg, .png and .json)')); lay.addWidget(self.name)
            buttons(lay, [('Export figure', self.do_export), ('Load settings…', self.do_load)])
            form.addStretch()

            scroll = QtWidgets.QScrollArea(); scroll.setWidget(panel); scroll.setWidgetResizable(True); scroll.setMinimumWidth(420)
            self.fig = Figure(layout='constrained')
            self.canvas = FigureCanvasQTAgg(self.fig)
            right = QtWidgets.QWidget(); rl = QtWidgets.QVBoxLayout(right)
            rl.addWidget(NavigationToolbar2QT(self.canvas, self)); rl.addWidget(self.canvas)
            self.message = QtWidgets.QLabel(); self.message.setWordWrap(True); rl.addWidget(self.message)
            split = QtWidgets.QSplitter(); split.addWidget(scroll); split.addWidget(right); split.setSizes([440, 1080])
            self.setCentralWidget(split)

            for w in (self.metric, self.style, self.reference, self.null, self.layout_mode, self.error, self.stats, self.y_scale):
                w.currentIndexChanged.connect(self.schedule)
            for w in (self.ncols, self.pw, self.ph, self.temp, self.min_area):
                w.valueChanged.connect(self.schedule)
            self.unit.currentIndexChanged.connect(self.schedule)
            for w in (self.temp, self.min_area):
                w.valueChanged.connect(self.update_labels)
            self.unit.currentIndexChanged.connect(self.update_labels)
            self.update_labels()
            for w in (self.prefix, self.title_edit, self.x_title, self.y_title):
                w.textChanged.connect(self.schedule)
            self.decimals.valueChanged.connect(self.schedule)
            for w in (self.show_values, self.show_x_title, self.show_cells, self.show_stars, self.key_dots, self.right, self.share_y):
                w.toggled.connect(self.schedule)
            for w in (self.samples, self.controls, self.methods, self.channels):
                w.itemChanged.connect(self.schedule)
                w.model().rowsMoved.connect(self.schedule)
            self.redraw()

        def schedule(self, *_):
            self.timer.start()

        def update_labels(self, *_):
            rt = R_KCAL * (self.temp.value() + 273.15)
            self.rt_label.setText(f'RT = {rt:.3f} kcal/mol' + ('' if self.unit.currentText() == 'kcal/mol' else ' (used when unit = kcal/mol)'))
            a = self.min_area.value()
            kept = int((whole_areas >= a).sum())
            self.area_label.setText(f'≥ {a * PIXEL_UM ** 2:.2f} µm²; keeps {kept} of {len(whole_areas)} puncta '
                                    f'({100 * kept / len(whole_areas):.0f}%). Each cell PC = mean of its kept puncta; cells with none drop out.')

        def apply_preset(self, idx):
            if idx > 0:
                self.apply({**DEFAULTS, **PRESETS[self.preset.currentText()]})
                self.name.setText(self.preset.currentText().split(',')[0].replace(' ', '_').replace('(', '').replace(')', '').replace('/', '-'))

        def config(self):
            names = {CHANNEL_NAMES[c]: c for c in channel_keys}
            null = self.null.currentText()
            return {'metric': self.metric.currentText(), 'plot_style': self.style.currentText(),
                    'channels': [names[c] for c in checked_items(self.channels)], 'samples': checked_items(self.samples),
                    'reference': self.reference.currentText(), 'controls': checked_items(self.controls),
                    'null_control': None if null == 'none' else null, 'measurements': checked_items(self.methods),
                    'layout': self.layout_mode.currentText(), 'ncols': self.ncols.value(), 'error': self.error.currentText(),
                    'stats': self.stats.currentText(), 'show_cells': self.show_cells.isChecked(), 'show_stars': self.show_stars.isChecked(),
                    'key_dots': self.key_dots.isChecked(), 'right_axis': self.right.isChecked(), 'y_scale': self.y_scale.currentText(),
                    'share_y': self.share_y.isChecked(), 'strip_prefix': self.prefix.text(), 'title': self.title_edit.text(),
                    'panel_width': self.pw.value(), 'panel_height': self.ph.value(), 'energy_unit': self.unit.currentText(),
                    'temperature_C': self.temp.value(), 'min_puncta_area': self.min_area.value(),
                    'show_values': self.show_values.isChecked(), 'value_decimals': self.decimals.value(),
                    'show_x_title': self.show_x_title.isChecked(), 'x_title': self.x_title.text(), 'y_title': self.y_title.text()}

        def redraw(self):
            try:
                make_figure(self.config(), data, measurements, order, fig=self.fig)
                self.message.setText('')
            except Exception as err:  # show the problem instead of crashing
                self.fig.clear()
                self.message.setText(f'⚠ {err}')
            self.canvas.draw_idle()

        def do_export(self):
            try:
                self.message.setText('saved: ' + ', '.join(export(self.config(), data, measurements, order, self.name.text())))
            except Exception as err:
                self.message.setText(f'⚠ export failed: {err}')

        def do_load(self):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Load settings', OUTPUT_FOLDER, 'settings (*.json)')
            if path:
                self.apply(json.load(open(path)))
                self.name.setText(os.path.splitext(os.path.basename(path))[0])

        def apply(self, cfg):
            cfg = resolve({**DEFAULTS, **cfg}, data, order)
            lists = (self.samples, self.controls, self.methods, self.channels)
            for w in lists:
                w.blockSignals(True)
            reorder(self.samples, cfg['samples'] or order)
            reorder(self.methods, cfg['measurements'])
            reorder(self.channels, [CHANNEL_NAMES[c] for c in cfg['channels'] if c in CHANNEL_NAMES])
            set_where(self.controls, lambda t: t in cfg['controls'])
            for w in lists:
                w.blockSignals(False)
            self.metric.setCurrentText(cfg['metric']); self.style.setCurrentText(cfg['plot_style'])
            self.reference.setCurrentText(cfg['reference']); self.null.setCurrentText(cfg['null_control'] or 'none')
            self.layout_mode.setCurrentText(cfg['layout']); self.ncols.setValue(cfg['ncols']); self.error.setCurrentText(cfg['error'])
            self.stats.setCurrentText(cfg['stats']); self.y_scale.setCurrentText(cfg['y_scale']); self.pw.setValue(cfg['panel_width'])
            self.ph.setValue(cfg['panel_height']); self.prefix.setText(cfg['strip_prefix']); self.title_edit.setText(cfg['title'])
            self.show_cells.setChecked(cfg['show_cells']); self.show_stars.setChecked(cfg['show_stars'])
            self.key_dots.setChecked(cfg['key_dots']); self.right.setChecked(cfg['right_axis']); self.share_y.setChecked(cfg['share_y'])
            self.unit.setCurrentText(cfg['energy_unit']); self.temp.setValue(cfg['temperature_C'])
            self.min_area.setValue(int(np.ceil(cfg['min_puncta_area'])))
            self.show_values.setChecked(cfg['show_values']); self.decimals.setValue(int(cfg['value_decimals']))
            self.show_x_title.setChecked(cfg['show_x_title']); self.x_title.setText(cfg['x_title']); self.y_title.setText(cfg['y_title'])
            self.update_labels()
            self.redraw()

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    win = Window()
    win.show()
    return app, win


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('--config', help='settings .json to render without the GUI')
    parser.add_argument('--preset', help='name of a preset in PRESETS to render without the GUI')
    parser.add_argument('--name', help='output name for --config / --preset (default: the .json file name / preset name)')
    args, _ = parser.parse_known_args()  # ignore arguments Jupyter adds (e.g. --f=kernel.json)
    data, measurements, order = load_data()
    logger.info(f"{data[['image_name', 'cell_number']].drop_duplicates().shape[0]} cells, {len(measurements)} dilute-phase methods, {len(order)} conditions")
    if args.config or args.preset:
        cfg = json.load(open(args.config)) if args.config else PRESETS[args.preset]
        name = args.name or (os.path.splitext(os.path.basename(args.config))[0] if args.config else args.preset.split(',')[0].replace(' ', '_'))
        for p in export(cfg, data, measurements, order, name):
            logger.info(f'saved {p}')
    else:
        app, win = run_gui(data, measurements, order)
        if IN_JUPYTER:
            app.exec()  # blocks this cell until the window is closed; the kernel keeps running afterwards
        else:
            sys.exit(app.exec())
