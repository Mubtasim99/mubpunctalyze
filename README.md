## Fluorescence image analyses
This repository contains image analysis scripts used in the Boeynaems lab at the Baylor College of Medicine in Houston, TX, USA. These scripts were adapted by Sovanny Taylor and Olivia M. S. Carmo for analysis of intracellular puncta to compare puncta features between conditions, and calculate other useful information like partitioning coefficient. The structure and strategy was adapted from previous work led by Olivia M. S. Carmo and Dezerae Cox<sup id="a1">[1](#f1)</sup> [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.6747921.svg)](https://github.com/ocarmo/EMP1-trafficking_PTP7-analysis/tree/v1.1)

The workflow takes raw microscopy images and produces:
- **puncta features** per punctum and per cell (size, shape, count, intensity);
- **partition coefficients (PC)** of a scaffold protein into its own puncta and of a client protein into those puncta, with several definitions of the dilute phase;
- **relative PCs and transfer free energies (ΔΔG)** against a reference condition, with statistics, a no-effect band from a control, and a double difference that separates interface effects from environment effects;
- the same partitioning analysis for **in vitro droplets**.

### Analysis software
This repo relies extensively on the following python packages: [CellPose](https://www.cellpose.org/)<sup id="a2">[2](#f2)</sup>, [napari](https://napari.org/)<sup id="a3">[3](#f3)</sup>, and [scikit-image](https://scikit-image.org/)<sup id="a4">[4](#f4)</sup>

---

## Contents
1. [Setup](#setup)
2. [How to run the scripts](#how-to-run-the-scripts)
3. [Input data and naming](#input-data-and-naming)
4. [Cell workflow, step by step](#cell-workflow-step-by-step)
5. [What the numbers mean: PC, relative PC, ΔG and ΔΔG](#what-the-numbers-mean-pc-relative-pc-δg-and-δδg)
6. [In vitro droplet workflow](#in-vitro-droplet-workflow)
7. [Output folders](#output-folders)
8. [Using this workflow on a new data set](#using-this-workflow-on-a-new-data-set)
9. [Limitations and good practice](#limitations-and-good-practice)
10. [References](#references)

---

## Setup
See the [punctalyze-template](https://github.com/boey-lab/boey-analysis-template) README.md for general setup instructions. To create a suitable conda environment, run each line of [environment_setup.md](environment_setup.md) in succession in your command prompt. It also contains Homebrew/OpenSSL help for macOS and a snippet to confirm Cellpose is using your GPU (CUDA on Windows/Linux, MPS on Apple Silicon).

Extra packages used by the newer scripts:
```bash
conda activate bioimage-fast
pip install tifffile markdown-it-py   # tifffile: Zeiss .lsm files (in vitro); markdown-it-py: chat export only
```

## How to run the scripts
- Run every script **from the repository root**, in the order of its number prefix. Paths inside the scripts are relative to the root (e.g. `results/...`, `src/...`).
  ```bash
  conda activate bioimage-fast
  python src/1_initial_cleanup.py
  ```
- Every script has a **configuration block near the top** (folders, channels, thresholds, condition names). Change settings there rather than in the functions.
- On a machine without a display, or to stop figure windows opening, run with `MPLBACKEND=Agg` (e.g. `MPLBACKEND=Agg python src/7_relative_partitioning.py`). Step 3 (napari) needs a display.
- Several scripts import functions from earlier steps (e.g. 4a imports puncta segmentation from step 4) using `importlib`, because Python cannot import a file whose name starts with a number. Keep the file names as they are.
- Steps 1, 2 and 3 **skip images that already have an output**. Delete the old outputs to redo them.

## Input data and naming
**Raw images** go in `raw_data/` (cell data) or `raw_data_invitro/` (droplets). Step 0 can download the published data set from Zenodo into `raw_data/`.

**Channel order** (cell workflow, as configured):

| index | channel | role in the code |
|---|---|---|
| 0 | ATXN2-647 | `COI_2`: the **client**, measured inside the scaffold puncta (`coi2_*` columns) |
| 1 | MLLE-GFP | `COI_1`: the **scaffold**, used to segment puncta (`coi1_*` columns) |
| 2 | nucleus | used only by Cellpose for nuclear masks |

**File names carry the metadata.** Step 4 reads condition and replicate from the image name with a regular expression:
```
raw_data_260918_MLLE-P555del-GFP_ATXN2-R-647-01
         ^date  ^condition        ^stain      ^rep (image number)
```
pattern: `(?P<condition>MLLE-[^_]+)-GFP_(?P<stain>[^_]+)-(?P<rep>\d+)$` (in the *data wrangling* section of `src/4_puncta_detection.py`). The `raw_data_` prefix is added by step 1 (it is the experiment folder label). **If your names differ, change this pattern first**, or every later step loses the `condition` column.

---

## Cell workflow, step by step

```
0 download ─► 1 convert ─► 2 Cellpose ─► 3 napari QC ─► 4 puncta + PC ─┬─► 5 per-cell ─► 6 feature plots
                                                                        │                 └─► 7 relative PC ─► 7a outlier proofs
                                                                        ├─► 4a band PC ──┐
                                                                        ├─► 4b shell PC ─┼──────────────► 9 ddG / dG workflow
                                                                        └─► 4c cumulative┘                    8 Kd / capacity fit
```
Run order: **0 → 1 → 2 → 3 → 4 → 4a, 4b, 4c → 5 → 6 → 7 → 7a → 8 → 9**, then **10** whenever you want a custom figure (4a, 4b, 4c and 5 only need step 4; 7 onwards need 4a/4b/4c and 5).

### 0. Data retrieval: `src/0_data_retrieval.py`
Downloads a zip of raw data (by default the Zenodo record in the script), extracts it, flattens the folder structure and deletes the zip. Skip this if your images are already in `raw_data/`.

### 1. Initial cleanup: `src/1_initial_cleanup.py`
Converts every microscopy file (`.czi`, `.tif`, `.lif`, `.nd2`) to a NumPy array (`CYX`) in `results/initial_cleanup/`.
- `MIP = True`: maximum-intensity projection over Z.
- `scene_mode`: `'single'`, `'split'` (one file per scene), `'mosaic'` (stitch Zeiss tiles) or `'auto'`.
- Images are zero-padded to square.
- File names containing any term in `do_not_quantitate` (e.g. `UT`, `test`, `poorfocus`) are skipped.
- `experiment_mappings` can rename wells/scenes to sample names.

### 2. Cell and nucleus segmentation: `src/2_cellpose.py`
Runs Cellpose-SAM on each image and saves `results/cellpose_masking/<image>_sammask.npy`, a two-layer stack **[cells, nuclei]**.
- `cyto` channels are summed for the cell image; `nucleus` channels for the nuclear image.
- `CELL_DIAMETER` / `NUCLEUS_DIAMETER`: approximate sizes in pixels. Cellpose rescales the image by 30 / diameter, so a wrong value gives fragments or whole-field blobs. Set these to your cells' size.
- `visualise_idx`: indices of images to show the Cellpose flows/outlines for, as a check.

### 3. Manual quality control in napari: `src/3_napari.py`
For each image, filters the Cellpose masks automatically, then opens napari so you can fix them by hand.
- Automatic filters: removes cells with ≥ `SATURATION_FRAC_CUTOFF` (5%) saturated pixels, cells within `BORDER_BUFFER_SIZE` (10 px) of the image edge, cells smaller than 2,500 px, nuclei smaller than `NUCLEUS_AREA_THRESHOLD` (800 px), and (if `filter_fluoro=True`) cells without real signal in the `COI` channel(s) (more than `FLUORO_FRACTION_CUTOFF` of pixels above `FLUORO_INTENSITY_THRESHOLD`).
- In napari you see `image_stack`, `cells`, `nuclei` and **`ch1_negative`** (display only, not saved): cells with no signal in channel 1 (the scaffold), so untransfected cells are easy to spot and delete.
- Edit the `cells` / `nuclei` layers (paint, erase, delete labels), then **close the window** to save `results/napari_masking/<image>_mask.npy` and move to the next image.

### 4. Puncta detection and whole-cell PC: `src/4_puncta_detection.py`
The core measurement step. For every QC'd cell:
1. **Background subtraction** (`SUBTRACT_BACKGROUND = True`): the camera/offset background of each channel is the median of pixels more than `BG_DISTANCE` (20 px) from any Cellpose cell, taken per image and then as the median across images. Per-image values are saved to `results/summary_calculations/background_levels.csv`.
2. **Puncta segmentation** in each channel separately: Gaussian blur (`SIGMA = 1`), threshold = cell mean + `STD_THRESHOLD` (2) × cell SD (`THRESHOLD_TYPE = 'gaussian'`, or `'mad'` for a median/MAD threshold), objects smaller than `MIN_PUNCTA_SIZE` (9 px) removed.
3. **Features** per punctum (area, eccentricity, aspect ratio, circularity, CV, skew, mean intensity in both channels) and per cell (size, intensity, CV, skew).
4. **Whole-cell partition coefficients** per punctum (see [below](#partition-coefficient-pc)): `coi1_partition_coeff` (scaffold) and `coi2_partition_coeff` (client).
5. **Filters**: cells dimmer than `MIN_CELL_RAW_INTENSITY` (150 a.u. raw, about 2× background) in either channel are dropped (this removes untransfected cells while keeping dim expressers); cells < 100 px are dropped.
6. **Metadata** from the file name (see [naming](#input-data-and-naming)).

Outputs in `results/summary_calculations/`: `puncta_features.csv` (one row per punctum), `puncta_features_reps.csv` (averaged per condition and image), and `*_normalized*.csv` (features divided by cell scaffold intensity). `generate_proofs` (commented out in the main block) can draw per-image segmentation proofs into `results/proofs/puncta_detection/`.

**Optional: `src/4_optional_threshold_gridsearch.py`** compares puncta thresholding methods and parameters (Gaussian + SD, MAD, percentile, local adaptive, difference of Gaussians, white top-hat) on 10 random images and saves comparison proofs to `results/proofs/threshold_gridsearch/`. Use it to choose `SIGMA` / `STD_THRESHOLD` for a new data set.

### 4a, 4b, 4c. Local dilute-phase PCs
The whole-cell PC uses every non-puncta pixel of the cell as the dilute phase, **including the nucleus**. For cytoplasmic proteins that lowers the dilute value and inflates the PC. These three scripts measure the dilute phase **locally around each punctum** instead. They use the same cells and the same puncta as step 4.

| script | dilute phase | settings | output columns |
|---|---|---|---|
| `src/4a_partition_local_band.py` | **dilute-phase band**: a ring `BAND_INNER`–`BAND_OUTER` px (5–10) from the punctum edge | `BAND_INNER`, `BAND_OUTER` | `band_coi1_partition_coeff`, `band_coi2_partition_coeff` |
| `src/4b_partition_radial_shells.py` | **dilute-phase concentric shells**: rings 0–2.5, 2.5–5, 5–7.5 px | `SHELL_WIDTH`, `N_SHELLS` | `shell_0-2.5px_coi2_partition_coeff`, ... |
| `src/4c_partition_cumulative_shells.py` | **dilute-phase cumulative shells**: everything within 0–2.5, 0–5, 0–7.5 px | `SHELL_WIDTH`, `N_SHELLS` | `within_0-5px_coi2_partition_coeff`, ... |

In all three, distances are Euclidean from the punctum edge, regions stay inside the cell, and **pixels of any other punctum** (segmented in either channel, plus an `EXCLUDE_DILATION` halo) are removed so a bright neighbour cannot inflate the dilute phase. Outputs: `puncta_partition_<method>.csv` (per punctum) and `percell_partition_<method>.csv` (per cell, mean of its puncta), plus QC figures in `results/proofs/partition_<method>/` showing puncta and dilute masks for 4 random cells per condition, with a zoom on the closest pair of puncta.

### 5. Per-cell summaries: `src/5_puncta_percell_calculations.py`
Averages the punctum-level table from step 4 to one row per cell (puncta count, mean area, area fraction, mean PCs, cell intensity, ...). Writes `percell_puncta_features.csv` (used by steps 6, 7, 9), `percell_puncta_features_reps.csv`, and normalized versions.

### 6. Feature plots: `src/6_puncta_plotting.py`
Grids of box/strip plots for every puncta and per-cell feature, with pairwise tests against `reference_condition` (Mann-Whitney via statannotations), saved to `results/puncta_features/`. **Set `condition_order`** to the conditions you want on the x-axis (reference first).

### 7. Relative PC: `src/7_relative_partitioning.py`
PCs relative to the reference (reference = 1.0), in a GraphPad-like style. Outputs in `results/partition_coefficients/`:
- `atxn2_pullin` / `mlle_self_partitioning`: main bar plots (whole-cell method): bar = mean ± SEM, faint dots = individual cells, dotted line at 1, stars vs reference.
- `*_methods` and `*_methods_no_whole_cell`: the same for every dilute-phase method (band, concentric shells, cumulative shells), with and without whole cell.
- `ddG_transfer_vs_WT`, `partition_vs_expression` (PC vs cell scaffold intensity, to check differences are not just expression level), `relative_partition_coefficients.csv`.

Configure `reference_condition`, `control_conditions` (drawn light grey), `condition_order`, `CHANNELS` and `METHOD_FILES`.

### 7a. Outlier proofs: `src/7a_pullin_outlier_proofs.py`
For each condition, shows the cells with the highest client pull-in (above Q3 + 1.5 × IQR of that condition, or the top 2 if none pass): scaffold and client images with puncta outlined, puncta coloured by their own PC, and a zoom on the highest-PC punctum, with the cell's PC, dilute intensity and puncta count. Saved to `results/proofs/pullin_outliers/`. Use it to check that extreme values are real and not segmentation artefacts.


### 8. Binding isotherm fit: `src/8_binding_isotherm_fit.py`
Uses punctum-to-punctum variation in client level as a titration: free client = dilute-phase band intensity, bound client = punctum minus free. Fits a Langmuir curve per condition (bound = capacity × free / (Kd + free)), also normalized by scaffold intensity in the punctum, with bootstrap CIs over cells. Reports whether Kd is resolved within the measured range or only the capacity is determined. Outputs in `results/binding_isotherm/`. See [limitations](#limitations-and-good-practice) before interpreting a Kd.

### 9. ΔΔG and ΔG workflow: `src/9_ddG_workflow.py`
Transfer free energies for client pull-in, scaffold self-partitioning and their double difference, across every dilute-phase method. Every data-set-specific setting is in the configuration block at the top, and it does not depend on step 7. All outputs go to `results/ddG/`. (It replaces the earlier data-set-specific script, now kept in `src/archive/7b_ddG_analysis.py`, and reproduces it exactly.)

| setting | meaning |
|---|---|
| `INPUT_FOLDER`, `OUTPUT_FOLDER` | where the per-cell CSVs are, where figures go |
| `REFERENCE` | condition with ΔΔG = 0 (e.g. WT) |
| `CONTROL_CONDITIONS` | non-pathogenic controls, drawn light grey |
| `NULL_CONTROLS` | one full set of ΔΔG figures per entry: output subfolder → condition whose 95% CI is drawn as the grey no-effect band. Default: the benign control in `benign_band/` and the reference (WT) in `wt_band/`. `None` = no band |
| `CONDITION_ORDER`, `LABEL_STRIP` | x-axis order; text removed from labels |
| `CHANNELS` | `pullin` (client) and `self` (scaffold) column tokens and names. Remove `self` for one-channel data (the double difference and scatter are then skipped) |
| `PC_COLUMN` | column-name pattern, default `'{prefix}{channel}_partition_coeff'` |
| `METHODS` | one per-cell CSV per dilute-phase method and the column prefix of each region |
| `MAIN_METHOD` | method used for the main figures. Use `'dilute-phase band'` for cytoplasmic proteins (see 4a) |
| `METHOD_FIGURES` | variants of the method figures, e.g. `_no_whole_cell` |

Figures in `results/ddG/benign_band/` (no-effect band = benign control) and `results/ddG/wt_band/` (band = WT's own CI), with identical contents:
- **Main** (`MAIN_METHOD`): `ddG_scatter` (ΔΔG self on x vs ΔΔG pull-in on y, with the y = x diagonal; lead figure), `ddG_bars` (pull-in, self and ranked double difference), and each term alone. All have a right-hand axis showing the fold change in PC.
- **`methods/`**, each also as `*_no_whole_cell`:
  - `ddG_methods`: variants on x, one dot per dilute-phase method;
  - `A_keyed_dots`: the same with each dot labelled by its method;
  - `B_panels_<term>`: one bar panel per method;
  - `C_lines`: methods on x, one line per variant (a flat line = the result does not depend on the method);
  - `ddG_scatter_methods`: the scatter for each method;
  - `pullin_only/`: the dot, A, B and C layouts for the pull-in term alone.
- `ddG_all_methods.csv`: every ΔΔG, CI, p value and fold change.
- **`benign_band/` vs `wt_band/`**: the same ΔΔG figures and table, with the no-effect band taken from the benign control or from WT's own 95% CI (the sampling noise of the reference) instead of the benign control. ΔΔG values, CIs and stars are identical; only the band and the `outside_null_band` column change. The benign band asks "is this larger than a known harmless variant?"; the WT band asks "is this larger than the reference's own noise?".
- **`results/ddG/dG_absolute/`**: absolute transfer free energies, ΔG_tr = −ln PC per condition, tested against PC = 1 (no partitioning) with a one-sample Wilcoxon test (Holm-corrected) rather than against the reference.
  - `dG_bars` (`MAIN_METHOD`): bars = mean ΔG over cells with 95% bootstrap CI, faint dots = cells, dashed line = reference (the gap between a bar and the line is that condition's ΔΔG), right axis = the corresponding PC;
  - `dG_scatter`: ΔG self vs ΔG pull-in;
  - `dG_panels_<term>`: one panel per dilute-phase method;
  - `dG_lines`: methods on x, one line per condition;
  - `dG_all_methods.csv`.

  Use ΔG to ask whether a protein is enriched (ΔG < 0) or excluded (ΔG > 0). Absolute ΔG depends strongly on the dilute-phase definition, while that bias largely cancels in ΔΔG, so use ΔΔG to compare conditions.

### 10. Custom PC / ΔΔG / ΔG plot builder (GUI): `src/10_custom_pc_plots.py`
An interactive window for making your own figures from the per-cell tables, with a live preview. It runs from a terminal or from a Jupyter / VS Code Interactive window (the cell stays busy until you close the window).
```bash
python src/10_custom_pc_plots.py                                      # open the GUI
python src/10_custom_pc_plots.py --config results/custom_plots/my_plot.json   # remake a saved figure without the GUI
python src/10_custom_pc_plots.py --preset "ATXN2 pull-in ddG (kcal/mol), keyed dots, band, WT band"   # render a preset
```
| control | what it does |
|---|---|
| presets | ready-made settings: absolute PC on a log axis (whole cell vs band); absolute PC from the largest half of puncta; ATXN2 pull-in ΔΔG in kcal/mol as keyed dots with a WT band; ΔΔG in kcal/mol for pull-in / self / double difference; ΔΔG keyed dots across local methods; ΔG vs dilute-phase method as lines. Pick one, then adjust anything |
| metric | relative PC (reference = 1), **absolute PC** (the apparent partition constant K = dense / dilute), ΔΔG vs reference, or ΔG |
| energy unit | ΔΔG and ΔG in **RT** or **kcal/mol** (value × R·T, R = 1.98720 cal mol⁻¹ K⁻¹), with the temperature setting (default 37 °C, RT = 0.616 kcal/mol). The fold-change axis stays exact in either unit |
| puncta size filter | count only puncta ≥ N pixels (shown in µm² and as the number of puncta kept); each cell's PC is then the mean of its kept puncta. **largest 50%** / **largest 25%** buttons. Small puncta are blurred, which pulls their PC toward 1, so this shows how the absolute PC depends on punctum size |
| plot style | **bars** (one panel per method, or methods side by side with `bars layout = grouped`); **keyed dots** (one dot + error bar per sample, and per method if several; open dot = not significant; with *keyed dots: label each dot* every dot is labelled with its method under the x-axis); **lines** (methods on x, one line per sample; a flat line = the result does not depend on the method); **scatter** (MLLE self on x vs ATXN2 pull-in on y, one panel per method, y = x diagonal) |
| channels | ATXN2 pull-in, MLLE self-partitioning, and/or the **double difference** (per-cell PC_ATXN2 / PC_MLLE, so with ΔΔG it is ΔΔG(pull-in) − ΔΔG(self)); one row each, drag to reorder |
| samples | tick the conditions to show and drag them into order; **all**, **all but reference**, **none** |
| reference, controls | the reference for relative PC / ΔΔG / tests (it does not have to be shown), and which conditions are drawn light grey |
| no-effect band | shade the 95% CI of any condition (e.g. benign or WT), or none |
| dilute-phase methods | tick any subset of the 8 methods and drag to order them; **all**, **no whole cell**, **none** |
| error bars | SEM, SD, 95% bootstrap CI (for relative PC and ΔΔG the reference cells are resampled too, as in step 9), or none |
| statistics | vs reference (Mann-Whitney, Holm within each panel / method), vs no partitioning (one-sample Wilcoxon of ln PC vs 0), or none |
| values on the plot | **show values** writes each bar's or dot's mean (K, relative K, ΔΔG or ΔG) above the bar or next to the dot; **value decimals** sets the precision. Stars move up to make room |
| axis titles | automatic titles carry units: x = *sample* (or *dilute-phase method* for line plots); y = *partition coefficient K (dense / dilute, unitless)*, *relative partition coefficient K / K_WT (unitless)*, *ΔΔG vs WT (kcal/mol or RT)*, *ΔG_tr (kcal/mol or RT)*. Type your own in **x-axis title** / **y-axis title** (`\n` = new line), or untick **show x-axis title** |
| style | right-hand axis (fold change for ΔΔG, K for ΔG), show cells, show stars, linear/log y (PC metrics, with plain tick numbers), shared y-axis for bar panels, panels per row, panel size, text removed from labels, figure title |

Example: keyed dots of ATXN2 pull-in ΔΔG for all variants with the dilute-phase band only and a WT no-effect band = metric *ΔΔG vs reference*, plot style *keyed dots*, channel *ATXN2 pull-in*, samples *all but reference*, methods *dilute-phase band*, no-effect band *MLLE-WT*.

The builder reads the per-punctum tables (`puncta_features.csv`, `puncta_partition_*.csv`) and averages them per cell itself, so with no size filter it reproduces the per-cell tables exactly. The µm² readout uses the pixel size from the .czi files (0.0859 µm).

**Export figure** saves `<name>.svg`, `<name>.png` and `<name>.json` to `results/custom_plots/`. The `.json` holds every setting, so **Load settings…** in the GUI (or `--config` on the command line) recreates the exact figure; settings files from earlier versions still load. Colours follow the condition, not its position, so a subset keeps the same colours as the full figure. Relative PCs match step 7 and ΔΔG / ΔG / double-difference means match step 9 exactly; 95% CIs agree with step 9 up to bootstrap noise.

---

## What the numbers mean: PC, relative PC, ΔG and ΔΔG

### Partition coefficient (PC)
`PC = mean intensity inside the punctum / mean intensity of the dilute phase` (background-subtracted).
- `coi1_partition_coeff`: **scaffold self-partitioning** (MLLE into its own puncta).
- `coi2_partition_coeff`: **client pull-in** (ATXN2 measured inside the MLLE puncta).
- PC > 1 enriched, ≈ 1 no partitioning, < 1 excluded. A cell's PC is the mean over its puncta.

The dilute phase can be defined five ways; they answer slightly different questions:

| method | dilute phase | note |
|---|---|---|
| whole cell (step 4) | all cell pixels outside puncta | includes the nucleus; inflates PC for cytoplasmic proteins |
| dilute-phase band (4a) | ring 5–10 px from the punctum | recommended local default |
| concentric shells (4b) | rings at increasing distance | the 0–2.5 px ring contains blur from the punctum itself, which pushes PCs toward 1 |
| cumulative shells (4c) | everything within a distance | sits between the inner ring and the band |
| global (in vitro) | bulk solution ≥ 1 µm from any droplet | in vitro only, where the dilute phase is well mixed |

### Relative PC
`relative PC = PC_cell / mean(PC of reference cells)`, so the reference is 1.0 and 0.5 means half the reference pull-in.

### Transfer free energy (ΔG) and ΔΔG
Following Riback et al. 2020<sup id="a5">[5](#f5)</sup>, PC is treated as an equilibrium constant for moving from the dilute phase into the condensate:
- `ΔG_tr = −RT ln(PC)`, in units of RT (RT ≈ 0.62 kcal/mol at 37 °C).
- `ΔΔG = ΔG_tr(condition) − ΔG_tr(reference) = −ln(PC_condition / PC_reference)`, from the mean of ln PC over cells.
- **Sign convention: ΔΔG > 0 means weaker partitioning than the reference.** Fold change in PC = e^−ΔΔG (e.g. ΔΔG = +0.7 RT ≈ 0.5×).
- **Double difference** = ΔΔG(pull-in) − ΔΔG(self), computed per cell as ln(PC_client / PC_scaffold). Effects that change both channels together (punctum density, size, optics, how the dilute phase is defined) cancel, leaving the client-specific (interface) term. On the scatter it is the distance above the y = x diagonal.
- These are **transfer** free energies, not binding free energies. ΔΔG(pull-in) equals ΔΔG of binding only if the mutation leaves the nonspecific (environment) term unchanged; the double difference removes that term to first order but is still an approximation until a solution Kd is measured for some variants (e.g. by ITC, BLI, or a concentration-series method such as ADAPT-M<sup id="a6">[6](#f6)</sup>).

### Statistics
| figure type | compared with | test | unit |
|---|---|---|---|
| relative PC and ΔΔG (cells) | the reference condition | Mann-Whitney U, Holm-corrected within each panel | one cell |
| ΔΔG confidence intervals | — | 95% bootstrap, resampling cells within each condition (reference resampled too) | one cell |
| no-effect band | — | 95% CI of the null control (e.g. benign variant) | one cell |
| in vitro | PC = 1 | one-sample Wilcoxon on ln PC, Holm-corrected | one droplet |

Stars: `*` p < 0.05, `**` < 0.01, `***` < 0.001, `****` < 0.0001, `ns` otherwise. Cells (or droplets) from one imaging day are **technical replicates**; see [limitations](#limitations-and-good-practice).

---

## In vitro droplet workflow
For droplets imaged in solution (no cells). Raw files go in `raw_data_invitro/` (Zeiss `.lsm` supported). Run in order:

1. **`src/invitro_1_convert.py`** reads `.lsm` files with tifffile (bioio has no LSM reader), saves arrays to `results/invitro/initial_cleanup/` and writes `results/invitro/image_metadata.csv` (pixel size, channel names, fluorophore, sample label). Edit `SAMPLE_LABELS` (file-name start → client and condition), `FLUOROPHORES` (LSM channel name → excitation line, here Ch1 = 488, Ch2 = 594) and `DUAL_CLIENTS`.
2. **`src/invitro_2_droplet_segmentation.py`** segments droplets with Cellpose-SAM on the **transmitted-light** channel when present, so the mask does not depend on whether the client partitions in; files without transmitted light are segmented on their fluorescence channels. Images are resampled to `WORKING_PX_UM` for Cellpose. Masks `[kept, all]` go to `results/invitro/droplet_masks/`; QC overlays to `results/invitro/proofs/segmentation/`.
3. **`src/invitro_3_partitioning.py`** computes per-droplet PCs. Dense phase = droplet core (`CORE_INSET_UM` = 0.3 µm in from the edge, to skip the blurred rim). Dilute phase: global, dilute-phase band (0.3–1.3 µm), concentric and cumulative shells (0.4 µm steps), all in µm so different zooms are comparable. Droplets with saturated cores are flagged. Output `results/invitro/summary/droplet_partitioning.csv`; mask QC in `results/invitro/proofs/partitioning/`.
4. **`src/invitro_4_plotting.py`** makes the cell-style plots per fluorophore: `<fluor>_partitioning` (PC vs 1, stars, enriched/no partitioning/excluded calls), `<fluor>_partitioning_methods`, `dG_transfer`, `partition_vs_dilute`, `pc_vs_droplet_size`, `<fluor>_droplet_features`, and `invitro_partition_coefficients.csv`. Calls: enriched PC ≥ `ENRICHED_PC` (1.25), excluded ≤ `EXCLUDED_PC` (0.8). Hatched bars (`F`) = dilute phase below `DILUTE_FLOOR` on an 8-bit image, where the PC is clearly > 1 but its size is not quantitative.
5. **`src/invitro_5_outlier_proofs.py`** shows the highest- and lowest-PC droplets per sample with their core and band masks (`results/invitro/proofs/outliers/`).

---

## Output folders
```
results/
├── initial_cleanup/           step 1: images as .npy
├── cellpose_masking/          step 2: <image>_sammask.npy  [cells, nuclei]
├── napari_masking/            step 3: <image>_mask.npy     [cells, nuclei], after manual QC
├── summary_calculations/      steps 4, 4a-c, 5: all CSV tables (+ background_levels.csv)
├── proofs/                    QC images
│   ├── threshold_gridsearch/       optional step 4 grid search
│   ├── puncta_detection/           step 4 per-image proofs (if generate_proofs is switched on)
│   ├── partition_local_band/       4a  ┐
│   ├── partition_radial_shells/    4b  ├ puncta + dilute masks, 4 cells per condition
│   ├── partition_cumulative_shells/4c  ┘
│   └── pullin_outliers/            7a
├── puncta_features/           step 6: puncta and per-cell feature plots
├── partition_coefficients/    step 7: relative PC bar plots, methods comparisons, PC vs expression
├── ddG/                       step 9
│   ├── benign_band/                ΔΔG vs reference, no-effect band = benign control
│   │   ├── (main figures + ddG_all_methods.csv)
│   │   └── methods/                method comparisons (A, B, C layouts, scatter) + pullin_only/
│   ├── wt_band/                    same, no-effect band = WT's own CI
│   └── dG_absolute/                ΔG vs PC = 1
├── binding_isotherm/          step 8
├── custom_plots/              step 10: figures + .json settings exported from the plot builder
├── line_profiles/             intensity_lineplot.py (line-profile thumbnails from .xlsx)
└── invitro/                   in vitro steps 1-5
    ├── initial_cleanup/  droplet_masks/  summary/  plots/
    └── proofs/  (segmentation/, partitioning/, outliers/)
```

---

## Using this workflow on a new data set
1. **Environment**: create it from `environment_setup.md` and check the GPU (snippet in that file).
2. **Images** into `raw_data/`; check `do_not_quantitate` and `scene_mode` in step 1.
3. **Channels**: set `cyto` / `nucleus` (step 2), `COI` (step 3), and `COI_1` (scaffold, segmented) / `COI_2` (client) with their names (step 4).
4. **Sizes**: set `CELL_DIAMETER` / `NUCLEUS_DIAMETER` (step 2) and `SCALE_PX` (µm per pixel, step 4). Look at the Cellpose output for the images in `visualise_idx` before running everything.
5. **File-name pattern** in the data wrangling section of step 4, so `condition` and `rep` are filled in.
6. **Thresholds**: run `4_optional_threshold_gridsearch.py` on a few images if the puncta look over- or under-segmented; check `MIN_CELL_RAW_INTENSITY` against your background (it should be roughly 2× background).
7. **Run** 1 → 2 → 3 (QC every image) → 4 → 4a/4b/4c → 5 → 6 → 7 → 7a.
8. **ΔΔG**: in `src/9_ddG_workflow.py` set `REFERENCE`, `CONTROL_CONDITIONS`, `NULL_CONTROLS`, `CONDITION_ORDER`, `LABEL_STRIP`, `CHANNELS` and `MAIN_METHOD`, then run it.
9. **Look at the proofs** (`results/proofs/...`) before trusting any number.
10. **Custom figures**: open `src/10_custom_pc_plots.py` to choose samples, methods and metric, and export.

---

## Limitations and good practice
- **Replicates**: statistics treat each cell (or droplet) as a data point. Cells imaged on one day are technical replicates; for publication, repeat the experiment (separate transfections or droplet preparations) and test per-replicate means.
- **Whole-cell PC** includes the nucleus in the dilute phase; prefer the dilute-phase band for cytoplasmic proteins. Compare methods (step 7 `*_methods` and step 9 `methods/` figures): a result that holds across dilute-phase definitions is robust; one that appears only with whole cell is not.
- **Innermost shells** (0–2.5 px) contain blur from the punctum and compress differences toward 1.
- **Small controls** give wide no-effect bands; image enough control cells.
- **Kd (step 8)** is in arbitrary intensity units and needs the free concentration to span the Kd; in this data set the puncta were near saturation, so only capacity was determined. A molar Kd needs intensity-to-concentration calibration (fluorophore standards or FCS).
- **In vitro**: 8-bit images at high gain saturate bright droplets and put the dilute phase at the detector floor; acquire at 12/16-bit with lower gain. Small droplets (under ~3 µm) read closer to PC = 1 because they are thinner than the confocal section. No background is subtracted without a buffer-only image.

### Exporting an analysis session
`chat_exports/export_chat.py` converts a Claude Code session transcript (`~/.claude/projects/<project>/<session>.jsonl`) into one offline HTML file:
```bash
python chat_exports/export_chat.py <session>.jsonl chat_exports/<name>.html "<title>"
```

---

## References
<b id="f1">1.</b> This repository format adapted from https://github.com/ocarmo/EMP1-trafficking_PTP7-analysis [↩](#a1)

<b id="f2">2.</b> Pachitariu M, Rariden M, Stringer C. Cellpose-SAM: superhuman generalization for cellular segmentation. biorxiv. 2025; doi:10.1101/2025.04.28.651001. [↩](#a2)

<b id="f3">3.</b> Sofroniew N, Lambert T, Evans K, Nunez-Iglesias J, Winston P, Bokota G, et al. napari/napari: 0.4.9rc2. Zenodo; 2021. doi:10.5281/zenodo.4915656. [↩](#a3)

<b id="f4">4.</b> Walt S van der, Schönberger JL, Nunez-Iglesias J, Boulogne F, Warner JD, Yager N, et al. scikit-image: image processing in Python. PeerJ. 2014;2: e453. doi:10.7717/peerj.453. [↩](#a4)

<b id="f5">5.</b> Riback JA, Zhu L, Ferrolino MC, Tolbert M, Mitrea DM, Sanders DW, et al. Composition-dependent thermodynamics of intracellular phase separation. Nature. 2020;581: 209–214. doi:10.1038/s41586-020-2256-2. [↩](#a5)

<b id="f6">6.</b> Perez CP, DelRosso NV, Noland CL, Parekh U, Choe CA, Eguchi RR, et al. ADAPT-M: a workflow for rapid, quantitative in vitro measurements of enriched protein libraries. Nat Commun. 2026;17. doi:10.1038/s41467-026-75463-1. [↩](#a6)
