
import os
import numpy as np
import pandas as pd
from scipy import stats
import functools
import importlib.util
import sys
from loguru import logger

# special import, path to script
puncta_ana_path = 'src/4_puncta_detection.py'

# load the module dynamically due to annoying file name
spec = importlib.util.spec_from_file_location('puncta_detection', puncta_ana_path)
puncta_detection_utils = importlib.util.module_from_spec(spec)
sys.modules['puncta_detection_utils'] = puncta_detection_utils
spec.loader.exec_module(puncta_detection_utils)
aggregate_features_by_group = puncta_detection_utils.aggregate_features_by_group

logger.info('import ok')

# configuration
input_folder = 'results/summary_calculations/'
output_folder = 'results/summary_calculations/'


def calculate_cell_features(df, group_cols=['image_name', 'cell_number']):
    """Calculate summarized features per cell from puncta features."""

    agg_df = df.groupby(
        group_cols
    ).agg(
        puncta_mean_minor_axis=('puncta_minor_axis_length', 'mean'),
        puncta_mean_major_axis=('puncta_major_axis_length', 'mean'),
        puncta_mean_aspect_ratio=('puncta_aspect_ratio', 'mean'),
        mean_puncta_area=('puncta_area', 'mean'),
        puncta_area_sum=('puncta_area', 'sum'),
        puncta_count=('puncta_area', 'count'),
        puncta_area_proportion=('puncta_area_proportion', 'sum'),
        coi2_puncta_area_proportion=('coi2_puncta_area_proportion', 'sum'),
        cell_size=('cell_size', 'first'),
        avg_eccentricity=('puncta_eccentricity', 'mean'),
        puncta_cv_mean=('puncta_cv', 'mean'),
        puncta_skew_mean=('puncta_skew', 'mean'),
        coi2_partition_coeff=('coi2_partition_coeff', 'mean'),
        coi1_partition_coeff=('coi1_partition_coeff', 'mean'),
        cell_std=('cell_std', 'mean'),
        cell_cv=('cell_cv', 'mean'),
        cell_skew=('cell_skew', 'mean'),
        cell_coi1_intensity_mean=('cell_coi1_intensity_mean', 'mean'),
        cell_coi2_intensity_mean=('cell_coi2_intensity_mean', 'mean'),
        puncta_intensity_mean=('puncta_intensity_mean', 'mean')
    ).reset_index()

    agg_df['puncta_area_proportion'] *= 100
    agg_df['coi2_puncta_area_proportion'] *= 100

    # flatten MultiIndex columns
    agg_df.columns = [
        '_'.join(col).strip() if isinstance(col, tuple) else col
        for col in agg_df.columns.values
    ]

    # rename columns
    agg_df = agg_df.rename(columns={
        'puncta_minor_axis_length_mean': 'puncta_mean_minor_axis',
        'puncta_major_axis_length_mean': 'puncta_mean_major_axis',
        'puncta_aspect_ratio_mean': 'puncta_mean_aspect_ratio',
        'puncta_area_mean': 'mean_puncta_area',
        'puncta_area_count': 'puncta_count',
        'puncta_eccentricity_mean': 'avg_eccentricity',
        'coi2_partition_coeff_mean': 'coi2_partition_coeff',
        'coi1_partition_coeff_mean': 'coi1_partition_coeff',
        'cell_std_mean': 'cell_std',
        'cell_cv_mean': 'cell_cv',
        'cell_skew_mean': 'cell_skew',
        'cell_coi1_intensity_mean_mean': 'cell_coi1_intensity_mean',
        'puncta_intensity_mean_mean': 'puncta_intensity_mean',
        'cell_size_first': 'cell_size'
    })

    return agg_df


def save_dataframes(df, features, group_cols=['condition', 'tag', 'rep']):
    # Save raw summary per cell
    df.to_csv(f'{output_folder}percell_puncta_features.csv', index=False)

    # Average by biological replicate using the aggregate_features_by_group function
    rep_df = aggregate_features_by_group(df, group_cols, features)
    rep_df.to_csv(f'{output_folder}percell_puncta_features_reps.csv', index=False)

    # Normalize to cell_coi1_intensity_mean
    df_norm = df.copy()
    for col in features:
        df_norm[col] = df_norm[col] / df_norm['cell_coi1_intensity_mean']

    df_norm.to_csv(f'{output_folder}percell_puncta_features_normalized.csv', index=False)

    # Average normalized data by biological replicate
    rep_norm_df = aggregate_features_by_group(df_norm, group_cols, features)
    rep_norm_df.to_csv(f'{output_folder}percell_puncta_features_normalized_reps.csv', index=False)


if __name__ == '__main__':
    # Load feature information
    feature_information = pd.read_csv(f'{input_folder}puncta_features.csv')

    # Calculate summarized features per cell
    summary = calculate_cell_features(feature_information, group_cols=['image_name', 'cell_number', 'tag', 'condition', 'ATXN2-647', 'rep'])

    # Define features of interest (excluding metadata columns)
    cols = summary.columns.tolist()
    cols = [item for item in cols if '_coords' not in item]
    cols = ['cell_size', 'mean_puncta_area', 'puncta_area_proportion', 'puncta_count',
        'puncta_mean_minor_axis', 'puncta_mean_major_axis', 'puncta_mean_aspect_ratio','avg_eccentricity',
        'coi2_puncta_area_proportion', 'cell_coi2_intensity_mean',
        'puncta_cv_mean', 'puncta_skew_mean', 'coi2_partition_coeff', 'coi1_partition_coeff', 'cell_std',
        'cell_cv', 'cell_skew', 'cell_coi1_intensity_mean', 'puncta_intensity_mean']

    # Save dataframes (raw, averaged, normalized, normalized averaged)
    save_dataframes(summary, cols, group_cols=['condition', 'tag', 'ATXN2-647', 'rep'])

    logger.info('saved puncta feature averaged-per-cell dataframes')