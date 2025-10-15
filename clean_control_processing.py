"""
FIXED CLEAN CONTROL DATA PROCESSING MODULE
==========================================
Key fixes:
- Special characters fixed
- No hardcoded protein names
- Accepts proteins parameter from main controller
"""

import numpy as np
import pandas as pd
import os
from scipy.stats import iqr
import glob


def process_control_data(control_folder, proteins, reaction_types=None, sheet_names=None,
                        normalization_method='mean', analysis_window_duration=None):
    """
    Process control data with continuous interpolation for threshold calculation.

    Parameters:
    - control_folder: Path to control files
    - proteins: List of protein names (from experimental detection)
    - reaction_types: List of reaction types
    - sheet_names: List of sheet names (regions)
    - normalization_method: Normalization method
    - analysis_window_duration: Analysis window duration

    Returns:
    - control_results: Dictionary with processed control data
    - control_thresholds: Dictionary with calculated thresholds
    """
    print(f"\n[CONTROL PROCESSING]")
    print("=" * 50)
    print("Using continuous interpolation (no stimulus gaps)")

    from data_processing import (
        set_control_processing_mode, create_common_time_axes,
        process_single_file
    )

    # Set defaults
    if reaction_types is None:
        reaction_types = ['Unresponsive', 'Accumulation', 'CaAR']
    if sheet_names is None:
        sheet_names = ['wound', 'ER']

    # Validate proteins parameter
    if not proteins or len(proteins) == 0:
        print("  ERROR: No proteins provided to control processing")
        print("  Control processing requires proteins from experimental data")
        return {}, {}

    print(f"  Proteins from experimental data: {proteins}")

    # Set control processing mode
    set_control_processing_mode(True)

    try:
        # Get control file paths
        control_files = _get_control_file_paths(control_folder, reaction_types)

        if not control_files:
            print("No control files found")
            return {}, {}

        print(f"Found {len(control_files)} control files")

        # Create common time axes
        common_time_analysis, common_time_full = create_common_time_axes(
            control_files, sheet_names)

        if common_time_analysis is None:
            print("Could not create common time axes")
            return {}, {}

        # Initialize results containers
        control_results = {
            'intensity_df': [],
            'derivative_df': [],
            'peak_df': [],
            'full_timeseries_df': [],
            'correlation_df': pd.DataFrame(),
            'missing_df': pd.DataFrame()
        }

        # Process each control file
        for file_path in control_files:
            file_name = os.path.basename(file_path)
            print(f"  Processing: {file_name}")

            try:
                file_results = process_single_file(
                    file_path,
                    "Control",
                    sheet_names,
                    proteins,
                    common_time_analysis,
                    common_time_full,
                    normalization_method,
                    correlation_preferences=None
                )

                if file_results:
                    for data_type in ['intensity_data', 'derivative_data', 'peak_data', 'full_timeseries_data']:
                        if data_type in file_results and file_results[data_type]:
                            df_key = data_type.replace('_data', '_df')
                            control_results[df_key].extend(file_results[data_type])

                    print(f"    Successfully processed {file_name}")
                else:
                    print(f"    No results from {file_name}")

            except Exception as e:
                print(f"    Error processing {file_name}: {e}")
                continue

        # Convert lists to DataFrames
        for key in ['intensity_df', 'derivative_df', 'peak_df', 'full_timeseries_df']:
            if control_results[key]:
                control_results[key] = pd.concat(control_results[key], ignore_index=True)
                control_results[key]['IsControl'] = True
                print(f"  {key}: {len(control_results[key])} records")
            else:
                control_results[key] = pd.DataFrame()

        # Calculate thresholds
        control_thresholds = _calculate_control_thresholds(
            control_results, sheet_names, proteins)

        print(f"Control processing complete!")
        print(f"  Total intensity records: {len(control_results['intensity_df'])}")
        print(f"  Threshold regions calculated: {len(control_thresholds)}")

        return control_results, control_thresholds

    finally:
        set_control_processing_mode(False)


def _get_control_file_paths(control_folder, reaction_types):
    """Get all control file paths."""
    control_files = []

    has_subfolders = any(os.path.isdir(os.path.join(control_folder, reaction))
                        for reaction in reaction_types)

    if has_subfolders:
        print("  Found reaction subfolders")
        for reaction in reaction_types:
            reaction_path = os.path.join(control_folder, reaction)
            if os.path.exists(reaction_path):
                files = [os.path.join(reaction_path, f)
                        for f in os.listdir(reaction_path) if f.endswith('.xlsx')]
                control_files.extend(files)
                if files:
                    print(f"    Using files from {reaction}: {len(files)} files")
                    break
    else:
        print("  Using files directly from control folder")
        control_files = [os.path.join(control_folder, f)
                        for f in os.listdir(control_folder) if f.endswith('.xlsx')]

    return control_files


def _calculate_control_thresholds(control_results, sheet_names, proteins):
    """Calculate thresholds from processed control data."""
    print("\nCalculating control thresholds...")

    thresholds = {}

    if 'intensity_df' not in control_results or control_results['intensity_df'].empty:
        print("  No control intensity data for threshold calculation")
        return thresholds

    control_data = control_results['intensity_df']

    for region in sheet_names:
        region_thresholds = {}

        for protein in proteins:
            subset = control_data[
                (control_data['Region'] == region) &
                (control_data['Protein'] == protein) &
                (control_data['DataType'] == 'Intensity') &
                (~control_data.get('DataMissing', False))
            ]

            if not subset.empty:
                values = subset['Value'].values
                values = values[~np.isnan(values)]

                if len(values) >= 10:
                    q1 = np.percentile(values, 25)
                    q3 = np.percentile(values, 75)
                    iqr_val = iqr(values)
                    mean_val = np.mean(values)
                    std_val = np.std(values)

                    upper_threshold = q3 + 1.5 * iqr_val
                    lower_threshold = q1 - 1.5 * iqr_val

                    region_thresholds[protein] = {
                        'upper_threshold': upper_threshold,
                        'lower_threshold': lower_threshold,
                        'single_threshold': upper_threshold,
                        'mean': mean_val,
                        'std': std_val,
                        'q1': q1,
                        'q3': q3,
                        'iqr': iqr_val,
                        'n_samples': len(values),
                        'method': f'Control continuous interpolation (n={len(values)})',
                        'protein_used': protein
                    }

                    print(f"  {region}-{protein}: Upper={upper_threshold:.3f}, Lower={lower_threshold:.3f} (n={len(values)})")
                else:
                    print(f"  {region}-{protein}: Insufficient data ({len(values)} points, need >=10)")
                    region_thresholds[protein] = None
            else:
                print(f"  {region}-{protein}: No valid control data found")
                region_thresholds[protein] = None

        if any(thresh is not None for thresh in region_thresholds.values()):
            thresholds[region] = region_thresholds

    return thresholds


def save_control_results(control_results, control_thresholds,
                        output_file="Control_Analysis_Clean.xlsx"):
    """Save control results to Excel."""
    print(f"\nSaving control results to {output_file}...")

    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        if not control_results['intensity_df'].empty:
            control_results['intensity_df'].to_excel(writer, sheet_name='Control_Intensity', index=False)
            print(f"  Saved intensity data: {len(control_results['intensity_df'])} records")

        if not control_results['derivative_df'].empty:
            control_results['derivative_df'].to_excel(writer, sheet_name='Control_Derivatives', index=False)
            print(f"  Saved derivative data: {len(control_results['derivative_df'])} records")

        if not control_results['peak_df'].empty:
            control_results['peak_df'].to_excel(writer, sheet_name='Control_Peaks', index=False)
            print(f"  Saved peak data: {len(control_results['peak_df'])} records")

        if not control_results['full_timeseries_df'].empty:
            control_results['full_timeseries_df'].to_excel(writer, sheet_name='Control_Full_Timeseries', index=False)
            print(f"  Saved full timeseries: {len(control_results['full_timeseries_df'])} records")

        # Save thresholds
        if control_thresholds:
            threshold_records = []
            for region, region_thresholds in control_thresholds.items():
                for protein, thresh_data in region_thresholds.items():
                    if thresh_data is not None:
                        threshold_records.append({
                            'Region': region,
                            'Protein': protein,
                            'Upper_Threshold': thresh_data['upper_threshold'],
                            'Lower_Threshold': thresh_data['lower_threshold'],
                            'Single_Threshold': thresh_data['single_threshold'],
                            'Mean': thresh_data['mean'],
                            'Std': thresh_data['std'],
                            'Q1': thresh_data['q1'],
                            'Q3': thresh_data['q3'],
                            'IQR': thresh_data['iqr'],
                            'N_Samples': thresh_data['n_samples'],
                            'Method': thresh_data['method']
                        })

            if threshold_records:
                threshold_df = pd.DataFrame(threshold_records)
                threshold_df.to_excel(writer, sheet_name='Control_Thresholds', index=False)
                print(f"  Saved thresholds: {len(threshold_records)} entries")

        _create_control_summary_sheet(writer, control_results, control_thresholds)

    print(f"Control results saved to {output_file}")


def _create_control_summary_sheet(writer, control_results, control_thresholds):
    """Create summary sheet."""
    if not control_results['intensity_df'].empty:
        intensity_df = control_results['intensity_df']

        file_summary = intensity_df.groupby(['File', 'Region', 'Protein']).agg({
            'Value': ['count', 'mean', 'std', 'min', 'max'],
            'Time': ['min', 'max']
        }).round(3)

        file_summary.columns = ['_'.join(col).strip() for col in file_summary.columns]
        file_summary = file_summary.reset_index()
        file_summary['Duration_s'] = file_summary['Time_max'] - file_summary['Time_min']

        file_summary.to_excel(writer, sheet_name='Control_File_Summary', index=False)

    if control_thresholds:
        threshold_summary = []
        for region, region_thresholds in control_thresholds.items():
            for protein, thresh_data in region_thresholds.items():
                if thresh_data is not None:
                    threshold_summary.append({
                        'Region': region,
                        'Protein': protein,
                        'Upper_Threshold': thresh_data['upper_threshold'],
                        'Lower_Threshold': thresh_data['lower_threshold'],
                        'Baseline_Mean': thresh_data['mean'],
                        'Baseline_Std': thresh_data['std'],
                        'Data_Points': thresh_data['n_samples']
                    })

        if threshold_summary:
            threshold_summary_df = pd.DataFrame(threshold_summary)
            threshold_summary_df.to_excel(writer, sheet_name='Threshold_Summary', index=False)

    print("  Created summary sheets")


def create_control_histograms(control_results, output_folder="Control_Histograms"):
    """Create histogram plots showing control data distribution."""
    print(f"\nCreating control data histograms...")

    import matplotlib.pyplot as plt

    os.makedirs(output_folder, exist_ok=True)

    if control_results['intensity_df'].empty:
        print("  No control intensity data for histograms")
        return

    intensity_df = control_results['intensity_df']
    combinations = intensity_df[['Region', 'Protein']].drop_duplicates()

    if len(combinations) == 0:
        print("  No data combinations found")
        return

    n_combinations = len(combinations)
    n_cols = min(2, n_combinations)
    n_rows = (n_combinations + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
    if n_combinations == 1:
        axes = [axes]
    elif n_rows == 1:
        axes = [axes] if n_combinations == 1 else axes
    else:
        axes = axes.flatten()

    fig.suptitle('Control Data Distribution with Thresholds', fontsize=16, y=0.98)

    for idx, (_, row) in enumerate(combinations.iterrows()):
        region = row['Region']
        protein = row['Protein']
        ax = axes[idx]

        subset = intensity_df[
            (intensity_df['Region'] == region) &
            (intensity_df['Protein'] == protein)
        ]

        if not subset.empty:
            values = subset['Value'].values
            values = values[~np.isnan(values)]

            if len(values) > 0:
                ax.hist(values, bins=30, alpha=0.7, color='lightblue',
                       edgecolor='black', density=True)

                mean_val = np.mean(values)
                std_val = np.std(values)
                q1 = np.percentile(values, 25)
                q3 = np.percentile(values, 75)
                iqr_val = iqr(values)
                upper_threshold = q3 + 1.5 * iqr_val
                lower_threshold = q1 - 1.5 * iqr_val

                ax.axvline(mean_val, color='green', linestyle='--', linewidth=2,
                          label=f'Mean: {mean_val:.3f}')
                ax.axvline(q3, color='orange', linestyle='--', linewidth=2,
                          label=f'Q3: {q3:.3f}')
                ax.axvline(upper_threshold, color='red', linestyle='-', linewidth=2,
                          label=f'Upper Threshold: {upper_threshold:.3f}')
                ax.axvline(lower_threshold, color='purple', linestyle='-', linewidth=2,
                          label=f'Lower Threshold: {lower_threshold:.3f}')

                stats_text = (f'n = {len(values)}\n'
                            f'Mean = {mean_val:.3f}\n'
                            f'Std = {std_val:.3f}\n'
                            f'IQR = {iqr_val:.3f}')

                ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                       verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                       fontsize=9)

                ax.set_title(f'{region} - {protein}')
                ax.set_xlabel('Normalized Intensity (F/F0)')
                ax.set_ylabel('Density')
                ax.legend(loc='upper right', fontsize=8)
                ax.grid(True, alpha=0.3)
            else:
                ax.text(0.5, 0.5, f'No data\n{region} - {protein}',
                       transform=ax.transAxes, ha='center', va='center')
                ax.set_title(f'{region} - {protein}')

    for idx in range(n_combinations, len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()

    plot_path = os.path.join(output_folder, 'control_data_histograms.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  Histogram saved: {plot_path}")


def integrate_with_main_pipeline(control_folder, proteins, reaction_types, sheet_names,
                                normalization_method, analysis_window_duration):
    """Main integration function for use in main_controller."""
    if not control_folder or not os.path.exists(control_folder):
        print("No control folder specified or folder doesn't exist")
        return {}, {}

    control_results, control_thresholds = process_control_data(
        control_folder=control_folder,
        proteins=proteins,
        reaction_types=reaction_types,
        sheet_names=sheet_names,
        normalization_method=normalization_method,
        analysis_window_duration=analysis_window_duration
    )

    if control_results and not control_results['intensity_df'].empty:
        save_control_results(control_results, control_thresholds)
        create_control_histograms(control_results)

    return control_results, control_thresholds


if __name__ == "__main__":
    print("Clean Control Data Processing Module")
    print("===================================")
    print("Processes control data with continuous interpolation")
    print("for reliable threshold calculation.")