"""
FIXED DURATION ANALYSIS MODULE
==============================
Key fixes:
- Removed all hardcoded protein names
- Uses proteins passed from main controller
- Removed duplicate control processing
- Uses clean_control_processing for thresholds
- Consistent time axis handling
"""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import find_peaks
from scipy.stats import iqr
import matplotlib.pyplot as plt
import os


def analyze_signal_with_threshold(time, intensity, threshold, common_time,
                                  analysis_type="duration", protein_name="Unknown"):
    """
    Unified duration analysis - detects episodes above threshold.
    Only counts POST-STIMULUS episodes (t >= 0).
    """
    if threshold is None:
        return create_empty_duration_analysis_result()

    if len(time) == 0 or len(intensity) == 0 or np.all(np.isnan(intensity)):
        return create_empty_duration_analysis_result()

    # Interpolate to common time axis
    try:
        if len(time) != len(common_time) or not np.array_equal(time, common_time):
            if np.any(np.diff(time) <= 0):
                valid_indices = np.where(np.diff(time) > 0)[0] + 1
                valid_indices = np.concatenate(([0], valid_indices))
                time = time[valid_indices]
                intensity = intensity[valid_indices]

            interp_fn = interp1d(time, intensity, kind='linear',
                                 bounds_error=False, fill_value="extrapolate")
            intensity_common = interp_fn(common_time)
        else:
            intensity_common = intensity
    except Exception as e:
        print(f"Interpolation error for {protein_name}: {e}")
        return create_empty_duration_analysis_result()

    # Find where signal is above threshold
    above_threshold = intensity_common > threshold

    # Only consider POST-STIMULUS episodes
    post_stimulus_mask = common_time >= 0
    above_threshold_post_stim = above_threshold & post_stimulus_mask

    above_count_post_stim = np.sum(above_threshold_post_stim)
    print(f"  Found {above_count_post_stim} POST-STIMULUS points above threshold for {protein_name}")

    if not np.any(above_threshold_post_stim):
        print(f"  No {protein_name} signal above threshold POST-STIMULUS")
        return {
            'total_duration_above_threshold': 0,
            'above_threshold': above_threshold,
            'above_threshold_post_stim': above_threshold_post_stim,
            'peak_time': np.nan,
            'peak_intensity': np.nan,
            'intensity': intensity_common,
            'num_episodes': 0,
            'episode_durations': [],
            'episode_max_values': [],
            'episode_mean_values': [],
            'episode_start_times': [],
            'episode_end_times': [],
            'episode_start_indices': [],
            'episode_end_indices': [],
            'start_time': np.nan,
            'end_time': np.nan,
            'longest_episode_duration': 0,
            'average_episode_duration': 0,
            'time_axis': common_time,
            'duration_s': 0,
            'num_spikes': 0
        }

    # Find episodes (continuous regions above threshold) - POST-STIMULUS ONLY
    transitions = np.diff(above_threshold_post_stim.astype(int))
    rising_edges = np.where(transitions == 1)[0] + 1
    falling_edges = np.where(transitions == -1)[0] + 1

    if above_threshold_post_stim[0]:
        rising_edges = np.insert(rising_edges, 0, 0)
    if above_threshold_post_stim[-1]:
        falling_edges = np.append(falling_edges, len(above_threshold_post_stim))

    # Calculate episode statistics
    num_episodes = min(len(rising_edges), len(falling_edges))
    episode_durations = []
    episode_max_values = []
    episode_mean_values = []
    episode_start_times = []
    episode_end_times = []
    episode_start_indices = []
    episode_end_indices = []

    for i in range(num_episodes):
        if i < len(rising_edges) and i < len(falling_edges):
            if rising_edges[i] < falling_edges[i]:
                start_idx = rising_edges[i]
                end_idx = falling_edges[i]

                episode_start_time = common_time[start_idx]
                if episode_start_time >= 0:  # POST-STIMULUS only
                    duration_s = common_time[end_idx - 1] - common_time[start_idx]
                    episode_values = intensity_common[start_idx:end_idx]

                    episode_durations.append(duration_s)
                    episode_max_values.append(np.max(episode_values))
                    episode_mean_values.append(np.mean(episode_values))
                    episode_start_times.append(common_time[start_idx])
                    episode_end_times.append(common_time[end_idx - 1])
                    episode_start_indices.append(start_idx)
                    episode_end_indices.append(end_idx)

    num_episodes = len(episode_durations)

    # Global peak
    peak_idx = np.nanargmax(intensity_common)
    peak_intensity = intensity_common[peak_idx]
    peak_time = common_time[peak_idx]

    # Total duration
    total_duration = sum(episode_durations)
    longest_episode = max(episode_durations) if episode_durations else 0
    average_episode = np.mean(episode_durations) if episode_durations else 0

    print(f"  {protein_name}: {num_episodes} POST-STIMULUS episodes, {total_duration:.1f}s total")

    return {
        'total_duration_above_threshold': total_duration,
        'above_threshold': above_threshold,
        'above_threshold_post_stim': above_threshold_post_stim,
        'peak_time': peak_time,
        'peak_intensity': peak_intensity,
        'intensity': intensity_common,
        'num_episodes': num_episodes,
        'episode_durations': episode_durations,
        'episode_max_values': episode_max_values,
        'episode_mean_values': episode_mean_values,
        'episode_start_times': episode_start_times,
        'episode_end_times': episode_end_times,
        'episode_start_indices': episode_start_indices,
        'episode_end_indices': episode_end_indices,
        'start_time': episode_start_times[0] if episode_start_times else np.nan,
        'end_time': episode_end_times[-1] if episode_end_times else np.nan,
        'longest_episode_duration': longest_episode,
        'average_episode_duration': average_episode,
        'time_axis': common_time,
        'duration_s': total_duration,
        'num_spikes': num_episodes
    }


def create_empty_duration_analysis_result():
    """Create empty duration analysis result."""
    return {
        'total_duration_above_threshold': np.nan,
        'above_threshold': np.array([]),
        'peak_time': np.nan,
        'peak_intensity': np.nan,
        'intensity': np.array([]),
        'num_episodes': 0,
        'episode_durations': [],
        'episode_max_values': [],
        'episode_mean_values': [],
        'episode_start_times': [],
        'episode_end_times': [],
        'episode_start_indices': [],
        'episode_end_indices': [],
        'start_time': np.nan,
        'end_time': np.nan,
        'longest_episode_duration': 0,
        'average_episode_duration': 0,
        'time_axis': np.array([]),
        'duration_s': np.nan,
        'num_spikes': 0
    }


def add_duration_analysis(base_folder, control_folder=None, threshold_method="unified",
                          reaction_types=None, sheet_names=None, processed_results=None,
                          use_full_timeseries=False, analysis_window_duration=None):
    """
    FIXED: Standard duration analysis using processed results and clean control thresholds.
    NO protein names hardcoded - uses detected proteins from processed_results.
    """
    print(f"\n📈 STANDARD DURATION ANALYSIS")
    print("=" * 60)

    if processed_results is None:
        print("❌ No processed results provided")
        return None, None

    # Get data
    if use_full_timeseries and 'full_timeseries_df' in processed_results:
        data_df = processed_results['full_timeseries_df']
        data_source = "full time series"
    else:
        data_df = processed_results['intensity_df']
        data_source = "analysis window"

    print(f"📊 Using {data_source} data")

    # Use defaults if not provided
    if reaction_types is None:
        reaction_types = data_df['Reaction'].unique()
    if sheet_names is None:
        sheet_names = data_df['Region'].unique()

    # AUTO-DETECT PROTEINS from processed data
    detected_proteins = list(data_df['Protein'].unique())
    if not detected_proteins:
        print("❌ No proteins found in processed data")
        return None, None

    print(f"🔬 Detected proteins: {detected_proteins}")
    first_protein = detected_proteins[0]

    # Create output folder
    duration_folder = "Duration_Analysis"
    os.makedirs(duration_folder, exist_ok=True)

    # Get thresholds from clean control processing
    control_thresholds = {}
    if control_folder and os.path.exists(control_folder):
        print(f"📊 Getting thresholds from control data...")
        try:
            from clean_control_processing import process_control_data

            _, control_thresholds = process_control_data(
                control_folder=control_folder,
                proteins=detected_proteins,
                reaction_types=reaction_types,
                sheet_names=sheet_names,
                normalization_method='mean',
                analysis_window_duration=analysis_window_duration
            )

            if control_thresholds:
                print(f"✅ Control thresholds calculated for {len(control_thresholds)} regions")
        except Exception as e:
            print(f"⚠️ Error getting control thresholds: {e}")
            control_thresholds = {}

    # Process duration analysis
    duration_results = []
    episode_results = []

    unique_files = data_df[['File', 'Reaction']].drop_duplicates()

    for _, file_info in unique_files.iterrows():
        file_name = file_info['File']
        reaction = file_info['Reaction']

        print(f"\n🔍 Processing {file_name} ({reaction})")

        for region in sheet_names:
            for protein in detected_proteins:
                protein_data = data_df[
                    (data_df['File'] == file_name) &
                    (data_df['Reaction'] == reaction) &
                    (data_df['Region'] == region) &
                    (data_df['Protein'] == protein) &
                    (data_df['DataType'] == 'Intensity')
                    ]

                if protein_data.empty or protein_data.get('DataMissing', pd.Series([True])).iloc[0]:
                    continue

                # Get threshold
                threshold = None
                threshold_method_desc = "No threshold"

                # Try control threshold first
                if region in control_thresholds and protein in control_thresholds[region]:
                    thresh_info = control_thresholds[region][protein]
                    if thresh_info is not None:
                        threshold = thresh_info['upper_threshold']
                        threshold_method_desc = f"Control threshold (n={thresh_info.get('n_samples', 0)})"

                # Fallback to experimental pre-stimulus
                if threshold is None:
                    try:
                        pre_stim_data = protein_data[protein_data['Time'] < 0]['Value'].values
                        pre_stim_clean = pre_stim_data[~np.isnan(pre_stim_data)]

                        if len(pre_stim_clean) >= 4:
                            q3 = np.percentile(pre_stim_clean, 75)
                            iqr_value = iqr(pre_stim_clean)
                            threshold = q3 + 1.5 * iqr_value
                            threshold_method_desc = f"Experimental IQR (n={len(pre_stim_clean)})"
                    except Exception as e:
                        continue

                if threshold is None:
                    continue

                # Run analysis
                time_data = protein_data['Time'].values
                intensity_data = protein_data['Value'].values

                result = analyze_signal_with_threshold(
                    time_data, intensity_data, threshold, time_data,
                    analysis_type="duration", protein_name=f"{protein} ({region})"
                )

                # Add metadata
                result.update({
                    'File': file_name,
                    'Reaction': reaction,
                    'Region': region,
                    'Protein': protein,
                    'Threshold': threshold,
                    'Threshold_Method': threshold_method_desc,
                    'Data_Source': data_source,
                    'Analysis_Window_Duration': analysis_window_duration
                })

                duration_results.append(result)

                # Process episodes
                for i in range(result['num_episodes']):
                    if i < len(result['episode_durations']):
                        episode_results.append({
                            'File': file_name,
                            'Reaction': reaction,
                            'Region': region,
                            'Protein': protein,
                            'Episode_Number': i + 1,
                            'Duration_s': result['episode_durations'][i],
                            'Max_Value': result['episode_max_values'][i],
                            'Mean_Value': result['episode_mean_values'][i],
                            'Start_Time': result['episode_start_times'][i],
                            'End_Time': result['episode_end_times'][i],
                            'Threshold': threshold,
                            'Threshold_Method': threshold_method_desc,
                            'Data_Source': data_source
                        })

    # Convert to DataFrames
    duration_df = None
    episode_df = None

    if duration_results:
        clean_results = []
        for result in duration_results:
            clean_result = {k: v for k, v in result.items()
                            if np.isscalar(v) or isinstance(v, str)}
            clean_results.append(clean_result)

        duration_df = pd.DataFrame(clean_results)
        episode_df = pd.DataFrame(episode_results) if episode_results else None

        print(f"\n✅ Duration analysis complete:")
        print(f"  - Duration records: {len(duration_df)}")
        print(f"  - Episode records: {len(episode_df) if episode_df is not None else 0}")

        # Save results
        time_suffix = "_full" if use_full_timeseries else f"_{int(analysis_window_duration)}s" if analysis_window_duration else "_200s"
        output_file = os.path.join(duration_folder, f"duration_analysis{time_suffix}.xlsx")

        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            duration_df.to_excel(writer, sheet_name='Duration_Data', index=False)

            if episode_df is not None and not episode_df.empty:
                episode_df.to_excel(writer, sheet_name='Episode_Details', index=False)

            # Add threshold information
            if control_thresholds:
                threshold_data = []
                for region, region_thresholds in control_thresholds.items():
                    for protein, thresh_info in region_thresholds.items():
                        if thresh_info is not None:
                            threshold_data.append({
                                'Region': region,
                                'Protein': protein,
                                'Upper_Threshold': thresh_info['upper_threshold'],
                                'Lower_Threshold': thresh_info.get('lower_threshold', np.nan),
                                'Method': thresh_info['method'],
                                'N_Samples': thresh_info['n_samples'],
                                'Mean': thresh_info.get('mean', np.nan),
                                'Std': thresh_info.get('std', np.nan)
                            })

                if threshold_data:
                    threshold_df = pd.DataFrame(threshold_data)
                    threshold_df.to_excel(writer, sheet_name='Thresholds', index=False)

            # Metadata
            metadata = pd.DataFrame({
                'Parameter': ['ANALYSIS_TYPE', 'ANALYSIS_WINDOW_DURATION',
                              'THRESHOLD_SOURCE', 'DATA_SOURCE',
                              'PROTEINS_ANALYZED', 'USE_FULL_TIMESERIES'],
                'Value': ['Standard Duration Analysis',
                          f"{analysis_window_duration}s" if analysis_window_duration else "Default",
                          'Control data' if control_thresholds else 'Experimental pre-stimulus',
                          data_source,
                          str(detected_proteins),
                          use_full_timeseries]
            })
            metadata.to_excel(writer, sheet_name='Metadata', index=False)

        print(f"💾 Duration analysis saved to {output_file}")

        return duration_df, episode_df
    else:
        print("❌ No duration analysis results generated")
        return None, None