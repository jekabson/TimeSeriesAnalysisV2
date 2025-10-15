"""
FIXED BIDIRECTIONAL DURATION ANALYSIS MODULE
============================================
Key fixes:
- Special characters fixed
- No hardcoded protein names
- Uses detected proteins from processed results
- Uses clean_control_processing for thresholds
"""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import find_peaks
from scipy.stats import iqr
import matplotlib.pyplot as plt
import seaborn as sns
import os


def simple_recovery_check(intensity_common, common_time, start_idx, end_idx, baseline_level):
    """Check if signal recovers to 80% of baseline within 10 seconds after valley."""
    if end_idx >= len(common_time):
        return False

    valley_end_time = common_time[end_idx - 1]
    future_mask = (common_time > valley_end_time) & (common_time <= valley_end_time + 10)

    if not np.any(future_mask):
        return False

    future_intensity = intensity_common[future_mask]
    future_intensity_clean = future_intensity[~np.isnan(future_intensity)]

    if len(future_intensity_clean) == 0:
        return False

    recovery_threshold = baseline_level * 0.8
    max_recovery = np.max(future_intensity_clean)

    return max_recovery >= recovery_threshold


class BidirectionalDurationAnalyzer:
    """Enhanced duration analyzer that detects both elevations and valleys."""

    def __init__(self, output_folder="Bidirectional_Duration_Analysis"):
        self.output_folder = output_folder
        os.makedirs(output_folder, exist_ok=True)
        print(f"[BIDIRECTIONAL] Duration Analyzer initialized")
        print(f"   Output folder: {output_folder}")

    def analyze_signal_bidirectionally(self, time, intensity, upper_threshold, lower_threshold,
                                      common_time, protein_name="Unknown"):
        """
        Analyze signal for both above and below threshold episodes.
        Only counts POST-STIMULUS episodes (t >= 0).
        """
        if upper_threshold is None and lower_threshold is None:
            return self._create_empty_bidirectional_result()

        if len(time) == 0 or len(intensity) == 0 or np.all(np.isnan(intensity)):
            return self._create_empty_bidirectional_result()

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
            return self._create_empty_bidirectional_result()

        # Post-stimulus mask
        post_stimulus_mask = common_time >= 0

        # Initialize containers
        above_episodes = []
        below_episodes = []
        all_episodes = []

        total_above_duration = 0
        total_below_duration = 0
        peak_idx = np.nanargmax(intensity_common)
        valley_idx = np.nanargmin(intensity_common)

        # ABOVE THRESHOLD ANALYSIS
        if upper_threshold is not None:
            above_threshold_mask = intensity_common > upper_threshold
            above_threshold_post_stim = above_threshold_mask & post_stimulus_mask

            print(f"  {protein_name} - Upper threshold {upper_threshold:.4f}: {np.sum(above_threshold_post_stim)} POST-STIMULUS points above")

            if np.any(above_threshold_post_stim):
                transitions = np.diff(above_threshold_post_stim.astype(int))
                rising_edges = np.where(transitions == 1)[0] + 1
                falling_edges = np.where(transitions == -1)[0] + 1

                if above_threshold_post_stim[0]:
                    rising_edges = np.insert(rising_edges, 0, 0)
                if above_threshold_post_stim[-1]:
                    falling_edges = np.append(falling_edges, len(above_threshold_post_stim))

                for i in range(min(len(rising_edges), len(falling_edges))):
                    start_idx = rising_edges[i]
                    end_idx = falling_edges[i]

                    episode_start_time = common_time[start_idx]
                    if episode_start_time >= 0:
                        duration_s = common_time[end_idx - 1] - common_time[start_idx]
                        episode_values = intensity_common[start_idx:end_idx]

                        episode_data = {
                            'type': 'above_threshold',
                            'start_time': episode_start_time,
                            'end_time': common_time[end_idx - 1],
                            'start_idx': start_idx,
                            'end_idx': end_idx,
                            'duration': duration_s,
                            'max_value': np.max(episode_values),
                            'mean_value': np.mean(episode_values),
                            'threshold_used': upper_threshold,
                            'threshold_type': 'upper'
                        }
                        above_episodes.append(episode_data)
                        all_episodes.append(episode_data)
                        total_above_duration += duration_s

        # BELOW THRESHOLD ANALYSIS
        if lower_threshold is not None:
            below_threshold_mask = intensity_common < lower_threshold
            below_threshold_post_stim = below_threshold_mask & post_stimulus_mask

            print(f"  {protein_name} - Lower threshold {lower_threshold:.4f}: {np.sum(below_threshold_post_stim)} POST-STIMULUS points below")

            if np.any(below_threshold_post_stim):
                transitions = np.diff(below_threshold_post_stim.astype(int))
                falling_edges = np.where(transitions == 1)[0] + 1
                rising_edges = np.where(transitions == -1)[0] + 1

                if below_threshold_post_stim[0]:
                    falling_edges = np.insert(falling_edges, 0, 0)
                if below_threshold_post_stim[-1]:
                    rising_edges = np.append(rising_edges, len(below_threshold_post_stim))

                for i in range(min(len(falling_edges), len(rising_edges))):
                    start_idx = falling_edges[i]
                    end_idx = rising_edges[i]

                    episode_start_time = common_time[start_idx]
                    if episode_start_time >= 0:
                        baseline_level = np.nanmean(intensity_common[common_time < 0])
                        episode_values = intensity_common[start_idx:end_idx]
                        actually_below_threshold = np.any(episode_values < lower_threshold)
                        min_value_in_episode = np.nanmin(episode_values)

                        if not actually_below_threshold:
                            continue

                        if simple_recovery_check(intensity_common, common_time, start_idx, end_idx, baseline_level):
                            duration_s = common_time[end_idx - 1] - common_time[start_idx]

                            episode_data = {
                                'type': 'below_threshold',
                                'start_time': episode_start_time,
                                'end_time': common_time[end_idx - 1],
                                'start_idx': start_idx,
                                'end_idx': end_idx,
                                'duration': duration_s,
                                'min_value': np.min(episode_values),
                                'mean_value': np.mean(episode_values),
                                'threshold_used': lower_threshold,
                                'threshold_type': 'lower'
                            }
                            below_episodes.append(episode_data)
                            all_episodes.append(episode_data)
                            total_below_duration += duration_s

        total_episode_duration = total_above_duration + total_below_duration

        # Build comprehensive result
        result = {
            # Backward compatibility
            'total_duration_above_threshold': total_above_duration,
            'above_threshold': intensity_common > upper_threshold if upper_threshold is not None else np.zeros_like(intensity_common, dtype=bool),
            'peak_time': common_time[peak_idx],
            'peak_intensity': intensity_common[peak_idx],
            'intensity': intensity_common,
            'num_episodes': len(above_episodes),
            'episode_durations': [ep['duration'] for ep in above_episodes],
            'episode_max_values': [ep['max_value'] for ep in above_episodes],
            'episode_mean_values': [ep['mean_value'] for ep in above_episodes],
            'episode_start_times': [ep['start_time'] for ep in above_episodes],
            'episode_end_times': [ep['end_time'] for ep in above_episodes],
            'episode_start_indices': [ep['start_idx'] for ep in above_episodes],
            'episode_end_indices': [ep['end_idx'] for ep in above_episodes],

            # Bidirectional fields
            'total_duration_below_threshold': total_below_duration,
            'below_threshold': intensity_common < lower_threshold if lower_threshold is not None else np.zeros_like(intensity_common, dtype=bool),
            'valley_time': common_time[valley_idx],
            'valley_intensity': intensity_common[valley_idx],
            'num_above_episodes': len(above_episodes),
            'num_below_episodes': len(below_episodes),
            'num_total_episodes': len(all_episodes),

            'above_episode_durations': [ep['duration'] for ep in above_episodes],
            'above_episode_max_values': [ep['max_value'] for ep in above_episodes],
            'above_episode_mean_values': [ep['mean_value'] for ep in above_episodes],
            'above_episode_start_times': [ep['start_time'] for ep in above_episodes],
            'above_episode_end_times': [ep['end_time'] for ep in above_episodes],

            'below_episode_durations': [ep['duration'] for ep in below_episodes],
            'below_episode_min_values': [ep['min_value'] for ep in below_episodes],
            'below_episode_mean_values': [ep['mean_value'] for ep in below_episodes],
            'below_episode_start_times': [ep['start_time'] for ep in below_episodes],
            'below_episode_end_times': [ep['end_time'] for ep in below_episodes],

            'all_episodes': all_episodes,
            'total_episode_duration': total_episode_duration,
            'upper_threshold': upper_threshold,
            'lower_threshold': lower_threshold,

            'longest_above_episode': max([ep['duration'] for ep in above_episodes]) if above_episodes else 0,
            'longest_below_episode': max([ep['duration'] for ep in below_episodes]) if below_episodes else 0,
            'average_above_episode': np.mean([ep['duration'] for ep in above_episodes]) if above_episodes else 0,
            'average_below_episode': np.mean([ep['duration'] for ep in below_episodes]) if below_episodes else 0,

            'time_axis': common_time,

            # Backward compatibility aliases
            'duration_s': total_above_duration,
            'num_spikes': len(above_episodes),
            'spike_durations': [ep['duration'] for ep in above_episodes],
            'spike_max_values': [ep['max_value'] for ep in above_episodes],
            'spike_mean_values': [ep['mean_value'] for ep in above_episodes],
            'spike_start_times': [ep['start_time'] for ep in above_episodes],
            'spike_end_times': [ep['end_time'] for ep in above_episodes],
        }

        return result

    def _create_empty_bidirectional_result(self):
        """Create empty bidirectional result."""
        return {
            'total_duration_above_threshold': 0,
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
            'total_duration_below_threshold': 0,
            'below_threshold': np.array([]),
            'valley_time': np.nan,
            'valley_intensity': np.nan,
            'num_above_episodes': 0,
            'num_below_episodes': 0,
            'num_total_episodes': 0,
            'all_episodes': [],
            'time_axis': np.array([])
        }

    def create_bidirectional_plots(self, result, file_name, region, protein,
                                   use_full_timeseries=False, analysis_window_duration=None):
        """Create enhanced plots showing both above and below threshold episodes."""

        if use_full_timeseries:
            time_suffix = "_full"
            time_desc = "Full Time Series"
        elif analysis_window_duration is not None:
            time_suffix = f"_{int(analysis_window_duration)}s"
            time_desc = f"Analysis Window ({analysis_window_duration}s)"
        else:
            time_suffix = "_200s"
            time_desc = "Analysis Window (200s)"

        plots_folder = os.path.join(self.output_folder, "Plots")
        os.makedirs(plots_folder, exist_ok=True)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

        intensity = result.get('intensity', [])
        time_axis = result.get('time_axis', [])

        if len(intensity) == 0 or len(time_axis) == 0:
            print(f"  No data to plot for {protein} in {region}")
            return

        # Plot 1: Signal with episodes marked
        ax1.plot(time_axis, intensity, 'b-', alpha=0.8, linewidth=1.5,
                label=f'{protein} intensity')

        # Mark above threshold episodes
        if result.get('above_threshold') is not None:
            above_mask = result['above_threshold']
            post_stim_mask = time_axis >= 0
            above_post_stim = above_mask & post_stim_mask
            above_indices = np.where(above_post_stim)[0]
            if len(above_indices) > 0:
                ax1.plot(time_axis[above_indices], intensity[above_indices], 'ro',
                        alpha=0.7, markersize=4, label='Above threshold (elevations)')

        # Mark below threshold episodes
        if result.get('below_threshold') is not None:
            below_mask = result['below_threshold']
            post_stim_mask = time_axis >= 0
            below_post_stim = below_mask & post_stim_mask
            below_indices = np.where(below_post_stim)[0]
            if len(below_indices) > 0:
                ax1.plot(time_axis[below_indices], intensity[below_indices], 'go',
                        alpha=0.7, markersize=4, label='Below threshold (valleys)')

        # Add threshold lines
        if result.get('upper_threshold') is not None:
            ax1.axhline(result['upper_threshold'], color='r', linestyle='--', alpha=0.7,
                       label=f'Upper threshold ({result["upper_threshold"]:.3f})')

        if result.get('lower_threshold') is not None:
            ax1.axhline(result['lower_threshold'], color='g', linestyle='--', alpha=0.7,
                       label=f'Lower threshold ({result["lower_threshold"]:.3f})')

        # Mark episode boundaries
        for start_time in result.get('above_episode_start_times', []):
            if start_time >= 0:
                ax1.axvline(start_time, color='r', linestyle=':', alpha=0.5, linewidth=1)

        for start_time in result.get('below_episode_start_times', []):
            if start_time >= 0:
                ax1.axvline(start_time, color='g', linestyle=':', alpha=0.5, linewidth=1)

        ax1.axvline(0, color='orange', linestyle='-', linewidth=2, alpha=0.8,
                   label='FRAP Stimulus')

        ax1.set_title(f'{region} - {protein} - Bidirectional Episode Detection', fontsize=14)
        ax1.set_ylabel('Intensity (F/F0)')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(time_axis[0], time_axis[-1])

        # Plot 2: Episode timeline
        ax2.set_xlim(time_axis[0], time_axis[-1])
        ax2.set_ylim(-0.6, 1.6)

        # Draw above threshold episodes
        for i, (start, end) in enumerate(zip(result.get('above_episode_start_times', []),
                                            result.get('above_episode_end_times', []))):
            if start >= 0:
                duration = end - start
                ax2.barh(1, duration, left=start, height=0.4, color='red', alpha=0.7,
                        label='Above episodes' if i == 0 else '')
                ax2.text(start + duration / 2, 1, f'{duration:.1f}s', ha='center', va='center',
                        fontsize=8, color='white', weight='bold')

        # Draw below threshold episodes
        for i, (start, end) in enumerate(zip(result.get('below_episode_start_times', []),
                                            result.get('below_episode_end_times', []))):
            if start >= 0:
                duration = end - start
                ax2.barh(0, duration, left=start, height=0.4, color='green', alpha=0.7,
                        label='Below episodes' if i == 0 else '')
                ax2.text(start + duration / 2, 0, f'{duration:.1f}s', ha='center', va='center',
                        fontsize=8, color='white', weight='bold')

        ax2.axvline(0, color='orange', linestyle='-', linewidth=2, alpha=0.8)
        ax2.set_xlabel('Time (s)')
        ax2.set_ylabel('Episode Type')
        ax2.set_yticks([0, 1])
        ax2.set_yticklabels(['Below Threshold\n(Valleys)', 'Above Threshold\n(Elevations)'])
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax2.grid(True, alpha=0.3)

        num_above = result.get('num_above_episodes', 0)
        num_below = result.get('num_below_episodes', 0)
        total_above_dur = result.get('total_duration_above_threshold', 0)
        total_below_dur = result.get('total_duration_below_threshold', 0)

        summary_text = (f'Bidirectional Episode Summary ({time_desc}):\n'
                       f'- {num_above} elevation episodes ({total_above_dur:.1f}s total)\n'
                       f'- {num_below} valley episodes ({total_below_dur:.1f}s total)\n'
                       f'- Total active time: {total_above_dur + total_below_dur:.1f}s')

        ax2.text(0.02, 0.95, summary_text, transform=ax2.transAxes,
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8),
                fontsize=9, verticalalignment='top')

        plt.tight_layout()

        base_name = os.path.splitext(file_name)[0]
        plot_filename = f"{base_name}_{region}_{protein}_bidirectional{time_suffix}.png"
        plot_path = os.path.join(plots_folder, plot_filename)
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"  Created bidirectional plot: {plot_path}")
        return plot_path


def run_bidirectional_duration_analysis(base_folder, control_folder=None,
                                       threshold_method="unified", reaction_types=None,
                                       sheet_names=None, processed_results=None,
                                       use_full_timeseries=False, analysis_window_duration=None):
    """
    FIXED: Bidirectional analysis using processed results and detected proteins.
    """
    print(f"\n[BIDIRECTIONAL ANALYSIS]")
    print("=" * 60)

    if processed_results is None:
        print("No processed results provided")
        return None, None

    # Get data
    if use_full_timeseries and 'full_timeseries_df' in processed_results:
        data_df = processed_results['full_timeseries_df']
        data_source = "full time series"
    else:
        data_df = processed_results['intensity_df']
        data_source = "analysis window"

    print(f"Using {data_source} data")

    # Use defaults if not provided
    if reaction_types is None:
        reaction_types = data_df['Reaction'].unique()
    if sheet_names is None:
        sheet_names = data_df['Region'].unique()

    # AUTO-DETECT PROTEINS from processed data
    detected_proteins = list(data_df['Protein'].unique())
    if not detected_proteins:
        print("No proteins found in processed data")
        return None, None

    print(f"Detected proteins: {detected_proteins}")

    # Check for existing output to prevent duplicates
    if use_full_timeseries:
        time_suffix = "_full"
    elif analysis_window_duration is not None:
        time_suffix = f"_{int(analysis_window_duration)}s"
    else:
        time_suffix = "_200s"

    expected_output = f"Bidirectional_Duration_Analysis/bidirectional_duration_analysis{time_suffix}.xlsx"

    if os.path.exists(expected_output):
        print(f"\nBidirectional analysis output already exists: {expected_output}")
        print("Skipping to prevent duplicates.")
        try:
            duration_df = pd.read_excel(expected_output, sheet_name='Duration_Summary')
            try:
                episode_df = pd.read_excel(expected_output, sheet_name='All_Episodes')
            except:
                episode_df = None
            print(f"Loaded existing results: {len(duration_df)} records")
            return duration_df, episode_df
        except Exception as e:
            print(f"Could not load existing results: {e}")
            print("Proceeding with new analysis...")

    # Initialize analyzer
    analyzer = BidirectionalDurationAnalyzer()

    # Get thresholds from clean control processing
    control_thresholds = {}
    if control_folder and os.path.exists(control_folder):
        print(f"Getting bidirectional thresholds from control data...")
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
                print(f"Control thresholds calculated for {len(control_thresholds)} regions")
        except Exception as e:
            print(f"Error getting control thresholds: {e}")
            control_thresholds = {}

    # Process bidirectional analysis
    duration_results = []
    episode_results = []

    unique_files = data_df[['File', 'Reaction']].drop_duplicates()

    for _, file_info in unique_files.iterrows():
        file_name = file_info['File']
        reaction = file_info['Reaction']

        print(f"\nProcessing {file_name} ({reaction})")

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

                # Get thresholds
                upper_threshold = None
                lower_threshold = None
                threshold_method_desc = "No threshold"

                # Try control thresholds first
                if region in control_thresholds and protein in control_thresholds[region]:
                    thresh_info = control_thresholds[region][protein]
                    if thresh_info is not None:
                        upper_threshold = thresh_info['upper_threshold']
                        lower_threshold = thresh_info['lower_threshold']
                        threshold_method_desc = f"Control threshold (n={thresh_info.get('n_samples', 0)})"

                # Fallback to experimental pre-stimulus
                if upper_threshold is None or lower_threshold is None:
                    try:
                        pre_stim_data = protein_data[protein_data['Time'] < 0]['Value'].values
                        pre_stim_clean = pre_stim_data[~np.isnan(pre_stim_data)]

                        if len(pre_stim_clean) >= 4:
                            q1 = np.percentile(pre_stim_clean, 25)
                            q3 = np.percentile(pre_stim_clean, 75)
                            iqr_value = iqr(pre_stim_clean)
                            upper_threshold = q3 + 1.5 * iqr_value
                            lower_threshold = q1 - 1.5 * iqr_value
                            threshold_method_desc = f"Experimental IQR (n={len(pre_stim_clean)})"
                    except Exception as e:
                        continue

                if upper_threshold is None and lower_threshold is None:
                    continue

                # Run bidirectional analysis
                time_data = protein_data['Time'].values
                intensity_data = protein_data['Value'].values

                result = analyzer.analyze_signal_bidirectionally(
                    time_data, intensity_data, upper_threshold, lower_threshold,
                    time_data, protein_name=f"{protein} ({region})"
                )

                # Add metadata
                result.update({
                    'File': file_name,
                    'Reaction': reaction,
                    'Region': region,
                    'Protein': protein,
                    'Upper_Threshold': upper_threshold,
                    'Lower_Threshold': lower_threshold,
                    'Threshold_Method': threshold_method_desc,
                    'Data_Source': data_source
                })

                duration_results.append(result)

                # Process episodes
                for episode in result.get('all_episodes', []):
                    episode_data = {
                        'File': file_name,
                        'Reaction': reaction,
                        'Region': region,
                        'Protein': protein,
                        'Episode_Type': episode['type'],
                        'Start_Time': episode['start_time'],
                        'End_Time': episode['end_time'],
                        'Duration_s': episode['duration'],
                        'Mean_Value': episode['mean_value'],
                        'Threshold_Used': episode['threshold_used'],
                        'Threshold_Type': episode['threshold_type'],
                        'Data_Source': data_source
                    }

                    if episode['type'] == 'above_threshold':
                        episode_data['Max_Value'] = episode['max_value']
                    else:
                        episode_data['Min_Value'] = episode['min_value']

                    episode_results.append(episode_data)

                # Create individual plot
                analyzer.create_bidirectional_plots(result, file_name, region, protein,
                                                   use_full_timeseries, analysis_window_duration)

    # Convert to DataFrames and save
    if duration_results:
        duration_summary = []
        for result in duration_results:
            summary = {
                'File': result['File'],
                'Reaction': result['Reaction'],
                'Region': result['Region'],
                'Protein': result['Protein'],
                'Data_Source': result['Data_Source'],
                'Upper_Threshold': result['Upper_Threshold'],
                'Lower_Threshold': result['Lower_Threshold'],
                'Threshold_Method': result['Threshold_Method'],
                'num_episodes': result['num_above_episodes'],
                'total_duration_above_threshold': result['total_duration_above_threshold'],
                'longest_episode_duration': result['longest_above_episode'],
                'average_episode_duration': result['average_above_episode'],
                'num_below_episodes': result['num_below_episodes'],
                'total_duration_below_threshold': result['total_duration_below_threshold'],
                'longest_below_episode_duration': result['longest_below_episode'],
                'average_below_episode_duration': result['average_below_episode'],
                'num_total_episodes': result['num_total_episodes'],
                'total_active_duration': result['total_duration_above_threshold'] + result['total_duration_below_threshold'],
                'peak_time': result['peak_time'],
                'peak_intensity': result['peak_intensity'],
                'valley_time': result['valley_time'],
                'valley_intensity': result['valley_intensity'],
                'dynamic_range': result['peak_intensity'] - result['valley_intensity']
            }
            duration_summary.append(summary)

        duration_df = pd.DataFrame(duration_summary)
        episode_df = pd.DataFrame(episode_results) if episode_results else None

        print(f"\nBidirectional analysis complete:")
        print(f"  - Duration records: {len(duration_df)}")
        print(f"  - Episode records: {len(episode_df) if episode_df is not None else 0}")

        # Save to Excel
        output_file = f"Bidirectional_Duration_Analysis/bidirectional_duration_analysis{time_suffix}.xlsx"

        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            duration_df.to_excel(writer, sheet_name='Duration_Summary', index=False)

            if episode_df is not None and not episode_df.empty:
                episode_df.to_excel(writer, sheet_name='All_Episodes', index=False)

                above_episodes = episode_df[episode_df['Episode_Type'] == 'above_threshold']
                below_episodes = episode_df[episode_df['Episode_Type'] == 'below_threshold']

                if not above_episodes.empty:
                    above_episodes.to_excel(writer, sheet_name='Above_Episodes', index=False)
                if not below_episodes.empty:
                    below_episodes.to_excel(writer, sheet_name='Below_Episodes', index=False)

            # Metadata
            metadata = pd.DataFrame({
                'Parameter': ['USE_FULL_TIMESERIES', 'THRESHOLD_METHOD', 'DATA_SOURCE',
                            'PROTEINS_ANALYZED', 'ANALYSIS_TYPE', 'ANALYSIS_WINDOW_DURATION'],
                'Value': [use_full_timeseries, threshold_method, data_source,
                         str(detected_proteins), 'Bidirectional Duration Analysis',
                         analysis_window_duration if analysis_window_duration else 'Default']
            })
            metadata.to_excel(writer, sheet_name='Metadata', index=False)

        print(f"Bidirectional analysis saved to: {output_file}")

        return duration_df, episode_df
    else:
        print("No bidirectional analysis results generated")
        return None, None