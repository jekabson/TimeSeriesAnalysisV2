"""
GRADIENT BACKGROUND LINE PLOT OVERLAY MODULE - FIXED
====================================================

This repurposes the overlay module to create line plots with gradient backgrounds
showing correlation strength over time, while preserving the regular plotting module.

FEATURES:
- Individual protein line plots (like your existing plots)
- Time-varying gradient background based on windowed correlation strength
- Episode markers/shading overlaid on the lines
- Correlation strength legend
- Preserves your regular plotting module completely

FIXED: NameError: name 'mappable' is not defined -> now uses 'sm'
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
import os
import glob
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import traceback


def find_advanced_correlation_file():
    """Auto-find advanced correlation file regardless of naming."""
    search_paths = [
        "Correlation_Plots/Advanced_Analysis/",
        "Correlation_Plots/advanced_analysis/",
        "correlation_plots/Advanced_Analysis/",
        "Advanced_Analysis/",
        "advanced_analysis/"
    ]

    for search_path in search_paths:
        if os.path.exists(search_path):
            excel_files = [f for f in os.listdir(search_path) if f.endswith('.xlsx')]

            if excel_files:
                for excel_file in excel_files:
                    full_path = os.path.join(search_path, excel_file)
                    try:
                        xl_file = pd.ExcelFile(full_path)
                        sheets = xl_file.sheet_names

                        windowed_sheets = [s for s in sheets if 'windowed' in s.lower() or 'correlation' in s.lower()]

                        if windowed_sheets:
                            print(f"  ✅ Found: {full_path}")
                            return full_path

                    except Exception as e:
                        continue

                first_file = os.path.join(search_path, excel_files[0])
                print(f"  📄 Using first Excel file: {first_file}")
                return first_file

    return None


def find_duration_analysis_file(prefer_bidirectional=False):
    """Auto-find duration analysis file regardless of naming."""
    if prefer_bidirectional:
        search_folders = [
            "Bidirectional_Duration_Analysis/",
            "bidirectional_duration_analysis/",
            "Duration_Analysis/",
            "duration_analysis/"
        ]
    else:
        search_folders = [
            "Duration_Analysis/",
            "duration_analysis/",
            "Bidirectional_Duration_Analysis/",
            "bidirectional_duration_analysis/"
        ]

    for search_folder in search_folders:
        if os.path.exists(search_folder):
            excel_files = [f for f in os.listdir(search_folder) if f.endswith('.xlsx')]

            if excel_files:
                for excel_file in excel_files:
                    full_path = os.path.join(search_folder, excel_file)
                    try:
                        xl_file = pd.ExcelFile(full_path)
                        sheets = xl_file.sheet_names

                        episode_sheets = [s for s in sheets if any(keyword in s.lower()
                                        for keyword in ['episode', 'duration', 'details'])]

                        if episode_sheets:
                            print(f"  ✅ Found: {full_path}")
                            return full_path

                    except Exception as e:
                        continue

                first_file = os.path.join(search_folder, excel_files[0])
                print(f"  📄 Using first Excel file: {first_file}")
                return first_file

    return None


def extract_episode_data_from_duration_results(duration_file_path: str) -> Dict:
    """Extract episode timing data from duration analysis Excel file."""
    print(f"Extracting episode data from: {duration_file_path}")

    try:
        if not os.path.exists(duration_file_path):
            return {}

        episode_sheet_names = ['Episode_Details', 'episode_details', 'All_Episodes', 'Episode_Data']
        episode_data = None

        for sheet_name in episode_sheet_names:
            try:
                episode_data = pd.read_excel(duration_file_path, sheet_name=sheet_name)
                print(f"✅ Read episodes from '{sheet_name}': {episode_data.shape}")
                break
            except:
                continue

        if episode_data is None or episode_data.empty:
            return {}

        organized_episodes = {}

        for _, row in episode_data.iterrows():
            try:
                file_name = str(row.get('File', ''))
                region = str(row.get('Region', ''))
                protein = str(row.get('Protein', ''))
                reaction = str(row.get('Reaction', 'Unknown'))

                if not file_name or not region or not protein:
                    continue

                key = f"{file_name}_{region}"
                if key not in organized_episodes:
                    organized_episodes[key] = {
                        'reaction': reaction,
                        'episodes': {}
                    }

                if protein not in organized_episodes[key]['episodes']:
                    organized_episodes[key]['episodes'][protein] = []

                start_time = row.get('Start_Time', row.get('start_time', 0))
                end_time = row.get('End_Time', row.get('end_time', 0))
                episode_type = row.get('Episode_Type', row.get('type', 'above_threshold'))

                if pd.notna(start_time) and pd.notna(end_time):
                    organized_episodes[key]['episodes'][protein].append({
                        'start_time': float(start_time),
                        'end_time': float(end_time),
                        'duration': float(end_time - start_time),
                        'episode_type': episode_type
                    })

            except Exception as e:
                continue

        print(f"✅ Organized episode data for {len(organized_episodes)} file/region combinations")
        return organized_episodes

    except Exception as e:
        print(f"❌ Error extracting episode data: {e}")
        return {}


def load_intensity_data_for_line_plots(processed_results: Dict = None, analysis_window_duration: float = None) -> pd.DataFrame:
    """
    Load intensity data for creating line plots with gradient backgrounds.

    This loads the same data your regular plotting module uses, respecting the
    user-selected analysis window duration.

    Parameters:
    - processed_results: The results from main processing pipeline
    - analysis_window_duration: User-selected analysis window (e.g., 200, 300, 600 seconds)
    """
    if processed_results and 'intensity_df' in processed_results:
        print("✅ Using provided processed results for line plot data")
        intensity_data = processed_results['intensity_df']

        # Apply analysis window filter if specified
        if analysis_window_duration is not None:
            print(f"🕐 Filtering to user-selected analysis window: {analysis_window_duration} seconds")
            # Filter to only include data within the analysis window (0 to analysis_window_duration)
            filtered_data = intensity_data[
                (intensity_data['Time'] >= 0) &
                (intensity_data['Time'] <= analysis_window_duration)
            ]
            print(f"   Original data: {len(intensity_data)} records")
            print(f"   Filtered data: {len(filtered_data)} records (0 to {analysis_window_duration}s)")
            return filtered_data

        return intensity_data

    # Try to load from standard output files
    data_files = [
        'FRAP_processed_data.xlsx',
        'FRAP_full_timeseries.xlsx'
    ]

    for data_file in data_files:
        if os.path.exists(data_file):
            try:
                intensity_data = pd.read_excel(data_file, sheet_name='Intensity_Data')
                print(f"✅ Loaded intensity data from {data_file}: {intensity_data.shape}")

                # Apply analysis window filter if specified
                if analysis_window_duration is not None:
                    print(f"🕐 Filtering to user-selected analysis window: {analysis_window_duration} seconds")
                    filtered_data = intensity_data[
                        (intensity_data['Time'] >= 0) &
                        (intensity_data['Time'] <= analysis_window_duration)
                    ]
                    print(f"   Original data: {len(intensity_data)} records")
                    print(f"   Filtered data: {len(filtered_data)} records (0 to {analysis_window_duration}s)")
                    return filtered_data

                return intensity_data
            except Exception as e:
                print(f"⚠️ Could not read {data_file}: {e}")
                continue

    print("❌ Could not find intensity data for line plots")
    return pd.DataFrame()


class GradientLineOverlay:
    """
    Creates line plots with gradient backgrounds showing correlation strength over time.
    This preserves your individual protein dynamics while showing correlation context.
    """

    def __init__(self, output_folder: str = "Gradient_Line_Overlay"):
        self.output_folder = output_folder
        os.makedirs(output_folder, exist_ok=True)
        print(f"🎨 Gradient Line Overlay Analyzer initialized")
        print(f"   Creates line plots with correlation gradient backgrounds")
        print(f"   Output folder: {output_folder}")

    def create_correlation_gradient_colormap(self):
        """
        Create a colormap for correlation strength:
        - Strong positive correlation: Purple
        - No correlation: Light gray
        - Strong negative correlation: Green
        """
        colors = ['darkseagreen', 'lightgray', 'mediumorchid']  # Green -> Gray -> Purple
        n_bins = 100
        cmap = LinearSegmentedColormap.from_list('correlation', colors, N=n_bins)
        return cmap

    def create_gradient_line_plot(self, intensity_data: pd.DataFrame,
                                 windowed_correlation_data: pd.DataFrame,
                                 episode_data: Dict, file_name: str, region: str,
                                 reaction: str, protein1_name: str, protein2_name: str) -> str:
        """
        Create dual-axis line plot with gradient background showing correlation strength over time.
        """
        print(f"Creating dual-axis gradient line plot for {reaction} - {file_name} - {region}")

        try:
            # Create figure with single plot (dual axis)
            fig, ax1 = plt.subplots(1, 1, figsize=(14, 8))

            # Get intensity data for both proteins
            p1_data = intensity_data[
                (intensity_data['File'] == file_name) &
                (intensity_data['Region'] == region) &
                (intensity_data['Protein'] == protein1_name) &
                (intensity_data['DataType'] == 'Intensity')
            ]

            p2_data = intensity_data[
                (intensity_data['File'] == file_name) &
                (intensity_data['Region'] == region) &
                (intensity_data['Protein'] == protein2_name) &
                (intensity_data['DataType'] == 'Intensity')
            ]

            if p1_data.empty or p2_data.empty:
                print(f"    ❌ No intensity data found for {protein1_name} or {protein2_name}")
                return None

            # Get time and intensity arrays
            p1_time = p1_data['Time'].values
            p1_intensity = p1_data['Value'].values
            p2_time = p2_data['Time'].values
            p2_intensity = p2_data['Value'].values

            # Create second y-axis
            ax2 = ax1.twinx()

            # Set y-axis limits first to properly place gradient background
            valid_mask_p1 = ~np.isnan(p1_intensity)
            valid_mask_p2 = ~np.isnan(p2_intensity)

            if np.any(valid_mask_p1):
                y1_min, y1_max = np.min(p1_intensity[valid_mask_p1]), np.max(p1_intensity[valid_mask_p1])
                y1_range = y1_max - y1_min
                ax1.set_ylim(y1_min - 0.1 * y1_range, y1_max + 0.1 * y1_range)

            if np.any(valid_mask_p2):
                y2_min, y2_max = np.min(p2_intensity[valid_mask_p2]), np.max(p2_intensity[valid_mask_p2])
                y2_range = y2_max - y2_min
                ax2.set_ylim(y2_min - 0.1 * y2_range, y2_max + 0.1 * y2_range)

            # Add gradient background based on correlation strength
            if not windowed_correlation_data.empty:
                corr_times = windowed_correlation_data['Window_Center'].values
                correlations = windowed_correlation_data['Correlation'].values

                # Create gradient background based on correlation strength
                cmap = self.create_correlation_gradient_colormap()

                for i in range(len(corr_times)):
                    if not np.isnan(correlations[i]):
                        # Map correlation to color (range -1 to 1 -> 0 to 1)
                        color_value = (correlations[i] + 1) / 2
                        color = cmap(color_value)

                        # Create background rectangle for this time window
                        # Assuming 20s windows centered on corr_times[i]
                        window_start = corr_times[i] - 10
                        window_end = corr_times[i] + 10

                        # Use ax1 coordinates for background
                        y_bottom, y_top = ax1.get_ylim()

                        rect = patches.Rectangle(
                            (window_start, y_bottom),
                            window_end - window_start,
                            y_top - y_bottom,
                            linewidth=0, facecolor=color, alpha=0.3, zorder=0
                        )
                        ax1.add_patch(rect)

            # Plot protein 1 line (left axis)
            if np.any(valid_mask_p1):
                line1 = ax1.plot(p1_time[valid_mask_p1], p1_intensity[valid_mask_p1],
                        'b-', linewidth=3, alpha=0.9, label=f'{protein1_name}', zorder=10)

            # Plot protein 2 line (right axis, scaled for visual clarity)
            if np.any(valid_mask_p2):
                line2 = ax2.plot(p2_time[valid_mask_p2], p2_intensity[valid_mask_p2],
                        'r-', linewidth=3, alpha=0.9, label=f'{protein2_name}', zorder=10)

            # Add episode markers for protein 1 (bottom of plot)
            if protein1_name in episode_data:
                for i, episode in enumerate(episode_data[protein1_name]):
                    start = episode['start_time']
                    end = episode['end_time']
                    if start >= 0:  # Only post-stimulus
                        episode_type = episode.get('episode_type', 'above_threshold')
                        if 'above' in str(episode_type).lower():
                            color = 'blue'
                            label = f'{protein1_name} Above Threshold' if i == 0 else ""
                        else:
                            color = 'lightblue'
                            label = f'{protein1_name} Below Threshold' if i == 0 else ""

                        # Add episode marker at bottom of plot
                        y_bottom, y_top = ax1.get_ylim()
                        marker_height = (y_top - y_bottom) * 0.05  # 5% of plot height
                        rect = patches.Rectangle(
                            (start, y_bottom),
                            end - start,
                            marker_height,
                            linewidth=1, facecolor=color, alpha=0.7,
                            edgecolor='darkblue', label=label, zorder=15
                        )
                        ax1.add_patch(rect)

            # Add episode markers for protein 2 (top of plot)
            if protein2_name in episode_data:
                for i, episode in enumerate(episode_data[protein2_name]):
                    start = episode['start_time']
                    end = episode['end_time']
                    if start >= 0:  # Only post-stimulus
                        episode_type = episode.get('episode_type', 'above_threshold')
                        if 'above' in str(episode_type).lower():
                            color = 'red'
                            label = f'{protein2_name} Above Threshold' if i == 0 else ""
                        else:
                            color = 'lightcoral'
                            label = f'{protein2_name} Below Threshold' if i == 0 else ""

                        # Add episode marker at top of plot
                        y_bottom, y_top = ax1.get_ylim()
                        marker_height = (y_top - y_bottom) * 0.05  # 5% of plot height
                        rect = patches.Rectangle(
                            (start, y_top - marker_height),
                            end - start,
                            marker_height,
                            linewidth=1, facecolor=color, alpha=0.7,
                            edgecolor='darkred', label=label, zorder=15
                        )
                        ax1.add_patch(rect)

            # Add stimulus line
            ax1.axvline(0, color='orange', linestyle='-', linewidth=3, alpha=0.8,
                       label='FRAP Stimulus', zorder=12)

            # Formatting
            ax1.set_xlabel('Time (s)', fontsize=12)
            ax1.set_ylabel(f'{protein1_name} (F/F₀)', color='blue', fontsize=12)
            ax2.set_ylabel(f'{protein2_name} (F/F₀)', color='red', fontsize=12)

            # Color the y-axis labels to match the lines
            ax1.tick_params(axis='y', labelcolor='blue')
            ax2.tick_params(axis='y', labelcolor='red')

            ax1.grid(True, alpha=0.3, zorder=1)

            # Create combined legend - position it OUTSIDE the plot area on the right
            lines1, labels1 = ax1.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, labels1 + labels2,
                      bbox_to_anchor=(1.25, 1.0), loc='upper left',
                      fontsize=10, framealpha=0.9)

            # Title with much more space
            fig.suptitle(f'Dual-Axis Gradient Plot: {reaction} - {file_name} - {region}\n'
                        f'{protein1_name} (Blue, Left) vs {protein2_name} (Red, Right)\n'
                        f'Background: Purple=Positive Correlation, Gray=No Correlation, Green=Negative Correlation',
                        fontsize=12, y=0.98)

            # FIXED: Add correlation colorbar properly - position it BENEATH the legend
            cmap = self.create_correlation_gradient_colormap()
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=-1, vmax=1))
            sm.set_array([])

            # Create colorbar positioned beneath the legend using figure coordinates
            cbar_ax = fig.add_axes([1.25, 0.45, 0.03, 0.3])  # [left, bottom, width, height] in figure coordinates
            cbar = plt.colorbar(sm, cax=cbar_ax)
            cbar.set_label('Correlation (r)', fontsize=10)
            cbar.set_ticks([-1, -0.5, 0, 0.5, 1])

            # Add text box explaining the visualization - position OUTSIDE on the left
            textstr = '\n'.join([
                'Episode Markers:',
                f'• {protein1_name}: Bottom bars',
                f'• {protein2_name}: Top bars',
                '',
                'Background Color:',
                '• Purple = Positive correlation',
                '• Gray = No correlation',
                '• Green = Negative correlation',
                '',
                'Bar Colors:',
                '• Dark = Above threshold',
                '• Light = Below threshold'
            ])
            props = dict(boxstyle='round,pad=0.4', facecolor='lightyellow', alpha=0.9)

            # Position text box outside the plot on the left
            fig.text(0.01, 0.75, textstr, fontsize=9, verticalalignment='top',
                    bbox=props, transform=fig.transFigure)

            # Create much more space: left for text box, right for legend and colorbar, top for title
            plt.subplots_adjust(left=0.25, right=0.75, top=0.85, bottom=0.10)

            # Save plot
            safe_filename = f"{reaction}_{file_name.replace('.xlsx', '')}_{region}_dual_gradient.png"
            plot_path = os.path.join(self.output_folder, safe_filename)
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"  ✅ Saved dual-axis gradient plot: {plot_path}")
            return plot_path

        except Exception as e:
            print(f"  ❌ Error creating dual-axis gradient plot: {e}")
            traceback.print_exc()
            return None

    def create_summary_gradient_plots(self, all_plot_data: List[Dict]) -> str:
        """Create summary of gradient line plots organized by reaction/region."""
        print("Creating summary of gradient line plots...")

        if not all_plot_data:
            return ""

        try:
            # Simple summary showing all individual plots created
            summary_info = defaultdict(lambda: defaultdict(int))

            for data in all_plot_data:
                reaction = data['reaction']
                region = data['region']
                summary_info[reaction][region] += 1

            # Create a simple text summary
            summary_path = os.path.join(self.output_folder, "gradient_plots_summary.txt")

            with open(summary_path, 'w') as f:
                f.write("GRADIENT LINE PLOTS SUMMARY\n")
                f.write("=" * 30 + "\n\n")
                f.write(f"Total plots created: {len(all_plot_data)}\n\n")

                for reaction in sorted(summary_info.keys()):
                    f.write(f"{reaction}:\n")
                    for region in sorted(summary_info[reaction].keys()):
                        count = summary_info[reaction][region]
                        f.write(f"  {region}: {count} plots\n")
                    f.write("\n")

                f.write("FEATURES:\n")
                f.write("- Individual protein line plots preserved\n")
                f.write("- Gradient background shows correlation strength over time\n")
                f.write("- Episode shading shows individual protein behaviors\n")
                f.write("- Purple background = positive correlation\n")
                f.write("- Gray background = no correlation\n")
                f.write("- Green background = negative correlation\n")

            print(f"✅ Summary saved: {summary_path}")
            return summary_path

        except Exception as e:
            print(f"❌ Error creating summary: {e}")
            return ""


def run_gradient_line_overlay_analysis(windowed_correlation_file: str = None,
                                      duration_analysis_file: str = None,
                                      output_folder: str = "Gradient_Line_Overlay",
                                      preferences: Dict = None,
                                      processed_results: Dict = None) -> None:
    """
    Run gradient line overlay analysis - line plots with correlation gradient backgrounds.

    This creates individual protein line plots (like your regular plotting module)
    but adds gradient backgrounds showing correlation strength over time.

    TIMING: Respects user-selected analysis window duration from preferences.
    """
    print("\n🎨 STARTING GRADIENT LINE OVERLAY ANALYSIS")
    print("=" * 70)
    print("FEATURES:")
    print("• Dual-axis protein line plots with correlation gradient background")
    print("• Episode markers showing individual protein behaviors")
    print("• Purple = positive correlation, Gray = no correlation, Green = negative")
    print("• Respects user-selected analysis window duration")
    print("• Keeps your regular plotting module completely intact")
    print("=" * 70)

    try:
        # Get analysis window duration from preferences
        analysis_window_duration = None
        if preferences:
            analysis_window_duration = preferences.get('analysis_window_duration', None)
            if analysis_window_duration:
                print(f"🕐 User-selected analysis window: {analysis_window_duration} seconds")

        # Auto-find files if not provided
        if windowed_correlation_file is None:
            windowed_correlation_file = find_advanced_correlation_file()
            if not windowed_correlation_file:
                print("❌ Could not find advanced correlation file")
                return

        if duration_analysis_file is None:
            prefer_bidirectional = preferences and preferences.get('use_bidirectional', False)
            duration_analysis_file = find_duration_analysis_file(prefer_bidirectional)
            if not duration_analysis_file:
                print("❌ Could not find duration analysis file")
                return

        print(f"📊 Using correlation file: {windowed_correlation_file}")
        print(f"🎯 Using duration file: {duration_analysis_file}")

        # Initialize analyzer
        overlay_analyzer = GradientLineOverlay(output_folder)

        # Load windowed correlation data
        print("\n📊 Loading windowed correlation data...")
        windowed_data = None

        for sheet_name in ['Windowed_Correlation', 'windowed_correlation', 'Advanced_Correlation']:
            try:
                windowed_data = pd.read_excel(windowed_correlation_file, sheet_name=sheet_name)
                print(f"✅ Loaded from '{sheet_name}': {windowed_data.shape}")

                # Filter correlation data to analysis window if specified
                if analysis_window_duration is not None:
                    original_len = len(windowed_data)
                    windowed_data = windowed_data[
                        (windowed_data['Window_Center'] >= 0) &
                        (windowed_data['Window_Center'] <= analysis_window_duration)
                    ]
                    print(f"   Filtered correlation data to {analysis_window_duration}s window: {original_len} → {len(windowed_data)} records")

                break
            except:
                continue

        if windowed_data is None or windowed_data.empty:
            print("❌ Could not load correlation data")
            return

        # Load episode data
        print("\n🎯 Loading episode data...")
        episode_data = extract_episode_data_from_duration_results(duration_analysis_file)

        if not episode_data:
            print("❌ Could not load episode data")
            return

        # Load intensity data for line plots with analysis window filtering
        print("\n📈 Loading intensity data for line plots...")
        intensity_data = load_intensity_data_for_line_plots(processed_results, analysis_window_duration)

        if intensity_data.empty:
            print("❌ Could not load intensity data for line plots")
            return

        # Create gradient line plots
        print("\n🎨 Creating dual-axis gradient line plots...")
        all_plot_data = []
        plots_created = 0

        if 'File' in windowed_data.columns and 'Region' in windowed_data.columns:
            grouped = windowed_data.groupby(['File', 'Region'])

            for (file_name, region), group_data in grouped:
                try:
                    print(f"\n  Processing: {file_name} - {region}")

                    reaction = group_data['Reaction'].iloc[0] if 'Reaction' in group_data.columns else 'Unknown'

                    key = f"{file_name}_{region}"
                    if key not in episode_data:
                        print(f"    ❌ No episode data")
                        continue

                    episodes_info = episode_data[key]
                    episodes = episodes_info['episodes']

                    if not episodes:
                        print(f"    ❌ No episodes")
                        continue

                    proteins = list(episodes.keys())
                    if len(proteins) < 2:
                        print(f"    ❌ Only {len(proteins)} proteins")
                        continue

                    protein1_name, protein2_name = proteins[0], proteins[1]

                    plot_path = overlay_analyzer.create_gradient_line_plot(
                        intensity_data, group_data, episodes, file_name, region, reaction,
                        protein1_name, protein2_name
                    )

                    if plot_path:
                        plots_created += 1
                        all_plot_data.append({
                            'reaction': reaction,
                            'file_name': file_name,
                            'region': region,
                            'protein1_name': protein1_name,
                            'protein2_name': protein2_name,
                            'plot_path': plot_path,
                            'analysis_window': analysis_window_duration
                        })

                except Exception as e:
                    print(f"    ❌ Error: {e}")
                    continue

        # Create summary
        if all_plot_data:
            summary_path = overlay_analyzer.create_summary_gradient_plots(all_plot_data)

            print(f"\n🎉 GRADIENT LINE OVERLAY ANALYSIS SUCCESS!")
            print(f"   Individual dual-axis gradient plots: {plots_created}")
            if analysis_window_duration:
                print(f"   Analysis window used: {analysis_window_duration} seconds")
            print(f"   Summary: {summary_path}")
            print(f"   Output folder: {output_folder}")
            print(f"   ✅ Timing respects user-selected analysis window!")

        else:
            print("❌ No gradient line plots created")

    except Exception as e:
        print(f"\n❌ FATAL ERROR: {e}")
        traceback.print_exc()


# Wrapper functions for compatibility with existing pipeline
def run_enhanced_correlation_episode_overlay_analysis(windowed_correlation_file: str,
                                                     duration_analysis_file: str,
                                                     output_folder: str = "Enhanced_Correlation_Episode_Overlay",
                                                     processed_results: Dict = None,
                                                     preferences: Dict = None) -> None:
    """Wrapper that uses gradient line overlay analysis with proper timing."""
    print("🔧 Using Gradient Line Overlay Analysis (dual-axis with user analysis window)...")
    run_gradient_line_overlay_analysis(
        windowed_correlation_file, duration_analysis_file, output_folder,
        preferences=preferences, processed_results=processed_results
    )


def run_correlation_episode_overlay_analysis(windowed_correlation_file: str,
                                           duration_analysis_file: str,
                                           output_folder: str = "Correlation_Episode_Overlay",
                                           processed_results: Dict = None,
                                           preferences: Dict = None) -> None:
    """Wrapper that uses gradient line overlay analysis with proper timing."""
    print("🔧 Using Gradient Line Overlay Analysis (dual-axis with user analysis window)...")
    run_gradient_line_overlay_analysis(
        windowed_correlation_file, duration_analysis_file, output_folder,
        preferences=preferences, processed_results=processed_results
    )


if __name__ == "__main__":
    print("Gradient Line Overlay Analysis Module")
    print("====================================")
    print("This module creates line plots with gradient backgrounds showing:")
    print("• Individual protein dynamics (preserved exactly like regular plots)")
    print("• Time-varying correlation strength as background gradient")
    print("• Episode information as overlaid shading")
    print("• All the biological insights you need in one comprehensive plot")
    print("")
    print("PRESERVES your regular plotting module completely!")
    print("This is an ADDITIONAL analysis tool, not a replacement.")
    print("")
    print("Usage:")
    print("run_gradient_line_overlay_analysis()")