"""
STREAMLINED PLOTTING MODULE
==========================
Clean, simple plotting functions that work with your fixed code.
No hardcoded proteins or time windows.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os


def create_individual_plots(results, output_folder='Individual_Plots'):
    """
    Create individual plots for each file/protein/region combination.
    Works with any number of proteins and regions.
    """
    print(f"\n📊 CREATING INDIVIDUAL PLOTS")
    print("=" * 50)

    os.makedirs(output_folder, exist_ok=True)

    if results['intensity_df'].empty:
        print("❌ No intensity data for plotting")
        return

    intensity_df = results['intensity_df']

    # Get all unique combinations
    combinations = intensity_df[['File', 'Reaction', 'Region', 'Protein']].drop_duplicates()

    print(f"Found {len(combinations)} unique combinations to plot")

    plots_created = 0
    plots_failed = 0

    for idx, row in combinations.iterrows():
        file_name = row['File']
        reaction = row['Reaction']
        region = row['Region']
        protein = row['Protein']

        try:
            # Get data for this combination
            data = intensity_df[
                (intensity_df['File'] == file_name) &
                (intensity_df['Reaction'] == reaction) &
                (intensity_df['Region'] == region) &
                (intensity_df['Protein'] == protein)
                ]

            if data.empty or data.get('DataMissing', pd.Series([True])).iloc[0]:
                continue

            time_data = data['Time'].values
            intensity_data = data['Value'].values

            # Remove NaN values
            valid_mask = ~np.isnan(intensity_data)
            if not np.any(valid_mask):
                continue

            time_clean = time_data[valid_mask]
            intensity_clean = intensity_data[valid_mask]

            # Create plot
            fig, ax = plt.subplots(figsize=(10, 6))

            # Plot intensity line
            ax.plot(time_clean, intensity_clean, 'b-', linewidth=2, alpha=0.8,
                    label=f'{protein} intensity')

            # Add stimulus line at t=0
            ax.axvline(0, color='orange', linestyle='-', linewidth=2,
                       alpha=0.8, label='FRAP Stimulus')

            # Add peaks if available
            if not results['peak_df'].empty:
                peaks = results['peak_df'][
                    (results['peak_df']['File'] == file_name) &
                    (results['peak_df']['Reaction'] == reaction) &
                    (results['peak_df']['Region'] == region) &
                    (results['peak_df']['Protein'] == protein)
                    ]

                if not peaks.empty:
                    ax.scatter(peaks['Peak_Time'].values, peaks['Peak_Value'].values,
                               color='red', s=100, zorder=5, marker='*',
                               label=f'Peaks (n={len(peaks)})')

            # Formatting
            ax.set_xlabel('Time (s)', fontsize=12)
            ax.set_ylabel('Intensity (F/F₀)', fontsize=12)
            ax.set_title(f'{reaction} - {file_name}\n{region} - {protein}', fontsize=13)
            ax.legend(loc='best')
            ax.grid(True, alpha=0.3)

            # Save plot
            safe_filename = file_name.replace('.xlsx', '').replace(' ', '_')
            plot_filename = f"{reaction}_{safe_filename}_{region}_{protein}.png"
            plot_path = os.path.join(output_folder, plot_filename)

            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()

            plots_created += 1

        except Exception as e:
            print(f"  ✗ Error plotting {file_name}-{region}-{protein}: {e}")
            plots_failed += 1
            plt.close('all')
            continue

    print(f"\n✅ Individual plots complete:")
    print(f"   Created: {plots_created}")
    print(f"   Failed: {plots_failed}")


def create_duration_analysis_plots(duration_df, episode_df=None,
                                   output_folder='Duration_Analysis/Plots',
                                   time_suffix=''):
    """
    Create plots for standard duration analysis results.
    Works with any detected proteins.
    """
    if duration_df is None or duration_df.empty:
        print("No duration data to plot")
        return

    print(f"\n📈 CREATING DURATION ANALYSIS PLOTS")
    print("=" * 50)

    os.makedirs(output_folder, exist_ok=True)

    # Auto-detect proteins from data
    proteins = list(duration_df['Protein'].unique())
    regions = list(duration_df['Region'].unique())

    print(f"Plotting for proteins: {proteins}")
    print(f"Regions: {regions}")

    # Color mapping
    colors = ['coral', 'dodgerblue', 'forestgreen', 'gold', 'mediumpurple', 'crimson']
    protein_colors = {protein: colors[i % len(colors)] for i, protein in enumerate(proteins)}

    # 1. Duration by region and protein
    if 'total_duration_above_threshold' in duration_df.columns:
        fig, ax = plt.subplots(figsize=(10, 6))

        for protein in proteins:
            protein_data = duration_df[duration_df['Protein'] == protein]

            if not protein_data.empty:
                x_pos = np.arange(len(regions))
                means = [protein_data[protein_data['Region'] == r]['total_duration_above_threshold'].mean()
                         for r in regions]

                ax.bar(x_pos + proteins.index(protein) * 0.25, means, 0.25,
                       label=protein, color=protein_colors[protein], alpha=0.8)

        ax.set_xlabel('Region', fontsize=12)
        ax.set_ylabel('Total Duration Above Threshold (s)', fontsize=12)
        ax.set_title('Duration Above Threshold by Region and Protein', fontsize=14)
        ax.set_xticks(x_pos + 0.25 * (len(proteins) - 1) / 2)
        ax.set_xticklabels(regions)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig(os.path.join(output_folder, f'duration_by_region{time_suffix}.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()
        print("  ✓ Duration by region plot")

    # 2. Number of episodes
    if 'num_episodes' in duration_df.columns:
        fig, ax = plt.subplots(figsize=(10, 6))

        sns.boxplot(data=duration_df, x='Region', y='num_episodes', hue='Protein',
                    palette=protein_colors, ax=ax)

        ax.set_xlabel('Region', fontsize=12)
        ax.set_ylabel('Number of Episodes', fontsize=12)
        ax.set_title('Episode Count Distribution', fontsize=14)
        ax.legend(title='Protein')
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig(os.path.join(output_folder, f'episode_counts{time_suffix}.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()
        print("  ✓ Episode count plot")

    # 3. Peak intensity distribution
    if 'peak_intensity' in duration_df.columns:
        fig, ax = plt.subplots(figsize=(10, 6))

        sns.violinplot(data=duration_df, x='Region', y='peak_intensity', hue='Protein',
                       palette=protein_colors, ax=ax, split=True)

        ax.set_xlabel('Region', fontsize=12)
        ax.set_ylabel('Peak Intensity (F/F₀)', fontsize=12)
        ax.set_title('Peak Intensity Distribution', fontsize=14)
        ax.legend(title='Protein')
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig(os.path.join(output_folder, f'peak_intensity{time_suffix}.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()
        print("  ✓ Peak intensity plot")

    # 4. Episode details (if available)
    if episode_df is not None and not episode_df.empty:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # Episode duration distribution
        sns.boxplot(data=episode_df, x='Region', y='Duration_s', hue='Protein',
                    palette=protein_colors, ax=ax1)
        ax1.set_xlabel('Region', fontsize=12)
        ax1.set_ylabel('Episode Duration (s)', fontsize=12)
        ax1.set_title('Episode Duration Distribution', fontsize=13)
        ax1.legend(title='Protein')
        ax1.grid(True, alpha=0.3, axis='y')

        # Episode timing
        sns.stripplot(data=episode_df, x='Region', y='Start_Time', hue='Protein',
                      palette=protein_colors, ax=ax2, alpha=0.6, size=8)
        ax2.set_xlabel('Region', fontsize=12)
        ax2.set_ylabel('Episode Start Time (s)', fontsize=12)
        ax2.set_title('Episode Timing', fontsize=13)
        ax2.axhline(0, color='orange', linestyle='--', alpha=0.5, label='Stimulus')
        ax2.legend(title='Protein')
        ax2.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig(os.path.join(output_folder, f'episode_details{time_suffix}.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()
        print("  ✓ Episode details plot")

    print("✅ Duration analysis plots complete")


def create_summary_overview(results, output_folder='Summary_Plots'):
    """
    Create high-level overview plots of all processed data.
    """
    print(f"\n📊 CREATING SUMMARY OVERVIEW")
    print("=" * 50)

    os.makedirs(output_folder, exist_ok=True)

    if results['intensity_df'].empty:
        print("No data for summary plots")
        return

    intensity_df = results['intensity_df']

    # Auto-detect proteins and regions
    proteins = list(intensity_df['Protein'].unique())
    regions = list(intensity_df['Region'].unique())
    reactions = list(intensity_df['Reaction'].unique())

    colors = ['coral', 'dodgerblue', 'forestgreen', 'gold', 'mediumpurple']
    protein_colors = {protein: colors[i % len(colors)] for i, protein in enumerate(proteins)}

    # 1. Data availability heatmap
    fig, ax = plt.subplots(figsize=(12, 6))

    availability = []
    labels = []

    for reaction in reactions:
        for region in regions:
            for protein in proteins:
                data = intensity_df[
                    (intensity_df['Reaction'] == reaction) &
                    (intensity_df['Region'] == region) &
                    (intensity_df['Protein'] == protein)
                    ]

                n_files = len(data['File'].unique()) if not data.empty else 0
                availability.append(n_files)
                labels.append(f"{reaction}\n{region}\n{protein}")

    ax.bar(range(len(availability)), availability, color='steelblue', alpha=0.7)
    ax.set_xlabel('Combination', fontsize=12)
    ax.set_ylabel('Number of Files', fontsize=12)
    ax.set_title('Data Availability Across Conditions', fontsize=14)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'data_availability.png'),
                dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Data availability plot")

    # 2. Peak summary
    if not results['peak_df'].empty:
        peak_df = results['peak_df']

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # Peak counts
        peak_counts = peak_df.groupby(['Region', 'Protein']).size().reset_index(name='Count')

        for protein in proteins:
            protein_counts = peak_counts[peak_counts['Protein'] == protein]
            x_pos = [regions.index(r) for r in protein_counts['Region']]

            ax1.bar([x + proteins.index(protein) * 0.25 for x in x_pos],
                    protein_counts['Count'].values, 0.25,
                    label=protein, color=protein_colors[protein], alpha=0.8)

        ax1.set_xlabel('Region', fontsize=12)
        ax1.set_ylabel('Total Peaks Detected', fontsize=12)
        ax1.set_title('Peak Detection Summary', fontsize=13)
        ax1.set_xticks([x + 0.25 * (len(proteins) - 1) / 2 for x in range(len(regions))])
        ax1.set_xticklabels(regions)
        ax1.legend()
        ax1.grid(True, alpha=0.3, axis='y')

        # Peak timing distribution
        sns.violinplot(data=peak_df, x='Region', y='Peak_Time', hue='Protein',
                       palette=protein_colors, ax=ax2, split=True)
        ax2.axhline(0, color='orange', linestyle='--', alpha=0.5, label='Stimulus')
        ax2.set_xlabel('Region', fontsize=12)
        ax2.set_ylabel('Peak Time (s)', fontsize=12)
        ax2.set_title('Peak Timing Distribution', fontsize=13)
        ax2.legend(title='Protein')
        ax2.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig(os.path.join(output_folder, 'peak_summary.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()
        print("  ✓ Peak summary plot")

    print("✅ Summary overview complete")


if __name__ == "__main__":
    print("Streamlined Plotting Module")
    print("==========================")
    print("Clean, simple plotting for FRAP analysis")
    print("\nFunctions:")
    print("- create_individual_plots(results, output_folder)")
    print("- create_duration_analysis_plots(duration_df, episode_df, output_folder, time_suffix)")
    print("- create_summary_overview(results, output_folder)")