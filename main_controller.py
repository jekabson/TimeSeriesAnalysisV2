"""
FIXED MAIN CONTROLLER
====================
Key fixes:
- Single protein detection point
- Consistent passing of proteins to all modules
- Unified threshold calculation
- Proper control data handling
- No hardcoded values
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from data_processing import (
    process_files, set_frap_frame, set_analysis_window_duration,
    detect_proteins_from_file
)
from plotting import (
    create_individual_plots,
    create_duration_analysis_plots,
    create_summary_overview
)


# Configuration
BASE_FOLDER = r'*'
REACTION_TYPES = ['wounded']
SHEET_NAMES = ['wound']
FRAP_FRAME_INDEX = 5
OUTPUT_EXCEL = 'FRAP_processed_data.xlsx'
FULL_TIMESERIES_EXCEL = 'FRAP_full_timeseries.xlsx'
INDIVIDUAL_PLOTS_FOLDER = 'Individual_Plots'
CORRELATION_PLOTS_FOLDER = 'Correlation_Plots'


def get_user_preferences():
    """Get user preferences for analysis."""
    print("\n" + "=" * 60)
    print("ANALYSIS CONFIGURATION")
    print("=" * 60)

    # 1. Normalization
    print("\nNormalization options:")
    print("1. Mean (normalize to average pre-stimulus value) - RECOMMENDED")
    print("2. Max (normalize to maximum pre-stimulus value)")
    print("3. Post-stimulus Peak (normalize to maximum value after stimulus)")
    normalization_choice = input("Choose normalization method (1/2/3): ").strip()

    if normalization_choice == "2":
        norm_method = "max"
    elif normalization_choice == "3":
        norm_method = "post_max"
    else:
        norm_method = "mean"

    print(f"Using {norm_method} normalization")

    # 2. Analysis window
    print(f"\nAnalysis window duration:")
    print(f"Enter duration in seconds (30-3600)")

    while True:
        try:
            analysis_window_input = input("Analysis window duration (seconds): ").strip()
            analysis_window_duration = float(analysis_window_input)
            if 10 <= analysis_window_duration <= 3600:
                break
            else:
                print("Please enter a value between 10 and 3600 seconds")
        except ValueError:
            print("Please enter a valid number")

    print(f"Analysis window set to {analysis_window_duration} seconds")

    # 3. Control data
    print(f"\nControl data processing:")
    control_folder_input = input("Enter path to control data folder (or press Enter to skip): ").strip()

    process_control_completely = False
    if control_folder_input and os.path.exists(control_folder_input):
        control_folder = control_folder_input
        print(f"✅ Control folder found: {control_folder}")

        complete_control_choice = input("Process control data completely? (y/n): ").strip().lower()
        process_control_completely = complete_control_choice.startswith('y')

        if process_control_completely:
            print("🔬 Will process control data with full analysis pipeline")
            threshold_source = "control_complete"
        else:
            print("📊 Will use control data only for thresholds")
            threshold_source = "control"
    else:
        if control_folder_input:
            print(f"⚠️ Control folder not found: {control_folder_input}")
        control_folder = None
        threshold_source = "experimental"
        print("📈 Will calculate thresholds from experimental pre-stimulus data")

    # 4. Export full time series
    print(f"\nFull time series export:")
    export_full_choice = input("Export full time series? (y/n): ").strip().lower()
    export_full_timeseries = export_full_choice.startswith('y')

    # 5. Duration analysis
    print(f"\nDuration analysis:")
    print(f"1. Standard duration analysis (elevations above threshold)")
    print(f"2. Bidirectional analysis (elevations AND depressions)")
    print(f"3. Skip duration analysis")

    duration_choice = input("Choose duration analysis (1/2/3): ").strip()

    if duration_choice == "2":
        use_bidirectional = True
        run_duration_analysis = True
    elif duration_choice == "1":
        use_bidirectional = False
        run_duration_analysis = True
    else:
        use_bidirectional = False
        run_duration_analysis = False

    # 6. Correlation analysis
    print(f"\nCorrelation analysis:")
    correlation_choice = input("Run correlation analysis? (y/n): ").strip().lower()
    run_correlation = correlation_choice.startswith('y')

    return {
        'normalization_method': norm_method,
        'analysis_window_duration': analysis_window_duration,
        'control_folder': control_folder,
        'threshold_source': threshold_source,
        'process_control_completely': process_control_completely,
        'export_full_timeseries': export_full_timeseries,
        'use_bidirectional': use_bidirectional,
        'run_duration_analysis': run_duration_analysis,
        'run_correlation': run_correlation
    }


def setup_output_folders():
    """Create output folder structure."""
    print("Setting up output folders...")

    folders = {
        'individual_plots': INDIVIDUAL_PLOTS_FOLDER,
        'correlation_plots': CORRELATION_PLOTS_FOLDER
    }

    for folder in folders.values():
        os.makedirs(folder, exist_ok=True)
        print(f"Created folder: {folder}")

    return folders


def save_results_to_excel(results, preferences, detected_proteins, output_file=OUTPUT_EXCEL):
    """Save all results to Excel."""
    print(f"Saving results to {output_file}...")

    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        if not results['intensity_df'].empty:
            results['intensity_df'].to_excel(writer, sheet_name='Intensity_Data', index=False)
            print(f"  Saved intensity data: {len(results['intensity_df'])} records")

        if not results['derivative_df'].empty:
            results['derivative_df'].to_excel(writer, sheet_name='Derivative_Data', index=False)
            print(f"  Saved derivative data: {len(results['derivative_df'])} records")

        if not results['peak_df'].empty:
            results['peak_df'].to_excel(writer, sheet_name='Peak_Data', index=False)
            print(f"  Saved peak data: {len(results['peak_df'])} records")

        if not results['missing_df'].empty:
            results['missing_df'].to_excel(writer, sheet_name='Missing_Data_Log', index=False)

        # Metadata
        norm_method_description = {
            'mean': 'Normalized to average of pre-stimulus intensity',
            'max': 'Normalized to maximum pre-stimulus intensity',
            'post_max': 'Normalized to maximum post-stimulus intensity'
        }.get(preferences['normalization_method'], 'Unknown')

        metadata = pd.DataFrame({
            'Parameter': [
                'BASE_FOLDER', 'REACTION_TYPES', 'SHEET_NAMES',
                'PROTEINS_DETECTED', 'NORMALIZATION_METHOD',
                'NORMALIZATION_DESCRIPTION', 'ANALYSIS_WINDOW_DURATION',
                'THRESHOLD_SOURCE'
            ],
            'Value': [
                BASE_FOLDER, str(REACTION_TYPES), str(SHEET_NAMES),
                str(detected_proteins), preferences['normalization_method'],
                norm_method_description,
                f"{preferences['analysis_window_duration']}s",
                preferences['threshold_source']
            ]
        })
        metadata.to_excel(writer, sheet_name='Metadata', index=False)

    print(f"Results successfully saved to {output_file}")


def save_full_timeseries_to_excel(results, preferences, detected_proteins,
                                  output_file=FULL_TIMESERIES_EXCEL):
    """Save full time series data."""
    if results['full_timeseries_df'].empty:
        print("No full time series data to save")
        return

    print(f"Saving full time series data to {output_file}...")

    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        results['full_timeseries_df'].to_excel(writer, sheet_name='Full_Timeseries', index=False)
        print(f"  Saved full time series data: {len(results['full_timeseries_df'])} records")

        # Summary statistics
        summary_stats = []
        grouped = results['full_timeseries_df'].groupby(['File', 'Reaction', 'Region', 'Protein', 'DataType'])

        for (file_name, reaction, region, protein, data_type), group in grouped:
            if not group.get('DataMissing', pd.Series([False])).iloc[0]:
                values = group['Value'].dropna()
                if len(values) > 0:
                    summary_stats.append({
                        'File': file_name,
                        'Reaction': reaction,
                        'Region': region,
                        'Protein': protein,
                        'DataType': data_type,
                        'Duration_seconds': group['Time'].max() - group['Time'].min(),
                        'Total_Points': len(group),
                        'Valid_Points': len(values),
                        'Mean_Value': values.mean(),
                        'Max_Value': values.max(),
                        'Min_Value': values.min(),
                        'Final_Value': values.iloc[-1],
                        'NormMethod': preferences['normalization_method']
                    })

        if summary_stats:
            summary_df = pd.DataFrame(summary_stats)
            summary_df.to_excel(writer, sheet_name='Timeseries_Summary', index=False)
            print(f"  Saved time series summary: {len(summary_df)} records")

        # Metadata
        metadata = pd.DataFrame({
            'Parameter': [
                'BASE_FOLDER', 'REACTION_TYPES', 'SHEET_NAMES',
                'PROTEINS_DETECTED', 'NORMALIZATION_METHOD',
                'ANALYSIS_WINDOW_DURATION'
            ],
            'Value': [
                BASE_FOLDER, str(REACTION_TYPES), str(SHEET_NAMES),
                str(detected_proteins), preferences['normalization_method'],
                f"{preferences['analysis_window_duration']}s"
            ]
        })
        metadata.to_excel(writer, sheet_name='Metadata', index=False)

    print(f"Full time series data successfully saved to {output_file}")


def process_control_data_if_requested(preferences, detected_proteins):
    """Process control data using clean control processing module."""
    if not preferences.get('process_control_completely', False):
        return None, None

    if not preferences['control_folder']:
        print("⚠️ No control folder specified for complete processing")
        return None, None

    print(f"\n🔬 PROCESSING CONTROL DATA")
    print("=" * 60)

    try:
        from clean_control_processing import process_control_data

        control_results, control_thresholds = process_control_data(
            control_folder=preferences['control_folder'],
            proteins=detected_proteins,  # Use detected proteins
            reaction_types=REACTION_TYPES,
            sheet_names=SHEET_NAMES,
            normalization_method=preferences['normalization_method'],
            analysis_window_duration=preferences['analysis_window_duration']
        )

        if control_results and not control_results['intensity_df'].empty:
            print(f"✅ Control processing successful!")
            print(f"📊 Control records: {len(control_results['intensity_df'])} intensity")
            return control_results, control_thresholds
        else:
            print("❌ Control processing failed")
            return None, None

    except Exception as e:
        print(f"❌ Error in control processing: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def run_duration_analysis_if_requested(preferences, results, detected_proteins, control_thresholds):
    """Run duration analysis (standard or bidirectional)."""
    if not preferences['run_duration_analysis']:
        print("\nSkipping duration analysis as requested.")
        return None, None

    print(f"\n🔬 RUNNING DURATION ANALYSIS")
    print("=" * 50)

    analysis_type = "Bidirectional" if preferences['use_bidirectional'] else "Standard"
    print(f"Analysis type: {analysis_type}")
    print(f"Analysis window: {preferences['analysis_window_duration']} seconds")

    try:
        if preferences['use_bidirectional']:
            from bidirectional_duration_analysis import run_bidirectional_duration_analysis

            duration_df, episode_df = run_bidirectional_duration_analysis(
                BASE_FOLDER,
                preferences['control_folder'],
                "unified",
                REACTION_TYPES,
                SHEET_NAMES,
                processed_results=results,
                use_full_timeseries=preferences['export_full_timeseries'],
                analysis_window_duration=preferences['analysis_window_duration']
            )
        else:
            from duration_analysis import add_duration_analysis

            duration_df, episode_df = add_duration_analysis(
                BASE_FOLDER,
                preferences['control_folder'],
                "unified",
                REACTION_TYPES,
                SHEET_NAMES,
                processed_results=results,
                use_full_timeseries=preferences['export_full_timeseries'],
                analysis_window_duration=preferences['analysis_window_duration']
            )

        if duration_df is not None:
            print(f"✅ Duration analysis complete: {len(duration_df)} records")

        return duration_df, episode_df

    except Exception as e:
        print(f"❌ Error in duration analysis: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def main():
    """Main analysis pipeline - FIXED with plotting."""
    print("=" * 80)
    print("UNIFIED FRAP ANALYSIS PIPELINE - FIXED VERSION")
    print("=" * 80)

    try:
        # Set FRAP frame
        set_frap_frame(FRAP_FRAME_INDEX)

        # Step 1: Get user preferences
        print("\nStep 1: Configuration...")
        preferences = get_user_preferences()

        # Apply analysis window
        set_analysis_window_duration(preferences['analysis_window_duration'])

        # Step 2: Setup folders
        print("\nStep 2: Setting up output folders...")
        output_folders = setup_output_folders()

        # Step 3: AUTO-DETECT PROTEINS (SINGLE POINT OF DETECTION)
        print("\nStep 3: Auto-detecting proteins from files...")
        detected_proteins = None

        for reaction in REACTION_TYPES:
            reaction_folder = os.path.join(BASE_FOLDER, reaction)
            if os.path.exists(reaction_folder):
                import glob
                xlsx_files = glob.glob(os.path.join(reaction_folder, '*.xlsx'))
                if xlsx_files:
                    detected_proteins = detect_proteins_from_file(xlsx_files[0], SHEET_NAMES)
                    if detected_proteins:
                        print(f"✓ Auto-detected proteins: {detected_proteins}")
                        break

        if not detected_proteins:
            print("✗ ERROR: Could not auto-detect proteins")
            return

        # Step 4: Process experimental files WITH DETECTED PROTEINS
        print("\nStep 4: Processing experimental data...")
        print("=" * 60)
        results = process_files(
            BASE_FOLDER,
            REACTION_TYPES,
            SHEET_NAMES,
            detected_proteins,
            preferences['normalization_method'],
            correlation_preferences=preferences if preferences['run_correlation'] else None,
            analysis_window_duration=preferences['analysis_window_duration']
        )

        if results['intensity_df'].empty:
            print("✗ ERROR: No data processed")
            return

        # Step 4.5: CREATE INDIVIDUAL PLOTS
        print("\nStep 4.5: Creating individual plots...")
        from plotting import create_individual_plots
        create_individual_plots(results, INDIVIDUAL_PLOTS_FOLDER)

        # Step 4.6: CREATE SUMMARY OVERVIEW
        print("\nStep 4.6: Creating summary overview...")
        from plotting import create_summary_overview
        create_summary_overview(results, 'Summary_Plots')

        # Step 5: Process control data if requested
        print("\nStep 5: Processing control data...")
        control_results, control_thresholds = process_control_data_if_requested(
            preferences, detected_proteins
        )

        # Step 5.5: CREATE CONTROL PLOTS if control data was processed
        if control_results and not control_results['intensity_df'].empty:
            print("\nStep 5.5: Creating control data histograms...")
            from clean_control_processing import save_control_results, create_control_histograms
            save_control_results(control_results, control_thresholds)
            create_control_histograms(control_results)

        # Step 6: Save results
        print("\nStep 6: Saving experimental results...")
        save_results_to_excel(results, preferences, detected_proteins)

        # Step 7: Export full time series if requested
        if preferences['export_full_timeseries']:
            print("\nStep 7: Saving full time series...")
            save_full_timeseries_to_excel(results, preferences, detected_proteins)

        # Step 8: Duration analysis
        print("\nStep 8: Duration analysis...")
        duration_df, episode_df = run_duration_analysis_if_requested(
            preferences, results, detected_proteins, control_thresholds
        )

        # Step 8.5: CREATE DURATION ANALYSIS PLOTS (if standard analysis was run)
        # Note: Bidirectional analysis creates its own plots automatically
        if duration_df is not None and not preferences['use_bidirectional']:
            print("\nStep 8.5: Creating duration analysis plots...")

            # Determine time suffix
            if preferences['export_full_timeseries']:
                time_suffix = "_full"
            elif preferences['analysis_window_duration']:
                time_suffix = f"_{int(preferences['analysis_window_duration'])}s"
            else:
                time_suffix = "_200s"

            from plotting import create_duration_analysis_plots
            create_duration_analysis_plots(
                duration_df,
                episode_df,
                output_folder='Duration_Analysis/Plots',
                time_suffix=time_suffix
            )

        print("\n" + "=" * 80)
        print("✓ ANALYSIS COMPLETE!")
        print("=" * 80)
        print(f"\nDetected proteins: {detected_proteins}")
        print(f"Processed {len(results['intensity_df'])} intensity records")
        print(f"Detected {len(results['peak_df'])} peaks")
        if duration_df is not None:
            print(f"Duration analysis: {len(duration_df)} records")

        # Summary of plots created
        print("\n📊 PLOTS CREATED:")
        print(f"  ✓ Individual plots: {INDIVIDUAL_PLOTS_FOLDER}")
        print(f"  ✓ Summary overview: Summary_Plots/")
        if control_results:
            print(f"  ✓ Control histograms: Control_Histograms/")
        if duration_df is not None:
            if preferences['use_bidirectional']:
                print(f"  ✓ Bidirectional plots: Bidirectional_Duration_Analysis/Plots/")
            else:
                print(f"  ✓ Duration analysis plots: Duration_Analysis/Plots/")

    except KeyboardInterrupt:
        print("\n\nAnalysis interrupted by user.")
    except Exception as e:
        print(f"\n\nError in analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()