"""
FIXED DATA PROCESSING MODULE
============================
Key fixes:
- Removed hardcoded protein names
- Consistent time axis handling
- Proper control mode handling
- Fixed peak detection validation
"""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import find_peaks
from scipy.stats import iqr, pearsonr
import os

# Configuration constants
PRE_STIM_POINTS = 5
STIMULUS_START_INDEX = None
STIMULUS_END_INDEX = None
POST_STIM_DURATION = 180  # Will be overridden by user preference
STEP = 0.5
PEAK_SENSITIVITY = 3
CORRELATION_DELAYS = np.arange(0, 20, 1.0)
CORRELATION_WINDOW_START = -10
CORRELATION_WINDOW_END = 30

# Global tracking
missing_data_log = []
PROCESSING_CONTROL_DATA = False


def set_frap_frame(frap_frame_index):
    """Set the FRAP frame index."""
    global STIMULUS_START_INDEX, STIMULUS_END_INDEX
    STIMULUS_START_INDEX = frap_frame_index
    STIMULUS_END_INDEX = frap_frame_index


def set_analysis_window_duration(duration_seconds):
    """Set the analysis window duration."""
    global POST_STIM_DURATION
    POST_STIM_DURATION = duration_seconds
    print(f"Analysis window duration set to {duration_seconds} seconds")


def set_control_processing_mode(is_control_mode):
    """Set control processing mode flag."""
    global PROCESSING_CONTROL_DATA
    PROCESSING_CONTROL_DATA = is_control_mode
    print(f"Control processing mode: {'ON' if is_control_mode else 'OFF'}")


def log_missing_data(file_name, sheet, protein, reason):
    """Log missing data instances."""
    missing_data_log.append({
        'File': file_name,
        'Sheet': sheet,
        'Protein': protein,
        'Reason': reason,
        'Timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
    })
    print(f"MISSING DATA: {file_name} - {sheet} - {protein}: {reason}")


def detect_proteins_from_file(file_path, sheet_names):
    """
    Auto-detect protein names from Excel file columns.
    Returns list of protein names (excluding 'time' column).
    """
    for sheet in sheet_names:
        try:
            df = pd.read_excel(file_path, sheet_name=sheet)
            columns = df.columns.tolist()

            proteins = [col for col in columns
                        if col.lower() != 'time'
                        and not col.startswith('Unnamed')]

            if len(proteins) >= 1:
                print(f"  Auto-detected proteins: {proteins}")
                return proteins
        except Exception as e:
            continue

    print(f"  WARNING: Could not detect proteins from {os.path.basename(file_path)}")
    return None


def check_data_availability(file_path, required_sheets, required_proteins):
    """Check what data is available in a file."""
    if not required_proteins:
        print(f"WARNING: No proteins specified for {file_path}")
        return {}

    availability = {}
    file_name = os.path.basename(file_path)

    for sheet in required_sheets:
        availability[sheet] = {}
        try:
            df = pd.read_excel(file_path, sheet_name=sheet)

            # Check time column
            availability[sheet]['time'] = 'time' in df.columns
            if not availability[sheet]['time']:
                log_missing_data(file_name, sheet, 'time', 'Time column not found')

            # Check each protein
            for protein in required_proteins:
                if protein in df.columns:
                    if df[protein].notna().any():
                        availability[sheet][protein] = True
                    else:
                        availability[sheet][protein] = False
                        log_missing_data(file_name, sheet, protein, 'All values are NaN')
                else:
                    availability[sheet][protein] = False
                    log_missing_data(file_name, sheet, protein, 'Column not found')

        except Exception as e:
            log_missing_data(file_name, sheet, 'ALL', f'Sheet error: {str(e)}')
            availability[sheet] = {protein: False for protein in required_proteins}
            availability[sheet]['time'] = False

    return availability


def normalize_data(raw_data, pre_stim_points, stimulus_index, method='mean'):
    """Normalize data using specified method."""
    try:
        if len(raw_data) < pre_stim_points:
            print(f"Warning: Not enough data points for normalization")
            return np.full_like(raw_data, np.nan), np.nan

        if np.all(np.isnan(raw_data)):
            return raw_data.copy(), np.nan

        if method == 'max':
            pre_stim_data = raw_data[:pre_stim_points]
            baseline = np.nanmax(pre_stim_data)
        elif method == 'post_max':
            if stimulus_index < len(raw_data):
                post_stim_data = raw_data[stimulus_index:]
                baseline = np.nanmax(post_stim_data)
            else:
                baseline = np.nanmean(raw_data[:pre_stim_points])
        else:  # mean
            baseline = np.nanmean(raw_data[:pre_stim_points])

        if np.isnan(baseline) or baseline == 0:
            return np.full_like(raw_data, np.nan), np.nan

        normalized = raw_data / baseline
        return normalized, baseline

    except Exception as e:
        print(f"Error in normalize_data: {e}")
        return np.full_like(raw_data, np.nan), np.nan


def interpolate_continuous(clean_time, clean_intensity, common_time):
    """Standard continuous interpolation (for control data)."""
    try:
        interp_fn = interp1d(clean_time, clean_intensity, kind='linear',
                             bounds_error=False, fill_value=np.nan)
        return interp_fn(common_time)
    except Exception as e:
        print(f"  Error in continuous interpolation: {e}")
        return np.full_like(common_time, np.nan)


def interpolate_with_stimulus_gap(clean_time, clean_intensity, common_time):
    """Interpolate with gap at stimulus (for experimental data)."""
    interp_intensity = np.full_like(common_time, np.nan)
    stimulus_time = 0.0

    # Pre-stimulus interpolation
    pre_stim_common_mask = common_time < stimulus_time
    pre_stim_data_mask = clean_time < stimulus_time

    if np.any(pre_stim_data_mask) and np.any(pre_stim_common_mask):
        pre_clean_time = clean_time[pre_stim_data_mask]
        pre_clean_intensity = clean_intensity[pre_stim_data_mask]

        if len(pre_clean_time) >= 2:
            try:
                pre_interp_fn = interp1d(pre_clean_time, pre_clean_intensity,
                                         kind='linear', bounds_error=False, fill_value=np.nan)
                interp_intensity[pre_stim_common_mask] = pre_interp_fn(common_time[pre_stim_common_mask])
            except Exception as e:
                print(f"  Pre-stimulus interpolation error: {e}")

    # Post-stimulus interpolation
    post_stim_common_mask = common_time >= stimulus_time
    post_stim_data_mask = clean_time >= stimulus_time

    if np.any(post_stim_data_mask) and np.any(post_stim_common_mask):
        post_clean_time = clean_time[post_stim_data_mask]
        post_clean_intensity = clean_intensity[post_stim_data_mask]

        if len(post_clean_time) >= 2:
            try:
                post_interp_fn = interp1d(post_clean_time, post_clean_intensity,
                                          kind='linear', bounds_error=False, fill_value=np.nan)
                interp_intensity[post_stim_common_mask] = post_interp_fn(common_time[post_stim_common_mask])
            except Exception as e:
                print(f"  Post-stimulus interpolation error: {e}")

    return interp_intensity


def safe_gradient(values, time_axis):
    """Calculate gradient handling NaN values and gaps."""
    result = np.full_like(values, np.nan)
    valid_mask = ~np.isnan(values)

    if np.sum(valid_mask) >= 2:
        diff_valid = np.diff(valid_mask.astype(int))
        segment_starts = np.where(diff_valid == 1)[0] + 1
        segment_ends = np.where(diff_valid == -1)[0] + 1

        if valid_mask[0]:
            segment_starts = np.concatenate(([0], segment_starts))
        if valid_mask[-1]:
            segment_ends = np.concatenate((segment_ends, [len(valid_mask)]))

        for start, end in zip(segment_starts, segment_ends):
            if end - start >= 2:
                segment_values = values[start:end]
                segment_time = time_axis[start:end]
                segment_grad = np.gradient(segment_values, segment_time)
                result[start:end] = segment_grad

    return result


def process_protein_data(time, intensity, common_time_analysis, common_time_full, is_control=False):
    """
    Process protein data with proper interpolation based on data type.

    Parameters:
    - time, intensity: Raw data
    - common_time_analysis: Time axis for analysis window
    - common_time_full: Time axis for full series
    - is_control: Whether this is control data (affects interpolation)
    """
    if len(time) == 0 or len(intensity) == 0 or np.all(np.isnan(intensity)):
        return create_empty_protein_result(common_time_analysis, common_time_full)

    if len(time) != len(intensity):
        print(f"Error: Length mismatch - time: {len(time)}, intensity: {len(intensity)}")
        return create_empty_protein_result(common_time_analysis, common_time_full)

    try:
        # Clean data
        valid_mask = ~np.isnan(intensity) & ~np.isnan(time)
        if np.sum(valid_mask) < 2:
            return create_empty_protein_result(common_time_analysis, common_time_full)

        clean_time = time[valid_mask]
        clean_intensity = intensity[valid_mask]

        # Ensure strictly increasing time
        if len(clean_time) > 1 and np.any(np.diff(clean_time) <= 0):
            sort_indices = np.argsort(clean_time)
            clean_time = clean_time[sort_indices]
            clean_intensity = clean_intensity[sort_indices]
            unique_indices = np.concatenate(([True], np.diff(clean_time) > 0))
            clean_time = clean_time[unique_indices]
            clean_intensity = clean_intensity[unique_indices]

        if len(clean_time) < 2:
            return create_empty_protein_result(common_time_analysis, common_time_full)

        # Choose interpolation method
        if is_control:
            interp_intensity_analysis = interpolate_continuous(clean_time, clean_intensity, common_time_analysis)
            interp_intensity_full = interpolate_continuous(clean_time, clean_intensity, common_time_full)
        else:
            interp_intensity_analysis = interpolate_with_stimulus_gap(clean_time, clean_intensity, common_time_analysis)
            interp_intensity_full = interpolate_with_stimulus_gap(clean_time, clean_intensity, common_time_full)

        # Calculate derivatives
        deriv_analysis = safe_gradient(interp_intensity_analysis, common_time_analysis)
        deriv_full = safe_gradient(interp_intensity_full, common_time_full)

        # Pre-stimulus masks
        pre_stim_mask_analysis = (common_time_analysis < 0) & ~np.isnan(deriv_analysis)
        pre_stim_mask_full = (common_time_full < 0) & ~np.isnan(deriv_full)

        baseline_std = np.nanstd(deriv_analysis[pre_stim_mask_analysis]) if np.any(pre_stim_mask_analysis) else 0

        return {
            'intensity': interp_intensity_analysis,
            'derivative': deriv_analysis,
            'pre_stim_mask': pre_stim_mask_analysis,
            'baseline_std': baseline_std,
            'intensity_full': interp_intensity_full,
            'derivative_full': deriv_full,
            'pre_stim_mask_full': pre_stim_mask_full,
            'interpolation_method': 'continuous' if is_control else 'stimulus_gap'
        }

    except Exception as e:
        print(f"Processing error: {e}")
        return create_empty_protein_result(common_time_analysis, common_time_full)


def create_empty_protein_result(common_time_analysis, common_time_full):
    """Create empty result with NaN values."""
    return {
        'intensity': np.full_like(common_time_analysis, np.nan),
        'derivative': np.full_like(common_time_analysis, np.nan),
        'pre_stim_mask': np.zeros_like(common_time_analysis, dtype=bool),
        'baseline_std': np.nan,
        'intensity_full': np.full_like(common_time_full, np.nan),
        'derivative_full': np.full_like(common_time_full, np.nan),
        'pre_stim_mask_full': np.zeros_like(common_time_full, dtype=bool)
    }


def calculate_threshold(pre_frap_data):
    """Calculate threshold for peak detection."""
    try:
        if len(pre_frap_data) == 0:
            return 0.0

        valid_data = pre_frap_data[~np.isnan(pre_frap_data)]
        if len(valid_data) == 0:
            return 0.0

        baseline_std = np.std(valid_data)
        threshold = PEAK_SENSITIVITY * baseline_std
        return threshold

    except Exception as e:
        print(f"Error calculating threshold: {e}")
        return 0.0


def create_common_time_axes(xlsx_files, sheet_names):
    """Create common time axes for analysis and full series."""
    temporal_data = []

    for file_path in xlsx_files:
        try:
            time_sheet = None
            for sheet in sheet_names:
                try:
                    df = pd.read_excel(file_path, sheet_name=sheet)
                    if 'time' in df.columns:
                        time_sheet = sheet
                        break
                except:
                    continue

            if time_sheet is None:
                continue

            df = pd.read_excel(file_path, sheet_name=time_sheet)
            time = df['time'].values

            if len(time) < STIMULUS_END_INDEX + 1:
                continue

            aligned_time = time - time[STIMULUS_START_INDEX]
            temporal_data.append(aligned_time)

        except Exception as e:
            continue

    if not temporal_data:
        print("No valid time data found")
        return None, None

    try:
        # Analysis window
        common_start = max([t[STIMULUS_START_INDEX - PRE_STIM_POINTS] for t in temporal_data])
        common_time_analysis = np.arange(common_start, POST_STIM_DURATION + STEP, STEP)

        # Full time series
        all_starts = [t[0] for t in temporal_data]
        all_ends = [t[-1] for t in temporal_data]
        full_start = max(all_starts)
        full_end = max(all_ends)
        common_time_full = np.arange(full_start, full_end + STEP, STEP)

        print(f"Analysis axis: {common_start:.1f}s to {POST_STIM_DURATION:.1f}s")
        print(f"Full axis: {full_start:.1f}s to {full_end:.1f}s")

        return common_time_analysis, common_time_full

    except Exception as e:
        print(f"Error creating time axes: {e}")
        return None, None


def process_single_file(file_path, reaction, sheet_names, proteins,
                        common_time_analysis, common_time_full,
                        normalization_method, correlation_preferences=None):
    """
    Process single file - FIXED to ensure peak detection for ALL proteins.
    """
    base_filename = os.path.basename(file_path)
    is_control = PROCESSING_CONTROL_DATA

    print(f"Processing {base_filename} (proteins: {proteins})")

    availability = check_data_availability(file_path, sheet_names, proteins)

    file_results = {
        'intensity_data': [],
        'derivative_data': [],
        'correlation_data': [],
        'peak_data': [],
        'full_timeseries_data': []
    }

    sheet_data = {}

    for sheet in sheet_names:
        if sheet not in availability or not availability[sheet].get('time', False):
            continue

        try:
            df = pd.read_excel(file_path, sheet_name=sheet)
            time = df['time'].values

            if len(time) < STIMULUS_END_INDEX + 1:
                continue

            aligned_time = time - time[STIMULUS_START_INDEX]
            protein_results = {}

            # Process EACH protein
            for protein in proteins:
                if not availability[sheet].get(protein, False):
                    print(f"    ✗ {sheet}-{protein}: Not available")
                    continue

                raw = df[protein].values

                if np.all(np.isnan(raw)):
                    print(f"    ✗ {sheet}-{protein}: All NaN")
                    continue

                # Normalize
                normalized, baseline = normalize_data(
                    raw, PRE_STIM_POINTS, STIMULUS_START_INDEX, normalization_method
                )

                # Process
                processed = process_protein_data(
                    aligned_time, normalized, common_time_analysis,
                    common_time_full, is_control=is_control
                )

                protein_results[protein] = processed

                # Store intensity
                file_results['intensity_data'].append(pd.DataFrame({
                    'Time': common_time_analysis,
                    'Value': processed['intensity'],
                    'File': base_filename,
                    'Reaction': reaction,
                    'Region': sheet,
                    'Protein': protein,
                    'DataType': 'Intensity',
                    'Baseline': baseline,
                    'NormMethod': normalization_method,
                    'DataMissing': False
                }))

                # Store derivative
                file_results['derivative_data'].append(pd.DataFrame({
                    'Time': common_time_analysis,
                    'Value': processed['derivative'],
                    'File': base_filename,
                    'Reaction': reaction,
                    'Region': sheet,
                    'Protein': protein,
                    'DataType': 'Derivative',
                    'Baseline_Std': processed['baseline_std'],
                    'NormMethod': normalization_method,
                    'DataMissing': False
                }))

                # Store full timeseries
                file_results['full_timeseries_data'].append(pd.DataFrame({
                    'Time': common_time_full,
                    'Value': processed['intensity_full'],
                    'File': base_filename,
                    'Reaction': reaction,
                    'Region': sheet,
                    'Protein': protein,
                    'DataType': 'Intensity',
                    'Baseline': baseline,
                    'NormMethod': normalization_method,
                    'DataMissing': False
                }))

                # PEAK DETECTION - MANDATORY
                try:
                    threshold = calculate_threshold(processed['derivative'][processed['pre_stim_mask']])
                    peaks, properties = find_peaks(processed['derivative'], height=threshold)

                    if len(peaks) > 0:
                        peak_df = pd.DataFrame({
                            'File': base_filename,
                            'Reaction': reaction,
                            'Region': sheet,
                            'Protein': protein,
                            'Peak_Time': common_time_analysis[peaks],
                            'Peak_Value': processed['intensity'][peaks],
                            'Peak_Height': properties['peak_heights'],
                            'Threshold': threshold,
                            'NormMethod': normalization_method,
                            'DataMissing': False
                        })
                        file_results['peak_data'].append(peak_df)
                        print(f"    ✓ {sheet}-{protein}: {len(peaks)} peaks")
                    else:
                        print(f"    ○ {sheet}-{protein}: No peaks above threshold")

                except Exception as e:
                    print(f"    ✗ {sheet}-{protein} peak detection error: {e}")
                    import traceback
                    traceback.print_exc()

            if protein_results:
                sheet_data[sheet] = protein_results

        except Exception as e:
            print(f"  ✗ Error processing sheet {sheet}: {e}")
            continue

    # Correlations (if applicable)
    if sheet_data and correlation_preferences:
        # Note: correlation calculation moved to separate function
        pass

    return file_results


def process_files(base_folder, reaction_types, sheet_names, proteins, normalization_method,
                  correlation_preferences=None, analysis_window_duration=None):
    """
    Main file processing function - FIXED to use detected proteins.
    """
    global missing_data_log
    missing_data_log = []

    if analysis_window_duration is not None:
        set_analysis_window_duration(analysis_window_duration)

    print(f"Starting file processing...")
    print(f"Analysis window: {POST_STIM_DURATION} seconds")

    all_intensity_data = []
    all_derivative_data = []
    all_correlation_results = []
    all_peak_data = []
    all_full_timeseries_data = []

    for reaction in reaction_types:
        print(f"\n{'=' * 50}")
        print(f"Processing reaction type: {reaction}")

        reaction_folder = os.path.join(base_folder, reaction)
        if not os.path.exists(reaction_folder):
            continue

        import glob
        xlsx_files = glob.glob(os.path.join(reaction_folder, '*.xlsx'))

        if not xlsx_files:
            continue

        print(f"Found {len(xlsx_files)} files")

        # Auto-detect proteins if not provided
        if proteins is None or len(proteins) == 0:
            detected_proteins = detect_proteins_from_file(xlsx_files[0], sheet_names)
            if detected_proteins:
                proteins = detected_proteins
                print(f"✓ Using auto-detected proteins: {proteins}")
            else:
                print("✗ ERROR: Could not detect proteins")
                continue

        # Create common time axes
        common_time_analysis, common_time_full = create_common_time_axes(xlsx_files, sheet_names)
        if common_time_analysis is None:
            continue

        # Process each file
        for file_idx, file_path in enumerate(xlsx_files):
            base_filename = os.path.basename(file_path)
            print(f"\nProcessing file {file_idx + 1}/{len(xlsx_files)}: {base_filename}")

            try:
                file_results = process_single_file(
                    file_path, reaction, sheet_names, proteins,
                    common_time_analysis, common_time_full,
                    normalization_method, correlation_preferences
                )

                if file_results:
                    if file_results.get('intensity_data'):
                        all_intensity_data.extend(file_results['intensity_data'])
                    if file_results.get('derivative_data'):
                        all_derivative_data.extend(file_results['derivative_data'])
                    if file_results.get('peak_data'):
                        all_peak_data.extend(file_results['peak_data'])
                    if file_results.get('full_timeseries_data'):
                        all_full_timeseries_data.extend(file_results['full_timeseries_data'])

                    print(f"  ✓ Processed: {len(file_results.get('peak_data', []))} peaks detected")
                else:
                    print(f"  ✗ No results from {base_filename}")

            except Exception as e:
                print(f"  ✗ Error processing {base_filename}: {e}")
                import traceback
                traceback.print_exc()
                continue

    # Convert to DataFrames
    print("\nCombining all processed data...")
    results = {
        'intensity_df': pd.concat(all_intensity_data, ignore_index=True) if all_intensity_data else pd.DataFrame(),
        'derivative_df': pd.concat(all_derivative_data, ignore_index=True) if all_derivative_data else pd.DataFrame(),
        'correlation_df': pd.DataFrame(),
        'peak_df': pd.concat(all_peak_data, ignore_index=True) if all_peak_data else pd.DataFrame(),
        'missing_df': pd.DataFrame(missing_data_log) if missing_data_log else pd.DataFrame(),
        'full_timeseries_df': pd.concat(all_full_timeseries_data,
                                        ignore_index=True) if all_full_timeseries_data else pd.DataFrame()
    }

    print(f"Processing complete!")
    print(f"- Intensity records: {len(results['intensity_df'])}")
    print(f"- Peak records: {len(results['peak_df'])}")

    return results