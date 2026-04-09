"""
Anomaly Detector Module (QAQA-style)
=====================================
Implements anomaly detection based on acceleration analysis and DBSCAN clustering
as described in "Skeleton-Based Action Quality Assessment with Anomaly-Aware DTW Optimization".

The goal is to separate "tracking quality" (noise/broken poses) from "motor quality"
(actual movement deviations) to avoid penalizing good executions due to corrupted skeletons.

Key components:
1. Acceleration computation for keypoints
2. K-distance based epsilon selection for DBSCAN
3. DBSCAN outlier detection
4. Threshold coefficient (t) computation for anomaly-aware scoring
"""

import numpy as np
from typing import Tuple, Dict, Optional, List
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
import warnings

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from config import ANOMALY_CONFIG


def compute_acceleration(
    keypoints: np.ndarray,
    step: int = None,
    fps: float = None
) -> np.ndarray:
    """
    Compute acceleration magnitude for each keypoint over time.
    
    Uses second-order finite difference: a(t) ≈ ||p(t+step) - 2*p(t) + p(t-step)|| / (Δt²)
    
    For simpler estimation (as in QAQA paper): a(t) ≈ ||p(t+step) - p(t)|| / (step/fps)²
    We use the velocity-change approach which is more robust.
    
    Args:
        keypoints: (T, J, 2) array of keypoint positions over time
                   T = number of frames, J = number of joints, 2 = (x, y)
        step: Frame step for computing acceleration (default from config)
        fps: Frames per second (default from config)
        
    Returns:
        (T, J) array of acceleration magnitudes per joint per frame.
        Border frames are set to 0.
    """
    if step is None:
        step = ANOMALY_CONFIG["acceleration_step"]
    if fps is None:
        fps = ANOMALY_CONFIG["fps"]
    
    T, J, _ = keypoints.shape
    
    # Time delta
    dt = step / fps
    dt_squared = dt * dt
    
    # Initialize acceleration array
    accelerations = np.zeros((T, J))
    
    # Compute acceleration using central difference where possible
    for t in range(step, T - step):
        # Second derivative approximation: a(t) = (p(t+step) - 2*p(t) + p(t-step)) / dt²
        prev_pos = keypoints[t - step]
        curr_pos = keypoints[t]
        next_pos = keypoints[t + step]
        
        # Check for invalid positions (zeros or NaNs)
        valid_mask = (
            np.all(~np.isnan(prev_pos), axis=1) &
            np.all(~np.isnan(curr_pos), axis=1) &
            np.all(~np.isnan(next_pos), axis=1) &
            np.any(prev_pos != 0, axis=1) &
            np.any(curr_pos != 0, axis=1) &
            np.any(next_pos != 0, axis=1)
        )
        
        # Compute second derivative
        accel_vec = (next_pos - 2 * curr_pos + prev_pos) / dt_squared
        accel_mag = np.linalg.norm(accel_vec, axis=1)
        
        # Apply validity mask
        accel_mag[~valid_mask] = 0
        accelerations[t] = accel_mag
    
    return accelerations


def aggregate_acceleration_per_frame(accelerations: np.ndarray, method: str = "mean") -> np.ndarray:
    """
    Aggregate joint accelerations to get a single value per frame.
    
    Args:
        accelerations: (T, J) array of acceleration magnitudes
        method: "mean", "max", or "median"
        
    Returns:
        (T,) array of aggregated accelerations per frame
    """
    if method == "mean":
        return np.mean(accelerations, axis=1)
    elif method == "max":
        return np.max(accelerations, axis=1)
    elif method == "median":
        return np.median(accelerations, axis=1)
    else:
        raise ValueError(f"Unknown aggregation method: {method}")


def choose_epsilon_kdistance(
    values: np.ndarray,
    k: int = None,
    return_distances: bool = False
) -> Tuple[float, Optional[np.ndarray]]:
    """
    Choose DBSCAN epsilon using the k-distance curve elbow method.
    
    The method:
    1. Compute k-nearest neighbor distance for each point
    2. Sort these distances
    3. Find the "elbow" point (maximum curvature / slope change)
    4. Use distance at elbow as epsilon
    
    Args:
        values: 1D array of values (e.g., accelerations)
        k: Number of nearest neighbors (default from config)
        return_distances: If True, also return sorted k-distances
        
    Returns:
        Tuple of (epsilon, sorted_distances if requested)
    """
    if k is None:
        k = ANOMALY_CONFIG["dbscan_k"]
    
    # Filter out zeros and NaNs
    valid_values = values[~np.isnan(values) & (values > 0)]
    
    if len(valid_values) < k + 1:
        # Not enough points, return a default epsilon
        if return_distances:
            return 1.0, None
        return 1.0
    
    # Reshape for sklearn
    X = valid_values.reshape(-1, 1)
    
    # Compute k-nearest neighbor distances
    nn = NearestNeighbors(n_neighbors=k)
    nn.fit(X)
    distances, _ = nn.kneighbors(X)
    
    # k-distance is the distance to the k-th neighbor (last column)
    k_distances = distances[:, -1]
    
    # Sort k-distances in ascending order
    sorted_distances = np.sort(k_distances)
    
    # Find elbow using maximum second derivative (curvature)
    # First derivative (slope)
    first_deriv = np.diff(sorted_distances)
    
    # Second derivative (curvature)
    second_deriv = np.diff(first_deriv)
    
    # Find index of maximum curvature
    if len(second_deriv) > 0:
        elbow_idx = np.argmax(second_deriv) + 1  # +1 because of diff
        epsilon = sorted_distances[min(elbow_idx, len(sorted_distances) - 1)]
    else:
        # Fallback: use median distance
        epsilon = np.median(sorted_distances)
    
    # Ensure epsilon is reasonable (not too small)
    epsilon = max(epsilon, 1e-6)
    
    if return_distances:
        return epsilon, sorted_distances
    return epsilon


def dbscan_outliers(
    values: np.ndarray,
    eps: float = None,
    min_samples: int = None,
    auto_eps: bool = True
) -> Tuple[int, np.ndarray, float]:
    """
    Run DBSCAN clustering and identify outliers.
    
    In DBSCAN, outliers are points with label -1 (noise).
    
    Args:
        values: 1D array of values to cluster
        eps: DBSCAN epsilon parameter (if None and auto_eps=True, computed automatically)
        min_samples: Minimum samples for core point (default from config)
        auto_eps: Whether to automatically compute epsilon
        
    Returns:
        Tuple of (outlier_count, labels, epsilon_used)
    """
    if min_samples is None:
        min_samples = ANOMALY_CONFIG["dbscan_min_samples"]
    
    # Filter valid values
    valid_mask = ~np.isnan(values) & (values > 0)
    valid_values = values[valid_mask]
    
    if len(valid_values) < min_samples:
        # Not enough points for meaningful clustering
        return 0, np.zeros(len(values), dtype=int), 0.0
    
    # Auto-select epsilon if needed
    if eps is None and auto_eps:
        eps = choose_epsilon_kdistance(valid_values)
    elif eps is None:
        eps = ANOMALY_CONFIG.get("dbscan_default_eps", 0.5)
    
    # Reshape for sklearn
    X = valid_values.reshape(-1, 1)
    
    # Run DBSCAN
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    valid_labels = dbscan.fit_predict(X)
    
    # Count outliers (label == -1)
    outlier_count = np.sum(valid_labels == -1)
    
    # Reconstruct full labels array
    full_labels = np.zeros(len(values), dtype=int)
    full_labels[valid_mask] = valid_labels
    full_labels[~valid_mask] = -2  # Mark invalid points differently
    
    return outlier_count, full_labels, eps


def compute_threshold_coefficient(
    outliers_template: int,
    outliers_test: int,
    total_frames_template: int = None,
    total_frames_test: int = None
) -> Tuple[float, Dict]:
    """
    Compute the threshold coefficient (t) based on outlier comparison.
    
    Based on QAQA paper methodology:
    - The coefficient adjusts scoring sensitivity based on tracking quality difference
    - Higher t means more tolerance for deviations (when test has more tracking issues)
    
    Implementation:
    - ratio = |o1 - o2| / o1 where o1 = max(outliers_template, outliers_test)
    - t is computed using piecewise function based on ratio thresholds
    
    Special cases:
    - If o1 = 0: return t = 1.0 (no outliers, normal sensitivity)
    - If both are 0: return t = 1.0
    
    Args:
        outliers_template: Number of outliers in template sequence
        outliers_test: Number of outliers in test sequence
        total_frames_template: Total frames in template (for percentage calculation)
        total_frames_test: Total frames in test (for percentage calculation)
        
    Returns:
        Tuple of (t, metadata_dict)
    """
    o1 = max(outliers_template, outliers_test)
    o2 = min(outliers_template, outliers_test)
    
    # Handle edge case: no outliers
    if o1 == 0:
        t = 1.0
        ratio = 0.0
    else:
        ratio = abs(o1 - o2) / o1
        
        # Piecewise function for t based on QAQA methodology
        # These thresholds can be tuned
        if ratio < 0.1:
            # Very similar outlier patterns - normal sensitivity
            t = 1.0
        elif ratio < 0.3:
            # Moderate difference - slight tolerance increase
            t = 1.0 + 0.5 * (ratio - 0.1) / 0.2
        elif ratio < 0.5:
            # Significant difference - higher tolerance
            t = 1.25 + 0.75 * (ratio - 0.3) / 0.2
        else:
            # Large difference - maximum tolerance
            t = min(2.0 + (ratio - 0.5), 3.0)  # Cap at 3.0
    
    # Compute tracking quality score (0-1, where 1 is perfect tracking)
    tracking_quality = 1.0
    if total_frames_template and total_frames_test:
        outlier_pct_template = outliers_template / max(total_frames_template, 1)
        outlier_pct_test = outliers_test / max(total_frames_test, 1)
        avg_outlier_pct = (outlier_pct_template + outlier_pct_test) / 2
        tracking_quality = max(0.0, 1.0 - avg_outlier_pct * 2)  # Scale: 50% outliers -> 0 quality
    
    metadata = {
        "outliers_template": outliers_template,
        "outliers_test": outliers_test,
        "o1": o1,
        "o2": o2,
        "ratio": ratio,
        "tracking_quality_score": tracking_quality,
        "threshold_coefficient": t,
    }
    
    return t, metadata


def detect_anomalies(
    keypoints_template: np.ndarray,
    keypoints_test: np.ndarray,
    verbose: bool = True
) -> Dict:
    """
    Full anomaly detection pipeline for template and test sequences.
    
    This is the main entry point for the anomaly detection module.
    
    Args:
        keypoints_template: (T1, J, 2) template keypoints
        keypoints_test: (T2, J, 2) test keypoints
        verbose: Print progress information
        
    Returns:
        Dictionary with all anomaly detection results:
        - t: threshold coefficient
        - tracking_quality_score: 0-1 score
        - accelerations_template, accelerations_test
        - outlier_labels_template, outlier_labels_test
        - outlier_count_template, outlier_count_test
        - epsilon_used
        - status: "normal", "low_confidence", or "poor_tracking"
    """
    if verbose:
        print("\n--- Anomaly Detection (QAQA-style) ---")
    
    # Step 1: Compute accelerations
    if verbose:
        print("Computing accelerations...")
    
    acc_template = compute_acceleration(keypoints_template)
    acc_test = compute_acceleration(keypoints_test)
    
    # Aggregate per frame
    acc_template_agg = aggregate_acceleration_per_frame(acc_template, method="mean")
    acc_test_agg = aggregate_acceleration_per_frame(acc_test, method="mean")
    
    if verbose:
        print(f"  Template: {len(acc_template_agg)} frames, "
              f"mean acc: {np.nanmean(acc_template_agg):.2f}")
        print(f"  Test: {len(acc_test_agg)} frames, "
              f"mean acc: {np.nanmean(acc_test_agg):.2f}")
    
    # Step 2: DBSCAN outlier detection
    if verbose:
        print("Running DBSCAN outlier detection...")
    
    # Combine accelerations for joint epsilon estimation
    combined_acc = np.concatenate([acc_template_agg, acc_test_agg])
    combined_acc = combined_acc[~np.isnan(combined_acc) & (combined_acc > 0)]
    
    # Estimate epsilon from combined data
    if len(combined_acc) > ANOMALY_CONFIG["dbscan_k"]:
        eps = choose_epsilon_kdistance(combined_acc)
    else:
        eps = ANOMALY_CONFIG.get("dbscan_default_eps", 0.5)
    
    if verbose:
        print(f"  Auto-selected epsilon: {eps:.4f}")
    
    # Detect outliers in each sequence
    outliers_template, labels_template, _ = dbscan_outliers(
        acc_template_agg, eps=eps, auto_eps=False
    )
    outliers_test, labels_test, _ = dbscan_outliers(
        acc_test_agg, eps=eps, auto_eps=False
    )
    
    if verbose:
        print(f"  Template outliers: {outliers_template}/{len(acc_template_agg)} "
              f"({100*outliers_template/max(len(acc_template_agg),1):.1f}%)")
        print(f"  Test outliers: {outliers_test}/{len(acc_test_agg)} "
              f"({100*outliers_test/max(len(acc_test_agg),1):.1f}%)")
    
    # Step 3: Compute threshold coefficient
    t, t_metadata = compute_threshold_coefficient(
        outliers_template, outliers_test,
        total_frames_template=len(acc_template_agg),
        total_frames_test=len(acc_test_agg)
    )
    
    tracking_quality = t_metadata["tracking_quality_score"]
    
    # Determine status
    tracking_threshold = ANOMALY_CONFIG.get("tracking_quality_threshold", 0.5)
    if tracking_quality < tracking_threshold:
        if tracking_quality < 0.3:
            status = "poor_tracking"
        else:
            status = "low_confidence"
    else:
        status = "normal"
    
    if verbose:
        print(f"  Threshold coefficient (t): {t:.3f}")
        print(f"  Tracking quality score: {tracking_quality:.3f}")
        print(f"  Status: {status}")
    
    return {
        "t": t,
        "tracking_quality_score": tracking_quality,
        "status": status,
        "accelerations_template": acc_template,
        "accelerations_test": acc_test,
        "accelerations_template_agg": acc_template_agg,
        "accelerations_test_agg": acc_test_agg,
        "outlier_labels_template": labels_template,
        "outlier_labels_test": labels_test,
        "outlier_count_template": outliers_template,
        "outlier_count_test": outliers_test,
        "epsilon_used": eps,
        **t_metadata,
    }


def get_frame_anomaly_weights(
    outlier_labels: np.ndarray,
    base_weight: float = 1.0,
    outlier_weight: float = 0.5
) -> np.ndarray:
    """
    Compute per-frame weights based on outlier status.
    
    Frames detected as outliers (tracking issues) get lower weight
    in the final scoring to avoid penalizing good motor execution
    due to tracking problems.
    
    Args:
        outlier_labels: Array of DBSCAN labels (-1 = outlier, -2 = invalid)
        base_weight: Weight for normal frames
        outlier_weight: Weight for outlier frames
        
    Returns:
        (T,) array of weights
    """
    weights = np.ones(len(outlier_labels)) * base_weight
    weights[outlier_labels == -1] = outlier_weight
    weights[outlier_labels == -2] = 0.0  # Invalid frames get zero weight
    return weights


if __name__ == "__main__":
    # Test with synthetic data
    np.random.seed(42)
    
    print("=== Anomaly Detector Test ===\n")
    
    # Create synthetic skeleton sequences
    T, J = 100, 25
    
    # Template: smooth motion
    template = np.zeros((T, J, 2))
    for t in range(T):
        template[t, :, 0] = 100 + np.sin(t * 0.1) * 50 + np.random.randn(J) * 2
        template[t, :, 1] = 100 + np.cos(t * 0.1) * 30 + np.random.randn(J) * 2
    
    # Test: similar motion with some "tracking errors" (sudden jumps)
    test = template.copy() + np.random.randn(T, J, 2) * 5
    
    # Add artificial tracking errors (outliers)
    error_frames = [20, 21, 50, 75, 76, 77]
    for f in error_frames:
        test[f] = test[f] + np.random.randn(J, 2) * 100  # Large jump
    
    print("Template: smooth synthetic motion")
    print(f"Test: same motion + noise + {len(error_frames)} tracking error frames")
    
    # Run anomaly detection
    results = detect_anomalies(template, test, verbose=True)
    
    print(f"\n=== Results ===")
    print(f"Threshold coefficient (t): {results['t']:.3f}")
    print(f"Tracking quality score: {results['tracking_quality_score']:.3f}")
    print(f"Status: {results['status']}")
    print(f"Template outliers: {results['outlier_count_template']}")
    print(f"Test outliers: {results['outlier_count_test']}")
