"""
DTW Scorer Module
=================
Dynamic Time Warping algorithm for action quality scoring.

Implements both standard DTW and FastDTW (O(n) complexity) with
scoring mechanisms adapted from QAQA.

Now includes Anomaly-Aware scoring mode (QAQA-style) that:
1. Uses threshold coefficient (t) to adjust tolerance based on tracking quality
2. Applies per-frame weights based on outlier detection
3. Separates tracking quality from motor quality assessment
"""

import numpy as np
from collections import defaultdict
from typing import Tuple, List, Dict, Optional, Callable, Union
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from config import DTW_CONFIG, SCORING_CONFIG, ANOMALY_CONFIG, ANOMALY_AWARE_SCORING

# Maximum value for DTW distance matrix
MAX_VAL = sys.maxsize


def pose_similarity_score(
    frame_x: np.ndarray,
    frame_y: np.ndarray,
    num_frames: int,
    tolerance: float = None,
    short_threshold: int = None,
    tolerance_factor: float = 1.0
) -> float:
    """
    Calculate similarity score between two frames (adapted from QAQA).
    
    Score is based on relative difference of feature values.
    Perfect match = 100, complete mismatch = 0.
    
    Args:
        frame_x: Feature vector from test sequence
        frame_y: Feature vector from template sequence
        num_frames: Total number of frames (affects tolerance)
        tolerance: Tolerance threshold (auto-determined if None)
        short_threshold: Threshold for short sequences
        tolerance_factor: Factor to multiply tolerance (from anomaly detection).
                         t > 1 means more tolerance (tracking issues detected)
        
    Returns:
        Similarity score (0-100)
    """
    if tolerance is None:
        tolerance = DTW_CONFIG["tolerance"]
    if short_threshold is None:
        short_threshold = DTW_CONFIG["short_sequence_threshold"]
    
    # Adjust tolerance for short sequences
    if num_frames < short_threshold:
        tolerance = DTW_CONFIG["tolerance_short"]
    
    # Apply anomaly-aware tolerance factor
    tolerance = tolerance * tolerance_factor
    
    n_features = len(frame_x)
    if n_features == 0:
        return 0.0
    
    total_score = 0.0
    points_per_feature = 100.0 / n_features
    
    for i in range(n_features):
        dx = float(frame_x[i])
        dy = float(frame_y[i])
        diff = abs(dx - dy)
        
        # Calculate upper and lower bounds for acceptable difference
        upper = (1 + tolerance) * dx
        lower = (1 - tolerance) * dx
        
        if lower < dy < upper:
            # Within tolerance - full points
            feature_score = points_per_feature
        elif diff > DTW_CONFIG["max_deviation_factor"] * max(abs(dy), 1e-6):
            # Beyond maximum deviation - zero points
            feature_score = 0.0
        else:
            # Partial score based on deviation
            if dy == 0:
                penalty = 0
            else:
                penalty = 1 - diff / abs(dy)
            penalty = max(0, penalty)
            feature_score = points_per_feature * penalty
        
        total_score += feature_score
    
    return total_score


def dtw_basic(
    x: np.ndarray,
    y: np.ndarray,
    num_frames: int,
    window: Optional[List[Tuple[int, int]]] = None,
    tolerance_factor: float = 1.0,
    frame_weights_x: Optional[np.ndarray] = None,
    frame_weights_y: Optional[np.ndarray] = None
) -> Tuple[Dict, List[Tuple[int, int]], np.ndarray]:
    """
    Basic DTW algorithm with optional window constraint.
    
    Args:
        x: Test sequence features (T1, D)
        y: Template sequence features (T2, D)
        num_frames: Total number of frames for tolerance adjustment
        window: Optional list of (i,j) pairs to constrain search
        tolerance_factor: Factor to adjust tolerance (from anomaly detection)
        frame_weights_x: Per-frame weights for test sequence (for anomaly-aware)
        frame_weights_y: Per-frame weights for template sequence
        
    Returns:
        Tuple of (distance_dict, warping_path, score_matrix)
    """
    len_x, len_y = len(x), len(y)
    
    # Default weights if not provided
    if frame_weights_x is None:
        frame_weights_x = np.ones(len_x)
    if frame_weights_y is None:
        frame_weights_y = np.ones(len_y)
    
    # Score matrix (similarity at each frame pair)
    score_matrix = np.zeros((len_x + 1, len_y + 1), dtype=float)
    score_matrix[0, :] = MAX_VAL
    score_matrix[:, 0] = MAX_VAL
    score_matrix[0, 0] = 0
    
    # Define search window
    if window is None:
        window = [(i, j) for i in range(len_x) for j in range(len_y)]
    window = [(i + 1, j + 1) for i, j in window]
    
    # Distance dictionary: (i, j) -> (cumulative_distance, prev_i, prev_j)
    D = defaultdict(lambda: (float('inf'),))
    D[0, 0] = (0, 0, 0)
    
    for i, j in window:
        # Calculate frame similarity score with tolerance factor
        sc = pose_similarity_score(
            x[i-1], y[j-1], num_frames, 
            tolerance_factor=tolerance_factor
        )
        if sc == 0:
            sc = 1  # Avoid division by zero
        
        # Apply frame weights (for anomaly-aware scoring)
        weight = min(frame_weights_x[i-1], frame_weights_y[j-1])
        
        score_matrix[i, j] = sc
        
        # Convert score to distance (higher score = lower distance)
        # Weight affects distance: lower weight = higher distance penalty
        dt = (1 / sc) * 100 - 1
        if weight < 1.0:
            # Reduce the impact of low-weight frames on path selection
            dt = dt * weight
        
        # Find minimum path
        candidates = [
            (D[i-1, j][0] + dt, i-1, j),
            (D[i, j-1][0] + dt, i, j-1),
            (D[i-1, j-1][0] + dt, i-1, j-1),
        ]
        D[i, j] = min(candidates, key=lambda a: a[0])
    
    # Backtrack to find path
    path = []
    i, j = len_x, len_y
    while not (i == 0 and j == 0):
        path.append((i - 1, j - 1))
        i, j = D[i, j][1], D[i, j][2]
    path.reverse()
    
    return D, path, score_matrix


def expand_window(
    path: List[Tuple[int, int]],
    len_x: int,
    len_y: int,
    radius: int
) -> List[Tuple[int, int]]:
    """
    Expand window around a path for multi-resolution DTW.
    
    Args:
        path: Current warping path
        len_x, len_y: Target sequence lengths
        radius: Expansion radius
        
    Returns:
        List of (i, j) pairs within expanded window
    """
    path_set = set(path)
    
    # Add neighbors within radius
    for i, j in list(path_set):
        for di in range(-radius, radius + 1):
            for dj in range(-radius, radius + 1):
                path_set.add((i + di, j + dj))
    
    # Scale up by factor of 2
    window_set = set()
    for i, j in path_set:
        window_set.add((i * 2, j * 2))
        window_set.add((i * 2, j * 2 + 1))
        window_set.add((i * 2 + 1, j * 2))
        window_set.add((i * 2 + 1, j * 2 + 1))
    
    # Filter to valid indices and sort
    window = []
    start_j = 0
    for i in range(len_x):
        new_start_j = None
        for j in range(start_j, len_y):
            if (i, j) in window_set:
                window.append((i, j))
                if new_start_j is None:
                    new_start_j = j
            elif new_start_j is not None:
                break
        if new_start_j is not None:
            start_j = new_start_j
    
    return window


def reduce_by_half(x: np.ndarray) -> np.ndarray:
    """
    Reduce sequence length by averaging adjacent elements.
    
    Args:
        x: Input array (T, D)
        
    Returns:
        Reduced array (T//2, D)
    """
    result = []
    for i in range(0, len(x), 2):
        if i + 1 < len(x):
            result.append((x[i] + x[i + 1]) / 2)
        else:
            result.append(x[i])
    return np.array(result)


class FastDTWScorer:
    """
    Fast Dynamic Time Warping scorer with O(n) complexity.
    
    Uses multi-resolution approach: compute DTW at coarse resolution,
    then refine path at finer resolutions.
    
    Now supports anomaly-aware mode with tolerance_factor and frame weights.
    """
    
    def __init__(self, radius: int = None):
        """
        Args:
            radius: Window radius for path expansion (default from config)
        """
        self.radius = radius or DTW_CONFIG["radius"]
    
    def compute_score(
        self,
        test_features: np.ndarray,
        template_features: np.ndarray,
        tolerance_factor: float = 1.0,
        frame_weights_test: Optional[np.ndarray] = None,
        frame_weights_template: Optional[np.ndarray] = None
    ) -> Tuple[float, List[Tuple[int, int]], np.ndarray]:
        """
        Compute quality score comparing test to template.
        
        Args:
            test_features: Feature array from test sequence (T1, D)
            template_features: Feature array from template sequence (T2, D)
            tolerance_factor: Anomaly-aware tolerance factor (t >= 1.0)
            frame_weights_test: Per-frame weights for test (from anomaly detection)
            frame_weights_template: Per-frame weights for template
            
        Returns:
            Tuple of (score, warping_path, score_matrix)
        """
        D, path, score_matrix = self._fastdtw(
            test_features, template_features, 
            len(test_features), self.radius,
            tolerance_factor=tolerance_factor,
            frame_weights_x=frame_weights_test,
            frame_weights_y=frame_weights_template
        )
        
        # Calculate weighted average score along path
        if path:
            scores = []
            weights = []
            for i, j in path:
                scores.append(score_matrix[i+1, j+1])
                # Use minimum weight of the pair for weighted average
                w = 1.0
                if frame_weights_test is not None and frame_weights_template is not None:
                    w = min(frame_weights_test[i], frame_weights_template[j])
                weights.append(w)
            
            weights = np.array(weights)
            scores = np.array(scores)
            
            # Weighted average
            if np.sum(weights) > 0:
                avg_score = np.sum(scores * weights) / np.sum(weights)
            else:
                avg_score = np.mean(scores)
        else:
            avg_score = 0.0
        
        return avg_score, path, score_matrix
    
    def _fastdtw(
        self,
        x: np.ndarray,
        y: np.ndarray,
        num_frames: int,
        radius: int,
        tolerance_factor: float = 1.0,
        frame_weights_x: Optional[np.ndarray] = None,
        frame_weights_y: Optional[np.ndarray] = None
    ) -> Tuple[Dict, List[Tuple[int, int]], np.ndarray]:
        """
        Recursive FastDTW implementation with anomaly-aware support.
        """
        min_size = radius + 2
        
        # Base case: sequence too short for recursion
        if len(x) <= min_size or len(y) <= min_size:
            return dtw_basic(
                x, y, num_frames, 
                tolerance_factor=tolerance_factor,
                frame_weights_x=frame_weights_x,
                frame_weights_y=frame_weights_y
            )
        
        # Recursive step: DTW on reduced sequences
        x_reduced = reduce_by_half(x)
        y_reduced = reduce_by_half(y)
        
        # Also reduce frame weights if provided
        weights_x_reduced = None
        weights_y_reduced = None
        if frame_weights_x is not None:
            weights_x_reduced = reduce_by_half(frame_weights_x.reshape(-1, 1)).flatten()
        if frame_weights_y is not None:
            weights_y_reduced = reduce_by_half(frame_weights_y.reshape(-1, 1)).flatten()
        
        _, coarse_path, _ = self._fastdtw(
            x_reduced, y_reduced, num_frames, radius,
            tolerance_factor=tolerance_factor,
            frame_weights_x=weights_x_reduced,
            frame_weights_y=weights_y_reduced
        )
        
        # Expand window around coarse path
        window = expand_window(coarse_path, len(x), len(y), radius)
        
        # Compute DTW with constrained window
        return dtw_basic(
            x, y, num_frames, window,
            tolerance_factor=tolerance_factor,
            frame_weights_x=frame_weights_x,
            frame_weights_y=frame_weights_y
        )
    
    def analyze_errors(
        self,
        score_matrix: np.ndarray,
        path: List[Tuple[int, int]],
        threshold: float = None,
        outlier_labels_test: Optional[np.ndarray] = None,
        outlier_labels_template: Optional[np.ndarray] = None
    ) -> List[Dict]:
        """
        Identify frames with low scores (potential errors).
        
        Now includes tracking vs motor quality distinction when outlier labels provided.
        
        Args:
            score_matrix: Similarity scores from DTW
            path: Warping path
            threshold: Score threshold below which frame is flagged
            outlier_labels_test: Outlier labels from anomaly detection (test)
            outlier_labels_template: Outlier labels from anomaly detection (template)
            
        Returns:
            List of error frames with details including error_type
        """
        if threshold is None:
            threshold = SCORING_CONFIG["error_threshold"]
        
        errors = []
        consecutive_count = 0
        error_start = None
        tracking_error_count = 0
        
        for idx, (i, j) in enumerate(path):
            score = score_matrix[i+1, j+1]
            
            # Check if this is a tracking error (outlier frame)
            is_tracking_error = False
            if outlier_labels_test is not None and outlier_labels_template is not None:
                is_tracking_error = (
                    outlier_labels_test[i] == -1 or 
                    outlier_labels_template[j] == -1
                )
            
            if score < threshold:
                if error_start is None:
                    error_start = idx
                consecutive_count += 1
                if is_tracking_error:
                    tracking_error_count += 1
            else:
                if consecutive_count >= SCORING_CONFIG["min_consecutive_errors"]:
                    # Determine error type based on tracking error ratio
                    tracking_ratio = tracking_error_count / consecutive_count if consecutive_count > 0 else 0
                    if tracking_ratio > 0.5:
                        error_type = "tracking"
                    elif tracking_ratio > 0.2:
                        error_type = "mixed"
                    else:
                        error_type = "motor"
                    
                    errors.append({
                        "start_frame": path[error_start][0],
                        "end_frame": i,
                        "template_start": path[error_start][1],
                        "template_end": j,
                        "duration": consecutive_count,
                        "avg_score": np.mean([
                            score_matrix[path[k][0]+1, path[k][1]+1] 
                            for k in range(error_start, idx)
                        ]),
                        "error_type": error_type,
                        "tracking_error_ratio": tracking_ratio,
                    })
                consecutive_count = 0
                error_start = None
                tracking_error_count = 0
        
        # Handle case where error extends to end of sequence
        if consecutive_count >= SCORING_CONFIG["min_consecutive_errors"]:
            tracking_ratio = tracking_error_count / consecutive_count if consecutive_count > 0 else 0
            if tracking_ratio > 0.5:
                error_type = "tracking"
            elif tracking_ratio > 0.2:
                error_type = "mixed"
            else:
                error_type = "motor"
            
            errors.append({
                "start_frame": path[error_start][0],
                "end_frame": path[-1][0],
                "template_start": path[error_start][1],
                "template_end": path[-1][1],
                "duration": consecutive_count,
                "avg_score": np.mean([
                    score_matrix[path[k][0]+1, path[k][1]+1] 
                    for k in range(error_start, len(path))
                ]),
                "error_type": error_type,
                "tracking_error_ratio": tracking_ratio,
            })
        
        return errors


class AnomalyAwareDTWScorer:
    """
    Anomaly-Aware DTW Scorer (QAQA-style).
    
    Integrates anomaly detection with DTW scoring to:
    1. Separate tracking quality from motor quality
    2. Adjust tolerance based on tracking quality difference
    3. Provide weighted scoring that downweights corrupted frames
    """
    
    def __init__(self, radius: int = None):
        """
        Args:
            radius: Window radius for FastDTW (default from config)
        """
        self.radius = radius or DTW_CONFIG["radius"]
        self.dtw_scorer = FastDTWScorer(radius=self.radius)
    
    def compute_score(
        self,
        test_keypoints: np.ndarray,
        template_keypoints: np.ndarray,
        test_features: np.ndarray,
        template_features: np.ndarray,
        verbose: bool = False
    ) -> Dict:
        """
        Compute anomaly-aware quality score.
        
        Full QAQA-style pipeline:
        1. Detect anomalies using acceleration + DBSCAN
        2. Compute threshold coefficient (t)
        3. Apply anomaly-aware DTW scoring
        4. Analyze errors with tracking vs motor distinction
        
        Args:
            test_keypoints: (T1, J, 2) test skeleton sequence
            template_keypoints: (T2, J, 2) template skeleton sequence
            test_features: (T1, D) test feature sequence
            template_features: (T2, D) template feature sequence
            verbose: Print progress information
            
        Returns:
            Dictionary with comprehensive results:
            - quality_score: Anomaly-aware quality score (0-100)
            - quality_score_raw: Raw DTW score without anomaly adjustment
            - tracking_quality_score: 0-1 tracking quality
            - status: "normal", "low_confidence", or "poor_tracking"
            - t: Threshold coefficient
            - errors: List of error segments with type classification
            - anomaly_info: Full anomaly detection results
        """
        # Import here to avoid circular imports
        from core.anomaly_detector import detect_anomalies, get_frame_anomaly_weights
        
        # Step 1: Anomaly detection
        anomaly_info = detect_anomalies(
            template_keypoints, test_keypoints, verbose=verbose
        )
        
        t = anomaly_info["t"]
        tracking_quality = anomaly_info["tracking_quality_score"]
        status = anomaly_info["status"]
        
        # Step 2: Get frame weights from outlier labels
        weights_test = get_frame_anomaly_weights(
            anomaly_info["outlier_labels_test"],
            base_weight=1.0,
            outlier_weight=ANOMALY_CONFIG["outlier_frame_weight"]
        )
        weights_template = get_frame_anomaly_weights(
            anomaly_info["outlier_labels_template"],
            base_weight=1.0,
            outlier_weight=ANOMALY_CONFIG["outlier_frame_weight"]
        )
        
        # Step 3: Compute DTW scores
        # First, raw score without anomaly adjustment
        raw_score, path_raw, matrix_raw = self.dtw_scorer.compute_score(
            test_features, template_features,
            tolerance_factor=1.0  # No adjustment
        )
        
        # Second, anomaly-aware score
        aware_score, path, score_matrix = self.dtw_scorer.compute_score(
            test_features, template_features,
            tolerance_factor=t,
            frame_weights_test=weights_test,
            frame_weights_template=weights_template
        )
        
        # Step 4: Analyze errors with tracking distinction
        errors = self.dtw_scorer.analyze_errors(
            score_matrix, path,
            outlier_labels_test=anomaly_info["outlier_labels_test"],
            outlier_labels_template=anomaly_info["outlier_labels_template"]
        )
        
        # Separate motor errors from tracking errors
        motor_errors = [e for e in errors if e.get("error_type") == "motor"]
        tracking_errors = [e for e in errors if e.get("error_type") == "tracking"]
        mixed_errors = [e for e in errors if e.get("error_type") == "mixed"]
        
        # Compute frame-by-frame scores along path
        frame_scores = np.array([score_matrix[i+1, j+1] for i, j in path])
        
        if verbose:
            print(f"\n--- Anomaly-Aware Scoring Results ---")
            print(f"Raw DTW score: {raw_score:.2f}")
            print(f"Anomaly-aware score: {aware_score:.2f}")
            print(f"Threshold coefficient (t): {t:.3f}")
            print(f"Tracking quality: {tracking_quality:.3f}")
            print(f"Status: {status}")
            print(f"Total errors: {len(errors)} (motor: {len(motor_errors)}, "
                  f"tracking: {len(tracking_errors)}, mixed: {len(mixed_errors)})")
        
        return {
            "quality_score": aware_score,
            "quality_score_raw": raw_score,
            "tracking_quality_score": tracking_quality,
            "status": status,
            "t": t,
            "warping_path": path,
            "score_matrix": score_matrix,
            "frame_scores": frame_scores,
            "errors": errors,
            "motor_errors": motor_errors,
            "tracking_errors": tracking_errors,
            "mixed_errors": mixed_errors,
            "anomaly_info": anomaly_info,
            "frame_weights_test": weights_test,
            "frame_weights_template": weights_template,
        }


def calculate_dtw_score(
    test_features: np.ndarray,
    template_features: np.ndarray,
    return_details: bool = False,
    tolerance_factor: float = 1.0
) -> Union[float, Tuple[float, List, np.ndarray]]:
    """
    Convenience function to calculate DTW quality score.
    
    Args:
        test_features: Features from test sequence
        template_features: Features from template sequence
        return_details: If True, return (score, path, matrix) instead of just score
        tolerance_factor: Anomaly-aware tolerance factor (default 1.0 = no adjustment)
        
    Returns:
        Quality score (0-100) or tuple with details
    """
    scorer = FastDTWScorer()
    score, path, matrix = scorer.compute_score(
        test_features, template_features,
        tolerance_factor=tolerance_factor
    )
    
    if return_details:
        return score, path, matrix
    return score


def calculate_anomaly_aware_score(
    test_keypoints: np.ndarray,
    template_keypoints: np.ndarray,
    test_features: np.ndarray,
    template_features: np.ndarray,
    verbose: bool = False
) -> Dict:
    """
    Convenience function for full anomaly-aware scoring pipeline.
    
    This is the recommended entry point for QAQA-style evaluation.
    
    Args:
        test_keypoints: (T1, J, 2) test skeleton sequence
        template_keypoints: (T2, J, 2) template skeleton sequence
        test_features: (T1, D) test feature sequence
        template_features: (T2, D) template feature sequence
        verbose: Print progress information
        
    Returns:
        Dictionary with comprehensive scoring results
    """
    scorer = AnomalyAwareDTWScorer()
    return scorer.compute_score(
        test_keypoints, template_keypoints,
        test_features, template_features,
        verbose=verbose
    )


if __name__ == "__main__":
    # Test with synthetic data
    np.random.seed(42)
    
    print("=" * 60)
    print("DTW Scorer Tests")
    print("=" * 60)
    
    # Create test sequences
    template = np.random.randn(100, 15)  # 100 frames, 15 features
    test_similar = template + np.random.randn(100, 15) * 0.1  # Similar
    test_different = np.random.randn(120, 15)  # Different
    
    scorer = FastDTWScorer()
    
    print("\n--- Basic FastDTW Tests ---")
    score_similar, path_s, _ = scorer.compute_score(test_similar, template)
    score_different, path_d, _ = scorer.compute_score(test_different, template)
    
    print(f"Similar sequence score: {score_similar:.2f}")
    print(f"Different sequence score: {score_different:.2f}")
    print(f"Path lengths: similar={len(path_s)}, different={len(path_d)}")
    
    # Test with tolerance factor
    print("\n--- Tolerance Factor Tests ---")
    score_t1, _, _ = scorer.compute_score(test_similar, template, tolerance_factor=1.0)
    score_t2, _, _ = scorer.compute_score(test_similar, template, tolerance_factor=2.0)
    print(f"Score with t=1.0: {score_t1:.2f}")
    print(f"Score with t=2.0: {score_t2:.2f}")
    
    # Test anomaly-aware scoring (requires keypoints)
    print("\n--- Anomaly-Aware Scoring Test ---")
    print("(Requires actual keypoint data - skipping in synthetic test)")
    print("\nRun scripts/evaluate_sample.py for full anomaly-aware testing.")