"""
Visualization Utilities
=======================
Functions for visualizing DTW results, skeleton data, and anomaly detection.

Now includes QAQA-style anomaly detection visualizations:
- Acceleration plots with outlier marking
- Tracking quality overlays
- Score comparison (raw vs anomaly-aware)
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional, Dict
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).parent.parent))

from config import SCORING_CONFIG


def plot_score_matrix(
    score_matrix: np.ndarray,
    path: List[Tuple[int, int]] = None,
    title: str = "Score Matrix with Warping Path",
    save_path: Optional[str] = None
) -> None:
    """
    Plot the DTW score matrix heatmap with optional warping path.
    
    Args:
        score_matrix: 2D array of frame-pair scores
        path: Optional warping path to overlay
        title: Plot title
        save_path: If provided, save figure to this path
    """
    plt.figure(figsize=(10, 8))
    
    # Plot heatmap
    plt.imshow(
        score_matrix[1:, 1:].T,  # Transpose for correct orientation
        cmap='viridis',
        interpolation='nearest',
        origin='lower',
        vmin=0,
        vmax=100,
        aspect='auto'
    )
    plt.colorbar(label='Similarity Score')
    
    # Overlay warping path
    if path is not None:
        path_x, path_y = zip(*path)
        plt.plot(path_x, path_y, 'r-', linewidth=2, label='Warping Path')
        plt.legend()
    
    plt.xlabel('Test Sequence Frame')
    plt.ylabel('Template Sequence Frame')
    plt.title(title)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_warping_path(
    path: List[Tuple[int, int]],
    len_x: int = None,
    len_y: int = None,
    title: str = "DTW Warping Path",
    save_path: Optional[str] = None
) -> None:
    """
    Plot the warping path alignment.
    
    Args:
        path: List of (i, j) frame alignments
        len_x: Length of test sequence
        len_y: Length of template sequence
        title: Plot title
        save_path: Optional save path
    """
    path_x, path_y = zip(*path)
    
    if len_x is None:
        len_x = max(path_x) + 1
    if len_y is None:
        len_y = max(path_y) + 1
    
    plt.figure(figsize=(8, 6))
    
    # Plot diagonal reference (perfect alignment)
    diag_max = max(len_x, len_y)
    plt.plot([0, diag_max], [0, diag_max], 'k--', alpha=0.3, label='Perfect Alignment')
    
    # Plot warping path
    plt.plot(path_x, path_y, 'b-', linewidth=2, label='Warping Path')
    plt.scatter(path_x[::10], path_y[::10], c='red', s=20, zorder=5)
    
    plt.xlabel('Test Sequence Frame')
    plt.ylabel('Template Sequence Frame')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_skeleton_frame(
    joints: np.ndarray,
    edges: List[Tuple[int, int]] = None,
    title: str = "Skeleton Frame",
    ax: Optional[plt.Axes] = None,
    color: str = 'blue'
) -> plt.Axes:
    """
    Plot a single skeleton frame.
    
    Args:
        joints: Array of shape (25, 2) with x, y coordinates
        edges: List of (i, j) bone connections
        title: Plot title
        ax: Optional existing axes
        color: Skeleton color
        
    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 8))
    
    # Default edges if not provided
    if edges is None:
        from core.graph import INWARD_EDGES
        edges = INWARD_EDGES
    
    # Plot bones
    for i, j in edges:
        if i < len(joints) and j < len(joints):
            ax.plot(
                [joints[i, 0], joints[j, 0]],
                [joints[i, 1], joints[j, 1]],
                color=color, linewidth=2
            )
    
    # Plot joints
    ax.scatter(joints[:, 0], joints[:, 1], c=color, s=30, zorder=5)
    
    ax.set_title(title)
    ax.invert_yaxis()  # Image coordinates
    ax.set_aspect('equal')
    
    return ax


def visualize_comparison(
    test_joints: np.ndarray,
    template_joints: np.ndarray,
    frame_idx: int = 0,
    edges: List[Tuple[int, int]] = None,
    title: str = "Test vs Template Comparison",
    save_path: Optional[str] = None
) -> None:
    """
    Visualize test and template skeletons side by side.
    
    Args:
        test_joints: Test skeleton (T, 25, 2)
        template_joints: Template skeleton (T, 25, 2)
        frame_idx: Which frame to visualize
        edges: Bone connections
        title: Plot title
        save_path: Optional save path
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 8))
    
    plot_skeleton_frame(
        test_joints[frame_idx],
        edges=edges,
        title=f"Test (Frame {frame_idx})",
        ax=axes[0],
        color='blue'
    )
    
    plot_skeleton_frame(
        template_joints[frame_idx],
        edges=edges,
        title=f"Template (Frame {frame_idx})",
        ax=axes[1],
        color='green'
    )
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_score_over_time(
    score_matrix: np.ndarray,
    path: List[Tuple[int, int]],
    title: str = "Score Over Time",
    save_path: Optional[str] = None
) -> None:
    """
    Plot frame-by-frame score along the warping path.
    
    Args:
        score_matrix: Score matrix from DTW
        path: Warping path
        title: Plot title
        save_path: Optional save path
    """
    scores = [score_matrix[i+1, j+1] for i, j in path]
    
    plt.figure(figsize=(12, 4))
    plt.plot(scores, 'b-', linewidth=1)
    plt.axhline(y=60, color='r', linestyle='--', label='Error Threshold')
    plt.fill_between(range(len(scores)), scores, alpha=0.3)
    
    plt.xlabel('Alignment Step')
    plt.ylabel('Similarity Score')
    plt.title(title)
    plt.legend()
    plt.ylim(0, 100)
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


# ============================================================================
# Anomaly Detection Visualizations (QAQA-style)
# ============================================================================

def plot_anomaly_detection(
    anomaly_info: Dict,
    title: str = "Anomaly Detection Analysis",
    save_path: Optional[str] = None
) -> None:
    """
    Comprehensive visualization of anomaly detection results.
    
    Shows:
    - Acceleration time series for template and test
    - Outlier marking
    - Threshold coefficient (t) and tracking quality
    
    Args:
        anomaly_info: Dictionary from detect_anomalies()
        title: Plot title
        save_path: Optional save path
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(title, fontsize=14, fontweight='bold')
    
    # Extract data
    acc_template = anomaly_info.get("accelerations_template_agg", np.array([]))
    acc_test = anomaly_info.get("accelerations_test_agg", np.array([]))
    labels_template = anomaly_info.get("outlier_labels_template", np.array([]))
    labels_test = anomaly_info.get("outlier_labels_test", np.array([]))
    eps = anomaly_info.get("epsilon_used", 0)
    t = anomaly_info.get("threshold_coefficient", 1.0)
    tracking_quality = anomaly_info.get("tracking_quality_score", 1.0)
    
    # Plot 1: Template accelerations
    ax1 = axes[0, 0]
    time_template = np.arange(len(acc_template))
    
    # Regular points
    normal_mask = labels_template >= 0
    outlier_mask = labels_template == -1
    
    ax1.plot(time_template, acc_template, 'b-', alpha=0.5, linewidth=0.5)
    ax1.scatter(time_template[normal_mask], acc_template[normal_mask], 
                c='blue', s=10, alpha=0.6, label='Normal')
    ax1.scatter(time_template[outlier_mask], acc_template[outlier_mask], 
                c='red', s=30, marker='x', label='Outlier')
    
    ax1.axhline(y=eps, color='orange', linestyle='--', alpha=0.7, label=f'ε = {eps:.4f}')
    ax1.set_xlabel('Frame')
    ax1.set_ylabel('Acceleration (aggregated)')
    ax1.set_title(f'Template Acceleration (outliers: {np.sum(outlier_mask)})')
    ax1.legend(loc='upper right', fontsize=8)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Test accelerations
    ax2 = axes[0, 1]
    time_test = np.arange(len(acc_test))
    
    normal_mask = labels_test >= 0
    outlier_mask = labels_test == -1
    
    ax2.plot(time_test, acc_test, 'g-', alpha=0.5, linewidth=0.5)
    ax2.scatter(time_test[normal_mask], acc_test[normal_mask], 
                c='green', s=10, alpha=0.6, label='Normal')
    ax2.scatter(time_test[outlier_mask], acc_test[outlier_mask], 
                c='red', s=30, marker='x', label='Outlier')
    
    ax2.axhline(y=eps, color='orange', linestyle='--', alpha=0.7, label=f'ε = {eps:.4f}')
    ax2.set_xlabel('Frame')
    ax2.set_ylabel('Acceleration (aggregated)')
    ax2.set_title(f'Test Acceleration (outliers: {np.sum(outlier_mask)})')
    ax2.legend(loc='upper right', fontsize=8)
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Acceleration comparison histogram
    ax3 = axes[1, 0]
    
    valid_template = acc_template[~np.isnan(acc_template) & (acc_template > 0)]
    valid_test = acc_test[~np.isnan(acc_test) & (acc_test > 0)]
    
    if len(valid_template) > 0 and len(valid_test) > 0:
        bins = np.linspace(0, max(valid_template.max(), valid_test.max()) * 1.1, 50)
        ax3.hist(valid_template, bins=bins, alpha=0.5, label='Template', color='blue')
        ax3.hist(valid_test, bins=bins, alpha=0.5, label='Test', color='green')
        ax3.axvline(x=eps, color='red', linestyle='--', linewidth=2, label=f'ε = {eps:.4f}')
    
    ax3.set_xlabel('Acceleration')
    ax3.set_ylabel('Count')
    ax3.set_title('Acceleration Distribution')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Summary metrics
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    # Create text summary
    summary_text = f"""
    ANOMALY DETECTION SUMMARY
    {'='*40}
    
    Threshold Coefficient (t): {t:.3f}
    Tracking Quality Score:    {tracking_quality:.2%}
    
    Template:
      - Total frames:  {len(acc_template)}
      - Outliers:      {anomaly_info.get('outlier_count_template', 0)}
      - Outlier rate:  {100*anomaly_info.get('outlier_count_template', 0)/max(len(acc_template), 1):.1f}%
    
    Test:
      - Total frames:  {len(acc_test)}
      - Outliers:      {anomaly_info.get('outlier_count_test', 0)}
      - Outlier rate:  {100*anomaly_info.get('outlier_count_test', 0)/max(len(acc_test), 1):.1f}%
    
    DBSCAN Parameters:
      - Epsilon (ε):   {eps:.4f}
      - Auto-selected: Yes
    
    Status: {anomaly_info.get('status', 'unknown').upper()}
    """
    
    ax4.text(0.1, 0.9, summary_text, transform=ax4.transAxes,
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_score_comparison(
    score_raw: float,
    score_aware: float,
    tracking_quality: float,
    frame_scores: np.ndarray = None,
    errors: List[Dict] = None,
    title: str = "Score Comparison: Raw vs Anomaly-Aware",
    save_path: Optional[str] = None
) -> None:
    """
    Compare raw DTW score with anomaly-aware score.
    
    Args:
        score_raw: Raw DTW score
        score_aware: Anomaly-aware score
        tracking_quality: Tracking quality score (0-1)
        frame_scores: Optional frame-by-frame scores
        errors: Optional list of error segments
        title: Plot title
        save_path: Optional save path
    """
    fig, axes = plt.subplots(1, 2 if frame_scores is None else 3, 
                             figsize=(12 if frame_scores is None else 16, 5))
    fig.suptitle(title, fontsize=12, fontweight='bold')
    
    # Plot 1: Bar comparison
    ax1 = axes[0]
    
    scores = [score_raw, score_aware]
    labels = ['Raw DTW', 'Anomaly-Aware']
    colors = ['steelblue', 'seagreen']
    
    bars = ax1.bar(labels, scores, color=colors, edgecolor='black', linewidth=1.5)
    ax1.axhline(y=60, color='red', linestyle='--', alpha=0.7, label='Error Threshold')
    
    # Add value labels on bars
    for bar, score in zip(bars, scores):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{score:.1f}', ha='center', va='bottom', fontweight='bold')
    
    ax1.set_ylabel('Quality Score')
    ax1.set_ylim(0, 110)
    ax1.set_title('Quality Scores')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Plot 2: Tracking quality gauge
    ax2 = axes[1]
    
    # Create a simple gauge visualization
    theta = np.linspace(0, np.pi, 100)
    r = 1
    
    # Background arc
    ax2.plot(r * np.cos(theta), r * np.sin(theta), 'lightgray', linewidth=20)
    
    # Colored arc based on tracking quality
    quality_theta = np.linspace(0, np.pi * tracking_quality, 100)
    if tracking_quality > 0.7:
        quality_color = 'green'
    elif tracking_quality > 0.5:
        quality_color = 'orange'
    else:
        quality_color = 'red'
    
    ax2.plot(r * np.cos(quality_theta), r * np.sin(quality_theta), 
             quality_color, linewidth=20, solid_capstyle='round')
    
    # Add needle
    needle_angle = np.pi * tracking_quality
    ax2.annotate('', xy=(0.9 * np.cos(needle_angle), 0.9 * np.sin(needle_angle)),
                xytext=(0, 0), arrowprops=dict(arrowstyle='->', lw=2, color='black'))
    
    # Add labels
    ax2.text(0, -0.3, f'{tracking_quality:.0%}', ha='center', fontsize=20, fontweight='bold')
    ax2.text(0, -0.5, 'Tracking Quality', ha='center', fontsize=12)
    
    ax2.set_xlim(-1.3, 1.3)
    ax2.set_ylim(-0.7, 1.3)
    ax2.axis('off')
    ax2.set_title('Tracking Quality')
    
    # Plot 3: Frame scores if provided
    if frame_scores is not None and len(axes) > 2:
        ax3 = axes[2]
        
        ax3.plot(frame_scores, 'b-', linewidth=1, alpha=0.7)
        ax3.fill_between(range(len(frame_scores)), frame_scores, alpha=0.3)
        ax3.axhline(y=SCORING_CONFIG["error_threshold"], color='red', 
                   linestyle='--', label='Error Threshold')
        
        # Mark error segments if provided
        if errors:
            for err in errors:
                start = err.get('start_frame', 0)
                end = err.get('end_frame', 0)
                err_type = err.get('error_type', 'unknown')
                
                color = 'red' if err_type == 'motor' else 'orange' if err_type == 'tracking' else 'yellow'
                ax3.axvspan(start, end, alpha=0.3, color=color, 
                           label=f'{err_type.capitalize()} Error' if start == errors[0].get('start_frame') else '')
        
        ax3.set_xlabel('Alignment Step')
        ax3.set_ylabel('Frame Score')
        ax3.set_title('Frame-by-Frame Scores')
        ax3.set_ylim(0, 100)
        ax3.legend(loc='lower right', fontsize=8)
        ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_score_over_time_anomaly_aware(
    score_matrix: np.ndarray,
    path: List[Tuple[int, int]],
    outlier_labels_test: np.ndarray = None,
    outlier_labels_template: np.ndarray = None,
    errors: List[Dict] = None,
    title: str = "Frame-by-Frame Score (Anomaly-Aware)",
    save_path: Optional[str] = None
) -> None:
    """
    Plot frame-by-frame score with anomaly markers.
    
    Args:
        score_matrix: Score matrix from DTW
        path: Warping path
        outlier_labels_test: Outlier labels for test sequence
        outlier_labels_template: Outlier labels for template
        errors: List of error segments
        title: Plot title
        save_path: Optional save path
    """
    fig, ax = plt.subplots(figsize=(14, 5))
    
    scores = np.array([score_matrix[i+1, j+1] for i, j in path])
    frames = np.arange(len(scores))
    
    # Plot base scores
    ax.plot(frames, scores, 'b-', linewidth=1, alpha=0.7, label='Frame Score')
    ax.fill_between(frames, scores, alpha=0.2, color='blue')
    
    # Mark outlier frames
    if outlier_labels_test is not None and outlier_labels_template is not None:
        outlier_frames = []
        for idx, (i, j) in enumerate(path):
            if outlier_labels_test[i] == -1 or outlier_labels_template[j] == -1:
                outlier_frames.append(idx)
        
        if outlier_frames:
            ax.scatter(outlier_frames, scores[outlier_frames], 
                      c='orange', s=50, marker='v', zorder=5,
                      label=f'Tracking Outliers ({len(outlier_frames)})')
    
    # Mark error segments
    if errors:
        motor_color = 'red'
        tracking_color = 'orange'
        mixed_color = 'yellow'
        
        for err in errors:
            # Find path indices for this error
            start_frame = err.get('start_frame', 0)
            end_frame = err.get('end_frame', 0)
            err_type = err.get('error_type', 'unknown')
            
            # Find corresponding path indices
            start_idx = None
            end_idx = None
            for idx, (i, j) in enumerate(path):
                if start_idx is None and i >= start_frame:
                    start_idx = idx
                if i <= end_frame:
                    end_idx = idx
            
            if start_idx is not None and end_idx is not None:
                color = motor_color if err_type == 'motor' else tracking_color if err_type == 'tracking' else mixed_color
                ax.axvspan(start_idx, end_idx, alpha=0.3, color=color)
    
    # Reference lines
    ax.axhline(y=SCORING_CONFIG["error_threshold"], color='red', 
               linestyle='--', linewidth=1.5, label='Error Threshold')
    ax.axhline(y=np.mean(scores), color='green', 
               linestyle=':', linewidth=1.5, label=f'Mean Score: {np.mean(scores):.1f}')
    
    ax.set_xlabel('Alignment Step')
    ax.set_ylabel('Similarity Score')
    ax.set_title(title)
    ax.set_ylim(0, 105)
    ax.set_xlim(0, len(scores) - 1)
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_error_analysis(
    errors: List[Dict],
    total_frames: int,
    title: str = "Error Segment Analysis",
    save_path: Optional[str] = None
) -> None:
    """
    Visualize error segments by type.
    
    Args:
        errors: List of error dictionaries
        total_frames: Total number of frames in sequence
        title: Plot title
        save_path: Optional save path
    """
    if not errors:
        print("No errors to visualize.")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(title, fontsize=12, fontweight='bold')
    
    # Categorize errors
    motor_errors = [e for e in errors if e.get('error_type') == 'motor']
    tracking_errors = [e for e in errors if e.get('error_type') == 'tracking']
    mixed_errors = [e for e in errors if e.get('error_type') == 'mixed']
    
    # Plot 1: Error type distribution
    ax1 = axes[0]
    
    error_counts = [len(motor_errors), len(tracking_errors), len(mixed_errors)]
    error_labels = ['Motor', 'Tracking', 'Mixed']
    error_colors = ['red', 'orange', 'yellow']
    
    bars = ax1.bar(error_labels, error_counts, color=error_colors, edgecolor='black')
    
    for bar, count in zip(bars, error_counts):
        if count > 0:
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    str(count), ha='center', va='bottom', fontweight='bold')
    
    ax1.set_ylabel('Number of Error Segments')
    ax1.set_title('Error Types Distribution')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Plot 2: Error timeline
    ax2 = axes[1]
    
    # Create timeline visualization
    y_positions = {'motor': 3, 'tracking': 2, 'mixed': 1}
    colors = {'motor': 'red', 'tracking': 'orange', 'mixed': 'yellow'}
    
    for err in errors:
        err_type = err.get('error_type', 'mixed')
        start = err.get('start_frame', 0)
        duration = err.get('duration', 1)
        y = y_positions.get(err_type, 0)
        
        ax2.barh(y, duration, left=start, height=0.6, 
                color=colors.get(err_type, 'gray'), alpha=0.7, edgecolor='black')
    
    ax2.set_yticks([1, 2, 3])
    ax2.set_yticklabels(['Mixed', 'Tracking', 'Motor'])
    ax2.set_xlabel('Frame')
    ax2.set_xlim(0, total_frames)
    ax2.set_title('Error Timeline')
    ax2.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    # Demo with synthetic data
    import numpy as np
    
    print("=" * 50)
    print("Visualization Demo")
    print("=" * 50)
    
    # Create synthetic path
    path = [(i, i + np.random.randint(-2, 3)) for i in range(100)]
    path = [(max(0, i), max(0, j)) for i, j in path]
    
    print("\n1. Warping Path Visualization:")
    plot_warping_path(path, len_x=100, len_y=100, title="Demo Warping Path")
    
    # Demo score comparison
    print("\n2. Score Comparison Visualization:")
    plot_score_comparison(
        score_raw=75.5,
        score_aware=82.3,
        tracking_quality=0.85,
        title="Demo Score Comparison"
    )
    
    print("\nFor anomaly detection visualization, run evaluate_sample.py with --anomaly-aware")