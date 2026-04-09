"""
Example: Evaluate Sample Actions (QAQA-style)
==============================================

This script demonstrates how to use DTW-DIANA with the full QAQA-style
anomaly-aware pipeline to evaluate action quality from the 22ActionRecognitionTool dataset.

Features demonstrated:
1. Standard DTW evaluation
2. Anomaly-aware evaluation (QAQA-style)
3. Tracking quality vs Motor quality separation
4. Visualization of results
"""

import sys
import argparse
from pathlib import Path

# Add project root
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import ACTION_RECOGNITION_DATA
from core.data_loader import load_skeleton_sequence, load_body25_json, parse_skeleton_frame
from core.feature_extractor import extract_features
from core.dtw_scorer import (
    FastDTWScorer, 
    AnomalyAwareDTWScorer,
    calculate_anomaly_aware_score
)
from core.anomaly_detector import detect_anomalies
from utils.visualization import (
    plot_score_matrix, 
    plot_score_over_time,
    plot_anomaly_detection,
    plot_score_comparison,
    plot_error_analysis
)
import numpy as np


def load_keypoints(json_path: str) -> np.ndarray:
    """Load raw keypoints (T, J, 2) from JSON file."""
    raw_data = load_body25_json(json_path)
    frames_data = raw_data.get("data", [])
    
    T = len(frames_data)
    J = 25
    keypoints = np.zeros((T, J, 2))
    
    for t, frame_info in enumerate(frames_data):
        coords, _ = parse_skeleton_frame(frame_info)
        keypoints[t] = coords
    
    return keypoints


def find_sample_files(data_dir: Path, age: str = "A", action: int = 1):
    """Find sample files from the dataset."""
    # Look for files in the evaluation structure
    eval_dir = data_dir / "eval_raw" / age / str(action)
    
    # Try train folder first (for templates)
    train_dir = eval_dir / "train"
    test_dir = eval_dir / "test"
    
    train_files = []
    test_files = []
    
    if train_dir.exists():
        train_files = list(train_dir.glob("*.json"))[:5]
    if test_dir.exists():
        test_files = list(test_dir.glob("*.json"))[:5]
    
    if not train_files and not test_files:
        # Try direct folder
        json_files = list(eval_dir.glob("*.json"))[:10]
        if json_files:
            return json_files[:1], json_files[1:2]  # First as template, second as test
    
    if not train_files and not test_files:
        print(f"Directory not found: {eval_dir}")
        print("Searching for any JSON files...")
        json_files = list(data_dir.rglob("*.json"))
        if json_files:
            print(f"Found {len(json_files)} JSON files")
            return json_files[:1], json_files[1:2]
        return [], []
    
    return train_files, test_files


def run_standard_evaluation(test_path: str, template_path: str, verbose: bool = True):
    """Run standard DTW evaluation (legacy mode)."""
    if verbose:
        print("\n" + "="*60)
        print("STANDARD DTW EVALUATION")
        print("="*60)
    
    # Load and extract features
    if verbose:
        print("\nLoading data...")
    template_df, template_meta = load_skeleton_sequence(template_path)
    test_df, test_meta = load_skeleton_sequence(test_path)
    
    if verbose:
        print(f"Template: {template_meta['num_frames']} frames")
        print(f"Test: {test_meta['num_frames']} frames")
    
    template_features = extract_features(template_df)
    test_features = extract_features(test_df)
    
    if verbose:
        print(f"Features: {len(template_features.columns)} per frame")
    
    # Compute DTW score
    if verbose:
        print("\nComputing DTW score...")
    
    scorer = FastDTWScorer()
    score, path, score_matrix = scorer.compute_score(
        test_features.values,
        template_features.values
    )
    
    # Analyze errors
    errors = scorer.analyze_errors(score_matrix, path)
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"QUALITY SCORE: {score:.2f} / 100")
        print(f"{'='*60}")
        print(f"Warping path length: {len(path)}")
        print(f"Error segments: {len(errors)}")
        
        if errors:
            for i, err in enumerate(errors[:5]):
                print(f"  {i+1}. Frames {err['start_frame']}-{err['end_frame']}: "
                      f"avg score {err['avg_score']:.1f}")
    
    return {
        "score": score,
        "path": path,
        "score_matrix": score_matrix,
        "errors": errors,
        "test_frames": test_meta['num_frames'],
        "template_frames": template_meta['num_frames'],
    }


def run_anomaly_aware_evaluation(test_path: str, template_path: str, verbose: bool = True):
    """Run full QAQA-style anomaly-aware evaluation."""
    if verbose:
        print("\n" + "="*60)
        print("ANOMALY-AWARE EVALUATION (QAQA-style)")
        print("="*60)
    
    # Load skeleton data and features
    if verbose:
        print("\nLoading data...")
    template_df, template_meta = load_skeleton_sequence(template_path)
    test_df, test_meta = load_skeleton_sequence(test_path)
    
    template_features = extract_features(template_df)
    test_features = extract_features(test_df)
    
    # Load keypoints for anomaly detection
    if verbose:
        print("Loading keypoints for anomaly detection...")
    template_keypoints = load_keypoints(template_path)
    test_keypoints = load_keypoints(test_path)
    
    if verbose:
        print(f"Template: {template_meta['num_frames']} frames, {template_keypoints.shape}")
        print(f"Test: {test_meta['num_frames']} frames, {test_keypoints.shape}")
    
    # Run full anomaly-aware pipeline
    results = calculate_anomaly_aware_score(
        test_keypoints, template_keypoints,
        test_features.values, template_features.values,
        verbose=verbose
    )
    
    if verbose:
        print(f"\n{'='*60}")
        print("RESULTS SUMMARY")
        print(f"{'='*60}")
        print(f"Quality Score (Anomaly-Aware): {results['quality_score']:.2f} / 100")
        print(f"Quality Score (Raw DTW):       {results['quality_score_raw']:.2f} / 100")
        print(f"Tracking Quality:              {results['tracking_quality_score']:.2%}")
        print(f"Status:                        {results['status'].upper()}")
        print(f"Threshold Coefficient (t):     {results['t']:.3f}")
        print(f"{'='*60}")
        
        if results['errors']:
            print(f"\nError Segments by Type:")
            print(f"  Motor errors:    {len(results['motor_errors'])}")
            print(f"  Tracking errors: {len(results['tracking_errors'])}")
            print(f"  Mixed errors:    {len(results['mixed_errors'])}")
        
        if results['status'] == "low_confidence":
            print("\n⚠️  LOW CONFIDENCE: Tracking quality is below threshold.")
            print("   Quality score may not accurately reflect motor performance.")
        elif results['status'] == "poor_tracking":
            print("\n❌ POOR TRACKING: Tracking quality is very low.")
            print("   Quality score should NOT be interpreted as motor quality.")
    
    return results


def run_comparison(test_path: str, template_path: str, visualize: bool = True):
    """Run both evaluations and compare results."""
    print("\n" + "="*70)
    print("DTW-DIANA: EVALUATION COMPARISON")
    print("Standard DTW vs Anomaly-Aware (QAQA-style)")
    print("="*70)
    
    # Run both evaluations
    standard_results = run_standard_evaluation(test_path, template_path, verbose=True)
    anomaly_results = run_anomaly_aware_evaluation(test_path, template_path, verbose=True)
    
    # Print comparison
    print("\n" + "="*70)
    print("COMPARISON SUMMARY")
    print("="*70)
    print(f"\n{'Metric':<30} {'Standard DTW':<15} {'Anomaly-Aware':<15}")
    print("-"*60)
    print(f"{'Quality Score':<30} {standard_results['score']:<15.2f} {anomaly_results['quality_score']:<15.2f}")
    print(f"{'Raw DTW Score':<30} {'-':<15} {anomaly_results['quality_score_raw']:<15.2f}")
    print(f"{'Tracking Quality':<30} {'N/A':<15} {anomaly_results['tracking_quality_score']:<15.2%}")
    print(f"{'Error Segments':<30} {len(standard_results['errors']):<15} {len(anomaly_results['errors']):<15}")
    print(f"{'Motor Errors':<30} {'N/A':<15} {len(anomaly_results['motor_errors']):<15}")
    print(f"{'Tracking Errors':<30} {'N/A':<15} {len(anomaly_results['tracking_errors']):<15}")
    print(f"{'Status':<30} {'N/A':<15} {anomaly_results['status']:<15}")
    print("="*70)
    
    if visualize:
        print("\n--- Generating Visualizations ---")
        
        # Score comparison
        print("\n1. Score Comparison Plot")
        plot_score_comparison(
            score_raw=anomaly_results['quality_score_raw'],
            score_aware=anomaly_results['quality_score'],
            tracking_quality=anomaly_results['tracking_quality_score'],
            frame_scores=anomaly_results['frame_scores'],
            errors=anomaly_results['errors'],
            title=f"Score Comparison (t={anomaly_results['t']:.2f})"
        )
        
        # Anomaly detection
        print("\n2. Anomaly Detection Plot")
        plot_anomaly_detection(
            anomaly_results['anomaly_info'],
            title="Anomaly Detection Analysis"
        )
        
        # Score matrix
        print("\n3. DTW Score Matrix")
        plot_score_matrix(
            anomaly_results['score_matrix'],
            anomaly_results['warping_path'],
            title=f"DTW Analysis (Score: {anomaly_results['quality_score']:.1f})"
        )
        
        # Error analysis
        if anomaly_results['errors']:
            print("\n4. Error Analysis")
            plot_error_analysis(
                anomaly_results['errors'],
                total_frames=len(anomaly_results['frame_scores']),
                title="Error Segment Analysis"
            )
    
    return standard_results, anomaly_results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate action quality with DTW-DIANA (QAQA-style)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Auto-discover files and run comparison
  python evaluate_sample.py
  
  # Run with specific files
  python evaluate_sample.py --test test.json --template template.json
  
  # Run only anomaly-aware evaluation
  python evaluate_sample.py --test test.json --template template.json --mode anomaly-aware
  
  # Run without visualization
  python evaluate_sample.py --no-visualize
"""
    )
    
    parser.add_argument("--test", help="Path to test JSON file")
    parser.add_argument("--template", help="Path to template JSON file")
    parser.add_argument("--mode", choices=["standard", "anomaly-aware", "compare"],
                       default="compare", help="Evaluation mode")
    parser.add_argument("--age", default="A", help="Age group (A, B, C)")
    parser.add_argument("--action", type=int, default=1, help="Action type (1-4)")
    parser.add_argument("--no-visualize", action="store_true", help="Skip visualizations")
    
    args = parser.parse_args()
    
    # Determine files to use
    if args.test and args.template:
        test_path = args.test
        template_path = args.template
    else:
        # Auto-discover files
        print("="*60)
        print("DTW-DIANA: QAQA-style Action Quality Assessment")
        print("="*60)
        
        data_dir = ACTION_RECOGNITION_DATA
        print(f"\nLooking for data in: {data_dir}")
        
        train_files, test_files = find_sample_files(data_dir, args.age, args.action)
        
        if not train_files or not test_files:
            print("\nNot enough sample files found!")
            print("Please ensure 22ActionRecognitionTool data is available at:")
            print(f"  {data_dir}")
            print("\nOr run with specific files:")
            print("  python evaluate_sample.py --test <test.json> --template <template.json>")
            return
        
        template_path = str(train_files[0])
        test_path = str(test_files[0])
        
        print(f"\nSelected files:")
        print(f"  Template: {Path(template_path).name}")
        print(f"  Test: {Path(test_path).name}")
    
    # Run evaluation based on mode
    if args.mode == "standard":
        run_standard_evaluation(test_path, template_path, verbose=True)
        if not args.no_visualize:
            # Load data for visualization
            template_df, _ = load_skeleton_sequence(template_path)
            test_df, _ = load_skeleton_sequence(test_path)
            template_features = extract_features(template_df).values
            test_features = extract_features(test_df).values
            
            scorer = FastDTWScorer()
            _, path, matrix = scorer.compute_score(test_features, template_features)
            
            plot_score_matrix(matrix, path, title="DTW Score Matrix")
            plot_score_over_time(matrix, path, title="Frame-by-Frame Score")
    
    elif args.mode == "anomaly-aware":
        results = run_anomaly_aware_evaluation(test_path, template_path, verbose=True)
        if not args.no_visualize:
            plot_anomaly_detection(results['anomaly_info'])
            plot_score_matrix(
                results['score_matrix'],
                results['warping_path'],
                title=f"DTW Analysis (Score: {results['quality_score']:.1f})"
            )
    
    else:  # compare
        run_comparison(test_path, template_path, visualize=not args.no_visualize)


if __name__ == "__main__":
    main()
