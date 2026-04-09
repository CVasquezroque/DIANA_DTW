"""
DTW-DIANA: Main Entry Point
===========================

Action Quality Assessment using Dynamic Time Warping on Body-25 skeleton data.
Now includes QAQA-style Anomaly-Aware scoring pipeline.

Usage:
    # Basic evaluation (legacy mode)
    python main.py evaluate --test <test_json> --template <template_json>
    
    # Anomaly-aware evaluation (QAQA-style)
    python main.py evaluate --test <test_json> --template <template_json> --anomaly-aware
    
    # Batch evaluation
    python main.py batch --test-dir <directory> --template <template_json> --output results.csv
    
    # Create template
    python main.py create-template --source <json_file> --output templates/action_1.json
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Tuple, Dict
import numpy as np
import pandas as pd
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    ACTION_RECOGNITION_DATA, TEMPLATES_DIR, ACTION_LABELS,
    ANOMALY_AWARE_SCORING
)
from core.data_loader import (
    load_skeleton_sequence, load_multiple_samples, 
    load_body25_json, parse_skeleton_frame
)
from core.feature_extractor import extract_features, FeatureExtractor
from core.dtw_scorer import (
    FastDTWScorer, calculate_dtw_score,
    AnomalyAwareDTWScorer, calculate_anomaly_aware_score
)


def load_keypoints_from_json(json_path: str) -> np.ndarray:
    """
    Load raw keypoints (T, J, 2) from JSON file.
    
    Args:
        json_path: Path to JSON file
        
    Returns:
        (T, J, 2) array of keypoint positions
    """
    raw_data = load_body25_json(json_path)
    frames_data = raw_data.get("data", [])
    
    T = len(frames_data)
    J = 25  # Body-25 format
    keypoints = np.zeros((T, J, 2))
    
    for t, frame_info in enumerate(frames_data):
        coords, _ = parse_skeleton_frame(frame_info)
        keypoints[t] = coords
    
    return keypoints


def evaluate_single(
    test_path: str,
    template_path: str,
    verbose: bool = True,
    anomaly_aware: bool = False
) -> Tuple[float, Dict]:
    """
    Evaluate a single test action against a template.
    
    Args:
        test_path: Path to test JSON file
        template_path: Path to template JSON file
        verbose: Print progress information
        anomaly_aware: Use QAQA-style anomaly-aware scoring
        
    Returns:
        Tuple of (score, analysis_dict)
    """
    if verbose:
        print(f"\n{'='*60}")
        print("DTW-DIANA: Action Quality Assessment")
        if anomaly_aware:
            print("Mode: ANOMALY-AWARE (QAQA-style)")
        else:
            print("Mode: STANDARD DTW")
        print(f"{'='*60}")
    
    # Load data
    if verbose:
        print(f"\nLoading test sequence: {test_path}")
    test_df, test_meta = load_skeleton_sequence(test_path)
    test_features = extract_features(test_df)
    
    if verbose:
        print(f"Loading template: {template_path}")
    template_df, template_meta = load_skeleton_sequence(template_path)
    template_features = extract_features(template_df)
    
    if anomaly_aware:
        # Load raw keypoints for anomaly detection
        if verbose:
            print(f"\nLoading keypoints for anomaly detection...")
        test_keypoints = load_keypoints_from_json(test_path)
        template_keypoints = load_keypoints_from_json(template_path)
        
        # Run anomaly-aware scoring
        results = calculate_anomaly_aware_score(
            test_keypoints, template_keypoints,
            test_features.values, template_features.values,
            verbose=verbose
        )
        
        score = results["quality_score"]
        tracking_quality = results["tracking_quality_score"]
        status = results["status"]
        errors = results["errors"]
        
        analysis = {
            "test_file": str(test_path),
            "template_file": str(template_path),
            "test_frames": test_meta["num_frames"],
            "template_frames": template_meta["num_frames"],
            "test_label": test_meta.get("label_index", -1),
            "quality_score": score,
            "quality_score_raw": results["quality_score_raw"],
            "tracking_quality_score": tracking_quality,
            "status": status,
            "threshold_coefficient_t": results["t"],
            "path_length": len(results["warping_path"]),
            "num_error_segments": len(errors),
            "num_motor_errors": len(results["motor_errors"]),
            "num_tracking_errors": len(results["tracking_errors"]),
            "num_mixed_errors": len(results["mixed_errors"]),
            "outliers_template": results["anomaly_info"]["outlier_count_template"],
            "outliers_test": results["anomaly_info"]["outlier_count_test"],
            "errors": errors,
            "anomaly_info": results["anomaly_info"],
            "warping_path": results["warping_path"],
            "score_matrix": results["score_matrix"],
            "frame_scores": results["frame_scores"],
        }
        
        if verbose:
            print(f"\n{'='*60}")
            print("EVALUATION RESULTS (Anomaly-Aware)")
            print(f"{'='*60}")
            print(f"Quality Score: {score:.2f}/100")
            print(f"Raw DTW Score: {results['quality_score_raw']:.2f}/100")
            print(f"Tracking Quality: {tracking_quality:.2%}")
            print(f"Status: {status.upper()}")
            print(f"Threshold Coefficient (t): {results['t']:.3f}")
            print(f"\nFrames: test={test_meta['num_frames']}, template={template_meta['num_frames']}")
            print(f"Outliers: test={results['anomaly_info']['outlier_count_test']}, "
                  f"template={results['anomaly_info']['outlier_count_template']}")
            
            if errors:
                print(f"\nError Segments: {len(errors)} total")
                print(f"  - Motor errors: {len(results['motor_errors'])}")
                print(f"  - Tracking errors: {len(results['tracking_errors'])}")
                print(f"  - Mixed errors: {len(results['mixed_errors'])}")
                
                for i, err in enumerate(errors[:5]):  # Show first 5
                    err_type = err.get('error_type', 'unknown')
                    print(f"  {i+1}. [{err_type.upper()}] Frames {err['start_frame']}-{err['end_frame']}: "
                          f"avg score {err['avg_score']:.1f}")
                if len(errors) > 5:
                    print(f"  ... and {len(errors) - 5} more")
            
            if status == "low_confidence":
                print(f"\n⚠️  WARNING: Low tracking quality detected.")
                print(f"   Score may not accurately reflect motor quality.")
            elif status == "poor_tracking":
                print(f"\n❌ WARNING: Poor tracking quality detected.")
                print(f"   Score should NOT be interpreted as motor quality measure.")
            
            print(f"{'='*60}\n")
    
    else:
        # Standard DTW scoring (legacy)
        if verbose:
            print(f"\nComputing DTW score...")
        
        scorer = FastDTWScorer()
        score, path, score_matrix = scorer.compute_score(
            test_features.values,
            template_features.values
        )
        
        # Analyze errors
        errors = scorer.analyze_errors(score_matrix, path)
        
        analysis = {
            "test_file": str(test_path),
            "template_file": str(template_path),
            "test_frames": test_meta["num_frames"],
            "template_frames": template_meta["num_frames"],
            "test_label": test_meta.get("label_index", -1),
            "quality_score": score,
            "path_length": len(path),
            "num_error_segments": len(errors),
            "errors": errors,
            "warping_path": path,
            "score_matrix": score_matrix,
        }
        
        if verbose:
            print(f"\n{'='*60}")
            print("EVALUATION RESULTS (Standard DTW)")
            print(f"{'='*60}")
            print(f"Quality Score: {score:.2f}/100")
            print(f"Test frames: {test_meta['num_frames']}")
            print(f"Template frames: {template_meta['num_frames']}")
            print(f"Warping path length: {len(path)}")
            if errors:
                print(f"\nError segments detected: {len(errors)}")
                for i, err in enumerate(errors[:5]):
                    print(f"  {i+1}. Frames {err['start_frame']}-{err['end_frame']}: "
                          f"avg score {err['avg_score']:.1f}")
            print(f"{'='*60}\n")
    
    return score, analysis


def evaluate_batch(
    test_dir: str,
    template_path: str,
    output_path: Optional[str] = None,
    pattern: str = "*.json",
    anomaly_aware: bool = False
) -> pd.DataFrame:
    """
    Evaluate multiple test files against a template.
    
    Args:
        test_dir: Directory containing test JSON files
        template_path: Path to template JSON file
        output_path: Optional CSV path to save results
        pattern: Glob pattern for test files
        anomaly_aware: Use QAQA-style anomaly-aware scoring
        
    Returns:
        DataFrame with results for all samples
    """
    print(f"\n{'='*60}")
    print("DTW-DIANA: Batch Evaluation")
    print(f"Mode: {'ANOMALY-AWARE' if anomaly_aware else 'STANDARD DTW'}")
    print(f"{'='*60}")
    
    print(f"\nLoading template: {template_path}")
    template_df, template_meta = load_skeleton_sequence(template_path)
    template_features = extract_features(template_df).values
    
    # Load template keypoints if anomaly-aware
    template_keypoints = None
    if anomaly_aware:
        template_keypoints = load_keypoints_from_json(template_path)
    
    test_dir = Path(test_dir)
    test_files = sorted(test_dir.glob(pattern))
    
    print(f"Found {len(test_files)} test files in {test_dir}")
    
    results = []
    scorer = FastDTWScorer()
    anomaly_scorer = AnomalyAwareDTWScorer() if anomaly_aware else None
    
    for test_file in tqdm(test_files, desc="Evaluating"):
        try:
            test_df, test_meta = load_skeleton_sequence(test_file)
            test_features = extract_features(test_df).values
            
            if anomaly_aware:
                # Anomaly-aware scoring
                test_keypoints = load_keypoints_from_json(str(test_file))
                
                res = anomaly_scorer.compute_score(
                    test_keypoints, template_keypoints,
                    test_features, template_features,
                    verbose=False
                )
                
                results.append({
                    "file": test_file.name,
                    "label_index": test_meta.get("label_index", -1),
                    "quality_score": res["quality_score"],
                    "quality_score_raw": res["quality_score_raw"],
                    "tracking_quality_score": res["tracking_quality_score"],
                    "status": res["status"],
                    "threshold_t": res["t"],
                    "num_frames": test_meta["num_frames"],
                    "num_errors": len(res["errors"]),
                    "num_motor_errors": len(res["motor_errors"]),
                    "num_tracking_errors": len(res["tracking_errors"]),
                    "outliers_test": res["anomaly_info"]["outlier_count_test"],
                })
            else:
                # Standard scoring
                score, path, matrix = scorer.compute_score(test_features, template_features)
                errors = scorer.analyze_errors(matrix, path)
                
                results.append({
                    "file": test_file.name,
                    "label_index": test_meta.get("label_index", -1),
                    "quality_score": score,
                    "num_frames": test_meta["num_frames"],
                    "num_errors": len(errors),
                })
                
        except Exception as e:
            print(f"\nError processing {test_file.name}: {e}")
            result_row = {
                "file": test_file.name,
                "label_index": -1,
                "quality_score": -1,
                "num_frames": 0,
                "num_errors": -1,
                "error_msg": str(e),
            }
            if anomaly_aware:
                result_row.update({
                    "quality_score_raw": -1,
                    "tracking_quality_score": -1,
                    "status": "error",
                    "threshold_t": -1,
                    "num_motor_errors": -1,
                    "num_tracking_errors": -1,
                    "outliers_test": -1,
                })
            results.append(result_row)
    
    df = pd.DataFrame(results)
    
    if output_path:
        df.to_csv(output_path, index=False)
        print(f"\nResults saved to {output_path}")
    
    # Print summary
    print(f"\n{'='*60}")
    print("BATCH EVALUATION SUMMARY")
    print(f"{'='*60}")
    print(f"Total samples: {len(results)}")
    
    valid_df = df[df["quality_score"] >= 0]
    if len(valid_df) > 0:
        print(f"\nQuality Scores:")
        print(f"  Average: {valid_df['quality_score'].mean():.2f}")
        print(f"  Std Dev: {valid_df['quality_score'].std():.2f}")
        print(f"  Min: {valid_df['quality_score'].min():.2f}")
        print(f"  Max: {valid_df['quality_score'].max():.2f}")
        
        if anomaly_aware:
            print(f"\nTracking Quality:")
            print(f"  Average: {valid_df['tracking_quality_score'].mean():.2%}")
            print(f"  Low confidence: {(valid_df['status'] == 'low_confidence').sum()}")
            print(f"  Poor tracking: {(valid_df['status'] == 'poor_tracking').sum()}")
            print(f"\nError Types (total across all samples):")
            print(f"  Motor errors: {valid_df['num_motor_errors'].sum()}")
            print(f"  Tracking errors: {valid_df['num_tracking_errors'].sum()}")
    
    # Score breakdown by label
    if "label_index" in df.columns:
        print("\nScores by Label:")
        for label_idx in sorted(df["label_index"].unique()):
            if label_idx >= 0:
                label_df = df[df["label_index"] == label_idx]
                label_scores = label_df[label_df["quality_score"] >= 0]["quality_score"]
                if len(label_scores) > 0:
                    label_name = ACTION_LABELS.get(label_idx, f"Label {label_idx}")
                    print(f"  {label_name}: {label_scores.mean():.2f} ± {label_scores.std():.2f} (n={len(label_scores)})")
    
    print(f"{'='*60}\n")
    
    return df


def create_template(
    source_path: str,
    output_path: str
) -> None:
    """
    Create a template from a reference action.
    
    Args:
        source_path: Path to source JSON file
        output_path: Path to save template
    """
    print(f"\n{'='*60}")
    print("DTW-DIANA: Create Template")
    print(f"{'='*60}")
    print(f"\nCreating template from: {source_path}")
    
    # Load and process source
    df, meta = load_skeleton_sequence(source_path)
    features = extract_features(df)
    
    # Also save keypoints for anomaly-aware scoring
    keypoints = load_keypoints_from_json(source_path)
    
    # Save template with metadata
    template = {
        "source_file": str(source_path),
        "num_frames": meta["num_frames"],
        "label": meta.get("label", ""),
        "label_index": meta.get("label_index", -1),
        "skeleton_data": df.to_dict(),
        "features": features.to_dict(),
        "feature_columns": list(features.columns),
        "keypoints_shape": list(keypoints.shape),
    }
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(template, f, indent=2, default=str)
    
    print(f"\nTemplate saved to: {output_path}")
    print(f"  Frames: {meta['num_frames']}")
    print(f"  Features: {len(features.columns)}")
    print(f"  Keypoints shape: {keypoints.shape}")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(
        description="DTW-DIANA: Action Quality Assessment (with QAQA-style Anomaly-Aware option)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Standard DTW evaluation
  python main.py evaluate --test sample.json --template template.json
  
  # Anomaly-aware evaluation (QAQA-style)
  python main.py evaluate --test sample.json --template template.json --anomaly-aware
  
  # Batch evaluation with anomaly detection
  python main.py batch --test-dir data/test/ --template template.json --anomaly-aware
  
  # Create template
  python main.py create-template --source reference.json --output templates/action1.json
"""
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Single evaluation
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate a single action")
    eval_parser.add_argument("--test", required=True, help="Path to test JSON file")
    eval_parser.add_argument("--template", required=True, help="Path to template JSON")
    eval_parser.add_argument("--visualize", action="store_true", help="Show visualizations")
    eval_parser.add_argument("--anomaly-aware", action="store_true", 
                            help="Use QAQA-style anomaly-aware scoring")
    eval_parser.add_argument("--output-json", help="Save full analysis to JSON file")
    
    # Batch evaluation
    batch_parser = subparsers.add_parser("batch", help="Evaluate multiple actions")
    batch_parser.add_argument("--test-dir", required=True, help="Directory with test files")
    batch_parser.add_argument("--template", required=True, help="Path to template JSON")
    batch_parser.add_argument("--output", default="results.csv", help="Output CSV path")
    batch_parser.add_argument("--pattern", default="*.json", help="File pattern")
    batch_parser.add_argument("--anomaly-aware", action="store_true",
                             help="Use QAQA-style anomaly-aware scoring")
    
    # Create template
    template_parser = subparsers.add_parser("create-template", help="Create a template")
    template_parser.add_argument("--source", required=True, help="Source JSON file")
    template_parser.add_argument("--output", required=True, help="Output template path")
    
    args = parser.parse_args()
    
    if args.command == "evaluate":
        # Check for default anomaly-aware mode
        anomaly_aware = args.anomaly_aware or ANOMALY_AWARE_SCORING.get("enabled_by_default", False)
        
        score, analysis = evaluate_single(
            args.test, args.template, 
            verbose=True, 
            anomaly_aware=anomaly_aware
        )
        
        # Save analysis to JSON if requested
        if args.output_json:
            # Convert numpy arrays to lists for JSON serialization
            analysis_json = {}
            for k, v in analysis.items():
                if isinstance(v, np.ndarray):
                    analysis_json[k] = v.tolist()
                elif isinstance(v, dict):
                    analysis_json[k] = {
                        kk: vv.tolist() if isinstance(vv, np.ndarray) else vv
                        for kk, vv in v.items()
                    }
                else:
                    analysis_json[k] = v
            
            with open(args.output_json, 'w') as f:
                json.dump(analysis_json, f, indent=2, default=str)
            print(f"Analysis saved to: {args.output_json}")
        
        if args.visualize:
            from utils.visualization import (
                plot_score_matrix, plot_score_over_time,
                plot_anomaly_detection
            )
            
            path = analysis.get("warping_path", [])
            matrix = analysis.get("score_matrix")
            
            if matrix is not None and len(path) > 0:
                plot_score_matrix(matrix, path, title=f"DTW Analysis (Score: {score:.1f})")
                plot_score_over_time(matrix, path, title="Frame-by-Frame Score")
            
            # Plot anomaly detection if available
            if anomaly_aware and "anomaly_info" in analysis:
                plot_anomaly_detection(analysis["anomaly_info"])
    
    elif args.command == "batch":
        anomaly_aware = args.anomaly_aware or ANOMALY_AWARE_SCORING.get("enabled_by_default", False)
        evaluate_batch(
            args.test_dir, args.template, args.output, args.pattern,
            anomaly_aware=anomaly_aware
        )
    
    elif args.command == "create-template":
        create_template(args.source, args.output)
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
