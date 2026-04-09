"""
Data Loader Module
==================
Functions to load and parse Body-25 skeleton data from JSON files.

Data Format (22ActionRecognitionTool):
{
  "data": [
    {
      "frame_index": 0,
      "skeleton": [
        {"pose": [x0,y0, x1,y1, ..., x24,y24], "score": [s0, s1, ..., s24]}
      ]
    }
  ],
  "label": "action_name",
  "label_index": 0
}
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, List, Optional, Union

import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import BODY25_TO_QAQA, ESSENTIAL_JOINTS, NUM_JOINTS, MAX_FRAMES


def load_body25_json(json_path: Union[str, Path]) -> Dict:
    """
    Load raw Body-25 JSON data from file.
    
    Args:
        json_path: Path to JSON file
        
    Returns:
        Dictionary with 'data', 'label', 'label_index' keys
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def parse_skeleton_frame(frame_data: Dict, person_idx: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Parse a single frame's skeleton data.
    
    Args:
        frame_data: Dict with 'skeleton' key containing list of persons
        person_idx: Which person to extract (default: 0)
        
    Returns:
        Tuple of (coordinates, scores)
        - coordinates: (25, 2) array of [x, y] positions
        - scores: (25,) array of confidence scores
    """
    if not frame_data.get("skeleton") or len(frame_data["skeleton"]) <= person_idx:
        return np.zeros((NUM_JOINTS, 2)), np.zeros(NUM_JOINTS)
    
    skeleton = frame_data["skeleton"][person_idx]
    pose = skeleton.get("pose", [0] * (NUM_JOINTS * 2))
    score = skeleton.get("score", [0] * NUM_JOINTS)
    
    # Reshape pose from flat [x0,y0,x1,y1,...] to (25, 2)
    coordinates = np.array(pose).reshape(-1, 2)
    scores = np.array(score)
    
    return coordinates, scores


def load_skeleton_sequence(
    json_path: Union[str, Path],
    normalize: bool = True,
    center_joint: str = "Neck",
    resolution: Tuple[int, int] = (1920, 1080)
) -> Tuple[pd.DataFrame, Dict]:
    """
    Load and parse a complete skeleton sequence from JSON.
    
    Args:
        json_path: Path to JSON file
        normalize: Whether to normalize coordinates (0-1 range, centered)
        center_joint: Joint to use as center for normalization
        resolution: Original video resolution for normalization
        
    Returns:
        Tuple of (DataFrame, metadata)
        - DataFrame: rows=frames, columns=joint names, values=[x,y,score]
        - metadata: dict with label info
    """
    data = load_body25_json(json_path)
    
    frames_data = data.get("data", [])
    num_frames = len(frames_data)
    
    # Initialize storage for essential joints only
    skeleton_data = {joint: [] for joint in ESSENTIAL_JOINTS}
    
    center_idx = BODY25_TO_QAQA.get(center_joint, 1)  # Default to Neck
    
    for frame in frames_data:
        coords, scores = parse_skeleton_frame(frame)
        
        if normalize:
            # Normalize to 0-1 range
            coords[:, 0] = coords[:, 0] / resolution[0]
            coords[:, 1] = coords[:, 1] / resolution[1]
            
            # Center on reference joint
            center_x = coords[center_idx, 0]
            center_y = coords[center_idx, 1]
            coords[:, 0] = coords[:, 0] - center_x
            coords[:, 1] = coords[:, 1] - center_y
        
        # Extract essential joints
        for joint_name, joint_idx in BODY25_TO_QAQA.items():
            x, y = coords[joint_idx]
            s = scores[joint_idx] if joint_idx < len(scores) else 0
            # Store as [x, y, score] for compatibility with QAQA
            skeleton_data[joint_name].append([x, y, s])
    
    df = pd.DataFrame(skeleton_data)
    
    metadata = {
        "label": data.get("label", ""),
        "label_index": data.get("label_index", -1),
        "num_frames": num_frames,
        "source_path": str(json_path),
    }
    
    return df, metadata


def load_multiple_samples(
    data_dir: Union[str, Path],
    pattern: str = "*.json",
    max_samples: Optional[int] = None
) -> List[Tuple[pd.DataFrame, Dict]]:
    """
    Load multiple skeleton sequences from a directory.
    
    Args:
        data_dir: Directory containing JSON files
        pattern: Glob pattern to match files
        max_samples: Maximum number of samples to load (None = all)
        
    Returns:
        List of (DataFrame, metadata) tuples
    """
    from tqdm import tqdm
    
    data_dir = Path(data_dir)
    files = sorted(data_dir.glob(pattern))
    
    if max_samples:
        files = files[:max_samples]
    
    samples = []
    for json_file in tqdm(files, desc="Loading samples"):
        try:
            df, meta = load_skeleton_sequence(json_file)
            samples.append((df, meta))
        except Exception as e:
            print(f"Error loading {json_file}: {e}")
    
    return samples


def skeleton_df_to_numpy(df: pd.DataFrame) -> np.ndarray:
    """
    Convert skeleton DataFrame to numpy array for DTW.
    
    Args:
        df: DataFrame with joint columns, each cell is [x, y, score]
        
    Returns:
        Array of shape (num_frames, num_joints * 3)
    """
    num_frames = len(df)
    num_joints = len(df.columns)
    
    result = np.zeros((num_frames, num_joints * 3))
    
    for frame_idx in range(num_frames):
        for joint_idx, joint_name in enumerate(df.columns):
            values = df.iloc[frame_idx][joint_name]
            if isinstance(values, list) and len(values) >= 2:
                result[frame_idx, joint_idx * 3] = values[0]      # x
                result[frame_idx, joint_idx * 3 + 1] = values[1]  # y
                result[frame_idx, joint_idx * 3 + 2] = values[2] if len(values) > 2 else 0  # score
    
    return result


if __name__ == "__main__":
    # Test loading
    import sys
    if len(sys.argv) > 1:
        json_path = sys.argv[1]
        df, meta = load_skeleton_sequence(json_path)
        print(f"Loaded {meta['num_frames']} frames")
        print(f"Label: {meta['label']} (index: {meta['label_index']})")
        print(f"Columns: {list(df.columns)}")
        print(f"Sample frame:\n{df.iloc[0]}")
