"""
Kinematic Feature Extraction
=============================
Extracts kinematic features from 2D skeleton sequences for action quality assessment.

Features:
1. Joint angles (11 angles based on QAQA methodology)
2. Limb block centers (4 blocks: RArm, LArm, RLeg, LLeg)
3. Limb-vs-spine angles (4 angles)

Preprocessing:
- Thorax proxy computation
- Body-centered normalization (subtract MidHip)
- Scale normalization (divide by shoulder width or trunk length)
"""

import numpy as np
from typing import Tuple, Dict, List, Optional
from pathlib import Path
import sys

# Add project root
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ============================================================================
# Joint Index Mapping (Body-25 format)
# ============================================================================
JOINT_INDICES = {
    "Nose": 0,
    "Neck": 1,
    "RShoulder": 2,
    "RElbow": 3,
    "RWrist": 4,
    "LShoulder": 5,
    "LElbow": 6,
    "LWrist": 7,
    "MidHip": 8,
    "RHip": 9,
    "RKnee": 10,
    "RAnkle": 11,
    "LHip": 12,
    "LKnee": 13,
    "LAnkle": 14,
    "REye": 15,
    "LEye": 16,
    "REar": 17,
    "LEar": 18,
    "LBigToe": 19,
    "LSmallToe": 20,
    "LHeel": 21,
    "RBigToe": 22,
    "RSmallToe": 23,
    "RHeel": 24,
}

# Limb block definitions (joint indices per block)
LIMB_BLOCKS = {
    "RArm": ["RShoulder", "RElbow", "RWrist"],
    "LArm": ["LShoulder", "LElbow", "LWrist"],
    "RLeg": ["RHip", "RKnee", "RAnkle"],
    "LLeg": ["LHip", "LKnee", "LAnkle"],
}

# ============================================================================
# Preprocessing Functions
# ============================================================================

def compute_thorax_proxy(joints: np.ndarray, method: str = "shoulders") -> np.ndarray:
    """
    Compute thorax proxy point.
    
    Args:
        joints: (J, 2) array of joint positions for one frame
        method: "shoulders" (default) or "neck_hip"
        
    Returns:
        (2,) thorax position
        
    Justification for default "shoulders":
        - More stable than neck-hip midpoint because shoulders move less
        - Better represents upper body center
        - Less affected by occlusions (hip can be occluded in seated poses)
    """
    if method == "shoulders":
        # Thorax = 0.5 * (LShoulder + RShoulder)
        lshoulder = joints[JOINT_INDICES["LShoulder"]]
        rshoulder = joints[JOINT_INDICES["RShoulder"]]
        return 0.5 * (lshoulder + rshoulder)
    elif method == "neck_hip":
        # Thorax = 0.5 * (Neck + MidHip)
        neck = joints[JOINT_INDICES["Neck"]]
        midhip = joints[JOINT_INDICES["MidHip"]]
        return 0.5 * (neck + midhip)
    else:
        raise ValueError(f"Unknown thorax method: {method}")


def body_center_normalize(joints: np.ndarray) -> np.ndarray:
    """
    Center skeleton by subtracting MidHip position.
    
    Args:
        joints: (J, 2) array of joint positions
        
    Returns:
        (J, 2) centered joints
    """
    midhip = joints[JOINT_INDICES["MidHip"]]
    return joints - midhip


def scale_normalize(joints: np.ndarray, method: str = "shoulder_width") -> Tuple[np.ndarray, float]:
    """
    Normalize skeleton by a scale factor.
    
    Args:
        joints: (J, 2) array of joint positions
        method: "shoulder_width" or "trunk_length"
        
    Returns:
        Tuple of (normalized joints, scale factor)
    """
    MIN_SCALE = 1e-6  # Prevent division by zero
    
    if method == "shoulder_width":
        lshoulder = joints[JOINT_INDICES["LShoulder"]]
        rshoulder = joints[JOINT_INDICES["RShoulder"]]
        scale = np.linalg.norm(lshoulder - rshoulder)
    elif method == "trunk_length":
        neck = joints[JOINT_INDICES["Neck"]]
        midhip = joints[JOINT_INDICES["MidHip"]]
        scale = np.linalg.norm(neck - midhip)
    else:
        raise ValueError(f"Unknown scale method: {method}")
    
    # Handle degenerate cases
    if scale < MIN_SCALE:
        scale = MIN_SCALE
        
    return joints / scale, scale


def preprocess_sequence(
    skeleton_seq: np.ndarray,
    thorax_method: str = "shoulders",
    scale_method: str = "shoulder_width"
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Full preprocessing pipeline for a skeleton sequence.
    
    Args:
        skeleton_seq: (T, J, 2) array of skeleton sequence
        thorax_method: Method for thorax proxy
        scale_method: Method for scale normalization
        
    Returns:
        Tuple of (preprocessed_seq, thorax_positions, stats_dict)
    """
    T, J, _ = skeleton_seq.shape
    preprocessed = np.zeros_like(skeleton_seq)
    thorax_positions = np.zeros((T, 2))
    scales = np.zeros(T)
    invalid_frames = 0
    
    for t in range(T):
        joints = skeleton_seq[t].copy()
        
        # Check for invalid frame (all zeros)
        if np.allclose(joints, 0):
            invalid_frames += 1
            preprocessed[t] = joints
            continue
        
        # Compute thorax
        thorax_positions[t] = compute_thorax_proxy(joints, thorax_method)
        
        # Body center
        joints = body_center_normalize(joints)
        
        # Scale normalize
        joints, scale = scale_normalize(joints, scale_method)
        scales[t] = scale
        
        preprocessed[t] = joints
    
    stats = {
        "thorax_method": thorax_method,
        "scale_method": scale_method,
        "invalid_frames": invalid_frames,
        "invalid_pct": 100 * invalid_frames / T,
        "mean_scale": np.mean(scales[scales > 0]) if np.any(scales > 0) else 0,
    }
    
    print(f"[Preprocessing] Thorax: {thorax_method}, Scale: {scale_method}")
    print(f"[Preprocessing] Invalid frames: {invalid_frames}/{T} ({stats['invalid_pct']:.1f}%)")
    
    return preprocessed, thorax_positions, stats


# ============================================================================
# Feature A: Joint Angle Features
# ============================================================================

def compute_angle(p_a: np.ndarray, p_b: np.ndarray, p_c: np.ndarray) -> float:
    """
    Compute angle at point B formed by vectors BA and BC.
    
    Args:
        p_a, p_b, p_c: 2D points (vertex is p_b)
        
    Returns:
        Angle in radians
    """
    vec_ba = p_a - p_b
    vec_bc = p_c - p_b
    
    norm_ba = np.linalg.norm(vec_ba)
    norm_bc = np.linalg.norm(vec_bc)
    
    if norm_ba < 1e-8 or norm_bc < 1e-8:
        return np.nan
    
    cos_angle = np.dot(vec_ba, vec_bc) / (norm_ba * norm_bc)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return np.arccos(cos_angle)


# Angle definitions based on QAQA methodology
# Format: (Angle_ID, Point_A_name, Point_B_name (vertex), Point_C_name)
# Adapted from user's image with Body-25 indices
ANGLE_DEFINITIONS = [
    ("I", "Thorax", "Neck", "RShoulder"),      # Thorax-Neck-RShoulder
    ("II", "Thorax", "MidHip", "RShoulder"),   # Thorax-Hip-RShoulder
    ("III", "RShoulder", "Thorax", "RElbow"),  # RShoulder-Thorax-RElbow (arm angle)
    ("IV", "RElbow", "RShoulder", "RWrist"),   # RElbow-RShoulder-RWrist (elbow)
    ("V", "LShoulder", "Thorax", "LElbow"),    # LShoulder-Thorax-LElbow
    ("VI", "LElbow", "LShoulder", "LWrist"),   # LElbow-LShoulder-LWrist
    ("VII", "MidHip", "Thorax", "RHip"),       # Hip-Thorax-RHip
    ("VIII", "RHip", "MidHip", "RKnee"),       # RHip-Hip-RKnee
    ("IX", "RKnee", "RHip", "RAnkle"),         # RKnee-RHip-RAnkle (knee angle)
    ("X", "LHip", "MidHip", "LKnee"),          # LHip-Hip-LKnee
    ("XI", "LKnee", "LHip", "LAnkle"),         # LKnee-LHip-LAnkle
]

ANGLE_NAMES = [a[0] for a in ANGLE_DEFINITIONS]


def joint_angle_features(
    skeleton_seq: np.ndarray,
    thorax_positions: np.ndarray
) -> Tuple[np.ndarray, List[str]]:
    """
    Compute joint angle features for each frame.
    
    Args:
        skeleton_seq: (T, J, 2) preprocessed skeleton sequence
        thorax_positions: (T, 2) thorax positions (not normalized)
        
    Returns:
        Tuple of (angles array (T, 11), angle names list)
    """
    T = skeleton_seq.shape[0]
    num_angles = len(ANGLE_DEFINITIONS)
    angles = np.zeros((T, num_angles))
    
    for t in range(T):
        joints = skeleton_seq[t]
        thorax = thorax_positions[t]
        
        for i, (name, a_name, b_name, c_name) in enumerate(ANGLE_DEFINITIONS):
            # Get points, handling "Thorax" as special case
            if a_name == "Thorax":
                p_a = thorax
            else:
                p_a = joints[JOINT_INDICES[a_name]]
                
            if b_name == "Thorax":
                p_b = thorax
            else:
                p_b = joints[JOINT_INDICES[b_name]]
                
            if c_name == "Thorax":
                p_c = thorax
            else:
                p_c = joints[JOINT_INDICES[c_name]]
            
            angles[t, i] = compute_angle(p_a, p_b, p_c)
    
    return angles, ANGLE_NAMES


# ============================================================================
# Feature B: Limb Block Centers
# ============================================================================

def limb_block_centers(skeleton_seq: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    """
    Compute geometric center of each limb block per frame.
    
    Args:
        skeleton_seq: (T, J, 2) preprocessed skeleton sequence
        
    Returns:
        Tuple of (centers array (T, 4, 2), block names list)
    """
    T = skeleton_seq.shape[0]
    block_names = list(LIMB_BLOCKS.keys())
    centers = np.zeros((T, 4, 2))
    
    for t in range(T):
        joints = skeleton_seq[t]
        
        for b_idx, (block_name, joint_names) in enumerate(LIMB_BLOCKS.items()):
            joint_positions = np.array([
                joints[JOINT_INDICES[j]] for j in joint_names
            ])
            centers[t, b_idx] = np.mean(joint_positions, axis=0)
    
    return centers, block_names


# ============================================================================
# Feature C: Limb vs Spine Angles
# ============================================================================

def limb_vs_spine_angles(
    skeleton_seq: np.ndarray,
    block_centers: np.ndarray,
    thorax_positions: np.ndarray
) -> Tuple[np.ndarray, List[str]]:
    """
    Compute angle between spine vector and each limb block.
    
    Spine vector: MidHip → Neck (more stable than MidHip → Thorax)
    Limb vector: Neck → block_center
    
    Args:
        skeleton_seq: (T, J, 2) preprocessed skeleton sequence
        block_centers: (T, 4, 2) from limb_block_centers()
        thorax_positions: (T, 2) thorax positions
        
    Returns:
        Tuple of (angles array (T, 4), block names list)
    """
    T = skeleton_seq.shape[0]
    block_names = list(LIMB_BLOCKS.keys())
    angles = np.zeros((T, 4))
    
    for t in range(T):
        joints = skeleton_seq[t]
        midhip = joints[JOINT_INDICES["MidHip"]]
        neck = joints[JOINT_INDICES["Neck"]]
        
        # Spine vector (MidHip → Neck)
        spine_vec = neck - midhip
        spine_norm = np.linalg.norm(spine_vec)
        
        if spine_norm < 1e-8:
            angles[t, :] = np.nan
            continue
        
        spine_vec_normalized = spine_vec / spine_norm
        
        for b_idx in range(4):
            block_center = block_centers[t, b_idx]
            
            # Limb vector (Neck → block_center)
            limb_vec = block_center - neck
            limb_norm = np.linalg.norm(limb_vec)
            
            if limb_norm < 1e-8:
                angles[t, b_idx] = np.nan
                continue
            
            limb_vec_normalized = limb_vec / limb_norm
            
            # Angle between spine and limb vectors
            cos_angle = np.dot(spine_vec_normalized, limb_vec_normalized)
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            angles[t, b_idx] = np.arccos(cos_angle)
    
    return angles, block_names


# ============================================================================
# Main Extraction Function
# ============================================================================

def extract_kinematic_features(
    skeleton_seq: np.ndarray,
    thorax_method: str = "shoulders",
    scale_method: str = "shoulder_width"
) -> Dict:
    """
    Extract all kinematic features from a skeleton sequence.
    
    Args:
        skeleton_seq: (T, J, 2) raw skeleton sequence
        thorax_method: "shoulders" or "neck_hip"
        scale_method: "shoulder_width" or "trunk_length"
        
    Returns:
        Dictionary with all features and metadata
    """
    # Preprocess
    preprocessed, thorax_pos, stats = preprocess_sequence(
        skeleton_seq, thorax_method, scale_method
    )
    
    # Extract features
    joint_angles, angle_names = joint_angle_features(preprocessed, thorax_pos)
    block_centers, block_names = limb_block_centers(preprocessed)
    spine_angles, _ = limb_vs_spine_angles(preprocessed, block_centers, thorax_pos)
    
    return {
        "preprocessed": preprocessed,
        "thorax_positions": thorax_pos,
        "joint_angles": joint_angles,
        "angle_names": angle_names,
        "block_centers": block_centers,
        "block_names": block_names,
        "spine_angles": spine_angles,
        "stats": stats,
    }


if __name__ == "__main__":
    # Test with synthetic data
    np.random.seed(42)
    T, J = 100, 25
    fake_skeleton = np.random.randn(T, J, 2) * 100 + 500
    
    features = extract_kinematic_features(fake_skeleton)
    
    print("\n=== Feature Extraction Test ===")
    print(f"Joint angles shape: {features['joint_angles'].shape}")
    print(f"Angle names: {features['angle_names']}")
    print(f"Block centers shape: {features['block_centers'].shape}")
    print(f"Block names: {features['block_names']}")
    print(f"Spine angles shape: {features['spine_angles'].shape}")
