"""
Feature Extractor Module
========================
Extracts biomechanical features from skeleton sequences for DTW comparison.

Features extracted (adapted from QAQA):
1. Joint angles (14 angles covering all major joints)
2. Body orientation (upper/lower body direction)
3. Limb angles (aggregate angle of complete limbs)
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Optional
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import ESSENTIAL_JOINTS


def dot_product_angle(v1: np.ndarray, v2: np.ndarray) -> float:
    """
    Calculate angle between two vectors using dot product.
    
    Args:
        v1, v2: 2D or 3D vectors
        
    Returns:
        Angle in radians
    """
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    dot = np.dot(v1, v2)
    cos_angle = np.clip(dot / (norm1 * norm2), -1.0, 1.0)
    return np.arccos(cos_angle)


def get_joint_coords(frame_data: pd.Series, joint_name: str) -> np.ndarray:
    """
    Extract x, y coordinates for a joint from frame data.
    
    Args:
        frame_data: Series with joint data
        joint_name: Name of joint to extract
        
    Returns:
        Array [x, y] or [x, y, z]
    """
    data = frame_data.get(joint_name, [0, 0, 0])
    if isinstance(data, (list, np.ndarray)):
        return np.array(data[:2])  # Just x, y
    return np.array([0, 0])


def calculate_angle(frame: pd.Series, vertex: str, point_a: str, point_c: str) -> float:
    """
    Calculate angle at vertex formed by points A-vertex-C.
    
    Args:
        frame: DataFrame row with joint coordinates
        vertex: Central joint (angle vertex)
        point_a: First point
        point_c: Second point
        
    Returns:
        Angle in radians
    """
    v_b = get_joint_coords(frame, vertex)
    v_a = get_joint_coords(frame, point_a)
    v_c = get_joint_coords(frame, point_c)
    
    vec_ba = v_a - v_b
    vec_bc = v_c - v_b
    
    return dot_product_angle(vec_ba, vec_bc)


def calculate_limb_angle(frame: pd.Series, joints: List[str], reference: str = "MidHip") -> float:
    """
    Calculate aggregate angle of a limb relative to reference.
    
    Args:
        frame: DataFrame row with joint coordinates
        joints: List of joints forming the limb
        reference: Reference joint (spine direction)
        
    Returns:
        Angle in radians
    """
    ref_point = get_joint_coords(frame, reference)
    
    # Calculate centroid of limb joints
    joint_coords = np.array([get_joint_coords(frame, j) for j in joints])
    centroid = np.mean(joint_coords, axis=0)
    
    return dot_product_angle(centroid, ref_point)


class FeatureExtractor:
    """
    Extracts biomechanical features from skeleton sequences.
    """
    
    # Angle definitions: (vertex, point_a, point_c)
    ANGLE_DEFINITIONS = {
        "angle_neck_rshoulder": ("Neck", "Nose", "RShoulder"),
        "angle_trunk_rshoulder": ("Neck", "MidHip", "RShoulder"),
        "angle_rshoulder": ("RShoulder", "Neck", "RElbow"),
        "angle_relbow": ("RElbow", "RShoulder", "RWrist"),
        "angle_lshoulder": ("LShoulder", "Neck", "LElbow"),
        "angle_lelbow": ("LElbow", "LShoulder", "LWrist"),
        "angle_trunk_rhip": ("MidHip", "Neck", "RHip"),
        "angle_rhip": ("RHip", "MidHip", "RKnee"),
        "angle_rknee": ("RKnee", "RHip", "RAnkle"),
        "angle_lhip": ("LHip", "MidHip", "LKnee"),
        "angle_lknee": ("LKnee", "LHip", "LAnkle"),
    }
    
    # Limb definitions for aggregate angles
    LIMB_DEFINITIONS = {
        "limb_rarm": ["Neck", "RShoulder", "RElbow", "RWrist"],
        "limb_larm": ["Neck", "LShoulder", "LElbow", "LWrist"],
        "limb_rleg": ["MidHip", "RHip", "RKnee", "RAnkle"],
        "limb_lleg": ["MidHip", "LHip", "LKnee", "LAnkle"],
    }
    
    def __init__(self):
        self.feature_names = list(self.ANGLE_DEFINITIONS.keys()) + \
                            list(self.LIMB_DEFINITIONS.keys()) + \
                            ["orient_upper", "orient_lower"]
    
    def extract_frame_features(self, frame: pd.Series) -> np.ndarray:
        """
        Extract all features for a single frame.
        
        Args:
            frame: Series with joint coordinates
            
        Returns:
            1D array of feature values
        """
        features = []
        
        # Joint angles
        for angle_name, (vertex, pa, pc) in self.ANGLE_DEFINITIONS.items():
            try:
                angle = calculate_angle(frame, vertex, pa, pc)
            except:
                angle = 0.0
            features.append(angle)
        
        # Limb angles
        for limb_name, joints in self.LIMB_DEFINITIONS.items():
            try:
                angle = calculate_limb_angle(frame, joints)
            except:
                angle = 0.0
            features.append(angle)
        
        # Body orientation
        orient_upper = self._calculate_body_orientation(frame, "upper")
        orient_lower = self._calculate_body_orientation(frame, "lower")
        features.extend([orient_upper, orient_lower])
        
        return np.array(features)
    
    def _calculate_body_orientation(self, frame: pd.Series, part: str) -> float:
        """
        Calculate body orientation (upper or lower body).
        
        Args:
            frame: Series with joint coordinates
            part: "upper" or "lower"
            
        Returns:
            Orientation angle in radians
        """
        if part == "upper":
            left = get_joint_coords(frame, "LShoulder")
            right = get_joint_coords(frame, "RShoulder")
        else:
            left = get_joint_coords(frame, "LHip")
            right = get_joint_coords(frame, "RHip")
        
        # Determine facing direction
        if left[0] - right[0] > 0:
            return 1.5 * np.pi
        else:
            return 0.5 * np.pi
    
    def extract_sequence_features(self, skeleton_df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract features for an entire skeleton sequence.
        
        Args:
            skeleton_df: DataFrame with frames as rows, joints as columns
            
        Returns:
            DataFrame with frames as rows, features as columns
        """
        features_list = []
        
        for idx in range(len(skeleton_df)):
            frame = skeleton_df.iloc[idx]
            features = self.extract_frame_features(frame)
            features_list.append(features)
        
        return pd.DataFrame(features_list, columns=self.feature_names)


def extract_features(skeleton_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convenience function to extract features from skeleton DataFrame.
    
    Args:
        skeleton_df: DataFrame from data_loader
        
    Returns:
        Feature DataFrame
    """
    extractor = FeatureExtractor()
    return extractor.extract_sequence_features(skeleton_df)


if __name__ == "__main__":
    # Test feature extraction
    from data_loader import load_skeleton_sequence
    import sys
    
    if len(sys.argv) > 1:
        json_path = sys.argv[1]
        skeleton_df, meta = load_skeleton_sequence(json_path)
        features_df = extract_features(skeleton_df)
        
        print(f"Skeleton shape: {skeleton_df.shape}")
        print(f"Features shape: {features_df.shape}")
        print(f"Feature columns: {list(features_df.columns)}")
        print(f"\nSample features:\n{features_df.iloc[0]}")
