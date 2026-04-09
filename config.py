"""
DTW-DIANA Configuration
=======================
Central configuration for the DTW-based action quality assessment system.
"""

from pathlib import Path

# ============================================================================
# Paths
# ============================================================================
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
TEMPLATES_DIR = BASE_DIR / "templates"

# Path to 22ActionRecognitionTool data
ACTION_RECOGNITION_DATA = DATA_DIR

# ============================================================================
# Body-25 Skeleton Configuration
# ============================================================================
NUM_JOINTS = 25
MAX_FRAMES = 300

# Body-25 joint names
BODY25_JOINTS = [
    "Nose", "Neck", "RShoulder", "RElbow", "RWrist",
    "LShoulder", "LElbow", "LWrist", "MidHip",
    "RHip", "RKnee", "RAnkle", "LHip", "LKnee", "LAnkle",
    "LEye", "REye", "LEar", "REar",
    "LBigToe", "LSmallToe", "LHeel", "RBigToe", "RSmallToe", "RHeel"
]

# Mapping Body-25 indices to QAQA joint names (15 essential joints)
BODY25_TO_QAQA = {
    'Nose': 0,
    'Neck': 1,
    'RShoulder': 2,
    'RElbow': 3,
    'RWrist': 4,
    'LShoulder': 5,
    'LElbow': 6,
    'LWrist': 7,
    'MidHip': 8,
    'RHip': 9,
    'RKnee': 10,
    'RAnkle': 11,
    'LHip': 12,
    'LKnee': 13,
    'LAnkle': 14,
}

# Essential joint names for feature extraction
ESSENTIAL_JOINTS = list(BODY25_TO_QAQA.keys())

# ============================================================================
# DTW Algorithm Configuration
# ============================================================================
DTW_CONFIG = {
    "radius": 2,           # Window radius for FastDTW
    "tolerance": 0.2,      # Tolerance threshold for scoring (QAQA default)
    "tolerance_short": 0.1, # Tolerance for short sequences (<150 frames)
    "short_sequence_threshold": 150,
    "max_deviation_factor": 0.8,  # Maximum allowed deviation factor
}

# ============================================================================
# Scoring Configuration  
# ============================================================================
SCORING_CONFIG = {
    "perfect_score": 100.0,
    "error_threshold": 60.0,  # Score below which a frame is flagged as problematic
    "min_consecutive_errors": 4,  # Minimum consecutive error frames to report
}

# ============================================================================
# Visualization Configuration
# ============================================================================
VIZ_CONFIG = {
    "frame_rate": 30,
    "image_resolution": (1920, 1080),
    "skeleton_color": (0, 255, 0),
    "error_color": (255, 0, 0),
}

# ============================================================================
# Action Categories (from 22ActionRecognitionTool)
# ============================================================================
ACTION_LABELS = {
    0: "Score A (Best)",
    1: "Score B",
    2: "Score C", 
    3: "Score D (Weakest)",
}

AGE_GROUPS = ["A", "B", "C"]
ACTION_TYPES = [1, 2, 3, 4]  # GMS action types

# ============================================================================
# Anomaly Detection Configuration (QAQA-style)
# ============================================================================
ANOMALY_CONFIG = {
    # Acceleration computation
    "acceleration_step": 2,     # Frame step for acceleration computation
    "fps": 30,                  # Frames per second of the video
    "aggregation_method": "mean",  # How to aggregate joint accelerations: "mean", "max", "median"
    
    # DBSCAN parameters
    "dbscan_k": 4,              # k for k-distance curve (elbow method)
    "dbscan_min_samples": 5,    # Minimum samples for DBSCAN core point
    "dbscan_default_eps": 0.5,  # Default epsilon if auto-selection fails
    
    # Tracking quality thresholds
    "tracking_quality_threshold": 0.5,  # Below this, mark as "low_confidence"
    "poor_tracking_threshold": 0.3,     # Below this, mark as "poor_tracking"
    
    # Anomaly-aware scoring weights
    "outlier_frame_weight": 0.5,  # Weight for frames detected as outliers
    "invalid_frame_weight": 0.0,  # Weight for invalid frames (all zeros)
    
    # Threshold coefficient (t) bounds
    "t_min": 1.0,   # Minimum threshold coefficient
    "t_max": 3.0,   # Maximum threshold coefficient
}

# ============================================================================
# Anomaly-Aware Scoring Configuration
# ============================================================================
ANOMALY_AWARE_SCORING = {
    # Whether to enable anomaly-aware mode by default
    "enabled_by_default": True,
    
    # How to apply threshold coefficient to scoring
    # "tolerance": adjust tolerance based on t
    # "penalty": apply penalty factor based on tracking quality
    # "hybrid": combination of both
    "mode": "tolerance",
    
    # Score interpretation based on status
    "interpret_low_confidence": True,  # If False, treat low_confidence scores as valid
    "min_valid_frames_pct": 0.5,       # Minimum valid frames to produce a score
}