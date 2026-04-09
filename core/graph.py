"""
Body-25 Graph Definition
========================
Skeleton topology for OpenPose Body-25 format.
"""

import numpy as np
from typing import List, Tuple

# Number of joints in Body-25
NUM_JOINTS = 25

# Self-connections
SELF_LINKS = [(i, i) for i in range(NUM_JOINTS)]

# Inward edges: child -> parent (towards center MidHip=8)
INWARD_EDGES = [
    # Head/Face to Neck
    (0, 1),    # Nose -> Neck
    (15, 0),   # LEye -> Nose
    (16, 0),   # REye -> Nose
    (17, 15),  # LEar -> LEye
    (18, 16),  # REar -> REye
    
    # Right Arm
    (4, 3),    # RWrist -> RElbow
    (3, 2),    # RElbow -> RShoulder
    (2, 1),    # RShoulder -> Neck
    
    # Left Arm
    (7, 6),    # LWrist -> LElbow
    (6, 5),    # LElbow -> LShoulder
    (5, 1),    # LShoulder -> Neck
    
    # Trunk
    (1, 8),    # Neck -> MidHip
    
    # Right Leg
    (11, 10),  # RAnkle -> RKnee
    (10, 9),   # RKnee -> RHip
    (9, 8),    # RHip -> MidHip
    
    # Left Leg
    (14, 13),  # LAnkle -> LKnee
    (13, 12),  # LKnee -> LHip
    (12, 8),   # LHip -> MidHip
    
    # Right Foot
    (22, 11),  # RBigToe -> RAnkle
    (23, 22),  # RSmallToe -> RBigToe
    (24, 11),  # RHeel -> RAnkle
    
    # Left Foot
    (19, 14),  # LBigToe -> LAnkle
    (20, 19),  # LSmallToe -> LBigToe
    (21, 14),  # LHeel -> LAnkle
]

# Outward edges (reversed inward)
OUTWARD_EDGES = [(j, i) for (i, j) in INWARD_EDGES]

# All neighbor connections (bidirectional)
NEIGHBOR_EDGES = INWARD_EDGES + OUTWARD_EDGES


class Body25Graph:
    """
    Graph structure for OpenPose Body-25 skeleton.
    
    Produces adjacency matrices for graph-based operations.
    """
    
    # Joint names indexed by position
    JOINT_NAMES = [
        "Nose", "Neck", "RShoulder", "RElbow", "RWrist",
        "LShoulder", "LElbow", "LWrist", "MidHip",
        "RHip", "RKnee", "RAnkle", "LHip", "LKnee", "LAnkle",
        "LEye", "REye", "LEar", "REar",
        "LBigToe", "LSmallToe", "LHeel", "RBigToe", "RSmallToe", "RHeel"
    ]
    
    def __init__(self):
        self.num_nodes = NUM_JOINTS
        self.self_links = SELF_LINKS
        self.inward = INWARD_EDGES
        self.outward = OUTWARD_EDGES
        self.neighbor = NEIGHBOR_EDGES
        self.A = self._get_adjacency_matrix()
    
    def _get_adjacency_matrix(self) -> np.ndarray:
        """
        Generate 3-partition adjacency matrix.
        
        Returns:
            Array of shape (3, 25, 25):
            - A[0]: Identity (self-connections)
            - A[1]: Inward edges
            - A[2]: Outward edges
        """
        A = np.zeros((3, self.num_nodes, self.num_nodes))
        
        # Identity
        for i, j in self.self_links:
            A[0, i, j] = 1
        
        # Inward (normalized)
        for i, j in self.inward:
            A[1, i, j] = 1
        A[1] = self._normalize(A[1])
        
        # Outward (normalized)
        for i, j in self.outward:
            A[2, i, j] = 1
        A[2] = self._normalize(A[2])
        
        return A
    
    def _normalize(self, adj: np.ndarray) -> np.ndarray:
        """Row-normalize adjacency matrix."""
        row_sum = adj.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1
        return adj / row_sum
    
    def get_edge_list(self) -> List[Tuple[int, int]]:
        """Return list of all edges (bidirectional)."""
        return self.neighbor
    
    def get_bone_pairs(self) -> List[Tuple[str, str]]:
        """Return list of bone pairs as joint name tuples."""
        return [
            (self.JOINT_NAMES[i], self.JOINT_NAMES[j])
            for i, j in self.inward
        ]


if __name__ == "__main__":
    graph = Body25Graph()
    print(f"Number of nodes: {graph.num_nodes}")
    print(f"Adjacency matrix shape: {graph.A.shape}")
    print(f"Number of inward edges: {len(graph.inward)}")
    print(f"Number of outward edges: {len(graph.outward)}")
