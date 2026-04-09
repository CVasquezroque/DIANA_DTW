"""
Combined Kinematic Visualization
================================
Generates a single MP4 video showing:
- LEFT (1/5): Skeleton animation with colored segments
- RIGHT (4/5): Kinematic feature curves with moving cursor

This provides synchronized visualization of movement and features.
"""

import sys
import tkinter as tk
from tkinter import filedialog
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec
import numpy as np
from pathlib import Path

# Add project root
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.data_loader import load_body25_json, parse_skeleton_frame
from core.kinematic_features import extract_kinematic_features, ANGLE_NAMES, LIMB_BLOCKS
from config import BODY25_JOINTS

# ============================================================================
# Skeleton Visualization (adapted from visualize_colored_action.py)
# ============================================================================

SEGMENTS = {
    "Head": {
        "connections": [("Nose", "Neck")],
        "color": "yellow"
    },
    "Trunk": {
        "connections": [("Neck", "MidHip"), ("Neck", "RShoulder"), ("Neck", "LShoulder"), ("MidHip", "RHip"), ("MidHip", "LHip")],
        "color": "purple"
    },
    "RArm": {
        "connections": [("RShoulder", "RElbow"), ("RElbow", "RWrist")],
        "color": "red"
    },
    "LArm": {
        "connections": [("LShoulder", "LElbow"), ("LElbow", "LWrist")],
        "color": "blue"
    },
    "RLeg": {
        "connections": [("RHip", "RKnee"), ("RKnee", "RAnkle")],
        "color": "orange"
    },
    "LLeg": {
        "connections": [("LHip", "LKnee"), ("LKnee", "LAnkle")],
        "color": "cyan"
    }
}

def get_joint_index(name):
    try:
        return BODY25_JOINTS.index(name)
    except ValueError:
        return -1


def load_skeleton_sequence_raw(json_path: str):
    """Load raw skeleton sequence from JSON."""
    raw_data = load_body25_json(json_path)
    frames_data = raw_data.get("data", [])
    
    if not frames_data:
        raise ValueError("No frame data found in JSON")
    
    T = len(frames_data)
    skeleton_seq = np.zeros((T, 25, 2))
    
    for t, frame_info in enumerate(frames_data):
        coords, _ = parse_skeleton_frame(frame_info)
        skeleton_seq[t] = coords
    
    return skeleton_seq


def create_combined_visualization(json_path: str, output_path: str, fps: int = 30):
    """
    Create combined visualization video.
    
    Layout:
    - Left 1/5: Skeleton animation
    - Right 4/5: Feature graphs (3 rows: angles, centers, spine angles)
    """
    print(f"Loading: {json_path}")
    
    # Load skeleton data
    skeleton_seq = load_skeleton_sequence_raw(json_path)
    T, J, _ = skeleton_seq.shape
    print(f"Loaded {T} frames, {J} joints")
    
    # Extract kinematic features
    print("Extracting kinematic features...")
    features = extract_kinematic_features(skeleton_seq)
    joint_angles = features['joint_angles']
    block_centers = features['block_centers']
    spine_angles = features['spine_angles']
    angle_names = features['angle_names']
    block_names = features['block_names']
    
    # Prepare skeleton frames for visualization (invert Y)
    skeleton_viz = skeleton_seq.copy()
    skeleton_viz[:, :, 1] = -skeleton_viz[:, :, 1]
    
    # ========================================================================
    # Setup Figure Layout
    # ========================================================================
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(20, 10))
    fig.patch.set_facecolor('black')
    
    # GridSpec: 1 column for skeleton (width 1), 4 columns for graphs (width 4)
    gs = GridSpec(3, 5, figure=fig, width_ratios=[1, 1, 1, 1, 1])
    
    # Skeleton axes (spans all 3 rows, first column)
    ax_skeleton = fig.add_subplot(gs[:, 0])
    ax_skeleton.set_facecolor('black')
    ax_skeleton.axis('off')
    ax_skeleton.set_title('Skeleton', color='white', fontsize=12)
    
    # Determine skeleton bounds
    all_x = skeleton_viz[:, :, 0].flatten()
    all_y = skeleton_viz[:, :, 1].flatten()
    valid_mask = (all_x != 0) | (all_y != 0)
    if valid_mask.any():
        min_x, max_x = all_x[valid_mask].min(), all_x[valid_mask].max()
        min_y, max_y = all_y[valid_mask].min(), all_y[valid_mask].max()
        pad = 50
        ax_skeleton.set_xlim(min_x - pad, max_x + pad)
        ax_skeleton.set_ylim(min_y - pad, max_y + pad)
    
    # Initialize skeleton drawing elements
    skeleton_lines = {}
    for group, info in SEGMENTS.items():
        skeleton_lines[group] = []
        for _ in info["connections"]:
            line = Line2D([], [], color=info["color"], linewidth=3, alpha=0.9)
            ax_skeleton.add_line(line)
            skeleton_lines[group].append(line)
    skeleton_scatter = ax_skeleton.scatter([], [], c='white', s=30, zorder=10)
    
    # ========================================================================
    # Feature Graphs Setup
    # ========================================================================
    time_axis = np.arange(T)
    graph_cursors = []
    
    # Row 0: Joint angles (4 columns, select key angles)
    key_angle_indices = [0, 3, 5, 8]  # I, IV, VI, IX
    angles_axes = []
    for col_idx, angle_idx in enumerate(key_angle_indices):
        ax = fig.add_subplot(gs[0, 1 + col_idx])
        ax.set_facecolor('black')
        
        angles_deg = np.degrees(joint_angles[:, angle_idx])
        ax.plot(time_axis, angles_deg, color='cyan', linewidth=1)
        ax.set_title(f'Angle {angle_names[angle_idx]}', color='white', fontsize=9)
        ax.tick_params(colors='gray', labelsize=6)
        ax.set_xlim(0, T)
        
        valid = angles_deg[~np.isnan(angles_deg)]
        if len(valid) > 0:
            ax.set_ylim(valid.min() - 10, valid.max() + 10)
        
        cursor = ax.axvline(x=0, color='red', linewidth=1.5)
        graph_cursors.append(cursor)
        angles_axes.append(ax)
    
    # Row 1: Limb block centers (4 columns for 4 blocks, show Y only for simplicity)
    centers_axes = []
    block_colors = ['red', 'blue', 'orange', 'cyan']
    for col_idx, block_name in enumerate(block_names):
        ax = fig.add_subplot(gs[1, 1 + col_idx])
        ax.set_facecolor('black')
        
        y_data = block_centers[:, col_idx, 1]  # Y position
        ax.plot(time_axis, y_data, color=block_colors[col_idx], linewidth=1)
        ax.set_title(f'{block_name} Y', color='white', fontsize=9)
        ax.tick_params(colors='gray', labelsize=6)
        ax.set_xlim(0, T)
        
        cursor = ax.axvline(x=0, color='white', linewidth=1.5)
        graph_cursors.append(cursor)
        centers_axes.append(ax)
    
    # Row 2: Limb-spine angles (4 columns)
    spine_axes = []
    for col_idx, block_name in enumerate(block_names):
        ax = fig.add_subplot(gs[2, 1 + col_idx])
        ax.set_facecolor('black')
        
        angles_deg = np.degrees(spine_angles[:, col_idx])
        ax.plot(time_axis, angles_deg, color=block_colors[col_idx], linewidth=1)
        ax.set_title(f'{block_name} vs Spine', color='white', fontsize=9)
        ax.tick_params(colors='gray', labelsize=6)
        ax.set_xlim(0, T)
        
        valid = angles_deg[~np.isnan(angles_deg)]
        if len(valid) > 0:
            ax.set_ylim(valid.min() - 10, valid.max() + 10)
        
        cursor = ax.axvline(x=0, color='white', linewidth=1.5)
        graph_cursors.append(cursor)
        spine_axes.append(ax)
    
    plt.tight_layout()
    
    # ========================================================================
    # Animation Update Function
    # ========================================================================
    def update(frame_idx):
        artists = []
        
        # Update skeleton
        current_pose = skeleton_viz[frame_idx]
        
        for group, info in SEGMENTS.items():
            group_lines = skeleton_lines[group]
            connections = info["connections"]
            
            for line, (start_name, end_name) in zip(group_lines, connections):
                idx_start = get_joint_index(start_name)
                idx_end = get_joint_index(end_name)
                
                if idx_start != -1 and idx_end != -1:
                    p1 = current_pose[idx_start]
                    p2 = current_pose[idx_end]
                    
                    if np.any(p1) and np.any(p2):
                        line.set_data([p1[0], p2[0]], [p1[1], p2[1]])
                    else:
                        line.set_data([], [])
                artists.append(line)
        
        # Update skeleton joints
        valid_joints = [current_pose[i] for i in range(25) if np.any(current_pose[i])]
        if valid_joints:
            skeleton_scatter.set_offsets(np.array(valid_joints))
        artists.append(skeleton_scatter)
        
        # Update all cursors
        for cursor in graph_cursors:
            cursor.set_xdata([frame_idx, frame_idx])
            artists.append(cursor)
        
        return artists
    
    # ========================================================================
    # Generate Animation
    # ========================================================================
    print(f"Generating animation ({T} frames)...")
    ani = animation.FuncAnimation(fig, update, frames=T, interval=1000/fps, blit=True)
    
    print(f"Saving to {output_path}...")
    try:
        writer = animation.FFMpegWriter(fps=fps, metadata=dict(artist='DTW-DIANA'), bitrate=2400)
        ani.save(output_path, writer=writer)
        print(f"Saved: {output_path}")
    except Exception as e:
        print(f"FFMpeg error: {e}, trying GIF fallback...")
        gif_path = Path(output_path).with_suffix('.gif')
        ani.save(str(gif_path), writer='pillow', fps=fps)
        print(f"Saved as GIF: {gif_path}")
    
    plt.close(fig)
    print("Done!")


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    # GUI file selection
    root = tk.Tk()
    root.withdraw()
    
    print("Please select a JSON file...")
    json_path = filedialog.askopenfilename(
        title="Select Body-25 JSON File",
        filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        initialdir=str(PROJECT_ROOT / "data" / "eval_raw")
    )
    
    if not json_path:
        print("No file selected. Exiting.")
        return
    
    input_path = Path(json_path)
    output_path = f"{input_path.stem}_combined.mp4"
    
    create_combined_visualization(json_path, output_path)


if __name__ == "__main__":
    main()
