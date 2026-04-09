"""
Visualize Colored Action
========================
Generates a video clip of an action with colored body segments.
"""

import sys
import argparse
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.lines import Line2D
import numpy as np
from pathlib import Path

# Add project root
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.data_loader import load_skeleton_sequence
from config import BODY25_TO_QAQA

# Define body segments and their colors
# Each segment is a list of (joint_name_1, joint_name_2) tuples
SEGMENTS = {
    "Head": {
        "connections": [("Nose", "Neck"), ("Nose", "REye"), ("Nose", "LEye"), ("REye", "REar"), ("LEye", "LEar")],
        "color": "yellow"
    },
    "Trunk": {
        "connections": [("Neck", "MidHip"), ("Neck", "RShoulder"), ("Neck", "LShoulder"), ("MidHip", "RHip"), ("MidHip", "LHip")],
        "color": "purple"
    },
    "RightArm": {
        "connections": [("RShoulder", "RElbow"), ("RElbow", "RWrist")],
        "color": "red"
    },
    "LeftArm": {
        "connections": [("LShoulder", "LElbow"), ("LElbow", "LWrist")],
        "color": "blue"
    },
    "RightLeg": {
        "connections": [("RHip", "RKnee"), ("RKnee", "RAnkle"), ("RAnkle", "RHeel"), ("RAnkle", "RBigToe"), ("RBigToe", "RSmallToe")],
        "color": "orange"
    },
    "LeftLeg": {
        "connections": [("LHip", "LKnee"), ("LKnee", "LAnkle"), ("LAnkle", "LHeel"), ("LAnkle", "LBigToe"), ("LBigToe", "LSmallToe")],
        "color": "cyan"
    }
}

# Body-25 Joint Indices used in 22ActionRecognitionTool/graph/body25.py
# Use this to map names back to indices if needed, or rely on load_skeleton_sequence
# load_skeleton_sequence returns a DataFrame with columns as names in ESSENTIAL_JOINTS
# But for full visualization we might want ALL joints. 
# Let's use load_body25_json directly to get all 25 joints for better visualization.
from core.data_loader import load_body25_json, parse_skeleton_frame
from config import BODY25_JOINTS

def get_joint_index(name):
    try:
        return BODY25_JOINTS.index(name)
    except ValueError:
        return -1

def visualize_action(json_path):
    print(f"Loading data from {json_path}")
    raw_data = load_body25_json(json_path)
    frames_data = raw_data.get("data", [])
    
    if not frames_data:
        print("No frame data found!")
        return None

    frames = []
    # Extract coordinates for all frames
    for frame_info in frames_data:
        coords, scores = parse_skeleton_frame(frame_info)
        # Invert Y for plotting (image coordinates)
        coords[:, 1] = -coords[:, 1]  
        frames.append(coords)
    
    frames = np.array(frames)
    num_frames = len(frames)
    print(f"Loaded {num_frames} frames")

    # Setup plot with black background
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(10, 10))
    fig.patch.set_facecolor('black')
    ax.set_facecolor('black')
    
    ax.set_aspect('equal')
    ax.axis('off') # Remove axes and grid completely for clean look

    # Determine bounds
    all_x = frames[:, :, 0].flatten()
    all_y = frames[:, :, 1].flatten()
    # Handle zeros (missing points often 0,0)
    valid_mask = (all_x != 0) | (all_y != 0)
    if valid_mask.any():
        min_x, max_x = all_x[valid_mask].min(), all_x[valid_mask].max()
        min_y, max_y = all_y[valid_mask].min(), all_y[valid_mask].max()
        pad = 50
        ax.set_xlim(min_x - pad, max_x + pad)
        ax.set_ylim(min_y - pad, max_y + pad)
    else:
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)

    # Initialize lines for each segment group
    lines = {}
    for group, info in SEGMENTS.items():
        lines[group] = []
        for _ in info["connections"]:
            # Use brighter colors or keep standard
            line = Line2D([], [], color=info["color"], linewidth=3, alpha=0.9)
            ax.add_line(line)
            lines[group].append(line)
            
    # Joints visual (white for better visibility on black)
    scat = ax.scatter([], [], c='white', s=25, zorder=10)

    # Animation update function
    def update(frame_idx):
        current_pose = frames[frame_idx]  # (25, 2)
        
        # Update lines
        for group, info in SEGMENTS.items():
            group_lines = lines[group]
            connections = info["connections"]
            
            for line, (start_name, end_name) in zip(group_lines, connections):
                idx_start = get_joint_index(start_name)
                idx_end = get_joint_index(end_name)
                
                if idx_start != -1 and idx_end != -1:
                    # Check confidence or non-zero
                    # Simple check: non-zero coordinates
                    p1 = current_pose[idx_start]
                    p2 = current_pose[idx_end]
                    
                    if np.any(p1) and np.any(p2):
                        line.set_data([p1[0], p2[0]], [p1[1], p2[1]])
                    else:
                        line.set_data([], [])
                else:
                    line.set_data([], [])

        # Update joints
        # Filter valid joints
        valid_joints = []
        for i in range(25):
            if np.any(current_pose[i]):
                valid_joints.append(current_pose[i])
        
        if valid_joints:
            valid_joints = np.array(valid_joints)
            scat.set_offsets(valid_joints)
        else:
            scat.set_offsets(np.empty((0, 2)))
            
        return [line for group in lines.values() for line in group] + [scat]

    print("Generating animation...")
    ani = animation.FuncAnimation(fig, update, frames=num_frames, interval=1000/30, blit=True)
    return ani
    
import tkinter as tk
from tkinter import filedialog

if __name__ == "__main__":
    # Initialize tkinter root for file dialog
    root = tk.Tk()
    root.withdraw()  # Hide main window
    
    print("Please select a JSON file...")
    json_path = filedialog.askopenfilename(
        title="Select Body-25 JSON File",
        filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        initialdir=str(PROJECT_ROOT / "data" / "eval_raw")
    )
    
    if not json_path:
        print("No file selected. Exiting.")
        sys.exit(0)
    
    # Derive output filename from input
    input_path = Path(json_path)
    output_path = input_path.with_suffix(".mp4").name
    
    print(f"Selected: {input_path}")
    
    ani = visualize_action(json_path)

    if ani:
        print(f"Saving to {output_path}")
        try:
            # Try finding ffmpeg
            writer = animation.FFMpegWriter(fps=30, metadata=dict(artist='DTW-DIANA'), bitrate=1800)
            ani.save(output_path, writer=writer)
        except Exception as e:
            print(f"Error saving MP4 with FFMpeg: {e}")
            print("Falling back to Pillow (GIF)...")
            gif_path = Path(output_path).with_suffix(".gif")
            ani.save(gif_path, writer='pillow', fps=30)
            print(f"Saved as {gif_path} instead.")
            
        print("Done!")
    else:
        print("Animation could not be generated.")


