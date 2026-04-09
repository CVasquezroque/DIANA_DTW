"""
Visualize Keypoint Indices
==========================
Visualizes a single frame (middle frame) and labels each keypoint with its index.
Useful for verifying the Body-25 format numbering.
"""

import sys
import tkinter as tk
from tkinter import filedialog
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Add project root
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.data_loader import load_body25_json, parse_skeleton_frame
from config import BODY25_JOINTS

def visualize_indices(json_path):
    print(f"Loading data from {json_path}")
    raw_data = load_body25_json(json_path)
    frames_data = raw_data.get("data", [])
    
    if not frames_data:
        print("No frame data found!")
        return

    # Select middle frame to ensure we have a good pose
    mid_idx = len(frames_data) // 2
    print(f"Selecting middle frame index: {mid_idx} (Total: {len(frames_data)})")
    
    frame_info = frames_data[mid_idx]
    coords, scores = parse_skeleton_frame(frame_info)
    
    # Invert Y for plotting (image coordinates)
    coords[:, 1] = -coords[:, 1]

    # Setup plot with black background
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(12, 12))
    fig.patch.set_facecolor('black')
    ax.set_facecolor('black')
    ax.set_aspect('equal')
    ax.axis('off')

    # Draw connections first (faintly) for context
    # Define simple connections just for shape
    # Not strictly necessary but helps visualize the body
    from core.graph import INWARD_EDGES
    
    valid_joints = np.any(coords != 0, axis=1)
    
    # Plot bones
    for i, j in INWARD_EDGES:
        if valid_joints[i] and valid_joints[j]:
            p1, p2 = coords[i], coords[j]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color='gray', alpha=0.5, linewidth=1)

    # Plot joints and numbers
    # We plot ID and Name
    texts = []
    for i in range(len(coords)):
        x, y = coords[i]
        
        # Skip if (0,0) usually means missing
        if x == 0 and y == 0:
            continue
            
        # Draw point
        ax.scatter(x, y, c='cyan', s=50, zorder=5)
        
        # Add label: "Index: Name" or just "Index"
        # User asked for numbering, but name helps verify
        label = f"{i}" 
        # Optional: Add name for clarity if space permits, e.g. "0: Nose"
        # label = f"{i}: {BODY25_JOINTS[i]}"
        
        # Draw text with formatting
        t = ax.text(x + 10, y + 10, label, color='yellow', fontsize=12, fontweight='bold', zorder=10)
        texts.append(t)

        # Print to console as well
        print(f"Joint {i}: {BODY25_JOINTS[i]} at ({x:.1f}, {y:.1f})")

    # Set bounds
    valid_coords = coords[valid_joints]
    if len(valid_coords) > 0:
        min_x, max_x = valid_coords[:, 0].min(), valid_coords[:, 0].max()
        min_y, max_y = valid_coords[:, 1].min(), valid_coords[:, 1].max()
        pad = 100
        ax.set_xlim(min_x - pad, max_x + pad)
        ax.set_ylim(min_y - pad, max_y + pad)
    
    plt.title(f"Keypoint Indices (Frame {mid_idx})", color='white')
    plt.tight_layout()
    plt.show()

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
    
    if json_path:
        visualize_indices(json_path)
    else:
        print("No file selected.")
