"""
Visualize Kinematic Features
============================
Generates 3 MP4 videos showing kinematic feature curves over time:
1. video_joint_angles.mp4 - Joint angle curves
2. video_limb_centers.mp4 - Limb block center positions (x, y)
3. video_limb_spine_angles.mp4 - Limb-spine angle curves

Each video shows a vertical cursor indicating the current frame.
"""

import sys
import tkinter as tk
from tkinter import filedialog
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
from pathlib import Path

# Add project root
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.data_loader import load_body25_json, parse_skeleton_frame
from core.kinematic_features import extract_kinematic_features, ANGLE_NAMES, LIMB_BLOCKS

# ============================================================================
# Video Generation Functions
# ============================================================================

def generate_joint_angles_video(
    joint_angles: np.ndarray,
    angle_names: list,
    output_path: str,
    fps: int = 30
):
    """
    Generate video showing joint angle curves with moving cursor.
    
    Args:
        joint_angles: (T, 11) array of angles
        angle_names: List of angle names
        output_path: Path to save MP4
        fps: Frames per second
    """
    T, num_angles = joint_angles.shape
    
    # Setup figure with grid of subplots
    n_cols = 3
    n_rows = (num_angles + n_cols - 1) // n_cols
    
    plt.style.use('dark_background')
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 10))
    fig.patch.set_facecolor('black')
    axes = axes.flatten()
    
    # Time axis
    time = np.arange(T)
    
    # Plot each angle curve
    lines = []
    cursors = []
    for i in range(num_angles):
        ax = axes[i]
        ax.set_facecolor('black')
        
        # Plot curve
        angles_deg = np.degrees(joint_angles[:, i])
        ax.plot(time, angles_deg, color='cyan', linewidth=1, alpha=0.8)
        ax.set_title(f"Angle {angle_names[i]}", color='white', fontsize=10)
        ax.set_xlabel('Frame', color='gray', fontsize=8)
        ax.set_ylabel('Degrees', color='gray', fontsize=8)
        ax.tick_params(colors='gray', labelsize=7)
        ax.grid(True, color='gray', alpha=0.2)
        
        # Set consistent y limits
        valid_angles = angles_deg[~np.isnan(angles_deg)]
        if len(valid_angles) > 0:
            ymin, ymax = valid_angles.min(), valid_angles.max()
            ypad = max(10, (ymax - ymin) * 0.1)
            ax.set_ylim(ymin - ypad, ymax + ypad)
        else:
            ax.set_ylim(0, 180)
        ax.set_xlim(0, T)
        
        # Cursor line (vertical)
        cursor = ax.axvline(x=0, color='red', linewidth=1.5, alpha=0.8)
        cursors.append(cursor)
    
    # Hide unused subplots
    for i in range(num_angles, len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle('Joint Angle Features', color='white', fontsize=14)
    plt.tight_layout()
    
    def update(frame_idx):
        for cursor in cursors:
            cursor.set_xdata([frame_idx, frame_idx])
        return cursors
    
    print(f"Generating {output_path}...")
    ani = animation.FuncAnimation(fig, update, frames=T, interval=1000/fps, blit=True)
    
    try:
        writer = animation.FFMpegWriter(fps=fps, metadata=dict(artist='DTW-DIANA'), bitrate=1800)
        ani.save(output_path, writer=writer)
        print(f"Saved: {output_path}")
    except Exception as e:
        print(f"FFMpeg error: {e}, trying GIF fallback...")
        gif_path = Path(output_path).with_suffix('.gif')
        ani.save(str(gif_path), writer='pillow', fps=fps)
        print(f"Saved as GIF: {gif_path}")
    
    plt.close(fig)


def generate_limb_centers_video(
    block_centers: np.ndarray,
    block_names: list,
    output_path: str,
    fps: int = 30
):
    """
    Generate video showing limb block center positions (x, y) over time.
    
    Args:
        block_centers: (T, 4, 2) array
        block_names: List of block names
        output_path: Path to save MP4
        fps: Frames per second
    """
    T = block_centers.shape[0]
    
    # Setup figure: 4 rows (blocks), 2 cols (x, y)
    plt.style.use('dark_background')
    fig, axes = plt.subplots(4, 2, figsize=(12, 10))
    fig.patch.set_facecolor('black')
    
    time = np.arange(T)
    colors = ['red', 'blue', 'orange', 'cyan']
    
    cursors = []
    for b_idx, block_name in enumerate(block_names):
        x_data = block_centers[:, b_idx, 0]
        y_data = block_centers[:, b_idx, 1]
        color = colors[b_idx]
        
        # X subplot
        ax_x = axes[b_idx, 0]
        ax_x.set_facecolor('black')
        ax_x.plot(time, x_data, color=color, linewidth=1)
        ax_x.set_title(f'{block_name} X', color='white', fontsize=10)
        ax_x.set_xlabel('Frame', color='gray', fontsize=8)
        ax_x.set_ylabel('X (norm)', color='gray', fontsize=8)
        ax_x.tick_params(colors='gray', labelsize=7)
        ax_x.grid(True, color='gray', alpha=0.2)
        ax_x.set_xlim(0, T)
        cursor_x = ax_x.axvline(x=0, color='white', linewidth=1.5, alpha=0.8)
        cursors.append(cursor_x)
        
        # Y subplot
        ax_y = axes[b_idx, 1]
        ax_y.set_facecolor('black')
        ax_y.plot(time, y_data, color=color, linewidth=1)
        ax_y.set_title(f'{block_name} Y', color='white', fontsize=10)
        ax_y.set_xlabel('Frame', color='gray', fontsize=8)
        ax_y.set_ylabel('Y (norm)', color='gray', fontsize=8)
        ax_y.tick_params(colors='gray', labelsize=7)
        ax_y.grid(True, color='gray', alpha=0.2)
        ax_y.set_xlim(0, T)
        cursor_y = ax_y.axvline(x=0, color='white', linewidth=1.5, alpha=0.8)
        cursors.append(cursor_y)
    
    plt.suptitle('Limb Block Centers (X, Y)', color='white', fontsize=14)
    plt.tight_layout()
    
    def update(frame_idx):
        for cursor in cursors:
            cursor.set_xdata([frame_idx, frame_idx])
        return cursors
    
    print(f"Generating {output_path}...")
    ani = animation.FuncAnimation(fig, update, frames=T, interval=1000/fps, blit=True)
    
    try:
        writer = animation.FFMpegWriter(fps=fps, metadata=dict(artist='DTW-DIANA'), bitrate=1800)
        ani.save(output_path, writer=writer)
        print(f"Saved: {output_path}")
    except Exception as e:
        print(f"FFMpeg error: {e}, trying GIF fallback...")
        gif_path = Path(output_path).with_suffix('.gif')
        ani.save(str(gif_path), writer='pillow', fps=fps)
        print(f"Saved as GIF: {gif_path}")
    
    plt.close(fig)


def generate_spine_angles_video(
    spine_angles: np.ndarray,
    block_names: list,
    output_path: str,
    fps: int = 30
):
    """
    Generate video showing limb-spine angle curves.
    
    Args:
        spine_angles: (T, 4) array
        block_names: List of block names
        output_path: Path to save MP4
        fps: Frames per second
    """
    T = spine_angles.shape[0]
    
    # Setup figure: 2x2 grid
    plt.style.use('dark_background')
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.patch.set_facecolor('black')
    axes = axes.flatten()
    
    time = np.arange(T)
    colors = ['red', 'blue', 'orange', 'cyan']
    
    cursors = []
    for b_idx, block_name in enumerate(block_names):
        ax = axes[b_idx]
        ax.set_facecolor('black')
        
        angles_deg = np.degrees(spine_angles[:, b_idx])
        ax.plot(time, angles_deg, color=colors[b_idx], linewidth=1.5)
        ax.set_title(f'{block_name} vs Spine', color='white', fontsize=11)
        ax.set_xlabel('Frame', color='gray', fontsize=9)
        ax.set_ylabel('Angle (°)', color='gray', fontsize=9)
        ax.tick_params(colors='gray', labelsize=8)
        ax.grid(True, color='gray', alpha=0.2)
        ax.set_xlim(0, T)
        
        # Consistent y limits
        valid = angles_deg[~np.isnan(angles_deg)]
        if len(valid) > 0:
            ymin, ymax = valid.min(), valid.max()
            ypad = max(10, (ymax - ymin) * 0.1)
            ax.set_ylim(ymin - ypad, ymax + ypad)
        else:
            ax.set_ylim(0, 180)
        
        cursor = ax.axvline(x=0, color='white', linewidth=1.5, alpha=0.8)
        cursors.append(cursor)
    
    plt.suptitle('Limb vs Spine Angles', color='white', fontsize=14)
    plt.tight_layout()
    
    def update(frame_idx):
        for cursor in cursors:
            cursor.set_xdata([frame_idx, frame_idx])
        return cursors
    
    print(f"Generating {output_path}...")
    ani = animation.FuncAnimation(fig, update, frames=T, interval=1000/fps, blit=True)
    
    try:
        writer = animation.FFMpegWriter(fps=fps, metadata=dict(artist='DTW-DIANA'), bitrate=1800)
        ani.save(output_path, writer=writer)
        print(f"Saved: {output_path}")
    except Exception as e:
        print(f"FFMpeg error: {e}, trying GIF fallback...")
        gif_path = Path(output_path).with_suffix('.gif')
        ani.save(str(gif_path), writer='pillow', fps=fps)
        print(f"Saved as GIF: {gif_path}")
    
    plt.close(fig)


# ============================================================================
# Main Entry Point
# ============================================================================

def load_skeleton_sequence_raw(json_path: str) -> np.ndarray:
    """
    Load raw skeleton sequence from JSON as (T, J, 2) array.
    """
    raw_data = load_body25_json(json_path)
    frames_data = raw_data.get("data", [])
    
    if not frames_data:
        raise ValueError("No frame data found in JSON")
    
    T = len(frames_data)
    J = 25  # Body-25
    skeleton_seq = np.zeros((T, J, 2))
    
    for t, frame_info in enumerate(frames_data):
        coords, _ = parse_skeleton_frame(frame_info)
        skeleton_seq[t] = coords
    
    return skeleton_seq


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
    base_name = input_path.stem
    
    print(f"\n{'='*60}")
    print(f"Processing: {input_path.name}")
    print(f"{'='*60}")
    
    # Load skeleton sequence
    print("\n[1/4] Loading skeleton data...")
    skeleton_seq = load_skeleton_sequence_raw(json_path)
    T, J, _ = skeleton_seq.shape
    print(f"Loaded sequence: {T} frames, {J} joints")
    
    # Extract features
    print("\n[2/4] Extracting kinematic features...")
    features = extract_kinematic_features(skeleton_seq)
    
    print(f"\nFeature shapes:")
    print(f"  - Joint angles: {features['joint_angles'].shape}")
    print(f"  - Block centers: {features['block_centers'].shape}")
    print(f"  - Spine angles: {features['spine_angles'].shape}")
    
    # Generate videos
    print("\n[3/4] Generating visualization videos...")
    
    output_1 = f"{base_name}_joint_angles.mp4"
    output_2 = f"{base_name}_limb_centers.mp4"
    output_3 = f"{base_name}_limb_spine_angles.mp4"
    
    generate_joint_angles_video(
        features['joint_angles'],
        features['angle_names'],
        output_1
    )
    
    generate_limb_centers_video(
        features['block_centers'],
        features['block_names'],
        output_2
    )
    
    generate_spine_angles_video(
        features['spine_angles'],
        features['block_names'],
        output_3
    )
    
    print(f"\n[4/4] Complete!")
    print(f"\nGenerated files:")
    print(f"  1. {output_1}")
    print(f"  2. {output_2}")
    print(f"  3. {output_3}")
    print(f"\nStats: {features['stats']}")


if __name__ == "__main__":
    main()
