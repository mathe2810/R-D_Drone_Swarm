"""
Visualize drone trajectory results from CSV logs.
Reads CSV files generated during drone swarm runs and displays 3D trajectories with zones.
"""

import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from datetime import datetime

# Define drone zones (from main script)
DRONE_ZONES = {
    0: {"center": (20.0, 0.0), "radius": 30.0, "color": "red"},
    1: {"center": (0.0, 20.0), "radius": 20.0, "color": "green"},
    2: {"center": (-20.0, -20.0), "radius": 10.0, "color": "blue"},
}

def load_csv_files(pattern="forward_stable_Drone*.csv"):
    """Load all matching CSV files and return as dictionary keyed by drone."""
    csv_files = sorted(glob.glob(pattern))
    if not csv_files:
        print(f"No CSV files found matching pattern: {pattern}")
        return {}
    
    data = {}
    for filepath in csv_files:
        try:
            df = pd.read_csv(filepath)
            filename = os.path.basename(filepath)
            # Extract drone number from filename
            if "Drone" in filename:
                drone_num = int(filename.split("Drone")[1].split("_")[0])
                key = drone_num
            else:
                key = filename
            print(f"Loaded: {filename} ({len(df)} rows)")
            data[key] = df
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
    
    return data

def plot_3d_trajectories(data):
    """Create 3D plot of all drone trajectories."""
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    drone_colors = ["red", "green", "blue"]
    
    # Sort by drone number for consistent ordering
    for drone_id in sorted(data.keys()):
        df = data[drone_id]
        if len(df) > 0:
            color = drone_colors[drone_id % len(drone_colors)]
            ax.plot(df['x'], df['y'], df['z'], label=f"Drone {drone_id}", 
                   color=color, alpha=0.7, linewidth=1.5)
            
            # Mark start and end points
            ax.scatter(df['x'].iloc[0], df['y'].iloc[0], df['z'].iloc[0], 
                      color=color, s=100, marker='o', edgecolors='black', linewidth=2,
                      label=f"Start D{drone_id}")
            ax.scatter(df['x'].iloc[-1], df['y'].iloc[-1], df['z'].iloc[-1], 
                      color=color, s=100, marker='X', edgecolors='black', linewidth=2,
                      label=f"End D{drone_id}")
    
    # Plot patrol zones (circles in XY plane)
    theta = np.linspace(0, 2*np.pi, 100)
    z_plane = -3  # Plot at ground level
    
    for drone_id, zone_info in DRONE_ZONES.items():
        cx, cy = zone_info["center"]
        radius = zone_info["radius"]
        color = zone_info["color"]
        
        zone_x = cx + radius * np.cos(theta)
        zone_y = cy + radius * np.sin(theta)
        zone_z = np.ones_like(theta) * z_plane
        
        ax.plot(zone_x, zone_y, zone_z, linestyle='--', color=color, 
               alpha=0.5, linewidth=2, label=f"Zone {drone_id}")
    
    # Labels and formatting
    ax.set_xlabel("X Position (m)", fontsize=10)
    ax.set_ylabel("Y Position (m)", fontsize=10)
    ax.set_zlabel("Z Position (m)", fontsize=10)
    ax.set_title("3D Drone Trajectory Visualization", fontsize=12, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_2d_trajectories(data):
    """Create 2D (top-down) plot of drone trajectories."""
    fig, ax = plt.subplots(figsize=(12, 10))
    
    drone_colors = ["red", "green", "blue"]
    
    # Plot trajectories
    for drone_id in sorted(data.keys()):
        df = data[drone_id]
        if len(df) > 0:
            color = drone_colors[drone_id % len(drone_colors)]
            ax.plot(df['x'], df['y'], label=f"Drone {drone_id}", 
                   color=color, alpha=0.7, linewidth=2)
            
            # Mark start and end
            ax.scatter(df['x'].iloc[0], df['y'].iloc[0], 
                      color=color, s=150, marker='o', edgecolors='black', linewidth=2)
            ax.scatter(df['x'].iloc[-1], df['y'].iloc[-1], 
                      color=color, s=150, marker='X', edgecolors='black', linewidth=2)
    
    # Plot patrol zones
    theta = np.linspace(0, 2*np.pi, 100)
    
    for drone_id, zone_info in DRONE_ZONES.items():
        cx, cy = zone_info["center"]
        radius = zone_info["radius"]
        color = zone_info["color"]
        
        zone_x = cx + radius * np.cos(theta)
        zone_y = cy + radius * np.sin(theta)
        
        ax.plot(zone_x, zone_y, linestyle='--', color=color, 
               alpha=0.5, linewidth=2, label=f"Zone {drone_id} ({radius}m)")
    
    ax.set_xlabel("X Position (m)", fontsize=11)
    ax.set_ylabel("Y Position (m)", fontsize=11)
    ax.set_title("2D Top-Down Drone Trajectory", fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, loc='best')
    ax.grid(True, alpha=0.3)
    ax.axis('equal')
    
    plt.tight_layout()
    return fig

def compute_statistics(data):
    """Compute and display flight statistics."""
    stats = []
    
    for drone_id in sorted(data.keys()):
        df = data[drone_id]
        if len(df) > 0:
            # Calculate metrics
            duration = df['time'].iloc[-1] - df['time'].iloc[0]
            distance = np.sqrt(np.sum(np.diff(df[['x', 'y', 'z']].values, axis=0)**2, axis=1)).sum()
            avg_min_dist = df['min_dist'].mean()
            min_clearance = df['min_dist'].min()
            max_distance_target = df['dist_to_target'].max()
            points_scanned = int(df['pts_count'].iloc[-1])
            
            stats.append({
                'Drone': drone_id,
                'Duration (s)': f"{duration:.1f}",
                'Distance (m)': f"{distance:.1f}",
                'Avg Clearance (m)': f"{avg_min_dist:.2f}",
                'Min Clearance (m)': f"{min_clearance:.2f}",
                'Max Waypoint Dist (m)': f"{max_distance_target:.1f}",
                'Lidar Points': f"{points_scanned:,}"
            })
    
    # Create statistics table
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.axis('tight')
    ax.axis('off')
    
    if stats:
        df_stats = pd.DataFrame(stats)
        table = ax.table(cellText=df_stats.values, colLabels=df_stats.columns,
                        cellLoc='center', loc='center', colWidths=[0.08]*len(df_stats.columns))
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2)
        
        # Color header
        for i in range(len(df_stats.columns)):
            table[(0, i)].set_facecolor('#40466e')
            table[(0, i)].set_text_props(weight='bold', color='white')
    
    ax.set_title("Flight Statistics Summary", fontsize=12, fontweight='bold', pad=20)
    plt.tight_layout()
    return fig

def plot_metrics_over_time(data):
    """Plot clearance distance and waypoint distance over time."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    drone_colors = ["red", "green", "blue"]
    
    # Clearance distance plot
    ax = axes[0]
    for drone_id in sorted(data.keys()):
        df = data[drone_id]
        if len(df) > 0:
            color = drone_colors[drone_id % len(drone_colors)]
            time_offset = df['time'] - df['time'].iloc[0]
            ax.plot(time_offset, df['min_dist'], label=f"Drone {drone_id}", 
                   color=color, alpha=0.7, linewidth=1.5)
    
    ax.set_ylabel("Minimum Clearance (m)", fontsize=10)
    ax.set_title("Obstacle Clearance Distance Over Time", fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='red', linestyle='--', linewidth=2, label='Collision', alpha=0.5)
    
    # Waypoint distance plot
    ax = axes[1]
    for drone_id in sorted(data.keys()):
        df = data[drone_id]
        if len(df) > 0:
            color = drone_colors[drone_id % len(drone_colors)]
            time_offset = df['time'] - df['time'].iloc[0]
            ax.plot(time_offset, df['dist_to_target'], label=f"Drone {drone_id}", 
                   color=color, alpha=0.7, linewidth=1.5)
    
    ax.set_xlabel("Time (s)", fontsize=10)
    ax.set_ylabel("Distance to Waypoint (m)", fontsize=10)
    ax.set_title("Waypoint Distance Over Time", fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def main():
    """Main visualization function."""
    print("=" * 60)
    print("Drone Trajectory Visualization from CSV Logs")
    print("=" * 60)
    
    # Load CSV data
    data = load_csv_files()
    
    if not data:
        print("No data loaded. Exiting.")
        return
    
    print(f"\nLoaded {len(data)} trajectory files\n")
    
    # Create visualizations
    print("Creating visualizations...")
    
    fig1 = plot_3d_trajectories(data)
    fig1.savefig("bilan_3d_trajectories.png", dpi=150, bbox_inches='tight')
    print("✓ Saved: bilan_3d_trajectories.png")
    
    fig2 = plot_2d_trajectories(data)
    fig2.savefig("bilan_2d_topdown.png", dpi=150, bbox_inches='tight')
    print("✓ Saved: bilan_2d_topdown.png")
    
    fig3 = compute_statistics(data)
    fig3.savefig("bilan_statistics.png", dpi=150, bbox_inches='tight')
    print("✓ Saved: bilan_statistics.png")
    
    fig4 = plot_metrics_over_time(data)
    fig4.savefig("bilan_metrics_over_time.png", dpi=150, bbox_inches='tight')
    print("✓ Saved: bilan_metrics_over_time.png")
    
    print("\n" + "=" * 60)
    print("All visualizations complete!")
    print("=" * 60)
    print("\nGenerated files:")
    print("  • bilan_3d_trajectories.png")
    print("  • bilan_2d_topdown.png")
    print("  • bilan_statistics.png")
    print("  • bilan_metrics_over_time.png")
    
    # Show plots
    plt.show()

if __name__ == "__main__":
    main()
