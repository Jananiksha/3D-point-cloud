"""Open a saved point cloud."""

import os
import sys

import open3d as o3d

DEFAULT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "output", "live_result.ply")

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    cloud = o3d.io.read_point_cloud(path)
    print(f"Points: {len(cloud.points)}")
    if len(cloud.points):
        o3d.visualization.draw_geometries([cloud])
