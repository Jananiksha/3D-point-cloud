import os
import threading
import numpy as np
import open3d as o3d
from config import VOXEL_SIZE, MAX_MAP_POINTS


class MapManager:
    def __init__(self):
        self._map  = o3d.geometry.PointCloud()
        self._lock = threading.Lock()

    def add(self, pcd: o3d.geometry.PointCloud, transform: np.ndarray):
        """Transform frame into world space and merge into global map."""
        frame_copy = o3d.geometry.PointCloud(pcd)
        frame_copy.transform(transform)

        with self._lock:
            self._map += frame_copy
            if len(self._map.points) > MAX_MAP_POINTS:
                self._map = self._map.voxel_down_sample(VOXEL_SIZE)

    def get_snapshot(self) -> o3d.geometry.PointCloud:
        """Thread-safe copy for visualisation."""
        with self._lock:
            return o3d.geometry.PointCloud(self._map)

    def point_count(self) -> int:
        with self._lock:
            return len(self._map.points)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        snap = self.get_snapshot()
        o3d.io.write_point_cloud(path, snap)
        print(f"Saved map to {path}  ({len(snap.points)} points)")
