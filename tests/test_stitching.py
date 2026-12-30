"""Tests with simulated frames. No camera is needed."""

import os
import sys
import time

import numpy as np
import open3d as o3d

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from map_manager import MapManager
from registration_worker import RegistrationWorker, is_transform_sane


def rigid(angle_deg, translation):
    t = np.eye(4)
    t[:3, :3] = o3d.geometry.get_rotation_matrix_from_xyz(
        [0, np.radians(angle_deg), 0])
    t[:3, 3] = translation
    return t


def make_scene():
    """Two walls, a floor and three objects, about 2 m across."""
    def box(w, h, d, at):
        mesh = o3d.geometry.TriangleMesh.create_box(w, h, d)
        return mesh.translate(at)

    mesh = box(2.4, 0.02, 2.0, (-1.2, -0.8, -2.6))
    mesh += box(2.4, 1.6, 0.02, (-1.2, -0.8, -2.6))
    mesh += box(0.02, 1.6, 2.0, (-1.2, -0.8, -2.6))
    mesh += box(0.4, 0.5, 0.3, (-0.6, -0.78, -2.1))
    mesh += box(0.3, 0.9, 0.35, (0.5, -0.78, -2.3))
    ball = o3d.geometry.TriangleMesh.create_sphere(0.22)
    mesh += ball.translate((0.1, -0.5, -1.7))
    o3d.utility.random.seed(0)
    cloud = mesh.sample_points_uniformly(40_000)
    cloud.paint_uniform_color([0.5, 0.5, 0.5])
    return cloud


class FakeCapture:
    """Hands over ready-made frames in place of the ZED camera."""

    def __init__(self, frames):
        self.frames = list(frames)

    def get_frame(self):
        return self.frames.pop(0) if self.frames else None


def test_small_movement_is_accepted():
    assert is_transform_sane(rigid(5, [0.05, 0, 0]))[0]


def test_large_jump_is_rejected():
    assert not is_transform_sane(rigid(0, [0.5, 0, 0]))[0]


def test_large_rotation_is_rejected():
    assert not is_transform_sane(rigid(45, [0, 0, 0]))[0]


def test_camera_path_is_recovered():
    scene = make_scene()
    poses = [rigid(1.5 * i, [0.02 * i, 0, 0.01 * i]) for i in range(8)]
    rng = np.random.default_rng(0)
    frames = []
    for pose in poses:
        frame = o3d.geometry.PointCloud(scene)
        frame.transform(np.linalg.inv(pose))
        points = np.asarray(frame.points)
        frame.points = o3d.utility.Vector3dVector(
            points + rng.normal(0, 0.002, points.shape))
        frames.append(frame)

    worker = RegistrationWorker(FakeCapture(frames), MapManager())
    thread = worker.start()
    deadline = time.time() + 120
    while worker.frame_count < len(poses) and time.time() < deadline:
        time.sleep(0.05)
    time.sleep(1.0)
    worker.stop()
    thread.join(timeout=30)

    error = np.linalg.inv(poses[-1]) @ worker.pose
    translation_error = np.linalg.norm(error[:3, 3])
    print(f"final position error: {translation_error * 100:.2f} cm")
    assert worker.frame_count == len(poses)
    assert translation_error < 0.03


def test_map_saves_and_loads(tmp_path):
    manager = MapManager()
    manager.add(make_scene(), np.eye(4))
    path = str(tmp_path / "output" / "map.ply")
    manager.save(path)
    assert len(o3d.io.read_point_cloud(path).points) == manager.point_count()
