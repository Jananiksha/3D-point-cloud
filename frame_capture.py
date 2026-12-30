# LiveStitching/frame_capture.py

import threading
import numpy as np
import open3d as o3d
import pyzed.sl as sl
from collections import deque
from config import FRAME_QUEUE_MAXLEN, COORDINATE_UNIT, ZED_FPS, DEPTH_MAX_DIST


class FrameCapture:
    def __init__(self):
        self.queue     = deque(maxlen=FRAME_QUEUE_MAXLEN)
        self.lock      = threading.Lock()
        self._running  = False

        self.zed       = sl.Camera()
        self.pc_mat    = sl.Mat()
        self.rt_params = sl.RuntimeParameters()

        init = sl.InitParameters()
        init.depth_mode        = sl.DEPTH_MODE.NEURAL   # ULTRA is deprecated in newer ZED SDK
        init.coordinate_units  = getattr(sl.UNIT, COORDINATE_UNIT)
        init.camera_fps        = ZED_FPS
        init.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP

        status = self.zed.open(init)
        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"ZED failed to open: {status}")

        print(f"ZED camera opened successfully.")

    # ── grab one frame and return as Open3D PointCloud ────────────────
    def _grab_frame(self):
        if self.zed.grab(self.rt_params) != sl.ERROR_CODE.SUCCESS:
            return None

        self.zed.retrieve_measure(self.pc_mat, sl.MEASURE.XYZRGBA)
        data = self.pc_mat.get_data()           # shape (H, W, 4)

        xyz  = data[:, :, :3].reshape(-1, 3)
        rgba = data[:, :, 3].reshape(-1)

        # ── filter: finite, minimum distance, maximum depth ───────────
        depth = np.linalg.norm(xyz, axis=1)
        valid = (
            np.isfinite(xyz).all(axis=1) &
            (depth > 0.3) &              # ignore points closer than 30 cm
            (depth < DEPTH_MAX_DIST)     # ignore distant noisy points
        )

        xyz  = xyz[valid]
        rgba = rgba[valid]

        if len(xyz) < 500:               # too few points — camera occluded
            return None

        # ── unpack colour ─────────────────────────────────────────────
        rgba_int = rgba.view(np.uint32)
        r = ((rgba_int      ) & 0xFF).astype(np.float64) / 255.0
        g = ((rgba_int >>  8) & 0xFF).astype(np.float64) / 255.0
        b = ((rgba_int >> 16) & 0xFF).astype(np.float64) / 255.0

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        pcd.colors = o3d.utility.Vector3dVector(np.stack([r, g, b], axis=1))
        return pcd

    # ── continuous capture loop — runs in its own thread ──────────────
    def _loop(self):
        while self._running:
            pcd = self._grab_frame()
            if pcd is not None:
                with self.lock:
                    self.queue.append(pcd)

    # ── public API ────────────────────────────────────────────────────
    def start(self):
        self._running = True
        t = threading.Thread(target=self._loop, daemon=True)
        t.start()
        return t

    def get_frame(self):
        with self.lock:
            return self.queue.popleft() if self.queue else None

    def stop(self):
        self._running = False
        self.zed.close()
        print("ZED camera closed.")
