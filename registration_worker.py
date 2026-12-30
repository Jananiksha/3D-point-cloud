# LiveStitching/registration_worker.py

import threading
import numpy as np
import open3d as o3d
from config import (
    VOXEL_SIZE, ICP_THRESHOLD, ICP_FITNESS_THRESHOLD,
    RANSAC_EVERY_N_FRAMES, MAX_TRANSLATION_M, MAX_ROTATION_DEG
)


# ── preprocessing ─────────────────────────

def preprocess_pcd(pcd, voxel_size=VOXEL_SIZE):
    pcd_down = pcd.voxel_down_sample(voxel_size)
    pcd_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(
            radius=voxel_size * 2, max_nn=30))
    pcd_down.orient_normals_consistent_tangent_plane(30)  # improves point-to-plane ICP
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(
            radius=voxel_size * 5, max_nn=100))
    return pcd_down, fpfh


def ransac_registration(src, tgt, src_fpfh, tgt_fpfh, voxel_size=VOXEL_SIZE):
    dist = voxel_size * 1.5
    return o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        src, tgt, src_fpfh, tgt_fpfh,
        mutual_filter=True,
        max_correspondence_distance=dist,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=4,
        checkers=[
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(dist),
        ],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999),
    )


def icp_registration(src, tgt, trans_init, threshold=ICP_THRESHOLD):
    return o3d.pipelines.registration.registration_icp(
        src, tgt,
        max_correspondence_distance=threshold,
        init=trans_init,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50),
    )


# ── sanity check on every transform ──────────────────────────

def is_transform_sane(transform):
    """
    Reject transforms that are physically impossible between consecutive frames.
    These are what cause the starburst explosion — one bad transform corrupts
    all future poses because they all inherit from it.
    """
    # check translation magnitude
    translation = np.linalg.norm(transform[:3, 3])
    if translation > MAX_TRANSLATION_M:
        return False, f"translation {translation:.3f}m > limit {MAX_TRANSLATION_M}m"

    # check rotation angle (from the trace of the rotation matrix)
    R         = transform[:3, :3]
    cos_angle = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    rot_deg   = np.degrees(np.arccos(cos_angle))
    if rot_deg > MAX_ROTATION_DEG:
        return False, f"rotation {rot_deg:.1f}° > limit {MAX_ROTATION_DEG}°"

    return True, "ok"


# ── registration worker thread ─────────────────────────────────────────────

class RegistrationWorker:
    def __init__(self, capture, map_manager):
        self.capture     = capture
        self.map_manager = map_manager
        self._running    = False

        self.prev_down   = None
        self.prev_fpfh   = None
        self.pose        = np.eye(4)    # cumulative world pose
        self.frame_count = 0

        # motion prior — last accepted relative transform
        # used as ICP starting guess (constant velocity assumption)
        self._last_relative = np.eye(4)
        self._force_ransac  = False
        self._consecutive_skips = 0

    def start(self):
        self._running = True
        t = threading.Thread(target=self._loop, daemon=True)
        t.start()
        return t

    def _loop(self):
        while self._running:
            frame = self.capture.get_frame()
            if frame is None:
                continue

            curr_down, curr_fpfh = preprocess_pcd(frame)
            self.frame_count += 1

            # ── first frame: anchor the map, no registration needed ───
            if self.prev_down is None:
                self.map_manager.add(frame, np.eye(4))
                self.prev_down  = curr_down
                self.prev_fpfh  = curr_fpfh
                print(f"[frame {self.frame_count}] first frame anchored")
                continue

            # ── step 1: choose initial transform for ICP ──────────────
            use_ransac = (
                self._force_ransac or
                self._consecutive_skips >= 3 or
                self.frame_count % RANSAC_EVERY_N_FRAMES == 0
            )

            if use_ransac:
                ransac_result = ransac_registration(
                    curr_down, self.prev_down, curr_fpfh, self.prev_fpfh)
                trans_init = ransac_result.transformation
                method = "RANSAC"
            else:
                # motion prior: assume camera continues its last movement
                # this is far better than np.eye(4) for non-stationary cameras
                trans_init = self._last_relative
                method = "prior"

            self._force_ransac = False

            # ── step 2: refine with point-to-plane ICP ────────────────
            icp_result = icp_registration(curr_down, self.prev_down, trans_init)

            # ── step 3: fitness check ─────────────────────────────────
            if icp_result.fitness < ICP_FITNESS_THRESHOLD:
                self._consecutive_skips += 1
                self._force_ransac = True
                print(f"[frame {self.frame_count}] "
                      f"fitness low ({icp_result.fitness:.3f}), skipping "
                      f"(consecutive skips: {self._consecutive_skips})")
                continue

            # ── step 4: SANITY CHECK — this stops the starburst ───────
            sane, reason = is_transform_sane(icp_result.transformation)
            if not sane:
                self._consecutive_skips += 1
                self._force_ransac = True
                print(f"[frame {self.frame_count}] "
                      f"transform rejected — {reason} "
                      f"(consecutive skips: {self._consecutive_skips})")
                continue

            # ── step 5: good frame — accumulate pose and add to map ───
            self._consecutive_skips = 0
            self._last_relative     = icp_result.transformation.copy()
            self.pose               = self.pose @ icp_result.transformation

            self.map_manager.add(frame, self.pose)
            self.prev_down  = curr_down
            self.prev_fpfh  = curr_fpfh

            t = np.linalg.norm(icp_result.transformation[:3, 3])
            print(f"[frame {self.frame_count}] [{method}] "
                  f"fitness={icp_result.fitness:.3f}  "
                  f"rmse={icp_result.inlier_rmse:.4f}  "
                  f"move={t*100:.1f}cm  "
                  f"map_pts={self.map_manager.point_count()}")

    def stop(self):
        self._running = False
