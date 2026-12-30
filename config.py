# LiveStitching/config.py

VOXEL_SIZE             = 0.03
ICP_THRESHOLD          = 0.10
ICP_FITNESS_THRESHOLD  = 0.25
RANSAC_EVERY_N_FRAMES  = 5
MAX_MAP_POINTS         = 500_000
FRAME_QUEUE_MAXLEN     = 3
VISUALIZER_REFRESH_MS  = 500
COORDINATE_UNIT        = "METER"
ZED_FPS                = 15

MAX_TRANSLATION_M      = 0.20
MAX_ROTATION_DEG       = 20.0
DEPTH_MAX_DIST         = 3.0        # metres — clamp noisy distant points
