"""Stitch live ZED camera frames into one point cloud. Press Ctrl+C to stop and save."""

import argparse
import os
import signal
import time

from frame_capture import FrameCapture
from live_visualizer import Open3DVisualizer, PlotlyDashVisualizer
from map_manager import MapManager
from registration_worker import RegistrationWorker

OUTPUT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "output", "live_result.ply")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer", choices=["open3d", "dash"], default="open3d")
    args = parser.parse_args()

    print("Opening the ZED camera...")
    capture = FrameCapture()
    map_manager = MapManager()
    worker = RegistrationWorker(capture, map_manager)
    viewer_class = Open3DVisualizer if args.viewer == "open3d" else PlotlyDashVisualizer
    viewer = viewer_class(map_manager)

    def interrupt(sig, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, interrupt)

    capture_thread = capture.start()
    time.sleep(1.0)  # let the camera warm up
    worker_thread = worker.start()
    print("Live stitching is running. Press Ctrl+C to stop and save.")

    try:
        viewer.run()  # must stay on the main thread
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        # Let both threads finish before the camera is closed.
        worker.stop()
        worker_thread.join(timeout=10)
        capture._running = False
        capture_thread.join(timeout=5)
        capture.stop()
        map_manager.save(OUTPUT_PATH)


if __name__ == "__main__":
    main()
