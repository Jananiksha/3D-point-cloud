# Live 3D point cloud stitching

Joins frames from a moving ZED stereo camera into one coloured 3D point cloud, using Python and Open3D.

> **Status:** prototype. The stitching code passes tests on simulated frames. Accuracy on real scans has not been measured.

## How it works

```mermaid
flowchart LR
    A[ZED camera] --> B[Filter points<br/>0.3 m to 3 m]
    B --> C[Downsample and<br/>compute features]
    C --> D[Starting guess:<br/>last movement or RANSAC]
    D --> E[Point-to-plane ICP]
    E --> F{Good fit and<br/>realistic movement?}
    F -->|yes| G[Add to map]
    F -->|no| H[Skip frame,<br/>use RANSAC next]
    G --> I[Live viewer]
```

Capture and registration run in separate threads, so the viewer stays on the main thread.

- **Starting guess:** ICP normally starts from the camera's last movement. Every fifth frame, and after any rejected frame, it uses RANSAC on FPFH features instead.
- **Rejecting bad frames:** a frame is skipped if the ICP fitness is below 0.25, or if the camera appears to have moved more than 20 cm or turned more than 20 degrees. One bad frame would otherwise shift every frame after it.
- **Map size:** the map is downsampled to 3 cm once it passes 500,000 points.

All settings are in `config.py`.

## Run it

You need a ZED camera and the [ZED SDK](https://www.stereolabs.com/developers), including its Python package `pyzed`. It was developed with Python 3.12 and pyzed 5.2 on Windows.

```bash
pip install -r requirements.txt
python live_stitcher.py                 # desktop viewer
python live_stitcher.py --viewer dash   # browser viewer
python view_result.py                   # open the saved cloud
```

Move the camera slowly. Press Ctrl+C to stop and save to `output/live_result.ply`.

## Tests

No camera needed:

```bash
python -m pytest -q
```

The main test moves a simulated camera through a made-up scene for 8 frames and checks that the final position is within 3 cm. This is an easy case: the noise is small and the whole scene is visible in every frame.

## Limitations

- Each frame is matched only to the previous one, so small errors build up. There is no loop closure.
- Real scans can show streaks where depth is unreliable at object edges.
- One camera only.

## Files

| File | Purpose |
|---|---|
| `live_stitcher.py` | Main program |
| `frame_capture.py` | Reads and filters camera frames |
| `registration_worker.py` | Aligns each frame to the previous one |
| `map_manager.py` | Stores and saves the combined map |
| `live_visualizer.py` | Desktop and browser viewers |
| `view_result.py` | Opens a saved cloud |
| `desk_registration.ipynb` | Earlier experiment aligning two scans |

## Credits

The notebook and the registration functions are based on the [Open3D](https://www.open3d.org) tutorials ([MIT licence](OPEN3D_LICENSE.txt)). Camera access uses the Stereolabs ZED SDK.
