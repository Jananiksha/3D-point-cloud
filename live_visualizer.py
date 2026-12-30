import time
import threading
import numpy as np
import open3d as o3d
from config import VISUALIZER_REFRESH_MS


class Open3DVisualizer:
    def __init__(self, map_manager):
        self.map_manager = map_manager
        self._running    = False

    def run(self):
        """Must be called from the MAIN thread — Open3D requires it."""
        vis = o3d.visualization.Visualizer()
        vis.create_window("Live Point Cloud Stitching", width=1280, height=720)

        display_pcd = o3d.geometry.PointCloud()
        vis.add_geometry(display_pcd)

        opt = vis.get_render_option()
        opt.point_size            = 1.5
        opt.background_color      = np.array([0.05, 0.05, 0.05])
        opt.show_coordinate_frame = True

        self._running   = True
        camera_was_set  = False 

        while self._running:
            snap = self.map_manager.get_snapshot()

            # ── don't update until we actually have points ────────────
            if len(snap.points) == 0:
                vis.poll_events()
                vis.update_renderer()
                time.sleep(0.05)
                continue

            # ── push new points into the display geometry ─────────────
            display_pcd.points = snap.points
            display_pcd.colors = snap.colors
            vis.update_geometry(display_pcd)

            # ── first time we have points: fit camera to the scene ────
            if not camera_was_set:
                vis.reset_view_point(True)
                camera_was_set = True

            vis.poll_events()
            vis.update_renderer()

            # ── throttle to ~VISUALIZER_REFRESH_MS ────────────────────
            time.sleep(VISUALIZER_REFRESH_MS / 1000.0)

        vis.destroy_window()

    def stop(self):
        self._running = False


# ═══════════════════════════════════════════════════════════
#  OPTION B — Plotly Dash (browser-based, shareable)
# ═══════════════════════════════════════════════════════════

class PlotlyDashVisualizer:
    def __init__(self, map_manager):
        self.map_manager = map_manager

    def run(self):
        import dash
        from dash import dcc, html
        from dash.dependencies import Output, Input
        import plotly.graph_objects as go

        app = dash.Dash(__name__)
        app.layout = html.Div([
            html.H4("Live Point Cloud",
                    style={"fontFamily": "sans-serif", "margin": "12px",
                           "color": "white"}),
            dcc.Graph(id="live-cloud", style={"height": "85vh"}),
            dcc.Interval(id="interval", interval=VISUALIZER_REFRESH_MS),
        ], style={"background": "#0a0a0a"})

        @app.callback(
            Output("live-cloud", "figure"),
            Input("interval", "n_intervals")
        )
        def refresh(_):
            snap = self.map_manager.get_snapshot()
            pts  = np.asarray(snap.points)
            cols = np.asarray(snap.colors)

            if len(pts) == 0:
                return go.Figure(layout=go.Layout(
                    paper_bgcolor="rgb(10,10,10)",
                    plot_bgcolor="rgb(10,10,10)"
                ))

            # sample every 3rd point to keep Dash responsive
            step = 3
            pts_s  = pts[::step]
            cols_s = (cols[::step] * 255).astype(int)
            colors = [f"rgb({r},{g},{b})" for r, g, b in cols_s]

            fig = go.Figure(go.Scatter3d(
                x=pts_s[:, 0], y=pts_s[:, 1], z=pts_s[:, 2],
                mode="markers",
                marker=dict(size=1.2, color=colors, opacity=0.85),
            ))
            fig.update_layout(
                margin=dict(l=0, r=0, b=0, t=0),
                scene=dict(
                    xaxis=dict(showbackground=False, color="white"),
                    yaxis=dict(showbackground=False, color="white"),
                    zaxis=dict(showbackground=False, color="white"),
                    bgcolor="rgb(10,10,10)",
                ),
                uirevision="constant",
                paper_bgcolor="rgb(10,10,10)",
                font_color="white",
            )
            return fig

        print("Open browser at http://127.0.0.1:8050")
        app.run(debug=False, use_reloader=False)
