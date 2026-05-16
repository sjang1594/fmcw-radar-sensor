"""
FMCW Radar - Real-time Range-Doppler Display Widget (Phase 4)
=============================================================
omni.ui window that updates every simulation frame:

  - Range-Doppler map      : jet-colorized image via ByteImageProvider
  - Detection list         : sorted by power, top-8 targets
  - Hit / timing info bar  : ray hits, frame time

Layout (520 x 450):
  +--------------------------------------+
  |  Range-Doppler Map (range -> | vel ^)|
  |  [jet colorized image, 256x128 px]   |
  |  Hits: N  Frame: X.X ms  R:0~60m ... |
  |  Detections:                         |
  |    R= 10.0m  V= +5.0m/s  P=165 dB   |
  |    ...                               |
  +--------------------------------------+
"""

import numpy as np

try:
    import omni.ui as ui
    _UI_OK = True
except ImportError:
    _UI_OK = False


# ── Jet colormap (pure numpy, no matplotlib dependency) ───────────────────────

def _jet_rgba(t: np.ndarray) -> np.ndarray:
    """
    Jet colormap approximation.
    t : float32 array [H, W] in [0, 1]
    Returns: uint8 RGBA array [H, W, 4]
    """
    r = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0.0, 1.0)
    a = np.ones_like(r)
    return (np.stack([r, g, b, a], axis=-1) * 255).astype(np.uint8)


def _resize_nearest(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Nearest-neighbour resize [H_src, W_src] -> [out_h, out_w]."""
    H, W  = arr.shape
    y_idx = (np.linspace(0, H - 1, out_h)).astype(np.int32)
    x_idx = (np.linspace(0, W - 1, out_w)).astype(np.int32)
    return arr[y_idx][:, x_idx]


# ── Widget class ───────────────────────────────────────────────────────────────

class FMCWRadarWidget:
    """
    omni.ui window displaying the live Range-Doppler map and detections.

    Usage:
      widget = FMCWRadarWidget()
      # in tick callback:
      widget.update(rd_map, range_bins, vel_bins, detections, n_hits, frame_ms)
      # on shutdown:
      widget.destroy()
    """

    # Display geometry
    MAP_W   = 256    # RD map display width  [px]
    MAP_H   = 128    # RD map display height [px]
    WIN_W   = 520
    WIN_H   = 460

    def __init__(self):
        self._window   = None
        self._provider = None
        self._info_lbl = None
        self._det_lbl  = None

        if not _UI_OK:
            print("[FMCWRadarWidget] omni.ui unavailable — widget disabled.")
            return

        self._window = ui.Window(
            "FMCW Radar Sensor",
            width=self.WIN_W,
            height=self.WIN_H,
        )
        self._build_ui()
        print("[FMCWRadarWidget] Window created.")

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        with self._window.frame:
            with ui.VStack(spacing=5):

                # Section header
                ui.Label(
                    "Range-Doppler Map  (X = Range, Y = Velocity)",
                    height=20,
                    style={"font_size": 13, "color": 0xFFCCCCCC},
                )

                # RD map image
                self._provider = ui.ByteImageProvider()
                self._seed_blank()
                ui.ImageWithProvider(
                    self._provider,
                    width=self.MAP_W,
                    height=self.MAP_H,
                )

                # Axis legend
                with ui.HStack(height=16):
                    ui.Label(
                        "0 m",
                        style={"font_size": 10, "color": 0xFF888888},
                    )
                    ui.Spacer()
                    ui.Label(
                        "Range ->",
                        style={"font_size": 10, "color": 0xFF888888},
                    )
                    ui.Spacer()
                    ui.Label(
                        "max",
                        style={"font_size": 10, "color": 0xFF888888},
                    )

                # Info line (hits, timing, axes range)
                self._info_lbl = ui.Label(
                    "Waiting for simulation...",
                    height=18,
                    style={"font_size": 12, "color": 0xFF88FF88},
                )

                # Separator line
                ui.Line(height=1, style={"color": 0xFF444444})

                # Detections header
                ui.Label(
                    "Detections  (sorted by power):",
                    height=16,
                    style={"font_size": 12, "color": 0xFFFFCC44},
                )

                # Detections list
                self._det_lbl = ui.Label(
                    "  (no detections yet)",
                    height=160,
                    style={"font_size": 11, "color": 0xFFDDDDDD},
                )

    def _seed_blank(self):
        """Fill provider with a zero-alpha blank image on first build."""
        blank = np.zeros((self.MAP_H, self.MAP_W, 4), dtype=np.uint8)
        self._provider.set_bytes_data(
            blank.flatten().tolist(), [self.MAP_W, self.MAP_H]
        )

    # ── Per-frame update ──────────────────────────────────────────────────────

    def update(
        self,
        rd_map:     np.ndarray,   # [N_dop, N_rng] float32 [dB]
        range_bins: np.ndarray,   # [N_rng] float32 [m]
        vel_bins:   np.ndarray,   # [N_dop] float32 [m/s]
        detections: list,         # [(range_m, vel_mps, power_db), ...]
        n_hits:     int   = 0,
        frame_ms:   float = 0.0,
    ):
        """Refresh widget — call once per simulation frame."""
        if self._window is None or self._provider is None:
            return

        # ── 1. Normalize RD map (percentile clip -> [0,1]) ────────────────────
        lo = float(np.percentile(rd_map,  5))
        hi = float(np.percentile(rd_map, 99))
        t  = np.clip((rd_map.astype(np.float32) - lo) / max(hi - lo, 1.0),
                     0.0, 1.0)

        # ── 2. Resize to display resolution (nearest-neighbour) ───────────────
        #    Flip vertically: top of image = highest velocity (convention)
        t_flip     = np.flipud(t)
        t_resized  = _resize_nearest(t_flip, self.MAP_H, self.MAP_W)
        rgba       = _jet_rgba(t_resized)                    # [H, W, 4] uint8
        self._provider.set_bytes_data(
            rgba.flatten().tolist(), [self.MAP_W, self.MAP_H]
        )

        # ── 3. Info label ─────────────────────────────────────────────────────
        r_max  = float(range_bins[-1]) if len(range_bins) else 0.0
        v_max  = float(np.max(np.abs(vel_bins))) if len(vel_bins) else 0.0
        n_dets = len(detections)
        self._info_lbl.text = (
            f"Hits: {n_hits}  |  {n_dets} detections  |  "
            f"Frame: {frame_ms:.1f} ms  |  R: 0-{r_max:.0f} m  V: +/-{v_max:.1f} m/s"
        )

        # ── 4. Detections list ────────────────────────────────────────────────
        if detections:
            top = sorted(detections, key=lambda x: -x[2])[:8]
            lines = [
                f"  R={r:6.2f} m   V={v:+6.2f} m/s   P={p:.1f} dB"
                for r, v, p in top
            ]
            self._det_lbl.text = "\n".join(lines)
        else:
            self._det_lbl.text = "  (no detections)"

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def destroy(self):
        if self._window is not None:
            self._window.destroy()
            self._window   = None
            self._provider = None
