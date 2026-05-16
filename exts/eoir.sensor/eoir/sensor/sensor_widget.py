"""
EO/IR Dual-Panel Widget
========================
omni.ui window showing two live images side by side:

  ┌──────────────────────────────────────────────────────┐
  │  EO/IR Dual-Modal Sensor  (FLIR Boson + IMX490)      │
  ├────────────────────────┬─────────────────────────────┤
  │  LWIR (thermal)        │  VIS (grayscale)             │
  │  640×512 px            │  640×360 px                  │
  │  [inferno false color] │  [grayscale image]           │
  ├────────────────────────┴─────────────────────────────┤
  │  LWIR: T_min=291K T_max=315K  NETD=40mK  β=0.0004   │
  │  VIS:  lux=1000  SNR=47dB  t_exp=1ms  DR=72dB       │
  └──────────────────────────────────────────────────────┘

ByteImageProvider refresh runs at simulation tick rate.
Graceful no-op when omni.ui is unavailable (standalone).
"""

import numpy as np

try:
    import omni.ui as ui
    _UI_OK = True
except ImportError:
    _UI_OK = False


def _resize_nearest(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Nearest-neighbour resize [H, W, C] or [H, W] → [out_h, out_w, C/scalar]."""
    H, W = arr.shape[:2]
    y_idx = np.linspace(0, H - 1, out_h).astype(np.int32)
    x_idx = np.linspace(0, W - 1, out_w).astype(np.int32)
    return arr[y_idx][:, x_idx]


class EOIRSensorWidget:
    """
    Dual-panel EO/IR display widget.

    Usage:
        widget = EOIRSensorWidget(lwir_params, vis_params)
        # per tick:
        widget.update(lwir_result, vis_result, frame_ms)
        # on shutdown:
        widget.destroy()
    """

    # Display geometry — scaled down for the widget panel
    LWIR_DISP_W = 320
    LWIR_DISP_H = 256
    VIS_DISP_W  = 320
    VIS_DISP_H  = 180
    WIN_W       = 700
    WIN_H       = 540

    def __init__(self, lwir_params, vis_params):
        self._lwir_params = lwir_params
        self._vis_params  = vis_params
        self._window      = None
        self._lwir_prov   = None
        self._vis_prov    = None
        self._info_lbl    = None
        self._frame_count = 0

        if not _UI_OK:
            print("[EOIRSensorWidget] omni.ui unavailable — widget disabled.")
            return

        self._window = ui.Window(
            "EO/IR Dual-Modal Sensor",
            width=self.WIN_W,
            height=self.WIN_H,
        )
        self._build_ui()
        print("[EOIRSensorWidget] Window created.")

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        with self._window.frame:
            with ui.VStack(spacing=4):

                # Header
                ui.Label(
                    "EO/IR Dual-Modal Sensor  (FLIR Boson 640 + Sony IMX490)",
                    height=22,
                    style={"font_size": 14, "color": 0xFFFFCC44},
                )
                ui.Line(height=1, style={"color": 0xFF555555})

                # Two image panels side by side
                with ui.HStack(spacing=8):
                    # ── LWIR panel ──────────────────────────────────────────
                    with ui.VStack(spacing=2):
                        ui.Label(
                            "LWIR  (8–14 µm, inferno false-colour)",
                            height=16,
                            style={"font_size": 11, "color": 0xFF88CCFF},
                        )
                        self._lwir_prov = ui.ByteImageProvider()
                        self._seed_blank(self._lwir_prov,
                                         self.LWIR_DISP_W, self.LWIR_DISP_H)
                        ui.ImageWithProvider(
                            self._lwir_prov,
                            width=self.LWIR_DISP_W,
                            height=self.LWIR_DISP_H,
                        )

                    # ── VIS panel ───────────────────────────────────────────
                    with ui.VStack(spacing=2):
                        ui.Label(
                            "VIS  (grayscale, IMX490 noise model)",
                            height=16,
                            style={"font_size": 11, "color": 0xFF88FF88},
                        )
                        self._vis_prov = ui.ByteImageProvider()
                        self._seed_blank(self._vis_prov,
                                         self.VIS_DISP_W, self.VIS_DISP_H)
                        ui.ImageWithProvider(
                            self._vis_prov,
                            width=self.VIS_DISP_W,
                            height=self.VIS_DISP_H,
                        )

                ui.Line(height=1, style={"color": 0xFF555555})

                # Info bar
                self._info_lbl = ui.Label(
                    "Waiting for simulation...",
                    height=40,
                    style={"font_size": 11, "color": 0xFFCCCCCC},
                )

    @staticmethod
    def _seed_blank(provider, w: int, h: int):
        blank = np.zeros((h, w, 4), dtype=np.uint8)
        provider.set_bytes_data(blank.flatten().tolist(), [w, h])

    # ── Per-frame update ──────────────────────────────────────────────────────

    def update(
        self,
        lwir_result: dict,
        vis_result:  dict,
        frame_ms:    float = 0.0,
    ):
        """Refresh both image panels. Call once per simulation frame."""
        if self._window is None:
            return

        self._frame_count += 1

        # ── LWIR image ────────────────────────────────────────────────────
        lwir_rgba = lwir_result.get("rgba")
        if lwir_rgba is not None and self._lwir_prov is not None:
            resized = _resize_nearest(lwir_rgba, self.LWIR_DISP_H, self.LWIR_DISP_W)
            self._lwir_prov.set_bytes_data(
                resized.flatten().tolist(), [self.LWIR_DISP_W, self.LWIR_DISP_H]
            )

        # ── VIS image ─────────────────────────────────────────────────────
        vis_rgba = vis_result.get("rgba")
        if vis_rgba is not None and self._vis_prov is not None:
            resized = _resize_nearest(vis_rgba, self.VIS_DISP_H, self.VIS_DISP_W)
            self._vis_prov.set_bytes_data(
                resized.flatten().tolist(), [self.VIS_DISP_W, self.VIS_DISP_H]
            )

        # ── Info bar ──────────────────────────────────────────────────────
        if self._info_lbl is not None:
            lp = self._lwir_params
            vp = self._vis_params
            T_min = lwir_result.get("T_min", 0.0)
            T_max = lwir_result.get("T_max", 0.0)
            snr   = vis_result.get("snr_db", 0.0)
            dr_db = 20.0 * np.log10(float(vp.full_well_e) /
                                     max(float(vp.read_noise_e), 1e-9))
            self._info_lbl.text = (
                f"LWIR: T_min={T_min:.0f}K  T_max={T_max:.0f}K  "
                f"NETD={lp.netd_mK:.0f}mK  β={lp.beta:.4f}/m\n"
                f"VIS:  lux={vp.ambient_lux:.0f}  SNR={snr:.1f}dB  "
                f"t_exp={vp.integration_time_s*1e3:.1f}ms  DR={dr_db:.0f}dB  "
                f"| frame {self._frame_count}  {frame_ms:.1f}ms"
            )

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def destroy(self):
        if self._window is not None:
            self._window.destroy()
            self._window    = None
            self._lwir_prov = None
            self._vis_prov  = None
