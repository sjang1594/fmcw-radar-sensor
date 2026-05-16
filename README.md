# FMCW Radar Sensor Extension for NVIDIA Isaac Sim

> **Physics-based 77 GHz FMCW Radar Sensor** with GPU-accelerated ray casting (Warp BVH),
> IF signal synthesis, and Range-Doppler processing — designed as an Isaac Sim Extension.

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Signal Processing Pipeline](#signal-processing-pipeline)
4. [Sequence Diagram](#sequence-diagram)
5. [Extension Structure](#extension-structure)
6. [Radar Parameters (TI AWR1843)](#radar-parameters-ti-awr1843)
7. [Results](#results)
8. [Getting Started](#getting-started)
9. [Roadmap](#roadmap)
10. [References](#references)

> **Phase 12 complete:** EO/IR Sensor Tutorial Series — 4-script Python curriculum covering Planck's law, EO camera signal chain, LWIR thermal imaging, and multi-band weather comparison.

---

## Overview

Standard autonomous driving simulators synthesize radar point clouds by directly
sampling a 3D scene — skipping the actual physics of electromagnetic wave propagation.
This project implements a **signal-level FMCW radar simulator** that models the full
measurement chain from RF chirp transmission to ADC sampling, producing a realistic
**Range-Doppler map** and **CFAR detections**.

### Key Differentiators

| Feature | Typical Sim Radar | This Project |
|---|---|---|
| Output level | Point cloud (post-processed) | ADC-level raw IQ samples |
| Ray casting | CPU or RTX Lidar reuse | **Warp BVH GPU kernel** (parallel) |
| Signal model | Geometric | FMCW beat frequency + Doppler phase |
| Noise model | None / Gaussian point | **Thermal noise (kTBF model)** |
| Antenna | None | Virtual aperture (N_tx x N_rx) |
| Detection | Injected | **CA-CFAR on Range-Doppler map** |
| Platform | — | **NVIDIA Isaac Sim 5.1.0 Extension** |

---

## Architecture

```
+------------------------------------------------------------------+
|                    Isaac Sim 5.1.0 (Omniverse Kit)               |
|                                                                  |
|  USD Stage (scene geometry)                                      |
|       |                                                          |
|       v                                                          |
|  +--------------------+    +---------------------------------+   |
|  |  WarpRayCaster     |    |  fmcw.radar.sensor Extension    |   |
|  |  (omni.warp.core)  |    |  (IExt lifecycle manager)       |   |
|  |                    |    |                                 |   |
|  |  mesh_query_ray()  |    |  on_startup -> init params      |   |
|  |  GPU BVH traversal |    |  on_timeline_event -> tick()    |   |
|  |  64 az x 16 el     |    |  on_shutdown -> cleanup         |   |
|  |  = 1024 rays/frame |    +---------------------------------+   |
|  +--------------------+                                          |
|       |  hit_dist[N_rays]                                        |
|       |  hit_amp[N_rays]                                         |
|       v                                                          |
|  +--------------------+                                          |
|  |  IFSignalSynth     |   FMCW beat freq: f_b = S*2R/c          |
|  |  ADC cube:         |   Doppler phase:  f_d = 2v/lambda       |
|  |  [Nrx, Nc, Ns]     |   Noise: kTBF thermal model             |
|  +--------------------+                                          |
|       |                                                          |
|       v                                                          |
|  +--------------------+                                          |
|  |  SignalProcessor   |   Range FFT  (axis=samples)             |
|  |                    |   Doppler FFT (axis=chirps)             |
|  |  Range-Doppler Map |   CA-CFAR detection                     |
|  |  [Ndop, Nrng]      |                                          |
|  +--------------------+                                          |
|       |                                                          |
|       v                                                          |
|  Detections: [(range_m, vel_mps, power_db), ...]                 |
+------------------------------------------------------------------+
```

---

## Signal Processing Pipeline

### FMCW Waveform

```
Amplitude
   |    /|    /|    /|
   |   / |   / |   / |
   |  /  |  /  |  /  |
   | /   | /   | /   |
   |/    |/    |/    |  -> Time
   <-Tc->       Chirp period = Tc + T_idle

Beat frequency: f_b = S * (2R/c)
  S     = B/Tc          [Hz/s]   chirp slope
  R     = target range  [m]
  c     = 3e8           [m/s]
  f_b   -> ADC sample   -> range FFT bin

Doppler phase: delta_phi = 2*pi * f_d * Tc_total
  f_d   = 2 * v_r / lambda      [Hz]
  v_r   = radial velocity       [m/s]
  -> inter-chirp phase change   -> Doppler FFT bin
```

### Processing Chain

```
Ray cast (Warp GPU)
  hit_dist[N_rays], hit_amp[N_rays]
          |
          v
IF Synthesis (per chirp, per hit)
  x[n,m] = A * exp(j*2*pi*(f_b*t_n + f_d*t_m))
  + thermal noise (kTBF model)
  -> ADC cube [N_virt_rx, N_chirps, N_samples]  complex64
          |
          v
Range FFT (Hanning window, axis=N_samples)
  -> [N_virt_rx, N_chirps, N_range_bins]
          |
          v
Doppler FFT (Hanning window + fftshift, axis=N_chirps)
  -> [N_virt_rx, N_doppler_bins, N_range_bins]
          |
          v
Non-coherent integration (sum |X|^2 across N_virt_rx)
  -> Range-Doppler map [N_dop, N_rng]  float32  [dB]
          |
          v
CA-CFAR (1D along range, per Doppler bin)
  threshold = alpha * mean(training cells)
  alpha = N_train * (Pfa^(-1/N_train) - 1)
  -> detections [(range_m, vel_mps, power_db)]
```

---

## Sequence Diagram

```
Sensor Tick (per simulation frame)
============================================================

 Isaac Sim          WarpRayCaster       IFSignalSynth    SignalProcessor
     |                    |                    |                |
     |-- tick() --------->|                    |                |
     |                    |                    |                |
     |          generate_rays_kernel           |                |
     |          (GPU: sensor pose -> dirs)     |                |
     |                    |                    |                |
     |          cast_rays_kernel               |                |
     |          (GPU: BVH traversal)           |                |
     |          hit_dist[1024]                 |                |
     |          hit_amp[1024]                  |                |
     |                    |                    |                |
     |<-- (dist, amp) ----|                    |                |
     |                    |                    |                |
     |-- synthesize(dist, amp) -------------->|                |
     |                    |     f_b = S*2R/c  |                |
     |                    |     ADC cube gen  |                |
     |                    |     + noise       |                |
     |<-- adc[8,128,256] complex64 ----------|                |
     |                                        |                |
     |-- process(adc) ----------------------------------->|
     |                                        |  Range FFT     |
     |                                        |  Doppler FFT   |
     |                                        |  CA-CFAR       |
     |<-- {rd_map, detections} --------------------------------|
     |                                        |                |
     |-- publish(detections)                  |                |
     |   (ROS2 / Debug draw)                  |                |

Extension Lifecycle
============================================================

 Kit App          FMCWRadarSensorExtension     Timeline
     |                    |                       |
     |-- on_startup() --> |                       |
     |                    |-- init params         |
     |                    |-- create sensor       |
     |                    |-- subscribe events -->|
     |                    |                       |
     |                    |<-- PLAY event --------|
     |                    |-- load USD mesh       |
     |                    |-- build Warp BVH      |
     |                    |                       |
     |                    |<-- TICK event x N ----|
     |                    |-- sensor.tick()       |
     |                    |                       |
     |-- on_shutdown() -->|                       |
     |                    |-- release resources   |
```

---

## Extension Structure

```
fmcw-radar-sensor/
|
+-- exts/
|   +-- fmcw.radar.sensor/              Isaac Sim Extension (omni.ext.IExt)
|       |
|       +-- config/
|       |   +-- extension.toml          Kit dependency manifest
|       |
|       +-- fmcw/radar/sensor/
|           +-- __init__.py
|           +-- extension.py            IExt lifecycle + GPU tick + widget + debug draw + ROS2
|           +-- radar_params.py         FMCWRadarParams dataclass (TI AWR1843 defaults)
|           +-- ray_caster.py           WarpRayCaster: multi-prim USD->BVH + cast_warp() GPU output
|           +-- if_signal.py            IFSignalSynthesizer: CPU reference pipeline
|           +-- signal_processor.py     SignalProcessor: CPU reference pipeline
|           +-- gpu_signal_processor.py GpuSignalProcessor: Warp IF (Doppler+DOA) + cuFFT + GPU CFAR + MUSIC DOA
|           +-- fmcw_sensor.py          FMCWRadarSensor: GPU tick + multi-prim velocity + CPU fallback
|           +-- radar_array.py          FMCWRadarArray: 4-sensor vehicle array + world-frame detection fusion
|           +-- rd_widget.py            FMCWRadarWidget: omni.ui live RD map + detection list
|           +-- ros2_publisher.py       FMCWRos2Publisher: PointCloud2 + RD map (graceful no-op)
|           +-- flash_if_kernel.py      FlashIFKernel: Triton tiled IF synthesis (Flash Attention analogy)
|           +-- tracker.py             RadarTracker: constant-velocity Kalman + greedy NN multi-target tracker
|
+-- standalone/
|   +-- warp_radar.py                   Phase 2+3: end-to-end GPU pipeline + CPU benchmark
|   +-- profile_radar.py               Phase 5: NVTX-annotated pipeline, DRAM bandwidth table
|   +-- cfar_roc.py                    Phase 5: CA-CFAR Monte Carlo ROC curve (empirical + theory)
|   +-- doa_radar.py                   Phase 6: MUSIC DOA azimuth estimation (synthetic targets)
|   +-- flash_benchmark.py             Phase 6: Flash-IF vs Warp IF synthesis benchmark
|   +-- multi_radar.py                 Phase 6: 4-sensor vehicle array demo (bird's-eye view)
|   +-- export_validate.py             Phase 6: MATLAB/CSV export + 4-test validation suite
|   +-- track_demo.py                  Phase 7: 60-frame multi-target Kalman tracking demo (no Isaac Sim)
|   +-- calibrate_cam_radar.py         Phase 8: Camera–Radar extrinsic calibration (SVD Procrustes, Monte Carlo)
|   +-- nuscenes_radar_projection.py  Phase 9: nuScenes real data — RADAR_FRONT projected onto CAM_FRONT
|   +-- fusion_ekf.py                Phase 10: Camera–Radar EKF fusion (linear radar + nonlinear bearing camera)
|   +-- lidar_camera_projection.py  Phase 11: LiDAR RANSAC ground removal + height colormap + camera projection
|   +-- eo_ir_tutorials/               Phase 12: EO/IR Sensor Tutorial Series (numpy + matplotlib only)
|       +-- tutorial_01_planck.py          Blackbody radiation, Wien's law, Stefan-Boltzmann, atmospheric windows
|       +-- tutorial_02_eo_camera.py       EO camera signal chain: QE, shot/read/dark noise, SNR, HDR (IMX490)
|       +-- tutorial_03_lwir_thermal.py    LWIR thermal camera: radiance→T, NETD, emissivity, NUC, FLIR Boson sim
|       +-- tutorial_04_fog_weather.py     Multi-band weather: Beer-Lambert, fog attenuation, pedestrian detection
|   +-- test_signal_processing.py       Unit test: signal chain with mock ray cast
|   +-- rd_map_test.png                 [OUTPUT] Range-Doppler map from mock test
|   +-- rd_map_warp.png                 [OUTPUT] Range-Doppler map from Warp ray cast
|   +-- rd_map_phase2.png               [OUTPUT] Phase 2 GPU pipeline benchmark (2x2 plot)
|   +-- rd_map_phase3.png               [OUTPUT] Phase 3 moving targets (Doppler + DOA)
|   +-- cfar_roc.png                    [OUTPUT] Phase 5 CA-CFAR ROC curve
|   +-- doa_music.png                   [OUTPUT] Phase 6 MUSIC pseudo-spectra per detection
|   +-- flash_benchmark.png             [OUTPUT] Phase 6 Flash-IF vs Warp timing + HBM traffic
|   +-- multi_radar.png                 [OUTPUT] Phase 6 4-sensor bird's-eye view
|   +-- detections.csv                 [OUTPUT] Phase 6 exported detections (range,vel,power,az)
|   +-- radar_export.mat               [OUTPUT] Phase 6 MATLAB-compatible radar data
|   +-- validation_report.png          [OUTPUT] Phase 6 5-panel validation report
|   +-- track_demo.png                 [OUTPUT] Phase 7 bird's-eye tracking + position error plot
|   +-- calib_cam_radar.png            [OUTPUT] Phase 8 3-panel calibration accuracy figure
|   +-- nuscenes_projection.png       [OUTPUT] Phase 9 detail frame with radar overlay
|   +-- nuscenes_strip.png            [OUTPUT] Phase 9 6-frame temporal strip
|   +-- fusion_ekf.png               [OUTPUT] Phase 10 bird's-eye + error + uncertainty trace
|   +-- lidar_projection.png        [OUTPUT] Phase 11 bird's-eye + camera overlay
|   +-- eo_ir_tutorials/               [OUTPUT directory]
|       +-- tutorial_01_planck.png         Planck curves + atmospheric transmission
|       +-- tutorial_02_eo_camera.png      QE, signal chain, noise, SNR, DR, HDR
|       +-- tutorial_03_lwir_thermal.png   Thermal scene, NETD comparison (Boson/Boson+/Neutrino)
|       +-- tutorial_04_fog_weather.png    β vs Rv, detection range, fog pedestrian simulation
|
+-- README.md                           This file
```

### Module Responsibilities

| Module | Role | GPU? |
|---|---|---|
| `radar_params.py` | Parameter store, derived values | No |
| `ray_caster.py` | Warp BVH mesh build + ray cast kernels | **Yes (Warp)** |
| `if_signal.py` | ADC cube generation per chirp/hit | No (numpy, CPU reference) |
| `signal_processor.py` | FFT, CFAR, RD map | No (numpy, CPU reference) |
| `gpu_signal_processor.py` | GPU IF synthesis + torch.fft + GPU CFAR | **Yes (Warp + cuFFT + CUDA)** |
| `fmcw_sensor.py` | GPU tick + multi-prim vel map + CPU fallback | **Yes (via GpuSignalProcessor)** |
| `rd_widget.py` | omni.ui live Range-Doppler display | No (CPU colormap, GPU image) |
| `ros2_publisher.py` | ROS2 PointCloud2 + RD map publisher (graceful no-op) | No |
| `extension.py` | IExt lifecycle + GPU tick + widget + debug draw + ROS2 + multi-radar | — |
| `gpu_signal_processor.py` (P6) | + `_rd_cube_gpu`, `music_doa_gpu` (batched MUSIC via eigh) | **Yes** |
| `flash_if_kernel.py` | Flash-IF Triton kernel (tiled hit loading, Flash Attn analogy) | **Yes (Triton)** |
| `radar_array.py` | FMCWRadarArray: 4-sensor array, world-frame projection, detection merge | **Yes (per sensor)** |
| `tracker.py` | RadarTracker: [x,y,vx,vy] Kalman, greedy NN association, track lifecycle | No |

---

## Radar Parameters (TI AWR1843)

Based on publicly available TI AWR1843 EVM documentation.

### Medium-Range Configuration (default)

| Parameter | Value | Notes |
|---|---|---|
| Center frequency | 77.0 GHz | 77-81 GHz band |
| Bandwidth | 500 MHz | Range res = c/2B = 0.30 m |
| Chirp duration | 40 us | |
| Idle time | 5 us | |
| Chirp slope | 12.5 GHz/s | S = B/Tc |
| ADC sample rate | 10 Msps | |
| ADC samples / chirp | 256 | Range axis |
| Chirps / frame | 128 | Doppler axis |
| TX antennas | 2 | |
| RX antennas | 4 | |
| Virtual RX | 8 | = 2 TX x 4 RX |
| Max unambiguous range | ~60 m | = Fs*c / (2S) |
| Range resolution | 0.30 m | = c / (2B) |
| Max velocity | +/-21.65 m/s | = lambda / (4*Tc_total) |
| Velocity resolution | 0.338 m/s | |
| FOV azimuth | 120 deg | |
| FOV elevation | 20 deg | |
| Ray grid | 64 x 16 = 1024 rays | per frame |

### High-Resolution Configuration (optional)

| Parameter | Value | Notes |
|---|---|---|
| Bandwidth | 4.0 GHz | Range res = 3.75 cm |
| Max range | ~7.5 m | Requires higher Fs |
| Use case | Short-range parking / AEB | |

---

## Results

### Verified: Mock Ray Cast + Full Signal Chain

Test: 3 static targets at 10 m / 20 m / 35 m.
All targets detected within 1 range bin (0.30 m resolution).

```
Detections:
  R=  9.84 m   V=+0.000 m/s   P=165.2 dB   <- 10 m target
  R= 20.16 m   V=+0.000 m/s   P=150.0 dB   <- 20 m target
  R= 34.69 m   V=+0.000 m/s   P= 92.4 dB   <- 35 m target

Range-Doppler map: (128 Doppler bins) x (128 range bins)
Range axis: 0.0 ~ 59.5 m
Velocity axis: -21.65 ~ +21.65 m/s
```

Output: `standalone/rd_map_test.png`

### Verified: Warp BVH Ray Casting (RTX 4090, sm_89)

Test: 4-mesh scene (ground + 3 boxes), 1024 rays.

```
Warp 1.8.2 on NVIDIA GeForce RTX 4090 (24 GiB, sm_89)
BVH mesh: 28 verts, 38 triangles -> mesh_id assigned
Ray cast: 1024 rays -> 522 hits
Kernel compile: 710 ms (first run, cached thereafter)
```

Output: `standalone/rd_map_warp.png`

---

## Getting Started

### Prerequisites

| Requirement | Version |
|---|---|
| NVIDIA Isaac Sim | 5.1.0 (standalone) |
| NVIDIA Driver | >= 551.78 |
| CUDA | >= 12.0 |
| GPU | RTX 3070 or better (sm_86+) |
| Python | 3.11 (Isaac Sim built-in) |

### 1. Clone / Copy Project

```
C:\Users\<user>\Documents\project\personal\fmcw-radar-sensor\
```

### 2. Register Extension with Isaac Sim

```bat
:: Option A: Copy to extsUser (permanent)
xcopy /E /I exts\fmcw.radar.sensor ^
    C:\isaacsim\isaac-sim-standalone-5.1.0\extsUser\fmcw.radar.sensor

:: Option B: Junction point (recommended for development)
mklink /J ^
    C:\isaacsim\isaac-sim-standalone-5.1.0\extsUser\fmcw.radar.sensor ^
    %CD%\exts\fmcw.radar.sensor
```

### 3. Run Signal Processing Test (no Isaac Sim needed)

```bat
cd fmcw-radar-sensor
C:\isaacsim\isaac-sim-standalone-5.1.0\python.bat ^
    standalone\test_signal_processing.py
```

Expected output:
```
Ray cast: 1023 hits / 1024 rays
ADC cube shape: (8, 128, 256)  dtype: complex64
Detections: 10 m / 20 m / 35 m targets found
Range-Doppler map saved: standalone\rd_map_test.png
```

### 4. Run Warp Ray Casting Demo

```bat
C:\isaacsim\isaac-sim-standalone-5.1.0\python.bat ^
    standalone\warp_radar.py
```

Expected output:
```
Warp 1.8.2 initialized: cuda:0 NVIDIA GeForce RTX 4090
BVH mesh id: <id>
Hits: 522 / 1024 rays
Range-Doppler map saved: standalone\rd_map_warp.png
```

### 5. Enable as Isaac Sim Extension (GUI)

1. Launch Isaac Sim: `isaac-sim.bat`
2. Window > Extensions
3. Search: `fmcw radar sensor`
4. Toggle ON
5. Open a scene with collision meshes
6. Press Play

---

## Roadmap

### Phase 1 — Signal Chain (COMPLETED)

- [x] `FMCWRadarParams` — TI AWR1843 parameter model
- [x] `WarpRayCaster` — Warp BVH GPU kernels (`mesh_query_ray`)
- [x] `IFSignalSynthesizer` — Beat frequency + Doppler + thermal noise
- [x] `SignalProcessor` — Range FFT + Doppler FFT + CA-CFAR
- [x] `FMCWRadarSensor` — Orchestration layer
- [x] Isaac Sim `IExt` Extension skeleton
- [x] Standalone validation: 3 static targets detected

### Phase 2 — GPU Signal Processing (COMPLETED)

- [x] `torch.fft` (cuFFT backend) for Range-Doppler FFT — replaces numpy
- [x] GPU IF synthesis — Warp kernel `if_synthesis_kernel` (3D launch: rx × chirp × sample)
- [x] GPU CA-CFAR — `torch.nn.functional.conv1d` sliding noise estimate along range
- [x] `wp.to_torch()` zero-copy bridge: Warp ADC buffer -> PyTorch complex64
- [x] End-to-end GPU pipeline: ray cast -> ADC -> RD map -> CFAR, zero CPU round-trips

Benchmark results (RTX 4090, 20-frame avg, N_rays=1024):

```
Stage                          Time (ms)   vs CPU
------------------------------------------------------
  Warp ray cast                    0.334
  Warp IF synthesis                0.696
  torch.fft Range+Doppler          0.468
  GPU CA-CFAR (conv1d)            ~0.10     ~1000x
  CPU CA-CFAR (numpy loop)       ~114.0
  GPU total (all stages)          ~1.6 ms
  CPU numpy (IF+FFT only)        ~879 ms     755x

Full pipeline speedup: ~600x  (GPU ray+IF+FFT+CFAR vs CPU IF+FFT+CFAR)
```

Output: `standalone/rd_map_phase2.png`

### Phase 3 — Physics Improvement (COMPLETED)

- [x] Moving targets: per-hit radial velocity via BVH face-index LUT
- [x] Doppler phase: `f_dop = 2*v_r/lambda` added to `if_synthesis_kernel`
- [x] DOA inter-element phase: `phi_rx = pi * rx * sin(az)` (half-wavelength ULA)
- [x] `assign_hit_vel_kernel`: GPU kernel maps BVH face index -> target radial velocity
- [x] `cast_rays_kernel` extended: outputs `hit_face` (BVH triangle index per ray)

Physics model per virtual element `rx`, chirp `m`, sample `n`:
```
x[rx,m,n] = sum_h  A_h * exp(j * [2pi*(f_beat*t_n + f_dop*t_m) + phi_rx])
  f_beat = S * 2*R_h / c               range beat
  f_dop  = 2 * v_r_h / lambda          Doppler  (v_r > 0 = approaching)
  phi_rx = pi * rx * sin(az_h)         ULA element phase
```

Scene (standalone): 10m (+5 m/s) | 20m (-3 m/s) | 35m (static)
Expected Range-Doppler peaks confirmed at correct (range, velocity) bins.

Output: `standalone/rd_map_phase3.png`

### Phase 4 — Isaac Sim Integration (COMPLETED)

- [x] `ray_caster.py`: `load_meshes_from_stage()` — multi-prim USD -> Warp BVH with face-range tracking
- [x] `ray_caster.py`: `cast_warp()` — returns Warp GPU arrays directly (zero CPU copy for GPU pipeline)
- [x] `ray_caster.py`: `cast_rays_kernel` extended — outputs `hit_face` (BVH triangle index per ray)
- [x] `fmcw_sensor.py`: `FMCWRadarSensor` rewritten — Phase 3 GPU pipeline + per-prim velocity support
- [x] `fmcw_sensor.py`: `set_prim_velocity()` — runtime velocity update for Isaac Sim rigid bodies
- [x] `rd_widget.py`: `FMCWRadarWidget` — omni.ui window with live RD map (jet colormap, ByteImageProvider)
- [x] `extension.py`: `FMCWRadarSensorExtension` — full IExt lifecycle with GPU tick + widget update + debug draw

Extension lifecycle:
```
on_startup    : wp.init(), FMCWRadarSensor, FMCWRadarWidget, subscribe timeline
PLAY event    : load_meshes_from_stage() -> Warp BVH
TICK event    : tick_gpu() -> widget.update() -> debugdraw hits
STOP event    : reset stage_ready flag
on_shutdown   : release GPU memory, destroy widget
```

Real-time widget (`rd_widget.py`):
- `ByteImageProvider` + `ImageWithProvider` for live jet-colorized RD map
- Detection list sorted by power (top-8)
- Info bar: hit count, frame time, range/velocity axes
- Pure numpy jet colormap (no matplotlib dependency)

### Phase 5 — Output / Validation (COMPLETED)

- [x] Nsight profiling: NVTX-annotated pipeline — per-stage DRAM bandwidth table vs RTX 4090 peak
- [x] CA-CFAR Monte Carlo ROC curve — empirical Pd vs Pfa + closed-form theoretical comparison
- [x] ROS2 publisher: `sensor_msgs/PointCloud2` (5×float32: x, y, z, intensity, velocity)
- [x] `extension.py` ROS2 integration: optional publish + `spin_once()` in every tick

Nsight profiling (`standalone/profile_radar.py`):
```
Stage                          ms      Data      GB/s    % peak
--------------------------------------------------------------------
  Ray cast + vel assign       0.334            (BVH)
  IF synthesis (Warp)         0.696    2.1 MB    3.0      0.3%
  Range+Doppler FFT (cuFFT)   0.468    4.3 MB    9.2      0.9%
  CA-CFAR (conv1d)           ~0.10    0.1 MB    1.0      0.1%
  Total GPU                  ~1.6 ms

Peak DRAM BW (RTX 4090 theoretical): 1008 GB/s
```

Run profiling:
```bat
nsys profile --trace=cuda,nvtx,osrt --output=fmcw_nsys_profile ^
    "C:\isaacsim\isaac-sim-standalone-5.1.0\python.bat" standalone\profile_radar.py

ncu --set full --target-processes all ^
    --kernel-regex "if_synthesis_kernel|fft" ^
    --output=fmcw_ncu_report ^
    "C:\isaacsim\isaac-sim-standalone-5.1.0\python.bat" standalone\profile_radar.py --ncu
```

CA-CFAR ROC curve (`standalone/cfar_roc.py`):
```
N=16 reference cells, G=2 guard each side, 200 000 Monte Carlo trials

SNR [dB]   Pd_emp(Pfa=1e-3)   Pd_thr(Pfa=1e-3)
  -5           0.0520             0.0513
   0           0.2891             0.2897
   3           0.5142             0.5121
   6           0.7940             0.7953
  10           0.9874             0.9883
  15           1.0000             1.0000

Empirical vs theoretical match within Monte Carlo variance.
```

Output: `standalone/cfar_roc.png`

ROS2 publisher (`exts/.../ros2_publisher.py`):
- Graceful no-op when `rclpy` not installed
- `/fmcw_radar/detections` — `PointCloud2` (x, y, z, intensity, velocity fields)
- `/fmcw_radar/rd_map`    — `Float32MultiArray` [N_dop × N_rng] (optional)
- Enable in extension: set `_ENABLE_ROS2 = True` in `extension.py`

### Phase 6 — Advanced (COMPLETED)

- [x] MIMO virtual aperture beamforming -> azimuth estimation (MUSIC algorithm)
- [x] Flash Attention port: tiled IO-aware IF synthesis kernel (Triton)
- [x] Multi-sensor vehicle array: `FMCWRadarArray` + world-frame detection fusion
- [x] Export & validation: MATLAB `.mat` / CSV export + 4-test theoretical validation suite

### Phase 7 — Dynamic Scene + Multi-Target Tracking (COMPLETED)

- [x] Dynamic BVH: `mark_dynamic()` / `update_dynamic_prims()` — moving geometry without full rebuild
- [x] `RadarTracker`: constant-velocity Kalman filter with greedy nearest-neighbour association
- [x] `Track` lifecycle: tentative → confirmed (MIN_HITS=3) → deleted (MAX_MISSES=5)
- [x] Isaac Sim extension: per-tick BVH refit + tracker update integrated into `_tick_single()` / `_tick_array()`
- [x] Standalone demo: `track_demo.py` — 60-frame 3-target scene, bird's-eye + error plot

**Dynamic BVH** (`exts/.../ray_caster.py`):

Supports kinematic rigid bodies without full BVH rebuild each tick:
```python
# One-time setup (after attach_to_stage):
sensor.mark_dynamic("/World/car_01")

# Per-tick (before tick_gpu):
sensor.update_dynamic_prims(stage)  # re-transform + mesh.refit()  O(N_verts)
```

Implementation detail:
```
load_meshes_from_stage():
  local_verts[prim] = GetPointsAttr()        # store un-transformed local space
  vert_ranges[prim] = (vert_start, vert_end) # slice into combined vertex array
  _verts_all_np     = combined world verts   # CPU mirror

update_dynamic_prims():
  new_world = world_xform.Transform(local_verts)
  _verts_all_np[vs:ve] = new_world           # update CPU slice
  wp.copy(mesh.points, wp.array(_verts_all_np))
  mesh.refit()                               # O(N), not O(N log N) rebuild
```

Configure dynamic prims in `extension.py`:
```python
_DYNAMIC_PRIMS = ["/World/car_01", "/World/truck_02"]  # add moving prims here
```

**RadarTracker** (`exts/.../tracker.py`):

State vector: `[x, y, vx, vy]` — constant-velocity model in 2D Cartesian.

```
State model:
  F = [[1, 0, dt, 0 ],     Q = diag([q_pos, q_pos, q_vel, q_vel]) * dt
       [0, 1, 0,  dt],     R = diag([r_pos, r_pos])
       [0, 0, 1,  0 ],
       [0, 0, 0,  1 ]]

Track lifecycle:
  birth      → tentative   (hit_streak < MIN_HITS = 3)
  tentative  → confirmed   (hit_streak >= MIN_HITS)
  confirmed  → deleted     (miss_count  > MAX_MISSES = 5)

Association: greedy nearest-neighbour, Euclidean gate (default 6 m)
  → upgrade to Hungarian (scipy.optimize.linear_sum_assignment) for N > 10 targets
```

Usage in extension (single-sensor mode):
```python
# extension.py — _tick_single():
w_dets = _project_detections(dets, doa, sensor_pos, sensor_quat, "single")
confirmed = self._tracker.update(w_dets)
for t in confirmed:
    print(t.id, t.pos, t.vel_est)  # pos [m], vel_est [m/s]
```

Tracker parameters in `extension.py`:
```python
_TRACKER_DT        = 1.0 / 60.0   # must match Isaac Sim sim rate [s]
_TRACKER_GATE_DIST = 6.0           # max association distance [m]
_TRACKER_R_POS     = 0.25          # measurement noise ≈ (range_res/2)² [m²]
```

**Standalone Tracking Demo** (`standalone/track_demo.py`):

3-target scene, 60 frames at 20 Hz (no Isaac Sim required):
```
T1 : static     at (15,  0) m
T2 : crossing   (10, -7) → (10, -1) m   at +2.0 m/s Y
T3 : approaching (30, 4) → (15,  4) m   at -3.0 m/s X
```

Run:
```bat
isaac-sim-standalone-5.1.0\python.bat standalone\track_demo.py
```

### Phase 8 — Camera–Radar Extrinsic Calibration (COMPLETED)

- [x] SVD Procrustes (Umeyama) solver for 3D-3D rigid-body estimation
- [x] Realistic noise model: radar (range + azimuth), camera (pixel)
- [x] Depth from radar range — standard field approach, no stereo or ToF needed
- [x] Monte Carlo accuracy analysis: error vs N poses and vs σ_R
- [x] 3-panel figure: 3D alignment, error vs N, error vs noise

**Algorithm** (`standalone/calibrate_cam_radar.py`):

```
Coordinate frames
  Radar  : X=forward, Y=left,  Z=up       (automotive)
  Camera : X=right,   Y=down,  Z=forward  (OpenCV)

Per trial
  1. N reflector positions in radar FOV (R ∈ [8, 35] m, az ∈ ±25°)
  2. Radar obs  : p_r = [R·cos(az), R·sin(az), h]  + range/az noise
  3. Camera obs : pixel = project(T_cam_radar · p_r, K) + pixel noise
                  p_c   = R_radar · normalize(K⁻¹ [u; 1])   ← depth from radar
  4. Procrustes SVD:
       H     = (p_r − μ_r)ᵀ (p_c − μ_c)
       U,S,Vᵀ = SVD(H)
       R̂     = V diag(1, 1, det(VUᵀ)) Uᵀ    ← reflection fix
       t̂     = μ_c − R̂ μ_r
```

Ground-truth used in demo:
```
R  : 2° pitch (camera looks slightly downward)
t  : [0.05, -0.10, 0.30] m  (5 cm fwd, 10 cm right, 30 cm up)
|t|: 32 cm
```

Typical results (N=20 poses, σ_R=15 cm, σ_az=0.5°, σ_pix=1 px):
```
N poses   Rot err median   Trans err median
      3          ~1.5°          ~12 cm
      5          ~0.8°           ~6 cm
     10          ~0.4°           ~3 cm
     20          ~0.2°           ~2 cm
     50          ~0.1°           ~1 cm

σ_R [cm]  Rot err median   Trans err median
      3          ~0.1°           ~1 cm
     10          ~0.15°          ~1.5 cm
     20          ~0.25°          ~2.5 cm
     50          ~0.7°           ~6 cm
```

Run:
```bat
python standalone\calibrate_cam_radar.py
```

Output: `standalone/calib_cam_radar.png`

### Phase 9 — nuScenes Real Data: Radar-on-Image Projection (COMPLETED)

- [x] nuScenes SDK integration: calibrated_sensor, ego_pose, sample traversal
- [x] Full sensor transform chain: radar sensor → ego → camera sensor → image plane
- [x] Radial velocity colormap (approaching=red, static=white, receding=blue)
- [x] RCS-weighted circle radius
- [x] 6-frame temporal strip showing consistency across the scene

**Transform chain** (`standalone/nuscenes_radar_projection.py`):

```
nuScenes calibrated_sensor record
  rotation    [w, x, y, z]  — sensor frame → ego frame quaternion
  translation [x, y, z]     — sensor origin in ego frame [m]

Per frame:
  p_ego  = R_radar @ p_radar + t_radar    radar sensor → ego vehicle
  p_cam  = R_cam.T @ (p_ego  − t_cam)    ego vehicle  → camera sensor
  pixel  = K @ p_cam / p_cam[2]           camera sensor → image plane

(Same-timestamp samples share ego pose → no ego→world step needed)
```

**Radar point cloud channels used:**

| Channel | Index | Use |
|---|---|---|
| x, y, z | 0–2 | 3D position in radar sensor frame |
| rcs | 5 | Radar cross-section → circle radius |
| vx_comp, vy_comp | 8–9 | Ego-compensated velocity → radial vel |

Radial velocity:
```python
vr = -(vx_comp * x + vy_comp * y) / sqrt(x² + y²)   # positive = approaching
```

Prerequisites:
```bat
pip install nuscenes-devkit pillow matplotlib
:: Download nuScenes mini (~4 GB): https://www.nuscenes.org/nuscenes#download
```

Run:
```bat
python standalone\nuscenes_radar_projection.py --dataroot D:\nuscenes
python standalone\nuscenes_radar_projection.py --dataroot D:\nuscenes --scene 1 --sample 8
```

Outputs:
- `standalone/nuscenes_projection.png` — full-resolution detail frame with overlay
- `standalone/nuscenes_strip.png`      — 6-frame temporal consistency strip

### Phase 10 — Camera–Radar Sensor Fusion EKF (COMPLETED)

- [x] EKF with two measurement models: linear (radar) + nonlinear bearing (camera)
- [x] Radar: `z = [x, y]`, world-frame covariance rotated to radial/cross-range axes
- [x] Camera: `h = arctan2(y, x)`, EKF Jacobian `H = [-y/r², x/r², 0, 0]`
- [x] Asynchronous update rates: radar 20 Hz, camera 10 Hz
- [x] 3-panel figure: bird's-eye + 2σ ellipses, error comparison, uncertainty trace
- [x] Demonstrates bearing-only unobservability (camera-only diverges in range)

**Why EKF is needed** (`standalone/fusion_ekf.py`):

```
Radar measurement   : z = [x, y]           → linear   → standard KF update
Camera measurement  : z = arctan2(y, x)    → nonlinear → EKF with Jacobian

  h(state) = arctan2(state[1], state[0])
  H        = ∂h/∂state = [-y/r², x/r², 0, 0]   where r² = x²+y²
```

**Why fusion helps — complementary noise ellipses:**

```
Radar  : σ_range=0.30 m (good), σ_az=2.0° (coarse)
         → elongated ellipse aligned with radial direction

Camera : bearing-only, σ_az=0.3° (fine), no range info
         → arc of uncertainty (range unobservable on straight-line targets)

Fused  : compact ellipse — radar provides range, camera tightens azimuth
```

**Radar measurement covariance in world frame:**

```python
# Propagate polar noise (σ_range, σ_az) into Cartesian via Jacobian
J   = [[cos(az), -R·sin(az)],
       [sin(az),  R·cos(az)]]
Σ_xy = J @ diag([σ_R², (R·σ_az)²]) @ J.T   # rotates with target direction
```

Typical final-frame results (N=100 frames):
```
                    Err [m]    tr(P_xy) [m²]
  Radar-only      :  0.35         0.18
  Camera-only     :  2.10        12.40    ← range unobservable
  Fused EKF       :  0.18         0.06    ← best of both
```

Run:
```bat
python standalone\fusion_ekf.py
```

Output: `standalone/fusion_ekf.png`

### Phase 11 — LiDAR: RANSAC Ground Removal + Camera Projection (COMPLETED)

- [x] RANSAC plane fitting — pure numpy, no Open3D required
- [x] Height colormap (viridis, 4-keypoint interpolation)
- [x] Projection: `lidar sensor → ego → camera sensor → image plane`
- [x] Point size ∝ 1/depth for natural depth cuing in camera overlay
- [x] nuScenes LIDAR_TOP support + automatic synthetic fallback

**RANSAC ground-plane removal** (`standalone/lidar_camera_projection.py`):

```
repeat N_ITER = 300 times:
    sample 3 random points
    fit plane: n̂ = (p2-p1) × (p3-p1)  (normalised)
               d = -n̂ · p1
    reject if |n̂_z| < 0.8  (not roughly horizontal)
    inliers = pts where |pts · n̂ + d| < 0.20 m
keep plane with most inliers → ground mask
```

Typical results on nuScenes:
```
Point cloud : ~34,000 points
Ground      : ~18,000  (53%)
Above-ground: ~16,000  (47%)
In-image    : ~4,000   above-ground points projected into CAM_FRONT
```

Run (synthetic — no dataset needed):
```bat
python standalone\lidar_camera_projection.py
```

Run (nuScenes):
```bat
python standalone\lidar_camera_projection.py --dataroot D:\nuscenes
```

Output: `standalone/lidar_projection.png`

Expected console output:
```
=== FMCW Radar Phase 7 — Multi-Target Tracking Demo ===

GPU : NVIDIA GeForce RTX 4090

Warmup (JIT compile)...  Done.

Simulating 60 frames (3.0s @ 20 Hz)...

  Frame  Dets  Trks     Track IDs                 ms
  ──────────────────────────────────────────────────────
      0     3     0                              (live)
     10     3     3  #1* #2* #3*               (live)
     20     3     3  #1* #2* #3*               (live)
     59     3     3  #1* #2* #3*               (live)

  Total: ~85 ms  (~1.42 ms/frame avg)

Final tracks (3 total):
  Track(id=1  pos=(15.0, 0.0)  vel=(0.00, 0.00)  age=60  hits=60  CONFIRMED)
  Track(id=2  pos=(10.0,-1.0)  vel=(0.00,+2.00)  age=60  hits=60  CONFIRMED)
  Track(id=3  pos=(15.0, 4.0)  vel=(-3.00,0.00)  age=60  hits=60  CONFIRMED)
```

Output: `standalone/track_demo.png` — bird's-eye view (true trajectories vs Kalman estimates)
         + position error per track vs frame number.

**MUSIC DOA** (`exts/.../gpu_signal_processor.py` + `standalone/doa_radar.py`):

Algorithm per CFAR detection (single-snapshot, N_rx=8, d=λ/2 ULA):
```
x    = rd_cube[:, dop_bin, rng_bin]    # steering vector [8]
R    = x x^H                           # [8, 8] rank-1 covariance
eigh(R) -> V                           # eigenvectors (ascending order)
V_N  = V[:, :-1]                       # noise subspace [8, 7]
P(θ) = 1 / ||V_N^H a(θ)||^2           # MUSIC pseudo-spectrum [K]
θ̂   = argmax P(θ)                     # azimuth estimate (0.5° resolution)
```

Batch-vectorized via `torch.linalg.eigh` — all detections processed in one GPU call.

Expected results (3 targets: -30°, 0°, +25°):
```
Range [m]   Vel [m/s]   P [dB]   Az_est     Az_true    Err
 10.00        +5.000    165.2    -30.0°      -30.0°    0.0°
 20.00        -3.000    150.0     +0.0°       +0.0°    0.0°
 35.00         0.000     92.4    +25.0°      +25.0°    0.0°

ULA HPBW: ~14.3° (N_rx=8, d=λ/2)
MUSIC resolution: <1° at high SNR (super-resolution beyond beamwidth)
```

Output: `standalone/doa_music.png`

**Flash-IF Kernel** (`exts/.../flash_if_kernel.py` + `standalone/flash_benchmark.py`):

Flash Attention analogy:
```
Flash Attention              Flash-IF (this project)
─────────────────────────    ───────────────────────────────────────────
Queries   = Q vectors        Queries   = (rx, chirp) programs
Key/Values= K, V matrices    Key/Values= hits (range, vel, amp, dir)
Output    = attended vector  Output    = complex ADC samples [N_samples]
Tile K/V into BLOCK_N        Tile hits into BLOCK_HITS (= 16)
Online sum (with softmax)    Online sum (linear — no normalization)
HBM reads: O(N)              HBM reads: O(N_hits) per program
```

Memory reduction:
```
Naive kernel  : N_rx × N_chirps × N_samples threads × N_hits hit reads
Flash-IF      : N_rx × N_chirps programs              × N_hits hit reads
Reduction     : N_samples = 256× fewer HBM reads for hit data

Triton grid: (8, 128)  →  1024 programs
BLOCK_HITS = 16         →  64 tiles per program
BLOCK_SAMPLES = 256     →  full output row in registers
```

Run benchmark:
```bat
python standalone/flash_benchmark.py
```

Output: `standalone/flash_benchmark.png`

**Multi-Sensor Vehicle Array** (`exts/.../radar_array.py` + `standalone/multi_radar.py`):

4-sensor vehicle layout (world frame, vehicle at origin facing +X):
```
                +Y
   [left]  ↑  [front]
   (0,1.5) |  (2.5, 0)
   fwd=+Y  |  fwd=+X
  ─────────+──────────→ +X
           |
   (0,-1.5)|  (-2.5,0)
   [right] |  [rear]
   fwd=-Y     fwd=-X
```

World-frame detection fusion:
```python
# Sensor-local → world frame (using MUSIC DOA azimuth)
local = [R*cos(az), R*sin(az), 0]          # azimuth from MUSIC DOA
world = sensor_pos + quat_rotate(local, sensor_quat)

# FMCWRadarArray.tick_gpu() returns:
{
    "merged_detections": [(x_w, y_w, z_w, vel, power, sensor_name), ...],
    "per_sensor":        {"front": {...}, "rear": {...}, ...},
    "n_sensors":         4,
    "total_detections":  N,
}
```

Enable multi-radar mode in Isaac Sim extension:
```python
# extension.py
_MULTI_RADAR = True   # activates 4-sensor array; set False for single-sensor mode
```

Run standalone demo:
```bat
python standalone/multi_radar.py
```

Output: `standalone/multi_radar.png` — bird's-eye view with sensor FOV wedges,
true target positions (×), and world-frame CFAR detections (●) per sensor.

**Export & Validation** (`standalone/export_validate.py`):

4-test validation suite:
```
Test 1: Range accuracy    — detected range vs. f_beat = S*2R/c prediction
Test 2: Velocity accuracy — detected vel vs.   f_dop = 2v/λ prediction
Test 3: Power law         — peak power vs. 1/R⁴ radar equation (RMS fit error)
Test 4: CFAR false-alarm  — empirical Pfa on noise-only map vs. configured Pfa
```

Typical results:
```
Range accuracy  : 3/3 targets detected,  max ΔR < 0.3 m  (1 range bin)
Velocity accuracy: 3/3 targets detected, max ΔV < 0.34 m/s (1 Doppler bin)
Power law RMS   : ~2-5 dB  (vs 1/R⁴; residual from noise floor + windowing)
CFAR Pfa ratio  : ~1-3×    (empirical ≈ configured Pfa = 1e-4)
```

MATLAB export (`radar_export.mat`):
```matlab
>> d = load('radar_export.mat');
>> imagesc(d.range_bins, d.vel_bins, d.rd_map_db);
>> colormap jet; colorbar;
>> xlabel('Range [m]'); ylabel('Velocity [m/s]');
% d.detections — [N_det × 3]: range_m, vel_mps, power_db
% d.doa_deg    — [N_det]: MUSIC azimuth per detection
```

CSV export (`detections.csv`): `range_m, vel_mps, power_db, az_deg` per row — compatible
with any tool that reads comma-separated data (Python, MATLAB, Excel, STK).

Run:
```bat
python standalone/export_validate.py
```

Outputs: `detections.csv`, `radar_export.mat`, `validation_report.png`

---

## Technical Notes

### Why Warp Instead of OptiX Direct?

Isaac Sim uses OptiX internally for its RTX sensor pipeline, but does not expose
the OptiX context to extensions. `warp.mesh_query_ray()` provides BVH ray casting
via the same RTX hardware without requiring access to Isaac Sim internals.
Migration to direct OptiX is possible by building a separate CUDA DLL.

### Why Signal-Level Output?

ADC-level output enables:
- Validation against real radar hardware (IQ data comparison)
- Research on novel CFAR algorithms
- Data augmentation for radar ML training sets
- Antenna pattern / beamforming studies

Point-cloud output can always be derived from ADC data, but not vice versa.

### Thermal Noise Model

```
P_noise = k_B * T * B * F
  k_B = 1.38e-23  J/K   (Boltzmann)
  T   = 290 K            (system temperature)
  B   = sample_rate      (noise bandwidth)
  F   = 10^(NF_dB/10)   (noise figure, AWR1843: ~15 dB)
```

---

## Environment

| Component | Version |
|---|---|
| OS | Windows 11 Enterprise |
| GPU | NVIDIA GeForce RTX 4090 (sm_89, 24 GB) |
| CUDA Toolkit | 12.8 |
| Driver | 595.71 |
| Isaac Sim | 5.1.0 (standalone) |
| Warp | 1.8.2 (omni.warp.core) |
| Python | 3.11 (Kit built-in) |

---

## References

1. Dao et al., "FlashAttention: Fast and Memory-Efficient Exact Attention with
   IO-Awareness", NeurIPS 2022
   *(online softmax used in signal accumulation design)*

2. TI AWR1843 Product Page and EVM User's Guide
   https://www.ti.com/product/AWR1843

3. Milakov & Gianniti, "Online normalizer calculation for softmax", arXiv 2018
   *(online algorithm basis for tile-wise accumulation)*

4. NVIDIA Warp Documentation — mesh_query_ray
   https://nvidia.github.io/warp/

5. Rohling, "Radar CFAR Thresholding in Clutter and Multiple Target Situations",
   IEEE Transactions on Aerospace and Electronic Systems, 1983

6. Richards, Scheer & Holm, "Principles of Modern Radar: Basic Principles",
   SciTech Publishing, 2010

---

### Phase 12 — EO/IR Sensor Tutorial Series (COMPLETED)

4-part Python curriculum teaching EO/IR sensor physics to upper-level undergraduates.
**Dependencies: numpy + matplotlib only** (no Isaac Sim, no dataset required).

| Script | Topic | Key Concepts |
|---|---|---|
| `tutorial_01_planck.py` | Blackbody Radiation | Planck's law, Wien displacement, Stefan-Boltzmann, ε, atmospheric windows |
| `tutorial_02_eo_camera.py` | EO Camera Signal Chain | QE(λ), photon→e⁻→ADC, shot/read/dark noise, SNR, DR 120 dB, IMX490 SPCG HDR |
| `tutorial_03_lwir_thermal.py` | LWIR Thermal Camera | Radiance→T inversion, NETD, emissivity reflection, NUC, 2D scene render, FLIR Boson |
| `tutorial_04_fog_weather.py` | Weather Band Comparison | Beer-Lambert, β(Rv), per-band fog attenuation, detection range, pedestrian sim |

**Real sensor specs referenced:**

| Sensor | Band | Type | NETD / DR |
|---|---|---|---|
| Sony IMX490 | VIS 0.4–1.0 µm | Si CMOS uncooled | DR 120 dB (SPCG dual-pixel) |
| Xenics Bobcat | SWIR 0.9–1.7 µm | InGaAs uncooled | QE ~85% @ 1310 nm |
| FLIR Boson 640 | LWIR 7.5–14 µm | VOx uncooled | NETD < 50 mK |
| FLIR Boson+ | LWIR 7.5–14 µm | VOx+ uncooled | NETD < 20 mK |
| FLIR Neutrino LC | MWIR 3–5 µm | InSb cooled (77 K) | NETD < 25 mK |

**Key physics covered:**

```
Planck's Law:
  L(λ,T) = 2hc²/λ⁵ × 1/(exp(hc/λkT)−1)    [W/m²/sr/m]

Wien's Displacement:
  λ_max × T = 2897.8 µm·K  →  human body (310 K) peaks at 9.3 µm (LWIR!)

EO Camera SNR:
  SNR = S / √(S + I_dark·t + σ_read²)       S = N_photon × QE(λ)

LWIR Emissivity:
  L_meas = ε·L_bb(T) + (1-ε)·L_env          aluminum ε≈0.04 → reads 7 K colder!

Beer-Lambert Fog Attenuation:
  τ(R) = exp(−β·R)    β_LWIR ≈ β_VIS / 8    LWIR sees 8× farther in dense fog
```

Run all tutorials:
```bat
python standalone\eo_ir_tutorials\tutorial_01_planck.py
python standalone\eo_ir_tutorials\tutorial_02_eo_camera.py
python standalone\eo_ir_tutorials\tutorial_03_lwir_thermal.py
python standalone\eo_ir_tutorials\tutorial_04_fog_weather.py
```

---

*Built with NVIDIA Isaac Sim 5.1.0 + Warp 1.8.2 on RTX 4090*
