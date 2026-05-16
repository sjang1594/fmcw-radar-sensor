"""
EO/IR Sensor Tutorial 04 — 날씨별 센서 밴드 성능 비교
======================================================
대상: 대학교 3~4학년 / 대학원 1년차
목표: 안개·비·야간 등 악천후에서 각 센서 밴드가 어떻게 다르게 동작하는가?
      Beer-Lambert 감쇠 법칙으로 탐지 거리를 정량적으로 예측한다.

학습 순서
---------
  SECTION 1 : Beer-Lambert 법칙 — 대기 감쇠
  SECTION 2 : 기상 조건별 감쇠 계수 — 안개, 비, 맑음
  SECTION 3 : 밴드별 탐지 거리 비교 — SNR vs 거리
  SECTION 4 : 야간 조명 의존성 — 능동/수동 비교
  SECTION 5 : 멀티 밴드 융합 전략 — 왜 자율주행에 여러 센서가 필요한가?
  SECTION 6 : 실거리 시뮬레이션 — 안개 속 보행자 탐지

실행
----
  python tutorial_04_fog_weather.py

출력
----
  tutorial_04_fog_weather.png
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ═══════════════════════════════════════════════════════════════════════════════
# 물리 상수 및 기준값
# ═══════════════════════════════════════════════════════════════════════════════

h  = 6.62607015e-34
c  = 2.99792458e8
k  = 1.380649e-23
σ  = 5.670374419e-8

print("=" * 60)
print("  EO/IR Tutorial 04 — 날씨별 센서 밴드 성능 비교")
print("=" * 60)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 : Beer-Lambert 법칙
# ═══════════════════════════════════════════════════════════════════════════════
#
# 균질 매질을 통과하는 복사 에너지는 지수적으로 감쇠한다:
#
#   I(R) = I₀ × exp(−β × R)
#
#   I₀    : 광원 복사 강도
#   R     : 경로 길이 [m]
#   β     : 소멸 계수 = 흡수 계수(α) + 산란 계수(γ)  [m⁻¹]
#   τ(R)  = exp(−β × R)  : 투과율
#
# 가시성(Visibility, Rv) 과의 관계:
#   β ≈ 3.912 / Rv   (Koschmieder 식, VIS 밴드 기준)
#   Rv = 기상 가시 거리 [m]
#
# 단, LWIR은 안개/물방울 산란이 훨씬 작다!
#   Mie 산란: β ∝ (d/λ)^q  (d = 물방울 직경)
#   물방울 d ≈ 5~20 µm
#   VIS (0.55 µm): d >> λ → 강한 산란 (q ≈ 0)
#   LWIR (10 µm) : d ≈ λ  → 산란 훨씬 약함 (q ≈ -1~-2)
#
# 경험적 비율 (안개):
#   β_LWIR ≈ β_VIS / 10   (여기서는 보수적으로 1/8 사용)

print("\n[SECTION 1] Beer-Lambert 감쇠  I(R) = I₀ × exp(−β × R)")
R_test = 100   # 100 m 경로
beta_vis = 3.912 / 50   # 50 m 가시성 (짙은 안개)
beta_lwir = beta_vis / 8
for band, b in [("VIS (β_vis)", beta_vis), ("LWIR (β_lwir ≈ β_vis/8)", beta_lwir)]:
    tau = np.exp(-b * R_test)
    print(f"  {band:30s}  β={b:.4f} m⁻¹  τ(100m)={tau:.4f}  ({tau*100:.1f}% 투과)")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 : 기상 조건별 감쇠 계수
# ═══════════════════════════════════════════════════════════════════════════════
#
# 소멸 계수 β [m⁻¹] 기상 조건별 근사값:
#
# ┌──────────────────┬────────────┬───────────────────────────────────────────┐
# │ 기상 조건         │ Rv [m]     │ β_vis [m⁻¹]                             │
# ├──────────────────┼────────────┼───────────────────────────────────────────┤
# │ 맑음             │ >10,000    │ <0.0004                                   │
# │ 박무 (Haze)      │ 2,000~5,000│ 0.001~0.002                              │
# │ 옅은 안개        │ 500~2,000  │ 0.002~0.008                              │
# │ 보통 안개        │ 200~500    │ 0.008~0.020                              │
# │ 짙은 안개        │ 50~200     │ 0.020~0.080                              │
# │ 매우 짙은 안개   │ <50        │ >0.080                                   │
# └──────────────────┴────────────┴───────────────────────────────────────────┘
#
# LWIR: β_lwir ≈ β_vis / (8~10)
# SWIR: β_swir ≈ β_vis / (3~4)  (중간)
# NIR:  β_nir  ≈ β_vis / (1.5~2)

def beta_vis_from_rv(Rv_m: float) -> float:
    """Koschmieder 식 VIS 소멸 계수"""
    return 3.912 / max(Rv_m, 1.0)

# 밴드별 β 스케일 팩터 (VIS 대비)
BAND_SCALE = {
    "VIS (0.55µm)":    1.00,
    "NIR (0.85µm)":    0.70,
    "SWIR (1.55µm)":   0.30,
    "MWIR (4.0µm)":    0.15,
    "LWIR (10µm)":     0.12,
}

weather_conditions = {
    "맑음":           50_000,
    "박무":            2_000,
    "옅은 안개":         500,
    "보통 안개":         200,
    "짙은 안개":          80,
    "매우 짙은 안개":      30,
}

print("\n[SECTION 2] 기상 조건별 소멸 계수 β [m⁻¹]")
header = f"  {'기상/Rv':25s}"
for band in BAND_SCALE:
    header += f"  {band:15s}"
print(header)
print("  " + "-" * (25 + 17 * len(BAND_SCALE)))

for weather, Rv in weather_conditions.items():
    b_vis = beta_vis_from_rv(Rv)
    row = f"  {weather+f' ({Rv}m)':25s}"
    for band, scale in BAND_SCALE.items():
        b = b_vis * scale
        row += f"  {b:15.5f}"
    print(row)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 : 밴드별 탐지 거리 vs SNR
# ═══════════════════════════════════════════════════════════════════════════════
#
# 기본 SNR 모델:
#   SNR(R) = SNR₀ × τ(R)² / R²
#   (왕복 감쇠 × 거리 역자승; 능동 조명 또는 반사 센서 기준)
#
# 수동 열화상 (LWIR):
#   SNR(R) = SNR₀ × τ(R) / R²
#   (편도 감쇠; 목표물 자체 방출)
#
# 탐지 가능 최소 SNR_min = 10 (= 20 dB)
# 탐지 거리 R_det: SNR(R_det) = SNR_min
#
# → 해석적 해 없이 수치 탐색

def snr_passive(R: np.ndarray, b: float, SNR0: float) -> np.ndarray:
    """수동 센서 (열화상) SNR — 편도 감쇠"""
    tau = np.exp(-b * R)
    return SNR0 * tau / np.maximum(R**2, 1e-3)

def snr_active(R: np.ndarray, b: float, SNR0: float) -> np.ndarray:
    """능동 센서 (조명) SNR — 왕복 감쇠"""
    tau = np.exp(-b * R)
    return SNR0 * tau**2 / np.maximum(R**2, 1e-3)

def detection_range(b: float, SNR0: float, mode: str = "passive",
                    SNR_min: float = 10.0, R_max: float = 1000.0) -> float:
    """탐지 거리 [m] 수치 탐색"""
    R_arr = np.linspace(0.5, R_max, 5000)
    if mode == "passive":
        snr = snr_passive(R_arr, b, SNR0)
    else:
        snr = snr_active(R_arr, b, SNR0)
    above = R_arr[snr >= SNR_min]
    return float(above.max()) if len(above) > 0 else 0.0

SNR0_vis  = 1e6    # VIS 능동 조명 (LED/할로겐) 기준 SNR0
SNR0_lwir = 1e5    # LWIR 수동 (목표물 체온 vs 배경) SNR0
SNR_min   = 10.0

print("\n[SECTION 3] 밴드별 탐지 거리 [m]  (SNR_min = 10)")
print(f"  {'기상':20s}", end="")
for band in BAND_SCALE:
    print(f"  {band[:12]:>13s}", end="")
print()
print("  " + "-" * (20 + 15 * len(BAND_SCALE)))

for weather, Rv in weather_conditions.items():
    b_vis = beta_vis_from_rv(Rv)
    row = f"  {weather:20s}"
    for band, scale in BAND_SCALE.items():
        b = b_vis * scale
        if "LWIR" in band or "MWIR" in band:
            R_det = detection_range(b, SNR0_lwir, mode="passive")
        else:
            R_det = detection_range(b, SNR0_vis,  mode="active")
        row += f"  {R_det:>13.0f}"
    print(row)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 : 야간 조명 의존성
# ═══════════════════════════════════════════════════════════════════════════════
#
# 야간 탐지 방식 비교:
#
# (A) 가시광 카메라 + 전조등 (능동)
#   - 전조등 조도 ≈ 50~100 lux @ 30 m
#   - 전조등 없이 달빛 ≈ 0.1 lux → SNR 대폭 하락
#
# (B) NIR 카메라 + 940 nm 조명 (능동)
#   - 사람 눈에 안 보이는 조명 사용 가능
#   - 안개에 약함 (NIR)
#
# (C) LWIR 열화상 (수동)
#   - 조명 불필요 — 인체가 스스로 방출
#   - 안개에 강함
#   - 색상/텍스처 정보 없음

print("\n[SECTION 4] 야간 탐지 방식 비교")
night_table = [
    ("VIS + 전조등", "능동", "50 m", "매우 취약", "조명 범위 내에서만"),
    ("NIR 940nm + 조명", "능동", "80 m", "취약",     "사람 눈에 비가시, 차량 규정 필요"),
    ("SWIR 1550nm", "수동/능동", "100 m", "보통",   "야간 도심의 SWIR 배경 복사 활용"),
    ("LWIR 열화상", "수동",  "150 m", "강함",        "조명 0, 체온 자가 방출"),
    ("MWIR + 냉각", "수동",  "300 m", "매우 강함",   "군용/고성능, 냉각 필요"),
]
print(f"  {'방식':20s}  {'구분':8s}  {'야간 탐지':10s}  {'안개 저항':10s}  비고")
print("  " + "-"*80)
for row in night_table:
    print(f"  {row[0]:20s}  {row[1]:8s}  {row[2]:10s}  {row[3]:10s}  {row[4]}")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 : 멀티 밴드 융합 전략
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[SECTION 5] 멀티 밴드 융합 전략")
print("""
  자율주행 센서 스택의 목표: 모든 날씨·조명 조건에서 탐지 가능

  ┌──────────────┬──────────┬──────────┬──────────┬───────────────────────┐
  │ 센서          │ 맑은 낮   │ 야간     │ 안개     │ 고유 기여              │
  ├──────────────┼──────────┼──────────┼──────────┼───────────────────────┤
  │ VIS CMOS     │ ★★★★★   │ ★        │ ★        │ 색상, 텍스처, 차선 인식 │
  │ NIR 940 nm   │ ★★★★    │ ★★★★    │ ★★       │ 야간 보행자, 눈동자 인식│
  │ SWIR InGaAs  │ ★★★★    │ ★★★     │ ★★★     │ 안개 투과, 습기 감지   │
  │ LWIR VOx     │ ★★★★    │ ★★★★★  │ ★★★★   │ 체온 탐지, 안개 최강   │
  └──────────────┴──────────┴──────────┴──────────┴───────────────────────┘

  실제 자동차 센서 스택 (예: Tesla, Waymo):
    VIS (x8) + 레이더(77 GHz) + LiDAR (1550 nm) → 기본 스택
    일부: + LWIR (ADK/Boson) → 보행자 탐지 강화
    일부: + NIR (940 nm) → 야간 조명 보조
""")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6 : 안개 속 보행자 탐지 시뮬레이션
# ═══════════════════════════════════════════════════════════════════════════════

print("[SECTION 6] 안개 속 보행자 탐지 시뮬레이션 (Rv = 100 m)")

def planck_band_integral(T_K: float, lo: float = 8e-6, hi: float = 14e-6,
                          n: int = 300) -> float:
    lam = np.linspace(lo, hi, n)
    L   = (2 * h * c**2 / lam**5) / (np.exp(h * c / (lam * k * T_K)) - 1)
    return float(np.trapz(L, lam))

def make_scene(W: int, H: int, Rv: float, band: str,
               obj_temp: float = 310.0, bg_temp: float = 293.0,
               eps_obj: float = 0.98, eps_bg: float = 0.95,
               R_object: float = 30.0) -> np.ndarray:
    """
    간단한 1D 장면 단면을 2D로 확장.
    물체(보행자)가 R_object 거리에 있다고 가정.
    Beer-Lambert로 감쇠 후 이미지 생성.
    """
    b_vis  = beta_vis_from_rv(Rv)
    scale  = BAND_SCALE.get(band, 1.0)
    b_band = b_vis * scale

    img = np.zeros((H, W), dtype=np.float64)

    # 배경 = 안개 + 배경 온도 산란
    fog_glow = 0.3 * (1 - np.exp(-b_band * R_object))
    bg_val   = fog_glow

    if "LWIR" in band or "MWIR" in band:
        # 수동: 복사 → 감쇠
        L_obj = eps_obj * planck_band_integral(obj_temp)
        L_bg  = eps_bg  * planck_band_integral(bg_temp)
        L_fog = planck_band_integral(268.0)   # 안개 자체 온도 ~-5°C
        tau   = np.exp(-b_band * R_object)

        sig_obj = L_obj * tau + L_fog * (1 - tau)
        sig_bg  = L_bg  * tau + L_fog * (1 - tau)
        # 정규화: bg 기준
        norm = max(sig_bg, 1e-30)
        img[:] = sig_bg / norm
    else:
        # 능동: 조명 반사 → 감쇠 (왕복)
        # 물체 반사율 ≈ 0.3, 배경 ≈ 0.15
        tau = np.exp(-b_band * R_object)
        sig_obj = 0.30 * tau**2
        sig_bg  = 0.15 * tau**2
        img[:] = sig_bg + fog_glow

    # 보행자 위치 삽입
    cx, cy = W // 2, H // 2
    pw, ph = max(4, W // 20), max(6, H // 6)
    if "LWIR" in band or "MWIR" in band:
        img[cy - ph:cy + ph, cx - pw:cx + pw] = sig_obj / norm
    else:
        img[cy - ph:cy + ph, cx - pw:cx + pw] = sig_obj + fog_glow * 0.5

    return img

W_s, H_s = 120, 80
Rv_fog  = 100.0   # 보통 안개

scenes_bands = [
    ("VIS (0.55µm)",  "VIS (0.55µm)"),
    ("NIR (0.85µm)",  "NIR (0.85µm)"),
    ("SWIR (1.55µm)", "SWIR (1.55µm)"),
    ("LWIR (10µm)",   "LWIR (10µm)"),
]

imgs = {}
for lbl, band in scenes_bands:
    imgs[lbl] = make_scene(W_s, H_s, Rv_fog, band)

# SNR 계산 (물체 vs 배경 픽셀 평균)
for lbl, band in scenes_bands:
    img = imgs[lbl]
    cx, cy = W_s // 2, H_s // 2
    pw, ph = max(4, W_s // 20), max(6, H_s // 6)
    obj_mean = img[cy - ph:cy + ph, cx - pw:cx + pw].mean()
    bg_mask  = np.ones((H_s, W_s), dtype=bool)
    bg_mask[cy - ph:cy + ph, cx - pw:cx + pw] = False
    bg_mean  = img[bg_mask].mean()
    bg_std   = img[bg_mask].std() + 1e-10
    snr_db   = 20 * np.log10(abs(obj_mean - bg_mean) / bg_std + 1e-6)
    print(f"  {lbl:20s}  대조 SNR = {snr_db:+6.1f} dB  {'[탐지 가능]' if snr_db > 6 else '[탐지 어려움]'}")


# ═══════════════════════════════════════════════════════════════════════════════
# 시각화
# ═══════════════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(2, 3, figsize=(18, 10))

# ── (0,0) : 안개 β vs 가시거리 ──────────────────────────────────────────────
ax = axes[0, 0]
ax.set_facecolor("#111118")
Rv_range = np.logspace(1, 5, 300)
colors_band = {
    "VIS (0.55µm)":  "#F44336",
    "NIR (0.85µm)":  "#FF9800",
    "SWIR (1.55µm)": "#FFEB3B",
    "MWIR (4.0µm)":  "#4CAF50",
    "LWIR (10µm)":   "#2196F3",
}
for band, scale in BAND_SCALE.items():
    b_arr = np.array([beta_vis_from_rv(Rv) * scale for Rv in Rv_range])
    ax.loglog(Rv_range, b_arr, lw=2.5,
              color=list(colors_band.values())[list(BAND_SCALE.keys()).index(band)],
              label=band)
ax.set_xlabel("가시 거리 Rv [m]")
ax.set_ylabel("소멸 계수 β [m⁻¹]")
ax.set_title("① 기상 조건별 소멸 계수\n밴드가 길수록 안개에 강함", fontsize=10)
ax.legend(fontsize=7.5)
ax.grid(True, alpha=0.3, which="both")
for Rv_mark, label in [(50, "짙은 안개"), (200, "보통 안개"), (2000, "박무")]:
    ax.axvline(Rv_mark, color="gray", ls=":", lw=1)
    ax.text(Rv_mark * 1.1, 1e-1, label, fontsize=7, color="gray", rotation=90, va="top")

# ── (0,1) : Beer-Lambert 투과율 vs 거리 ─────────────────────────────────────
ax = axes[0, 1]
ax.set_facecolor("#111118")
R_range = np.linspace(0, 300, 500)
Rv_sel  = [30, 100, 500]
ls_list = ["-", "--", ":"]
for i, Rv in enumerate(Rv_sel):
    b_vis = beta_vis_from_rv(Rv)
    for band, scale in list(BAND_SCALE.items())[::2]:   # 3밴드만 표시
        b     = b_vis * scale
        tau   = np.exp(-b * R_range)
        col   = list(colors_band.values())[list(BAND_SCALE.keys()).index(band)]
        ax.plot(R_range, tau, color=col, lw=1.8 if i == 1 else 1.2,
                ls=ls_list[i], alpha=0.85,
                label=f"{band[:3]} Rv={Rv}m" if i == 0 else "_")

ax.axhline(0.1, color="white", ls="--", lw=0.8, alpha=0.6, label="10% 투과 기준")
ax.set_xlabel("경로 거리 R [m]")
ax.set_ylabel("투과율 τ = exp(−βR)")
ax.set_title("② Beer-Lambert 투과율 vs 거리\n(실선: Rv=100m, 점선: Rv=30m)", fontsize=10)
ax.legend(fontsize=7, ncol=2)
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 1.05)

# ── (0,2) : 탐지 거리 radar chart (bar) ──────────────────────────────────────
ax = axes[0, 2]
ax.set_facecolor("#111118")

weathers_plot = list(weather_conditions.keys())
bands_plot    = list(BAND_SCALE.keys())
x = np.arange(len(weathers_plot))
width = 0.15

for bi, band in enumerate(bands_plot):
    det_ranges = []
    for weather in weathers_plot:
        Rv   = weather_conditions[weather]
        b_vis = beta_vis_from_rv(Rv)
        b    = b_vis * BAND_SCALE[band]
        if "LWIR" in band or "MWIR" in band:
            det_r = detection_range(b, 1e5, mode="passive")
        else:
            det_r = detection_range(b, 1e6, mode="active")
        det_ranges.append(det_r)
    offset = (bi - 2) * width
    ax.bar(x + offset, det_ranges,
           width=width, alpha=0.82,
           color=list(colors_band.values())[bi],
           label=band.split(" ")[0])

ax.set_xticks(x)
ax.set_xticklabels([w.replace(" ", "\n") for w in weathers_plot], fontsize=7.5)
ax.set_ylabel("탐지 거리 [m]")
ax.set_title("③ 기상별 탐지 거리\n(SNR_min = 10)", fontsize=10)
ax.legend(fontsize=7.5, ncol=2)
ax.grid(True, alpha=0.3, axis="y")

# ── (1,0~3) : 안개 속 보행자 시뮬레이션 4밴드 ──────────────────────────────
band_cmaps = {
    "VIS (0.55µm)":  "gray",
    "NIR (0.85µm)":  "gray",
    "SWIR (1.55µm)": "gray",
    "LWIR (10µm)":   "inferno",
}
# 오른쪽 패널 (1,2) 는 멀티밴드 개념 다이어그램
for ai, (lbl, band) in enumerate(scenes_bands[:3]):
    ax = axes[1, ai]
    img = imgs[lbl]
    # 대비 강화
    vmin_i = img.min(); vmax_i = img.max()
    ax.imshow(img, cmap=band_cmaps[band], vmin=vmin_i, vmax=vmax_i,
              aspect="auto", interpolation="bilinear")
    # 보행자 위치 표시
    cx, cy = W_s // 2, H_s // 2
    pw, ph = max(4, W_s // 20), max(6, H_s // 6)
    rect = plt.Rectangle((cx - pw, cy - ph), pw*2, ph*2,
                          linewidth=1.5, edgecolor="red", facecolor="none")
    ax.add_patch(rect)
    ax.set_title(f"⑤ 안개(Rv=100m) — {lbl}\n"
                 f"보행자 30m", fontsize=9)
    ax.axis("off")

# ── (1,2) LWIR ────────────────────────────────────────────────────────────────
ax = axes[1, 2]
img = imgs["LWIR (10µm)"]
ax.imshow(img, cmap="inferno", aspect="auto", interpolation="bilinear")
cx, cy = W_s // 2, H_s // 2
pw, ph = max(4, W_s // 20), max(6, H_s // 6)
rect = plt.Rectangle((cx - pw, cy - ph), pw*2, ph*2,
                      linewidth=2, edgecolor="#00E676", facecolor="none")
ax.add_patch(rect)
ax.set_title("⑥ 안개(Rv=100m) — LWIR\n보행자 30m  [안개에서 최강!]", fontsize=9)
ax.axis("off")

# 범례 패치
legend_patches = [
    mpatches.Patch(color="#F44336", label="VIS: 짙은 안개에 거의 불투명"),
    mpatches.Patch(color="#FF9800", label="NIR: 약간 개선"),
    mpatches.Patch(color="#FFEB3B", label="SWIR: 안개 부분 투과"),
    mpatches.Patch(color="#2196F3", label="LWIR: 안개에 최강 (수동 방출)"),
]
fig.legend(handles=legend_patches, loc="lower center", ncol=4,
           fontsize=9, framealpha=0.85, bbox_to_anchor=(0.5, -0.02))

fig.suptitle(
    "Tutorial 04 — 날씨별 센서 밴드 성능 비교\n"
    "Beer-Lambert 감쇠  |  기상별 탐지 거리  |  안개 속 보행자 탐지 시뮬레이션",
    fontsize=13, fontweight="bold",
)
plt.tight_layout(rect=[0, 0.04, 1, 1])

import os
out = os.path.join(os.path.dirname(__file__), "tutorial_04_fog_weather.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"\n  출력 → {os.path.abspath(out)}")
print("\n✓ Tutorial 04 완료")
print("\n══════════════════════════════════════════════════════")
print("  EO/IR Tutorial 시리즈 완료!")
print("  01: 플랑크 법칙 & 대기 창")
print("  02: EO 카메라 신호 체인 & HDR")
print("  03: LWIR 열화상 & NETD & NUC")
print("  04: 날씨별 밴드 성능 & Beer-Lambert")
print("══════════════════════════════════════════════════════")
