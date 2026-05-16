"""
EO/IR Sensor Tutorial 03 — LWIR 열화상 카메라 원리
====================================================
대상: 대학교 3~4학년 / 대학원 1년차
목표: 비냉각 VOx 마이크로볼로미터가 어떻게 온도를 측정하는가?
      NETD, 방사율, NUC 보정, 열화상 이미지 생성 원리를 이해한다.

학습 순서
---------
  SECTION 1 : 복사 온도 측정 원리 — 휘도 → 온도 역변환
  SECTION 2 : NETD — 열화상 카메라의 감도 지표
  SECTION 3 : 방사율(ε) 효과 — 금속이 왜 차갑게 보이는가?
  SECTION 4 : NUC (Non-Uniformity Correction) — 픽셀 간 감도 차이 보정
  SECTION 5 : 2D 합성 열화상 장면 렌더링 — 보행자, 차량, 도로
  SECTION 6 : FLIR Boson vs Boson+ — NETD 차이가 이미지에 미치는 영향

실행
----
  python tutorial_03_lwir_thermal.py

출력
----
  tutorial_03_lwir_thermal.png
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# ═══════════════════════════════════════════════════════════════════════════════
# 물리 상수
# ═══════════════════════════════════════════════════════════════════════════════

h  = 6.62607015e-34   # 플랑크 상수       [J·s]
c  = 2.99792458e8     # 빛의 속도         [m/s]
k  = 1.380649e-23     # 볼츠만 상수       [J/K]
σ  = 5.670374419e-8   # 스테판-볼츠만     [W/m²/K⁴]

print("=" * 60)
print("  EO/IR Tutorial 03 — LWIR 열화상 카메라 원리")
print("=" * 60)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 : 복사 온도 측정 원리
# ═══════════════════════════════════════════════════════════════════════════════
#
# LWIR 카메라 (8~14 µm) 동작 원리:
#
#   ① 물체가 온도에 따라 복사 에너지 방출  (플랑크 법칙)
#   ② 마이크로볼로미터 픽셀이 입사 적외선 에너지를 흡수
#   ③ 흡수 에너지 → 픽셀 온도 상승 → 저항 변화 (VOx: 저항 온도 계수 TCR ≈ -2%/K)
#   ④ 저항 변화 → 전압 신호 → ADC
#   ⑤ 카메라 응답 함수 교정(NUC) 후 → 방사 온도 추정
#
# 역변환: 측정된 복사 휘도 L → 온도 T
#   플랑크 법칙을 T에 대해 직접 역변환 불가 → 수치 해석 또는 근사식 사용
#
# 스테판-볼츠만 기반 근사 (대역 적분):
#   M_band ∝ σ × T⁴ × 필터 함수
#   → dM/dT = 4σT³ × ε  (미분 감도)

def planck_band_integral(T_K: float, lam_lo_um: float = 8.0, lam_hi_um: float = 14.0,
                          n_pts: int = 500) -> float:
    """
    흑체의 LWIR 밴드(기본: 8~14 µm) 복사 휘도 적분 [W/m²/sr]
    """
    lam = np.linspace(lam_lo_um * 1e-6, lam_hi_um * 1e-6, n_pts)
    L   = (2 * h * c**2 / lam**5) / (np.exp(h * c / (lam * k * T_K)) - 1)
    return float(np.trapz(L, lam))

def radiance_to_temp(L_meas: float, eps: float = 1.0,
                     T_guess: float = 300.0) -> float:
    """
    측정된 LWIR 밴드 복사 휘도 L → 온도 T 역변환 (Newton's method)
    L_meas = ε × L_bb(T)  → T 찾기
    """
    T = T_guess
    for _ in range(50):
        L_calc = eps * planck_band_integral(T)
        dL_dT  = eps * (planck_band_integral(T + 0.5) - planck_band_integral(T - 0.5)) / 1.0
        delta  = (L_calc - L_meas) / (dL_dT + 1e-30)
        T     -= delta
        T      = np.clip(T, 200, 2000)
        if abs(delta) < 1e-4:
            break
    return T

print("\n[SECTION 1] 복사 온도 측정 원리")
print("  온도 → LWIR 밴드 복사 휘도 → 역변환 정확도 검증")
print(f"  {'실제 온도 [K]':>14s}  {'밴드 휘도 [W/m²/sr]':>22s}  {'역변환 온도 [K]':>16s}  {'오차 [mK]':>10s}")
print("  " + "-"*67)
for T_true in [280, 295, 300, 310, 320, 350, 400]:
    L_true  = planck_band_integral(T_true)
    T_recon = radiance_to_temp(L_true)
    err_mK  = (T_recon - T_true) * 1000
    print(f"  {T_true:>14d}  {L_true:>22.2f}  {T_recon:>16.4f}  {err_mK:>10.2f}")

# 복사 감도 dL/dT at T = 300 K
dL_dT = (planck_band_integral(300.5) - planck_band_integral(299.5)) / 1.0
print(f"\n  dL/dT @ 300 K (LWIR 8~14µm) = {dL_dT:.4f} W/m²/sr/K")
print(f"  → 1 K 온도 변화 → LWIR 휘도 {dL_dT:.4f} W/m²/sr 변화")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 : NETD (Noise Equivalent Temperature Difference)
# ═══════════════════════════════════════════════════════════════════════════════
#
# NETD = 신호 노이즈와 같은 크기의 온도 차이 [mK]
#
#   NETD = σ_noise / (dL/dT × D_eff)
#
# 여기서 D_eff = (광학 효율 × 집광 면적 × 검출 효율) 의 종합 감도 [m²·sr/W]
#
# 실용적으로:
#   NETD = σ_noise_ADC / (dDN/dT)
#
# FLIR Boson 640: NETD < 50 mK  (전형적 ~40 mK)
# FLIR Boson+:   NETD < 20 mK  (전형적 ~15 mK)
# FLIR Tau 2:    NETD < 50 mK
# 고성능 냉각 HgCdTe: NETD < 10 mK

# 간략 모델: ADC 노이즈 σ_ADC → NETD
# dDN/dT ∝ dL/dT (교정 상수 포함)

print("\n[SECTION 2] NETD 분석")

sensors_netd = {
    "FLIR Boson 640 (비냉각 VOx)": {"netd_mK": 40,  "color": "#FF7043"},
    "FLIR Boson+ (비냉각 VOx+)":   {"netd_mK": 15,  "color": "#FF9800"},
    "FLIR Tau 2 (비냉각)":          {"netd_mK": 50,  "color": "#EF5350"},
    "FLIR Neutrino LC (냉각 InSb)": {"netd_mK":  8,  "color": "#42A5F5"},
    "인간 피부 온도 민감도":          {"netd_mK": 200, "color": "#9E9E9E"},
}

print(f"  {'센서':35s}  {'NETD':>10s}  {'구분 가능 ΔT':>14s}")
print("  " + "-"*65)
for name, info in sensors_netd.items():
    netd = info["netd_mK"]
    # 3σ 기준 구분 가능한 최소 온도 차
    min_dt = 3 * netd  # [mK]
    bar = "▓" * min(int(netd / 5), 30)
    print(f"  {name:35s}  {netd:>7.0f} mK  {min_dt:>8.0f} mK  {bar}")

print("\n  ▶ NETD 40 mK → 인체(37°C)를 주변(20°C)보다 17,000 mK 차이 → 완벽히 검출")
print("  ▶ NETD 40 mK → 체온 차이 37.0°C vs 37.5°C (500 mK) → 12.5σ → 발열 탐지 가능!")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 : 방사율 효과
# ═══════════════════════════════════════════════════════════════════════════════
#
# 실제 물체의 복사 = ε × L_blackbody(T) + (1-ε) × L_reflected
#
# 반사율 ρ = 1 - ε  (불투명 물체 가정)
# → 방사율이 낮으면 주변 환경 온도를 '반사'하여 실제보다 차갑게 보임
#
# LWIR 방사율 값:
#   인체 피부:   ε ≈ 0.98~0.99
#   콘크리트:    ε ≈ 0.95~0.97
#   페인트:      ε ≈ 0.90~0.95
#   알루미늄:    ε ≈ 0.02~0.05  ← 차량 외판이 실제보다 훨씬 차갑게 보이는 이유
#   강철(산화):  ε ≈ 0.60~0.80
#   강철(광택):  ε ≈ 0.07~0.15
#   유리:        ε ≈ 0.84~0.90  (LWIR)
#   물:          ε ≈ 0.96~0.98
#   타이어:      ε ≈ 0.90~0.95

print("\n[SECTION 3] 방사율 효과  (물체 온도 = 300 K, 환경 온도 = 293 K)")
T_obj  = 300.0   # 물체 실제 온도 [K]
T_env  = 293.0   # 환경 온도 [K]

L_obj_bb  = planck_band_integral(T_obj)
L_env_bb  = planck_band_integral(T_env)

materials_eps = [
    ("인체 피부",      0.98),
    ("콘크리트",       0.96),
    ("타이어",         0.92),
    ("유리창",         0.87),
    ("강철 (산화)",    0.72),
    ("강철 (광택)",    0.12),
    ("알루미늄 (광택)", 0.04),
]

print(f"  {'재질':20s}  {'ε':>6s}  {'측정 복사 [W/m²/sr]':>22s}  {'겉보기 온도 [K]':>16s}  {'오차 [K]':>8s}")
print("  " + "-"*80)
for mat, eps in materials_eps:
    L_meas  = eps * L_obj_bb + (1 - eps) * L_env_bb   # 방사 + 반사
    T_app   = radiance_to_temp(L_meas, eps=1.0)        # ε 모르고 흑체로 역변환
    err_K   = T_app - T_obj
    print(f"  {mat:20s}  {eps:>6.2f}  {L_meas:>22.4f}  {T_app:>16.2f}  {err_K:>+8.2f}")

print("\n  ▶ 알루미늄(ε=0.04): 실제 온도 300 K 인데 293 K로 보임 (-7 K 오차!)")
print("  ▶ 열화상에서 금속 부품이 도로보다 차갑게 보이는 이유")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 : NUC (Non-Uniformity Correction)
# ═══════════════════════════════════════════════════════════════════════════════
#
# 마이크로볼로미터 픽셀은 공정 편차로 인해 같은 온도에서 다른 응답을 보임
#
# 응답 모델 (1점 교정): DN_i = G_i × L + O_i
#   G_i : 픽셀 i의 이득 (gain)
#   O_i : 픽셀 i의 오프셋 (offset)
#
# 2점 NUC: 두 기준 온도(T1, T2)에서 균일한 면을 촬영
#   → G_i, O_i 추정 → 보정 후 균일 응답
#
# 셔터 NUC: 내장 온도 기준 셔터를 주기적으로 닫아 재교정
#   → "클릭" 소리의 원인 (자동차 LWIR 카메라에서 1~5분마다)

print("\n[SECTION 4] NUC 원리 시뮬레이션")

rng = np.random.default_rng(42)
N_PIX = 8

print("  픽셀 ID  이득 G_i  오프셋 O_i  T1 출력  T2 출력  G_캘리  O_캘리  교정후 오차")
print("  " + "-"*85)

T1, T2 = 295.0, 305.0
L1 = planck_band_integral(T1)
L2 = planck_band_integral(T2)

# 실제 G, O 편차 (±20%)
G_true = 1.0 + rng.normal(0, 0.10, N_PIX)
O_true = rng.normal(0, 0.05 * (L2 - L1), N_PIX)

for i in range(N_PIX):
    DN1 = G_true[i] * L1 + O_true[i]
    DN2 = G_true[i] * L2 + O_true[i]
    # 2점 교정
    G_cal = (L2 - L1) / (DN2 - DN1 + 1e-30)
    O_cal = L1 - G_cal * DN1
    # 임의 온도 297 K 에서 검증
    T_test = 297.0; L_test = planck_band_integral(T_test)
    DN_test = G_true[i] * L_test + O_true[i]
    L_corr  = G_cal * DN_test + O_cal
    T_corr  = radiance_to_temp(L_corr)
    err_K   = (T_corr - T_test) * 1000   # [mK]
    print(f"  {i:7d}  {G_true[i]:8.4f}  {O_true[i]:10.5f}  "
          f"{DN1:8.4f}  {DN2:8.4f}  {G_cal:8.4f}  {O_cal:8.5f}  {err_K:+8.2f} mK")

print("  ▶ 2점 NUC 후 픽셀 간 오차 수 mK 수준으로 감소")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 : 합성 열화상 장면 렌더링
# ═══════════════════════════════════════════════════════════════════════════════
#
# 간단한 2D 열화상 장면:
#   배경(도로): ε=0.95, T=293 K
#   보행자:     ε=0.98, T=310 K  (체온 37°C)
#   자동차 보닛(엔진): ε=0.90, T=355 K  (뜨거운 엔진)
#   자동차 유리: ε=0.87, T=293 K
#   자동차 알루미늄 휠: ε=0.04, T=293 K  → 차갑게 보임!
#   건물 외벽:  ε=0.94, T=290 K

H, W = 256, 384   # 이미지 크기 [픽셀]

# 각 픽셀의 실제 물체 온도와 방사율
T_scene   = np.full((H, W), 293.0)   # 배경 온도
eps_scene = np.full((H, W), 0.95)    # 배경 방사율

T_env = 293.0  # 환경 온도

def fill_rect(arr, r0, r1, c0, c1, val):
    arr[r0:r1, c0:c1] = val

# 도로 (전체 배경)
fill_rect(T_scene,   100, H, 0, W, 293.0)
fill_rect(eps_scene, 100, H, 0, W, 0.95)

# 하늘
fill_rect(T_scene,   0, 100, 0, W, 275.0)
fill_rect(eps_scene, 0, 100, 0, W, 0.85)

# 건물 좌측
fill_rect(T_scene,   20, 120, 0, 90, 290.0)
fill_rect(eps_scene, 20, 120, 0, 90, 0.94)
# 건물 창문
fill_rect(T_scene,   30, 60, 10, 40, 295.0)
fill_rect(eps_scene, 30, 60, 10, 40, 0.87)
fill_rect(T_scene,   70, 100, 10, 40, 295.0)
fill_rect(eps_scene, 70, 100, 10, 40, 0.87)

# 건물 우측
fill_rect(T_scene,   20, 120, 300, W, 289.0)
fill_rect(eps_scene, 20, 120, 300, W, 0.92)

# 자동차 1 (좌측)
#   차체
fill_rect(T_scene,   115, 165, 30, 160, 294.0)
fill_rect(eps_scene, 115, 165, 30, 160, 0.89)
#   엔진/보닛 (뜨거움)
fill_rect(T_scene,   120, 155, 30, 90, 348.0)
fill_rect(eps_scene, 120, 155, 30, 90, 0.88)
#   유리
fill_rect(T_scene,   118, 145, 95, 145, 293.0)
fill_rect(eps_scene, 118, 145, 95, 145, 0.87)
#   알루미늄 휠 (차갑게 보임!)
fill_rect(T_scene,   155, 170, 35, 70, 293.0)
fill_rect(eps_scene, 155, 170, 35, 70, 0.04)
fill_rect(T_scene,   155, 170, 120, 155, 293.0)
fill_rect(eps_scene, 155, 170, 120, 155, 0.04)

# 자동차 2 (우측)
fill_rect(T_scene,   110, 165, 230, 360, 294.0)
fill_rect(eps_scene, 110, 165, 230, 360, 0.90)
fill_rect(T_scene,   115, 155, 295, 355, 340.0)
fill_rect(eps_scene, 115, 155, 295, 355, 0.88)
fill_rect(T_scene,   112, 150, 240, 290, 293.0)
fill_rect(eps_scene, 112, 150, 240, 290, 0.87)
fill_rect(T_scene,   152, 168, 240, 268, 293.0)
fill_rect(eps_scene, 152, 168, 240, 268, 0.04)
fill_rect(T_scene,   152, 168, 318, 350, 293.0)
fill_rect(eps_scene, 152, 168, 318, 350, 0.04)

# 보행자 1 (인체 열화상의 핵심!)
#   머리
r_h, c_h = 140, 185
rr, cc = np.ogrid[:H, :W]
circle_head = (rr - r_h)**2 + (cc - c_h)**2 < 12**2
T_scene[circle_head]   = 309.5
eps_scene[circle_head] = 0.98
#   몸통
fill_rect(T_scene,   152, 200, 178, 193, 310.0)
fill_rect(eps_scene, 152, 200, 178, 193, 0.98)
#   다리
fill_rect(T_scene,   200, 235, 178, 185, 308.0)
fill_rect(eps_scene, 200, 235, 178, 185, 0.97)
fill_rect(T_scene,   200, 235, 187, 194, 308.0)
fill_rect(eps_scene, 200, 235, 187, 194, 0.97)

# 보행자 2
r_h2, c_h2 = 145, 215
circle_head2 = (rr - r_h2)**2 + (cc - c_h2)**2 < 11**2
T_scene[circle_head2]   = 309.0
eps_scene[circle_head2] = 0.98
fill_rect(T_scene,   156, 205, 209, 222, 310.0)
fill_rect(eps_scene, 156, 205, 209, 222, 0.98)
fill_rect(T_scene,   205, 238, 209, 215, 308.5)
fill_rect(eps_scene, 205, 238, 209, 215, 0.97)
fill_rect(T_scene,   205, 238, 217, 223, 308.5)
fill_rect(eps_scene, 205, 238, 217, 223, 0.97)

# 복사 온도 계산 (ε 효과 포함)
L_obj = np.vectorize(planck_band_integral)(T_scene)
L_env_val = planck_band_integral(T_env)
L_meas = eps_scene * L_obj + (1 - eps_scene) * L_env_val   # 측정 복사

# 겉보기 온도 (흑체 역변환, ε=1 가정)
T_apparent = np.zeros_like(T_scene)
L_flat = L_meas.ravel()
for idx in range(len(L_flat)):
    T0 = 293.0
    for _ in range(30):
        L_calc = planck_band_integral(T0)
        dL = planck_band_integral(T0 + 0.5) - planck_band_integral(T0 - 0.5)
        delta = (L_calc - L_flat[idx]) / (dL + 1e-30)
        T0 -= delta
        T0 = np.clip(T0, 250, 500)
        if abs(delta) < 0.01:
            break
    T_apparent.ravel()[idx] = T0

print(f"\n[SECTION 5] 합성 열화상 장면 렌더링 완료")
print(f"  크기: {W}×{H} 픽셀")
print(f"  온도 범위: {T_apparent.min():.1f} K ~ {T_apparent.max():.1f} K")
print(f"  보행자 겉보기 온도: ~{T_apparent[140:200, 178:194].mean():.1f} K "
      f"(실제 310 K)")
print(f"  알루미늄 휠 겉보기 온도: ~{T_apparent[155:170, 35:70].mean():.1f} K "
      f"(실제 293 K → ε=0.04 반사로 낮게 측정)")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6 : NETD에 따른 노이즈 시뮬레이션
# ═══════════════════════════════════════════════════════════════════════════════

def add_thermal_noise(T_img: np.ndarray, netd_mK: float) -> np.ndarray:
    """
    NETD(mK)에 해당하는 가우시안 노이즈를 온도 이미지에 추가
    """
    rng2 = np.random.default_rng(0)
    return T_img + rng2.normal(0, netd_mK / 1000.0, T_img.shape)

T_boson   = add_thermal_noise(T_apparent, 40)   # FLIR Boson 640: 40 mK
T_bosonp  = add_thermal_noise(T_apparent, 15)   # FLIR Boson+: 15 mK
T_neutrino= add_thermal_noise(T_apparent, 8)    # FLIR Neutrino LC: 8 mK

print(f"\n[SECTION 6] NETD 비교")
print(f"  FLIR Boson    (NETD 40 mK): 이미지 σ_noise = {(T_boson - T_apparent).std()*1000:.1f} mK")
print(f"  FLIR Boson+   (NETD 15 mK): 이미지 σ_noise = {(T_bosonp - T_apparent).std()*1000:.1f} mK")
print(f"  FLIR Neutrino (NETD  8 mK): 이미지 σ_noise = {(T_neutrino - T_apparent).std()*1000:.1f} mK")


# ═══════════════════════════════════════════════════════════════════════════════
# 시각화
# ═══════════════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
CMAP = "inferno"

vmin = T_apparent.min() - 0.5
vmax = T_apparent.max() + 0.5

# ── (0,0) 실제 온도 맵 ──────────────────────────────────────────────────────
ax = axes[0, 0]
im = ax.imshow(T_scene, cmap=CMAP, vmin=vmin, vmax=vmax)
plt.colorbar(im, ax=ax, fraction=0.03, label="온도 [K]")
ax.set_title("① 실제 물체 온도 T_scene\n(방사율 효과 전)", fontsize=10)
ax.axis("off")

# ── (0,1) 겉보기 온도 (ε 효과 반영) ─────────────────────────────────────────
ax = axes[0, 1]
im = ax.imshow(T_apparent, cmap=CMAP, vmin=vmin, vmax=vmax)
plt.colorbar(im, ax=ax, fraction=0.03, label="겉보기 온도 [K]")
ax.set_title("② 열화상 겉보기 온도 T_apparent\n(방사율 + 반사 포함)", fontsize=10)
ax.axis("off")
# 알루미늄 휠 위치 표시
rect = plt.Rectangle((35, 155), 35, 15, linewidth=1.5,
                      edgecolor="cyan", facecolor="none")
ax.add_patch(rect)
ax.text(52, 153, "Al 휠\nε=0.04", ha="center", va="bottom",
        fontsize=7, color="cyan")

# ── (0,2) LWIR 밴드 복사 감도 dL/dT ─────────────────────────────────────────
ax = axes[0, 2]
T_range = np.linspace(250, 450, 200)
dL_arr  = []
for T in T_range:
    dL = (planck_band_integral(T + 0.5) - planck_band_integral(T - 0.5)) / 1.0
    dL_arr.append(dL)
dL_arr = np.array(dL_arr)

ax.plot(T_range - 273.15, dL_arr, color="#FF8A65", lw=2.5)
ax.axvline(0,   color="#90CAF9", ls=":", lw=1.2, label="0°C")
ax.axvline(20,  color="#90CAF9", ls="--", lw=1.2, label="20°C (실내)")
ax.axvline(37,  color="#A5D6A7", ls="--", lw=1.2, label="37°C (체온)")
ax.axvline(80,  color="#FF7043", ls=":",  lw=1.2, label="80°C (엔진)")
ax.set_xlabel("온도 [°C]")
ax.set_ylabel("dL/dT [W/m²/sr/K]  (LWIR 8~14µm)")
ax.set_title("③ LWIR 밴드 복사 감도\n온도가 높을수록 감도 ↑", fontsize=10)
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
ax.set_facecolor("#111118")

# ── (1,0) FLIR Boson (40 mK) ─────────────────────────────────────────────────
ax = axes[1, 0]
im = ax.imshow(T_boson, cmap=CMAP, vmin=vmin, vmax=vmax)
plt.colorbar(im, ax=ax, fraction=0.03, label="겉보기 온도 [K]")
ax.set_title("④ FLIR Boson 640 시뮬레이션\nNETD = 40 mK (비냉각 VOx)", fontsize=10)
ax.axis("off")

# ── (1,1) FLIR Boson+ (15 mK) ────────────────────────────────────────────────
ax = axes[1, 1]
im = ax.imshow(T_bosonp, cmap=CMAP, vmin=vmin, vmax=vmax)
plt.colorbar(im, ax=ax, fraction=0.03, label="겉보기 온도 [K]")
ax.set_title("⑤ FLIR Boson+ 시뮬레이션\nNETD = 15 mK (비냉각 VOx+)", fontsize=10)
ax.axis("off")

# ── (1,2) FLIR Neutrino (8 mK, 냉각) ─────────────────────────────────────────
ax = axes[1, 2]
im = ax.imshow(T_neutrino, cmap=CMAP, vmin=vmin, vmax=vmax)
plt.colorbar(im, ax=ax, fraction=0.03, label="겉보기 온도 [K]")
ax.set_title("⑥ FLIR Neutrino LC 시뮬레이션\nNETD = 8 mK (냉각 InSb)", fontsize=10)
ax.axis("off")

fig.suptitle(
    "Tutorial 03 — LWIR 열화상 카메라 원리\n"
    "복사 → 볼로미터 → 온도 역변환 → 방사율 효과 → NUC → NETD 비교",
    fontsize=13, fontweight="bold",
)
plt.tight_layout()

import os
out = os.path.join(os.path.dirname(__file__), "tutorial_03_lwir_thermal.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"\n  출력 → {os.path.abspath(out)}")
print("\n✓ Tutorial 03 완료")
print("  다음: tutorial_04_fog_weather.py  — 날씨별 밴드 투과율 비교")
