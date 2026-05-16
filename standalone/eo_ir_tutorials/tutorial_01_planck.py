"""
EO/IR Sensor Tutorial 01 — Blackbody Radiation & Planck's Law
==============================================================
대상: 대학교 3~4학년 / 대학원 1년차
목표: 왜 물체는 빛을 방출하는가? 왜 LWIR(열화상)이 사람을 볼 수 있는가?
      각 IR 밴드가 어떤 상황에서 쓰이는지 물리적 근거를 이해한다.

학습 순서
---------
  SECTION 1 : 플랑크 법칙 — 온도 → 스펙트럼 복사 휘도
  SECTION 2 : 빈의 변위법칙 — 피크 파장 예측
  SECTION 3 : 스테판-볼츠만 — 전체 방사 전력
  SECTION 4 : 대기 투과 창 — 왜 특정 밴드만 쓰나?
  SECTION 5 : 밴드별 적용 분야 정리

실행
----
  python tutorial_01_planck.py

출력
----
  tutorial_01_planck.png
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ═══════════════════════════════════════════════════════════════════════════════
# 물리 상수 (SI 단위)
# ═══════════════════════════════════════════════════════════════════════════════

h  = 6.62607015e-34   # 플랑크 상수       [J·s]
c  = 2.99792458e8     # 빛의 속도         [m/s]
k  = 1.380649e-23     # 볼츠만 상수       [J/K]
σ  = 5.670374419e-8   # 스테판-볼츠만     [W/m²/K⁴]

print("=" * 60)
print("  EO/IR Tutorial 01 — Blackbody Radiation & Planck's Law")
print("=" * 60)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 : 플랑크 법칙
# ═══════════════════════════════════════════════════════════════════════════════
#
# 모든 물체는 온도가 0 K 이상이면 전자기파를 방출한다.
# 완전한 흡수체(흑체, blackbody)의 스펙트럼 복사 휘도는:
#
#        2 h c²          1
#   L = ──────── × ───────────────        [W / m² / sr / m]
#         λ⁵       exp(hc/λkT) − 1
#
# 직관: 온도가 높을수록 단파장 쪽으로 에너지가 이동한다.

def planck(wavelength_m: np.ndarray, temp_K: float) -> np.ndarray:
    """
    흑체의 스펙트럼 복사 휘도 [W/m²/sr/m]
    wavelength_m : 파장 배열 [m]
    temp_K       : 절대온도 [K]
    """
    return (2 * h * c**2 / wavelength_m**5) / \
           (np.exp(h * c / (wavelength_m * k * temp_K)) - 1)


print("\n[SECTION 1] 플랑크 법칙")
lam_um = np.linspace(0.3, 25, 5000)          # 파장 배열 [µm]
lam_m  = lam_um * 1e-6                        # SI 단위 변환 [m]

temps = {
    "사람 (37°C = 310 K)":       310,
    "따뜻한 물체 (50°C = 323 K)": 323,
    "뜨거운 물체 (300°C = 573 K)": 573,
    "엔진 (1000°C = 1273 K)":    1273,
    "태양 (6000 K)":              6000,
}

for label, T in temps.items():
    # 적분: 8~14 µm 범위 복사 휘도 (LWIR 밴드)
    mask   = (lam_um >= 8) & (lam_um <= 14)
    L_lwir = np.trapz(planck(lam_m[mask], T), lam_m[mask])
    L_total = σ * T**4 / np.pi              # 전방구면 총 휘도 [W/m²/sr]
    print(f"  {label:35s}  L_LWIR = {L_lwir:8.1f} W/m²/sr  "
          f"L_total = {L_total:.0f} W/m²/sr")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 : 빈의 변위법칙
# ═══════════════════════════════════════════════════════════════════════════════
#
#   λ_max × T = 2897.8 µm·K     (빈의 상수)
#
# → 온도만 알면 피크 파장을 바로 계산 가능.

WIEN_CONST = 2897.8   # µm·K

print("\n[SECTION 2] 빈의 변위법칙  λ_max × T = 2897.8 µm·K")
for label, T in temps.items():
    lam_peak = WIEN_CONST / T
    band = ("VIS" if lam_peak < 0.7 else
            "NIR"  if lam_peak < 1.0 else
            "SWIR" if lam_peak < 3.0 else
            "MWIR" if lam_peak < 8.0 else "LWIR")
    print(f"  {label:35s}  λ_peak = {lam_peak:6.2f} µm  [{band}]")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 : 스테판-볼츠만 법칙
# ═══════════════════════════════════════════════════════════════════════════════
#
#   M = ε × σ × T⁴    [W/m²]    (전체 방사 발산도)
#
# 여기서 ε = emissivity (방사율, 0~1)
# 대부분의 실세계 물체: ε ≈ 0.9~0.99 (LWIR 영역)
# 알루미늄 같은 금속: ε ≈ 0.02~0.05  → 차갑게 보임!

print("\n[SECTION 3] 스테판-볼츠만  M = ε·σ·T⁴")
materials = {
    "인체 피부":     (310, 0.99),
    "아스팔트 도로": (293, 0.95),
    "맨 알루미늄":   (293, 0.04),   # 반사율 높음 → 차갑게 보임
    "타이어":         (333, 0.92),
    "유리창":         (293, 0.87),
}
for mat, (T, eps) in materials.items():
    M = eps * σ * T**4
    print(f"  {mat:15s}  T={T-273:3.0f}°C  ε={eps:.2f}  M={M:6.0f} W/m²")

print("\n  ▶ 알루미늄: ε≈0.04 → 주변 온도를 '반사'해서 실제보다 훨씬 차갑게 보인다!")
print("    이것이 자동차 LWIR 카메라에서 금속 부품이 어둡게 나오는 이유.")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 : 대기 투과 창
# ═══════════════════════════════════════════════════════════════════════════════
#
# 대기 중의 H₂O, CO₂, O₃ 가 특정 파장을 강하게 흡수한다.
# → 투과율이 높은 "창(window)" 영역에서만 원거리 촬영이 가능.
#
# 주요 창:
#   SWIR : 1.0~2.5 µm   (H₂O 흡수대 회피)
#   MWIR : 3.0~5.0 µm
#   LWIR : 8.0~14.0 µm

def atm_transmission(lam_um: np.ndarray) -> np.ndarray:
    """간략화된 대기 투과율 모델 (맑은 하늘, 1 km 경로)"""
    tau = np.ones_like(lam_um) * 0.85

    # UV~VIS : Rayleigh 산란으로 약간 감소
    uv = lam_um < 0.4
    tau[uv] = 0.1

    # H₂O 흡수대
    for center, width, depth in [
        (1.38, 0.12, 0.85),   # 1.38 µm
        (1.87, 0.15, 0.90),   # 1.87 µm
        (2.70, 0.30, 0.97),   # 2.7 µm (강)
        (6.30, 1.50, 0.99),   # 6.3 µm (매우 강)
        (14.0, 4.00, 0.99),   # >14 µm
    ]:
        mask = np.abs(lam_um - center) < width / 2
        tau[mask] *= (1 - depth)

    # CO₂ 흡수대
    for center, width, depth in [
        (2.00, 0.10, 0.40),
        (2.70, 0.20, 0.60),
        (4.27, 0.30, 0.99),   # 4.27 µm (매우 강 — 차량 배기가스 detection 가능)
        (15.0, 2.00, 0.99),
    ]:
        mask = np.abs(lam_um - center) < width / 2
        tau[mask] *= (1 - depth)

    # O₃ (오존)
    o3 = np.abs(lam_um - 9.6) < 0.3
    tau[o3] *= 0.75

    return np.clip(tau, 0, 1)


tau = atm_transmission(lam_um)

print("\n[SECTION 4] 주요 대기 창 평균 투과율 (맑은 하늘, 1km)")
windows = {
    "VIS   (0.4–0.7µm)":   (0.40,  0.70),
    "NIR   (0.7–1.0µm)":   (0.70,  1.00),
    "SWIR  (1.0–1.3µm)":   (1.00,  1.30),
    "SWIR  (1.5–1.8µm)":   (1.50,  1.80),
    "MWIR  (3.0–5.0µm)":   (3.00,  5.00),
    "LWIR  (8.0–14.0µm)":  (8.00, 14.00),
}
for band, (lo, hi) in windows.items():
    m   = (lam_um >= lo) & (lam_um <= hi)
    avg = tau[m].mean() if m.any() else 0
    bar = "█" * int(avg * 20)
    print(f"  {band}  τ={avg:.2f}  {bar}")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 : 밴드별 적용 분야
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[SECTION 5] 센서 밴드 선택 가이드")
table = [
    ("VIS  (0.4–0.7µm)",  "Si CMOS",    "자율주행 카메라, 블랙박스, 색상 인식"),
    ("NIR  (0.7–1.0µm)",  "Si CMOS",    "야간 보조조명(850nm), 홍채인식"),
    ("SWIR (0.9–1.7µm)",  "InGaAs",     "안개/연기 투과, 1550nm LiDAR 수신"),
    ("MWIR (3.0–5.0µm)",  "InSb/HgCdTe","고온 물체(엔진/화재), 배기가스(CO₂ 4.3µm)"),
    ("LWIR (8.0–14µm)",   "VOx 비냉각", "상온 물체 온도측정, 보행자 감지, 야간투시"),
]
for band, detector, use in table:
    print(f"  {band:20s}  {detector:15s}  → {use}")


# ═══════════════════════════════════════════════════════════════════════════════
# 시각화
# ═══════════════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(2, 1, figsize=(16, 12))
COLORS = ["#4FC3F7", "#81C784", "#FFB74D", "#FF7043", "#EF5350"]

# ── 위: 플랑크 스펙트럼 ──────────────────────────────────────────────────────
ax = axes[0]

# 대기 창 배경
windows_bg = [
    (1.00, 1.30, "#E3F2FD", "SWIR-a"),
    (1.50, 1.80, "#E3F2FD", "SWIR-b"),
    (3.00, 5.00, "#E8F5E9", "MWIR"),
    (8.00, 14.0, "#FFF3E0", "LWIR"),
]
for lo, hi, col, label in windows_bg:
    ax.axvspan(lo, hi, alpha=0.35, color=col, label=f"{label} window")

temp_list = [310, 573, 1273, 6000]
temp_labels = ["인체 (37°C=310K)", "뜨거운 물체 (300°C=573K)",
               "엔진 (1000°C=1273K)", "태양 (6000K, 1/10^6 축소)"]

for T, lbl, col in zip(temp_list, temp_labels, COLORS):
    L = planck(lam_m, T)
    scale = 1e-6 if T == 6000 else 1.0
    ax.semilogy(lam_um, L * scale, color=col, lw=2, label=lbl)
    # 빈의 피크 표시
    lam_pk = WIEN_CONST / T
    L_pk   = planck(np.array([lam_pk * 1e-6]), T)[0] * scale
    ax.plot(lam_pk, L_pk, "o", color=col, ms=8, zorder=5)
    ax.annotate(f"{lam_pk:.1f}µm", (lam_pk, L_pk),
                textcoords="offset points", xytext=(4, 4),
                fontsize=7.5, color=col)

# 센서 범위 표시
sensor_bands = [
    (0.40, 1.00, "#9E9E9E", "Si CMOS"),
    (0.90, 1.70, "#4CAF50", "InGaAs"),
    (3.00, 5.00, "#2196F3", "InSb"),
    (7.50, 14.0, "#FF5722", "VOx LWIR"),
]
y_bot = ax.get_ylim()[0] if ax.get_ylim()[0] > 0 else 1e-2
for lo, hi, col, lbl in sensor_bands:
    ax.annotate("", xy=(hi, 5e-2), xytext=(lo, 5e-2),
                arrowprops=dict(arrowstyle="<->", color=col, lw=2))
    ax.text((lo + hi) / 2, 2e-2, lbl, ha="center", va="top", fontsize=7.5,
            color=col, fontweight="bold")

ax.set_xlim(0.3, 20)
ax.set_ylim(1e-2, 1e14)
ax.set_xlabel("파장 λ [µm]", fontsize=11)
ax.set_ylabel("스펙트럼 복사 휘도 L [W/m²/sr/m]", fontsize=10)
ax.set_title("플랑크 흑체 스펙트럼  |  L(λ,T) = 2hc²/λ⁵ × 1/(exp(hc/λkT)−1)\n"
             "○ = Wien 피크  |  배경색 = 대기 투과 창  |  화살표 = 센서 동작 범위",
             fontsize=11)
ax.legend(fontsize=8, loc="upper right", ncol=2)
ax.grid(True, alpha=0.3, which="both")

# ── 아래: 대기 투과율 ────────────────────────────────────────────────────────
ax2 = axes[1]

for lo, hi, col, label in windows_bg:
    ax2.axvspan(lo, hi, alpha=0.3, color=col)

ax2.fill_between(lam_um, tau, alpha=0.8, color="#455A64", label="대기 투과율 τ(λ)")
ax2.plot(lam_um, tau, color="#B0BEC5", lw=0.8)

# 흡수대 라벨
absorbers = [
    (1.38, "H₂O"), (1.87, "H₂O"), (2.7, "H₂O\n+CO₂"),
    (4.27, "CO₂\n(차량 배기!)"), (9.6, "O₃"), (6.3, "H₂O"),
]
for lam, txt in absorbers:
    idx = np.argmin(np.abs(lam_um - lam))
    ax2.annotate(txt, (lam_um[idx], tau[idx]),
                 textcoords="offset points", xytext=(0, -25),
                 ha="center", fontsize=7.5, color="#EF9A9A",
                 arrowprops=dict(arrowstyle="->", color="#EF9A9A", lw=0.8))

ax2.set_xlim(0.3, 20)
ax2.set_ylim(0, 1.1)
ax2.set_xlabel("파장 λ [µm]", fontsize=11)
ax2.set_ylabel("대기 투과율  τ", fontsize=11)
ax2.set_title("대기 투과율 (맑은 하늘, 1 km 경로)  |  "
              "H₂O / CO₂ / O₃ 흡수대가 사용 가능한 밴드를 결정",
              fontsize=11)
ax2.grid(True, alpha=0.3)

fig.suptitle("Tutorial 01 — 흑체 복사와 플랑크 법칙\n"
             "왜 물체는 스스로 빛을 내는가?  왜 열화상 카메라가 사람을 볼 수 있는가?",
             fontsize=13, fontweight="bold")
plt.tight_layout()

import os
out = os.path.join(os.path.dirname(__file__), "tutorial_01_planck.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"\n  출력 → {os.path.abspath(out)}")
print("\n✓ Tutorial 01 완료")
print("  다음: tutorial_02_eo_camera.py  — 가시광 카메라 신호 처리 체인")
