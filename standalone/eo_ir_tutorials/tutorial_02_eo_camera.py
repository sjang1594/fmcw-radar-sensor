"""
EO/IR Sensor Tutorial 02 — EO Camera Signal Chain
===================================================
대상: 대학교 3~4학년 / 대학원 1년차
목표: 가시광 CMOS 카메라가 어떻게 빛을 전기 신호로 변환하는가?
      노이즈 모델을 이해하고 SNR, 다이나믹 레인지를 계산할 수 있다.

학습 순서
---------
  SECTION 1 : 양자 효율 QE(λ) — 파장별 광자→전자 변환 효율
  SECTION 2 : 신호 체인 — 광자 → 전자 → ADC 카운트
  SECTION 3 : 노이즈 모델 — 샷 노이즈, 읽기 노이즈, 암전류
  SECTION 4 : SNR 계산 — 어떤 환경에서 카메라가 잘 작동하는가?
  SECTION 5 : 다이나믹 레인지 — 왜 자율주행에서 HDR이 필요한가?
  SECTION 6 : IMX490 SPCG — 실제 센서의 HDR 구현 방법

실행
----
  python tutorial_02_eo_camera.py

출력
----
  tutorial_02_eo_camera.png
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ═══════════════════════════════════════════════════════════════════════════════
# 물리 / 센서 상수
# ═══════════════════════════════════════════════════════════════════════════════

h   = 6.62607015e-34   # 플랑크 상수 [J·s]
c   = 2.99792458e8     # 빛의 속도   [m/s]
q_e = 1.602176634e-19  # 전자 전하   [C]
k_B = 1.380649e-23     # 볼츠만 상수 [J/K]

# ── Sony IMX490 참조 사양 ────────────────────────────────────────────────────
# IMX490: 2880×1860, 3.0 µm pixel, DR 120 dB, 60 fps
# 아래 수치는 datasheet/공개 논문에서 추출한 근사값
IMX490 = {
    "name":         "Sony IMX490 (자율주행용 CMOS)",
    "pixel_size_m": 3.0e-6,            # 3.0 µm
    "full_well_e":  10_000,            # FWC [e⁻] (대형 픽셀의 경우 ~10ke⁻)
    "read_noise_e": 2.5,               # 읽기 노이즈 [e⁻ rms]
    "dark_current": 50e-3,             # 암전류 [e⁻/s] at 25°C
    "adc_bits":     12,                # ADC 비트 수
    "fps":          60,                # 초당 프레임
    "temp_K":       298,               # 동작 온도 [K]
}

print("=" * 60)
print("  EO/IR Tutorial 02 — EO Camera Signal Chain")
print("=" * 60)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 : 양자 효율 QE(λ)
# ═══════════════════════════════════════════════════════════════════════════════
#
# QE(λ) = (생성된 전자 수) / (입사된 광자 수)
#
# 실리콘(Si) CMOS:
#   - 400~700 nm : QE 60~80%  (잘 동작)
#   - 800~900 nm : QE 30~50%  (NIR, 점차 감소)
#   - >1000 nm   : QE → 0     (실리콘 밴드갭 한계)
#
# InGaAs (SWIR):
#   - 900~1700 nm : QE 70~90% (SWIR 전용)
#
# HgCdTe (MWIR):
#   - 3000~5000 nm : QE 70~80% (냉각 필요)

lam_vis = np.linspace(350, 1100, 1000)   # [nm]

def qe_silicon(lam_nm: np.ndarray) -> np.ndarray:
    """
    Si CMOS 양자 효율 근사 곡선 (IMX490-class)
    실제는 반사방지막, 픽셀 구조, 마이크로렌즈에 따라 달라짐
    """
    qe = np.zeros_like(lam_nm, dtype=float)
    # 350~400 nm : UV 흡수 급감
    mask_uv   = (lam_nm >= 350) & (lam_nm < 420)
    qe[mask_uv] = 0.40 * (lam_nm[mask_uv] - 350) / 70
    # 420~700 nm : 고효율 주 영역
    mask_vis  = (lam_nm >= 420) & (lam_nm < 700)
    t = (lam_nm[mask_vis] - 420) / 280
    qe[mask_vis] = 0.55 + 0.25 * np.sin(np.pi * t) * (1 - 0.4*t)
    # 700~920 nm : 완만한 감소
    mask_nir  = (lam_nm >= 700) & (lam_nm < 920)
    t2 = (lam_nm[mask_nir] - 700) / 220
    qe[mask_nir] = 0.65 * (1 - t2**1.5)
    # >920 nm : 거의 0
    qe[lam_nm >= 920] = 0.65 * np.exp(-(lam_nm[lam_nm >= 920] - 920) / 40)
    return np.clip(qe, 0, 1)

def qe_ingaas(lam_nm: np.ndarray) -> np.ndarray:
    """InGaAs SWIR 양자 효율 근사 (Xenics Bobcat-class)"""
    qe = np.zeros_like(lam_nm, dtype=float)
    # 900~1000 nm : 상승
    rise = (lam_nm >= 900) & (lam_nm < 1000)
    qe[rise] = 0.80 * (lam_nm[rise] - 900) / 100
    # 1000~1650 nm : 높은 QE
    peak = (lam_nm >= 1000) & (lam_nm < 1650)
    qe[peak] = 0.80 + 0.05 * np.sin(np.pi * (lam_nm[peak] - 1000) / 650)
    # 1650~1750 nm : 급감
    fall = (lam_nm >= 1650) & (lam_nm <= 1750)
    qe[fall] = 0.80 * (1750 - lam_nm[fall]) / 100
    return np.clip(qe, 0, 1)

print("\n[SECTION 1] 양자 효율 QE(λ)")
peak_qe  = qe_silicon(lam_vis).max()
peak_lam = lam_vis[np.argmax(qe_silicon(lam_vis))]
print(f"  Si CMOS 피크 QE = {peak_qe:.0%}  @ {peak_lam:.0f} nm")
print(f"  QE @850nm (NIR 보조조명) = {np.interp(850, lam_vis, qe_silicon(lam_vis)):.0%}")
print(f"  QE @940nm (ToF LiDAR 수신) = {np.interp(940, lam_vis, qe_silicon(lam_vis)):.0%}")
print(f"  InGaAs @1310nm = {np.interp(1310, lam_vis, qe_ingaas(lam_vis)):.0%}")
print(f"  InGaAs @1550nm = {np.interp(1550, lam_vis, qe_ingaas(lam_vis)):.0%}")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 : 신호 체인  광자 → 전자 → ADC 카운트
# ═══════════════════════════════════════════════════════════════════════════════
#
# 광자 에너지: E_photon = hc/λ   [J]
#
# 화소에 도달하는 광자 수 (단색광 가정):
#   N_photon = (I_lux × A_pixel × t_exp) / E_photon × (1/683)   [photons]
#   * 683 lm/W : photopic luminous efficacy at 555 nm
#   * 실제는 방사속(W/m²) → 조도(lux) 변환 + 스펙트럼 가중 필요
#
# 신호 전자:
#   S = N_photon × QE   [e⁻]
#
# ADC 카운트:
#   DN = S × (2^bits / FWC)   [카운트]   (캘리브레이션 없이 이상적 경우)

def photons_from_lux(
    lux: float,
    lam_nm: float,
    pixel_m: float,
    t_exp_s: float,
) -> float:
    """
    조도(lux)에서 단색광 광자 수 계산
    실용 근사: 1 lux @ 555 nm ≈ 1/683 W/m²
    """
    E_photon  = h * c / (lam_nm * 1e-9)   # [J]
    irradiance = lux / 683.0               # [W/m²]  555nm 기준 근사
    power      = irradiance * pixel_m**2  # [W] (픽셀 면적)
    n_photons  = power * t_exp_s / E_photon
    return n_photons

print("\n[SECTION 2] 신호 체인  N_photon → S [e⁻] → DN [ADC count]")

sensor = IMX490
FWC  = sensor["full_well_e"]
BITS = sensor["adc_bits"]

scenes = {
    "직사 햇빛 (100,000 lux)": 100_000,
    "맑은 실외 (10,000 lux)":   10_000,
    "흐린 날 실외 (1,000 lux)":  1_000,
    "실내 조명 (100 lux)":          100,
    "야간 도로 조명 (10 lux)":       10,
    "달빛 (0.1 lux)":               0.1,
}

t_exp_s  = 1e-3     # 1 ms exposure (60fps → max ~16 ms)
lam_peak = 555.0    # 가시광 피크 [nm]
qe_peak  = float(np.interp(lam_peak, lam_vis, qe_silicon(lam_vis)))

print(f"\n  노출 시간={t_exp_s*1e3:.0f}ms  픽셀={sensor['pixel_size_m']*1e6:.1f}µm  "
      f"FWC={FWC:,}e⁻  {BITS}bit ADC")
print(f"  {'장면':30s}  {'광자':>10s}  {'신호 e⁻':>10s}  {'DN':>8s}  {'포화?':>5s}")
print("  " + "-"*68)
for scene, lux in scenes.items():
    n_ph = photons_from_lux(lux, lam_peak, sensor["pixel_size_m"], t_exp_s)
    sig_e = n_ph * qe_peak
    dn    = min(sig_e, FWC) * (2**BITS) / FWC
    sat   = "★ 포화!" if sig_e > FWC else ""
    print(f"  {scene:30s}  {n_ph:10.0f}  {sig_e:10.0f}  {dn:8.0f}  {sat}")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 : 노이즈 모델
# ═══════════════════════════════════════════════════════════════════════════════
#
# 총 노이즈 (분산 합산):
#
#   σ²_total = σ²_shot + σ²_dark + σ²_read
#
# ① 샷 노이즈 (Poisson): σ_shot = √S   [e⁻]
#    → 신호가 클수록 노이즈도 크지만 SNR은 높아진다 (√S 증가)
#
# ② 암전류 노이즈:  σ_dark = √(I_dark × t_exp)   [e⁻]
#    → 장노출, 고온에서 증가  (배 법칙: T +8°C → 2배)
#
# ③ 읽기 노이즈: σ_read [e⁻ rms]  (ADC, 증폭기 고유)
#    → 신호 독립 → 저조도 한계

def noise_model(
    sig_e: float,
    dark_e_per_s: float,
    read_noise_e: float,
    t_exp_s: float,
) -> tuple:
    """샷, 암전류, 읽기 노이즈 → (σ_shot, σ_dark, σ_read, σ_total) [e⁻]"""
    dark_e     = dark_e_per_s * t_exp_s
    sig_e_clip = max(sig_e, 0.0)
    sigma_shot = np.sqrt(sig_e_clip)
    sigma_dark = np.sqrt(dark_e)
    sigma_read = read_noise_e
    sigma_tot  = np.sqrt(sig_e_clip + dark_e + read_noise_e**2)
    return sigma_shot, sigma_dark, sigma_read, sigma_tot

print("\n[SECTION 3] 노이즈 모델  (t_exp = 1 ms)")
print(f"  읽기 노이즈 = {sensor['read_noise_e']} e⁻   "
      f"암전류 = {sensor['dark_current']*1e3:.0f} me⁻/s")
print(f"  {'신호 [e⁻]':>12s}  {'샷':>8s}  {'암전류':>8s}  {'읽기':>8s}  "
      f"{'합산':>8s}  {'SNR [dB]':>10s}")
print("  " + "-"*70)
for sig_e in [1, 10, 100, 500, 1000, 5000, 10000]:
    s, d, r, tot = noise_model(sig_e, sensor["dark_current"],
                               sensor["read_noise_e"], t_exp_s)
    snr_db = 20 * np.log10(sig_e / tot) if tot > 0 else 0
    print(f"  {sig_e:>12,}  {s:8.2f}  {d:8.4f}  {r:8.2f}  {tot:8.2f}  {snr_db:10.1f}")

print(f"\n  ▶ 신호 < {sensor['read_noise_e']:.0f}e⁻ 일 때 읽기 노이즈 지배 → 저조도 한계")
print(f"  ▶ 신호 >> 읽기 노이즈 → 샷 노이즈 지배 → SNR = √S 로 수렴")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 : SNR vs 조도
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[SECTION 4] SNR(dB) vs 조도  (자율주행 카메라 요구사양 ~40 dB)")
lux_range = np.logspace(-1, 5, 500)   # 0.1 ~ 100,000 lux
snr_arr   = []

for lux in lux_range:
    n_ph  = photons_from_lux(lux, lam_peak, sensor["pixel_size_m"], t_exp_s)
    sig   = n_ph * qe_peak
    sig   = min(sig, FWC)            # 포화 클리핑
    _, _, _, tot = noise_model(sig, sensor["dark_current"],
                               sensor["read_noise_e"], t_exp_s)
    snr_db = 20 * np.log10(max(sig, 1e-3) / max(tot, 1e-6))
    snr_arr.append(snr_db)

snr_arr = np.array(snr_arr)
for lux in [0.1, 1, 10, 100, 1000, 10000]:
    idx = np.argmin(np.abs(lux_range - lux))
    print(f"  {lux:8.1f} lux  →  SNR = {snr_arr[idx]:.1f} dB")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 : 다이나믹 레인지 (DR)
# ═══════════════════════════════════════════════════════════════════════════════
#
#   DR = 20 × log10(FWC / σ_read)   [dB]
#
# 표준 12-bit 자동차 카메라: DR ≈ 70~80 dB
# HDR 카메라 (IMX490): DR = 120 dB
#
# 실세계 장면의 DR:
#   터널 진입/출구: ~120 dB (어두운 터널 + 밝은 야외)
#   맑은 날 도로:  ~90 dB
#   실내:          ~60 dB
#
# → 단순 12-bit 카메라로는 터널/역광에서 포화 또는 암흑 발생
#   IMX490의 Dual Sub-Pixel (SPCG) 구조 해법:
#   - 각 픽셀 = 대형 서브픽셀(긴 노출) + 소형 서브픽셀(짧은 노출)
#   - 소형 픽셀이 밝은 영역 보존, 대형 픽셀이 어두운 영역 보존
#   - 합성 → 120 dB DR

print("\n[SECTION 5] 다이나믹 레인지 (DR)")
sensors_dr = [
    ("표준 CMOS (12-bit)", 10_000,  2.5, 12),
    ("고감도 CMOS (16-bit)", 15_000, 1.5, 16),
    ("Sony IMX490 (DR 120 dB)", 10_000, 2.5, 12),  # SPCG로 실질 DR 확장
]
for name, fwc, r_noise, bits in sensors_dr:
    dr = 20 * np.log10(fwc / r_noise)
    print(f"  {name:35s}  FWC={fwc:6,}e⁻  σ_read={r_noise:.1f}e⁻  DR={dr:.0f} dB")

print("\n  IMX490 실제 DR 120 dB는 Dual Sub-Pixel (SPCG) 합성으로 달성:")
print("  - 대형 픽셀: FWC ~10,000 e⁻  → 저조도 영역 포착")
print("  - 소형 픽셀: FWC ~100 e⁻     → 고조도 영역 포착 (1/100 감도)")
print("  - 합성 DR ≈ 20×log10(10,000×100/2.5) = 20×log10(400,000) ≈ 112 dB")
print("  → 터널 진입/출구, 역광 환경에서 포화 없이 차량 번호판까지 인식 가능")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6 : IMX490 SPCG — HDR 구현 시뮬레이션
# ═══════════════════════════════════════════════════════════════════════════════
#
# 단순 모델: 대형 픽셀 + 소형 픽셀 두 채널 합성
# 임계값 이상에서 소형 픽셀로 전환

FWC_large = 10_000    # 대형 픽셀 FWC [e⁻]
FWC_small =    100    # 소형 픽셀 FWC [e⁻]   (1/100 sensitivity)
RATIO     =    100    # sensitivity ratio

def hdr_merge(sig_large: np.ndarray, sig_small: np.ndarray, ratio: int) -> np.ndarray:
    """
    두 채널 HDR 합성 (linear domain).
    대형 픽셀이 포화되지 않은 구간 → 대형 픽셀 사용
    포화 구간 → 소형 픽셀 × ratio 로 추정
    """
    merged = np.where(sig_large < FWC_large * 0.95,
                      sig_large,
                      sig_small * ratio)
    return merged

print("\n[SECTION 6] HDR 합성 — 단일 채널 vs SPCG 비교")
actual_signals = [50, 200, 1000, 5000, 10_000, 50_000, 200_000]
print(f"  {'실제 신호 [e⁻]':>16s}  {'단일 채널':>12s}  {'SPCG 합성':>12s}  {'오차':>8s}")
print("  " + "-"*55)
for sig in actual_signals:
    single = min(sig, FWC_large)      # 포화 클리핑
    s_l    = min(sig, FWC_large)
    s_s    = min(sig // RATIO, FWC_small)
    merged = float(hdr_merge(
        np.array([s_l], dtype=float),
        np.array([s_s], dtype=float),
        RATIO,
    )[0])
    err = abs(merged - sig) / sig * 100
    print(f"  {sig:>16,}  {single:>12,}  {merged:>12,.0f}  {err:7.1f}%")


# ═══════════════════════════════════════════════════════════════════════════════
# 시각화
# ═══════════════════════════════════════════════════════════════════════════════

fig = plt.figure(figsize=(18, 12))
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

# ── (0,0) : QE 곡선 ──────────────────────────────────────────────────────────
ax0 = fig.add_subplot(gs[0, 0])
lam_full = np.linspace(350, 1750, 2000)
qe_si  = qe_silicon(lam_full)
qe_ig  = qe_ingaas(lam_full)

ax0.fill_between(lam_full, qe_si, alpha=0.25, color="#4FC3F7")
ax0.plot(lam_full, qe_si, color="#4FC3F7", lw=2, label="Si CMOS (IMX490-class)")
ax0.fill_between(lam_full, qe_ig, alpha=0.25, color="#81C784")
ax0.plot(lam_full, qe_ig, color="#81C784", lw=2, label="InGaAs SWIR (Xenics-class)")

# 밴드 경계 표시
for lo, hi, col, lbl in [
    (400,  700, "#FFEB3B", "VIS"),
    (700, 1000, "#FF8A65", "NIR"),
    (1000,1700, "#B39DDB", "SWIR"),
]:
    ax0.axvspan(lo, hi, alpha=0.08, color=col)
    ax0.text((lo+hi)/2, 0.92, lbl, ha="center", fontsize=8, color=col,
             fontweight="bold")

ax0.set_xlim(350, 1750)
ax0.set_ylim(0, 1.0)
ax0.set_xlabel("파장 λ [nm]")
ax0.set_ylabel("양자 효율 QE")
ax0.set_title("① 양자 효율 QE(λ)\n픽셀 재료별 파장 응답", fontsize=10)
ax0.legend(fontsize=8)
ax0.grid(True, alpha=0.3)

# ── (0,1) : 신호 체인 블록 다이어그램 (텍스트) ───────────────────────────────
ax1 = fig.add_subplot(gs[0, 1])
ax1.set_xlim(0, 10); ax1.set_ylim(0, 10)
ax1.axis("off")
ax1.set_facecolor("#1A1A2E")

blocks = [
    (5, 9.0, "광자\n(Photons)", "#FFD54F"),
    (5, 7.2, "마이크로렌즈\n+ 컬러 필터", "#90CAF9"),
    (5, 5.4, "실리콘 포토다이오드\n× QE(λ) → 전자 [e⁻]", "#A5D6A7"),
    (5, 3.6, "전하 → 전압 변환\n(Sense Node Capacitor)", "#FFAB91"),
    (5, 1.8, "ADC (12/14 bit)\n→ DN [0 ~ 4095]", "#CE93D8"),
]
for x, y, txt, col in blocks:
    ax1.text(x, y, txt, ha="center", va="center", fontsize=9,
             bbox=dict(boxstyle="round,pad=0.4", facecolor=col, alpha=0.85,
                       edgecolor="white", linewidth=1.2))
    if y > 2.0:
        ax1.annotate("", xy=(x, y - 0.75), xytext=(x, y - 0.1),
                     arrowprops=dict(arrowstyle="->", color="white", lw=1.5))

# 노이즈 라벨
noises = [(7.5, 5.4, "샷 노이즈 σ=√S"),
          (7.5, 3.6, "암전류 σ_dark"),
          (7.5, 1.8, "읽기 노이즈 σ_read")]
for x, y, txt in noises:
    ax1.text(x, y, txt, ha="left", va="center", fontsize=7.5,
             color="#EF9A9A", fontstyle="italic")
    ax1.plot([7.2, 5.9], [y, y], color="#EF9A9A", lw=0.8, ls="--")

ax1.set_title("② 신호 체인 블록 다이어그램\n광자 → 전자 → ADC 카운트", fontsize=10)

# ── (0,2) : 노이즈 성분 breakdown ────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 2])
sig_range = np.logspace(0, 4.2, 500)   # 1 ~ 15,000 e⁻
shot_n = np.sqrt(np.minimum(sig_range, FWC_large))
dark_n = np.sqrt(sensor["dark_current"] * t_exp_s) * np.ones_like(sig_range)
read_n = sensor["read_noise_e"] * np.ones_like(sig_range)
tot_n  = np.sqrt(shot_n**2 + dark_n**2 + read_n**2)

ax2.loglog(sig_range, shot_n, color="#FFB74D", lw=2, label="샷 노이즈 √S")
ax2.loglog(sig_range, dark_n, color="#90CAF9", lw=1.5, ls="--", label=f"암전류 ({sensor['dark_current']*1e3:.0f} me⁻/s)")
ax2.loglog(sig_range, read_n, color="#EF9A9A", lw=1.5, ls=":",  label=f"읽기 노이즈 ({sensor['read_noise_e']} e⁻)")
ax2.loglog(sig_range, tot_n,  color="white",   lw=2.5, label="합산 σ_total")

# 노이즈 지배 경계 표시
crossover = sensor["read_noise_e"]**2   # shot = read 교점 (대략)
ax2.axvline(crossover, color="#81C784", ls=":", lw=1)
ax2.text(crossover * 1.3, 8, f"교점\n≈{crossover:.0f}e⁻", fontsize=7.5, color="#81C784")

ax2.set_xlim(1, FWC_large)
ax2.set_xlabel("신호 S [e⁻]")
ax2.set_ylabel("노이즈 σ [e⁻]")
ax2.set_title("③ 노이즈 성분별 분석\n(t_exp=1ms, 25°C)", fontsize=10)
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3, which="both")
ax2.set_facecolor("#111118")

# ── (1,0) : SNR vs 조도 ──────────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 0])
ax3.set_facecolor("#111118")

ax3.semilogx(lux_range, snr_arr, color="#4FC3F7", lw=2.5)
ax3.axhline(40, color="#FFD54F", ls="--", lw=1.2, label="자율주행 목표 ≥40 dB")
ax3.axhline(20, color="#EF9A9A", ls="--", lw=1.2, label="화질 최저선 ~20 dB")

# 시나리오 마커
for lbl, lux in [("달빛", 0.1), ("가로등", 10), ("흐린날", 1000), ("햇빛", 100000)]:
    idx = np.argmin(np.abs(lux_range - lux))
    ax3.plot(lux, snr_arr[idx], "o", ms=7, color="#FF8A65")
    ax3.annotate(lbl, (lux, snr_arr[idx]),
                 textcoords="offset points", xytext=(4, 4), fontsize=7.5, color="#FF8A65")

ax3.set_xlabel("조도 [lux]")
ax3.set_ylabel("SNR [dB]")
ax3.set_title("④ SNR vs 조도\n(t_exp=1ms, IMX490-class)", fontsize=10)
ax3.legend(fontsize=8)
ax3.grid(True, alpha=0.3, which="both")
ax3.set_ylim(0, 80)

# ── (1,1) : DR 비교 막대그래프 ───────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 1])
ax4.set_facecolor("#111118")

dr_data = {
    "표준 12-bit CMOS":  72,
    "16-bit CMOS":       80,
    "Sony IMX490\n(SPCG)": 120,
    "인간 눈 (동적)":      120,
}
# 실세계 참고선
scenes_dr = {"맑은날 도로": 90, "터널 진입": 120, "실내": 60}

colors_bar = ["#90CAF9", "#4FC3F7", "#FF8A65", "#FFCC02"]
bars = ax4.barh(list(dr_data.keys()), list(dr_data.values()),
                color=colors_bar, height=0.55, alpha=0.85)
for bar, val in zip(bars, dr_data.values()):
    ax4.text(val + 1, bar.get_y() + bar.get_height()/2,
             f"{val} dB", va="center", fontsize=9, color="white")

for scene, dr in scenes_dr.items():
    ax4.axvline(dr, color="#EF9A9A", ls=":", lw=1, alpha=0.7)
    ax4.text(dr + 0.5, -0.4, scene, fontsize=6.5, color="#EF9A9A", rotation=90, va="bottom")

ax4.set_xlabel("Dynamic Range [dB]")
ax4.set_title("⑤ 다이나믹 레인지 비교\n왜 자율주행에 HDR이 필요한가?", fontsize=10)
ax4.set_xlim(0, 135)
ax4.grid(True, alpha=0.3, axis="x")

# ── (1,2) : SPCG HDR 합성 개념 ───────────────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 2])
ax5.set_facecolor("#111118")

sig_true = np.logspace(0.5, 5.5, 500)   # 3 ~ 300,000 e⁻
sig_single = np.minimum(sig_true, FWC_large).astype(float)
sig_l = np.minimum(sig_true, FWC_large).astype(float)
sig_s = np.minimum(sig_true / RATIO, FWC_small).astype(float)
sig_hdr = np.where(sig_l < FWC_large * 0.95,
                   sig_l,
                   sig_s * RATIO)

ax5.loglog(sig_true, sig_true,    color="white",   lw=1.5, ls="--", label="이상적 (선형)", alpha=0.5)
ax5.loglog(sig_true, sig_single,  color="#EF5350",  lw=2.5, label="단일 채널 (포화)")
ax5.loglog(sig_true, sig_hdr,     color="#66BB6A",  lw=2.5, label="SPCG HDR 합성")

ax5.axvline(FWC_large, color="#FF9800", ls=":", lw=1.2)
ax5.text(FWC_large * 1.2, 5, "단일 채널\n포화 한계", fontsize=7.5, color="#FF9800")

ax5.set_xlabel("실제 신호 [e⁻]")
ax5.set_ylabel("측정값 [e⁻ 환산]")
ax5.set_title("⑥ SPCG HDR 합성\n대형+소형 픽셀 조합으로 120 dB 실현", fontsize=10)
ax5.legend(fontsize=8)
ax5.grid(True, alpha=0.3, which="both")
ax5.set_xlim(3, 3e5)
ax5.set_ylim(1, 3e5)

fig.suptitle(
    "Tutorial 02 — EO 카메라 신호 체인\n"
    "광자 → QE → 전자 → 노이즈 → ADC → SNR → 다이나믹 레인지 → HDR",
    fontsize=13, fontweight="bold",
)

import os
out = os.path.join(os.path.dirname(__file__), "tutorial_02_eo_camera.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"\n  출력 → {os.path.abspath(out)}")
print("\n✓ Tutorial 02 완료")
print("  다음: tutorial_03_lwir_thermal.py  — LWIR 열화상 카메라 원리")
