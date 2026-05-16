"""
FMCW Radar Phase 5 — CA-CFAR ROC Curve (Monte Carlo + Theoretical)
====================================================================
Monte Carlo simulation of CA-CFAR detector performance vs. closed-form theory.

Model:
  - Noise      : iid CN(0,1) complex Gaussian  ->  power ~ Exp(1)
  - Signal     : deterministic tone added to the Cell Under Test (CUT)
  - CA-CFAR    : N total reference cells (N/2 each side), G guard cells each side
  - Threshold  : alpha * mean(reference noise power)

Outputs:
  cfar_roc.png — Left: Pd vs Pfa (ROC), Right: Pd vs SNR at fixed Pfa targets

Run:
  python standalone/cfar_roc.py [--trials 200000] [--N 16] [--G 2] [--out cfar_roc.png]
"""

import argparse, os
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ── CA-CFAR closed-form expressions (exponential noise model) ─────────────────

def pfa_theory(alpha: float, N: int) -> float:
    """
    Theoretical Pfa for CA-CFAR with N reference cells.
    Assumes complex Gaussian noise -> exponential power distribution.
      Pfa = (1 + alpha/N)^{-N}
    """
    return (1.0 + alpha / N) ** (-N)


def alpha_from_pfa(pfa: float, N: int) -> float:
    """Invert pfa_theory: alpha = N * (Pfa^{-1/N} - 1)."""
    return N * (pfa ** (-1.0 / N) - 1.0)


def pd_theory(alpha: float, N: int, snr_linear: float) -> float:
    """
    Theoretical Pd for CA-CFAR with a deterministic (Swerling 0) target.
    Exact closed-form for exponential clutter:
      Pd = (1 + alpha / (N + snr_linear))^{-N}
           * exp(-snr_linear * alpha / (N * (1 + snr_linear/N) + alpha))
    Simplified Marcum-equivalent for homogeneous CA-CFAR:
      Pd = Pfa^{1/(1 + SNR/N)}
    (valid when reference cells are uncontaminated by the target)
    """
    pfa = pfa_theory(alpha, N)
    exponent = 1.0 / (1.0 + snr_linear / N)
    return float(pfa ** exponent)


# ── Monte Carlo simulation ────────────────────────────────────────────────────

def simulate_cfar_roc(
    snr_db_list:  list,
    N:            int   = 16,
    G:            int   = 2,
    n_trials:     int   = 200_000,
    n_alpha_pts:  int   = 80,
) -> dict:
    """
    Sweep threshold alpha and estimate Pfa / Pd empirically.

    Returns:
      pfa_emp, pfa_thr   : [n_alpha_pts]
      pd_snr, pd_thr     : {snr_db: [n_alpha_pts]}
      alpha              : [n_alpha_pts]
      N, G
    """
    rng = np.random.default_rng(42)

    n_ref_each = N // 2
    half_win   = G + n_ref_each        # guard + ref on each side
    win_size   = 2 * half_win + 1      # total window (CUT at index half_win)

    # ── Generate noise-only complex data [n_trials, win_size] ────────────────
    scale   = 1.0 / np.sqrt(2.0)
    noise_c = (rng.standard_normal((n_trials, win_size)).astype(np.float32)
               + 1j * rng.standard_normal((n_trials, win_size)).astype(np.float32)) * scale
    noise_pow = np.abs(noise_c).astype(np.float32) ** 2   # [n_trials, win_size]

    # Reference mask: exclude CUT + guard cells
    ref_mask = np.ones(win_size, dtype=bool)
    ref_mask[half_win - G : half_win + G + 1] = False

    # Noise estimate per trial (mean of reference cells)
    noise_est = noise_pow[:, ref_mask].mean(axis=1)   # [n_trials]
    cut_noise = noise_pow[:, half_win]                # [n_trials]

    # Threshold sweep (log-spaced for wide Pfa range)
    alpha_arr = np.logspace(-1, 3, n_alpha_pts, dtype=np.float64)

    print(f"  Monte Carlo: {n_trials:,} trials  |  window {win_size}  "
          f"(N={N} ref, G={G} guard each side)")

    # Noise-only Pfa
    pfa_emp = np.array(
        [float(np.mean(cut_noise > a * noise_est)) for a in alpha_arr]
    )
    pfa_thr = np.array([pfa_theory(float(a), N) for a in alpha_arr])

    # Signal + noise Pd per SNR
    pd_snr: dict = {}
    pd_thr: dict = {}

    for snr_db in snr_db_list:
        snr_lin = 10.0 ** (snr_db / 10.0)
        amp     = np.sqrt(snr_lin, dtype=np.float32)

        sig_c               = noise_c.copy()
        sig_c[:, half_win] += amp          # add deterministic tone to CUT

        sig_pow      = np.abs(sig_c).astype(np.float32) ** 2
        noise_est_s  = sig_pow[:, ref_mask].mean(axis=1)
        cut_sig      = sig_pow[:, half_win]

        pd_emp_arr = np.array(
            [float(np.mean(cut_sig > a * noise_est_s)) for a in alpha_arr]
        )
        pd_thr_arr = np.array([pd_theory(float(a), N, snr_lin) for a in alpha_arr])

        pd_snr[snr_db] = pd_emp_arr
        pd_thr[snr_db] = pd_thr_arr
        print(f"    SNR={snr_db:+3.0f}dB  done.")

    return {
        "pfa_emp": pfa_emp,
        "pfa_thr": pfa_thr,
        "pd_snr":  pd_snr,
        "pd_thr":  pd_thr,
        "alpha":   alpha_arr,
        "N": N, "G": G,
    }


# ── Plot ──────────────────────────────────────────────────────────────────────

def plot_roc(results: dict, out_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(
        f"CA-CFAR ROC  (N={results['N']} ref cells, G={results['G']} guard each side)\n"
        "Empirical — Monte Carlo (solid)     Theoretical — closed form (dashed)",
        fontsize=12, y=1.01,
    )

    snr_vals = sorted(results["pd_snr"])
    colors   = plt.cm.plasma(np.linspace(0.15, 0.85, len(snr_vals)))

    pfa_emp = results["pfa_emp"]
    pfa_thr = results["pfa_thr"]

    # ── Left: ROC (Pd vs Pfa) ────────────────────────────────────────────────
    ax = axes[0]
    for snr_db, c in zip(snr_vals, colors):
        pd_emp = results["pd_snr"][snr_db]
        pd_th  = results["pd_thr"][snr_db]
        ax.plot(pfa_emp, pd_emp, color=c, lw=2,        label=f"SNR={snr_db:+.0f} dB")
        ax.plot(pfa_thr, pd_th,  color=c, lw=1.2, ls="--")

    ax.set_xscale("log")
    ax.set_xlabel("Pfa  (log scale)", fontsize=11)
    ax.set_ylabel("Pd", fontsize=11)
    ax.set_xlim(1e-5, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, which="both", alpha=0.35, lw=0.8)
    ax.legend(fontsize=8, ncol=2, title="Empirical (solid) / Theory (dash)")
    ax.set_title("ROC Curve  (Pd vs Pfa)")

    # ── Right: Pd vs SNR at fixed Pfa ────────────────────────────────────────
    ax2 = axes[1]
    pfa_targets = [1e-2, 1e-3, 1e-4]
    linestyles  = ["-", "--", ":"]
    markers     = ["o", "s", "^"]

    idx   = np.argsort(pfa_emp)
    pf_s  = pfa_emp[idx]

    for pfa_t, ls, mk in zip(pfa_targets, linestyles, markers):
        pd_pts    = []
        pd_th_pts = []
        for snr_db in snr_vals:
            snr_lin = 10.0 ** (snr_db / 10.0)
            # Empirical: interpolate Pd at this Pfa
            pd_s  = results["pd_snr"][snr_db][idx]
            pd_emp_val = float(np.interp(pfa_t, pf_s, pd_s))
            pd_pts.append(pd_emp_val)
            # Theoretical
            alpha_t = alpha_from_pfa(pfa_t, results["N"])
            pd_th   = pd_theory(alpha_t, results["N"], snr_lin)
            pd_th_pts.append(pd_th)

        ax2.plot(snr_vals, pd_pts,    ls=ls, lw=2,   marker=mk, ms=6,
                 label=f"Pfa={pfa_t:.0e} (emp)")
        ax2.plot(snr_vals, pd_th_pts, ls=ls, lw=1.2, marker=mk, ms=4,
                 alpha=0.55, color="grey")

    ax2.set_xlabel("SNR [dB]", fontsize=11)
    ax2.set_ylabel("Pd", fontsize=11)
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True, alpha=0.35, lw=0.8)
    ax2.legend(fontsize=9)
    ax2.set_title("Pd vs SNR  at fixed Pfa  (grey = theory)")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Saved -> {os.path.abspath(out_path)}")


# ── Summary table ─────────────────────────────────────────────────────────────

def print_table(results: dict):
    N       = results["N"]
    pfa_emp = results["pfa_emp"]
    idx     = np.argsort(pfa_emp)
    pf_s    = pfa_emp[idx]

    targets = [1e-2, 1e-3, 1e-4]
    print(f"\n{'SNR [dB]':>10}", end="")
    for pfa_t in targets:
        print(f"  Pd_emp(Pfa={pfa_t:.0e})  Pd_thr(Pfa={pfa_t:.0e})", end="")
    print()
    print("  " + "-" * (10 + 36 * len(targets)))

    for snr_db in sorted(results["pd_snr"]):
        snr_lin = 10.0 ** (snr_db / 10.0)
        print(f"{snr_db:>10.0f}", end="")
        pd_s = results["pd_snr"][snr_db][idx]
        for pfa_t in targets:
            pd_emp  = float(np.interp(pfa_t, pf_s, pd_s))
            alpha_t = alpha_from_pfa(pfa_t, N)
            pd_th   = pd_theory(alpha_t, N, snr_lin)
            print(f"     {pd_emp:.4f}              {pd_th:.4f}   ", end="")
        print()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=200_000,
                        help="Monte Carlo trials (default 200 000)")
    parser.add_argument("--N", type=int, default=16,
                        help="Total CA-CFAR reference cells (split N/2 each side)")
    parser.add_argument("--G", type=int, default=2,
                        help="Guard cells each side")
    parser.add_argument("--out", type=str, default="cfar_roc.png")
    args = parser.parse_args()

    snr_db_list = [-5, 0, 3, 6, 10, 15]

    print("=== CA-CFAR ROC — Monte Carlo + Theoretical ===\n")
    print(f"  Trials  : {args.trials:,}")
    print(f"  N ref   : {args.N}  (N/2={args.N//2} each side)")
    print(f"  G guard : {args.G}  each side")
    print(f"  SNR pts : {snr_db_list} dB\n")

    results = simulate_cfar_roc(
        snr_db_list = snr_db_list,
        N           = args.N,
        G           = args.G,
        n_trials    = args.trials,
    )

    print_table(results)
    plot_roc(results, args.out)
    print("\n=== Phase 5 CA-CFAR ROC Complete ===")


if __name__ == "__main__":
    main()
