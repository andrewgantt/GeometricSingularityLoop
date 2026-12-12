#!/usr/bin/env python3
"""
Numerical Falsification & Plancherel Constant Verification Script
Companion to: CompetitiveConjectureMaster.lean & PREPRINT-2026-GSL-01 (v1.2.0)
Author: Andrew Gantt

Evaluates:
  1. concreteGramEnergy(f, T, Omega) > 0
  2. concreteTotalWeilFunctional(weilSelfDualConv(f, T), T) > 0
  3. Sharp empirical Plancherel ratio c_sharp = min(W_total / E_Gram) across Gaussian,
     compactly supported bump, and odd Hermite-Gaussian test functions.
"""

import numpy as np

# Euler-Mascheroni constant gamma_EM
EULER_GAMMA = 0.5772156649015328606


def sieve_von_mangoldt(n_max: int) -> np.ndarray:
    """Computes the von Mangoldt function Lambda(n) for 0 <= n <= n_max."""
    lam = np.zeros(n_max + 1, dtype=np.float64)
    is_prime = np.ones(n_max + 1, dtype=bool)
    is_prime[:2] = False
    for p in range(2, n_max + 1):
        if is_prime[p]:
            if p * p <= n_max:
                is_prime[p * p :: p] = False
            log_p = np.log(p)
            pk = p
            while pk <= n_max:
                lam[pk] = log_p
                pk *= p
    return lam


def concrete_loop_driver(t: np.ndarray) -> np.ndarray:
    """Reflection-symmetric loop driver: p_driver(t) = 4 + (1/2) * sin(pi * (t - 8) / 8)."""
    return 4.0 + 0.5 * np.sin(np.pi * (t - 8.0) / 8.0)


def concrete_pinch_eigenmode(E: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Pinch eigenstate mode: Phi_E(t) = cos(pi * p_driver(t) / 4) * exp(i * E * t)."""
    amp = np.cos(np.pi * concrete_loop_driver(t) / 4.0)
    return amp * np.exp(1j * np.outer(E, t))


def cauchy_spectral_weight(E: np.ndarray) -> np.ndarray:
    """Strictly positive Cauchy-Plancherel spectral density: w(E) = 1 / (1 + E^2)."""
    return 1.0 / (1.0 + E**2)


def concrete_gram_energy(
    f_func, T: float, Omega: float, n_t: int = 1200, n_E: int = 1600
) -> float:
    """
    Evaluates E_Gram(f, T, Omega) = int_{-Omega}^{Omega} w(E) * |A_f(E, T)|^2 dE
    where A_f(E, T) = int_{-T}^{T} f(t) * conj(Phi_E(t)) dt.
    """
    t_grid = np.linspace(-T, T, n_t)
    dt = t_grid[1] - t_grid[0]
    f_vals = f_func(t_grid)

    E_grid = np.linspace(-Omega, Omega, n_E)
    dE = E_grid[1] - E_grid[0]

    phi_mat = concrete_pinch_eigenmode(E_grid, t_grid)
    weights_t = np.ones(n_t)
    weights_t[0] = 0.5
    weights_t[-1] = 0.5
    with np.errstate(all="ignore"):
        A_E = (phi_mat.conj() @ (f_vals * weights_t)) * dt

    integrand_E = cauchy_spectral_weight(E_grid) * (np.abs(A_E) ** 2)
    return float(np.trapezoid(integrand_E, dx=dE))


def weil_self_dual_conv(
    f_func, T: float, t_vals: np.ndarray, n_u: int = 1200
) -> np.ndarray:
    """
    True Guinand-Weil group convolution:
      (f * f*)(t) = int_{-T}^{T} f(u + t/2) * conj(f(t/2 - u)) du
    where f*(x) = conj(f(-x)), guaranteeing M(f * f*)(1/2 + i*gamma) = |M(f)(1/2 + i*gamma)|^2 >= 0
    for both even and odd test functions.
    """
    u_grid = np.linspace(-T, T, n_u)
    du = u_grid[1] - u_grid[0]
    weights_u = np.ones(n_u)
    weights_u[0] = 0.5
    weights_u[-1] = 0.5

    U = u_grid[None, :]
    HalfT = 0.5 * t_vals[:, None]
    integrand = f_func(U + HalfT) * np.conj(f_func(HalfT - U))
    with np.errstate(all="ignore"):
        return (integrand @ weights_u) * du


def archimedean_kernel(t: np.ndarray) -> np.ndarray:
    """Regularized Archimedean hyperbolic kernel K_infty(t)."""
    t = np.asarray(t, dtype=np.float64)
    out = np.zeros_like(t)
    mask = np.abs(t) > 1e-10
    tm = np.abs(t[mask])
    ex = np.exp(-tm)
    coth_half = (1.0 + ex) / (1.0 - ex)
    out[mask] = coth_half - 2.0 / tm
    out[~mask] = np.abs(t[~mask]) / 6.0
    return out


def concrete_total_weil_functional(
    f_func, T: float, lam_table: np.ndarray, n_t: int = 1200
) -> tuple[float, float, float, float]:
    """
    Evaluates the exact Guinand-Weil explicit functional:
      W_total(g, T) = W_pole(g, T) - (W_primes(g) + W_infty(g, T))
    for g(t) = (f * f*)_T(t).
    """
    t_grid = np.linspace(-T, T, n_t)
    dt = t_grid[1] - t_grid[0]
    g_grid = weil_self_dual_conv(f_func, T, t_grid)

    # 1. Explicit Pole Boundary Term W_pole(g, T) = g_hat(1) + g_hat(0)
    pole_integrand = np.real(g_grid) * (np.exp(0.5 * t_grid) + np.exp(-0.5 * t_grid))
    w_pole = float(np.trapezoid(pole_integrand, dx=dt))

    # 2. Exact Guinand-Weil Prime Sum: (1/2) * sum_{n>=2} (Lambda(n)/sqrt(n)) * Re(g(log n) + conj(g(-log n)))
    n_max = len(lam_table) - 1
    ns = np.arange(2, n_max + 1, dtype=np.float64)
    log_ns = np.log(ns)
    valid = log_ns <= 2.0 * T
    ns_v = ns[valid]
    log_ns_v = log_ns[valid]
    lam_v = lam_table[2:][valid]

    g_pos = weil_self_dual_conv(f_func, T, log_ns_v)
    g_neg = weil_self_dual_conv(f_func, T, -log_ns_v)
    prime_terms = 0.5 * (lam_v / np.sqrt(ns_v)) * np.real(g_pos + np.conj(g_neg))
    w_primes = float(np.sum(prime_terms))

    # 3. Exact Guinand-Weil Archimedean Trace W_infty(g, T)
    g_zero = complex(weil_self_dual_conv(f_func, T, np.array([0.0]))[0])
    arch_integrand = np.real(g_grid) * archimedean_kernel(t_grid)
    w_arch = 0.5 * float(np.trapezoid(arch_integrand, dx=dt)) + 0.5 * (
        EULER_GAMMA + np.log(np.pi)
    ) * np.real(g_zero)

    w_total = w_pole - (w_primes + w_arch)
    return w_total, w_pole, w_primes, w_arch


def make_gaussian(alpha: float):
    return lambda t: np.exp(-alpha * (t**2)).astype(np.complex128)


def make_smooth_bump(radius: float):
    def bump(t):
        t = np.asarray(t, dtype=np.float64)
        out = np.zeros_like(t, dtype=np.complex128)
        mask = np.abs(t) < radius
        x = t[mask] / radius
        out[mask] = np.exp(-1.0 / (1.0 - x**2))
        return out

    return bump


def make_hermite_odd(alpha: float):
    return lambda t: (t * np.exp(-alpha * (t**2))).astype(np.complex128)


def main():
    T = 6.0
    Omega = 18.0
    N_primes = 100_000
    lam_table = sieve_von_mangoldt(N_primes)

    test_suite = [
        ("Gaussian (alpha=0.5)", make_gaussian(0.5)),
        ("Gaussian (alpha=1.0)", make_gaussian(1.0)),
        ("Gaussian (alpha=2.0)", make_gaussian(2.0)),
        ("Gaussian (alpha=4.0)", make_gaussian(4.0)),
        ("Smooth Bump (b=1.5)", make_smooth_bump(1.5)),
        ("Smooth Bump (b=2.5)", make_smooth_bump(2.5)),
        ("Smooth Bump (b=3.5)", make_smooth_bump(3.5)),
        ("Odd Hermite-Gaussian", make_hermite_odd(1.0)),
    ]

    print("=" * 94)
    print(
        f"EXACT GUINAND-WEIL POSITIVITY & PLANCHEREL RATIO AUDIT (T={T}, Omega={Omega}, N={N_primes:,})"
    )
    print("=" * 94)
    header = (
        f"{'Test Function':<24} | {'E_Gram':>11} | {'W_total':>11} | "
        f"{'W_pole':>11} | {'W_primes':>10} | {'Ratio c':>10}"
    )
    print(header)
    print("-" * 94)

    ratios = []
    all_positive = True

    for name, fn in test_suite:
        e_gram = concrete_gram_energy(fn, T=T, Omega=Omega)
        w_total, w_pole, w_primes, _ = concrete_total_weil_functional(
            fn, T=T, lam_table=lam_table
        )
        ratio = w_total / e_gram if e_gram > 0 else np.nan
        ratios.append(ratio)
        if not (e_gram > 0 and w_total > 0):
            all_positive = False
        print(
            f"{name:<24} | {e_gram:11.6f} | {w_total:11.6f} | "
            f"{w_pole:11.6f} | {w_primes:10.6f} | {ratio:10.4f}"
        )

    c_sharp = float(np.nanmin(ratios))
    print("-" * 94)
    print(f"All E_Gram > 0 & W_total > 0 : {all_positive}")
    print(
        f"Empirical Sharp Plancherel Lower Bound c_sharp = min(W_total / E_Gram) : {c_sharp:.6f}"
    )
    print("=" * 94)


if __name__ == "__main__":
    main()
