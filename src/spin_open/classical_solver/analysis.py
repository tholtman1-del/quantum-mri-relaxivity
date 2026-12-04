"""Curve extraction: T1 / T2 / T2* fits, FID spectra, relaxivity slopes, error metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import linregress


@dataclass
class FitResult:
    params: dict[str, float]
    stderr: dict[str, float]
    rmse: float
    model: str

    def __getitem__(self, key: str) -> float:
        return self.params[key]


def _fit(model, names, x, y, p0, bounds, label) -> FitResult:
    x, y = np.asarray(x, float), np.asarray(y, float)
    popt, pcov = curve_fit(model, x, y, p0=p0, bounds=bounds, maxfev=20000)
    perr = np.sqrt(np.clip(np.diag(pcov), 0, None)) if np.all(np.isfinite(pcov)) else np.full(len(popt), np.nan)
    rmse = float(np.sqrt(np.mean((model(x, *popt) - y) ** 2)))
    return FitResult(dict(zip(names, map(float, popt))), dict(zip(names, map(float, perr))), rmse, label)


def ir_model(tau, M0, B, T1):
    return M0 * (1 - B * np.exp(-tau / T1))


def fit_inversion_recovery(tau, mz) -> FitResult:
    """Fit ``Mz = M0 (1 - B exp(-tau/T1))`` (B = 2 for perfect inversion)."""
    tau, mz = np.asarray(tau, float), np.asarray(mz, float)
    M0 = float(mz[-1]) if abs(mz[-1]) > 1e-6 else 1.0
    # initial T1 guess from the zero crossing tau0 = T1 ln 2 (perfect inversion)
    sign_change = np.flatnonzero(np.diff(np.sign(mz)) != 0)
    T1 = tau[sign_change[0] + 1] / np.log(2) if sign_change.size else (tau[-1] - tau[0]) / 3 or 1.0
    return _fit(ir_model, ["M0", "B", "T1"], tau, mz, [M0, 2.0, T1],
                ([-np.inf, 0.0, 1e-12], [np.inf, 3.0, np.inf]), "M0*(1-B*exp(-t/T1))")


def exp_decay_model(t, A, T):
    return A * np.exp(-t / T)


def exp_decay_offset_model(t, A, T, C):
    return A * np.exp(-t / T) + C


def fit_exponential_decay(t, y, offset: bool = False) -> FitResult:
    """Fit ``A exp(-t/T)`` (or ``+ C``). Used for T2 (echo amplitudes) and T2* (FID envelope)."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    A = float(y[0]) if y[0] != 0 else 1.0
    below = np.flatnonzero(np.abs(y) < abs(A) / np.e)
    T = float(t[below[0]] - t[0]) if below.size and t[below[0]] > t[0] else float(t[-1] - t[0]) or 1.0
    if offset:
        return _fit(exp_decay_offset_model, ["A", "T", "C"], t, y, [A, T, 0.0],
                    ([-np.inf, 1e-12, -np.inf], [np.inf, np.inf, np.inf]), "A*exp(-t/T)+C")
    return _fit(exp_decay_model, ["A", "T"], t, y, [A, T], ([-np.inf, 1e-12], [np.inf, np.inf]), "A*exp(-t/T)")


def fit_t2_echo(echo_times, amplitude) -> FitResult:
    """T2 from Hahn-echo amplitudes ``A exp(-TE/T2)``; result key ``"T"``."""
    return fit_exponential_decay(echo_times, amplitude)


def fit_t2_star(t, mx, my) -> FitResult:
    """T2* from the FID transverse magnitude ``|M+|``; result key ``"T"``."""
    return fit_exponential_decay(t, np.hypot(mx, my))


def fid_spectrum(t, signal, zero_fill: int = 4, line_broadening_hz: float = 0.0):
    """FFT of a uniformly sampled complex FID ``M+ = Mx + i My``.

    Returns ``(freq_hz, spectrum)``; an offset of ``+nu`` Hz appears at ``+nu``.
    The first point is halved (standard FID baseline correction).
    """
    t = np.asarray(t, float)
    s = np.asarray(signal, complex).copy()
    dt = np.diff(t)
    if not np.allclose(dt, dt[0], rtol=1e-6):
        raise ValueError("FID must be uniformly sampled")
    dt = float(dt[0])
    if line_broadening_hz:
        s *= np.exp(-np.pi * line_broadening_hz * (t - t[0]))
    s[0] *= 0.5
    n = int(2 ** np.ceil(np.log2(len(s) * max(zero_fill, 1))))
    spec = np.fft.fftshift(np.fft.fft(s, n)) * dt
    freq = np.fft.fftshift(np.fft.fftfreq(n, dt))
    return freq, spec


@dataclass
class RelaxivityResult:
    slope: float  # relaxivity, mM^-1 s^-1
    intercept: float  # rate at zero concentration, s^-1
    slope_stderr: float
    r_squared: float


def linear_relaxivity(concentration_mM, rates) -> RelaxivityResult:
    """Linear fit ``R = R0 + r [C]``: returns the relaxivity slope ``r``."""
    fit = linregress(np.asarray(concentration_mM, float), np.asarray(rates, float))
    return RelaxivityResult(float(fit.slope), float(fit.intercept), float(fit.stderr), float(fit.rvalue**2))


def normalized_rmse(reference, estimate) -> float:
    """RMSE normalised by the range of the reference curve (project fidelity metric; target < 0.05)."""
    ref, est = np.asarray(reference, float), np.asarray(estimate, float)
    span = np.ptp(ref)
    if span == 0:
        span = np.max(np.abs(ref)) or 1.0
    return float(np.sqrt(np.mean((ref - est) ** 2)) / span)
